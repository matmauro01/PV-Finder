"""EB G18: positive and negative edges in the GNN v2 training graphs, at k = 20 and less.

The v2 training graphs (``configs/gnn/config_gnn_ttva_hllhc_fullmu_v2.yml``) are
truth-candidate graphs built by ``gnn.data.root_to_graphs.build_graph_from_event``:
the vertex nodes are all stored truth vertices, each track is joined to its
k = 20 nearest in |dz|, and an edge is positive iff ``TruthVertex_assocTracks``
puts the track in that vertex. This script recounts those edges from the ROOT
ntuples for every training entry (the shard ``entry_indices.npy`` files), so
the same count can be made for smaller k without rebuilding graphs:

* edges = n_tracks * min(k, n_vertices);
* positives = labelled tracks whose truth vertex has |dz| rank <= k.

``--check-shard`` loads one saved shard and asserts the k = 20 counts agree.
It also draws random batches of 32 events to give the per-batch ``pos_weight``
(negatives / positives) of ``gnn.training.training_loop._compute_bce_loss``.

Usage (repo root, inside tmux):
    PYTHONPATH=src python -u scripts/eb_studies/eb_gnn_edge_balance.py \\
        --out outputs/12_02_2026_output/eb_gnn_prov/A2 --workers 4
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import awkward as ak
import numpy as np
import uproot
import yaml

from gnn.data.event_selection import iterate_entries

REPO = Path(__file__).resolve().parents[2]
CONFIG = REPO / "configs/gnn/config_gnn_ttva_hllhc_fullmu_v2.yml"
SAMPLES = REPO / "data/run4_all_etas/Run4_MC21_ITk_LatestJuly2026"
SOURCE = {
    "fullmu_v1_20260924": SAMPLES / "ATLAS_PVFinderData_601229_e8481_s4494_r16443_PU200.root",
    "fullmu_v2_20261111": SAMPLES / "ATLAS_PVFinderData_601229_e8481_s4494_r16638_PU200.root",
}  # fmt: skip
KS = (20, 10, 8, 6, 4, 3)
BRANCHES = [
    "ActualNumOfInt", "RecoTrack_z0", "TruthVertex_z", "TruthVertex_nTracks",
    "TruthVertex_assocTracks",
]  # fmt: skip


def event_counts(ev: ak.Record) -> np.ndarray:
    """[mu, n_tracks, n_vertices, n_labelled, edges(k)..., positives(k)...]."""
    z0 = ak.to_numpy(ev["RecoTrack_z0"]).astype(np.float64)
    tz = ak.to_numpy(ev["TruthVertex_z"]).astype(np.float64)
    tn = ak.to_numpy(ev["TruthVertex_nTracks"]).astype(np.int64)
    assoc = ak.to_numpy(ak.flatten(ev["TruthVertex_assocTracks"])).astype(np.int64)
    nt, nv = len(z0), len(tz)
    truth = np.full(nt, -1, np.int64)
    truth[assoc] = np.repeat(np.arange(nv), tn)
    lab = np.flatnonzero(truth >= 0)
    dz = np.abs(z0[lab, None] - tz[None, :])
    dtrue = dz[np.arange(len(lab)), truth[lab]]
    rank = 1 + (dz < dtrue[:, None]).sum(1)
    edges = [nt * min(k, nv) for k in KS]
    pos = [int((rank <= k).sum()) for k in KS]
    return np.array([float(ev["ActualNumOfInt"]), nt, nv, len(lab), *edges, *pos])


def shard_counts(shard: str) -> np.ndarray:
    """Per-event counts for one training shard (path of the saved ``.pt``)."""
    p = Path(shard)
    idx = np.load(p.with_suffix(".entry_indices.npy"))
    tree = uproot.open(SOURCE[p.parent.name])["PVFinderData"]
    rows = [event_counts(ev) for ev in iterate_entries(tree, BRANCHES, idx, step_size=500)]  # fmt: skip
    if len(rows) != len(idx):
        raise RuntimeError(f"{shard}: read {len(rows)} of {len(idx)} events")
    return np.stack(rows)


def check_shard(shard: str, rows: np.ndarray) -> dict:
    """Compare the ROOT recount with the saved graphs of one shard (k = 20)."""
    import torch

    graphs = torch.load(shard, weights_only=False)
    et = ("track", "to", "pv")
    e = np.array([g[et].edge_index.shape[1] for g in graphs])
    y = np.array([int(g[et].y.sum()) for g in graphs])
    i20 = 4 + KS.index(20)
    p20 = 4 + len(KS) + KS.index(20)
    return {
        "shard": shard, "n_graphs": len(graphs),
        "edges_equal": bool(np.array_equal(e, rows[:, i20])),
        "positives_equal": bool(np.array_equal(y, rows[:, p20])),
        "max_abs_pos_diff": int(np.abs(y - rows[:, p20]).max()),
        "edges_graphs": int(e.sum()), "positives_graphs": int(y.sum()),
    }  # fmt: skip


def summary(rows: np.ndarray, rng: np.random.Generator) -> dict:
    """Totals, ratios and the per-batch pos_weight distribution."""
    out: dict = {
        "events": len(rows), "tracks": int(rows[:, 1].sum()),
        "labelled_tracks": int(rows[:, 3].sum()),
        "mean_vertex_nodes": float(rows[:, 2].mean()),
        "mean_tracks": float(rows[:, 1].mean()),
    }  # fmt: skip
    for j, k in enumerate(KS):
        e, p = rows[:, 4 + j], rows[:, 4 + len(KS) + j]
        n = e.sum() - p.sum()
        perm = rng.permutation(len(rows))[: (len(rows) // 32) * 32].reshape(-1, 32)
        pw = (e[perm].sum(1) - p[perm].sum(1)) / p[perm].sum(1)
        out[f"k{k}"] = {
            "edges": int(e.sum()), "positives": int(p.sum()), "negatives": int(n),
            "neg_over_pos": float(n / p.sum()),
            "positive_frac": float(p.sum() / e.sum()),
            "edges_per_event": float(e.mean()),
            "labelled_tracks_without_positive_frac": float(
                1 - p.sum() / rows[:, 3].sum()
            ),
            "batch32_pos_weight_mean": float(pw.mean()),
            "batch32_pos_weight_p5_p95": [float(x) for x in np.percentile(pw, [5, 95])],
        }  # fmt: skip
    return out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--check-shard", type=int, default=-1, help="config shard index to verify")  # fmt: skip
    ap.add_argument("--max-shards", type=int, default=0)
    a = ap.parse_args()
    shards = yaml.safe_load(CONFIG.read_text())["data_files"]
    if a.max_shards:
        shards = shards[: a.max_shards]
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(shard_counts, shards))
    rows = np.concatenate(parts)
    a.out.mkdir(parents=True, exist_ok=True)
    np.save(a.out / "event_counts.npy", rows)
    rng = np.random.default_rng(20261202)
    res: dict = {
        "config": str(CONFIG), "n_shards": len(shards), "ks": KS,
        "all": summary(rows, rng),
    }  # fmt: skip
    for name, (lo, hi) in {"mu<20": (0, 20), "PU200 (185-215)": (185, 215.5)}.items():
        m = (rows[:, 0] >= lo) & (rows[:, 0] < hi)
        res[name] = summary(rows[m], rng)
    if a.check_shard >= 0:
        res["check"] = check_shard(shards[a.check_shard], parts[a.check_shard])
    (a.out / "edge_balance.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
