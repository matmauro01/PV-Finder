"""EB G16 / G15: GNN v2 input-feature scales and per-track score sums.

(a) G16: mean, standard deviation and range of every GNN input as the network
    sees it, on GNN v2 training graphs rebuilt from the ROOT ntuple with the
    training builder (``root_to_graphs.build_graph_from_event``, k = 20,
    ``hllhc_alleta`` preset), for the first ``--n-train`` entries of the first
    r16638 training shard.
(b) G15: on PU200 events of the note's evaluation (stored s8 peaks of the GNN
    v2 freeze inference, k = 20 graph), the full set of edge scores of GNN v2
    e527: per-track sum of the sigmoid scores, the second-best score, and how
    many edges per track pass 0.5 and 0.94. This says whether the scores
    behave like a normalised distribution over the candidates.

Usage (repo root, inside tmux):
    PYTHONPATH=src python -u scripts/eb_studies/eb_gnn_feature_scores.py \\
        --out outputs/12_02_2026_output/eb_gnn_prov/A45
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import awkward as ak
import numpy as np
import torch
import uproot

from gnn.data.event_selection import iterate_entries
from gnn.data.root_to_graphs import (
    TRACK_BRANCHES,
    TRUTH_BRANCHES,
    build_graph_from_event,
)
from gnn.evaluation.chain_inference import FEATURES, load_gnn
from pv_finder.data.resolution_presets import RESOLUTION_PRESETS

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eb_gnn_reduced_k import build_graph  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
SHARD_IDX = REPO / "data/run4_all_etas/ttva_graphs/fullmu_v2_20261111/r16638_train_shard_00.entry_indices.npy"  # fmt: skip
R16638 = REPO / "data/run4_all_etas/Run4_MC21_ITk_LatestJuly2026/ATLAS_PVFinderData_601229_e8481_s4494_r16638_PU200.root"  # fmt: skip
INFER = REPO / "outputs/11_12_2026_output/gnn_v2_freeze/infer/test_s8"
TRACK_NAMES = ("d0 [mm]", "z0 [mm]", "sigma_d0 [mm]", "sigma_z0 [mm]",
               "cov(d0,z0) [mm^2]", "theta [rad]", "phi [rad]", "pT / 50 GeV")  # fmt: skip
PV_NAMES = ("z [mm]", "height")
EDGE_NAMES = ("(z0 - zPV) / sqrt(sz0^2 + sPV^2)", "d0 / sd0", "|z0 - zPV| [mm]")


def stats(x: np.ndarray, names: tuple[str, ...]) -> dict:
    """Per-column mean, std, 1st/99th percentile, min, max."""
    return {
        n: {"mean": float(c.mean()), "std": float(c.std()),
            "p1": float(np.percentile(c, 1)), "p99": float(np.percentile(c, 99)),
            "min": float(c.min()), "max": float(c.max())}
        for n, c in zip(names, x.T)
    }  # fmt: skip


def feature_scales(n: int) -> dict:
    """Input statistics over the first ``n`` training graphs of shard 0."""
    idx = np.load(SHARD_IDX)[:n]
    tree = uproot.open(R16638)["PVFinderData"]
    et = ("track", "to", "pv")
    tr, pv, ed = [], [], []
    for ev in iterate_entries(
        tree, TRACK_BRANCHES + TRUTH_BRANCHES, idx, step_size=200
    ):
        g = build_graph_from_event(ev, 20, RESOLUTION_PRESETS["hllhc_alleta"])
        tr.append(g["track"].x.numpy())
        pv.append(g["pv"].x.numpy())
        ed.append(g[et].edge_attr.numpy())
    return {
        "events": len(tr),
        "track": stats(np.concatenate(tr), TRACK_NAMES),
        "pv_truth_training": stats(np.concatenate(pv), PV_NAMES),
        "edge": stats(np.concatenate(ed), EDGE_NAMES),
    }


def score_sums(n_events: int) -> dict:
    """Full edge-score statistics per track on PU200 test events."""
    meta = json.loads((INFER / "metadata.json").read_text())
    model = load_gnn(meta["gnn"]["v2e527"]["path"], torch.device("cpu"))
    with np.load(INFER / "chunk_0000.npz") as fz:
        z = {k: fz[k] for k in fz.files if k != "histograms"}
    sel = np.flatnonzero(z["mu"] >= 185)[:n_events]
    poff = z["peak_offsets"]
    tree = uproot.open(meta["root"])["PVFinderData"]
    tot, best, second, n05, n094, pv_pz, pv_ph = [], [], [], [], [], [], []
    for i, ev in zip(sel, iterate_entries(tree, list(FEATURES), z["entries"][sel], step_size=200)):  # fmt: skip
        f = [ak.to_numpy(ev[k]).astype(np.float32) for k in FEATURES]
        sl = slice(poff[i], poff[i + 1])
        pz, ph, ps = z["peak_z"][sl], z["peak_height"][sl], z["peak_sigma"][sl]
        g, ei = build_graph(f, pz, ph, ps, "knn", 20)
        with torch.no_grad():
            s = torch.sigmoid(model(g)).numpy()
        nt = len(f[1])
        k = ei.shape[1] // nt
        s2 = np.sort(s.reshape(nt, k), axis=1)[:, ::-1]
        tot.append(s2.sum(1))
        best.append(s2[:, 0])
        second.append(s2[:, 1])
        n05.append((s2 >= 0.5).sum(1))
        n094.append((s2 >= 0.94).sum(1))
        pv_pz.append(pz)
        pv_ph.append(ph)
    tot, best, second = map(np.concatenate, (tot, best, second))
    n05, n094 = np.concatenate(n05), np.concatenate(n094)
    q = [1, 5, 25, 50, 75, 95, 99]
    return {
        "events": len(sel),
        "tracks": len(tot),
        "sum_of_scores_percentiles": dict(
            zip(map(str, q), np.percentile(tot, q).tolist())
        ),
        "sum_of_scores_mean": float(tot.mean()),
        "frac_sum_gt_1.05": float((tot > 1.05).mean()),
        "frac_sum_lt_0.95": float((tot < 0.95).mean()),
        "best_score_median": float(np.median(best)),
        "second_score_percentiles": dict(
            zip(map(str, q), np.percentile(second, q).tolist())
        ),
        "frac_tracks_n_edges_ge_0.5": {
            str(m): float((n05 == m).mean()) for m in range(4)
        },
        "frac_tracks_n_edges_ge_0.94": {
            str(m): float((n094 == m).mean()) for m in range(4)
        },
        "pv_inference": stats(
            np.stack([np.concatenate(pv_pz), np.concatenate(pv_ph)], 1), PV_NAMES
        ),
    }


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-train", type=int, default=300)
    ap.add_argument("--n-test", type=int, default=100)
    a = ap.parse_args()
    torch.set_num_threads(2)
    res = {"features": feature_scales(a.n_train), "scores": score_sums(a.n_test)}
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "feature_scores.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
