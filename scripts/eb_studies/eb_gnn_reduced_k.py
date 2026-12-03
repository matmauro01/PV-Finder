"""EB G17: the frozen GNN v2 on smaller candidate graphs, without retraining.

Takes the stored PV-Finder peaks of the GNN v2 freeze inference
(``gnn.evaluation.chain_inference`` output, s8 candidates) and rebuilds each
event's inference graph with fewer edges per track:

* ``k20``: the k = 20 nearest peaks in |dz| (the note's graph; a regression
  check against the stored scores);
* ``k10``, ``k6``: the k nearest in |dz|;
* ``s3``, ``s2``: the n nearest peaks below and the n nearest above the track
  z0 (fewer when a side has fewer peaks).

Node and edge features are those of ``create_inference_graph`` (track pT /
PT_SCALE, peak z and height, peak width in the significance). The GNN v2
epoch 527 runs on CPU and the top-1 edge per track is stored, so
``gnn.evaluation.chain_t_metrics --gnn <arm>`` replays any score cut on the
output as on the original inference.

Usage (repo root, inside tmux):
    PYTHONPATH=src python -u scripts/eb_studies/eb_gnn_reduced_k.py \\
        --infer outputs/11_12_2026_output/gnn_v2_freeze/infer/test_s8 \\
        --out outputs/12_02_2026_output/eb_gnn_prov/A1/infer_reduced --workers 4
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import awkward as ak
import numpy as np
import torch
import torch_geometric.transforms as T
import uproot
from torch_geometric.data import HeteroData

from gnn.data.event_selection import iterate_entries
from gnn.data.graph_construction import _compute_edge_attributes
from gnn.evaluation.chain_inference import FEATURES, best_edges, load_gnn, sha256
from pv_finder.utils.constants import PT_SCALE

GNN = "v2e527"
ARMS: dict[str, tuple[str, int]] = {
    "k20": ("knn", 20), "k10": ("knn", 10), "k6": ("knn", 6),
    "s3": ("side", 3), "s2": ("side", 2),
}  # fmt: skip
MU_RANGE = (185.0, 215.5)  # the freeze's PU200 bin


def neighbours(z0: np.ndarray, pz: np.ndarray, mode: str, n: int) -> list[np.ndarray]:
    """Per track, the sorted peak indices it is joined to."""
    dz = np.abs(z0[:, None] - pz[None, :])
    if mode == "knn":
        if n >= len(pz):
            return [np.arange(len(pz))] * len(z0)
        near = np.sort(np.argpartition(dz, n - 1, axis=1)[:, :n], axis=1)
        return list(near)
    order = np.argsort(pz, kind="stable")
    zs = pz[order]
    cut = np.searchsorted(zs, z0, side="left")  # peaks at index >= cut are >= z0
    out = []
    for c in cut:
        lo, hi = max(0, c - n), min(len(zs), c + n)
        out.append(np.sort(order[lo:hi]))
    return out


def build_graph(
    f: list[np.ndarray], pz: np.ndarray, ph: np.ndarray, ps: np.ndarray, mode: str, n: int
) -> tuple[HeteroData, np.ndarray]:  # fmt: skip
    """Inference graph as ``create_inference_graph`` builds it, with chosen edges."""
    d0, z0, ed0, ez0 = f[0], f[1], f[2], f[3]
    stack = np.stack(f, axis=1)
    stack[:, 7] = f[7] / PT_SCALE
    nb = neighbours(z0, pz, mode, n)
    src = np.repeat(np.arange(len(z0)), [len(x) for x in nb])
    dst = np.concatenate(nb) if nb else np.zeros(0, np.int64)
    lsig, hsig, adz = _compute_edge_attributes(z0, d0, ez0, ed0, pz, ps, src, dst)
    data = HeteroData()
    data["track"].x = torch.from_numpy(stack).float()
    data["pv"].x = torch.from_numpy(np.stack((pz, ph)).T)
    ei = np.stack([src, dst])
    data[("track", "to", "pv")].edge_index = torch.from_numpy(ei).long()
    data[("track", "to", "pv")].edge_attr = torch.from_numpy(
        np.stack([lsig, hsig, adz], axis=1)
    ).float()
    return T.ToUndirected()(data), ei


def process(path: str, root: str, ckpt: str, out_dir: str) -> str | None:
    """One inference chunk: PU200 events only, every arm (None: no PU200 event)."""
    out = Path(out_dir) / Path(path).name
    if out.exists():
        return str(out)
    torch.set_num_threads(2)
    model = load_gnn(ckpt, torch.device("cpu"))
    with np.load(path) as fz:
        z = {k: fz[k] for k in fz.files if k != "histograms"}
    sel = np.flatnonzero((z["mu"] >= MU_RANGE[0]) & (z["mu"] < MU_RANGE[1]))
    if len(sel) == 0:
        return None
    toff, poff = z["track_offsets"], z["peak_offsets"]
    tree = uproot.open(root)["PVFinderData"]
    events = list(
        iterate_entries(tree, list(FEATURES), z["entries"][sel], step_size=500)
    )
    res: dict[str, list] = {k: [] for k in ("pz", "ph", "ps", "nt")}
    tg: dict[str, list] = {a: [] for a in ARMS}
    sc: dict[str, list] = {a: [] for a in ARMS}
    nedge: dict[str, int] = dict.fromkeys(ARMS, 0)
    for i, ev in zip(sel, events):
        f = [ak.to_numpy(ev[k]).astype(np.float32) for k in FEATURES]
        nt = len(f[1])
        if nt != z["n_tracks"][i]:
            raise ValueError(f"{path}: track count differs at {z['entries'][i]}")
        sl = slice(poff[i], poff[i + 1])
        pz, ph, ps = z["peak_z"][sl], z["peak_height"][sl], z["peak_sigma"][sl]
        for a, (mode, n) in ARMS.items():
            g, ei = build_graph(f, pz, ph, ps, mode, n)
            with torch.no_grad():
                s = torch.sigmoid(model(g)).numpy()
            t, b = best_edges(s, ei, nt)
            tg[a].append(t)
            sc[a].append(b)
            nedge[a] += ei.shape[1]
        res["pz"].append(pz)
        res["ph"].append(ph)
        res["ps"].append(ps)
        res["nt"].append(nt)
        ref = z[f"scores_{GNN}"][toff[i] : toff[i + 1]]
        if np.abs(sc["k20"][-1] - ref).max() > 1e-3:
            raise ValueError(f"{path}: k20 scores differ from the stored inference")
    o = {
        "entries": z["entries"][sel], "mu": z["mu"][sel],
        "n_tracks": np.array(res["nt"], np.int64),
        "track_offsets": np.r_[0, np.cumsum(res["nt"])].astype(np.int64),
        "peak_offsets": np.r_[0, np.cumsum([len(x) for x in res["pz"]])].astype(np.int64),
        "peak_z": np.concatenate(res["pz"]), "peak_height": np.concatenate(res["ph"]),
        "peak_sigma": np.concatenate(res["ps"]),
        "n_edges": np.array([nedge[a] for a in ARMS], np.int64),
        "stored_targets_k20": np.concatenate(
            [z[f"targets_{GNN}"][toff[i] : toff[i + 1]] for i in sel]
        ),
    }  # fmt: skip
    for a in ARMS:
        o[f"targets_{a}"] = np.concatenate(tg[a])
        o[f"scores_{a}"] = np.concatenate(sc[a])
    tmp = out.with_suffix(".tmp.npz")
    np.savez_compressed(tmp, **o)
    tmp.replace(out)
    return str(out)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--infer", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-chunks", type=int, default=0)
    a = ap.parse_args()
    meta = json.loads((a.infer / "metadata.json").read_text())
    ckpt = meta["gnn"][GNN]["path"]
    if sha256(Path(ckpt)) != meta["gnn"][GNN]["sha256"]:
        raise RuntimeError("checkpoint differs from the freeze inference")
    paths = sorted(str(p) for p in a.infer.glob("chunk_*.npz") if ".tmp" not in p.name)
    if a.max_chunks:
        paths = paths[: a.max_chunks]
    a.out.mkdir(parents=True, exist_ok=True)
    t0 = time.monotonic()
    with ProcessPoolExecutor(a.workers) as ex:
        futs = [ex.submit(process, p, meta["root"], ckpt, str(a.out)) for p in paths]
        done = [p for p in (f.result() for f in futs) if p is not None]
    n_ev, edges = 0, np.zeros(len(ARMS), np.int64)
    agree = 0
    n_trk = 0
    for p in done:
        with np.load(p) as f:
            n_ev += len(f["entries"])
            edges += f["n_edges"]
            agree += int((f["targets_k20"] == f["stored_targets_k20"]).sum())
            n_trk += len(f["targets_k20"])
    new = {
        **{k: meta[k] for k in ("root", "knn", "pt_scale", "density", "gnn")},
        "source_infer": str(a.infer), "arms": ARMS, "mu_range": MU_RANGE,
        "n_entries": n_ev, "edges_per_arm": dict(zip(ARMS, edges.tolist())),
        "k20_top1_agreement_with_stored": agree / max(n_trk, 1),
        "runtime_s": time.monotonic() - t0,
    }  # fmt: skip
    (a.out / "metadata.json").write_text(json.dumps(new, indent=2) + "\n")
    (a.out / "DONE").write_text(time.strftime("%Y-%m-%dT%H:%M:%SZ\n", time.gmtime()))
    print(json.dumps(new, indent=1), flush=True)


if __name__ == "__main__":
    main()
