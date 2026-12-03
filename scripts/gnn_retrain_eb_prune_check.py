"""Check that pruning k = 20 chain graphs to k = 6 equals a real k = 6 build.

For the first ``--n`` events of a stored k = 20 shard, the event is rebuilt from
ROOT with ``gnn.data.chain_training_graphs.build_event`` (same density model,
the shard's own peak cuts, ``KNN`` set to 6) and compared with
``knn_prune.prune_knn(stored, 6)``: peaks, edge index, edge attributes and
labels. Also compares the stored graph with a k = 20 rebuild, so that any
difference coming from the peak finding itself (GPU nondeterminism) is seen
separately.

    PYTHONPATH=src python -u scripts/gnn_retrain_eb_prune_check.py \\
        --shard data/.../r16443_train_shard_00.pt --n 30 -d 2 --out <json>
"""

from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch
import uproot

import gnn.data.chain_training_graphs as ctg
from gnn.data.event_selection import iterate_entries
from gnn.data.knn_prune import E_KEY, prune_knn
from gnn.data.pu200_chain_graphs import build_pvf_model
from pv_finder.utils.working_points import HLLHC

REPO = Path(__file__).resolve().parents[1]


def compare(a, b) -> dict:  # noqa: ANN001
    """Differences between two graphs of the same event."""
    ea, eb = a[E_KEY], b[E_KEY]
    same_pv = torch.equal(a["pv"].x, b["pv"].x)
    same_ei = torch.equal(ea.edge_index, eb.edge_index)
    out = {
        "same_peaks": same_pv,
        "same_edge_index": same_ei,
        "n_edges": [int(ea.edge_index.shape[1]), int(eb.edge_index.shape[1])],
        "n_pos": [float(ea.y.sum()), float(eb.y.sum())],
    }
    if same_ei:
        out["max_attr_diff"] = float((ea.edge_attr - eb.edge_attr).abs().max())
        out["same_y"] = torch.equal(ea.y, eb.y)
    return out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--shard", required=True, type=Path)
    ap.add_argument("--n", type=int, default=30)
    ap.add_argument("-d", "--device", type=int, default=0)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    torch.set_num_threads(2)
    meta = json.loads(a.shard.with_suffix(".json").read_text())
    stored = torch.load(a.shard, weights_only=False)[: a.n]
    entries = np.array([int(g.entry) for g in stored])
    device = torch.device(f"cuda:{a.device}")
    dm = ctg.DENSITY[meta["density"]]
    if meta["checkpoint"] != dm.checkpoint:
        raise RuntimeError("density checkpoint differs from the shard's")
    peaks = replace(dm.peaks, **meta["peaks"])
    pvf = build_pvf_model(str(REPO / dm.checkpoint), device, dm.unet_channels,
                          dm.latent_channels, list(dm.hidden))  # fmt: skip
    tree = uproot.open(meta["root"])["PVFinderData"]
    branches = [*ctg.FEATURES, *ctg.TRUTH, "ActualNumOfInt"]
    if meta.get("thin_seed") is not None:
        raise RuntimeError("thinned shards cannot be rebuilt event by event")
    rows = []
    for g, ev in zip(stored, iterate_entries(tree, branches, entries, step_size=500)):
        ctg.KNN = 20
        r20 = ctg.build_event(ev, pvf, peaks, device, HLLHC.match_window_mm)[0]
        ctg.KNN = 6
        r6 = ctg.build_event(ev, pvf, peaks, device, HLLHC.match_window_mm)[0]
        rows.append({"entry": int(g.entry), "k20_rebuild_vs_stored": compare(r20, g),
                     "k6_rebuild_vs_pruned": compare(r6, prune_knn(g, 6))})  # fmt: skip
    k6 = [r["k6_rebuild_vs_pruned"] for r in rows]
    k20 = [r["k20_rebuild_vs_stored"] for r in rows]
    summary = {
        "shard": str(a.shard), "n_events": len(rows),
        "k20_identical_events": sum(x["same_peaks"] and x["same_edge_index"] and x.get("same_y", False) for x in k20),
        "k6_identical_events": sum(x["same_peaks"] and x["same_edge_index"] and x.get("same_y", False) for x in k6),
        "k6_max_attr_diff": max((x.get("max_attr_diff", np.inf) for x in k6), default=None),
        "k6_edges": int(sum(x["n_edges"][0] for x in k6)),
        "k6_positive_edges_rebuild": sum(x["n_pos"][0] for x in k6),
        "k6_positive_edges_pruned": sum(x["n_pos"][1] for x in k6),
    }  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"summary": summary, "events": rows}, indent=1) + "\n")
    print(json.dumps(summary, indent=1), flush=True)


if __name__ == "__main__":
    main()
