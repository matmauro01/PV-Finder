"""EB G17: CPU time of the GNN v2 forward pass on k = 20 and on reduced graphs.

PU200 test events of the GNN v2 freeze inference (stored s8 peaks), graphs
built as in ``eb_gnn_reduced_k.py``. One thread; per event and arm the
median of ``--reps`` forward passes (graph construction timed separately).
The machine is shared, so absolute times are indicative; ratios are the
quantity of interest.

Usage (repo root, inside tmux):
    PYTHONPATH=src python -u scripts/eb_studies/eb_gnn_reduced_k_timing.py \\
        --out outputs/12_02_2026_output/eb_gnn_prov/A1/timing.json
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import awkward as ak
import numpy as np
import torch
import uproot

from gnn.data.event_selection import iterate_entries
from gnn.evaluation.chain_inference import FEATURES, load_gnn

sys.path.insert(0, str(Path(__file__).resolve().parent))
from eb_gnn_reduced_k import ARMS, build_graph  # noqa: E402

INFER = Path(__file__).resolve().parents[2] / "outputs/11_12_2026_output/gnn_v2_freeze/infer/test_s8"  # fmt: skip


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--events", type=int, default=30)
    ap.add_argument("--reps", type=int, default=3)
    a = ap.parse_args()
    torch.set_num_threads(1)
    meta = json.loads((INFER / "metadata.json").read_text())
    model = load_gnn(meta["gnn"]["v2e527"]["path"], torch.device("cpu"))
    with np.load(INFER / "chunk_0000.npz") as fz:
        z = {k: fz[k] for k in fz.files if k != "histograms"}
    sel = np.flatnonzero(z["mu"] >= 185)[: a.events]
    poff = z["peak_offsets"]
    tree = uproot.open(meta["root"])["PVFinderData"]
    fwd: dict[str, list[float]] = {k: [] for k in ARMS}
    build: dict[str, list[float]] = {k: [] for k in ARMS}
    for i, ev in zip(sel, iterate_entries(tree, list(FEATURES), z["entries"][sel], step_size=100)):  # fmt: skip
        f = [ak.to_numpy(ev[k]).astype(np.float32) for k in FEATURES]
        sl = slice(poff[i], poff[i + 1])
        for arm, (mode, n) in ARMS.items():
            t0 = time.perf_counter()
            g, _ = build_graph(f, z["peak_z"][sl], z["peak_height"][sl], z["peak_sigma"][sl], mode, n)  # fmt: skip
            build[arm].append(time.perf_counter() - t0)
            ts = []
            for _ in range(a.reps):
                t0 = time.perf_counter()
                with torch.no_grad():
                    model(g)
                ts.append(time.perf_counter() - t0)
            fwd[arm].append(float(np.median(ts)))
    res = {
        "events": len(sel), "threads": 1, "reps": a.reps,
        "forward_ms_median": {k: 1e3 * float(np.median(v)) for k, v in fwd.items()},
        "build_ms_median": {k: 1e3 * float(np.median(v)) for k, v in build.items()},
        "forward_ratio_to_k20": {
            k: float(np.median(v) / np.median(fwd["k20"])) for k, v in fwd.items()
        },
    }  # fmt: skip
    a.out.write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps(res, indent=1), flush=True)


if __name__ == "__main__":
    main()
