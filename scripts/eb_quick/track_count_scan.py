"""Full scan of real tracks per 40 mm interval in the PU200 inputs (EB G1, K8).

Training HDF5 files: ``tracks`` is (N, 7, 1536) float32, padding = -999999.
A track slot is real when its z0 (channel 1) is not the padding value. For
each row we also check that the padding is a suffix (real slots first) and
that every channel agrees on the count.

Evaluation files (r16443, r16638) have no HDF5: the evaluation builds the
intervals from the ROOT ``RecoTrack_z0`` (12 x 40 mm in [-240, 240) mm, no
truncation), so the same histogram is made here from the ROOT file.

Run (repo root, venv, inside tmux):
    PYTHONPATH=src python -u scripts/eb_quick/track_count_scan.py --workers 12 \
        --out outputs/12_02_2026_output/eb_quick/track_count
"""

from __future__ import annotations

import argparse
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import h5py
import numpy as np
import uproot
import yaml

PAD = -999999.0
N_SLOTS = 1536
N_SUB = 12
Z_MIN, WIDTH = -240.0, 40.0
CONFIG = "configs/vertex_finding/config_hllhc_alleta_v6_small_s8.yml"
ROOT_DIR = "data/run4_all_etas/Run4_MC21_ITk_LatestJuly2026"
EVAL_TAGS = ("r16443", "r16638")
BLOCK = 120 * 50  # rows per task, a multiple of the HDF5 chunk (120)


def count_block(args: tuple[str, int, int]) -> tuple[int, np.ndarray, int, int]:
    """Real-track count per row for rows [lo, hi) of one file.

    Returns (lo, counts, n_rows_not_suffix, n_rows_channel_mismatch).
    """
    path, lo, hi = args
    with h5py.File(path, "r") as f:
        x = f["tracks"][lo:hi]
    real = x != PAD
    n = real[:, 1, :].sum(axis=1)
    # padding is a suffix iff the real slots are exactly the first n slots
    first_n = np.arange(N_SLOTS)[None, :] < n[:, None]
    not_suffix = int((real[:, 1, :] != first_n).any(axis=1).sum())
    mismatch = int((real.sum(axis=2) != n[:, None]).any(axis=1).sum())
    return lo, n.astype(np.uint16), not_suffix, mismatch


def scan_h5(path: str, workers: int) -> dict:
    """Counts per row for one HDF5 file, in parallel over row blocks."""
    with h5py.File(path, "r") as f:
        n_rows, n_feat, n_slots = f["tracks"].shape
        n_events = int(f.attrs["n_events"])
    if (n_feat, n_slots) != (7, N_SLOTS) or n_rows != N_SUB * n_events:
        raise ValueError(f"{path}: unexpected shape {(n_rows, n_feat, n_slots)}")
    tasks = [(path, lo, min(lo + BLOCK, n_rows)) for lo in range(0, n_rows, BLOCK)]
    counts = np.zeros(n_rows, np.uint16)
    bad_suffix = bad_chan = 0
    t0 = time.time()
    with ProcessPoolExecutor(workers) as ex:
        for k, (lo, n, ns, nm) in enumerate(ex.map(count_block, tasks)):
            counts[lo : lo + len(n)] = n
            bad_suffix += ns
            bad_chan += nm
            if k % 200 == 0:
                print(f"  {Path(path).name}: {k + 1}/{len(tasks)} blocks, {time.time() - t0:.0f} s", flush=True)  # fmt: skip
    return {"counts": counts, "not_suffix": bad_suffix, "chan_mismatch": bad_chan}


def scan_root(path: str) -> dict:
    """Counts per 40 mm interval from the ROOT z0, as the evaluation builds them."""
    tree = uproot.open(path)["PVFinderData"]
    edges = Z_MIN + WIDTH * np.arange(N_SUB + 1)
    counts, mus, n_out = [], [], 0
    for batch in tree.iterate(["RecoTrack_z0", "ActualNumOfInt"], step_size=5000, library="np"):  # fmt: skip
        for z0, mu in zip(batch["RecoTrack_z0"], batch["ActualNumOfInt"]):
            z0 = np.asarray(z0, np.float64)
            h, _ = np.histogram(z0, bins=edges)
            # np.histogram closes the last bin; the evaluation uses z < 240
            h[-1] -= int((z0 == edges[-1]).sum())
            n_out += int(((z0 < edges[0]) | (z0 >= edges[-1])).sum())
            counts.append(h)
            mus.append(float(mu))
    return {"counts": np.asarray(counts, np.uint16).reshape(-1), "mu": np.asarray(mus), "n_outside": n_out}  # fmt: skip


def summarise(counts: np.ndarray) -> dict:
    """Max, quantiles, mean of a per-interval count array, and per-event sums."""
    per_ev = counts.reshape(-1, N_SUB).sum(axis=1)
    q = [50, 90, 99, 99.9, 99.99]
    return {
        "n_intervals": int(counts.size),
        "n_events": int(per_ev.size),
        "max_per_interval": int(counts.max()),
        "mean_per_interval": float(counts.mean()),
        "quantiles_per_interval": {str(p): float(np.percentile(counts, p)) for p in q},
        "n_at_1536": int((counts >= N_SLOTS).sum()),
        "n_above_1024": int((counts > 1024).sum()),
        "n_above_1000": int((counts > 1000).sum()),
        "mean_per_event": float(per_ev.mean()),
        "max_per_event": int(per_ev.max()),
        "min_per_event": int(per_ev.min()),
        "quantiles_per_event": {str(p): float(np.percentile(per_ev, p)) for p in q},
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--workers", type=int, default=12)
    ap.add_argument("--out", required=True)
    ap.add_argument("--only", default=None, help="substring: scan only matching files")
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    with open(CONFIG) as f:
        train_files = list(yaml.safe_load(f)["data_file"])
    result: dict = {"config": CONFIG, "pad_value": PAD, "n_slots": N_SLOTS, "files": {}}
    for path in train_files:
        name = Path(path).stem
        if args.only and args.only not in name:
            continue
        print(f"scanning {name}", flush=True)
        r = scan_h5(path, args.workers)
        np.save(out / f"counts_{name}.npy", r["counts"])
        s = summarise(r["counts"])
        s.update(kind="train_h5", path=path, not_suffix_rows=r["not_suffix"], channel_mismatch_rows=r["chan_mismatch"])  # fmt: skip
        result["files"][name] = s
        print(json.dumps(s), flush=True)
    for tag in EVAL_TAGS:
        name = f"ATLAS_PVFinderData_601229_e8481_s4494_{tag}_PU200"
        if args.only and args.only not in name:
            continue
        print(f"scanning {name} (ROOT)", flush=True)
        r = scan_root(f"{ROOT_DIR}/{name}.root")
        np.save(out / f"counts_{name}.npy", r["counts"])
        np.save(out / f"mu_{name}.npy", r["mu"])
        s = summarise(r["counts"])
        pu = np.repeat((r["mu"] >= 185) & (r["mu"] <= 215), N_SUB)
        s.update(kind="eval_root", n_tracks_outside_range=r["n_outside"], pu200=summarise(r["counts"][pu]))  # fmt: skip
        result["files"][name] = s
        print(json.dumps(s), flush=True)
    suffix = f"_{args.only}" if args.only else ""
    with open(out / f"summary{suffix}.json", "w") as f:
        json.dump(result, f, indent=1)


if __name__ == "__main__":
    main()
