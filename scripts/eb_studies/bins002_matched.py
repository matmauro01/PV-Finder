"""Compare the 0.02 mm variant with production at a matched fake rate.

The saved bins002 evaluation ran its peak finder with the production cuts
scaled to the same physical sizes (integral 0.372, width 6, centroid +-6), so
it sits at a higher fake rate than production. This script re-runs only the
peak finding on its saved 24,000-bin histograms (no inference):

  1. replays the saved setting and requires the saved peak positions to be
     reproduced in every event;
  2. bisects the integral cut until the mean fakes per event equal those of
     the reference (production) on the same events;
  3. writes a ``--matched`` JSON and runs ``compare_variants.py`` with it, so
     the matched arm gets every metric with the same paired bootstrap.

Usage (repo root):
  PYTHONPATH=src python -u scripts/eb_studies/bins002_matched.py --tag r16638 \
    --root <root file> --ref prod=<dir> --fine bins002=<dir> --out <dir>
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import compare_variants as CV  # noqa: E402  (patches F.load / F.check_replay)

F = CV.F
from efficiency_res_optimized_atlas import pv_locations_updated_res  # noqa: E402

PEAK_THRESHOLD, WIDTH, CENTROID, FACTOR = 0.01, 6, 6, 2
_orig_peaks = F.peaks
_HIST: list[np.ndarray] = []
SCAN_WIDTH = WIDTH  # width cut used for the matched arm (--width)


def fine_positions(
    hist: np.ndarray, integral: float, height: float, width: int = WIDTH
) -> np.ndarray:
    """Peak positions [mm] on the 0.02 mm grid (same conversion as eval_variant)."""
    p, *_ = pv_locations_updated_res(
        hist, PEAK_THRESHOLD, integral, width, height, CENTROID
    )
    p = np.asarray(p)
    # same arithmetic and dtype as eval_variant.patch_for_bins
    return ((p + 240.0) / FACTOR - 240.0).astype(p.dtype)


def _worker(args: tuple[int, float, float, int]) -> np.ndarray:
    k, integral, height, width = args
    return fine_positions(_HIST[k], integral, height, width)


def all_peaks(
    pool: Pool, n: int, integral: float, height: float = 0.0, width: int = WIDTH
) -> list:
    jobs = [(k, integral, height, width) for k in range(n)]
    return pool.map(_worker, jobs, chunksize=16)


def patched_peaks(run: dict, k: int, integral: float, height: float) -> np.ndarray:
    if run["hist"] is not None and len(run["hist"][k]) == 24000:
        return fine_positions(run["hist"][k], integral, height, SCAN_WIDTH)
    return _orig_peaks(run, k, integral, height)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--tag", required=True)
    ap.add_argument("--root", required=True)
    ap.add_argument("--ref", required=True, help="name=dir of the reference")
    ap.add_argument("--fine", required=True, help="name=dir of the 0.02 mm run")
    ap.add_argument("--extra", action="append", default=[], help="name=dir")
    ap.add_argument(
        "--width", type=int, default=WIDTH, help="width cut [bins] to scan at"
    )
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    rname, rdir = a.ref.split("=", 1)
    fname, fdir = a.fine.split("=", 1)
    ref, fine = CV.load(Path(rdir)), CV.load(Path(fdir))
    if not np.array_equal(ref["idx"], fine["idx"]):
        raise ValueError("events differ")
    truth, n = ref["truth"], len(ref["idx"])
    ref_fp = F.full_counts(truth, ref["pvs"])["fake"].mean()

    global _HIST, SCAN_WIDTH
    _HIST, SCAN_WIDTH = fine["hist"], a.width
    with Pool(24) as pool:
        p0 = all_peaks(pool, n, fine["integral"], fine["min_height"])
        for k in range(n):
            if not np.array_equal(p0[k], fine["pvs"][k]):
                raise RuntimeError(f"replay differs from saved peaks in event {k}")
        print(f"[{a.tag}] {fname}: replay at integral {fine['integral']} "
              f"reproduces the saved peaks in all {n} events")  # fmt: skip

        def fp(integral: float) -> float:
            pk = all_peaks(pool, n, integral, 0.0, a.width)
            return F.full_counts(truth, pk)["fake"].mean()

        lo, hi = fine["integral"], 3.0 * fine["integral"]
        f_lo, f_hi = fp(lo), fp(hi)
        print(
            f"  width {a.width}: ref FP {ref_fp:.3f}; {fname} FP {f_lo:.3f} at {lo}, "
            f"{f_hi:.3f} at {hi}"
        )
        if not f_hi < ref_fp < f_lo:
            raise RuntimeError("reference fake rate not bracketed")
        for _ in range(12):
            mid = 0.5 * (lo + hi)
            f_mid = fp(mid)
            print(f"  integral {mid:.4f}: FP {f_mid:.3f}")
            lo, hi = (mid, hi) if f_mid > ref_fp else (lo, mid)
        best = 0.5 * (lo + hi)

    matched = {"models": {fname: {"matched_to_ref_fp": {
        "integral": best, "min_height": 0.0, "width_bins": a.width,
        "ref_fp": float(ref_fp)}}}}  # fmt: skip
    mpath = a.out / "matched.json"
    mpath.write_text(json.dumps(matched, indent=1))
    print(f"[{a.tag}] matched integral {best:.4f} -> {mpath}")

    F.peaks = patched_peaks
    sys.argv = ["compare", "--tag", a.tag, "--root", a.root, "--ref", rname,
                "--model", a.ref, "--model", a.fine, *sum((["--model", e] for e in a.extra), []),
                "--matched", str(mpath), "--out", str(a.out)]  # fmt: skip
    F.main()


if __name__ == "__main__":
    main()
