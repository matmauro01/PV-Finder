"""Is the 0.02 mm sigma_vtx-vtx gain made of extra split peaks?

sigma_vtx-vtx is fitted to the pair-dz distribution of all reconstructed peaks
and uses no truth, so split peaks (a second peak on an already matched truth
vertex) sit at small dz and could fill the dip. This script refits it for the
production model and for the 0.02 mm model at the fake-matched cuts of
Appendix D.3 (width 4 bins, matched integral), three ways:
  all peaks / without split peaks / without split and fake peaks,
using the production matcher (0.17 mm) for the peak labels.

Usage (repo root):
  PYTHONPATH=src python -u scripts/eb_studies/bins002_split_sigma.py \
    --ref <prod eval dir> --fine <bins002 eval dir> --matched <matched.json>
"""

from __future__ import annotations

import argparse
import json
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import bins002_matched as B  # noqa: E402  (also patches the loaders)

CV, F = B.CV, B.F


def labels(truth: np.ndarray, pred: np.ndarray) -> np.ndarray:
    """Production-matcher class of each peak, in the same bin units as F.full_counts."""
    if len(pred) == 0:
        return np.array([], dtype=object)
    if len(truth) == 0:
        return np.array(["fake"] * len(pred), dtype=object)
    w = F.MATCH_WINDOW_MM / F.BIN_WIDTH
    tb, pb = (truth - F.Z_MIN) / F.BIN_WIDTH, (pred - F.Z_MIN) / F.BIN_WIDTH
    *_, reco_cls = F.compare_res_reco(
        tb, pb, w * np.ones(len(pred)), debug=0, return_reco_cls=True
    )
    return np.asarray(reco_cls, dtype=object)


def sigmas(truth: list, preds: list) -> dict:
    cls = [labels(t, p) for t, p in zip(truth, preds)]
    out = {}
    for name, drop in (
        ("all", ()),
        ("no_split", ("split",)),
        ("no_split_no_fake", ("split", "fake")),
    ):
        z = [p[~np.isin(c, drop)] if len(p) else p for p, c in zip(preds, cls)]
        h, edges = F.event_hists(z)
        out[name] = 1e3 * float(F.fit_counts(edges, h.sum(0))[0])
    allc = np.concatenate(cls)
    out["n_split"] = int((allc == "split").sum())
    out["n_fake"] = int((allc == "fake").sum())
    return out


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", required=True, type=Path)
    ap.add_argument("--fine", required=True, type=Path)
    ap.add_argument("--matched", required=True, type=Path)
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    cut = json.loads(a.matched.read_text())["models"]["bins002"]["matched_to_ref_fp"]
    ref, fine = CV.load(a.ref), CV.load(a.fine)
    if not np.array_equal(ref["idx"], fine["idx"]):
        raise ValueError("events differ")
    n = len(ref["idx"])
    B._HIST = fine["hist"]
    with Pool(24) as pool:
        fine_pk = B.all_peaks(pool, n, cut["integral"], 0.0, cut["width_bins"])
    res = {
        "n_events": n,
        "cut": cut,
        "prod": sigmas(ref["truth"], ref["pvs"]),
        "bins002_matched": sigmas(ref["truth"], fine_pk),
    }
    fp = F.full_counts(ref["truth"], fine_pk)["fake"].mean()
    res["bins002_matched"]["fakes_per_event"] = float(fp)
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1))


if __name__ == "__main__":
    main()
