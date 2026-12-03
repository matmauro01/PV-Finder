"""EB G17: re-chosen score cut for the frozen GNN v2 on reduced graphs.

For each arm of ``eb_gnn_reduced_k.py`` the score cut t is chosen on the GNN
validation (t-scan) set as the one with the highest PU200 Clean/truth
(vertices with >= 2 assigned tracks), then quoted on the test set (r16443
entries 0-24,999, PU200 bin) with paired bootstrap differences to the k = 20
arm at the note's t = 0.94. Inputs are the ``chain_t_metrics`` outputs
``<set>_<arm>.npz`` (``--no-hs``, default t grid).

Usage:
    PYTHONPATH=src python -u scripts/eb_studies/eb_gnn_reduced_k_tscan.py \\
        --dir outputs/12_02_2026_output/eb_gnn_prov/A1/tscan_reduced
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from gnn.evaluation.chain_t_summary import RATIOS, _field, boot_weights, load

ARMS = ("k20", "k10", "k6", "s3", "s2")
QUANT = ("clean_per_truth", "merged_per_reco", "split_per_reco", "fake_per_reco",
         "trk_eff", "trk_pur", "assigned_frac")  # fmt: skip
NOTE_T = 0.94
PU200 = (185.0, 215.5)


def pu200_reps(
    rec, q: str, w: np.ndarray, mask: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:  # noqa: ANN001
    """(value per t, bootstrap replicas per t) of one ratio on the PU200 events."""
    num, den = RATIOS[q]
    x, y = _field(rec, num, 1)[mask, :-1], _field(rec, den, 1)[mask, :-1]
    return x.sum(0) / y.sum(0), (w @ x) / (w @ y)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True, type=Path)
    a = ap.parse_args()
    out: dict = {"rule": "max PU200 Clean/truth (>= 2 tracks) on the validation set"}
    lines = ["| arm | t (val) | " + " | ".join(QUANT) + " |", "|---|---:|" + "---:|" * len(QUANT)]  # fmt: skip
    test = {arm: load(a.dir / f"test_{arm}.npz") for arm in ARMS}
    ref = test["k20"]
    mask_t = (ref.ev("mu") >= PU200[0]) & (ref.ev("mu") < PU200[1])
    w = boot_weights(int(mask_t.sum()), 200, 20261202)
    t_grid = list(ref.meta["t_grid"])
    j_note = t_grid.index(NOTE_T)
    base = {q: pu200_reps(ref, q, w, mask_t) for q in QUANT}
    for arm in ARMS:
        val = load(a.dir / f"val_{arm}.npz")
        mv = (val.ev("mu") >= PU200[0]) & (val.ev("mu") < PU200[1])
        if list(val.meta["t_grid"]) != t_grid:
            raise ValueError("t grids differ")
        cv, _ = pu200_reps(
            val, "clean_per_truth", boot_weights(int(mv.sum()), 2, 1), mv
        )
        j = int(np.argmax(cv))
        rec = test[arm]
        if not np.array_equal(rec.ev("entry"), ref.ev("entry")):
            raise ValueError(f"{arm}: test events differ from k20")
        row: dict = {"t_val": t_grid[j], "val_pu200_events": int(mv.sum()),
                     "val_clean_per_truth_by_t": dict(zip(map(str, t_grid), cv.tolist()))}  # fmt: skip
        cells = []
        for q in QUANT:
            v, reps = pu200_reps(rec, q, w, mask_t)
            bv, breps = base[q]
            d = v[j] - bv[j_note]
            de = (reps[:, j] - breps[:, j_note]).std(ddof=1)
            row[q] = {"value": float(v[j]), "diff_vs_k20_t094": float(d), "diff_err": float(de)}  # fmt: skip
            cells.append(f"{100 * v[j]:.2f} ({100 * d:+.2f} ± {100 * de:.2f})")
        out[arm] = row
        lines.append(f"| {arm} | {t_grid[j]:g} | " + " | ".join(cells) + " |")
    head = [
        f"Test PU200 ({int(mask_t.sum())} events), >= 2 assigned tracks; t chosen on validation.",
        f"In brackets: difference to k20 at the note's t = {NOTE_T} (paired bootstrap).",
        "",
    ]
    (a.dir / "tscan_summary.json").write_text(json.dumps(out, indent=2) + "\n")
    (a.dir / "tscan_summary.md").write_text("\n".join(head + lines) + "\n")
    print("\n".join(head + lines), flush=True)


if __name__ == "__main__":
    main()
