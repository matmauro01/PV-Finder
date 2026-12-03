"""EB G17: chain metrics of the frozen GNN v2 on reduced graphs, paired against k = 20.

Reads the ``chain_t_metrics`` outputs of each arm of ``eb_gnn_reduced_k.py``
(same PU200 events, same peaks) and tabulates, per t, the note's headline
quantities (vertices with >= 2 assigned tracks): Clean/truth, Fake/reco,
Split/reco, Merged/reco, track efficiency and purity, HS selection. Errors and
differences to the k = 20 arm use one shared event bootstrap (paired).

Usage:
    PYTHONPATH=src python -u scripts/eb_studies/eb_gnn_reduced_k_compare.py \\
        --metrics outputs/12_02_2026_output/eb_gnn_prov/A1/metrics_reduced
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from gnn.evaluation.chain_t_summary import RATIOS, _field, boot_weights, load

ARMS = ("k20", "k10", "k6", "s3", "s2")
QUANT = (
    "clean_per_truth", "fake_per_reco", "split_per_reco", "merged_per_reco",
    "trk_eff", "trk_pur", "assigned_frac",
)  # fmt: skip


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--metrics", required=True, type=Path)
    ap.add_argument("--n-boot", type=int, default=200)
    a = ap.parse_args()
    recs = {arm: load(a.metrics / f"{arm}.npz") for arm in ARMS}
    ref = recs["k20"]
    for arm, r in recs.items():
        if not np.array_equal(r.ev("entry"), ref.ev("entry")):
            raise ValueError(f"{arm}: events differ from k20")
    n = len(ref.events)
    w = boot_weights(n, a.n_boot, 20261202)
    t_grid = ref.meta["t_grid"]
    out: dict = {"n_events": n, "mean_mu": float(ref.ev("mu").mean()), "t": {}}
    lines = [f"PU200 (185-215), {n} events, vertices with >= 2 assigned tracks", ""]
    for j, t in enumerate(t_grid):
        tab: dict = {}
        for q in QUANT:
            num, den = RATIOS[q]
            reps_ref = None
            for arm, r in recs.items():
                x, y = _field(r, num, 1)[:, j], _field(r, den, 1)[:, j]
                reps = (w @ x) / (w @ y)
                if reps_ref is None:
                    reps_ref = reps
                tab.setdefault(q, {})[arm] = {
                    "value": float(x.sum() / y.sum()),
                    "err": float(reps.std(ddof=1)),
                    "diff_err": float((reps - reps_ref).std(ddof=1)),
                }
        si = ref.meta["sel_fields"].index("reco_sel")
        has = ref.ev("has_hs") > 0
        base = None
        for arm, r in recs.items():
            s = r.sel[has, j, si].astype(np.float64)
            reps = (w[:, has] @ s) / w[:, has].sum(1)
            base = reps if base is None else base
            tab.setdefault("hs_selection", {})[arm] = {
                "value": float(s.mean()), "err": float(reps.std(ddof=1)),
                "diff_err": float((reps - base).std(ddof=1)),
            }  # fmt: skip
        out["t"][str(t)] = tab
        lines.append(f"t = {t}")
        lines.append("| quantity [%] | " + " | ".join(ARMS) + " |")
        lines.append("|---|" + "---:|" * len(ARMS))
        for q, v in tab.items():
            cells = [f"{100 * v['k20']['value']:.2f} ± {100 * v['k20']['err']:.2f}"]
            for arm in ARMS[1:]:
                d = v[arm]["value"] - v["k20"]["value"]
                cells.append(
                    f"{100 * v[arm]['value']:.2f} ({100 * d:+.2f} ± {100 * v[arm]['diff_err']:.2f})"
                )
            lines.append(f"| {q} | " + " | ".join(cells) + " |")
        lines.append("")
    a.metrics.joinpath("compare.json").write_text(json.dumps(out, indent=2) + "\n")
    a.metrics.joinpath("compare.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines), flush=True)


if __name__ == "__main__":
    main()
