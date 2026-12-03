#!/usr/bin/env python3
"""Markdown summary of the EB GNN retrain comparisons (scripts/run_gnn_retrain_eb_eval.sh).

Reads every ``<run>_vs_<ref>_t<ref_t>_<match>.json`` written by
``gnn_v3_matched_vs_v2.py`` in ``--matched`` and the CPU timing JSON, and writes
``--out`` (markdown): per comparison the new model's cut t*, the counts of
(metric, mu bin) pairs better / worse beyond 1 and 2 sigma, the worse-beyond-2-sigma
pairs, and the PU200, inclusive and mu 0-10 values of every metric with the paired
difference (the worst 12 pairs are listed).

    python scripts/gnn_retrain_eb_summary.py --matched .../eval/matched \\
        --timing .../eval/cpu_timing.json --out .../eval/summary_eb.md
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

BINS = ("PU200 (185-215)", "inclusive", "0-10")
LABELS = {
    "clean_per_truth": "Clean/truth", "clean_per_reco": "Clean/reco",
    "merged_per_event": "Merged/evt", "split_per_event": "Split/evt",
    "fake_per_event": "Fake/evt", "trk_eff": "Track eff", "trk_pur": "Track pur",
    "trk_f1": "Track F1", "hs_sel": "HS sel", "hs_clean": "Clean HS",
    "hs_purity": "HS purity", "hs_track_frac": "HS trk on HS vtx", "hs_res": "HS res [um]",
}  # fmt: skip
PCT = {"trk_eff", "trk_pur", "trk_f1", "hs_sel", "hs_clean", "hs_purity", "hs_track_frac",
       "clean_per_truth", "clean_per_reco"}  # fmt: skip


def fmt(key: str, x: float) -> str:
    """Percent for fractions, plain otherwise."""
    return f"{100 * x:.2f}" if key in PCT else f"{x:.3f}"


def section(path: Path) -> list[str]:
    """Markdown lines for one comparison JSON."""
    d = json.loads(path.read_text())
    v = d["verdicts"]
    ref, new = Path(d["ref"]).stem, Path(d["new"]).stem
    lines = [
        f"### {new} vs {ref} (ref t = {d['ref_t']:g}, match {d['match']}, {new} t* = {d['new_t']:.3f})",
        "",
        f"Pairs better {v['better']}, worse {v['worse']}, worse > 1 sigma {v['worse_1sig']}, "
        f"worse > 2 sigma {v['worse_2sig']}, better > 2 sigma {v['better_2sig']}.",
    ]  # fmt: skip
    bad = sorted((p for p in v["pairs"] if p[2] < -2), key=lambda p: p[2])
    if bad:
        more = f" (and {len(bad) - 12} more)" if len(bad) > 12 else ""
        lines.append("Worst pairs beyond 2 sigma: " + ", ".join(f"{k} ({b}, {z})" for k, b, z in bad[:12]) + more + ".")  # fmt: skip
    lines += ["", f"| metric | {' | '.join(f'{ref} / {new} / diff ± err ({b})' for b in BINS)} |",
              "|---|" + "---:|" * len(BINS)]  # fmt: skip
    for key, lab in LABELS.items():
        cells = []
        for b in BINS:
            r = d["bins"][b]["rows"][key]
            s = 100.0 if key in PCT else 1.0
            cells.append(f"{fmt(key, r['ref'])} / {fmt(key, r['new'])} / "
                         f"{s * r['diff']:+.2f} ± {s * r['diff_err']:.2f}")  # fmt: skip
        lines.append(f"| {lab} | {' | '.join(cells)} |")
    return lines + [""]


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--matched", required=True, type=Path)
    ap.add_argument("--timing", type=Path)
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    lines = ["# EB GNN retrains: paired comparisons (validation events)", ""]
    if a.timing and a.timing.exists():
        t = json.loads(a.timing.read_text())
        lines += ["## CPU forward time per PU200 event (1 thread)", "",
                  f"{t['n_events']} events x {t['passes']} passes, mean mu {t['mean_mu']:.0f}, "
                  f"reference {t['reference']}, load average {t['loadavg_start'][0]:.0f} -> {t['loadavg_end'][0]:.0f}.",
                  "", "| model | params | k | edges/evt | median ms | 16-84% ms | ratio to ref (16-84%) |",
                  "|---|---:|---:|---:|---:|---:|---:|"]  # fmt: skip
        for k, m in t["models"].items():
            lines.append(f"| {k} | {m['params']:,} | {m.get('knn_prune') or 20} | {m.get('mean_edges', float('nan')):,.0f} | "
                         f"{m['median_ms']:.1f} | {m['q16_ms']:.1f}-{m['q84_ms']:.1f} | "
                         f"{m['ratio_to_ref_median']:.2f} ({m['ratio_q16']:.2f}-{m['ratio_q84']:.2f}) |")  # fmt: skip
        lines.append("")
    lines += ["## Paired comparisons", ""]
    for p in sorted(a.matched.glob("*.json")):
        lines += section(p)
    a.out.write_text("\n".join(lines) + "\n")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
