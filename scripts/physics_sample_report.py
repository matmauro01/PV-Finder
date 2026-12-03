#!/usr/bin/env python3
"""Summary table (markdown + json) of a physics-sample evaluation.

Collects ``inspect.json`` (file tags, pile-up, flags), ``pregnn/pregnn.json``
(note Table 4.1) and ``chain/chain.json`` (note Ch. 7) of one sample into
``summary.md`` and ``summary.json``, for every mu bin present among PU200
(185 <= mu <= 215) and inclusive, plus the HS metrics per HS track
multiplicity. With ``--note-pre`` / ``--note-chain`` (the note's
``compare.json`` and ``chain_headline.json``) it adds a validation table:
this run against the note, with the note's statistical error.

    python -u scripts/physics_sample_report.py --dir <sample out dir> --label "Z->mumu"
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

PU200 = "PU200 (185-215)"


def pct(x: float | None, e: float | None = None, nd: int = 2) -> str:
    """Percent with optional error."""
    if x is None:
        return "n/a"
    s = f"{100 * x:.{nd}f}"
    return s + (f" ± {100 * e:.{nd}f}" if e is not None else "")


def num(x: float | None, e: float | None = None, nd: int = 2) -> str:
    """Plain number with optional error."""
    if x is None:
        return "n/a"
    return f"{x:.{nd}f}" + (f" ± {e:.{nd}f}" if e is not None else "")


def pre_rows(b: dict) -> list[tuple[str, str, str, str]]:
    """Table 4.1 rows: (quantity, PV-Finder, AMVF, PV-Finder - AMVF, as in the note)."""
    p, a = b["pvf"], b["amvf"]
    d = {
        k: (v if k.endswith("_err") else -v)
        for k, v in b["diff_amvf_minus_pvf"].items()
    }
    return [
        ("Efficiency, Eq. (1), 0.17 mm [%]", pct(p["eff"], p["eff_err"]), pct(a["eff"], a["eff_err"]),
         f"{d['eff_pt']:+.2f} ± {d['eff_pt_err']:.2f}"),
        ("Fake + split vertices / event", num(p["fake_split_per_evt"], p["fake_split_per_evt_err"]),
         num(a["fake_split_per_evt"], a["fake_split_per_evt_err"]),
         f"{d['fake_split_per_evt']:+.2f} ± {d['fake_split_per_evt_err']:.2f}"),
        ("Fakes / event", num(p["fp_per_evt"], p["fp_per_evt_err"]), num(a["fp_per_evt"], a["fp_per_evt_err"]),
         f"{d['fake_per_evt']:+.2f} ± {d['fake_per_evt_err']:.2f}"),
        ("Fake fraction of reconstructed [%]", pct(p["fake_frac"], p["fake_frac_err"]),
         pct(a["fake_frac"], a["fake_frac_err"]), ""),
        ("Clean / merged / split / fake per event",
         " / ".join(f"{p[k]:.2f}" for k in ("clean_per_evt", "merged_per_evt", "split_per_evt", "fp_per_evt")),
         " / ".join(f"{a[k]:.2f}" for k in ("clean_per_evt", "merged_per_evt", "split_per_evt", "fp_per_evt")), ""),
        ("Truth vertices (n_trk >= 2) / reconstructed", f"{p['n_truth']:.0f} / {p['n_reco']:.0f}",
         f"{a['n_truth']:.0f} / {a['n_reco']:.0f}", ""),
        ("sigma_vtx-vtx [mm] (fit error)", num(p["sigma_mm"], p["sigma_fit_err_mm"], 3),
         num(a["sigma_mm"], a["sigma_fit_err_mm"], 3), f"{d['sigma_um']:+.1f} ± {d['sigma_um_err']:.1f} um"),
        ("68% single-vertex residual [um]", num(p["p68_um"], p["p68_err_um"]), num(a["p68_um"], a["p68_err_um"]),
         f"{d['p68_um']:+.2f} ± {d['p68_um_err']:.2f}"),
        ("HS reconstruction, 0.1 mm [%] (k / events with HS)",
         f"{pct(p['hs_reco_eff'])} ({p['hs_reco_n']} / {p['hs_events']})",
         f"{pct(a['hs_reco_eff'])} ({a['hs_reco_n']} / {a['hs_events']})", ""),
    ]  # fmt: skip


def chain_rows(h: dict) -> list[tuple[str, str, str, str]]:
    """Ch. 7 rows: (quantity, PV-Finder + GNN, AMVF, difference)."""

    def r(key: str) -> tuple[str, str, str]:
        x = h[key]
        return (
            pct(x["gnn"], x["gnn_err"]),
            pct(x["amvf"], x["amvf_err"]),
            f"{100 * x['diff']:+.2f} ± {100 * x['diff_err']:.2f}",
        )

    t4, hs, res = h["table4"], h["hs_selection"], h["hs_resolution_um"]
    f1 = h["trk_f1"]
    rows = [
        ("Vertices (>= 2 tracks)", str(t4["vertices_with_tracks"]["gnn"]), str(t4["vertices_with_tracks"]["amvf"]), ""),
        ("Clean / Merged / Split / Fake",
         " / ".join(str(t4[c]["gnn"]) for c in ("clean", "merged", "split", "fake")),
         " / ".join(str(t4[c]["amvf"]) for c in ("clean", "merged", "split", "fake")), ""),
        ("Clean / truth [%]", *r("clean_per_truth")),
        ("Clean / reco [%]", *r("clean_per_reco")),
        ("Merged / reco [%]", *r("merged_per_reco")),
        ("Split / reco [%]", *r("split_per_reco")),
        ("Fake / reco [%]", *r("fake_per_reco")),
        ("Track efficiency [%]", *r("trk_eff")),
        ("Track purity [%]", *r("trk_pur")),
        ("Track F1 [%]", pct(f1["gnn"]), pct(f1["amvf"]), f"{100 * (f1['gnn'] - f1['amvf']):+.2f}"),
        ("HS reconstructed and selected [%] (Athena 24.0 rule)",
         f"{pct(hs['gnn_rule'], hs['gnn_rule_err'])} ({hs['gnn_rule_k']:.0f} / {hs['n']})",
         f"stored primary {pct(hs['amvf_stored'], hs['amvf_stored_err'])} ({hs['amvf_stored_k']:.0f}); "
         f"same rule {pct(hs['amvf_rule'], hs['amvf_rule_err'])} ({hs['amvf_rule_k']:.0f})",
         f"vs stored {100 * (hs['gnn_rule'] - hs['amvf_stored']):+.2f} ± {100 * hs['gnn_minus_stored_err']:.2f}"),
        ("Clean HS vertex [%]", *r("hs_clean")),
        ("HS vertex purity (HS tracks / tracks on it) [%]", pct(h["hs_vertex_purity"]["gnn"]),
         pct(h["hs_vertex_purity"]["amvf"]),
         f"{100 * (h['hs_vertex_purity']['gnn'] - h['hs_vertex_purity']['amvf']):+.2f}"),
        ("HS tracks on the HS-matched vertex [%]", *r("hs_track_frac")),
        (f"HS longitudinal resolution [um] ({res['n_common']:.0f} common events)", num(res["gnn"], res["gnn_err"]),
         num(res["amvf_common"]), f"{res['gnn'] - res['amvf_common']:+.2f} ± {res['diff_err']:.2f}"
         if res["gnn"] is not None and res["amvf_common"] is not None else ""),
    ]  # fmt: skip
    return rows


def md_table(rows: list[tuple[str, ...]], head: tuple[str, ...]) -> str:
    """Markdown table."""
    out = ["| " + " | ".join(head) + " |", "|" + "---|" * len(head)]
    out += ["| " + " | ".join(r) + " |" for r in rows]
    return "\n".join(out)


def hs_ntrk_table(pre: dict, ch: dict) -> str:
    """HS metrics per HS track multiplicity, PV-Finder (+GNN) / AMVF."""
    pre_by = {r["bin"]: r for r in pre["hs_reco_vs_hs_ntrk"]}
    rows = []
    for r in ch["hs_vs_hs_ntrk"]:
        if r["n"] < 2 or "hs_selection" not in r:
            continue
        p = pre_by[r["bin"]]
        sel, res = r["hs_selection"], r["hs_resolution"]
        n_t = len(ch["arms"]) - 1

        def two(key: str) -> str:
            return f"{pct(r[key]['value'][1], nd=1)} / {pct(r[key]['value'][-1], nd=1)}"

        rr = res["rms_um"][1]
        rows.append((
            r["bin"], str(r["n"]), f"{pct(p['pvf'], nd=1)} / {pct(p['amvf'], nd=1)}",
            f"{pct(sel['value'][1], nd=1)} / {pct(sel['value'][n_t], nd=1)}",
            two("hs_clean"), two("hs_purity"), two("hs_track_frac"),
            f"{num(rr, nd=1)} / {num(res['amvf_um'][1], nd=1)}" if rr is not None else "n/a",
        ))  # fmt: skip
    head = ("HS n_trk", "events", "HS reco (pre-GNN)", "HS reco + selected (AMVF stored)",
            "Clean HS", "HS purity", "HS tracks on HS vtx", "HS res. [um]")  # fmt: skip
    return md_table(rows, head)


def validation(
    pre: dict, ch: dict, note_pre: dict, note_chain: dict
) -> tuple[str, list[dict]]:
    """This run vs the note on the PU200 bin, in units of the note's statistical error."""
    b, h = pre["bins"][PU200], ch["headline"][PU200]
    nh = note_chain["headline"][PU200]
    s8, am = note_pre["arms"]["s8@common"], note_pre["arms"]["AMVF"]
    items = [
        ("Eff. PV-Finder [%]", 100 * b["pvf"]["eff"], 100 * s8["eff"], 100 * s8["eff_err"]),
        ("Eff. AMVF [%]", 100 * b["amvf"]["eff"], 100 * am["eff"], 100 * am["eff_err"]),
        ("Fakes/evt PV-Finder", b["pvf"]["fp_per_evt"], s8["fp_per_evt"], s8["fp_per_evt_err"]),
        ("Fakes/evt AMVF", b["amvf"]["fp_per_evt"], am["fp_per_evt"], am["fp_per_evt_err"]),
        ("Splits/evt PV-Finder", b["pvf"]["split_per_evt"], s8["split_per_evt"], s8["split_per_evt_err"]),
        ("sigma_vtx-vtx PV-Finder [mm]", b["pvf"]["sigma_mm"], s8["sigma_mm"], s8["sigma_fit_err_mm"]),
        ("sigma_vtx-vtx AMVF [mm]", b["amvf"]["sigma_mm"], am["sigma_mm"], am["sigma_fit_err_mm"]),
        ("p68 PV-Finder [um]", b["pvf"]["p68_um"], s8["p68_um"], s8["p68_err_um"]),
        ("HS reco PV-Finder [%]", 100 * b["pvf"]["hs_reco_eff"], 100 * s8["hs_reco_eff"], None),
    ]  # fmt: skip
    for key, lab in (("clean_per_truth", "Clean/truth"), ("clean_per_reco", "Clean/reco"),
                     ("merged_per_reco", "Merged/reco"), ("split_per_reco", "Split/reco"),
                     ("trk_eff", "Track eff."), ("trk_pur", "Track purity"),
                     ("hs_clean", "Clean HS"), ("hs_track_frac", "HS tracks on HS vtx")):  # fmt: skip
        for w, wl in (("gnn", "PV-Finder+GNN"), ("amvf", "AMVF")):
            items.append(
                (
                    f"{lab} {wl} [%]",
                    100 * h[key][w],
                    100 * nh[key][w],
                    100 * nh[key][f"{w}_err"],
                )
            )
    items += [
        ("HS purity PV-Finder+GNN [%]", 100 * h["hs_vertex_purity"]["gnn"], 100 * nh["hs_vertex_purity"]["gnn"], None),
        ("HS purity AMVF [%]", 100 * h["hs_vertex_purity"]["amvf"], 100 * nh["hs_vertex_purity"]["amvf"], None),
        ("HS sel. PV-Finder+GNN [%]", 100 * h["hs_selection"]["gnn_rule"], 100 * nh["hs_selection"]["gnn_rule"],
         100 * nh["hs_selection"]["gnn_rule_err"]),
        ("HS sel. AMVF stored [%]", 100 * h["hs_selection"]["amvf_stored"], 100 * nh["hs_selection"]["amvf_stored"],
         100 * nh["hs_selection"]["amvf_stored_err"]),
        ("HS res. PV-Finder+GNN [um]", h["hs_resolution_um"]["gnn"], nh["hs_resolution_um"]["gnn"],
         nh["hs_resolution_um"]["gnn_err"]),
        ("HS res. AMVF [um]", h["hs_resolution_um"]["amvf_common"], nh["hs_resolution_um"]["amvf_common"], None),
    ]  # fmt: skip
    rows, js = [], []
    for lab, mine, note, err in items:
        d = mine - note
        pull = f"{d / err:+.2f}" if err else ""
        rows.append(
            (
                lab,
                f"{mine:.4g}",
                f"{note:.4g}",
                f"{d:+.3g}",
                f"{err:.2g}" if err else "",
                pull,
            )
        )
        js.append(
            {
                "quantity": lab,
                "this_run": mine,
                "note": note,
                "diff": d,
                "note_stat_err": err,
            }
        )
    return md_table(
        rows, ("Quantity", "This run", "Note", "Diff", "Note stat. err.", "Diff / err")
    ), js


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--note-pre", type=Path)
    ap.add_argument("--note-chain", type=Path)
    a = ap.parse_args()
    ins = json.loads((a.dir / "inspect.json").read_text())
    pre = json.loads((a.dir / "pregnn" / "pregnn.json").read_text())
    ch = json.loads((a.dir / "chain" / "chain.json").read_text())
    md = [f"# {a.label}: frozen-chain evaluation", ""]
    for f in ins["files"]:
        md += [f"- `{Path(f['path']).name}`: DSID {', '.join(f['dsid']) or 'n/a'}, tags "
               f"{' '.join(t for k in 'esr' for t in f['tags'][k]) or 'n/a'}, {f['n_events']} events, "
               f"mu {f['mu']['min']:.0f}-{f['mu']['max']:.0f} (mean {f['mu']['mean']:.1f}), "
               f"{f['n_pu200']} in 185-215, {f.get('n_excluded', 0)} excluded"]  # fmt: skip
        md += [f"  - flag: {x}" for x in f["flags"]]
    md += ["", f"Evaluated events: {ch['n_events']} ({ch['n_events_no_hs']} without a stored HS vertex). "
           f"Working point: {ch['regime']['density']['name']}, peaks {ch['regime']['density']['peaks']}, "
           f"GNN v2 e527 at t = {ch['t']:g}, >= 2-track vertex rule, window 0.17 mm (HS 0.1 mm).", ""]  # fmt: skip
    out: dict[str, Any] = {"label": a.label, "inspect": ins["files"], "bins": {}}
    for lab in (PU200, "inclusive"):
        if lab not in pre["bins"] or lab not in ch["headline"]:
            continue
        b, h = pre["bins"][lab], ch["headline"][lab]
        md += [f"## {lab}: {b['n_events']} events, mean mu {b['mean_mu']:.1f}", "",
               "Before the GNN (note Table 4.1, positional taxonomy):", "",
               md_table(pre_rows(b), ("Quantity", "PV-Finder", "AMVF", "PV-Finder - AMVF")), "",
               "After the GNN (note Ch. 7, track-purity taxonomy):", "",
               md_table(chain_rows(h), ("Quantity", "PV-Finder + GNN", "AMVF", "Difference")), ""]  # fmt: skip
        out["bins"][lab] = {
            "pre": {k: v for k, v in b.items() if k != "pair_hist"},
            "chain": h,
        }
    md += ["## HS metrics vs HS track multiplicity (all events, PV-Finder (+GNN) / AMVF)", "",
           hs_ntrk_table(pre, ch), "",
           "HS track multiplicity = selected reconstructed tracks truth-matched to the HS. "
           "HS reco (pre-GNN): any vertex within 0.1 mm. HS resolution: common events, iterative RMS.", ""]  # fmt: skip
    out["hs_vs_hs_ntrk"] = {
        "pre": pre["hs_reco_vs_hs_ntrk"],
        "chain": ch["hs_vs_hs_ntrk"],
    }
    if a.note_pre and a.note_chain:
        tab, js = validation(
            pre,
            ch,
            json.loads(a.note_pre.read_text()),
            json.loads(a.note_chain.read_text()),
        )
        md += ["## Validation against the note (PU200)", "", tab, ""]
        out["validation"] = js
    plots = a.dir / "plots" / "plots.json"
    if plots.exists():
        md += ["## Plots", ""] + [
            f"- `{Path(p).name}`"
            for p in json.loads(plots.read_text())
            if p.endswith(".png")
        ]
    (a.dir / "summary.md").write_text("\n".join(md) + "\n")
    (a.dir / "summary.json").write_text(json.dumps(out, indent=1, default=float) + "\n")
    print(f"wrote {a.dir / 'summary.md'}")


if __name__ == "__main__":
    main()
