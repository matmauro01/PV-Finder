#!/usr/bin/env python3
"""Standard plots of a physics-sample evaluation (ATLAS style, PNG + PDF).

Reads ``pregnn/pregnn.json`` and ``chain/chain.json`` written by
``physics_sample_pregnn.py`` and ``physics_sample_chain.py`` and draws, for
PV-Finder (+ GNN v2 at the frozen t) and AMVF on the same events:

* before the GNN: positional categories per event, efficiency vs truth n_trk,
  pairwise Delta z with the sigma_vtx-vtx sigmoid fits, HS reconstruction vs
  HS track multiplicity, and efficiency / fakes vs mu when mu is spread;
* after the GNN: track-purity categories, track efficiency / purity / F1,
  HS metrics vs HS track multiplicity, Clean / truth vs mu when mu is spread.

The summary bin is PU200 (185 <= mu <= 215) when it has events, else inclusive.

    python -u scripts/physics_sample_plots.py --dir <sample out dir> --label "VBF H->inv"
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
import matplotlib.pyplot as plt  # noqa: E402

from gnn.diagnostics.plot_style import (  # noqa: E402
    atlas_label,
    save_figure,
    use_atlas_style,
)
from pv_finder.diagnostics.amvf_fair_comparison.scan import sigmoid_fit  # noqa: E402
from pv_finder.diagnostics.run2_vs_run4.metrics import fit_counts  # noqa: E402
from pv_finder.evaluation.vertex_finding.freeze_compare import (  # noqa: E402
    clopper_pearson,
)

PU200 = "PU200 (185-215)"
PVF, AMVF = "#0072B2", "#D55E00"
MU_ORDER = ("0-20", "20-50", "50-100", "100-150", "150-200")


def desc(label: str, bin_label: str, extra: str = "") -> str:
    """Sample line under the ATLAS label."""
    mu = "185 $\\leq\\mu\\leq$ 215" if bin_label == PU200 else f"$\\mu$ {bin_label}"
    return f"ITk {label}, $\\sqrt{{s}}$ = 14 TeV, {mu}" + (
        f"\n{extra}" if extra else ""
    )


def summary_bin(bins: dict) -> str:
    """PU200 when present, else inclusive."""
    return PU200 if PU200 in bins else "inclusive"


def plot_pre(pre: dict, label: str, out: Path) -> list[str]:
    """Before-the-GNN figures."""
    paths: list[str] = []
    b = summary_bin(pre["bins"])
    t = pre["bins"][b]
    # positional categories per event
    fig, ax = plt.subplots(figsize=(7, 5.5))
    cats = ("clean", "merged", "split", "fake")
    x = np.arange(len(cats))
    for k, (name, lab, c) in enumerate(
        (("pvf", "PV-Finder", PVF), ("amvf", "AMVF", AMVF))
    ):
        v = [
            t[name]["fp_per_evt" if cat == "fake" else f"{cat}_per_evt"] for cat in cats
        ]
        ax.bar(x + (k - 0.5) * 0.38, v, 0.38, color=c, label=lab)
    ax.set_xticks(x, [c.capitalize() for c in cats])
    ax.set_ylabel("Vertices / event (positional, 0.17 mm)")
    ax.set_ylim(0, 1.45 * ax.get_ylim()[1])
    atlas_label(ax, desc=desc(label, b, "before the GNN"))
    ax.legend(loc="upper right", frameon=False)
    paths += [str(p) for p in save_figure(fig, out, "pre_categories_per_event")]
    # efficiency vs truth n_trk
    e = pre["eff_vs_truth_ntrk"].get(b)
    if e:
        edges = np.array(e["edges"], float)
        edges[-1] = 2 * edges[-2]
        xc, xw = np.sqrt(edges[:-1] * edges[1:]), None
        fig, ax = plt.subplots(figsize=(7, 5.5))
        for name, lab, c, mk in (
            ("pvf", "PV-Finder", PVF, "o"),
            ("amvf", "AMVF", AMVF, "s"),
        ):
            k, n = np.array(e[name]).T
            ok = n > 0
            v = k[ok] / n[ok]
            cp = np.array(
                [clopper_pearson(int(a), int(m)) for a, m in zip(k[ok], n[ok])]
            )
            ax.errorbar(xc[ok], 100 * v, yerr=100 * np.abs(cp.T - v), xerr=xw, color=c,
                        marker=mk, ls="none", label=lab)  # fmt: skip
        ax.set_xscale("log")
        ax.set_xlabel("Truth vertex $n_{trk}$")
        ax.set_ylabel("Efficiency, Eq. (1), 0.17 mm [%]")
        ax.set_ylim(0, 119)
        atlas_label(ax, desc=desc(label, b, "before the GNN"))
        ax.legend(loc="lower right", frameon=False)
        paths += [str(p) for p in save_figure(fig, out, "pre_eff_vs_truth_ntrk")]
    # pairwise delta z
    h = t["pair_hist"]
    edges = np.array(h["edges"])
    ctr = 0.5 * (edges[:-1] + edges[1:])
    fig, ax = plt.subplots(figsize=(7, 5.5))
    for name, lab, c in (("pvf", "PV-Finder", PVF), ("amvf", "AMVF", AMVF)):
        cnt = np.array(h[name], float)
        s, _, popt = fit_counts(edges, cnt)
        ax.step(
            ctr,
            cnt,
            where="mid",
            color=c,
            label=f"{lab}, $\\sigma_{{vtx-vtx}}$ = {s:.3f} mm",
        )
        if np.all(np.isfinite(popt)):
            ax.plot(ctr, sigmoid_fit(ctr, *popt), color=c, ls="--", lw=1)
    ax.set_xlabel(r"$\Delta z$ between reconstructed vertices [mm]")
    ax.set_ylabel("Vertex pairs / 0.04 mm")
    ax.set_ylim(0, 1.5 * ax.get_ylim()[1])
    atlas_label(ax, desc=desc(label, b, "before the GNN"))
    ax.legend(loc="upper right", frameon=False, fontsize="small")
    paths += [str(p) for p in save_figure(fig, out, "pre_pairwise_dz")]
    # HS reconstruction vs HS multiplicity
    rows = [r for r in pre["hs_reco_vs_hs_ntrk"] if r["n"] > 0]
    if rows:
        paths += hs_panel_single(rows, "pvf", "amvf", "HS reconstruction (0.1 mm) [%]",
                                 label, "pre_hs_reco_vs_hs_ntrk", out, "before the GNN")  # fmt: skip
    # vs mu, when spread
    mus = [m for m in MU_ORDER if m in pre["bins"]]
    if len(mus) >= 3:
        for key, ylab, name, scale in (("eff", "Efficiency, Eq. (1) [%]", "pre_eff_vs_mu", 100),
                                       ("fp_per_evt", "Fakes / event", "pre_fakes_vs_mu", 1)):  # fmt: skip
            fig, ax = plt.subplots(figsize=(7, 5.5))
            xm = np.arange(len(mus))
            for k, (arm, lab, c) in enumerate(
                (("pvf", "PV-Finder", PVF), ("amvf", "AMVF", AMVF))
            ):
                v = [scale * pre["bins"][m][arm][key] for m in mus]
                er = [scale * pre["bins"][m][arm][key + "_err"] for m in mus]
                ax.errorbar(xm + 0.08 * (k - 0.5), v, yerr=er, color=c, marker="os"[k], ls="none", label=lab)  # fmt: skip
            ax.set_xticks(xm, mus)
            ax.set_xlabel(r"$\mu$")
            ax.set_ylabel(ylab)
            ax.set_ylim(0, 1.35 * ax.get_ylim()[1])
            atlas_label(ax, desc=desc(label, "inclusive", "before the GNN"))
            ax.legend(loc="lower right", frameon=False)
            paths += [str(p) for p in save_figure(fig, out, name)]
    return paths


def hs_panel_single(rows: list[dict], ka: str, kb: str, ylab: str, label: str, name: str,
                    out: Path, extra: str) -> list[str]:  # fmt: skip
    """One HS quantity (Clopper-Pearson rows) vs HS track multiplicity."""
    fig, ax = plt.subplots(figsize=(7, 5.5))
    x = np.arange(len(rows))
    for k, (key, lab, c) in enumerate(((ka, "PV-Finder", PVF), (kb, "AMVF", AMVF))):
        v = np.array(
            [r[key] if not isinstance(r[key], dict) else r[key]["value"] for r in rows],
            float,
        )
        cp = np.array(
            [r[f"{key}_cp68"] if f"{key}_cp68" in r else r[key]["cp68"] for r in rows],
            float,
        )
        ax.errorbar(x + 0.08 * (k - 0.5), 100 * v, yerr=100 * np.abs(cp.T - v), color=c,
                    marker="os"[k], ls="none", label=lab)  # fmt: skip
    ax.set_xticks(x, [f"{r['bin']}\n({r['n']})" for r in rows], fontsize="x-small")
    ax.set_xlabel("HS selected-track multiplicity (events)")
    ax.set_ylabel(ylab)
    ax.set_ylim(0, 125)
    atlas_label(ax, desc=desc(label, "inclusive", extra))
    ax.legend(loc="lower right", frameon=False)
    return [str(p) for p in save_figure(fig, out, name)]


def plot_chain(ch: dict, label: str, out: Path) -> list[str]:
    """After-the-GNN figures."""
    paths: list[str] = []
    b = summary_bin(ch["headline"])
    h = ch["headline"][b]
    gnn = f"GNN v2, t = {ch['t']:g}, vertices with >= 2 tracks"
    fig, ax = plt.subplots(figsize=(7, 5.5))
    keys = (
        "clean_per_truth",
        "clean_per_reco",
        "merged_per_reco",
        "split_per_reco",
        "fake_per_reco",
    )
    names = (
        "Clean/\ntruth",
        "Clean/\nreco",
        "Merged/\nreco",
        "Split/\nreco",
        "Fake/\nreco",
    )
    x = np.arange(len(keys))
    for k, (w, lab, c) in enumerate(
        (("gnn", "PV-Finder + GNN", PVF), ("amvf", "AMVF", AMVF))
    ):
        ax.bar(x + (k - 0.5) * 0.38, [100 * h[key][w] for key in keys], 0.38, color=c, label=lab,
               yerr=[100 * h[key][f"{w}_err"] for key in keys])  # fmt: skip
    ax.set_xticks(x, names, fontsize="small")
    ax.set_ylabel("Fraction [%] (track-purity taxonomy)")
    ax.set_ylim(0, 125)
    atlas_label(ax, desc=desc(label, b, gnn))
    ax.legend(loc="upper right", frameon=False)
    paths += [str(p) for p in save_figure(fig, out, "chain_categories")]
    fig, ax = plt.subplots(figsize=(7, 5.5))
    x = np.arange(3)
    for k, (w, lab, c) in enumerate(
        (("gnn", "PV-Finder + GNN", PVF), ("amvf", "AMVF", AMVF))
    ):
        v = [h["trk_eff"][w], h["trk_pur"][w], h["trk_f1"][w]]
        ax.bar(x + (k - 0.5) * 0.38, 100 * np.array(v), 0.38, color=c, label=lab)
    ax.set_xticks(x, ["Track efficiency", "Track purity", "Track F1"], fontsize="small")
    ax.set_ylabel("[%]")
    ax.set_ylim(0, 125)
    atlas_label(ax, desc=desc(label, b, gnn))
    ax.legend(loc="upper right", frameon=False)
    paths += [str(p) for p in save_figure(fig, out, "chain_track_metrics")]
    paths += plot_hs_ntrk(ch, label, out, gnn)
    mus = [m for m in MU_ORDER if m in ch["summary"]["bins"]]
    if len(mus) >= 3:
        fig, ax = plt.subplots(figsize=(7, 5.5))
        xm = np.arange(len(mus))
        for k, (a, lab, c) in enumerate(
            ((1, "PV-Finder + GNN", PVF), (-1, "AMVF", AMVF))
        ):
            r = [
                ch["summary"]["bins"][m]["ratios_min2"]["clean_per_truth"] for m in mus
            ]
            ax.errorbar(xm + 0.08 * (k - 0.5), [100 * q["value"][a] for q in r],
                        yerr=[100 * q["err"][a] for q in r], color=c, marker="os"[k], ls="none", label=lab)  # fmt: skip
        ax.set_xticks(xm, mus)
        ax.set_xlabel(r"$\mu$")
        ax.set_ylabel("Clean / truth vertices [%]")
        ax.set_ylim(0, 115)
        atlas_label(ax, desc=desc(label, "inclusive", gnn))
        ax.legend(loc="lower right", frameon=False)
        paths += [str(p) for p in save_figure(fig, out, "chain_clean_per_truth_vs_mu")]
    return paths


def plot_hs_ntrk(ch: dict, label: str, out: Path, gnn: str) -> list[str]:
    """2 x 3 panel of HS metrics vs HS track multiplicity (inclusive in mu)."""
    rows = [r for r in ch["hs_vs_hs_ntrk"] if r["n"] >= 2 and "hs_selection" in r]
    if not rows:
        return []
    x = np.arange(len(rows))
    fig, axs = plt.subplots(2, 3, figsize=(15, 9))
    n_t = len(ch["arms"]) - 1  # selection arms: t0, t, amvf_stored, amvf_rule
    panels = (
        ("HS reconstructed, 0.1 mm [%]", lambda r, w: (r["pvf_hs_within" if w == 1 else "amvf_hs_within"]["value"], 0.0)),
        ("HS reconstructed and selected [%]", lambda r, w: (r["hs_selection"]["value"][1 if w == 1 else n_t],
                                                             r["hs_selection"]["err"][1 if w == 1 else n_t])),
        ("Clean HS vertex [%]", lambda r, w: (r["hs_clean"]["value"][w], r["hs_clean"]["err"][w])),
        ("HS tracks on the HS vertex [%]", lambda r, w: (r["hs_track_frac"]["value"][w], r["hs_track_frac"]["err"][w])),
        ("HS vertex purity [%]", lambda r, w: (r["hs_purity"]["value"][w], r["hs_purity"]["err"][w])),
        ("HS resolution [$\\mu$m]", lambda r, w: ((r["hs_resolution"]["rms_um"][1] if w == 1 else r["hs_resolution"]["amvf_um"][1]),
                                                   (r["hs_resolution"]["err_um"][1] if w == 1 else 0.0))),
    )  # fmt: skip
    for ax, (ylab, fn) in zip(axs.flat, panels):
        for k, (w, lab, c) in enumerate(
            ((1, "PV-Finder + GNN", PVF), (-1, "AMVF", AMVF))
        ):
            vals = [fn(r, w) for r in rows]
            v = np.array([np.nan if q[0] is None else q[0] for q in vals], float)
            e = np.array([np.nan if q[1] is None else q[1] for q in vals], float)
            scale = 1.0 if "resolution" in ylab else 100.0
            ax.errorbar(x + 0.08 * (k - 0.5), scale * v, yerr=scale * e, color=c, marker="os"[k], ls="none", label=lab)  # fmt: skip
        ax.set_xticks(x, [f"{r['bin']}\n({r['n']})" for r in rows], fontsize="x-small")
        ax.set_ylabel(ylab, fontsize="small")
        top = ax.get_ylim()[1]
        ax.set_ylim(0, 140 if "resolution" not in ylab else 1.4 * top)
    axs[0, 0].legend(loc="lower right", frameon=False, fontsize="small")
    atlas_label(axs[0, 0], desc=desc(label, "inclusive", gnn), desc_xy=(0.05, 0.84))
    fig.supxlabel("HS selected-track multiplicity (events)")
    fig.tight_layout()
    return [str(p) for p in save_figure(fig, out, "chain_hs_vs_hs_ntrk")]


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--dir", required=True, type=Path)
    ap.add_argument("--label", required=True)
    a = ap.parse_args()
    use_atlas_style()
    out = a.dir / "plots"
    paths = plot_pre(
        json.loads((a.dir / "pregnn" / "pregnn.json").read_text()), a.label, out
    )
    paths += plot_chain(
        json.loads((a.dir / "chain" / "chain.json").read_text()), a.label, out
    )
    (out / "plots.json").write_text(json.dumps(paths, indent=1) + "\n")
    print(f"{len(paths) // 2} figures in {out}")


if __name__ == "__main__":
    main()
