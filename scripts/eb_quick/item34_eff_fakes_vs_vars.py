"""EB K17 / meeting item 11: efficiency vs truth n_trk and sum pT; fakes and splits vs density.

Pre-GNN, s8 at the frozen cuts and AMVF (nTrk >= 2) on the 1,920 r16443 PU200
events, 0.17 mm window, positional taxonomy (eb_lib.classify = compare_res_reco).

* Efficiency (Table 4.1, Eq. (1)): truth vertex with n_trk >= 2 labelled clean
  or merged, i.e. any reconstructed vertex within 0.17 mm. Binned in truth
  n_trk and in the scalar pT sum of the reconstructed tracks truth-matched to
  it (TruthVertex_assocTracks, the same tracks n_trk counts).
* Fake and split fractions of reconstructed vertices vs the local truth
  density at the reconstructed position: stored truth vertices (any n_trk)
  within +-2 mm, divided by 4 mm (ITk definition, centred on the reco vertex).

Errors: 2,000 event bootstraps, the same replicas for both algorithms.

    PYTHONPATH=src python -u scripts/eb_quick/item34_eff_fakes_vs_vars.py
"""

from __future__ import annotations

import json

import numpy as np
from eb_lib import (
    AMVF_C,
    FAKE,
    MERGED,
    OUT,
    PU200_DESC,
    PVF_C,
    SPLIT,
    T_MISSED,
    bin_labels,
    boot_ratio,
    boot_ratio_reps,
    boot_weights,
    classify,
    desc,
    load,
    per_event_hist,
    ratio_figure,
    save_figure,
    seg,
)

NTRK_EDGES = np.array([2, 3, 4, 5, 6, 8, 11, 16, 21, 31, 51, 81, np.inf])
SUMPT_EDGES = np.array([1.8, 3, 4, 5, 7, 10, 15, 20, 30, 50, 100, np.inf])
DENS_EDGES = np.array([0, 0.5, 1, 1.5, 2, 2.5, np.inf])
DENS_HALF = 2.0


def collect(tag: str) -> tuple[dict[str, dict[str, np.ndarray]], int]:
    """Flat per-truth and per-reco rows with their event index."""
    d = load(tag)
    tr = {k: [] for k in ("ev", "ntrk", "sumpt", "found_pvf", "found_amvf")}
    rc = {a: {k: [] for k in ("ev", "dens", "cls")} for a in ("pvf", "amvf")}
    for i in range(len(d["event_idx"])):
        tz_all = seg(d["truth_z"], d["truth_off"], i).astype(np.float64)
        tn_all = seg(d["truth_ntrk"], d["truth_off"], i)
        sel = tn_all >= 2
        tz = tz_all[sel]
        tr["ev"].append(np.full(len(tz), i))
        tr["ntrk"].append(tn_all[sel])
        tr["sumpt"].append(seg(d["truth_sumpt_gev"], d["truth_off"], i)[sel])
        stz = np.sort(tz_all)
        for alg in ("pvf", "amvf"):
            rz = seg(d[f"{alg}_z"], d[f"{alg}_off"], i).astype(np.float64)
            cls, tcls, _, _ = classify(tz, rz)
            found = tcls != T_MISSED
            # Eq. (1) identity: found == any reco within the window
            near = (np.abs(rz[:, None] - tz[None, :]) <= 0.17).any(0) if len(rz) else np.zeros(len(tz), bool)  # fmt: skip
            if not np.array_equal(found, near):
                raise AssertionError(f"{tag} event {i}: Eq. (1) identity fails ({alg})")
            tr[f"found_{alg}"].append(found)
            n_in = np.searchsorted(stz, rz + DENS_HALF, "right") - np.searchsorted(stz, rz - DENS_HALF, "left")  # fmt: skip
            rc[alg]["ev"].append(np.full(len(rz), i))
            rc[alg]["dens"].append(n_in / (2 * DENS_HALF))
            rc[alg]["cls"].append(cls)
    out = {"truth": {k: np.concatenate(v) for k, v in tr.items()}}
    for a in rc:
        out[a] = {k: np.concatenate(v) for k, v in rc[a].items()}
    return out, len(d["event_idx"])


def binned(var: np.ndarray, num: np.ndarray, ev: np.ndarray, n_ev: int, edges: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:  # fmt: skip
    """Per-bin ratio, error, replicas and counts."""
    den = per_event_hist(var, np.ones(len(var)), ev, n_ev, edges)
    nm = per_event_hist(var, num.astype(float), ev, n_ev, edges)
    v, e = boot_ratio(nm, den, w)
    return v, e, boot_ratio_reps(nm, den, w), den.sum(0)


def figure(edges: np.ndarray, integer: bool, series: dict, ylab: str, xlab: str, name: str, ylim: tuple[float, float], lines: list[str]) -> None:  # fmt: skip
    """Two algorithms plus their ratio, category-style bins as the note's Fig. 4.x."""
    fig, ax, rx = ratio_figure()
    x = np.arange(len(edges) - 1)
    for alg, col, mk, lab in (("pvf", PVF_C, "o", "PV-Finder"), ("amvf", AMVF_C, "s", "AMVF")):  # fmt: skip
        v, e = series[alg][:2]
        ax.errorbar(x, v, yerr=e, xerr=0.5, fmt=mk, color=col, ms=6, lw=1.2, label=lab)
    ax.set_ylabel(ylab)
    ax.set_ylim(*ylim)
    desc(ax, *lines)
    ax.legend(loc="upper right", fontsize="small", frameon=False)
    q = series["pvf"][0] / series["amvf"][0]
    qr = series["pvf"][2] / series["amvf"][2]
    qe = np.nanstd(qr, axis=0, ddof=1)
    rx.errorbar(x, q, yerr=qe, xerr=0.5, fmt="o", color="k", ms=4)
    rx.axhline(1, color="0.5", lw=1, ls="--")
    rx.set_ylabel("PV-Finder / AMVF", fontsize="small")
    ok = np.isfinite(q)
    rx.set_ylim(min(0.85, np.nanmin(q[ok] - qe[ok]) - 0.05), max(1.15, np.nanmax(q[ok] + qe[ok]) + 0.05))  # fmt: skip
    rx.set_xticks(x)
    rx.set_xticklabels(bin_labels(edges, integer), rotation=45 if len(x) > 7 else 0, fontsize="small")  # fmt: skip
    rx.set_xlabel(xlab)
    save_figure(fig, OUT / "item34", name)


def main() -> None:
    tag = "r16443"
    c, n_ev = collect(tag)
    w = boot_weights(n_ev, 2000, 20261202)
    t = c["truth"]
    summary: dict = {"tag": tag, "n_events": n_ev, "n_truth_ge2": int(len(t["ev"]))}
    sets = {
        "eff_vs_ntrk": (t["ntrk"], NTRK_EDGES, True),
        "eff_vs_sumpt": (t["sumpt"], SUMPT_EDGES, False),
    }
    lines = [PU200_DESC + " (1 920 events)", r"truth $n_{trk} \geq 2$, 0.17 mm window, Eq. (1)"]  # fmt: skip
    for key, (var, edges, integer) in sets.items():
        ser = {a: binned(var, t[f"found_{a}"], t["ev"], n_ev, edges, w) for a in ("pvf", "amvf")}  # fmt: skip
        diff = np.nanstd(ser["pvf"][2] - ser["amvf"][2], axis=0, ddof=1)
        summary[key] = {"edges": [None if not np.isfinite(x) else float(x) for x in edges], "n_truth": ser["pvf"][3].tolist(), **{a: {"value": ser[a][0].tolist(), "err": ser[a][1].tolist()} for a in ser}, "diff_err": diff.tolist()}  # fmt: skip
        xlab = r"Truth vertex $n_{trk}$" if integer else r"$\sum p_T$ of truth-matched reconstructed tracks [GeV]"  # fmt: skip
        figure(edges, integer, ser, "Vertex-finding efficiency, Eq. (1)", xlab, f"item3_{key}_{tag}", (0, 1.45), lines)  # fmt: skip
    # correlation check: n_trk vs sum pT
    summary["sumpt_median_per_ntrk_bin"] = [float(np.median(t["sumpt"][(t["ntrk"] >= lo) & (t["ntrk"] < hi)])) for lo, hi in zip(NTRK_EDGES[:-1], NTRK_EDGES[1:])]  # fmt: skip
    dl = [PU200_DESC + " (1 920 events), 0.17 mm window", r"density: truth vertices within $\pm$2 mm of the reco vertex / 4 mm"]  # fmt: skip
    for cat, code, ylab, ylim in (("fake", FAKE, "Fake / reconstructed vertices", (0, 0.6)), ("split", SPLIT, "Split / reconstructed vertices", (0, 0.015)), ("merged", MERGED, "Merged / reconstructed vertices", (0, 0.35))):  # fmt: skip
        ser = {a: binned(c[a]["dens"], c[a]["cls"] == code, c[a]["ev"], n_ev, DENS_EDGES, w) for a in ("pvf", "amvf")}  # fmt: skip
        summary[f"{cat}_frac_vs_density"] = {"edges": [None if not np.isfinite(x) else float(x) for x in DENS_EDGES], **{a: {"value": ser[a][0].tolist(), "err": ser[a][1].tolist(), "n_reco": ser[a][3].tolist()} for a in ser}}  # fmt: skip
        figure(DENS_EDGES, False, ser, ylab, r"Local truth-vertex density [vertices/mm]", f"item4_{cat}_frac_vs_density_{tag}", ylim, dl)  # fmt: skip
    with open(OUT / "item34" / "item34_summary.json", "w") as f:
        json.dump(summary, f, indent=1)
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    main()
