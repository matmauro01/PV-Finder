"""EB G6: the note's Fig. 2.3 resolution study with PV-Finder vertices.

Identical procedure to src/pv_finder/diagnostics/resolution_fit_v2.py (and the
pair building of amvf_resolution_vs_ntracks.py): greedy closest-first
one-to-one matching of reconstructed vertices to the truth vertices with
n_trk >= 2 (the reference loader keeps only those) within 2 mm, per n_trk group (EDGES) a
Gaussian + flat fit in 200 bins over +-2 mm, groups with < 200 pairs dropped,
0.2% error floor, then sigma(n) = A n^-B + C. PV-Finder = s8 peaks at the
frozen cuts; AMVF = nTrk >= 2 vertices; both on the same held-out PU200
events (r16443 + r16638, 3,808 events). The training-sample AMVF fit of the
note (r16633, 99,800 events) is overlaid as the reference.

    PYTHONPATH=src python -u scripts/eb_quick/item7_resolution_model.py
"""

from __future__ import annotations

import json

import numpy as np
from eb_lib import (  # fmt: skip
    AMVF_C,
    OUT,
    PU200_DESC,
    PVF_C,
    REPO,
    desc,
    load,
    ratio_figure,
    save_figure,
    seg,
)
from scipy.optimize import curve_fit

from pv_finder.diagnostics.resolution_fit_v2 import EDGES, per_bin_sigmas, power_law

REF = REPO / "outputs/07_31_2026_output/amvf_resolution_alleta/corrected/resolution_fit_v2.json"  # fmt: skip
MATCH = 2.0


def greedy_pairs(rz: np.ndarray, tz: np.ndarray, w: float) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Greedy closest-first one-to-one matching; returns (reco idx, truth idx)."""
    if len(rz) == 0 or len(tz) == 0:
        return np.zeros(0, int), np.zeros(0, int)
    d = np.abs(rz[:, None].astype(np.float64) - tz[None, :].astype(np.float64))
    ri, tj = np.nonzero(d <= w)
    order = np.argsort(d[ri, tj], kind="stable")
    used_r = np.zeros(len(rz), bool)
    used_t = np.zeros(len(tz), bool)
    out_r, out_t = [], []
    for r, t in zip(ri[order], tj[order]):
        if not used_r[r] and not used_t[t]:
            used_r[r] = used_t[t] = True
            out_r.append(r)
            out_t.append(t)
    return np.asarray(out_r, int), np.asarray(out_t, int)


def residuals(alg: str) -> tuple[np.ndarray, np.ndarray]:
    """(truth n_trk, z_reco - z_truth) of matched pairs with n_trk >= 2."""
    ns, dzs = [], []
    for tag in ("r16443", "r16638"):
        d = load(tag)
        for i in range(len(d["event_idx"])):
            tn_all = seg(d["truth_ntrk"], d["truth_off"], i)
            # the reference loader (run3_io) keeps only truth with n_trk >= 2
            tz = seg(d["truth_z"], d["truth_off"], i)[tn_all >= 2]
            tn = tn_all[tn_all >= 2]
            rz = seg(d[f"{alg}_z"], d[f"{alg}_off"], i)
            r, t = greedy_pairs(rz, tz, MATCH)
            ns.append(tn[t])
            dzs.append(rz[r].astype(np.float64) - tz[t].astype(np.float64))
    return np.concatenate(ns), np.concatenate(dzs)


def fit(agg: dict) -> dict:
    """Power-law fit as resolution_fit_v2.main."""
    c, sg, se = agg["centers"], agg["sigmas"], agg["errs"]
    popt, pcov = curve_fit(power_law, c, sg, sigma=se, p0=[0.15, 0.5, 0.0], maxfev=20000, absolute_sigma=True)  # fmt: skip
    perr = np.sqrt(np.diag(pcov))
    chi2 = float(np.sum(((sg - power_law(c, *popt)) / se) ** 2))
    return {"A_mm": popt[0], "B": popt[1], "C_mm": popt[2], "A_err_mm": perr[0], "B_err": perr[1], "C_err_mm": perr[2], "chi2_ndf": chi2 / (len(c) - 3), "n_groups": len(c)}  # fmt: skip


def main() -> None:
    ref = json.load(open(REF))
    out: dict = {"events": "r16443 + r16638, 185 <= mu <= 215 (1,920 + 1,888)", "reference_training_amvf": ref["fit"]}  # fmt: skip
    aggs = {}
    for alg in ("pvf", "amvf"):
        n, dz = residuals(alg)
        agg = per_bin_sigmas(n, dz)
        aggs[alg] = agg
        out[alg] = {"n_pairs": int(len(n)), "fit": fit(agg), "per_bin": {k: v.tolist() for k, v in agg.items()}}  # fmt: skip
        f = out[alg]["fit"]
        print(f"{alg}: {len(n)} pairs, A={f['A_mm']:.5f}+-{f['A_err_mm']:.5f} B={f['B']:.4f}+-{f['B_err']:.4f} C={f['C_mm']:.5f}+-{f['C_err_mm']:.5f} chi2/ndf={f['chi2_ndf']:.1f}", flush=True)  # fmt: skip
    plot(out, aggs, ref)
    with open(OUT / "item7" / "item7_summary.json", "w") as fp:
        json.dump(out, fp, indent=1)


def plot(out: dict, aggs: dict, ref: dict) -> None:
    """Fig. 2.3 style: widths vs truth n_trk, fits, ratio panel per n_trk group."""
    fig, ax, rx = ratio_figure()
    xs = np.linspace(2, 135, 500)
    for alg, col, mk, lab in (("amvf", AMVF_C, "s", "AMVF"), ("pvf", PVF_C, "o", "PV-Finder")):  # fmt: skip
        a, f = aggs[alg], out[alg]["fit"]
        ax.errorbar(a["centers"], a["sigmas"], yerr=a["errs"], fmt=mk, ms=4, color=col, label=f"{lab}$-$truth residual width")  # fmt: skip
        ax.plot(xs, power_law(xs, f["A_mm"], f["B"], f["C_mm"]), color=col, lw=1.8, label=rf"{lab} fit: $A={f['A_mm']:.3f}$ mm, $B={f['B']:.3f}$, $C={1e3 * f['C_mm']:.1f}$ $\mu$m")  # fmt: skip
    r = ref["fit"]
    ax.plot(xs, power_law(xs, r["A_mm"], r["B"], r["C_mm"]), color="0.3", lw=1.5, ls="--", label=rf"Note fit (AMVF, r16633): $A={r['A_mm']:.3f}$ mm, $B={r['B']:.3f}$")  # fmt: skip
    ax.set_ylabel(r"Vertex $z$ resolution [mm]")
    ax.set_xlim(0, 135)
    ax.set_ylim(0, 0.21)
    desc(ax, PU200_DESC + " (3 808 held-out events)", r"one-to-one match within 2 mm, truth $n_{trk} \geq 2$")  # fmt: skip
    ax.legend(
        loc="upper right", fontsize="x-small", frameon=False, bbox_to_anchor=(1.0, 0.68)
    )
    # ratio per EDGES group present for both
    lo_edges = np.asarray(EDGES[:-1], float)
    gp = {int(lo_edges[np.searchsorted(lo_edges, c, side="right") - 1]): (c, s, e) for c, s, e in zip(*(aggs["pvf"][k] for k in ("centers", "sigmas", "errs")))}  # fmt: skip
    ga = {int(lo_edges[np.searchsorted(lo_edges, c, side="right") - 1]): (c, s, e) for c, s, e in zip(*(aggs["amvf"][k] for k in ("centers", "sigmas", "errs")))}  # fmt: skip
    keys = sorted(set(gp) & set(ga))
    x = np.array([gp[k][0] for k in keys])
    q = np.array([gp[k][1] / ga[k][1] for k in keys])
    qe = q * np.hypot([gp[k][2] / gp[k][1] for k in keys], [ga[k][2] / ga[k][1] for k in keys])  # fmt: skip
    rx.errorbar(x, q, yerr=qe, fmt="o", ms=3.5, color="k")
    rx.axhline(1, color="0.5", ls="--", lw=1)
    rx.set_ylabel("PV-Finder / AMVF", fontsize="small")
    rx.set_ylim(0.8, max(1.5, float(np.nanmax(q + qe)) + 0.05))
    rx.set_xlabel(r"Truth-vertex $n_{trk}$")
    out["ratio_per_group"] = {
        "n_trk_low_edge": keys,
        "ratio": q.tolist(),
        "err": qe.tolist(),
    }
    save_figure(fig, OUT / "item7", "item7_resolution_vs_ntrk_pvf_amvf")


if __name__ == "__main__":
    main()
