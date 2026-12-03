"""EB K19 (meeting item 12): hard-scatter z residual at PU200 vs the 0.1 mm window.

Residual = z_reco - z_HS of the reconstructed vertex closest to the true HS.
Three positions on the 1,920 r16443 PU200 events:
  * PV-Finder histogram peak (s8, frozen cuts, before the GNN), within 0.1 mm;
  * PV-Finder + GNN (t = 0.94, >= 2 tracks): 3D adaptive fit of the GNN tracks
    of the closest peak (saved in chain_t_metrics --hs-min-tracks 2);
  * AMVF: closest vertex with nTrk >= 2 within 0.1 mm (same file).
Widths: half the 16-84% interval, 68% quantile of |r|, and the iterative 3-RMS
(Athena / ITk definition, start +-0.1 mm). Errors: 2,000 paired event
bootstraps. A second match within 1 mm shows how many HS residuals the 0.1 mm
window cuts off.

    PYTHONPATH=src python -u scripts/eb_quick/item2_hs_resolution.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from eb_lib import (  # fmt: skip
    AMVF_C,
    OUT,
    PU200_DESC,
    PVF_C,
    REPO,
    desc,
    load,
    save_figure,
    seg,
    use_atlas_style,
)

from pv_finder.evaluation.vertex_finding.itk_resolution import iterative_rms

CHAIN = (
    REPO / "outputs/11_12_2026_output/hllhc_final/chain/metrics/test_s8_v2e527_hsmin2"
)
T_INDEX = 8  # t_grid[8] = 0.94
N_BOOT = 2000


def closest(rz: np.ndarray, hz: float, w: float) -> float:
    """Signed residual of the closest reco vertex within w, NaN if none."""
    if len(rz) == 0:
        return float("nan")
    d = rz.astype(np.float64) - hz
    k = int(np.argmin(np.abs(d)))
    return float(d[k]) if abs(d[k]) <= w else float("nan")


def widths(r: np.ndarray) -> dict[str, float]:
    """Width estimators of one residual sample [um]."""
    r = r[np.isfinite(r)] * 1e3
    q16, q84 = np.percentile(r, [16, 84])
    it = iterative_rms(r, 100.0)
    return {
        "n": int(len(r)),
        "half_68_central_um": float(0.5 * (q84 - q16)),
        "p68_abs_um": float(np.percentile(np.abs(r), 68)),
        "iter_rms_um": it.rms,
        "rms_um": float(r.std()),
        "mean_um": float(r.mean()),
        "median_um": float(np.median(r)),
    }


def main() -> None:
    d = load("r16443")
    n_ev = len(d["event_idx"])
    meta = json.load(open(f"{CHAIN}.json"))
    if meta["t_grid"][T_INDEX] != 0.94 or meta["hs_min_tracks"] != 2:
        raise ValueError("unexpected chain metrics file")
    z = np.load(f"{CHAIN}.npz")
    ev = z["events"]
    ef = meta["event_fields"]
    entry, mu = ev[:, ef.index("entry")].astype(int), ev[:, ef.index("mu")]
    row = {int(e): k for k, e in enumerate(entry)}
    idx = np.array([row[int(e)] for e in d["event_idx"]])
    if not np.array_equal(mu[idx], d["mu"]):
        raise ValueError("chain events do not match the PU200 cache")
    res = {k: np.full(n_ev, np.nan) for k in ("pvf_peak", "pvf_gnn", "amvf", "pvf_peak_1mm", "amvf_1mm")}  # fmt: skip
    for i in range(n_ev):
        tz = seg(d["truth_z"], d["truth_off"], i)
        tt = seg(d["truth_type"], d["truth_off"], i)
        hz = float(tz[np.flatnonzero(tt == 1)[0]])
        for alg in ("pvf", "amvf"):
            rz = seg(d[f"{alg}_z"], d[f"{alg}_off"], i)
            key = "pvf_peak" if alg == "pvf" else "amvf"
            res[key][i] = closest(rz, hz, 0.1)
            res[f"{key}_1mm"][i] = closest(rz, hz, 1.0)
    res["pvf_gnn"] = z["res"][idx, T_INDEX]
    a_chain = z["res"][idx, -1]
    ok = np.isfinite(a_chain) | np.isfinite(res["amvf"])
    if not np.allclose(a_chain[ok], res["amvf"][ok], atol=2e-6):
        raise ValueError("AMVF HS residuals differ from chain_t_metrics")
    out: dict = {"n_events": n_ev, "estimators": {}}
    rng = np.random.default_rng(20261202)
    boots = [rng.integers(0, n_ev, n_ev) for _ in range(N_BOOT)]
    for k, r in res.items():
        v = widths(r)
        reps = np.array([[widths(r[b])[q] for q in ("half_68_central_um", "p68_abs_um", "iter_rms_um")] for b in boots])  # fmt: skip
        for j, q in enumerate(("half_68_central_um", "p68_abs_um", "iter_rms_um")):
            v[q + "_err"] = float(reps[:, j].std(ddof=1))
        if k.endswith("_1mm"):
            a = np.abs(r[np.isfinite(r)])
            v["frac_beyond_0p1mm"] = float((a > 0.1).mean())
            v["n_beyond_0p1mm"] = int((a > 0.1).sum())
        out["estimators"][k] = v
    # paired differences PV-Finder - AMVF
    for k in ("pvf_peak", "pvf_gnn"):
        both = np.isfinite(res[k]) & np.isfinite(res["amvf"])
        dd = {}
        for q in ("half_68_central_um", "iter_rms_um"):
            reps = [widths(res[k][b][both[b]])[q] - widths(res["amvf"][b][both[b]])[q] for b in boots[:500]]  # fmt: skip
            dd[q] = {
                "value": widths(res[k][both])[q] - widths(res["amvf"][both])[q],
                "err": float(np.std(reps, ddof=1)),
                "n_common": int(both.sum()),
            }
        out[f"{k}_minus_amvf_common"] = dd
    for k in ("pvf_peak", "pvf_gnn", "amvf"):
        e = out["estimators"][k]
        e["window_over_half68"] = 100.0 / e["half_68_central_um"]
        e["hs_reco_within_0p1"] = e["n"] / n_ev
    np.savez(OUT / "item2" / "hs_residuals_r16443.npz", **res, event_idx=d["event_idx"])
    plot(res, out)
    with open(OUT / "item2" / "item2_summary.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps(out, indent=1))


def plot(res: dict, out: dict) -> None:
    """(a) core residuals within the 0.1 mm window; (b) |dz| up to 1 mm, log."""
    use_atlas_style()
    lab = {"pvf_peak": ("PV-Finder peak", PVF_C, "--"), "pvf_gnn": ("PV-Finder + GNN (fit)", PVF_C, "-"), "amvf": ("AMVF", AMVF_C, "-")}  # fmt: skip
    fig, ax = plt.subplots(figsize=(8, 6))
    bins = np.linspace(-100, 100, 81)
    for k, (name, col, ls) in lab.items():
        e = out["estimators"][k]
        ax.hist(res[k][np.isfinite(res[k])] * 1e3, bins=bins, histtype="step", lw=2, color=col, ls=ls, label=f"{name}: 68% = {e['half_68_central_um']:.1f} $\\mu$m")  # fmt: skip
    for x in (-100, 100):
        ax.axvline(x, color="0.3", lw=1.2, ls=":")
    ax.set_xlabel(r"$z_{reco} - z_{HS}$ [$\mu$m]")
    ax.set_ylabel(r"Events / 2.5 $\mu$m")
    ax.set_xlim(-110, 110)
    ax.set_ylim(0, ax.get_ylim()[1] * 1.55)
    desc(ax, PU200_DESC + " (1 920 events)", "Hard-scatter vertex, closest within 0.1 mm", "68%: half of the 16-84% interval")  # fmt: skip
    ax.legend(loc="upper right", fontsize="x-small", frameon=False)
    save_figure(fig, OUT / "item2", "item2_hs_residual_core_r16443")
    fig, ax = plt.subplots(figsize=(8, 6))
    bins = np.linspace(0, 1, 101)
    for k, name, col in (("pvf_peak_1mm", "PV-Finder peak", PVF_C), ("amvf_1mm", "AMVF", AMVF_C)):  # fmt: skip
        e = out["estimators"][k]
        a = np.abs(res[k][np.isfinite(res[k])])
        ax.hist(a, bins=bins, histtype="step", lw=2, color=col, label=f"{name}: {100 * e['frac_beyond_0p1mm']:.2f}% beyond 0.1 mm")  # fmt: skip
    ax.axvline(0.1, color="0.3", lw=1.2, ls=":", label="0.1 mm HS window")
    ax.set_yscale("log")
    ax.set_xlabel(r"$|z_{reco} - z_{HS}|$, closest vertex within 1 mm [mm]")
    ax.set_ylabel("Events / 0.01 mm")
    ax.set_ylim(0.5, ax.get_ylim()[1] * 30)
    desc(ax, PU200_DESC + " (1 920 events)", "Hard-scatter vertex, before the GNN")
    ax.legend(loc="upper right", fontsize="x-small", frameon=False)
    save_figure(fig, OUT / "item2", "item2_hs_residual_tail_r16443")


if __name__ == "__main__":
    main()
