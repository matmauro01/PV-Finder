"""EB G24: number of reconstructed vertices vs mu, PV-Finder vs AMVF (IDTR-2021-01 Fig. 26a style).

High pile-up: r16443 entries 0-24,999 (flat mu 0-200), from the saved chain
metrics (chain_t_metrics --hs-min-tracks 2): PV-Finder peaks (s8, frozen
cuts), PV-Finder + GNN vertices with >= 2 tracks (t = 0.94), AMVF vertices
with >= 2 tracks, truth vertices with n_trk >= 2. r16638 (pre-GNN) from
h1_derived.json. Low pile-up: the frozen lowpu evaluations (e400 peaks, AMVF
nTrk >= 2, truth n_trk >= 2 in Run 2 MC; AMVF is the stored, beam-spot
corrected reference in data), plus PV-Finder + GNN (t = 0.97, >= 2 tracks) in
Run 2 MC. Points: mean per event in mu bins, error = RMS / sqrt(N).

    PYTHONPATH=src python -u scripts/eb_quick/item5_nvtx_vs_mu.py
"""

from __future__ import annotations

import json
import pickle

import matplotlib.pyplot as plt
import numpy as np
from eb_lib import (  # fmt: skip
    AMVF_C,
    OUT,
    PVF_C,
    REPO,
    TRUTH_C,
    atlas_label,
    desc,
    save_figure,
    use_atlas_style,
)

F = REPO / "outputs/11_12_2026_output"
CHAIN = F / "hllhc_final/chain/metrics/test_s8_v2e527_hsmin2"
T_INDEX = 8  # t_grid[8] = 0.94
LOWPU = F / "lowpu_final"
HL_EDGES = np.append(np.arange(0.0, 201.0, 10.0), 215.0)
LO_EDGES = np.arange(0.0, 81.0, 5.0)
MIN_EVENTS = 20


def profile(mu: np.ndarray, n: np.ndarray, edges: np.ndarray) -> dict[str, list[float]]:
    """Mean and error of n per mu bin (bins with >= MIN_EVENTS events)."""
    out: dict[str, list[float]] = {"x": [], "y": [], "e": [], "n_events": []}
    b = np.digitize(mu, edges) - 1
    for k in range(len(edges) - 1):
        m = b == k
        if m.sum() < MIN_EVENTS:
            continue
        out["x"].append(float(mu[m].mean()))
        out["y"].append(float(n[m].mean()))
        out["e"].append(float(n[m].std(ddof=1) / np.sqrt(m.sum())))
        out["n_events"].append(int(m.sum()))
    return out


def high_pu() -> dict[str, dict]:
    """r16443 per-event counts from the chain metrics."""
    meta = json.load(open(f"{CHAIN}.json"))
    if meta["t_grid"][T_INDEX] != 0.94:
        raise ValueError("unexpected t grid")
    z = np.load(f"{CHAIN}.npz")
    ef, cf = meta["event_fields"], meta["count_fields"]
    ev, cnt = z["events"], z["counts"]
    m2 = meta["min_tracks"].index(2)
    mu = ev[:, ef.index("mu")]
    n = {
        "truth": ev[:, ef.index("n_truth_ge2")],
        "pvf": ev[:, ef.index("n_peaks")],
        "pvf_gnn": cnt[:, T_INDEX, m2, cf.index("n_reco")].astype(float),
        "amvf": cnt[:, -1, m2, cf.index("n_reco")].astype(float),
    }
    pu = (mu >= 185) & (mu <= 215)
    out = {k: profile(mu, v, HL_EDGES) for k, v in n.items()}
    out["pu200_mean"] = {k: float(v[pu].mean()) for k, v in n.items()}
    out["pu200_mean"]["n_events"] = int(pu.sum())
    out["all_mean"] = {k: float(v.mean()) for k, v in n.items()}
    return out


def low_pu() -> dict[str, dict]:
    """Run 2 MC, Run 2 data and Run 3 data from the frozen evaluations."""
    out: dict[str, dict] = {}
    for s in ("mc", "run2", "run3"):
        pe = pickle.load(open(LOWPU / f"vf_{s}/eval_results.pkl", "rb"))["per_event"]
        mu = np.array([e["mu"] for e in pe], float)
        pvf = np.array([e["n_pred"] for e in pe], float)
        # data: the evaluation's reference ("n_truth") is the AMVF vertex list
        amvf = np.array([e["n_amvf"] if s == "mc" else e["n_truth"] for e in pe], float)
        o = {"pvf": profile(mu, pvf, LO_EDGES), "amvf": profile(mu, amvf, LO_EDGES)}
        o["mean"] = {"mu": float(mu.mean()), "pvf": float(pvf.mean()), "amvf": float(amvf.mean()), "n_events": len(pe)}  # fmt: skip
        if s == "mc":
            truth = np.array([e["n_truth"] for e in pe], float)
            o["truth"] = profile(mu, truth, LO_EDGES)
            o["mean"]["truth"] = float(truth.mean())
            r = np.load(LOWPU / "gnn_mc_ntrk2/records.npz", allow_pickle=True)
            fl = list(r["fields"])
            g = r["t0.97"][:, fl.index("n_reco")].astype(float)
            if not np.isclose(r["mu"].mean(), mu.mean()) or len(g) != len(pe):
                raise ValueError("GNN records do not match the MC evaluation")
            o["pvf_gnn"] = profile(r["mu"].astype(float), g, LO_EDGES)
            o["mean"]["pvf_gnn"] = float(g.mean())
        out[s] = o
    return out


def draw(ax: plt.Axes, p: dict, col: str, mk: str, fill: bool, lab: str) -> None:
    """One profile as markers."""
    ax.errorbar(p["x"], p["y"], yerr=p["e"], fmt=mk, color=col, mfc=col if fill else "none", ms=5, lw=1.2, label=lab)  # fmt: skip


def main() -> None:
    hl, lo = high_pu(), low_pu()
    h1 = json.load(open(F / "hllhc_final/h1_vertex_finding/h1_derived.json"))
    hl["r16638_pre_gnn_all_mu_mean"] = h1["tags"]["r16638"]["per_event_mean_all_mu"]
    use_atlas_style()
    fig, ax = plt.subplots(figsize=(8, 6))
    draw(ax, hl["truth"], TRUTH_C, "*", True, r"Truth, $n_{trk} \geq 2$")
    draw(ax, hl["pvf"], PVF_C, "o", True, "PV-Finder (peaks)")
    draw(ax, hl["pvf_gnn"], PVF_C, "o", False, r"PV-Finder + GNN ($\geq 2$ tracks)")
    draw(ax, hl["amvf"], AMVF_C, "s", True, r"AMVF ($\geq 2$ tracks)")
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel("Vertices per event")
    ax.set_xlim(0, 215)
    ax.set_ylim(0, 190)
    desc(ax, r"r16443, 25 000 events, $\mu$ flat 0-200")
    ax.legend(loc="lower right", fontsize="x-small", frameon=False)
    save_figure(fig, OUT / "item5", "item5_nvtx_vs_mu_hllhc")

    fig, ax = plt.subplots(figsize=(8, 6))
    m = lo["mc"]
    draw(ax, m["truth"], TRUTH_C, "*", True, r"Run 2 MC: truth, $n_{trk} \geq 2$")
    draw(ax, m["pvf"], PVF_C, "o", True, "Run 2 MC: PV-Finder (peaks)")
    draw(ax, m["pvf_gnn"], PVF_C, "o", False, r"Run 2 MC: PV-Finder + GNN ($\geq 2$ tracks)")  # fmt: skip
    draw(ax, m["amvf"], AMVF_C, "s", True, "Run 2 MC: AMVF")
    draw(ax, lo["run2"]["pvf"], "#009E73", "^", True, "Run 2 data: PV-Finder")
    draw(ax, lo["run2"]["amvf"], "#009E73", "^", False, "Run 2 data: AMVF")
    draw(ax, lo["run3"]["pvf"], "#CC79A7", "v", True, "Run 3 data: PV-Finder")
    draw(ax, lo["run3"]["amvf"], "#CC79A7", "v", False, "Run 3 data: AMVF")
    ax.set_xlabel(r"$\mu$")
    ax.set_ylabel("Vertices per event")
    ax.set_xlim(0, 80)
    ax.set_ylim(0, 60)
    atlas_label(ax, status="Internal", desc="Run 2 MC ($t\\bar{t}$) and 2018 data: 13 TeV\nRun 3 data: 13.6 TeV", desc_xy=(0.05, 0.88))  # fmt: skip
    ax.legend(loc="lower right", fontsize="x-small", frameon=False)
    save_figure(fig, OUT / "item5", "item5_nvtx_vs_mu_lowpu")
    res = {"hllhc_r16443": hl, "lowpu": lo}
    with open(OUT / "item5" / "item5_summary.json", "w") as f:
        json.dump(res, f, indent=1)
    print(json.dumps({"pu200": hl["pu200_mean"], "all": hl["all_mean"], "r16638": hl["r16638_pre_gnn_all_mu_mean"], **{k: v["mean"] for k, v in lo.items()}}, indent=1))  # fmt: skip


if __name__ == "__main__":
    main()
