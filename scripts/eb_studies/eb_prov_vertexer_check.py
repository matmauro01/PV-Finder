"""EB G12/G13: is the Run 2 simulation's reference vertexer IVF or AMVF?

Two signatures are measured on the stored reco vertices of each ntuple:

1. The signed pairwise separation dz of reco vertices in the same event
   (nTracks >= 2). ATL-PHYS-PUB-2019-015 (Fig. 6): IVF shows a wide depletion
   around 0 with a small excess at dz = 0 (split vertices); AMVF a narrower
   single dip with no central excess.
2. Track sharing. AMVF assigns a track to several vertices; IVF to at most one.
   Where `RecoVertex_assocTracks` exists, count tracks listed in more than one
   vertex. Otherwise compare sum(RecoVertex_nTracks) with NumRecoTrks.

Usage (repo root, inside tmux):
    venv/bin/python -u scripts/eb_studies/eb_prov_vertexer_check.py \
        --out outputs/12_02_2026_output/eb_gnn_prov/B2
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import awkward as ak
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import uproot  # noqa: E402

RUN2_DATA = (
    "data/run2/Run2_Data/user.rgarg.data18_13TeV.00364076.physics_ZeroBias.AOD1_EXT0/"
    "user.rgarg.49035490.EXT0._000002.ATLAS_PVFinderData_Run3Data.root"
)
ALLETA = "data/run4_all_etas/Run4_MC21_ITk_LatestJuly2026/"
SAMPLES: dict[str, tuple[str, int]] = {
    "run2_mc_sept2023": (
        "data/monte_carlo/ATLAS_PVFinderData_TruthMatched.root",
        20000,
    ),
    "run2_mc_july2023": (
        "/share/lazy/rocky/ATLAS_data/Latest_July2023/ATLAS_PVFinderData_TruthMatched.root",
        20000,
    ),
    "run2_mc_2021": ("/share/lazy/rocky/ATLAS_data/ATLAS_PVFinderData.root", 3000),
    "run2_data18": (RUN2_DATA, 20000),
    "run3_data": ("data/run3/file_3.root", 20000),
    "hllhc_r16443": (
        ALLETA + "ATLAS_PVFinderData_601229_e8481_s4494_r16443_PU200.root",
        1000,
    ),
}
EDGES = np.linspace(-6.0, 6.0, 601)  # 0.02 mm bins


def pair_dz(z: np.ndarray) -> np.ndarray:
    """All ordered pairwise separations (i != j) of one event's vertex z."""
    d = z[:, None] - z[None, :]
    return d[~np.eye(len(z), dtype=bool)]


def analyse(name: str, path: str, n_max: int) -> dict:
    """Histogram reco (and truth, if MC) pairwise dz and measure track sharing."""
    tree = uproot.open(path)["PVFinderData"]
    want = ["RecoVertex_z", "RecoVertex_nTracks", "RecoVertex_type", "NumRecoTrks"]
    want += ["ActualNumOfInt", "TruthVertex_z", "TruthVertex_nTracks"]
    keys = set(tree.keys())
    has_assoc = "RecoVertex_assocTracks" in keys
    if has_assoc:
        want.append("RecoVertex_assocTracks")
    want = [b for b in want if b in keys]
    n = min(n_max, tree.num_entries)
    arr = tree.arrays(want, entry_stop=n)
    h_reco = np.zeros(len(EDGES) - 1)
    h_truth = np.zeros(len(EDGES) - 1)
    n_shared = n_listed = n_unique = 0
    sum_ntrk = sum_trk = 0.0
    nvtx = []
    for i in range(n):
        z = np.asarray(arr["RecoVertex_z"][i], dtype=float)
        nt = np.asarray(arr["RecoVertex_nTracks"][i], dtype=float)
        keep = nt >= 2
        nvtx.append(int(keep.sum()))
        h_reco += np.histogram(pair_dz(z[keep]), EDGES)[0]
        tz = np.asarray(arr["TruthVertex_z"][i], dtype=float)
        if "TruthVertex_nTracks" in keys and len(tz):
            tn = np.asarray(arr["TruthVertex_nTracks"][i], dtype=float)
            h_truth += np.histogram(pair_dz(tz[tn >= 2]), EDGES)[0]
        sum_ntrk += float(nt.sum())
        sum_trk += float(arr["NumRecoTrks"][i])
        if has_assoc:
            flat = ak.to_numpy(ak.flatten(arr["RecoVertex_assocTracks"][i]))
            n_listed += len(flat)
            _, cnt = np.unique(flat, return_counts=True)
            n_shared += int((cnt > 1).sum())
            n_unique += len(cnt)
    types, tcount = np.unique(
        ak.to_numpy(ak.flatten(arr["RecoVertex_type"])), return_counts=True
    )
    res = {
        "file": path,
        "events": n,
        "mean_mu": float(np.mean(ak.to_numpy(arr["ActualNumOfInt"]))),
        "mean_reco_vtx_ntrk2": float(np.mean(nvtx)),
        "reco_vertex_types": {str(int(t)): int(c) for t, c in zip(types, tcount)},
        "sum_nTracks_over_NumRecoTrks": sum_ntrk / max(sum_trk, 1.0),
        "has_assocTracks": has_assoc,
        "h_reco": h_reco.tolist(),
        "h_truth": h_truth.tolist(),
    }
    if has_assoc:
        res["assoc_entries"] = n_listed
        res["tracks_in_more_than_one_vertex"] = n_shared
        res["assoc_entries_over_sum_nTracks"] = n_listed / max(sum_ntrk, 1.0)
        res["unique_assoc_tracks_over_NumRecoTrks"] = n_unique / max(sum_trk, 1.0)
    res.update(dip_metrics(h_reco))
    print(name, {k: v for k, v in res.items() if not k.startswith("h_")}, flush=True)
    return res


def dip_metrics(h: np.ndarray) -> dict[str, float]:
    """Plateau-normalised depth at 0 and dip half-width."""
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    ac = np.abs(c)
    plateau = h[(ac > 3.0) & (ac < 5.0)].mean()
    if plateau <= 0:
        return {}
    r = h / plateau
    centre = r[ac < 0.04].mean()  # |dz| < 0.04 mm
    ring = r[(ac > 0.1) & (ac < 0.3)].mean()  # 0.1-0.3 mm
    sm = np.convolve(r, np.ones(5) / 5, mode="same")
    pos = c > 0
    above = np.where(pos & (sm >= 0.5))[0]
    halfw = float(c[above[0]]) if len(above) else float("nan")
    return {
        "ratio_centre_absdz_lt_0p04": float(centre),
        "ratio_ring_0p1_0p3": float(ring),
        "central_excess_centre_over_ring": float(centre / ring)
        if ring > 0
        else float("nan"),
        "dip_half_width_mm": halfw,
    }


def plot(results: dict[str, dict], out: Path) -> None:
    """Overlay plateau-normalised reco dz shapes, full range and zoom."""
    c = 0.5 * (EDGES[1:] + EDGES[:-1])
    fig, axes = plt.subplots(1, 2, figsize=(12, 4.5))
    for name, r in results.items():
        h = np.asarray(r["h_reco"])
        plateau = h[(np.abs(c) > 3) & (np.abs(c) < 5)].mean()
        if plateau <= 0:
            continue
        for ax in axes:
            ax.step(c, h / plateau, where="mid", lw=1, label=f"{name} (reco)")
    h = np.asarray(results["run2_mc_sept2023"]["h_truth"])
    pl = h[(np.abs(c) > 3) & (np.abs(c) < 5)].mean()
    for ax in axes:
        ax.step(
            c, h / pl, where="mid", lw=1, color="grey", ls="--", label="Run 2 MC truth"
        )
        ax.set_xlabel("dz between vertex pairs [mm]")
        ax.set_ylabel("pairs / mean(3 < |dz| < 5 mm)")
        ax.grid(alpha=0.3)
    axes[1].set_xlim(-1.5, 1.5)
    axes[0].legend(fontsize=7)
    fig.tight_layout()
    fig.savefig(out / "reco_vertex_pair_dz.png", dpi=150)
    fig.savefig(out / "reco_vertex_pair_dz.pdf")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--only", nargs="*", default=None)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    results = {}
    for name, (path, n) in SAMPLES.items():
        if args.only and name not in args.only:
            continue
        results[name] = analyse(name, path, n)
    (args.out / "vertexer_check.json").write_text(json.dumps(results))
    summary = {
        k: {kk: vv for kk, vv in v.items() if not kk.startswith("h_")}
        for k, v in results.items()
    }
    (args.out / "vertexer_check_summary.json").write_text(json.dumps(summary, indent=1))
    if "run2_mc_sept2023" in results:
        plot(results, args.out)


if __name__ == "__main__":
    main()
