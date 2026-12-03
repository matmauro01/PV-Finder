#!/usr/bin/env python3
"""Inspect a PVFinderData ntuple before the frozen-chain evaluation runs on it.

Checks that the file has the branch layout the converter, the density model and
the chain evaluation read (the 49-branch July-2026 all-eta layout), records
DSID and AMI tags parsed from the path, and measures every quantity that could
make a new physics sample behave differently from the ttbar training samples:

* pile-up spectrum (nominal mu = 200 or flat), and the 185 <= mu <= 215 count;
* beam spot (the chain assumes BeamPosZ = 0, no subtraction);
* track selection (pT >= 0.9 GeV, |d0| <= 1 mm, sigma(d0) <= 0.35 mm,
  |z0| <= 200 mm), |eta| reach, tracks per event and per 40 mm sub-event;
* the hard scatter: events with exactly one TruthVertex_type == 1, its
  selected-track multiplicity, events with none (no selected HS track);
* AMVF: exactly one stored primary (RecoVertex_type == 1) per event;
* truth association: no track claimed by two truth vertices (the chain raises).

Light branches and the truth association are read for every event, the other
track branches for the first ``--track-events`` events. Entries the chain
cannot process (no reconstructed track, not exactly one AMVF primary, more
than one HS truth vertex, a track on two truth vertices) are listed under
``excluded_entries`` with the reason; the driver drops them and reports the
count. Writes ``inspect.json``; prints the flags.

    python -u scripts/physics_sample_inspect.py --root <f1.root> [<f2.root> ...] \
        --out <dir>/inspect.json
"""

from __future__ import annotations

import argparse
import json
import re
from pathlib import Path
from typing import Any

import awkward as ak
import numpy as np
import uproot

EXPECTED = {
    "BeamPosX", "BeamPosY", "BeamPosZ", "BeamPosR", "BeamPosSigmaX", "BeamPosSigmaY",
    "BeamPosSigmaXY", "BeamPosSigmaZ", "ActualNumOfInt", "NumRecoVtx", "NumTruthVtx",
    "NumRecoTrks", "RecoVertex_x", "RecoVertex_y", "RecoVertex_z", "RecoVertex_chisq",
    "RecoVertex_type", "RecoVertex_assocTracks", "RecoVertex_nTracks", "RecoVertex_ErrX",
    "RecoVertex_ErrY", "RecoVertex_ErrZ", "TruthVertex_x", "TruthVertex_y",
    "TruthVertex_z", "TruthVertex_assocTracks", "TruthVertex_nTracks", "TruthVertex_cat",
    "TruthVertex_type", "RecoTrack_x0", "RecoTrack_y0", "RecoTrack_z0", "RecoTrack_d0",
    "RecoTrack_pT", "RecoTrack_eta", "RecoTrack_phi", "RecoTrack_theta",
    "RecoTrack_chisq", "RecoTrack_ErrD0", "RecoTrack_ErrZ0", "RecoTrack_ErrD0Z0",
    "RecoTrack_Time", "RecoTrack_TimeResolution", "KernelA_zdata", "KernelA_xmax",
    "KernelA_ymax", "KernelB_zdata", "KernelB_xmax", "KernelB_ymax",
}  # fmt: skip
# Branches the evaluation chain reads (converter, chain_inference, chain_t_metrics).
USED = {
    "ActualNumOfInt", "BeamPosX", "BeamPosY", "BeamPosZ", "BeamPosSigmaX",
    "RecoTrack_pT", "RecoTrack_d0", "RecoTrack_z0", "RecoTrack_phi", "RecoTrack_theta",
    "RecoTrack_ErrD0", "RecoTrack_ErrZ0", "RecoTrack_ErrD0Z0", "TruthVertex_z",
    "TruthVertex_nTracks", "TruthVertex_assocTracks", "TruthVertex_type",
    "RecoVertex_x", "RecoVertex_y", "RecoVertex_z", "RecoVertex_type",
    "RecoVertex_nTracks", "RecoVertex_assocTracks",
}  # fmt: skip
TRAINING_TAGS = {"s": "s4494", "r": ("r16438", "r16633", "r16443", "r16638")}
LIGHT = [
    "ActualNumOfInt", "BeamPosZ", "BeamPosSigmaZ", "NumRecoTrks",
    "TruthVertex_type", "TruthVertex_nTracks", "RecoVertex_type", "RecoVertex_nTracks",
]  # fmt: skip
TRACK = ["RecoTrack_pT", "RecoTrack_d0", "RecoTrack_z0", "RecoTrack_eta",
         "RecoTrack_ErrD0", "TruthVertex_assocTracks"]  # fmt: skip
SUB_EDGES = np.linspace(-240.0, 240.0, 13)  # 12 sub-events of 40 mm
MAX_TRACKS_PER_SUB = 1536  # docs/data/run_4_all_etas.md


def parse_tags(path: str) -> dict[str, Any]:
    """DSID and e/s/r tags from a grid or local file path."""
    dsid = re.findall(r"(?:^|[._])(\d{6})(?=[._])", path)
    tags = {k: sorted(set(re.findall(rf"(?<![A-Za-z0-9]){k}\d{{4,5}}(?![0-9])", path)))
            for k in "esr"}  # fmt: skip
    s_ok = tags["s"] == [TRAINING_TAGS["s"]] if tags["s"] else None
    return {"dsid": sorted(set(dsid)), "tags": tags, "s_tag_matches_training": s_ok,
            "r_tag_in_training_family": (all(r in TRAINING_TAGS["r"] for r in tags["r"])
                                         if tags["r"] else None)}  # fmt: skip


def quantiles(x: np.ndarray) -> dict[str, float]:
    """min / mean / percentiles / max of a 1-D array (empty-safe)."""
    x = np.asarray(x, dtype=np.float64)
    if not len(x):
        return {"n": 0}
    q = np.percentile(x, [1, 50, 99])
    return {"n": int(len(x)), "min": float(x.min()), "mean": float(x.mean()),
            "p01": float(q[0]), "p50": float(q[1]), "p99": float(q[2]),
            "max": float(x.max())}  # fmt: skip


def inspect_file(path: str, track_events: int) -> dict[str, Any]:
    """All checks for one file."""
    tree = uproot.open(path)["PVFinderData"]
    keys = set(tree.keys())
    n = int(tree.num_entries)
    out: dict[str, Any] = {
        "path": str(Path(path).resolve()), "n_events": n, **parse_tags(path),
        "missing_branches": sorted(EXPECTED - keys), "extra_branches": sorted(keys - EXPECTED),
        "missing_used_branches": sorted(USED - keys),
    }  # fmt: skip
    if out["missing_used_branches"]:
        return out
    a = tree.arrays(LIGHT, library="ak")
    mu = ak.to_numpy(a["ActualNumOfInt"]).astype(np.float64)
    ttype, tn = a["TruthVertex_type"], a["TruthVertex_nTracks"]
    n_hs = ak.to_numpy(ak.sum(ttype == 1, axis=1))
    hs_ntrk = ak.to_numpy(ak.fill_none(ak.firsts(tn[ttype == 1]), -1)).astype(np.int64)
    n_prim = ak.to_numpy(ak.sum(a["RecoVertex_type"] == 1, axis=1))
    out["mu"] = quantiles(mu)
    out["mu_integer_spread"] = float(np.max(np.abs(mu - np.round(mu))))
    out["n_pu200"] = int(((mu >= 185) & (mu <= 215)).sum())
    out["mu_hist_10"] = np.histogram(mu, bins=np.arange(0, 230, 10))[0].tolist()
    out["beam_z"] = quantiles(ak.to_numpy(a["BeamPosZ"]))
    out["beam_sigma_z"] = quantiles(ak.to_numpy(a["BeamPosSigmaZ"]))
    out["tracks_per_event"] = quantiles(ak.to_numpy(a["NumRecoTrks"]))
    out["truth_ge2_per_event"] = quantiles(ak.to_numpy(ak.sum(tn >= 2, axis=1)))
    out["amvf_ge2_per_event"] = quantiles(ak.to_numpy(ak.sum(a["RecoVertex_nTracks"] >= 2, axis=1)))  # fmt: skip
    out["events_n_hs"] = {str(k): int((n_hs == k).sum()) for k in np.unique(n_hs)}
    out["events_n_amvf_primary"] = {str(k): int((n_prim == k).sum()) for k in np.unique(n_prim)}  # fmt: skip
    h = hs_ntrk[n_hs == 1]
    out["hs_ntrk"] = quantiles(h)
    edges = [0, 1, 2, 5, 10, 20, 50, 10**9]
    out["hs_ntrk_bins"] = {f"{lo}-{hi - 1}" if hi < 10**9 else f">={lo}": int(((h >= lo) & (h < hi)).sum())
                           for lo, hi in zip(edges[:-1], edges[1:])}  # fmt: skip
    m = min(track_events, n)
    t = tree.arrays(TRACK, entry_stop=m, library="ak")
    pt, d0, z0 = (ak.to_numpy(ak.flatten(t[k])) for k in ("RecoTrack_pT", "RecoTrack_d0", "RecoTrack_z0"))  # fmt: skip
    eta, ed0 = ak.to_numpy(ak.flatten(t["RecoTrack_eta"])), ak.to_numpy(ak.flatten(t["RecoTrack_ErrD0"]))  # fmt: skip
    out["track_sample_events"] = m
    out["track_pt_gev"] = quantiles(pt / 1000.0)
    out["track_abs_d0_mm"] = quantiles(np.abs(d0))
    out["track_sigma_d0_mm"] = quantiles(ed0)
    out["track_abs_z0_mm"] = quantiles(np.abs(z0))
    out["track_abs_eta"] = quantiles(np.abs(eta))
    out["frac_tracks_outside_selection"] = float(np.mean(
        (pt < 899.0) | (np.abs(d0) > 1.0001) | (ed0 > 0.3501) | (np.abs(z0) > 200.001)
    ))  # fmt: skip
    per_sub = [np.histogram(ak.to_numpy(z), SUB_EDGES)[0].max() if len(z) else 0
               for z in t["RecoTrack_z0"]]  # fmt: skip
    out["max_tracks_per_subevent"] = int(max(per_sub)) if per_sub else 0
    shared = []
    for k, x in enumerate(
        tree.iterate(["TruthVertex_assocTracks"], step_size=5000, library="ak")
    ):
        flat = x["TruthVertex_assocTracks"]
        for j, ev in enumerate(flat):
            f = ak.to_numpy(ak.flatten(ev))
            if len(f) != len(np.unique(f)):
                shared.append(5000 * k + j)
    out["events_with_shared_truth_track"] = len(shared)
    ntrk = ak.to_numpy(a["NumRecoTrks"])
    reasons = {
        "no_tracks": np.flatnonzero(ntrk == 0),
        "amvf_primary_not_one": np.flatnonzero(n_prim != 1),
        "more_than_one_hs": np.flatnonzero(n_hs > 1),
        "shared_truth_track": np.asarray(shared, dtype=np.int64),
    }
    out["excluded_entries"] = {k: v.astype(int).tolist() for k, v in reasons.items()}
    out["n_excluded"] = int(len(np.unique(np.concatenate(list(reasons.values())))))
    return out


def flags(r: dict[str, Any]) -> list[str]:
    """Human-readable warnings for anything that differs from the ttbar samples."""
    f = []
    if r["missing_branches"] or r["extra_branches"]:
        f.append(f"branch layout differs: missing {r['missing_branches']}, extra {r['extra_branches']}")  # fmt: skip
    if r["missing_used_branches"]:
        f.append(
            f"FATAL: branches the chain reads are missing: {r['missing_used_branches']}"
        )
        return f
    if r["s_tag_matches_training"] is False:
        f.append(f"s-tag {r['tags']['s']} differs from the training geometry s4494")
    if r["r_tag_in_training_family"] is False:
        f.append(f"r-tag {r['tags']['r']} outside the training family r16438/r16633 (r16443/r16638)")  # fmt: skip
    if not r["tags"]["s"] or not r["tags"]["r"]:
        f.append(
            "s- or r-tag not found in the path: record them from the grid dataset name"
        )
    if r["n_pu200"] < r["n_events"]:
        f.append(f"not all events at PU200: {r['n_pu200']} of {r['n_events']} in 185-215 (mu mean {r['mu']['mean']:.1f})")  # fmt: skip
    if abs(r["beam_z"]["max"]) > 1e-3 or abs(r["beam_z"]["min"]) > 1e-3:
        f.append(f"BeamPosZ is not 0 (range {r['beam_z']['min']:.3f}..{r['beam_z']['max']:.3f} mm): the chain does not subtract it")  # fmt: skip
    n_one = r["events_n_hs"].get("1", 0)
    if n_one < r["n_events"]:
        f.append(f"{r['n_events'] - n_one} events without exactly one HS truth vertex: {r['events_n_hs']} (excluded from HS denominators)")  # fmt: skip
    if r["n_excluded"]:
        f.append(f"{r['n_excluded']} entries excluded from the chain: "
                 + ", ".join(f"{k} {len(v)}" for k, v in r["excluded_entries"].items() if v))  # fmt: skip
    if r["frac_tracks_outside_selection"] > 1e-4:
        f.append(f"{100 * r['frac_tracks_outside_selection']:.3f}% of tracks outside the ITk table-5 selection")  # fmt: skip
    if r["max_tracks_per_subevent"] > MAX_TRACKS_PER_SUB:
        f.append(f"max tracks per 40 mm sub-event {r['max_tracks_per_subevent']} > {MAX_TRACKS_PER_SUB} (converter truncates)")  # fmt: skip
    if r["hs_ntrk"].get("n", 0) and r["hs_ntrk"]["p50"] < 10:
        f.append(f"low HS track multiplicity (median {r['hs_ntrk']['p50']:.0f}); quote HS metrics vs multiplicity")  # fmt: skip
    return f


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--root", nargs="+", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--track-events", type=int, default=2000)
    a = ap.parse_args()
    files = []
    for p in a.root:
        r = inspect_file(p, a.track_events)
        r["flags"] = flags(r)
        files.append(r)
        print(f"{p}: {r['n_events']} events, DSID {r['dsid']}, tags {r['tags']}")
        for x in r["flags"]:
            print(f"  FLAG: {x}")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"files": files}, indent=1) + "\n")
    if any(x.startswith("FATAL") for r in files for x in r["flags"]):
        raise SystemExit("fatal inspection flag; see above")


if __name__ == "__main__":
    main()
