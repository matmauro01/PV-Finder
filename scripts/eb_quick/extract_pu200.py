"""Per-event inputs for the EB quick numbers at PU200 (no inference).

For each held-out file (r16443, r16638) this joins the saved PV-Finder peaks
of the frozen s8 evaluation (``fair_<tag>/cache_<tag>.npz``: counted peaks,
AMVF vertices with nTrk >= 2 and truth with n_trk >= 2 on the 185 <= mu <= 215
events) with the ROOT truth: every stored truth vertex (z, n_trk, type, and
the pT sum of the reconstructed tracks truth-matched to it via
``TruthVertex_assocTracks``). The cache's AMVF and n_trk >= 2 truth lists are
checked against the ROOT file event by event.

Run (repo root, venv):
    PYTHONPATH=src python -u scripts/eb_quick/extract_pu200.py \
        --out outputs/12_02_2026_output/eb_quick/inputs
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

FAIR = (
    "outputs/11_12_2026_output/hllhc_final/h1_vertex_finding/fair_{tag}/cache_{tag}.npz"
)
ROOT = "data/run4_all_etas/Run4_MC21_ITk_LatestJuly2026/ATLAS_PVFinderData_601229_e8481_s4494_{tag}_PU200.root"  # fmt: skip
BRANCHES = [
    "ActualNumOfInt",
    "TruthVertex_z",
    "TruthVertex_nTracks",
    "TruthVertex_type",
    "TruthVertex_assocTracks",
    "RecoTrack_pT",
    "RecoVertex_z",
    "RecoVertex_nTracks",
]


def seg(z: np.ndarray, off: np.ndarray, i: int) -> np.ndarray:
    """Slice event i of a flat array with offsets."""
    return z[off[i] : off[i + 1]]


def extract(tag: str) -> dict[str, np.ndarray]:
    """Join the cache of one file with its ROOT truth; check consistency."""
    c = np.load(FAIR.format(tag=tag))
    ev_idx = c["event_idx"]
    tree = uproot.open(ROOT.format(tag=tag))["PVFinderData"]
    hi = int(ev_idx.max()) + 1
    data = tree.arrays(BRANCHES, entry_stop=hi, library="ak")
    tz, tn, tt, tpt, toff = [], [], [], [], [0]
    for i, e in enumerate(ev_idx):
        ev = data[int(e)]
        if float(ev["ActualNumOfInt"]) != float(c["mu"][i]):
            raise ValueError(f"{tag} entry {e}: mu differs from the cache")
        z = ak.to_numpy(ev["TruthVertex_z"]).astype(np.float32)
        n = ak.to_numpy(ev["TruthVertex_nTracks"]).astype(np.int64)
        pt = ak.to_numpy(ev["RecoTrack_pT"]).astype(np.float64)
        assoc = ak.to_numpy(ak.flatten(ev["TruthVertex_assocTracks"])).astype(np.int64)
        if n.sum() != len(assoc):
            raise ValueError(f"{tag} entry {e}: nTracks does not match assocTracks")
        owner = np.repeat(np.arange(len(n)), n)
        sumpt = np.bincount(owner, weights=pt[assoc], minlength=len(n)) / 1000.0
        if not np.array_equal(np.sort(z[n >= 2]), np.sort(seg(c["truth_ge2_z"], c["truth_ge2_off"], i))):  # fmt: skip
            raise ValueError(
                f"{tag} entry {e}: n_trk >= 2 truth differs from the cache"
            )
        az = ak.to_numpy(ev["RecoVertex_z"]).astype(np.float32)
        an = ak.to_numpy(ev["RecoVertex_nTracks"])
        if not np.array_equal(np.sort(az[an >= 2]), np.sort(seg(c["amvf_z"], c["amvf_off"], i))):  # fmt: skip
            raise ValueError(f"{tag} entry {e}: AMVF list differs from the cache")
        tz.append(z)
        tn.append(n)
        tt.append(ak.to_numpy(ev["TruthVertex_type"]).astype(np.int64))
        tpt.append(sumpt)
        toff.append(toff[-1] + len(z))
    return {
        "event_idx": ev_idx,
        "mu": c["mu"],
        "pvf_z": c["pvf_z"],
        "pvf_off": c["pvf_off"],
        "amvf_z": c["amvf_z"],
        "amvf_off": c["amvf_off"],
        "truth_z": np.concatenate(tz),
        "truth_ntrk": np.concatenate(tn),
        "truth_type": np.concatenate(tt),
        "truth_sumpt_gev": np.concatenate(tpt),
        "truth_off": np.asarray(toff, np.int64),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    info = {}
    for tag in ("r16443", "r16638"):
        d = extract(tag)
        np.savez(out / f"pu200_{tag}.npz", **d)
        info[tag] = {
            "n_events": int(len(d["event_idx"])),
            "n_truth_stored": int(len(d["truth_z"])),
            "n_truth_ge2": int((d["truth_ntrk"] >= 2).sum()),
            "n_hs": int((d["truth_type"] == 1).sum()),
            "n_pvf": int(len(d["pvf_z"])),
            "n_amvf": int(len(d["amvf_z"])),
            "checks": "mu, n_trk>=2 truth set and AMVF nTrk>=2 set equal the cache in every event",
        }
        print(tag, json.dumps(info[tag]), flush=True)
    with open(out / "inputs.json", "w") as f:
        json.dump(info, f, indent=1)


if __name__ == "__main__":
    main()
