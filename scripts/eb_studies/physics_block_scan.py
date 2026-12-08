"""Scan the light branches of a PVFinderData file in blocks, to see how events are ordered.

Per block of BLOCK entries: mu spectrum, PU200 count, beam z, tracks per event,
HS truth vertices per event, HS selected-track multiplicity, AMVF primaries,
truth vertices with >= 2 tracks. Also a duplicate check on an event fingerprint
(mu, NumRecoTrks, NumTruthVtx, HS truth z, first track z0 and pT).
Runs on lxplus (LCG_106 view) next to the EOS file:
    python3 -u physics_block_scan.py <file.root> <out.json>
One JSON line per block on stdout; the full result in <out.json>.
"""

import hashlib
import json
import sys

import awkward as ak
import numpy as np
import uproot

path, out = sys.argv[1], sys.argv[2]
BLOCK = 100_000
t = uproot.open(path)["PVFinderData"]
n = t.num_entries
br = [
    "ActualNumOfInt",
    "BeamPosZ",
    "BeamPosSigmaZ",
    "NumRecoTrks",
    "NumTruthVtx",
    "TruthVertex_type",
    "TruthVertex_nTracks",
    "TruthVertex_z",
    "RecoVertex_type",
]
blocks, seen, dup, ndup_within_first = [], {}, 0, 0
for start in range(0, n, BLOCK):
    a = t.arrays(br, entry_start=start, entry_stop=min(start + BLOCK, n), library="ak")
    f = t.arrays(
        ["RecoTrack_z0", "RecoTrack_pT"],
        entry_start=start,
        entry_stop=min(start + BLOCK, n),
        library="ak",
    )
    mu = ak.to_numpy(a["ActualNumOfInt"]).astype(float)
    tt, tn, tz = a["TruthVertex_type"], a["TruthVertex_nTracks"], a["TruthVertex_z"]
    nhs = ak.to_numpy(ak.sum(tt == 1, axis=1))
    hsn = ak.to_numpy(ak.fill_none(ak.firsts(tn[tt == 1]), -1))
    hsz = ak.to_numpy(ak.fill_none(ak.firsts(tz[tt == 1]), -999.0))
    z0 = ak.to_numpy(ak.fill_none(ak.firsts(f["RecoTrack_z0"]), -999.0))
    pt = ak.to_numpy(ak.fill_none(ak.firsts(f["RecoTrack_pT"]), -999.0))
    ntr = ak.to_numpy(a["NumRecoTrks"])
    ntv = ak.to_numpy(a["NumTruthVtx"])
    for k in range(len(mu)):
        key = hashlib.blake2b(
            np.array(
                [mu[k], ntr[k], ntv[k], hsz[k], z0[k], pt[k]], dtype=np.float64
            ).tobytes(),
            digest_size=12,
        ).digest()
        if key in seen:
            dup += 1
            if seen[key] < BLOCK:
                ndup_within_first += 1
        else:
            seen[key] = start + k
    h = hsn[nhs == 1]
    blocks.append(
        {
            "start": start,
            "n": int(len(mu)),
            "mu_min": float(mu.min()),
            "mu_mean": float(mu.mean()),
            "mu_max": float(mu.max()),
            "n_pu200": int(((mu >= 185) & (mu <= 215)).sum()),
            "beam_z_mean": float(ak.mean(a["BeamPosZ"])),
            "beam_sz_mean": float(ak.mean(a["BeamPosSigmaZ"])),
            "trk_mean": float(ntr.mean()),
            "truth_ge2_mean": float(ak.mean(ak.sum(tn >= 2, axis=1))),
            "frac_one_hs": float((nhs == 1).mean()),
            "frac_no_hs": float((nhs == 0).mean()),
            "hs_ntrk_mean": float(h.mean()) if len(h) else -1,
            "hs_ntrk_p50": float(np.median(h)) if len(h) else -1,
            "hs_ntrk_lt2": float((h < 2).mean()) if len(h) else -1,
            "frac_one_amvf_pv": float(
                (ak.to_numpy(ak.sum(a["RecoVertex_type"] == 1, axis=1)) == 1).mean()
            ),
            "hs_z_mean": float(hsz[nhs == 1].mean()),
            "hs_z_std": float(hsz[nhs == 1].std()),
        }
    )
    print(json.dumps(blocks[-1]), flush=True)
res = {
    "path": path,
    "n_entries": int(n),
    "n_duplicate_fingerprints": dup,
    "dups_of_first_block": ndup_within_first,
    "blocks": blocks,
}
json.dump(res, open(out, "w"), indent=1)
print("DONE", n, "dups", dup, flush=True)
