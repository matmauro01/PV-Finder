"""Why the score cut loses the HS selection: look at the events that flip.

For one inference shard, events where the HS is selected at t = 0 but not at
t = 0.94 ("flipped") are compared with events selected at both cuts. For each
event, on the reconstructed peak nearest the HS truth z (within 0.1 mm):
  - lead_cut: one of the two leading-pT HS truth tracks above 20 GeV (the muons
    in Z->mumu) is assigned to that peak by the GNN but scores below 0.94;
  - frac_lost: fraction of the peak's sum pT^2 at t = 0 that the cut removes.

Usage: python physics_flip_diag.py <root> <infer_shard_dir> <metrics_npz> <n_chunks>
"""

from __future__ import annotations

import glob
import sys

import awkward as ak
import numpy as np
import uproot

T = 0.94


def main() -> None:
    root, idir, mpath, nch = sys.argv[1], sys.argv[2], sys.argv[3], int(sys.argv[4])
    m = np.load(mpath)
    sel, mev = m["sel"], m["events"]
    sel_by_entry = {
        int(e): (int(s[0, 3]), int(s[1, 3])) for e, s in zip(mev[:, 0], sel)
    }
    t = uproot.open(root)["PVFinderData"]
    rows = []  # (flip_class, lead_cut, frac_lost)
    for c in sorted(glob.glob(f"{idir}/chunk_*.npz"))[:nch]:
        d = np.load(c)
        ent = d["entries"]
        a = t.arrays(
            [
                "RecoTrack_pT",
                "TruthVertex_type",
                "TruthVertex_z",
                "TruthVertex_assocTracks",
            ],
            entry_start=int(ent.min()),
            entry_stop=int(ent.max()) + 1,
            library="ak",
        )
        for k, e in enumerate(ent):
            if int(e) not in sel_by_entry:
                raise KeyError(f"entry {e} missing from metrics")
            s0, s94 = sel_by_entry[int(e)]
            if not s0:
                continue  # only events where t = 0 selects the HS
            j = int(e - ent.min())
            tt = ak.to_numpy(a["TruthVertex_type"][j])
            if (tt == 1).sum() != 1:
                continue
            h = int(np.flatnonzero(tt == 1)[0])
            hz = float(a["TruthVertex_z"][j][h])
            hs = ak.to_numpy(a["TruthVertex_assocTracks"][j][h]).astype(int)
            pt = ak.to_numpy(a["RecoTrack_pT"][j]) / 1000.0
            t0, t1 = d["track_offsets"][k], d["track_offsets"][k + 1]
            p0, p1 = d["peak_offsets"][k], d["peak_offsets"][k + 1]
            if t1 - t0 != len(pt):
                raise ValueError(f"track count mismatch in entry {e}")
            tgt, sc = d["targets_v2e527"][t0:t1], d["scores_v2e527"][t0:t1]
            pz = d["peak_z"][p0:p1]
            if len(pz) == 0:
                continue
            ip = int(np.argmin(np.abs(pz - hz)))
            if abs(pz[ip] - hz) >= 0.1:
                continue
            on = tgt == ip
            kept = on & (sc >= T)
            lead = hs[np.argsort(-pt[hs])][:2]
            lead = lead[pt[lead] > 20]
            lead_cut = bool(np.any(on[lead] & (sc[lead] < T)))
            s2_all = float((pt[on] ** 2).sum())
            frac_lost = 1 - float((pt[kept] ** 2).sum()) / s2_all if s2_all > 0 else 0.0
            rows.append((0 if s94 else 1, lead_cut, frac_lost))
    r = np.array(rows, dtype=float)
    for cls, name in (
        (1, "flipped (selected at t=0, lost at t=0.94)"),
        (0, "selected at both"),
    ):
        x = r[r[:, 0] == cls]
        if not len(x):
            continue
        print(
            f"{name}: n={len(x)}  leading HS track >20 GeV cut: {100 * x[:, 1].mean():.1f}%  "
            f"median sum-pT2 lost: {100 * np.median(x[:, 2]):.1f}%  "
            f"lost >50%: {100 * (x[:, 2] > 0.5).mean():.1f}%"
        )


if __name__ == "__main__":
    main()
