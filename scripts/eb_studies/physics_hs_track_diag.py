"""Why the HS is selected less often after the GNN: per-track look at HS tracks.

For the first N events of one inference part: HS truth tracks (TruthVertex_type == 1),
split by pT (> 10 GeV: leptons / hard tracks; <= 10 GeV), and for each:
  - GNN top-1 score and whether the top-1 target is the peak nearest the HS truth z
    (within 0.1 mm);
  - whether the track is kept at t = 0.94 on that peak;
  - whether AMVF has it on its primary (RecoVertex_type == 1) vertex.
Usage (repo root):
    python scripts/eb_studies/physics_hs_track_diag.py <root> <infer_dir> <n_chunks>
"""

import glob
import sys

import awkward as ak
import numpy as np
import uproot

root, idir, nch = sys.argv[1], sys.argv[2], int(sys.argv[3])
T = 0.94
chunks = sorted(glob.glob(f"{idir}/chunk_*.npz"))[:nch]
t = uproot.open(root)["PVFinderData"]
rows = {"hi": [], "lo": []}  # (score, on_hs_peak, kept, amvf_has)
ev_rows = []
for c in chunks:
    d = np.load(c)
    ent = d["entries"]
    a = t.arrays(
        [
            "RecoTrack_pT",
            "TruthVertex_type",
            "TruthVertex_z",
            "TruthVertex_assocTracks",
            "RecoVertex_type",
            "RecoVertex_assocTracks",
        ],
        entry_start=int(ent.min()),
        entry_stop=int(ent.max()) + 1,
        library="ak",
    )
    for k, e in enumerate(ent):
        j = int(e - ent.min())
        tt = ak.to_numpy(a["TruthVertex_type"][j])
        if (tt == 1).sum() != 1:
            continue
        h = int(np.flatnonzero(tt == 1)[0])
        hz = float(a["TruthVertex_z"][j][h])
        hs_trk = ak.to_numpy(a["TruthVertex_assocTracks"][j][h]).astype(int)
        pt = ak.to_numpy(a["RecoTrack_pT"][j]) / 1000.0
        rt = ak.to_numpy(a["RecoVertex_type"][j])
        amvf_pv = set(
            ak.to_numpy(a["RecoVertex_assocTracks"][j][int(np.flatnonzero(rt == 1)[0])])
            .astype(int)
            .tolist()
        )
        t0, t1 = d["track_offsets"][k], d["track_offsets"][k + 1]
        p0, p1 = d["peak_offsets"][k], d["peak_offsets"][k + 1]
        tgt, sc = d["targets_v2e527"][t0:t1], d["scores_v2e527"][t0:t1]
        assert t1 - t0 == len(pt) == int(d["n_tracks"][k]), (e, t1 - t0, len(pt))
        pz = d["peak_z"][p0:p1]
        if len(pz) == 0:
            continue
        ip = int(np.argmin(np.abs(pz - hz)))
        hs_peak = ip if abs(pz[ip] - hz) < 0.1 else -99
        nhi = 0
        for i in hs_trk:
            on = tgt[i] == hs_peak
            kept = on and sc[i] >= T
            key = "hi" if pt[i] > 10 else "lo"
            nhi += key == "hi"
            rows[key].append((float(sc[i]), bool(on), bool(kept), i in amvf_pv))
        ev_rows.append((len(hs_trk), nhi))
for key, r in rows.items():
    r = np.array(r, dtype=float)
    if not len(r):
        continue
    print(
        f"HS tracks pT {'> 10' if key == 'hi' else '<= 10'} GeV: n={len(r)}  "
        f"GNN top-1 on HS peak {100 * r[:, 1].mean():.1f}%  kept at t=0.94 {100 * r[:, 2].mean():.1f}%  "
        f"AMVF primary has it {100 * r[:, 3].mean():.1f}%  median score {np.median(r[:, 0]):.3f}  "
        f"score<0.94 given on-peak {100 * ((r[:, 1] == 1) & (r[:, 0] < T)).sum() / max(1, (r[:, 1] == 1).sum()):.1f}%"
    )
ev = np.array(ev_rows)
print(
    "events",
    len(ev),
    "with >=1 HS track above 10 GeV:",
    int((ev[:, 1] > 0).sum()),
    " >=2:",
    int((ev[:, 1] >= 2).sum()),
)
