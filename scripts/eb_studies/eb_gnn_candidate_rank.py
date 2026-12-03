"""EB G17: where the correct candidate sits among a track's k = 20 kNN candidates.

Replays the GNN v2 freeze inference (``gnn.evaluation.chain_inference`` chunks:
PV-Finder peaks and the top-1 GNN edge per track) with the ROOT truth. No
inference. For each track the "correct candidate" is the one the oracle uses
(``chain_t_metrics``): the peak owned by the track's truth vertex under the
one-to-one ``priority_match`` (truth vertices with >= 2 tracks, largest first,
nearest free peak within 0.17 mm). This is the same labelling the v3 candidate
training graphs use.

Per track it records:

* the |dz| rank (1 = nearest) of the correct candidate among all peaks; the
  k = 20 graph keeps ranks <= 20 (all peaks when there are <= 20);
* the side rank: peaks are split at the track z0 into below / above, and
  counted outward from z0 (1 = nearest on that side); "n on each side" keeps
  side ranks <= n;
* the number of edges the track would have under each cut;
* the same two ranks for the GNN top-1 target, and its score.

Writes ``rank_summary.json`` (inclusive and PU200 = mu in [185, 215.5]) and the
rank histograms.

Usage (repo root, inside tmux):
    PYTHONPATH=src python -u scripts/eb_studies/eb_gnn_candidate_rank.py \\
        --infer outputs/11_12_2026_output/gnn_v2_freeze/infer/test_s8 \\
        --out outputs/12_02_2026_output/eb_gnn_prov/A1 --workers 4
"""

from __future__ import annotations

import argparse
import json
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import awkward as ak
import numpy as np
import uproot

from gnn.data.chain_training_graphs import priority_match
from gnn.evaluation import hs_metrics as hm

KNN = 20
WINDOW = 0.17
T_CUT = 0.94
GNN = "v2e527"
MAX_RANK = 200
DZ_CUTS = (2, 3, 4, 6, 8, 10, 15, 20)
SIDE_CUTS = (1, 2, 3, 5)
BINS = {"inclusive": (0.0, 1e9), "PU200 (185-215)": (185.0, 215.5)}
BRANCHES = [
    "ActualNumOfInt", "RecoTrack_z0", "TruthVertex_z", "TruthVertex_nTracks",
    "TruthVertex_assocTracks",
]  # fmt: skip


def ranks(z0: np.ndarray, peaks: np.ndarray, cand: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """(|dz| rank, side rank) of candidate ``cand`` per track, 1-based; 0 if cand < 0."""
    dz = np.abs(z0[:, None] - peaks[None, :])
    ok = cand >= 0
    c = np.maximum(cand, 0)
    dc = dz[np.arange(len(z0)), c]
    r_dz = 1 + (dz < dc[:, None]).sum(1)
    above = peaks[c] >= z0
    same = (peaks[None, :] >= z0[:, None]) == above[:, None]
    r_side = 1 + (same & (dz < dc[:, None])).sum(1)
    return np.where(ok, r_dz, 0), np.where(ok, r_side, 0)


def process(path: str, root: str) -> dict[str, np.ndarray]:
    """Per-track records for one inference chunk."""
    with np.load(path) as f:
        z = {k: f[k] for k in f.files}
    ent, toff, poff = z["entries"], z["track_offsets"], z["peak_offsets"]
    tree = uproot.open(root)["PVFinderData"]
    lo = int(ent[0])
    data = tree.arrays(BRANCHES, entry_start=lo, entry_stop=int(ent[-1]) + 1)
    cols: dict[str, list[np.ndarray]] = {
        k: []
        for k in ("mu", "cls", "r_dz", "r_side", "g_dz", "g_side", "score",
                  "g_ok", "n_below", "n_above", "n_peaks")
    }  # fmt: skip
    for i, e in enumerate(ent):
        ev = data[int(e) - lo]
        mu = float(ev["ActualNumOfInt"])
        if mu != z["mu"][i]:
            raise ValueError(f"entry {e}: mu differs")
        z0 = ak.to_numpy(ev["RecoTrack_z0"]).astype(np.float64)
        nt = len(z0)
        if nt != z["n_tracks"][i]:
            raise ValueError(f"entry {e}: track count differs")
        tz = ak.to_numpy(ev["TruthVertex_z"]).astype(np.float64)
        tn = ak.to_numpy(ev["TruthVertex_nTracks"]).astype(np.int64)
        truth = hm.track_truth_labels(
            ak.to_numpy(ak.flatten(ev["TruthVertex_assocTracks"])), tn, nt
        )
        peaks = z["peak_z"][poff[i] : poff[i + 1]].astype(np.float64)
        tg = z[f"targets_{GNN}"][toff[i] : toff[i + 1]]
        sc = z[f"scores_{GNN}"][toff[i] : toff[i + 1]]
        owner = priority_match(peaks, tz, tn, WINDOW)
        tv = np.maximum(truth, 0)
        correct = np.where(truth >= 0, owner[tv], -1)
        # cls: 0 unlabelled, 1 truth vertex < 2 tracks, 2 truth vertex owns no
        # peak, 3 has a correct candidate
        cls = np.where(
            truth < 0, 0, np.where(tn[tv] < 2, 1, np.where(correct < 0, 2, 3))
        )
        if len(peaks) == 0:
            continue
        r_dz, r_side = ranks(z0, peaks, correct)
        g_dz, g_side = ranks(z0, peaks, tg)
        n_above = (peaks[None, :] >= z0[:, None]).sum(1)
        cols["mu"].append(np.full(nt, mu))
        cols["cls"].append(cls)
        cols["r_dz"].append(r_dz)
        cols["r_side"].append(r_side)
        cols["g_dz"].append(g_dz)
        cols["g_side"].append(g_side)
        cols["score"].append(sc)
        cols["g_ok"].append((tg >= 0) & (tg == correct))
        cols["n_above"].append(n_above)
        cols["n_below"].append(len(peaks) - n_above)
        cols["n_peaks"].append(np.full(nt, len(peaks)))
    return {k: np.concatenate(v) for k, v in cols.items()}


def summarise(r: dict[str, np.ndarray]) -> dict:
    """Fractions and edge reductions for one mu bin."""
    cls, rd, rs = r["cls"], r["r_dz"], r["r_side"]
    lab = cls > 0
    has = cls == 3
    n_lab, n_has = int(lab.sum()), int(has.sum())
    npk = r["n_peaks"]
    e20 = np.minimum(KNN, npk).sum()
    out: dict = {
        "n_tracks": len(cls),
        "n_truth_labelled": n_lab,
        "n_unlabelled": int((cls == 0).sum()),
        "n_lab_truth_lt2": int((cls == 1).sum()),
        "n_lab_no_owned_candidate": int((cls == 2).sum()),
        "n_lab_with_correct_candidate": n_has,
        "mean_peaks_per_track_event": float(npk.mean()),
        "edges_k20_per_track": float(e20 / len(cls)),
        "correct_not_in_k20_frac_of_with_cand": float((has & (rd > KNN)).sum() / n_has),
    }
    hist = np.bincount(np.minimum(rd[has], MAX_RANK + 1), minlength=MAX_RANK + 2)
    out["dz_rank_hist_1_to_20"] = [int(x) for x in hist[1 : KNN + 1]]
    out["dz_rank_gt20"] = int(hist[KNN + 1 :].sum())
    out["dz_rank_cumfrac_1_to_20"] = [
        float(x) for x in np.cumsum(hist[1 : KNN + 1]) / n_has
    ]
    sh = np.bincount(np.minimum(rs[has], 21), minlength=22)
    out["side_rank_hist_1_to_20"] = [int(x) for x in sh[1:21]]
    out["side_rank_gt20"] = int(sh[21])
    cuts: dict = {}
    for k in DZ_CUTS:
        lost = has & (rd > k)
        cuts[f"dz_rank<={k}"] = {
            "lost_frac_of_with_cand": float(lost.sum() / n_has),
            "lost_frac_of_labelled": float(lost.sum() / n_lab),
            "extra_lost_vs_k20_frac_of_with_cand": float(
                (has & (rd > k) & (rd <= KNN)).sum() / n_has
            ),
            "edges_rel_k20": float(np.minimum(k, npk).sum() / e20),
        }
    for n in SIDE_CUTS:
        lost = has & (rs > n)
        edges = np.minimum(n, r["n_below"]) + np.minimum(n, r["n_above"])
        cuts[f"side<={n}"] = {
            "lost_frac_of_with_cand": float(lost.sum() / n_has),
            "lost_frac_of_labelled": float(lost.sum() / n_lab),
            "extra_lost_vs_k20_frac_of_with_cand": float(
                (lost & (rd <= KNN)).sum() / n_has
            ),
            "edges_rel_k20": float(edges.sum() / e20),
            "edges_per_track": float(edges.mean()),
        }
    out["cuts"] = cuts
    asg = (r["score"] >= T_CUT) & (r["g_dz"] > 0)
    na = int(asg.sum())
    g = {"t": T_CUT, "n_assigned": na, "assigned_frac_of_tracks": na / len(cls)}
    for k in (1, 2, 3, 6, 10):
        sel = asg & (r["g_dz"] > k)
        g[f"frac_dz_rank>{k}"] = float(sel.sum() / na)
        g[f"correct_frac_among_dz_rank>{k}"] = (
            float((sel & r["g_ok"]).sum() / sel.sum()) if sel.sum() else None
        )
    for n in (1, 2, 3, 5):
        sel = asg & (r["g_side"] > n)
        g[f"frac_side>{n}"] = float(sel.sum() / na)
        g[f"correct_frac_among_side>{n}"] = (
            float((sel & r["g_ok"]).sum() / sel.sum()) if sel.sum() else None
        )
    g["dz_rank_hist_1_to_20"] = [
        int(x) for x in np.bincount(r["g_dz"][asg], minlength=KNN + 1)[1 : KNN + 1]
    ]
    out["gnn_assigned"] = g
    return out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--infer", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--max-chunks", type=int, default=0)
    a = ap.parse_args()
    meta = json.loads((a.infer / "metadata.json").read_text())
    if meta["knn"] != KNN:
        raise ValueError("inference was not k = 20")
    paths = sorted(str(p) for p in a.infer.glob("chunk_*.npz") if ".tmp" not in p.name)
    if a.max_chunks:
        paths = paths[: a.max_chunks]
    with ProcessPoolExecutor(a.workers) as ex:
        parts = list(ex.map(process, paths, [meta["root"]] * len(paths)))
    allr = {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}
    res = {
        "infer": str(a.infer), "root": meta["root"], "entries": meta["entries_spec"],
        "density": meta["density"]["name"] if "name" in meta["density"] else None,
        "gnn": GNN, "n_chunks": len(paths), "window_mm": WINDOW,
    }  # fmt: skip
    for name, (lo, hi) in BINS.items():
        m = (allr["mu"] >= lo) & (allr["mu"] < hi)
        res[name] = summarise({k: v[m] for k, v in allr.items()})
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "rank_summary.json").write_text(json.dumps(res, indent=2) + "\n")
    print(json.dumps({k: res[k] for k in BINS}, indent=1)[:4000], flush=True)


if __name__ == "__main__":
    main()
