"""Build target histograms for the EB sensitivity studies (Nov 2026).

Four variants on one fixed subset of the s8 training split:
  nominal  A, B, C of the frozen HL-LHC targets, 0.04 mm bins
  bplus    B + delta, 0.04 mm bins
  bminus   B - delta, 0.04 mm bins
  bins002  nominal A, B, C, 0.02 mm bins (2000 bins per 40 mm interval)

The subset is a prefix of the s8 train (and val) index permutation
(np.random.default_rng(42) over the 6-file ConcatDataset, split 0.96/0.03/0.01),
so validation sub-events never enter training. Only channel 0 (n_trk >= 2) is
stored, because training uses labels[:, 0, :] only. Output: float16 .npy
memmaps aligned to the subset order, plus the subset index files.

The nominal target is built with root_to_h5._build_truth_histogram itself and
is compared bit-for-bit with the stored target_y_split[:, 0] for every subset
row. The 0.02 mm builder is a generalised copy, checked against the same
function at 0.04 mm before use.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import uproot
from scipy.special import ndtr

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from pv_finder.data import root_to_h5 as r2h  # noqa: E402

REPO = Path(__file__).resolve().parents[2]
CONFIG_FILES = [
    "ATLAS_PVFinderData_601229_e8481_s4494_r16438_PU200",
    "ATLAS_PVFinderData_601229_e8481_s4494_r16633_PU200",
    "ATLAS_PVFinderData_601237_e8481_s4494_r16633_PU200_1",
    "ATLAS_PVFinderData_601237_e8481_s4494_r16633_PU200_2",
    "ATLAS_PVFinderData_601237_e8481_s4494_r16633_PU200_3",
    "ATLAS_PVFinderData_601237_e8481_s4494_r16633_PU200_4",
]
H5_DIR = REPO / "data/run4_all_etas/PU200_alleta_h5"
A_NOM, B_NOM, C_NOM = 0.14318, 0.36200, -0.01797
NB = {"nominal": 1000, "bplus": 1000, "bminus": 1000, "bins002": 2000}


def build_hist_general(
    pv_z: np.ndarray,
    pv_ntrks: np.ndarray,
    abc: tuple[float, float, float],
    bin_width: float,
    half_span: int,
) -> np.ndarray:
    """Channel-0 full-event histogram, same formula as root_to_h5 at any bin width.

    ``half_span`` bins on each side of the vertex bin are filled (root_to_h5
    uses 5 at 0.04 mm, i.e. +-0.22 mm including the half bin).
    """
    a, b, c = abc
    total = int(round((r2h.Z_MAX - r2h.Z_MIN) / bin_width))
    bins_per_mm = total / (r2h.Z_MAX - r2h.Z_MIN)
    hist = np.zeros((2, total), dtype=np.float64)
    if len(pv_z) == 0:
        return hist[0]
    z = np.asarray(pv_z, dtype=np.float64)
    nt = np.asarray(pv_ntrks, dtype=np.int64)
    ntrks_safe = np.maximum(nt, 1).astype(np.float64)
    sigma = np.where(
        nt < r2h.NTRK_THRESHOLD,
        bin_width,
        np.maximum(a * np.power(ntrks_safe, -b) + c, 0.002),
    )
    nbin = np.floor((z - r2h.Z_MIN) * bins_per_mm).astype(np.int64)
    center = nbin / bins_per_mm + r2h.Z_MIN
    offs = np.arange(-half_span, half_span + 1)
    edges = np.array([-bin_width / 2, bin_width / 2])
    tmpl = bin_width * offs[np.newaxis, :] + edges[:, np.newaxis]
    zp = center[None, None, :] + tmpl[:, :, None]
    zn = (zp - z[None, None, :]) / sigma[None, None, :]
    pop = ndtr(zn[1]) - ndtr(zn[0])
    pop = pop * np.maximum(1.0, 0.15 / sigma)[None, :]
    idx = offs[:, None] + nbin[None, :]
    cat = np.where(nt >= r2h.NTRK_THRESHOLD, 0, 1)
    cat_b = np.broadcast_to(cat[None, :], pop.shape)
    ok = (idx >= 0) & (idx < total)
    np.add.at(hist.reshape(-1), (cat_b[ok] * total + idx[ok]).ravel(), pop[ok].ravel())
    return hist[0]


def nominal_hist(pv_z: np.ndarray, pv_ntrks: np.ndarray, abc) -> np.ndarray:
    r2h.set_resolution(*abc)
    return r2h._build_truth_histogram(pv_z, pv_ntrks)[0]


def file_tables() -> tuple[list[dict], int]:
    tabs, off = [], 0
    for name in CONFIG_FILES:
        with h5py.File(H5_DIR / f"{name}.h5", "r") as f:
            n_sub = int(f["tracks"].shape[0])
            src = REPO / str(f.attrs["source_file"])
            n_evt = int(f.attrs["n_events"])
        tabs.append(dict(name=name, off=off, n_sub=n_sub, n_evt=n_evt, root=str(src)))
        off += n_sub
    return tabs, off


def subset_indices(n: int, n_train: int, n_val: int) -> tuple[np.ndarray, np.ndarray]:
    perm = np.random.default_rng(42).permutation(n)
    tr = int(n * 0.96)
    va = int(n * 0.03)
    # Stored sorted by global index so every task writes one contiguous block
    # (random-row writes into the memmaps stalled the disks). The DataLoader
    # shuffles, so the storage order does not matter for training.
    return np.sort(perm[:n_train]), np.sort(perm[tr : tr + va][:n_val])


def work(task: dict) -> dict:
    """Build every variant for one entry range of one file; verify nominal."""
    t0 = time.time()
    a, b = task["a"], task["b"]
    tree = uproot.open(f"{task['root']}:PVFinderData")
    arr = tree.arrays(
        ["TruthVertex_z", "TruthVertex_nTracks"],
        entry_start=a,
        entry_stop=b,
        library="np",
    )
    with h5py.File(H5_DIR / f"{task['name']}.h5", "r") as f:
        stored = f["target_y_split"][a * 12 : b * 12, 0, :]
    out = {
        v: {
            s: np.load(task["outdir"] + f"/{v}_{s}.npy", mmap_mode="r+")
            for s in ("train", "val")
        }
        for v in NB
    }
    n_bad, n_rows, maxdiff = 0, 0, 0.0
    for split in ("train", "val"):
        pos = task[f"{split}_pos"]  # positions in subset arrays (contiguous, sorted)
        loc = task[f"{split}_loc"]  # local sub-event index within file
        if len(pos) == 0:
            continue
        p0, p1 = int(pos[0]), int(pos[-1]) + 1
        assert p1 - p0 == len(pos) and np.all(np.diff(loc) > 0)
        blk = {v: np.zeros((len(pos), nb), np.float16) for v, nb in NB.items()}
        evts = loc // 12
        uniq, start = np.unique(evts, return_index=True)
        bounds = list(start) + [len(evts)]
        for k, e in enumerate(uniq):
            sl = slice(bounds[k], bounds[k + 1])
            subs = loc[sl] % 12
            pz = np.asarray(arr["TruthVertex_z"][e - a], dtype=np.float32)
            pn = np.asarray(arr["TruthVertex_nTracks"][e - a], dtype=np.float32)
            hn = nominal_hist(pz, pn, (A_NOM, B_NOM, C_NOM)).reshape(12, 1000)
            hp = nominal_hist(pz, pn, (A_NOM, task["b_plus"], C_NOM)).reshape(12, 1000)
            hm = nominal_hist(pz, pn, (A_NOM, task["b_minus"], C_NOM)).reshape(12, 1000)
            h2 = build_hist_general(pz, pn, (A_NOM, B_NOM, C_NOM), 0.02, task["half2"])
            h2 = (h2 * task["scale2"]).reshape(12, 2000)
            ref = stored[(e - a) * 12 + subs]
            new = hn[subs].astype(np.float16)
            bad = ~np.all(new == ref, axis=1)
            n_bad += int(bad.sum())
            n_rows += len(subs)
            if bad.any():
                maxdiff = max(
                    maxdiff,
                    float(
                        np.abs(new.astype(np.float32) - ref.astype(np.float32)).max()
                    ),
                )
            blk["nominal"][sl] = new
            blk["bplus"][sl] = hp[subs].astype(np.float16)
            blk["bminus"][sl] = hm[subs].astype(np.float16)
            blk["bins002"][sl] = h2[subs].astype(np.float16)
        for v in NB:
            out[v][split][p0:p1] = blk[v]
    for v in out.values():
        for m in v.values():
            m.flush()
    return dict(name=task["name"], a=a, b=b, rows=n_rows, bad=n_bad, maxdiff=maxdiff,
                sec=time.time() - t0)  # fmt: skip


def selfcheck(half2: int) -> None:
    """General builder at 0.04 mm must match root_to_h5 exactly (float16)."""
    rng = np.random.default_rng(1)
    for _ in range(200):
        n = rng.integers(1, 250)
        z = rng.uniform(-239, 239, n).astype(np.float32)
        nt = rng.integers(0, 120, n).astype(np.float32)
        ref = nominal_hist(z, nt, (A_NOM, B_NOM, C_NOM)).astype(np.float16)
        gen = build_hist_general(z, nt, (A_NOM, B_NOM, C_NOM), 0.04, 5).astype(
            np.float16
        )
        assert np.array_equal(ref, gen), "general builder differs at 0.04 mm"
    z = np.array([10.013], dtype=np.float32)
    for ntk in (2.0, 20.0, 100.0):
        g2 = build_hist_general(
            z, np.array([ntk], np.float32), (A_NOM, B_NOM, C_NOM), 0.02, half2
        )
        g4 = nominal_hist(z, np.array([ntk], np.float32), (A_NOM, B_NOM, C_NOM))
        print(f"  n_trk={ntk:.0f}: sum 0.02 mm / sum 0.04 mm = {g2.sum() / g4.sum():.4f}; "
              f"max height ratio (x scale2) = {2 * g2.max() / g4.max():.3f}")  # fmt: skip
    print("selfcheck ok: general builder == root_to_h5 at 0.04 mm (200 random events)")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--n-train", type=int, required=True)
    ap.add_argument("--n-val", type=int, default=64000)
    ap.add_argument("--b-plus", type=float, required=True)
    ap.add_argument("--b-minus", type=float, required=True)
    ap.add_argument("--half2", type=int, default=11)
    ap.add_argument("--scale2", type=float, default=2.0)
    ap.add_argument("--events-per-task", type=int, default=25000)
    ap.add_argument("--procs", type=int, default=40)
    args = ap.parse_args()

    selfcheck(args.half2)
    outdir = Path(args.outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    tabs, n = file_tables()
    tr_idx, va_idx = subset_indices(n, args.n_train, args.n_val)
    np.save(outdir / "subset_train_global.npy", tr_idx)
    np.save(outdir / "subset_val_global.npy", va_idx)
    for v, nb in NB.items():
        for s, idx in (("train", tr_idx), ("val", va_idx)):
            m = np.lib.format.open_memmap(
                outdir / f"{v}_{s}.npy",
                mode="w+",
                dtype=np.float16,
                shape=(len(idx), nb),
            )
            del m

    tasks = []
    for t in tabs:
        lo, hi = t["off"], t["off"] + t["n_sub"]
        sel = {}
        for s, idx in (("train", tr_idx), ("val", va_idx)):
            pos = np.nonzero((idx >= lo) & (idx < hi))[0]
            sel[s] = (pos, idx[pos] - lo)
        for a in range(0, t["n_evt"], args.events_per_task):
            b = min(a + args.events_per_task, t["n_evt"])
            task = dict(name=t["name"], root=t["root"], a=a, b=b, outdir=str(outdir),
                        b_plus=args.b_plus, b_minus=args.b_minus, half2=args.half2,
                        scale2=args.scale2)  # fmt: skip
            for s, (pos, loc) in sel.items():
                m = (loc // 12 >= a) & (loc // 12 < b)
                task[f"{s}_pos"], task[f"{s}_loc"] = pos[m], loc[m]
            tasks.append(task)
    print(
        f"{len(tasks)} tasks, {len(tr_idx)} train + {len(va_idx)} val rows", flush=True
    )
    t0 = time.time()
    tot_rows = tot_bad = 0
    maxdiff = 0.0
    with Pool(args.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(work, tasks)):
            tot_rows += r["rows"]
            tot_bad += r["bad"]
            maxdiff = max(maxdiff, r["maxdiff"])
            if i % 10 == 0 or r["bad"]:
                print(f"[{i + 1}/{len(tasks)}] {r['name']} {r['a']}-{r['b']} rows={r['rows']} "
                      f"bad={r['bad']} {r['sec']:.0f}s elapsed={time.time() - t0:.0f}s",
                      flush=True)  # fmt: skip
    summary = dict(
        n_train=len(tr_idx), n_val=len(va_idx), rows_checked=tot_rows,
        nominal_mismatched_rows=tot_bad, nominal_max_absdiff=maxdiff,
        abc_nominal=[A_NOM, B_NOM, C_NOM], b_plus=args.b_plus, b_minus=args.b_minus,
        bins002=dict(bin_width_mm=0.02, half_span_bins=args.half2, scale=args.scale2),
        files=[{k: t[k] for k in ("name", "off", "n_sub", "n_evt")} for t in tabs],
        seconds=time.time() - t0,
    )  # fmt: skip
    (outdir / "targets_summary.json").write_text(json.dumps(summary, indent=2))
    print(json.dumps(summary, indent=2))
    if tot_bad or tot_rows != len(tr_idx) + len(va_idx):
        sys.exit("NOMINAL CHECK FAILED")


if __name__ == "__main__":
    main()
