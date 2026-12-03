"""Target histograms for the full s8 training files, for the EB studies (Dec 2026).

Variants (A, C unchanged; channel 0, n_trk >= 2, only, as training uses it):
  bplus    B = 0.39820 (+10%), 0.04 mm bins
  bminus   B = 0.32580 (-10%), 0.04 mm bins
  bins002  nominal A, B, C, 0.02 mm bins (2000 per 40 mm interval), stored as
           a density per 0.04 mm (x2 per bin) so peak heights match the
           nominal; +-11 bins filled (root_to_h5 fills +-5 at 0.04 mm)

Every sub-event of the six s8 training files is built, in file order, so a
global ConcatDataset index maps directly to a row. Output, per variant and
source file: LZF shards ``<outdir>/<variant>/<file>/shard_<k>.h5`` (dataset
``t``, shape (12 * events_per_shard, n_bins), float16, chunks of 120 rows as
in the production files), written to a temporary name and renamed when
complete. ``<outdir>/<variant>/DONE.json`` marks a finished variant.

Check: the nominal histogram is rebuilt in memory with
root_to_h5._build_truth_histogram for every sub-event and compared bit for
bit with the stored target_y_split[:, 0]; any mismatch stops the build.
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from multiprocessing import Pool
from pathlib import Path

import h5py
import numpy as np
import uproot

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from build_variant_targets import (  # noqa: E402
    A_NOM,
    B_NOM,
    C_NOM,
    H5_DIR,
    build_hist_general,
    file_tables,
    nominal_hist,
    selfcheck,
)

VARIANTS = {
    "bplus": dict(n_bins=1000, B=0.39820),
    "bminus": dict(n_bins=1000, B=0.32580),
    "bins002": dict(n_bins=2000, B=B_NOM, bin_width=0.02, half_span=11, scale=2.0),
}


def shard_path(outdir: str, variant: str, name: str, k: int) -> Path:
    return Path(outdir) / variant / name / f"shard_{k:04d}.h5"


def work(task: dict) -> dict:
    t0 = time.time()
    a, b, k = task["a"], task["b"], task["k"]
    todo = [
        v
        for v in task["variants"]
        if not shard_path(task["outdir"], v, task["name"], k).exists()
    ]
    if not todo:
        return dict(task=(task["name"], k), rows=0, bad=0, skipped=True, sec=0.0)
    arr = uproot.open(f"{task['root']}:PVFinderData").arrays(
        ["TruthVertex_z", "TruthVertex_nTracks"],
        entry_start=a,
        entry_stop=b,
        library="np",
    )
    with h5py.File(H5_DIR / f"{task['name']}.h5", "r") as f:
        stored = f["target_y_split"][a * 12 : b * 12, 0, :]
    n = (b - a) * 12
    blk = {v: np.zeros((n, VARIANTS[v]["n_bins"]), np.float16) for v in todo}
    bad = 0
    for e in range(a, b):
        pz = np.asarray(arr["TruthVertex_z"][e - a], dtype=np.float32)
        pn = np.asarray(arr["TruthVertex_nTracks"][e - a], dtype=np.float32)
        rows = slice((e - a) * 12, (e - a + 1) * 12)
        hn = (
            nominal_hist(pz, pn, (A_NOM, B_NOM, C_NOM))
            .reshape(12, 1000)
            .astype(np.float16)
        )
        bad += int((~np.all(hn == stored[rows], axis=1)).sum())
        for v in todo:
            cfg = VARIANTS[v]
            if cfg["n_bins"] == 1000:
                h = nominal_hist(pz, pn, (A_NOM, cfg["B"], C_NOM))
            else:
                h = cfg["scale"] * build_hist_general(
                    pz, pn, (A_NOM, cfg["B"], C_NOM), cfg["bin_width"], cfg["half_span"]
                )
            blk[v][rows] = h.reshape(12, cfg["n_bins"]).astype(np.float16)
    if bad:
        return dict(
            task=(task["name"], k), rows=n, bad=bad, skipped=False, sec=time.time() - t0
        )
    for v in todo:
        p = shard_path(task["outdir"], v, task["name"], k)
        p.parent.mkdir(parents=True, exist_ok=True)
        tmp = p.with_suffix(f".tmp{os.getpid()}")
        with h5py.File(tmp, "w") as f:
            f.create_dataset("t", data=blk[v], chunks=(min(120, n), blk[v].shape[1]),
                             compression="lzf")  # fmt: skip
            f.attrs.update(event_start=a, event_stop=b, variant=v,
                           **{kk: vv for kk, vv in VARIANTS[v].items()})  # fmt: skip
        os.replace(tmp, p)
    return dict(
        task=(task["name"], k), rows=n, bad=0, skipped=False, sec=time.time() - t0
    )


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--outdir", required=True)
    ap.add_argument("--variants", required=True, help="comma list, e.g. bplus,bminus")
    ap.add_argument("--events-per-shard", type=int, default=10000)
    ap.add_argument("--procs", type=int, default=24)
    args = ap.parse_args()
    variants = args.variants.split(",")
    assert all(v in VARIANTS for v in variants), variants
    selfcheck(11)
    tabs, n_total = file_tables()
    tasks = []
    for t in tabs:
        for k, a in enumerate(range(0, t["n_evt"], args.events_per_shard)):
            b = min(a + args.events_per_shard, t["n_evt"])
            tasks.append(dict(name=t["name"], root=t["root"], a=a, b=b, k=k,
                              outdir=args.outdir, variants=variants))  # fmt: skip
    print(
        f"{len(tasks)} shards x {variants}, {n_total} sub-events, {args.procs} procs",
        flush=True,
    )
    t0 = time.time()
    done_rows, bad = 0, 0
    with Pool(args.procs) as pool:
        for i, r in enumerate(pool.imap_unordered(work, tasks)):
            done_rows += r["rows"]
            bad += r["bad"]
            if r["bad"]:
                print(f"NOMINAL MISMATCH in {r['task']}: {r['bad']} rows", flush=True)
                pool.terminate()
                sys.exit(1)
            if i % 20 == 0 or i == len(tasks) - 1:
                el = time.time() - t0
                print(f"[{i + 1}/{len(tasks)}] rows={done_rows} elapsed={el:.0f}s "
                      f"rate={done_rows / max(el, 1):.0f} rows/s", flush=True)  # fmt: skip
    summary = dict(variants={v: VARIANTS[v] for v in variants}, n_subevents=n_total,
                   rows_built=done_rows, nominal_mismatched_rows=bad,
                   events_per_shard=args.events_per_shard,
                   abc_nominal=[A_NOM, B_NOM, C_NOM], seconds=time.time() - t0,
                   files=[{k: t[k] for k in ("name", "off", "n_sub", "n_evt")} for t in tabs])  # fmt: skip
    for v in variants:
        (Path(args.outdir) / v / "DONE.json").write_text(json.dumps(summary, indent=1))
    print(
        json.dumps(
            {
                k: summary[k]
                for k in ("rows_built", "nominal_mismatched_rows", "seconds")
            }
        )
    )


if __name__ == "__main__":
    main()
