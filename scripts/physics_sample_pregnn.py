#!/usr/bin/env python3
"""Pre-GNN vertex-finding metrics (note Table 4.1) for a physics sample, PV-Finder vs AMVF.

Reads the peaks saved by ``gnn.evaluation.chain_inference`` (one or more
inference directories, e.g. one per ROOT file or entry shard) and the ROOT
truth and AMVF branches of the same entries. The peaks are the ones the
frozen evaluation counts (the production eval and the chain inference give
identical peaks, hllhc_final_numbers_2026-11-12.md). Metrics come from the
production functions of ``scripts/freeze_candidates_compare.py``:

* efficiency, Eq. (1): truth vertices (n_trk >= 2) with a reconstructed
  vertex within 0.17 mm (merged credit), ratio of sums over events;
* positional categories (clean / merged / split / fake per event), fake
  fraction, fake + split per event (the Table 4.1 column);
* sigma_vtx-vtx on the counted peaks (fit error and bootstrap error), p68;
* HS reconstruction (any vertex within 0.1 mm of TruthVertex_type == 1),
  only over events with a stored HS, also per HS track multiplicity.

AMVF = ``RecoVertex`` with nTracks >= 2 (float32 z), as in the note. Errors
are event bootstraps; differences are paired (same events for both).

    python -u scripts/physics_sample_pregnn.py --infer <dir1> [<dir2> ...] \
        --label "VBF H->inv" --out <dir>/pregnn
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

import numpy as np
import uproot

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "scripts", REPO / "src"):
    sys.path.insert(0, str(_p))
from freeze_candidates_compare import BIN_WIDTH, Z_MIN, arm, summarise  # noqa: E402

from pv_finder.evaluation.vertex_finding.freeze_compare import (  # noqa: E402
    clopper_pearson,
    paired_ratio_diff,
)
from pv_finder.utils.working_points import get_regime  # noqa: E402

PU200 = "PU200 (185-215)"
MU_BINS = {"0-20": (0, 20), "20-50": (20, 50), "50-100": (50, 100),
           "100-150": (100, 150), "150-200": (150, 200.5), "inclusive": (0, 1e9),
           PU200: (185, 215.5)}  # fmt: skip
HS_NTRK_BINS = ((0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 10**6))
NTRK_EDGES = np.array([2, 3, 4, 5, 6, 8, 10, 15, 20, 30, 50, 100, 10**6])
MIN_EVENTS = 20
SEED = 20261202


def ntrk_label(lo: int, hi: int) -> str:
    """'2-4', '>=50' style label of a [lo, hi) multiplicity bin."""
    return f">={lo}" if hi >= 10**6 else (f"{lo}" if hi == lo + 1 else f"{lo}-{hi - 1}")


def load_peaks(dirs: list[Path]) -> dict[str, Any]:
    """Entries, mu and peak lists of every chunk, in order, with the ROOT of each part."""
    out: dict[str, list] = {"part": [], "entry": [], "mu": [], "peaks": [], "roots": []}
    for k, d in enumerate(dirs):
        meta = json.loads((d / "metadata.json").read_text())
        if not (d / "DONE").exists():
            raise RuntimeError(f"{d}: inference not finished")
        out["roots"].append(meta["root"])
        for path in sorted(d.glob("chunk_*.npz")):
            with np.load(path) as z:
                off = z["peak_offsets"]
                out["entry"] += z["entries"].tolist()
                out["mu"] += z["mu"].tolist()
                out["part"] += [k] * len(z["entries"])
                out["peaks"] += [
                    z["peak_z"][off[i] : off[i + 1]] for i in range(len(off) - 1)
                ]
        if sum(p == k for p in out["part"]) != meta["n_entries"]:
            raise RuntimeError(f"{d}: chunk entries differ from metadata")
    return out


def read_root(path: str, entries: np.ndarray) -> dict[str, list]:
    """Truth (n_trk >= 2, float32), AMVF (n_trk >= 2, float32), HS z and multiplicity."""
    br = ["TruthVertex_z", "TruthVertex_nTracks", "TruthVertex_type",
          "RecoVertex_z", "RecoVertex_nTracks", "ActualNumOfInt"]  # fmt: skip
    lo, hi = int(entries.min()), int(entries.max()) + 1
    a = uproot.open(path)["PVFinderData"].arrays(
        br, entry_start=lo, entry_stop=hi, library="np"
    )
    out: dict[str, list] = {
        k: [] for k in ("truth", "truth_ntrk", "amvf", "hs_z", "hs_ntrk", "mu")
    }
    for e in entries:
        i = int(e) - lo
        tz, tn = (
            np.asarray(a["TruthVertex_z"][i]),
            np.asarray(a["TruthVertex_nTracks"][i]),
        )
        out["truth"].append(np.asarray(tz[tn >= 2], dtype=np.float32))
        out["truth_ntrk"].append(np.asarray(tn[tn >= 2], dtype=np.int64))
        hs = np.flatnonzero(np.asarray(a["TruthVertex_type"][i]) == 1)
        if len(hs) > 1:
            raise ValueError(f"entry {e}: {len(hs)} HS truth vertices")
        out["hs_z"].append(float(tz[hs[0]]) if len(hs) else np.nan)
        out["hs_ntrk"].append(int(tn[hs[0]]) if len(hs) else 0)
        z, n = np.asarray(a["RecoVertex_z"][i]), np.asarray(a["RecoVertex_nTracks"][i])
        out["amvf"].append(np.asarray(z[n >= 2], dtype=np.float32))
        out["mu"].append(float(a["ActualNumOfInt"][i]))
    return out


def found_per_truth(
    truth: list[np.ndarray], preds: list[np.ndarray], w_mm: float
) -> np.ndarray:
    """Per truth vertex: a prediction within the window (|dz| <= w, matcher bin units)."""
    w = w_mm / BIN_WIDTH
    out = []
    for t, p in zip(truth, preds):
        tb = (t - Z_MIN) / BIN_WIDTH
        if not len(p):
            out.append(np.zeros(len(t), bool))
            continue
        pb = np.sort((p - Z_MIN) / BIN_WIDTH)
        i = np.searchsorted(pb, tb)
        left = np.abs(tb - pb[np.clip(i - 1, 0, len(pb) - 1)])
        right = np.abs(pb[np.clip(i, 0, len(pb) - 1)] - tb)
        out.append(np.minimum(left, right) <= w)
    return np.concatenate(out) if out else np.zeros(0, bool)


def table(
    pv: dict, am: dict, mask: np.ndarray, has_hs: np.ndarray, n_boot: int, n_fit: int
) -> dict:
    """Table 4.1 numbers on one event subset (PV-Finder is the paired reference)."""
    idx = np.flatnonzero(mask)
    n = len(idx)
    rng = np.random.default_rng(SEED)
    boots, fboots = rng.integers(0, n, (n_boot, n)), rng.integers(0, n, (n_fit, n))
    sub = {}
    for name, c in (("pvf", pv), ("amvf", am)):
        sub[name] = {k: (v[idx] if isinstance(v, np.ndarray) and k != "edges" else v)
                     for k, v in c.items()}  # fmt: skip
        sub[name]["res"] = [c["res"][i] for i in idx]
    out: dict[str, Any] = {"n_events": n, "mean_mu": float(pv["mu"][idx].mean())}
    for name in ("pvf", "amvf"):
        r = summarise(sub[name], sub["pvf"], boots, fboots)
        c = sub[name]
        fs = c["fake"] + c["split"]
        r["fake_split_per_evt"] = float(fs.mean())
        r["fake_split_per_evt_err"] = float(
            np.std([fs[j].mean() for j in boots], ddof=1)
        )
        for cat in ("clean", "merged"):
            r[f"{cat}_per_evt"] = float(c[cat].mean())
        hs = has_hs[idx]
        k, nh = int(c["hs"][hs].sum()), int(hs.sum())
        r["hs_reco_eff"], r["hs_reco_n"], r["hs_events"] = (
            (k / nh if nh else np.nan),
            k,
            nh,
        )
        r["hs_reco_cp68"] = list(clopper_pearson(k, nh)) if nh else [np.nan, np.nan]
        out[name] = r
    ones = np.ones(n)
    a, p = sub["amvf"], sub["pvf"]
    d, e = paired_ratio_diff(
        a["fake"] + a["split"], ones, p["fake"] + p["split"], ones, boots
    )
    out["diff_amvf_minus_pvf"] = {
        "eff_pt": out["amvf"]["d_eff_pt"], "eff_pt_err": out["amvf"]["d_eff_pt_err"],
        "fake_per_evt": out["amvf"]["d_fp"], "fake_per_evt_err": out["amvf"]["d_fp_err"],
        "fake_split_per_evt": d, "fake_split_per_evt_err": e,
        "sigma_um": out["amvf"]["d_sigma_um"], "sigma_um_err": out["amvf"]["d_sigma_um_err"],
        "p68_um": out["amvf"]["d_p68_um"], "p68_um_err": out["amvf"]["d_p68_um_err"],
    }  # fmt: skip
    out["pair_hist"] = {"edges": pv["edges"].tolist(), "pvf": pv["H"][idx].sum(0).tolist(),
                        "amvf": am["H"][idx].sum(0).tolist()}  # fmt: skip
    return out


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--infer", nargs="+", required=True, type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--n-boot", type=int, default=1000)
    ap.add_argument("--n-boot-fit", type=int, default=100)
    a = ap.parse_args()
    regime = get_regime("hllhc")
    w, hs_w = regime.match_window_mm, regime.hs_match_window_mm
    pk = load_peaks(a.infer)
    part, entry = np.array(pk["part"]), np.array(pk["entry"], dtype=np.int64)
    root: dict[str, list] = {
        k: [] for k in ("truth", "truth_ntrk", "amvf", "hs_z", "hs_ntrk", "mu")
    }
    order = []
    for k, path in enumerate(pk["roots"]):
        sel = np.flatnonzero(part == k)
        r = read_root(path, entry[sel])
        for key in root:
            root[key] += r[key]
        order += sel.tolist()
    if order != list(range(len(entry))):
        raise RuntimeError("parts are not contiguous in chunk order")
    mu = np.array(pk["mu"])
    if not np.array_equal(mu, np.array(root["mu"])):
        raise RuntimeError("mu differs between the inference record and the ROOT file")
    hs_z = np.array(root["hs_z"])
    has_hs = np.isfinite(hs_z)
    preds = [np.asarray(p, dtype=np.float32) for p in pk["peaks"]]
    print(
        f"{len(entry)} events from {len(pk['roots'])} part(s); computing arms",
        flush=True,
    )
    pv, am = arm(root["truth"], preds, hs_z), arm(root["truth"], root["amvf"], hs_z)
    for c in (pv, am):
        c["mu"] = mu
    hs_ntrk = np.array(root["hs_ntrk"])
    bins = {}
    for lab, (lo, hi) in MU_BINS.items():
        m = (mu >= lo) & (mu < hi)
        if m.sum() >= MIN_EVENTS:
            print(f"  bin {lab}: {int(m.sum())} events", flush=True)
            bins[lab] = table(pv, am, m, has_hs, a.n_boot, a.n_boot_fit)
    # HS reconstruction per HS track multiplicity, inclusive in mu
    hs_rows = []
    for lo, hi in HS_NTRK_BINS:
        m = has_hs & (hs_ntrk >= lo) & (hs_ntrk < hi)
        row: dict[str, Any] = {
            "bin": ntrk_label(lo, hi),
            "lo": lo,
            "hi": hi,
            "n": int(m.sum()),
        }
        for name, c in (("pvf", pv), ("amvf", am)):
            k = int(c["hs"][m].sum())
            row[name] = k / row["n"] if row["n"] else None
            row[f"{name}_cp68"] = (
                list(clopper_pearson(k, row["n"])) if row["n"] else None
            )
        hs_rows.append(row)
    # efficiency vs truth n_trk (all events and PU200)
    ntrk = np.concatenate(root["truth_ntrk"])
    ev_of_truth = np.repeat(np.arange(len(entry)), [len(x) for x in root["truth_ntrk"]])
    eff_ntrk = {}
    for lab in ("inclusive", PU200):
        if lab not in bins:
            continue
        lo_mu, hi_mu = MU_BINS[lab]
        mt = (mu[ev_of_truth] >= lo_mu) & (mu[ev_of_truth] < hi_mu)
        rows = []
        for name, p in (("pvf", preds), ("amvf", root["amvf"])):
            f = found_per_truth(root["truth"], p, w)
            if len(f) != len(ntrk):
                raise RuntimeError("truth bookkeeping differs")
            cnt = [(int(f[mt & (ntrk >= lo_n) & (ntrk < hi_n)].sum()), int((mt & (ntrk >= lo_n) & (ntrk < hi_n)).sum()))
                   for lo_n, hi_n in zip(NTRK_EDGES[:-1], NTRK_EDGES[1:])]  # fmt: skip
            rows.append(cnt)
        eff_ntrk[lab] = {"edges": NTRK_EDGES.tolist(), "pvf": rows[0], "amvf": rows[1]}
    result = {
        "label": a.label, "window_mm": w, "hs_window_mm": hs_w,
        "regime": regime.to_dict(), "n_events": int(len(entry)),
        "n_events_no_hs": int((~has_hs).sum()), "roots": pk["roots"],
        "bins": bins, "hs_reco_vs_hs_ntrk": hs_rows, "eff_vs_truth_ntrk": eff_ntrk,
    }  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "pregnn.json").write_text(
        json.dumps(result, indent=1, default=float) + "\n"
    )
    np.savez_compressed(
        a.out / "pregnn_events.npz", part=part, entry=entry, mu=mu, has_hs=has_hs,
        hs_ntrk=hs_ntrk, **{f"{n}_{k}": c[k] for n, c in (("pvf", pv), ("amvf", am))
                            for k in ("found", "truth", "npred", "clean", "merged", "split", "fake", "hs")},
    )  # fmt: skip
    for lab, b in bins.items():
        p, q = b["pvf"], b["amvf"]
        print(f"[{lab}] {b['n_events']} ev: eff {100 * p['eff']:.2f} vs {100 * q['eff']:.2f}, "
              f"fake+split/ev {p['fake_split_per_evt']:.2f} vs {q['fake_split_per_evt']:.2f}, "
              f"sigma {p['sigma_mm']:.4f} vs {q['sigma_mm']:.4f} mm, "
              f"HS {100 * p['hs_reco_eff']:.2f} vs {100 * q['hs_reco_eff']:.2f}")  # fmt: skip
    print(f"wrote {a.out / 'pregnn.json'}")


if __name__ == "__main__":
    main()
