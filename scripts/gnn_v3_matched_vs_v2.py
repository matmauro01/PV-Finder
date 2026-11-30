#!/usr/bin/env python3
"""Paired comparison of a new GNN against v2 e527 at a matched operating point.

Both ``chain_t_metrics`` records must come from the same events (asserted).
The reference is v2 at its note working point (``--ref-t``, default 0.94).
The new model's score cut t* is chosen so that one inclusive metric
(``--match``, e.g. track purity) equals v2's value there; t* is one global cut
for every mu bin, interpolated linearly between grid arms. Every chain metric
is then read out in every mu bin for both models, with paired event-bootstrap
errors (identical replicas for both models and AMVF).

    PYTHONPATH=src venv/bin/python -u scripts/gnn_v3_matched_vs_v2.py \
        --ref .../metrics/v2e527.npz --new .../metrics/p2c.npz --match trk_pur \
        --out outputs/.../matched_p2c_trk_pur.json
"""

# ruff: noqa: E402
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

REPO = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "scripts"))
from gnn_v3_eval_summary import BINS, METRICS

from gnn.evaluation.chain_t_summary import (
    RATIOS,
    ChainRecord,
    _field,
    boot_weights,
    load,
)
from pv_finder.evaluation.vertex_finding.itk_resolution import iterative_rms

N_BOOT, SEED = 200, 20261112


def arm_weights(ts: list[float], t: float) -> tuple[int, int, float]:
    """Bracketing arm indices (k, k2) and fraction f so that t = ts[k] + f (ts[k2] - ts[k])."""
    if t <= ts[0]:
        return 0, 0, 0.0
    for k in range(len(ts) - 1):
        if ts[k] <= t <= ts[k + 1]:
            return k, k + 1, (t - ts[k]) / (ts[k + 1] - ts[k])
    return len(ts) - 1, len(ts) - 1, 0.0


def ratio_reps(
    rec: ChainRecord, key: str, mask: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """(value per arm, bootstrap replicas (n_boot, arms)) of one ratio, >= 2-track vertices."""
    num, den = RATIOS[key]
    a, b = _field(rec, num, 1)[mask], _field(rec, den, 1)[mask]
    return a.sum(0) / b.sum(0), (w @ a) / (w @ b)


def f1_reps(
    rec: ChainRecord, mask: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Track F1 per arm and its replicas."""
    c, lab, at = (
        _field(rec, k, 1)[mask] for k in ("n_correct", "n_labelled", "n_assigned_truth")
    )

    def f1(cc: np.ndarray, ll: np.ndarray, aa: np.ndarray) -> np.ndarray:
        e, p = cc / ll, cc / aa
        return 2 * e * p / (e + p)

    return f1(c.sum(0), lab.sum(0), at.sum(0)), f1(w @ c, w @ lab, w @ at)


def sel_reps(
    rec: ChainRecord, mask: np.ndarray, w: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """HS reconstructed-and-selected fraction per arm (t grid, then AMVF stored) and replicas."""
    has = rec.ev("has_hs")[mask] > 0
    x = rec.sel[
        mask & (rec.ev("has_hs") > 0), :, rec.meta["sel_fields"].index("reco_sel")
    ]
    x = x.astype(np.float64)
    ww = w[:, has]
    n_t = len(rec.meta["t_grid"])
    keep = list(range(n_t)) + [n_t]  # drop the AMVF-rule arm
    return x.mean(0)[keep], ((ww @ x) / ww.sum(1, keepdims=True))[:, keep]


def res_reps(
    rec: ChainRecord, mask: np.ndarray, arms: list[int], idx: np.ndarray
) -> dict[int, tuple]:
    """HS iterative-RMS width [um] for the given arms, on events where the arm and AMVF exist."""
    res = rec.res[mask]
    out = {}
    for a in arms:
        ok = np.isfinite(res[:, a]) & np.isfinite(res[:, -1])
        r = res[:, a]
        val = 1e3 * iterative_rms(r[ok], 0.1).rms
        reps = np.array([1e3 * iterative_rms(r[i][ok[i]], 0.1).rms for i in idx])
        out[a] = (val, reps)
    return out


def at_t(
    values: np.ndarray, reps: np.ndarray, k: int, k2: int, f: float
) -> tuple[float, np.ndarray]:
    """Linear interpolation of a value and its replicas between arms k and k2."""
    return (1 - f) * values[k] + f * values[k2], (1 - f) * reps[:, k] + f * reps[:, k2]


def find_t(ts: list[float], x: np.ndarray, target: float) -> float:
    """First t along the grid where x crosses target (linear between arms)."""
    for k in range(len(ts) - 1):
        a, b = x[k] - target, x[k + 1] - target
        if a == 0:
            return ts[k]
        if a * b < 0:
            return ts[k] + a / (a - b) * (ts[k + 1] - ts[k])
    raise ValueError(f"target {target} not crossed on the grid")


def compare(ref: ChainRecord, new: ChainRecord, ref_t: float, new_t: float) -> dict:
    """Per bin and metric: ref, new, AMVF, paired new - ref and its error."""
    ts_r, ts_n = ref.meta["t_grid"], new.meta["t_grid"]
    jr = ts_r.index(ref_t)
    k, k2, f = arm_weights(ts_n, new_t)
    mu = ref.ev("mu")
    out = {}
    for lab, (lo, hi) in BINS.items():
        mask = (mu >= lo) & (mu < hi)
        n = int(mask.sum())
        w = boot_weights(n, N_BOOT, SEED)
        idx = [np.repeat(np.arange(n), wi) for wi in w]
        rows = {}
        for key, _, sense, src in METRICS:
            if src == "res":
                rr = res_reps(ref, mask, [jr, ref.res.shape[1] - 1], idx)
                rn = res_reps(new, mask, sorted({k, k2}), idx)
                vr, pr = rr[jr]
                va, pa = rr[ref.res.shape[1] - 1]
                vk, pk = rn[k]
                vk2, pk2 = rn[k2]
                vn, pn = (1 - f) * vk + f * vk2, (1 - f) * pk + f * pk2
            else:
                fn = {"ratio": lambda r, m=mask, ww=w, kk=key: ratio_reps(r, kk, m, ww),
                      "f1": lambda r, m=mask, ww=w: f1_reps(r, m, ww),
                      "sel": lambda r, m=mask, ww=w: sel_reps(r, m, ww)}[src]  # fmt: skip
                v_r, p_r = fn(ref)
                v_n, p_n = fn(new)
                vr, pr = v_r[jr], p_r[:, jr]
                va, pa = v_r[-1], p_r[:, -1]
                vn, pn = at_t(v_n, p_n, k, k2, f)
            d, e = vn - vr, float(np.std(pn - pr, ddof=1))
            rows[key] = {"ref": float(vr), "new": float(vn), "amvf": float(va), "diff": float(d),
                         "diff_err": e, "sense": sense,
                         "new_minus_amvf_err": float(np.std(pn - pa, ddof=1))}  # fmt: skip
        out[lab] = {"n_events": n, "rows": rows}
    return out


def verdicts(cmp: dict) -> dict:
    """Counts of better / worse / worse beyond 1 and 2 sigma over (metric, bin) pairs."""
    c = {
        "better": 0,
        "worse": 0,
        "worse_1sig": 0,
        "worse_2sig": 0,
        "better_2sig": 0,
        "pairs": [],
    }
    for lab, b in cmp.items():
        for key, r in b["rows"].items():
            s = r["sense"] * r["diff"]
            if not np.isfinite(s):
                continue
            z = s / r["diff_err"] if r["diff_err"] > 0 else np.inf * np.sign(s)
            c["better" if s >= 0 else "worse"] += 1
            c["worse_1sig"] += int(z < -1)
            c["worse_2sig"] += int(z < -2)
            c["better_2sig"] += int(z > 2)
            if z < -1:
                c["pairs"].append([key, lab, round(float(z), 1)])
    return c


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--ref", required=True)
    ap.add_argument("--new", required=True)
    ap.add_argument("--ref-t", type=float, default=0.94)
    ap.add_argument(
        "--match", default="trk_pur", help="inclusive metric to match, or t=<value>"
    )
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    ref, new = load(a.ref), load(a.new)
    if ref.meta["events_sha256"] != new.meta["events_sha256"]:
        raise RuntimeError("records come from different events")
    if not np.array_equal(ref.ev("entry"), new.ev("entry")):
        raise RuntimeError("event order differs")
    if a.match.startswith("t="):
        new_t = float(a.match[2:])
    else:
        incl = np.ones(len(ref.events), bool)
        v_r, _ = ratio_reps(ref, a.match, incl, np.ones((1, len(ref.events))))
        v_n, _ = ratio_reps(new, a.match, incl, np.ones((1, len(new.events))))
        target = float(v_r[ref.meta["t_grid"].index(a.ref_t)])
        new_t = find_t(new.meta["t_grid"], v_n[: len(new.meta["t_grid"])], target)
    cmp = compare(ref, new, a.ref_t, new_t)
    out = {"ref": a.ref, "new": a.new, "ref_t": a.ref_t, "match": a.match, "new_t": new_t,
           "verdicts": verdicts(cmp), "bins": cmp}  # fmt: skip
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps(out, indent=1))
    v = out["verdicts"]
    print(f"match {a.match}: new t* = {new_t:.3f}; better {v['better']}, worse {v['worse']}, "
          f"worse >1 sigma {v['worse_1sig']}, >2 sigma {v['worse_2sig']}, better >2 sigma {v['better_2sig']}")  # fmt: skip
    for lab in ("inclusive", "PU200 (185-215)", "0-10"):
        print(
            f"\n[{lab}] n={cmp[lab]['n_events']}   metric: v2 / new / AMVF   new-v2 ± err"
        )
        for key, r in cmp[lab]["rows"].items():
            print(f"  {key:16s} {r['ref']:.4f} / {r['new']:.4f} / {r['amvf']:.4f}   "
                  f"{r['diff']:+.4f} ± {r['diff_err']:.4f}")  # fmt: skip


if __name__ == "__main__":
    main()
