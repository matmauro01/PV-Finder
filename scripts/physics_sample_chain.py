#!/usr/bin/env python3
"""Post-GNN chain metrics (note Ch. 7) for a physics sample, PV-Finder + GNN vs AMVF.

Concatenates one or more ``gnn.evaluation.chain_t_metrics`` outputs (one per
ROOT file or entry shard, made with ``--hs-min-tracks 2`` and a t grid that
contains 0 and the frozen t), checks every part against the frozen regime
(density checkpoint and cuts, GNN checkpoint, both sha256, windows, t), and
extracts the frozen t with the note's code (``hllhc_final_chain.headline``,
``chain_t_summary.summarize``): track efficiency / purity / F1, Clean / truth,
Clean / Merged / Split / Fake per reconstructed vertex, Clean HS, HS vertex
purity, HS tracks on the HS vertex, HS reconstructed and selected (Athena
24.0 rule; AMVF stored primary and same rule), HS longitudinal resolution.
Vertex rule: >= 2 tracks for both algorithms.

The HS quantities are also given per HS track multiplicity (selected
reconstructed tracks truth-matched to the HS), inclusive in mu, because a VBF
H->invisible or Z->mumu hard scatter can have very few charged tracks. Events
without a stored HS vertex are excluded from every HS denominator.

    python -u scripts/physics_sample_chain.py --metrics <p1.npz> [<p2.npz> ...] \
        --label "VBF H->inv" --out <dir>/chain
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from dataclasses import asdict
from pathlib import Path
from typing import Any

import numpy as np

REPO = Path(__file__).resolve().parents[1]
for _p in (REPO / "scripts", REPO / "src"):
    sys.path.insert(0, str(_p))
from hllhc_final_chain import VTX_MIN, headline, subset, totals  # noqa: E402

from gnn.evaluation.chain_t_summary import (  # noqa: E402
    MU_BINS,
    ChainRecord,
    boot_weights,
    load,
    ratio_table,
    resolution_table,
    selection_table,
    summarize,
)
from pv_finder.evaluation.vertex_finding.freeze_compare import (  # noqa: E402
    clopper_pearson,
)
from pv_finder.utils.working_points import get_regime  # noqa: E402

PU200 = "PU200 (185-215)"
HS_NTRK_BINS = ((0, 1), (1, 2), (2, 5), (5, 10), (10, 20), (20, 50), (50, 10**6))
MIN_EVENTS = 20
N_BOOT, SEED = 200, 20261202
HS_KEYS = ("hs_clean", "hs_track_frac", "hs_purity")


def jsonable(x: Any) -> Any:
    """``chain_t_summary._jsonable`` that also recurses into lists and tuples."""
    if isinstance(x, dict):
        return {k: jsonable(v) for k, v in x.items()}
    if isinstance(x, (list, tuple)):
        return [jsonable(v) for v in x]
    if isinstance(x, np.ndarray):
        return jsonable(x.tolist())
    if isinstance(x, (np.floating, np.integer)):
        x = x.item()
    if isinstance(x, float) and not np.isfinite(x):
        return None
    return x


def sha256(path: Path) -> str:
    """sha256 of a file."""
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for block in iter(lambda: f.read(1 << 20), b""):
            h.update(block)
    return h.hexdigest()


def verify_part(meta: dict, gnn_key: str) -> dict[str, bool]:
    """The frozen-regime checks of hllhc_final_chain, without the r16443 entry check."""
    regime = get_regime("hllhc")
    regime.require_frozen()
    inf = meta["infer_metadata"]
    dens = inf["density"]
    checks = {
        "density_checkpoint": dens["checkpoint"] == regime.density.checkpoint,
        "density_peaks": dens["peaks"] == asdict(regime.peaks),
        "density_sha256": sha256(REPO / regime.density.checkpoint) == dens["sha256"],
        "gnn_key": meta["gnn"] == gnn_key,
        "gnn_checkpoint": inf["gnn"][gnn_key]["path"] == regime.gnn.checkpoint,
        "gnn_sha256": sha256(REPO / regime.gnn.checkpoint) == inf["gnn"][gnn_key]["sha256"],
        "t_in_grid": regime.gnn.t in meta["t_grid"] and 0.0 in meta["t_grid"],
        "window": meta["window_mm"] == regime.match_window_mm,
        "hs_window": meta["hs_window_mm"] == regime.hs_match_window_mm,
        "hs_min_tracks_2": meta.get("hs_min_tracks", 1) == 2,
        "events_hash": meta["events_sha256"] == inf["entries_sha256"],
    }  # fmt: skip
    if not all(checks.values()):
        raise RuntimeError(f"metrics are not at the frozen working point: {checks}")
    return checks


def concat(paths: list[Path], gnn_key: str) -> tuple[ChainRecord, list[dict]]:
    """Load, verify and concatenate metric parts (identical t grids and fields)."""
    recs = [load(p) for p in paths]  # each asserts the bookkeeping identities
    prov = []
    for p, r in zip(paths, recs):
        prov.append({"metrics": str(p), "metrics_sha256": sha256(p),
                     "root": r.meta["infer_metadata"]["root"],
                     "entries_sha256": r.meta["infer_metadata"]["entries_sha256"],
                     "checks": verify_part(r.meta, gnn_key)})  # fmt: skip
        for key in (
            "t_grid",
            "count_fields",
            "event_fields",
            "sel_fields",
            "min_tracks",
        ):
            if r.meta[key] != recs[0].meta[key]:
                raise RuntimeError(f"{p}: {key} differs from the first part")
    f = {k: np.concatenate([getattr(r, k) for r in recs]) for k in ("counts", "sel", "res", "fallback", "events")}  # fmt: skip
    return ChainRecord(**f, meta=recs[0].meta), prov


def hs_vs_ntrk(rec: ChainRecord) -> list[dict[str, Any]]:
    """HS metrics per HS track-multiplicity bin (arms: t = 0, frozen t, AMVF)."""
    n_hs = rec.ev("n_hs_tracks")
    has = rec.ev("has_hs") > 0
    rows = []
    for lo, hi in HS_NTRK_BINS:
        mask = has & (n_hs >= lo) & (n_hs < hi)
        n = int(mask.sum())
        lab = (
            f">={lo}"
            if hi >= 10**6
            else (f"{lo}" if hi == lo + 1 else f"{lo}-{hi - 1}")
        )
        row: dict[str, Any] = {"bin": lab, "lo": lo, "hi": hi, "n": n}
        if n < 2:
            rows.append(row)
            continue
        w = boot_weights(n, N_BOOT, SEED)
        r = ratio_table(rec, mask, w, rec.meta["min_tracks"].index(VTX_MIN["n"]))
        for key in HS_KEYS:
            row[key] = {"value": r[key]["value"], "err": r[key]["err"]}
        row["hs_selection"] = selection_table(rec, mask, w)
        row["hs_resolution"] = resolution_table(rec, mask, N_BOOT, SEED)
        for field in ("pvf_hs_within", "amvf_hs_within"):
            k = int((rec.ev(field)[mask] > 0).sum())
            row[field] = {"value": k / n, "k": k, "cp68": list(clopper_pearson(k, n))}
        rows.append(row)
    return jsonable(rows)


def main() -> None:
    """CLI entry point."""
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--metrics", nargs="+", required=True, type=Path)
    ap.add_argument("--label", required=True)
    ap.add_argument("--gnn", default="v2e527")
    ap.add_argument("--out", required=True, type=Path)
    a = ap.parse_args()
    VTX_MIN["n"] = 2
    full, prov = concat(a.metrics, a.gnn)
    t = get_regime("hllhc").gnn.t
    rec = subset(full, (0.0, t))  # arms: t = 0, frozen t, AMVF
    mu = rec.ev("mu")
    bins = {lab: b for lab, b in MU_BINS.items()
            if int(((mu >= b[0]) & (mu < b[1])).sum()) >= MIN_EVENTS}  # fmt: skip
    s = summarize(rec, n_boot=N_BOOT, seed=SEED, bins=bins)
    tots = {lab: totals(rec, (mu >= lo) & (mu < hi)) for lab, (lo, hi) in bins.items()}
    has = rec.ev("has_hs") > 0
    result = {
        "description": __doc__.splitlines()[0], "label": a.label, "t": t,
        "regime": get_regime("hllhc").to_dict(), "parts": prov, "arms": rec.arms,
        "n_events": int(len(mu)), "n_events_no_hs": int((~has).sum()),
        "headline": {lab: headline(s, tots[lab], 1, lab) for lab in bins},
        "headline_t0": {lab: headline(s, tots[lab], 0, lab) for lab in bins},
        "totals": tots, "summary": s, "hs_vs_hs_ntrk": hs_vs_ntrk(rec),
        "hs_ntrk_hist": np.bincount(rec.ev("n_hs_tracks")[has].astype(int)).tolist(),
    }  # fmt: skip
    a.out.mkdir(parents=True, exist_ok=True)
    (a.out / "chain.json").write_text(json.dumps(jsonable(result), indent=1) + "\n")
    for lab, h in result["headline"].items():
        print(f"[{lab}] Clean/truth {h['clean_per_truth']['gnn']:.4f} vs {h['clean_per_truth']['amvf']:.4f}; "
              f"trk eff/pur {h['trk_eff']['gnn']:.4f}/{h['trk_pur']['gnn']:.4f} vs "
              f"{h['trk_eff']['amvf']:.4f}/{h['trk_pur']['amvf']:.4f}; "
              f"HS sel {h['hs_selection']['gnn_rule']:.4f} vs {h['hs_selection']['amvf_stored']:.4f}")  # fmt: skip
    print(f"wrote {a.out / 'chain.json'}")


if __name__ == "__main__":
    main()
