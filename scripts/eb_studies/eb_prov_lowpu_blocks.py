"""EB G14: conditions dependence on collision data, split by beam-spot block.

The low pile-up ntuples carry no run number, lumi block, MC channel or campaign
branch, so mc20a/e or mc23a/e and data periods cannot be separated. The only
conditions label stored is the beam spot, which on data is updated per lumi
block range. This script groups the saved November evaluations
(outputs/11_12_2026_output/lowpu_final/vf_run2, vf_run3) by beam-spot block and
reports PV-Finder and AMVF vertices per event and the AMVF-vertex recovery per
block. The Run 2 MC has a single simulated beam spot and is not split.

Usage (repo root):
    venv/bin/python -u scripts/eb_studies/eb_prov_lowpu_blocks.py \
        --out outputs/12_02_2026_output/eb_gnn_prov/B3
"""

from __future__ import annotations

import argparse
import json
import pickle
from pathlib import Path

import numpy as np
import uproot

LOWPU = Path("outputs/11_12_2026_output/lowpu_final")
RUN2 = (
    "data/run2/Run2_Data/user.rgarg.data18_13TeV.00364076.physics_ZeroBias.AOD1_EXT0/"
    "user.rgarg.49035490.EXT0._000002.ATLAS_PVFinderData_Run3Data.root"
)
SAMPLES = {
    "run2_data": (LOWPU / "vf_run2", RUN2),
    "run3_data": (LOWPU / "vf_run3", "data/run3/file_3.root"),
}
BS = [
    "BeamPosX",
    "BeamPosY",
    "BeamPosZ",
    "BeamPosSigmaX",
    "BeamPosSigmaY",
    "BeamPosSigmaZ",
]


def block_ids(
    root: str, entries: np.ndarray
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Beam-spot block id, ROOT mu and ROOT BeamPosZ for the given entries."""
    stop = int(entries.max()) + 1
    a = uproot.open(root)["PVFinderData"].arrays(
        BS + ["ActualNumOfInt"], entry_stop=stop, library="np"
    )
    tup = np.stack([np.round(a[k].astype(float), 5) for k in BS], 1)[entries]
    _, inv = np.unique(tup, axis=0, return_inverse=True)
    return inv.ravel(), a["ActualNumOfInt"][entries], a["BeamPosZ"][entries]


def summarise(per_event: list[dict], blocks: np.ndarray) -> list[dict]:
    """Per-block counts; recovery = (clean + merged reference vertices) / reference."""
    rows = []
    for b in np.unique(blocks):
        ev = [e for e, bb in zip(per_event, blocks) if bb == b]
        n_ref = sum(e["n_truth"] for e in ev)
        rows.append(
            {
                "block": int(b),
                "events": len(ev),
                "mean_mu": float(np.mean([e["mu"] for e in ev])),
                "beam_z_mm": float(ev[0]["beam_z"]),
                "pvf_per_event": sum(e["n_pred"] for e in ev) / len(ev),
                "amvf_ref_per_event": n_ref / len(ev),
                "pvf_over_amvf": sum(e["n_pred"] for e in ev) / max(n_ref, 1),
                "recovery": sum(e["tc"] + e["tm"] for e in ev) / max(n_ref, 1),
                "no_ref_per_event": sum(e["fake"] for e in ev) / len(ev),
            }
        )
    return rows


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--out", type=Path, required=True)
    args = ap.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    result = {}
    for name, (d, root) in SAMPLES.items():
        res = pickle.load(open(d / "eval_results.pkl", "rb"))
        pe = res["per_event"]
        idx = np.array([e["event_idx"] for e in pe], dtype=int)
        blocks, mu, bz = block_ids(root, idx)
        mu_ok = np.allclose(mu, [e["mu"] for e in pe], atol=1e-3)
        bz_ok = np.allclose(bz, [e["beam_z"] for e in pe], atol=1e-4)
        rows = summarise(pe, blocks)
        tot = summarise(pe, np.zeros(len(pe), dtype=int))[0]
        big = [r for r in rows if r["events"] >= 100]
        spread = {
            k: [min(r[k] for r in big), max(r[k] for r in big)]
            for k in (
                "pvf_per_event",
                "amvf_ref_per_event",
                "pvf_over_amvf",
                "recovery",
                "mean_mu",
            )
        }
        result[name] = {
            "entry_alignment_mu_ok": bool(mu_ok),
            "entry_alignment_beamz_ok": bool(bz_ok),
            "n_blocks": len(rows),
            "inclusive": tot,
            "blocks": rows,
            "range_over_blocks_with_ge100_events": spread,
        }
        print(name, "blocks", len(rows), "aligned", mu_ok, bz_ok, flush=True)
        for r in rows:
            print(
                "  ",
                {k: round(v, 4) if isinstance(v, float) else v for k, v in r.items()},
            )
    (args.out / "lowpu_beamspot_blocks.json").write_text(json.dumps(result, indent=1))


if __name__ == "__main__":
    main()
