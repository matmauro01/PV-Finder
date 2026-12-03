"""EB G1/K8 (meeting item 5): totals and figures of the full track-count scan.

Reads the per-interval counts written by track_count_scan.py and combines the
six training HDF5 files (5,173,600 events) and the two evaluation ROOT files.

    PYTHONPATH=src python -u scripts/eb_quick/item1_track_count_plot.py
"""

from __future__ import annotations

import json

import matplotlib.pyplot as plt
import numpy as np
from eb_lib import AMVF_C, OUT, PVF_C, desc, save_figure, use_atlas_style
from track_count_scan import N_SLOTS, N_SUB, summarise

D = OUT / "track_count"


def main() -> None:
    s = json.load(open(D / "summary.json"))
    train, ev = [], {}
    for name, f in s["files"].items():
        c = np.load(D / f"counts_{name}.npy")
        if f["kind"] == "train_h5":
            train.append(c)
        else:
            mu = np.repeat(np.load(D / f"mu_{name}.npy"), N_SUB)
            ev[name] = (c, mu)
    tr = np.concatenate(train)
    out = {"train_all": summarise(tr), "files": s["files"]}
    ev_all = np.concatenate([c for c, _ in ev.values()])
    ev_pu = np.concatenate([c[(m >= 185) & (m <= 215)] for c, m in ev.values()])
    out["eval_all_mu"] = summarise(ev_all)
    out["eval_pu200"] = summarise(ev_pu)
    out["all_pu200_files"] = summarise(np.concatenate([tr, ev_pu]))
    out["train_bad_rows"] = {k: [f["not_suffix_rows"], f["channel_mismatch_rows"]] for k, f in s["files"].items() if f["kind"] == "train_h5"}  # fmt: skip
    with open(D / "item1_summary.json", "w") as f:
        json.dump(out, f, indent=1)
    print(json.dumps({k: v for k, v in out.items() if k != "files"}, indent=1))

    use_atlas_style()
    fig, ax = plt.subplots(figsize=(8, 6))
    bins = np.arange(0, 1601, 16)
    t = out["train_all"]
    ax.hist(tr, bins=bins, histtype="step", lw=2, color=PVF_C, density=True, label=f"Training files ({t['n_intervals'] / 1e6:.1f} M intervals), max {t['max_per_interval']}")  # fmt: skip
    e = out["eval_pu200"]
    ax.hist(ev_pu, bins=bins, histtype="step", lw=2, color=AMVF_C, ls="--", density=True, label=f"Evaluation files, PU200 ({e['n_intervals'] / 1e3:.0f} k intervals), max {e['max_per_interval']}")  # fmt: skip
    ax.axvline(N_SLOTS, color="0.2", lw=1.5, ls=":", label=f"{N_SLOTS} track slots")
    ax.set_yscale("log")
    ax.set_xlabel("Selected tracks per 40 mm interval")
    ax.set_ylabel("Fraction of intervals / 16 tracks")
    ax.set_xlim(0, 1650)
    ax.set_ylim(1e-10, 1.0)
    desc(ax, r"$\langle\mu\rangle = 200$, all 12 intervals of every event", f"mean {t['mean_per_interval']:.0f} tracks per interval, none at {N_SLOTS}")  # fmt: skip
    ax.legend(
        loc="upper right", fontsize="x-small", frameon=False, bbox_to_anchor=(1.0, 0.7)
    )
    save_figure(fig, OUT / "item1", "item1_tracks_per_interval")

    fig, ax = plt.subplots(figsize=(8, 6))
    per_ev = tr.reshape(-1, N_SUB).sum(1)
    ax.hist(per_ev, bins=np.arange(0, 3201, 40), histtype="step", lw=2, color=PVF_C, weights=np.full(len(per_ev), 100.0 / len(per_ev)), label=f"Training files ({len(per_ev) / 1e6:.2f} M events), mean {per_ev.mean():.0f}")  # fmt: skip
    pe = ev_pu.reshape(-1, N_SUB).sum(1)
    ax.hist(pe, bins=np.arange(0, 3201, 40), histtype="step", lw=2, color=AMVF_C, ls="--", weights=np.full(len(pe), 100.0 / len(pe)), label=f"Evaluation files, PU200 ({len(pe)} events), mean {pe.mean():.0f}")  # fmt: skip
    ax.set_xlabel("Selected tracks per event")
    ax.set_ylabel("Events / 40 tracks [%]")
    ax.set_ylim(0, ax.get_ylim()[1] * 1.5)
    desc(ax, r"$\langle\mu\rangle = 200$ (evaluation: $185 \leq \mu \leq 215$)")
    ax.legend(loc="upper right", fontsize="x-small", frameon=False)
    save_figure(fig, OUT / "item1", "item1_tracks_per_event")


if __name__ == "__main__":
    main()
