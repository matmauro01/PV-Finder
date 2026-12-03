"""Shared helpers for the EB quick numbers (Dec 2026): data, matching, bootstrap, style.

The matcher reproduces ``compare_res_reco`` (efficiency_res_optimized_atlas.py)
in mm: candidate pairs |dz| <= w, greedy closest-first one-to-one assignment,
then a second pass in reco order in which an assigned reco claims every
still-unassigned truth vertex in its window (it becomes merged).
"""

from __future__ import annotations

import sys
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
from gnn.diagnostics.plot_style import (  # noqa: E402,F401
    atlas_label,
    save_figure,
    use_atlas_style,
)

INPUTS = REPO / "outputs/12_02_2026_output/eb_quick/inputs"
OUT = REPO / "outputs/12_02_2026_output/eb_quick"
WINDOW = 0.17
HS_WINDOW = 0.1
PVF_C, AMVF_C, TRUTH_C = "#0072B2", "#D55E00", "0.25"
SAMPLE = r"$\sqrt{s}=14$ TeV, $t\bar{t}$, ITk"
PU200_DESC = r"$185 \leq \mu \leq 215$"
# reco / truth label codes
CLEAN, MERGED, SPLIT, FAKE = 0, 1, 2, 3
T_CLEAN, T_MERGED, T_MISSED = 0, 1, 2
RES_A, RES_B, RES_C = 0.14318, 0.36200, -0.01797  # sigma(n) = A n^-B + C [mm]


def load(tag: str) -> dict[str, np.ndarray]:
    """PU200 inputs of one file written by extract_pu200.py."""
    d = np.load(INPUTS / f"pu200_{tag}.npz")
    return {k: d[k] for k in d.files}


def seg(a: np.ndarray, off: np.ndarray, i: int) -> np.ndarray:
    """Event i of a flat array with offsets."""
    return a[off[i] : off[i + 1]]


def sigma_model(n: np.ndarray) -> np.ndarray:
    """Position-resolution model of the note, sigma(n) = A n^-B + C [mm]."""
    return RES_A * np.power(np.asarray(n, np.float64), -RES_B) + RES_C


def classify(
    truth_z: np.ndarray, reco_z: np.ndarray, w: float = WINDOW
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Positional taxonomy of one event, as compare_res_reco.

    Returns (reco_cls, truth_cls, truth_owner, reco_primary): truth_owner is
    the reco index a truth vertex is assigned to (primary or claimed), -1 if
    missed; reco_primary is the truth index won in the one-to-one step, -1 if
    none.
    """
    tz = np.asarray(truth_z, np.float64)
    rz = np.asarray(reco_z, np.float64)
    nr, nt = len(rz), len(tz)
    reco_cls = np.full(nr, FAKE, np.int8)
    truth_cls = np.full(nt, T_MISSED, np.int8)
    owner = np.full(nt, -1, np.int64)
    primary = np.full(nr, -1, np.int64)
    if nr == 0 or nt == 0:
        return reco_cls, truth_cls, owner, primary
    d = np.abs(rz[:, None] - tz[None, :])
    ri, tj = np.nonzero(d <= w)
    # stable sort on distance; ties keep (reco, truth) insertion order
    order = np.argsort(d[ri, tj], kind="stable")
    for r, t in zip(ri[order], tj[order]):
        if primary[r] < 0 and owner[t] < 0:
            primary[r] = t
            owner[t] = r
    truth_cls[owner >= 0] = T_CLEAN
    near = d <= w
    for r in range(nr):
        nb = np.flatnonzero(near[r])
        if primary[r] < 0:
            reco_cls[r] = SPLIT if len(nb) else FAKE
            continue
        free = nb[owner[nb] < 0]
        if len(free):
            reco_cls[r] = MERGED
            owner[free] = r
            truth_cls[free] = T_MERGED
        else:
            reco_cls[r] = CLEAN
    return reco_cls, truth_cls, owner, primary


def boot_weights(n_ev: int, n_boot: int, seed: int) -> np.ndarray:
    """Event-bootstrap multiplicities, shape (n_boot, n_ev)."""
    rng = np.random.default_rng(seed)
    return rng.multinomial(n_ev, np.full(n_ev, 1.0 / n_ev), size=n_boot).astype(np.float64)  # fmt: skip


def boot_ratio(num: np.ndarray, den: np.ndarray, w: np.ndarray) -> tuple[np.ndarray, np.ndarray]:  # fmt: skip
    """Ratio of sums per column and its bootstrap error.

    num, den: per-event arrays (n_ev,) or (n_ev, n_bins); w from boot_weights.
    Returns (value, error) and keeps replicas paired across calls with the same w.
    """
    num = num.reshape(len(num), -1).astype(np.float64)
    den = den.reshape(len(den), -1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        val = num.sum(0) / den.sum(0)
        reps = (w @ num) / (w @ den)
    return val, np.nanstd(reps, axis=0, ddof=1)


def boot_ratio_reps(num: np.ndarray, den: np.ndarray, w: np.ndarray) -> np.ndarray:
    """Bootstrap replicas of a ratio of sums, shape (n_boot, n_bins)."""
    num = num.reshape(len(num), -1).astype(np.float64)
    den = den.reshape(len(den), -1).astype(np.float64)
    with np.errstate(invalid="ignore", divide="ignore"):
        return (w @ num) / (w @ den)


def per_event_hist(values: np.ndarray, weights: np.ndarray, ev: np.ndarray, n_ev: int, edges: np.ndarray) -> np.ndarray:  # fmt: skip
    """(n_ev, n_bins) sums of weights per event and bin of values."""
    b = np.digitize(values, edges) - 1
    ok = (b >= 0) & (b < len(edges) - 1)
    out = np.zeros((n_ev, len(edges) - 1))
    np.add.at(out, (ev[ok], b[ok]), weights[ok])
    return out


def desc(ax: plt.Axes, *lines: str) -> None:
    """ATLAS label plus the sample lines."""
    atlas_label(ax, desc="\n".join([SAMPLE, *lines]), desc_xy=(0.05, 0.88))


def ratio_figure() -> tuple[plt.Figure, plt.Axes, plt.Axes]:
    """Main panel plus a ratio panel, as the note's efficiency figures."""
    use_atlas_style()
    fig, (ax, rx) = plt.subplots(2, 1, figsize=(8, 7), sharex=True, gridspec_kw={"height_ratios": [3, 1], "hspace": 0.05})  # fmt: skip
    return fig, ax, rx


def bin_labels(edges: np.ndarray, integer: bool) -> list[str]:
    """Tick labels for category-style bins."""
    out = []
    for lo, hi in zip(edges[:-1], edges[1:]):
        if not np.isfinite(hi):
            out.append(f">{lo - 1:g}" if integer else f">{lo:g}")
        elif integer:
            out.append(f"{lo:g}" if hi - lo == 1 else f"{lo:g}-{hi - 1:g}")
        else:
            out.append(f"{lo:g}-{hi:g}")
    return out
