"""Evaluate one EB variant with the production HL-LHC evaluation.

1000-bin variants run ``run_eval_pvf_run3.py`` unchanged (``--e2e-type v2``;
the checkpoint keys are those of ``TracksToHist_v2``).

For the 0.02 mm variant (``--n-bins 2000``) three things are patched, and
nothing else in the evaluation changes:
  * the model is built with a 2000-bin MLP output and 2000-bin U-Net input;
  * peak finding runs on the 24,000-bin histogram with ``--width-bins``
    (default 6, the same 0.12 mm as 3 bins at 0.04 mm); the integral and
    centroid cuts come from the CLI (pass --integral-threshold,
    --integral-threshold-res and --centroid-halfwidth explicitly);
  * the peak positions are converted from the function's hard-coded 0.04 mm
    grid to the 0.02 mm grid: z = (z_0.04 + 240) / 2 - 240, which is exact
    because the function is linear in the bin index.
Matching, efficiency, fakes, sigma_vtx-vtx and the hard-scatter numbers use
positions in mm and are untouched.
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "src"))
sys.path.insert(0, str(REPO / "src/pv_finder/evaluation/vertex_finding"))
sys.path.insert(0, str(Path(__file__).resolve().parent))

import run_eval_pvf_run3 as E  # noqa: E402
from train_variant import TracksToHistN  # noqa: E402


def patch_for_bins(n_bins: int, width_bins: int) -> None:
    if n_bins == 1000:
        return
    factor = n_bins // 1000
    orig_mlp = E.MaskedDNN
    orig_peaks = E.pv_locations_updated_res

    def mlp(**kw):
        kw["output_size"] = kw["output_size"] // 1000 * n_bins
        return orig_mlp(**kw)

    def peaks(hist, thr, integral, _min_width, min_height, centroid_hw):
        out = orig_peaks(hist, thr, integral, width_bins, min_height, centroid_hw)
        pos = (out[0] + 240.0) / factor - 240.0
        return (pos.astype(out[0].dtype), *out[1:])

    E.MaskedDNN = mlp
    E.TracksToHist_v2 = lambda t2kde, k2h: TracksToHistN(t2kde, k2h, n_bins)
    E.pv_locations_updated_res = peaks
    print(f"[eval_variant] {n_bins} bins: width >= {width_bins} bins, positions "
          f"rescaled by 1/{factor}")  # fmt: skip


if __name__ == "__main__":
    argv = sys.argv[1:]
    n_bins, width_bins = 1000, 6
    for flag in ("--n-bins", "--width-bins"):
        if flag in argv:
            k = argv.index(flag)
            val = int(argv[k + 1])
            del argv[k : k + 2]
            if flag == "--n-bins":
                n_bins = val
            else:
                width_bins = val
    sys.argv = [sys.argv[0], *argv]
    patch_for_bins(n_bins, width_bins)
    E.main(E._cli())
