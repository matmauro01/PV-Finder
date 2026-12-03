"""Paired comparison of the EB variants against the nominal retrain.

Runs ``scripts/freeze_candidates_compare.py`` (efficiency Eq. (1) at 0.17 mm,
fakes per event, hard-scatter efficiency at 0.1 mm, sigma_vtx-vtx, 68%
residual, paired event bootstrap) with two adaptations for the 0.02 mm
variant, whose saved histograms have 24,000 bins:
  * its pkl records centroid half-width 6 (0.12 mm, the same as 3 bins at
    0.04 mm), so the loader accepts 6 for that model;
  * the offline replay of its saved peaks is skipped (the replay peak finder
    assumes 0.04 mm bins). Its peaks are the ones its own evaluation found.
Every other check (identical events and truth, bookkeeping, saved sigma and
AMVF counts for the reference) runs unchanged.

Usage (repo root):
  python scripts/eb_studies/compare_variants.py --tag r16638 \
    --root data/run4_all_etas/Run4_MC21_ITk_LatestJuly2026/ATLAS_PVFinderData_601229_e8481_s4494_r16638_PU200.root \
    --ref nominal --model nominal=<dir> --model bplus=<dir> ... --out <dir>
"""

from __future__ import annotations

import sys
from pathlib import Path

REPO = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO / "scripts"))
sys.path.insert(0, str(REPO / "src"))

import freeze_candidates_compare as F  # noqa: E402
import matched_fp_scan as M  # noqa: E402

FINE = "bins002"
_load, _replay = F.load, F.check_replay


def load(path: Path) -> dict:
    if FINE in str(path):
        old = M.CENTROID_HW
        M.CENTROID_HW = 6
        try:
            return _load(path)
        finally:
            M.CENTROID_HW = old
    return _load(path)


def check_replay(name: str, run: dict):
    if name.startswith(FINE):
        print(f"  {name}: replay skipped (0.02 mm bins); using its saved peaks")
        return None
    return _replay(name, run)


F.load, F.check_replay = load, check_replay

if __name__ == "__main__":
    F.main()
