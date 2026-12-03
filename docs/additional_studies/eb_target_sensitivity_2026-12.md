# Target-width and bin-size sensitivity of s8 (EB request, Dec 2026)

EB items 7 and the bin-size appendix from
`meeting_eb_note_review_2026-11.md`. Decision (Mattia, Lauren): vary the
exponent B of the resolution model sigma(n) = A n^-B + C by ±10%, keep A and
C; separately train with 0.02 mm bins. Full trainings with the exact s8
recipe.

## Runs

All runs use the production s8 recipe and data
(`configs/vertex_finding/config_hllhc_alleta_v6_small_s8.yml`: six PU200
files, 59,599,872 training and 1,862,496 validation sub-events from the
rng(42) split, 1 + 1 epochs, batch 128, checkpoints every 50k steps).

| Run | What changes | Seed | GPU | tmux | Config |
|---|---|---|---|---|---|
| production s8 | (reference, Nov 2026) | 42 | - | - | config_hllhc_alleta_v6_small_s8.yml |
| seed7 | nothing: the training-to-training spread | 7 | 0 | eb_seed7 | configs/eb_studies/eb_s8_seed7.yml |
| bins002 | 0.02 mm bins: 2,000 output bins (568,593 parameters) | 42 | 1 | eb_train_bins002 | configs/eb_studies/eb_s8_bins002.yml |
| bplus | B = 0.39820 (+10%) | 42 | 2 | eb_train_bplus | configs/eb_studies/eb_s8_bplus.yml |
| bminus | B = 0.32580 (-10%) | 42 | 3 | eb_train_bminus | configs/eb_studies/eb_s8_bminus.yml |

The nominal is A = 0.14318 mm, B = 0.36200, C = -0.01797 mm (the fit has
B = 0.36200 ± 0.00164, or ± 0.0128 after scaling by sqrt(chi2/ndf = 60.2),
so ±10% is about ±3 scaled standard deviations). At n = 2, B ± 10% changes
the width by about 3%; at n = 20, by about 18%.

Scripts: `scripts/eb_studies/` (`train_variant.py`, `train_seed.py`,
`run_variant.sh`, `run_seed.sh`, `wait_and_run.sh`). The variant runs feed
the production batches (same split, order and seed); only the targets
differ. Phase 1 also saves every 50k steps (`phase1_saver.py`). Resume:
`--phase1-checkpoint` to skip Phase 1, `--resume` for a Phase-2 epoch
checkpoint (production behaviour; there is no mid-epoch resume).

## Targets

`scripts/eb_studies/build_full_targets.py`, output
`outputs/11_29_2026_output/eb_studies/targets_full/<variant>/` (LZF shards of
10,000 events, channel 0 only, 120-row chunks as in the production files).

- Every one of the 62,083,200 sub-events of the six files was rebuilt. The
  nominal histogram, rebuilt in memory with `root_to_h5._build_truth_histogram`,
  matches the stored `target_y_split[:, 0]` bit for bit for every
  sub-event (0 mismatches).
- B±10% use the same function with B changed.
- 0.02 mm: the same formula on a 24,000-bin grid, ±11 bins filled (±5 at
  0.04 mm), stored as a density per 0.04 mm (x2 per bin), so heights match
  the nominal and bin sums are twice the nominal. The bin convention is the
  production one (bin j holds the Gaussian integral around z = -240 + w j),
  consistent with the peak finder.
- Build rate on the loaded machine (load about 330): 143k sub-events/s with
  30 processes for 0.02 mm (7.2 min), 80-87k/s with 12 processes for each of
  B+ and B- (12 min).

## Evaluation (after training)

`scripts/eb_studies/run_eval.sh` (frozen HL-LHC chain, 0.17 mm window,
integral 0.186, no height cut, centroid ±3) at Phase-2 step 450,000, the step
of the frozen production checkpoint, on non-test events only:
r16638 entries 0-24,999 and r16443 entries 25,000-49,999, mu 185-215. The
final test set (r16443 entries 0-24,999) is not read. Production s8 and
seed7 are evaluated with the same script.

For 0.02 mm the evaluation builds the 2,000-bin model, runs the production
peak finder with width >= 6 bins, centroid ±6 bins and integral 0.372 (the
same physical cuts), and converts positions to the 0.02 mm grid
(`eval_variant.py`). Matching and all metrics are unchanged.

Paired comparison: `scripts/eb_studies/compare_variants.py` (wraps
`scripts/freeze_candidates_compare.py`: efficiency Eq. (1), fakes per
event, HS efficiency at 0.1 mm, sigma_vtx-vtx, 68% residual, paired event
bootstrap) with production s8 as reference and seed7 as the spread. The
offline replay check is skipped for 0.02 mm only.

Read a variant's shift as real only if it is clearly larger than the
production-to-seed7 difference.

## Schedule (measured 2 Dec 19:19 ET, all four runs and the production eval going)

Phase-1 step rates 24-30 it/s each (production s8 alone: 14 it/s in Phase 1,
about 28 it/s in Phase 2). Expected, assuming Phase 2 at about 25 it/s:

| Run | Started | Phase 1 ends | Step 450k (eval starts) | Eval done |
|---|---|---|---|---|
| bplus | 19:08 | about 23:30 | about 04:30 | about 06:00 |
| bins002 | 19:04 | about 23:50 | about 05:30 (2,000 bins may be slower) | about 07:00 |
| bminus | 19:08 | about 00:10 | about 05:20 | about 06:45 |
| seed7 | 18:54 | about 00:30 | about 05:30 | about 07:00 |
| production eval | 19:20 | - | - | about 20:40 |

Evaluations start automatically (tmux `eb_eval_<name>`,
`scripts/eb_studies/wait_and_eval.sh`) when the step-450,000 checkpoint is
written.
