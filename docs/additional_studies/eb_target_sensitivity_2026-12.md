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

## Results: B ±10% and seed 7 (3 Dec 2026)

`scripts/eb_studies/compare_variants.py`, reference production s8, outputs
`outputs/12_03_2026_output/eb_compare/all_<tag>/compare.json`. All checks pass
(replay, bookkeeping, saved sigma, AMVF counts). Paired differences with
respect to production, r16638 (1,888 events) / r16443 (2,304 events):

| | d eff [pt] | d fakes/evt | d sigma_vtx-vtx [um] | d 68% [um] | d HS [pt] |
|---|---|---|---|---|---|
| seed7 | +0.21 / +0.26 | +1.65 / +1.70 | -2.8 / -2.3 | +0.85 / +1.48 | 0.00 / 0.00 |
| B+10% | -0.22 / -0.21 | +0.98 / +1.16 | -18.6 / -17.5 | +1.03 / +1.02 | -0.05 / -0.35 ± 0.14 |
| B-10% | -0.21 / -0.09 | -0.74 / -0.77 | +15.8 / +15.2 | -0.66 / -0.47 | -0.05 / -0.13 |
| AMVF | -3.08 / -3.07 | +0.95 / +1.23 | +80.4 / +83.2 | +0.56 / +0.96 | +0.05 / -0.13 |

Errors: about 0.04 pt (eff), 0.07 (fakes), 1.5 um (sigma), 0.2 um (68%).
Production: eff 83.22 / 83.06%, 18.6 fakes/evt, sigma 218 / 220 um.

Reading: the seed spread (0.2-0.3 pt eff, 1.7 fakes/evt, up to 1.5 um in the
68% residual) is as large as the B shifts in these quantities. The only clear
effect is sigma_vtx-vtx, monotonic in B: -18 um (-8%) for narrower targets,
+16 um for wider, against 3 um between seeds. Scaled to the real fit
uncertainty (±10% is about 3 scaled sigma) that is about ±6 um. Written into
Appendix D of the note (Table D.1) and the L201-206 reply, note commit 89d7fa1.

## Results: 0.02 mm bins (3 Dec 2026)

Saved eval (integral 0.372, width 6, centroid ±6, the production cuts at the
same physical sizes): eff +0.42 / +0.49 pt, fakes +2.53 / +2.61 per event,
splits +0.45 / +0.49, HS eff -0.58 / -0.78 pt, sigma_vtx-vtx -79 / -80 um.

The HS loss comes from the width cut: in 12 of the 13 HS misses on r16638 the
HS peak is present and tall but has fewer than 6 bins above 0.01 (the finer
model draws it narrower than 0.12 mm); with a smaller width cut a peak is
found within 0.02 mm of the true HS.

`scripts/eb_studies/bins002_matched.py` re-runs peak finding on the saved
24,000-bin histograms (no inference): it first replays the saved setting and
requires the saved peak positions bit for bit in every event, then bisects
the integral cut at a given width (`--width`) to the production fake rate,
then runs `compare_variants.py` with a `--matched` arm. Outputs
`outputs/12_03_2026_output/eb_compare/bins_matched_w{3,4}_<tag>/`
(width 6 in `bins_matched_<tag>/`).

At the production fake rate (r16638 / r16443):

| width | integral | d eff [pt] | d splits/evt | d HS [pt] | sigma_vtx-vtx [mm] | d 68% [um] |
|---|---|---|---|---|---|---|
| 6 | 0.479 / 0.475 | -0.02 / +0.02 | +0.31 / +0.33 | -0.58 / -0.78 | 0.155 / 0.157 | -1.05 / -0.72 |
| 4 | 0.478 / 0.482 | -0.01 / +0.03 | +0.38 / +0.42 | +0.05 / -0.09 | 0.149 / 0.151 | -1.05 / -0.72 |
| 3 | 0.481 / 0.485 | -0.02 / +0.02 | +0.50 / +0.55 | +0.05 / -0.09 | 0.145 / 0.147 | -1.10 / -0.73 |

Production: sigma 0.218 / 0.220 mm. Width 4 is quoted in the note (Appendix
D.3, Table D.2, note commit 6043114): same efficiency and HS efficiency,
sigma_vtx-vtx about 30% lower, +0.4 splits per event. The cuts were set on
these (non-test) events; CPU time of the 2,000-bin model not measured.

## sigma_vtx-vtx with truth-matched peaks only (10 Dec 2026)

sigma_vtx-vtx uses all peaks and no truth, so split and fake peaks near real vertices lower it. `scripts/eb_studies/bins002_split_sigma.py` refits it without split peaks, and with clean+merged peaks only. Peak labels come from the production matcher (0.17 mm). The 0.02 mm model is taken at the fake-matched cuts (width 4, integral 0.478 / 0.482). The "all" column reproduces the saved values.

r16638 / r16443, in um:

| | all peaks | without splits | clean+merged only |
|---|---|---|---|
| production s8 | 218.2 / 220.2 | 229.1 / 230.3 | 234.3 / 236.2 |
| 0.02 mm, same fakes | 149.4 / 151.4 | 170.4 / 173.5 | 206.1 / 208.7 |
| B+10% | 199.6 / 202.7 | 210.9 / 214.3 | 226.8 / 229.5 |
| B-10% | 234.0 / 235.4 | 241.1 / 241.7 | 243.7 / 244.9 |
| seed 7 | 215.4 / 217.9 | 225.8 / 229.0 | 231.9 / 233.1 |
| AMVF | 298.6 / 303.4 | 300.7 / 305.4 | 293.6 / 297.4 |

- The genuine 0.02 mm gain is 28 / 27 um (12%), not 69 um (30%). At the same number of fakes, the finer model's split and fake peaks fill the dip.
- The target-width dependence is -7.5 / -6.7 and +9.4 / +8.7 um, not -18 / +16 um. The seed spread is 2.4 / 3.1 um.
- The PV-Finder advantage over AMVF is 59 / 61 um with clean+merged peaks, against 80 / 83 um with all peaks. So the main-text comparison does not come from split or fake peaks.
- Outputs: `outputs/12_03_2026_output/eb_compare/bins_split_sigma_{r16638,r16443}.json`, `bvariants_split_sigma.json`, `amvf_split_sigma.json`.
- This is in Appendix D.1 and D.3 and the L201-206 reply. Note branch 9c5423f.
