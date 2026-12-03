# EB quick numbers (2 December 2026)

Numbers and plots asked for by the editorial board for the internal note.
Comment ids are from `eb_cds_comments_2026-12.md`; item numbers from
`meeting_eb_note_review_2026-11.md`.

Common setup unless stated otherwise:

- Working point: frozen `get_regime("hllhc")`, which is s8 density, cuts 0.184 / 0.0184, 0.17 mm window, 0.1 mm HS window, GNN v2 e527 at t = 0.94, and >= 2 tracks per vertex after the GNN.
- Events: r16443 entries 0-24,999. PU200 means 185 <= mu <= 215, which selects 1,920 events.
- Comparison: PV-Finder and AMVF (nTrk >= 2) always run on the same events.
- No inference was rerun. Everything comes from the saved 12 Nov evaluations (`outputs/11_12_2026_output/hllhc_final/`, `lowpu_final/`) and the ROOT truth.
- Errors: event bootstrap, 2,000 replicas, paired between the two algorithms.

Code is in `scripts/eb_quick/`. Outputs are in `outputs/12_02_2026_output/eb_quick/`; plot paths below are relative to it. Every plot exists as PDF and PNG, ATLAS style.

`extract_pu200.py` joins the saved peak cache (`fair_<tag>/cache_<tag>.npz`) with the ROOT truth, and checks event by event that mu, the n_trk >= 2 truth set and the AMVF set agree. `eb_lib.classify` reimplements `compare_res_reco` in mm. On r16443 it reproduces the saved Table 4.1 counts within 2 vertices out of about 190,000, the known float32 knife edge at 0.17 mm. The found-truth count is exact for PV-Finder.

## 1. Full track-count scan (G1, K8, item 5)

**Method.**
- Training files: all six PU200 HDF5 files of `config_hllhc_alleta_v6_small_s8.yml`. A track slot is real if its z0 is not -999999. In every one of the 62,083,200 rows the padding is a strict suffix and all 7 channels agree.
- Evaluation files: r16443 and r16638 have no HDF5, so the counts come from the ROOT z0. They are filled into the same 12 x 40 mm intervals the evaluation builds, with no truncation.
- Scripts: `track_count_scan.py`, `item1_track_count_plot.py`.

| | Training HDF5 (6 files) | Eval ROOT, all mu | Eval ROOT, PU200 |
|---|---:|---:|---:|
| Events | 5,173,600 | 199,800 | 15,360 |
| 40 mm intervals | 62,083,200 | 2,397,600 | 184,320 |
| Max real tracks per interval | **1,103** | 972 | 972 |
| Intervals at 1,536 | **0** | 0 | 0 |
| Intervals above 1,024 / 1,000 | 27 / 49 | 0 / 0 | 0 / 0 |
| Mean / median per interval | 114.2 / 26 | 58.9 / 4 | 109.4 / 24 |
| 99% / 99.99% per interval | 554 / 777 | 420 / 661 | 533 / 773 |
| Mean / median tracks per event | 1,370 / 1,365 | 707 / 691 | 1,313 / 1,309 |
| 99% / max tracks per event | 1,897 / 2,757 | 1,582 / 2,411 | 1,861 / 2,411 |

- Maximum per training file: 1,086 (r16438), 1,014 (r16633), and 1,059 / 1,079 / 1,103 / 1,079 (601237 _1 to _4).
- The busiest interval fills 72% of the slots, 433 below the limit. No track was ever dropped.
- The earlier 1,007 came from a 288,000-interval sample.

Plots: `item1/item1_tracks_per_interval`, `item1/item1_tracks_per_event`.

## 2. HS vertex position residual at PU200 (K19, item 12)

**Method.**
- Residual: z_reco - z_HS of the reconstructed vertex closest to the true HS within 0.1 mm, on the 1,920 PU200 events.
- Three positions:
  - the PV-Finder histogram peak (before the GNN);
  - PV-Finder + GNN, the 3D adaptive fit of the GNN tracks of the HS peak (the note's HS position, from `chain_t_metrics --hs-min-tracks 2`);
  - AMVF.
- Widths: "68%" is half of the 16-84% interval; "iter. RMS" is the iterative 3-RMS of `itk_hs_resolution_2026-11-09.md`.
- That document used the old cuts (integral 0.30) and had no post-GNN fit, so the peak numbers here are new for s8. The iterative RMS reproduces the note anchors (9.52 / 10.24 um).
- Script: `item2_hs_resolution.py`.

| | HS within 0.1 mm | 68% [um] | 68% of \|r\| [um] | iter. RMS [um] | 0.1 mm / 68% |
|---|---:|---:|---:|---:|---:|
| PV-Finder peak | 1,918 | 12.29 ± 0.28 | 12.31 ± 0.30 | 12.49 ± 0.31 | 8.1 |
| PV-Finder + GNN, 3D fit | 1,918 | **9.17 ± 0.25** | 9.15 ± 0.26 | 9.52 ± 0.26 | 10.9 |
| AMVF | 1,916 | **9.67 ± 0.25** | 9.68 ± 0.24 | 10.24 ± 0.29 | 10.3 |

- Paired on the 1,915 events where both reconstruct the HS:
  - GNN fit minus AMVF: -0.51 ± 0.21 um (68%) and -0.72 ± 0.21 um (iterative RMS).
  - Peak minus AMVF: +2.60 ± 0.30 um and +2.23 ± 0.34 um.
- The 0.1 mm HS window is 8 to 11 times the HS 68% residual.
- With a 1 mm match, only 2 PV-Finder (0.10%) and 4 AMVF (0.21%) HS residuals lie between 0.1 and 1 mm. The window removes essentially nothing.

Plots: `item2/item2_hs_residual_core_r16443` (±0.1 mm), `item2/item2_hs_residual_tail_r16443` (|dz| up to 1 mm, log).

## 3. Efficiency vs truth n_trk and sum pT (K17, item 11)

**Method.**
- Efficiency: the Table 4.1 (Eq. (1)) efficiency, i.e. a truth vertex with n_trk >= 2 counts as found if a reconstructed vertex lies within 0.17 mm. Asserted per event against the classifier.
- Binned in truth n_trk, and in the scalar pT sum of the reconstructed tracks truth-matched to the vertex (`RecoTrack_pT` over `TruthVertex_assocTracks`). These are the same tracks n_trk counts.
- Sum pT is therefore available. It uses reconstructed selected tracks (pT >= 0.9 GeV), so the lowest bin starts at 1.8 GeV.
- Script: `item34_eff_fakes_vs_vars.py`.

| n_trk | 2 | 3 | 4 | 5 | 6-7 | 8-10 | 11-15 | 16-20 | 21-30 | 31-50 | 51-80 | >80 |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| truth vertices | 32,728 | 24,212 | 18,232 | 14,498 | 21,976 | 22,804 | 25,536 | 16,968 | 20,279 | 13,888 | 2,439 | 178 |
| PV-Finder [%] | 53.97 | 65.62 | 74.05 | 80.20 | 86.99 | 93.30 | 97.35 | 99.27 | 99.81 | 99.99 | 100 | 100 |
| AMVF [%] | 47.88 | 60.42 | 70.01 | 76.47 | 83.45 | 90.33 | 95.31 | 97.97 | 99.31 | 99.88 | 100 | 100 |

| sum pT [GeV] | 1.8-3 | 3-4 | 4-5 | 5-7 | 7-10 | 10-15 | 15-20 | 20-30 | 30-50 | 50-100 | >100 |
|---|---|---|---|---|---|---|---|---|---|---|---|
| truth vertices | 27,011 | 18,443 | 14,520 | 21,990 | 23,080 | 25,958 | 17,935 | 23,848 | 24,344 | 13,841 | 2,768 |
| PV-Finder [%] | 53.32 | 62.64 | 69.33 | 75.96 | 84.02 | 91.84 | 96.29 | 98.45 | 99.59 | 99.85 | 99.46 |
| AMVF [%] | 47.22 | 57.06 | 64.44 | 71.90 | 80.56 | 88.74 | 93.92 | 96.97 | 98.94 | 99.75 | 99.10 |

- Statistical errors are 0.1-0.4 pt per bin; paired differences 0.04-0.29 pt.
- The n_trk curve equals the saved `chain_extras` numbers exactly.
- The vertices neither algorithm finds are the low-multiplicity, low-sum-pT ones. PV-Finder's relative gain is largest there (ratio 1.13 in the lowest bins).

Plots: `item34/item3_eff_vs_ntrk_r16443`, `item34/item3_eff_vs_sumpt_r16443`.

## 4. Fakes and splits vs local truth density (item 11)

**Method.**
- Fraction of reconstructed vertices labelled fake or split (positional taxonomy, 0.17 mm, before the GNN), in bins of the local density at the reconstructed position.
- Density: stored truth vertices (any n_trk) within ±2 mm, divided by 4 mm. This is the ITk definition, centred on the reconstructed vertex.
- Script: `item34_eff_fakes_vs_vars.py`.

| density [vertices/mm] | 0-0.5 | 0.5-1 | 1-1.5 | 1.5-2 | 2-2.5 | > 2.5 |
|---|---:|---:|---:|---:|---:|---:|
| reco vertices, PV-Finder / AMVF | 26,623 / 26,013 | 69,258 / 68,483 | 59,639 / 58,008 | 28,440 / 26,634 | 8,034 / 7,294 | 1,670 / 1,476 |
| fake, PV-Finder [%] | 24.6 ± 0.3 | 20.2 ± 0.1 | 16.9 ± 0.2 | 14.3 ± 0.2 | 11.8 ± 0.4 | 10.2 ± 0.7 |
| fake, AMVF [%] | 27.6 ± 0.3 | 21.9 ± 0.1 | 18.2 ± 0.2 | 15.1 ± 0.2 | 11.8 ± 0.4 | 10.2 ± 0.8 |
| split, PV-Finder [%] | 0.41 ± 0.04 | 0.53 ± 0.03 | 0.60 ± 0.03 | 0.64 ± 0.05 | 0.66 ± 0.09 | 0.54 ± 0.18 |
| split, AMVF [%] | 0.23 ± 0.03 | 0.20 ± 0.02 | 0.18 ± 0.02 | 0.15 ± 0.02 | 0.12 ± 0.04 | 0.27 ± 0.13 |
| merged, PV-Finder [%] | 0 | 5.4 | 12.5 | 19.0 | 24.3 | 34.3 |
| merged, AMVF [%] | 0 | 5.5 | 13.0 | 20.4 | 26.0 | 38.1 |

- Fakes: the fake fraction falls with density for both algorithms. A fake peak in a dense region more often has a truth vertex inside its window by chance, so it is no longer counted as fake.
- PV-Finder has 5 to 11% fewer fakes (relative) below 2 vertices/mm and the same above.
- Splits: PV-Finder's split fraction is 2 to 5 times AMVF's and rises with density, while AMVF's falls.
- The merged fraction (backup) grows the same way for both. It is zero in the lowest bin by construction.

Plots: `item34/item4_fake_frac_vs_density_r16443`, `item34/item4_split_frac_vs_density_r16443` (backup `item4_merged_frac_vs_density_r16443`).

## 5. Reconstructed vertices vs mu (G24)

**Method.**
- Shown: mean vertices per event in mu bins, error RMS/sqrt(N), as in IDTR-2021-01 Fig. 26a.
- High pile-up, r16443 (25,000 events, flat mu 0-210): PV-Finder peaks; PV-Finder + GNN vertices with >= 2 tracks at t = 0.94; AMVF with >= 2 tracks; truth with n_trk >= 2. Source: saved chain metrics.
- Low pile-up: the frozen `lowpu` evaluations, i.e. e400 peaks and AMVF. In data, AMVF is the stored, beam-spot corrected reference.
- Run 2 MC also has truth and PV-Finder + GNN (t = 0.97, >= 2 tracks). No per-event post-GNN counts were saved for data.
- Script: `item5_nvtx_vs_mu.py`.

| Sample | <mu> | truth | PV-Finder peaks | PV-Finder + GNN | AMVF |
|---|---:|---:|---:|---:|---:|
| r16443 PU200 (1,920 evt) | 192.5 | 111.3 | 100.9 | 79.6 | 97.9 |
| r16443 all (25,000 evt) | 99.6 | 58.0 | 55.6 | 44.2 | 54.1 |
| r16638 all (25,000 evt, pre-GNN) | | 58.0 | 55.4 | | 53.9 |
| Run 2 MC (2,550 evt) | 38.9 | 28.3 | 24.0 | 23.2 | 22.5 |
| Run 2 data 2018 (2,500 evt) | 42.5 | | 24.3 | | 22.5 |
| Run 3 data (2,500 evt) | 50.0 | | 28.6 | | 26.9 |

- PV-Finder peaks lie above AMVF at every mu, in simulation and in data: by 1.5 to 1.8 vertices per event at <mu> = 40-50 and by 3.0 at PU200.
- After the GNN with the >= 2-track rule, PV-Finder at HL-LHC drops below AMVF: 79.6 vs 97.9 at PU200. This is the 1-track candidate loss documented in `hllhc_final_numbers_2026-11-12.md` (odd item 1).
- At low pile-up the GNN list stays above AMVF (23.2 vs 22.5).

Plots: `item5/item5_nvtx_vs_mu_hllhc`, `item5/item5_nvtx_vs_mu_lowpu`.

## 6. Shared peaks: all truth vertices merged (G7, G20, item 8)

**Method.**
- Current rule: of the truth vertices sharing one reconstructed peak, the one won in the one-to-one step is clean and the others are merged.
- Alternative: all of them are merged.
- Guglielmo's criterion: the primary is merged only if a partner is resolvable, i.e. farther from it than the resolution. Thresholds used:
  - sigma_pair = sqrt(sigma(n1)^2 + sigma(n2)^2), with sigma(n) = 0.14318 n^-0.362 - 0.01797 mm;
  - multiples of sigma_pair;
  - 0.1694 mm and 0.217 mm.
- Sample: before the GNN, 0.17 mm, PU200.
- Script: `item6_merged_counting.py`.

r16443 (213,738 truth vertices):

| | PV-Finder | AMVF | Diff [pt] |
|---|---:|---:|---:|
| Truth clean / merged / missed, current | 156,794 / 20,727 / 36,217 | 149,821 / 20,855 / 43,062 | |
| Truth clean / merged / missed, all merged | 137,662 / 39,859 / 36,217 | 130,626 / 40,050 / 43,062 | |
| Truth vertices changing clean -> merged | **19,132** | **19,195** | |
| Reco clean / merged / split / fake (unchanged) | 137,662 / 19,132 / 1,076 / 35,794 | 130,626 / 19,195 / 353 / 37,734 | |
| Eq. (1) efficiency (unchanged) [%] | 83.06 ± 0.08 | 79.85 ± 0.09 | +3.20 ± 0.06 |
| One-to-one efficiency (unchanged) [%] | 73.36 ± 0.09 | 70.10 ± 0.09 | +3.26 ± 0.06 |
| Clean truth fraction, all merged [%] | 64.41 ± 0.12 | 61.12 ± 0.11 | +3.29 ± 0.06 |
| Clean truth fraction, merged if dz > 1 sigma_pair [%] | 68.23 ± 0.10 | 64.89 ± 0.10 | +3.34 ± 0.06 |
| Clean truth fraction, merged if dz > 0.1694 mm [%] | 72.12 ± 0.09 | 68.80 ± 0.09 | |
| Clean truth fraction, merged if dz > 3 sigma_pair [%] | 72.79 ± 0.09 | 69.41 ± 0.09 | |

**Notes on the table.**
- The one-to-one efficiency is the first-step matching. It equals the current clean-truth count exactly (156,794 / 213,738), so relabelling does not change it.
- The reco-side labels do not change either: a shared peak is already merged.
- Under the alternative, clean truth equals clean reco by construction.

**Separation of the shared pairs.** There are 20,727 (PV-Finder) and 20,855 (AMVF) claimed truth vertices, each paired with its peak's primary.

| | PV-Finder | AMVF |
|---|---:|---:|
| median dz / median sigma_pair [mm] | 0.089 / 0.081 | 0.090 / 0.081 |
| pairs with dz > 1 sigma_pair | 55.2% | 55.7% |
| dz > 2 sigma_pair | 20.5% | 21.9% |
| dz > 3 sigma_pair | 5.9% | 7.1% |
| dz > 0.1694 mm | 12.9% | 13.5% |
| dz > 0.217 mm (sigma_vtx-vtx) | 3.4% | 3.7% |

- With the resolution-model criterion, about half of the shared pairs are separated by more than 1 sigma of the pair, but only 6-7% by more than 3 sigma.
- With the window (0.1694 mm) or sigma_vtx-vtx, 13% and 3.5% are resolvable.
- The PV-Finder lead over AMVF is 3.2 to 3.4 pt under every counting.
- r16638 agrees: 18,623 / 18,698 clean -> merged; clean fraction all merged 64.59 vs 61.36%.

Plots: `item6/item6_truth_labels_r16443` (clean + merged bars per rule), `item6/item6_shared_pair_dz_mm_r16443`, `item6/item6_shared_pair_dz_sigma_r16443`.

## 7. Fig. 2.3 resolution study with PV-Finder vertices (G6)

**Method.**
- The procedure of `src/pv_finder/diagnostics/resolution_fit_v2.py` is imported unchanged:
  - one Gaussian + flat fit per n_trk group, 200 bins over ±2 mm;
  - groups with fewer than 200 pairs dropped;
  - 0.2% error floor;
  - power law A n^-B + C.
- Pairs are built as in `amvf_resolution_vs_ntracks.py`: greedy one-to-one within 2 mm against the truth vertices with n_trk >= 2 (its loader keeps only those).
- Events: the s8 peaks exist only on the held-out files, so PV-Finder and AMVF both use r16443 + r16638 PU200 (3,808 events). The note's AMVF fit (training file r16633, 99,800 events) is overlaid as the reference.
- Script: `item7_resolution_model.py`.

| | pairs | A [mm] | B | C [mm] | chi2/ndf |
|---|---:|---:|---:|---:|---:|
| PV-Finder (s8) | 347,422 | 0.1499 ± 0.0011 | 0.287 ± 0.006 | -0.0320 ± 0.0016 | 9.0 |
| AMVF, same events | 340,252 | 0.1467 ± 0.0008 | 0.320 ± 0.007 | -0.0256 ± 0.0013 | 6.9 |
| AMVF, note (r16633) | 9,243,820 | 0.14318 | 0.362 | -0.01797 | 60.2 |

| n_trk | 2 | 5 | 10 | 20 | 50 | 100 |
|---|---:|---:|---:|---:|---:|---:|
| PV-Finder fit [um] | 90.8 | 62.4 | 45.4 | 31.4 | 16.7 | 7.9 |
| AMVF fit, same events [um] | 91.9 | 62.0 | 44.6 | 30.6 | 16.3 | 8.0 |
| Note fit [um] | 93.4 | 62.0 | 44.2 | 30.4 | 16.8 | 9.1 |

- A, B and C are strongly correlated: the curves agree far better than the parameters suggest.
- Per-group ratio PV-Finder / AMVF: 0.98 at n_trk = 2, 1.00-1.07 for n_trk 3-77, and 1.17 ± 0.08 in the last group (78-87).
- A resolution model derived from PV-Finder instead of AMVF would change the targets by only a few percent.

Plot: `item7/item7_resolution_vs_ntrk_pvf_amvf` (with ratio panel).

## Reproduction

```bash
# tmux, repo root, venv, ulimit -v 33554432
PYTHONPATH=src python -u scripts/eb_quick/track_count_scan.py --workers 12 --out outputs/12_02_2026_output/eb_quick/track_count  # 15 min
PYTHONPATH=src python -u scripts/eb_quick/extract_pu200.py --out outputs/12_02_2026_output/eb_quick/inputs
cd scripts/eb_quick && export PYTHONPATH=../../src
for s in item1_track_count_plot item6_merged_counting item2_hs_resolution item7_resolution_model item34_eff_fakes_vs_vars item5_nvtx_vs_mu; do python -u $s.py; done
```
