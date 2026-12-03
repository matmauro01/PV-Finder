# Docs

Project wiki. Each page describes the current state of one topic. Rewrite (don't append) when things change.

- [Presentations](presentations.md) — September 14, 2026 talk and reading decks, with the factual review against the current technical note.

## Models

- [vertex_finding](models/vertex_finding.md) — UNet (PV-Finder)
- [vertex_association](models/vertex_association.md) — GNN post-filter

## Data

- [monte_carlo](data/monte_carlo.md) — Simulated collisions
- [run_2](data/run_2.md) — Real ATLAS Run 2 data
- [run_3](data/run_3.md) — Real ATLAS Run 3 data
- [run_4](data/run_4.md) — HL-LHC PU200 simulation (with timing)
- [run_4_all_etas](data/run_4_all_etas.md) — **current** HL-LHC PU200, full ITk acceptance |eta|<4 (July 2026 re-production)

## Training

- [vertex_finding](training/vertex_finding.md) — PVF training
- [vertex_association](training/vertex_association.md) — GNN training
- [Full-pileup GNN run, 2026-09-24](evaluation/gnn_full_pileup_training_2026-09-24.md) — split, recipe, tmux monitoring and validation plan
- [Full-pileup GNN v2 (more data), 2026-11-11](evaluation/gnn_full_pileup_training_v2_2026-11-11.md) — v1 recipe on 149,820 events, same val/test; done, e527 chosen (see gnn_v2_freeze)

## Evaluation

- [**metric_definitions**](evaluation/metric_definitions.md) — **start here.** What every number means: formulas, denominators, code paths, the two taxonomies, and the traps
- [amvf_fairness_audit](evaluation/amvf_fairness_audit.md) — is the PVF vs AMVF comparison apples-to-apples, and by how much
- [atlas_fig25_crosscheck](evaluation/atlas_fig25_crosscheck.md) — our vertex categories vs ATLAS IDTR-2021-01 Fig. 25: same 70% rule, AMVF reproduces their plot
- [hs_chain_studies_2026-11-09](evaluation/hs_chain_studies_2026-11-09.md) — HS reco / Clean-HS / HS-track fraction / HS selection vs mu for PV-Finder+GNN, z0 baseline and AMVF; 80.7% vs ITk ~92% reconciled (stored primary vs re-ranked links)
- [matching_window_audit_2026-11-09](evaluation/matching_window_audit_2026-11-09.md) — the 0.1694 mm / 0.1 mm (HS) window rule, its justification, every inconsistency and the note edits
- [data_mc_validation_2026-11-09](evaluation/data_mc_validation_2026-11-09.md) — no Run 3 MC exists; Fig. 6.2 with MC; AMVF-as-reference bias measured in MC
- [run2_vs_run4_resolution_2026-11-09](evaluation/run2_vs_run4_resolution_2026-11-09.md) — why the AMVF/PVF σ_vtx-vtx gap shrinks from 1.9 (Run 2) to 1.3 (PU200)
- [itk_hs_resolution_2026-11-09](evaluation/itk_hs_resolution_2026-11-09.md) — HS longitudinal resolution with the ITk-paper definition: PVF 12.4 vs AMVF 10.2 µm
- [vertex_finding](evaluation/vertex_finding.md) — PVF metrics
- [resolution_vs_mu_2026-11-11](evaluation/resolution_vs_mu_2026-11-11.md) — HL-LHC sigma_vtx-vtx and 68% residual vs mu with capped errors; close-pair excess limits sigma_vtx-vtx to mu >= 100
- [cpu_small_model_2026-11-09](evaluation/cpu_small_model_2026-11-09.md) — smaller PV-Finder for CPU: where CPU time goes, exact packed-track inference, s5/s8 runs and held-out comparison
- [model_freeze_candidates_2026-11-12](evaluation/model_freeze_candidates_2026-11-12.md) — HL-LHC density-model freeze candidates (v6, s5 1+1, s5 2+2, s8) at the final working point: efficiency, fakes, HS, resolution, matched fake rate
- [hllhc_peak_finding_consolidation_2026-11-13](evaluation/hllhc_peak_finding_consolidation_2026-11-13.md) — s8 position estimator and one-cut peak finding at matched fake rate: centroid ±3 kept; integral 0.186 alone (no height cut) loses nothing; proposal for working_points.py
- [gnn_v2_freeze_2026-11-12](evaluation/gnn_v2_freeze_2026-11-12.md) — GNN v2 checkpoint (e527), t scan in mu bins with t options, low-mu diagnosis, v6 vs s8 after the GNN, AMVF on the same events
- [**lowpu_final_numbers_2026-11-12**](evaluation/lowpu_final_numbers_2026-11-12.md) — final low pile-up numbers (Run 2 MC, Run 2 and Run 3 data) at the frozen `lowpu` working point: vertex finding vs AMVF, GNN chain, Run 3 association, Figs. 8-10, gates; vertices need >= 2 tracks after association; low pile-up GNN frozen at mu60 v2 e115, t = 0.97
- [**hllhc_final_numbers_2026-11-12**](evaluation/hllhc_final_numbers_2026-11-12.md) — **final HL-LHC numbers** at the frozen `hllhc` working point (s8, GNN v2 e527, t = 0.97, 0.17 mm; >= 2-track vertices after the GNN): one headline table with sources, every plot (paper main / backup), gates, odd findings
- [hllhc_supplementary_2026-11-12](evaluation/hllhc_supplementary_2026-11-12.md) — Trey's side ntuple: identity check, HS metrics vs ITk local density, vertex classes per event (AMVF-note style) with fit-weight cross-check
- [additional studies summary (PDF)](additional_studies/additional_studies_summary.pdf) — one-page status of the reviewer-requested studies
- [eb_quick_numbers_2026-12](additional_studies/eb_quick_numbers_2026-12.md) — EB quick numbers: full track-count scan (max 1,103 of 1,536), HS 68% residual vs the 0.1 mm window, efficiency vs n_trk and sum pT, fakes/splits vs density, vertices vs mu, all-merged counting of shared peaks, Fig. 2.3 with PV-Finder
- [paper_figures](evaluation/paper_figures.md) — figures and Table 1 for the short ATLAS paper: sources, conventions, open items
- [vertex_association](evaluation/vertex_association.md) — GNN metrics

## Diagnostics

- [vertex_finding](diagnostics/vertex_finding.md) — PVF plots & analysis
- [vertex_association](diagnostics/vertex_association.md) — GNN plots & analysis

## Research

- [pairwise_dz_bump](research/pairwise_dz_bump.md) — **the Δz bump: satellite peaks, model vs data, how to reduce it**
- [peak_classification_study](research/peak_classification_study.md) — post-hoc fake rejection (GBT)
- [resolution_bump_analysis](research/resolution_bump_analysis.md) — *superseded* by pairwise_dz_bump; kept only to record what it got wrong
