# EB questions on the GNN and on sample provenance (2-3 December 2026)

Answers to the EB written comments G8, G9, G12-G19
([eb_cds_comments_2026-12.md](eb_cds_comments_2026-12.md)). Each section gives
numbers, evidence and the open points. The questions for Rocky Garg, who
produced the ntuples, are collected at the end.

Outputs: `outputs/12_02_2026_output/eb_gnn_prov/` (A1, A2, B2, B3).
Scripts: `scripts/eb_studies/eb_gnn_*.py`, `scripts/eb_studies/eb_prov_*.py`.
The r16443 test entries 0-24,999 were read only for descriptive statistics
of the frozen models. Nothing was tuned.

## Setup for A1-A5

- **Sample:** PU200 (mu 185-215.5) in r16443 entries 0-24,999, 1,920 events.
- **Models:** s8 peaks, GNN v2 e527, t = 0.94, vertices with at least 2
  assigned tracks. These are the note's Sec. 7 numbers.
- **Check:** replaying the k = 20 graphs from the stored peaks reproduces the
  note.
  - 2,521,131 tracks, 27,021 unlabelled.
  - Clean/truth 50.57 ± 0.12% at t = 0.94, as in the note.
  - The rebuilt k = 20 top-1 agrees with the stored inference in 99.999% of
    tracks.

## A1. Rank of the correct candidate among the k = 20 (G17)

**Correct candidate.** The peak owned by the track's truth vertex under the
one-to-one `priority_match`. Truth vertices with at least 2 tracks are taken
largest first, and each takes the nearest free peak within 0.17 mm
(`src/gnn/data/chain_training_graphs.py:73-89`,
`src/gnn/evaluation/chain_t_metrics.py:274-275`).

Of 2,494,110 truth-labelled tracks:
- 44,402 belong to truth vertices with fewer than 2 tracks;
- 254,344 belong to truth vertices that own no peak;
- 2,195,364 (88.0%) have a correct candidate. The fractions below use this
  group. Inclusive numbers are in `A1/rank_summary.json`.

There are about 102 peaks per event.

**Cumulative fraction with the correct candidate at |dz| rank ≤ n**

| n | 1 | 2 | 3 | 4 | 5 | 6 | 10 | 20 | not in the 20 |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| fraction | 70.2% | 84.2% | 90.0% | 93.1% | 94.9% | 96.1% | 98.3% | 99.46% | 0.54% |

**Correct candidate lost by each cut, and graph size**

"n on each side" keeps the n nearest candidates below and the n nearest above
the track's z0.

| Cut | Lost (of tracks with a correct candidate) | Lost (of labelled tracks) | Edges kept vs k = 20 |
|---|---:|---:|---:|
| \|dz\| rank ≤ 2 | 15.8% | 13.9% | 10% |
| \|dz\| rank ≤ 3 | 10.0% | 8.8% | 15% |
| \|dz\| rank ≤ 6 | 3.9% | 3.4% | 30% |
| \|dz\| rank ≤ 10 | 1.7% | 1.5% | 50% |
| 1 on each side | 19.6% | 17.2% | 10% |
| 2 on each side | 8.4% | 7.4% | 20% |
| 3 on each side | 4.6% | 4.1% | 30% |
| 5 on each side | 2.0% | 1.8% | 49% |

Inclusive in mu, the losses are smaller: 2.5% for rank ≤ 6, 6.2% for 2 on each
side and 3.2% for 3 on each side.

**Where the GNN assigns at t = 0.94.** 80.2% of tracks have a top-1 score
≥ 0.94. Of these assigned tracks, the chosen candidate lies:

| Beyond | Share of assigned tracks |
|---|---:|
| \|dz\| rank 6 | 0.0023% (46 tracks, 30% of them correct) |
| \|dz\| rank 3 | 0.47% |
| \|dz\| rank 2 | 2.7% |
| 2 on each side | 0.58% |
| 3 on each side | 0.048% |

The GNN already gives almost nothing to the 3.9% of tracks whose correct
candidate is beyond rank 6.

**Frozen model on smaller graphs.** The graphs were rebuilt from the stored
peaks and e527 was rerun on CPU without retraining (`A1/metrics_reduced/compare.md`,
`A1/tscan_reduced/tscan_summary.md`).

Clean/truth against k = 20:

| Graph | At t = 0.94 (k = 20: 50.57%) | At t = 0 (k = 20: 39.41%) | t re-chosen on validation, quoted on test |
|---|---:|---:|---:|
| k = 20 | 50.57 | 39.41 | 54.26 (t = 0.98) |
| k = 10 | +1.68 | -0.25 | 52.53 (t = 0.92) |
| k = 6 | -5.99 | -0.62 | 49.61 (t = 0.90) |
| 3 on each side | -6.32 | -1.01 | 49.37 (t = 0.90) |
| 2 on each side | -12.81 | -2.72 | 46.63 (t = 0.85) |

- At t = 0.94 the track efficiency falls by 13-24 points and the HS selection
  by 6-9 points.
- The reason is that the GAT attention is normalised over a track's
  neighbours. With fewer neighbours the scores shift, so a fixed cut no longer
  means the same thing.
- The validation set is the 568 PU200 events of the GNN validation entries.

**GNN forward time.** CPU, one thread, 30 events, shared machine
(`A1/timing.json`). It is 136 ms per event at k = 20. Relative to that, k = 10
takes 0.46x, k = 6 0.21x, 3 on each side 0.18x and 2 on each side 0.13x.

**Answer to G17.** The graph structure supports the suggestion. Keeping 3
candidates on each side, or k = 6, loses only about 4% of correct candidates
at PU200 (3% inclusive). It cuts the edges, and the GNN time, by a factor of
3-5. The frozen model cannot simply be run on such graphs, though: it costs
5-13 points of Clean/truth at the note's t, and still 1-8 points with t
re-tuned. Two choices follow:
- keep k = 20 for the note;
- retrain at k = 6 (or 3 per side), with a new t scan, as a follow-up. This was
  not run.

## A2. Positive and negative edges (G18)

**Definitions.** In training the candidates are the truth vertices, all of
them including 1-track ones, with k = 20 by |dz|. An edge (track,
candidate) is positive if `TruthVertex_assocTracks` puts the track in that
vertex. It is negative otherwise (`src/gnn/data/graph_construction.py:231-236,
257-265`). So each truth-labelled track has at most one positive edge.

**Counts.** Recounted from ROOT over all 30 training shards (149,820 events)
with `scripts/eb_studies/eb_gnn_edge_balance.py`. One shard was checked
against the saved graphs and matches per event, for both edges and positives
(`A2/check1/`).

| Sample | k | Edges | Positive | Negative | neg/pos | Labelled tracks with no positive edge |
|---|---:|---:|---:|---:|---:|---:|
| all training | 20 | 2.093e9 | 1.041e8 | 1.989e9 | **19.1** | 0.55% |
| all training | 6 | | | | 5.30 | 3.95% |
| all training | 3 | | | | 2.37 | 10.0% |
| PU200 subset (11,536 events) | 20 | | | | 19.4 | 0.96% |
| PU200 subset | 6 | | | | 5.48 | 6.4% |
| mu < 20 | 20 | | | | 8.5 | |
| mu < 20 | 6 | | | | 4.4 | |

The ratio at fixed k is about k - 1 at high pile-up, since nearly every track
has its positive edge among its k. Reducing k improves the balance, as G18
expects. But at k = 6, 4% of tracks (6% at PU200) lose their positive edge.

**Loss.** `BCEWithLogitsLoss` with `pos_weight` = negatives / positives,
recomputed in every batch (`src/gnn/training/training_loop.py:113-122`).
- With 32-event batches it averages 19.09 (5-95%: 18.85-19.28).
- So the two classes carry equal total weight.
- There is no focal loss and no per-track softmax.

**Suggested text.** "An edge is positive if the track is truth-associated with
that candidate vertex and negative otherwise. With k = 20 there are about 19
negative edges per positive one, and the positive class is weighted by this
ratio in each batch."

## A3. Reco-track to truth matching (G19)

**What is in the ntuples.**
- The Run 4 `PVFinderData` tree (49 branches) stores no truth-match
  probability, no track-to-particle link and no `RecoTrack_TruthVtxKey`.
- Truth membership exists only as `TruthVertex_assocTracks`, the list of reco
  track indices per truth vertex. There is also `TruthVertex_cat`, which takes
  the values -1/0/1 and is not documented.
- Every stored truth vertex has at least one reco track, and nTracks equals the
  list length.
- Our code only inverts these lists (`src/gnn/data/root_to_graphs.py:110-151`,
  `src/gnn/evaluation/hs_metrics.py:47`). We do no matching ourselves.

**What Rocky's Run 2 README says.** `/share/lazy/rocky/ATLAS_data/README`
(2023) says the tracks pass "PT > 0.5 GeV and trackTruthMatchProbability > 0.5".
- This fits the Run 2 file: minimum pT 0.500 GeV, 0.16% unlabelled tracks.
- The README's TruthVtxKey branches are not in that file either.
- For Run 4 the README does not apply: the minimum pT is 0.900 GeV and 1.05% of
  tracks are unlabelled (r16443, 300 events).
- The Run 4 unlabelled fraction rises with |d0|, from 0.26% below 0.1 mm to
  7.6% at 0.5-1 mm, and with |eta|, from 0.46% to 2.1%. That fits secondaries
  or kept fakes, but cannot separate them.

**ATLAS definition to cite** (standard; to confirm with Rocky that it is the
one used):
- ITk: R_match = (2 N_common^pix + N_common^strip) / (2 N_reco^pix +
  N_reco^strip) > 0.5. ATLAS, "Expected tracking performance of the ATLAS
  Inner Tracker at the HL-LHC", JINST 20 (2025) P02018, arXiv:2412.15090,
  Sec. 5.2, Eq. (1).
- Run 2: the same form with pixel/SCT/TRT weights 10/5/1 and P > 0.5. ATLAS,
  EPJC 77 (2017) 673, arXiv:1704.07983.

**Open for Rocky:**
- whether the Run 4 dumper cuts on this probability, at 0.5, as a track
  selection or only when filling `TruthVertex_assocTracks`;
- how a truth particle is linked to its truth vertex (production vertex,
  or the ancestor pp interaction).

## A4. Input normalisation now (G16)

**Only pT is scaled:** pT / 50 GeV (`PT_SCALE` = 50,000 MeV,
`src/pv_finder/utils/constants.py:10`; `src/gnn/data/root_to_graphs.py:103`;
`src/gnn/evaluation/chain_inference.py:164`). Every other input enters raw.
There is no standardisation and no normalisation layer; the encoders are
plain `Linear` layers (`src/gnn/models/ttva_gat.py:56-57`).

Spread on 300 training graphs (`A45/feature_scores.json`):

| Node / edge | Feature | Normalisation | Spread |
|---|---|---|---|
| track | d0 | none | std 0.18 mm |
| track | z0 | none | std 50.6 mm, range ±199 mm |
| track | sigma(d0) | none | mean 0.094 mm |
| track | sigma(z0) | none | mean 0.70 mm, std 0.94 |
| track | cov(d0, z0) | none | std 0.0047 mm² |
| track | theta | none | std 1.18 rad |
| track | phi | none | std 1.81 rad |
| track | pT | / 50 GeV | mean 0.036, std 0.137, max 54 |
| vertex | z | none | std about 50 mm |
| vertex | height | none | training: Gaussian-CDF recipe, mean 1.39, std 1.33; inference: PV-Finder peak height, mean 0.95, std 1.03 |
| edge | (z0 - z_PV) / sqrt(sigma_z0² + sigma_PV²) | none | std 199, up to about ±6,700 |
| edge | \|d0\| / sigma(d0) | none | std 3.0 |
| edge | \|z0 - z_PV\| | none | mean 14.9 mm, std 19.3 mm |

sigma_PV comes from the `hllhc_alleta` resolution preset in training and from
the peak width at inference (`src/gnn/data/graph_construction.py:105-143, 219,
330`).

G16's point applies more to z0, vertex z and the longitudinal significance
than to pT: these are far from unit scale. Standardising with (x - mu) / sigma
from the training set is a cheap change, but it needs a retrain. There is
also a training/inference mismatch in the vertex height to keep in mind.

## A5. Soft (weighted) assignment from the GNN scores (G15)

The scores are not a normalised distribution over a track's candidates. Each
edge gets an independent sigmoid (`src/gnn/evaluation/chain_inference.py:170`),
trained with per-edge BCE, and there is no softmax over a track's 20 edges.

On 100 PU200 events (137,908 tracks):
- the per-track sum of scores has median 1.88 (5-95%: 1.00-6.30), and 77% of
  tracks sum to more than 1.05;
- 52% of tracks have at least two edges above 0.5, and 2.7% have at least two
  above 0.94;
- the median second-best score is 0.55.

The `pos_weight` of about 19 inflates the odds by about 19x. An approximately
calibrated probability is p = s / (s + 19 (1 - s)), so the cut t = 0.94
corresponds to p of about 0.45.

A soft assignment is still possible without retraining:
1. calibrate the scores as above, or with a fitted isotonic map;
2. normalise per track, w = p / sum(p) over the track's edges;
3. use w as the track weight in an AMVF-like weighted vertex fit and in the
   weighted classification.

So far only the score-weighted classification exists (the note's 50.7%). A
weighted vertex fit, and its effect on resolution and HS selection, has not
been tested. A per-track softmax output would give normalised weights
directly, but it needs a retrain.

## B1. Sample provenance (G8, G9)

No ntuple carries metadata. Every `PVFinderData` tree has the title
"PVFinderData" and no UserInfo. There is no run number, event number, lumi
block, MC channel number or campaign branch. What is known comes from file
and grid-dataset names, Rocky's READMEs, and the content of the files.

| Sample (use in note) | Dataset | DSID | e / s / r tags | Pile-up | Known | Missing |
|---|---|---|---|---|---|---|
| HL-LHC PU200, \|eta\| < 2.5 (original 99,800 events, Sec. 3.1) | `user.rgarg.48173114` from `mc21_14TeV.601229.PhPy8EG_A14_ttbar_hdamp258p75_SingleLep.recon.AOD.e8481_s4494_r16438` | 601229 | e8481 / s4494 / r16438 | mu 190-210 | Same events, truth and AMVF vertices as the r16438 file below (checked on the first entries) | release, geometry |
| HL-LHC PU200 training (all-eta, 5.17M events) | 601229 r16438, 601229 r16633, 601237 r16633 (4 parts) | 601229, 601237 (`ttbar_hdamp258p75_allhad`) | e8481 / s4494 / r16438, r16633 | mu 190-210 | README: "PU=200 FPT, onlyInTimePileup" | release, geometry, meaning of the r16438/r16633 pair |
| HL-LHC flat-mu evaluation (r16443 test, r16638) | 601229 r16443, r16638 | 601229 | e8481 / s4494 / r16443, r16638 | flat mu 0-210 | Same README. Different hard-scatter events in each r-tag file: 4-5 coincident HS (x, z) values at 0.1 um / 1 um rounding in 20,000 entries for any pair, about what chance gives, and no exact (x, y, z) match between the r16443 test set and the training files (GNN v2 freeze hygiene) | release, geometry |
| \|eta\| < 2.5 timing production (earlier studies) | same five datasets, `data/run4/PU200_withTiming/` | as above | as above | as above | Track content differs only by the \|eta\| cut and selection | as above |
| Run 2 simulation (Sec. 6) | `/share/lazy/rocky/ATLAS_data/Latest_Sept2023/ATLAS_PVFinderData_TruthMatched.root` (51,000 events), converted by Qibin Lei to `recoTrackNPV_jets_pubindices_1000bins_incbounds_Target_Y_split.h5` | unknown (ttbar, "semi-leptonic" in arXiv:2309.12417, which used an older mu = 60 file) | unknown | integer mu, flat 0-80 (mean 39.9) | README: tracks pT > 0.5 GeV and truth-match probability > 0.5. One simulated beam spot: x = y = -0.5 mm, z = 0, sigma_z = 35 mm, sigma_xy = 10 um. Reference vertexer AMVF (B2). | DSID, campaign, all tags, release, sqrt(s) not written anywhere in the files |
| Run 2 data (Sec. 6) | `user.rgarg.49035490` = `user.rgarg.data18_13TeV.00364076.physics_ZeroBias.AOD1_EXT0` | - | reco tag unknown | mu 3-67, mean 32.5 | data18, run 364076, physics_ZeroBias stream. 101 beam-spot blocks in file 2 alone | AOD reco tag and release, GRL or event cleaning in the dumper (we apply none) |
| Run 3 data (Sec. 6) | `data/run3/file_3.root` (937,138 events); grid name not kept | - | unknown | mu 0-79, bimodal | AMVF reference (release 22 or later by construction). Beam spot updated per lumi-block range (235 blocks in the first 200k entries). 18% of events have no stored primary vertex, consistent with a zero-bias-like stream | year, run numbers, stream, tags, GRL |

### Geometry and release for the HL-LHC samples

- All HL-LHC files share `e8481_s4494`, so generation and simulation are
  common to training and evaluation. They differ only in the reco tag:
  r16438 and r16633 for mu = 200, r16443 and r16638 for flat mu.
- The geometry tag is set by s4494. Rocky's note
  (`data/run4/Run4_MC21_ITk/MC21_14TeV.txt`, March 2026) says: "For latest
  geometry: ATLAS-P2-RUN4-04-00-00 and conditions tag:
  OFLCOND-MC21-SDR-RUN4-03". It does not say that s4494 uses it. AMI is not
  reachable from sneezy (no grid certificate), and AMI is the only source of the
  geometry tag, since the ntuples carry no metadata.
- The ITk performance paper (arXiv:2412.15090) uses layout 03-00-00 and
  names no geometry tag. The README of the all-eta production says its track
  cuts follow that paper's Table 5 at CKF level, with the Table 6 (AMVF
  vertexing) cuts on the stored tracks.
- So training and evaluation use one geometry (common s-tag). Two reco tag
  pairs are in use, and we do not know the release behind each r-tag.

### What the note can say now

- HL-LHC: DSIDs 601229 and 601237, tags e8481_s4494 with r16438/r16633
  (training) and r16443 (test). Common simulation, hence one ITk geometry.
  Only in-time pile-up.
- Run 2 data: data18, run 364076, physics_ZeroBias stream.
- The rest is pending from Rocky (list at the end).

## B2. Run 2 simulation: IVF (release 21) or AMVF? (G12, G13)

**Verdict: AMVF.** The reference vertices of the Run 2 simulation in Sec. 6
(Fig. 6.1, Table 6.1) are AMVF vertices, not IVF. Confidence is high, about
90%. No figure or table needs to change. The residual doubt is only that no
file states the release.

Script: `scripts/eb_studies/eb_prov_vertexer_check.py`. Output:
`B2/reco_vertex_pair_dz.png`, `B2/vertexer_check_summary.json`.

**Method.** The signed separation dz between all pairs of stored reco
vertices in the same event, with nTracks >= 2. Bins are 0.02 mm, and each
histogram is normalised to its mean over 3 < |dz| < 5 mm. ATL-PHYS-PUB-2019-015
(Fig. 6, Sec. 7.1) gives the signatures: IVF has a wide depletion with "a
small excess at dz = 0 due to split vertices, which are absent with the AMVF".
That is the "double well" of G12.

| Sample | Events | mean mu | Reco vtx (nTrk >= 2) / evt | Half-height of dip [mm] | Pairs at \|dz\| < 0.04 mm / plateau | Centre / ring (0.1-0.3 mm) |
|---|---:|---:|---:|---:|---:|---:|
| Run 2 MC used in the note (Sept 2023) | 20,000 | 39.9 | 23.0 | 0.77 | 0.0005 | 0.36 |
| Run 2 data18, run 364076 | 20,000 | 41.0 | 21.8 | 0.79 | 0 | 0 |
| Run 3 data | 20,000 | 50.3 | 25.3 | 0.75 | 0 | 0 |
| HL-LHC r16443 (AMVF, ITk) | 1,000 | 99.8 | 52.1 | 0.29 | 0.001 | 0.004 |
| Older Run 2 MC, 2021 (not used in the note) | 3,000 | 60.0 | 30.3 | **1.25** | **0.094** | **2.1** |

- The note's Run 2 MC has one narrow dip and no central excess. Its shape
  lies on top of Run 2 data18 and Run 3 data bin by bin (zoom panel). Run 3
  data can only be release 22 or later, where AMVF is the default.
- Rocky's older 2021 ntuple (`/share/lazy/rocky/ATLAS_data/ATLAS_PVFinderData.root`,
  mu = 60) shows exactly the IVF pattern: a depletion out to about 2 mm and a
  central split-vertex excess twice as high as the surrounding ring. So the test
  separates the two vertexers on our own ntuple format, and the note's sample is
  on the AMVF side.
- The July and September 2023 versions of the note's file have identical
  tracks and reco vertices. They differ only in the truth vertex lists.
- **Track sharing does not discriminate.** AMVF shares tracks between vertices
  and IVF does not. In every file with `RecoVertex_assocTracks` (data18, Run 3,
  HL-LHC), each track is listed in at most one vertex, and nTracks equals
  the list length. The dumper therefore writes a unique assignment even for AMVF.
- AMVF's sigma_vtx-vtx agrees across the three Run 2/3 samples on the same
  code: 0.789 mm on MC, 0.808 on data18 and 0.813 on Run 3 (lowpu_final).

**G13 answer.** The last row of Table 6.1 is AMVF. "Reference recovery" is the
fraction of reference vertices (MC truth or AMVF) found within the 0.17 mm
window, merged ones included. It is the efficiency when truth is the
reference.

**Release.** AMVF became the default in release 22, so the sample is
release 22 or later (mc20 or mc21 era) unless AMVF was run by hand in
release 21. Rocky should confirm the release and campaign.

## B3. Campaign and period dependence (G14)

**No campaign or period labels exist** in the low pile-up samples. There is
no RunNumber, mcChannelNumber, lumi block or campaign branch. So mc20a/e or
mc23a/e cannot be compared, and Run 3 data cannot be split by year.

- **Run 2 MC:** one simulated beam spot over all 51,000 events, with integer
  flat mu 0-80. So it is one production configuration. It is probably one
  campaign, but that is not proven.
- **Run 2 data:** a single run (364076).
- **Run 3 data:** run numbers are not stored.

**Cheap proxy.** The only conditions label stored on data is the beam spot,
which changes per lumi-block range. The saved November evaluations
(`outputs/11_12_2026_output/lowpu_final/vf_run2`, `vf_run3`, the note's
events) were grouped by beam-spot block. Script:
`scripts/eb_studies/eb_prov_lowpu_blocks.py`. Output:
`B3/lowpu_beamspot_blocks.json`. The ROOT mu and BeamPosZ match the saved
per-event records in every event.

| Sample | Blocks (events) | PVF vtx / evt | AMVF vtx / evt | PVF / AMVF | AMVF-vertex recovery | Inclusive (note) |
|---|---|---|---|---|---|---|
| Run 2 data | 4 (351-1,112) | 24.18-24.40 | 22.36-22.60 | 1.076-1.082 | 94.24-94.49% | 94.39%, 3.006 no-ref/evt |
| Run 3 data | 7 (119-718) | 28.17-28.88 | 26.47-27.29 | 1.055-1.065 | 93.74-94.28% | 94.03%, 3.192 no-ref/evt |

- The spread between blocks is within the statistical error of a block. That
  error is about 0.2-0.5 points on the recovery and about 0.3 vertices per
  event.
- PV-Finder's vertex count follows AMVF's from block to block. The PVF/AMVF
  ratio is flat to 0.5%, while the beam spot z moves by up to 2.5 mm between
  blocks.
- This shows stability within a run, not across campaigns. A real
  campaign test needs Rocky to add RunNumber and mcChannelNumber (or the
  dataset name) to the dumper, or to produce mc20a/mc20e (or mc23a/mc23e)
  ntuples of the same process.

## Questions for Rocky Garg

1. **Run 2 simulation** (`Latest_Sept2023/ATLAS_PVFinderData_TruthMatched.root`):
   - the full AOD dataset name: DSID, e/s/r tags, campaign (mc16/mc20/mc21?);
   - the release used for reconstruction;
   - whether the reference vertices are the default `PrimaryVertices` (AMVF);
   - whether sqrt(s) = 13 TeV;
   - whether the July and September 2023 versions differ only in the truth
     vertex definition.
2. **HL-LHC tags:**
   - the geometry tag of s4494 (is it ATLAS-P2-RUN4-04-00-00?) and its
     conditions tag;
   - the Athena release of r16438, r16443, r16633 and r16638;
   - what distinguishes the r16438/r16443 pair from r16633/r16638 ("FPT"?).
3. **Data:**
   - Run 2: the AOD reco tag;
   - Run 3: the dataset names (year, runs, stream, tags);
   - whether the dumper applies a GRL or event cleaning (LAr/Tile/core
     flags).
4. **Truth matching in the Run 4 ntuples** (A3):
   - whether a truth-match-probability cut is applied, at which value and
     where (as a track selection, or only when filling
     `TruthVertex_assocTracks`);
   - which truth-particle-to-vertex link is used;
   - the meaning of `TruthVertex_cat`.
5. **Dumper:** can it add `RunNumber`, `EventNumber`, `lumiBlock` and
   `mcChannelNumber`, plus the AMVF track weights instead of a unique
   assignment?
