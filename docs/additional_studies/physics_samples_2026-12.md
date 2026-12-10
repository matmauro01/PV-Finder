# New ITk physics samples: VBF H->invisible and Z->mumu (December 2026)

Rocky submitted ntuple jobs for two ITk samples with the training geometry:
VBFH125_ZZ4nu (Higgs to invisible) and Zmumu. They run through the frozen
note chain (Ch. 4 and 7), PV-Finder against AMVF on the same events.

**Status (8 Dec):** both samples evaluated with the frozen chain; results
below and in note Appendix E (`sections/G_physics_processes.tex`). The 3 Dec
deadline was missed because the files only reached EOS on 8 Dec.

## Driver

`scripts/physics_sample_eval.sh` (inside tmux, repo root):

```bash
SAMPLE=zmumu LABEL='$Z\to\mu\mu$' OUT=outputs/12_03_2026_output/physics_samples/zmumu \
DEVICE=1 SHARDS=3 WITH_H5=1 bash scripts/physics_sample_eval.sh file1.root [file2.root ...]
```

| Step | Code | What it does |
|---|---|---|
| inspect | `scripts/physics_sample_inspect.py` | branch layout, DSID and tags from the path, mu spectrum, beam spot, track selection, HS multiplicity, entries the chain cannot process |
| h5 (optional) | `src/pv_finder/data/root_to_h5.py` | production all-eta conversion (`hllhc_alleta`, 1536 tracks per sub-event, 300 PVs), in the background |
| infer | `gnn.evaluation.chain_inference` | s8 density, frozen peaks, GNN v2 e527 top-1 edges; `SHARDS` processes per file |
| metrics | `gnn.evaluation.chain_t_metrics` | t = 0 and t = 0.94, >= 2-track rule, AMVF on the same events |
| Table 4.1 | `scripts/physics_sample_pregnn.py` | efficiency (0.17 mm), categories, fake + split per event, sigma_vtx-vtx, p68, HS reconstruction |
| Ch. 7 | `scripts/physics_sample_chain.py` | track efficiency / purity / F1, Clean / Merged / Split / Fake, Clean/truth, Clean HS, HS purity, HS tracks on the HS vertex, HS selection, HS resolution |
| plots, report | `scripts/physics_sample_plots.py`, `scripts/physics_sample_report.py` | ATLAS-style PNG + PDF, `summary.md`, `summary.json` |

- Every working-point value comes from `get_regime("hllhc")`: s8, amplitude
  0.01, width 3, integral 0.186, no height cut, centroid ±3, window 0.17 mm
  (HS 0.1 mm), GNN v2 e527, t = 0.94. The chain summary re-checks the
  checkpoint sha256s and cuts in every part.
- Metrics are computed by the note's code. Only the event selection and the
  output tables are new.
- **ROOT, not HDF5, feeds the evaluation.** The note's numbers come from
  ROOT-direct inference (`chain_inference`, `run_eval_pvf_run3 --root`). The
  HDF5 conversion is kept as an optional side product (and as a check that
  the converter reads the new files). It is not an input to any number.
- Results are given for PU200 (185 <= mu <= 215) and inclusive.
- HS metrics are also given per HS track multiplicity (selected
  reconstructed tracks truth-matched to `TruthVertex_type == 1`). This
  matters for VBF H->inv and Z->mumu, where the HS can have few charged
  tracks.
- Events with no stored HS vertex (no selected HS track) are counted and
  left out of every HS denominator.
- Entries the chain code cannot process are dropped and counted: no tracks,
  not exactly one AMVF primary, more than one HS, or a track on two truth
  vertices. r16443 has one such entry (57,641: mu = 0, no tracks).

## Validation on ttbar (2 Dec)

Run on the note's own 1,920 PU200 events (r16443 entries 0-24,999 with
185 <= mu <= 215; same event-index sha1 as the note). This set is used only
here, to check the pipeline. Output:
`outputs/12_02_2026_output/physics_samples/validation_ttbar/`.

The only expected difference is the 13 Nov peak consolidation: the note's
s8 numbers used integral 0.184 and height 0.0184; the frozen point is now
0.186 and no height cut. On these events the peak lists are identical in
1,640 of 1,920 events, with 184 peaks gained and 117 lost out of 193,731.

| Quantity | This run | Note | Diff / note stat. error |
|---|---:|---:|---:|
| Efficiency PV-Finder / AMVF [%] | 83.06 / 79.85 | 83.06 / 79.85 | +0.01 / 0 |
| Fake + split per event PV-Finder / AMVF | 19.24 / 19.84 | 19.20 / 19.84 | +0.3 / 0 |
| Fakes per event PV-Finder | 18.68 | 18.64 | +0.35 |
| sigma_vtx-vtx PV-Finder / AMVF [mm] | 0.2177 / 0.3047 | 0.2174 / 0.3047 | +0.10 / 0 |
| p68 PV-Finder [um] | 55.60 | 55.58 | +0.10 |
| HS reconstruction PV-Finder / AMVF [%] | 99.90 / 99.79 | 99.90 / 99.79 | 0 |
| Clean/truth GNN / AMVF [%] | 50.58 / 30.92 | 50.57 / 30.92 | +0.08 / 0 |
| Split / reco GNN [%] | 4.59 | 4.58 | +0.10 |
| Track efficiency / purity GNN [%] | 62.91 / 79.46 | 62.91 / 79.46 | -0.04 / +0.09 |
| Clean HS GNN / AMVF [%] | 88.28 / 92.50 | 88.33 / 92.50 | -0.07 / 0 |
| HS tracks on HS vertex GNN / AMVF [%] | 87.90 / 74.11 | 87.90 / 74.11 | -0.02 / 0 |
| HS purity GNN / AMVF [%] | 82.30 / 88.37 | 82.31 / 88.37 | |
| HS selection GNN / AMVF stored [%] | 95.05 / 92.92 | 95.05 / 92.92 | 0 / 0 |
| HS resolution GNN / AMVF [um] | 9.52 / 10.24 | 9.52 / 10.24 | +0.01 / 0 |

AMVF is bit-identical in every quantity. PV-Finder moves by at most 0.35
statistical errors, all from the cut consolidation. The full 30-row table is
in `validation_ttbar/summary.md`.

Converter check: `root_to_h5.py` reads all branches it needs and converts
200 r16443 events cleanly (max 694 tracks per 40 mm sub-event, below the
1536 slots).

## Things that may be sample dependent (checked by the inspect step)

- **Pile-up:** the r16443 / r16638 ttbar files are flat in mu; the training
  files are nominal mu = 200. The new samples are reported in both the
  PU200 window and inclusive, whatever their spectrum.
- **HS multiplicity:** ttbar has a median of 53 selected HS tracks (no
  event below 10 except 2). A VBF H->inv HS has only VBF-jet and
  underlying-event tracks, often forward. The low-multiplicity bins are new
  territory for the HS rule and for the GNN.
- **Events without a stored HS:** 2 in 100,000 for ttbar. Expected to be
  more for VBF H->inv.
- **Beam spot:** the chain assumes `BeamPosZ = 0` (true for all training
  files). It is checked per file.
- **Tags:** the s-tag must be s4494 and the r-tag must be in the training
  family (r16438 / r16633, or the flat-mu r16443 / r16638). Both are
  flagged if not.

## Results

Pending: the files had not appeared by the EB deadline (3 Dec 15:00 ET).

## Results (8 Dec 2026)

Files (Rocky, EOS `.../Run4_MC21_ITk_LatestJuly2026/PhysicsPerf/`, copied to
`data/run4_all_etas/PhysicsPerf/`):

| Sample | File | Events | Used |
|---|---|---:|---|
| VBF H->ZZ->4nu | `ATLAS_PVFinderData_600026_VBFH125_ZZ4nu_e8481_s4494_r16633_PU200.root` (326 GB) | 4,956,000 | first 100,001 (skim made on lxplus with `rooteventselector -l 100000`, inclusive) |
| Z->mumu | `ATLAS_PVFinderData_601190_Zmumu_e8481_s4494_r16637_PU200.root` (6 GB) | 99,800 | 99,774 (26 without any truth vertex dropped) |

### Tags (AMI, `outputs/12_08_2026_output/physics_samples/ami/`)

- All of them use geometry ATLAS-P2-RUN4-04-00-00 and conditions OFLCOND-MC21-SDR-RUN4-03. s4494 is Athena 25.0.25.
- The ttbar tags differ only in the release:
  - r16438 / r16443 use Athena 25.0.28;
  - r16633 / r16638 use 25.0.34.
- The mu = 200 and flat-mu tags differ only in the pile-up profile (preExec `CustomProfile`).
- **r16637 (Zmumu)** is the same as r16633, except that it keeps the hard-scatter truth only:
  - `digiSteeringConf` is StandardSignalOnlyTruth, where r16633 has StandardInTimeOnlyTruth;
  - the pile-up HITS are s4492 (`TruthReductionScheme: SingleGenParticle`) instead of s4493.
  - The file confirms it: one truth vertex per event.
  - So efficiency, fakes, splits, categories, Clean/truth and Clean HS are **not measurable** on Zmumu.
  - Valid on Zmumu: sigma_vtx-vtx (reco pairs only), HS reconstruction, HS selection, HS tracks on the HS vertex, HS purity and HS resolution.
  - Unlabelled pile-up tracks count as "not HS", as the ~1% unlabelled tracks already do in ttbar.

### VBF ordering check

`scripts/eb_studies/physics_block_scan.py` ran on lxplus over all 4.96M entries, in blocks of 100k. Output: the JSON (deleted from lxplus /tmp after copying) is in `outputs/12_08_2026_output/physics_samples/vbf_block_scan.json`.
- Every block has mu 190-210 (mean 200.00), BeamPosZ 0, sigma_z 50 mm, 1,335 tracks/event, 115.6 truth vertices (>= 2 tracks)/event, 99.98% one HS and a median HS multiplicity of 27.
- Ranges over the 50 blocks: tracks/event 1,333.2-1,336.5, truth vertices (>= 2 tracks) 115.50-115.68, mean HS multiplicity 28.65-28.80, HS z mean -0.31 to +0.42 mm and spread 49.8-50.2 mm. All within statistical scatter.
- No duplicate events: 0 repeated fingerprints (mu, NumRecoTrks, NumTruthVtx, HS z, first-track z0 and pT) in 4,956,000 entries.
- So the first 100k are representative of the whole file.
- Against all-eta ttbar at PU200: r16638 / r16443 give 1,307 tracks and 111 truth vertices per event at mean mu 192, which is consistent once scaled to mu 200.

### PU200 results (PV-Finder (+GNN) / AMVF)

| | ttbar (note, 1,920 ev) | VBF (100,001) | Zmumu (99,774) |
|---|---|---|---|
| Median HS tracks | 53 | 27 | 22 |
| Efficiency [%] | 83.06 / 79.85 | 83.00 / 79.88 | n/a |
| Fakes / event | 18.68 / 19.65 | 18.70 / 19.90 | n/a |
| sigma_vtx-vtx [mm] | 0.218 / 0.305 | 0.221 / 0.305 | 0.221 / 0.305 |
| HS within 0.1 mm [%] | 99.90 / 99.79 | 95.51 / 94.45 | 97.52 / 95.58 |
| Clean/truth [%] | 50.58 / 30.92 | 49.70 / 30.07 | n/a |
| HS selection, t = 0.94 [%] | 95.05 / 92.92 | 72.40 / 73.49 | 74.42 / 82.17 |
| HS selection, t = 0 [%] | 92.66 / 92.92 | 72.84 / 73.49 | 83.92 / 82.17 |
| HS tracks on HS vertex [%] | 87.90 / 74.11 | 79.73 / 71.32 | 78.75 / 71.87 |
| HS resolution [um] | 9.52 / 10.24 | 21.46 / 22.25 | 17.59 / 18.67 |

AMVF HS selection is the stored primary. The rule applied to the AMVF TTVA lists gives 89.11 / 70.25 / 80.04; the note does not use it.

**Reading.**
- Vertex finding does not depend on the process: on VBF every pile-up-driven number matches ttbar.
- HS quantities follow the HS multiplicity. PV-Finder finds the HS more often than AMVF in both samples.
- **Negative result: Zmumu HS selection is -7.8 points against AMVF.** The cause is the GNN cut t = 0.94.
  - `scripts/eb_studies/physics_hs_track_diag.py`, first 2,000 events: of the HS tracks above 10 GeV that the GNN sends to the HS peak, 18.1% score below 0.94 in Zmumu, against 3.9% in ttbar (960 events). Only 75.6% of them stay on the HS vertex, against 86.6% on AMVF's primary.
  - Losing a muon removes most of the Sum pT^2.
  - Without the cut, Zmumu selection is 83.9%, above AMVF. On ttbar the cut instead helps (92.7 -> 95.1).
  - So the score cut should be revisited for low-multiplicity / leptonic hard scatters. Not tested: whether p2c (per-track softmax, t = 0.40/0.50) fixes this.

Outputs: `outputs/12_08_2026_output/physics_samples/{vbf,zmumu_v2}/` (`summary.md`, `summary.json`, plots). The first Zmumu run (`zmumu_failed_zero_truth/`) crashed in `chain_t_metrics.owned_fraction_counts` on events with no truth vertex at all, which never occur in ttbar. The rerun passes `ENTRIES` with those 26 events removed.

### Checks added 10 Dec 2026

- **Table fix.** VBF HS selection at t = 0 is 72,830 / 99,979 = 72.845%, which is 72.8 in the note, not 72.9 (it had been rounded twice). Fixed in Appendix E.
- **Saved track diagnostic.** `physics_hs_track_diag.py` re-run and saved: `outputs/12_08_2026_output/physics_samples/hs_track_diag_zmumu_first2000.txt` (18.1% of 3,867 tracks) and `hs_track_diag_ttbar_test960.txt` (3.9% of 5,030). The 960 ttbar events are test-set events (r16443 entries 0-24,999). They are used only to explain the result, not to tune or select anything.
- **Which tracks the cut removes.** `scripts/eb_studies/physics_flip_diag.py` on the first 10,000 Zmumu events, output `flip_diag_zmumu_first10000.txt`:
  - 1,182 events are selected at t = 0 but lost at t = 0.94. In 91.2% of them the cut removes one of the two leading HS tracks above 20 GeV (the muons; the ntuple has no PDG id). The HS peak loses a median 98.9% of its sum pT^2.
  - In the 7,159 events selected at both cuts, the figures are 11.0% and 0.5%.
  - This is in Appendix E and the EB-meeting reply.
