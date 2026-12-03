# New ITk physics samples: VBF H->invisible and Z->mumu (December 2026)

Rocky submitted ntuple jobs for two ITk samples with the training geometry:
VBFH125_ZZ4nu (Higgs to invisible) and Zmumu. They run through the frozen
note chain (Ch. 4 and 7), PV-Finder against AMVF on the same events.

**Status (3 Dec, 15:15 ET):** driver built and validated on ttbar. The files
never appeared on sneezy before the EB deadline (15:00 ET): polled every
30 min from 2 Dec 19:09 to 3 Dec 15:12 (`scripts/physics_samples_poll.sh`,
log in `outputs/12_02_2026_output/physics_samples/poll/`), and lxplus/EOS
is not reachable from sneezy. Run the driver as soon as the path is known.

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
