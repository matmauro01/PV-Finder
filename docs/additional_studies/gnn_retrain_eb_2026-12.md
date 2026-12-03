# EB GNN retrains: input standardisation and k = 6 candidates (December 2026)

Answers to the EB comments G16 (inputs not standardised) and G17/G18 (k = 20
candidates may be more than needed), see
[eb_gnn_provenance_2026-12.md](eb_gnn_provenance_2026-12.md) sections A1, A2
and A4. Two retrainings of the note candidate p2c
([gnn_freeze_p2c_vs_v2_2026-11-29.md](../evaluation/gnn_freeze_p2c_vs_v2_2026-11-29.md)),
each changing only what is named:

| run | change against p2c |
|---|---|
| p2c_std | per-feature standardisation (x - mean) / std of every track, vertex and edge input |
| p2c_std_k6 | p2c_std plus k = 6 candidates per track (training and inference) |

Data, schedule (1260 shard epochs, cosine to 1e-5, 5 warm-up epochs), batch
32, seed 20261113, network (interaction network, hidden 32, 3 layers,
softmax + no-vertex, 66,880 parameters) are those of p2c. The parameter
initialisation and the data order are identical too: the standardisation
adds buffers only, and the shuffle is seeded per epoch. Configs:
`configs/gnn/config_gnn_ttva_eb_p2c_std.yml`, `..._p2c_std_k6.yml`.
Outputs: `outputs/12_02_2026_output/gnn_retrain_eb/`. Weights:
`model_weights/ttva_gnn_eb_20261202/`.

## Setup

**Evaluation.** As for the p2c freeze: the 7,500 r16443 GNN validation
entries (568 at PU200), s8 peaks with the 13 Nov cuts, vertices with at least
2 tracks, `chain_t_metrics` on the v3 t grid, paired event bootstrap (200
replicas). The test set (r16443 entries 0-24,999) is not used. Each retrain
is taken at its lowest validation-loss epoch, as p2c was (epoch 1246). The
references are the frozen records of p2c and v2 e527
(`outputs/11_13_2026_output/gnn_v3_campaign/eval/phase2_p2c/metrics`).
Every inference pass also re-runs p2c; its record reproduces the frozen one
(paired differences 0 at t = 0.4, below 1e-5 at t = 0.5), so the peaks and
events are the same.

**Standardisation (G16).** p2c already compresses its inputs with
asinh(x / s) and fixed physical scales (`gnn.models.ttva_v3`), so the
encoders never saw z0 in mm or the raw significance. On top of that, every
encoder input is now standardised, (x - mean) / std, with x the asinh-scaled
feature:
- 8 track features (d0, z0, sigma(d0), sigma(z0), cov(d0, z0), theta, phi,
  pT / 50 GeV);
- 5 vertex features (z, height, log(1 + n) of edges with |significance| < 1
  and < 3, peak width);
- 3 edge features (longitudinal significance, d0 significance, |dz|).

Mean and std are computed once from training graphs only: every 5th of the
70 training shards (69,960 graphs: 4 r16638, 2 r16443, 4 PU200 thinned,
4 PU200), the same mix as the full set
(`gnn.training.input_stats`, `input_stats_<run>.json`). They are fixed model
buffers, saved in every checkpoint and applied the same way at inference.
The option is off by default (`TTVAv3(standardize=False)`): older configs and
checkpoints load and run exactly as before (unit test
`tests/test_gnn_standardize_prune.py`, which also checks the standardised
inputs against a manual computation). After the asinh, the inputs are
already of order one. The largest corrections are the means of sigma(z0)
(1.93), of the vertex count features (2.6-3.4) and of |dz| (5.0), and the
spread of the longitudinal significance (std 4.1 at k = 20, 2.9 at k = 6).

**k = 6 (G17/G18).** The k = 20 training shards were pruned to each track's 6
nearest candidates in |z0 - z_PV| (`gnn.data.knn_prune`, shards in
`data/run4_all_etas/ttva_graphs/chain_s8_v3_20261113_k6/`). The graph builder
picks the k nearest by |dz| and orders a track's edges by candidate index;
the pruning keeps the same edges in the same order. Labels are pruned with
the edges, so a track whose positive edge is beyond rank 6 has no positive
edge and is trained to "no vertex", as in a real k = 6 build. The validation
and monitor graphs are pruned in the same way, and at inference each k = 20
graph is pruned to k = 6 before the network runs. Checks:
- a real k = 6 rebuild from ROOT (`chain_training_graphs.build_event` with
  k = 6) of 30 r16443 and 20 PU200 training events is identical to the
  pruned graphs: peaks, edge index, edge attributes and labels
  (`scripts/gnn_retrain_eb_prune_check.py`, `prune_check/`);
- over the 349,420 training graphs, 30.2% of the edges are kept and 2.7% of
  the positive edges are lost (A1 found 2.5% inclusive, 3.9% at PU200).

The vertex count features of p2c are counted on the graph's edges, so at
k = 6 they count only the tracks that keep that vertex among their 6
nearest, which is what a real k = 6 build gives too.

**Running.** GPUs 2 and 3, shared with the EB PV-Finder trainings. With both
GNN runs going, those trainings' step rates moved by -7% to +18% (sum
+4.8%) compared with the 20 minutes before, within their own swings.
Each GNN process is capped at 40% of the GPU memory (its real peak is 4.2 GB
at k = 20 and 1.5 GB at k = 6), with 4 CPU threads and 1 loader worker. None
of these changes the results: the validation losses of the first epochs
match an uncapped first attempt exactly.

## Result 1: k = 6 keeps the physics at 3.4-3.6x lower GNN cost (G17/G18)

p2c_std_k6 at its lowest validation-loss epoch (1246, the same as p2c),
against p2c at the same t (PU200, validation events, %; diff = k6 - p2c with
its paired error):

| | p2c, t = 0.40 | k6, t = 0.40 | diff | p2c, t = 0.50 | k6, t = 0.50 | diff |
|---|---:|---:|---:|---:|---:|---:|
| Clean/truth | 51.85 | 51.74 | -0.12 ± 0.06 | 54.38 | 54.28 | -0.10 ± 0.05 |
| Merged per event | 17.02 | 17.18 | +0.16 ± 0.06 | 12.47 | 12.67 | +0.20 ± 0.05 |
| Split per event | 1.76 | 1.75 | -0.01 ± 0.02 | 1.10 | 1.11 | +0.01 ± 0.02 |
| Track efficiency | 63.61 | 63.71 | +0.10 ± 0.01 | 59.54 | 59.70 | +0.15 ± 0.01 |
| Track purity | 81.27 | 81.14 | -0.12 ± 0.01 | 85.33 | 85.20 | -0.14 ± 0.02 |
| Track F1 | 71.36 | 71.38 | +0.01 ± 0.01 | 70.14 | 70.20 | +0.06 ± 0.01 |
| HS reconstructed and selected | 95.77 | 96.13 | +0.35 ± 0.22 | 96.65 | 96.65 | 0.00 |
| Clean HS | 95.77 | 95.60 | -0.18 ± 0.38 | 97.18 | 97.71 | +0.53 ± 0.32 |
| HS purity | 87.76 | 87.68 | -0.09 ± 0.08 | 90.70 | 90.52 | -0.18 ± 0.07 |
| HS tracks on the HS vertex | 88.99 | 88.93 | -0.07 ± 0.07 | 86.37 | 86.32 | -0.04 ± 0.08 |
| HS resolution [um] | 8.45 | 8.55 | +0.10 ± 0.06 | 8.49 | 8.51 | +0.02 ± 0.08 |

- The two networks are the same to a few tenths of a point. Over all 13
  metrics and 22 mu bins, the largest loss is 0.5 points (HS selection, mu
  80-90, ± 0.35). On track and vertex counts it is at most 0.35 points, and
  0.36 um on the HS resolution. Inclusive in mu, Clean/truth is +0.05 ±
  0.02 and track F1 -0.01.
- Many pairs are formally beyond 2 sigma (36 at t = 0.40, 47 at 0.50, of 286),
  because the paired errors of two near-identical networks are tiny (0.01
  points on track efficiency). The differences themselves are below 0.35
  points.
- The same t means the same operating point: matching p2c's inclusive track
  purity gives t = 0.399 (from 0.40) and 0.499 (from 0.50). The frozen v2 on
  k = 6 graphs needed a re-tuned t and still lost 1-8 points (A1). Retraining
  removes that.
- The 2.7% of tracks whose correct candidate is beyond rank 6 cost nothing
  visible. A1 showed that the k = 20 network already gave them almost no
  assignments.

Against v2 e527 at t = 0.94 (the note), with the counting of the p2c freeze
(286 (metric, mu bin) pairs):

| new model and cut | better than v2 | worse beyond 1 sigma | worse beyond 2 sigma |
|---|---:|---:|---:|
| p2c, t = 0.40 (freeze) | 262 | 8 | 2 |
| k6, t = 0.40 | 267 | 6 | 2 |
| p2c, t = 0.50 (freeze) | 237 | 36 | 33 |
| k6, t = 0.50 | 238 | 34 | 31 |
| p2c, same inclusive purity as v2 (t = 0.367) | 236 | 29 | 24 |
| k6, same inclusive purity as v2 (t = 0.367) | 235 | 26 | 20 |

**GNN CPU time.** Forward pass per PU200 event, one thread, the 60 r16438
PU200 graphs of the v3 campaign, models interleaved
(`eval/cpu_timing_after_p2c_std_k6.json`):

| model | edges per event | median [ms] | ratio to p2c (16-84%) |
|---|---:|---:|---:|
| p2c (k = 20) | 27,330 | 93.5 | 1 |
| p2c_std_k6 | 8,199 | 26.7 | 0.28 (0.27-0.30) |

So k = 6 cuts the GNN forward time by 3.6x (3.4x in the three-model
timing below). That is about the ratio of edges (3.3x), as the network is
the same. Graph building is not included in the
timing. The absolute times depend on the load of the shared machine (load
average about 330); the ratio is stable.

**Answer to G17/G18.** Yes. Retrained at k = 6, the GNN gives the same
physics as at k = 20, at the same cut, with 30% of the edges and 3.4-3.6x
less GNN time. With k = 6 there are about 5 candidates per track that are not the
right one, against 19 at k = 20. The softmax + no-vertex loss of p2c has no
pos_weight, so the balance enters only through the number of competitors in
each track's softmax.

The k6 run also carries the standardisation. Result 2 shows that the
standardisation itself changes nothing, so this is the effect of k.

## Result 2: standardisation (G16)

p2c_std (k = 20) at its lowest validation-loss epoch (1249) against p2c at
the same t (PU200, %; diff = std - p2c with its paired error):

| | p2c, t = 0.40 | std, t = 0.40 | diff | p2c, t = 0.50 | std, t = 0.50 | diff |
|---|---:|---:|---:|---:|---:|---:|
| Clean/truth | 51.85 | 51.94 | +0.09 ± 0.06 | 54.38 | 54.37 | -0.01 ± 0.05 |
| Merged per event | 17.02 | 17.00 | -0.01 ± 0.07 | 12.47 | 12.51 | +0.04 ± 0.05 |
| Split per event | 1.76 | 1.70 | -0.05 ± 0.03 | 1.10 | 1.08 | -0.02 ± 0.03 |
| Track efficiency | 63.61 | 63.64 | +0.03 ± 0.01 | 59.54 | 59.58 | +0.04 ± 0.01 |
| Track purity | 81.27 | 81.25 | -0.02 ± 0.01 | 85.33 | 85.30 | -0.03 ± 0.02 |
| Track F1 | 71.36 | 71.38 | +0.01 ± 0.01 | 70.14 | 70.16 | +0.02 ± 0.01 |
| HS reconstructed and selected | 95.77 | 96.30 | +0.53 ± 0.29 | 96.65 | 96.65 | 0.00 ± 0.25 |
| Clean HS | 95.77 | 95.77 | 0.00 ± 0.42 | 97.18 | 97.36 | +0.18 ± 0.40 |
| HS purity | 87.76 | 87.73 | -0.03 ± 0.10 | 90.70 | 90.57 | -0.13 ± 0.09 |
| HS tracks on the HS vertex | 88.99 | 89.07 | +0.08 ± 0.07 | 86.37 | 86.43 | +0.06 ± 0.08 |
| HS resolution [um] | 8.44 | 8.46 | +0.02 ± 0.09 | 8.49 | 8.56 | +0.07 ± 0.15 |

- Standardisation changes nothing beyond the statistical precision. At
  t = 0.40, 6 of 286 pairs are worse beyond 2 sigma and 15 better (11 and 8
  at t = 0.50). Track efficiency, purity and F1 move by at most 0.11 points
  in any bin. Vertex counts move by at most 0.6 points, at low mu, where the
  errors are 0.3: Clean/truth at mu 0-10 is +0.3 ± 0.3 (t = 0.40) and
  +0.6 ± 0.3 (t = 0.50), and -0.4 ± 0.2 at mu 10-20 (t = 0.50).
- The largest single change is the HS resolution at mu 180-190 (360
  events): +1.1 ± 0.6 um at t = 0.40 and +1.5 ± 0.6 um at t = 0.50.
  Inclusive in mu it is +0.07 ± 0.03 um.
- The operating points carry over: matching p2c's inclusive track purity
  gives t = 0.399 and 0.500.
- Against v2 e527, p2c_std at t = 0.40 has 259 of 286 pairs better, 9 worse
  beyond 1 sigma and 3 beyond 2 sigma (p2c: 262, 8, 2). At t = 0.50 it is
  232, 40, 31 (p2c: 237, 36, 33).
- The cost is unchanged: 1.01x p2c's CPU time (one subtraction and one
  division per input).

**Why.** p2c's inputs already pass through asinh(x / s) with fixed physical
scales (z0 / 50 mm, significance / 1, |dz| / 0.1 mm). After that every input
is of order one (std 0.35-4.1), and a per-feature affine map in front of a
Linear encoder can be absorbed by that layer's weights. Standardisation then
only changes the optimisation, and the retrain shows that this makes no
difference here (the network also has LayerNorm in every block, AdamW and
gradient clipping). G16's concern holds for v2 e527, the network in the note
now, whose inputs enter raw: mm, and significances up to about 6,700
(eb_gnn_provenance A4). In p2c the fixed asinh scaling already handles it.

**Separating k from standardisation.** k6 against p2c_std (both
standardised), PU200, t = 0.40: Clean/truth -0.20 ± 0.06, track F1 0.00,
Clean HS -0.2 ± 0.3, HS purity -0.05 ± 0.08 (`eval/matched_k6_vs_std/`).
That is the same picture as k6 against p2c, so Result 1 is the effect of k.

## GNN CPU time, all three models

Forward pass per PU200 event, one thread, 60 r16438 PU200 events, 3 passes,
models interleaved (`eval/cpu_timing_after_p2c_std.json`; load average
about 330):

| model | k | edges per event | median [ms] | 16-84% [ms] | ratio to p2c (16-84%) |
|---|---:|---:|---:|---:|---:|
| p2c | 20 | 27,330 | 89.7 | 77.2-107.6 | 1 |
| p2c_std | 20 | 27,330 | 91.3 | 79.0-108.5 | 1.01 (0.99-1.03) |
| p2c_std_k6 | 6 | 8,199 | 26.3 | 23.8-30.6 | 0.29 (0.28-0.31) |

The earlier k6-only timing gave 0.28. In November an untrained network of
the same architecture took 108 ms on the same graphs, at a different load.
Use the ratios, not the absolute times.

## Conclusion

- **G16 (standardisation).** It does not help. p2c_std matches p2c to within
  the statistical precision on every metric and at both cuts. p2c's fixed
  asinh scaling already brings every input to order one, and a learned
  first layer absorbs any further affine rescaling. The note can say that
  the inputs are scaled with fixed physical scales and that
  standardisation, checked by retraining, changes no result.
- **G17/G18 (k).** k = 6 keeps the physics. The retrained network matches
  p2c (k = 20) at the same cut to a few tenths of a point in every metric
  and mu bin. It uses 30% of the edges and 3.4-3.6x less GNN CPU time
  (0.28-0.29x).
  If speed matters, p2c_std_k6 is a drop-in replacement for p2c, with the
  same cuts t = 0.40 / 0.50. Its test-set evaluation has not been run.

## Reproduce

```bash
# k = 6 shards (4 parts) and the input statistics of each run
STEP=prune PART=0 NPART=4 bash scripts/run_gnn_retrain_eb_prep.sh      # PART=1,2,3 likewise
STEP=stats RUN=p2c_std bash scripts/run_gnn_retrain_eb_prep.sh          # and RUN=p2c_std_k6
# pruning against a real k = 6 rebuild
PYTHONPATH=src venv/bin/python -u scripts/gnn_retrain_eb_prune_check.py \
    --shard data/run4_all_etas/ttva_graphs/chain_s8_v3_20261113/r16443_train_shard_00.pt --n 30 -d 2 \
    --out outputs/12_02_2026_output/gnn_retrain_eb/prune_check/r16443_shard00.json
# training (tmux gnneb_<run>; add --resume to continue)
RUN=p2c_std_k6 bash scripts/run_gnn_retrain_eb_train.sh
# evaluation, comparisons, CPU timing and summary (waits for DONE)
RUN=p2c_std_k6 GPU=3 bash scripts/run_gnn_retrain_eb_eval.sh
```

Summaries: `outputs/12_02_2026_output/gnn_retrain_eb/eval/summary_after_<run>.md`.
