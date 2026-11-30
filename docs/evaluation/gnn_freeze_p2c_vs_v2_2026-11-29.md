# GNN freeze check: p2c against v2 e527 (29 November 2026)

Question (Mattia, 29 Nov): is the new GNN clearly better than the note's v2 e527 at
the same operating point? If so, freeze it and show the professor 2-3 operating
points.

Inputs: the 14 Nov chain evaluation (`outputs/11_13_2026_output/gnn_v3_campaign/eval/phase2_p2c`):
7,500 r16443 validation events (568 at PU200), s8 peaks at the frozen cuts,
>= 2-track vertices, AMVF on the same events. The test set (entries 0-24,999) is
not used. Paired event bootstrap (200 replicas, the same for both models).
Script: `scripts/gnn_v3_matched_vs_v2.py`; outputs:
`outputs/11_29_2026_output/gnn_freeze/`.

The same cut value does not mean the same operating point. v2's per-edge scores
are inflated, while p2c's score is a probability over candidate vertices plus "no
vertex". At t = 0.94, p2c keeps only 26% of the PU200 tracks. The comparison
therefore fixes v2 at t = 0.94 and scans p2c's cut.

## Result: p2c is clearly better

Pairs are (metric, mu bin): 13 metrics in 22 bins (inclusive, PU200, ten-wide mu
bins), 286 pairs in total.

| p2c cut | how it is chosen | better than v2 | worse beyond 1 sigma | worse beyond 2 sigma |
|---|---|---:|---:|---:|
| 0.367 | same inclusive track purity as v2 | 236 | 29 | 24 |
| 0.438 | same inclusive track efficiency as v2 | 252 | 15 | 11 |
| **0.40** | round value between the two | **262** | **8** | **2** |
| 0.50 | a track is assigned only if one vertex holds more than half its probability | 237 | 36 | 33 |

At t = 0.40, p2c is at least as good as v2 on track efficiency and on track purity
in almost every bin, so it is the like-for-like replacement. The only two pairs
worse beyond 2 sigma are track purity at mu 0-10 (-0.3 ± 0.1 points) and mu 10-20
(-0.5 ± 0.1). At t = 0.50 the losses are all track efficiency and HS tracks on the
HS vertex, traded for purity.

## Operating points (validation events, PU200, %)

| | AMVF | v2, t = 0.94 (note) | p2c, t = 0.40 | p2c, t = 0.50 |
|---|---:|---:|---:|---:|
| Track efficiency | 68.4 | 62.9 | 63.6 | 59.5 |
| Track purity | 68.7 | 79.5 | 81.3 | 85.3 |
| Track F1 | 68.5 | 70.2 | 71.4 | 70.1 |
| Clean/truth | 30.9 | 50.5 | 51.9 | 54.4 |
| Merged per event | 41.7 | 19.5 | 17.0 | 12.5 |
| Split per event | 22.1 | 3.8 | 1.8 | 1.1 |
| HS reconstructed and selected | 94.5 | 95.4 | 95.8 | 96.7 |
| Clean HS | 93.8 | 87.9 | 95.8 | 97.2 |
| HS purity | 88.9 | 81.9 | 87.8 | 90.7 |
| HS tracks on the HS vertex | 74.3 | 88.2 | 89.0 | 86.4 |
| HS resolution [um] | 9.21 | 8.42 | 8.44 | 8.49 |
| (metric, bin) pairs worse than AMVF, of 286 | | 76 | 46 | 33 |

At mu 0-10, p2c at either cut has a track efficiency of about 96% (v2 84.8,
AMVF 95.6) and a Clean/truth of about 88% (v2 81.1, AMVF 83.8).

How to read the two p2c points:
- **t = 0.40** is v2's operating point done better. It wins on every PU200 line
  and on nearly every bin, but is still below AMVF in track efficiency (-4.8) and
  HS purity (-1.1) at PU200.
- **t = 0.50** is the physically natural cut: a track goes to a vertex only if
  that vertex holds the majority of its probability. Clean HS and HS purity are
  above AMVF (+3.4 and +1.8 at PU200). It has the fewest failures against AMVF
  of the two (33, against 31 at the best cut, 0.55). It costs 3.4 points of track
  efficiency against v2.

p2c is the fastest of the new networks: 66,880 parameters and 1.3x v2's CPU time.
p2a and p2b are within 0.3 points of it.

Next: pick one cut (or report both), then one evaluation on the test set before
the note's post-GNN numbers are replaced.
