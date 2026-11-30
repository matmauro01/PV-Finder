# EB review of the internal note (meeting transcript shared 29 Nov 2026)

People: Katy Grimm and Guglielmo Frattari (EB), Paul Gessinger-Befurt, Lauren
Tompkins, Rocky Garg, Mattia. Katy and Guglielmo will put further comments in
CDS. Next check-in: Friday 4 Dec, if CDS does not settle everything. Mattia is
available until about 11 Dec, then away until 1 Jan.

## Comments and decisions

| # | Comment (who) | Outcome |
|---|---|---|
| 1 | Sec. 2.2.1-2.2.2 hard to follow; the "Eliminating the KDE representation" section reads like a history (Katy) | Rewrite top-down: describe the current model first, then one or two sentences on v1 (MLP, KDE, U-Net; the KDE was slow and turned out to be unnecessary). Keep the history in the appendix. Paper: no history, only the reference to the PUB note (Lauren, Rocky) |
| 2 | Move the U-Net description from the appendix into the main text (Katy) | Agreed |
| 3 | Is the low pile-up model still trained with the KDE? (Katy) | In the meeting Mattia offered to retrain. **Not needed:** the low pile-up model used everywhere (e400) is already KDE-free (two-phase warm-up). The last sentence of Sec. 2.2.2 is left over from the old reproduction model and must be fixed |
| 4 | Padding and masking: what does it mean? (Katy) One sentence is enough | Add the sentence |
| 5 | The note says there is no track limit, but padding implies one (Guglielmo). Are tracks sorted in pT? (no). Track selection, and 1500-2000 tracks per PU200 event? (Paul) | In the meeting Mattia said the limit was 500 and the maximum about 270. **Both are wrong for PU200:** the files have 1,536 track slots per 40 mm interval. In 288,000 sampled intervals the largest count is 1,007 tracks. The mean is 114 per interval, about 1,370 per event, consistent with Paul's number. The network itself has no limit; the slot count is a property of the input files. A full scan should confirm that no interval reaches 1,536 |
| 6 | Fig. 2.2: drop panel (a), the analytical KDE (Katy) | Agreed, keep (b) |
| 7 | The target width comes from an AMVF fit: how sensitive is PV-Finder to it? (Guglielmo) | Lauren: keep AMVF, and scale the exponent B of the resolution model sigma(n) = A n^-B + C up and down by a few standard deviations of its fit error, then retrain and compare. Katy: the early HL-LHC run with the much wider Run 3 widths could serve as an envelope. That run differs in model and data, so it is only a qualitative point |
| 8 | Fig. 2.6(b): with two truth vertices and one peak, why is one clean and one merged? (Guglielmo) | In the meeting Mattia said this definition is no longer used. **It is still used:** the Table 4.1 efficiency counts clean plus merged truth vertices, and the one-to-one efficiency (73.36%) and the Sec. 4 subsection "Merged, missed and fake vertices" depend on the split. Keep the efficiency. Reword so that a truth vertex sharing a peak is not called "clean". Calling both "merged" would change the one-to-one number, which needs a recompute (about 2 h from the saved peaks) |
| 9 | Define resolution and efficiency briefly where they first appear (Katy, CDS) | Agreed |
| 10 | Another physics sample (Katy). Same ITk geometry and reconstruction tag as training (Guglielmo) | Rocky finds the samples (Guglielmo will suggest some in CDS). Lauren: results by 4 Dec, and ideally Trey runs the performance studies in the Athena chain |
| 11 | Efficiency versus number of tracks (and pT or eta) at PU200; maybe fakes and splits versus local density (Katy) | Agreed |
| 12 | 68% position residual for the hard-scatter vertex only, compared with the 0.1 mm window (Katy) | Agreed |
| 13 | GPUs for ATLAS reconstruction? (Katy) | Paul: no GPUs at Tier-0, and no pledged GPUs at WLCG sites. CPU timing is what matters |
| 14 | Could the AMVF track-to-vertex association be used after PV-Finder, and is it faster? (Katy) | Not checked. Mattia expects it is not faster. GNN inference could be cut by about 2x, which is 20-25% of the chain. Katy: describe the ideas in the text; it does not need to be perfect |

## Follow-up on Slack (same day)

- Rocky: new physics samples before 4 Dec? Lauren: yes.
- Lauren: add the bin-size studies as an appendix. How long does it take to
  train and run with another bin size?
- Lauren: no non-AMVF resolution model. Scale the exponential coefficient by a
  few standard deviations of its fit error instead.
- Open from the timing thread: which model and how many threads Trey's
  297.92 ms Athena run used; s8 timing in Athena (Trey).

## Plan and estimates (Mattia's side)

All four GPUs on sneezy were idle on 29 Nov. One s8 training (1 + 1 epochs) takes
about one day on one GPU.

| Task | Work | Wall clock |
|---|---|---|
| A. Text edits from the meeting: items 1-6, 8, 9, and 14 as an outlook paragraph | 1 day | 1 day |
| B. Quick numbers from saved evaluations: full track-count scan, HS 68% residual, efficiency versus n_trk, fakes and splits versus density | 1 day | 1 day |
| C. Resolution-model sensitivity: exponent B at +k and -k sigma, regenerate targets, two s8 retrains in parallel, evaluate | 1 day | 3 days |
| D. Bin-size appendix: 0.02 mm bins (2,000 per interval), regenerate targets, U-Net output and peak-finding bin cuts rescaled, one retrain, evaluate. The existing ideal-target study already gives 0.137 to 0.124 mm | 1.5 days | 3-4 days |
| E. New physics samples: convert and run the frozen chain | 1 day per sample | after the ntuples exist |
| F. CDS answers | 0.5-1 day | as comments arrive |

C and D run on separate GPUs at the same time as A and B. If C and D start on
30 Nov, both are back on 3 Dec and written up on 4 Dec. E fits only if the
ntuples are on sneezy by about 2 Dec.

Caveat for C: the fit has chi2/ndf = 60, so the statistical error on B is very
small and a few sigma may change almost nothing. Scale the errors by
sqrt(chi2/ndf), or vary B by a fixed fraction (for example ±10% and ±20%).
Decide this with Lauren before the targets are regenerated.
