# EB written comments on the internal note (received 2 Dec 2026)

Verbatim from CDS, as pasted by Mattia. Line numbers refer to the EB version of
the note (GitLab main 2055e6f). Replies and status go in
`eb_cds_replies_2026-12.md` (to be written).

## Guglielmo Frattari

Dear analysis team and editors,
Also from my side, apologies for the delay in posting my comments. Congratulations for this very well written document, I appreciated that the length is contained, but still clear and complete.
Below you can find my comments. I raised some others already in the second EB meeting, and I omitted them here. I kept some comments for which I prefer if we have a written reply.
I am looking forward to reading the final paper draft.
Best regards,
Guglielmo

### Section 2
- G1. L145-146: how is it possible that it does not have a maximum number of tracks, given that is a mlp it must have it
- G2. L174: how can you have a < 2 tracks vertex? Is it reconstructed tracks matched to the truth vertex what you mean here?
- G3. L179: "We keep matches whose truth vertex has at least two tracks" → reco tracks? Not clear..
- G4. L182: "200 matched pairs are not.." you mean if you have less than 200 vertices with say 10 tracks, then you dont have a measurement for this point, do I understand correctly?
- G5. L194: "The weights use the width uncertainties from the residual fits" which weights?
- G6. L201-206: if you were to repeat the study with PVFinder what would be the outcome of this resolution plot? How much does the performance of PVFinder depend on this curve? Do you have any systematic effect tested? For example if the parameters were different.
- G7. Figure 2.6 Do we call this clean and merged? In my opinion both the vertices should count as merged, as you did not reconstruct clearly neither of the two.

### Section 3
- G8. The geometry version of the ITk used for the samples should be specified and clearly documented, as well as the Athena release used to produce the samples, to uniquely identify the reconstruction software used. Also, this version should be consistent among the training, test samples as well as the ones used to evaluate the performance of the algorithm.
- G9. Section 3: for data, specify which stream (zero-bias? Physics stream?) and if any good runs list selection is applied

### Section 4
- G10. As I already commented during the EB meeting, I think the comparison to AMVF is nice to see, however it is potentially biased and underselling AMVF. The configuration has never been optimised for run 4 conditions, just the software implementation in release 22 has been validated. You can see it clearly in Figure 4.3 from the fact that the number of vertices at deltaZ of about 1mm increases, which is a symptom of split vertices.

### Section 5
- G11. These timing studies are quite interesting, I am wondering what you want to put in the paper. Maybe we can follow up this when you have a first draft.
  Agreed!

### Section 6
- G12. Figure 6.1(a): please check that the run 2 sample used here is release 22. From the deltaZ distribution to me it looks very much like a release 21 sample which used IVF for the vertex finding, and showing this sort of double well in the minimum of deltaZ. If that is the case, then plot (b) and c needs to be updated as well.
- G13. Table 6.1. I did not understand the reference recovery column, can you please elaborate more on that? Also, check that the last entry is really AMVF and not IVF.
- G14. General comment on performance: when testing on run 2 and run 3 conditions, did you try to see if the training of the PV Finder is resilient with respect to detector conditions? I believe so, but I am wondering if for example you saw mc campaign dependence in the evaluation performance (e.g. N vertices reconstructed in mc20a vs mc20e, or say mc23a vs mc23e)

### Section 7
- G15. Line 600: one of the pros of AMVF wrt IVF was that we didn't have to associate uniquely the tracks to vertices but we could associate them to all vertices and use a different weight. To be honest I don't recall where we were gaining in this, but maybe we should check. Here you decide to go back to single association, but I believe this could be updated easily using instead of the AMVF weight the GNN score as the weight of the TTVA to each vertex.
- G16. Line 613-615: you divide the track momentum by 50 GeV to avoid passing large raw numerical values. Did you try to just normalise your features by doing (feature - mu)/sigma where mu is the mean feature value and sigma the std. Dev? I think this is a standard way of normalising the features in the training of the ML algorithms and solves your problem of avoiding large raw values in a more elegant and consistent way for all features. If it is not too slow to retrain your algorithm you could consider giving it a try.
- G17. Figure 7.1 caption and lines 631-635: you mention here that a track is tested against the 20 nearest vertex candidates. Do we really need such a large pool? Isn't enough to take like 2 or 3 vertex to the left and 2 or 3 vertex to the right (in terms of z value) wrt to the track? Probably this would reduce a lot the size of your graph and potentially speed up the algorithm without impacting the performance.
- G18. Lines 648-650: sorry I might have lost it, what are the positive edges and the negative edges? Is it cases in which the track is correctly associated to a PV? If I understand correctly what is happening here, I think it might be due to the fact that you take up to 20 closest vertices, and if you reduce this number this imbalance should improve. Please clarify in the text what you mean by positive and negative edges.
- G19. Lines 681-685: can you please clarify / write down how the matching between reco tracks and truth tracks is done? Or if you have a reference, can you please point it to me and add a reference in the document, please?
- G20. Lines 723-727: this definition of two truth vertices leading to a clean vertex and a merged one is a choice. There is a thin line between calling both of them merged or one merged and the other clean. If the two truth vertices as below some distance that is not experimentally accessible, then I agree we should call one clean and the other merged. But if a priori we have the experimental resolution to resolve the two, but we reconstruct only one, then we should call both of them merged. This definition is clearly arbitrary, and I will leave it to you.
- G21. Figure 7.2 again, I think it is nice to compare to AMVF, but for including this in the final paper we should check with the tracking group about the fact that AMVF was not optimised for run 4 conditions.
- G22. Lines 751-756 these comparisons are biased by the fact that AMVF is not optimised for run 4.
- G23. Lines 818-825: I suggest to first explain what the F1 score is and then give the numbers. This is a minor presentation refactoring of the text.
- G24. Section 7.6 Can you please provide the number of reco vertices vs pileup plot? Something similar to this one for example https://atlas.web.cern.ch/Atlas/GROUPS/PHYSICS/PAPERS/IDTR-2021-01/fig_26a.png, where you compare AMVF and PVFinder. It would be interesting to see it in both low PU and high PU regime for PVFinder compared directly with AMVF.

## Katy Grimm

Hi,
Thanks for the nice note. Apologies for the slowness in posting. These are comments up to pg 20.

### Abstract
- K1. Line 11: recommend specifying what the efficiency means: "PV-Finder gives 83.06 +- 0.08 % efficiency for reconstructing all pile-up vertices, compared with ..."
- K2. Line 88: Would it be possible to reword this last sentence? Is "fixed-size network" a known term? Maybe just, "the network is constructed such that its timing doesn't increase with pile-up"
- K3. Line 93. You have not defined U-Net. You could forward reference the section where you describe this.
- K4. Line 97. Specify, "reconstruction efficiency"
- K5. Line 99: Can you add a few words to clarify what vertex-vertex reconstruction is? The rest of the paragraph is a little hard to follow for a first-time reader. Is the word "loss" used in the same way in line 100 and 102? Or should line 100 say, "loss function"?
- K6. Line 111: change vertex-finder to PV-finder.

### Section 2 Method
- K7. Section 2.1: How did you choose the track requirements?
- K8. Line 142: Explain what padding tracks are—creating 500 tracks per interval...? What information is summed? The histograms of the seven track features?
- K9. Paragraph at line 148. Recommend moving some of the description of UNet from the appendix up to this section. Say what the UNet is for (~noise reduction?)
- K10. Section 2.2.2: Review this section with a fresh eye. Maybe you want to directly reference the previous public note and say how this method has changed compared to that. But this section should be read-able to someone not totally familiar with the previous note.
- K11. Figure 2.2: recommend removing figure a.
- K12. Line 176: define matched pairs
- K13. Line 201: recommend removing the sentence that you plan to study a version without AMVF. It seems fine to rely on AMVF in this respect.
- K14. Line 214: is it possible to make this more clear? ("minimum-height floor") or maybe remove if you aren't using it.
- K15. Line 253: error uncertainty
- K16. Lines starting at 267: remove what you are no longer using (Fig 2.6. I think we decided to remove this figure since you don't rely on this method)

### Section 4
- K17. Can you add plots of efficiency vs sum pt or track multiplicity? This will help show which vertices you are not reconstructing.
- K18. Line 390: Which fit is this? Clarify.
- K19. In this section can you add the hard scatter vertex position resolution?

(The pasted text had an encoding error after "compared with" in K1; it is shown as "...".)
