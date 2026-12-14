# Independent test in Frank-lab recordings

14 December 2026. Recorded before scoring any events from the new cohort.

## Selection

Use the Denovellis et al. public dataset, Dryad DOI 10.7272/Q61N7ZC3 and its Zenodo mirror 5587779. Start with the six smallest archives that have sorted spike trains in the authors' metadata, Conley, Dudley, Corriander, Bond, Dave and Chapati. Selection is based on download size and availability. These animals were absent from the previous continuity experiments. Remy has no documented sorted cells. The three larger archives can extend this study later.

The primary event list is the publication's replay_info_80.csv pinned by commit and Git blob. Include every decoded category, including unclassified events. Its original ripple detection and activity criteria are part of the source selection. Read exact start and end times. Analyze central 160 ms from every W-track ripple with duration at least 160 ms and at most one second, using complete 4 ms bins and no trajectory screening. Keep events with zero activity in a held-out group. Exclude an epoch only for invalid tracking, fewer than five eligible CA1 principal units, less than 20 seconds of running, or fewer than two long events for the different-event baseline. Record each exclusion and all counts.

If archived candidate intervals cover open-field epochs, report that separate opportunity and its coverage. This will use a different event catalog and is secondary to the W-track comparison.

## Frozen calculations

Before decoding, the publication's duration counts showed only five 160 ms events for Conley and 22 for Dudley. To improve animal coverage without selecting on directional outcomes, extend acquisition to all nine animals with sorted cells, adding Frank, Egypt and Government. Their source catalogues have 359, 196 and 414 events at least 160 ms long, respectively. All nine animals form the planned validation cohort, with any exclusion determined by the criteria above.

Fit each epoch's firing-rate maps from its running data outside all catalogued ripples. Use the existing external-cohort encoding settings, occupied two-dimensional 6 cm grid, Gaussian smoothing with standard deviation two bins, running speed from 5 to 200 cm/s and at least 20 running spikes per cell. Use CA1 principal cell labels. Use stored smoothed position and speed in documented units of centimetres and seconds. Use identical deterministic five 70/30 neuron splits as the earlier study.

Decode each of five disjoint 32 ms windows independently. Compare the signed heading statistic, reversible isotropic random-walk displacement and independent-bin spatial trend. Freeze all original decoder parameters. Average both population directions and all valid window pairs. Subtract the corresponding product across all other events in the same epoch with identical split and window positions. The primary delays are 32 and 64 ms. Report 0, 96 and 128 ms as context. Each rat is an independent unit. Average events within a rat, then rats equally, and report session signs, leaving each rat out and removing the strongest 1% of contributions. Preserve original different-event baselines in influence checks.

Use two-sided animal sign tests with Holm adjustment over the two primary delays and two motion-based decoders. Compare to the synchronized random window-reversal diagnostic used previously, with 9,999 draws. This diagnostic conditions on the observed recordings and has an exchangeability assumption. It does not substitute for animal-level inference.

Secondary conditional prediction compares fresh headings, memory at 24, 96 and 192 ms, and one heading throughout the central 160 ms. Use the same cell splits and binwise count conditioning, and average gains equally over animals. Do not select or tune a new scale on this validation cohort. A positive directional result does not identify a physiological time constant.

## Provenance

Verify the archive checksums, preserve extracted file hashes and exact source ripple identities, and run processing and reproducibility checks with GitHub Actions. Cite Denovellis et al. and the earlier Karlsson, Carr and Frank dataset, DOI 10.6080/K0NK3BZJ.
