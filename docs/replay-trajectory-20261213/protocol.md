# Trajectory enrichment and directional persistence

13 December 2026. Exploratory follow-up after seeing the [replication](../replay-replication-20261213/README.md) and preliminary duration breakdowns. These choices precede the new trajectory analyses on GitHub. They use the same recordings. External events omitted solely because of the 200-per-session cap enter for the first time.

## Questions

1. Among ripples lasting ≥80 ms, is the conditional log score gain of the 96 ms heading model over redrawing every 4 ms higher for independently screened trajectory candidates than for matched controls? The primary comparison is within each task. Report means of animal-specific differences and the individual signs. No pooled event-level significance tests.
2. Does the effect require finite memory or signed heading? Compare 96 ms with one heading per event and with diffusion. Compare fixed heading with averaging opposite signs in its mixing weights. Independently check whether the held-out neurons encode a trend in the same direction.
3. Can the first half predict the second half? For this test screen and match on early training neurons alone. Score only the other neurons in the second half and compare with reversing the early bins. Report separately from whole-ripple conditioning.

## Population and screen

Use all 2,843 original open-field ripples and all eligible external ripples without a session cap. Preserve prior rate maps, event criteria, 4 ms bins, 8 m/s, untempered identity scores and five deterministic neuron splits. Keep the previous sampling flag. The original open field is a reference cohort. Analyze the two mouse tasks and the linear rats separately. Assess the external events missed by the previous cap as a separate subset where possible.

For each split, decode each occupied bin of training population A independently with a uniform spatial prior and its own cell-identity likelihood. Regress posterior mean location on time in one or two dimensions. Use the squared length of the time-position cross product, normalized by the time sum of squares and total posterior spatial variation including uncertainty. Shuffle the order of the occupied A population bins 199 times at their occupied time points. Use the plus-one upper rank with ties counted against selection. The cutoff of 0.05 defines a screen for unusually ordered bins. It does not establish replay in any event. Require at least six occupied A bins for both candidates and controls. Also check candidates that span ≥12 cm along the fitted trend.

Match each candidate to an ordinary ripple above the rank cutoff without replacement within recording and neuron split. Maximize the number matched, then minimize squared normalized log distances. The larger-to-smaller ratio may be at most 1.25 for duration and 1.5 each for A spikes and occupied A bins. Check tighter matching. Only A contributes to the screen and matching. Split assignments can differ for the same ripple. Zero-spike B observations stay in the sample. For each animal and arm, sum gains across retained event-split rows and divide by the sum of B spikes and ln(2). Contrast the two ratios. Report unique events separately from matched split rows. Show support, including animals with few pairs, and check at least ten distinct candidate events per animal.

## Diagnostics

For the same-time check use the normalized trend vector from B, with zero for insufficient information, and project onto the fitted direction of A. This cancels time-symmetric trends under B reversal. For the early test use equal halves with an odd central bin omitted, A early and B late only. Transfer the early heading posterior using the previous 96 ms delay rule, resetting position and mode. Compare with uniform weights and reversed early bins. The full-event screen cannot supply an unbiased forecast.

Check duration separately, including shorter windows where available. For rats evaluate 96 ms minus fixed heading on common duration support (100–496 ms), allowing for recording and A spike count. Use the previous diffusion scales with positive grid mobility (45, 60, 75, 90, 120, 180 cm/√s) chosen on all other animals in the same task. Treat secondary controls, short windows, new-event subsets and sensitivity analyses as descriptive. Comparing different mazes cannot isolate species or task effects.
