# Follow-up on signed continuity and identifiability

13 December 2026. This is exploratory work on the same animals. We have already examined [the fixed window lag curves](../replay-trajectory-20261213/README.md), the previous scale panel, and preliminary influence and decay summaries. We record these checks before running the new decodes and simulations.

## Short-term directional continuity

Focus on the earlier 32 and 64 ms lags between nonoverlapping 32 ms windows in the central 160 ms of each long rat ripple. Use the same five population splits. Test agreement of vectors that flip under reversing time within each window. Keep the earlier session-adjusted dot product as the reference. Report each animal, session signs, leave-one-rat-out means and sensitivity to removing the top 1% of event contributions. A synchronized window-reversal diagnostic preserves the coactivity and strength of the orientation signal within each window. It randomizes relative orientations, also disrupting smooth position continuity. It tests a specific exchangeability null. Estimate uncertainty across animals separately.

Check direction using an independent-bin spatial trend that uses no motion transition or heading prior. Use 16 and 32 ms windows with adjacent and separated comparisons. For the shorter windows include the two mouse cohorts where durations permit. Show coverage. Short windows may have too few spikes to resolve direction.

## Does 96 ms describe a distinct scale?

Compare prediction across scales on previously scored ripples, with tuning on other animals in the same task. Cross the memory grid with drift speed in the earlier open-field scale panel. Examine whether good settings cluster tightly at 96 ms. The time constant is the exponential persistence of a latent heading. It can differ from the decay of the observed agreement because the movement mode also switches, and neural evidence has limited resolution.

Simulate known dynamics in the same fitted rate maps with the observed number of spikes in each bin and cell group. Use the central 160 ms windows from up to 80 evenly sampled long events per original open-field session and 12 per linear-track session. Generate independent paths for the first two splits in the open field and the first split on the track. Use fresh headings, diffusion tuned on other animals, finite memory at 24, 48, 96 and 192 ms, and a fixed heading. Compare matched real and synthetic lag profiles including their amplitudes. Score each under the same conditional prediction models and check recovery of the generating setting. A positive control can quantify resolution within this model family. It cannot validate the observation model or the physiological time constant. Report limitations if the real signal falls outside the synthetic range.
