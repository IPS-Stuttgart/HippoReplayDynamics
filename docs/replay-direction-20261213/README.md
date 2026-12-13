# How long does replay direction persist?

13 December 2026 · Exploratory analysis of cross-cell prediction in open-field ripples

**A trajectory's direction helps predict which other cells fire. The evidence favors a heading that can change during an event.** Preserving the sign of motion improves prediction even when a competing model already has information about the axis. The data put less precise limits on the memory time.

![Held-out gain from a shared direction against five controls, and memory comparison by rat](direction.svg)

In A, each point compares a single event heading against the indicated control. Diffusion labels give the noise scale in cm/√s. In B, all models are compared with drawing an independent heading at each drift step. Times denote the exponential decay constant of the latent direction. The last category keeps one heading for the entire event. Each millibit is 0.001 bits.

## Which observations carry the result?

We used all 2,843 Pfeiffer/Foster RUN-epoch ripples. The [previous experiments](../replay-switch-20261213/README.md) included 160 early events, a 320-event switching comparison and a 320-event directional follow-up. The primary analysis below uses the other **2,043** events. They are disjoint from those three cohorts but come from the same four rats. The older manuscript had already studied the full recordings.

| Comparator for one heading per event | Gain in bits per held-out spike | Event wins | Positive rats |
|---|---:|---:|---:|
| Fresh heading on every drift step | +0.01722 | 1,305 | 4/4 |
| Fixed axis, random sign on every drift step | +0.01621 | 1,307 | 4/4 |
| Sign-blind prediction using the inferred axis | +0.01212 | 1,439 | 4/4 |
| Original IMM with diffusion scale 60 | +0.02540 | 1,309 | 4/4 |
| Faster diffusion with scale 90 | +0.01476 | 1,396 | 4/4 |
| Faster diffusion with scale 120 | +0.01998 | 1,552 | 4/4 |
| Faster diffusion with scale 180 | +0.03591 | 1,677 | 4/4 |

Positive differences favor the model with one heading per event. The first three comparisons were positive in each of eight sessions. Relative to fresh headings, the effect ranged from +0.00640 to +0.02788 bits/spike by animal. Each session stayed positive after removing its largest 10% of event gains, a post hoc influence check. The corresponding gain across all 2,843 events was +0.01720.

### What each control removes

We retained the prior experiment's 4 ms bins, 6 cm grid, rate maps fitted from running outside ripples, eight compass headings, nominal 8 m/s speed and three movement modes. In drift mode the Gaussian transition is shifted 3.2 cm along the heading, with noise scale 60 cm/√s. Near-hold and spatial reset remain available. Each kernel normalizes at the arena boundary. Headings have uniform prior weights.

- **Fresh heading** averages the eight drift transition matrices before applying each step. This matches the prior one-step transition of the persistent model. Multi-step displacement distributions can differ.
- **Fixed axis** averages opposite kernels for each of four axes, then integrates the axis over the whole event. This allows the drift direction to reverse along a common axis.
- **Sign-blind prediction** holds fixed all eight heading-specific path posteriors inferred from population A. Write their held-out B likelihoods as $r_h=Z_h(A,B)/Z_h(A)$ and the heading posterior as $q_h\propto Z_h(A)$. The ordinary prediction is $\sum_h q_h r_h$. The control replaces each mixing weight by $(q_h+q_{-h})/2$. It removes only the sign information in the weights. It leaves spatial information from A inside each component.
- **Diffusion** keeps mode persistence the same and varies the random-walk scale, allowing faster isotropic spread.

## Memory and turns

We chose a scale panel of 438 events by sampling one event per index stratum, capped at 60 of the remaining events per session. For Rat2 the two sessions had only 19 and 59 left. The 2,405-event complement includes the earlier 800 events and 1,605 further events. These are disjoint checks of the memory settings within the same recordings. The complement includes no newly sampled Rat2 events beyond its previous 200.

On each transition, including holds and resets, retain the current heading with probability $p=\exp(-\Delta t/\tau)$ and otherwise draw uniformly. The new heading can equal the old one. The mean unit-heading autocorrelation of this prior after elapsed time $t$ is $\exp(-t/\tau)$. The plotted time is a model parameter. The same calculation does not hold for effective spatial velocity at boundaries or during resets. We integrated the joint mode, heading and grid position by an exact finite-state forward recursion.

The table shows gains over fresh headings in bits per held-out spike. A dash marks settings that were only evaluated on one subset.

| Rule for updating the heading | Initial 438 | Other 2,405 |
|---|---:|---:|
| 4 ms | +0.00594 | — |
| 12 ms | +0.01584 | — |
| 24 ms | +0.02117 | +0.01871 |
| 48 ms | +0.02431 | +0.02152 |
| 96 ms | +0.02551 | +0.02254 |
| 192 ms | +0.02549 | +0.02245 |
| One heading for the entire event | +0.01788 | +0.01699 |
| Redraw on entering drift | +0.02409 | +0.02166 |
| Redraw on a uniform spatial reset | +0.02163 | +0.01975 |
| 96 ms, reversals only | — | +0.01971 |
| 96 ms, adjacent directions only | — | +0.02307 |

On the complement, 96 ms improved over a single event heading by +0.00556 bits/spike in the equal-animal average. All four rats showed positive gains. The improvement came from 1,134 wins out of 2,405 events with four ties. A minority of large gains outweighed more frequent small losses. After removing the top 1% of event gains per rat the improvement remained positive in all four. Removing the top 10% left two positive rats. The advantage of 96 ms over fresh headings remained positive in all four under both checks. The difference between 96 and 192 ms was only +0.00009. We would use 96 ms as a reference setting and report the broad plateau.

We then held the one-step expected cosine of the heading change at $p$ for the 96 ms setting. One alternative flips by 180 degrees with probability $(1-p)/2$. The other turns by ±45 degrees with total probability $(1-p)/(1-\cos(\pi/4))$, equally split between the two sides. Otherwise the heading stays unchanged. Only the latter improved over uniform refresh, by +0.00053 bits/spike on average, with gains between +0.00002 and +0.00153 per rat. This is a small exploratory difference. No physical turn angle is identified.

## Does the early direction predict later activity?

Use the first and last equal-length halves and omit the middle bin of odd-length events. Infer heading from early A and predict late B, then average the two log scores after exchanging populations. Both halves start with independent uniform position and mode priors. Only heading weights transfer. The late score conditions on late population counts. Thus this tests future cell identities given that firing occurred. It cannot predict future firing rates or the animal's route.

Transferring the full early heading posterior gave **−0.00079 bits per late spike** versus a fresh uniform heading on the 2,043 events. We therefore tested the post hoc prediction $wq_{early}+(1-w)/8$ for each heading, using $w=\exp[-d/(96\,\mathrm{ms})]$ with $d$ the interval between the two half centers. This is a simple way of reducing the influence of older spikes. It does not propagate the full filtering distribution between halves.

| Late prediction contrast | Gain in bits per late spike | Positive rats |
|---|---:|---:|
| Decaying weights vs uniform | +0.00110 | 4/4 |
| Decaying weights vs sign-blind weights with the same decay | +0.00104 | 4/4 |
| Decaying weights vs weights inferred after reversing early bins | +0.00258 | 4/4 |
| Constant 25% weight on early direction vs uniform | +0.00074 | 4/4 |

Decaying weights beat uniform weights in 1,245 events, with 23 ties. It remained positive for each rat after dropping the highest 1% of event gains or trimming both tails by 10% per rat. On the 2,405 events outside the scale panel the gain over uniform was +0.00116, again positive in every rat. These two sets overlap. The forecast test is exploratory and the effect is much smaller than for simultaneous cross-cell prediction.

We also independently decoded each cell group and half, subtracted its time-reversed mean heading vector from its forward vector and divided by two. This cancels time-symmetric heading biases, including a stationary wall preference. On the 2,043 ripples the mean cross-cell dot product was 0.106 within the same half and 0.025 across opposite halves. Subtracting the average over all different-event pairs with the same session and cell split left a positive across-half value in every rat. This dot product depends on posterior concentration. It is neither angular accuracy nor an independent test of drift.

## Timing, sensitivity and model recovery

The following checks all use the 438-event scale panel. Each score compares a shared heading with a fresh heading using the same setting.

| Setting | Gain in bits/spike | Positive rats |
|---|---:|---:|
| Baseline | +0.01788 | 4/4 |
| Synchronous shuffle within 20 ms blocks | +0.01625 | 4/4 |
| Synchronous shuffle between equal-count bins across the event | −0.00117 | 1/4 |
| Headings rotated by 22.5 degrees | +0.01715 | 4/4 |
| Complete 8 ms bins | +0.01456 | 4/4 |
| Full Poisson, twice the running rates | +0.02120 | 4/4 |
| Sharpen A only, T = 0.3 | +0.01552 | 4/4 |
| Drift speed 4 m/s | +0.01873 | 4/4 |
| Drift speed 12 m/s | +0.00742 | 3/4 |
| Drift speed 16 m/s | −0.00362 | 1/4 |

We used five permutations per event per shuffle scheme. Permutations move complete population bins, preserving synchronous coactivity. The equal-count shuffle within an event preserves the total number of spikes in every bin of the combined population. It can change the A and B subtotals. It moved 68.8% of spikes to a different time bin. The local shuffle moved 79.8%. This suggests that sequence structure at scales larger than 20 ms matters. The shuffles cannot isolate a sharp temporal cutoff or provide event-level significance.

The 8 ms analysis drops an unmatched final 4 ms bin where necessary. Only within-setting contrasts are meaningful across observation laws or bin sizes. Comparing the persistent models directly, the 8 m/s setting scored best on average among the four tested speeds. It is a tuning choice. Sharpening the inference likelihood reduced absolute predictive performance by 0.18232 bits/spike.

For model recovery we generated one path per event per model and sampled cell identities from the actual mapped rates conditional on the two populations' original totals in each bin. We used split zero only. This gives 2,190 synthetic events. The mean shared-heading gain over fresh headings was +0.00557 when the generator held a signed heading, −0.00208 with fresh headings, −0.00307 with fixed axes, −0.00399 under diffusion scale 60 and −0.00164 under diffusion scale 120. Only three of four rats' maps showed positive recovery under the signed generator. These simulations share the fitted emission family and cannot exclude misspecification of real neural responses.

## External comparison and scope

On the same 320 [hc-11 POST-NREM population bursts](../replay-switch-20261213/README.md#external-check-on-hc-11) as before, the direct comparison with a fresh heading gave −0.00023 bits/spike, positive in one of four rats. Signed weights underperformed sign-blind weights in all four rats (mean −0.00703). On the linear and circular tracks there are only two possible signs, so fixed-axis and fresh-heading controls coincide. The events are independently detected population bursts without LFP ripple confirmation. Detection, track geometry, recording quality and behavioral state all differ. This comparison cannot establish a wake–sleep difference.

## Scoring and reproducibility

We used five deterministic 70/30 cell splits, averaging scores and held-out spike counts within events. All splits were retained, including zero held-out spikes. Unless indicated otherwise we conditioned on the spike total separately in A and B for each 4 ms bin and used T = 1. Held-out B was always scored at its ordinary likelihood. Each rat's score equals the sum of paired log predictive differences divided by its summed test spikes and by log(2). We average those four scores equally. Event wins require a split-mean difference above 1e-9 nats. Counts in the two forecast directions are averaged before normalization. Results are exploratory. Four positive animal signs have a minimum one-sided exact sign-test probability of 1/16 under independent fair signs. Repeated sessions, events and cell splits do not increase the number of independent animals.

- [Primary and external comparisons](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49142901165)
- [Scale and memory panel](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49143061633)
- [Shuffles and synthetic recovery](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49143204589)
- [Memory and turn laws on the complement](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49143502300)
- [Early-to-late prediction](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49143873278)
- [Verification](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49144778501)

All 34 focused tests and the static checks passed. The runner reproduced six summary tables and verified 145 input hashes. The [verification workflow](../../.github/workflows/heading-results.yml) downloads the five sets of exports plus the three previous runs used to verify cohort identity and overlapping scores. Keep the separate artifact subdirectories for each new run. Run `python -m scripts.summarize_heading inputs summary` then `python -m scripts.plot_heading summary`. After artifact expiry, regenerate the respective workflows and supply their run IDs. The report includes aggregate results, a figure and input checksums.

[Contrasts](contrasts.csv) · [Individual animals](by_animal.csv) · [Session contrasts](sessions.csv) · [Time-reversal diagnostics](agreement.csv) · [Shuffled spike fractions](shuffle_coverage.csv) · [Influence checks](influence.csv) · [Input hashes](checks.json) · [Summary environment](summary_environment.txt)
