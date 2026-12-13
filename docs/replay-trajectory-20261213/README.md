# When does a persistent heading help predict replay?

13 December 2026 · 32,509 ripples from 29 animals in 247 recording sessions

**The strongest evidence for shared direction comes from short delays in the original open field.** Independent neuron groups agreed on direction more strongly in ripples screened for a spatial trend. In the open field the benefit of allowing a heading to change grew with ripple duration. That benefit was almost identical for trajectory candidates and matched controls. The other three cohorts gave mixed results for trajectory enrichment.

![Paired prediction gains, dependence on ripple duration, and time-sensitive directional agreement at fixed delays in two rat cohorts](trajectory.svg)

The [analysis plan](https://github.com/IPS-Stuttgart/HippoReplayDynamics/blob/f0a63327cece9d99f59d830d395594cd5f7cf35c/docs/replay-trajectory-20261213/protocol.md) preceded the new screening analyses. We already knew the earlier direction results and duration patterns. The fixed-window analysis and its spike-count check were added during this investigation. Treat all findings here as exploratory.

## 1. Is the predictive gain concentrated in trajectory-like events?

We screened ripples of at least 80 ms for a spatial trend in training neurons A. Within each recording and neuron split we matched these candidates to ordinary ripples of similar duration, A spike count and number of occupied A bins. We scored held-out neurons B in both groups with a 96 ms heading model and a control that draws a fresh heading every 4 ms. The two models share their one-step prior. The table reports **96 ms minus fresh in bits per held-out spike**. The difference is candidate gain minus control gain.

| Task | Candidate | Control | Difference | Animals with larger candidate gain | Matched event-split pairs |
|---|---:|---:|---:|---:|---:|
| Original open field | +0.02686 | +0.02194 | +0.00492 | 4/4 | 4,550 |
| Cheeseboard | +0.00484 | +0.00350 | +0.00135 | 4/7 | 174 |
| Figure-eight | +0.00248 | +0.00251 | −0.00003 | 5/9 | 331 |
| Linear track | +0.00653 | +0.00637 | +0.00016 | 4/6 | 8,018 |

The original open-field gain was about 22% larger in candidates. All four animals had positive differences, with a two-sided exact sign p of 0.125 (0.50 after Holm adjustment across tasks). None of the four animal-level comparisons cleared 0.05. Among the external animals with matched candidates, 13 of 22 had positive differences. Three had no usable long-event pairs. Only three cheeseboard mice and four figure-eight mice contributed at least ten distinct matched candidate events apiece.

The original open-field candidates still averaged 211 ms and 70 training spikes versus 200 ms and 62 spikes in controls. Halving the log calipers narrowed this to 202 versus 201 ms and 67 versus 65 spikes. The difference remained positive in all four rats at +0.00456 bits/spike. With those tighter bounds the three external differences were +0.00006, +0.00176 and −0.00173. Requiring a fitted excursion of at least 12 cm also left mixed external signs.

The independent trend check projects B's normalized time-position correlation onto the direction inferred from A. Reversing the B bins flips its sign. In the open field the mean projection was +0.085 in candidates and +0.033 in controls. The candidate advantage was positive in 4/4 open-field rats, 5/7 cheeseboard mice, 7/9 figure-eight mice and 5/6 linear-track rats. A common spatial trend can be visible even where the 96 ms model adds little over the matched control.

## 2. Does a changing heading outperform one heading for the whole ripple?

The open-field gain of 96 ms over one fixed heading was +0.005716 bits/spike in trajectory candidates and +0.005719 in matched controls. The finite memory advantage therefore extended beyond the most linear sequences. Both models can hold or reset location. One fixed heading constrains direction only during drift.

Across **all** rat ripples in the indicated duration bands, the 96 ms advantage over a fixed heading followed different patterns. Each entry averages the animals equally.

| Duration | Open field | Linear track |
|---|---:|---:|
| 120–159 ms | −0.00005 | −0.00127 |
| 160–239 ms | +0.00390 | −0.00141 |
| 240–319 ms | +0.00843 | −0.00189 |
| 320–499 ms | +0.01494 | −0.00120 |

Within 100–496 ms we estimated the change in this advantage per additional 100 ms, with a separate intercept per recording and split and a cubic in log(1 + A spikes). Each split observation was weighted by held-out spikes. The mean slope was **+0.00443 bits/spike per 100 ms** in the open field (4/4 positive) and **−0.000895** on the linear track (1/6 positive). The 160 ms boundary is descriptive. The datasets differ in recording conditions, spatial geometry, cell populations and event definitions, so these data cannot identify a causal effect of maze geometry.

## 3. Does early direction predict later direction?

For this question we repeated selection and matching using only early A activity, retaining native duration as a matching variable. We transferred early heading weights to late B with the earlier exponential delay rule and reset location and motion mode. An odd central bin was omitted. Correct early order beat reversed early order by +0.00581 bits per late spike in open-field candidates and +0.00650 in controls. All four candidate scores were positive, but only one was larger than its control score. Candidate gains over reversed early bins were positive in 1/6 cheeseboard mice, 2/8 figure-eight mice and 3/6 linear-track rats. The separate linear-trend projection from early A to late B was negative on average in both rat cohorts. A whole-ripple trend is a poor guarantee of straight continuation.

### Fixed delays

For every rat ripple lasting at least 160 ms we took the central 160 ms and divided it into five independent 32 ms decoding windows. We kept the same 1,545 open-field and 11,057 linear-track events for all delays. Only eight mouse ripples met this duration across the two datasets, so this check focused on rats.

For each window and population, we took half the difference between the posterior mean heading vector with forward and reversed bin order. This removes time-symmetric effects. We then averaged cross-population dot products at a given delay and subtracted the corresponding mean for all different-event pairs within the same session, window positions and split. We used every valid pair of windows and both A-to-B and B-to-A directions. **No 96 ms decay factor enters these dot products.** Zero delay compares two populations over the same time window. Positive delays use disjoint windows.

| Delay | Open field | Linear track | Open field after count matching | Linear after count matching |
|---|---:|---:|---:|---:|
| 0 ms | 3.798 | 0.0203 | 0.796 | 0.0806 |
| 32 ms | 2.130 | 0.0050 | 0.327 | 0.0042 |
| 64 ms | 0.875 | −0.0001 | 0.073 | −0.0016 |
| 96 ms | 0.546 | −0.0047 | 0.043 | −0.0317 |
| 128 ms | 0.062 | 0.0013 | −0.018 | 0.0213 |

All entries are adjusted dot products multiplied by 1,000. The magnitude depends on posterior concentration. At zero delay, a target population contributed an average of 8.74 spikes per window in the open field and 2.42 on the linear track. Rat 1 contributed much of the open-field mean.

**Count sensitivity.** Within each of the 24 possible cross-dataset rat pairs we gave every exact population spike count in the central 160 ms the smaller of the two observed event frequencies. We averaged outcomes within each count first and then applied those common weights. Each pair therefore has identical count distributions on both sides. We retained the original session baselines. This post hoc check conditions on total activity across both neuron groups. It is separate from the A-only trajectory screen. Overlap varied from 10 to 486 event equivalents per pair. Pairs reuse animals and are dependent.

Before count matching, agreement was positive in all four open-field rats through 96 ms. After averaging the matched comparisons for each open-field rat, all four were positive at 32 and 64 ms, and two at 96 ms. Linear-track agreement after matching was close to zero at 32 and 64 ms. Matching changes which events carry weight and leaves differences in unit counts and spatial decoding quality. These results support short-delay agreement in the original recordings. They do not establish a physiological decay constant or rule out persistence in the other animals.

## Data, selection and audit

The [open-field study](../replay-direction-20261213/README.md) and [external replication](../replay-replication-20261213/README.md) describe the sources, map fitting and exclusions. The external analysis used two Huszár mouse datasets and Kleinman and Foster Experiment 1. We retained the original run-epoch ripples and removed the earlier external cap of 200 events per session. This yielded 6,561 additional windows from existing sessions. Three external sessions lacked enough usable neurons. The previously documented correction of one stationary tracking frame in each of two rat sessions remained in effect.

| Task | Total events | Newly analyzed | ≥80 ms | New ≥80 ms | 96 ms minus fresh for new events, bits/spike |
|---|---:|---:|---:|---:|---:|
| Open field | 2,843 | 0 | 2,825 | 0 | — |
| Cheeseboard | 9,221 | 3,583 | 351 | 138 | +0.000183 (5/6 positive) |
| Figure-eight | 8,442 | 2,062 | 504 | 144 | +0.001195 (4/4 positive) |
| Linear track | 12,003 | 916 | 12,003 | 916 | +0.000833 (1/1 positive) |

The last column includes every new event without trajectory screening. Only 11 animals contributed new windows and the linear additions came from a single rat. Restricting both matching arms to newly analyzed long windows yielded positive differences in 2/4 cheeseboard, 1/3 figure-eight and 1/1 linear animals.

**Screen.** In each of the five 70/30 splits we decoded position independently in every occupied training bin with a uniform spatial prior. The statistic is the squared norm of the time-position covariance divided by the product of time variance and total spatial variance, including posterior uncertainty. We permuted the occupied bins of A 199 times among their time points. At least six occupied bins and an upper rank of at most 0.05, including the observed ordering and counting ties against selection, defined a candidate. This is a screening criterion for a linear trend. Curved movement or a turn can miss it. A positive screen does not establish a replay event.

**Matching and aggregation.** Within session and split, maximum-cardinality pairing without replacement minimized squared normalized log distances. Larger-to-smaller ratios were bounded by 1.25 for duration and 1.5 for both spike count and occupied bins. Screening is split-specific. One ripple can qualify in one split and serve as a control in another. We retained zero-spike B rows. Each animal's arm score is the sum of conditional log-score differences divided by the sum of test spikes and ln(2). We averaged the animal contrasts equally. Each event-split contributes equally to the dimensionless projections. We used exact animal sign tests for the primary contrast, with a descriptive Holm adjustment across four tasks. No cross-task pair, split or repeated window serves as an independent replicate.

**Secondary scores.** The mobile diffusion control selected among 45, 60, 75, 90, 120 and 180 cm/√s using all other animals of the same task. The sign-blind control averages opposite mixing weights under the fixed-heading model. In the forecast tables, “symmetric” averages the advantage of correct over reversed source order with its counterpart after reversing both source and target. These forecast scores use a delay-dependent prior. Use the separate adjusted dot product when examining decay without that prior.

### Results and reproduction

- [Cohort coverage](coverage.csv), [primary comparison](primary.csv) and [scores without screening](unmatched.csv)
- [Whole-event comparisons](whole.csv) and [per-animal estimates](whole_animals.csv), including tighter matching, 12 cm excursion, short events, new events and a ten-candidate minimum
- [Early-only screening](early.csv) and [individual forecasts](early_animals.csv)
- [Duration bins](duration.csv), [adjusted slopes](slopes.csv), [fixed delays](lags.csv), [individual delay profiles](lag_animals.csv) and [exact spike-count overlap](overlap.csv)
- [Open-field scores](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49152861440), [external scores](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49152954303), [fixed delays](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49153365194) and [final verification](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49153947820)
- [Screen input hashes](inputs.json) and [fixed-delay input hashes](lag_inputs.json)

The first workflow is marked failed because its external preflight collected unrelated tests with missing dependencies. All 13 open-field partitions succeeded. The corrected external run completed all 25 animals using the same scoring code. The verification run reproduced 12 tables, verified all 52 input hashes and passed 160 tests. Local comparisons with earlier exports reproduced the 96 ms and fresh-heading scores on all 25,948 overlapping ripples within 2 × 10⁻¹² nats.

To repeat the experiment, dispatch the [screen](../../.github/workflows/trajectory-screen.yml) and [lag](../../.github/workflows/trajectory-lags.yml) workflows on the research branch. Pass the new screen ID in both screen fields of the [verification workflow](../../.github/workflows/trajectory-results.yml) and the lag ID in its third field. For local verification, extract the score artifacts under inputs and run the following commands.

```sh
python -m scripts.summarize_trajectory inputs summary
python -m scripts.summarize_lags inputs summary
python -m scripts.plot_trajectory summary
```
