# How long does decoded replay direction persist?

13 December 2026 · Follow-up in the same 29 animals

**Direction carries across short delays in these open-field recordings.** Separate groups of neurons show agreement across disjoint windows with centers 32 and 64 ms apart. This holds with a heading decoder and a random walk that has no heading state. The external cohorts provide weaker and inconsistent evidence. The open-field scores favor finite memory across a broad range. They give little reason to identify 96 ms as a biological time constant.

![Directional agreement by decoder, simulation sensitivity, speed sensitivity and recovery of a known heading setting](timescale.svg)

The [analysis plan](https://github.com/IPS-Stuttgart/HippoReplayDynamics/blob/cb2d2498a57370e598ce804b61bfb33f10d5d074/docs/replay-timescale-20261213/protocol.md) was recorded before these runs, after the [initial directional results](../replay-direction-20261213/README.md) and [first lag analyses](../replay-trajectory-20261213/README.md). The repeated independent-bin calibration and the random-walk check were added after seeing the first sensitivity results. All comparisons are exploratory. No new animals were added.

## Does direction carry across windows?

We split the central 160 ms of 1,545 open-field and 11,057 linear-track rat ripples into five disjoint windows of 32 ms. Each window starts a new decode. The lag is the difference between window centers, so 32 ms means adjacent windows and 64 ms leaves a 32 ms gap. In each of five cell splits we compare the direction in one group to the other group's direction in a different window. We average both directions of transfer and every eligible pair. We subtract the corresponding average over different events from the same session with the same population split and window positions. Events receive equal weight within a rat, then rats receive equal weight. A positive value means more agreement within an event.

Three ways of measuring the direction use the same held-out groups and the same windows.

- **Heading.** Take half the difference of the estimated heading vectors under forward and reversed time order. Direction is fixed only inside the local window. No memory parameter connects windows.
- **Random walk.** Fit a zero-drift Gaussian walk at 60 cm/√s with the stationary spatial prior on the bounded grid. Use the posterior mean displacement from first to last occupied bin. Reversibility lets the same filter estimate both endpoints. There is no heading state. This approach shares the fitted rate maps and within-window position continuity with the first decoder.
- **Independent bins.** Infer position separately in each occupied 4 ms bin with a uniform prior. Use the time-position covariance vector normalized by time variance and total spatial variance, including posterior uncertainty. This estimate uses no motion transition. Both position methods return zero for fewer than two occupied bins.

### Open field

| Decoder | 32 ms | 64 ms | 96 ms | 128 ms |
|---|---:|---:|---:|---:|
| Heading × 1,000 | +2.130 (4/4) | +0.875 (4/4) | +0.546 (4/4) | +0.062 (3/4) |
| Random walk, cm² | +1.080 (4/4) | +0.469 (4/4) | +0.308 (3/4) | +0.053 (4/4) |
| Independent bins × 1,000 | +0.049 (1/4) | −0.064 (3/4) | −0.120 (2/4) | −0.593 (2/4) |

Values are adjusted means, with positive animals in parentheses. The three statistics have different units and scales. Compare signs and changes within a row. The dots in panels A–C are rats and the diamonds are means.

**Influence and null tests.** Both the heading and random-walk measures were positive in all eight sessions at 32 and 64 ms. For both measures, dropping each rat's largest 1% of contributions at each lag left all four rats positive at 32 and 64 ms, three at 96 ms and none at 128 ms. Trimming the top and bottom 10% of the heading contributions also left all four positive at the two short delays. These checks retain the original different-event baselines. For the heading measure Rat 1 accounted for about 69% of the summed adjusted 32 ms effect. Even with that animal removed the mean was +0.000891 at 32 ms and +0.000334 at 64 ms. The earlier exact spike-count matching retained positive results for 4/4 at both delays, falling to 2/4 at 96 ms.

For a separate order check we randomly reversed whole 32 ms windows independently within each event. Both populations and all splits share each reversal, which changes only the sign of the corresponding heading vector. We used 9,999 draws for the **raw** cross-window product. The one-sided tail after Holm adjustment over four lags and two tasks was 0.0008 at each of 32, 64 and 96 ms in the open field, and 0.5444 at 128 ms. Reversing a window preserves coactivity and the strength of the heading vector but also disrupts position continuity and reverses local spike-count timing. This tests whether relative orientations are exchangeable within these recordings. Across animals, four positive rats give a two-sided exact sign p of 0.125. Session and ripple counts cannot replace independent rats.

### External recordings

On the linear track, mean adjusted heading agreement × 1,000 was +0.0050 at 32 ms and −0.00012 at 64 ms. Removing Exp_3 changed the sign of the first result. None of the four order checks survived adjustment. Random-walk displacement was positive in 3/6 and 2/6 animals respectively. Independent-bin trends were positive in 5/6 and 2/6. In only 16% and 15% of the underlying window pairs did both neuronal groups supply a nonzero trend, versus 62% and 59% in the open field. Differences in event detection, cells, spike counts and geometry remain confounded across cohorts.

The independent-bin check also covered all 32,509 eligible events, including the two mouse cohorts. Requiring at least three 32 ms windows and a different-event match in the same session and window-count group left just 141 cheeseboard and 190 figure-eight events. At 32 and 64 ms the adjusted means had opposite signs in both tasks. With three 16 ms windows, adjacent-window results were positive in 4/8 and 4/11 mice. We see no consistent external replication of the lag curve. The [complete table](trend_summary.csv) distinguishes a common set of events across lags from all available events at each lag.

### How sensitive is the independent-bin check?

The independent-bin method detects same-window agreement in all four open-field animals. Its failure to give consistent delayed agreement has limited force. We simulated **32 complete repeats per generator** on the smaller matched budgets described below, measuring the raw trend in both the true paths and the simulated spikes. In every pairwise comparison, the mean true-path trend with 96 ms heading memory exceeded that with fresh headings at both 32 and 64 ms in both rat tasks. The decoded open-field trend ranked the two settings correctly in just 64% and 50% of comparisons. On the track the corresponding fractions were 36% and 35%. These are descriptive separation measures from 32 repeats per condition. Comparisons share draws.

Even with true 96 ms memory, the decoded open-field mean at 32 ms was positive in only 4/32 repeats. A sign near zero or below zero can arise despite true continuity. Panel D shows each repeat and its group mean (horizontal bar). These simulations use selected events and fewer splits, so they do not measure the full recording panel's detection probability.

The random-walk statistic offers a second check on simulation realism. At 32 ms in the same 640 open-field events its adjusted mean was +1.079 cm² for real data, −0.067 for diffusion, −0.099 for fresh headings, +0.042 for 96 ms and +0.106 for fixed headings. At 64 ms even the simulated 96 ms and fixed means were negative. Simply changing heading memory in these simulations did not reproduce the magnitude in the recordings. The simulations cannot tell us which mechanism accounts for the discrepancy.

## Is a 96 ms memory identifiable?

We compared the conditional log scores for held-out spike identities given the other cells and each population's binwise spike count. A fresh heading is drawn every 4 ms. A fixed heading persists through the whole ripple, while hold, drift and spatial reset modes can still switch. At intermediate settings the probability of retaining the latent heading at each step is exp(−4 ms / τ), otherwise it is redrawn uniformly. This parameter describes a model state. Actual movement also depends on mode switches, noise, boundaries and resets.

| Heading setting | Open field | Cheeseboard | Figure-eight | Linear track |
|---|---:|---:|---:|---:|
| 24 ms | 0.019186 | 0.000268 | 0.000322 | 0.002959 |
| 48 ms | 0.022044 | — | — | — |
| 96 ms | 0.023089 | 0.000493 | 0.000466 | 0.005257 |
| 192 ms | 0.023002 | 0.000546 | 0.000496 | 0.005933 |
| Fixed | 0.017204 | 0.000604 | 0.000528 | 0.006576 |

These are bits per held-out spike gained over fresh headings at 8 m/s. We used all 2,843 open-field ripples and the original [external replication](../replay-replication-20261213/README.md) sample of 23,105 ripples with up to 200 per session, where all required scores were available. Each animal's numerator is its total log-score difference across all events and splits. Its denominator is its total held-out spikes times ln(2). We average these gains equally over animals.

- **Open field.** The 96 ms model beat a fixed heading in 4/4 rats. Its advantage over 192 ms was only +0.000087 bits/spike (3/4, two-sided sign p = 0.625). Excluding the original 438-event scale panel gave +0.000088. Training on the other rats selected 96 ms three times and 192 ms once. Choosing separately within four duration bands between 120 and 499 ms added only 0.000025 bits/spike over one choice per training fold.
- **Other tasks.** Every one of the 25 external folds chose a fixed heading using the other animals of the same task. This beat 96 ms in 21/25 held-out animals. Short mouse events offer little opportunity to identify a change. The linear-track folds chose a fixed heading in all 24 animal-by-duration combinations too.
- **Speed.** On the original 438 events we crossed three nominal speeds with nine memory settings. Using a common fresh-heading baseline at 8 m/s, the best settings at 4, 8 and 12 m/s were respectively 384, 128 and 96 ms. The 8 m/s curve at 96, 128 and 192 ms gave 0.025508, 0.025604 and 0.025485 bits/spike. Every leave-one-rat-out fit selected 8 m/s and 128 ms. Compared with 8 m/s and 96 ms this helped only 2/4 test rats. Treat the selected point as a tuning choice on an already examined subset.

### Known-truth recovery

We sampled 80 long events per open-field session and up to 12 per linear-track session, evenly spaced by event index. The 640 open-field ripples contributed their first two neuron splits, the 1,571 track ripples their first split. Each generated path used the fitted maps and the recorded spike budget in each population in every 4 ms bin of the central 160 ms. We sampled cell identities conditional on those counts. Each split has an independent simulated path. We scored one realization per budget and generator against six heading models, including fresh and fixed. The additional stationary-location and diffusion generators are checks outside the six choices. Their forced heading choice has no true label.

When 96 ms was the generating value, 2/4 open-field and 1/6 track rats individually selected it. The group winner was 96 ms in the open field and fixed on the track. With 192 ms as truth, exactly 1/4 and 1/6 recovered it. The two extremes were easier to recognize (3/4 and 5/6 for each extreme). These counts summarize a single matched simulation experiment and are distinct from the 32 repeats for independent-bin trends.

**Mismatch in magnitude.** On the matched open-field sample, the raw 32 ms heading dot product was 0.00224 in the recordings and 0.000196 under simulated 96 ms memory. Even the largest simulated group mean across the eight generators was 0.000649. The real 96 ms model's gain over fresh headings was 0.02484 bits/spike, compared with 0.00447 when the 96 ms model generated the data. These differences caution against reading physiology from the best score. They are descriptive comparisons of means from one simulation panel per generator.

## Evidence and reproduction

- [Order checks](orders.csv) and [individual heading results](orders_animals.csv)
- [Random-walk estimates](walk.csv) and [individual displacement results](walk_animals.csv). The row group labelled “all” uses all eligible 160 ms windows and five splits. “Real” uses the smaller simulation sample.
- [Independent-bin results](trend_summary.csv), [animal estimates](trend_animals.csv), [calibration](trend_calibration.csv) and [individual simulation repeats](trend_panels.csv)
- [Memory profiles](profile_summary.csv), [held-out animals](profile_animals.csv) and [duration adaptation](profile_adaptation.csv)
- [Speed sweep](speed.csv), [animal estimates](speed_animals.csv) and [choices on other animals](speed_choices.csv)
- [Recovery](recovery.csv), [individual recovery results](recovery_animals.csv), [input hashes](checks.json) and [trend hashes](trend_inputs.json)

GitHub Actions ran the [order and recovery](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49171953308), [independent-bin and speed](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49172005436), [repeated calibration](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49172756290) and [random-walk](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49173233060) experiments.

The [verification run](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49173638846) passed 187 tests and lint checks, reproduced all 16 committed CSV tables within tolerance and matched both input hash files.

The [verification workflow](../../.github/workflows/persistence-results.yml) specifies the nine source run IDs and the directories where their artifacts are extracted. Its inputs include the five earlier runs for heading scores, external predictions and lag checks. The profile analysis verifies those earlier prediction files against the existing direction and replication manifests. The order analysis reproduces the earlier per-event means at all five lags. Speed checks compare identical events and overlapping models at 8 m/s. The recovery and calibration checks match spike budgets, event IDs and cell splits across conditions.

To reproduce the tables from extracted artifacts, preserve per-artifact subdirectories under the corresponding input folders and run these commands from the repository root.

```sh
python -m scripts.persistence_profile inputs summary
python -m scripts.persistence_trend_summary inputs summary
python -m scripts.summarize_persistence inputs summary
python -m scripts.plot_persistence summary
```

New scoring runs can use the [recovery](../../.github/workflows/persistence-recovery.yml), [trend and speed](../../.github/workflows/persistence-trends.yml), [calibration](../../.github/workflows/persistence-power.yml) and [displacement](../../.github/workflows/persistence-walk.yml) workflows with the same data access as the original analyses. New artifacts must be downloaded before they expire. The summary tables, figure and source code are stored in this branch.
