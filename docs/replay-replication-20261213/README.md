# Does directional persistence generalize to new recordings?

13 December 2026 · Independent animals from three public datasets

**Retaining a heading helped predict spikes from held-out neurons in 21 of 25 animals compared with drawing a fresh heading every 4 ms.** The gain was much smaller than in the original open field. It also depended on the comparator. One fixed heading for the entire ripple beat 96 ms memory in 21 of 25 animals. We found no consistent evidence across tasks that the signed direction in the first half of a ripple persists into the second half.

![Animal-level gains of 96 ms heading memory against fresh headings, tuned diffusion and one fixed heading](replication.svg)

The middle row uses a diffusion scale chosen on the other animals in the same task, restricted to scales that allow a move on the grid. Each row sorts points independently. Vertical offsets separate observations. One millibit equals 0.001 bits.

## Primary test

We [recorded the protocol before external scoring](https://github.com/IPS-Stuttgart/HippoReplayDynamics/blob/8c9c03c928ccca7815c0ac3277b2f6cb73353190/docs/replay-replication-20261213/protocol.md). The [original open-field analysis](../replay-direction-20261213/README.md) informed the settings. The 96 ms model and its matched control use the same drift speed of 8 m/s and one-step prior. On each transition the model keeps its heading with probability exp(−4/96) and otherwise draws uniformly. The control draws uniformly every time. The score measures how well neurons in one group predict **which other neurons fired**, conditional on spike counts.

| Recording task | Scored sessions | Ripples | Median duration¹ | Positive animals | Mean gain in bits/spike | Sign test | Holm adjusted |
|---|---:|---:|---:|---:|---:|---:|---:|
| Cheeseboard | 42 | 5,638 | 28 ms | 8/8 | +0.000493 | 0.0078 | 0.0234 |
| Figure-eight | 65 | 6,380 | 32 ms | 7/11 | +0.000466 | 0.5488 | 0.5488 |
| Linear track | 132 | 11,087 | 244 ms | 6/6 | +0.005257 | 0.0313 | 0.0625 |

¹ Duration of complete 4 ms bins in the analyzed native ripple windows. Definitions differ across datasets. The original 2,843 Pfeiffer/Foster open-field ripples gave +0.023089 bits/spike in four rats. The mouse and rat effects here are about 2% and 23% of that gain, respectively. Task, duration, species and recording protocol all vary together.

The exact two-sided sign tests ask whether animal gains are equally likely to be positive or negative. We added Holm adjustment over the three primary tests when preparing the report. Only the cheeseboard result clears 0.05 after this adjustment. The tests use animals as independent units. Sessions, events and repeated neuron splits all contribute to the animal scores. Secondary analyses below are descriptive. Neither a winning model nor an animal sign test identifies the generating mechanism.

## Which explanations survive the controls?

Entries are **millibits per held-out spike**, followed by the number of animals with positive gains. Except where indicated, each result subtracts the reference in the left column from the 96 ms model.

| Contrast | Cheeseboard | Figure-eight | Linear track |
|---|---:|---:|---:|
| 96 ms minus fresh, after shuffling | −0.035 (4/8) | −0.148 (3/11) | +0.069 (3/6) |
| Original gain minus shuffled gain | +0.528 (7/8) | +0.614 (10/11) | +5.189 (6/6) |
| 96 ms minus original IMM diffusion, scale 60 | +0.031 (3/8) | +0.363 (7/11) | +5.252 (6/6) |
| 96 ms minus tuned diffusion with movement | −0.944 (1/8) | +0.415 (6/11) | +5.279 (6/6) |
| 96 ms minus one fixed heading | −0.111 (0/8) | −0.062 (3/11) | −1.319 (1/6) |
| One fixed heading minus sign-blind weights | +0.192 (4/8) | +0.161 (4/11) | −0.687 (2/6) |
| 96 ms minus fresh at 4 m/s | +0.223 (8/8) | +0.313 (8/11) | +2.845 (6/6) |

**Order matters for the predictive contrast.** A synchronized shuffle permuted bins with the same total population spike count within each ripple. It kept the spike-count envelope and within-bin coactivity, moving bins containing 43%, 40% and 84% of spikes respectively. The real gain exceeded the shuffled gain in 23 of 25 animals. One permutation per ripple is an aggregate diagnostic. It cannot give an event-level permutation p-value or distinguish straight paths from other temporal structure.

**The diffusion comparison is sensitive to spatial scale.** In this post hoc check, we selected the best random-walk scale by mean per-spike performance on all *other* animals in each task. We then evaluated that scale on the held-out animal. The mobile grid used 45, 60, 75, 90, 120 and 180 cm/√s. The larger grid also included 30. At 30, a three-standard-deviation cutoff spans 5.69 cm, shorter than the 6 cm grid spacing. This makes the random-walk mode stationary. The other two modes still allow near-hold and uniform reset. Including 30 led to gains of −1.643 (1/8), +0.415 (6/11) and +5.387 (6/6). Both grids gave the same qualitative conclusions.

**A long memory is compatible with the data.** At 24 ms, 96 ms, 192 ms and one fixed heading, the respective gains over fresh headings were 0.268, 0.493, 0.546 and 0.604 on the cheeseboard, 0.322, 0.466, 0.496 and 0.528 on the figure-eight, and 2.959, 5.257, 5.933 and 6.576 on the linear track. A fixed heading applies during drift. The model can still hold or reset its location. The single-heading sign control averages opposite heading weights while preserving the inferred spatial paths inside each component. Its mixed results caution against interpreting a gain over fresh headings as a uniquely signed signal.

## Does early direction predict later direction?

We inferred heading from one neuron group in the first half, then used those weights, attenuated by exp(−delay/96 ms), to predict the other group in the second half. Delay is the interval between half centers. Each half starts with independent position and movement mode. The two neuron groups exchange roles and the middle bin is unused for odd lengths. The first two rows give **millibits per late spike**. The last row is a dimensionless dot product.

| Diagnostic | Cheeseboard | Figure-eight | Linear track |
|---|---:|---:|---:|
| Early weights minus uniform | +0.150 (8/8) | +0.045 (11/11) | +0.266 (6/6) |
| Early weights minus weights from reversed early bins | +0.024 (5/8) | +0.044 (10/11) | +0.032 (4/6) |
| Time-sensitive agreement across halves, adjusted | −0.0000011 (4/8) | +0.0001134 (8/11) | +0.0000767 (3/6) |

The positive first row in all 25 animals needs a control for shared location. As a [counterexample](../../tests/test_replicate_summary.py), we gave both groups identical stationary evidence near a track endpoint in every bin. This yielded +0.024 nats for 96 ms versus redraw and +0.140 nats for early weights versus uniform despite the absence of any sequence. Reversing the bins left both scores unchanged. Finite boundaries and nonuniform spatial evidence can make some headings more likely even for static activity.

We added two tests after inspecting the initial scores. The first reversed the early bins alone. The second used only the part of each half's posterior mean heading vector that flips under time reversal, computed as half the difference between the forward and reversed vectors. We took cross-group dot products across halves and subtracted the mean for all distinct event pairs within each session and split. For subsets the reference uses the full session. We averaged events per animal, then animals equally. The figure-eight result is interesting but sensitive to mouse e15-13f1. Removing that mouse reduces the adjusted mean from 0.0001134 to 0.0000045. These magnitudes depend on how concentrated the posteriors are. A weak result can also reflect little directional information in brief halves.

## Duration and drug checks

- With at least 80 ms of complete bins, 213 cheeseboard ripples gave +0.001478 bits/spike (6/8 mice) and 360 figure-eight ripples gave +0.001251 (7/10). One figure-eight mouse had no such events. All 11,087 linear-track windows met the cutoff.
- Saline alone gave +0.003179 bits/spike (5/6 rats, 4,840 ripples in 63 sessions). The original gain exceeded the shuffled gain in 6/6. The main comparison includes both saline and CNO, with both control and experimental animals. No causal drug comparison is implied.
- Restricting the analysis changes which recordings contribute. These checks overlap the main comparison.

## Data and reproducibility

We used [Huszár et al. cheeseboard](https://doi.org/10.48324/dandi.001880/0.261007.1849), [Huszár et al. figure-eight](https://doi.org/10.48324/dandi.000552/0.230630.2304) and [Kleinman and Foster Experiment 1](https://github.com/mattrkleinman/KleinmanFoster_2025_eLife/tree/f06c9b06ed51210ba25ab5a81b4787f595fa2ce6) recordings. The two mouse cohorts use distinct animals from the same lab. The cheeseboard analysis uses on-maze CA1 pyramidal cells. The figure-eight files lack cell-type labels, so we use sorted units from those CA1 recordings during the first tracked alternation period. The visited grid approximates the maze without explicit walls. On the linear track we use the released ripple windows without selecting for replay. The [protocol](protocol.md) gives selection and model details. The [NWB manifest](../../scripts/replication_nwb.json) includes asset hashes. The [linear-track manifest](../../scripts/replication_kf_sessions.txt) identifies all source sessions.

Of 242 candidate sessions, three linear-track sessions had fewer than five eligible cells. The [first run](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49149336694) also detected a 2.93 ms backward camera timestamp near the stationary end of two Exp_1 sessions, 20181001_run and 20181022_run. We dropped one tracking sample in each, preserved spike and event times, and reran all animals. The 22,705 events common to both runs retained all original scores within 2 × 10⁻¹³ nats. All reported scores use the complete rerun.

Rate maps use running outside ripple windows. We capped sampling at 200 ripples per session and retained windows with zero test spikes. Each event score averages five deterministic 70/30 neuron splits. Within each animal, we sum paired differences in conditional log evidence and divide by the corresponding sum of test spikes and ln(2). We then average animals equally within each task. The late scores use their own late-spike denominator.

- [Primary effects and sign tests](primary.csv), [all contrasts](contrasts.csv), [per-animal values](by_animal.csv), [session eligibility](sessions.csv), [coverage](coverage.csv) and [input SHA-256 hashes](checks.json)
- [Scoring run](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49149688404), [time-reversal run](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49150106081) and [verification](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49150632322)
- Rerun the [scoring](../../.github/workflows/replicate-external.yml) and [time-reversal](../../.github/workflows/replicate-order.yml) workflows and pass both IDs to the [summary workflow](../../.github/workflows/replicate-results.yml). Alternatively extract the two sets of artifacts into inputs/repeat and inputs/order and run the commands below. GitHub artifacts expire. The tables, analysis code and source manifests are retained in the repository.

```sh
python -m scripts.summarize_replication inputs summary
python -m scripts.plot_replication summary
```
