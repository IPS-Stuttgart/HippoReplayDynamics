# Direction and switching in hippocampal replay

13 December 2026 · Exploratory analysis of held-out neuronal activity

**The most reproducible gain in the open field came from retaining a drift direction across an event.** Relative to drawing a fresh heading at every drift step, the gain was 0.0213 bits per held-out spike on a disjoint follow-up set. All eight sessions favored the persistent heading at both inference temperatures. Evidence for switches between regimes was more sensitive to the observation model and the choice of comparator.

## What the scores measure

Each row below compares two models chosen before scoring the relevant test cells. Both infer a path from population A and predict population B jointly over the whole event. The identity score conditions on the observed total in **each 4 ms bin separately in A and B**. A common scalar gain cancels within each population. Cell-specific gain changes, correlations and place-field uncertainty remain possible confounds. The companion Poisson analysis also uses population totals, with a fixed twofold rate scale.

Five deterministic 70/30 neuron splits per session use seeds 20260804 through 20260808. Only the inference likelihood is raised to the power 1/T. With fixed maps and model priors, the predictive log score is

$$
\log Z_M(L_A^{1/T} L_B)-\log Z_M(L_A^{1/T}).
$$

The held-out observation law is normalized at both temperatures. Each event contributes its mean paired log-score difference and mean test spike count across splits. Within an animal, divide the sum of differences by the sum of spike counts and by log(2). Then weight animals equally. Keep zero-spike splits. An event win means a positive split-mean log-score difference above 1e-9 nats. The event totals count distinct windows, never repeated cell splits.

These are predictions across cells within an observed event. They do not forecast future activity. The two temperatures address different inference choices. Report both. With four animals per dataset, even four positive signs give a minimum exact one-sided sign-test probability of 1/16 under independent fair signs. The comparisons are exploratory and share animals and splits.

## Open-field results

Pfeiffer/Foster contributed eight sessions from four rats. Maps used running data outside ripples at ≥5 cm/s, a 6 cm grid, two-bin Gaussian smoothing and the full spatial grid. We discarded the final partial time bin. Each session contributed its first 20 RUN ripples for continuity with the June analysis, 40 from the remaining events sampled by temporal rank, then 40 further disjoint events for the direction test. Session and event identifiers were checked across all three groups. These recordings had been analyzed previously. The follow-up uses fresh events relative to the switching comparison, with the same animals.

### First comparison on 320 later ripples

Differences are bits per held-out spike, with positive values favoring the first model. The last two columns refer to T = 1. An event majority and a positive average can differ when a few gains are large.

| Comparison | T = 1 | T = 0.3 | Positive rats | Event wins |
|---|---:|---:|---:|---:|
| IMM minus static location | +0.53070 | +0.39527 | 4/4 | 259 |
| IMM minus independent positions | +0.61509 | +0.49934 | 4/4 | 319 |
| IMM minus independent modes | +0.06790 | +0.06373 | 4/4 | 287 |
| IMM minus near-hold plus reset | +0.04789 | +0.04756 | 4/4 | 250 |
| IMM minus near-hold plus diffusion | +0.04436 | −0.15186 | 4/4 | 111 |
| IMM minus one mode per event | +0.01812 | −0.01771 | 4/4 | 91 |
| IMM minus diffusion | +0.03352 | −0.15256 | 4/4 | 100 |
| IMM minus exact sparse momentum | +0.00093 | −0.13113 | 3/4 | 164 |
| Switching drift minus IMM | +0.02584 | +0.02436 | 4/4 | 207 |
| Switching drift minus exact sparse momentum | +0.02678 | −0.10677 | 4/4 | 229 |

Changing the IMM from sharpened training inference (T = 0.3) to T = 1 improved its own identity predictions by **0.17945 bits/spike**, positive in every rat and 287/320 events. This effect is larger than the matched switching gains. The full Poisson comparison also favored the IMM over one mode per event at T = 1 (+0.02775), and favored switching drift over the IMM (+0.02712).

The standard IMM has near-hold, diffusion and uniform reset kernels. Its prior on the three modes is uniform, with self-transition probability exp(−0.004/0.060) and equal off-diagonals. Spatial SDs are 2 cm for near-hold and 60√0.004 cm for diffusion. Static location is strictly fixed. Independent positions redraw the location uniformly. Independent modes redraw the kernel uniformly while retaining its spatial transition. The event mixture integrates a single kernel for the whole event. Each two-kernel control substitutes near-hold for the removed kernel, preserving the remaining active mode's frequency and dwell prior. All prespecified models use geometric transition support independent of test spikes.

### Follow-up on 320 different ripples

Following the initial drift gain, we compared the same switching drift model with a control that averages the eight drift kernels before applying each drift transition. Both models use the same headings, speed of 8 m/s, diffusion scale, boundary normalization and switching prior. One model integrates a single latent compass heading over the entire event. The other redraws the heading for every drift step. The prior one-step mixture is identical. The speed was fixed for this benchmark and is not an estimated biological velocity.

| Switching drift minus comparator | T = 1 | T = 0.3 | T = 1 event wins |
|---|---:|---:|---:|
| Redrawn heading | +0.02132 | +0.01816 | 215 |
| Original IMM | +0.03119 | +0.02878 | 214 |
| Independent modes with a shared heading | +0.08901 | +0.08225 | 290 |
| One mode per event with a shared heading | +0.01631 | −0.02603 | 147 |
| Drift alone | +0.02737 | −0.15043 | 154 |
| Near-hold and drift without resets | +0.01947 | −0.15554 | 101 |
| Diffusion alone | +0.03673 | −0.15689 | 198 |

One event tied in each comparison. At T = 1 the gain over redrawn headings was +0.01207, +0.01134, +0.03165 and +0.03023 bits/spike by rat. All eight session means remained positive after removing the two largest event gains in each session, a post hoc influence check. A preferred heading in this model need not identify the animal's upcoming route or a neural switching mechanism. The specific advantage over redraws survives both temperatures, while the ranking against simpler movement models changes.

### Temporal order and switch probabilities

On every first-comparison ripple we shuffled complete population bins jointly 19 times, without selecting on winners. At T = 1 the IMM advantage over independent positions exceeded its shuffle mean in 317/320 events and averaged +22.92 nats/event above that mean. The advantage over independent modes exceeded its shuffle mean in only 116/320, with positive mean excess in two rats. This diagnostic uses all-cell likelihoods. The shuffles also change the burst envelope and cannot establish event-level significance.

For n bins and mode self-transition s, the posterior probability of any latent switch is 1 − s^(n−1) Z_fixed/Z_IMM. In the later group the mean moved from 92.1% under the prior to 86.5% under the posterior. Only 115/320 events increased switch probability. The first latent mode is included even though its initial position prior is shared across modes. Avoid interpreting a high posterior switch probability as evidence that most events require switching.

## Why the earlier momentum ranking changed

The [May scorer](https://github.com/IPS-Stuttgart/HippoReplayDynamics/blob/b125ec3a7575319384e8183b5ce89fc90ce93af2/src/hipporeplayimm/state_space.py#L367-L400) normalized both the initial prior and subsequent transitions on each bin's observation-selected 128 candidates. Its score cannot be interpreted as a likelihood under a common observation-independent prior. The historical IMM already used three first-order modes.

We rescored the same 480 events on prefixes ending at the largest common complete 12 ms multiple. Each event had identical spike totals in the 3 and 4 ms comparisons. We reused current maps and excluded historical end padding. This isolates scoring effects under aligned windows and does not reproduce every preprocessing choice in the 2,843-event draft.

| Settings | Momentum wins | IMM wins | Diffusion wins |
|---|---:|---:|---:|
| May scales, 3 ms, legacy candidate diagnostic | 271 | 16 | 148 |
| May scales, 3 ms, all reachable pairs with 4 SD support | 21 | 81 | 285 |
| June scales, 3 ms, gain 1, T = 1 | 139 | 55 | 206 |
| June scales, 4 ms, gain 1, T = 1 | 153 | 54 | 193 |
| June scales, 4 ms, gain 2, T = 1 | 153 | 70 | 177 |
| June scales, 4 ms, gain 2, T = 0.3 | 72 | 344 | 42 |

Static and independent-position wins fill the remaining events. The first two rows change candidate selection, normalization and support together. They cannot isolate a single numerical cause. The June momentum model uses noise 50 cm/√s, initial scale 45 cm/√s, velocity decay 0.93 and radius 3 SD. The May scales use 85, 85, 0.95 and 4 SD for the finite-support benchmark. Scores with all cells sharpened at T = 0.3 are sensitivity diagnostics. Use proper predictive scores for model claims.

## External check on hc-11

The native ripple catalogs were inaccessible. We used [DANDI 000044, release 0.261106.0236](https://dandiarchive.org/dandiset/000044/0.261106.0236) and detected POST-NREM population bursts using a disjoint random third of recording units. Population counts were smoothed at 15 ms SD. Above-mean runs of 100–500 ms required a peak at least three SD above the mean. Temporal rank sampling selected 320 of 12,742 candidates across eight sessions from four animals. Scoring used 11–57 remaining maze-qualified units per session, pooled-direction maps and linear or circular geometry. Of 1,600 splits, 222 had zero held-out spikes and were retained.

At T = 1 the IMM beat one mode per event (+0.05061 bits/spike) and independent modes (+0.01924) in all four rats. Its difference from near-hold plus resets was −0.00020, positive in two rats. The drift advantage over IMM was absent in the mean (−0.00024). We did not assess the redrawn-heading contrast in this dataset. These are independently detected sleep bursts. The changed cohort, detection procedure, geometry and neural coverage preclude attributing differences to sleep alone.

## Reproduction and audit

- [Open-field scores and shuffles](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49139087626)
- [Matched windows](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49139295750)
- [External recordings](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49139547106)
- [Held-out momentum](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49139547158)
- [Disjoint direction follow-up](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49139686447)
- [Aggregate verification](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49140327786)

Run `python -m scripts.summarize_switch inputs summary` after extracting the five analysis runs' artifacts into separate subfolders of `inputs`. To regenerate after artifacts expire, run the five workflows with the same settings, then supply the new run IDs to `switch-results.yml`. The PF workflows use the existing repository data action. No raw recordings are in this report.

[Held-out comparisons](heldout.csv) · [Animal estimates](heldout_by_animal.csv) · [Heading by session](heading_by_session.csv) · [Inference temperatures](inference_temperature.csv) · [Matched windows](matched_windows.csv) · [Order](order.csv) · [Order by animal](order_by_animal.csv) · [Input checksums](checks.json) · [Summary environment](summary_environment.txt)
