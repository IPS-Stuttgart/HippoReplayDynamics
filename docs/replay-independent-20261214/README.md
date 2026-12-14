# Independent validation in Frank-lab W-track recordings

14 December 2026

**The independent cohort gives descriptive support for a predictive benefit from heading memory, but it does not reproduce robust direct directional persistence or identify a 96 ms time constant.** We scored **1,872 events in 100 recording epochs from seven rats**, accounting for all nine animals with documented sorted cells. Memory improves conditional prediction in six rats and worsens it in Egypt. The four primary direction tests all have Holm-adjusted p = 1, and all four adjusted direction means become negative after removing each rat's strongest 1% of contributions.

![Individual rats and equal-rat means for direction and conditional prediction](independent.svg)

## Independent data and cohort accounting

We used the public recordings accompanying Denovellis et al., *Hippocampal replay of experience at real-world speeds* (eLife, 2021): [Dryad DOI 10.7272/Q61N7ZC3](https://doi.org/10.7272/Q61N7ZC3), downloaded from the [Zenodo mirror](https://zenodo.org/records/5587779). These animals were absent from the previous Pfeiffer/Foster, Huszar and Kleinman validation panels. This adds an independent biological cohort; repeated epochs and neuron splits remain nested within animals.

The authors' release contains ten rats. Nine have documented sorted-cell data. Remy has no documented sorted cells and was outside the declared cohort. We initially requested the six smallest eligible archives. Before calculating directional scores, the published duration counts showed poor coverage in Conley and Dudley, so we extended acquisition to all nine eligible animals. The [logged protocol](protocol.md) records that extension and the frozen analysis. This is a prospectively specified follow-up within an exploratory research project, not a registered confirmatory study.

| Rat | Cataloged events | Eligible duration | Scored epochs | Scored events |
|---|---:|---:|---:|---:|
| Bond | 5,579 | 799 | 22 | 717 |
| Chapati | 647 | 71 | 0 | 0 |
| Conley | 2,302 | 5 | 0 | 0 |
| Corriander | 2,274 | 164 | 9 | 164 |
| Dave | 1,432 | 180 | 15 | 180 |
| Dudley | 378 | 22 | 1 | 21 |
| Egypt | 2,682 | 196 | 6 | 79 |
| Frank | 5,751 | 357 | 23 | 300 |
| Government | 3,106 | 411 | 24 | 411 |
| **Total** | **24,151** | **2,205** | **100** | **1,872** |

The full catalog covers 140 epochs. The frozen eligibility rules exclude 327 long events in 23 epochs with fewer than five eligible CA1 units; all those epochs have enough running data. Another six long events are alone in their epochs and cannot supply the within-epoch different-event reference. Conley contributes five such singleton events. Chapati has only two to four eligible CA1 units in each of its four cataloged epochs. Egypt contributes 79 scored events and loses 117 through the cell-count criterion. Seven source events longer than one second are outside the duration range.

The [epoch table](coverage_sessions.csv) accounts for every epoch in the published catalog. Every declared animal has a completed processing record, including the two animals with no eligible scored events. The [coverage auditor](../../scripts/independent_coverage.py) rejects missing or failed processing, incomplete score tables, mismatched event identities and mismatched prepared-input hashes. Failed downloads cannot be silently counted as scientific exclusions.

## Direct directional persistence

We take the central 160 ms of each eligible ripple and decode five disjoint 32 ms windows. Each window starts independently. A delay of 32 ms compares adjacent windows; a delay of 64 ms leaves a 32 ms gap. We use five deterministic 70/30 neuron splits, compare both population directions, and average all corresponding window pairs. For each event, we subtract the corresponding product with every other eligible event in the same epoch, preserving the neuron split and window positions. Events receive equal weight within a rat, and rats receive equal weight in the reported mean.

The heading measure uses the time-antisymmetric part of the inferred heading vector. The reversible isotropic random walk measures posterior mean displacement and has no heading state. The independent-bin measure estimates a spatial trend without a motion transition. These estimators share rate maps and spikes, so they are complementary checks with correlated errors.

| Decoder | Delay | Adjusted mean | Positive rats | Two-sided sign p | Holm p, four tests |
|---|---:|---:|---:|---:|---:|
| Heading (dimensionless) | 32 ms | +4.52934e-07 | 3/7 | 1 | 1 |
| Heading (dimensionless) | 64 ms | +1.11743e-06 | 5/7 | 0.453125 | 1 |
| Random walk (cm²) | 32 ms | -5.26432e-05 | 3/7 | 1 | 1 |
| Random walk (cm²) | 64 ms | -0.000283118 | 5/7 | 0.453125 | 1 |

These observations do not replicate a consistent positive direction effect. The primary unadjusted tests are also unpersuasive: p = 1 at 32 ms and p = 0.453125 at 64 ms for both decoders. Thus the result is not explained merely by the multiple-testing resolution ceiling.

The four primary tests are the two motion-based decoders at 32 and 64 ms. They use two-sided exact animal sign tests with Holm correction across that family. These tests assess consistency of animal-effect signs, rather than whether the arithmetic mean equals zero. Seven contributing rats impose a minimum attainable Holm-adjusted value of 0.0625, even if every rat is positive on every contrast. Therefore this design cannot produce a conventional 0.05 family-level result using the frozen sign-test rule. We preserve the rule and report effect sizes, animal signs and support.

Separately, 9,999 synchronized window reversals assess the **raw** orientation product. Their one-sided tail areas condition on the observed recordings and assume exchangeable window orientations. They do not test the different-event-adjusted contrast and do not replace independent-animal inference. [All lag results](validation_lags.csv) include these diagnostics, session signs, leaving each rat out and removing each rat's strongest 1% of contributions. Influence checks preserve the original different-event references. [Individual rat estimates](validation_animals.csv) make the animal heterogeneity explicit.

**Information in these windows is sparse.** The 1,872 central windows contain 8,520 selected-CA1 spikes, with a median of three spikes per event. There are 358 events with no selected spikes and 510 with zero held-out spikes across all five splits. The equal-rat mean fraction of window pairs with nonzero vectors in both populations is 5.94%/5.83% for heading and only 0.401%/0.381% for the random walk at 32/64 ms. The latter is not a trajectory detection rate; it describes support for these specific cross-population window products. Zero-information pairs remain in the analysis. Poor support and seven animals limit what a failure to replicate can say about the absence of a biological effect. The independent-bin trend also gives negative mean adjusted products at both primary delays.

## Does a memory model improve held-out prediction?

This separate comparison predicts held-out cell identities conditional on the other cells and each population's spike count in every 4 ms bin. It uses the complete central 160 ms, rather than a pair of separately decoded windows. All settings share the frozen emission model, movement modes and nominal 8 m/s speed. The reference redraws heading every 4 ms. Alternatives retain heading with probability exp(-4 ms / tau), with tau = 24, 96 or 192 ms, otherwise redrawing uniformly; a redraw can select the previous heading again. The final alternative retains one heading throughout the 160 ms window. Hold and spatial-reset modes remain available under the fixed-heading setting.

| Heading setting | Gain over fresh headings (millibits/held-out spike) | Positive rats |
|---|---:|---:|
| 24 ms | +7.037 | 6/7 |
| 96 ms | +9.984 | 6/7 |
| 192 ms | +10.445 | 6/7 |
| Fixed throughout 160 ms | +10.708 | 6/7 |

One millibit is 0.001 bits. These are small conditional prediction gains, not classification accuracies.

For each animal we sum paired log-score differences across events and divide by its summed held-out spike count and ln(2). We then average these ratios equally across animals. Event scores and spike counts already average the five overlapping cell splits. The split-averaged denominator is not a count of additional independent spikes. All events are retained, including empty held-out populations, whose conditional log scores are zero. [Animal prediction profiles](validation_predictions.csv) and [cohort profiles](validation_scores.csv) contain the numerical estimates.

**The score profile supplies no distinct 96 ms optimum.** Fixed heading has the largest group mean and beats 96 ms in six of seven rats. Egypt favors fresh headings over every persistent setting: its 96 ms gain is −11.381 millibits/spike and fixed-heading gain is −14.051. The seven-animal mean includes this negative animal with full equal weight. The 96 ms model's group advantage over 192 ms is −0.461 millibits/spike and over fixed heading is −0.724. This result supports useful persistent structure for many of these recordings, while leaving its physiological interpretation unresolved.

A separately labeled **post hoc influence check** removes each rat's ceil(1% × event count) largest paired log-score gains, separately for each model, and recomputes both the retained numerator and spike denominator. Equal-rat gains then become +3.679, +6.057, +6.498 and +6.765 millibits/spike for 24, 96, 192 ms and fixed heading. The longer settings remain positive in six of seven rats; 24 ms remains positive in five. The removed sets differ by model and cannot be used as paired comparisons between memory settings. Dudley is fragile: its strongest event carries about 91% of its net 96 ms gain; removing one of its 21 events removes 4.8% of its events and leaves only 8.2 split-averaged held-out spikes. The [influence JSON](prediction_influence.json) retains the source hashes, removed event identities, numerators, denominators and event signs.

## What this validation can establish

The analysis transfers the previous external-cohort settings without tuning on these outcomes: occupied two-dimensional 6 cm grid, Gaussian rate-map smoothing with standard deviation two bins, running speed from 5 to 200 cm/s, and at least 20 running spikes per CA1 principal unit. Maps use running outside every cataloged ripple. An epoch needs at least five eligible units, 20 seconds of running and two eligible long ripples. Ripple durations must be between 160 ms and one second. All publication categories, including unclassified events, are eligible; we do not screen for a favorable decoded trajectory.

This is a test of the selected sorted-CA1 populations in the authors' published ripple catalog. The original paper used broader hippocampal multiunit recordings, including CA1, CA2 and CA3. Its catalog field `n_unique_spiking` counts active tetrodes, not sorted neurons: see the pinned [analysis code](https://github.com/Eden-Kramer-Lab/replay_trajectory_paper/blob/f2d2b3cc55968fe7d94d3109621b2772cdbb2c0a/src/analysis.py) and [region settings](https://github.com/Eden-Kramer-Lab/replay_trajectory_paper/blob/f2d2b3cc55968fe7d94d3109621b2772cdbb2c0a/src/parameters.py). Large published multiunit counts therefore do not imply dense activity in our selected sorted-CA1 cells.

The observed cross-dataset differences cannot be assigned uniquely to track geometry, behavioral state, event detection, cell sampling or spike budget. We also retained the earlier Euclidean transition kernels rather than introducing a track-graph model. The earlier conditional-prediction profiles used full event durations; the present profiles use fixed central 160 ms windows. Their absolute score gains are consequently not a duration-matched comparison. The direction comparison does use the same five-window construction as the earlier 160 ms rat analyses.

The source archives offer a closer task match for a future validation: **Government contains 32 documented open-field epochs**, 20 in OpenFieldA and 12 in OpenFieldB. They are outside the published W-track event catalog. Across all nine complete archive inventories, the only ripple-related filenames are two Bond `ripplescons` files associated with its W-track recordings. Government has no such archived event file. Evaluating its open-field recordings would therefore require a separately defined ripple catalog from the LFP. The [environment inventory](environment_inventory.json) records all task counts, Government's day/epoch identities and verified task-file hashes. These are 32 epochs from one rat, not 32 independent animals.

## Checks against the original data

Every source archive passed its published compressed-archive checksum and length check. Extracted MAT files have SHA256 fingerprints. The published event table is pinned to source commit `f2d2b3cc55968fe7d94d3109621b2772cdbb2c0a`, Git blob `5df3fa6968d5b65a2bc42fa84cdbbe9828214b8d`, and SHA256 `2bf249d9a9602dc032ce934cb07c59770a6b45f221e54a84176bd1793c1735a0`. The [provenance manifest](provenance.json) records every prepared input and source pin; the [summary input manifest](inputs.json) records the score exports.

An independent [clock and count audit](../../scripts/independent_clock_audit.py), which does not import the preparation or decoder helpers, directly rereads the Dudley and Dave source MAT files. All **137,640** cell-by-bin count entries across **201 events in 16 epochs** agree exactly with the prepared arrays. Original spike-to-camera indices also confirm the time coordinate. Positions reconstructed at published ripple times agree within 0.008 cm, and speeds within 0.009 cm/s. The sparse selected-cell spike counts are present in the raw data. The [full audit](clock_audit.json) separates selected sorted spikes, all CA1 spikes and the paper's broader multiunit counts.

All nine animals were then processed together in one [canonical GitHub Actions run](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49217556233), using source commit `c414f1aa7e023415d7aa22824dd45f39feac2117`. Reprocessing the seven animals completed earlier reproduces event identities and spike counts exactly; fitted-rate differences are at floating-point precision, at most 1.1e-14. The canonical exports are the sole inputs to the final tables.

The independent reproduction exposed a numerical tie issue in individual-animal window-reversal tails: an effectively zero observed product could differ from zero null draws by rounding alone. The summary now includes ties conservatively with absolute tolerance 1e-12 and relative tolerance 1e-10, at both animal and cohort levels. A regression test covers zero-information data and separately rounded nonzero products. This correction changes 21 individual-animal diagnostic tail values; all cohort lag results, primary animal tests, and prediction estimates remain unchanged.

The final [verification run](https://github.com/IPS-Stuttgart/HippoReplayDynamics/actions/runs/49221966067) **passed 29 tests and 8 subtests, all lint checks, reproduction of all six CSV tables, both input/provenance manifests, the prediction influence JSON and the raw clock/count audit**. It also checked the 139-file permanent input bundle against the canonical artifacts and completed a verified unpack round trip. The [verification environment](verification_environment.txt) records the exact package versions and the tested code commit.

## Reproduce the results

The permanent [processed-input bundle](processed_inputs.zip) includes the fitted maps, binwise counts, event and unit identities, per-event score exports, and QC records for all nine animals. Its [manifest](bundle.json) gives the originating run, code commit, file membership, sizes and SHA256 checksums. The ZIP is sufficient to regenerate the six cohort tables after temporary GitHub artifacts expire. Raw source MAT files remain in the public dataset and are required to repeat the independent clock audit or refit the maps.

From a checkout of this branch:

```sh
python -m pip install -e '.[dev]'
python -m scripts.independent_bundle unpack \
  --bundle docs/replay-independent-20261214 --out inputs
python -m scripts.independent_coverage \
  --inputs inputs --out reproduced --prepared-required \
  --animals Conley Dudley Corriander Bond Dave Chapati Frank Egypt Government
python -m scripts.independent_summary \
  --inputs inputs --out reproduced \
  --animals Conley Dudley Corriander Bond Dave Chapati Frank Egypt Government
python -m scripts.independent_influence \
  --inputs inputs --out reproduced/prediction_influence.json \
  --animals Conley Dudley Corriander Bond Dave Chapati Frank Egypt Government
python -m scripts.plot_independent reproduced
python -m scripts.independent_verify \
  docs/replay-independent-20261214 reproduced --skip-clock
```

The final command explicitly reports that the separate raw-MAT clock audit was not rerun. To recompute per-event scores from the bundled maps and counts, run `scripts.independent_run` for each `prepared-<Animal>` directory. To regenerate from raw data, [the canonical scoring workflow](../../.github/workflows/independent-validation.yml) records the nine source artifact runs and preparation/scoring commands. The [verification workflow](../../.github/workflows/independent-results.yml) redownloads the canonical inputs, verifies the permanent bundle including an unpack round trip, reproduces all summary tables, and repeats the raw-MAT audit using the two verified source archives. [Run provenance](runs.json) records the acquisition and validation runs.

## Data attribution

Denovellis, E. L., Gillespie, A. K., Coulter, M. E., Sosa, M., Chung, J. E., Eden, U. T., and Frank, L. M. (2021). *Hippocampal replay of experience at real-world speeds.* eLife 10:e64505. [DOI](https://doi.org/10.7554/eLife.64505). Dataset: [DOI 10.7272/Q61N7ZC3](https://doi.org/10.7272/Q61N7ZC3); the Zenodo release metadata specifies CC0-1.0.

The release also requests citation of Karlsson, M., Carr, M., and Frank, L. M. (2015), *Simultaneous extracellular recordings from hippocampal areas CA1 and CA3 (or MEC and CA1) from rats performing an alternation task in two W-shaped tracks that are geometrically identically but visually distinct.* CRCNS.org, [DOI 10.6080/K0NK3BZJ](https://doi.org/10.6080/K0NK3BZJ), for the older recordings reused in this release.
