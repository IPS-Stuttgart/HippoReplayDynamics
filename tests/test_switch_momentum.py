"""Independent checks of the fixed-step finite-radius momentum scorer."""

from itertools import product

import numpy as np

from scripts.switch_momentum import Momentum


def _brute_force(y, centers, dt, sigma, initial, decay, radius):
    def row(mean, scale):
        distance = np.linalg.norm(centers - mean, axis=1)
        weights = np.where(distance <= radius * scale, np.exp(-0.5 * (distance / scale)**2), 0.)
        if not weights.any():
            weights[distance.argmin()] = 1.
        return weights / weights.sum()

    total = 0.
    for path in product(range(len(centers)), repeat=len(y)):
        value = np.exp(y[0, path[0]]) / len(centers)
        for t in range(1, len(y)):
            mean = centers[path[t-1]]
            if t > 1:
                mean = mean + decay * (mean - centers[path[t-2]])
            transition = row(mean, (initial if t == 1 else sigma) * np.sqrt(dt))
            value *= transition[path[t]] * np.exp(y[t, path[t]])
        total += value
    return np.log(total)


def test_momentum_matches_enumerated_paths_and_normalizes():
    centers = np.array([[0., 0.], [6., 0.], [12., 0.], [18., 0.]])
    model = Momentum(centers)
    y = np.random.default_rng(7).normal(size=(2, 5, len(centers)))
    for t in [1, 2, 5]:
        reference = [_brute_force(z[:t], centers, .004, 50., 45., .93, 3.) for z in y]
        np.testing.assert_allclose(model.score(y[:, :t]), reference, rtol=0, atol=1e-11)
    np.testing.assert_allclose(model.score(np.zeros((2, 48, len(centers)))), 0., rtol=0, atol=1e-11)


def test_momentum_does_not_lose_conflicting_finite_paths():
    # Only same-location steps are permitted on this spatial grid.
    model = Momentum([0., 100.])
    y = np.array([[[0., -1300.], [-1300., 0.], [0., -1300.]]])
    np.testing.assert_allclose(model.score(y), [-1300. - np.log(2.)], atol=1e-10)


def test_momentum_matches_package_exact_sparse():
    from hipporeplayimm.encoding import LogEmissionTensor
    from hipporeplayimm.sorted_spike_state_space import SortedSpikeStateSpaceReplayModel
    from hipporeplayimm.state_space import StateSpaceDecoderConfig

    centers = np.indices((4, 3)).reshape(2, -1).T * 6.
    y = np.random.default_rng(123).normal(size=(2, 14, len(centers))) - 100.
    for dt, sigma, initial, decay, radius in [(.004, 50., 45., .93, 3.), (.003, 85., 85., .95, 4.)]:
        model = Momentum(centers, dt, sigma=sigma, initial=initial, decay=decay, radius=radius)
        config = StateSpaceDecoderConfig(
            mode="momentum-exact-sparse",
            momentum_initial_sigma_cm_sqrt_s=initial,
            momentum_sigma_cm_sqrt_s=sigma,
            momentum_velocity_decay=decay,
            max_step_sigma=radius,
        )
        reference = SortedSpikeStateSpaceReplayModel(mode=config.mode, config=config)
        expected = []
        for z in y:
            emissions = LogEmissionTensor(
                log_likelihood=z, spike_counts=np.zeros((len(z), 1), int),
                times=np.arange(len(z)) * dt, dt=dt, cell_ids=np.array([1]), n_spikes=0,
                transition_durations=np.full(len(z) - 1, dt),
            )
            expected.append(reference.score(emissions, centers, return_trajectory=False).log_likelihood)
        np.testing.assert_allclose(model.score(y), expected, rtol=0, atol=1e-10)
