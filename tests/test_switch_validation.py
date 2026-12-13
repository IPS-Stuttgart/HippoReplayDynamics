"""Probability normalization, event sampling and prior-posterior checks."""
import itertools

import numpy as np
from scipy.special import logsumexp

from scripts.switch_kernels import Kernels
from scripts.switch_validation import observation, order_control, predictive, sample_later, splits


def test_normalization_at_both_training_temperatures():
    rates = np.array([[2., 1.], [1., 8.]])
    k = Kernels([[0], [6]])
    train = observation(np.array([[1, 0], [0, 2]]), rates)["identity"]
    outcomes = [observation(np.array([v, w]), rates)["identity"]
                for v, w in itertools.product([[0, 1], [1, 0]], [[0, 2], [1, 1], [2, 0]])]
    for temp in (0.3, 1.):
        a = train / temp
        scores = k.score(np.stack([a] + [a + b for b in outcomes]))
        for z in scores.values():
            np.testing.assert_allclose(logsumexp(z[1:]) - z[0], 0., atol=1e-10)


def test_gain_invariance_and_silent_population():
    rates = np.arange(1, 31).reshape(10, 3)
    counts = np.arange(40).reshape(4, 10) % 3
    k = Kernels([[0], [6], [12]])
    np.testing.assert_allclose(observation(counts, rates)["identity"], observation(counts, rates * [3., 1., .1])["identity"])
    silent = counts.copy()
    silent[:, next(splits(10))[1]] = 0
    for r in predictive(k, rates, silent):
        if r["split"] == 0 and r["observation"] == "identity":
            assert abs(r["imm"]) < 1e-10 and abs(r["fixed"]) < 1e-10 and r["spikes"] == 0
    result = order_control(k, np.ones_like(rates), counts, 321)
    np.testing.assert_allclose(result["prior_switch"], result["posterior_switch"], atol=1e-10)


def test_stratification_disjointness_and_reproducibility():
    args = (np.arange(120), np.arange(120)[::-1], 10, 321)
    ids = np.asarray(sample_later(*args))
    np.testing.assert_array_equal(ids, sample_later(*args))
    assert np.min(ids) >= 20
    np.testing.assert_array_equal((119 - ids) // 10, np.arange(10))
    for a, b in splits(100):
        assert not set(a) & set(b) and len(a) == 70 and len(b) == 30
