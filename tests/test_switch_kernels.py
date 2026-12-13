"""Independent finite path enumeration and edge checks for switching evidence."""

from itertools import product
import unittest

import numpy as np
from scipy.special import logsumexp

from scripts.switch_kernels import DRIFT_CONTROLS, Kernels, MODELS


def _dense_walk(centers, sigma, displacement=0.0, period=None):
    delta = centers[:, None] - centers[None, :] - displacement
    if period is not None:
        delta = (delta + period / 2) % period - period / 2
    distance = np.linalg.norm(delta, axis=-1)
    kernel = np.where(distance <= 3 * sigma, np.exp(-0.5 * (distance / sigma) ** 2), 0.0)
    return kernel / kernel.sum(axis=0)


def _enumerate(steps, observation, s):
    """Direct product over every latent path, with no forward recursion."""
    nt, n = observation.shape
    nm = len(steps)
    z = 0.0
    for modes in product(range(nm), repeat=nt):
        p = 1.0 / (nm * n)
        for a, b in zip(modes[:-1], modes[1:], strict=True):
            p *= s if a == b else (1 - s) / (nm - 1)
        for path in product(range(n), repeat=nt):
            prob = p * observation[0, path[0]]
            for i in range(1, nt):
                prob *= observation[i, path[i]] * steps[modes[i]][path[i], path[i - 1]]
            z += prob
    return z


def _reference(points, observation, period=None):
    n = len(points)
    s = np.exp(-0.004 / 0.060)
    hold = _dense_walk(points, 2.0, period=period)
    diff = _dense_walk(points, 60 * np.sqrt(0.004), period=period)
    jump = np.full((n, n), 1 / n)
    base = [hold, diff, jump]
    if points.shape[1] == 1:
        shifts = [np.array([3.2]), np.array([-3.2])]
    else:
        shifts = [np.array([x, y]) * (3.2 / np.hypot(x, y)) for x, y in product((-1, 0, 1), repeat=2) if x or y]
    drift = [_dense_walk(points, 60 * np.sqrt(0.004), shift, period) for shift in shifts]
    return {
        "imm": _enumerate(base, observation, s),
        "fixed": _enumerate(base, observation, 1.0),
        "iid": _enumerate(base, observation, 1 / 3),
        "hold_jump": _enumerate([hold, hold, jump], observation, s),
        "hold_diff": _enumerate([hold, diff, hold], observation, s),
        "drift": np.mean([_enumerate([hold, kernel, jump], observation, s) for kernel in drift]),
        "drift_redraw": _enumerate([hold, np.mean(drift, axis=0), jump], observation, s),
        "drift_fixed": np.mean([_enumerate([hold, kernel, jump], observation, 1.0) for kernel in drift]),
        "drift_iid": np.mean([_enumerate([hold, kernel, jump], observation, 1 / 3) for kernel in drift]),
        "drift_alone": np.mean([_enumerate([kernel], observation, 1.0) for kernel in drift]),
        "drift_nojump": np.mean([_enumerate([hold, kernel, hold], observation, s) for kernel in drift]),
        "static": _enumerate([np.eye(n)], observation, 1.0),
        "diffusion": _enumerate([diff], observation, 1.0),
        "fragmented": _enumerate([jump], observation, 1.0),
    }


class TestSwitchKernels(unittest.TestCase):
    def test_exact_batch_vs_all_paths(self):
        grids = [
            (np.array([[0.0], [6.0], [12.0]]), None),
            (np.array([[0.0], [6.0], [12.0]]), 18.0),
            (np.array([[0.0, 0.0], [6.0, 0.0], [6.0, 6.0]]), None),
        ]
        obs = np.random.default_rng(15).uniform(0.02, 1.0, (2, 3, 3))
        for points, period in grids:
            k = Kernels(points, period=period)
            scores = k.score(np.log(obs))
            self.assertEqual(set(scores), set(MODELS))
            scores.update(k.score(np.log(obs), DRIFT_CONTROLS))
            for row, observation in enumerate(obs):
                expected = _reference(points, observation, period)
                for name, z in expected.items():
                    self.assertAlmostEqual(scores[name][row], np.log(z), places=12, msg=name)

    def test_heading_persistence_requires_multiple_steps(self):
        k = Kernels(np.arange(6)[:, None] * 6.0)
        ll = np.full((1, 5, 6), -50.0)
        ll[0, np.arange(5), np.arange(5)] = 0.0
        names = ("drift",) + DRIFT_CONTROLS
        single = k.score(ll[:, :2], names)
        for name in ("drift_fixed", "drift_iid", "drift_redraw"):
            np.testing.assert_allclose(single[name], single["drift"], atol=1e-12)
        scores = k.score(ll, names)
        self.assertGreater(scores["drift"][0], scores["drift_redraw"][0])
        for name in DRIFT_CONTROLS:
            solo = k.score(ll, (name,))
            self.assertEqual(set(solo), {name})
            np.testing.assert_allclose(solo[name], scores[name])

    def test_switch_prior_and_single_bin(self):
        k = Kernels(np.arange(6)[:, None] * 6.0)
        self.assertAlmostEqual(k.s, np.exp(-0.004 / 0.060))
        np.testing.assert_allclose(k.hold.sum(axis=0), np.ones((1, 6)))
        ll = np.array([[[1.0, 0.0, 1.0, -1.0, 2.0, -3.0]]])
        for result in k.score(ll).values():
            self.assertAlmostEqual(result[0], logsumexp(ll) - np.log(6))
        for result in k.score(np.zeros((3, 25, 6))).values():
            np.testing.assert_allclose(result, 0.0, atol=1e-12)

    def test_extreme_emissions_and_impossible_rows(self):
        k = Kernels(np.array([[0], [30]]))
        ll = np.array([[[0.0, -1001.0], [-1000.0, 0.0]], [[0.0, 0.0], [-np.inf, -np.inf]]])
        scores = k.score(ll)
        for name, score in scores.items():
            self.assertTrue(np.isneginf(score[1]), name)
            self.assertTrue(np.isfinite(score[0]), name)
        for name in ("hold_diff", "diffusion", "static"):
            self.assertAlmostEqual(scores[name][0], np.logaddexp(-1001, -1000) - np.log(2))

    def test_selective_models_and_validation(self):
        k = Kernels(np.array([[0.0], [6.0]]))
        ll = np.array([[[0, -5], [-8, 0], [0, -9]]])
        partial = k.score(ll, ("imm", "fixed"))
        self.assertEqual(set(partial), {"imm", "fixed"})
        self.assertGreaterEqual(partial["imm"][0], 2 * np.log(k.s) + partial["fixed"][0])
        with self.assertRaises(ValueError):
            k.score(ll, ("unknown",))
        with self.assertRaises(ValueError):
            k.score(np.empty((2, 0, 2)))
        with self.assertRaises(ValueError):
            Kernels(np.zeros((2, 2)), period=10)


if __name__ == "__main__":
    unittest.main()
