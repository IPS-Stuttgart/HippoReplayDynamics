"""Check the sparse recursion against a dense full-state transition matrix."""

from itertools import product
import unittest

import numpy as np

from scripts.heading_memory import memory_score
from scripts.switch_kernels import Kernels


def _dense(k, obs, rule, turns="uniform"):
    h = len(k.drift)
    states = list(product(range(3), range(h), range(k.n)))
    transition = np.empty((len(states), len(states)))
    for i, (m, a, x) in enumerate(states):
        for j, (r, b, y) in enumerate(states):
            p_mode = k.s if m == r else (1 - k.s) / 2
            if rule == "episode":
                retain = float(not (r == 1 and m != 1))
            elif rule == "reset":
                retain = float(r != 2)
            else:
                retain = rule
            p_angle = retain * (a == b) + (1 - retain) / h
            if turns == "reverse":
                p_angle = (1 + retain)/2*(a == b) + (1-retain)/2*((b-a)%h == h//2)
            elif turns == "neighbor":
                turn_rate = (1-retain)/(1-np.cos(2*np.pi/h))
                p_angle = (1-turn_rate)*(a == b) + turn_rate/2*((b-a)%h in (1, h-1))
            p_location = (k.hold[y, x], k.drift[b][y, x], 1.0 / k.n)[r]
            transition[i, j] = p_mode * p_angle * p_location
    np.testing.assert_allclose(transition.sum(axis=1), 1.0)
    cells = [x for _, _, x in states]
    alpha = obs[0, cells] / len(states)
    for row in obs[1:]:
        alpha = (alpha @ transition) * row[cells]
    return np.log(alpha.sum())


class TestHeadingMemory(unittest.TestCase):
    def test_joint_transition(self):
        k = Kernels(np.arange(4)[:, None] * 6.0, dt=0.021)
        obs = np.random.default_rng(23).uniform(0.01, 1, (2, 9, 4))
        for rule in (0.0, 0.37, 1.0, "reset", "episode"):
            actual = memory_score(k, np.log(obs), rule)
            expected = [_dense(k, row, rule) for row in obs]
            np.testing.assert_allclose(actual, expected, atol=1e-12, rtol=0)

    def test_turn_laws(self):
        k = Kernels(np.array([[0., 0.], [0., 6.], [6., 0.]]))
        obs = np.random.default_rng(70).uniform(0.01, 1, (2, 10, 3))
        for law in ("reverse", "neighbor"):
            scores = memory_score(k, np.log(obs), .94, turns=law)
            np.testing.assert_allclose(scores, [_dense(k, x, .94, law) for x in obs], atol=1e-12)
        with self.assertRaises(ValueError):
            memory_score(k, np.log(obs), 0.5, turns="neighbor")

    def test_endpoints(self):
        k = Kernels(np.array(list(product(range(4), repeat=2))) * 6.0)
        ll = np.random.default_rng(97).normal(size=(3, 20, k.n))
        scores = k.score(ll, ("drift", "drift_redraw"))
        for p, name in ((0.0, "drift_redraw"), (1.0, "drift")):
            np.testing.assert_allclose(memory_score(k, ll, p), scores[name], atol=1e-12, rtol=0)
        for rule in (0.0, 0.87, 1.0, "reset", "episode"):
            z = memory_score(k, ll[:, :2], rule)
            np.testing.assert_allclose(z, k.score(ll[:, :2], ("drift",))["drift"], atol=1e-12, rtol=0)

    def test_scale_and_support(self):
        k = Kernels(np.array([[0.0], [100.0]]))
        ll = np.array([[[0.0, -900.0], [-900.0, 0.0]], [[0.0, 0.0], [-np.inf, -np.inf]]])
        z = memory_score(k, ll, "episode")
        self.assertTrue(np.isfinite(z[0]))
        self.assertTrue(np.isneginf(z[1]))
        for rule in (0.27, "reset", "episode"):
            np.testing.assert_allclose(memory_score(k, np.zeros((3, 39, 2)), rule), 0, atol=1e-12)
        for rule in (-0.1, 1.1, np.nan, "invalid"):
            with self.assertRaises(ValueError):
                memory_score(k, ll, rule)
        with self.assertRaises(ValueError):
            memory_score(k, ll[:, :0], 1.0)
