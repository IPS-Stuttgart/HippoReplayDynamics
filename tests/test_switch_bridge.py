"""Compare the historical diagnostic to independent path enumeration."""
import itertools

import numpy as np

from scripts.switch_bridge import historical


def test_candidate_normalization():
    xy = np.arange(5)[:, None] * 6.
    ll = np.random.default_rng(1).normal(size=(5, 5))
    supports = np.argsort(ll, axis=1)[:, -3:]
    answer = 0.
    for path in itertools.product(*supports):
        weight = 1. / 3
        for i, state in enumerate(path):
            if i:
                mean = xy[path[i-1]]
                if i > 1:
                    mean = mean + .95 * (mean - xy[path[i-2]])
                w = np.exp(-.5 * np.sum((xy-mean)**2, axis=1) / (85.**2 * .003))
                weight *= w[state] / w[supports[i]].sum()
            weight *= np.exp(ll[i, state])
        answer += weight
    np.testing.assert_allclose(historical(ll, xy, 3), np.log(answer), atol=1e-12)
