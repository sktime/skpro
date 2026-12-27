# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests for the Uniform distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import uniform

from skpro.distributions import Uniform


@pytest.mark.parametrize("lower, upper", [(0.0, 1.0), (-3.0, 5.0), (10.0, 12.5)])
def test_uniform_matches_scipy_and_energy(lower, upper):
    """Scalar Uniform matches scipy moments, densities, cdf, ppf, and exact energy."""
    dist = Uniform(lower=lower, upper=upper)
    sp = uniform(loc=lower, scale=upper - lower)
    assert np.isclose(dist.mean(), sp.mean(), rtol=1e-12)
    assert np.isclose(dist.var(), sp.var(), rtol=1e-12)
    mid = 0.5 * (lower + upper)
    for x in [lower - 1.0, lower, mid, upper, upper + 1.0]:
        assert np.isclose(dist.cdf(x), sp.cdf(x), rtol=1e-12, atol=1e-15)
    for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
        assert np.isclose(dist.ppf(p), sp.ppf(p), rtol=1e-12)

    q_self, _ = quad(lambda t: 2.0 * sp.cdf(t) * sp.sf(t), lower, upper, limit=200)
    assert np.isclose(dist.energy(), (upper - lower) / 3.0, rtol=1e-12)
    assert np.isclose(dist.energy(), q_self, rtol=1e-12)
    assert np.isclose(dist.energy(lower - 2.0), mid - (lower - 2.0), rtol=1e-12)
    assert np.isclose(dist.energy(upper + 2.0), (upper + 2.0) - mid, rtol=1e-12)


def test_uniform_array_self_energy():
    """Array-valued Uniform self-energy sums (upper - lower) / 3 across columns."""
    idx = pd.Index([0, 1])
    cols = pd.Index(["a", "b"])
    lowers = np.array([[0.0, -1.0], [2.0, 5.0]])
    uppers = np.array([[3.0, 2.0], [8.0, 11.0]])
    dist = Uniform(lower=lowers, upper=uppers, index=idx, columns=cols)
    expected = ((uppers - lowers) / 3.0).sum(axis=1)
    assert np.allclose(dist.energy().to_numpy().ravel(), expected, rtol=1e-12)
