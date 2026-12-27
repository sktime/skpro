# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests for the Exponential distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import expon

from skpro.distributions import Exponential


@pytest.mark.parametrize("rate", [0.5, 1.0, 3.0])
def test_exponential_matches_scipy_and_energy(rate):
    """Scalar Exponential matches scipy moments, densities, cdf, ppf, and exact energy."""
    dist = Exponential(rate=rate)
    sp = expon(scale=1.0 / rate)
    assert np.isclose(dist.mean(), sp.mean(), rtol=1e-12)
    assert np.isclose(dist.var(), sp.var(), rtol=1e-12)
    for x in [-1.0, 0.0, 0.5, 2.0]:
        assert np.isclose(dist.pdf(x), sp.pdf(x), rtol=1e-12, atol=1e-15)
        assert np.isclose(dist.cdf(x), sp.cdf(x), rtol=1e-12, atol=1e-15)
    for p in [0.1, 0.5, 0.9]:
        assert np.isclose(dist.ppf(p), sp.ppf(p), rtol=1e-12)

    q_self, _ = quad(lambda t: 2.0 * sp.cdf(t) * sp.sf(t), 0.0, np.inf, limit=200)
    assert np.isclose(dist.energy(), q_self, rtol=1e-10)
    assert np.isclose(dist.energy(-2.0), sp.mean() + 2.0, rtol=1e-12)


def test_exponential_array_energy():
    """Array-valued Exponential energy sums column-wise self-energy (1 / rate)."""
    idx = pd.Index([0, 1])
    cols = pd.Index(["a", "b"])
    rates = np.array([[1.0, 2.0], [4.0, 5.0]])
    dist = Exponential(rate=rates, index=idx, columns=cols)
    expected = (1.0 / rates).sum(axis=1)
    assert np.allclose(dist.energy().to_numpy().ravel(), expected, rtol=1e-12)
