# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for the Laplace distribution."""

import numpy as np
import pytest
from scipy.stats import laplace

from skpro.distributions import Laplace


@pytest.mark.parametrize("x", [-120.0, -20.0, 2.0, 20.0, 120.0])
def test_laplace_cdf_matches_scipy(x):
    """CDF retains small positive probabilities in the left tail."""
    dist = Laplace(mu=2, scale=3)
    expected = laplace.cdf(x, loc=2, scale=3)

    np.testing.assert_allclose(dist.cdf(x), expected, rtol=1e-13, atol=0)


@pytest.mark.parametrize("p", [1e-18, 1e-6, 0.5, 1 - 1e-12])
def test_laplace_ppf_matches_scipy(p):
    """Small positive probabilities have finite quantiles."""
    dist = Laplace(mu=2, scale=3)
    expected = laplace.ppf(p, loc=2, scale=3)

    np.testing.assert_allclose(dist.ppf(p), expected, rtol=1e-13, atol=0)
