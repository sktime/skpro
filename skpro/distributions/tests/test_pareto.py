# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests for the Pareto distribution."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import pareto

from skpro.distributions import Pareto


@pytest.mark.parametrize("scale, alpha", [(1.0, 2.5), (2.0, 3.5), (0.5, 5.0)])
def test_pareto_matches_scipy_and_energy(scale, alpha):
    """Scalar Pareto matches scipy moments, densities, cdf, ppf, and self-energy."""
    dist = Pareto(scale=scale, alpha=alpha)
    sp = pareto(alpha, scale=scale)
    assert np.isclose(dist.mean(), sp.mean(), rtol=1e-12)
    assert np.isclose(dist.var(), sp.var(), rtol=1e-12)
    for x in [scale * 0.5, scale, scale * 2.0]:
        assert np.isclose(dist.pdf(x), sp.pdf(x), rtol=1e-12, atol=1e-15)
        assert np.isclose(dist.cdf(x), sp.cdf(x), rtol=1e-12, atol=1e-15)
    for p in [0.1, 0.5, 0.9]:
        assert np.isclose(dist.ppf(p), sp.ppf(p), rtol=1e-12)

    q_self, _ = quad(lambda t: 2.0 * sp.cdf(t) * sp.sf(t), scale, np.inf, limit=200)
    assert np.isclose(dist.energy(), q_self, rtol=1e-10)


def test_pareto_infinite_moments_and_energy():
    """Pareto returns inf for mean/energy when alpha <= 1 and var when alpha <= 2."""
    d1 = Pareto(scale=1.0, alpha=1.0)
    assert np.isinf(d1.mean())
    assert np.isinf(d1.var())
    assert np.isinf(d1.energy())
    d2 = Pareto(scale=1.0, alpha=1.5)
    assert np.isfinite(d2.mean())
    assert np.isinf(d2.var())
    assert np.isfinite(d2.energy())
