# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests for the Rayleigh distribution."""

import numpy as np
import pytest
from scipy.integrate import quad
from scipy.stats import rayleigh

from skpro.distributions import Rayleigh


@pytest.mark.parametrize("scale", [0.5, 1.0, 2.5])
def test_rayleigh_matches_scipy_and_energy(scale):
    """Scalar Rayleigh matches scipy moments, pdf, log_pdf, cdf, ppf, and energy."""
    dist = Rayleigh(scale=scale)
    sp = rayleigh(scale=scale)
    assert np.isclose(dist.mean(), sp.mean(), rtol=1e-12)
    assert np.isclose(dist.var(), sp.var(), rtol=1e-12)
    for x in [-1.0, 0.0, scale, 3.0 * scale]:
        assert np.isclose(dist.pdf(x), sp.pdf(x), rtol=1e-12, atol=1e-15)
        assert np.isclose(dist.cdf(x), sp.cdf(x), rtol=1e-12, atol=1e-15)
    for x in [0.25 * scale, scale, 3.0 * scale]:
        assert np.isclose(dist.log_pdf(x), sp.logpdf(x), rtol=1e-12)
    for p in [0.1, 0.5, 0.9]:
        assert np.isclose(dist.ppf(p), sp.ppf(p), rtol=1e-12)

    q_self, _ = quad(lambda t: 2.0 * sp.cdf(t) * sp.sf(t), 0.0, np.inf, limit=200)
    assert np.isclose(dist.energy(), q_self, rtol=1e-10)
    assert np.isclose(dist.energy(-2.0), sp.mean() + 2.0, rtol=1e-12)
