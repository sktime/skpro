# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests for the Laplace distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import laplace

from skpro.distributions import Laplace


@pytest.mark.parametrize("mu, scale", [(0.0, 1.0), (-2.0, 0.5), (3.0, 2.5)])
def test_laplace_matches_scipy_and_energy(mu, scale):
    """Scalar Laplace matches scipy moments, pdf, cdf, ppf, and exact energy."""
    dist = Laplace(mu=mu, scale=scale)
    sp = laplace(loc=mu, scale=scale)
    assert np.isclose(dist.mean(), sp.mean(), rtol=1e-12)
    assert np.isclose(dist.var(), sp.var(), rtol=1e-12)
    for x in [mu - 3 * scale, mu, mu + 1.5 * scale]:
        assert np.isclose(dist.pdf(x), sp.pdf(x), rtol=1e-12)
        assert np.isclose(dist.log_pdf(x), sp.logpdf(x), rtol=1e-12)
        assert np.isclose(dist.cdf(x), sp.cdf(x), rtol=1e-12)
    for p in [0.1, 0.5, 0.9]:
        assert np.isclose(dist.ppf(p), sp.ppf(p), rtol=1e-12)

    q_self, _ = quad(
        lambda t: 2.0 * sp.cdf(t) * sp.sf(t),
        mu - 40.0 * scale,
        mu + 40.0 * scale,
        limit=200,
    )
    assert np.isclose(dist.energy(), 1.5 * scale, rtol=1e-12)
    assert np.isclose(dist.energy(), q_self, rtol=1e-10)
    assert np.isclose(dist.energy(mu), scale, rtol=1e-12)


def test_laplace_array_self_energy():
    """Array-valued Laplace self-energy sums 1.5 * scale across columns."""
    idx = pd.Index([0, 1])
    cols = pd.Index(["a", "b"])
    scales = np.array([[1.0, 2.0], [0.5, 4.0]])
    dist = Laplace(mu=0.0, scale=scales, index=idx, columns=cols)
    assert np.allclose(
        dist.energy().to_numpy().ravel(), (1.5 * scales).sum(axis=1), rtol=1e-12
    )
