"""Tests for the Generalized Extreme Value distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.special import gamma

from skpro.distributions.gen_extreme import GeneralizedExtremeValue
from skpro.distributions.gumbel import Gumbel
from skpro.tests.test_switch import run_test_module_changed

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)


@pytest.mark.parametrize("xi", [-0.4, -0.1, 0.1, 0.3])
def test_gev_cdf_ppf_closed_form(xi):
    """Test cdf and ppf against the closed form, in the xi convention."""
    mu, sigma = 1.0, 2.0
    d = GeneralizedExtremeValue(mu=mu, sigma=sigma, xi=xi)

    x = 2.5
    z = (x - mu) / sigma
    cdf_expected = np.exp(-((1 + xi * z) ** (-1 / xi)))
    np.testing.assert_allclose(d.cdf(x), cdf_expected)

    p = 0.99
    ppf_expected = mu + sigma / xi * ((-np.log(p)) ** (-xi) - 1)
    np.testing.assert_allclose(d.ppf(p), ppf_expected)


def test_gev_sign_convention():
    """Test that xi > 0 is heavy-tailed and bounded below, xi < 0 bounded above."""
    mu, sigma = 0.0, 1.0

    frechet = GeneralizedExtremeValue(mu=mu, sigma=sigma, xi=0.5)
    # lower end point of the support is mu - sigma / xi
    assert frechet.cdf(-2.0 - 1e-9) == 0
    assert frechet.cdf(-1.5) > 0
    assert frechet.cdf(1e6) < 1

    weibull = GeneralizedExtremeValue(mu=mu, sigma=sigma, xi=-0.5)
    # upper end point of the support is mu - sigma / xi
    assert weibull.cdf(2.0 + 1e-9) == 1
    assert weibull.cdf(2.0 - 1e-3) < 1
    np.testing.assert_allclose(weibull.ppf(1.0), 2.0)


def test_gev_reduces_to_gumbel():
    """Test that xi = 0 gives the right-skewed Gumbel distribution."""
    mu = [[1, 1], [2, 3], [4, 5]]
    gev = GeneralizedExtremeValue(mu=mu, sigma=2, xi=0)
    gumbel = Gumbel(mu=mu, beta=2, skew="right")

    x = pd.DataFrame([[0.5, 1.0], [2.0, 2.5], [7.0, 4.0]])
    p = pd.DataFrame([[0.1, 0.5], [0.9, 0.99], [0.3, 0.7]])

    np.testing.assert_allclose(gev.mean(), gumbel.mean())
    np.testing.assert_allclose(gev.var(), gumbel.var())
    np.testing.assert_allclose(gev.pdf(x), gumbel.pdf(x))
    np.testing.assert_allclose(gev.cdf(x), gumbel.cdf(x))
    np.testing.assert_allclose(gev.ppf(p), gumbel.ppf(p))


def test_gev_moments_closed_form():
    """Test mean and variance against the closed form, where finite."""
    mu, sigma, xi = 1.0, 2.0, 0.2
    d = GeneralizedExtremeValue(mu=mu, sigma=sigma, xi=xi)

    g1 = gamma(1 - xi)
    g2 = gamma(1 - 2 * xi)
    np.testing.assert_allclose(d.mean(), mu + sigma * (g1 - 1) / xi)
    np.testing.assert_allclose(d.var(), sigma**2 * (g2 - g1**2) / xi**2)


def test_gev_heavy_tail_moments_infinite():
    """Test that mean and variance are inf, not nan, where they do not exist."""
    d = GeneralizedExtremeValue(mu=0, sigma=1, xi=[[0.3, 0.5, 0.7, 1.0, 1.5]])

    mean = d.mean().to_numpy()
    var = d.var().to_numpy()

    assert np.all(np.isfinite(mean[0, :3]))
    assert np.all(np.isposinf(mean[0, 3:]))
    assert np.isfinite(var[0, 0])
    assert np.all(np.isposinf(var[0, 1:]))


@pytest.mark.parametrize("dtype", [np.uint8, np.uint64, np.int64])
def test_gev_integer_xi(dtype):
    """Test that integer xi, incl. unsigned, gives the same result as float xi."""
    xi_int = np.array([[1, 2]], dtype=dtype)
    xi_float = xi_int.astype(float)
    x = np.array([[2.0, 3.0]])

    d_int = GeneralizedExtremeValue(mu=0.0, sigma=1.0, xi=xi_int)
    d_float = GeneralizedExtremeValue(mu=0.0, sigma=1.0, xi=xi_float)

    np.testing.assert_allclose(d_int.cdf(x).values, d_float.cdf(x).values)
    np.testing.assert_allclose(d_int.pdf(x).values, d_float.pdf(x).values)
