"""Regression tests for representable Normal lower tails."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm

from skpro.distributions import Normal


@pytest.mark.parametrize("x", [-np.inf, -37.0, -10.0, 0.0, np.inf])
def test_normal_cdf_in_tail(x):
    """CDF preserves small positive probabilities and exact endpoints."""
    dist = Normal(mu=0, sigma=1)
    np.testing.assert_allclose(dist.cdf(x), norm.cdf(x), atol=0, rtol=1e-13)


@pytest.mark.parametrize("p", [0.0, 1e-100, 1e-20, 0.5, 1.0])
def test_normal_ppf_in_tail(p):
    """Quantiles remain finite for positive representable probabilities."""
    dist = Normal(mu=0, sigma=1)
    np.testing.assert_allclose(dist.ppf(p), norm.ppf(p), atol=0, rtol=1e-13)


def test_normal_tail_preserves_labels_and_broadcasting():
    """The stable transforms preserve non-unit scales and DataFrame labels."""
    index, columns = ["first", "second"], ["left", "right"]
    mu = np.array([[1.0, 3.0], [0.0, -3.0]])
    sigma = np.array([1.0, 2.0])
    values = pd.DataFrame(
        mu + sigma * [[-10.0, 0.0], [-15.0, 1.0]], index=index, columns=columns
    )
    probabilities = pd.DataFrame(
        [[1e-20, 0.5], [1e-100, 0.9]], index=index, columns=columns
    )
    dist = Normal(mu=mu, sigma=sigma, index=index, columns=columns)
    for actual, expected in [
        (dist.cdf(values), norm.cdf(values.to_numpy(), loc=mu, scale=sigma)),
        (
            dist.ppf(probabilities),
            norm.ppf(probabilities.to_numpy(), loc=mu, scale=sigma),
        ),
    ]:
        pd.testing.assert_index_equal(actual.index, values.index)
        pd.testing.assert_index_equal(actual.columns, values.columns)
        np.testing.assert_allclose(actual, expected, atol=0, rtol=1e-13)
