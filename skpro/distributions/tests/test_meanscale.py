# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the MeanScale distribution.

The generic distribution suite mostly uses a component with mean zero, where
the scale factor does not affect the mean, so these tests pin the moments of
``mu + sigma * X`` for a component ``X`` with non-zero mean.
"""

__author__ = ["VividhDesign"]

import numpy as np
import pandas as pd
import pytest

from skpro.distributions import MeanScale, Normal
from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_meanscale_moments():
    """Mean is mu + sigma * E[X] and variance is sigma^2 * Var[X]."""
    mu_x = np.array([[0, 1], [2, 3], [4, 5]])
    n = Normal(mu=mu_x, sigma=2)
    d = MeanScale(d=n, mu=2, sigma=3)

    np.testing.assert_allclose(d.mean().values, 2 + 3 * mu_x)
    np.testing.assert_allclose(d.var().values, 3**2 * 2**2)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_meanscale_mean_matches_ppf_median():
    """For a symmetric component, the mean must equal the median from ppf."""
    n = Normal(mu=[[1.0, -2.0]], sigma=0.5)
    d = MeanScale(d=n, mu=[[0.5, 4.0]], sigma=[[2.0, 3.0]])

    np.testing.assert_allclose(d.mean().values, d.ppf(0.5).values)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_meanscale_energy_sigma_differs_by_column():
    """Energy must scale each column by its own sigma, not by the row mean."""
    ix = {"index": pd.Index([1, 2]), "columns": pd.Index(["a", "b"])}
    mu_x = np.array([[0.0, 1.0], [2.0, -1.0]])
    sigma_x = np.array([[1.0, 2.0], [0.5, 3.0]])
    mu = np.array([[1.0, 0.0], [-2.0, 3.0]])
    sigma = np.array([[1.0, 10.0], [5.0, 0.5]])

    d = MeanScale(d=Normal(mu=mu_x, sigma=sigma_x, **ix), mu=mu, sigma=sigma, **ix)
    # mu + sigma * X is again normal
    expected = Normal(mu=mu + sigma * mu_x, sigma=sigma * sigma_x, **ix)
    x = pd.DataFrame([[0.0, 10.0], [3.0, -4.0]], **ix)

    np.testing.assert_allclose(d.energy().values, expected.energy().values)
    np.testing.assert_allclose(d.energy(x).values, expected.energy(x).values)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_meanscale_self_energy_scalar_component():
    """Self-energy sums over columns if the component is a scalar distribution."""
    d = MeanScale(d=Normal(mu=0, sigma=1), mu=0, sigma=[[1, 10], [2, 3]])
    expected = Normal(mu=0, sigma=[[1, 10], [2, 3]])

    np.testing.assert_allclose(d.energy().values, expected.energy().values)
