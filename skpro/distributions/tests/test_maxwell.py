"""Tests for Maxwell distribution."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.stats import maxwell

from skpro.distributions.maxwell import Maxwell
from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_maxwell_scalar_matches_scipy():
    """Maxwell scalar pdf/cdf/ppf should match scipy implementation."""
    scale = 2.5
    dist = Maxwell(scale=scale)

    x = 1.7
    p = 0.8

    assert_allclose(dist.pdf(x), maxwell.pdf(x, scale=scale), rtol=1e-12)
    assert_allclose(dist.cdf(x), maxwell.cdf(x, scale=scale), rtol=1e-12)
    assert_allclose(dist.ppf(p), maxwell.ppf(p, scale=scale), rtol=1e-12)

    # x < 0 is outside the support
    assert_allclose(dist.pdf(-1.0), 0.0, atol=1e-15)
    assert_allclose(dist.cdf(-1.0), 0.0, atol=1e-15)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_maxwell_mean_var_closed_form():
    """Maxwell mean and variance should match the closed form formulas."""
    scale = np.array([[1.0, 2.0], [3.0, 4.0]])
    index = pd.Index([10, 20])
    columns = pd.Index(["a", "b"])
    dist = Maxwell(scale=scale, index=index, columns=columns)

    expected_mean = 2 * scale * np.sqrt(2 / np.pi)
    expected_var = scale**2 * (3 * np.pi - 8) / np.pi

    mean = dist.mean()
    var = dist.var()

    assert mean.shape == (2, 2)
    assert (mean.index == index).all()
    assert (mean.columns == columns).all()
    assert_allclose(mean.to_numpy(), expected_mean, rtol=1e-12)
    assert_allclose(var.to_numpy(), expected_var, rtol=1e-12)
