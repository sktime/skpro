"""Regression tests for the Logistic cumulative distribution function."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import math

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.stats import logistic

from skpro.distributions.logistic import Logistic


@pytest.mark.parametrize("x", [-np.inf, -80.0, 0.0, 80.0, np.inf])
def test_logistic_cdf_scalar(x):
    """Check the center, tails and support limits against SciPy."""
    with np.errstate(over="raise", invalid="raise"):
        result = Logistic(mu=0.0, scale=1.0).cdf(x)

    assert_allclose(result, logistic.cdf(x), rtol=1e-12, atol=0)


def test_logistic_cdf_subnormal_tail():
    """Keep the left-tail probability when it is smaller than float64 tiny."""
    result = Logistic(mu=0.0, scale=1.0).cdf(-720.0)

    # At this distance from the center, the denominator rounds to one.
    assert_allclose(result, math.exp(-720.0), rtol=1e-10, atol=0)


def test_logistic_cdf_array():
    """Preserve labels and apply the location and scale elementwise."""
    mu = [2.0, -3.0]
    scale = [1.5, 0.5]
    data = pd.DataFrame(
        [[-100.0, -40.0], [2.0, np.inf]], index=["a", "b"], columns=["x", "y"]
    )
    distribution = Logistic(mu=mu, scale=scale, index=data.index, columns=data.columns)

    result = distribution.cdf(data)

    pd.testing.assert_index_equal(result.index, data.index)
    pd.testing.assert_index_equal(result.columns, data.columns)
    assert_allclose(result, logistic.cdf(data, loc=mu, scale=scale), rtol=1e-12, atol=0)
