"""Tests for the Uniform distribution."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import uniform

from skpro.distributions.uniform import Uniform


@pytest.mark.parametrize("x", [-np.inf, 3.0, np.inf, np.nan])
def test_uniform_cdf_matches_scipy(x):
    """The CDF handles infinities, interior values, and missing values."""
    dist = Uniform(lower=2, upper=4)

    with np.errstate(invalid="raise"):
        actual = dist.cdf(x)

    assert_allclose(actual, uniform.cdf(x, loc=2, scale=2), equal_nan=True)
