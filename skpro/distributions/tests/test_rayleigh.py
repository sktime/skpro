"""Tests for the Rayleigh distribution."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pytest
from numpy.testing import assert_allclose
from scipy.stats import rayleigh

from skpro.distributions.rayleigh import Rayleigh


def test_rayleigh_cdf_near_zero():
    """The CDF preserves small positive probabilities."""
    scale = 2.0
    x = 1e-10

    assert_allclose(Rayleigh(scale=scale).cdf(x), rayleigh.cdf(x, scale=scale))


def test_rayleigh_ppf_near_zero():
    """The PPF preserves small positive quantiles."""
    scale = 2.0
    p = 1e-20

    assert_allclose(Rayleigh(scale=scale).ppf(p), rayleigh.ppf(p, scale=scale))


@pytest.mark.parametrize("dtype", [np.uint8, np.bool_])
def test_rayleigh_ppf_endpoints(dtype):
    """Zero and one are valid probabilities with non-floating dtypes."""
    dist = Rayleigh(scale=[[2.0, 3.0]])
    p = np.array([[0, 1]], dtype=dtype)

    with np.errstate(divide="ignore"):
        assert_allclose(dist.ppf(p), [[0.0, np.inf]])
