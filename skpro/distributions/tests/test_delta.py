# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests for the Delta distribution."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions import Delta


@pytest.mark.parametrize("c", [-2.5, 0.0, 3.0])
def test_delta_moments_and_energy(c):
    """Delta has mean c, zero variance, zero self-energy, and energy(x) = |x - c|."""
    dist = Delta(c=c)
    assert np.isclose(dist.mean(), c)
    assert np.isclose(dist.var(), 0.0)
    assert np.isclose(dist.energy(), 0.0)
    for x in [-4.0, c, c + 1.75]:
        assert np.isclose(dist.energy(x), abs(x - c))


def test_delta_cdf_and_ppf():
    """Delta cdf is a step function at c and ppf is identically c."""
    dist = Delta(c=1.5)
    assert dist.cdf(1.4) == 0.0
    assert dist.cdf(1.5) == 1.0
    assert dist.cdf(2.0) == 1.0
    for p in [0.0, 0.25, 0.5, 0.75, 1.0]:
        assert dist.ppf(p) == 1.5


def test_delta_array_values():
    """Array-valued Delta computes entry-wise moments and row-summed energy."""
    idx = pd.Index([0, 1])
    cols = pd.Index(["a", "b"])
    vals = pd.DataFrame([[1.0, 2.0], [3.0, 4.0]], index=idx, columns=cols)
    dist = Delta(c=vals, index=idx, columns=cols)
    pd.testing.assert_frame_equal(dist.mean(), vals)
    assert np.allclose(dist.var().to_numpy(), 0.0)
    assert np.allclose(dist.energy().to_numpy(), 0.0)
