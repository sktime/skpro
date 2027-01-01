"""Tests for the Exponential distribution."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pytest
from numpy.testing import assert_allclose

from skpro.distributions.exponential import Exponential


@pytest.mark.parametrize(
    "x, expected",
    [
        (-np.inf, np.inf),
        (-1000.0, 1000.5),
        (0.0, 0.5),
        (1.0, 0.5 + np.exp(-2.0)),
        (np.inf, np.inf),
        (np.nan, np.nan),
    ],
)
def test_exponential_energy_at_point(x, expected):
    """Energy agrees with the closed form without overflow or invalid operations."""
    dist = Exponential(rate=2.0)

    with np.errstate(over="raise", invalid="raise"):
        actual = dist.energy(x)

    assert_allclose(actual, expected, equal_nan=True)


@pytest.mark.parametrize(
    "rate, x, expected",
    [
        (1e-308, 0.0, 1e308),
        (1e-308, 1e308, 2 * np.exp(-1) * 1e308),
        (2.0, 1e308, 1e308),
    ],
)
def test_exponential_energy_at_point_extreme_finite_inputs(rate, x, expected):
    """Intermediate expressions must not overflow when the result is finite."""
    with np.errstate(over="raise", invalid="raise"):
        actual = Exponential(rate=rate).energy(x)

    assert_allclose(actual, expected, rtol=1e-14)
