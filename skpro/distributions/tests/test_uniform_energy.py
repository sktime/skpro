# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for Uniform energy across scales."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions import Uniform

_TINY = np.nextafter(0.0, 1.0)


@pytest.mark.parametrize(
    "lower, upper, x, expected",
    [
        (0, 4_000_000_000, 1_000_000_000, 1_250_000_000),
        (np.int8(-120), np.int8(120), np.int8(0), 60),
        (
            np.int32(-2_000_000_000),
            np.int32(2_000_000_000),
            np.int32(-1_000_000_000),
            1_250_000_000,
        ),
        (2**60, 2**60 + 4, 2**60 + 1, 1.25),
        (2**60, 2**60 + 4, 2**60 + 5, 3.0),
        (2**60, 2**60 + 4, float(2**60), 2.0),
        (2**60 + 1, 2**60 + 5, float(2**60), 3.0),
        (2**60 + 1, 2**60 + 5, np.array(float(2**60), dtype=object), 3.0),
        (2**100, 2**100 + 4, 2**100 + 1, 1.25),
        (-(10**308), 10**308, 0, 5e307),
        (-(10**308), 0, 10**308, 1.5e308),
        (0.0, _TINY, 1.0, 1.0),
        (0.0, _TINY, 2 * _TINY, 2 * _TINY),
        (0.0, _TINY, -_TINY, 2 * _TINY),
        (-1e308, 1e308, 0.0, 5e307),
        (0.0, 4e200, 1e200, 1.25e200),
        (0.0, 4e-200, 1e-200, 1.25e-200),
        (0.0, 1.0, 1e200, 1e200),
    ],
)
def test_uniform_energy_across_scales(lower, upper, x, expected):
    """Check energy inside and outside the support across offsets and scales."""
    distribution = Uniform(lower=lower, upper=upper)

    actual = distribution.energy(x)

    np.testing.assert_allclose(actual, expected, rtol=1e-14, atol=0)


def test_uniform_energy_nullable_columns():
    """Handle a numeric DataFrame whose values use object dtype."""
    x = pd.DataFrame(
        {0: pd.Series([1], dtype="Int64"), 1: pd.Series([2.0], dtype="Float64")}
    )
    distribution = Uniform(lower=0.0, upper=[4.0, 4.0])

    actual = distribution.energy(x)

    assert actual.iat[0, 0] == 2.25


def test_uniform_energy_large_integer_arrays():
    """Keep small widths for object arrays of integers beyond int64."""
    origin = 2**100
    lower = np.array([[origin], [-origin]])
    distribution = Uniform(lower=lower, upper=lower + 4)

    actual = distribution.energy(lower + 1)

    np.testing.assert_array_equal(actual.to_numpy(), [[1.25], [1.25]])


@pytest.mark.parametrize("integer", [int, np.int64, np.uint64])
def test_uniform_energy_mixed_observations(integer):
    """Translate integer and floating observations without rounding either."""
    origin = 2**60
    lower = np.array([[origin, origin + 1]])
    distribution = Uniform(lower=lower, upper=lower + 4)
    x = np.array([[integer(origin + 1), float(origin)]], dtype=object)

    # The integer is one unit inside its interval, the float one unit below.
    assert distribution.energy(x).iat[0, 0] == 1.25 + 3.0


@pytest.mark.parametrize("sign", [-1, 1])
def test_uniform_energy_rounded_origin(sign):
    """Keep a narrow support when its float-aligned offset is large."""
    lower = sign * (2**110 + 2**56)
    actual = Uniform(lower=lower, upper=lower + 4).energy(0.0)
    np.testing.assert_allclose(actual, float(abs(lower + 2)), rtol=1e-14)


def test_uniform_energy_longdouble():
    """Preserve the platform's floating range alongside Python integer bounds."""
    lower = 2**100
    observation = np.finfo(np.longdouble).max / 2
    actual = Uniform(lower=lower, upper=lower + 4).energy(observation)
    np.testing.assert_allclose(actual, observation, rtol=1e-14)
