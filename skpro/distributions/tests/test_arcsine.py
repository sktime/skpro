# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the Arcsine distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import arcsine

from skpro.distributions import Arcsine


@pytest.mark.parametrize(
    "lower, upper",
    [(0, 1), (-2, 3), (2, 10)],
)
def test_arcsine_scipy_parity(lower, upper):
    """Check distribution methods against scipy."""
    d = Arcsine(lower=lower, upper=upper)
    ref = arcsine(loc=lower, scale=upper - lower)

    np.testing.assert_allclose(d.mean(), ref.mean())
    np.testing.assert_allclose(d.var(), ref.var())

    for fraction in [0.1, 0.25, 0.5, 0.75, 0.9]:
        x = lower + fraction * (upper - lower)

        np.testing.assert_allclose(d.pdf(x), ref.pdf(x))
        np.testing.assert_allclose(d.log_pdf(x), ref.logpdf(x))
        np.testing.assert_allclose(d.cdf(x), ref.cdf(x))
        np.testing.assert_allclose(d.ppf(fraction), ref.ppf(fraction))


def test_arcsine_broadcasting():
    """Check parameter broadcasting and preservation of labels."""
    index = pd.Index(["a", "b"])
    columns = pd.Index(["x", "y"])
    lower = np.array([[0, 1], [2, 3]])
    upper = 10

    d = Arcsine(
        lower=lower,
        upper=upper,
        index=index,
        columns=columns,
    )

    expected_mean = pd.DataFrame(
        (lower + upper) / 2,
        index=index,
        columns=columns,
    )

    expected_var = pd.DataFrame(
        (upper - lower) ** 2 / 8,
        index=index,
        columns=columns,
    )

    pd.testing.assert_frame_equal(d.mean(), expected_mean)
    pd.testing.assert_frame_equal(d.var(), expected_var)


@pytest.mark.parametrize(
    "lower, upper",
    [(1, 1), (5, 2), (-1, -2), ([[0, 3]], 2)],
)
def test_arcsine_invalid_bounds(lower, upper):
    """Check that invalid bounds raise a ValueError."""
    with pytest.raises(ValueError, match="strictly greater"):
        Arcsine(lower=lower, upper=upper)


def test_arcsine_support():
    """Check probabilities outside the distribution support."""
    d = Arcsine(lower=0, upper=2)

    np.testing.assert_allclose(d.pdf(-1.0), 0.0)
    np.testing.assert_allclose(d.pdf(3.0), 0.0)
    np.testing.assert_allclose(d.cdf(-1.0), 0.0)
    np.testing.assert_allclose(d.cdf(3.0), 1.0)
    np.testing.assert_allclose(d.ppf(0.0), 0.0)
    np.testing.assert_allclose(d.ppf(1.0), 2.0)


@pytest.mark.parametrize(
    "lower, upper",
    [(np.nan, 1), (0, np.nan), (-np.inf, 1), (0, np.inf)],
)
def test_arcsine_nonfinite_bounds(lower, upper):
    """Check that non-finite bounds are rejected."""
    with pytest.raises(ValueError, match="finite"):
        Arcsine(lower=lower, upper=upper)


def test_arcsine_int8_bounds_no_wraparound():
    """Integer array bounds must not wrap around when computing scale."""
    lower = np.array([-100], dtype=np.int8)
    upper = np.array([100], dtype=np.int8)
    d = Arcsine(lower=lower, upper=upper)

    assert np.allclose(np.asarray(d.mean()), 0.0)
    assert np.allclose(np.asarray(d.var()), 5000.0)


def test_arcsine_overflowing_width_raises():
    """Finite bounds whose width overflows float64 must raise ValueError."""
    with pytest.raises(ValueError, match="finite width"):
        Arcsine(lower=-1e308, upper=1e308)
