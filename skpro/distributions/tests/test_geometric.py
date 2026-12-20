# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for Geometric distribution energy computations."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import geom

from skpro.distributions import Geometric


@pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.9, 1.0])
def test_geometric_self_energy(p):
    """Check self-energy against direct probability summation."""
    d = Geometric(p=p)

    k = np.arange(1, 513)
    probabilities = geom.pmf(k, p)
    distances = np.abs(k[:, None] - k[None, :])

    expected = probabilities @ distances @ probabilities

    np.testing.assert_allclose(d.energy(), expected, rtol=1e-10, atol=1e-12)


@pytest.mark.parametrize("p", [0.1, 0.3, 0.5, 0.9, 1.0])
@pytest.mark.parametrize("x", [-3.0, 0.0, 0.5, 1.0, 2.0, 3.5, 10.0])
def test_geometric_energy_x(p, x):
    """Check energy against direct probability summation."""
    d = Geometric(p=p)

    k = np.arange(1, 513)
    probabilities = geom.pmf(k, p)

    expected = np.sum(probabilities * np.abs(k - x))

    np.testing.assert_allclose(d.energy(x), expected, rtol=1e-10, atol=1e-12)


def test_geometric_degenerate_distribution():
    """Check the deterministic distribution when p equals one."""
    d = Geometric(p=1.0)

    np.testing.assert_allclose(d.energy(), 0.0)
    np.testing.assert_allclose(d.energy(3.5), 2.5)
    np.testing.assert_allclose(d.energy(1.0), 0.0)


def test_geometric_energy_dataframe():
    """Check row-wise aggregation and index preservation."""
    index = pd.Index(["a", "b"])
    columns = pd.Index(["first", "second"])

    d = Geometric(
        p=[[0.5, 1.0], [0.25, 0.5]],
        index=index,
        columns=columns,
    )

    x = pd.DataFrame(
        [[2.0, 0.0], [-1.0, 3.5]],
        index=index,
        columns=columns,
    )

    expected_self = pd.DataFrame(
        {"energy": [4 / 3, 24 / 7 + 4 / 3]},
        index=index,
    )

    expected_x = pd.DataFrame(
        {"energy": [2.0, 6.875]},
        index=index,
    )

    pd.testing.assert_frame_equal(d.energy(), expected_self)
    pd.testing.assert_frame_equal(d.energy(x), expected_x)


def test_geometric_energy_small_probability():
    """Check energy for a small success probability."""
    p = 1e-12
    d = Geometric(p=p)

    np.testing.assert_allclose(d.energy(0.0), 1 / p, rtol=1e-12)
    np.testing.assert_allclose(d.energy(1.0), (1 - p) / p, rtol=1e-12)


@pytest.mark.parametrize(
    "p, x, expected",
    [
        (1e-12, 1e12, 735758882342.5167),
        (1e-8, 5e7, 71306131.63926135),
        (1e-20, 1e20, 7.357588823428846e19),
    ],
)
def test_geometric_energy_near_mean(p, x, expected):
    """Check energy for small p when x is on the scale of the mean."""
    # For integer x >= 1, the energy is x + (2 * (1 - p)**x - 1) / p.
    # Expected values were computed with 80-digit decimal precision.
    np.testing.assert_allclose(Geometric(p=p).energy(x), expected, rtol=1e-12, atol=0)


def test_geometric_energy_near_one():
    """Check energy at x=1 when the success probability is close to one."""
    p = 1 - 1e-12
    expected = (1 - p) / p

    np.testing.assert_allclose(Geometric(p=p).energy(1.0), expected, rtol=1e-12, atol=0)


@pytest.mark.parametrize("x", [np.inf, -np.inf])
def test_geometric_energy_infinite_input(x):
    """Check energy at infinite input values."""
    d = Geometric(p=0.5)
    assert np.isposinf(d.energy(x))


def test_geometric_energy_nan_input():
    """Check that missing input values propagate."""
    d = Geometric(p=0.5)
    assert np.isnan(d.energy(np.nan))
