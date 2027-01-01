# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the Lomax distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad
from scipy.stats import lomax

from skpro.distributions import Lomax


@pytest.mark.parametrize(
    "alpha, scale",
    [(2.5, 1.0), (3.0, 2.5), (5.0, 0.5)],
)
def test_lomax_scipy_parity(alpha, scale):
    """Check distribution methods against scipy.stats.lomax."""
    d = Lomax(alpha=alpha, scale=scale)
    ref = lomax(alpha, scale=scale)

    np.testing.assert_allclose(d.mean(), ref.mean())
    np.testing.assert_allclose(d.var(), ref.var())

    for x in [0.0, 0.25, 1.0, 3.5, 10.0]:
        np.testing.assert_allclose(d.pdf(x), ref.pdf(x))
        np.testing.assert_allclose(d.log_pdf(x), ref.logpdf(x))
        np.testing.assert_allclose(d.cdf(x), ref.cdf(x))

    for p in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9]:
        np.testing.assert_allclose(d.ppf(p), ref.ppf(p))


def test_lomax_broadcasting():
    """Check parameter broadcasting and preservation of index/columns."""
    index = pd.Index(["a", "b"])
    columns = pd.Index(["x", "y"])
    alpha = np.array([[2.5, 3.0], [4.0, 5.0]])
    scale = 2.0

    d = Lomax(alpha=alpha, scale=scale, index=index, columns=columns)

    expected_mean = pd.DataFrame(
        scale / (alpha - 1.0),
        index=index,
        columns=columns,
    )
    expected_var = pd.DataFrame(
        alpha * scale**2 / ((alpha - 1.0) ** 2 * (alpha - 2.0)),
        index=index,
        columns=columns,
    )

    pd.testing.assert_frame_equal(d.mean(), expected_mean)
    pd.testing.assert_frame_equal(d.var(), expected_var)


def test_lomax_support():
    """Check behavior outside and at the boundaries of the support."""
    d = Lomax(alpha=3.0, scale=2.0)

    np.testing.assert_allclose(d.pdf(-1.0), 0.0)
    assert d.log_pdf(-1.0) == -np.inf
    np.testing.assert_allclose(d.pdf(0.0), 3.0 / 2.0)
    np.testing.assert_allclose(d.cdf(-1.0), 0.0)
    np.testing.assert_allclose(d.cdf(0.0), 0.0)
    np.testing.assert_allclose(d.ppf(0.0), 0.0)
    assert d.ppf(1.0) == np.inf


@pytest.mark.parametrize("alpha", [0.5, 1.0])
def test_lomax_infinite_mean_and_energy(alpha):
    """For alpha <= 1, mean, variance, and energy are infinite."""
    d = Lomax(alpha=alpha, scale=2.0)

    assert d.mean() == np.inf
    assert d.var() == np.inf
    assert d.energy() == np.inf
    assert d.energy(1.0) == np.inf
    assert d.energy(-1.0) == np.inf


@pytest.mark.parametrize("alpha", [1.5, 2.0])
def test_lomax_finite_mean_infinite_var(alpha):
    """For 1 < alpha <= 2, mean and energy are finite while variance is infinite."""
    scale = 2.0
    d = Lomax(alpha=alpha, scale=scale)

    np.testing.assert_allclose(d.mean(), scale / (alpha - 1.0))
    assert d.var() == np.inf
    np.testing.assert_allclose(
        d.energy(),
        2.0 * alpha * scale / ((alpha - 1.0) * (2.0 * alpha - 1.0)),
    )


@pytest.mark.parametrize(
    "alpha, scale",
    [(1.5, 1.0), (2.5, 2.0), (4.0, 0.5)],
)
def test_lomax_energy_against_quadrature(alpha, scale):
    """Verify closed-form self-energy and cross-energy via numerical integration."""
    d = Lomax(alpha=alpha, scale=scale)
    ref = lomax(alpha, scale=scale)

    # Self-energy: 2 * integral_0^inf F(t) * (1 - F(t)) dt
    expected_self, _ = quad(
        lambda t: 2.0 * ref.cdf(t) * ref.sf(t),
        0.0,
        np.inf,
        limit=200,
    )
    np.testing.assert_allclose(d.energy(), expected_self, rtol=1e-6)

    # Cross-energy: integral_0^inf |t - x| f(t) dt
    for x in [-2.0, 0.0, 0.5, 3.0, 10.0]:
        if x > 0:
            part1, _ = quad(lambda t, xv=x: (xv - t) * ref.pdf(t), 0.0, x, limit=200)
            part2, _ = quad(lambda t, xv=x: (t - xv) * ref.pdf(t), x, np.inf, limit=200)
            expected_x = part1 + part2
        else:
            expected_x = ref.mean() - x
        np.testing.assert_allclose(d.energy(x), expected_x, rtol=1e-6)


def test_lomax_energy_edge_cases():
    """Check cross-energy edge cases (infinities, NaN, and 2D row sums)."""
    d = Lomax(alpha=3.0, scale=2.0)

    assert d.energy(np.inf) == np.inf
    assert d.energy(-np.inf) == np.inf
    assert np.isnan(d.energy(np.nan))

    # 2D distribution: row-wise energy equals sum across columns
    index = pd.Index(["r1", "r2"])
    columns = pd.Index(["c1", "c2"])
    alpha = [[2.5, 3.0], [4.0, 5.0]]
    scale = [[1.0, 2.0], [0.5, 1.5]]
    d2 = Lomax(alpha=alpha, scale=scale, index=index, columns=columns)
    x_df = pd.DataFrame([[-1.0, 0.5], [0.0, 3.0]], index=index, columns=columns)

    expected_self = pd.DataFrame(
        {
            "energy": [
                Lomax(2.5, 1.0).energy() + Lomax(3.0, 2.0).energy(),
                Lomax(4.0, 0.5).energy() + Lomax(5.0, 1.5).energy(),
            ]
        },
        index=index,
    )
    expected_x = pd.DataFrame(
        {
            "energy": [
                Lomax(2.5, 1.0).energy(-1.0) + Lomax(3.0, 2.0).energy(0.5),
                Lomax(4.0, 0.5).energy(0.0) + Lomax(5.0, 1.5).energy(3.0),
            ]
        },
        index=index,
    )

    pd.testing.assert_frame_equal(d2.energy(), expected_self)
    pd.testing.assert_frame_equal(d2.energy(x_df), expected_x)
