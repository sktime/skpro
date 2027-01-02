"""Regression tests for HistBinnedProbaRegressor integer bin construction."""

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import HistGradientBoostingClassifier
from sklearn.tree import DecisionTreeClassifier

from skpro.distributions import Histogram
from skpro.regression.binned import HistBinnedProbaRegressor


@pytest.mark.parametrize(
    "offset, scale",
    [
        (-10.0, 2.0),
        (10.0, 2.0),
        (0.0, 5.0),
        (-100.0, 0.05),
        (1000.0, 0.1),
        (1e6, 1.0),
        (-1e6, 1.0),
    ],
)
def test_int_bins_cover_range_and_scale_with_spread(offset, scale):
    """Integer bins should cover y regardless of sign and scale with spread."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"x": rng.randn(200)})
    y_vals = offset + scale * rng.randn(200)
    y = pd.DataFrame({"y": y_vals})

    reg = HistBinnedProbaRegressor(
        HistGradientBoostingClassifier(random_state=0), bins=10
    ).fit(X, y)

    bins = reg._bins
    y_min = float(y_vals.min())
    y_max = float(y_vals.max())
    spread = y_max - y_min

    assert np.all(np.diff(bins) > 0)
    assert bins[0] < y_min
    assert bins[-1] > y_max
    np.testing.assert_allclose(bins[-1] - bins[0], spread * 1.002, rtol=1e-9)

    pred_proba = reg.predict_proba(X)
    pred_var = float(pred_proba.var().iloc[:, 0].mean())
    y_var = float(np.var(y_vals, ddof=1))
    assert np.isfinite(pred_var)
    assert 0.3 * y_var < pred_var < 2.5 * y_var


def test_int_bins_offset_invariance():
    """Shifting y by a large constant should not distort bin widths or variance."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"x": rng.randn(200)})
    base = rng.randn(200)

    reg_base = HistBinnedProbaRegressor(
        HistGradientBoostingClassifier(random_state=0), bins=10
    ).fit(X, pd.DataFrame({"y": base}))
    reg_shifted = HistBinnedProbaRegressor(
        HistGradientBoostingClassifier(random_state=0), bins=10
    ).fit(X, pd.DataFrame({"y": base + 1e6}))

    np.testing.assert_allclose(
        np.diff(reg_shifted._bins), np.diff(reg_base._bins), rtol=1e-6
    )

    var_base = float(reg_base.predict_proba(X).var().iloc[:, 0].mean())
    var_shifted = float(reg_shifted.predict_proba(X).var().iloc[:, 0].mean())
    np.testing.assert_allclose(var_shifted, var_base, rtol=1e-4)


@pytest.mark.parametrize("const_val", [-5.0, 0.0, 5.0])
def test_int_bins_constant_targets(const_val):
    """Constant negative, zero, and positive targets should fit and predict."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"x": rng.randn(50)})
    y = pd.DataFrame({"y": np.full(50, const_val)})

    # HistGradientBoostingClassifier fails on single-class targets in sklearn.
    reg = HistBinnedProbaRegressor(DecisionTreeClassifier(random_state=0), bins=10).fit(
        X, y
    )

    bins = reg._bins
    assert len(bins) == 11
    assert np.all(np.diff(bins) > 0)
    assert bins[0] < const_val < bins[-1]

    pred_proba = reg.predict_proba(X)
    pred_mean = pred_proba.mean().iloc[:, 0]
    pred_var = pred_proba.var().iloc[:, 0]
    assert np.all(np.isfinite(pred_mean))
    assert np.all(np.isfinite(pred_var))
    np.testing.assert_allclose(
        pred_mean, const_val, atol=0.001 * max(abs(const_val), 1)
    )


def test_explicit_array_bins_preserved():
    """Explicit array bin boundaries should be preserved as provided."""
    rng = np.random.RandomState(0)
    X = pd.DataFrame({"x": rng.randn(60)})
    y = pd.DataFrame({"y": rng.uniform(0, 10, size=60)})
    explicit_bins = [0.0, 2.5, 5.0, 7.5, 10.0]

    reg = HistBinnedProbaRegressor(
        DecisionTreeClassifier(random_state=0), bins=explicit_bins
    ).fit(X, y)

    np.testing.assert_array_equal(reg._bins, explicit_bins)


@pytest.mark.parametrize(
    "y_vals",
    [
        np.array([1.0, 1.0 + 1e-13]),
        np.array([1e6, np.nextafter(1e6, np.inf)]),
    ],
)
def test_int_bins_near_constant_distinct_edges(y_vals):
    """Near-constant targets must still produce distinct, covering bin edges."""
    X = pd.DataFrame({"x": np.linspace(0, 1, len(y_vals))})
    y = pd.DataFrame({"y": y_vals})

    reg = HistBinnedProbaRegressor(DecisionTreeClassifier(random_state=0), bins=10).fit(
        X, y
    )

    bins = reg._bins
    assert len(bins) == 11
    assert np.all(np.diff(bins) > 0)
    assert bins[0] < y_vals.min()
    assert bins[-1] > y_vals.max()


def test_large_offset_variance_non_negative():
    """Narrow bins at large offsets must not suffer negative variance cancellation."""
    y_vals = np.linspace(1e9, 1e9 + 1.0, 20)
    X = pd.DataFrame({"x": np.linspace(0, 1, 20)})
    y = pd.DataFrame({"y": y_vals})

    reg = HistBinnedProbaRegressor(DecisionTreeClassifier(random_state=0), bins=10).fit(
        X, y
    )

    pred_var = reg.predict_proba(X).var().iloc[:, 0].to_numpy()
    expected_bin_var = np.diff(reg._bins)[0] ** 2 / 12.0
    assert np.all(pred_var > 0)
    np.testing.assert_allclose(pred_var, expected_bin_var, rtol=1e-4)


@pytest.mark.parametrize(
    "bins, bin_mass, expected_var",
    [
        ([-1e154, 0.0, 1e154], [0.999, 0.001], 8.433233333333334e306),
        ([-1e154, 0.0, 1e154], [1.0, 0.0], 8.333333333333333e306),
        (
            list(np.linspace(1e12, 1e12 + 1.0, 11)),
            [0.0] * 4 + [1.0] + [0.0] * 5,
            (
                np.linspace(1e12, 1e12 + 1.0, 11)[5]
                - np.linspace(1e12, 1e12 + 1.0, 11)[4]
            )
            ** 2
            / 12.0,
        ),
        (
            [0.0, 1.0, 1.4e162],
            [1.0 - 5e-324, 5e-324],
            3.3112288861628105,
        ),
    ],
)
def test_histogram_var_overflow_and_large_offset(bins, bin_mass, expected_var):
    """Histogram._var must avoid overflow, zero-mass NaN, and offset cancellation."""
    h_scalar = Histogram(bins=bins, bin_mass=bin_mass)
    h_array = Histogram(bins=[[bins]], bin_mass=[[bin_mass]], index=[0], columns=["y"])

    np.testing.assert_allclose(h_scalar._var(), expected_var, rtol=1e-12)
    np.testing.assert_allclose(h_array._var()[0, 0], expected_var, rtol=1e-12)


def test_histogram_var_dominant_mass_reference():
    """Tiny distant mass must not round away the variance of the dominant bin."""
    bins = [-1e16, -1e16 + 2.0, 0.0, 1.0]
    bin_mass = [1e-36, 0.0, 1.0]
    expected_var = 0.08343333333333333

    h_scalar = Histogram(bins=bins, bin_mass=bin_mass)
    h_array = Histogram(bins=[[bins]], bin_mass=[[bin_mass]], index=[0], columns=["y"])

    np.testing.assert_allclose(h_scalar._var(), expected_var, rtol=1e-12)
    np.testing.assert_allclose(h_array._var()[0, 0], expected_var, rtol=1e-12)


@pytest.mark.skipif(
    np.finfo(np.longdouble).max <= np.finfo(np.float64).max,
    reason="platform longdouble is not wider than float64",
)
def test_histogram_var_preserves_longdouble():
    """Extended-precision floating-point bins should not be narrowed to float64."""
    bins = np.array([0, 1e200], dtype=np.longdouble)
    bin_mass = np.array([1.0], dtype=np.longdouble)
    expected_var = (bins[1] - bins[0]) ** 2 / np.longdouble(12.0)

    h_scalar = Histogram(bins=bins, bin_mass=bin_mass)
    h_array = Histogram(bins=[[bins]], bin_mass=[[bin_mass]], index=[0], columns=["y"])

    assert np.isfinite(h_scalar._var())
    assert np.isfinite(h_array._var()[0, 0])
    np.testing.assert_allclose(h_scalar._var(), expected_var, rtol=1e-12)
    np.testing.assert_allclose(h_array._var()[0, 0], expected_var, rtol=1e-12)
