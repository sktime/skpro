"""Tests for the histogram quantile-parameterized distribution."""

import warnings

import numpy as np
import pandas as pd
import pytest

from skpro.distributions.qpd_histogram import HistogramQPD
from skpro.tests.test_switch import run_test_for_class


def _qpd(knots, p=(0.1, 0.4, 0.6, 0.9), tails="uniform"):
    """Return a 1x1 HistogramQPD with quantile values ``knots`` at points ``p``."""
    idx = pd.MultiIndex.from_product([list(p), [0]])
    return HistogramQPD(pd.DataFrame({"y": knots}, index=idx), tails=tails)


def _ppf(dist, levels):
    return np.array([dist.ppf(a).iloc[0, 0] for a in levels])


@pytest.mark.skipif(
    not run_test_for_class(HistogramQPD),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "knots, level, expected",
    [
        ([0.0, 1.0, 2.0, 2.0], 0.95, 2.0),  # tied top knots: was inf
        ([0.0, 0.0, 1.0, 2.0], 0.05, 0.0),  # tied bottom knots: was 0.25
        ([0.0, 1.0, 1.0, 2.0], 0.5, 1.0),  # tied interior knots: was 1.3333
    ],
)
def test_ppf_tied_knots(knots, level, expected):
    """Tied quantile values are a point mass, the ppf must stay on it."""
    dist = _qpd(knots)
    assert np.isclose(dist.ppf(level).iloc[0, 0], expected)

    levels = np.linspace(0.001, 0.999, 999)
    ppf = _ppf(dist, levels)
    assert np.all(np.isfinite(ppf))
    assert np.all(np.diff(ppf) >= 0), "ppf must be non-decreasing"


@pytest.mark.skipif(
    not run_test_for_class(HistogramQPD),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("tails", ["uniform", "none"])
def test_ppf_inverts_cdf(tails):
    """For strictly increasing knots, cdf(ppf(u)) == u, also at small scale."""
    for scale in [1.0, 1e-5]:
        dist = _qpd(scale * np.array([1.0, 2.0, 4.0, 5.0]), tails=tails)
        for u in [0.01, 0.1, 0.25, 0.5, 0.75, 0.99]:
            x = dist.ppf(u)
            assert np.isclose(dist.cdf(x).iloc[0, 0], u)


@pytest.mark.skipif(
    not run_test_for_class(HistogramQPD),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_ppf_matches_quantile_points():
    """With uniform tails, the ppf returns the given quantiles exactly."""
    p, knots = [0.1, 0.4, 0.6, 0.9], [1e-5, 2e-5, 3e-5, 4e-5]
    dist = _qpd(knots, p=p)
    assert np.allclose(_ppf(dist, p), knots, rtol=1e-12, atol=0)


@pytest.mark.skipif(
    not run_test_for_class(HistogramQPD),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_tied_end_knots_no_warning():
    """Tied end knots must not divide by zero when building the tails."""
    with warnings.catch_warnings():
        warnings.simplefilter("error", RuntimeWarning)
        _qpd([0.0, 0.0, 1.0, 1.0])


@pytest.mark.skipif(
    not run_test_for_class(HistogramQPD),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_sample_not_rounded():
    """Samples use the same quantile function as ppf, so small values stay nonzero."""
    dist = _qpd([1e-5, 2e-5, 3e-5, 4e-5])
    np.random.seed(0)
    spl = dist.sample(100).to_numpy()
    assert np.all(spl >= dist.ppf(0).iloc[0, 0])
    assert np.all(spl <= dist.ppf(1).iloc[0, 0])
    assert np.all(spl > 0)
