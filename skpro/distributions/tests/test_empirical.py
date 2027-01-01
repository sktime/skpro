"""Tests for Empirical distributions."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions.empirical import Empirical, _cdf_np, _ppf_np
from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_iat_index():
    """Test that the index is correctly set after iat call."""
    spl_idx = pd.MultiIndex.from_product([[0, 1], [0, 1, 2]], names=["sample", "time"])
    spl = pd.DataFrame(
        [[0, 1], [2, 3], [10, 11], [6, 7], [8, 9], [4, 5]],
        index=spl_idx,
        columns=["a", "b"],
    )
    emp = Empirical(spl, columns=["a", "b"])

    emp_iat = emp.iat[0, 0]
    assert emp_iat.shape == ()

    assert not isinstance(emp_iat.spl.index, pd.MultiIndex)
    assert (emp_iat.spl.index == [0, 1]).all()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_skip_init_sorted():
    """Test that skip_init_sorted parameter works correctly."""
    spl_idx = pd.MultiIndex.from_product(
        [[0, 1, 2], [0, 1, 2]], names=["sample", "time"]
    )
    np.random.seed(42)
    spl = pd.DataFrame(
        np.random.randn(9, 2),
        index=spl_idx,
        columns=["a", "b"],
    )

    emp_sorted = Empirical(spl, skip_init_sorted=False)
    emp_lazy = Empirical(spl, skip_init_sorted=True)

    pd.testing.assert_index_equal(emp_sorted.index, emp_lazy.index)
    pd.testing.assert_index_equal(emp_sorted.columns, emp_lazy.columns)
    pd.testing.assert_frame_equal(emp_sorted.mean(), emp_lazy.mean())
    pd.testing.assert_frame_equal(emp_sorted.var(), emp_lazy.var())
    x = pd.DataFrame([[1, 1], [0, 0], [2, 2]], index=[0, 1, 2], columns=["a", "b"])
    pd.testing.assert_frame_equal(emp_sorted.cdf(x), emp_lazy.cdf(x))
    p = pd.DataFrame(
        [[0.5, 0.5], [0.1, 0.9], [0.9, 0.1]], index=[0, 1, 2], columns=["a", "b"]
    )
    pd.testing.assert_frame_equal(emp_sorted.ppf(p), emp_lazy.ppf(p))
    spl_scalar = pd.Series([1, 2, 3, 4, 3])
    emp_sorted_scalar = Empirical(spl_scalar, skip_init_sorted=False)
    emp_lazy_scalar = Empirical(spl_scalar, skip_init_sorted=True)

    assert emp_sorted_scalar.mean() == emp_lazy_scalar.mean()
    assert emp_sorted_scalar.var() == emp_lazy_scalar.var()
    assert emp_sorted_scalar.cdf(2.5) == emp_lazy_scalar.cdf(2.5)


def test_empirical_ppf_at_upper_probability():
    """The upper quantile is defined even when normalized weights round down."""
    samples = pd.Series(range(10))
    distribution = Empirical(samples)

    assert distribution.ppf(1.0) == 9
    assert distribution.ppf(0.9) == 8
    assert Empirical(pd.Series(range(1, 21))).ppf(0.5) == 10
    emp_10 = Empirical(pd.Series(range(1, 11)))
    assert emp_10.ppf(emp_10.cdf(3)) == 3


def test_weighted_empirical_ppf_at_upper_probability():
    """A zero-weight sample above the support does not change its upper bound."""
    index = pd.Index(["first", "second"], name="time")
    sample_index = pd.MultiIndex.from_product(
        [range(11), index], names=["sample", "time"]
    )
    values = np.repeat(np.arange(11), len(index))
    samples = pd.DataFrame({"a": values, "b": values + 20}, index=sample_index)
    weights = pd.Series(np.repeat([1] * 10 + [0], len(index)), index=sample_index)
    distribution = Empirical(samples, weights=weights)
    probabilities = pd.DataFrame(1.0, index=index, columns=samples.columns)
    expected = pd.DataFrame({"a": [9, 9], "b": [29, 29]}, index=index)

    pd.testing.assert_frame_equal(distribution.ppf(probabilities), expected)


def test_empirical_cdf_uint64_support():
    """Mixed signed/unsigned comparisons in _cdf_np do not lose integer precision."""
    spl = np.array([2**53 + 1], dtype="uint64")
    assert _cdf_np(spl, np.array(2**53, dtype=np.int64)) == 0.0
    assert _cdf_np(spl, np.array(2**53 + 1, dtype="uint64")) == 1.0


def test_empirical_ppf_one_with_dominant_weight():
    """Large integer weights do not discard small positive tail weights."""
    spl = np.array([0, 1, 2])
    weights = np.array([2**53, 1, 1], dtype=np.int64)
    assert _cdf_np(spl, 0, weights=weights) == (2**53) / (2**53 + 2)
    assert _ppf_np(spl, np.nextafter(1.0, 0.0), weights=weights) == 1
    assert _ppf_np(spl, 1.0, weights=weights) == 2
    assert _ppf_np(spl, 1.0, weights=np.array([2**53, 1, 0], dtype=np.int64)) == 1


def test_empirical_uint64_weights_no_overflow():
    """Large uint64 weights do not wrap during cumulative normalization."""
    spl = np.array([0, 1, 2])
    weights = np.array([2**63, 2**63, 2**62], dtype=np.uint64)
    assert _ppf_np(spl, 0.1, weights=weights) == 0
    assert _cdf_np(spl, 0, weights=weights) == 0.4


def test_empirical_nullable_int_weights():
    """Labeled Empirical handles pandas nullable Int64 weights in cdf and ppf."""
    idx = pd.MultiIndex.from_product([[0, 1, 2], ["t0"]], names=["sample", "time"])
    samples = pd.DataFrame({"a": [0, 1, 2]}, index=idx)
    weights = pd.Series([2, 1, 1], index=idx, dtype="Int64")
    dist = Empirical(samples, weights=weights)
    assert dist.cdf(pd.DataFrame({"a": [0]}, index=["t0"])).iloc[0, 0] == 0.5
    assert dist.ppf(pd.DataFrame({"a": [0.75]}, index=["t0"])).iloc[0, 0] == 1
    assert dist.ppf(pd.DataFrame({"a": [1.0]}, index=["t0"])).iloc[0, 0] == 2


def test_empirical_middle_quantile_and_cdf_roundtrip():
    """Unweighted Empirical ppf matches exact middle levels and cdf roundtrip."""
    assert Empirical(pd.Series(range(1, 11))).ppf(0.9) == 9
    assert Empirical(pd.Series(range(1, 21))).ppf(0.5) == 10
    assert Empirical(pd.Series(range(1, 101))).ppf(0.1) == 10
    dist = Empirical(pd.Series(range(1, 11)))
    assert dist.ppf(dist.cdf(3)) == 3
