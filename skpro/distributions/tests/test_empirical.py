"""Tests for Empirical distributions."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions.empirical import Empirical
from skpro.distributions.qpd_empirical import QPD_Empirical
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


def _pmf_expected(dist, x, ix=None, col=None):
    """Compute pmf at x by looping over the rows of spl, as independent reference."""
    hit, total = 0.0, 0.0
    for i, key in enumerate(dist.spl.index):
        if ix is not None and key[1:] != (ix if isinstance(ix, tuple) else (ix,)):
            continue
        value = dist.spl.iloc[i]
        if dist.spl.ndim > 1:
            value = value.iloc[0] if col is None else value[col]
        weight = 1.0 if dist.weights is None else dist.weights.iloc[i]
        hit += weight * (value == x)
        total += weight
    return hit / total


SKIP_PMF = pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)


@SKIP_PMF
@pytest.mark.parametrize("as_frame", [False, True])
@pytest.mark.parametrize("weights", [None, [2, 1, 0, 3, 5]])
def test_empirical_pmf_scalar(weights, as_frame):
    """Test pmf of scalar Empirical, with repeated values, unnormalized weights."""
    spl = pd.Series([3, 1, 4, 2.5, 3])
    spl = spl.to_frame() if as_frame else spl
    dist = Empirical(spl, weights=None if weights is None else pd.Series(weights))

    support = [1, 2.5, 3, 4]
    if weights is None:
        expected = np.array([1, 1, 2, 1]) / 5
    else:
        expected = np.array([1, 3, 7, 0]) / 11

    pmf = np.array([dist.pmf(x) for x in support])
    np.testing.assert_allclose(pmf, expected)
    np.testing.assert_allclose([_pmf_expected(dist, x) for x in support], expected)
    np.testing.assert_allclose(np.cumsum(pmf), [dist.cdf(x) for x in support])

    # between, below, above the samples
    for x in [2, 0, 5]:
        assert dist.pmf(x) == 0
        assert dist.log_pmf(x) == -np.inf
    np.testing.assert_allclose(dist.log_pmf(3), np.log(expected[2]))


@SKIP_PMF
@pytest.mark.parametrize(
    "weight, dtype", [(2**62, "int64"), (2**63, "uint64"), (40000, "float16")]
)
def test_empirical_pmf_cdf_weights_overflow(weight, dtype):
    """Test pmf and cdf if the sum of weights overflows the dtype of weights."""
    idx = pd.MultiIndex.from_product([[0, 1, 2, 3], [0]])
    spl = pd.DataFrame({"a": [1, 2, 2, 3]}, index=idx)
    weights = pd.Series([weight] * 4, index=idx, dtype=dtype)

    dist_scalar = Empirical(spl["a"].droplevel(1), weights=weights.droplevel(1))
    dist_2d = Empirical(spl, weights=weights)

    for x, pmf, cdf in [(1, 0.25, 0.25), (2, 0.5, 0.75), (3, 0.25, 1)]:
        for dist in [dist_scalar, dist_2d]:
            np.testing.assert_allclose(dist.pmf(x), pmf)
            np.testing.assert_allclose(dist.log_pmf(x), np.log(pmf))
            np.testing.assert_allclose(dist.cdf(x), cdf)


def _pmf_test_dists():
    """Return 2D distributions with repeated values, and with unequal weights."""
    dists = []
    levels = {
        "simple": [[0, 1, 2, 3], [2, 0, 1]],
        "hierarchical": [[0, 1, 2, 3], ["a", "b"], [1, 0]],
    }
    for name, level in levels.items():
        idx = pd.MultiIndex.from_product(level)
        rng = np.random.default_rng(42)
        # only 3 distinct values in 4 samples, so every entry has repeated values
        spl = pd.DataFrame(
            rng.integers(0, 3, size=(len(idx), 2)), index=idx, columns=["a", "b"]
        )
        weights = pd.Series(rng.uniform(0.1, 5, size=len(idx)), index=idx)
        for wts in [None, weights]:
            for time_indep in [True, False]:
                dist = Empirical(spl, weights=wts, time_indep=time_indep)
                id_ = f"{name}-weighted={wts is not None}-time_indep={time_indep}"
                dists.append(pytest.param(dist, id=id_))

    # unequally spaced quantile points, not sorted, with a repeated quantile
    idx = pd.MultiIndex.from_product([[0.7, 0.1, 0.4], [0, 1]])
    spl = pd.DataFrame(
        [[2, 1], [2, 2], [0, 1], [1, 0], [2, 1], [1, 1]], index=idx, columns=["a", "b"]
    )
    for time_indep in [True, False]:
        dist = QPD_Empirical(spl, time_indep=time_indep)
        dists.append(pytest.param(dist, id=f"qpd-time_indep={time_indep}"))
    return dists


@SKIP_PMF
@pytest.mark.parametrize("dist", _pmf_test_dists())
def test_empirical_pmf_2d(dist):
    """Test pmf of 2D distributions, against reference, and jumps of the cdf."""
    index, columns = dist.index, dist.columns

    total = 0
    # support is 0, 1, 2, the other values are not samples
    for x in [-1, 0, 0.5, 1, 2, 3]:
        pmf = dist.pmf(x)
        expected = pd.DataFrame(
            [[_pmf_expected(dist, x, ix, col) for col in columns] for ix in index],
            index=index,
            columns=columns,
        )
        pd.testing.assert_frame_equal(pmf, expected, check_dtype=False)

        jump = dist.cdf(x) - dist.cdf(x - 0.25)
        np.testing.assert_allclose(pmf, jump, atol=1e-12)

        log_pmf = dist.log_pmf(x)
        np.testing.assert_allclose(np.exp(log_pmf), pmf)
        assert (np.isneginf(log_pmf) == (pmf == 0)).all(axis=None)
        total = total + pmf
    np.testing.assert_allclose(total, 1)

    # x with a different value per entry, and rows and columns in different order
    x = pd.DataFrame(
        np.arange(len(index) * 2).reshape(-1, 2) % 3, index=index, columns=columns
    )
    x = x.iloc[::-1, ::-1]
    expected = [[_pmf_expected(dist, x.at[i, c], i, c) for c in x] for i in x.index]
    expected = pd.DataFrame(expected, index=x.index, columns=x.columns)
    pd.testing.assert_frame_equal(dist.pmf(x), expected, check_dtype=False)


@SKIP_PMF
def test_qpd_empirical_pmf_weights():
    """Test pmf of QPD_Empirical against the weights stated in its docstring."""
    idx = pd.MultiIndex.from_product([[0.1, 0.4, 0.7], [0]])
    dist = QPD_Empirical(pd.DataFrame({"a": [1.0, 2.0, 5.0]}, index=idx))

    # w_i = (p_{i+1} - p_{i-1}) / 2, with p_0 = -p_1, p_{N+1} = 2 - p_N
    for x, expected in [(1, 0.25), (2, 0.3), (5, 0.45), (3, 0)]:
        np.testing.assert_allclose(dist.pmf(x), [[expected]])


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
