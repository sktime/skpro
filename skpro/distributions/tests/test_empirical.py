"""Tests for Empirical distributions."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions.empirical import Empirical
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


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_sample_joint_incomplete_grid():
    """Joint sampling rejects incomplete grids instead of biasing draws."""
    # no sample index is present for both instances
    idx = pd.MultiIndex.from_tuples(
        [(0, 0), (1, 0), (2, 1)], names=["sample", "instance"]
    )
    spl = pd.DataFrame({"a": [0.0, 2.0, 4.0]}, index=idx)
    dist = Empirical(
        spl, time_indep=False, index=pd.RangeIndex(2), columns=pd.Index(["a"])
    )
    with pytest.raises(ValueError, match="incomplete"):
        dist.sample(5)

    # partially overlapping grid: instance 0 has s0=1, s1=2 (mean 1.5),
    # instance 1 has only s0=5. Restricting joint draws to the complete
    # row would always return 1 for instance 0, biasing its marginal,
    # so joint sampling must raise, weighted or not.
    idx = pd.MultiIndex.from_tuples(
        [(0, 0), (0, 1), (1, 0)], names=["sample", "instance"]
    )
    spl = pd.DataFrame({"a": [1.0, 5.0, 2.0]}, index=idx)
    weights = pd.Series([1.0, 1.0, 1.0], index=idx)
    for w in [None, weights]:
        dist = Empirical(
            spl,
            weights=w,
            time_indep=False,
            index=pd.RangeIndex(2),
            columns=pd.Index(["a"]),
        )
        assert dist.mean().loc[0, "a"] == 1.5
        with pytest.raises(ValueError, match="incomplete"):
            dist.sample(10)

    # independent sampling stays available for the ragged grid and
    # draws both of instance 0's rows
    dist = Empirical(spl, index=pd.RangeIndex(2), columns=pd.Index(["a"]))
    sample = dist.sample(50)
    assert not sample.isna().any().any()
    assert set(sample.xs(0, level=1)["a"]) == {1.0, 2.0}
    assert (sample.xs(1, level=1)["a"] == 5.0).all()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_sample_zero_weight_ragged_instance():
    """Zero-weight fallback draws only rows the instance has, see #1428."""
    idx = pd.MultiIndex.from_tuples(
        [(0, 0), (1, 0), (0, 1)], names=["sample", "instance"]
    )
    spl = pd.DataFrame({"a": [1.0, 2.0, 5.0]}, index=idx)
    weights = pd.Series([1.0, 1.0, 0.0], index=idx)
    dist = Empirical(
        spl, weights=weights, index=pd.RangeIndex(2), columns=pd.Index(["a"])
    )

    sample = dist.sample(50)

    assert not sample.isna().any().any()
    assert (sample.xs(1, level=1)["a"] == 5.0).all()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_sample_preserves_large_int_support():
    """Complete and ragged grids keep exact int64 support, see #1428."""
    value = 9007199254740993  # 2**53 + 1, not representable as float64

    idx = pd.MultiIndex.from_product([[0], [0, 1]], names=["sample", "instance"])
    spl = pd.DataFrame({"a": np.array([value, value], dtype=np.int64)}, index=idx)
    dist = Empirical(spl, index=pd.RangeIndex(2), columns=pd.Index(["a"]))

    sample = dist.sample(3)

    assert sample["a"].dtype == np.int64
    assert sample["a"].tolist() == [value] * 6

    # ragged grid: float padding must not round even the complete row
    idx = pd.MultiIndex.from_tuples(
        [(0, 0), (0, 1), (1, 0)], names=["sample", "instance"]
    )
    spl = pd.DataFrame(
        {"a": np.array([value, value, value], dtype=np.int64)}, index=idx
    )
    dist = Empirical(spl, index=pd.RangeIndex(2), columns=pd.Index(["a"]))

    sample = dist.sample(10)

    assert sample["a"].dtype == np.int64
    assert sample["a"].tolist() == [value] * 20
    single = dist.sample()
    assert single["a"].dtype == np.int64
    assert single["a"].tolist() == [value, value]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_sample_excludes_unmatched_instances():
    """Support rows outside ``index`` must not overwrite sampled rows."""
    idx = pd.MultiIndex.from_tuples(
        [(0, 0), (0, 1), (0, 2), (1, 0)], names=["sample", "instance"]
    )
    spl = pd.DataFrame({"a": [1, 10, 99, 2]}, index=idx)
    dist = Empirical(spl, index=pd.RangeIndex(2), columns=pd.Index(["a"]))

    sample = dist.sample(50)

    assert sample["a"].dtype == np.int64
    assert set(sample.xs(0, level=1)["a"]) == {1, 2}
    assert (sample.xs(1, level=1)["a"] == 10).all()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_sample_genuine_nan_rows():
    """Genuine NaN support rows are sampled, not treated as padding."""
    # every row has NaN in column "a", valid values in column "b"
    idx = pd.MultiIndex.from_tuples(
        [(0, 0), (1, 0), (0, 1)], names=["sample", "instance"]
    )
    spl = pd.DataFrame({"a": [np.nan, np.nan, 3.0], "b": [1.0, 2.0, 4.0]}, index=idx)
    dist = Empirical(spl, index=pd.RangeIndex(2), columns=pd.Index(["a", "b"]))

    sample = dist.sample(50)

    assert set(sample.xs(0, level=1)["b"]) <= {1.0, 2.0}
    assert (sample.xs(1, level=1)["b"] == 4.0).all()

    # an instance whose support is NaN in every column is still present:
    # its draws are the genuine all-NaN rows, not padding or an error
    idx = pd.MultiIndex.from_tuples(
        [(0, 0), (1, 0), (0, 1)], names=["sample", "instance"]
    )
    spl = pd.DataFrame(
        {"a": [np.nan, np.nan, 3.0], "b": [np.nan, np.nan, 4.0]}, index=idx
    )
    dist = Empirical(spl, index=pd.RangeIndex(2), columns=pd.Index(["a", "b"]))

    sample = dist.sample(50)

    assert sample.xs(0, level=1).isna().all().all()
    assert (sample.xs(1, level=1)["a"] == 3.0).all()
    assert (sample.xs(1, level=1)["b"] == 4.0).all()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_missing_weight_label_rejected():
    """A support label absent from weights raises; explicit NaN does not."""
    idx = pd.MultiIndex.from_product([[0, 1], [0, 1]], names=["sample", "instance"])
    spl = pd.DataFrame({"a": [1.0, 10.0, 2.0, 20.0]}, index=idx)

    # no weight for (1, 1): malformed, must not silently alter joint draws
    weights_missing = pd.Series([1.0, 1.0, 1.0], index=idx[:3])
    for skip_init_sorted in [False, True]:
        with pytest.raises(ValueError, match="missing labels"):
            Empirical(
                spl,
                weights=weights_missing,
                time_indep=False,
                skip_init_sorted=skip_init_sorted,
                index=pd.RangeIndex(2),
                columns=pd.Index(["a"]),
            )

    # an explicitly supplied NaN weight keeps its existing handling
    weights_nan = pd.Series([1.0, 1.0, 1.0, np.nan], index=idx)
    dist = Empirical(
        spl,
        weights=weights_nan,
        time_indep=False,
        index=pd.RangeIndex(2),
        columns=pd.Index(["a"]),
    )
    sample = dist.sample(10)
    assert not sample.isna().any().any()
    assert set(sample.xs(0, level=1)["a"]) <= {1.0, 2.0}


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_sample_duplicate_column_labels():
    """Ragged sampling restores dtypes by position, not label, see #1428."""
    idx = pd.MultiIndex.from_tuples(
        [(0, 0), (0, 1), (1, 0)], names=["sample", "instance"]
    )
    spl = pd.concat(
        [
            pd.DataFrame({"a": [1, 10, 2]}, index=idx),
            pd.DataFrame({"a": [1.5, 10.5, 2.5]}, index=idx),
        ],
        axis=1,
    )
    assert spl.dtypes.tolist() == [np.dtype("int64"), np.dtype("float64")]
    dist = Empirical(
        spl,
        index=pd.RangeIndex(2),
        columns=pd.Index(["a", "a"]),
        skip_init_sorted=True,
    )

    sample = dist.sample(50)

    # casting the int column by label would also truncate the float one
    assert sample.dtypes.tolist() == [np.dtype("int64"), np.dtype("float64")]
    rows_inst1 = sample.xs(1, level=1)
    assert (rows_inst1.iloc[:, 0] == 10).all()
    assert (rows_inst1.iloc[:, 1] == 10.5).all()
    rows_inst0 = {tuple(row) for row in sample.xs(0, level=1).itertuples(index=False)}
    assert rows_inst0 <= {(1, 1.5), (2, 2.5)}


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_sample_disjoint_labels_linear_cache():
    """Disjoint sample labels must not build a quadratic dense grid, #1428."""
    n_instances, rows_per_instance = 50, 3
    tuples = [
        (i * rows_per_instance + j, i)
        for i in range(n_instances)
        for j in range(rows_per_instance)
    ]
    idx = pd.MultiIndex.from_tuples(tuples, names=["sample", "instance"])
    spl = pd.DataFrame({"a": np.arange(len(idx), dtype=float)}, index=idx)
    weights = pd.Series(np.ones(len(idx)), index=idx)
    dist = Empirical(
        spl,
        weights=weights,
        index=pd.RangeIndex(n_instances),
        columns=pd.Index(["a"]),
        skip_init_sorted=True,
    )

    sample = dist.sample(5)

    assert sample.shape == (5 * n_instances, 1)
    # independent sampling gathers per-instance rows only: no dense
    # (n_labels, n_instances) support/weights/presence grid is built,
    # and the per-instance cache holds exactly the input rows
    assert dist._spl_array is None
    assert dist._weights_array is None
    assert dist._spl_present is None
    values, weights_list, complete = dist._per_instance
    assert not complete
    assert sum(len(v) for v in values) == len(idx)
    assert sum(len(w) for w in weights_list) == len(idx)
    # each instance draws only its own support rows
    for i in range(n_instances):
        drawn = set(sample.xs(i, level=1)["a"])
        own = {float(i * rows_per_instance + j) for j in range(rows_per_instance)}
        assert drawn <= own
