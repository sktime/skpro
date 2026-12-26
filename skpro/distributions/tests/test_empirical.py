"""Tests for Empirical distributions."""

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies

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


def _make_empirical_pair(
    uniq_index,
    dup_index,
    values,
    weights=None,
    columns=None,
    skip_init_sorted=False,
):
    """Build matching unique-index and duplicate-index Empirical instances."""
    if columns is None:
        columns = ["t"]
    n_spl = len(next(iter(values.values()))) // len(uniq_index)
    spl_ids = list(range(n_spl))

    idx_uniq = pd.MultiIndex.from_product([spl_ids, uniq_index])
    idx_dup = pd.MultiIndex.from_product([spl_ids, dup_index])
    spl_uniq = pd.DataFrame(values, index=idx_uniq, columns=columns)
    spl_dup = pd.DataFrame(values, index=idx_dup, columns=columns)

    w_uniq = None
    w_dup = None
    if weights is not None:
        w_uniq = pd.Series(weights, index=idx_uniq)
        w_dup = pd.Series(weights, index=idx_dup)

    emp_uniq = Empirical(
        spl_uniq,
        weights=w_uniq,
        index=pd.Index(uniq_index),
        columns=columns,
        skip_init_sorted=skip_init_sorted,
    )
    emp_dup = Empirical(
        spl_dup,
        weights=w_dup,
        index=pd.Index(dup_index),
        columns=columns,
        skip_init_sorted=skip_init_sorted,
    )
    return emp_uniq, emp_dup


def _assert_frame_values_and_index(res_dup, res_uniq, expected_index):
    """Assert duplicate-index DataFrame keeps its index and matches unique values."""
    pd.testing.assert_index_equal(res_dup.index, expected_index)
    pd.testing.assert_frame_equal(
        res_dup.reset_index(drop=True),
        res_uniq.reset_index(drop=True),
    )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("use_weights", [False, True])
@pytest.mark.parametrize("skip_init_sorted", [False, True])
def test_empirical_duplicate_index_matches_unique(use_weights, skip_init_sorted):
    """Test Empirical with duplicate index labels matches unique-index results."""
    uniq_idx = pd.Index([0, 1])
    dup_idx = pd.Index([0, 0])
    values = {"t": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0]}
    weights = [1.0, 4.0, 2.0, 1.0, 3.0, 5.0] if use_weights else None

    emp_uniq, emp_dup = _make_empirical_pair(
        uniq_idx,
        dup_idx,
        values,
        weights=weights,
        skip_init_sorted=skip_init_sorted,
    )

    pd.testing.assert_index_equal(emp_dup.index, dup_idx)
    _assert_frame_values_and_index(emp_dup.mean(), emp_uniq.mean(), dup_idx)
    _assert_frame_values_and_index(emp_dup.var(), emp_uniq.var(), dup_idx)
    _assert_frame_values_and_index(emp_dup.energy(), emp_uniq.energy(), dup_idx)

    x_arr = np.array([[2.0], [20.0]])
    x_uniq = pd.DataFrame(x_arr, index=uniq_idx, columns=["t"])
    x_dup = pd.DataFrame(x_arr, index=dup_idx, columns=["t"])
    _assert_frame_values_and_index(emp_dup.cdf(2.0), emp_uniq.cdf(2.0), dup_idx)
    _assert_frame_values_and_index(emp_dup.cdf(x_arr), emp_uniq.cdf(x_arr), dup_idx)
    _assert_frame_values_and_index(emp_dup.cdf(x_dup), emp_uniq.cdf(x_uniq), dup_idx)
    _assert_frame_values_and_index(
        emp_dup.energy(x_arr), emp_uniq.energy(x_arr), dup_idx
    )
    _assert_frame_values_and_index(
        emp_dup.energy(x_dup), emp_uniq.energy(x_uniq), dup_idx
    )

    p_arr = np.array([[0.3], [0.7]])
    p_uniq = pd.DataFrame(p_arr, index=uniq_idx, columns=["t"])
    p_dup = pd.DataFrame(p_arr, index=dup_idx, columns=["t"])
    _assert_frame_values_and_index(emp_dup.ppf(0.5), emp_uniq.ppf(0.5), dup_idx)
    _assert_frame_values_and_index(emp_dup.ppf(p_dup), emp_uniq.ppf(p_uniq), dup_idx)
    _assert_frame_values_and_index(
        emp_dup.quantile([0.25, 0.75]),
        emp_uniq.quantile([0.25, 0.75]),
        dup_idx,
    )

    row_supports = [{1.0, 2.0, 3.0}, {10.0, 20.0, 30.0}]
    one_spl = emp_dup.sample(None)
    pd.testing.assert_index_equal(one_spl.index, dup_idx)
    assert set(one_spl.columns) == {"t"}
    for i, sup in enumerate(row_supports):
        assert one_spl.iloc[i, 0] in sup

    multi_spl = emp_dup.sample(5)
    expected_mi = pd.MultiIndex.from_arrays(
        [np.repeat(np.arange(5), 2), np.tile(dup_idx, 5)]
    )
    pd.testing.assert_index_equal(multi_spl.index, expected_mi)
    for s in range(5):
        for i, sup in enumerate(row_supports):
            assert multi_spl.iloc[s * 2 + i, 0] in sup

    _assert_frame_values_and_index(
        emp_dup.iloc[[0]].mean(), emp_uniq.iloc[[0]].mean(), pd.Index([0])
    )
    _assert_frame_values_and_index(
        emp_dup.iloc[[1]].mean(), emp_uniq.iloc[[1]].mean(), pd.Index([0])
    )
    _assert_frame_values_and_index(
        emp_dup.iloc[[1, 0]].mean(), emp_uniq.iloc[[1, 0]].mean(), dup_idx
    )
    _assert_frame_values_and_index(
        emp_dup.head(1).mean(), emp_uniq.head(1).mean(), pd.Index([0])
    )
    _assert_frame_values_and_index(
        emp_dup.tail(1).mean(), emp_uniq.tail(1).mean(), pd.Index([0])
    )
    assert emp_dup.iat[0, 0].mean() == emp_uniq.iat[0, 0].mean()
    assert emp_dup.iat[1, 0].mean() == emp_uniq.iat[1, 0].mean()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_duplicate_index_none_and_iloc_from_unique():
    """Test index=None with duplicates and duplicate row selection via iloc."""
    values = {"t": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0]}
    idx_uniq = pd.MultiIndex.from_product([[0, 1, 2], [0, 1]])
    idx_dup = pd.MultiIndex.from_product([[0, 1, 2], [0, 0]])
    emp_uniq = Empirical(pd.DataFrame(values, index=idx_uniq))
    emp_dup_none = Empirical(pd.DataFrame(values, index=idx_dup))

    pd.testing.assert_index_equal(emp_dup_none.index, pd.Index([0, 0]))
    _assert_frame_values_and_index(
        emp_dup_none.mean(), emp_uniq.mean(), pd.Index([0, 0])
    )
    _assert_frame_values_and_index(emp_dup_none.var(), emp_uniq.var(), pd.Index([0, 0]))

    rep = emp_uniq.iloc[[0, 0]]
    pd.testing.assert_index_equal(rep.index, pd.Index([0, 0]))
    expected_mean = pd.concat([emp_uniq.iloc[[0]].mean(), emp_uniq.iloc[[0]].mean()])
    _assert_frame_values_and_index(rep.mean(), expected_mean, pd.Index([0, 0]))


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_duplicate_index_reordered_spl():
    """Test matching order when spl rows are reordered.

    Repeated labels within each sample are matched to rows in order of appearance
    in ``spl``.
    """
    uniq_idx = pd.Index([0, 1])
    dup_idx = pd.Index([0, 0])
    values = {"t": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0]}
    weights = [1.0, 4.0, 2.0, 1.0, 3.0, 5.0]
    emp_uniq, emp_dup = _make_empirical_pair(uniq_idx, dup_idx, values, weights=weights)

    # Reorder sample blocks (sample 2, sample 0, sample 1) keeping within-sample order.
    sample_order = [4, 5, 0, 1, 2, 3]
    emp_sample_reordered = Empirical(
        emp_dup.spl.iloc[sample_order],
        weights=emp_dup.weights.iloc[sample_order],
        index=dup_idx,
        columns=["t"],
    )
    _assert_frame_values_and_index(
        emp_sample_reordered.mean(), emp_uniq.mean(), dup_idx
    )
    _assert_frame_values_and_index(emp_sample_reordered.var(), emp_uniq.var(), dup_idx)

    # Instance-major order (all samples for row 0, then all samples for row 1).
    inst_major_order = [0, 2, 4, 1, 3, 5]
    emp_inst_major = Empirical(
        emp_dup.spl.iloc[inst_major_order],
        weights=emp_dup.weights.iloc[inst_major_order],
        index=dup_idx,
        columns=["t"],
    )
    _assert_frame_values_and_index(emp_inst_major.mean(), emp_uniq.mean(), dup_idx)
    _assert_frame_values_and_index(emp_inst_major.var(), emp_uniq.var(), dup_idx)

    # Reversing spl flips the order of appearance within every sample, swapping rows.
    emp_reversed = Empirical(
        emp_dup.spl.iloc[::-1],
        weights=emp_dup.weights.iloc[::-1],
        index=dup_idx,
        columns=["t"],
    )
    _assert_frame_values_and_index(
        emp_reversed.mean(), emp_uniq.iloc[[1, 0]].mean(), dup_idx
    )
    _assert_frame_values_and_index(
        emp_reversed.var(), emp_uniq.iloc[[1, 0]].var(), dup_idx
    )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_duplicate_index_variants():
    """Test MultiIndex, single-row, unsorted, and string indexes with weights."""
    # Genuine 3-level MultiIndex with duplicate 2-level instance tuples.
    mi_uniq = pd.MultiIndex.from_tuples([("a", 0), ("b", 1), ("c", 2)])
    mi_dup = pd.MultiIndex.from_tuples([("a", 0), ("b", 1), ("a", 0)])
    spl_mi_uniq = pd.MultiIndex.from_tuples(
        [(s, l0, l1) for s in (0, 1, 2) for (l0, l1) in mi_uniq]
    )
    spl_mi_dup = pd.MultiIndex.from_tuples(
        [(s, l0, l1) for s in (0, 1, 2) for (l0, l1) in mi_dup]
    )
    vals_mi = {"t": [1.0, 10.0, 100.0, 2.0, 20.0, 200.0, 3.0, 30.0, 300.0]}
    w_mi = [1.0, 2.0, 3.0, 2.0, 1.0, 4.0, 3.0, 5.0, 2.0]

    emp_mi_uniq = Empirical(
        pd.DataFrame(vals_mi, index=spl_mi_uniq),
        weights=pd.Series(w_mi, index=spl_mi_uniq),
        index=mi_uniq,
        columns=["t"],
    )
    emp_mi_dup = Empirical(
        pd.DataFrame(vals_mi, index=spl_mi_dup),
        weights=pd.Series(w_mi, index=spl_mi_dup),
        index=mi_dup,
        columns=["t"],
    )
    _assert_frame_values_and_index(emp_mi_dup.mean(), emp_mi_uniq.mean(), mi_dup)
    _assert_frame_values_and_index(emp_mi_dup.var(), emp_mi_uniq.var(), mi_dup)
    _assert_frame_values_and_index(emp_mi_dup.energy(), emp_mi_uniq.energy(), mi_dup)
    x_mi_arr = np.array([[2.0], [20.0], [200.0]])
    _assert_frame_values_and_index(
        emp_mi_dup.cdf(pd.DataFrame(x_mi_arr, index=mi_dup, columns=["t"])),
        emp_mi_uniq.cdf(pd.DataFrame(x_mi_arr, index=mi_uniq, columns=["t"])),
        mi_dup,
    )
    _assert_frame_values_and_index(
        emp_mi_dup.ppf(
            pd.DataFrame([[0.4], [0.5], [0.6]], index=mi_dup, columns=["t"])
        ),
        emp_mi_uniq.ppf(
            pd.DataFrame([[0.4], [0.5], [0.6]], index=mi_uniq, columns=["t"])
        ),
        mi_dup,
    )
    _assert_frame_values_and_index(
        emp_mi_dup.iloc[[2]].mean(),
        emp_mi_uniq.iloc[[2]].mean(),
        pd.MultiIndex.from_tuples([("a", 0)]),
    )
    mi_spl = emp_mi_dup.sample(3)
    expected_mi_spl_idx = pd.MultiIndex.from_tuples(
        [(s, l0, l1) for s in range(3) for (l0, l1) in mi_dup]
    )
    pd.testing.assert_index_equal(mi_spl.index, expected_mi_spl_idx)
    pd.testing.assert_index_equal(mi_spl.columns, pd.Index(["t"]))
    mi_row_supports = [
        {1.0, 2.0, 3.0},
        {10.0, 20.0, 30.0},
        {100.0, 200.0, 300.0},
    ]
    for s in range(3):
        for i, sup in enumerate(mi_row_supports):
            assert mi_spl.iloc[s * 3 + i, 0] in sup

    # Single-row index (no duplicates, unchanged behavior).
    idx_one = pd.MultiIndex.from_product([[0, 1, 2], [7]])
    emp_one = Empirical(
        pd.DataFrame({"t": [4.0, 5.0, 6.0]}, index=idx_one),
        weights=pd.Series([1.0, 2.0, 3.0], index=idx_one),
        index=pd.Index([7]),
        columns=["t"],
    )
    assert emp_one.shape == (1, 1)
    assert emp_one.iloc[[0]].mean().iloc[0, 0] == emp_one.mean().iloc[0, 0]

    # Unsorted string index with repeated labels and weights.
    str_uniq = pd.Index(["u0", "u1", "u2", "u3", "u4"])
    str_dup = pd.Index(["b", "a", "b", "c", "a"])
    rng = np.random.default_rng(123)
    vals_str = {"t": rng.normal(size=15)}
    w_str = rng.uniform(0.5, 2.0, size=15)
    emp_str_uniq, emp_str_dup = _make_empirical_pair(
        str_uniq, str_dup, vals_str, weights=w_str
    )
    _assert_frame_values_and_index(emp_str_dup.mean(), emp_str_uniq.mean(), str_dup)
    _assert_frame_values_and_index(emp_str_dup.var(), emp_str_uniq.var(), str_dup)
    _assert_frame_values_and_index(emp_str_dup.energy(), emp_str_uniq.energy(), str_dup)
    x_str = np.zeros((5, 1))
    _assert_frame_values_and_index(
        emp_str_dup.cdf(pd.DataFrame(x_str, index=str_dup, columns=["t"])),
        emp_str_uniq.cdf(pd.DataFrame(x_str, index=str_uniq, columns=["t"])),
        str_dup,
    )
    _assert_frame_values_and_index(
        emp_str_dup.ppf(
            pd.DataFrame(np.full((5, 1), 0.5), index=str_dup, columns=["t"])
        ),
        emp_str_uniq.ppf(
            pd.DataFrame(np.full((5, 1), 0.5), index=str_uniq, columns=["t"])
        ),
        str_dup,
    )
    _assert_frame_values_and_index(
        emp_str_dup.iloc[[2, 4]].mean(),
        emp_str_uniq.iloc[[2, 4]].mean(),
        pd.Index(["b", "a"]),
    )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize(
    "case",
    [
        "ragged_with_index",
        "ragged_no_index",
        "too_many",
        "too_few",
        "mismatched_sample_ids",
    ],
)
def test_empirical_duplicate_index_ambiguous_raises(case):
    """Test ambiguous or mismatched duplicate-label inputs raise ValueError."""
    if case in ("ragged_with_index", "ragged_no_index"):
        idx = pd.MultiIndex.from_tuples([(0, 0), (1, 0), (0, 0), (1, 0), (2, 0)])
        spl = pd.DataFrame({"t": [1.0, 2.0, 10.0, 20.0, 30.0]}, index=idx)
        index = pd.Index([0, 0]) if case == "ragged_with_index" else None
    elif case == "too_many":
        idx = pd.MultiIndex.from_product([[0, 1], [0, 0, 0]])
        spl = pd.DataFrame({"t": [1.0, 10.0, 100.0, 2.0, 20.0, 200.0]}, index=idx)
        index = pd.Index([0, 0])
    elif case == "too_few":
        idx = pd.MultiIndex.from_product([[0, 1], [0, 0]])
        spl = pd.DataFrame({"t": [1.0, 10.0, 2.0, 20.0]}, index=idx)
        index = pd.Index([0, 0, 0])
    else:
        # Sample 0 has two rows for label 0, while samples 1 and 2 have only one each.
        idx = pd.MultiIndex.from_tuples([(0, 0), (1, 0), (0, 0), (2, 0)])
        spl = pd.DataFrame({"t": [1.0, 2.0, 10.0, 30.0]}, index=idx)
        index = pd.Index([0, 0])

    with pytest.raises(ValueError):
        Empirical(spl, index=index, columns=["t"])


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_duplicate_index_misaligned_weights_raises():
    """Test duplicate labels with weights in a different order than spl raise."""
    dup_idx = pd.Index([0, 0])
    spl_idx = pd.MultiIndex.from_product([[0, 1, 2], dup_idx])
    spl = pd.DataFrame({"t": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0]}, index=spl_idx)
    weights = pd.Series([1.0, 4.0, 2.0, 1.0, 3.0, 5.0], index=spl_idx).iloc[::-1]

    with pytest.raises(ValueError):
        Empirical(spl, weights=weights, index=dup_idx, columns=["t"])


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions")
    or not _check_soft_dependencies("statsmodels", severity="none"),
    reason="run only if skpro.distributions has been changed and statsmodels installed",
)
def test_coxph_duplicate_index_matches_unique():
    """Test CoxPH predictions with duplicate X index match unique-index predictions."""
    from skpro.survival.coxph import CoxPH

    rng = np.random.default_rng(42)
    n = 60
    X = pd.DataFrame({"x1": rng.normal(size=n), "x2": rng.normal(size=n)})
    event_time = rng.exponential(1.0 / (0.1 * np.exp(0.4 * X["x1"] - 0.25 * X["x2"])))
    censor_time = 6.0
    y = pd.DataFrame({"duration": np.minimum(event_time, censor_time)})
    C = pd.DataFrame({"duration": (event_time > censor_time).astype(int)})
    cox = CoxPH().fit(X, y, C=C)

    X_uniq = pd.concat([X.iloc[:3], X.iloc[10:13]], ignore_index=True)
    dup_idx = pd.Index([0, 1, 2, 0, 1, 2])
    X_dup = X_uniq.copy()
    X_dup.index = dup_idx

    _assert_frame_values_and_index(cox.predict(X_dup), cox.predict(X_uniq), dup_idx)
    _assert_frame_values_and_index(
        cox.predict_var(X_dup), cox.predict_var(X_uniq), dup_idx
    )
    _assert_frame_values_and_index(
        cox.predict_quantiles(X_dup, alpha=[0.25, 0.5, 0.75]),
        cox.predict_quantiles(X_uniq, alpha=[0.25, 0.5, 0.75]),
        dup_idx,
    )
    _assert_frame_values_and_index(
        cox.predict_interval(X_dup, coverage=0.8),
        cox.predict_interval(X_uniq, coverage=0.8),
        dup_idx,
    )

    proba_uniq = cox.predict_proba(X_uniq)
    proba_dup = cox.predict_proba(X_dup)
    pd.testing.assert_index_equal(proba_dup.index, dup_idx)
    _assert_frame_values_and_index(proba_dup.mean(), proba_uniq.mean(), dup_idx)
    _assert_frame_values_and_index(proba_dup.var(), proba_uniq.var(), dup_idx)
    assert proba_dup.sample(3).shape == (18, 1)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_qpd_empirical_iloc_duplicate_selection():
    """Test QPD_Empirical.iloc with duplicate row indices preserves each row."""
    from skpro.distributions import QPD_Empirical

    qidx = pd.MultiIndex.from_product(
        [[0.2, 0.5, 0.8], [0, 1, 2]], names=["alpha", "sample"]
    )
    qspl = pd.DataFrame(
        [[0, 1], [2, 3], [4, 5], [1, 2], [4, 5], [7, 8], [2, 3], [6, 7], [10, 11]],
        index=qidx,
        columns=["a", "b"],
    )
    q = QPD_Empirical(qspl)
    q_dup = q.iloc[[2, 2, 0]]
    expected_idx = pd.Index([2, 2, 0], name="sample")

    pd.testing.assert_index_equal(q_dup.index, expected_idx)
    expected_mean = pd.concat(
        [q.iloc[[2]].mean(), q.iloc[[2]].mean(), q.iloc[[0]].mean()]
    )
    expected_var = pd.concat([q.iloc[[2]].var(), q.iloc[[2]].var(), q.iloc[[0]].var()])
    _assert_frame_values_and_index(q_dup.mean(), expected_mean, expected_idx)
    _assert_frame_values_and_index(q_dup.var(), expected_var, expected_idx)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_duplicate_index_multicol_and_time_dep():
    """Test multiple columns and time_indep=False with duplicate indices and weights."""
    uniq_idx = pd.Index([0, 1])
    dup_idx = pd.Index([0, 0])
    idx_uniq = pd.MultiIndex.from_product([[0, 1, 2], uniq_idx])
    idx_dup = pd.MultiIndex.from_product([[0, 1, 2], dup_idx])
    values = {
        "a": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0],
        "b": [100.0, 1000.0, 200.0, 2000.0, 300.0, 3000.0],
    }
    weights = [1.0, 4.0, 2.0, 1.0, 3.0, 5.0]
    cols = ["a", "b"]

    emp_uniq = Empirical(
        pd.DataFrame(values, index=idx_uniq, columns=cols),
        weights=pd.Series(weights, index=idx_uniq),
        time_indep=False,
        index=uniq_idx,
        columns=cols,
    )
    emp_dup = Empirical(
        pd.DataFrame(values, index=idx_dup, columns=cols),
        weights=pd.Series(weights, index=idx_dup),
        time_indep=False,
        index=dup_idx,
        columns=cols,
    )

    _assert_frame_values_and_index(emp_dup.mean(), emp_uniq.mean(), dup_idx)
    _assert_frame_values_and_index(emp_dup.var(), emp_uniq.var(), dup_idx)
    _assert_frame_values_and_index(emp_dup.energy(), emp_uniq.energy(), dup_idx)

    x_arr = np.array([[2.0, 200.0], [20.0, 2000.0]])
    x_uniq = pd.DataFrame(x_arr, index=uniq_idx, columns=cols)
    x_dup = pd.DataFrame(x_arr, index=dup_idx, columns=cols)
    _assert_frame_values_and_index(
        emp_dup.energy(x_dup), emp_uniq.energy(x_uniq), dup_idx
    )
    _assert_frame_values_and_index(emp_dup.cdf(x_dup), emp_uniq.cdf(x_uniq), dup_idx)

    p_arr = np.array([[0.3, 0.6], [0.7, 0.2]])
    p_uniq = pd.DataFrame(p_arr, index=uniq_idx, columns=cols)
    p_dup = pd.DataFrame(p_arr, index=dup_idx, columns=cols)
    _assert_frame_values_and_index(emp_dup.ppf(p_dup), emp_uniq.ppf(p_uniq), dup_idx)

    row_pairs = [
        {(1.0, 100.0), (2.0, 200.0), (3.0, 300.0)},
        {(10.0, 1000.0), (20.0, 2000.0), (30.0, 3000.0)},
    ]
    spl = emp_dup.sample(4)
    expected_mi = pd.MultiIndex.from_arrays(
        [np.repeat(np.arange(4), 2), np.tile(dup_idx, 4)]
    )
    pd.testing.assert_index_equal(spl.index, expected_mi)
    pd.testing.assert_index_equal(spl.columns, pd.Index(cols))
    for s in range(4):
        for i, allowed in enumerate(row_pairs):
            assert (spl.iloc[s * 2 + i, 0], spl.iloc[s * 2 + i, 1]) in allowed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("use_weights", [False, True])
def test_empirical_duplicate_index_nan_values(use_weights):
    """Test NaN values in spl with duplicate index labels match unique-index output."""
    uniq_idx = pd.Index([0, 1])
    dup_idx = pd.Index([0, 0])
    values = {"t": [1.0, 10.0, np.nan, 20.0, 3.0, 30.0]}
    weights = [1.0, 4.0, 2.0, 1.0, 3.0, 5.0] if use_weights else None

    emp_uniq, emp_dup = _make_empirical_pair(uniq_idx, dup_idx, values, weights=weights)
    _assert_frame_values_and_index(emp_dup.mean(), emp_uniq.mean(), dup_idx)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_duplicate_index_unused_extra_label():
    """Test subsetting when spl contains an extra label not present in index."""
    idx_extra_uniq = pd.MultiIndex.from_product([[0, 1, 2], [0, 1, 2]])
    idx_extra_dup = pd.MultiIndex.from_product([[0, 1, 2], [0, 0, 1]])
    values = {"t": [1.0, 10.0, 100.0, 2.0, 20.0, 200.0, 3.0, 30.0, 300.0]}
    spl_uniq = pd.DataFrame(values, index=idx_extra_uniq)
    spl_dup = pd.DataFrame(values, index=idx_extra_dup)

    emp_uniq = Empirical(spl_uniq, index=pd.Index([0, 1]), columns=["t"])
    emp_dup = Empirical(spl_dup, index=pd.Index([0, 0]), columns=["t"])
    _assert_frame_values_and_index(emp_dup.mean(), emp_uniq.mean(), pd.Index([0, 0]))
    _assert_frame_values_and_index(emp_dup.var(), emp_uniq.var(), pd.Index([0, 0]))

    spl = emp_dup.sample(3)
    row_supports = [{1.0, 2.0, 3.0}, {10.0, 20.0, 30.0}]
    for s in range(3):
        for i, sup in enumerate(row_supports):
            assert spl.iloc[s * 2 + i, 0] in sup

    emp_single_uniq = Empirical(spl_uniq, index=pd.Index([2]), columns=["t"])
    emp_single_from_dup = Empirical(spl_dup, index=pd.Index([1]), columns=["t"])
    _assert_frame_values_and_index(
        emp_single_from_dup.mean(), emp_single_uniq.mean(), pd.Index([1])
    )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_unique_iloc_duplicate_misaligned_weights_raises():
    """Test repeated positional iloc raises if weights.index differs from spl.index."""
    uniq_idx = pd.Index([0, 1])
    spl_idx = pd.MultiIndex.from_product([[0, 1, 2], uniq_idx])
    spl = pd.DataFrame({"t": [1.0, 10.0, 2.0, 20.0, 3.0, 30.0]}, index=spl_idx)
    weights = pd.Series([1.0, 4.0, 2.0, 1.0, 3.0, 5.0], index=spl_idx).iloc[::-1]

    emp_uniq = Empirical(spl, weights=weights, index=uniq_idx, columns=["t"])
    # Unique-index mean still works as before; repeated iloc must reject misalignment.
    assert emp_uniq.mean().shape == (2, 1)
    with pytest.raises(ValueError):
        emp_uniq.iloc[[0, 0]]
