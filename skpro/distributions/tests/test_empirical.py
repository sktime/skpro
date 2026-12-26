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


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("use_weights", [False, True])
def test_empirical_missing_sample_ids_iloc_and_direct(use_weights):
    """Test missing sample IDs (NaN, NaT, NA) with duplicate instances and iloc."""
    idx_uniq_ref = pd.MultiIndex.from_product([[0, 1], [0, 1]])
    vals_dup = {"t": [1.0, 10.0, 3.0, 30.0]}
    w_dup = [1.0, 4.0, 3.0, 5.0] if use_weights else None
    emp_ref = Empirical(
        pd.DataFrame(vals_dup, index=idx_uniq_ref),
        weights=pd.Series(w_dup, index=idx_uniq_ref) if use_weights else None,
        index=pd.Index([0, 1]),
        columns=["t"],
    )

    # C1: emp.iloc[[0, 0]] with sample IDs (np.nan, 1.0)
    idx_c1 = pd.MultiIndex.from_tuples([(np.nan, 0), (1.0, 0)])
    spl_c1 = pd.DataFrame({"t": [1.0, 3.0]}, index=idx_c1)
    w_c1 = pd.Series([1.0, 3.0], index=idx_c1) if use_weights else None
    emp_c1 = Empirical(spl_c1, weights=w_c1, index=pd.Index([0]), columns=["t"])
    emp_c1_dup = emp_c1.iloc[[0, 0]]
    pd.testing.assert_index_equal(emp_c1_dup.index, pd.Index([0, 0]))
    # Compare against non-missing sample IDs [0, 1] because pre-existing
    # unique-index weighted _var fails on NaN sample IDs via means.loc[x.index].
    idx_c1_ref = pd.MultiIndex.from_tuples([(0, 0), (1, 0)])
    emp_c1_ref = Empirical(
        pd.DataFrame({"t": [1.0, 3.0]}, index=idx_c1_ref),
        weights=pd.Series([1.0, 3.0], index=idx_c1_ref) if use_weights else None,
        index=pd.Index([0]),
        columns=["t"],
    )
    expected_mean = pd.concat([emp_c1_ref.mean(), emp_c1_ref.mean()])
    expected_var = pd.concat([emp_c1_ref.var(), emp_c1_ref.var()])
    _assert_frame_values_and_index(emp_c1_dup.mean(), expected_mean, pd.Index([0, 0]))
    _assert_frame_values_and_index(emp_c1_dup.var(), expected_var, pd.Index([0, 0]))
    spl_c1_draws = emp_c1_dup.sample(3)
    assert spl_c1_draws.shape == (6, 1)
    assert set(spl_c1_draws["t"]).issubset({1.0, 3.0})

    # C2 & C3: direct duplicate index with NaN, NaT, and Int64 NA sample IDs
    sample_id_cases = [
        pd.Index([np.nan, 1.0]),
        pd.DatetimeIndex([pd.NaT, pd.Timestamp("2020-01-01")]),
        pd.Index([pd.NA, 1], dtype="Int64"),
    ]
    for svals in sample_id_cases:
        idx_c = pd.MultiIndex.from_product([svals, [0, 0]])
        ed = Empirical(
            pd.DataFrame(vals_dup, index=idx_c),
            weights=pd.Series(w_dup, index=idx_c) if use_weights else None,
            index=pd.Index([0, 0]),
            columns=["t"],
        )
        _assert_frame_values_and_index(ed.mean(), emp_ref.mean(), pd.Index([0, 0]))
        _assert_frame_values_and_index(ed.var(), emp_ref.var(), pd.Index([0, 0]))
        draws = ed.sample(3)
        for s in range(3):
            assert draws.iloc[s * 2, 0] in {1.0, 3.0}
            assert draws.iloc[s * 2 + 1, 0] in {10.0, 30.0}


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("use_weights", [False, True])
@pytest.mark.parametrize("explicit_index", [False, True])
def test_empirical_missing_instance_labels(use_weights, explicit_index):
    """Test missing instance labels (NaN, None, NaT, NA) group to two rows."""
    idx_ref = pd.MultiIndex.from_product([[0, 1], [0, 1]])
    vals = {"t": [1.0, 10.0, 3.0, 30.0]}
    w_vals = [1.0, 4.0, 3.0, 5.0] if use_weights else None
    emp_ref = Empirical(
        pd.DataFrame(vals, index=idx_ref),
        weights=pd.Series(w_vals, index=idx_ref) if use_weights else None,
        index=pd.Index([0, 1]),
        columns=["t"],
    )

    # Reported reproduction: duplicate np.nan labels, expected mean [2.0, 20.0] (unwt)
    idx_nan = pd.MultiIndex.from_product(
        [[0, 1], [np.nan, np.nan]], names=["s", "inst"]
    )
    index_arg = pd.Index([np.nan, np.nan], name="inst") if explicit_index else None
    ed_nan = Empirical(
        pd.DataFrame(vals, index=idx_nan),
        weights=pd.Series(w_vals, index=idx_nan) if use_weights else None,
        index=index_arg,
        columns=["t"],
    )
    assert ed_nan.shape == (2, 1)
    assert ed_nan.index.name == "inst"
    assert ed_nan.index.isna().all()
    pd.testing.assert_frame_equal(
        ed_nan.mean().reset_index(drop=True), emp_ref.mean().reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        ed_nan.var().reset_index(drop=True), emp_ref.var().reset_index(drop=True)
    )
    if not use_weights:
        assert ed_nan.mean()["t"].tolist() == [2.0, 20.0]
    draws = ed_nan.sample(3)
    for s in range(3):
        assert draws.iloc[s * 2, 0] in {1.0, 3.0}
        assert draws.iloc[s * 2 + 1, 0] in {10.0, 30.0}

    # MultiIndex tuple containing missing element
    idx_mi = pd.MultiIndex.from_tuples(
        [(0, "a", np.nan), (0, "a", np.nan), (1, "a", np.nan), (1, "a", np.nan)],
        names=["s", "grp", "inst"],
    )
    mi_arg = (
        pd.MultiIndex.from_tuples([("a", np.nan), ("a", np.nan)], names=["grp", "inst"])
        if explicit_index
        else None
    )
    ed_mi = Empirical(
        pd.DataFrame(vals, index=idx_mi),
        weights=pd.Series(w_vals, index=idx_mi) if use_weights else None,
        index=mi_arg,
        columns=["t"],
    )
    assert ed_mi.shape == (2, 1)
    assert list(ed_mi.index.names) == ["grp", "inst"]
    pd.testing.assert_frame_equal(
        ed_mi.mean().reset_index(drop=True), emp_ref.mean().reset_index(drop=True)
    )

    # Other pandas missing-label representations and dtype preservation
    missing_indices = [
        pd.Index([None, None], dtype=object, name="inst"),
        pd.DatetimeIndex([pd.NaT, pd.NaT], name="inst"),
        pd.Index([pd.NA, pd.NA], dtype="Int64", name="inst"),
        pd.Index([pd.NA, pd.NA], dtype="string", name="inst"),
    ]
    for mvals in missing_indices:
        idx_m = pd.MultiIndex.from_product([[0, 1], mvals], names=["s", "inst"])
        ed_m = Empirical(
            pd.DataFrame(vals, index=idx_m),
            weights=pd.Series(w_vals, index=idx_m) if use_weights else None,
            index=mvals if explicit_index else None,
            columns=["t"],
        )
        assert ed_m.shape == (2, 1)
        assert ed_m.index.name == "inst"
        if explicit_index:
            assert ed_m.index.dtype == mvals.dtype
        else:
            assert ed_m.index.dtype == idx_m.droplevel(0).dtype
        pd.testing.assert_frame_equal(
            ed_m.mean().reset_index(drop=True), emp_ref.mean().reset_index(drop=True)
        )

    # Legitimate string labels resembling missing markers must not collide with NaN
    idx_str = pd.MultiIndex.from_product([[0, 1], ["<NA>", "nan"]])
    ed_str = Empirical(
        pd.DataFrame(vals, index=idx_str),
        weights=pd.Series(w_vals, index=idx_str) if use_weights else None,
        index=pd.Index(["<NA>", "nan"]),
        columns=["t"],
    )
    assert ed_str.shape == (2, 1)
    pd.testing.assert_frame_equal(
        ed_str.mean().reset_index(drop=True), emp_ref.mean().reset_index(drop=True)
    )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("use_weights", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "disjoint_explicit",
        "disjoint_inferred",
        "absent_singleton",
        "singleton_missing_in_one_sample",
        "sample_with_only_unused_label",
    ],
)
def test_empirical_duplicate_index_incomplete_samples_raises(use_weights, case):
    """Test incomplete duplicate-index sample mappings raise ValueError on init."""
    if case in ("disjoint_explicit", "disjoint_inferred"):
        idx = pd.MultiIndex.from_tuples([(0, 0), (0, 0), (1, 1), (1, 1)])
        vals = {"t": [1.0, 10.0, 3.0, 30.0]}
        index = pd.Index([0, 0, 1, 1]) if case == "disjoint_explicit" else None
    elif case == "absent_singleton":
        idx = pd.MultiIndex.from_product([[0, 1], [0, 0]])
        vals = {"t": [1.0, 10.0, 3.0, 30.0]}
        index = pd.Index([0, 0, 1])
    elif case == "singleton_missing_in_one_sample":
        idx = pd.MultiIndex.from_tuples([(0, 0), (0, 0), (0, 1), (1, 0), (1, 0)])
        vals = {"t": [1.0, 10.0, 5.0, 3.0, 30.0]}
        index = pd.Index([0, 0, 1])
    else:
        idx = pd.MultiIndex.from_tuples([(0, 0), (0, 0), (1, 0), (1, 0), (2, 99)])
        vals = {"t": [1.0, 10.0, 3.0, 30.0, 999.0]}
        index = pd.Index([0, 0])

    weights = (
        pd.Series(np.arange(1.0, len(idx) + 1.0), index=idx) if use_weights else None
    )
    with pytest.raises(ValueError):
        Empirical(
            pd.DataFrame(vals, index=idx), weights=weights, index=index, columns=["t"]
        )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_pos_groups_cache_and_iloc_consistency():
    """Test cached positional groups stay isolated across repeated/reordered iloc."""
    # Interleaved samples with an unused extra label (99) and duplicate instance 0.
    tuples_dup = [
        (0, 0),
        (1, 0),
        (0, 99),
        (0, 1),
        (0, 0),
        (1, 0),
        (1, 1),
        (1, 99),
    ]
    tuples_uniq = [
        (0, 0),
        (1, 0),
        (0, 99),
        (0, 2),
        (0, 1),
        (1, 1),
        (1, 2),
        (1, 99),
    ]
    vals = {"t": [1.0, 2.0, 999.0, 100.0, 10.0, 20.0, 200.0, 888.0]}
    w_vals = [1.0, 3.0, 50.0, 2.0, 4.0, 5.0, 6.0, 60.0]

    idx_dup = pd.MultiIndex.from_tuples(tuples_dup)
    idx_uniq = pd.MultiIndex.from_tuples(tuples_uniq)
    emp_dup = Empirical(
        pd.DataFrame(vals, index=idx_dup),
        weights=pd.Series(w_vals, index=idx_dup),
        index=pd.Index([0, 0, 1]),
        columns=["t"],
    )
    emp_uniq = Empirical(
        pd.DataFrame(vals, index=idx_uniq),
        weights=pd.Series(w_vals, index=idx_uniq),
        index=pd.Index([0, 1, 2]),
        columns=["t"],
    )

    orig_mean = emp_dup.mean().copy()
    orig_var = emp_dup.var().copy()
    orig_groups = emp_dup._pos_groups
    assert orig_groups is not None

    sel = [2, 0, 2, -1, 1]
    sub_dup = emp_dup.iloc[sel]
    sub_uniq = emp_uniq.iloc[sel]
    expected_idx = emp_dup.index[sel]
    _assert_frame_values_and_index(sub_dup.mean(), sub_uniq.mean(), expected_idx)
    _assert_frame_values_and_index(sub_dup.var(), sub_uniq.var(), expected_idx)
    _assert_frame_values_and_index(sub_dup.energy(), sub_uniq.energy(), expected_idx)
    np.testing.assert_array_equal(sub_dup._get_spl_array(), sub_uniq._get_spl_array())
    np.testing.assert_array_equal(
        sub_dup._get_weights_array(), sub_uniq._get_weights_array()
    )

    # Parent cached positional groups and statistics must be untouched by iloc.
    assert emp_dup._pos_groups is orig_groups
    _assert_frame_values_and_index(emp_dup.mean(), orig_mean, emp_dup.index)
    _assert_frame_values_and_index(emp_dup.var(), orig_var, emp_dup.index)

    # Repeating rows on a unique-index Empirical must not populate its _pos_groups.
    emp_uniq_rep = emp_uniq.iloc[[0, 0, -1]]
    assert emp_uniq._pos_groups is None
    assert emp_uniq_rep._pos_groups is not None
    _assert_frame_values_and_index(
        emp_uniq_rep.mean(),
        emp_uniq.mean().iloc[[0, 0, -1]],
        pd.Index([0, 0, 2]),
    )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_extract_sample_arrays_preserves_missing_id_order():
    """Test sample-array grouping keeps first-appearance order when NA ID is mid/end."""
    # Sample IDs appear in order [1.0, np.nan, 2.0], interleaved across instances.
    tuples = [
        (1.0, 0),
        (np.nan, 0),
        (2.0, 0),
        (1.0, 0),
        (2.0, 0),
        (np.nan, 0),
    ]
    vals = {"t": [1.0, 2.0, 3.0, 10.0, 30.0, 20.0]}
    w_vals = [1.0, 2.0, 3.0, 4.0, 6.0, 5.0]
    idx = pd.MultiIndex.from_tuples(tuples)
    emp = Empirical(
        pd.DataFrame(vals, index=idx),
        weights=pd.Series(w_vals, index=idx),
        index=pd.Index([0, 0]),
        columns=["t"],
    )

    expected_spl = np.array([[[1.0], [10.0]], [[2.0], [20.0]], [[3.0], [30.0]]])
    expected_w = np.array([[1.0, 4.0], [2.0, 5.0], [3.0, 6.0]])
    np.testing.assert_array_equal(emp._get_spl_array(), expected_spl)
    np.testing.assert_array_equal(emp._get_weights_array(), expected_w)

    # Compare statistics against a non-missing reference with unique indices.
    idx_ref = pd.MultiIndex.from_tuples(
        [(0, 0), (1, 0), (2, 0), (0, 1), (2, 1), (1, 1)]
    )
    emp_ref = Empirical(
        pd.DataFrame(vals, index=idx_ref),
        weights=pd.Series(w_vals, index=idx_ref),
        index=pd.Index([0, 1]),
        columns=["t"],
    )
    _assert_frame_values_and_index(emp.mean(), emp_ref.mean(), pd.Index([0, 0]))
    _assert_frame_values_and_index(emp.var(), emp_ref.var(), pd.Index([0, 0]))


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_distinct_string_labels_do_not_collide_with_missing():
    """Test string labels 'None', 'nan', '<NA>' stay distinct from missing labels."""
    labels = ["None", "nan", "<NA>", np.nan, np.nan]
    tuples = [(s, lbl) for s in (0, 1) for lbl in labels]
    vals = {"t": [1.0, 2.0, 3.0, 4.0, 5.0, 10.0, 20.0, 30.0, 40.0, 50.0]}
    idx = pd.MultiIndex.from_tuples(tuples)
    index_arg = pd.Index(["None", "nan", "<NA>", np.nan, np.nan], dtype=object)
    emp = Empirical(
        pd.DataFrame(vals, index=idx),
        index=index_arg,
        columns=["t"],
    )
    assert emp.shape == (5, 1)
    assert emp.mean()["t"].tolist() == [5.5, 11.0, 16.5, 22.0, 27.5]
    assert list(emp.index[:3]) == ["None", "nan", "<NA>"]
    assert emp.index[3:].isna().all()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("use_weights", [False, True])
def test_empirical_inferred_multiindex_preserves_nullable_dtype(use_weights):
    """Test inferred duplicate MultiIndex preserves nullable extension level dtypes."""
    vals = {"t": [1.0, 10.0, 3.0, 30.0]}
    w_vals = [1.0, 4.0, 3.0, 5.0] if use_weights else None

    idx_ref = pd.MultiIndex.from_product([[0, 1], [0, 1]])
    emp_ref = Empirical(
        pd.DataFrame(vals, index=idx_ref),
        weights=pd.Series(w_vals, index=idx_ref) if use_weights else None,
        index=pd.Index([0, 1]),
        columns=["t"],
    )

    # All-NA nullable Int64 level in a MultiIndex (Minor Finding #1 reproduction).
    idx_int64 = pd.MultiIndex.from_arrays(
        [
            [0, 0, 1, 1],
            ["a", "a", "a", "a"],
            pd.array([pd.NA, pd.NA, pd.NA, pd.NA], dtype="Int64"),
        ],
        names=["s", "g", "i"],
    )
    emp_int64 = Empirical(
        pd.DataFrame(vals, index=idx_int64),
        weights=pd.Series(w_vals, index=idx_int64) if use_weights else None,
        columns=["t"],
    )
    assert emp_int64.shape == (2, 1)
    assert list(emp_int64.index.names) == ["g", "i"]
    assert isinstance(emp_int64.index, pd.MultiIndex)
    assert emp_int64.index.levels[1].dtype == pd.Int64Dtype()
    assert emp_int64.index.get_level_values("i").isna().all()
    if not use_weights:
        assert emp_int64.mean()["t"].tolist() == [2.0, 20.0]
    pd.testing.assert_frame_equal(
        emp_int64.mean().reset_index(drop=True),
        emp_ref.mean().reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        emp_int64.var().reset_index(drop=True),
        emp_ref.var().reset_index(drop=True),
    )

    # Mixed concrete + duplicate NA Int64 values and non-default ordering.
    idx_mix = pd.MultiIndex.from_arrays(
        [
            [0, 0, 0, 1, 1, 1],
            ["a", "a", "b", "a", "a", "b"],
            pd.array([pd.NA, pd.NA, 7, pd.NA, pd.NA, 7], dtype="Int64"),
        ],
        names=["s", "g", "i"],
    )
    vals_mix = {"t": [1.0, 10.0, 100.0, 3.0, 30.0, 300.0]}
    w_mix = [1.0, 4.0, 2.0, 3.0, 5.0, 6.0] if use_weights else None
    emp_mix = Empirical(
        pd.DataFrame(vals_mix, index=idx_mix),
        weights=pd.Series(w_mix, index=idx_mix) if use_weights else None,
        columns=["t"],
    )
    assert emp_mix.index.levels[1].dtype == pd.Int64Dtype()
    assert list(emp_mix.index.names) == ["g", "i"]
    assert emp_mix.index.get_level_values("i")[:2].isna().all()
    assert emp_mix.index.get_level_values("i")[2] == 7
    if not use_weights:
        assert emp_mix.mean()["t"].tolist() == [2.0, 20.0, 200.0]
    assert emp_mix.mean().index.levels[1].dtype == pd.Int64Dtype()
    assert emp_mix.var().index.levels[1].dtype == pd.Int64Dtype()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("use_weights", [False, True])
@pytest.mark.parametrize("skip_init_sorted", [False, True])
def test_empirical_missing_label_single_row_and_mixed_selection(
    use_weights, skip_init_sorted
):
    """Test missing labels remain usable after subsetting to a unique index."""
    vals = {"t": [1.0, 10.0, 3.0, 30.0]}
    w_vals = [1.0, 4.0, 3.0, 5.0] if use_weights else None

    idx_ref = pd.MultiIndex.from_product([[0, 1], [0, 1]])
    emp_ref = Empirical(
        pd.DataFrame(vals, index=idx_ref),
        weights=pd.Series(w_vals, index=idx_ref) if use_weights else None,
        index=pd.Index([0, 1]),
        columns=["t"],
        skip_init_sorted=skip_init_sorted,
    )
    ref_row0 = emp_ref.iloc[[0]]
    ref_row1 = emp_ref.iloc[[1]]

    # Duplicate np.nan parent subsetted to single row (r5061555522).
    idx_nan = pd.MultiIndex.from_product(
        [[0, 1], [np.nan, np.nan]], names=["s", "inst"]
    )
    emp_nan = Empirical(
        pd.DataFrame(vals, index=idx_nan),
        weights=pd.Series(w_vals, index=idx_nan) if use_weights else None,
        skip_init_sorted=skip_init_sorted,
    )
    sub0 = emp_nan.iloc[[0]]
    assert sub0.index.name == "inst"
    assert sub0.index.isna().all()
    pd.testing.assert_frame_equal(
        sub0.mean().reset_index(drop=True), ref_row0.mean().reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        sub0.var().reset_index(drop=True), ref_row0.var().reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        sub0.energy().reset_index(drop=True), ref_row0.energy().reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        sub0.cdf(2.0).reset_index(drop=True), ref_row0.cdf(2.0).reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        sub0.ppf(0.5).reset_index(drop=True), ref_row0.ppf(0.5).reset_index(drop=True)
    )
    # DataFrame inputs on single-row missing-label distribution.
    x_df_nan = pd.DataFrame({"t": [2.0]}, index=sub0.index)
    x_df_ref = pd.DataFrame({"t": [2.0]}, index=ref_row0.index)
    p_df_nan = pd.DataFrame({"t": [0.5]}, index=sub0.index)
    p_df_ref = pd.DataFrame({"t": [0.5]}, index=ref_row0.index)
    pd.testing.assert_frame_equal(
        sub0.cdf(x_df_nan).reset_index(drop=True),
        ref_row0.cdf(x_df_ref).reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        sub0.ppf(p_df_nan).reset_index(drop=True),
        ref_row0.ppf(p_df_ref).reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        sub0.energy(x_df_nan).reset_index(drop=True),
        ref_row0.energy(x_df_ref).reset_index(drop=True),
    )
    draws = sub0.sample(3)
    assert draws.shape == (3, 1)
    assert set(draws["t"]).issubset({1.0, 3.0})

    pd.testing.assert_frame_equal(
        emp_nan.head(1).mean().reset_index(drop=True),
        ref_row0.mean().reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        emp_nan.tail(1).mean().reset_index(drop=True),
        ref_row1.mean().reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        sub0.iloc[[0]].mean().reset_index(drop=True),
        ref_row0.mean().reset_index(drop=True),
    )

    # Other missing scalar representations and MultiIndex tuples after iloc[[0]].
    missing_indices = [
        pd.Index([None, None], dtype=object, name="inst"),
        pd.DatetimeIndex([pd.NaT, pd.NaT], name="inst"),
        pd.Index([pd.NA, pd.NA], dtype="Int64", name="inst"),
        pd.Index([pd.NA, pd.NA], dtype="string", name="inst"),
    ]
    for mvals in missing_indices:
        idx_m = pd.MultiIndex.from_product([[0, 1], mvals], names=["s", "inst"])
        em_sub = Empirical(
            pd.DataFrame(vals, index=idx_m),
            weights=pd.Series(w_vals, index=idx_m) if use_weights else None,
            skip_init_sorted=skip_init_sorted,
        ).iloc[[0]]
        assert em_sub.index.name == "inst"
        assert em_sub.index.dtype == idx_m.droplevel(0).dtype
        assert em_sub.index.isna().all()
        pd.testing.assert_frame_equal(
            em_sub.mean().reset_index(drop=True), ref_row0.mean().reset_index(drop=True)
        )
        pd.testing.assert_frame_equal(
            em_sub.var().reset_index(drop=True), ref_row0.var().reset_index(drop=True)
        )

    idx_mi_i64 = pd.MultiIndex.from_arrays(
        [
            [0, 0, 1, 1],
            ["a", "a", "a", "a"],
            pd.array([pd.NA, pd.NA, pd.NA, pd.NA], dtype="Int64"),
        ],
        names=["s", "g", "i"],
    )
    em_mi_sub = Empirical(
        pd.DataFrame(vals, index=idx_mi_i64),
        weights=pd.Series(w_vals, index=idx_mi_i64) if use_weights else None,
        skip_init_sorted=skip_init_sorted,
    ).iloc[[0]]
    assert list(em_mi_sub.index.names) == ["g", "i"]
    assert em_mi_sub.index.levels[1].dtype == pd.Int64Dtype()
    pd.testing.assert_frame_equal(
        em_mi_sub.mean().reset_index(drop=True), ref_row0.mean().reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        em_mi_sub.var().reset_index(drop=True), ref_row0.var().reset_index(drop=True)
    )

    # Mixed missing + concrete selection [nan, 5.0] from [nan, nan, 5.0].
    idx_mix = pd.MultiIndex.from_product([[0, 1], [np.nan, np.nan, 5.0]])
    vals_mix = {"t": [1.0, 10.0, 100.0, 3.0, 30.0, 300.0]}
    w_mix = [1.0, 4.0, 2.0, 3.0, 5.0, 6.0] if use_weights else None
    emp_mix_sub = Empirical(
        pd.DataFrame(vals_mix, index=idx_mix),
        weights=pd.Series(w_mix, index=idx_mix) if use_weights else None,
        skip_init_sorted=skip_init_sorted,
    ).iloc[[0, 2]]
    idx_mix_ref = pd.MultiIndex.from_product([[0, 1], [0, 1, 2]])
    emp_mix_ref = Empirical(
        pd.DataFrame(vals_mix, index=idx_mix_ref),
        weights=pd.Series(w_mix, index=idx_mix_ref) if use_weights else None,
        index=pd.Index([0, 1, 2]),
        skip_init_sorted=skip_init_sorted,
    ).iloc[[0, 2]]
    assert emp_mix_sub.index[:1].isna().all()
    assert emp_mix_sub.index[1] == 5.0
    pd.testing.assert_frame_equal(
        emp_mix_sub.mean().reset_index(drop=True),
        emp_mix_ref.mean().reset_index(drop=True),
    )
    pd.testing.assert_frame_equal(
        emp_mix_sub.var().reset_index(drop=True),
        emp_mix_ref.var().reset_index(drop=True),
    )

    # Direct single-NaN distribution (no duplicate in parent).
    idx_single = pd.MultiIndex.from_product([[0, 1], [np.nan]])
    vals_single = {"t": [1.0, 3.0]}
    w_single = [1.0, 3.0] if use_weights else None
    emp_single = Empirical(
        pd.DataFrame(vals_single, index=idx_single),
        weights=pd.Series(w_single, index=idx_single) if use_weights else None,
        skip_init_sorted=skip_init_sorted,
    )
    pd.testing.assert_frame_equal(
        emp_single.mean().reset_index(drop=True), ref_row0.mean().reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        emp_single.var().reset_index(drop=True), ref_row0.var().reset_index(drop=True)
    )

    # Explicit object index [None, np.nan] (has_duplicates=False standalone).
    emp_obj_na = Empirical(
        pd.DataFrame(vals, index=idx_nan),
        weights=pd.Series(w_vals, index=idx_nan) if use_weights else None,
        index=pd.Index([None, np.nan], dtype=object),
        columns=["t"],
        skip_init_sorted=skip_init_sorted,
    )
    assert emp_obj_na.index.dtype == object
    assert list(emp_obj_na.index[:1]) == [None]
    assert pd.isna(emp_obj_na.index[1])
    pd.testing.assert_frame_equal(
        emp_obj_na.mean().reset_index(drop=True), emp_ref.mean().reset_index(drop=True)
    )
    pd.testing.assert_frame_equal(
        emp_obj_na.var().reset_index(drop=True), emp_ref.var().reset_index(drop=True)
    )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_missing_label_tuple_in_object_index():
    """Test tuple-valued object labels with NA do not raise ambiguous-bool errors."""
    inst_obj = pd.Index([("a", np.nan), ("b", 1)], dtype=object, tupleize_cols=False)
    spl_idx = pd.MultiIndex.from_arrays(
        [
            [0, 0, 1, 1],
            pd.Index(
                [("a", np.nan), ("b", 1), ("a", np.nan), ("b", 1)],
                dtype=object,
                tupleize_cols=False,
            ),
        ]
    )
    spl = pd.DataFrame({"t": [1.0, 10.0, 3.0, 30.0]}, index=spl_idx)
    emp = Empirical(spl, index=inst_obj, columns=["t"], skip_init_sorted=True)
    assert emp.mean()["t"].tolist() == [2.0, 20.0]
    assert emp.var()["t"].tolist() == [1.0, 100.0]
    # Ensure non-NA object elements including arrays do not trigger bool ambiguity.
    arr_idx = pd.Index(
        [("a", np.array([1, 2])), ("b", 1)], dtype=object, tupleize_cols=False
    )
    from skpro.distributions.empirical import _has_missing_label

    assert _has_missing_label(inst_obj) is True
    assert _has_missing_label(arr_idx) is False


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("use_weights", [False, True])
@pytest.mark.parametrize(
    "case",
    [
        "repeated_single",
        "ragged_single",
        "multiindex_repeated",
        "explicit_nan_on_dup",
    ],
)
def test_empirical_unique_index_repeated_sample_labels_raises(use_weights, case):
    """Test unique explicit index rejects repeated requested rows (r5061555524)."""
    if case == "repeated_single":
        idx = pd.MultiIndex.from_tuples([(0, 0), (0, 0), (1, 0), (1, 0)])
        vals = {"t": [1.0, 10.0, 3.0, 30.0]}
        index = pd.Index([0])
    elif case == "ragged_single":
        idx = pd.MultiIndex.from_tuples([(0, 0), (0, 0), (1, 0)])
        vals = {"t": [1.0, 10.0, 3.0]}
        index = pd.Index([0])
    elif case == "multiindex_repeated":
        idx = pd.MultiIndex.from_tuples(
            [(0, "a", 0), (0, "a", 0), (1, "a", 0), (1, "a", 0)]
        )
        vals = {"t": [1.0, 10.0, 3.0, 30.0]}
        index = pd.MultiIndex.from_tuples([("a", 0)])
    else:
        idx = pd.MultiIndex.from_product([[0, 1], [np.nan, np.nan]])
        vals = {"t": [1.0, 10.0, 3.0, 30.0]}
        index = pd.Index([np.nan])

    weights = (
        pd.Series(np.arange(1.0, len(idx) + 1.0), index=idx) if use_weights else None
    )
    with pytest.raises(ValueError):
        Empirical(
            pd.DataFrame(vals, index=idx), weights=weights, index=index, columns=["t"]
        )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_empirical_unique_subset_compatibility_guards():
    """Test valid unique subsets of duplicate spl stay on the unique-index path."""
    # C1: unique label [1] from duplicate unused [0] (unweighted).
    idx_extra = pd.MultiIndex.from_tuples(
        [(0, 0), (0, 0), (0, 1), (1, 0), (1, 0), (1, 1)]
    )
    spl_extra = pd.DataFrame(
        {"t": [1.0, 10.0, 100.0, 3.0, 30.0, 300.0]}, index=idx_extra
    )
    emp_c1 = Empirical(spl_extra, index=pd.Index([1]), columns=["t"])
    assert emp_c1._spl_pos is None
    assert emp_c1.mean()["t"].tolist() == [200.0]

    # C4: unique label [1] when unused [0] is ragged (unweighted).
    idx_ru = pd.MultiIndex.from_tuples([(0, 0), (0, 0), (0, 1), (1, 0), (1, 1)])
    spl_ru = pd.DataFrame({"t": [1.0, 10.0, 100.0, 3.0, 300.0]}, index=idx_ru)
    emp_c4 = Empirical(spl_ru, index=pd.Index([1]), columns=["t"])
    assert emp_c4._spl_pos is None
    assert emp_c4.mean()["t"].tolist() == [200.0]

    # C7: unique spl + unique index + reversed weights must remain unchanged.
    idx_uniq = pd.MultiIndex.from_product([[0, 1], [0, 1]])
    spl_u = pd.DataFrame({"t": [1.0, 10.0, 3.0, 30.0]}, index=idx_uniq)
    w_u_rev = pd.Series([1.0, 4.0, 3.0, 5.0], index=idx_uniq).iloc[::-1]
    emp_c7 = Empirical(spl_u, weights=w_u_rev, index=pd.Index([0, 1]), columns=["t"])
    assert emp_c7._spl_pos is None
    assert emp_c7.mean()["t"].tolist() == [2.5, 21.11111111111111]

    # C9: unique label [1] with duplicate unused [0] and extra unused sample (2, 99).
    idx_eds = pd.MultiIndex.from_tuples(
        [(0, 0), (0, 0), (0, 1), (1, 0), (1, 0), (1, 1), (2, 99)]
    )
    spl_eds = pd.DataFrame(
        {"t": [1.0, 2.0, 10.0, 3.0, 4.0, 30.0, 999.0]}, index=idx_eds
    )
    emp_c9 = Empirical(spl_eds, index=pd.Index([1]), columns=["t"])
    assert emp_c9._spl_pos is None
    assert emp_c9.mean()["t"].tolist() == [20.0]
