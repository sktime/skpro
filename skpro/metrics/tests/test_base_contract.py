"""Tests for base-class extension contract in BaseProbaMetric and BaseDistrMetric."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions import Normal
from skpro.metrics import CRPS, PinballLoss


def _assert_close(a, b):
    """Compare metric outputs (scalar, Series, or DataFrame) with numpy."""
    assert np.allclose(np.asarray(a, dtype=float), np.asarray(b, dtype=float))


def _make_quantile_inputs(index=None):
    """Build simple 2-column quantile y_true and y_pred."""
    if index is None:
        index = pd.RangeIndex(5)
    y_true = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0, 5.0], "b": [10.0, 20.0, 30.0, 40.0, 50.0]},
        index=index,
    )
    cols = pd.MultiIndex.from_product([["a", "b"], [0.5]])
    y_pred = pd.DataFrame(
        [[1.5, 11.0], [2.5, 19.0], [2.5, 31.0], [4.5, 39.0], [5.5, 51.0]],
        index=index,
        columns=cols,
    )
    return y_true, y_pred


def test_y_true_normalized_to_dataframe_in_proba_metric(monkeypatch):
    """Passing y_true as Series or ndarray should match DataFrame input."""
    y_true_df = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]})
    y_true_series = y_true_df["a"]
    y_true_arr = y_true_df.to_numpy()

    cols = pd.MultiIndex.from_product([["a"], [0.5]])
    y_pred = pd.DataFrame([[1.5], [2.5], [2.5], [4.5]], columns=cols)

    metric = PinballLoss(alpha=0.5)
    seen_types = []
    orig_eval = metric._evaluate_by_index

    def spy_eval(y_true, y_pred, **kwargs):
        seen_types.append(type(y_true))
        return orig_eval(y_true, y_pred, **kwargs)

    monkeypatch.setattr(metric, "_evaluate_by_index", spy_eval)

    res_df = metric.evaluate(y_true_df, y_pred)
    res_series = metric.evaluate(y_true_series, y_pred)
    res_arr = metric.evaluate(y_true_arr, y_pred)

    assert seen_types == [pd.DataFrame, pd.DataFrame, pd.DataFrame]
    _assert_close(res_df, res_series)
    _assert_close(res_df, res_arr)


def test_shuffled_columns_aligned():
    """Shuffled column order between y_true and y_pred gives identical score."""
    y_true, y_pred = _make_quantile_inputs()
    y_pred_shuffled = y_pred.loc[:, ["b", "a"]]

    metric = PinballLoss(alpha=0.5)
    _assert_close(
        metric.evaluate(y_true, y_pred),
        metric.evaluate(y_true, y_pred_shuffled),
    )


@pytest.mark.parametrize("n_rows", [2, 5])
def test_shuffled_rows_aligned_proba_metric(n_rows):
    """Row-order mismatch (both <3 and >3 rows) sorts and matches unshuffled."""
    idx = pd.Index([f"r{i}" for i in range(n_rows)])
    y_true, y_pred = _make_quantile_inputs()
    y_true = y_true.iloc[:n_rows].set_axis(idx)
    y_pred = y_pred.iloc[:n_rows].set_axis(idx)

    y_pred_shuffled = y_pred.iloc[::-1]

    metric = PinballLoss(alpha=0.5)
    _assert_close(
        metric.evaluate(y_true, y_pred),
        metric.evaluate(y_true, y_pred_shuffled),
    )


def test_distr_metric_row_and_col_alignment():
    """BaseDistrMetric aligns column and row order for BaseDistribution y_pred."""
    idx = pd.Index(["r0", "r1", "r2", "r3"])
    cols = pd.Index(["a", "b"])
    y_true = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0, 4.0], "b": [10.0, 20.0, 30.0, 40.0]},
        index=idx,
    )
    y_pred = Normal(
        mu=pd.DataFrame(
            {"a": [1.1, 2.1, 2.9, 4.2], "b": [9.8, 20.3, 29.7, 40.5]},
            index=idx,
        ),
        sigma=1.0,
        index=idx,
        columns=cols,
    )

    y_pred_col_shuffled = Normal(
        mu=y_pred.mu[["b", "a"]],
        sigma=1.0,
        index=idx,
        columns=pd.Index(["b", "a"]),
    )
    y_pred_row_shuffled = Normal(
        mu=y_pred.mu.iloc[::-1],
        sigma=1.0,
        index=idx[::-1],
        columns=cols,
    )

    metric = CRPS()
    expected = metric.evaluate(y_true, y_pred)
    _assert_close(expected, metric.evaluate(y_true, y_pred_col_shuffled))
    _assert_close(expected, metric.evaluate(y_true, y_pred_row_shuffled))
