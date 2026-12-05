"""Tests for the base class of probabilistic metrics."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions import Normal
from skpro.metrics import CRPS
from skpro.metrics.base import BaseDistrMetric, BaseProbaMetric


class _MeanIntervalWidth(BaseProbaMetric):
    """Interval metric implementing only _evaluate, for testing the fallback.

    Mean width of the predicted intervals, averaged over rows.
    """

    _tags = {"scitype:y_pred": "pred_interval", "lower_is_better": True}

    def _evaluate(self, y_true, y_pred, **kwargs):
        lower = y_pred.xs("lower", axis=1, level=2)
        upper = y_pred.xs("upper", axis=1, level=2)
        return pd.DataFrame((upper - lower).mean(axis=0)).T


class _MeanCRPS(BaseDistrMetric):
    """Distribution metric implementing only _evaluate, for testing the fallback.

    CRPS averaged over rows, computed via the energy of the distribution.
    """

    def __init__(self, multioutput="uniform_average", multivariate=False):
        self.multivariate = multivariate
        super().__init__(multioutput=multioutput)

    def _evaluate(self, y_true, y_pred, **kwargs):
        y_true_np = y_true.to_numpy()
        crps = y_pred.energy(y_true_np) - 0.5 * y_pred.energy()
        return pd.DataFrame(crps.mean(axis=0)).T


def _make_interval_data():
    y_true = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}, index=[10, 11, 12, 13])
    cols = pd.MultiIndex.from_tuples(
        [
            ("a", 0.9, "lower"),
            ("a", 0.9, "upper"),
            ("a", 0.5, "lower"),
            ("a", 0.5, "upper"),
        ]
    )
    y_pred = pd.DataFrame(
        [
            [0.5, 1.5, 0.75, 1.25],
            [1.0, 3.0, 1.5, 2.5],
            [2.0, 5.0, 2.5, 3.5],
            [3.0, 7.0, 3.5, 4.5],
        ],
        columns=cols,
        index=y_true.index,
    )
    return y_true, y_pred


def test_evaluate_by_index_fallback_interval_metric():
    """Jackknife fallback of evaluate_by_index works for metrics with only _evaluate.

    For a metric that is a mean over rows, the jackknife pseudo-values are
    exactly the per-row values, here the per-row interval widths.
    """
    y_true, y_pred = _make_interval_data()

    metric = _MeanIntervalWidth(multioutput="raw_values", score_average=False)
    assert metric.evaluate(y_true, y_pred).tolist() == [2.5, 0.875]

    res = metric.evaluate_by_index(y_true, y_pred)
    expected = pd.DataFrame(
        {("a", 0.9): [1.0, 2.0, 3.0, 4.0], ("a", 0.5): [0.5, 1.0, 1.0, 1.0]},
        index=y_true.index,
    )

    assert isinstance(res, pd.DataFrame)
    pd.testing.assert_index_equal(res.index, y_true.index)
    res = res.sort_index(axis=1)
    expected = expected.sort_index(axis=1)
    assert res.columns.tolist() == expected.columns.tolist()
    np.testing.assert_allclose(res.to_numpy(), expected.to_numpy())

    # averaging over scores and variables works as for other metrics
    res_avg = _MeanIntervalWidth().evaluate_by_index(y_true, y_pred)
    np.testing.assert_allclose(res_avg.to_numpy(), [0.75, 1.5, 2.0, 2.5])


def test_evaluate_by_index_fallback_distr_metric():
    """Jackknife fallback of evaluate_by_index works for distribution metrics."""
    y_true = pd.DataFrame({"a": [1.0, 2.0, 3.0, 4.0]}, index=[10, 11, 12, 13])
    y_pred = Normal(
        mu=[[1.5], [1.0], [3.5], [3.0]], sigma=1.0, index=y_true.index, columns=["a"]
    )

    res = _MeanCRPS(multioutput="raw_values").evaluate_by_index(y_true, y_pred)
    expected = CRPS(multioutput="raw_values").evaluate_by_index(y_true, y_pred)

    pd.testing.assert_index_equal(res.index, y_true.index)
    np.testing.assert_allclose(res.to_numpy(), expected.to_numpy())

    res_avg = _MeanCRPS().evaluate(y_true, y_pred)
    assert res_avg == pytest.approx(CRPS().evaluate(y_true, y_pred))


@pytest.mark.parametrize("multioutput", ["raw_values", "uniform_average", [0.25, 0.75]])
@pytest.mark.parametrize("score_average", [False, True])
def test_evaluate_by_index_fallback_multioutput(multioutput, score_average):
    """Apply variable and score aggregation once, after the jackknife fallback."""
    y_true, y_pred = _make_interval_data()
    y_true["b"] = 3 * y_true["a"]
    y_pred_b = (3 * y_pred).rename(columns={"a": "b"}, level=0)
    y_pred = pd.concat([y_pred, y_pred_b], axis=1)
    metric = _MeanIntervalWidth(multioutput=multioutput, score_average=score_average)

    # The mean-width pseudo-values are the original widths, before aggregation.
    widths = pd.DataFrame(
        {
            ("a", 0.9): [1.0, 2.0, 3.0, 4.0],
            ("a", 0.5): [0.5, 1.0, 1.0, 1.0],
            ("b", 0.9): [3.0, 6.0, 9.0, 12.0],
            ("b", 0.5): [1.5, 3.0, 3.0, 3.0],
        },
        index=y_true.index,
    )
    y_true_inner, y_pred_inner, _ = metric._check_ys(y_true, y_pred, multioutput)
    raw = metric._evaluate_by_index(y_true_inner, y_pred_inner)
    pd.testing.assert_frame_equal(raw, widths)

    if multioutput == "raw_values":
        expected = widths.T.groupby(level=0).mean().T if score_average else widths
    else:
        weight_a = 0.5 if multioutput == "uniform_average" else 0.25
        expected = weight_a * widths["a"] + (1 - weight_a) * widths["b"]
        expected = expected.sort_index(axis=1)
        if score_average:
            expected = expected.mean(axis=1)

    result = metric.evaluate_by_index(y_true, y_pred)
    if isinstance(expected, pd.Series):
        pd.testing.assert_series_equal(result, expected)
    else:
        pd.testing.assert_frame_equal(result, expected)


def test_metric_without_evaluate_methods_raises():
    """A metric implementing neither _evaluate nor _evaluate_by_index raises."""

    class _Empty(BaseProbaMetric):
        _tags = {"scitype:y_pred": "pred_interval"}

    y_true, y_pred = _make_interval_data()
    with pytest.raises(RecursionError, match="must implement one of"):
        _Empty().evaluate(y_true, y_pred)
