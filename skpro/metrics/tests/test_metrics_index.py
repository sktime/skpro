"""Tests that evaluate_by_index of probabilistic metrics passes through the index."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions import Normal
from skpro.registry import all_objects
from skpro.tests.test_switch import run_test_module_changed

METRICS = [cls for _, cls in all_objects(object_types="metric")]
METRIC_NAMES = [cls.__name__ for cls in METRICS]


def _make_index(index_type):
    """Make a row index of length 6, of the requested type."""
    if index_type == "multiindex":
        return pd.MultiIndex.from_product([["a", "b"], [0, 1, 2]], names=["g", "t"])
    if index_type == "int":
        return pd.Index([10, 20, 30, 40, 50, 60])
    if index_type == "str":
        return pd.Index(list("uvwxyz"))
    raise ValueError(index_type)


def _make_inputs(metric, index):
    """Make y_true and y_pred with row index ``index``, matching the metric."""
    columns = pd.Index(["x", "y"])
    mu = np.arange(12.0).reshape(6, 2)
    distr = Normal(mu=mu, sigma=1.0, index=index, columns=columns)
    y_true = pd.DataFrame(mu + 0.3, index=index, columns=columns)

    y_pred_type = metric.get_tag("scitype:y_pred")
    if y_pred_type == "pred_proba":
        y_pred = distr
    elif y_pred_type == "pred_quantiles":
        y_pred = distr.quantile([0.1, 0.5, 0.9])
    elif y_pred_type == "pred_interval":
        q = distr.quantile([0.05, 0.95])
        cols = pd.MultiIndex.from_product([columns, [0.9], ["lower", "upper"]])
        y_pred = pd.DataFrame(q.values, index=index, columns=cols)
    else:
        raise ValueError(y_pred_type)
    return y_true, y_pred


def _instances(metric_cls):
    """Return all test instances of a metric class, configured for 2 variables."""
    return metric_cls.create_test_instances_and_names()[0]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.metrics"),
    reason="Test only if skpro.metrics has been changed",
)
@pytest.mark.parametrize("index_type", ["multiindex", "int", "str"])
@pytest.mark.parametrize("multioutput", ["raw_values", "uniform_average"])
@pytest.mark.parametrize("metric_cls", METRICS, ids=METRIC_NAMES)
def test_evaluate_by_index_passes_through_index(metric_cls, multioutput, index_type):
    """Test that evaluate_by_index returns the row index of y_true.

    This includes non-default indices and ``pd.MultiIndex`` row indices.
    """
    index = _make_index(index_type)

    for metric in _instances(metric_cls):
        metric = metric.clone()
        if "multioutput" in metric.get_params():
            metric = metric.set_params(multioutput=multioutput)

        y_true, y_pred = _make_inputs(metric, index)

        res = metric.evaluate_by_index(y_true, y_pred)
        assert isinstance(res, (pd.Series, pd.DataFrame))
        assert len(res) == len(index)
        assert res.index.equals(index)

        # evaluate should still work and return finite values
        res_eval = metric.evaluate(y_true, y_pred)
        assert np.all(np.isfinite(np.asarray(res_eval, dtype=float)))


@pytest.mark.skipif(
    not run_test_module_changed("skpro.metrics"),
    reason="Test only if skpro.metrics has been changed",
)
@pytest.mark.parametrize("metric_cls", METRICS, ids=METRIC_NAMES)
def test_evaluate_by_index_multiindex_same_values(metric_cls):
    """Test that values do not depend on the type of the row index."""
    idx_default = pd.RangeIndex(6)
    idx_multi = _make_index("multiindex")

    for metric in _instances(metric_cls):
        # seed, since some metrics use Monte Carlo approximations
        y_true, y_pred = _make_inputs(metric, idx_default)
        np.random.seed(42)
        res_default = metric.evaluate_by_index(y_true, y_pred)

        y_true, y_pred = _make_inputs(metric, idx_multi)
        np.random.seed(42)
        res_multi = metric.evaluate_by_index(y_true, y_pred)

        np.testing.assert_allclose(
            np.asarray(res_default, dtype=float), np.asarray(res_multi, dtype=float)
        )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.metrics"),
    reason="Test only if skpro.metrics has been changed",
)
def test_evaluate_by_index_numpy_y_true_uses_y_pred_index():
    """Test that the index of y_pred is used if y_true is a numpy array."""
    from skpro.metrics import PinballLoss

    index = _make_index("multiindex")
    metric = PinballLoss()
    y_true, y_pred = _make_inputs(metric, index)

    res = metric.evaluate_by_index(y_true.values, y_pred)
    assert res.index.equals(index)


DISTR_METRICS = [
    cls for cls in METRICS if cls.get_class_tag("scitype:y_pred") == "pred_proba"
]
DISTR_METRIC_NAMES = [cls.__name__ for cls in DISTR_METRICS]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.metrics"),
    reason="Test only if skpro.metrics has been changed",
)
@pytest.mark.parametrize("metric_cls", DISTR_METRICS, ids=DISTR_METRIC_NAMES)
def test_evaluate_by_index_y_true_columns_matched_by_label(metric_cls):
    """Test that y_true columns are matched to y_pred columns by label, not order."""
    index = _make_index("multiindex")

    for metric in _instances(metric_cls):
        metric = metric.clone()
        if "multioutput" in metric.get_params():
            metric = metric.set_params(multioutput="raw_values")

        y_true, y_pred = _make_inputs(metric, index)
        y_true_reordered = y_true[["y", "x"]]

        np.random.seed(42)
        res = metric.evaluate_by_index(y_true, y_pred)
        np.random.seed(42)
        res_reordered = metric.evaluate_by_index(y_true_reordered, y_pred)

        np.testing.assert_allclose(
            np.asarray(res, dtype=float), np.asarray(res_reordered, dtype=float)
        )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.metrics"),
    reason="Test only if skpro.metrics has been changed",
)
@pytest.mark.parametrize("index_type", ["multiindex", "int"])
@pytest.mark.parametrize("metric_cls", METRICS, ids=METRIC_NAMES)
def test_evaluate_by_index_numpy_y_true_same_values(metric_cls, index_type):
    """Test that numpy y_true gives the same values as the DataFrame y_true.

    y_pred has a non-default row index here, so the numpy y_true must be
    matched to y_pred by position, not by its default integer labels.
    """
    index = _make_index(index_type)

    for metric in _instances(metric_cls):
        y_true, y_pred = _make_inputs(metric, index)

        np.random.seed(42)
        res_df = metric.evaluate_by_index(y_true, y_pred)
        np.random.seed(42)
        res_np = metric.evaluate_by_index(y_true.values, y_pred)

        assert res_np.shape == res_df.shape
        assert res_np.index.equals(index)
        np.testing.assert_allclose(
            np.asarray(res_df, dtype=float), np.asarray(res_np, dtype=float)
        )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.metrics"),
    reason="Test only if skpro.metrics has been changed",
)
@pytest.mark.parametrize("c_type", [None, "pandas", "numpy"])
@pytest.mark.parametrize("index_type", ["multiindex", "int"])
@pytest.mark.parametrize("metric_cls", DISTR_METRICS, ids=DISTR_METRIC_NAMES)
def test_evaluate_by_index_reordered_rows(metric_cls, index_type, c_type):
    """Test that scores stay with their row label if y_true rows are reordered."""
    index = _make_index(index_type)
    columns = pd.Index(["x"])
    mu = np.array([3.0, 1.0, 2.0, 0.0, 5.0, 4.0]).reshape(-1, 1)
    y_pred = Normal(mu=mu, sigma=1.0, index=index, columns=columns)
    # different residual in each row, so that mislabelled rows are detected
    y_true = pd.DataFrame(np.arange(6.0), index=index, columns=columns)
    order = [3, 0, 5, 1, 4, 2]

    kwargs, kwargs_reordered = {}, {}
    if c_type is not None:
        C_true = pd.DataFrame([0, 1, 0, 0, 1, 0], index=index, columns=columns)
        C_reordered = C_true.iloc[order]
        if c_type == "numpy":
            C_true, C_reordered = C_true.values, C_reordered.values
        kwargs = {"C_true": C_true}
        kwargs_reordered = {"C_true": C_reordered}

    for metric in _instances(metric_cls):
        np.random.seed(42)
        res = metric.evaluate_by_index(y_true, y_pred, **kwargs)
        np.random.seed(42)
        res_reordered = metric.evaluate_by_index(
            y_true.iloc[order], y_pred, **kwargs_reordered
        )

        assert res_reordered.index.equals(index[order])
        np.testing.assert_allclose(
            np.asarray(res_reordered, dtype=float),
            np.asarray(res, dtype=float)[order],
            atol=0.15,
        )
