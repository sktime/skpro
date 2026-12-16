"""Tests for evaluate utility."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
# based on the sktime tests of the same name

__author__ = ["fkiraly"]


import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold, ShuffleSplit

from skpro.benchmarking.evaluate import evaluate
from skpro.metrics import CRPS, EmpiricalCoverage, LogLoss, PinballLoss
from skpro.regression.residual import ResidualDouble
from skpro.tests.test_switch import run_test_module_changed


def _check_evaluate_output(out, cv, y, scoring):
    assert isinstance(out, pd.DataFrame)

    if hasattr(scoring, "get_tag"):
        scitype = scoring.get_tag("scitype:y_pred", raise_error=False)
    else:
        scitype = None

    # Check column names.
    assert set(out.columns) == {
        "fit_time",
        "len_y_train",
        f"{scitype}_time",
        f"test_{scoring.name}",
    }

    # Check number of rows against number of splits.
    n_splits = cv.get_n_splits(y)
    assert out.shape[0] == n_splits

    # Check that all timings are positive.
    assert np.all(out.filter(like="_time") >= 0)

    # Check training set sizes
    assert np.all(out["len_y_train"] > 0)


def _get_pred_method(scoring):
    """Get the prediction method for a given scoring function."""
    pred_type = {
        "pred_quantiles": "predict_quantiles",
        "pred_interval": "predict_interval",
        "pred_proba": "predict_proba",
        None: "predict",
    }

    if hasattr(scoring, "get_tag"):
        scitype = scoring.get_tag("scitype:y_pred", raise_error=False)
    else:
        scitype = None

    return pred_type[scitype]


CVs = [
    KFold(n_splits=3),
    ShuffleSplit(n_splits=3, test_size=0.5, random_state=42),
]

METRICS = [CRPS, EmpiricalCoverage, LogLoss, PinballLoss]


@pytest.mark.skipif(
    not run_test_module_changed(["skpro.benchmarking", "skpro.metrics"]),
    reason="Test only if skpro.benchmarking or skpro.metrics has been changed",
)
@pytest.mark.parametrize("cv", CVs)
@pytest.mark.parametrize("scoring", METRICS)
@pytest.mark.parametrize("backend", [None, "dask", "loky", "threading"])
def test_evaluate_common_configs(cv, scoring, backend):
    """Test evaluate common configs."""
    # skip test for dask backend if dask is not installed
    if backend == "dask" and not _check_soft_dependencies("dask", severity="none"):
        return None

    X, y = load_diabetes(return_X_y=True, as_frame=True)
    y = pd.DataFrame(y)
    estimator = ResidualDouble(LinearRegression(), min_scale=1)

    scoring = scoring()

    out = evaluate(
        estimator=estimator,
        X=X,
        y=y,
        cv=cv,
        scoring=scoring,
        backend=backend,
    )
    _check_evaluate_output(out, cv, y, scoring)

    # check scoring
    actual = out.loc[:, f"test_{scoring.name}"]

    n_splits = cv.get_n_splits(X)
    expected = np.empty(n_splits)

    for i, (train, test) in enumerate(cv.split(y)):
        X_train, y_train = X.iloc[train], y.iloc[train]
        X_test, y_test = X.iloc[test], y.iloc[test]
        est = estimator.clone()
        est.fit(X_train, y_train)

        pred_method = _get_pred_method(scoring)
        y_pred = getattr(est, pred_method)(X_test)
        expected[i] = scoring(y_test, y_pred, y_train=y_train)

    np.testing.assert_array_equal(actual, expected)


@pytest.mark.skipif(
    not run_test_module_changed(["skpro.benchmarking", "skpro.metrics"]),
    reason="Test only if skpro.benchmarking or skpro.metrics has been changed",
)
def test_evaluate_scoring_none_str_callable_and_parameterized():
    """Test evaluate with None, craft string, plain callable, and parameterized."""
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X, y = X.iloc[:40], pd.DataFrame(y.iloc[:40])
    estimator = ResidualDouble(LinearRegression(), min_scale=1)
    cv = KFold(n_splits=2)

    def mae_loss(y_true, y_pred):
        return float((y_true - y_pred).abs().mean().iloc[0])

    out_none = evaluate(estimator=estimator, X=X, y=y, cv=cv, scoring=None)
    assert "test_CRPS" in out_none.columns
    assert "pred_proba_time" in out_none.columns

    out_str = evaluate(estimator=estimator, X=X, y=y, cv=cv, scoring="CRPS()")
    np.testing.assert_allclose(out_str["test_CRPS"], out_none["test_CRPS"])

    out_call = evaluate(estimator=estimator, X=X, y=y, cv=cv, scoring=mae_loss)
    assert "test_mae_loss" in out_call.columns
    assert "pred_time" in out_call.columns
    assert np.all(out_call["test_mae_loss"] >= 0)

    out_param = evaluate(
        estimator=estimator,
        X=X,
        y=y,
        cv=cv,
        scoring=[PinballLoss(alpha=0.5), EmpiricalCoverage(coverage=0.9)],
    )
    assert "test_PinballLoss_0.5" in out_param.columns
    assert "pred_quantiles_0.5_time" in out_param.columns
    assert "test_EmpiricalCoverage_0.9" in out_param.columns
    assert "pred_interval_0.9_time" in out_param.columns


@pytest.mark.skipif(
    not run_test_module_changed(["skpro.benchmarking", "skpro.metrics"]),
    reason="Test only if skpro.benchmarking or skpro.metrics has been changed",
)
def test_evaluate_duplicate_callables_and_mixed_timing():
    """Test duplicate callable scorers and mixed point/proba timing preservation."""
    from functools import partial

    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X, y = X.iloc[:40], pd.DataFrame(y.iloc[:40])
    estimator = ResidualDouble(LinearRegression(), min_scale=1)
    cv = KFold(n_splits=2)

    def scaled_mae(y_true, y_pred, scale=1.0):
        return float((y_true - y_pred).abs().mean().iloc[0]) * scale

    scorers = [
        lambda yt, yp: 1.0,
        lambda yt, yp: 2.0,
        partial(scaled_mae, scale=1.0),
        partial(scaled_mae, scale=2.0),
    ]
    out_dup = evaluate(estimator=estimator, X=X, y=y, cv=cv, scoring=scorers)
    assert list(out_dup.columns[:4]) == [
        "test_<lambda>",
        "test_<lambda>_1",
        "test_partial",
        "test_partial_1",
    ]
    np.testing.assert_allclose(out_dup["test_<lambda>"], 1.0)
    np.testing.assert_allclose(out_dup["test_<lambda>_1"], 2.0)
    np.testing.assert_allclose(out_dup["test_partial_1"], 2.0 * out_dup["test_partial"])

    import time

    class _SlowPredictRegressor(ResidualDouble):
        def _predict(self, X_pred):
            time.sleep(0.01)
            return super()._predict(X_pred)

    slow_est = _SlowPredictRegressor(LinearRegression(), min_scale=1)

    def point_mae(y_true, y_pred):
        return float((y_true - y_pred).abs().mean().iloc[0])

    out_fwd = evaluate(
        estimator=slow_est, X=X, y=y, cv=cv, scoring=[point_mae, CRPS()]
    )
    out_rev = evaluate(
        estimator=slow_est, X=X, y=y, cv=cv, scoring=[CRPS(), point_mae]
    )
    assert "pred_time" in out_fwd.columns and "pred_proba_time" in out_fwd.columns
    assert "pred_time" in out_rev.columns and "pred_proba_time" in out_rev.columns
    assert np.all(out_fwd["pred_time"] >= 0.008)
    assert np.all(out_rev["pred_time"] >= 0.008)


@pytest.mark.skipif(
    not run_test_module_changed(["skpro.benchmarking", "skpro.metrics"]),
    reason="Test only if skpro.benchmarking or skpro.metrics has been changed",
)
def test_evaluate_error_score_on_partial_fold_failure():
    """Test error_score is stored for missing fold scores without dropping others."""
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X, y = X.iloc[:30], pd.DataFrame(y.iloc[:30])
    cv = KFold(n_splits=2)

    class _FailFirstFold(ResidualDouble):
        def _fit(self, X_tr, y_tr):
            if int(X_tr.index[0]) > 0:
                raise RuntimeError("fold failure")
            return super()._fit(X_tr, y_tr)

    out = evaluate(
        estimator=_FailFirstFold(LinearRegression(), min_scale=1),
        X=X,
        y=y,
        cv=cv,
        scoring=PinballLoss(alpha=0.5),
        error_score=123.0,
    )
    scores = out["test_PinballLoss_0.5"]
    assert scores.iloc[0] == pytest.approx(123.0)
    assert np.isfinite(scores.iloc[1])
    assert scores.iloc[1] != 123.0
