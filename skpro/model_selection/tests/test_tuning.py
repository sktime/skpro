"""Tests for GridSearchCV and RandomizedSearchCV."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import warnings

import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import KFold

from skpro.metrics import (
    CRPS,
    ConstraintViolation,
    EmpiricalCoverage,
    IntervalWidth,
    PinballLoss,
)
from skpro.metrics.survival import ConcordanceHarrell
from skpro.model_selection import GridSearchCV, RandomizedSearchCV
from skpro.regression.online import OnlineRefit
from skpro.regression.residual import ResidualDouble
from skpro.survival.compose import ConditionUncensored
from skpro.tests.test_switch import run_test_module_changed

MODULE_DEPS = ["skpro.model_selection", "skpro.benchmarking", "skpro.metrics"]


def _get_small_regression_data():
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    return X.iloc[:40], pd.DataFrame(y.iloc[:40])


@pytest.mark.skipif(
    not run_test_module_changed(MODULE_DEPS),
    reason="Test only if model_selection, benchmarking, or metrics changed",
)
@pytest.mark.parametrize("tuner_cls", [GridSearchCV, RandomizedSearchCV])
@pytest.mark.parametrize(
    "scoring, expected_score_col, expected_time_col",
    [
        (None, "mean_test_CRPS", "mean_pred_proba_time"),
        (CRPS(), "mean_test_CRPS", "mean_pred_proba_time"),
        ("CRPS", "mean_test_CRPS", "mean_pred_proba_time"),
        ("CRPS()", "mean_test_CRPS", "mean_pred_proba_time"),
        (
            "PinballLoss(alpha=0.5)",
            "mean_test_PinballLoss_0.5",
            "mean_pred_quantiles_0.5_time",
        ),
        (
            PinballLoss(alpha=0.5),
            "mean_test_PinballLoss_0.5",
            "mean_pred_quantiles_0.5_time",
        ),
        (
            PinballLoss(alpha=[0.1, 0.9]),
            "mean_test_PinballLoss_[0.1, 0.9]",
            "mean_pred_quantiles_[0.1, 0.9]_time",
        ),
        (
            EmpiricalCoverage(coverage=0.9),
            "mean_test_EmpiricalCoverage_0.9",
            "mean_pred_interval_0.9_time",
        ),
        (
            IntervalWidth(coverage=0.9),
            "mean_test_IntervalWidth_0.9",
            "mean_pred_interval_0.9_time",
        ),
        (
            ConstraintViolation(coverage=0.9),
            "mean_test_ConstraintViolation_0.9",
            "mean_pred_interval_0.9_time",
        ),
    ],
)
def test_tuning_scoring_variants(
    tuner_cls, scoring, expected_score_col, expected_time_col
):
    """Test GridSearchCV and RandomizedSearchCV across scoring types."""
    X, y = _get_small_regression_data()
    est = ResidualDouble(LinearRegression(), min_scale=1.0)
    cv = KFold(n_splits=2)
    param_space = {"estimator__fit_intercept": [True, False]}

    kwargs = {
        "estimator": est,
        "cv": cv,
        "scoring": scoring,
        "backend": None,
        "error_score": "raise",
    }
    if tuner_cls is GridSearchCV:
        kwargs["param_grid"] = param_space
    else:
        kwargs["param_distributions"] = param_space
        kwargs["n_iter"] = 2
        kwargs["random_state"] = 42

    tuner = tuner_cls(**kwargs)
    tuner.fit(X, y)

    assert expected_score_col in tuner.cv_results_.columns
    assert expected_time_col in tuner.cv_results_.columns
    assert "mean_fit_time" in tuner.cv_results_.columns
    assert np.isfinite(tuner.best_score_)
    y_pred = tuner.predict(X.iloc[:5])
    assert y_pred.shape == (5, 1)


@pytest.mark.skipif(
    not run_test_module_changed(MODULE_DEPS),
    reason="Test only if model_selection, benchmarking, or metrics changed",
)
@pytest.mark.parametrize("tuner_cls", [GridSearchCV, RandomizedSearchCV])
def test_tuning_callable_scoring(tuner_cls):
    """Test tuning with a plain callable scoring function."""
    X, y = _get_small_regression_data()
    est = ResidualDouble(LinearRegression(), min_scale=1.0)
    cv = KFold(n_splits=2)
    param_space = {"estimator__fit_intercept": [True, False]}

    def custom_mae(y_true, y_pred):
        return float((y_true - y_pred).abs().mean().iloc[0])

    if tuner_cls is GridSearchCV:
        tuner = GridSearchCV(est, cv, param_space, scoring=custom_mae, backend=None)
    else:
        tuner = RandomizedSearchCV(
            est,
            cv,
            param_space,
            n_iter=2,
            scoring=custom_mae,
            random_state=42,
            backend=None,
        )
    tuner.fit(X, y)

    assert "mean_test_custom_mae" in tuner.cv_results_.columns
    assert "mean_pred_time" in tuner.cv_results_.columns
    assert np.isfinite(tuner.best_score_)


@pytest.mark.skipif(
    not run_test_module_changed(MODULE_DEPS),
    reason="Test only if model_selection, benchmarking, or metrics changed",
)
def test_randomized_search_backend_loky():
    """Test RandomizedSearchCV accepts and runs with backend='loky'."""
    X, y = _get_small_regression_data()
    est = ResidualDouble(LinearRegression(), min_scale=1.0)
    tuner = RandomizedSearchCV(
        estimator=est,
        cv=KFold(n_splits=2),
        param_distributions={"estimator__fit_intercept": [True, False]},
        n_iter=2,
        scoring=PinballLoss(alpha=0.5),
        random_state=42,
        backend="loky",
    )
    tuner.fit(X, y)
    assert tuner.backend == "loky"
    assert np.isfinite(tuner.best_score_)


@pytest.mark.skipif(
    not run_test_module_changed(MODULE_DEPS),
    reason="Test only if model_selection, benchmarking, or metrics changed",
)
def test_tuning_survival_and_n_best_estimators():
    """Test survival tuning with C and return_n_best_estimators bounds."""
    X, y = _get_small_regression_data()
    y = y.abs() + 1.0
    C = pd.DataFrame(
        (np.arange(len(y)) % 4 == 0).astype(int), index=y.index, columns=y.columns
    )
    est = ConditionUncensored(ResidualDouble(LinearRegression(), min_scale=1.0))

    tuner = GridSearchCV(
        estimator=est,
        cv=KFold(n_splits=2),
        param_grid={"estimator__estimator__fit_intercept": [True, False]},
        scoring=ConcordanceHarrell(),
        return_n_best_estimators=5,
        backend=None,
        error_score="raise",
    )
    tuner.fit(X, y, C=C)

    assert len(tuner.n_best_estimators_) == 2
    assert tuner.n_best_estimators_[0][1] is tuner.best_estimator_
    assert tuner.predict_proba(X.iloc[:5]).shape == (5, 1)


@pytest.mark.skipif(
    not run_test_module_changed(MODULE_DEPS),
    reason="Test only if model_selection, benchmarking, or metrics changed",
)
def test_tuning_all_failed_candidates_raises_without_future_warning():
    """Test all-failed candidates raise RuntimeError cleanly without warning."""
    X, y = _get_small_regression_data()

    class _AlwaysFailRegressor(ResidualDouble):
        def _fit(self, X, y, C=None):
            raise RuntimeError("intentional failure")

    tuner = GridSearchCV(
        estimator=_AlwaysFailRegressor(LinearRegression()),
        cv=KFold(n_splits=2),
        param_grid={"min_scale": [1e-4, 1e-2]},
        scoring=CRPS(),
        error_score=np.nan,
        backend=None,
    )
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always", FutureWarning)
        with pytest.raises(RuntimeError, match="All fits of estimator failed"):
            tuner.fit(X, y)
    assert not any(issubclass(w.category, FutureWarning) for w in caught)


@pytest.mark.skipif(
    not run_test_module_changed(MODULE_DEPS),
    reason="Test only if model_selection, benchmarking, or metrics changed",
)
@pytest.mark.parametrize("update_behaviour", ["no_update", "inner_only", "full_refit"])
def test_tuning_update_behaviours(update_behaviour):
    """Test GridSearchCV update behaviours with update-capable inner estimator."""
    X, y = _get_small_regression_data()
    est = OnlineRefit(ResidualDouble(LinearRegression(), min_scale=1.0))
    tuner = GridSearchCV(
        estimator=est,
        cv=KFold(n_splits=2),
        param_grid={"estimator__estimator__fit_intercept": [True, False]},
        scoring=PinballLoss(alpha=0.5),
        backend=None,
        update_behaviour=update_behaviour,
    )
    tuner.fit(X.iloc[:25], y.iloc[:25])
    tuner.update(X.iloc[25:], y.iloc[25:])
    assert tuner.predict(X.iloc[:5]).shape == (5, 1)
