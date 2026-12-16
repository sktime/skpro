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
from skpro.regression.base import BaseProbaRegressor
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


class _TiedArrayParamRegressor(BaseProbaRegressor):
    """Constant-prediction regressor accepting a NumPy array parameter."""

    def __init__(self, weights=None):
        self.weights = weights
        super().__init__()

    def _fit(self, X, y, C=None):
        self._mean = float(y.iloc[:, 0].mean())
        self._cols = y.columns
        return self

    def _predict(self, X):
        return pd.DataFrame(
            np.full((len(X), len(self._cols)), self._mean),
            index=X.index,
            columns=self._cols,
        )

    def _predict_var(self, X):
        return pd.DataFrame(
            np.ones((len(X), len(self._cols))),
            index=X.index,
            columns=self._cols,
        )


@pytest.mark.skipif(
    not run_test_module_changed(MODULE_DEPS),
    reason="Test only if model_selection, benchmarking, or metrics changed",
)
def test_tuning_tied_candidates_with_numpy_array_params():
    """Test tied candidates with NumPy array params do not raise ValueError."""
    X, y = _get_small_regression_data()
    tuner = GridSearchCV(
        estimator=_TiedArrayParamRegressor(),
        cv=KFold(n_splits=2),
        param_grid={"weights": [np.array([1.0, 2.0]), np.array([3.0, 4.0])]},
        scoring=CRPS(),
        return_n_best_estimators=2,
        backend=None,
        error_score="raise",
    )
    tuner.fit(X, y)
    assert len(tuner.n_best_estimators_) == 2
    best_matches = [
        est is tuner.best_estimator_ for _, est in tuner.n_best_estimators_
    ]
    assert sum(best_matches) == 1


@pytest.mark.skipif(
    not run_test_module_changed(MODULE_DEPS),
    reason="Test only if model_selection, benchmarking, or metrics changed",
)
def test_tuning_numeric_error_score_penalizes_partial_failure():
    """Test numeric error_score is averaged on failed folds for PinballLoss."""
    X, y = _get_small_regression_data()
    X = X.reset_index(drop=True)
    y = y.reset_index(drop=True)

    class _ConditionalFailRegressor(ResidualDouble):
        def __init__(self, estimator, fail_on_later_fold=False, min_scale=1.0):
            self.fail_on_later_fold = fail_on_later_fold
            super().__init__(estimator=estimator, min_scale=min_scale)

        def _fit(self, X_tr, y_tr):
            if self.fail_on_later_fold and int(X_tr.index[0]) > 0:
                raise RuntimeError("fold failure")
            return super()._fit(X_tr, y_tr)

    tuner = GridSearchCV(
        estimator=_ConditionalFailRegressor(LinearRegression()),
        cv=KFold(n_splits=2),
        param_grid={"fail_on_later_fold": [True, False]},
        scoring=PinballLoss(alpha=0.5),
        error_score=1000.0,
        backend=None,
    )
    tuner.fit(X, y)
    assert tuner.best_params_ == {"fail_on_later_fold": False}
