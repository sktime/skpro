"""Tests for hyperparameter search."""

import numpy as np
import pandas as pd
import pytest

from skpro.metrics.survival import SPLL
from skpro.model_selection import GridSearchCV, RandomizedSearchCV
from skpro.regression.naive import NaiveProbaRegressor
from skpro.regression.online import OnlineRefit
from skpro.survival.compose import FitUncensored
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class([GridSearchCV, RandomizedSearchCV]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "search_cls, params",
    [
        (GridSearchCV, {"param_grid": {}}),
        (RandomizedSearchCV, {"param_distributions": {}, "n_iter": 1}),
    ],
)
@pytest.mark.parametrize("censored_first", [True, False])
def test_full_refit_partial_censoring(search_cls, params, censored_first):
    """Omitting C for either batch is equivalent to marking its rows uncensored."""
    X = pd.DataFrame({"x": range(12)})
    y = pd.DataFrame({"time": [2, 7, 4, 10, 1, 8, 3, 12, 9, 5, 11, 6]})
    C = pd.DataFrame({"time": [0] * 12})
    C.loc[3 if censored_first else 8, "time"] = 1

    search = search_cls(
        estimator=OnlineRefit(FitUncensored(NaiveProbaRegressor())),
        cv=2,
        scoring=SPLL(),
        update_behaviour="full_refit",
        error_score="raise",
        backend_params={"n_jobs": 1},
        **params,
    )
    expected = search.clone().fit(X, y, C=C)
    search.fit(X[:8], y[:8], C=C[:8] if censored_first else None)
    search.update(X[8:], y[8:], C=None if censored_first else C[8:])

    assert search.best_score_ == pytest.approx(expected.best_score_)
    np.testing.assert_allclose(search.predict(X), expected.predict(X))
