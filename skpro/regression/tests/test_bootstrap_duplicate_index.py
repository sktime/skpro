"""Test that bootstrap based regressors sample rows by position, not by label."""

# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from skpro.regression.bootstrap import BootstrapRegressor
from skpro.regression.enbpi import EnbpiRegressor
from skpro.regression.ensemble import BaggingRegressor
from skpro.regression.online import OnlineRefit
from skpro.regression.residual import ResidualDouble
from skpro.tests.test_switch import run_test_module_changed

REGRESSORS = [
    BootstrapRegressor(LinearRegression(), random_state=42),
    EnbpiRegressor(LinearRegression(), random_state=42),
    # OnlineRefit ensures that update of the ensemble members is not a no-op
    BaggingRegressor(OnlineRefit(ResidualDouble(LinearRegression())), random_state=42),
]


def _make_data(index, seed):
    rng = np.random.default_rng(seed)
    n = len(index)
    X = pd.DataFrame({"a": rng.normal(size=n)}, index=index)
    y = pd.DataFrame({"y": 3 * X["a"] + rng.normal(size=n)}, index=index)
    return X, y


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
@pytest.mark.parametrize("regressor", REGRESSORS, ids=lambda x: type(x).__name__)
def test_duplicate_index_does_not_change_predictions(regressor):
    """Row labels of the training data should not affect the fitted model.

    Rows were selected via ``loc`` on the sampled labels, so each draw of a duplicated
    label selected all rows with that label, and predictive variance was too small.
    """
    X_test = pd.DataFrame({"a": [0.0, 1.0, 2.0]})

    # duplicated labels, as obtained from pd.concat of two data frames
    ix_unique = pd.RangeIndex(60)
    ix_duplicated = ix_unique % 30

    reg_unique = regressor.clone().fit(*_make_data(ix_unique, seed=0))
    reg_duplicated = regressor.clone().fit(*_make_data(ix_duplicated, seed=0))

    def _assert_same_predictions():
        proba_unique = reg_unique.predict_proba(X_test)
        proba_duplicated = reg_duplicated.predict_proba(X_test)
        pd.testing.assert_frame_equal(proba_unique.mean(), proba_duplicated.mean())
        pd.testing.assert_frame_equal(proba_unique.var(), proba_duplicated.var())

    _assert_same_predictions()

    if regressor.get_tag("capability:update"):
        reg_unique.update(*_make_data(ix_unique, seed=1))
        reg_duplicated.update(*_make_data(ix_duplicated, seed=1))
        _assert_same_predictions()
