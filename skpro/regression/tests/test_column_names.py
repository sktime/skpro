"""Tests for regressors with column names that are not strings."""

import numpy as np
import pandas as pd
import pytest
from sklearn.preprocessing import StandardScaler
from sklearn.tree import DecisionTreeClassifier

from skpro.regression.binned import HistBinnedProbaRegressor
from skpro.regression.compose import TransformedTargetRegressor
from skpro.regression.gp import GaussianProcess
from skpro.regression.linear import BayesianRidge, PoissonRegressor
from skpro.tests.test_switch import run_test_module_changed

REGRESSORS = [
    BayesianRidge(),
    GaussianProcess(),
    HistBinnedProbaRegressor(DecisionTreeClassifier(random_state=0), bins=4),
    PoissonRegressor(),
    TransformedTargetRegressor(BayesianRidge(), StandardScaler()),
]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
@pytest.mark.parametrize("regressor", REGRESSORS, ids=lambda x: type(x).__name__)
def test_integer_column_names(regressor):
    """Test that integer column names work, and that input data is not changed.

    Integers are the default column names in ``pandas``, and are also used internally
    if ``X`` is ``numpy``.
    """
    rng = np.random.default_rng(42)
    X = pd.DataFrame(rng.normal(size=(50, 3)))
    y = pd.DataFrame(np.exp(0.3 * X.sum(axis=1)))
    X_train, X_test, y_train = X[:40], X[40:], y[:40]
    inputs = [X_train, X_test, y_train]
    inputs_copy = [df.copy() for df in inputs]

    reg = regressor.clone().fit(X_train, y_train)
    y_pred = reg.predict(X_test)
    y_pred_var = reg.predict_proba(X_test).var()

    for df, df_copy in zip(inputs, inputs_copy):
        pd.testing.assert_frame_equal(df, df_copy)
    assert list(y_pred.columns) == [0]
    assert list(y_pred_var.columns) == [0]

    # predictions are the same as with string column names
    X_str = X.rename(columns=str)
    reg_str = regressor.clone().fit(X_str[:40], y_train)
    np.testing.assert_allclose(y_pred, reg_str.predict(X_str[40:]))
    np.testing.assert_allclose(y_pred_var, reg_str.predict_proba(X_str[40:]).var())

    # and the same for numpy X
    reg_np = regressor.clone().fit(X_train.to_numpy(), y_train)
    np.testing.assert_allclose(
        y_pred_var, reg_np.predict_proba(X_test.to_numpy()).var()
    )
