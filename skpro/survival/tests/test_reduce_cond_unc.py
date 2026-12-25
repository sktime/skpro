"""Tests for ConditionUncensored."""

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import StandardScaler

from skpro.regression.compose import TransformedTargetRegressor
from skpro.regression.residual import ResidualDouble
from skpro.survival.compose import ConditionUncensored
from skpro.tests.test_switch import run_test_for_class


def _make_censored_data(n=30):
    """Create features, time to event, and censoring indicator."""
    rng = np.random.default_rng(42)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.normal(size=n)})
    y = pd.DataFrame({"time": 20 + 3 * X["a"] + rng.normal(size=n)})
    C = pd.DataFrame({"time": np.arange(n) % 2})
    return X, y, C


@pytest.mark.skipif(
    not run_test_for_class(ConditionUncensored),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_condition_uncensored_column_names():
    """Test that predictions do not depend on the column name of C."""
    X, y, C = _make_censored_data()
    est = ConditionUncensored(ResidualDouble(LinearRegression()))

    expected = est.clone().fit(X, y, C=C).predict(X)
    result = est.clone().fit(X, y, C=C.rename(columns={"time": "event"})).predict(X)

    pd.testing.assert_frame_equal(result, expected)


@pytest.mark.skipif(
    not run_test_for_class([ConditionUncensored, TransformedTargetRegressor]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_condition_uncensored_transformed_target():
    """Test that target transformation works with censored data."""
    X, y, C = _make_censored_data()
    est = ConditionUncensored(ResidualDouble(LinearRegression()))
    est_scaled = TransformedTargetRegressor(est.clone(), StandardScaler())

    # scaling y does not change the predictions of a linear regression
    expected = est.fit(X, y, C=C).predict(X)
    result = est_scaled.fit(X, y, C=C).predict(X)

    pd.testing.assert_frame_equal(result, expected)
