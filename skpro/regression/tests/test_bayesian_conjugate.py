"""Tests for BayesianConjugateLinearRegressor."""

import numpy as np
import pandas as pd
import pytest

from skpro.regression.bayesian import BayesianConjugateLinearRegressor
from skpro.regression.compose import Pipeline
from skpro.tests.test_switch import run_test_for_class


def _make_data(n=30):
    """Make X, y from a linear model with two features."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.uniform(1, 3, size=n)})
    y = pd.DataFrame({"y": 2 * X["a"] - X["b"] + 0.1 * rng.normal(size=n)})
    return X, y


def _assert_same_proba(actual, expected):
    """Check that two predictive distributions have the same mean and variance."""
    np.testing.assert_allclose(actual.mean(), expected.mean())
    np.testing.assert_allclose(actual.var(), expected.var())


@pytest.mark.skipif(
    not run_test_for_class(BayesianConjugateLinearRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("y_type", ["DataFrame", "Series", "numpy1D"])
@pytest.mark.parametrize("in_pipeline", [True, False])
def test_conjugate_update_same_as_fit(in_pipeline, y_type):
    """Fit on one batch and update with the rest is the same as fit on all data.

    Inside a pipeline, the data passed to update was discarded.
    """
    X, y = _make_data()
    reg = BayesianConjugateLinearRegressor(np.eye(2), noise_precision=100.0)
    if in_pipeline:
        reg = Pipeline([("regressor", reg)])

    y_new = {"DataFrame": y, "Series": y["y"], "numpy1D": y["y"].to_numpy()}[y_type]

    expected = reg.clone().fit(X, y).predict_proba(X)
    reg.fit(X[:5], y[:5]).update(X[5:], y_new[5:])

    _assert_same_proba(reg.predict_proba(X), expected)


@pytest.mark.skipif(
    not run_test_for_class(BayesianConjugateLinearRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_conjugate_update_checks_columns():
    """Update with other columns than in fit raises, same as in predict."""
    X, y = _make_data()
    reg = BayesianConjugateLinearRegressor(np.eye(2)).fit(X[:5], y[:5])

    with pytest.raises(ValueError, match="same columns"):
        reg.update(X[["b", "a"]][5:], y[5:])


@pytest.mark.skipif(
    not run_test_for_class(BayesianConjugateLinearRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("name", ["y", "other", None])
def test_conjugate_update_after_predict(name):
    """Predict between fit and update does not change the result of update.

    The column name stored by predict made update drop a Series with another name.
    """
    X, y = _make_data()
    reg = BayesianConjugateLinearRegressor(np.eye(2), noise_precision=100.0)
    y_new = y["y"][5:].rename(name)

    expected = reg.clone().fit(X, y).predict_proba(X)
    reg.fit(X[:5], y["y"][:5].to_numpy())
    reg.predict(X)
    reg.update(X[5:], y_new)

    _assert_same_proba(reg.predict_proba(X), expected)
