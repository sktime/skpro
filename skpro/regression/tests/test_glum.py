"""Tests Glum regressor."""

import numpy as np
import pandas as pd
import pytest

from skpro.regression.linear import GlumRegressor
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(GlumRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_glum_simple_use():
    """Test simple use of Glum regressor."""
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X = X.iloc[:200]
    y = y.iloc[:200]
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    reg = GlumRegressor(dist="normal")
    reg.fit(X_train, y_train)
    y_pred = reg.predict(X_test)
    y_pred_proba = reg.predict_proba(X_test)

    assert len(y_pred) == len(y_test)
    assert len(y_pred_proba) == len(y_test)


@pytest.mark.skipif(
    not run_test_for_class(GlumRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "dist", ["normal", "gamma", "poisson", "negative.binomial", "negative.binomial(2)"]
)
def test_glum_predict_var_same_as_predict_proba(dist):
    """Variance is the same in predict_var and predict_proba.

    predict_var used the estimated dispersion also for Poisson and negative binomial,
    where the predicted distribution does not have a dispersion parameter.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=200), "b": rng.uniform(size=200)})
    mean = np.exp(1 + 0.4 * X["a"] + 0.3 * X["b"])
    # counts with larger variance than Poisson, plus 1 as gamma needs positive values
    y = pd.DataFrame({"y": rng.negative_binomial(2, 2 / (2 + mean)) + 1})

    link = "identity" if dist == "normal" else "log"
    reg = GlumRegressor(dist=dist, link=link).fit(X, y)

    y_pred_proba = reg.predict_proba(X)
    np.testing.assert_allclose(reg.predict(X), y_pred_proba.mean())
    np.testing.assert_allclose(reg.predict_var(X), y_pred_proba.var())
