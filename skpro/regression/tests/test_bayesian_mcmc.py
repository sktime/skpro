"""Tests for BayesianLinearRegressor."""

import numpy as np
import pandas as pd
import pytest

from skpro.regression.bayesian import BayesianLinearRegressor
from skpro.tests.test_switch import run_test_for_class


def _make_data(n=30):
    """Make X, y from a linear model with two features."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.normal(size=n), "b": rng.uniform(1, 3, size=n)})
    y = pd.DataFrame({"y": 2 * X["a"] - X["b"] + 0.1 * rng.normal(size=n)})
    return X, y


@pytest.mark.skipif(
    not run_test_for_class(BayesianLinearRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_predict_proba_is_reproducible():
    """Predicting twice on the same data gives the same predictive distribution.

    The posterior predictive draws ignored the configured ``random_seed``, so
    repeated predictions on the same data differed.
    """
    pytest.importorskip("pymc_marketing")
    X, y = _make_data()
    sampler_config = {
        "draws": 50,
        "tune": 50,
        "chains": 1,
        "cores": 1,
        "random_seed": 42,
        "progressbar": False,
    }
    reg = BayesianLinearRegressor(sampler_config=sampler_config)
    reg.fit(X, y)

    first = reg.predict_proba(X)
    second = reg.predict_proba(X)

    np.testing.assert_allclose(first.mean(), second.mean())
    np.testing.assert_allclose(first.var(), second.var())
