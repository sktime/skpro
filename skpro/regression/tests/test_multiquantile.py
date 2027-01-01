"""Tests for MultipleQuantileRegressor."""

import numpy as np
import pandas as pd
import pytest
from sklearn.base import BaseEstimator

from skpro.regression.multiquantile import MultipleQuantileRegressor
from skpro.tests.test_switch import run_test_for_class


class _CrossingQuantileRegressor(BaseEstimator):
    """Return crossing quantiles that vary by row to test per-row sorting."""

    def __init__(self, alpha=0.5):
        self.alpha = alpha

    def fit(self, X, y):
        return self

    def predict(self, X):
        return np.asarray(X, dtype=float)[:, 0] * (1.0 - 2.0 * self.alpha) + (
            10.0 - 10.0 * self.alpha
        )


@pytest.mark.skipif(
    not run_test_for_class(MultipleQuantileRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_default_quantiles_differ():
    """With default arguments, higher alpha gives higher quantiles on noisy data."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    y = pd.DataFrame({"y": X["a"] + 3 * rng.normal(size=200)})

    reg = MultipleQuantileRegressor().fit(X, y)
    q = reg.predict_quantiles(X, alpha=[0.1, 0.9])

    assert (q[("y", 0.9)] > q[("y", 0.1)]).all()


@pytest.mark.skipif(
    not run_test_for_class(MultipleQuantileRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "index",
    [
        pd.Index(["a", "b", "a"]),
        pd.Index([0, 1, 0]),
        pd.MultiIndex.from_tuples([("g", 1), ("g", 2), ("g", 1)]),
    ],
)
def test_sort_quantiles_duplicate_index(index):
    """Sorting crossing quantiles works row-wise when X has duplicate index labels."""
    X_fit = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    y_fit = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
    X_dup = pd.DataFrame({"x": [10.0, 1.0, -5.0]}, index=index)
    X_uniq = X_dup.reset_index(drop=True)

    reg = MultipleQuantileRegressor(
        quantile_regressor=_CrossingQuantileRegressor(),
        alpha=[0.1, 0.5, 0.9],
        sort_quantiles=True,
    ).fit(X_fit, y_fit)

    q_dup = reg.predict_quantiles(X_dup, alpha=[0.9, 0.1, 0.5])
    q_uniq = reg.predict_quantiles(X_uniq, alpha=[0.9, 0.1, 0.5])

    assert q_dup.index.equals(index)
    assert list(q_dup.columns) == [("y", 0.9), ("y", 0.1), ("y", 0.5)]
    np.testing.assert_allclose(q_dup.to_numpy(), q_uniq.to_numpy())
    assert (q_dup[("y", 0.1)] <= q_dup[("y", 0.5)]).all()
    assert (q_dup[("y", 0.5)] <= q_dup[("y", 0.9)]).all()

    interval = reg.predict_interval(X_dup, coverage=0.8)
    assert interval.index.equals(index)
    assert (interval.iloc[:, 0] <= interval.iloc[:, 1]).all()

    proba = reg.predict_proba(X_dup)
    assert proba.index.equals(index)
    assert proba.shape == (3, 1)


@pytest.mark.skipif(
    not run_test_for_class(MultipleQuantileRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_predict_proba_multiindex_level_order():
    """predict_proba keeps alpha as level 0 for MultiIndex inputs."""
    X_fit = pd.DataFrame({"x": [1.0, 2.0, 3.0]})
    y_fit = pd.DataFrame({"y": [1.0, 2.0, 3.0]})
    index = pd.MultiIndex.from_tuples([("g", 1), ("g", 2), ("g", 3)])
    X_mi = pd.DataFrame({"x": [10.0, 1.0, -5.0]}, index=index)

    reg = MultipleQuantileRegressor(
        quantile_regressor=_CrossingQuantileRegressor(),
        alpha=[0.1, 0.5, 0.9],
        sort_quantiles=True,
    ).fit(X_fit, y_fit)

    q = reg.predict_quantiles(X_mi, alpha=[0.1, 0.5, 0.9])
    proba = reg.predict_proba(X_mi)

    assert proba.index.equals(index)
    assert list(proba.spl.index.get_level_values(0).unique()) == [0.1, 0.5, 0.9]
    assert (proba.weights > 0).all()
    for a in [0.1, 0.5, 0.9]:
        np.testing.assert_allclose(proba.ppf(a).to_numpy().ravel(), q[("y", a)])
    assert proba.sample(2).shape == (6, 1)
