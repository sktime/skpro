"""Tests for NGBoostRegressor, including TDistribution parameter mapping."""

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies
from sklearn.datasets import load_diabetes

from skpro.distributions.t import TDistribution
from skpro.regression.ensemble import NGBoostRegressor


@pytest.mark.skipif(
    not _check_soft_dependencies("ngboost", severity="none"),
    reason="skip test if required soft dependency ngboost is not available",
)
def test_ngboost_tdistribution_preserves_df():
    """NGBoostRegressor(dist='TDistribution') should forward learned df."""
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X = X.iloc[:60]
    y = pd.DataFrame(y.iloc[:60])

    reg = NGBoostRegressor(
        dist="TDistribution",
        n_estimators=15,
        learning_rate=0.01,
        verbose=False,
        random_state=42,
    )
    reg.fit(X, y)

    raw_pred = reg._pred_dist(X.iloc[:5])
    proba = reg.predict_proba(X.iloc[:5])

    assert isinstance(proba, TDistribution)
    np.testing.assert_allclose(
        proba.df.to_numpy().ravel(),
        raw_pred.params["df"],
    )
    np.testing.assert_allclose(
        proba.mu.to_numpy().ravel(),
        raw_pred.params["loc"],
    )
    np.testing.assert_allclose(
        proba.sigma.to_numpy().ravel(),
        raw_pred.params["scale"],
    )


@pytest.mark.skipif(
    not _check_soft_dependencies("ngboost", severity="none"),
    reason="skip test if required soft dependency ngboost is not available",
)
def test_ngboost_tfixeddf():
    """NGBoostRegressor(dist='TFixedDf') should return TDistribution with df=3."""
    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X = X.iloc[:60]
    y = pd.DataFrame(y.iloc[:60])

    reg = NGBoostRegressor(
        dist="TFixedDf",
        n_estimators=20,
        verbose=False,
        random_state=42,
    )
    reg.fit(X, y)

    proba = reg.predict_proba(X.iloc[:5])

    assert isinstance(proba, TDistribution)
    np.testing.assert_allclose(proba.df.to_numpy().ravel(), 3.0)
