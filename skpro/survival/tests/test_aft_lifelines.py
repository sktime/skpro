"""Tests for lifelines AFT survival models."""

import numpy as np
import pandas as pd
import pytest

from skpro.survival.aft import AFTLogNormal
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(AFTLogNormal),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_aft_lognormal_matches_lifelines():
    """Test that AFTLogNormal predictive median and mean match lifelines."""
    from lifelines import LogNormalAFTFitter
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X = X.iloc[:100]
    y = pd.DataFrame(y.iloc[:100])

    y_pred = AFTLogNormal().fit(X, y).predict_proba(X)
    median_skpro = y_pred.ppf(0.5).iloc[:, 0].values
    mean_skpro = y_pred.mean().iloc[:, 0].values

    lifelines_est = LogNormalAFTFitter()
    lifelines_est.fit(pd.concat([X, y], axis=1), duration_col="target")
    median_lifelines = lifelines_est.predict_median(X).values
    mean_lifelines = lifelines_est.predict_expectation(X).values

    np.testing.assert_allclose(median_skpro, median_lifelines, rtol=1e-6)
    np.testing.assert_allclose(mean_skpro, mean_lifelines, rtol=1e-6)
