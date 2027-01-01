"""Tests for ResidualDouble regressor."""

import numpy as np
import pandas as pd
import pytest

from skpro.regression.residual import ResidualDouble
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(ResidualDouble),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_residual_double_squared_scale():
    """Test that residual_trafo="squared" predicts the noise sd, not the variance.

    Failure case of #492: the residual model is fitted to squared residuals, so it
    predicts the variance, which was passed to the distribution as the scale.
    """
    from sklearn.linear_model import LinearRegression

    rng = np.random.default_rng(42)
    n, sigma = 2000, 2.0
    x = rng.normal(size=n)
    X = pd.DataFrame({"x": x})
    y = pd.DataFrame({"y": x + sigma * rng.normal(size=n)})

    reg = ResidualDouble(LinearRegression(), residual_trafo="squared")
    y_pred = reg.fit(X, y).predict_proba(X)

    np.testing.assert_allclose(y_pred.sigma, sigma, rtol=0.1)
