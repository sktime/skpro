# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for ResidualDouble with out-of-sample residuals via cv."""

import numpy as np
import pandas as pd
import pytest

from skpro.regression.residual import ResidualDouble
from skpro.tests.test_switch import run_test_for_class


def _make_data(n=200):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"a": rng.uniform(0, 1, n)})
    y = 0.3 * X["a"].to_numpy() + rng.normal(0, 0.05, n)
    y = pd.DataFrame({"y": np.round(y * 10).astype(int)})
    return X, y


@pytest.mark.skipif(
    not run_test_for_class(ResidualDouble),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("residual_trafo", ["absolute", "squared"])
def test_residual_double_cv_int_y(residual_trafo):
    """Integer y with cv gives the same result as the same y as float, see #1270."""
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import KFold

    X, y_int = _make_data()
    y_float = y_int.astype(float)

    sigmas = []
    for y in [y_int, y_float]:
        reg = ResidualDouble(
            LinearRegression(), cv=KFold(5), residual_trafo=residual_trafo
        )
        reg.fit(X, y)
        sigmas.append(np.asarray(reg.predict_proba(X).sigma))

    np.testing.assert_allclose(sigmas[0], sigmas[1])


@pytest.mark.skipif(
    not run_test_for_class(ResidualDouble),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_residual_double_cv_uncovered_in_sample():
    """Indices not in any cv test fold are predicted in-sample, as documented."""
    from sklearn.linear_model import LinearRegression
    from sklearn.model_selection import TimeSeriesSplit

    X, y = _make_data(60)
    y = y.to_numpy().ravel().astype(float)

    est = LinearRegression().fit(X, y)
    reg = ResidualDouble(LinearRegression())
    y_pred = reg._predict_residuals_cv(X, y, TimeSeriesSplit(3), est)

    # first 15 rows are never in a TimeSeriesSplit(3) test fold
    np.testing.assert_allclose(y_pred[:15], est.predict(X.iloc[:15]))
