"""Regression tests for bugs in the regressor base class."""

import numpy as np
import pandas as pd
import pytest

from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
def test_predict_quantiles_from_interval_multivariate():
    """Regression test for quantiles defaulting to intervals, multivariate case.

    Quantiles derived from ``_predict_interval`` were assigned to the wrong
    variables and alphas if ``y`` had more than one variable.
    """
    from skpro.regression.base import BaseProbaRegressor

    class _IntervalOnlyRegressor(BaseProbaRegressor):
        """Regressor whose interval for variable j has half-width 10 * (j+1) * c."""

        _tags = {"capability:multioutput": True}

        def _fit(self, X, y):
            self.means_ = y.mean().values
            return self

        def _predict(self, X):
            values = np.tile(self.means_, (len(X), 1))
            return pd.DataFrame(
                values, index=X.index, columns=self._y_metadata["feature_names"]
            )

        def _predict_interval(self, X, coverage):
            columns = self._get_columns(method="predict_interval", coverage=coverage)
            values = []
            for j, mean in enumerate(self.means_):
                for c in coverage:
                    values += [mean - 10 * (j + 1) * c, mean + 10 * (j + 1) * c]
            values = np.tile(values, (len(X), 1))
            return pd.DataFrame(values, index=X.index, columns=columns)

    X = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    y = pd.DataFrame(
        {"a": [1.0, 2.0, 3.0], "b": [100.0, 101.0, 102.0], "c": [-5.0, -5.0, -5.0]}
    )
    alpha = [0.05, 0.25, 0.75, 0.95]

    reg = _IntervalOnlyRegressor().fit(X, y)
    pred_q = reg.predict_quantiles(X, alpha=alpha)

    assert list(pred_q.columns) == [(var, a) for var in y.columns for a in alpha]
    for j, var in enumerate(y.columns):
        mean = y[var].mean()
        for a in alpha:
            expected = mean + 10 * (j + 1) * (2 * a - 1)
            np.testing.assert_allclose(pred_q[(var, a)].values, expected)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
def test_predict_proba_zero_variance():
    """Regression test for zero predicted variance in default _predict_proba.

    When _predict_var returns 0, sigma should be clipped away from 0 so
    pdf and log_pdf remain finite instead of returning NaN.
    """
    from skpro.regression.base import BaseProbaRegressor

    class _ZeroVarRegressor(BaseProbaRegressor):
        def _fit(self, X, y):
            return self

        def _predict(self, X):
            return pd.DataFrame(
                np.zeros((len(X), 1)),
                index=X.index,
                columns=self._y_metadata["feature_names"],
            )

        def _predict_var(self, X):
            return pd.DataFrame(
                np.zeros((len(X), 1)),
                index=X.index,
                columns=self._y_metadata["feature_names"],
            )

    X = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    y = pd.DataFrame({"y": [0.0, 0.0, 0.0]})

    reg = _ZeroVarRegressor().fit(X, y)
    pred_dist = reg.predict_proba(X)

    assert np.all(np.isfinite(pred_dist.pdf(0.0).to_numpy()))
    assert np.all(np.isfinite(pred_dist.log_pdf(0.0).to_numpy()))
    assert np.all(pred_dist.var().to_numpy() > 0)


def test_predict_proba_small_nonzero_variance_not_clamped():
    """Small non-zero variance should not be inflated to the zero-variance floor."""
    from skpro.regression.base import BaseProbaRegressor

    class _SmallVarRegressor(BaseProbaRegressor):
        def _fit(self, X, y):
            return self

        def _predict(self, X):
            return pd.DataFrame(
                np.zeros((len(X), 1)),
                index=X.index,
                columns=self._y_metadata["feature_names"],
            )

        def _predict_var(self, X):
            return pd.DataFrame(
                np.full((len(X), 1), (1e-12) ** 2),
                index=X.index,
                columns=self._y_metadata["feature_names"],
            )

    X = pd.DataFrame({"x": [0.0, 1.0, 2.0]})
    y = pd.DataFrame({"y": [0.0, 0.0, 0.0]})

    reg = _SmallVarRegressor().fit(X, y)
    pred_dist = reg.predict_proba(X)
    np.testing.assert_allclose(
        np.sqrt(pred_dist.var().to_numpy()),
        1e-12,
        rtol=1e-6,
        atol=0,
    )
