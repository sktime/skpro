import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import make_regression
from sklearn.linear_model import LinearRegression

from skpro.regression.conformal import (
    MapieConformalizedQuantileRegressor,
    MapieCrossConformalRegressor,
    MapieSplitConformalRegressor,
)
from skpro.regression.jackknife import MapieJackknifeAfterBootstrapRegressor
from skpro.tests.test_switch import run_test_for_class

MAPIE_REGRESSORS = [
    MapieSplitConformalRegressor,
    MapieCrossConformalRegressor,
    MapieJackknifeAfterBootstrapRegressor,
    MapieConformalizedQuantileRegressor,
]


@pytest.mark.skipif(
    not run_test_for_class(MAPIE_REGRESSORS),
    reason="run test only if tested object has changed",
)
def test_mapie_v1_imports():
    """Test imports from the new conformal/jackknife modules."""
    from skpro.regression.conformal import (
        MapieConformalizedQuantileRegressor,
        MapieCrossConformalRegressor,
        MapieSplitConformalRegressor,
    )
    from skpro.regression.jackknife import MapieJackknifeAfterBootstrapRegressor

    assert MapieSplitConformalRegressor is not None
    assert MapieCrossConformalRegressor is not None
    assert MapieJackknifeAfterBootstrapRegressor is not None
    assert MapieConformalizedQuantileRegressor is not None


@pytest.mark.skipif(
    not run_test_for_class(MAPIE_REGRESSORS),
    reason="run test only if tested object has changed",
)
def test_mapie_v1_imports_from_top_level():
    """Test imports from top-level regression module."""
    from skpro.regression import (
        MapieConformalizedQuantileRegressor,
        MapieCrossConformalRegressor,
        MapieJackknifeAfterBootstrapRegressor,
        MapieSplitConformalRegressor,
    )

    assert MapieSplitConformalRegressor is not None
    assert MapieCrossConformalRegressor is not None
    assert MapieJackknifeAfterBootstrapRegressor is not None
    assert MapieConformalizedQuantileRegressor is not None


@pytest.mark.skipif(
    not run_test_for_class(MAPIE_REGRESSORS),
    reason="run test only if tested object has changed",
)
@pytest.mark.parametrize(
    "estimator_class",
    [
        "MapieSplitConformalRegressor",
        "MapieCrossConformalRegressor",
        "MapieJackknifeAfterBootstrapRegressor",
        "MapieConformalizedQuantileRegressor",
    ],
)
def test_mapie_v1_fit_predict(estimator_class):
    import skpro.regression as regression

    # Get class from module
    cls = getattr(regression, estimator_class)

    # Create dummy data - CQR needs more samples for calibration
    n_samples = 200 if estimator_class == "MapieConformalizedQuantileRegressor" else 100
    X, y = make_regression(
        n_samples=n_samples, n_features=5, noise=0.1, random_state=42
    )
    X = pd.DataFrame(X, columns=[f"col_{i}" for i in range(5)])
    y = pd.DataFrame(y, columns=["target"])

    # Instantiate
    if estimator_class == "MapieConformalizedQuantileRegressor":
        # CQR needs a quantile regressor and uses confidence_level at training
        # Also needs more calibration samples
        from sklearn.ensemble import GradientBoostingRegressor

        est = cls(
            estimator=GradientBoostingRegressor(loss="quantile", alpha=0.5),
            confidence_level=0.9,  # Train for 90% confidence
            test_size=0.3,  # More calibration samples
            random_state=42,
        )
    else:
        est = cls(estimator=LinearRegression(), random_state=42)

    # Fit
    est.fit(X, y)

    # Predict
    y_pred = est.predict(X)
    assert isinstance(y_pred, pd.DataFrame)
    assert y_pred.shape == (n_samples, 1)
    assert list(y_pred.columns) == ["target"]

    # Predict Interval
    coverage = [0.9, 0.95]
    y_pred_int = est.predict_interval(X, coverage=coverage)

    assert isinstance(y_pred_int, pd.DataFrame)
    assert y_pred_int.shape == (n_samples, 4)  # 2 coverages * 2 bounds

    # Check MultiIndex columns
    assert isinstance(y_pred_int.columns, pd.MultiIndex)
    # Levels: variable, coverage, bound
    assert len(y_pred_int.columns.levels) == 3
    assert set(y_pred_int.columns.get_level_values(0)) == {"target"}
    assert set(y_pred_int.columns.get_level_values(1)) == {0.9, 0.95}
    assert set(y_pred_int.columns.get_level_values(2)) == {"lower", "upper"}

    # Check values
    # Lower bound should be <= Upper bound
    for cov in coverage:
        lower = y_pred_int[("target", cov, "lower")]
        upper = y_pred_int[("target", cov, "upper")]
        assert (lower <= upper).all()


@pytest.mark.skipif(
    not run_test_for_class(MapieConformalizedQuantileRegressor),
    reason="run test only if tested object has changed",
)
@pytest.mark.parametrize("confidence_level", [0.5, 0.9])
def test_mapie_cqr_predict_var_matches_noise(confidence_level):
    """Regression test for ``predict_var`` of CQR, for ``confidence_level != 0.5``.

    ``predict_var`` defaulted to the interval at ``coverage=0.5``, read as the
    inter-quartile range, but CQR returns the interval trained at
    ``confidence_level`` for any coverage, so the variance was too large.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(3000, 3)), columns=["a", "b", "c"])
    noise = rng.normal(size=3000)  # standard deviation 1
    y = pd.DataFrame({"y": X @ [1.0, -2.0, 0.5] + noise})

    est = MapieConformalizedQuantileRegressor(
        estimator=GradientBoostingRegressor(loss="quantile", alpha=0.5, random_state=0),
        confidence_level=confidence_level,
        random_state=0,
    )
    est.fit(X[:1000], y[:1000])

    pred_std = np.sqrt(est.predict_var(X[1000:]).values)
    assert 0.8 < pred_std.mean() < 1.25


@pytest.mark.skipif(
    not run_test_for_class(MapieConformalizedQuantileRegressor),
    reason="run test only if tested object has changed",
)
def test_mapie_cqr_warns_if_coverage_differs():
    """Test that CQR warns if ``coverage`` differs from ``confidence_level``.

    CQR can only return the interval at ``confidence_level``, so a different
    ``coverage`` gets the same interval, which should not happen silently.
    """
    from sklearn.ensemble import GradientBoostingRegressor

    X, y = make_regression(n_samples=200, n_features=5, noise=0.1, random_state=42)
    X = pd.DataFrame(X, columns=[f"col_{i}" for i in range(5)])
    y = pd.DataFrame(y, columns=["target"])

    est = MapieConformalizedQuantileRegressor(
        estimator=GradientBoostingRegressor(loss="quantile", alpha=0.5),
        confidence_level=0.9,
        test_size=0.3,
        random_state=42,
    )
    est.fit(X, y)

    with pytest.warns(UserWarning, match="confidence_level=0.9"):
        est.predict_interval(X, coverage=0.5)
