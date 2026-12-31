import warnings

import numpy as np
import pandas as pd
import pytest
from skbase.utils.dependencies import _check_soft_dependencies
from sklearn.datasets import make_regression
from sklearn.ensemble import GradientBoostingRegressor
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
    not _check_soft_dependencies("MAPIE>=1.0", severity="none"),
    reason="MAPIE>=1.0 soft dependency not present",
)
def test_mapie_cqr_predict_var_matches_noise_sd():
    """CQR variance comes from the trained interval, not an IQR misread. #1313"""
    # linear signal and Gaussian noise of comparable scale, conditional sd 1.0
    n = 2000
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, 3)), columns=["a", "b", "c"])
    y = pd.DataFrame({"y": X @ [1.0, -2.0, 0.5] + rng.normal(size=n)})

    reg = MapieConformalizedQuantileRegressor(
        estimator=GradientBoostingRegressor(
            loss="quantile", alpha=0.5, n_estimators=50, random_state=0
        ),
        confidence_level=0.9,
        test_size=0.4,
        random_state=42,
    ).fit(X, y)

    # before the fix, the base class read the 0.9 interval as an inter-quartile
    # range, inflating the sd to ~2.4x the interval-implied sd (about 3.3 here)
    sd = np.sqrt(reg.predict_var(X).values.ravel())
    assert 0.5 < np.mean(sd) < 2.0


@pytest.mark.skipif(
    not _check_soft_dependencies("MAPIE>=1.0", severity="none"),
    reason="MAPIE>=1.0 soft dependency not present",
)
def test_mapie_cqr_predict_interval_warns_on_other_coverage():
    """Requests for a coverage other than confidence_level warn. #1313"""
    n_samples = 200
    X, y = make_regression(
        n_samples=n_samples, n_features=5, noise=0.1, random_state=42
    )
    X = pd.DataFrame(X, columns=[f"col_{i}" for i in range(5)])
    y = pd.DataFrame(y, columns=["target"])

    reg = MapieConformalizedQuantileRegressor(
        estimator=GradientBoostingRegressor(loss="quantile", alpha=0.5),
        confidence_level=0.9,
        test_size=0.4,
        random_state=42,
    ).fit(X, y)

    # a coverage other than the trained confidence level warns,
    # and still returns the trained interval
    with pytest.warns(UserWarning, match="confidence_level"):
        pred_int = reg.predict_interval(X, coverage=0.5)
    assert pred_int.shape == (n_samples, 2)

    # the trained confidence level itself stays silent
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        reg.predict_interval(X, coverage=0.9)
    assert not [w for w in caught if "confidence_level" in str(w.message)]


@pytest.mark.skipif(
    not _check_soft_dependencies("MAPIE>=1.0", severity="none"),
    reason="MAPIE>=1.0 soft dependency not present",
)
def test_mapie_cqr_predict_var_matches_interval_width():
    """Variance is the interval width rescaled to a normal sd. #1313"""
    n_samples = 200
    X, y = make_regression(
        n_samples=n_samples, n_features=5, noise=0.1, random_state=42
    )
    X = pd.DataFrame(X, columns=[f"col_{i}" for i in range(5)])
    y = pd.DataFrame(y, columns=["target"])

    reg = MapieConformalizedQuantileRegressor(
        estimator=GradientBoostingRegressor(loss="quantile", alpha=0.5),
        confidence_level=0.9,
        test_size=0.4,
        random_state=42,
    ).fit(X, y)

    from scipy.stats import norm

    pred_int = reg.predict_interval(X, coverage=0.9)
    width = pred_int.iloc[:, 1] - pred_int.iloc[:, 0]
    expected_var = (width / (2 * norm.ppf(0.95))) ** 2

    pred_var = reg.predict_var(X)
    assert np.allclose(pred_var.values.ravel(), expected_var.values)
