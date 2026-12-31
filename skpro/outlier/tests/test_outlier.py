"""Tests for specific behaviour of outlier detectors."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest
from sklearn.ensemble import RandomForestRegressor
from sklearn.linear_model import LinearRegression
from sklearn.model_selection import ShuffleSplit

from skpro.distributions import Exponential, Normal, Poisson
from skpro.metrics import CRPS, AUCalibration, ConcordanceHarrell, LogLoss, PinballLoss
from skpro.outlier import (
    DensityOutlierDetector,
    LossOutlierDetector,
    QuantileOutlierDetector,
)
from skpro.outlier.tests.test_all_outlier_detectors import _make_data
from skpro.regression.residual import ResidualDouble
from skpro.tests.test_switch import run_test_module_changed

DETECTORS = [DensityOutlierDetector, LossOutlierDetector, QuantileOutlierDetector]
REGRESSOR = ResidualDouble(LinearRegression())

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("skpro.outlier"),
    reason="run only if skpro.outlier has been changed",
)


def test_scores_normal():
    """Test scores against known values for the normal distribution."""
    y = pd.DataFrame({"a": [0.0, 1.96, -1.96], "b": [0.0, 0.0, 3.0]})
    d = Normal(mu=np.zeros((3, 2)), sigma=1, columns=["a", "b"])

    res = QuantileOutlierDetector(REGRESSOR)._score(y, d)
    np.testing.assert_allclose(res, [0, 0.95, 0.9973], atol=1e-4)

    res = DensityOutlierDetector(REGRESSOR)._score(y, d)
    sq = np.array([0, 1.96**2, 1.96**2 + 9])
    np.testing.assert_allclose(res, np.log(2 * np.pi) + sq / 2)

    res = LossOutlierDetector(REGRESSOR, LogLoss())._score(y, d)
    np.testing.assert_allclose(res, (np.log(2 * np.pi) + sq / 2) / 2)


def test_scores_discrete():
    """Test that discrete distributions use the pmf, and tails are symmetric."""
    y = pd.DataFrame({"a": [0, 2, 9]})
    d = Poisson(mu=[[2], [2], [2]], columns=["a"])

    res = DensityOutlierDetector(REGRESSOR)._score(y, d)
    np.testing.assert_allclose(res, -d.log_pmf(y).to_numpy().ravel())

    res = QuantileOutlierDetector(REGRESSOR)._score(y, d)
    mid_cdf = (d.cdf(y) - d.pmf(y) / 2).to_numpy().ravel()
    np.testing.assert_allclose(res, np.abs(2 * mid_cdf - 1))
    # 0 has probability 0.135, so it is less extreme than its cdf suggests
    assert res[1] < res[0] < 0.9 < res[2]


def test_loss_uses_distribution():
    """Test that CRPS is that of the predicted distribution, not of a normal."""
    y = pd.DataFrame({"a": [0.1, 3.0]})
    d = Exponential(rate=[[1.0], [1.0]], columns=["a"])
    res = LossOutlierDetector(REGRESSOR, CRPS())._score(y, d)
    # closed form of CRPS for Exponential(1)
    y = y["a"].to_numpy()
    np.testing.assert_allclose(res, y - 1.5 + 2 * np.exp(-y), rtol=0.05, atol=0.02)


@pytest.mark.parametrize("detector", DETECTORS)
def test_threshold_out_of_sample(detector):
    """Test that new data is labelled at rate contamination, if regressor overfits."""
    forest = RandomForestRegressor(n_estimators=10, random_state=0)
    regressor = ResidualDouble(forest, forest)
    X, y = _make_data(200, seed=0)
    X_new, y_new = _make_data(200, seed=1)

    det_cv = detector(regressor, contamination=0.1).fit(X, y)
    det_insample = detector(regressor, contamination=0.1, cv=None).fit(X, y)

    assert 0.03 < det_cv.predict(X_new, y_new).mean() < 0.2
    # this is the reason why cv=None is not the default
    assert det_insample.predict(X_new, y_new).mean() > 0.3


def test_threshold_ties_and_inf():
    """Test the threshold if the largest score is attained multiple times."""
    detector = DensityOutlierDetector(REGRESSOR, contamination=0.1)

    def n_outliers(scores):
        scores = np.array(scores, dtype=float)
        return (scores > detector._get_threshold(scores)).sum()

    assert n_outliers(range(20)) == 2
    assert n_outliers([0] * 15 + [1] * 5) == 5
    assert n_outliers([0] * 15 + [np.inf] * 5) == 5
    assert n_outliers([0] * 19 + [np.inf]) == 1
    # no sample is different from the others
    assert n_outliers([1] * 20) == 0


def test_errors():
    """Test that wrong usage raises informative errors."""
    X, y = _make_data()

    for contamination in [0, 0.6]:
        with pytest.raises(ValueError, match="contamination"):
            DensityOutlierDetector(REGRESSOR, contamination=contamination).fit(X, y)

    detector = DensityOutlierDetector(REGRESSOR).fit(X, y)
    with pytest.raises(ValueError, match="if and only if"):
        detector.predict(X)
    with pytest.raises(ValueError, match="same number of rows"):
        detector.predict(X, y.iloc[:5])

    with pytest.raises(TypeError, match="BaseDistrMetric"):
        LossOutlierDetector(REGRESSOR, PinballLoss()).fit(X, y)

    for metric in [AUCalibration(), ConcordanceHarrell()]:
        with pytest.raises(TypeError, match="other samples"):
            LossOutlierDetector(REGRESSOR, metric).fit(X, y)

    y_nan = y.copy()
    y_nan.iloc[0] = np.nan
    with pytest.raises(ValueError, match="nan"):
        detector.predict(X, y_nan)

    with pytest.raises(ValueError, match="test fold"):
        cv = ShuffleSplit(2, random_state=0)
        DensityOutlierDetector(REGRESSOR, cv=cv).fit(X, y)


@pytest.mark.parametrize("detector", DETECTORS)
def test_columns_match_fit(detector):
    """Test that columns are matched to those in fit, also with multiple targets."""
    X, y = _make_data()
    y["y2"] = 100 + X["x1"]
    y.loc[3, "y2"] = 0

    det = detector(REGRESSOR).fit(X, y)
    expected = det.decision_function(X, y)
    for X_, y_ in [
        (X.to_numpy(), y.to_numpy()),
        (X, y.to_numpy()),
        (X[["x1", "x0"]], y[["y2", "y"]]),
    ]:
        np.testing.assert_allclose(det.decision_function(X_, y_), expected)

    for y_ in [y[["y"]], y["y"], y.rename(columns={"y": "z"})]:
        with pytest.raises(ValueError, match="same columns"):
            det.predict(X, y_)

    # only X is passed
    det = detector(REGRESSOR).fit(y)
    expected = det.decision_function(y)
    np.testing.assert_allclose(det.decision_function(y.to_numpy()), expected)
    with pytest.raises(ValueError, match="same columns"):
        det.predict(y[["y"]])


def test_failed_refit():
    """Test that a detector is not fitted after fit has failed."""
    X, y = _make_data()
    detector = DensityOutlierDetector(REGRESSOR).fit(X, y)
    detector.cv = len(X) + 1
    with pytest.raises(ValueError):
        detector.fit(X, y)
    assert not detector.is_fitted
