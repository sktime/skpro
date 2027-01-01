"""Tests for the scikit-survival adapter."""

import numpy as np
import pandas as pd
import pytest

from skpro.survival.coxph import CoxNet, CoxPHSkSurv
from skpro.survival.ensemble import (
    SurvGradBoostCompSkSurv,
    SurvGradBoostSkSurv,
    SurvivalForestSkSurv,
    SurvivalForestXtraSkSurv,
)
from skpro.survival.tree import SurvivalTree
from skpro.tests.test_switch import run_test_for_class

SKSURV_ESTIMATORS = [
    CoxNet,
    CoxPHSkSurv,
    SurvGradBoostCompSkSurv,
    SurvGradBoostSkSurv,
    SurvivalForestSkSurv,
    SurvivalForestXtraSkSurv,
    SurvivalTree,
]


def _make_censored_data(n=50):
    """Create survival data where observation stops at a fixed time.

    The largest times are censored, so predicted survival functions
    can be larger than zero at the last observed time.
    """
    rng = np.random.default_rng(0)
    index = [f"id{i}" for i in range(n)]
    X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"], index=index)
    time = rng.exponential(np.exp(X["a"].to_numpy()))
    end = np.quantile(time, 0.7)
    y = pd.DataFrame({"time": np.minimum(time, end)}, index=index)
    C = pd.DataFrame({"time": (time > end).astype(int)}, index=index)
    return X, y, C


def _assert_cdf_matches_survival_function(y_pred, times, survf):
    """Check that cdf is 1 - survf at all times but the last, and 1 at the last."""
    expected = 1 - survf
    # survival probability remaining at the last time is assigned to the last time
    expected[:, -1] = 1

    cdfs = [
        y_pred.cdf(pd.DataFrame(t, index=y_pred.index, columns=y_pred.columns))
        for t in times
    ]
    np.testing.assert_allclose(np.hstack(cdfs), expected, atol=1e-10)


@pytest.mark.skipif(
    not run_test_for_class(SKSURV_ESTIMATORS),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("estimator_cls", SKSURV_ESTIMATORS)
def test_predict_proba_matches_survival_function(estimator_cls):
    """Test that predict_proba agrees with using scikit-survival directly.

    Failure case of #958: probability mass before the first and after the last
    event time was lost, and the remaining mass was assigned to the wrong times.

    Also covers the censoring indicator, which is 1 = censored in skpro,
    and True = event observed, i.e., not censored, in scikit-survival.
    """
    from sksurv.util import Surv

    X, y, C = _make_censored_data()
    X_test = X.iloc[[5, 2, 40]]

    est = estimator_cls.create_test_instance()
    if "random_state" in est.get_params():
        est.set_params(random_state=0)

    y_pred = est.fit(X, y, C=C).predict_proba(X_test)

    y_sksurv = Surv.from_arrays(event=C["time"] == 0, time=y["time"])
    sksurv_est = est._get_sksurv_object().fit(X, y_sksurv)
    survf = sksurv_est.predict_survival_function(X_test, return_array=True)

    assert y_pred.index.equals(X_test.index)
    _assert_cdf_matches_survival_function(y_pred, sksurv_est.unique_times_, survf)


@pytest.mark.skipif(
    not run_test_for_class(CoxPHSkSurv),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_predict_proba_clips_improper_survival_function(monkeypatch):
    """Test predict_proba if scikit-survival returns an improper survival function.

    The survival function is also read-only, to check that it is not edited in place.
    """
    X, y, C = _make_censored_data()
    X_test = X.iloc[[5, 2]]

    est = CoxPHSkSurv().fit(X, y, C=C)
    sksurv_est = getattr(est, est._estimator_attr)
    times = sksurv_est.unique_times_

    # first row exceeds 1, second row is increasing between the 2nd and 3rd time
    survf = np.full((2, len(times)), 0.2)
    survf[:, :3] = [[1.1, 0.8, 0.5], [0.9, 0.4, 0.6]]
    survf.flags.writeable = False

    survf_clipped = np.full((2, len(times)), 0.2)
    survf_clipped[:, :3] = [[1.0, 0.8, 0.5], [0.9, 0.4, 0.4]]

    monkeypatch.setattr(
        sksurv_est, "predict_survival_function", lambda X, return_array: survf
    )

    with pytest.warns(UserWarning, match="improper survival function"):
        y_pred = est.predict_proba(X_test)

    _assert_cdf_matches_survival_function(y_pred, times, survf_clipped)
