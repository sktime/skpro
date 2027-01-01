"""Tests for lifelines AFT survival models."""

import numpy as np
import pandas as pd
import pytest

from skpro.survival.aft import AFTFisk, AFTLogNormal, AFTWeibull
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


@pytest.mark.skipif(
    not run_test_for_class([AFTWeibull, AFTFisk, AFTLogNormal]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "estimator_cls,lifelines_name,loc_param,anc_param,loc_key,anc_key",
    [
        (AFTWeibull, "WeibullAFTFitter", "scale_cols", "shape_cols", "lambda_", "rho_"),
        (AFTFisk, "LogLogisticAFTFitter", "alpha_cols", "beta_cols", "alpha_", "beta_"),
        (AFTLogNormal, "LogNormalAFTFitter", "mu_cols", "sd_cols", "mu_", "sigma_"),
    ],
)
def test_aft_ancillary_cols_match_lifelines(
    estimator_cls, lifelines_name, loc_param, anc_param, loc_key, anc_key
):
    """Test that AFT ancillary covariate columns are fitted and match lifelines.

    Regression test for #1289.
    """
    import lifelines

    rng = np.random.default_rng(313)
    X = pd.DataFrame(
        rng.normal(size=(80, 3)), columns=["location", "dispersion", "unused"]
    )
    y = pd.DataFrame(
        {
            "time": np.exp(
                0.3 * X["location"]
                + np.exp(0.4 * X["dispersion"]) * rng.normal(size=len(X))
            )
        }
    )
    points = pd.DataFrame(
        {
            "location": [0.0, 0.0],
            "dispersion": [-1.0, 1.0],
            "unused": [2.0, -2.0],
        }
    )

    model = estimator_cls(**{loc_param: ["location"], anc_param: ["dispersion"]}).fit(
        X, y
    )

    assert (loc_key, "location") in model.params_.index
    assert (loc_key, "dispersion") not in model.params_.index
    assert (loc_key, "unused") not in model.params_.index
    assert (anc_key, "dispersion") in model.params_.index
    assert (anc_key, "location") not in model.params_.index
    assert (anc_key, "unused") not in model.params_.index

    q85 = model.predict_proba(points).quantile([0.85]).to_numpy().ravel()
    assert not np.isclose(q85[0], q85[1])

    ll_cls = getattr(lifelines, lifelines_name)
    ref = ll_cls().fit(
        X[["location"]].assign(time=y["time"]),
        duration_col="time",
        ancillary=X[["dispersion"]],
    )
    ref_q85 = ref.predict_percentile(points, p=0.15).to_numpy()
    np.testing.assert_allclose(q85, ref_q85, rtol=1e-6)


@pytest.mark.skipif(
    not run_test_for_class([AFTWeibull, AFTFisk, AFTLogNormal]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "estimator_cls,lifelines_name,loc_param,anc_param,loc_key,anc_key",
    [
        (AFTWeibull, "WeibullAFTFitter", "scale_cols", "shape_cols", "lambda_", "rho_"),
        (AFTFisk, "LogLogisticAFTFitter", "alpha_cols", "beta_cols", "alpha_", "beta_"),
        (AFTLogNormal, "LogNormalAFTFitter", "mu_cols", "sd_cols", "mu_", "sigma_"),
    ],
)
def test_aft_ancillary_all_and_index_cols(
    estimator_cls, lifelines_name, loc_param, anc_param, loc_key, anc_key
):
    """Test ancillary='all' with subset location cols, pd.Index cols, and set_params."""
    import lifelines

    rng = np.random.default_rng(313)
    X = pd.DataFrame(rng.normal(size=(80, 2)), columns=["location", "dispersion"])
    y = pd.DataFrame(
        {
            "time": np.exp(
                0.3 * X["location"]
                + np.exp(0.4 * X["dispersion"]) * rng.normal(size=len(X))
            )
        }
    )
    C = pd.DataFrame({"time": rng.integers(0, 2, size=len(X))})
    points = pd.DataFrame({"location": [0.0, 0.0], "dispersion": [-1.0, 1.0]})

    # ancillary='all' with restricted location cols must use all columns of X
    model_all = estimator_cls(
        **{loc_param: ["location"], anc_param: "all", "penalizer": 0.1}
    ).fit(X, y, C=C)

    assert (loc_key, "location") in model_all.params_.index
    assert (loc_key, "dispersion") not in model_all.params_.index
    assert (anc_key, "location") in model_all.params_.index
    assert (anc_key, "dispersion") in model_all.params_.index

    ll_cls = getattr(lifelines, lifelines_name)
    ref = ll_cls(penalizer=0.1).fit(
        X[["location"]].assign(time=y["time"], __C=1 - C["time"]),
        duration_col="time",
        event_col="__C",
        ancillary=X,
    )
    q85_all = model_all.predict_proba(points).quantile([0.85]).to_numpy().ravel()
    ref_q85 = ref.predict_percentile(points, p=0.15).to_numpy()
    np.testing.assert_allclose(q85_all, ref_q85, rtol=1e-6)

    # pd.Index column selectors and set_params updates
    model_idx = estimator_cls().set_params(
        **{
            loc_param: pd.Index(["location"]),
            anc_param: pd.Index(["location", "dispersion"]),
            "penalizer": 0.1,
        }
    )
    model_idx.fit(X, y, C=C)
    q85_idx = model_idx.predict_proba(points).quantile([0.85]).to_numpy().ravel()
    np.testing.assert_allclose(q85_idx, ref_q85, rtol=1e-6)
