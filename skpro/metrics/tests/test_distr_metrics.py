"""Tests for probabilistic metrics for distribution predictions."""
import numpy as np
import pandas as pd
import pytest
from skbase.testing import QuickTester

from skpro.distributions import Normal, Uniform
from skpro.metrics import (
    CRPS,
    AUCalibration,
    LinearizedLogLoss,
    LogLoss,
    SquaredDistrLoss,
)
from skpro.metrics.survival import SPLL
from skpro.tests.test_all_estimators import BaseFixtureGenerator, PackageConfig

TEST_DISTS = [Normal]


class TestAllDistrMetrics(PackageConfig, BaseFixtureGenerator, QuickTester):
    """Generic tests for all probabilistic regression metrics in the package."""

    # class variables which can be overridden by descendants
    # ------------------------------------------------------

    # which object types are generated; None=all, or scitype string
    # passed to skpro.registry.all_objects as object_type
    object_type_filter = "metric_distr"

    @pytest.mark.parametrize("dist", TEST_DISTS)
    @pytest.mark.parametrize("pass_c", [True, False])
    @pytest.mark.parametrize("multivariate", [True, False])
    @pytest.mark.parametrize("multioutput", ["raw_values", "uniform_average"])
    def test_distr_evaluate(
        self, object_instance, dist, pass_c, multivariate, multioutput
    ):
        """Test expected output of evaluate functions."""
        metric = object_instance

        y_pred = dist.create_test_instance()
        y_true = y_pred.sample()

        m = metric.set_params(multioutput=multioutput)
        if "multivariate" in metric.get_params():
            m = m.set_params(multivariate=multivariate)

        if not multivariate:
            expected_cols = y_true.columns
        else:
            expected_cols = ["score"]

        metric_args = {"y_true": y_true, "y_pred": y_pred}
        if pass_c:
            c_true = np.random.randint(0, 2, size=y_true.shape)
            c_true = pd.DataFrame(c_true, columns=y_true.columns, index=y_true.index)
            metric_args["C_true"] = c_true

        res = m.evaluate_by_index(**metric_args)
        assert isinstance(res, pd.DataFrame)
        assert (res.columns == expected_cols).all()
        assert res.shape == (y_true.shape[0], len(expected_cols))

        res = m.evaluate(**metric_args)

        expect_df = not multivariate and multioutput == "raw_values"
        if expect_df:
            assert isinstance(res, pd.DataFrame)
            assert (res.columns == expected_cols).all()
            assert res.shape == (1, len(expected_cols))
        else:
            assert isinstance(res, float)


def test_squared_distr_loss_uses_pdf():
    """SquaredDistrLoss must compute -2*pdf(y) + pdfnorm(a=2), not -2*log_pdf(y).

    The squared distribution loss (Gneiting/Brier score) is:

        L(y, d) = -2 * p_d(y) + ||p_d||^2

    where p_d(y) is the probability density, NOT the log-density.

    pdfnorm uses a Monte Carlo approximation, so we cannot compare two independent
    calls numerically. Instead, two behavioural properties that definitively
    distinguish the correct formula from the log_pdf bug are tested:

    1. Sign: at the mode of Normal(0, 1), the correct loss is negative
       (-2 * pdf(0) ≈ -0.798 dominates pdfnorm ≈ 0.282).
       The log_pdf formula gives +2.12 (positive) — a clear sign flip.

    2. Magnitude gap: the correct result (~-0.516) and the buggy result (~+2.12)
       differ by more than 2.5 units; any mix-up is caught with a 1.0-unit gap.
    """
    mu, sigma = 0.0, 1.0
    y_true = pd.DataFrame([[mu]])
    y_pred = Normal(mu=[[mu]], sigma=[[sigma]])

    loss = SquaredDistrLoss()
    result = loss._evaluate_by_index(y_true, y_pred)

    assert isinstance(result, pd.DataFrame), "Result must be a DataFrame"
    obtained = result.values[0, 0]

    # Check 1 — sign: correct formula at mode is negative; log_pdf formula is > 0.
    assert obtained < 0, (
        f"SquaredDistrLoss at mode of Normal(0,1) must be negative, "
        f"got {obtained:.6f}. "
        "A positive value indicates log_pdf is incorrectly used instead of pdf."
    )

    # Check 2 — gap from log_pdf variant: correct ≈ -0.516, buggy ≈ +2.12.
    log_pdf_val = y_pred.log_pdf(y_true).values[0, 0]
    pdfnorm_val = y_pred.pdfnorm(a=2).values[0, 0]
    buggy = -2 * log_pdf_val + pdfnorm_val
    assert abs(obtained - buggy) > 1.0, (
        f"SquaredDistrLoss ({obtained:.4f}) is suspiciously close to the "
        f"log_pdf formula result ({buggy:.4f}). Check the loss formula."
    )


def test_squared_distr_loss_multivariate():
    """SquaredDistrLoss in multivariate mode must return a single-column DataFrame."""
    y_pred = Normal(mu=[[0.0, 1.0], [2.0, 3.0]], sigma=1.0)
    y_true = y_pred.sample()

    loss = SquaredDistrLoss(multivariate=True)
    result = loss._evaluate_by_index(y_true, y_pred)

    assert isinstance(result, pd.DataFrame)
    assert list(result.columns) == ["density"]
    assert result.shape == (2, 1)


def test_aucalibration_uses_cdf_values():
    """Test that AUCalibration uses the cdf values of y_true, not only their ranks."""
    from scipy.stats import norm

    cdf_vals = np.array([0.1, 0.4, 0.3, 0.9])
    y_true = pd.DataFrame(norm.ppf(cdf_vals), columns=["y"])
    y_pred = Normal(mu=np.zeros((4, 1)), sigma=1, columns=["y"])

    metric = AUCalibration()

    by_index = metric.evaluate_by_index(y_true, y_pred)
    np.testing.assert_allclose(by_index.values.ravel(), [0.15, 0.35, 0.2, 0.1])
    np.testing.assert_allclose(metric(y_true, y_pred), 0.2)

    y_true_sorted = y_true.sort_values("y").reset_index(drop=True)
    np.testing.assert_allclose(metric(y_true_sorted, y_pred), 0.2)


def test_distr_metrics_multioutput_weights_and_numpy_y():
    """Verify BaseDistrMetric supports NumPy/list weights and NumPy y_true."""
    y_true_np = np.array([[0.0, 10.0], [1.0, 10.0]])
    y_true_df = pd.DataFrame(y_true_np, columns=["a", "b"])
    y_pred = Normal([[0.0, 0.0], [1.0, 1.0]], 1.0, columns=pd.Index(["a", "b"]))

    for metric_cls in [CRPS, LogLoss, AUCalibration]:
        raw = metric_cls(multioutput="raw_values").evaluate(y_true_df, y_pred)
        w_np = metric_cls(multioutput=np.array([0.2, 0.8])).evaluate(y_true_np, y_pred)
        w_list = metric_cls(multioutput=[0.2, 0.8]).evaluate(y_true_df, y_pred)
        expected = float(np.dot(raw.to_numpy()[0], [0.2, 0.8]))
        assert np.isclose(w_np, expected)
        assert np.isclose(w_list, expected)

    # SquaredDistrLoss uses Monte Carlo pdfnorm estimation; verify finite weighted eval
    # and match within MC tolerance under fixed seed.
    np.random.seed(42)
    raw_sq = SquaredDistrLoss(multioutput="raw_values").evaluate(y_true_df, y_pred)
    np.random.seed(42)
    w_np_sq = SquaredDistrLoss(multioutput=np.array([0.2, 0.8])).evaluate(
        y_true_np, y_pred
    )
    assert isinstance(w_np_sq, float) and np.isfinite(w_np_sq)
    expected_sq = float(np.dot(raw_sq.to_numpy()[0], [0.2, 0.8]))
    assert np.isclose(w_np_sq, expected_sq, atol=0.1)


def test_linearized_log_loss_and_spll_zero_density_no_nan():
    """Verify LinearizedLogLoss and SPLL avoid 0 * inf = NaN at support bounds."""
    u = Uniform(lower=[[0.0], [0.0]], upper=[[1.0], [1.0]], columns=pd.Index(["y"]))
    y_true = pd.DataFrame({"y": [5.0, 0.5]})

    lll_by_idx = LinearizedLogLoss().evaluate_by_index(y_true, u)
    assert np.allclose(lll_by_idx.to_numpy().ravel(), [1.0, 0.0])
    assert np.isclose(LinearizedLogLoss().evaluate(y_true, u), 0.5)

    spll_by_idx = SPLL().evaluate_by_index(
        y_true, u, C_true=pd.DataFrame({"y": [0, 0]})
    )
    assert np.isinf(spll_by_idx.iloc[0, 0]) and spll_by_idx.iloc[0, 0] > 0
    assert np.isclose(spll_by_idx.iloc[1, 0], 0.0)
    assert SPLL().evaluate(y_true, u, C_true=pd.DataFrame({"y": [0, 0]})) == np.inf

    # C = 1 with cdf == 0 -> surv == 1 -> loss = 0.0, even though pdf == 0
    spll_cens_left = SPLL().evaluate(
        pd.DataFrame({"y": [-1.0]}), u, C_true=pd.DataFrame({"y": [1]})
    )
    assert np.isclose(spll_cens_left, 0.0)


def test_spll_multioutput_c_true():
    """Verify SPLL aligns and subsets C_true for multi-column inputs."""
    y_true = pd.DataFrame({"a": [1.0, 2.0], "b": [1.0, 2.0]})
    y_pred = Normal([[1.0, 1.0], [2.0, 2.0]], 1.0, columns=pd.Index(["a", "b"]))
    C_true = pd.DataFrame({"a": [0, 0], "b": [1, 1]})

    res_raw = SPLL(multioutput="raw_values").evaluate(y_true, y_pred, C_true=C_true)
    assert list(res_raw.columns) == ["a", "b"]
    expected_a = -float(y_pred.loc[:, ["a"]].log_pdf(y_true[["a"]]).mean().iloc[0])
    expected_b = -float(np.log(y_pred.loc[:, ["b"]].surv(y_true[["b"]])).mean().iloc[0])
    assert np.isclose(res_raw["a"].iloc[0], expected_a)
    assert np.isclose(res_raw["b"].iloc[0], expected_b)

    res_w = SPLL(multioutput=np.array([0.2, 0.8])).evaluate(
        y_true, y_pred, C_true=C_true
    )
    assert np.isclose(res_w, 0.2 * expected_a + 0.8 * expected_b)

    res_mv = SPLL(multivariate=True).evaluate(y_true, y_pred, C_true=C_true)
    assert np.isclose(res_mv, 0.5 * (expected_a + expected_b))


def test_spll_numpy_c_true_positional_alignment_and_large_weights():
    """Verify positional NumPy C_true alignment and overflow-safe weight scaling."""
    y_pred_cols = Uniform(
        lower=[[0.0, 0.0]], upper=[[1.0, 2.0]], columns=pd.Index([1, 0])
    )
    y_true_cols = pd.DataFrame([[0.5, 0.5]], columns=[1, 0])
    c_np = np.array([[0, 1]])

    raw = SPLL(multioutput="raw_values").evaluate(y_true_cols, y_pred_cols, C_true=c_np)
    expected_col1 = 0.0
    expected_col0 = -float(np.log(0.75))
    assert np.isclose(raw[1].iloc[0], expected_col1)
    assert np.isclose(raw[0].iloc[0], expected_col0)

    mv = SPLL(multivariate=True).evaluate(y_true_cols, y_pred_cols, C_true=c_np)
    assert np.isclose(mv, 0.5 * (expected_col1 + expected_col0))

    for idx in [pd.Index([10, 11]), pd.Index([1, 0])]:
        u = Uniform(
            lower=[[0.0], [0.0]],
            upper=[[2.0], [2.0]],
            index=idx,
            columns=pd.Index(["y"]),
        )
        y_df = pd.DataFrame({"y": [0.5, 0.5]}, index=idx)
        by_idx = SPLL().evaluate_by_index(y_df, u, C_true=np.array([[0], [1]]))
        assert list(by_idx.index) == list(idx)
        assert np.isclose(by_idx.iloc[0, 0], np.log(2.0))
        assert np.isclose(by_idx.iloc[1, 0], -np.log(0.75))

    idx_rev = pd.Index([1, 0])
    u_rev = Uniform(
        lower=[[0.0], [0.0]],
        upper=[[2.0], [2.0]],
        index=idx_rev,
        columns=pd.Index(["y"]),
    )
    y_rev = pd.DataFrame({"y": [0.5, 0.5]}, index=idx_rev)
    c_df = pd.DataFrame({"y": [0, 1]}, index=[0, 1])
    by_idx_df = SPLL().evaluate_by_index(y_rev, u_rev, C_true=c_df)
    assert np.isclose(by_idx_df.loc[1, "y"], -np.log(0.75))
    assert np.isclose(by_idx_df.loc[0, "y"], np.log(2.0))

    y_pred_w = Normal([[0.0, 0.0], [1.0, 1.0]], 1.0, columns=pd.Index(["a", "b"]))
    y_true_w = pd.DataFrame([[0.0, 10.0], [1.0, 10.0]], columns=["a", "b"])
    res_large = CRPS(multioutput=[1e308, 1e308]).evaluate(y_true_w, y_pred_w)
    res_unit = CRPS(multioutput=[1.0, 1.0]).evaluate(y_true_w, y_pred_w)
    assert np.isfinite(res_large) and np.isclose(res_large, res_unit)


def test_spll_nan_c_true_and_nonfinite_weights():
    """Verify SPLL propagates NaN in C_true and non-finite weights raise."""
    from skpro.metrics.base import _normalize_weights

    u = Uniform(lower=[[0.0], [0.0]], upper=[[2.0], [2.0]], columns=pd.Index(["y"]))
    y_true = pd.DataFrame({"y": [0.5, 0.5]})
    c_nan = pd.DataFrame({"y": [0.0, np.nan]})

    res = SPLL().evaluate_by_index(y_true, u, C_true=c_nan)
    assert np.isclose(res.iloc[0, 0], np.log(2.0))
    assert np.isnan(res.iloc[1, 0])

    for bad_weights in ([np.nan, 1.0], [np.inf, 1.0], [-np.inf, 1.0]):
        with pytest.raises(ValueError, match="finite"):
            _normalize_weights(bad_weights)
