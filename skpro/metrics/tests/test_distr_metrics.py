"""Tests for probabilistic metrics for distribution predictions."""
import numpy as np
import pandas as pd
import pytest
from skbase.testing import QuickTester

from skpro.distributions import Normal
from skpro.metrics import AUCalibration, SquaredDistrLoss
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
            metric_args["c_true"] = c_true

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


def test_aucalibration_ties_match_definition():
    """Test that AUCalibration handles tied cdf values per the docstring formula."""
    from scipy.stats import norm

    metric = AUCalibration()

    # Case 1: N=2, all cdf values equal to 0.75 (avg rank = 0.75 gave 0.0 before)
    y_true_2 = pd.DataFrame(norm.ppf([0.75, 0.75]), columns=["y"])
    y_pred_2 = Normal(mu=np.zeros((2, 1)), sigma=1, columns=["y"])
    np.testing.assert_allclose(
        metric.evaluate_by_index(y_true_2, y_pred_2).values.ravel(), [0.25, 0.25]
    )
    np.testing.assert_allclose(metric(y_true_2, y_pred_2), 0.25)

    # Case 2: Unsorted mixed tie block [0.75, 0.25, 0.75, 0.75]
    # Sorted ranks: 0.25 -> 0.25 (err 0); 0.75 -> {0.5, 0.75, 1.0} (mean err 1/6)
    cdfs_4 = np.array([0.75, 0.25, 0.75, 0.75])
    y_true_4 = pd.DataFrame(norm.ppf(cdfs_4), columns=["y"])
    y_pred_4 = Normal(mu=np.zeros((4, 1)), sigma=1, columns=["y"])
    expected_formula = np.mean(np.abs(np.sort(cdfs_4) - np.arange(1, 5) / 4))
    np.testing.assert_allclose(
        metric.evaluate_by_index(y_true_4, y_pred_4).values.ravel(),
        [1 / 6, 0.0, 1 / 6, 1 / 6],
    )
    np.testing.assert_allclose(metric(y_true_4, y_pred_4), expected_formula)

    # Case 3: N=100 degenerate ties at 0.505 (gave 0.0 before instead of 0.25)
    n = 100
    cdfs_100 = np.full(n, 0.505)
    y_true_100 = pd.DataFrame(norm.ppf(cdfs_100), columns=["y"])
    y_pred_100 = Normal(mu=np.zeros((n, 1)), sigma=1, columns=["y"])
    expected_100 = np.mean(np.abs(cdfs_100 - np.arange(1, n + 1) / n))
    np.testing.assert_allclose(metric(y_true_100, y_pred_100), expected_100)
    np.testing.assert_allclose(metric(y_true_100, y_pred_100), 0.25)

    # Case 4: NaN values are preserved and excluded from N
    cdfs_nan = np.array([0.75, np.nan, 0.75])
    y_true_nan = pd.DataFrame(norm.ppf(cdfs_nan), columns=["y"])
    y_pred_nan = Normal(mu=np.zeros((3, 1)), sigma=1, columns=["y"])
    res_nan = metric._evaluate_by_index(y_true_nan, y_pred_nan).values.ravel()
    np.testing.assert_allclose(res_nan, [0.25, np.nan, 0.25], equal_nan=True)
