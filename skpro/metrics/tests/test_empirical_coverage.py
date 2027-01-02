"""Tests for the EmpiricalCoverage metric."""
import pandas as pd
import pytest

from skpro.metrics import EmpiricalCoverage
from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.metrics"),
    reason="run only if skpro.metrics has been changed",
)
def test_empirical_coverage_includes_endpoints():
    """Coverage counts y on interval endpoints as covered, see #1515."""
    y_true = pd.DataFrame({"y": [0.0, 1.0, 2.0, 3.0]})
    cols = pd.MultiIndex.from_tuples([("y", 0.9, "lower"), ("y", 0.9, "upper")])
    y_pred = pd.DataFrame([[0.0, 2.0]] * 4, columns=cols)
    assert EmpiricalCoverage()(y_true, y_pred) == 0.75

    # zero-width interval, e.g. zero-inflated target
    y_true_zero = pd.DataFrame({"y": [0.0]})
    y_pred_zero = pd.DataFrame([[0.0, 0.0]], columns=cols)
    assert EmpiricalCoverage()(y_true_zero, y_pred_zero) == 1.0
