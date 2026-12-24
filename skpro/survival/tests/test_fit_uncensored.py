"""Tests for the FitUncensored reducer."""

import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from skpro.regression.residual import ResidualDouble
from skpro.survival.compose import FitUncensored
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(FitUncensored),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_fit_uncensored_duplicate_index():
    """Censored rows are dropped if they share an index label with another row."""
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]})
    y = pd.DataFrame({"time": [10.0, 20.0, 31.0, 39.0, 1.0, 1.0, 1.0, 1.0]})
    C = pd.DataFrame({"time": [0, 0, 0, 0, 1, 1, 1, 1]})
    reg = FitUncensored(ResidualDouble(LinearRegression()))
    expected = reg.clone().fit(X, y, C).predict(X)

    # e.g., after pd.concat([df_a, df_b])
    index = [0, 1, 2, 3, 0, 1, 2, 3]
    X, y, C = (df.set_axis(index) for df in (X, y, C))
    y_pred = reg.fit(X, y, C).predict(X)

    pd.testing.assert_frame_equal(y_pred, expected.set_axis(index))


@pytest.mark.skipif(
    not run_test_for_class(FitUncensored),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("reordered", ["y", "C"])
def test_fit_uncensored_reordered_index(reordered):
    """Rows are matched by index label if the labels are unique."""
    X = pd.DataFrame({"x": [1.0, 2.0, 3.0, 4.0, 1.0, 2.0, 3.0, 4.0]})
    y = pd.DataFrame({"time": [10.0, 20.0, 31.0, 39.0, 1.0, 1.0, 1.0, 1.0]})
    C = pd.DataFrame({"time": [0, 0, 0, 0, 1, 1, 1, 1]})
    reg = FitUncensored(ResidualDouble(LinearRegression()))
    expected = reg.clone().fit(X, y, C).predict(X)

    if reordered == "y":
        y = y[::-1]
    else:
        C = C[::-1]
    y_pred = reg.fit(X, y, C).predict(X)

    pd.testing.assert_frame_equal(y_pred, expected)
