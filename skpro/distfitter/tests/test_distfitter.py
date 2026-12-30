"""Tests for the distfitter module."""

import pandas as pd
import pytest

from skpro.distfitter import MOMFitter, NormalFitter
from skpro.distributions.normal import Normal


def test_get_params_deep_with_dist_cls():
    """get_params(deep=True) works when dist is a distribution class.

    Requires scikit-base>=1.0.1 (sktime/skbase#559).
    """
    fitter = MOMFitter(dist=Normal, mean_name="mu", std_name="sigma")
    params = fitter.get_params(deep=True)

    assert params["dist"] is Normal
    assert "dist__" not in params


@pytest.mark.parametrize("var_name", ["X", "C"])
def test_invalid_input_error_message(var_name):
    """Invalid X or C raises the informative message on supported input formats."""
    data = {"X": pd.DataFrame({"x": [0.0, 1.0, 2.0]})}
    data[var_name] = [0, 1, 0]

    # NormalFitter does not support censoring, so C is checked directly
    fitter = NormalFitter()
    check = fitter._check_C if var_name == "C" else fitter.fit
    with pytest.raises(TypeError) as exc_info:
        check(data[var_name])

    msg = str(exc_info.value)
    assert msg.startswith(f"{var_name} must be in an skpro compatible format. If you")
    assert "found <class 'list'>" in msg
