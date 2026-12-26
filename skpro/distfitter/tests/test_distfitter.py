"""Tests for the distfitter module."""

import pandas as pd
import pytest

from skpro.distfitter import ExponentialFitter, MOMFitter
from skpro.distributions.normal import Normal


def test_get_params_deep_with_dist_cls():
    """get_params(deep=True) works when dist is a distribution class.

    Requires scikit-base>=1.0.1 (sktime/skbase#559).
    """
    fitter = MOMFitter(dist=Normal, mean_name="mu", std_name="sigma")
    params = fitter.get_params(deep=True)

    assert params["dist"] is Normal
    assert "dist__" not in params


@pytest.mark.parametrize("values", [[-1, -2, -3], [-1, 1, 2], [0, 0, 0]])
def test_exponential_fitter_rejects_invalid_data(values):
    """fit raises ValueError for negative values or all-zero data."""
    X = pd.DataFrame({"y": values})

    with pytest.raises(ValueError, match="non-negative"):
        ExponentialFitter().fit(X)


def test_exponential_fitter_accepts_some_zeros():
    """fit accepts zeros if not all values are zero."""
    X = pd.DataFrame({"y": [0, 1, 2]})

    fitter = ExponentialFitter().fit(X)

    assert fitter.rate_ == 1.0
