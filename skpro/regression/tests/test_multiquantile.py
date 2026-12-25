"""Tests for MultipleQuantileRegressor."""

import numpy as np
import pandas as pd
import pytest

from skpro.regression.multiquantile import MultipleQuantileRegressor
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(MultipleQuantileRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_default_quantiles_differ():
    """With default arguments, higher alpha gives higher quantiles on noisy data."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(200, 2)), columns=["a", "b"])
    y = pd.DataFrame({"y": X["a"] + 3 * rng.normal(size=200)})

    reg = MultipleQuantileRegressor().fit(X, y)
    q = reg.predict_quantiles(X, alpha=[0.1, 0.9])

    assert (q[("y", 0.9)] > q[("y", 0.1)]).all()
