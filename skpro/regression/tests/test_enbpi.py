"""Tests for EnbpiRegressor."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest
from sklearn.linear_model import LinearRegression

from skpro.regression.enbpi import EnbpiRegressor
from skpro.tests.test_switch import run_test_for_class


def _make_data(n=100):
    """Create a small linear regression data set."""
    rng = np.random.RandomState(42)
    X = pd.DataFrame(rng.normal(size=(n, 2)), columns=["a", "b"])
    y = pd.DataFrame({"y": X["a"] + rng.normal(size=n)})
    return X, y


@pytest.mark.skipif(
    not run_test_for_class(EnbpiRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("symmetrize", [True, False])
def test_enbpi_no_nan_if_samples_never_out_of_bag(symmetrize):
    """Test that predictions are finite if some samples are never out-of-bag.

    Samples contained in every bootstrap sample have no out-of-sample residual.
    Previously, their residual was nan, and propagated to all predictions.
    """
    X, y = _make_data()

    # with 5 bootstrap samples, around 10% of samples are never out-of-bag
    reg = EnbpiRegressor(
        LinearRegression(),
        n_bootstrap_samples=5,
        symmetrize=symmetrize,
        random_state=42,
    )
    reg.fit(X, y)

    X_test = X.iloc[:10]

    pred_int = reg.predict_interval(X_test, coverage=[0.5, 0.9, 0.99])
    assert np.isfinite(pred_int.to_numpy()).all()

    samples = reg.predict_proba(X_test).spl
    assert np.isfinite(samples.to_numpy()).all()


@pytest.mark.skipif(
    not run_test_for_class(EnbpiRegressor),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_enbpi_raises_if_no_sample_out_of_bag():
    """Test that an informative error is raised if no sample is out-of-bag.

    This is always the case for replace=False, as every bootstrap sample
    is then the full training set. Previously, all predictions were nan.
    """
    X, y = _make_data()

    reg = EnbpiRegressor(
        LinearRegression(), n_bootstrap_samples=5, replace=False, random_state=42
    )
    with pytest.raises(ValueError, match="out-of-bag"):
        reg.fit(X, y)
        