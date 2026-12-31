"""Tests for NGBoostSurvival."""

import numpy as np
import pandas as pd
import pytest

from skpro.survival.ensemble import NGBoostSurvival
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(NGBoostSurvival),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_ngboost_survival_natural_gradient():
    """Test that NGBoostSurvival passes natural_gradient on to ngboost."""
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(100, 3)), columns=["a", "b", "c"])
    y = pd.DataFrame({"t": np.exp(1 + X["a"] + rng.normal(scale=0.5, size=100))})
    C = pd.DataFrame({"t": (rng.uniform(size=100) < 0.2).astype(int)})

    y_pred = {}
    for natural_gradient in [True, False]:
        est = NGBoostSurvival(
            natural_gradient=natural_gradient, n_estimators=10, verbose=False
        )
        est.fit(X, y, C)
        assert est.ngbsurv_.natural_gradient is natural_gradient
        y_pred[natural_gradient] = est.predict(X).values

    assert not np.allclose(y_pred[True], y_pred[False])
