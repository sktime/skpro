"""Tests for NGBoostSurvival and shared NGBoost compatibility."""

import sys

import numpy as np
import pandas as pd
import pytest
from packaging.requirements import Requirement
from skbase.utils.dependencies import _check_python_version

from skpro.regression.ensemble import NGBoostRegressor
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


@pytest.mark.parametrize("estimator", [NGBoostRegressor, NGBoostSurvival])
def test_ngboost_python_compatibility(estimator, monkeypatch):
    """Reject Python versions not supported by current NGBoost releases."""
    monkeypatch.setattr(sys, "version", "3.14.0")
    assert _check_python_version(estimator, severity="none")
    monkeypatch.setattr(sys, "version", "3.15.0")
    assert not _check_python_version(estimator, severity="none")


@pytest.mark.parametrize("estimator", [NGBoostRegressor, NGBoostSurvival])
def test_ngboost_dependency_version(estimator):
    """Require a version with the NumPy 2 natural-gradient fix."""
    requirement = Requirement(estimator.get_class_tag("python_dependencies"))
    assert requirement.name == "ngboost"
    assert "0.5.1" not in requirement.specifier
    assert "0.5.2" in requirement.specifier


@pytest.mark.parametrize("estimator", [NGBoostRegressor, NGBoostSurvival])
def test_ngboost_fit_rejects_unsupported_python(estimator, monkeypatch):
    """Raise a dependency error instead of a low-level error during fit."""
    X = pd.DataFrame({"x": [0, 1, 2]})
    y = pd.DataFrame({"t": [1.0, 2.0, 3.0]})

    monkeypatch.setattr(sys, "version", "3.15.0")
    with pytest.warns(UserWarning, match="requires python version"):
        est = estimator(n_estimators=2, verbose=False)
    with pytest.raises(ModuleNotFoundError, match="requires python version"):
        est.fit(X, y)
