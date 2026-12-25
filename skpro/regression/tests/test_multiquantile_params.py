"""Tests for the test parameters of MultipleQuantileRegressor."""

import sys

from skpro.regression.multiquantile import MultipleQuantileRegressor


def test_get_test_params_does_not_import_test_modules(monkeypatch):
    """get_test_params must work without the test modules and their pytest import."""
    # a None entry in sys.modules makes any import of the module raise ImportError
    monkeypatch.setitem(sys.modules, "skpro.regression.tests.test_all_regressors", None)

    assert MultipleQuantileRegressor.get_test_params()
