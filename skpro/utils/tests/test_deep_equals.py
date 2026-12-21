"""Tests for deep_equals utility, including scikit-learn object plugins."""

import copy

import numpy as np
from sklearn.linear_model import LinearRegression, Ridge
from sklearn.model_selection import KFold
from sklearn.tree import DecisionTreeRegressor

from skpro.regression.residual import ResidualDouble
from skpro.utils.deep_equals import deep_equals


def test_deep_equals_sklearn_estimator_equal():
    """Deep-copied unfitted sklearn estimators should compare equal."""
    est = LinearRegression()
    est_copy = copy.deepcopy(est)

    assert deep_equals(est, est_copy)
    is_eq, msg = deep_equals(est, est_copy, return_msg=True)
    assert is_eq
    assert msg == ""


def test_deep_equals_sklearn_estimator_different_params():
    """Sklearn estimators with different parameters should not compare equal."""
    est1 = Ridge(alpha=1.0)
    est2 = Ridge(alpha=2.0)

    is_eq, msg = deep_equals(est1, est2, return_msg=True)
    assert not is_eq
    assert ".__dict__" in msg


def test_deep_equals_sklearn_estimator_detects_fitted_state_mutation():
    """Fitting an sklearn estimator in-place must be detected as unequal."""
    est_unfitted = LinearRegression()
    est_fitted = copy.deepcopy(est_unfitted)
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0.0, 1.0, 2.0])
    est_fitted.fit(X, y)

    is_eq, msg = deep_equals(est_unfitted, est_fitted, return_msg=True)
    assert not is_eq
    assert ".__dict__" in msg


def test_deep_equals_sklearn_cv_splitter():
    """Sklearn cross-validation splitters like KFold should compare by state."""
    cv1 = KFold(n_splits=3)
    cv2 = copy.deepcopy(cv1)
    cv3 = KFold(n_splits=5)

    assert deep_equals(cv1, cv2)
    assert not deep_equals(cv1, cv3)


def test_deep_equals_skpro_wrapper_with_sklearn_component():
    """Nested skpro BaseObject wrapping sklearn estimators should compare equal."""
    reg = ResidualDouble(LinearRegression())
    reg_copy = copy.deepcopy(reg)

    assert deep_equals(reg, reg_copy)
    assert deep_equals(reg.get_params(deep=True), reg_copy.get_params(deep=True))

    # Mutating the inner sklearn estimator must be caught
    X = np.array([[0.0], [1.0], [2.0]])
    y = np.array([0.0, 1.0, 2.0])
    reg_copy.estimator.fit(X, y)

    is_eq, msg = deep_equals(reg, reg_copy, return_msg=True)
    assert not is_eq
    assert ".params" in msg


def test_deep_equals_fitted_decision_tree():
    """Deep-copied fitted tree estimators should compare equal by state."""
    X = np.array([[0.0], [1.0], [2.0], [3.0]])
    y = np.array([0.0, 1.0, 4.0, 9.0])
    tree = DecisionTreeRegressor(random_state=0).fit(X, y)
    tree_copy = copy.deepcopy(tree)
    tree_diff = DecisionTreeRegressor(random_state=0).fit(X, y + 1.0)

    is_eq, msg = deep_equals(tree, tree_copy, return_msg=True)
    assert is_eq
    assert msg == ""

    is_eq_diff, msg_diff = deep_equals(tree, tree_diff, return_msg=True)
    assert not is_eq_diff
    assert ".__dict__" in msg_diff


def test_deep_equals_nested_dict_plugin_propagation():
    """Plugins must remain active for dict values even without dict forwarding."""
    from skpro.utils.deep_equals._deep_equals import (
        _base_object_equals_plugin,
        _sklearn_equals_plugin,
    )

    def _no_dict_plugin_forward(a, b, return_msg=False):
        if isinstance(a, dict) and isinstance(b, dict):
            res = a == b
            return (res, ".value" if not res else "") if return_msg else res
        for plugin in (_base_object_equals_plugin, _sklearn_equals_plugin):
            res = plugin(a, b, return_msg=return_msg, deep_equals=_no_dict_plugin_forward)
            if res is not None:
                return res
        res = a == b
        return (res, ".value" if not res else "") if return_msg else res

    reg = ResidualDouble(LinearRegression())
    reg_copy = copy.deepcopy(reg)

    is_eq, msg = _no_dict_plugin_forward(reg, reg_copy, return_msg=True)
    assert is_eq
    assert msg == ""
