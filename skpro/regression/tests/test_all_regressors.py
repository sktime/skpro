"""Automated tests based on the skbase test suite template."""

import copy

import pandas as pd
import pytest
from skbase.testing import QuickTester

from skpro.datatypes import check_is_mtype, check_raise
from skpro.distributions.base import BaseDistribution
from skpro.tests.test_all_estimators import BaseFixtureGenerator, PackageConfig
from skpro.utils.deep_equals import deep_equals

TEST_ALPHAS = [0.05, [0.1], [0.25, 0.75], [0.3, 0.1, 0.9]]


def _sanitize_state_arrays(obj):
    """Convert non-numeric ndarrays (e.g. Tree.nodes) to lists for deep_equals."""
    import numpy as np

    if isinstance(obj, np.ndarray) and obj.dtype.kind in ("V", "O", "U", "S"):
        return obj.tolist()
    if isinstance(obj, dict):
        return {k: _sanitize_state_arrays(v) for k, v in obj.items()}
    if isinstance(obj, tuple):
        return tuple(_sanitize_state_arrays(v) for v in obj)
    if isinstance(obj, list):
        return [_sanitize_state_arrays(v) for v in obj]
    return obj


def _estimator_equals_plugin(x, y, return_msg=False):
    """Compare estimators, CV splitters, Trees, RandomStates, and torch Modules."""
    import sys

    import numpy as np
    from skbase.base import BaseObject
    from sklearn.base import BaseEstimator
    from sklearn.model_selection import BaseCrossValidator
    from sklearn.tree._tree import Tree

    if type(x) is not type(y):
        return None
    if isinstance(x, np.random.RandomState):
        return deep_equals(
            _sanitize_state_arrays(x.get_state()),
            _sanitize_state_arrays(y.get_state()),
            return_msg=return_msg,
            plugins=[_estimator_equals_plugin],
        )
    if isinstance(x, Tree):
        return deep_equals(
            _sanitize_state_arrays(x.__getstate__()),
            _sanitize_state_arrays(y.__getstate__()),
            return_msg=return_msg,
            plugins=[_estimator_equals_plugin],
        )
    torch_mod = sys.modules.get("torch")
    if torch_mod is not None and isinstance(x, torch_mod.nn.Module):
        x_state = {
            "training": x.training,
            "parameters": {
                k: v.detach().cpu().numpy() for k, v in x.named_parameters()
            },
            "buffers": {k: v.detach().cpu().numpy() for k, v in x.named_buffers()},
        }
        y_state = {
            "training": y.training,
            "parameters": {
                k: v.detach().cpu().numpy() for k, v in y.named_parameters()
            },
            "buffers": {k: v.detach().cpu().numpy() for k, v in y.named_buffers()},
        }
        return deep_equals(
            x_state,
            y_state,
            return_msg=return_msg,
            plugins=[_estimator_equals_plugin],
        )
    try:
        from sklearn._loss.loss import BaseLoss

        if isinstance(x, BaseLoss):
            x_state = {
                k: v for k, v in x.__dict__.items() if k not in ("closs", "link")
            }
            x_closs = getattr(x, "closs", None)
            x_link = getattr(x, "link", None)
            x_state["closs"] = x_closs.__reduce__() if x_closs is not None else None
            x_state["link"] = (
                (type(x_link), x_link.__dict__, x_link.__reduce__())
                if x_link is not None
                else None
            )
            y_state = {
                k: v for k, v in y.__dict__.items() if k not in ("closs", "link")
            }
            y_closs = getattr(y, "closs", None)
            y_link = getattr(y, "link", None)
            y_state["closs"] = y_closs.__reduce__() if y_closs is not None else None
            y_state["link"] = (
                (type(y_link), y_link.__dict__, y_link.__reduce__())
                if y_link is not None
                else None
            )
            return deep_equals(
                _sanitize_state_arrays(x_state),
                _sanitize_state_arrays(y_state),
                return_msg=return_msg,
                plugins=[_estimator_equals_plugin],
            )
    except ImportError:
        pass
    if isinstance(x, (BaseEstimator, BaseObject, BaseCrossValidator)) or (
        type(x).__module__.startswith("skpro.libs.cyclic_boosting")
        and hasattr(x, "__dict__")
    ):
        return deep_equals(
            _sanitize_state_arrays(x.__dict__),
            _sanitize_state_arrays(y.__dict__),
            return_msg=return_msg,
            plugins=[_estimator_equals_plugin],
        )
    return None


class TestAllRegressors(PackageConfig, BaseFixtureGenerator, QuickTester):
    """Generic tests for all regressors in the mini package."""

    # class variables which can be overridden by descendants
    # ------------------------------------------------------

    # which object types are generated; None=all, or scitype string
    # passed to skpro.registry.all_objects as object_type
    object_type_filter = "regressor_proba"

    def test_input_output_contract(self, object_instance):
        """Tests that output of predict methods is as specified."""
        import pandas as pd
        from sklearn.datasets import load_diabetes
        from sklearn.model_selection import train_test_split

        X, y = load_diabetes(return_X_y=True, as_frame=True)
        X = X.iloc[:50]
        y = y.iloc[:50]
        y = pd.DataFrame(y)

        X_train, X_test, y_train, y_test = train_test_split(X, y)

        # fit - just once for all predict output methods
        regressor = object_instance
        regressor.fit(X_train, y_train)

        # test predict output contract
        y_pred = regressor.predict(X_test)

        assert isinstance(y_pred, pd.DataFrame)
        assert (y_pred.index == X_test.index).all()
        assert (y_pred.columns == y_train.columns).all()
        # check that return is float dtype
        for col in y_pred.columns:
            assert pd.api.types.is_float_dtype(y_pred[col])

        # test predict_proba output contract
        y_pred_proba = regressor.predict_proba(X_test)

        assert isinstance(y_pred_proba, BaseDistribution)
        assert (y_pred_proba.index == X_test.index).all()
        assert (y_pred_proba.columns == y_train.columns).all()
        assert y_pred_proba.shape == y_test.shape

        assert isinstance(y_pred_proba.sample(), pd.DataFrame)
        assert y_pred_proba.sample().shape == y_test.shape

        # test predict_interval output contract with default coverage
        y_pred_interval = regressor.predict_interval(X_test)

        assert isinstance(y_pred_interval, pd.DataFrame)
        assert (y_pred_interval.index == X_test.index).all()
        check_raise(
            y_pred_interval, "pred_interval", "Proba", "predict_interval return"
        )

        # test predict_quantiles output contract with default alpha
        y_pred_quantiles = regressor.predict_quantiles(X_test)

        assert isinstance(y_pred_quantiles, pd.DataFrame)
        assert (y_pred_quantiles.index == X_test.index).all()
        check_raise(
            y_pred_quantiles, "pred_quantiles", "Proba", "predict_quantiles return"
        )

        # test predict_var output contract
        y_pred_var = regressor.predict_var(X_test)

        assert isinstance(y_pred_var, pd.DataFrame)
        assert (y_pred_var.index == X_test.index).all()
        assert (y_pred_var.columns == y_train.columns).all()

    def _check_predict_quantiles(self, pred_quantiles, X_test, y_train, alpha):
        """Check expected quantile prediction output."""
        # check expected type
        valid, msg, _ = check_is_mtype(
            pred_quantiles,
            mtype="pred_quantiles",
            scitype="Proba",
            return_metadata=True,
            var_name="predict_quantiles return",
            msg_return_dict="list",
        )  # type: ignore
        assert valid, msg

        # check index
        assert (pred_quantiles.index == X_test.index).all()

        # check columns
        expected_columns = y_train.columns
        expected_quantiles = [alpha] if isinstance(alpha, float) else alpha
        expected = pd.MultiIndex.from_product([expected_columns, expected_quantiles])

        found = pred_quantiles.columns
        msg = (
            "columns of returned quantile prediction DataFrame do not"
            f"match up with expected columns. Expected: {expected},"
            f"found: {found}"
        )
        assert all(expected == found), msg

    def _check_predict_intervals(self, pred_ints, X_test, y_train, coverage):
        """Check expected interval prediction output."""
        # check expected type
        valid, msg, _ = check_is_mtype(
            pred_ints,
            mtype="pred_interval",
            scitype="Proba",
            return_metadata=True,
            var_name="predict_interval return",
            msg_return_dict="list",
        )  # type: ignore
        assert valid, msg

        # check index
        assert (pred_ints.index == X_test.index).all()

        # check columns
        expected_columns = y_train.columns
        expected_coverages = [coverage] if isinstance(coverage, float) else coverage
        expected = pd.MultiIndex.from_product(
            [expected_columns, expected_coverages, ["lower", "upper"]]
        )

        found = pred_ints.columns
        msg = (
            "columns of returned prediction interval DataFrame do not"
            f"match up with expected columns. Expected: {expected},"
            f"found: {found}"
        )
        assert all(expected == found), msg

    @pytest.mark.parametrize(
        "alpha", TEST_ALPHAS, ids=[f"alpha={a}" for a in TEST_ALPHAS]
    )
    def test_pred_quantiles_interval(self, object_instance, alpha):
        """Test predict_interval and predict_quantiles output with different alpha."""
        import pandas as pd
        from sklearn.datasets import load_diabetes
        from sklearn.model_selection import train_test_split

        X, y = load_diabetes(return_X_y=True, as_frame=True)
        X = X.iloc[:50]
        y = y.iloc[:50]
        y = pd.DataFrame(y)

        X_train, X_test, y_train, _ = train_test_split(X, y)

        regressor = object_instance
        regressor.fit(X_train, y_train)

        # check predict_interval output contract
        pred_ints = regressor.predict_interval(X_test, alpha)
        self._check_predict_intervals(pred_ints, X_test, y_train, alpha)

        # check predict_quantiles output contract
        pred_q = regressor.predict_quantiles(X_test, alpha)
        self._check_predict_quantiles(pred_q, X_test, y_train, alpha)

    def test_online_update(self, object_instance):
        """Test online update of regressor."""
        import pandas as pd
        from sklearn.datasets import load_diabetes
        from sklearn.model_selection import train_test_split

        X, y = load_diabetes(return_X_y=True, as_frame=True)
        X = X.iloc[:70]
        y = y.iloc[:70]
        y = pd.DataFrame(y)

        X_train, X_test, y_train, _ = train_test_split(X, y)
        X_fit, X_update, y_fit, y_update = train_test_split(X_train, y_train)
        X_upd1, X_upd2, y_upd1, y_upd2 = train_test_split(X_update, y_update)

        regressor = object_instance
        regressor.fit(X_fit, y_fit)

        regressor.update(X_upd1, y_upd1)
        y_pred1 = regressor.predict(X_upd1)
        y_pred2 = regressor.predict(X_upd2)

        # check predict output contract
        assert isinstance(y_pred2, pd.DataFrame)
        assert (y_pred1.index == X_upd1.index).all()
        assert (y_pred1.columns == y_fit.columns).all()
        assert (y_pred2.index == X_upd2.index).all()
        assert (y_pred2.columns == y_fit.columns).all()

        regressor.update(X_upd2, y_upd2)
        y_pred_test = regressor.predict(X_test)

        # check predict output contract
        assert isinstance(y_pred_test, pd.DataFrame)
        assert (y_pred_test.index == X_test.index).all()
        assert (y_pred_test.columns == y_fit.columns).all()

    @pytest.mark.parametrize(
        "method_nsc",
        [
            "predict",
            "predict_proba",
            "predict_interval",
            "predict_quantiles",
            "predict_var",
        ],
    )
    def test_non_state_changing_method_contract(self, object_instance, method_nsc):
        """Check that non-state-changing methods do not mutate state or params.

        Checks that calling ``method_nsc`` does not mutate ``__dict__`` or
        ``get_params(deep=True)`` (including nested component estimators).
        """
        import pandas as pd
        from sklearn.datasets import load_diabetes
        from sklearn.model_selection import train_test_split

        X, y = load_diabetes(return_X_y=True, as_frame=True)
        X = X.iloc[:50]
        y = y.iloc[:50]
        y = pd.DataFrame(y)

        X_train, X_test, y_train, _ = train_test_split(X, y, random_state=42)

        regressor = object_instance
        regressor.fit(X_train, y_train)

        dict_before = copy.deepcopy(regressor.__dict__)
        params_before = copy.deepcopy(regressor.get_params(deep=True))

        method = getattr(regressor, method_nsc)
        for X_pred in (X_test, X_test[:5]):
            method(X_pred)

            dict_after = regressor.__dict__
            is_equal, msg = deep_equals(
                dict_after,
                dict_before,
                return_msg=True,
                plugins=[_estimator_equals_plugin],
            )
            assert is_equal, (
                f"Estimator: {type(regressor).__name__} changes __dict__ "
                f"during {method_nsc}, "
                f"reason/location of discrepancy (x=after, y=before): {msg}"
            )

            params_after = regressor.get_params(deep=True)
            is_equal, msg = deep_equals(
                params_after,
                params_before,
                return_msg=True,
                plugins=[_estimator_equals_plugin],
            )
            assert is_equal, (
                f"Estimator: {type(regressor).__name__} mutates parameters "
                f"during {method_nsc}, "
                f"reason/location of discrepancy (x=after, y=before): {msg}"
            )
