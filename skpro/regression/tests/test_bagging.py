"""Regression tests for BaggingRegressor random_state handling."""

import numpy as np
import pandas as pd
import pytest

from skpro.tests.test_switch import run_test_module_changed


def _data(n=100):
    rng = np.random.default_rng(0)
    X = pd.DataFrame(rng.normal(size=(n, 4)), columns=list("abcd"))
    y = pd.DataFrame({"y": X.sum(axis=1) + rng.normal(size=n)})
    return X, y


def _bagger(**kwargs):
    from sklearn.linear_model import LinearRegression

    from skpro.regression.ensemble import BaggingRegressor
    from skpro.regression.residual import ResidualDouble

    return BaggingRegressor(ResidualDouble(LinearRegression()), **kwargs)


def _coefs(bagger):
    return [tuple(e.estimator_.coef_.ravel().round(8)) for e in bagger.estimators_]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
@pytest.mark.parametrize("n_features", [1.0, 0.5])
def test_bagging_int_random_state_members_differ(n_features):
    """With an int random_state, members are fitted on different subsamples.

    Failure case: the raw int seed was passed to every sampling call, so all
    members got the same rows and columns and were identical.
    """
    X, y = _data()
    params = {"n_estimators": 5, "n_features": n_features, "random_state": 42}

    b1 = _bagger(**params).fit(X, y)
    assert len(set(_coefs(b1))) > 1
    if n_features < 1:
        assert len({tuple(c) for c in b1.cols_}) > 1

    # same seed, same result
    b2 = _bagger(**params).fit(X, y)
    assert _coefs(b1) == _coefs(b2)
    assert [list(c) for c in b1.cols_] == [list(c) for c in b2.cols_]

    # RandomState instance is accepted
    params["random_state"] = np.random.RandomState(42)
    b3 = _bagger(**params).fit(X, y)
    assert len(set(_coefs(b3))) > 1


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
def test_bagging_int_random_state_update_rows_differ(monkeypatch):
    """With an int random_state, update gives members different rows."""
    import skpro.regression.ensemble._bagging as bagging_module

    X, y = _data()
    b = _bagger(n_estimators=5, random_state=42).fit(X, y)

    sampled = []
    sampler = bagging_module._random_ss_ix

    def _recording_sampler(*args, **kwargs):
        ixs = sampler(*args, **kwargs)
        sampled.append(tuple(ixs))
        return ixs

    monkeypatch.setattr(bagging_module, "_random_ss_ix", _recording_sampler)
    b.update(X, y)

    assert len(sampled) == 5
    assert len(set(sampled)) > 1
