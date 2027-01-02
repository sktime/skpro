"""Tests for online regression strategies."""

import numpy as np
import pandas as pd
import pytest

from skpro.regression.base import BaseProbaRegressor
from skpro.regression.online import OnlineBatchMixture, OnlineRefitEveryN
from skpro.tests.test_switch import run_test_module_changed


class _RecordingRegressor(BaseProbaRegressor):
    """Regressor that records the data passed to ``fit`` and ``update``."""

    _tags = {"capability:survival": True, "capability:update": True}

    def _fit(self, X, y, C=None):
        self.updates_ = []
        self.fit_data_ = (X, y, C)
        return self

    def _update(self, X, y, C=None):
        self.updates_.append((X, y, C))
        return self


def _make_data(n):
    """Make X, y, C where each row can be identified by its value."""
    X = pd.DataFrame({"x": np.arange(n, dtype=float)})
    y = pd.DataFrame({"y": np.arange(n, dtype=float) + 1000})
    C = pd.DataFrame({"y": np.arange(n) % 2})
    return X, y, C


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
@pytest.mark.parametrize("censored", [True, False])
def test_online_refit_every_n_keeps_small_batches(censored):
    """Batches smaller than N are buffered, and all rows reach the regressor.

    Small batches were counted towards N, but their data was discarded,
    so the wrapped regressor was updated only with the last batch.
    """
    X, y, C = _make_data(40)
    if not censored:
        C = None

    def batch(start, stop):
        C_batch = C.iloc[start:stop] if censored else None
        return {"X": X.iloc[start:stop], "y": y.iloc[start:stop], "C": C_batch}

    reg = OnlineRefitEveryN(_RecordingRegressor(), N=10)
    reg.fit(**batch(0, 10))

    # two rounds, to check that the buffer is emptied after each update
    for start in [10, 25]:
        reg.update(**batch(start, start + 4))
        reg.update(**batch(start + 4, start + 8))
        n_updates_before = len(reg.estimator_.updates_)
        reg.update(**batch(start + 8, start + 15))
        assert len(reg.estimator_.updates_) == n_updates_before + 1

        X_seen, y_seen, C_seen = reg.estimator_.updates_[-1]
        expected = batch(start, start + 15)
        np.testing.assert_array_equal(X_seen, expected["X"])
        np.testing.assert_array_equal(y_seen, expected["y"])
        if censored:
            np.testing.assert_array_equal(C_seen, expected["C"])
        else:
            assert C_seen is None


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
def test_online_refit_every_n_fit_clears_buffer():
    """Calling ``fit`` again discards rows buffered since the previous ``fit``."""
    X, y, _ = _make_data(40)

    reg = OnlineRefitEveryN(_RecordingRegressor(), N=10)
    reg.fit(X[:10], y[:10])
    reg.update(X[10:18], y[10:18])
    assert reg.n_seen_since_last_update_ == 8

    reg.fit(X[:10], y[:10])
    assert reg.n_seen_since_last_update_ == 0

    reg.update(X[20:25], y[20:25])
    assert reg.estimator_.updates_ == []

    reg.update(X[25:30], y[25:30])
    assert len(reg.estimator_.updates_) == 1
    np.testing.assert_array_equal(reg.estimator_.updates_[0][0], X[20:30])


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
@pytest.mark.parametrize("censored_first", [True, False])
def test_online_refit_every_n_partial_censoring(censored_first):
    """Rows from batches without C are treated as uncensored when pooled."""
    X, y, _ = _make_data(20)
    C = pd.DataFrame({"y": np.ones(20, dtype=int)})

    reg = OnlineRefitEveryN(_RecordingRegressor(), N=10)
    reg.fit(X[:10], y[:10])
    reg.update(X[10:15], y[10:15], C=C[10:15] if censored_first else None)
    reg.update(X[15:20], y[15:20], C=None if censored_first else C[15:20])

    X_seen, _, C_seen = reg.estimator_.updates_[0]
    np.testing.assert_array_equal(X_seen, X[10:20])
    expected = [1] * 5 + [0] * 5 if censored_first else [0] * 5 + [1] * 5
    assert C_seen["y"].tolist() == expected


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
def test_online_refit_every_n_failed_fit_keeps_buffer():
    """Buffered rows are kept if a repeated ``fit`` fails."""

    class _FailsOnOneRow(_RecordingRegressor):
        def _fit(self, X, y, C=None):
            if len(X) == 1:
                raise RuntimeError("cannot fit on one row")
            return super()._fit(X, y, C=C)

    X, y, _ = _make_data(20)
    reg = OnlineRefitEveryN(_FailsOnOneRow(), N=10)
    reg.fit(X[:10], y[:10])
    reg.update(X[10:15], y[10:15])

    with pytest.raises(RuntimeError, match="cannot fit on one row"):
        reg.fit(X[:1], y[:1])
    assert reg.n_seen_since_last_update_ == 5

    reg.update(X[15:20], y[15:20])
    np.testing.assert_array_equal(reg.estimator_.updates_[0][0], X[10:20])


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
@pytest.mark.parametrize("censored_first", [True, False])
def test_online_batch_mixture_partial_censoring(censored_first):
    """Rows from batches without C are treated as uncensored when pooled.

    Only the batches with C were pooled, so C had fewer rows than X and y,
    and fitting on the pooled data failed.
    """
    X, y, _ = _make_data(20)
    C = pd.DataFrame({"y": np.ones(20, dtype=int)})

    reg = OnlineBatchMixture(_RecordingRegressor(), min_batch_size=10)
    reg.fit(X[:10], y[:10])
    reg.update(X[10:15], y[10:15], C=C[10:15] if censored_first else None)
    assert len(reg.estimators_) == 1
    reg.update(X[15:20], y[15:20], C=None if censored_first else C[15:20])
    assert len(reg.estimators_) == 2

    X_seen, y_seen, C_seen = reg.estimators_[1].fit_data_
    np.testing.assert_array_equal(X_seen, X[10:20])
    np.testing.assert_array_equal(y_seen, y[10:20])
    expected = [1] * 5 + [0] * 5 if censored_first else [0] * 5 + [1] * 5
    assert C_seen["y"].tolist() == expected
