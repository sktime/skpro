"""Tests for online regression strategies."""

import numpy as np
import pandas as pd
import pytest

from skpro.regression.base import BaseProbaRegressor
from skpro.regression.online import OnlineRefitEveryN
from skpro.tests.test_switch import run_test_module_changed


class _RecordingRegressor(BaseProbaRegressor):
    """Regressor that records the data passed to ``fit`` and ``update``."""

    _tags = {"capability:survival": True, "capability:update": True}

    def _fit(self, X, y, C=None):
        self.updates_ = []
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
