"""Tests for StackingProbaRegressor."""

import numpy as np
import pandas as pd
import pytest
from sklearn.model_selection import KFold, PredefinedSplit, ShuffleSplit

from skpro.regression.ensemble import StackingProbaRegressor
from skpro.regression.linear import BayesianRidge
from skpro.tests.test_switch import run_test_for_class


def _data(n=100):
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=n)}, index=rng.permutation(n) + 1000)
    y = pd.DataFrame({"y": 3 * X.x + rng.normal(scale=0.1, size=n)})
    return X, y


def _stacker(cv, passthrough=False):
    return StackingProbaRegressor(
        [("br", BayesianRidge())],
        final_estimator=BayesianRidge(),
        cv=cv,
        passthrough=passthrough,
    )


@pytest.mark.skipif(
    not run_test_for_class(StackingProbaRegressor),
    reason="run test only if tested object has changed",
)
@pytest.mark.parametrize("passthrough", [False, True])
def test_stacking_cv_fold_order(passthrough):
    """Out-of-fold meta-features must stay aligned with y for any fold order."""
    X, y = _data()
    n = len(X)

    # same folds as KFold(5), but yielded last fold first
    reversed_folds = PredefinedSplit(4 - np.arange(n) // (n // 5))
    pred_kfold = _stacker(KFold(5), passthrough).fit(X, y).predict(X)
    pred_rev = _stacker(reversed_folds, passthrough).fit(X, y).predict(X)
    pd.testing.assert_frame_equal(pred_kfold, pred_rev)

    shuffled = _stacker(KFold(5, shuffle=True, random_state=0), passthrough)
    shuffled.fit(X, y)
    if not passthrough:
        # coefficient of the base model's predicted mean
        assert abs(shuffled.final_estimator_.coef_[0] - 1) < 0.05
    assert float(((shuffled.predict(X).values - y.values) ** 2).mean()) < 0.1


@pytest.mark.skipif(
    not run_test_for_class(StackingProbaRegressor),
    reason="run test only if tested object has changed",
)
def test_stacking_cv_not_partition_raises():
    """A cv splitter whose test folds do not partition the data is rejected."""
    X, y = _data()
    cv = ShuffleSplit(3, test_size=0.2, random_state=0)
    with pytest.raises(ValueError, match="partition"):
        _stacker(cv).fit(X, y)
