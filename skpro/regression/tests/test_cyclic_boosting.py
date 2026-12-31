"""Tests for cyclic boosting regressor."""

import numpy as np
import pandas as pd
import pytest

from skpro.regression.cyclic_boosting import CyclicBoosting
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(CyclicBoosting),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_cyclic_boosting_simple_use():
    """Test simple use of cyclic boosting regressor."""
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    X, y = load_diabetes(return_X_y=True, as_frame=True)
    y = pd.DataFrame(y)
    X = X.iloc[:200]
    y = y.iloc[:200]
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    reg_proba = CyclicBoosting()
    reg_proba.fit(X_train, y_train)
    y_pred = reg_proba.predict_proba(X_test)

    assert y_pred.shape == y_test.shape


@pytest.mark.skipif(
    not run_test_for_class(CyclicBoosting),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_cyclic_boosting_with_manual_parameters():
    """Test use of cyclic boosting regressor with_manual_parameters."""
    from sklearn.datasets import load_diabetes
    from sklearn.model_selection import train_test_split

    from skpro.libs.cyclic_boosting import flags

    X, y = load_diabetes(return_X_y=True, as_frame=True)
    y = pd.DataFrame(y)
    X = X.iloc[:200]
    y = y.iloc[:200]
    X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=0)

    features = [
        "age",
        "sex",
        "bmi",
        "bp",
        "s1",
        "s2",
        "s3",
        ("age", "sex"),
    ]

    fp = {
        "age": flags.IS_UNORDERED,
        "sex": flags.IS_UNORDERED,
        "bmi": flags.IS_CONTINUOUS,
        "bp": flags.IS_CONTINUOUS,
        "s1": flags.IS_CONTINUOUS,
        "s2": flags.IS_CONTINUOUS,
        "s3": flags.IS_CONTINUOUS,
    }

    reg_proba = CyclicBoosting(
        feature_groups=features,
        feature_properties=fp,
        maximal_iterations=5,
        alpha=0.25,
        mode="additive",
        lower=0.0,
    )
    reg_proba.fit(X_train, y_train)
    y_pred = reg_proba.predict_proba(X_test)

    assert y_pred.shape == y_test.shape


@pytest.mark.skipif(
    not run_test_for_class(CyclicBoosting),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_cyclic_boosting_missing_feature_validation():
    """Test that feature validation provides clear error messages."""
    reg = CyclicBoosting(feature_groups=[("nonexistent1", "nonexistent2")])
    X = pd.DataFrame({"existing": [1, 2, 3]})
    y = pd.DataFrame({"target": [1, 2, 3]})

    with pytest.raises(
        ValueError, match="Features \\['nonexistent1', 'nonexistent2'\\] are not in X"
    ):
        reg.fit(X, y)


@pytest.mark.skipif(
    not run_test_for_class(CyclicBoosting),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_cyclic_boosting_trained_quantile_selection():
    """Test subsets and permutations of trained quantiles and their interval."""
    X = pd.DataFrame({"x": np.repeat(np.arange(10), 20)})
    y = pd.DataFrame({"y": 10 + X["x"] + np.tile(np.arange(20), 10)})
    X_test = X.iloc[[3, 104, 196]]

    reg = CyclicBoosting(maximal_iterations=5)
    reg.fit(X, y)

    full = reg.predict_quantiles(X_test, alpha=[0.2, 0.5, 0.8])
    # quantiles must differ, otherwise mislabelling would go unnoticed
    assert not full["y"][0.2].equals(full["y"][0.8])

    for alpha in [[0.8, 0.5, 0.2], [0.2, 0.8], 0.5]:
        labels = alpha if isinstance(alpha, list) else [alpha]
        expected = full[[("y", a) for a in labels]]

        y_pred = reg.predict_quantiles(X_test, alpha=alpha)

        pd.testing.assert_frame_equal(y_pred, expected)

    # coverage 0.6 corresponds to the trained quantiles 0.2 and 0.8
    y_int = reg.predict_interval(X_test, coverage=0.6)
    assert y_int.columns.tolist() == [("y", 0.6, "lower"), ("y", 0.6, "upper")]
    np.testing.assert_allclose(y_int.to_numpy(), full[[("y", 0.2), ("y", 0.8)]])
