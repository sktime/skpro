"""Tests for HistBinnedProbaRegressor."""

import numpy as np
import pandas as pd
import pytest

from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
@pytest.mark.parametrize("n_bins", [5, 12, 25])
@pytest.mark.parametrize("bins_as_int", [True, False])
def test_hist_binned_bin_mass_in_bin_order(n_bins, bins_as_int):
    """Predicted bin mass must be assigned to the bin the classifier predicts.

    The classifier orders ``classes_`` lexicographically, so with more than
    10 bins "class10" came before "class2", and the mass of the upper bins
    was assigned to the wrong bins of the ``Histogram``.
    """
    from sklearn.tree import DecisionTreeClassifier

    from skpro.regression.binned import HistBinnedProbaRegressor

    n_per_bin = 4
    X = pd.DataFrame({"x": np.arange(n_bins * n_per_bin, dtype=float)})
    # n_per_bin samples in the middle of each unit bin [i, i + 1)
    y_vals = np.repeat(np.arange(n_bins, dtype=float), n_per_bin) + 0.5
    y = pd.DataFrame({"y": y_vals})

    if bins_as_int:
        bins = n_bins
    else:
        bins = np.arange(n_bins + 1, dtype=float)

    reg = HistBinnedProbaRegressor(DecisionTreeClassifier(random_state=0), bins=bins)
    reg.fit(X, y)

    # the tree separates the training data perfectly, so each prediction
    # is a point mass on the bin of the training label
    y_pred = reg.predict_proba(X)
    pred_mean = y_pred.mean().to_numpy().ravel()
    bins_ = reg._bins
    true_bin = np.searchsorted(bins_, y_vals, side="left") - 1
    expected_mean = (bins_[true_bin] + bins_[true_bin + 1]) / 2
    np.testing.assert_allclose(pred_mean, expected_mean)

    # single-row prediction takes a separate code path
    last = X.iloc[[-1]]
    np.testing.assert_allclose(
        np.asarray(reg.predict_proba(last).mean()).ravel(), expected_mean[-1:]
    )
    assert list(reg.classes_proba_.columns) == [f"class{i}" for i in range(n_bins)]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.regression"),
    reason="run only if skpro.regression has been changed",
)
def test_hist_binned_empty_bins_get_zero_mass():
    """Bins without training samples get zero mass, other bins keep their mass."""
    from sklearn.tree import DecisionTreeClassifier

    from skpro.regression.binned import HistBinnedProbaRegressor

    # 12 bins, training labels only in bins 0, 3 and 11
    X = pd.DataFrame({"x": np.arange(9, dtype=float)})
    y = pd.DataFrame({"y": np.repeat([0.5, 3.5, 11.5], 3)})
    bins = np.arange(13, dtype=float)

    reg = HistBinnedProbaRegressor(DecisionTreeClassifier(random_state=0), bins=bins)
    reg.fit(X, y)
    y_pred = reg.predict_proba(X)

    np.testing.assert_allclose(y_pred.mean().to_numpy().ravel(), y["y"].to_numpy())
    mass = reg.classes_proba_.to_numpy()
    assert mass.shape == (9, 12)
    np.testing.assert_allclose(mass[:, [1, 2, 4, 5, 6, 7, 8, 9, 10]], 0)
