"""Regression tests for NadarayaWatsonCDE pairwise distances."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd

from skpro.regression.nonparametric import NadarayaWatsonCDE


def test_pairwise_distances_large_offset():
    """Distances remain accurate for large feature offsets without normalization."""
    X = pd.DataFrame({"x": [1e8, 1e8 + 1, 1e8 + 2]})
    y = pd.DataFrame({"y": [0.0, 0.0, 100.0]})
    X_test = pd.DataFrame({"x": [1e8 + 1]})

    reg = NadarayaWatsonCDE(bandwidth=0.1, normalize_features=False).fit(X, y)

    dists = reg._pairwise_distances(X_test.values, reg.X_train_)
    np.testing.assert_allclose(dists, [[1.0, 0.0, 1.0]])

    expected = 100 * np.exp(-50) / (1 + 2 * np.exp(-50))
    np.testing.assert_allclose(reg.predict(X_test).iloc[0, 0], expected, rtol=1e-12)
