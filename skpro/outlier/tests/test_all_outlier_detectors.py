"""Automated tests for all outlier detectors, based on the skbase test suite."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
from skbase.testing import QuickTester

from skpro.tests.test_all_estimators import BaseFixtureGenerator, PackageConfig


def _make_data(n_samples=60, seed=42):
    """Make data where row 7 is an outlier only if y is compared with x0."""
    rng = np.random.default_rng(seed)
    X = pd.DataFrame(rng.uniform(0, 10, size=(n_samples, 2)), columns=["x0", "x1"])
    y = pd.DataFrame({"y": 2 * X["x0"] + rng.normal(size=n_samples)})
    X.loc[7, "x0"] = 1.0
    y.loc[7, "y"] = 18.0
    return X, y


class TestAllOutlierDetectors(PackageConfig, BaseFixtureGenerator, QuickTester):
    """Generic tests for all outlier detectors in skpro."""

    object_type_filter = "outlier_detector"

    def test_output_contract(self, object_instance):
        """Test type, shape, and consistency of outputs and fitted attributes."""
        X, y = _make_data()
        detector = object_instance

        assert detector.fit(X, y) is detector
        assert detector.is_fitted

        scores = detector.decision_function(X.iloc[:5], y.iloc[:5])
        labels = detector.predict(X.iloc[:5], y.iloc[:5])

        for res, n in [(scores, 5), (detector.decision_scores_, len(X))]:
            assert isinstance(res, np.ndarray)
            assert res.shape == (n,)
            assert np.issubdtype(res.dtype, np.floating)

        for res, n in [(labels, 5), (detector.labels_, len(X))]:
            assert isinstance(res, np.ndarray)
            assert res.shape == (n,)
            assert np.issubdtype(res.dtype, np.integer)
            assert set(res) <= {0, 1}

        np.testing.assert_array_equal(labels, scores > detector.threshold_)

    def test_contamination(self, object_instance):
        """Test that the proportion of outliers in training data is contamination."""
        X, y = _make_data()
        detector = object_instance.set_params(contamination=0.2).fit(X, y)
        assert detector.labels_.sum() == 12

    def test_finds_outlier(self, object_instance):
        """Test that a clear outlier has the highest score."""
        X, y = _make_data()
        scores = object_instance.fit(X, y).decision_function(X, y)
        assert np.argmax(scores) == 7

    def test_input_types(self, object_instance):
        """Test that the ways to pass data are equivalent."""
        X, y = _make_data()
        detector = object_instance
        expected = detector.clone().fit(X, y).decision_function(X, y)

        # index of X and y is irrelevant, rows are matched by position
        X_ix = X.set_index(pd.Index(range(len(X)))[::-1])
        for args in [
            (X.to_numpy(), y.to_numpy()),
            (X.to_numpy(), y["y"].to_numpy()),
            (X, y["y"]),
            (X_ix, y),
        ]:
            scores = detector.clone().fit(*args).decision_function(*args)
            np.testing.assert_allclose(scores, expected)

        # only X is passed, y is one of its columns, this is the pyod interface
        Xy = pd.concat([X, y], axis=1)
        for Xy_arg, target in [(Xy, "y"), (Xy.to_numpy(), 2), (Xy.to_numpy(), -1)]:
            detector_X = detector.clone().set_params(target=target).fit(Xy_arg)
            np.testing.assert_allclose(detector_X.decision_function(Xy_arg), expected)

    def test_unconditional(self, object_instance):
        """Test detection without features, all columns are targets."""
        X = np.random.default_rng(0).normal(size=(60, 2))
        X[3, 1] = 20
        detector = object_instance.set_params(target=None).fit(X)
        assert np.argmax(detector.decision_function(X)) == 3
