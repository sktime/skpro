"""Base class for outlier detectors based on probabilistic regressors."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

__all__ = ["BaseOutlierDetector"]

import numpy as np
import pandas as pd

from skpro.base import BaseEstimator


class BaseOutlierDetector(BaseEstimator):
    """Base class for outlier detectors based on probabilistic regressors.

    Reduces outlier detection to probabilistic regression:
    a sample is an outlier if its observed target value is unusual,
    given the predictive distribution of the regressor for that sample.

    The interface follows the conventions of ``pyod``: the methods ``fit``,
    ``decision_function``, ``predict``, and the fitted attributes below.
    ``pyod`` itself is not required.

    There are three ways to specify the target values:

    * pass ``y`` in ``fit``, ``decision_function``, and ``predict``.
    * set ``target``, and pass only ``X``. The column ``target`` of ``X`` is used
      as the target, the other columns as features.
    * otherwise, all columns of ``X`` are targets, and there are no features,
      i.e., outliers are unusual with respect to the unconditional distribution.

    In the last two cases, only ``X`` is passed, as in ``pyod``.

    Concrete detectors must implement ``_score``, and inherit from this class.

    Parameters
    ----------
    regressor : skpro probabilistic regressor, BaseProbaRegressor descendant
        regressor used to predict the distribution of the target
    contamination : float, optional, default=0.1
        expected proportion of outliers in the training data, in (0, 0.5].
        Determines the threshold on the outlier scores used in ``predict``.
    target : column label or int, optional, default=None
        column of ``X`` to use as target, if ``y`` is not passed.
        Column label if ``X`` is a ``pd.DataFrame``, otherwise integer position.
    cv : int, sklearn splitter, or None, optional, default=5
        how scores of the training data, and hence the threshold, are computed

        * if int or splitter, scores are computed out-of-sample, by cross-validation.
          An int is the number of folds, folds are contiguous and not shuffled.
        * if None, scores are computed on the data the regressor was fitted on.
          This is faster, but not recommended for regressors that can overfit:
          training scores are then too low, and many more than ``contamination``
          new samples are labelled as outliers.

    Attributes
    ----------
    regressor_ : clone of ``regressor``, fitted to the entire training data
    decision_scores_ : np.ndarray, shape (n_samples,)
        outlier scores of the training data, higher is more abnormal
    threshold_ : float
        samples with a score larger than this are labelled as outliers
    labels_ : np.ndarray of int, shape (n_samples,)
        labels of the training data, 1 = outlier, 0 = inlier
    """

    _tags = {
        "object_type": "outlier_detector",
        "estimator_type": "outlier_detector",
    }

    def __init__(self, regressor, contamination=0.1, target=None, cv=5):
        self.regressor = regressor
        self.contamination = contamination
        self.target = target
        self.cv = cv
        super().__init__()

    def fit(self, X, y=None):
        """Fit the regressor, and determine the threshold for outliers.

        Changes state to "fitted" = sets is_fitted flag to True.

        Parameters
        ----------
        X : pd.DataFrame, or np.ndarray, shape (n_samples, n_columns)
            training data
        y : pd.DataFrame, pd.Series, or np.ndarray, optional, default=None
            target values, rows in the same order as in ``X``.
            If None, target values are taken from ``X``, see class docstring.

        Returns
        -------
        self : reference to self
        """
        if not 0 < self.contamination <= 0.5:
            raise ValueError(
                f"contamination of {type(self).__name__} must be in (0, 0.5], "
                f"but found {self.contamination}"
            )

        # if refitting fails, the detector should not be left in a mixed state
        self._is_fitted = False

        # remember metadata, later inputs must be consistent with this
        self._y_in_fit = y is not None
        X = X if isinstance(X, pd.DataFrame) else pd.DataFrame(np.asarray(X))
        self._X_columns = X.columns
        if y is not None:
            y = pd.DataFrame(y)
            self._y_columns = y.columns

        X_inner, y_inner = self._split_X_y(X, y)

        self.regressor_ = self.regressor.clone().fit(X_inner, y_inner)

        if self.cv is None:
            scores = self._checked_score(self.regressor_, X_inner, y_inner)
        else:
            scores = self._cv_score(X_inner, y_inner)

        self.decision_scores_ = scores
        self.threshold_ = self._get_threshold(scores)
        self.labels_ = (scores > self.threshold_).astype(int)

        self._is_fitted = True
        return self

    def decision_function(self, X, y=None):
        """Compute outlier scores, higher is more abnormal.

        Parameters
        ----------
        X : pd.DataFrame, or np.ndarray, shape (n_samples, n_columns)
            data to compute scores for, same columns as in ``fit``
        y : pd.DataFrame, pd.Series, or np.ndarray, optional, default=None
            observed target values, must be passed if and only if passed in ``fit``

        Returns
        -------
        scores : np.ndarray, shape (n_samples,)
            outlier scores
        """
        self.check_is_fitted()

        if self._y_in_fit != (y is not None):
            raise ValueError(
                f"y must be passed to {type(self).__name__} if and only if it was "
                f"passed in fit, but y was {'' if self._y_in_fit else 'not '}passed "
                "in fit."
            )

        X = self._match_columns(X, self._X_columns, "X")
        if y is not None:
            y = self._match_columns(y, self._y_columns, "y")

        X_inner, y_inner = self._split_X_y(X, y)
        return self._checked_score(self.regressor_, X_inner, y_inner)

    def predict(self, X, y=None):
        """Label samples as outliers or inliers.

        Parameters
        ----------
        X : pd.DataFrame, or np.ndarray, shape (n_samples, n_columns)
            data to label, same columns as in ``fit``
        y : pd.DataFrame, pd.Series, or np.ndarray, optional, default=None
            observed target values, must be passed if and only if passed in ``fit``

        Returns
        -------
        labels : np.ndarray of int, shape (n_samples,)
            1 = outlier, 0 = inlier
        """
        scores = self.decision_function(X, y)
        return (scores > self.threshold_).astype(int)

    def _score(self, y_true, y_pred):
        """Compute outlier scores from predictive distributions.

        Parameters
        ----------
        y_true : pd.DataFrame, shape (n_samples, n_targets)
            observed target values
        y_pred : skpro BaseDistribution, same shape, index, and columns as ``y_true``
            predictive distributions

        Returns
        -------
        scores : array-like, shape (n_samples,)
            outlier scores, higher is more abnormal
        """
        raise NotImplementedError

    def _checked_score(self, regressor, X, y):
        """Predict with regressor, and compute scores, as 1D np.ndarray without nan."""
        scores = self._score(y, regressor.predict_proba(X))
        scores = np.asarray(scores, dtype=float).reshape(len(X))
        if np.isnan(scores).any():
            raise ValueError(
                f"{type(self).__name__} produced nan outlier scores. Possible reasons "
                "are missing target values, or a predictive distribution "
                "that does not support the score."
            )
        return scores

    def _cv_score(self, X, y):
        """Compute out-of-sample scores of the training data."""
        from sklearn.model_selection import check_cv

        scores = np.full(len(X), np.nan)
        for train, test in check_cv(self.cv).split(X, y):
            regressor = self.regressor.clone().fit(X.iloc[train], y.iloc[train])
            scores[test] = self._checked_score(regressor, X.iloc[test], y.iloc[test])
        if np.isnan(scores).any():
            raise ValueError(
                f"cv of {type(self).__name__} must put each sample in a test fold."
            )
        return scores

    def _get_threshold(self, scores):
        """Get threshold so that a proportion of contamination scores is above it."""
        # inverted_cdf does not interpolate, this ensures correctness if inf in scores
        q = 1 - self.contamination
        threshold = np.quantile(scores, q, method="inverted_cdf")
        # if the largest score is attained by many samples, no score is above it,
        # in this case all samples with the largest score are labelled as outliers
        if scores.min() < threshold == scores.max():
            threshold = scores[scores < threshold].max()
        return float(threshold)

    def _match_columns(self, data, columns, name):
        """Coerce data to pd.DataFrame, with the same columns as seen in fit.

        Columns are matched by label for pd.DataFrame, otherwise by position.
        """
        if isinstance(data, pd.DataFrame):
            if len(data.columns) == len(columns) and set(data.columns) == set(columns):
                return data[columns]
        else:
            data = pd.DataFrame(np.asarray(data))
            if len(data.columns) == len(columns):
                return data.set_axis(columns, axis=1)
        raise ValueError(
            f"{name} must have the same columns as in fit of {type(self).__name__}, "
            f"which are {list(columns)}, but found {list(data.columns)}"
        )

    def _split_X_y(self, X, y):
        """Split off the target from X if y is not passed, both are pd.DataFrame.

        Rows are matched by position, so indices of the inputs are discarded.
        """
        X = X.reset_index(drop=True)

        if y is not None:
            if len(X) != len(y):
                raise ValueError(
                    f"X and y must have the same number of rows, "
                    f"but found {len(X)} and {len(y)}"
                )
            return X, y.reset_index(drop=True)

        if self.target is not None:
            target = self.target
            # integer positions, possibly negative, if X in fit had no column labels
            if isinstance(self._X_columns, pd.RangeIndex):
                target = self._X_columns[target]
            y = X[[target]]
            X = X.drop(columns=[target])
        else:
            y = X
            X = X.iloc[:, :0]

        # without features, use a constant one, as regressors require some X
        if X.shape[1] == 0:
            X = pd.DataFrame({"const": np.zeros(len(y))})
        return X, y

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
        """
        from sklearn.linear_model import LinearRegression

        from skpro.regression.residual import ResidualDouble

        params1 = {"regressor": ResidualDouble(LinearRegression()), "cv": 3}
        params2 = {
            "regressor": ResidualDouble(LinearRegression()),
            "contamination": 0.2,
            "target": 0,
            "cv": None,
        }
        return [params1, params2]
