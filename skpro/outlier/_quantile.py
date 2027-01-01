"""Quantile based outlier detector."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

__all__ = ["QuantileOutlierDetector"]

import numpy as np

from skpro.outlier.base import BaseOutlierDetector


class QuantileOutlierDetector(BaseOutlierDetector):
    r"""Outlier detector using the extremity of the predictive quantile.

    For an observed value :math:`y`, and a predictive distribution with cumulative
    distribution function :math:`F`, the outlier score is :math:`|2 F(y) - 1|`.

    The score is between 0, if :math:`y` is the predictive median, and 1.
    It is the coverage of the smallest central prediction interval which contains
    :math:`y`, e.g., a score of 0.9 is on the boundary of the 90% interval.

    For discrete distributions, :math:`F(y)` is replaced by
    :math:`P(Y < y) + P(Y = y) / 2`, so both tails are treated in the same way.

    For multiple targets, the score is the largest score over targets.

    The score can not distinguish values that are all outside of the numerical support
    of the predictive distribution, these have score 1. To rank such values,
    use ``DensityOutlierDetector`` or ``LossOutlierDetector``.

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
        If neither ``y`` nor ``target`` are passed, all columns of ``X`` are targets,
        and the regressor is fitted without features.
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

    See Also
    --------
    DensityOutlierDetector, LossOutlierDetector

    Examples
    --------
    >>> import pandas as pd
    >>> from sklearn.linear_model import LinearRegression
    >>> from skpro.outlier import QuantileOutlierDetector
    >>> from skpro.regression.residual import ResidualDouble
    >>>
    >>> X = pd.DataFrame({"x": range(10)})
    >>> y = pd.DataFrame({"y": [0, 1, 2, 3, 4, 5, 6, 2, 8, 9]})  # 2 is unusual
    >>> detector = QuantileOutlierDetector(ResidualDouble(LinearRegression()))
    >>> detector.fit(X, y).labels_
    array([0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
    """

    _tags = {"authors": ["PraptiPatra"]}

    def _score(self, y_true, y_pred):
        """Compute outlier scores from predictive distributions."""
        cdf = y_pred.cdf(y_true).to_numpy()
        if y_pred.get_tag("distr:measuretype", "mixed") == "discrete":
            cdf = cdf - y_pred.pmf(y_true).to_numpy() / 2
        return np.abs(2 * cdf - 1).max(axis=1)
