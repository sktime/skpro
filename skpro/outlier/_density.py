"""Density based outlier detector."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

__all__ = ["DensityOutlierDetector"]

from skpro.outlier.base import BaseOutlierDetector


class DensityOutlierDetector(BaseOutlierDetector):
    r"""Outlier detector using the predictive density of the observed value.

    For an observed value :math:`y`, and a predictive distribution with density
    :math:`p`, the outlier score is :math:`- \log p(y)`.
    For discrete distributions, :math:`p` is the probability mass function.

    For multiple targets, the scores are summed over targets,
    this is the log-density of the joint distribution if targets are independent.

    The score is the log-loss, so it depends on the width of the distribution:
    the same quantile has a higher score if the distribution is wider.
    For a score that only depends on the quantile, use ``QuantileOutlierDetector``.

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
    QuantileOutlierDetector, LossOutlierDetector

    Examples
    --------
    >>> import pandas as pd
    >>> from sklearn.linear_model import LinearRegression
    >>> from skpro.outlier import DensityOutlierDetector
    >>> from skpro.regression.residual import ResidualDouble
    >>>
    >>> X = pd.DataFrame({"x": range(10)})
    >>> y = pd.DataFrame({"y": [0, 1, 2, 3, 4, 5, 6, 2, 8, 9]})  # 2 is unusual
    >>> detector = DensityOutlierDetector(ResidualDouble(LinearRegression()))
    >>> detector.fit(X, y).labels_
    array([0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
    """

    _tags = {"authors": ["PraptiPatra"]}

    def _score(self, y_true, y_pred):
        """Compute outlier scores from predictive distributions."""
        if y_pred.get_tag("distr:measuretype", "mixed") == "discrete":
            log_p = y_pred.log_pmf(y_true)
        else:
            log_p = y_pred.log_pdf(y_true)
        return -log_p.to_numpy().sum(axis=1)
