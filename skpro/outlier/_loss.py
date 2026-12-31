"""Loss based outlier detector."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

__all__ = ["LossOutlierDetector"]

from skpro.outlier.base import BaseOutlierDetector


class LossOutlierDetector(BaseOutlierDetector):
    r"""Outlier detector using the predictive loss of the observed value.

    For an observed value :math:`y`, and a predictive distribution :math:`d`,
    the outlier score is :math:`L(y, d)`, for a loss :math:`L` that can be chosen
    from the ``skpro`` metrics for distribution predictions.

    For multiple targets, the scores are averaged over targets.

    With ``metric=LogLoss()``, this is the same as ``DensityOutlierDetector``
    for a single target and a continuous distribution.

    Parameters
    ----------
    regressor : skpro probabilistic regressor, BaseProbaRegressor descendant
        regressor used to predict the distribution of the target
    metric : skpro metric for distribution predictions, optional, default=CRPS()
        metric used as loss, must be a ``BaseDistrMetric`` descendant,
        e.g., ``CRPS``, ``LogLoss``, ``SquaredDistrLoss``.
        Metrics that compare samples with each other are not supported,
        i.e., ``AUCalibration`` and ``ConcordanceHarrell``.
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
    DensityOutlierDetector, QuantileOutlierDetector

    Examples
    --------
    >>> import pandas as pd
    >>> from sklearn.linear_model import LinearRegression
    >>> from skpro.metrics import CRPS
    >>> from skpro.outlier import LossOutlierDetector
    >>> from skpro.regression.residual import ResidualDouble
    >>>
    >>> X = pd.DataFrame({"x": range(10)})
    >>> y = pd.DataFrame({"y": [0, 1, 2, 3, 4, 5, 6, 2, 8, 9]})  # 2 is unusual
    >>> detector = LossOutlierDetector(ResidualDouble(LinearRegression()), CRPS())
    >>> detector.fit(X, y).labels_
    array([0, 0, 0, 0, 0, 0, 0, 1, 0, 0])
    """

    _tags = {"authors": ["PraptiPatra"]}

    def __init__(self, regressor, metric=None, contamination=0.1, target=None, cv=5):
        self.metric = metric
        super().__init__(
            regressor=regressor, contamination=contamination, target=target, cv=cv
        )

    def _score(self, y_true, y_pred):
        """Compute outlier scores from predictive distributions."""
        from skpro.metrics import CRPS, AUCalibration, ConcordanceHarrell
        from skpro.metrics.base import BaseDistrMetric

        metric = CRPS() if self.metric is None else self.metric
        if not isinstance(metric, BaseDistrMetric):
            raise TypeError(
                "metric of LossOutlierDetector must be a metric for distribution "
                f"predictions, a BaseDistrMetric, but found type {type(metric)}"
            )
        # these compare samples with each other, so they are not a loss per sample
        if isinstance(metric, (AUCalibration, ConcordanceHarrell)):
            raise TypeError(
                "metric of LossOutlierDetector must evaluate each sample on its own, "
                f"but {type(metric).__name__} depends on the other samples"
            )

        loss = metric.evaluate_by_index(y_true, y_pred)
        loss = loss.to_numpy().reshape(len(y_true), -1).mean(axis=1)
        return loss if metric.get_tag("lower_is_better") else -loss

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
        from skpro.metrics import LogLoss

        params1, params2 = super().get_test_params(parameter_set)
        params2["metric"] = LogLoss()
        return [params1, params2]
