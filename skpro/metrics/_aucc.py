"""Concrete performance metrics for probabilistic supervised regression."""

# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
# adapted from sktime

import numpy as np
import pandas as pd

from skpro.metrics.base import BaseDistrMetric


class AUCalibration(BaseDistrMetric):
    r"""Area under the calibration curve for distributional predictions.

    Computes the unsigned area between the calibration curve and the diagonal.

    The calibration curve is the cumulative curve of the sample of
    predictive cumulative distribution functions evaluated at the true values.

    Mathematically, let :math:`d_1, \dots, d_N` be the predictive distributions,
    let :math:`y_1, \dots, y_N` be the true values, and let :math:`F_i` be the
    cumulative distribution function of :math:`d_i`.

    Define the calibration sample as :math:`c_i := F_i(y_i)`, for
    :math:`i = 1, \dots, N`. For perfect predictions, the sample of :math:`c_i` will be
    uniformly distributed on [0, 1], and i.i.d. from that uniform distribution.

    Let :math:`c_{(i)}` be the :math:`i`-th order statistic of the sample of
    :math:`c_i`, i.e., the :math:`i`-th smallest value in the sample.

    The (unsigned) area under the calibration curve - or, more precisely,
    between the diagonal and the calibration curve - is defined as

    .. math:: \frac{1}{N} \sum_{i=1}^N \left| c_{(i)} - \frac{i}{N} \right|.

    * ``evaluate`` returns the unsigned area between the calibration curve
      and the diagonal, i.e., the above quantity.
    * ``evaluate_by_index`` returns, for the :math:`i`-th test sample, the value
      :math:`\left| c_i - \frac{r_i}{N} \right|`,
      where :math:`r_i` is the rank of :math:`c_i`
      in the sample of :math:`c_i`. In case of ties occupying sorted ranks
      :math:`r_{\text{lo}}, \dots, r_{\text{hi}}`, each tied row receives the
      average :math:`\frac{1}{k} \sum_{j=r_{\text{lo}}}^{r_{\text{hi}}}
      \left| c_i - \frac{j}{N} \right|` (where
      :math:`k = r_{\text{hi}} - r_{\text{lo}} + 1`), so that ties remain
      symmetric and the mean equals the ``evaluate`` formula above.
    * ``multivariate`` controls averaging over variables.

    Parameters
    ----------
    multioutput : 'uniform_average' (default), 1D array-like, or 'raw_values'
        Whether and how to aggregate metric for multivariate (multioutput) data.

        * If ``'uniform_average'`` (default),
          errors of all outputs are averaged with uniform weight.
        * If 1D array-like, errors are averaged across variables,
          with values used as averaging weights (same order).
        * If ``'raw_values'``,
          does not average across variables (outputs), per-variable errors are returned.

    multivariate : bool, optional, default=False

        * if True, behaves as multivariate metric (sum of scores):
          the metric is computed for entire row, results one score per row
        * if False, is univariate metric, per variable:
          the metric is computed per variable marginal, results in many scores per row

    Examples
    --------
    >>> from sklearn.datasets import load_diabetes
    >>> from sklearn.model_selection import train_test_split
    >>> from skpro.regression.naive import NaiveProbaRegressor
    >>> from skpro.metrics import AUCalibration
    >>> X, y = load_diabetes(return_X_y=True, as_frame=True)
    >>> X_train, X_test, y_train, y_test = train_test_split(X, y, random_state=42)
    >>> reg = NaiveProbaRegressor()
    >>> reg.fit(X_train, y_train)
    NaiveProbaRegressor()
    >>> y_pred_proba = reg.predict_proba(X_test)
    >>> auc = AUCalibration()
    >>> auc_value = auc(y_test, y_pred_proba)
    """  # noqa: E501

    def __init__(self, multioutput="uniform_average", multivariate=False):
        self.multivariate = multivariate
        super().__init__(multioutput=multioutput)

    def _evaluate_by_index(self, y_true, y_pred, **kwargs):
        cdfs = y_pred.cdf(y_true)
        out = np.full(cdfs.shape, np.nan, dtype=float)

        for col_idx in range(cdfs.shape[1]):
            col = cdfs.iloc[:, col_idx].to_numpy(dtype=float, na_value=np.nan)
            valid_idx = np.flatnonzero(~np.isnan(col))
            n = len(valid_idx)
            if n == 0:
                continue

            vals = col[valid_idx]
            order = np.argsort(vals, kind="mergesort")
            sorted_vals = vals[order]
            ranks = np.arange(1, n + 1, dtype=float) / n
            abs_err = np.abs(sorted_vals - ranks)

            # Average |c - j/N| over tied ranks (not |c - avg(j)/N|), since
            # abs is convex and |c - avg(j)/N| underestimates when c lies
            # strictly inside its tied rank interval.
            _, inverse, counts = np.unique(
                sorted_vals, return_inverse=True, return_counts=True
            )
            group_means = np.bincount(inverse, weights=abs_err) / counts
            out[valid_idx[order], col_idx] = group_means[inverse]

        res = pd.DataFrame(out, index=cdfs.index, columns=cdfs.columns)

        if self.multivariate:
            return pd.DataFrame(res.mean(axis=1), columns=["score"])
        return res

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"multivariate": True}
        return [params1, params2]
