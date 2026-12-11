"""Concrete performance metrics for probabilistic supervised regression."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
# adapted from sktime

import pandas as pd

from skpro.metrics.base import BaseDistrMetric


class LogLoss(BaseDistrMetric):
    r"""Logarithmic loss for distributional predictions.

    For a predictive distribution :math:`d` with pdf :math:`p_d`
    and a ground truth value :math:`y`, the logarithmic loss is
    defined as :math:`L(y, d) := -\log p_d(y)`.

    * ``evaluate`` computes the average test sample loss.
    * ``evaluate_by_index`` produces the loss sample by test data point.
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

        * if True, behaves as multivariate log-loss:
          the log-loss is computed for entire row, results one score per row
        * if False, is univariate log-loss:
          the log-loss is computed per variable marginal, results in many scores per row

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from skpro.distributions.normal import Normal
    >>> from skpro.metrics import LogLoss
    >>> rng = np.random.default_rng(42)
    >>> idx = pd.RangeIndex(20, name="obs")
    >>> cols = ["y_a", "y_b"]
    >>> mu = rng.normal(2.0, 1.0, size=(20, 2))
    >>> y_true = pd.DataFrame(
    ...     mu + rng.normal(0.0, 0.5, size=(20, 2)),
    ...     index=idx,
    ...     columns=cols,
    ... )
    >>> y_pred = Normal(mu=mu, sigma=np.ones((20, 2)), index=idx, columns=cols)
    >>> float(LogLoss().evaluate(y_true, y_pred)) >= 0.0
    True
    >>> LogLoss().evaluate_by_index(y_true, y_pred).shape
    (20, 2)
    >>> LogLoss(multioutput="raw_values").evaluate(y_true, y_pred).shape
    (1, 2)
    >>> LogLoss(multivariate=True).evaluate_by_index(y_true, y_pred).shape
    (20, 1)
    """

    _tags = {
        # CI and test flags
        # -----------------
    }

    def __init__(self, multioutput="uniform_average", multivariate=False):
        self.multivariate = multivariate
        super().__init__(multioutput=multioutput)

    def _evaluate_by_index(self, y_true, y_pred, **kwargs):
        res = -y_pred.log_pdf(y_true)
        # replace this by multivariate log_pdf once distr implements
        # i.e., pass multivariate on to log_pdf
        if self.multivariate:
            return pd.DataFrame(res.mean(axis=1), columns=["density"])
        else:
            return res

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"multivariate": True}
        return [params1, params2]
