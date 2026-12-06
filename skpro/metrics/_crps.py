"""Concrete performance metrics for probabilistic supervised regression."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
# adapted from sktime

from skpro.metrics.base import BaseDistrMetric


class CRPS(BaseDistrMetric):
    r"""Continuous rank probability score for distributional predictions.

    Also known as:

    * integrated squared loss (ISL)
    * integrated Brier loss (IBL)
    * energy loss

    For a predictive distribution :math:`d` and a ground truth value :math:`y`,
    the CRPS is defined as
    :math:`L(y, d) := \mathbb{E}_{Y \sim d}|Y-y| - \frac{1}{2} \mathbb{E}_{X,Y \sim d}|X-Y|`.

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

        * if True, behaves as multivariate CRPS:
          the score is computed for entire row, results one score per row
        * if False, is univariate CRPS:
          the score is computed per variable marginal, results in many scores per row

    Examples
    --------
    >>> import numpy as np
    >>> import pandas as pd
    >>> from skpro.distributions.normal import Normal
    >>> from skpro.metrics import CRPS
    >>> rng = np.random.default_rng(42)
    >>> index = pd.RangeIndex(start=0, stop=20, name="obs")
    >>> columns = ["target_a", "target_b"]
    >>> true_loc = rng.normal(loc=5.0, scale=2.0, size=(20, 2))
    >>> y_true = pd.DataFrame(
    ...     true_loc + rng.normal(0.0, 0.3, size=(20, 2)),
    ...     index=index,
    ...     columns=columns,
    ... )
    >>> y_pred = Normal(
    ...     loc=true_loc,
    ...     scale=np.full((20, 2), 0.8),
    ...     index=index,
    ...     columns=columns,
    ... )
    >>> crps = CRPS()
    >>> mean_score = float(crps.evaluate(y_true, y_pred))
    >>> round(mean_score, 4) > 0.0
    True
    >>> by_index = crps.evaluate_by_index(y_true, y_pred)
    >>> by_index.shape
    (20, 2)
    >>> per_col = CRPS(multioutput="raw_values").evaluate(y_true, y_pred)
    >>> per_col.shape
    (2,)
    >>> mv_by_index = CRPS(multivariate=True).evaluate_by_index(y_true, y_pred)
    >>> mv_by_index.shape
    (20, 1)
    """
  # noqa: E501

    _tags = {
        # CI and test flags
        # -----------------
    }

    def __init__(self, multioutput="uniform_average", multivariate=False):
        self.multivariate = multivariate
        super().__init__(multioutput=multioutput)

    def _evaluate_by_index(self, y_true, y_pred, **kwargs):
        # CRPS(d, y) = E_X,Y as d [abs(Y-y) - 0.5 abs(X-Y)]
        return y_pred.energy(y_true) - y_pred.energy() / 2

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Retrieve test parameters."""
        params1 = {}
        params2 = {"multivariate": True}
        return [params1, params2]
