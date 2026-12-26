# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Log-uniform probability distribution."""

__author__ = ["S-Shipra"]

import pandas as pd
from scipy.stats import loguniform, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class LogUniform(_ScipyAdapter):
    r"""Log-uniform (reciprocal) distribution.

    Most methods wrap ``scipy.stats.loguniform``.

    This distribution is univariate, without correlation between dimensions
    for the array-valued case.

    A random variable is log-uniform if its logarithm is uniformly
    distributed. It is supported on the interval from ``low`` to ``high``.

    The pdf, with :math:`a` = ``low`` and :math:`b` = ``high``, is

    .. math:: f(x) = \frac{1}{x \ln(b / a)}, \quad a \leq x \leq b

    and 0 otherwise.

    Parameters
    ----------
    low : float or array of float (1D or 2D), must be positive, default=1.0
        lower bound of the support
    high : float or array of float (1D or 2D), must exceed low, default=10.0
        upper bound of the support
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.loguniform import LogUniform
    >>>
    >>> d = LogUniform(low=[[1, 2], [3, 4]], high=10)
    >>> mean = d.mean()
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["S-Shipra"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm", "energy"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, low=1.0, high=10.0, index=None, columns=None):
        self.low = low
        self.high = high

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return loguniform

    def _get_scipy_param(self):
        low = self._bc_params["low"]
        high = self._bc_params["high"]
        return [], {"a": low, "b": high}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"low": [[1, 2], [3, 4]], "high": 10}
        params2 = {
            "low": 0.5,
            "high": 2.0,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"low": 0.1, "high": 5}
        return [params1, params2, params3]
