# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Log-logistic aka Fisk probability distribution."""

import pandas as pd
from scipy.stats import fisk, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Fisk(_ScipyAdapter):
    r"""Fisk distribution, aka log-logistic distribution.

    Most methods wrap ``scipy.stats.fisk``.

    The Fisk distribution is parametrized by a scale parameter :math:`\alpha`
    and a shape parameter :math:`\beta`, such that the cumulative distribution
    function (CDF) is given by:

    .. math:: F(x) = 1 - \left(1 + \frac{x}{\alpha}\right)^{-\beta}\right)^{-1}

    Parameters
    ----------
    alpha : float or array of float (1D or 2D), must be positive
        scale parameter of the distribution
    beta : float or array of float (1D or 2D), must be positive
        shape parameter of the distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.fisk import Fisk
    >>>
    >>> d = Fisk(beta=[[1, 1], [2, 3], [4, 5]], alpha=2)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["fkiraly", "malikrafsan"],
        # estimator tags
        # --------------
        "capabilities:approx": ["energy", "pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x; \alpha, \beta) = \frac{(\beta / \alpha) (x / \alpha)^{\beta - 1}}
        {\left(1 + (x / \alpha)^{\beta}\right)^2}, \quad x \ge 0
    """,
        "log_pdf": r"""
    The log probability density function is given by:

    .. math::
        \log f(x; \alpha, \beta) = \log(\beta) - \log(\alpha)
        + (\beta - 1)\log\left(\frac{x}{\alpha}\right)
        - 2\log\left(1 + \left(\frac{x}{\alpha}\right)^{\beta}\right),
        \quad x > 0
    """,
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x; \alpha, \beta) = \frac{1}{1 + (x / \alpha)^{-\beta}}, \quad x \ge 0
    """,
        "ppf": r"""
    The quantile function (inverse CDF) is given by:

    .. math::
        F^{-1}(p; \alpha, \beta) = \alpha \left(\frac{p}{1 - p}\right)^{1/\beta},
        \quad p \in [0, 1)
    """,
        "mean": r"""
    The expected value is given by (for :math:`\beta > 1`):

    .. math::
        \mathbb{E}[X] = \frac{\alpha \pi / \beta}{\sin(\pi / \beta)}
    """,
        "var": r"""
    The variance is given by (for :math:`\beta > 2`):

    .. math::
        \mathrm{Var}(X) = \alpha^2 \left(
            \frac{2\pi / \beta}{\sin(2\pi / \beta)}
            - \left(\frac{\pi / \beta}{\sin(\pi / \beta)}\right)^2
        \right)
    """,
    }

    def __init__(self, alpha=1, beta=1, index=None, columns=None):
        self.alpha = alpha
        self.beta = beta

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return fisk

    def _get_scipy_param(self):
        alpha = self._bc_params["alpha"]
        beta = self._bc_params["beta"]

        return [], {"c": beta, "scale": alpha}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"alpha": [[1, 1], [2, 3], [4, 5]], "beta": 3}
        params2 = {
            "alpha": 2,
            "beta": 3,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"alpha": 1.5, "beta": 2.1}

        return [params1, params2, params3]
