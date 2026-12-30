# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Half-Normal probability distribution."""

import pandas as pd
from scipy.stats import halfnorm, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class HalfNormal(_ScipyAdapter):
    r"""Half-Normal distribution.

    Most methods wrap ``scipy.stats.halfnorm``.

    This distribution is univariate, without correlation between dimensions
    for the array-valued case.

    The distribution is `cut off` at :math:`\( x = 0 \)`. There is no mass assigned to
    negative values; they are entirely excluded from the distribution.

    The half-normal distribution is parametrized by the standard deviation
    :math:`\sigma`, such that the pdf is

    .. math:: f(x) = \frac{\sqrt{2}}{\sigma \sqrt{\pi}}
                    \exp\left(-\frac{x^2}{2\sigma^2}\right), x>0 otherwise 0

    The standard deviation :math:`\sigma` is represented by the parameter ``sigma``.

    Parameters
    ----------
    sigma : float or array of float (1D or 2D), must be positive
        standard deviation of the half-normal distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.halfnormal import HalfNormal
    >>>
    >>> hn = HalfNormal(sigma=1)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["SaiRevanth25"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x; \sigma) = \frac{\sqrt{2}}{\sigma \sqrt{\pi}}
        \exp\left(-\frac{x^2}{2\sigma^2}\right), \quad x \geq 0

    and :math:`f(x; \sigma) = 0` for :math:`x < 0`,
    where :math:`\sigma` is ``sigma``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \frac{1}{2} \log\left(\frac{2}{\pi}\right) - \log(\sigma)
        - \frac{x^2}{2\sigma^2}, \quad x \geq 0

    where :math:`\sigma` is ``sigma``.
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x; \sigma) = \operatorname{erf}\left(\frac{x}{\sigma\sqrt{2}}\right),
        \quad x \geq 0

    and :math:`F(x; \sigma) = 0` for :math:`x < 0`,
    where :math:`\sigma` is ``sigma`` and :math:`\operatorname{erf}` is the
    error function.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p; \sigma) = \sigma \sqrt{2} \operatorname{erf}^{-1}(p)

    where :math:`p \in [0, 1)`, :math:`\sigma` is ``sigma``
    and :math:`\operatorname{erf}^{-1}` is the inverse error function.
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \sigma \sqrt{\frac{2}{\pi}}

    where :math:`\sigma` is ``sigma``.
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \sigma^2 \left(1 - \frac{2}{\pi}\right)

    where :math:`\sigma` is ``sigma``.
    """,
    }

    def __init__(self, sigma, index=None, columns=None):
        self.sigma = sigma

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return halfnorm

    def _get_scipy_param(self):
        sigma = self._bc_params["sigma"]
        return [], {"scale": sigma}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"sigma": [[1, 2], [3, 4]]}
        params2 = {
            "sigma": 1,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"sigma": 2}
        return [params1, params2, params3]
