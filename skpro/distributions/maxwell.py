# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Maxwell probability distribution."""

__author__ = ["khushiYadav-01"]

import pandas as pd
from scipy.stats import maxwell, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Maxwell(_ScipyAdapter):
    r"""Maxwell (Maxwell-Boltzmann) distribution.

    Most methods wrap ``scipy.stats.maxwell``.

    This distribution is univariate, without correlation between dimensions
    for the array-valued case.

    The Maxwell distribution is the distribution of the length of a
    3-dimensional vector whose components are independent normal with
    mean 0 and standard deviation :math:`a`. It is supported on
    non-negative values.

    The Maxwell distribution is parametrized by a scale parameter :math:`a`,
    such that the pdf is

    .. math:: f(x) = \sqrt{\frac{2}{\pi}} \frac{x^2}{a^3}
                    \exp\left(-\frac{x^2}{2a^2}\right), x \geq 0 otherwise 0

    The scale parameter :math:`a` is represented by the parameter ``scale``.

    Parameters
    ----------
    scale : float or array of float (1D or 2D), must be positive, default=1.0
        scale parameter of the Maxwell distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.maxwell import Maxwell
    >>>
    >>> d = Maxwell(scale=[[1, 2], [3, 4]])
    >>> mean = d.mean()
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["khushiYadav-01"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm", "energy"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    # documentation hooks for formula injection
    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x; a) = \sqrt{\frac{2}{\pi}} \frac{x^2}{a^3}
        \exp\left(-\frac{x^2}{2a^2}\right), \quad x \geq 0

    where :math:`a` is ``scale``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \frac{1}{2} \log\left(\frac{2}{\pi}\right)
        + 2 \log(x) - 3 \log(a) - \frac{x^2}{2a^2}, \quad x > 0
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x; a) = \operatorname{erf}\left(\frac{x}{\sqrt{2} a}\right)
        - \sqrt{\frac{2}{\pi}} \frac{x}{a}
        \exp\left(-\frac{x^2}{2a^2}\right), \quad x \geq 0

    where :math:`\operatorname{erf}` is the error function.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p; a) = a \sqrt{2 \, P^{-1}\!\left(\tfrac{3}{2}, p\right)}

    where :math:`P^{-1}` is the inverse, in its second argument, of the
    regularized lower incomplete gamma function
    :math:`P(s, x) = \gamma(s, x) / \Gamma(s)`.
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = 2 a \sqrt{\frac{2}{\pi}}
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \frac{a^2 (3\pi - 8)}{\pi}
    """,
    }

    def __init__(self, scale=1.0, index=None, columns=None):
        self.scale = scale

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return maxwell

    def _get_scipy_param(self):
        scale = self._bc_params["scale"]
        return [], {"scale": scale}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"scale": [[1, 2], [3, 4]]}
        params2 = {
            "scale": 1.5,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"scale": 2}
        return [params1, params2, params3]
