# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Generalized Extreme Value probability distribution."""

import numpy as np
import pandas as pd
from scipy.stats import genextreme, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class GeneralizedExtremeValue(_ScipyAdapter):
    r"""Generalized Extreme Value (GEV) distribution.

    Most methods wrap ``scipy.stats.genextreme``.

    The GEV distribution is the limit distribution of normalized block maxima,
    and is parametrized by a location :math:`\mu`, a scale :math:`\sigma > 0`,
    and a shape :math:`\xi`, such that the cumulative distribution function is

    .. math:: F(x) = \exp\left(-t(x)\right), \quad
        t(x) = \left(1 + \xi \frac{x - \mu}{\sigma}\right)^{-1/\xi}

    for :math:`\xi \neq 0`, and :math:`t(x) = \exp(-(x - \mu)/\sigma)` for
    :math:`\xi = 0`, on the support where :math:`1 + \xi (x - \mu)/\sigma > 0`.

    The shape :math:`\xi` determines the tail behaviour:

    * :math:`\xi > 0` is the heavy-tailed Frechet case, bounded below,
    * :math:`\xi = 0` is the Gumbel case, unbounded,
    * :math:`\xi < 0` is the reversed Weibull case, bounded above.

    The parametrization follows the usual convention in extreme value statistics,
    e.g., Coles (2001), and the R packages ``evd`` and ``extRemes``.
    Note that ``scipy.stats.genextreme`` uses the shape parameter
    :math:`c = -\xi`, i.e., the opposite sign.

    The location :math:`\mu` is represented by the parameter ``mu``,
    the scale :math:`\sigma` by the parameter ``sigma``,
    and the shape :math:`\xi` by the parameter ``xi``.

    Parameters
    ----------
    mu : float or array of float (1D or 2D), default=0.0
        location parameter of the distribution
    sigma : float or array of float (1D or 2D), must be positive, default=1.0
        scale parameter of the distribution
    xi : float or array of float (1D or 2D), default=0.0
        shape parameter of the distribution, in the extreme value statistics
        convention, i.e., ``xi > 0`` is heavy-tailed
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    References
    ----------
    .. [1] Coles, S. (2001). An Introduction to Statistical Modeling of Extreme
       Values. Springer Series in Statistics. Springer, London.

    Examples
    --------
    >>> from skpro.distributions.gen_extreme import GeneralizedExtremeValue
    >>>
    >>> d = GeneralizedExtremeValue(mu=[[1, 1], [2, 3], [4, 5]], sigma=2, xi=0.1)
    >>> return_level_100 = d.ppf(0.99)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["PraptiPatra"],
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
        f(x) = \frac{1}{\sigma} \, t(x)^{\xi + 1} \exp\left(-t(x)\right)

    on the support, and zero otherwise, where
    :math:`t(x) = \left(1 + \xi (x - \mu)/\sigma\right)^{-1/\xi}`
    for :math:`\xi \neq 0`, :math:`t(x) = \exp(-(x - \mu)/\sigma)` for
    :math:`\xi = 0`, and :math:`\mu` is ``mu``, :math:`\sigma` is ``sigma``,
    :math:`\xi` is ``xi``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = -\log(\sigma) + (\xi + 1) \log t(x) - t(x)

    on the support, and :math:`-\infty` otherwise, where :math:`t(x)` is
    as in the density.
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = \exp\left(-t(x)\right)

    where :math:`t(x)` is as in the density.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = \begin{cases}
        \mu + \frac{\sigma}{\xi}\left((-\log p)^{-\xi} - 1\right)
        & \xi \neq 0 \\
        \mu - \sigma \log(-\log p) & \xi = 0
        \end{cases}

    For :math:`p = 1 - 1/T`, this is the :math:`T`-block return level.
    """,
        #
        "mean": r"""
    The mean is given by:

    .. math::
        \mathbb{E}[X] = \begin{cases}
        \mu + \sigma \frac{\Gamma(1 - \xi) - 1}{\xi}
        & \xi < 1, \xi \neq 0 \\
        \mu + \sigma \gamma & \xi = 0 \\
        \infty & \xi \geq 1
        \end{cases}

    where :math:`\gamma` is the Euler-Mascheroni constant.
    """,
        #
        "var": r"""
    The variance is given by:

    .. math::
        \mathrm{Var}[X] = \begin{cases}
        \sigma^2 \frac{\Gamma(1 - 2\xi) - \Gamma(1 - \xi)^2}{\xi^2}
        & \xi < 1/2, \xi \neq 0 \\
        \sigma^2 \frac{\pi^2}{6} & \xi = 0 \\
        \infty & \xi \geq 1/2
        \end{cases}
    """,
    }

    def __init__(self, mu=0.0, sigma=1.0, xi=0.0, index=None, columns=None):
        self.mu = mu
        self.sigma = sigma
        self.xi = xi

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return genextreme

    def _get_scipy_param(self):
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]
        # cast to float before negation, since negation of unsigned integer
        # arrays wraps around instead of flipping the sign
        xi = np.asarray(self._bc_params["xi"], dtype=float)

        # scipy uses the opposite sign convention for the shape parameter
        return [-xi], {"loc": mu, "scale": sigma}

    def _mean(self):
        """Return expected value of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            expected value of distribution (entry-wise)
        """
        xi = self._bc_params["xi"]
        mean = super()._mean()
        # scipy returns nan instead of inf for part of the range xi >= 1
        return np.where(xi >= 1, np.inf, mean)

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            variance of the distribution (entry-wise)
        """
        xi = self._bc_params["xi"]
        var = super()._var()
        # scipy returns nan instead of inf for part of the range xi >= 1/2
        return np.where(xi >= 0.5, np.inf, var)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples, all three tail types
        params1 = {
            "mu": [[1, 1], [2, 3], [4, 5]],
            "sigma": 2,
            "xi": [-0.3, 0.2],
        }
        params2 = {
            "mu": 0,
            "sigma": [[1, 2], [3, 4], [1, 1]],
            "xi": 0,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"mu": 1.5, "sigma": 2.1, "xi": 0.25}
        params4 = {"mu": -1.0, "sigma": 0.5, "xi": -0.5}

        return [params1, params2, params3, params4]
