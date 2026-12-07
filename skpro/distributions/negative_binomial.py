# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Negative binomial probability distribution."""

import pandas as pd
from numpy.typing import ArrayLike
from scipy.stats import nbinom, rv_discrete

from skpro.distributions.adapters.scipy import _ScipyAdapter


class NegativeBinomial(_ScipyAdapter):
    """Negative binomial distribution.

    Most methods wrap ``scipy.stats.nbinom``.

    Parameters
    ----------
    mu : ArrayLike
        mean of the distribution.
    alpha: ArrayLike
        dispersion of distribution.

    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions import NegativeBinomial
    >>>
    >>> distr = NegativeBinomial(mu=1.0, alpha=1.0)
    """

    _formula_docs = {
        "pmf": r"""
    For mean :math:`\mu` and dispersion :math:`\alpha`, the probability mass
    function is

    .. math::
        \mathbb{P}(X = k) = \frac{\Gamma(k + \alpha)}{k! \, \Gamma(\alpha)}
        \left(\frac{\alpha}{\alpha + \mu}\right)^{\alpha}
        \left(\frac{\mu}{\alpha + \mu}\right)^{k},
        \quad k = 0, 1, 2, \dots
    """,
        #
        "log_pmf": r"""
    For mean :math:`\mu` and dispersion :math:`\alpha`, the log-pmf is

    .. math::
        \log \mathbb{P}(X = k)
        = \log \Gamma(k + \alpha) - \log(k!) - \log \Gamma(\alpha)
        + \alpha \log\left(\frac{\alpha}{\alpha + \mu}\right)
        + k \log\left(\frac{\mu}{\alpha + \mu}\right)
    """,
        #
        "cdf": r"""
    For mean :math:`\mu` and dispersion :math:`\alpha`, the cumulative
    distribution function is

    .. math::
        F(x) = \sum_{i=0}^{\lfloor x \rfloor} \mathbb{P}(X = i)
        = I_{\alpha / (\alpha + \mu)}(\alpha, \lfloor x \rfloor + 1),
        \quad x \geq 0

    where :math:`I` is the regularized incomplete beta function.
    Further, :math:`F(x) = 0` for :math:`x < 0`.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(q) = \min\{k \in \{0, 1, 2, \dots\} : F(k) \geq q\}
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \mu
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \mu + \frac{\mu^2}{\alpha}
    """,
    }

    _tags = {
        # packaging info
        # --------------
        "authors": ["tingiskhan"],
        # estimator tags
        # --------------
        "capabilities:approx": ["energy"],
        "capabilities:exact": ["mean", "var", "pmf", "log_pmf", "cdf", "ppf"],
        "distr:measuretype": "discrete",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, mu: ArrayLike, alpha: ArrayLike, index=None, columns=None):
        self.mu = mu
        self.alpha = alpha

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_discrete:
        return nbinom

    def _get_scipy_param(self) -> dict:
        mu = self._bc_params["mu"]
        alpha = self._bc_params["alpha"]

        n = alpha
        p = alpha / (alpha + mu)

        return [n, p], {}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {"mu": [[1, 1], [2, 3], [4, 5]], "alpha": 2.0}
        params2 = {
            "mu": 1.0,
            "alpha": 2.0,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        return [params1, params2]
