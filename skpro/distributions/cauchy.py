# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Cauchy probability distribution."""

import pandas as pd
from scipy.stats import cauchy, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Cauchy(_ScipyAdapter):
    r"""Cauchy distribution.

    Most methods wrap ``scipy.stats.cauchy``.

    This distribution is univariate, without correlation between dimensions
    for the array-valued case.

    The Cauchy distribution is a continuous probability distribution commonly
    used in robust statistics and as a prior in Bayesian inference. It has
    heavy tails and no finite moments (mean and variance are undefined).

    The Cauchy distribution is parametrized by location :math:`\mu` and
    scale :math:`\gamma`, such that the pdf is

    .. math::

        f(x) = \frac{1}{\pi \gamma \left[1 +
                \left(\frac{x - \mu}{\gamma}\right)^2\right]}

    The location parameter :math:`\mu` is represented by ``mu``,
    and the scale parameter :math:`\gamma` by ``scale``.

    Parameters
    ----------
    mu : float or array of float (1D or 2D)
        location parameter of the Cauchy distribution
    scale : float or array of float (1D or 2D), must be positive
        scale parameter of the Cauchy distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.cauchy import Cauchy
    >>>
    >>> c = Cauchy(mu=0, scale=1)
    """

    _tags = {
        "authors": "patelchaitany",
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["pdf", "log_pdf", "cdf", "ppf"],
        "capabilities:undefined": ["mean", "var"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x) = \frac{1}{\pi \gamma \left[1 +
        \left(\frac{x - \mu}{\gamma}\right)^2\right]}

    where :math:`\mu` is ``mu`` and :math:`\gamma` is ``scale``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = -\log(\pi \gamma)
        - \log\left(1 + \left(\frac{x - \mu}{\gamma}\right)^2\right)

    where :math:`\mu` is ``mu`` and :math:`\gamma` is ``scale``.
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = \frac{1}{2} + \frac{1}{\pi}
        \arctan\left(\frac{x - \mu}{\gamma}\right)

    where :math:`\mu` is ``mu`` and :math:`\gamma` is ``scale``.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = \mu - \gamma \cot(\pi p)

    where :math:`p \in (0, 1)`, :math:`\mu` is ``mu``
    and :math:`\gamma` is ``scale``.
    """,
        #
        "mean": r"""
    The expected value is undefined.
    """,
        #
        "var": r"""
    The variance is undefined (infinite second moment).
    """,
    }

    def __init__(self, mu, scale, index=None, columns=None):
        self.mu = mu
        self.scale = scale

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return cauchy

    def _get_scipy_param(self):
        mu = self._bc_params["mu"]
        scale = self._bc_params["scale"]
        return [], {"loc": mu, "scale": scale}

    def _var(self):
        import numpy as np

        return np.inf

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {"mu": [[0, 1], [2, 3]], "scale": [[1, 2], [3, 4]]}
        params2 = {
            "mu": 0,
            "scale": 1,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        params3 = {"mu": 0, "scale": 2}
        return [params1, params2, params3]
