# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Weibull probability distribution."""

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import gamma
from scipy.stats import rv_continuous, weibull_min

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Weibull(_ScipyAdapter):
    r"""Weibull distribution.

    Most methods wrap ``scipy.stats.weibull_min``.

    The Weibull distribution is parametrized by scale parameter :math:`\lambda`,
    and shape parameter :math:`k`, such that the cdf is given by:

    .. math:: F(x) = 1 - \exp\left(-\left(\frac{x}{\lambda}\right)^k\right)

    The scale parameter :math:`\lambda` is represented by the parameter ``scale``,
    and the shape parameter :math:`k` by the parameter ``k``.

    Parameters
    ----------
    scale : float or array of float (1D or 2D), must be positive
        scale parameter of the distribution
    k : float or array of float (1D or 2D), must be positive
        shape parameter of the distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.weibull import Weibull
    >>>
    >>> w = Weibull(scale=[[1, 1], [2, 3], [4, 5]], k=1)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["malikrafsan"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": [
            "mean",
            "var",
            "pdf",
            "log_pdf",
            "cdf",
            "ppf",
            "energy",
        ],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    # documentation hooks for formula injection
    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x) = \frac{k}{\lambda} \left(\frac{x}{\lambda}\right)^{k - 1}
        \exp\left(-\left(\frac{x}{\lambda}\right)^k\right), \quad x \ge 0
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \log(k) - \log(\lambda)
        + (k - 1) \log\left(\frac{x}{\lambda}\right)
        - \left(\frac{x}{\lambda}\right)^k, \quad x \ge 0
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = 1 - \exp\left(-\left(\frac{x}{\lambda}\right)^k\right), \quad x \ge 0
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p; \lambda, k) = \lambda \left(-\log(1 - p)\right)^{1/k}
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \lambda \Gamma\left(1 + \frac{1}{k}\right)
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \lambda^2 \left[\Gamma\left(1 + \frac{2}{k}\right)
        - \Gamma\left(1 + \frac{1}{k}\right)^2\right]
    """,
        #
        "energy": r"""
    The self-energy is:

    .. math::
        \mathbb{E}[|X - Y|] = 2 \lambda \Gamma\left(1 + \frac{1}{k}\right)
        \left(1 - 2^{-1/k}\right)
    """,
    }

    def __init__(self, scale, k, index=None, columns=None):
        self.scale = scale
        self.k = k

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return weibull_min

    def _get_scipy_param(self):
        scale = self._bc_params["scale"]
        k = self._bc_params["k"]

        return [], {"c": k, "scale": scale}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Deterministic quadrature: \mathbb{E}|X-Y| = 2 \int_0^\infty F(t)(1-F(t)) dt.
        """
        k = self._bc_params["k"]
        scale = self._bc_params["scale"]

        def self_energy_cell(kk, ss):
            cdf = lambda t: (  # noqa: E731
                (1 - np.exp(-((t / ss) ** kk))) if t >= 0 else 0
            )
            integral, _ = quad(lambda t: cdf(t) * (1 - cdf(t)), 0, np.inf, limit=200)
            return 2 * integral

        vec_energy = np.vectorize(self_energy_cell)
        energy_arr = vec_energy(k, scale)
        if np.ndim(energy_arr) > 1:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Uses \mathbb{E}|X - x| = \mathbb{E}[X] - x + 2 \int_0^{x} F(t) dt.
        """
        k = self._bc_params["k"]
        scale = self._bc_params["scale"]
        mean = scale * gamma(1 + 1 / k)

        def energy_cell(kk, ss, mm, xi):
            if xi <= 0:
                return mm - xi

            cdf = lambda t: (  # noqa: E731
                (1 - np.exp(-((t / ss) ** kk))) if t >= 0 else 0
            )
            integral, _ = quad(cdf, 0, xi, limit=200)
            return mm - xi + 2 * integral

        vec_energy = np.vectorize(energy_cell)
        energy_arr = vec_energy(k, scale, mean, x)
        if np.ndim(energy_arr) > 1:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"scale": [[1, 1], [2, 3], [4, 5]], "k": 1}
        params2 = {
            "scale": 1,
            "k": 1,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"scale": 2, "k": 3}

        return [params1, params2, params3]
