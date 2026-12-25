# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Erlang probability distribution."""

__author__ = ["RUPESH-KUMAR01"]

import numpy as np
import pandas as pd
from scipy.special import gammainc, gammaln
from scipy.stats import erlang

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Erlang(_ScipyAdapter):
    r"""Erlang Distribution.

    Most methods wrap ``scipy.stats.erlang``.

    The Erlang Distribution is parameterized by shape :math:`k`
    and rate :math:`\lambda`, such that the pdf is

    .. math:: f(x) = \frac{x^{k-1}\exp\left(-\lambda x\right) \lambda^{k}}{(k-1)!}

    Parameters
    ----------
    rate : float or array of float (1D or 2D)
        Represents the rate parameter, which is also the inverse of the scale parameter.
    k : int or array of int (1D or 2D), optional, default = 1
        Represents the shape parameter.
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.erlang import Erlang
    >>>
    >>> d = Erlang(rate=[[1, 1], [2, 3], [4, 5]], k=2)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["RUPESH-KUMAR01"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    # documentation hooks for formula injection
    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x) = \frac{\lambda^k x^{k - 1} e^{-\lambda x}}{(k - 1)!},
        \quad x > 0

    where :math:`k` is the shape ``k``, :math:`\lambda` is the rate
    ``rate``, and :math:`(k - 1)! = \Gamma(k)`.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = k \log \lambda + (k - 1) \log x - \lambda x
        - \log \Gamma(k)
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = \frac{\gamma(k, \lambda x)}{\Gamma(k)}
        = 1 - \sum_{n=0}^{k-1} \frac{e^{-\lambda x} (\lambda x)^n}{n!},
        \quad x \geq 0

    where :math:`\gamma` is the lower incomplete gamma function.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = \frac{1}{\lambda} P^{-1}(k, p)

    where :math:`P^{-1}` is the inverse, in its second argument, of the
    regularized lower incomplete gamma function
    :math:`P(a, x) = \gamma(a, x) / \Gamma(a)`.
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \frac{k}{\lambda}
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \frac{k}{\lambda^2}
    """,
    }

    def __init__(self, rate, k=1, index=None, columns=None):
        self.rate = rate
        self.k = k

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self):
        return erlang

    def _get_scipy_param(self):
        rate = self._bc_params["rate"]
        k = self._bc_params["k"]

        return [], {"scale": 1 / rate, "a": k}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Computed analytically as
        :math:`\frac{2}{\lambda}\frac{\Gamma(k + 1/2)}{\sqrt{\pi}\Gamma(k)}`.
        """
        rate = np.asarray(self._bc_params["rate"], dtype=float)
        k = np.asarray(self._bc_params["k"], dtype=float)
        energy_arr = (
            (2.0 / rate) * np.exp(gammaln(k + 0.5) - gammaln(k)) / np.sqrt(np.pi)
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Computed analytically via regularized lower incomplete gamma functions.
        """
        rate = np.asarray(self._bc_params["rate"], dtype=float)
        k = np.asarray(self._bc_params["k"], dtype=float)
        mean = k / rate
        x_arr = np.asarray(x, dtype=float)
        pos = x_arr > 0.0
        safe_x = np.where(pos, x_arr, 0.0)
        z = rate * safe_x
        cdf_val = gammainc(k, z)
        part_cdf = gammainc(k + 1.0, z)
        inside = safe_x * (2.0 * cdf_val - 1.0) + mean * (1.0 - 2.0 * part_cdf)
        energy_arr = np.where(pos, inside, mean - x_arr)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # Array case examples
        params1 = {
            "rate": 2.0,
            "k": 3,
            "index": pd.Index([0, 1, 2]),
            "columns": pd.Index(["x", "y"]),
        }
        # Scalar case examples
        params2 = {"rate": 0.8, "k": 2}

        params3 = {"rate": 3.0, "k": 1}

        return [params1, params2, params3]
