# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Binomial probability distribution."""

import numpy as np
import pandas as pd
from scipy.stats import binom, rv_discrete

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Binomial(_ScipyAdapter):
    r"""Binomial distribution.

    Most methods wrap ``scipy.stats.binom``.
    The Binomial distribution is parameterized by the number of trials :math:`n`
    and the probability of success :math:`p`,
    such that the probability mass function (PMF) is given by:

    .. math:: P(X = k) = \binom{n}{k} p^k (1-p)^{n-k}

    Parameters
    ----------
    n : int or array of int (1D or 2D), must be non-negative
    p : float or array of float (1D or 2D), must be in [0, 1]
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.binomial import Binomial
    >>>
    >>> d = Binomial(n=[[10, 10], [20, 30], [40, 50]], p=0.5)
    """

    _formula_docs = {
        "pmf": r"""
    For :math:`n` trials and success probability :math:`p`, the probability mass
    function is

    .. math::
        \mathbb{P}(X = k) = \binom{n}{k} p^k (1 - p)^{n - k},
        \quad k = 0, 1, \dots, n
    """,
        #
        "log_pmf": r"""
    For :math:`n` trials and success probability :math:`p`, the log-pmf is

    .. math::
        \log \mathbb{P}(X = k)
        = \log \Gamma(n + 1) - \log \Gamma(k + 1) - \log \Gamma(n - k + 1)
        + k \log(p) + (n - k) \log(1 - p)
    """,
        #
        "cdf": r"""
    For :math:`n` trials and success probability :math:`p`, the cumulative
    distribution function is

    .. math::
        F(x) = \sum_{i=0}^{\lfloor x \rfloor} \binom{n}{i} p^i (1 - p)^{n - i}
        = I_{1 - p}(n - \lfloor x \rfloor, \lfloor x \rfloor + 1),
        \quad 0 \leq x < n

    where :math:`I` is the regularized incomplete beta function.
    Further, :math:`F(x) = 0` for :math:`x < 0` and :math:`F(x) = 1` for
    :math:`x \geq n`.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(q) = \min\{k \in \{0, 1, \dots, n\} : F(k) \geq q\}
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = n p
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = n p (1 - p)
    """,
    }

    _tags = {
        # packaging info
        # --------------
        "authors": ["meraldoantonio"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pmf"],
        "capabilities:exact": ["mean", "var", "pmf", "log_pmf", "cdf", "ppf", "energy"],
        "distr:measuretype": "discrete",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, n, p, index=None, columns=None):
        self.n = n
        self.p = p

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_discrete:
        return binom

    def _get_scipy_param(self):
        n = self._bc_params["n"]
        p = self._bc_params["p"]

        return [], {"n": n, "p": p}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        For Binomial(n, p),
        :math:`\mathbb{E}[|X - Y|] = 2 \sum_{k=0}^{n-1} F(k)(1 - F(k))`.
        """
        n = np.asarray(self._bc_params["n"], dtype=int)
        p = np.asarray(self._bc_params["p"], dtype=float)
        flat_out = np.empty(n.size, dtype=float)
        for i, (ni, pi) in enumerate(zip(n.flat, p.flat, strict=True)):
            if ni <= 0:
                flat_out[i] = 0.0
            else:
                k = np.arange(ni)
                flat_out[i] = 2.0 * np.sum(binom.cdf(k, ni, pi) * binom.sf(k, ni, pi))
        energy_arr = flat_out.reshape(n.shape)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        For Binomial(n, p) and :math:`m = \lfloor x \rfloor`,
        :math:`\mathbb{E}[|X - x|] = x(2 F(m) - 1) + np - 2 np F_{n-1, p}(m - 1)`.
        """
        n = np.asarray(self._bc_params["n"], dtype=int)
        p = np.asarray(self._bc_params["p"], dtype=float)
        x_arr = np.asarray(x, dtype=float)
        m = np.floor(x_arr)
        cdf_x = binom.cdf(m, n, p)
        partial_mean = np.where(
            n > 0, n * p * binom.cdf(m - 1, np.maximum(n - 1, 0), p), 0.0
        )
        energy_arr = x_arr * (2.0 * cdf_x - 1.0) + n * p - 2.0 * partial_mean
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"n": [[10, 10], [20, 30], [40, 50]], "p": 0.5}
        params2 = {
            "n": 10,
            "p": 0.5,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"n": 15, "p": 0.7}

        return [params1, params2, params3]
