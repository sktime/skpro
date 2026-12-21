# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Geometric probability distribution."""

import numpy as np
import pandas as pd
from scipy.stats import geom, rv_discrete

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Geometric(_ScipyAdapter):
    r"""Geometric Distribution.

    Most methods wrap ``scipy.stats.geom``.

    The Geometric distribution is parameterized by the probability of
    success :math:`p` in a given trial
    such that the probability mass function (PMF) is given by:

    .. math:: P(X = k) = p(1 - p)^{k - 1} \quad \text{where} \quad k = 1, 2, 3, \ldots

    Parameters
    ----------
    p : float or array of float (1D or 2D), must be in (0, 1]
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.geometric import Geometric
    >>> d = Geometric(p=0.5)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["aryabhatta-dey"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pmf"],
        "capabilities:exact": ["mean", "var", "pmf", "log_pmf", "cdf", "ppf", "energy"],
        "distr:measuretype": "discrete",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    # documentation hooks for formula injection
    _formula_docs = {
        "pmf": r"""
    The probability mass function is given by:

    .. math::
        P(X = k) = p(1 - p)^{k - 1}, \quad k = 1, 2, 3, \ldots
    """,
        #
        "log_pmf": r"""
    The log-probability mass function is given by:

    .. math::
        \log P(X = k) = \log p + (k - 1) \log(1 - p)
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(k) = 1 - (1 - p)^k, \quad k = 1, 2, 3, \ldots
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(q; p) = \left\lceil \frac{\log(1 - q)}{\log(1 - p)} \right\rceil
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \frac{1}{p}
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \frac{1 - p}{p^2}
    """,
    }

    def __init__(self, p, index=None, columns=None):
        self.p = p

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_discrete:
        return geom

    def _get_scipy_param(self):
        p = self._bc_params["p"]

        return [], {"p": p}

    def _energy_self(self):
        r"""Compute self-energy for the Geometric distribution.

        For independent geometric random variables X and Y,
        E|X-Y| = 2 E[X] - 2 E[min(X,Y)].

        Since min(X,Y) is geometric with success probability
        p(2-p), this simplifies to 2(1-p)/(p(2-p)).
        """
        p = np.asarray(self._bc_params["p"], dtype=float)
        energy = 2 * (1 - p) / (p * (2 - p))

        if np.ndim(energy) > 1:
            energy = energy.sum(axis=1)

        return energy

    def _energy_x(self, x):
        r"""Compute expected absolute distance from x.

        For x >= 1, let n = floor(x) and q = 1-p.
        Splitting the expectation at n gives

        E|X-x| = x - 1/p + 2 q**n (1/p - (x-n)).

        For x < 1, the expectation simplifies to 1/p - x.
        """
        p = np.asarray(self._bc_params["p"], dtype=float)
        x = np.asarray(x, dtype=float)

        z = np.where(np.isfinite(x), np.maximum(x, 1.0), 1.0)
        n = np.floor(z)

        # Evaluate (1-p)**n accurately for small p.
        # At p=1, log1p(-p) is -inf and the tail is zero.
        with np.errstate(divide="ignore"):
            tail = np.exp(n * np.log1p(-p))

        energy = np.abs(x - 1.0) + (2 * tail * (1 - p * (z - n)) - (1 - p)) / p

        if np.ndim(energy) > 1:
            energy = energy.sum(axis=1)

        return energy

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"p": [0.2, 0.5, 0.8]}
        params2 = {
            "p": 0.4,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }

        # scalar case examples
        params3 = {"p": 0.7}

        return [params1, params2, params3]
