# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Exponential probability distribution."""

import numpy as np
import pandas as pd
from scipy.stats import expon, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Exponential(_ScipyAdapter):
    r"""Exponential Distribution.

    Most methods wrap ``scipy.stats.expon``.

    The Exponential distribution is parametrized by mean :math:`\mu` and
    scale :math:`b`, such that the pdf is

    .. math:: f(x) = \lambda*\exp\left(-\lambda*x\right)

    The rate :math:`\lambda` is represented by the parameter ``rate``,

    Parameters
    ----------
    rate : float or array of float (1D or 2D)
        rate of the distribution
        rate = 1/scale
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.exponential import Exponential
    >>> d = Exponential(rate=2)
    """

    _pdf_formula_doc = r"""
    For rate :math:`\lambda`, the probability density function is

    .. math::
        f(x) = \lambda e^{-\lambda x}, \quad x \ge 0
    """

    _log_pdf_formula_doc = r"""
    For rate :math:`\lambda`, the log-density is

    .. math::
        \log f(x) = \log(\lambda) - \lambda x, \quad x \ge 0
    """

    _cdf_formula_doc = r"""
    For rate :math:`\lambda`, the cumulative distribution function is

    .. math::
        F(x) = 1 - e^{-\lambda x}, \quad x \ge 0
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["ShreeshaM07"],
        # estimator tags
        # --------------
        "capabilities:approx": ["ppf", "pdfnorm"],
        "capabilities:exact": [
            "mean",
            "var",
            "pdf",
            "log_pdf",
            "cdf",
            "energy",
        ],
        "distr:measuretype": "continuous",
        "broadcast_init": "on",
    }

    # documentation hooks for formula injection
    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x) = \lambda \exp(-\lambda x), \quad x \ge 0
    """,
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \log(\lambda) - \lambda x, \quad x \ge 0
    """,
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = 1 - \exp(-\lambda x), \quad x \ge 0
    """,
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p; \lambda) = -\frac{\ln(1 - p)}{\lambda}
    """,
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \lambda^{-1}
    """,
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \lambda^{-2}
    """,
        "energy": r"""
    The self-energy is:

    .. math::
        \mathbb{E}[|X - Y|] = \lambda^{-1}
    """,
    }

    def __init__(self, rate, index=None, columns=None):
        self.rate = rate

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return expon

    def _get_scipy_param(self):
        rate = self._bc_params["rate"]
        scale = 1 / rate
        return [], {"scale": scale}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        For Exponential(rate=λ), \mathbb{E}|X-Y| = 1/λ.
        """
        rate = self._bc_params["rate"]
        energy_arr = 1 / rate
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Closed form for \mathbb{E}|X - x| with X ~ Exp(rate=λ):
        - if x < 0: 1/λ - x
        - if x >= 0: x - 1/λ + 2 e^{-λ x}/λ
        """
        rate = self._bc_params["rate"]
        positive_x = np.maximum(x, 0.0)
        # A product too large to represent gives zero exponential decay.
        with np.errstate(over="ignore"):
            decay = np.exp(-rate * positive_x)
        correction = np.where(np.isinf(x), 0.0, 2 * decay - 1)
        energy_arr = positive_x - np.minimum(x, 0.0) + correction / rate
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the distribution."""
        params1 = {"rate": [1, 2, 2.5, 3.5, 5]}
        params2 = {"rate": 2}
        params3 = {
            "rate": [
                [2, 2, 2],
                [4, 4, 4],
            ],
            "index": pd.Index([1, 2]),
            "columns": pd.Index(["a", "b", "c"]),
        }

        return [params1, params2, params3]
