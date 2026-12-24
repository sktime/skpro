# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Weibull probability distribution."""

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import gamma

from skpro.distributions.base import BaseDistribution


class Weibull(BaseDistribution):
    r"""Weibull distribution.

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

    def _mean(self):
        r"""Return expected value of the distribution.

        For Weibull distribution, expectation is given by,
        :math:`\lambda \Gamma (1+\frac{1}{k})`

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            expected value of distribution (entry-wise)
        """
        scale = self._bc_params["scale"]
        k = self._bc_params["k"]
        mean_arr = scale * gamma(1 + 1 / k)
        return mean_arr

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        For Weibull distribution, variance is given by
        :math:`\lambda^2 \left( \Gamma(1+\frac{2}{k}) - \Gamma^2(1+\frac{1}{k}) \right)`

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            pdf values at the given points
        """
        scale = self._bc_params["scale"]
        k = self._bc_params["k"]

        left_gamma = gamma(1 + 2 / k)
        right_gamma = gamma(1 + 1 / k) ** 2
        var_arr = scale**2 * (left_gamma - right_gamma)
        return var_arr

    def _pdf(self, x):
        """Probability density function.

        Parameters
        ----------
        x : 2D np.ndarray, same shape as ``self``
            values to evaluate the pdf at

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            pdf values at the given points
        """
        k = self._bc_params["k"]
        scale = self._bc_params["scale"]

        # x < 0 is outside the support, and a fractional power of it is nan.
        # Replaced by scale and not by 0, which has no negative power
        x_valid = np.where(x < 0, scale, x)
        pdf_arr = (
            (k / scale)
            * (x_valid / scale) ** (k - 1)
            * np.exp(-((x_valid / scale) ** k))
        )
        return np.where(x < 0, 0.0, pdf_arr)

    def _log_pdf(self, x):
        """Logarithmic probability density function.

        Parameters
        ----------
        x : 2D np.ndarray, same shape as ``self``
            values to evaluate the pdf at

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            log pdf values at the given points
        """
        k = self._bc_params["k"]
        scale = self._bc_params["scale"]

        x_pos = np.where(x <= 0, scale, x)
        lpdf_arr = (
            np.log(k / scale) + (k - 1) * np.log(x_pos / scale) - (x_pos / scale) ** k
        )
        # at x = 0, the pdf is 0 for k > 1, k / scale for k = 1, and infinite for k < 1
        lpdf_zero = np.where(
            k > 1, -np.inf, np.where(k == 1, np.log(k / scale), np.inf)
        )
        lpdf_arr = np.where(x == 0, lpdf_zero, lpdf_arr)
        return np.where(x < 0, -np.inf, lpdf_arr)

    def _cdf(self, x):
        """Cumulative distribution function.

        Parameters
        ----------
        x : 2D np.ndarray, same shape as ``self``
            values to evaluate the cdf at

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            cdf values at the given points
        """
        k = self._bc_params["k"]
        scale = self._bc_params["scale"]

        x_nonneg = np.where(x < 0, 0.0, x)
        cdf_arr = 1 - np.exp(-((x_nonneg / scale) ** k))
        return np.where(x < 0, 0.0, cdf_arr)

    def _ppf(self, p):
        """Quantile function = percent point function = inverse cdf.

        Parameters
        ----------
        p : 2D np.ndarray, same shape as ``self``
            values to evaluate the ppf at

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            ppf values at the given points
        """
        k = self._bc_params["k"]
        scale = self._bc_params["scale"]

        ppf_arr = scale * (-np.log(1 - p)) ** (1 / k)
        return ppf_arr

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
