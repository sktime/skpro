# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Pareto probability distribution."""

import numpy as np
import pandas as pd
from skpro.distributions.base import BaseDistribution


class Pareto(BaseDistribution):
    r"""Pareto distribution.

    The scale is represented by the parameter ``scale``,
    and the Pareto index (or shape parameter) :math:`\alpha`
    by the parameter ``alpha``.

    The CDF can be represented as

    :math:`F(x) = 1-\left(\frac{\text{scale}}{x}\right)^\alpha
    \text{ if } x>0, 0 \text{ if } x<0`

    Parameters
    ----------
    scale : float or array of float (1D or 2D), must be positive
        scale of the Pareto distribution
    alpha : float or array of float (1D or 2D), must be positive
        shape of the Pareto distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.pareto import Pareto
    >>>
    >>> n = Pareto(scale=[[1, 1.5], [2, 2.5], [3, 4]], alpha=3)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["sukjingitsit"],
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
        f(x) = \begin{cases}
        \dfrac{\alpha \, \text{scale}^\alpha}{x^{\alpha + 1}} & x \geq \text{scale} \\
        0 & x < \text{scale}
        \end{cases}
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \log(\alpha) + \alpha \log(\text{scale}) -
        (\alpha + 1) \log(x)
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = 1 - \left(\frac{\text{scale}}{x}\right)^\alpha
        \text{ for } x \geq \text{scale}
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = \frac{\text{scale}}{(1 - p)^{1/\alpha}}
    """,
        #
        "mean": r"""
    The expected value, for :math:`\alpha > 1`, is:

    .. math::
        \mathbb{E}[X] = \frac{\alpha \, \text{scale}}{\alpha - 1}
    """,
        #
        "var": r"""
    The variance, for :math:`\alpha > 2`, is:

    .. math::
        \text{Var}(X) = \frac{\alpha \, \text{scale}^2}
        {(\alpha - 1)^2 (\alpha - 2)}
    """,
        #
        "energy": r"""
    The self-energy (Gini mean difference), for :math:`\alpha > 1`, is:

    .. math::
        \mathbb{E}[|X - Y|] = \frac{2 \alpha \, \text{scale}}
        {(\alpha - 1)(2\alpha - 1)}
    """,
    }

    def __init__(self, scale, alpha, index=None, columns=None):
        self.scale = scale
        self.alpha = alpha

        super().__init__(index=index, columns=columns)

    def _mean(self):
        """Return expected value of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            expected value of distribution (entry-wise)
        """
        alpha = self._bc_params["alpha"]
        scale = self._bc_params["scale"]
        mean = np.where(alpha <= 1, np.inf, alpha * scale / (alpha - 1))
        return mean

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            variance of the distribution (entry-wise)
        """
        alpha = self._bc_params["alpha"]
        scale = self._bc_params["scale"]
        var = np.where(
            alpha <= 2, np.inf, scale**2 * alpha / ((alpha - 2) * (alpha - 1) ** 2)
        )
        return var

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
        alpha = self._bc_params["alpha"]
        scale = self._bc_params["scale"]
        pdf_arr = alpha * np.power(scale, alpha)
        pdf_arr /= np.power(x, alpha + 1)
        pdf_arr = np.where(x >= scale, pdf_arr, 0.0)
        return pdf_arr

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
        alpha = self._bc_params["alpha"]
        scale = self._bc_params["scale"]
        log_pdf_arr = np.log(alpha / x) + alpha * np.log(scale / x)
        return np.where(x >= scale, log_pdf_arr, -np.inf)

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
        alpha = self._bc_params["alpha"]
        scale = self._bc_params["scale"]
        cdf_arr = np.where(x < scale, 0, 1 - np.power(scale / x, alpha))
        return cdf_arr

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
        alpha = self._bc_params["alpha"]
        scale = self._bc_params["scale"]
        return scale / np.power(1 - p, 1 / alpha)

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Closed-form formula for Pareto(scale=m, alpha=a) with a > 1:
        \mathbb{E}|X-Y| = 2ma / [(a-1)(2a-1)].

        Derivation: E|X-Y| = 2 \int_m^{\infty} F(t)(1-F(t)) dt
        where F(t) = 1 - (m/t)^a. Then F(t)(1-F(t)) = (m/t)^a - (m/t)^{2a}.
        Integrating: \int_m^{\infty} [(m/t)^a - (m/t)^{2a}] dt
        = m^a [t^{1-a}/(1-a)]_m^{\infty} - m^{2a} [t^{1-2a}/(1-2a)]_m^{\infty}
        = -m/(1-a) + m/(1-2a) = ma/[(a-1)(2a-1)].
        Therefore E|X-Y| = 2ma/[(a-1)(2a-1)].
        """
        alpha = self._bc_params["alpha"]
        scale = self._bc_params["scale"]

        def self_energy_cell(a, s):
            if a <= 1:
                # Energy is infinite for alpha <= 1
                return np.inf
            return 2 * s * a / ((a - 1) * (2 * a - 1))

        vec_energy = np.vectorize(self_energy_cell)
        energy_arr = vec_energy(alpha, scale)
        if np.ndim(energy_arr) > 1:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Uses the exact closed form for :math:`\alpha > 1`:
        :math:`\mathbb{E}[|X - x|] = x - \mathbb{E}[X]
        + \frac{2\,\text{scale}}{\alpha - 1}(x / \text{scale})^{1 - \alpha}`
        for :math:`x > \text{scale}`, and :math:`\mathbb{E}[X] - x` for
        :math:`x \le \text{scale}`; returns :math:`\infty` for
        :math:`\alpha \le 1`.
        """
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        x_arr = np.asarray(x, dtype=float)
        finite = alpha > 1.0
        safe_a = np.where(finite, alpha, 2.0)
        mean = safe_a * scale / (safe_a - 1.0)
        above = x_arr > scale
        is_inf = np.isposinf(x_arr)
        fin_x = np.where(above & ~is_inf, x_arr, scale)
        log_r = np.log1p((fin_x - scale) / scale)
        inside = (
            fin_x
            - mean
            + (2.0 * scale / (safe_a - 1.0)) * np.exp((1.0 - safe_a) * log_r)
        )
        energy_above = np.where(is_inf, np.inf, inside)
        energy_arr = np.where(
            finite, np.where(above, energy_above, mean - x_arr), np.inf
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"scale": [[1, 1.5], [2, 3], [4, 5]], "alpha": 3}
        params2 = {
            "scale": 1,
            "alpha": 3,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"scale": 1, "alpha": 2}
        return [params1, params2, params3]
