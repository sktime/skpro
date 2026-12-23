# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Kumaraswamy probability distribution."""

import numpy as np
import pandas as pd
from scipy.special import betaln, xlog1py, xlogy

from skpro.distributions.base import BaseDistribution


class Kumaraswamy(BaseDistribution):
    r"""Kumaraswamy distribution.

    The Kumaraswamy distribution is a continuous distribution on the unit
    interval :math:`[0, 1]`, parametrized by two positive shape parameters
    :math:`a` and :math:`b`, such that the cumulative distribution function is

    .. math:: F(x) = 1 - \left(1 - x^a\right)^b

    for :math:`x \in [0, 1]`.

    It is similar in shape to the Beta distribution, but its cdf and quantile
    function have simple closed forms, which makes it convenient
    for modelling proportions, rates and other quantities on the unit interval.

    The shape :math:`a` is represented by the parameter ``a``,
    and the shape :math:`b` by the parameter ``b``.

    Parameters
    ----------
    a : float or array of float (1D or 2D), must be positive
        first shape parameter of the distribution
    b : float or array of float (1D or 2D), must be positive
        second shape parameter of the distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    References
    ----------
    .. [1] Kumaraswamy, P. (1980). A generalized probability density function
       for double-bounded random processes. Journal of Hydrology, 46(1-2), 79-88.
    .. [2] Jones, M. C. (2009). Kumaraswamy's distribution: A beta-type
       distribution with some tractability advantages.
       Statistical Methodology, 6(1), 70-81.

    Examples
    --------
    >>> from skpro.distributions.kumaraswamy import Kumaraswamy
    >>>
    >>> d = Kumaraswamy(a=[[1, 2], [3, 4], [5, 6]], b=2)
    >>> median = d.ppf(0.5)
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
        f(x) = a b \, x^{a - 1} \left(1 - x^a\right)^{b - 1}

    for :math:`x \in [0, 1]`, and zero otherwise,
    where :math:`a` is ``a`` and :math:`b` is ``b``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \log a + \log b + (a - 1) \log x
        + (b - 1) \log\left(1 - x^a\right)

    for :math:`x \in [0, 1]`, and :math:`-\infty` otherwise.
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = 1 - \left(1 - x^a\right)^b

    for :math:`x \in [0, 1]`, with :math:`F(x) = 0` for :math:`x < 0`
    and :math:`F(x) = 1` for :math:`x > 1`.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = \left(1 - (1 - p)^{1/b}\right)^{1/a}
    """,
        #
        "mean": r"""
    The mean is given by:

    .. math::
        \mathbb{E}[X] = b \, B\left(1 + \frac{1}{a}, b\right)

    where :math:`B` is the Beta function.
    """,
        #
        "var": r"""
    The variance is given by:

    .. math::
        \mathrm{Var}[X] = m_2 - m_1^2, \quad
        m_n = b \, B\left(1 + \frac{n}{a}, b\right)

    where :math:`m_n` is the :math:`n`-th raw moment
    and :math:`B` is the Beta function.
    """,
    }

    def __init__(self, a, b, index=None, columns=None):
        self.a = a
        self.b = b

        super().__init__(index=index, columns=columns)

    def _raw_moment(self, n):
        """Return the n-th raw moment, b * B(1 + n/a, b), entry-wise."""
        a = self._bc_params["a"]
        b = self._bc_params["b"]
        return np.exp(np.log(b) + betaln(1 + n / a, b))

    def _mean(self):
        """Return expected value of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            expected value of distribution (entry-wise)
        """
        return self._raw_moment(1)

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            variance of the distribution (entry-wise)
        """
        var_arr = self._raw_moment(2) - self._raw_moment(1) ** 2
        # rounding can give tiny negative values if the variance is close to 0
        return np.maximum(var_arr, 0.0)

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
        a = self._bc_params["a"]
        b = self._bc_params["b"]
        in_support = (x >= 0) & (x <= 1)
        xc = np.clip(x, 0, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            pdf_arr = a * b * xc ** (a - 1) * (1 - xc**a) ** (b - 1)
        return np.where(in_support, pdf_arr, 0.0)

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
        a = self._bc_params["a"]
        b = self._bc_params["b"]
        in_support = (x >= 0) & (x <= 1)
        xc = np.clip(x, 0, 1)
        with np.errstate(divide="ignore", invalid="ignore"):
            lpdf_arr = (
                np.log(a)
                + np.log(b)
                + xlogy(a - 1, xc)  # 0 if a = 1, also at xc = 0
                + xlog1py(b - 1, -(xc**a))  # 0 if b = 1, also at xc = 1
            )
        return np.where(in_support, lpdf_arr, -np.inf)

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
        a = self._bc_params["a"]
        b = self._bc_params["b"]
        xc = np.clip(x, 0, 1)
        # -expm1(b * log1p(-x^a)) = 1 - (1 - x^a)^b, accurate for small x
        with np.errstate(divide="ignore"):
            cdf_arr = -np.expm1(b * np.log1p(-(xc**a)))
        # avoid returning -0.0 below the support
        return np.where(xc <= 0, 0.0, cdf_arr)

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
        a = self._bc_params["a"]
        b = self._bc_params["b"]
        # 1 - (1 - p)^(1/b) = -expm1(log1p(-p) / b), accurate for small p
        with np.errstate(divide="ignore"):
            inner = -np.expm1(np.log1p(-p) / b)
        return inner ** (1 / a)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"a": [[1, 2], [3, 4], [5, 0.5]], "b": 2}
        params2 = {
            "a": 2,
            "b": [[0.5, 1], [2, 3], [5, 1.5]],
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"a": 2.5, "b": 1.5}
        params4 = {"a": 0.7, "b": 3.0}

        return [params1, params2, params3, params4]
