# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Log-Normal probability distribution."""

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.special import erf, erfinv

from skpro.distributions.base import BaseDistribution


class LogNormal(BaseDistribution):
    r"""Log-Normal distribution.

    Parameterized by mean and standard deviation of the logarithm of the distribution,
    :math:`\mu` and :math:`\sigma`, respectively, such that the cdf

    .. math:: F(x) = \frac{1}{2} + \frac{1}{2} \text{erf}\left(\frac{\log(x) - \mu}{\sigma \sqrt{2}}\right)  # noqa E501

    Parameters
    ----------
    mu : float or array of float (1D or 2D)
        mean of the logarithm of the distribution, :math:`\mu` above
    sigma : float or array of float (1D or 2D), must be positive
        standard deviation the logarithm of the distribution, :math:`\sigma` above
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.lognormal import LogNormal
    >>>
    >>> n = LogNormal(mu=[[0, 1], [2, 3], [4, 5]], sigma=1)
    """

    _tags = {
        "authors": ["bhavikar04", "fkiraly"],
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "energy", "pdf", "log_pdf", "cdf", "ppf"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x) = \frac{1}{x \sigma \sqrt{2\pi}}
        \exp\left(-\frac{(\log x - \mu)^2}{2\sigma^2}\right), \quad x > 0
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = -\log x - \log \sigma - \frac{1}{2} \log(2\pi)
        - \frac{(\log x - \mu)^2}{2\sigma^2}
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = \frac{1}{2} + \frac{1}{2}
        \operatorname{erf}\left(\frac{\log x - \mu}{\sigma \sqrt{2}}\right),
        \quad x > 0
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = \exp\left(\mu + \sigma \sqrt{2}
        \operatorname{erf}^{-1}(2p - 1)\right)
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = e^{\mu + \sigma^2 / 2}
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \left(e^{\sigma^2} - 1\right) e^{2\mu + \sigma^2}
    """,
    }

    def __init__(self, mu, sigma, index=None, columns=None):
        self.mu = mu
        self.sigma = sigma

        super().__init__(index=index, columns=columns)

    # commented out, seems incorrect
    # def energy(self, x=None):
    #     r"""Energy of self, w.r.t. self or a constant frame x.

    #     Let :math:`X, Y` be i.i.d. random variables with the distribution of `self`.

    #     If `x` is `None`, returns :math:`\mathbb{E}[|X-Y|]` (per row), "self-energy".
    #     If `x` is passed, returns :math:`\mathbb{E}[|X-x|]-0.5\mathbb{E}[|X-Y|]`
    #     (per row), "CRPS wrt x".

    #     Parameters
    #     ----------
    #     x : None or pd.DataFrame, optional, default=None
    #         if pd.DataFrame, must have same rows and columns as `self`

    #     Returns
    #     -------
    #     pd.DataFrame with same rows as `self`, single column `"energy"`
    #     each row contains one float, self-energy/energy as described above.
    #     """
    #     if x is None:
    #         return super().energy(x)
    #     # explicit formula for CRPS of log-normal cross-term
    #     # obtained by bhavikar04 via wolfram alpha
    #     else:
    #         d = self.loc[x.index, x.columns]
    #         mu_arr, sd_arr = d._mu, d._sigma
    #         c_arr = x * (2 * self.cdf(x) - 1)
    #         c_arr2 = -2 * np.exp((mu_arr + sd_arr**2) / 2)
    #         c_arr3 = self.cdf((np.log(x) - mu_arr - sd_arr**2) / sd_arr)
    #         c_arr3 = c_arr3 + self.cdf(sd_arr / mu_arr**0.5) - 1
    #         c_arr2 = c_arr2 * c_arr3
    #         c_arr = c_arr + c_arr2

    #         energy_arr = np.sum(c_arr, axis=1)
    #         energy = pd.DataFrame(energy_arr, index=self.index, columns=["energy"])
    #     return energy

    def _mean(self):
        """Return expected value of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            expected value of distribution (entry-wise)
        """
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        mean_arr = np.exp(mu + sigma**2 / 2)
        return mean_arr

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            variance of the distribution (entry-wise)
        """
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        sd_arr = np.exp(2 * mu + 2 * sigma**2) - np.exp(2 * mu + sigma**2)
        return sd_arr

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
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        in_support = x > 0
        x_pos = np.where(in_support, x, 1.0)
        pdf_arr = np.exp(-0.5 * ((np.log(x_pos) - mu) / sigma) ** 2)
        pdf_arr = pdf_arr / (x_pos * sigma * np.sqrt(2 * np.pi))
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
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        in_support = x > 0
        x_pos = np.where(in_support, x, 1.0)
        lpdf_arr = -0.5 * ((np.log(x_pos) - mu) / sigma) ** 2
        lpdf_arr = lpdf_arr - np.log(x_pos * sigma * np.sqrt(2 * np.pi))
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
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        in_support = x > 0
        x_pos = np.where(in_support, x, 1.0)
        cdf_arr = 0.5 + 0.5 * erf((np.log(x_pos) - mu) / (sigma * np.sqrt(2)))
        cdf_arr = np.where(in_support, cdf_arr, 0.0)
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
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        icdf_arr = mu + sigma * np.sqrt(2) * erfinv(2 * p - 1)
        icdf_arr = np.exp(icdf_arr)
        return icdf_arr

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Uses deterministic 1D quadrature:
        \mathbb{E}|X-Y| = 2 \int_0^\infty F(t)(1-F(t)) dt,
        where F is the LogNormal CDF.
        """
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        def self_energy_cell(m, s):
            def cdf_func(t):
                if t <= 0:
                    return 0.0
                return 0.5 * (1 + erf((np.log(t) - m) / (s * np.sqrt(2))))

            integral, _ = quad(
                lambda t: cdf_func(t) * (1 - cdf_func(t)), 0, np.inf, limit=200
            )
            return 2 * integral

        vec_energy = np.vectorize(self_energy_cell)
        energy_arr = vec_energy(mu, sigma)
        if np.ndim(energy_arr) > 1:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Uses \mathbb{E}|X - x| = \mathbb{E}[X] - x + 2 \int_0^{x} F(t) dt
        (with empty integral if x<0).
        """
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        def energy_cell(m, s, xi):
            mean_val = np.exp(m + s**2 / 2)
            if xi <= 0:
                return mean_val - xi

            def cdf_func(t):
                if t <= 0:
                    return 0.0
                return 0.5 * (1 + erf((np.log(t) - m) / (s * np.sqrt(2))))

            integral, _ = quad(cdf_func, 0, xi, limit=200)
            return mean_val - xi + 2 * integral

        vec_energy = np.vectorize(energy_cell)
        energy_arr = vec_energy(mu, sigma, x)
        if np.ndim(energy_arr) > 1:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"mu": [[0, 1], [2, 3], [4, 5]], "sigma": 1}
        params2 = {
            "mu": 0,
            "sigma": 1,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"mu": -2, "sigma": 2}

        return [params1, params2, params3]
