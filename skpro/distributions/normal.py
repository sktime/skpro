# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Normal/Gaussian probability distribution."""

import numpy as np
import pandas as pd
from scipy.special import erf, erfc, erfinv

from skpro.distributions.base import BaseDistribution


class Normal(BaseDistribution):
    r"""Normal distribution aka Gaussian distribution.

    This distribution is univariate, without correlation between dimensions
    for the array-valued case.

    The normal distribution is parametrized by mean :math:`\mu` and
    standard deviation :math:`\sigma`, such that the pdf is

    .. math:: f(x) = \frac{1}{\sigma \sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}{2\sigma^2}\right)

    The mean :math:`\mu` is represented by the parameter ``mu``,
    and the standard deviation :math:`\sigma` by the parameter ``sigma``.

    Parameters
    ----------
    mu : float or array of float (1D or 2D)
        mean of the normal distribution
    sigma : float or array of float (1D or 2D), must be positive
        standard deviation of the normal distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.normal import Normal
    >>>
    >>> n = Normal(mu=[[0, 1], [2, 3], [4, 5]], sigma=1)
    """  # noqa E501

    _tags = {
        # packaging info
        # --------------
        "authors": ["fkiraly"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": [
            "mean",
            "var",
            "energy",
            "pdf",
            "log_pdf",
            "cdf",
            "ppf",
            "truncated_mean",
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
        f(x) = \frac{1}{\sigma \sqrt{2\pi}} \exp\left(-\frac{(x - \mu)^2}
        {2\sigma^2}\right)
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = -\frac{(x - \mu)^2}{2\sigma^2} - \log(\sigma \sqrt{2\pi})
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = \frac{1}{2} \left[1 + \operatorname{erf}\left(\frac{x - \mu}
        {\sigma\sqrt{2}}\right)\right]
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p; \mu, \sigma) = \mu + \sigma \sqrt{2} \operatorname{erf}^{-1}(2p - 1)
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \mu
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \sigma^2
    """,
        #
        "energy": r"""
    The self-energy is:

    .. math::
        \mathbb{E}[|X - Y|] = \frac{2\sigma}{\sqrt{\pi}}
    """,
    }

    def __init__(self, mu, sigma, index=None, columns=None):
        self.mu = mu
        self.sigma = sigma

        super().__init__(index=index, columns=columns)

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        :math:`\mathbb{E}[|X-Y|]`, where :math:`X, Y` are i.i.d. copies of self.

        Private method, to be implemented by subclasses.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            energy values w.r.t. the given points
        """
        sigma = self._bc_params["sigma"]
        energy_arr = 2 * sigma / np.sqrt(np.pi)
        if energy_arr.ndim > 0:
            energy_arr = np.sum(energy_arr, axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        :math:`\mathbb{E}[|X-x|]`, where :math:`X` is a copy of self,
        and :math:`x` is a constant.

        Private method, to be implemented by subclasses.

        Parameters
        ----------
        x : 2D np.ndarray, same shape as ``self``
            values to compute energy w.r.t. to

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            energy values w.r.t. the given points
        """
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        cdf = self.cdf(x)
        pdf = self.pdf(x)
        energy_arr = (x - mu) * (2 * cdf - 1) + 2 * sigma**2 * pdf
        if energy_arr.ndim > 0:
            energy_arr = np.sum(energy_arr, axis=1)
        return energy_arr

    def _mean(self):
        """Return expected value of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            expected value of distribution (entry-wise)
        """
        return self._bc_params["mu"]

    def _truncated_mean(self, lower, upper):
        r"""Return expected value of the distribution truncated to [lower, upper].

        For :math:`X \sim N(\mu, \sigma^2)`:

        .. math::

            \mathbb{E}[X \mid a < X < b]
            = \mu + \sigma \frac{\phi(\alpha) - \phi(\beta)}
                                {\Phi(\beta) - \Phi(\alpha)}

        where :math:`\alpha = (a - \mu)/\sigma`,
        :math:`\beta = (b - \mu)/\sigma`,
        :math:`\phi` is the standard normal pdf,
        and :math:`\Phi` is the standard normal cdf.

        Parameters
        ----------
        lower : 2D np.ndarray, same shape as ``self``
            lower truncation bound
        upper : 2D np.ndarray, same shape as ``self``
            upper truncation bound

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            truncated expected value of distribution (entry-wise)
        """
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        alpha = (lower - mu) / sigma
        beta = (upper - mu) / sigma

        phi_alpha = np.exp(-0.5 * alpha**2) / np.sqrt(2 * np.pi)
        phi_beta = np.exp(-0.5 * beta**2) / np.sqrt(2 * np.pi)
        Phi_alpha = 0.5 * (1 + erf(alpha / np.sqrt(2)))
        Phi_beta = 0.5 * (1 + erf(beta / np.sqrt(2)))

        denom = Phi_beta - Phi_alpha
        safe_denom = np.where(np.abs(denom) < 1e-15, np.nan, denom)

        return mu + sigma * (phi_alpha - phi_beta) / safe_denom

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            variance of the distribution (entry-wise)
        """
        return self._bc_params["sigma"] ** 2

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

        pdf_arr = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
        pdf_arr = pdf_arr / (sigma * np.sqrt(2 * np.pi))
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
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        lpdf_arr = -0.5 * ((x - mu) / sigma) ** 2
        lpdf_arr = lpdf_arr - np.log(sigma * np.sqrt(2 * np.pi))
        return lpdf_arr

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

        cdf_arr = 0.5 + 0.5 * erf((x - mu) / (sigma * np.sqrt(2)))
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
        return icdf_arr

    def _surv(self, x):
        """Survival function, stable in the upper tail when cdf rounds to 1.0."""
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]
        z = (x - mu) / (sigma * np.sqrt(2))
        return 0.5 * erfc(z)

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
        params3 = {"mu": 1, "sigma": 2}
        return [params1, params2, params3]
