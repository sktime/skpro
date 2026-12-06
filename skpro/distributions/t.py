# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Student's t-distribution."""

import numpy as np
import pandas as pd
from scipy.special import betaln
from scipy.stats import rv_continuous
from scipy.stats import t as student_t

from skpro.distributions.adapters.scipy import _ScipyAdapter


class TDistribution(_ScipyAdapter):
    """Student's t-distribution.

    Most methods wrap ``scipy.stats.t``.

    Parameters
    ----------
    mu : float or array of float (1D or 2D)
        median of the t-distribution.
        Same as the mean, if it exists.
    sigma : float or array of float (1D or 2D), must be positive
        scale parameter of the t-distribution.
        Same as the standard deviation in the limit of large degrees of freedom.
    df : float or array of float (1D or 2D), must be positive
        Degrees of freedom of the t-distribution.
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.t import TDistribution
    >>>
    >>> n = TDistribution(mu=[[0, 1], [2, 3], [4, 5]], sigma=1, df=10)
    """

    _tags = {
        "authors": ["Alex-JG3", "ivarzap"],
        "maintainers": ["Alex-JG3"],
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
        f(x) = \frac{\Gamma\left(\frac{\nu+1}{2}\right)}
        {\sigma \sqrt{\nu \pi} \, \Gamma\left(\frac{\nu}{2}\right)}
        \left(1 + \frac{1}{\nu}\left(\frac{x - \mu}{\sigma}\right)^2
        \right)^{-\frac{\nu + 1}{2}}

    where :math:`\mu` is ``mu``, :math:`\sigma` is ``sigma``,
    and :math:`\nu` is ``df``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \log\Gamma\left(\frac{\nu+1}{2}\right)
        - \log\Gamma\left(\frac{\nu}{2}\right)
        - \frac{1}{2}\log(\nu \pi) - \log\sigma
        - \frac{\nu+1}{2}
        \log\left(1 + \frac{1}{\nu}\left(\frac{x-\mu}{\sigma}\right)^2\right)
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = \begin{cases}
        1 - \frac{1}{2} I_z\left(\frac{\nu}{2}, \frac{1}{2}\right)
        & x \geq \mu \\
        \frac{1}{2} I_z\left(\frac{\nu}{2}, \frac{1}{2}\right)
        & x < \mu
        \end{cases}

    where :math:`w = (x - \mu)/\sigma`, :math:`z = \nu/(\nu + w^2)`,
    and :math:`I_z(a, b)` is the regularized incomplete beta function.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = \mu + \sigma \, \operatorname{sgn}\left(p - \tfrac{1}{2}\right)
        \sqrt{\nu \left(\frac{1}{z_p} - 1\right)}

    where :math:`z_p` is the solution :math:`z` of
    :math:`I_z\left(\frac{\nu}{2}, \frac{1}{2}\right) = 2\min(p, 1-p)`,
    and :math:`I_z(a, b)` is the regularized incomplete beta function.
    """,
        #
        "mean": r"""
    The expected value, for :math:`\nu > 1`, is:

    .. math::
        \mathbb{E}[X] = \mu

    For :math:`\nu \leq 1` the expected value is undefined.
    """,
        #
        "var": r"""
    The variance, for :math:`\nu > 2`, is:

    .. math::
        \text{Var}(X) = \sigma^2 \, \frac{\nu}{\nu - 2}

    For :math:`1 < \nu \leq 2` the variance is infinite,
    and for :math:`\nu \leq 1` it is undefined.
    """,
    }

    def __init__(self, mu, sigma, df=1, index=None, columns=None):
        self.mu = mu
        self.sigma = sigma
        self.df = df

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return student_t

    def _get_scipy_param(self):
        df = self._bc_params["df"]
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]
        return [], {"df": df, "loc": mu, "scale": sigma}

    def _var(self):
        # scipy's t.var is nan for df <= 1, where the variance is
        # undefined since the mean does not exist - skpro returns inf
        # there, consistent with the infinite variance for 1 < df <= 2
        var_arr = super()._var()
        df = self._bc_params["df"]
        return np.where(df <= 1, np.inf, var_arr)

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        For :math:`\nu > 1` degrees of freedom and scale :math:`\sigma`,

        .. math::
            \mathbb{E}|X-Y| = \frac{4 \sigma \sqrt{\nu}\, B(\frac12, \nu - \frac12)}
            {(\nu - 1)\, B(\frac12, \frac{\nu}{2})^2},

        where :math:`B` is the beta function.
        For :math:`\nu \le 1` the mean does not exist, and the energy is infinite.
        """
        sigma = self._bc_params["sigma"].astype(float)
        df = self._bc_params["df"].astype(float)

        with np.errstate(divide="ignore", invalid="ignore"):
            beta_ratio = np.exp(betaln(0.5, df - 0.5) - 2 * betaln(0.5, df / 2))
            energy_arr = 4 * sigma * np.sqrt(df) * beta_ratio / (df - 1)
        energy_arr = np.where(df <= 1, np.inf, energy_arr)
        if energy_arr.ndim > 0:
            energy_arr = np.sum(energy_arr, axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        For :math:`\nu > 1` degrees of freedom, with :math:`a = (x - \mu) / \sigma`,

        .. math::
            \mathbb{E}|X-x| = \sigma \left( a (2 F(a) - 1)
            + 2 \frac{\nu + a^2}{\nu - 1} f(a) \right),

        where :math:`F, f` are the cdf and pdf of the standard t-distribution.
        For :math:`\nu \le 1` the mean does not exist, and the energy is infinite.
        """
        mu = self._bc_params["mu"].astype(float)
        sigma = self._bc_params["sigma"].astype(float)
        df = self._bc_params["df"].astype(float)

        with np.errstate(divide="ignore", invalid="ignore"):
            a = (x - mu) / sigma
            energy_arr = sigma * (
                a * (2 * student_t.cdf(a, df) - 1)
                + 2 * (df + a**2) / (df - 1) * student_t.pdf(a, df)
            )
        energy_arr = np.where(df <= 1, np.inf, energy_arr)
        if energy_arr.ndim > 0:
            energy_arr = np.sum(energy_arr, axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {
            "mu": [[0, 1], [2, 3], [4, 5]],
            "sigma": 1,
            "df": [2, 3],
        }
        params2 = {
            "mu": 0,
            "sigma": 1,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"mu": -2, "sigma": 3, "df": 4}

        return [params1, params2, params3]
