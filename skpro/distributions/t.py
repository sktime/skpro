# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Student's t-distribution."""

import numpy as np
import pandas as pd
from scipy.special import betainc, betaincinv, betaln, loggamma
from scipy.stats import t as student_t

try:
    from scipy.special import betaincc
except ImportError:  # scipy < 1.12: betaincc was added in scipy 1.12.0
    # Fall back to the symmetry 1 - I_x(a, b) = I_{1-x}(b, a).
    # This keeps the cdf accurate in the far tail, but loses the
    # huge-df corner (df ≳ 1e15), where it degrades as the direct
    # evaluation at z did before the betaincc fix - up to a
    # collapse to 0.5 for df ≳ 1e17. The accurate betaincc path
    # is used whenever it exists.
    def betaincc(a, b, x):
        return betainc(b, a, 1 - x)

from skpro.distributions.base import BaseDistribution


class TDistribution(BaseDistribution):
    """Student's t-distribution.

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

    def _mean(self):
        """Return expected value of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            expected value of distribution (entry-wise)
        """
        mean_arr = self._bc_params["mu"]
        df = self._bc_params["df"]

        if self.ndim == 0:
            if df <= 1:
                return np.inf
            return mean_arr

        if (df <= 1).any():
            mean_arr = mean_arr.astype(np.float32)
            mean_arr[df <= 1] = np.inf
        return mean_arr

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        Let :math:`X` be a random variable with the distribution of `self`.
        Returns,

        .. math::
            \mathbb{V}[X] = \begin{cases}
                \frac{\nu}{\nu - 2} & \text{if} \nu > 2, \\
                \infty              & \text{if} \nu \le 2, \\
            \begin{cases}

        Where :math:`\nu` is the degrees of freedom of the t-distribution.

        Returns
        -------
        pd.DataFrame with same rows, columns as `self`
        variance of distribution (entry-wise)
        """
        sigma = self._bc_params["sigma"]
        df = self._bc_params["df"]
        df_arr = df.astype(np.float32)

        if self.ndim == 0:
            if df <= 2:
                return np.inf
            return sigma**2 * df / (df - 2)

        df_arr[df_arr <= 2] = np.inf
        mask = (df_arr > 2) & (df_arr != np.inf)
        df_arr[mask] = sigma[mask] ** 2 * df_arr[mask] / (df_arr[mask] - 2)
        return df_arr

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
        df = self._bc_params["df"]
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        # gamma ratio is computed in log-space, as in _log_pdf,
        # since gamma overflows to inf for arguments above ~171.6
        pdf_arr = np.exp(loggamma((df + 1) / 2) - loggamma(df / 2))
        pdf_arr = pdf_arr / np.sqrt(np.pi * df)
        pdf_arr = pdf_arr * (1 + ((x - mu) / sigma) ** 2 / df) ** (-(df + 1) / 2)
        pdf_arr = pdf_arr / sigma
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
        df = self._bc_params["df"]
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        lpdf_arr = loggamma((df + 1) / 2)
        lpdf_arr = lpdf_arr - 0.5 * np.log(df * np.pi)
        lpdf_arr = lpdf_arr - loggamma(df / 2)
        lpdf_arr = lpdf_arr - ((df + 1) / 2) * np.log(1 + ((x - mu) / sigma) ** 2 / df)
        lpdf_arr = lpdf_arr - np.log(sigma)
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
        df = self._bc_params["df"]
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        x_ = (x - mu) / sigma
        # via the regularized incomplete beta function, as in the
        # documented formula - the equivalent hyp2f1 formulation breaks
        # down for large df, due to gamma overflow and hyp2f1 inaccuracy
        z = df / (df + x_**2)
        # complementary beta argument, equal to 1 - z mathematically,
        # but computed without cancellation: z rounds to exactly 1
        # if x is close to mu, or if df is so large that df + x**2
        # swallows x**2, which would collapse the cdf to exactly 0.5
        zc = x_**2 / (df + x_**2)
        # central probability P(|X - mu| <= |x - mu|)
        central = betainc(0.5, df / 2, zc)
        # one-sided tail probability P(X > mu + |x - mu|), evaluated
        # without cancellation in each regime, using
        # I_z(a, b) = 1 - I_{1-z}(b, a):
        # near the median (zc <= z, central not close to 1), the tail
        # is obtained from the central probability, as
        # 0.5 * (1 - central). This is only safe while 1 - central
        # stays representable: for large df, the tail is already tiny
        # at x**2 close to df, well inside the zc < z regime, and
        # there central rounds to exactly 1, which would collapse
        # the tail to exactly 0.
        # Wherever the tail is that small, it is evaluated from zc
        # via the complementary incomplete beta function, as
        # 0.5 * betaincc(0.5, df/2, zc), which computes 1 - central
        # directly, without forming it by subtraction. Evaluating at
        # z instead breaks down in this regime for very large df:
        # z rounds to exactly 1 once df + x**2 swallows x**2, and is
        # coarsely quantized well before that, while zc retains full
        # precision. The complementary evaluation stays accurate
        # relative to the tail in both cases.
        # In the far tail (zc > z), the tail is evaluated directly,
        # as 0.5 * I_z(df/2, 0.5), which stays accurate relative to
        # the tail, down to the smallest representable values.
        tail = np.where(
            (zc <= z) & (central <= 1 - 1e-7),
            0.5 * (1 - central),
            np.where(
                zc <= z,
                0.5 * betaincc(0.5, df / 2, zc),
                0.5 * betainc(df / 2, 0.5, z),
            ),
        )
        cdf_arr = np.where(x_ >= 0, 1 - tail, tail)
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
        df = self._bc_params["df"]
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        ppf_arr = p.copy()
        ppf_arr[p == 0.5] = 0.0
        ppf_arr[p <= 0] = -np.inf
        ppf_arr[p >= 1] = np.inf

        mask1 = (p < 0.5) & (p > 0)
        mask2 = (p < 1) & (p > 0.5)
        ppf_arr[mask1] = 1 / betaincinv(0.5 * df[mask1], 0.5, 2 * ppf_arr[mask1])
        ppf_arr[mask2] = 1 / betaincinv(0.5 * df[mask2], 0.5, 2 * (1 - ppf_arr[mask2]))
        ppf_arr[mask1 | mask2] = np.sqrt(ppf_arr[mask1 | mask2] - 1)
        ppf_arr[mask1 | mask2] = np.sqrt(df[mask1 | mask2]) * ppf_arr[mask1 | mask2]
        ppf_arr[mask1] = -ppf_arr[mask1]
        ppf_arr = sigma * ppf_arr + mu
        return ppf_arr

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
