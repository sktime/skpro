"""Skellam probability distribution for skpro."""

import numpy as np
from scipy.special import i0e, i1e
from scipy.stats import rv_discrete, skellam

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Skellam(_ScipyAdapter):
    r"""Skellam probability distribution.

    The Skellam distribution is a discrete probability distribution that describes
    the difference between two independent Poisson-distributed random variables
    with means $\mu_1$ and $\mu_2$. Its probability mass function (PMF) is:

    .. math::
        P(k; \mu_1, \mu_2) = e^{-(\mu_1 + \mu_2)}
        \left( \frac{\mu_1}{\mu_2} \right)^{k/2} I_{|k|}(2 \sqrt{\mu_1 \mu_2})

    where $I_{|k|}$ is the modified Bessel function of the first kind.

    Parameters
    ----------
    mu1 : float
        Mean of the first Poisson distribution
    mu2 : float
        Mean of the second Poisson distribution

    Examples
    --------
    >>> from skpro.distributions import Skellam
    >>>
    >>> d = Skellam(mu1=3, mu2=2)
    """

    _formula_docs = {
        "pmf": r"""
    For means :math:`\mu_1` and :math:`\mu_2` of the two Poisson variables, the
    probability mass function is

    .. math::
        \mathbb{P}(X = k) = e^{-(\mu_1 + \mu_2)}
        \left(\frac{\mu_1}{\mu_2}\right)^{k/2}
        I_{|k|}\left(2 \sqrt{\mu_1 \mu_2}\right),
        \quad k \in \mathbb{Z}

    where :math:`I_{\nu}` is the modified Bessel function of the first kind.
    """,
        #
        "log_pmf": r"""
    For means :math:`\mu_1` and :math:`\mu_2` of the two Poisson variables,
    the log-pmf is

    .. math::
        \log \mathbb{P}(X = k)
        = -(\mu_1 + \mu_2) + \frac{k}{2} \log\left(\frac{\mu_1}{\mu_2}\right)
        + \log I_{|k|}\left(2 \sqrt{\mu_1 \mu_2}\right)
    """,
        #
        "cdf": r"""
    The cumulative distribution function is

    .. math::
        F(x) = \sum_{j=-\infty}^{\lfloor x \rfloor} \mathbb{P}(X = j)
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(q) = \min\{k \in \mathbb{Z} : F(k) \geq q\}
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \mu_1 - \mu_2
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \mu_1 + \mu_2
    """,
    }

    _tags = {
        "authors": ["arnavk23"],
        "distr:measuretype": "discrete",
        "capabilities:exact": ["mean", "var", "pmf", "log_pmf", "cdf", "ppf", "energy"],
        "broadcast_init": "on",
    }

    def __init__(self, mu1, mu2, index=None, columns=None):
        self.mu1 = mu1
        self.mu2 = mu2
        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_discrete:
        return skellam

    def _get_scipy_param(self):
        mu1 = self._bc_params["mu1"]
        mu2 = self._bc_params["mu2"]
        return [mu1, mu2], {}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        If :math:`X, Y` are independent :math:`\text{Skellam}(\mu_1, \mu_2)`, then
        :math:`X - Y \sim \text{Skellam}(m, m)` with :math:`m = \mu_1 + \mu_2`, so:

        .. math::
            \mathbb{E}[|X - Y|] = z e^{-z} (I_0(z) + I_1(z)),
            \quad z = 2(\mu_1 + \mu_2)
        """
        mu1 = np.asarray(self._bc_params["mu1"], dtype=float)
        mu2 = np.asarray(self._bc_params["mu2"], dtype=float)
        z = 2.0 * (mu1 + mu2)
        energy_arr = z * (i0e(z) + i1e(z))
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Uses the exact identity with :math:`k = \lfloor x \rfloor`:

        .. math::
            \mathbb{E}[|X - x|] = x(2F(k) - 1) + (\mu_1 - \mu_2)
            - 2\left(\mu_1 F(k - 1) - \mu_2 F(k + 1)\right)
        """
        mu1 = np.asarray(self._bc_params["mu1"], dtype=float)
        mu2 = np.asarray(self._bc_params["mu2"], dtype=float)
        x_arr = np.asarray(x, dtype=float)
        k = np.floor(x_arr)
        cdf_k = skellam.cdf(k, mu1, mu2)
        cdf_km1 = skellam.cdf(k - 1.0, mu1, mu2)
        cdf_kp1 = skellam.cdf(k + 1.0, mu1, mu2)
        energy_arr = (
            x_arr * (2.0 * cdf_k - 1.0)
            + (mu1 - mu2)
            - 2.0 * (mu1 * cdf_km1 - mu2 * cdf_kp1)
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for Skellam."""
        params1 = {"mu1": 3.0, "mu2": 2.0}
        params2 = {"mu1": 5.0, "mu2": 1.0}
        return [params1, params2]
