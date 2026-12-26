# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Poisson probability distribution."""

import numpy as np
import pandas as pd
from scipy.special import i0e, i1e
from scipy.stats import poisson, rv_discrete

from skpro.distributions.adapters.scipy import _ScipyAdapter


def _poisson_cdf_pmf(k, mu):
    """Evaluate the Poisson CDF and mass at integer k for the energy formula."""
    k, mu = np.broadcast_arrays(k, mu)
    # Beyond this cutoff the smaller tail is bounded by exp(-800).
    # Use its limiting value to avoid overflow inside scipy's cdf.
    far = np.abs(k - mu) > 40 * np.sqrt(np.maximum(k, mu))
    k = np.where(far, np.where(k < mu, -1, np.inf), k)

    # At large k, scipy's log-pmf subtracts two huge, nearly equal terms.
    large = np.isfinite(k) & (k >= 1e8) & (mu >= 0)
    # The mass at infinity is zero, but scipy's pmf(inf) evaluates to NaN.
    mass = np.asarray(poisson.pmf(np.where(large | np.isinf(k), -1, k), mu))
    if np.any(large):
        n = k[large]
        root = np.sqrt(n)
        # After the tail cutoff, |r| < 0.005 for n >= 1e8.
        z = (n - mu[large]) / root
        r = z / root
        # Stirling's formula with n * (log(1-r) + r) expanded to avoid
        # cancellation near the mean. The next Stirling term is O(n^-3).
        scale = sum(r**j / (j + 2) for j in range(7))
        exponent = -(z**2) * scale - 1 / n / 12
        mass[large] = np.exp(exponent) / (np.sqrt(2 * np.pi) * root)
    return poisson.cdf(k, mu), mass


class Poisson(_ScipyAdapter):
    """Poisson distribution.

    Most methods wrap ``scipy.stats.poisson``.

    Parameters
    ----------
    mu : float or array of float (1D or 2D)
        mean of the distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions import Poisson
    >>>
    >>> distr = Poisson(mu=[[1, 1], [2, 3], [4, 5]])
    """

    _formula_docs = {
        "pmf": r"""
    For mean :math:`\mu`, the probability mass function is

    .. math::
        \mathbb{P}(X = k) = \frac{\mu^k e^{-\mu}}{k!}, \quad k = 0, 1, 2, \dots
    """,
        #
        "log_pmf": r"""
    For mean :math:`\mu`, the log-pmf is

    .. math::
        \log \mathbb{P}(X = k)
        = k \log(\mu) - \mu - \log(k!)
    """,
        #
        "cdf": r"""
    For mean :math:`\mu`, the cumulative distribution function is

    .. math::
        F(x) = \sum_{i=0}^{\lfloor x \rfloor} \frac{\mu^i e^{-\mu}}{i!}
        = Q(\lfloor x \rfloor + 1, \mu), \quad x \geq 0

    where :math:`Q` is the regularized upper incomplete gamma function.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = \min\{k \in \{0, 1, 2, \dots\} : F(k) \geq p\}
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
        \text{Var}(X) = \mu
    """,
    }

    _tags = {
        # packaging info
        # --------------
        "authors": ["fkiraly", "malikrafsan"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pmf", "log_pmf", "cdf", "ppf", "energy"],
        "distr:measuretype": "discrete",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, mu, index=None, columns=None):
        self.mu = mu

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_discrete:
        return poisson

    def _get_scipy_param(self) -> dict:
        mu = self._bc_params["mu"]

        return [mu], {}

    def _energy_self(self):
        """Expected absolute difference of two independent Poisson draws.

        Their difference follows a symmetric Skellam distribution. Summing its
        absolute first moment gives 2 mu exp(-2 mu) (I0(2 mu) + I1(2 mu)).
        Use scaled Bessel functions to avoid exponential overflow.
        """
        mu = np.asarray(self._bc_params["mu"], dtype=float)
        large = mu > np.finfo(float).max / 2
        z = 2.0 * np.where(large, 0.0, mu)
        energy = z * (i0e(z) + i1e(z))
        # When 2*mu cannot be represented, the relative correction to the
        # leading Bessel asymptotic is O(1/mu), below float64 precision.
        if np.any(large):
            energy = np.where(large, 2 * np.sqrt(mu / np.pi), energy)
        if np.ndim(energy) > 1:
            energy = energy.sum(axis=1)
        return energy

    def _energy_x(self, x):
        """Expected absolute difference between a Poisson draw and x.

        Split the expectation at k = floor(x) and use
        E[X 1{X <= k}] = mu P(X <= k - 1).
        """
        mu = np.asarray(self._bc_params["mu"], dtype=float)
        k = np.floor(np.asarray(x, dtype=float))
        cdf, mass = _poisson_cdf_pmf(k, mu)
        energy = (x - mu) * (2 * cdf - 1) + 2 * (mu * mass)
        if np.ndim(energy) > 1:
            energy = energy.sum(axis=1)
        return energy

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {"mu": [[1, 1], [2, 3], [4, 5]]}
        params2 = {
            "mu": 0.1,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        return [params1, params2]
