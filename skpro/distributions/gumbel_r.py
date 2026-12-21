# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Gumbel Right probability distribution."""

import numpy as np
from scipy.special import exp1
from scipy.stats import gumbel_r, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


def _gumbel_r_energy_x(mu, scale, x):
    r"""Elementwise :math:`\mathbb{E}|X - x|` for a right-skewed Gumbel.

    For :math:`X` with cdf :math:`F(t) = \exp(-\exp(-(t - \mu)/\beta))`,
    :math:`\mathbb{E}|X - x| = \mathbb{E}[X] - x + 2\int_{-\infty}^{x} F(t)\,dt`.
    Substituting :math:`w = \exp(-(t - \mu)/\beta)` turns the integral into
    :math:`\beta E_1(e^{-z})`, with :math:`z = (x - \mu)/\beta` and :math:`E_1` the
    exponential integral, so

    .. math:: \mathbb{E}|X - x| = \mu + \beta\gamma - x + 2\beta E_1(e^{-z}),

    where :math:`\gamma` is the Euler-Mascheroni constant.

    For large :math:`z`, :math:`e^{-z}` underflows to 0 and :math:`E_1(0)` is
    infinite, so there the expansion :math:`E_1(w) = -\gamma - \log w + w + O(w^2)`
    is used, which gives :math:`x - \mu - \beta\gamma + 2\beta e^{-z}`.

    Both branches are written in terms of :math:`d = x - \mu`, so a large location
    does not absorb :math:`\beta\gamma` before :math:`x` is subtracted.

    Where :math:`x - \mu` overflows although both are finite (huge values of
    opposite sign), the energy can still be representable, so there everything is
    computed for halved :math:`x`, :math:`\mu` and :math:`\beta`, then doubled.
    """
    with np.errstate(over="ignore"):
        d = x - mu
        half = ~np.isfinite(d) & np.isfinite(x) & np.isfinite(mu)
        k = np.where(half, 0.5, 1.0)
        d = np.where(half, 0.5 * x - 0.5 * mu, d)
        s = k * scale
        # for a tiny scale z can overflow to +-inf: both branches handle that
        z = d / s
        w = np.exp(-z)
    large = z > 30
    # the tail term is only used where z is large; elsewhere w can be huge
    w_tail = np.where(large, w, 0.0)
    tail = d - s * np.euler_gamma + 2 * s * w_tail
    bulk = s * np.euler_gamma - d + 2 * s * exp1(np.where(large, 1.0, w))
    with np.errstate(over="ignore"):
        return np.where(large, tail, bulk) / k


class GumbelR(_ScipyAdapter):
    r"""Gumbel Right probability distribution.

    The Gumbel Right distribution is a continuous probability distribution with two
    parameters: location parameter $\mu$ and scale parameter $\sigma > 0$.
    Its probability density function (PDF) is:

    .. math::
        f(x; \mu, \sigma) =
            \frac{1}{\sigma}
            \exp\left(
                -\frac{x - \mu}{\sigma}
                - \exp\left(-\frac{x - \mu}{\sigma}\right)
            \right)

    Parameters
    ----------
    mu : float or array of float (1D or 2D)
        Location parameter
    sigma : float or array of float (1D or 2D), must be positive
        Scale parameter
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions import GumbelR
    >>> gumbel_r_dist = GumbelR(mu=0.0, sigma=1.0)
    >>> gumbel_r_dist.mean()  # doctest: +SKIP
    np.float64(0.5772156649015329)
    >>> gumbel_r_dist.var()  # doctest: +SKIP
    np.float64(1.6449340668482264)
    """

    _tags = {
        "authors": ["an1k3sh"],
        "distr:measuretype": "continuous",
        "capabilities:exact": [
            "mean",
            "var",
            "energy",
            "pdf",
            "log_pdf",
            "cdf",
            "ppf",
        ],
        "broadcast_init": "on",
    }

    def __init__(self, mu=0.0, sigma=1.0, index=None, columns=None):
        self.mu = mu
        self.sigma = sigma
        super().__init__(index=index, columns=columns)

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        For i.i.d. Gumbel :math:`X, Y` with scale :math:`\sigma`, :math:`X - Y` is
        logistic with scale :math:`\sigma`, so
        :math:`\mathbb{E}|X - Y| = 2\sigma\log 2`.
        """
        energy_arr = 2 * self._bc_params["sigma"] * np.log(2)
        if np.ndim(energy_arr) > 1:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        :math:`\mathbb{E}|X - x| = \mu + \sigma\gamma - x + 2\sigma E_1(e^{-z})`,
        with :math:`z = (x - \mu)/\sigma`, see ``_gumbel_r_energy_x``.
        """
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]
        energy_arr = _gumbel_r_energy_x(mu, sigma, x)
        if np.ndim(energy_arr) > 1:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _get_scipy_object(self) -> rv_continuous:
        return gumbel_r

    def _get_scipy_param(self):
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]
        return [], {"loc": mu, "scale": sigma}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        import pandas as pd

        # array case examples
        params1 = {"mu": [0.0, 1.0, 2.0], "sigma": [1.0, 1.5, 2.0]}
        params2 = {
            "mu": 2.0,
            "sigma": 0.5,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }

        # scalar case examples
        params3 = {"mu": 0.0, "sigma": 1.0}

        return [params1, params2, params3]
