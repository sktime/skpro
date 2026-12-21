# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Gumbel Left probability distribution."""

import numpy as np
from scipy.stats import gumbel_l, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter
from skpro.distributions.gumbel_r import _gumbel_r_energy_x


class GumbelL(_ScipyAdapter):
    r"""Gumbel Left probability distribution.

    The Gumbel Left distribution is a continuous probability distribution with two
    parameters: location parameter $\mu$ and scale parameter $\sigma > 0$.
    Its probability density function (PDF) is:

    .. math::
        f(x; \mu, \sigma) =
            \frac{1}{\sigma}
            \exp\left(
                \frac{x - \mu}{\sigma}
                - \exp\left(\frac{x - \mu}{\sigma}\right)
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
    >>> from skpro.distributions import GumbelL
    >>> gumbel_l_dist = GumbelL(mu=0.0, sigma=1.0)
    >>> gumbel_l_dist.mean()  # doctest: +SKIP
    np.float64(-0.5772156649015329)
    >>> gumbel_l_dist.var()  # doctest: +SKIP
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

        If :math:`X` is left-skewed Gumbel with location :math:`\mu`, then :math:`-X`
        is right-skewed Gumbel with location :math:`-\mu`, and
        :math:`\mathbb{E}|X - x| = \mathbb{E}|(-X) - (-x)|`, see ``_gumbel_r_energy_x``.
        """
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]
        energy_arr = _gumbel_r_energy_x(-mu, sigma, -x)
        if np.ndim(energy_arr) > 1:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _get_scipy_object(self) -> rv_continuous:
        return gumbel_l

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
