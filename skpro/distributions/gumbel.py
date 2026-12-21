# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Gumbel probability distribution."""

import numpy as np
import pandas as pd
from scipy.stats import gumbel_l, gumbel_r, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter
from skpro.distributions.gumbel_r import _gumbel_r_energy_x


class Gumbel(_ScipyAdapter):
    r"""Gumbel distribution, aka extreme value distribution type I.

    Most methods wrap ``scipy.stats.gumbel_r`` or ``scipy.stats.gumbel_l``.

    The right-skewed Gumbel distribution is parametrized by a location parameter
    :math:`\mu` and a scale parameter :math:`\beta`, such that the cumulative
    distribution function (CDF) is given by:

    .. math:: F(x) = \exp(-\exp(-(x - \mu)/\beta))

    The left-skewed Gumbel distribution CDF is given by:

    .. math:: F(x) = 1 - \exp(-\exp((x - \mu)/\beta))

    Parameters
    ----------
    mu : float or array of float (1D or 2D), default=0.0
        location parameter of the distribution
    beta : float or array of float (1D or 2D), must be positive, default=1.0
        scale parameter of the distribution
    skew : str, {"right", "left"}, optional, default="right"
        determines whether to use right-skewed (gumbel_r) or left-skewed (gumbel_l)
        Gumbel distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.gumbel import Gumbel
    >>>
    >>> d = Gumbel(mu=[[1, 1], [2, 3], [4, 5]], beta=2, skew="right")
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["direkkakkar319-ops"],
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
        ],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, mu=0.0, beta=1.0, skew="right", index=None, columns=None):
        self.mu = mu
        self.beta = beta
        self.skew = skew

        if skew not in ["right", "left"]:
            raise ValueError('skew parameter must be either "right" or "left".')

        super().__init__(index=index, columns=columns)

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        For i.i.d. Gumbel :math:`X, Y` with scale :math:`\beta`, :math:`X - Y` is
        logistic with scale :math:`\beta`, so :math:`\mathbb{E}|X - Y| = 2\beta\log 2`,
        for either skew.
        """
        energy_arr = 2 * self._bc_params["beta"] * np.log(2)
        if np.ndim(energy_arr) > 1:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Right skew: :math:`\mathbb{E}|X - x| = \mu + \beta\gamma - x
        + 2\beta E_1(e^{-z})`, with :math:`z = (x - \mu)/\beta`, see
        ``_gumbel_r_energy_x``. Left skew: :math:`-X` is right-skewed with
        location :math:`-\mu`, so the same formula applies to :math:`-\mu, -x`.
        """
        mu = self._bc_params["mu"]
        beta = self._bc_params["beta"]
        if self.skew == "right":
            energy_arr = _gumbel_r_energy_x(mu, beta, x)
        else:
            energy_arr = _gumbel_r_energy_x(-mu, beta, -x)
        if np.ndim(energy_arr) > 1:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _get_scipy_object(self) -> rv_continuous:
        if self.skew == "right":
            return gumbel_r
        elif self.skew == "left":
            return gumbel_l

    def _get_scipy_param(self):
        mu = self._bc_params["mu"]
        beta = self._bc_params["beta"]

        return [], {"loc": mu, "scale": beta}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"mu": [[1, 1], [2, 3], [4, 5]], "beta": 3, "skew": "right"}
        params2 = {
            "mu": 2,
            "beta": 3,
            "skew": "left",
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"mu": 1.5, "beta": 2.1}

        return [params1, params2, params3]
