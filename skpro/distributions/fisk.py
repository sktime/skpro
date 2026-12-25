# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Log-logistic aka Fisk probability distribution."""

import numpy as np
import pandas as pd
from scipy.special import betainc, expit
from scipy.stats import fisk, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Fisk(_ScipyAdapter):
    r"""Fisk distribution, aka log-logistic distribution.

    Most methods wrap ``scipy.stats.fisk``.

    The Fisk distribution is parametrized by a scale parameter :math:`\alpha`
    and a shape parameter :math:`\beta`, such that the cumulative distribution
    function (CDF) is given by:

    .. math:: F(x) = 1 - \left(1 + \frac{x}{\alpha}\right)^{-\beta}\right)^{-1}

    Parameters
    ----------
    alpha : float or array of float (1D or 2D), must be positive
        scale parameter of the distribution
    beta : float or array of float (1D or 2D), must be positive
        shape parameter of the distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.fisk import Fisk
    >>>
    >>> d = Fisk(beta=[[1, 1], [2, 3], [4, 5]], alpha=2)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["fkiraly", "malikrafsan"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, alpha=1, beta=1, index=None, columns=None):
        self.alpha = alpha
        self.beta = beta

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return fisk

    def _get_scipy_param(self):
        alpha = self._bc_params["alpha"]
        beta = self._bc_params["beta"]

        return [], {"c": beta, "scale": alpha}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Computed analytically for :math:`\beta > 1` as
        :math:`\frac{2\alpha\pi}{\beta^2 \sin(\pi/\beta)}`;
        returns :math:`\infty` for :math:`\beta \le 1`.
        """
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        beta = np.asarray(self._bc_params["beta"], dtype=float)
        finite = beta > 1.0
        safe_b = np.where(finite, beta, 2.0)
        energy_arr = np.where(
            finite,
            2.0 * alpha * np.pi / (safe_b**2 * np.sin(np.pi / safe_b)),
            np.inf,
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Computed analytically for :math:`\beta > 1` via regularized incomplete
        Beta functions; returns :math:`\infty` for :math:`\beta \le 1`.
        """
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        beta = np.asarray(self._bc_params["beta"], dtype=float)
        finite = beta > 1.0
        safe_b = np.where(finite, beta, 2.0)
        mean = alpha * np.pi / (safe_b * np.sin(np.pi / safe_b))
        x_arr = np.asarray(x, dtype=float)
        pos = x_arr > 0.0
        safe_x = np.where(pos, x_arr, alpha)
        is_inf = np.isposinf(safe_x)
        fin_x = np.where(is_inf, alpha, safe_x)
        u = np.where(is_inf, 1.0, expit(safe_b * (np.log(fin_x) - np.log(alpha))))
        part = mean * betainc(1.0 + 1.0 / safe_b, 1.0 - 1.0 / safe_b, u)
        inside = fin_x * (2.0 * u - 1.0) + mean - 2.0 * part
        energy_pos = np.where(is_inf, np.inf, inside)
        energy_arr = np.where(finite, np.where(pos, energy_pos, mean - x_arr), np.inf)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"alpha": [[1, 1], [2, 3], [4, 5]], "beta": 3}
        params2 = {
            "alpha": 2,
            "beta": 3,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"alpha": 1.5, "beta": 2.1}

        return [params1, params2, params3]
