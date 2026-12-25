# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Log-Laplace probability distribution."""

import numpy as np
import pandas as pd
from scipy.stats import loglaplace, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class LogLaplace(_ScipyAdapter):
    r"""Log-Laplace distribution.

    Most methods wrap ``scipy.stats.loglaplace``.

    This distribution is univariate, without correlation between dimensions
    for the array-valued case.

    The log-Laplace distribution is a continuous probability distribution obtained by
    taking the logarithm of the Laplace distribution, commonly used in finance and
    hydrology due to its heavy tails and asymmetry.

    The log-Laplace distribution is parametrized by the scale parameter
    :math:`\c`, such that the pdf is

    .. math:: f(x) = \frac{c}{2} x^{c-1}, \quad 0<x<1

    and

    .. math:: f(x) = \frac{c}{2} x^{-c-1}, \quad x >= 1

    The scale parameter :math:`c` is represented by the parameter ``c``.

    Parameters
    ----------
    scale : float or array of float (1D or 2D), must be positive
        scale parameter of the log-Laplace distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.loglaplace import LogLaplace
    >>>
    >>> ll = LogLaplace(scale=1)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["SaiRevanth25"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, scale, index=None, columns=None):
        self.scale = scale

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return loglaplace

    def _get_scipy_param(self):
        scale = self._bc_params["scale"]
        return [scale], {}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Computed analytically for :math:`c > 1` as
        :math:`\frac{6c^3}{(c^2 - 1)(4c^2 - 1)}`;
        returns :math:`\infty` for :math:`c \le 1`.
        """
        c = np.asarray(self._bc_params["scale"], dtype=float)
        finite = c > 1.0
        safe_c = np.where(finite, c, 2.0)
        inv_c2 = (1.0 / safe_c) ** 2
        energy_arr = np.where(
            finite,
            6.0 / (safe_c * (1.0 - inv_c2) * (4.0 - inv_c2)),
            np.inf,
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Computed analytically for :math:`c > 1`;
        returns :math:`\infty` for :math:`c \le 1`.
        """
        c = np.asarray(self._bc_params["scale"], dtype=float)
        finite = c > 1.0
        safe_c = np.where(finite, c, 2.0)
        mean = 1.0 / (1.0 - (1.0 / safe_c) ** 2)
        x_arr = np.asarray(x, dtype=float)
        pos = x_arr > 0.0
        lt_one = pos & (x_arr < 1.0)
        safe_x = np.where(pos, x_arr, 1.0)
        is_inf = np.isposinf(safe_x)
        fin_x = np.where(is_inf, 1.0, safe_x)
        log_x = np.log(fin_x)

        cdf_lo = 0.5 * np.exp(safe_c * log_x)
        part_lo = 0.5 * (safe_c / (safe_c + 1.0)) * np.exp((safe_c + 1.0) * log_x)
        cdf_hi = 1.0 - 0.5 * np.exp(-safe_c * log_x)
        part_hi = 0.5 * (safe_c / (safe_c + 1.0)) + 0.5 * (safe_c / (safe_c - 1.0)) * (
            -np.expm1((1.0 - safe_c) * log_x)
        )

        cdf_val = np.where(lt_one, cdf_lo, cdf_hi)
        part = np.where(lt_one, part_lo, part_hi)
        inside = fin_x * (2.0 * cdf_val - 1.0) + mean - 2.0 * part
        energy_pos = np.where(is_inf, np.inf, inside)
        energy_arr = np.where(finite, np.where(pos, energy_pos, mean - x_arr), np.inf)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"scale": [[1, 2], [3, 4]]}
        params2 = {
            "scale": 1,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"scale": 2}
        return [params1, params2, params3]
