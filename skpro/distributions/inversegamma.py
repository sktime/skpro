# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Inverse Gamma probability distribution."""

import numpy as np
import pandas as pd
from scipy.special import gammaincc, gammaln
from scipy.stats import invgamma, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class InverseGamma(_ScipyAdapter):
    r"""Inverse Gamma Distribution.

    Most methods wrap ``scipy.stats.invgamma``.

    The Inverse Gamma Distribution is parameterized by shape :math:`\alpha` and
    scale :math:`\beta`, such that the pdf is

    .. math:: f(x) = \frac{\beta^{\alpha} x^{-\alpha-1} \exp\left(-\frac{\beta}{x}\right)}{\tau(\alpha)}

    where :math:`\tau(\alpha)` is the Gamma function.
    For all positive integers, :math:`\tau(\alpha) = (\alpha-1)!`.

    Parameters
    ----------
    alpha : float or array of float (1D or 2D)
        The shape parameter.
    beta : float or array of float (1D or 2D)
        The scale parameter.
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.inversegamma import InverseGamma
    >>>
    >>> d = InverseGamma(beta=[[1, 1], [2, 3], [4, 5]], alpha=2)
    """  # noqa: E501

    _tags = {
        # packaging info
        # --------------
        "authors": ["meraldoantonio"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, alpha, beta, index=None, columns=None):
        self.alpha = alpha
        self.beta = beta

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return invgamma

    def _get_scipy_param(self):
        alpha = self._bc_params["alpha"]
        beta = self._bc_params["beta"]
        scale = beta

        return [], {"a": alpha, "scale": scale}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Computed analytically for :math:`\alpha > 1`:
        :math:`\mathbb{E}[|X - Y|] = \frac{4\beta}{\alpha - 1}
        \frac{\Gamma(2\alpha - 2)}{2^{2\alpha - 2}\Gamma(\alpha)\Gamma(\alpha - 1)}`;
        returns :math:`\infty` for :math:`\alpha \le 1`.
        """
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        beta = np.asarray(self._bc_params["beta"], dtype=float)
        finite = alpha > 1.0
        safe_a = np.where(finite, alpha, 2.0)
        mean = beta / (safe_a - 1.0)
        log_coef = (
            gammaln(2.0 * safe_a - 2.0)
            - (2.0 * safe_a - 2.0) * np.log(2.0)
            - gammaln(safe_a)
            - gammaln(safe_a - 1.0)
        )
        energy_arr = np.where(finite, 4.0 * mean * np.exp(log_coef), np.inf)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Computed analytically for :math:`\alpha > 1` via regularized upper
        incomplete gamma functions; returns :math:`\infty` for :math:`\alpha \le 1`.
        """
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        beta = np.asarray(self._bc_params["beta"], dtype=float)
        x_arr = np.asarray(x, dtype=float)
        finite = alpha > 1.0
        safe_a = np.where(finite, alpha, 2.0)
        mean = beta / (safe_a - 1.0)
        pos = x_arr > 0.0
        is_inf = np.isposinf(x_arr)
        fin_x = np.where(pos & ~is_inf, x_arr, beta)
        u = beta / fin_x
        cdf_val = gammaincc(safe_a, u)
        part = mean * gammaincc(safe_a - 1.0, u)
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
        params1 = {"alpha": [6, 2.5], "beta": [[1, 1], [2, 3], [4, 5]]}
        params2 = {
            "alpha": 2,
            "beta": 3,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"alpha": 1.5, "beta": 2.1}

        return [params1, params2, params3]
