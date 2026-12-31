"""Burr XII probability distribution for skpro."""

import numpy as np
from scipy.special import betainc, betaln, expit
from scipy.stats import burr12, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class BurrXII(_ScipyAdapter):
    r"""Burr XII probability distribution.

    The Burr XII distribution is a continuous probability distribution with two
    shape parameters $c > 0$, $d > 0$ and a scale parameter $s > 0$.
    Its probability density function (PDF) is:

    .. math::
        f(x; c, d, s) = \frac{c d}{s} \left(\frac{x}{s}\right)^{c-1}
        \left[1 + \left(\frac{x}{s}\right)^c\right]^{-d-1}, \quad x > 0

    Parameters
    ----------
    c : float
        Shape parameter
    d : float
        Shape parameter
    scale : float
        Scale parameter

    Examples
    --------
    >>> from skpro.distributions import BurrXII
    >>>
    >>> d = BurrXII(c=2, d=3, scale=1)
    """

    _tags = {
        "authors": ["arnavk23"],
        "distr:measuretype": "continuous",
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "broadcast_init": "on",
    }

    def __init__(self, c, d, scale=1.0, index=None, columns=None):
        self.c = c
        self.d = d
        self.scale = scale
        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return burr12

    def _get_scipy_param(self):
        c = self._bc_params["c"]
        d = self._bc_params["d"]
        scale = self._bc_params["scale"]
        return [], {"c": c, "d": d, "scale": scale}

    def _pdf(self, x):
        c = self._bc_params["c"]
        d = self._bc_params["d"]
        scale = self._bc_params["scale"]
        return burr12.pdf(x, c, d, scale=scale)

    def _cdf(self, x):
        c = self._bc_params["c"]
        d = self._bc_params["d"]
        scale = self._bc_params["scale"]
        return burr12.cdf(x, c, d, scale=scale)

    def _ppf(self, p):
        c = self._bc_params["c"]
        d = self._bc_params["d"]
        scale = self._bc_params["scale"]
        return burr12.ppf(p, c, d, scale=scale)

    def _mean(self):
        c = self._bc_params["c"]
        d = self._bc_params["d"]
        scale = self._bc_params["scale"]
        return burr12.mean(c, d, scale=scale)

    def _var(self):
        c = self._bc_params["c"]
        d = self._bc_params["d"]
        scale = self._bc_params["scale"]
        return burr12.var(c, d, scale=scale)

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Computed analytically for :math:`cd > 1` via Beta functions;
        returns :math:`\infty` for :math:`cd \le 1`.
        """
        c = np.asarray(self._bc_params["c"], dtype=float)
        d = np.asarray(self._bc_params["d"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        finite = c * d > 1.0
        safe_d = np.where(finite, d, 2.0 / c)
        log_t1 = betaln(safe_d - 1.0 / c, 1.0 / c)
        log_t2 = betaln(2.0 * safe_d - 1.0 / c, 1.0 / c)
        energy_arr = np.where(
            finite,
            (2.0 * scale / c) * np.exp(log_t1) * (-np.expm1(log_t2 - log_t1)),
            np.inf,
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Computed analytically for :math:`cd > 1` via regularized incomplete
        Beta functions; returns :math:`\infty` for :math:`cd \le 1`.
        """
        c = np.asarray(self._bc_params["c"], dtype=float)
        d = np.asarray(self._bc_params["d"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        finite = c * d > 1.0
        safe_d = np.where(finite, d, 2.0 / c)
        mean = (scale / c) * np.exp(betaln(safe_d - 1.0 / c, 1.0 / c))
        x_arr = np.asarray(x, dtype=float)
        pos = x_arr > 0.0
        safe_x = np.where(pos, x_arr, scale)
        is_inf = np.isposinf(safe_x)
        fin_x = np.where(is_inf, scale, safe_x)
        log_ratio = c * (np.log(scale) - np.log(fin_x))
        u = np.where(is_inf, 1.0, expit(-log_ratio))
        sf = np.where(is_inf, 0.0, expit(log_ratio))
        log_sf = np.where(sf > 0.0, np.log(np.where(sf > 0.0, sf, 1.0)), -np.inf)
        cdf_val = np.where(is_inf, 1.0, -np.expm1(safe_d * log_sf))
        part = mean * betainc(1.0 + 1.0 / c, safe_d - 1.0 / c, u)
        inside = fin_x * (2.0 * cdf_val - 1.0) + mean - 2.0 * part
        energy_pos = np.where(is_inf, np.inf, inside)
        energy_arr = np.where(finite, np.where(pos, energy_pos, mean - x_arr), np.inf)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for BurrXII."""
        params1 = {"c": 2.0, "d": 3.0, "scale": 1.0}
        params2 = {"c": 4.0, "d": 2.0, "scale": 2.0}
        return [params1, params2]
