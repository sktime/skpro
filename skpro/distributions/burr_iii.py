"""Burr III probability distribution for skpro."""

import numpy as np
from scipy.special import betainc, betaln, expit
from scipy.stats import burr, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class BurrIII(_ScipyAdapter):
    r"""Burr III probability distribution.

    The Burr III distribution is a continuous probability distribution with two
    shape parameters $c > 0$ and $d > 0$ and a scale parameter $s > 0$.
    Its probability density function (PDF) is:

    .. math::
        f(x; c, d, s) = \frac{c d}{s} \left(\frac{x}{s}\right)^{-c-1}
        \left[1 + \left(\frac{x}{s}\right)^{-c}\right]^{-d-1}, \quad x > 0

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
    >>> from skpro.distributions import BurrIII
    >>>
    >>> d = BurrIII(c=2, d=3, scale=1)
    """

    _tags = {
        "authors": ["arnavk23"],
        "distr:measuretype": "continuous",
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "broadcast_init": "on",
    }

    def __init__(self, c, d=1.0, scale=1.0, index=None, columns=None):
        self.c = c
        self.d = d
        self.scale = scale
        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return burr

    def _get_scipy_param(self):
        c = self._bc_params["c"]
        d = self._bc_params["d"]
        scale = self._bc_params["scale"]
        return [], {"c": c, "d": d, "scale": scale}

    def _var(self):
        """Return the variance of the Burr III distribution.

        Variance is infinite for c <= 2 (second moment diverges), else finite.
        Note: Returns inf for c=2 (mathematically correct) when scipy returns nan.
        """
        import numpy as np

        c = self.c if hasattr(self, "c") else self._bc_params["c"]
        if c <= 2:
            return np.inf
        return super()._var()

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Computed analytically for :math:`c > 1` via Beta functions;
        returns :math:`\infty` for :math:`c \le 1`.
        """
        c = np.asarray(self._bc_params["c"], dtype=float)
        d = np.asarray(self._bc_params["d"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        finite = c > 1.0
        safe_c = np.where(finite, c, 2.0)
        log_t1 = betaln(2.0 * d + 1.0 / safe_c, 1.0 - 1.0 / safe_c)
        log_t2 = betaln(d + 1.0 / safe_c, 1.0 - 1.0 / safe_c)
        energy_arr = np.where(
            finite,
            2.0 * scale * d * (2.0 * np.exp(log_t1) - np.exp(log_t2)),
            np.inf,
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Computed analytically for :math:`c > 1` via regularized incomplete
        Beta functions; returns :math:`\infty` for :math:`c \le 1`.
        """
        c = np.asarray(self._bc_params["c"], dtype=float)
        d = np.asarray(self._bc_params["d"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        finite = c > 1.0
        safe_c = np.where(finite, c, 2.0)
        mean = scale * d * np.exp(betaln(d + 1.0 / safe_c, 1.0 - 1.0 / safe_c))
        x_arr = np.asarray(x, dtype=float)
        pos = x_arr > 0.0
        safe_x = np.where(pos, x_arr, scale)
        is_inf = np.isposinf(safe_x)
        fin_x = np.where(is_inf, scale, safe_x)
        w = np.where(is_inf, 1.0, expit(safe_c * (np.log(fin_x) - np.log(scale))))
        cdf_val = np.power(w, d)
        part = mean * betainc(d + 1.0 / safe_c, 1.0 - 1.0 / safe_c, w)
        inside = fin_x * (2.0 * cdf_val - 1.0) + mean - 2.0 * part
        energy_pos = np.where(is_inf, np.inf, inside)
        energy_arr = np.where(finite, np.where(pos, energy_pos, mean - x_arr), np.inf)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for BurrIII."""
        params1 = {"c": 2.0, "d": 3.0, "scale": 1.0}
        params2 = {"c": 3.0, "d": 2.0, "scale": 2.0}
        return [params1, params2]
