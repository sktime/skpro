# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Gompertz probability distribution."""

__author__ = ["abdulsobur"]

import numpy as np
import pandas as pd
from scipy.special import exp1
from scipy.stats import gompertz, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


def _scaled_exp1(c, factor=1):
    """Return H(z) = exp(z) E1(z) at z = factor * c without overflow."""
    c = np.asarray(c, dtype=float)
    result = np.empty_like(c)
    small = c < 500 / factor
    z = factor * c[small]
    result[small] = np.exp(z) * exp1(z)

    # H(z) ~ sum (-1)^k k! / z^(k+1). For z >= 500 the first omitted
    # term is at most 7! / 500^7 times the leading term (about 6e-16).
    inv_z = (1 / factor) / c[~small]
    result[~small] = np.polyval([720, -120, 24, -6, 2, -1, 1, 0], inv_z)
    return result


class Gompertz(_ScipyAdapter):
    r"""Gompertz distribution.

    Most methods wrap ``scipy.stats.gompertz``.

    The Gompertz distribution is parametrized by shape parameter :math:`c`
    and scale parameter :math:`b`, such that the pdf in standardized form is

    .. math:: f(x, c) = c \exp(x) \exp(-c (e^x - 1))

    for :math:`x \ge 0` and :math:`c > 0`.

    Parameters
    ----------
    c : float or array of float (1D or 2D)
        shape parameter of the distribution, must be positive
    scale : float or array of float (1D or 2D), default=1
        scale parameter of the distribution, must be positive
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.gompertz import Gompertz
    >>>
    >>> d = Gompertz(c=[[1, 1], [2, 3], [4, 5]], scale=2)
    """

    _tags = {
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, c, scale=1, index=None, columns=None):
        self.c = c
        self.scale = scale

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return gompertz

    def _get_scipy_param(self):
        c = self._bc_params["c"]
        scale = self._bc_params["scale"]

        return [], {"c": c, "scale": scale}

    def _energy_self(self):
        """Compute E|X-Y| for independent copies X and Y."""
        c = self._bc_params["c"]
        scale = self._bc_params["scale"]
        # E[X] = scale * H(c), and min(X, Y) has shape 2c.
        energy = 2 * (_scaled_exp1(c) - _scaled_exp1(c, factor=2)) * scale
        return energy.sum(axis=1) if self.ndim else energy

    def _energy_x(self, x):
        """Compute E|X-x| by integrating the survival function above x."""
        c = np.asarray(self._bc_params["c"], dtype=float)
        x = np.asarray(x, dtype=float)
        scale = self._bc_params["scale"]
        # For x >= 0, E[(X-x)+] = scale * exp(-t) * H(c+t),
        # where t = c * expm1(x / scale). For x < 0, E|X-x| = E[X] - x.
        with np.errstate(over="ignore"):
            z = np.maximum(x, 0.0) / scale
        mean = _scaled_exp1(c)
        log_c = np.log(c)
        tail = np.zeros_like(c)
        # When c * exp(z) is tiny, the integral of the CDF up to z is
        # bounded by c * expm1(z). Avoid rounding a subnormal tail argument.
        tiny = log_c + z < np.log(np.finfo(float).eps)
        tail[tiny] = mean[tiny] - z[tiny]

        # exp(-t) rounds to zero beyond t = 746. Compare in log space
        # and split expm1(z) in half for tiny c where exp(z) can overflow.
        keep = ~tiny & (z <= np.logaddexp(0.0, np.log(746.0) - log_c))
        half = np.expm1(z[keep] / 2)
        t = c[keep] * half * (half + 2)
        tail[keep] = np.exp(-t) * _scaled_exp1(c[keep] + t)
        energy = np.abs(x) + scale * (2 * tail - mean)
        return energy.sum(axis=1) if self.ndim else energy

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {"c": [[1, 1], [2, 3], [4, 5]], "scale": 2}
        params2 = {
            "c": 1.5,
            "scale": 2.5,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        params3 = {"c": 2.1, "scale": 1.2}

        return [params1, params2, params3]
