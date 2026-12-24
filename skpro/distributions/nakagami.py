# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Nakagami probability distribution."""

__author__ = ["AdityaxDeore"]

import numpy as np
import pandas as pd
from scipy.special import poch
from scipy.stats import nakagami, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Nakagami(_ScipyAdapter):
    r"""Nakagami distribution.

    Most methods wrap ``scipy.stats.nakagami``.

    This distribution is univariate, without correlation between dimensions
    for the array-valued case.

    The Nakagami distribution is supported on non-negative values and is
    commonly used to model fading signal amplitudes. It is parametrized by
    a shape parameter :math:`\nu` (the Nakagami :math:`m` parameter) and a
    scale parameter, such that the pdf is

    .. math:: f(x) = \frac{2 \nu^\nu}{\Gamma(\nu) \, \text{scale}^{2\nu}}
                    x^{2\nu - 1} \exp\left(-\frac{\nu x^2}{\text{scale}^2}\right),
                    \quad x \geq 0

    Note ``scale`` is :math:`\sqrt{\Omega}`, where :math:`\Omega = E[X^2]`,
    so it is not the standard deviation. The location is fixed at 0.

    Special cases: ``nu=0.5`` is the half-normal distribution with
    ``sigma=scale``, and ``nu=1`` is the Rayleigh distribution with
    ``sigma=scale/sqrt(2)``.

    Parameters
    ----------
    nu : float or array of float (1D or 2D), must be positive, default=1.0
        shape parameter of the Nakagami distribution
    scale : float or array of float (1D or 2D), must be positive, default=1.0
        scale parameter of the Nakagami distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.nakagami import Nakagami
    >>>
    >>> d = Nakagami(nu=[[1, 2], [3, 4]], scale=2)
    >>> mean = d.mean()
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["AdityaxDeore"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm", "energy"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    # documentation hooks for formula injection
    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x; \nu, s) = \frac{2 \nu^\nu}{\Gamma(\nu) s^{2\nu}}
        x^{2\nu - 1} \exp\left(-\frac{\nu x^2}{s^2}\right), \quad x \geq 0

    where :math:`\nu` is ``nu`` and :math:`s` is ``scale``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \log 2 + \nu \log \nu - \log \Gamma(\nu)
        - 2\nu \log s + (2\nu - 1) \log x - \frac{\nu x^2}{s^2},
        \quad x > 0
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x; \nu, s) = P\left(\nu, \frac{\nu x^2}{s^2}\right), \quad x \geq 0

    where :math:`P` is the regularized lower incomplete gamma function.
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = s \, \frac{\Gamma(\nu + 1/2)}{\sqrt{\nu} \, \Gamma(\nu)}
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = s^2 \left(1 -
        \frac{\Gamma(\nu + 1/2)^2}{\nu \, \Gamma(\nu)^2}\right)
    """,
    }

    def __init__(self, nu=1.0, scale=1.0, index=None, columns=None):
        self.nu = nu
        self.scale = scale

        super().__init__(index=index, columns=columns)

        for name in ("nu", "scale"):
            values = np.asarray(self._bc_params[name], dtype=float)
            if not np.all(np.isfinite(values)) or np.any(values <= 0):
                raise ValueError(f"`{name}` must be positive and finite.")

    def _get_scipy_object(self) -> rv_continuous:
        return nakagami

    def _get_scipy_param(self):
        nu = np.asarray(self._bc_params["nu"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        return [nu], {"scale": scale}

    def _mean_var_factor(self):
        # scipy's mean/var overflow for large nu (raw gamma ratio), so
        # evaluate m(nu) = Gamma(nu + 1/2) / (sqrt(nu) Gamma(nu)) via the
        # Pochhammer symbol, with an asymptotic branch where 1 - m^2
        # would otherwise cancel. mean = scale * m, var = scale^2 (1 - m^2).
        nu = np.asarray(self._bc_params["nu"], dtype=float)
        # shifted ratio: poch(nu, 0.5) underflows to 0 for tiny nu,
        # while sqrt(nu) / poch(nu + 0.5, 0.5) is the same value
        m = np.sqrt(nu) / poch(nu + 0.5, 0.5)
        var_factor = -np.expm1(2 * np.log(m))

        large = nu >= 1e4
        if np.any(large):
            inv = np.where(large, 1.0 / np.where(large, nu, 1.0), 0.0)
            var_factor_large = 0.25 * inv * (1 - inv / 8 - inv**2 / 32)
            var_factor = np.where(large, var_factor_large, var_factor)
            m = np.where(large, np.sqrt(1 - var_factor_large), m)

        return m, np.maximum(var_factor, 0.0)

    def _mean(self):
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        m, _ = self._mean_var_factor()
        return scale * m

    def _var(self):
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        _, var_factor = self._mean_var_factor()
        # factor first: scale**2 alone can overflow even when the
        # variance itself still fits in a float
        return (scale * np.sqrt(var_factor)) ** 2

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"nu": [[0.5, 1], [2, 3]], "scale": 2}
        params2 = {
            "nu": 1.5,
            "scale": [[1, 2], [3, 4], [5, 6]],
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"nu": 2, "scale": 1.5}
        return [params1, params2, params3]
