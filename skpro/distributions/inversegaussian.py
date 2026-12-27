# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Inverse Gaussian probability distribution."""

import numpy as np
import pandas as pd
from scipy.integrate import quad
from scipy.stats import invgauss, norm, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class InverseGaussian(_ScipyAdapter):
    r"""Inverse Gaussian distribution, aka Wald distribution.

    Most methods wrap ``scipy.stats.invgauss``.

    The Inverse Gaussian distribution (Wald) when using SciPy's
    parameterization is specified by a shape parameter ``mu`` and a
    ``scale`` parameter. In SciPy these are the positional and keyword
    parameters of ``scipy.stats.invgauss(mu, scale=scale)``. The
    mean of the distribution is given by ``mean = mu * scale``.

    The pdf in terms of :math:`\mu` = ``mu`` and :math:`\sigma` = ``scale`` is:

    .. math:: f(x; \mu, \sigma) = \sqrt{\frac{\sigma}{2 \pi x^3}}
              \exp\left(-\frac{(x - \mu \sigma)^2}{2 \mu^2 \sigma x}\right)

    Parameters
    ----------
    mu : float or array of float (1D or 2D), must be positive
        shape parameter (dimensionless)
    scale : float or array of float (1D or 2D), must be positive
        scale parameter (multiplies the distribution)
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.inversegaussian import InverseGaussian
    >>>
    >>> d = InverseGaussian(mu=1.0, scale=1.0)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["Omswastik-11"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, mu, scale, index=None, columns=None):
        self.mu = mu
        self.scale = scale

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return invgauss

    def _get_scipy_param(self):
        # Pass parameters directly to scipy.stats.invgauss.
        # SciPy's invgauss accepts a shape parameter `mu` and a keyword  `scale`.
        mu = self._bc_params["mu"]
        scale = self._bc_params["scale"]

        return [mu], {"scale": scale}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Uses deterministic 1D quadrature on the unit-scale distribution:
        :math:`\mathbb{E}[|X - Y|] = 2 s \int_0^\infty F_0(t)(1 - F_0(t))\,dt`,
        matching the pattern used in ``Gamma``.
        """
        mu = np.asarray(self._bc_params["mu"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)

        def self_energy_cell(m, s):
            opts = {"epsabs": 0, "epsrel": 1e-10, "limit": 200}

            def integrand(v):
                return invgauss.cdf(m * v, mu=m) * invgauss.sf(m * v, mu=m)

            i_lo, _ = quad(integrand, 0.0, 1.0, **opts)
            i_hi, _ = quad(integrand, 1.0, np.inf, **opts)
            return 2.0 * s * m * (i_lo + i_hi)

        vec_energy = np.vectorize(self_energy_cell, otypes=[float])
        energy_arr = vec_energy(mu, scale)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Computed analytically with :math:`z = x / s`,
        :math:`z_1 = (z - \mu) / (\mu\sqrt{z})`, and
        :math:`z_2 = -(z + \mu) / (\mu\sqrt{z})`:
        :math:`\mathbb{E}[|X - x|] = s\left[(z - \mu)(2\Phi(z_1) - 1)
        + 2(z + \mu) e^{2/\mu}\Phi(z_2)\right]` for :math:`x > 0`,
        and :math:`\mu s - x` for :math:`x \le 0`.
        """
        mu = np.asarray(self._bc_params["mu"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        x_arr = np.asarray(x, dtype=float)
        mean = mu * scale
        pos = x_arr > 0.0
        is_inf = np.isposinf(x_arr)
        fin_x = np.where(pos & ~is_inf, x_arr, scale)
        z = fin_x / scale
        sq = np.sqrt(z)
        z1 = (z - mu) / (mu * sq)
        z2 = -(z + mu) / (mu * sq)
        log_e2 = 2.0 / mu + norm.logcdf(z2)
        e2 = np.exp(np.minimum(log_e2, 0.0))
        inside = scale * ((z - mu) * (2.0 * norm.cdf(z1) - 1.0) + 2.0 * (z + mu) * e2)
        energy_pos = np.where(is_inf, np.inf, inside)
        energy_arr = np.where(pos, energy_pos, mean - x_arr)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"mu": [2, 3.5], "scale": [[1, 1], [2, 3], [4, 5]]}
        params2 = {
            "mu": 2.5,
            "scale": 1.5,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"mu": 3.0, "scale": 2.0}

        return [params1, params2, params3]
