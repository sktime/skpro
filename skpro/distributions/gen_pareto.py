"""Generalized Pareto probability distribution for skpro."""

import numpy as np
from scipy.stats import genpareto

from skpro.distributions.adapters.scipy import _ScipyAdapter


class GeneralizedPareto(_ScipyAdapter):
    r"""Generalized Pareto probability distribution.

    The Generalized Pareto distribution is parametrized by shape :math:`c`,
    scale :math:`s`, and location :math:`\mu`, such that the pdf is

    .. math:: f(x; c, s, \mu) = \frac{1}{s}\left(1 + c\frac{x-\mu}{s}\right)^{-1/c - 1}

    The location :math:`\mu` is represented by the parameter ``mu``,
    the scale :math:`s` by the parameter ``scale``,
    and the shape by the parameter ``c``.

    Parameters
    ----------
    c : float
        Shape parameter
    scale : float
        Scale parameter
    mu : float or array of float (1D or 2D)
        Location parameter
    index: pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.gen_pareto import GeneralizedPareto
    >>> dist = GeneralizedPareto(c=0.5, scale=1.0, mu=0.0)
    >>> mean = dist.mean()
    """

    _tags = {
        "authors": ["arnavk23", "direkkakkar319-ops"],
        "distr:measuretype": "continuous",
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "broadcast_init": "on",
    }

    def __init__(self, c=0.5, scale=1.0, mu=0.0, index=None, columns=None):
        self.c = c
        self.scale = scale
        self.mu = mu
        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self):
        return genpareto

    def _get_scipy_param(self):
        c = self._bc_params["c"]
        mu = self._bc_params["mu"]
        scale = self._bc_params["scale"]
        return [c], {"loc": mu, "scale": scale}

    def _var(self):
        c = self._bc_params["c"]
        mu = self._bc_params["mu"]
        scale = self._bc_params["scale"]
        v = genpareto.var(c, loc=mu, scale=scale)
        return np.where(np.isnan(v), np.inf, v)

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        For GeneralizedPareto(c, scale, mu):
        - for :math:`c < 1`: :math:`\frac{2 \cdot \mathrm{scale}}{(1 - c)(2 - c)}`
        - for :math:`c \ge 1`: :math:`\infty`
        """
        c = np.asarray(self._bc_params["c"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        safe_c = np.where(c < 1.0, c, 0.0)
        energy_arr = np.where(
            c < 1.0, 2.0 * scale / ((1.0 - safe_c) * (2.0 - safe_c)), np.inf
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        For standardized :math:`Z \sim \mathrm{GeneralizedPareto}(c, 1, 0)` and
        :math:`z = (x - \mu) / s`:
        - for :math:`c \ge 1`: :math:`\infty`
        - for :math:`c = 0`: exponential closed form
        - for :math:`c < 1, c \ne 0`:
          :math:`z - \frac{1}{1-c} + \frac{2}{1-c}(1 + cz)^{1 - 1/c}` on the support
        """
        c = np.asarray(self._bc_params["c"], dtype=float)
        mu = np.asarray(self._bc_params["mu"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        z = (x - mu) / scale

        safe_c = np.where((c < 1.0) & (c != 0.0), c, 0.5)
        mean_z = 1.0 / (1.0 - safe_c)
        upper_z = np.where(safe_c < 0.0, -1.0 / safe_c, np.inf)
        in_support = (z >= 0.0) & (z <= upper_z)
        sz = np.where(in_support, safe_c * z, 0.0)
        at_upper = in_support & (sz <= -1.0)
        safe_sz = np.where(at_upper, 0.0, sz)
        pow_term = np.where(
            at_upper, 0.0, np.exp((1.0 - 1.0 / safe_c) * np.log1p(safe_sz))
        )
        inside_c = z - mean_z + 2.0 * mean_z * pow_term
        energy_c = np.where(
            z <= 0.0, mean_z - z, np.where(z >= upper_z, z - mean_z, inside_c)
        )
        energy_0 = np.where(
            z <= 0.0, 1.0 - z, z - 1.0 + 2.0 * np.exp(-np.maximum(z, 0.0))
        )
        std_energy = np.where(c >= 1.0, np.inf, np.where(c == 0.0, energy_0, energy_c))
        energy_arr = scale * std_energy
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for GeneralizedPareto."""
        params1 = {"c": 0.5, "scale": 1.0, "mu": 0.0}
        params2 = {"c": 1.0, "scale": 2.0, "mu": 1.0}
        return [params1, params2]
