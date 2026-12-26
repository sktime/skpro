"""Fatigue-life (Birnbaum–Saunders) probability distribution for skpro."""

import numpy as np
from scipy.integrate import quad
from scipy.stats import fatiguelife, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class FatigueLife(_ScipyAdapter):
    r"""Fatigue-life (Birnbaum–Saunders) probability distribution.

    The fatigue-life (Birnbaum–Saunders) distribution is a continuous probability
    distribution used to model failure times under cyclic stress. It is parameterized
    by a shape parameter $c > 0$ and a scale parameter $s > 0$. Its probability
    density function (PDF) is:

    .. math::
        f(x; c, s) = \frac{1}{2 c s \sqrt{2 \pi}}
        \left( \frac{\sqrt{x/s} + \sqrt{s/x}}{x} \right)
        \exp\left( -\frac{(\sqrt{x/s} - \sqrt{s/x})^2}{2 c^2} \right),
        \quad x > 0

    Parameters
    ----------
    c : float
        Shape parameter
    scale : float
        Scale parameter

    Examples
    --------
    >>> from skpro.distributions import FatigueLife
    >>>
    >>> d = FatigueLife(c=2, scale=1)
    """

    _tags = {
        "authors": ["arnavk23"],
        "distr:measuretype": "continuous",
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "broadcast_init": "on",
    }

    def __init__(self, c, scale=1.0, index=None, columns=None):
        self.c = c
        self.scale = scale
        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return fatiguelife

    def _get_scipy_param(self):
        c = self._bc_params["c"]
        scale = self._bc_params["scale"]
        return [], {"c": c, "scale": scale}

    def _pdf(self, x):
        c = self._bc_params["c"]
        scale = self._bc_params["scale"]
        return fatiguelife.pdf(x, c, scale=scale)

    def _cdf(self, x):
        c = self._bc_params["c"]
        scale = self._bc_params["scale"]
        return fatiguelife.cdf(x, c, scale=scale)

    def _ppf(self, p):
        c = self._bc_params["c"]
        scale = self._bc_params["scale"]
        return fatiguelife.ppf(p, c, scale=scale)

    def _mean(self):
        c = self._bc_params["c"]
        scale = self._bc_params["scale"]
        return fatiguelife.mean(c, scale=scale)

    def _var(self):
        c = self._bc_params["c"]
        scale = self._bc_params["scale"]
        return fatiguelife.var(c, scale=scale)

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Uses deterministic 1D quadrature on the unit-scale distribution:
        :math:`\mathbb{E}[|X - Y|] = 2 s \int_0^\infty F_0(t)(1 - F_0(t))\,dt`.
        """
        c = np.asarray(self._bc_params["c"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)

        def self_energy_cell(ci, si):
            integral, _ = quad(
                lambda t: fatiguelife.cdf(t, ci) * fatiguelife.sf(t, ci),
                0.0,
                np.inf,
                limit=200,
                epsabs=1e-11,
                epsrel=1e-10,
            )
            return 2.0 * si * integral

        vec_energy = np.vectorize(self_energy_cell, otypes=[float])
        energy_arr = vec_energy(c, scale)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Uses :math:`\mathbb{E}[|X - x|] = \mathbb{E}[X] - x + 2 \int_0^x F(t)\,dt`
        (with :math:`\mathbb{E}[X] - x` for :math:`x \le 0`).
        """
        c = np.asarray(self._bc_params["c"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        x_arr = np.asarray(x, dtype=float)

        def energy_x_cell(ci, si, xi):
            mean = si * (1.0 + 0.5 * ci**2)
            if xi <= 0.0:
                return mean - xi
            integral, _ = quad(
                lambda t: fatiguelife.cdf(t, ci, scale=si),
                0.0,
                xi,
                limit=200,
                epsabs=1e-11,
                epsrel=1e-10,
            )
            return mean - xi + 2.0 * integral

        vec_energy = np.vectorize(energy_x_cell, otypes=[float])
        energy_arr = vec_energy(c, scale, x_arr)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for FatigueLife."""
        params1 = {"c": 2.0, "scale": 1.0}
        params2 = {"c": 1.5, "scale": 2.0}
        return [params1, params2]
