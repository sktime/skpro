"""Fatigue-life (Birnbaum–Saunders) probability distribution for skpro."""

import numpy as np
from scipy.integrate import quad
from scipy.special import ndtr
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

    @staticmethod
    def _dt_dz(z, ci):
        """Jacobian dt/dz for the standard-normal transform of FatigueLife(ci)."""
        w = 0.5 * ci * z
        r = np.hypot(1.0, w)
        s_t = w + r if w >= 0.0 else 1.0 / (r - w)
        return ci * (s_t / r) * s_t

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Uses the standard-normal transformation
        :math:`t(z) = \left(\frac{cz}{2} + \sqrt{1 + (cz/2)^2}\right)^2` so
        :math:`\mathbb{E}[|X - Y|] = 2 s \int_{-\infty}^{\infty}
        \Phi(z)\Phi(-z) \frac{dt}{dz}\,dz` resolves the transition around
        :math:`t = s` for all shape parameters :math:`c > 0`.
        """
        c = np.asarray(self._bc_params["c"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)

        def self_energy_cell(ci, si):
            integral, _ = quad(
                lambda z: ndtr(z) * ndtr(-z) * self._dt_dz(z, ci),
                -15.0,
                15.0,
                limit=200,
                epsabs=0.0,
                epsrel=1e-10,
            )
            return 2.0 * (si * integral)

        vec_energy = np.vectorize(self_energy_cell, otypes=[float])
        energy_arr = vec_energy(c, scale)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Uses the lower-tail identity
        :math:`\mathbb{E}[|X - x|] = (\mathbb{E}[X] - x) + 2 \int_0^x F(t)\,dt`
        for :math:`x \le \mathbb{E}[X]` and the upper-tail identity
        :math:`\mathbb{E}[|X - x|] = (x - \mathbb{E}[X])
        + 2 \int_x^\infty (1 - F(t))\,dt`
        for :math:`x > \mathbb{E}[X]`, evaluated in the standard-normal coordinate.
        """
        c = np.asarray(self._bc_params["c"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        x_arr = np.asarray(x, dtype=float)

        def energy_x_cell(ci, si, xi):
            if np.isnan(xi):
                return np.nan
            if np.isposinf(xi):
                return np.inf
            mean = si * (1.0 + 0.5 * ci**2)
            if xi <= 0.0:
                return mean - xi
            u = xi / si
            zx = ((xi - si) / np.sqrt(xi)) / np.sqrt(si) / ci
            if u <= 1.0 + 0.5 * ci**2:
                hi = min(zx, 15.0)
                if hi <= -15.0:
                    integral = 0.0
                else:
                    integral, _ = quad(
                        lambda z: ndtr(z) * self._dt_dz(z, ci),
                        -15.0,
                        hi,
                        limit=200,
                        epsabs=0.0,
                        epsrel=1e-10,
                    )
                return (mean - xi) + 2.0 * (si * integral)
            lo = max(zx, -15.0)
            if lo >= 15.0:
                integral = 0.0
            else:
                integral, _ = quad(
                    lambda z: ndtr(-z) * self._dt_dz(z, ci),
                    lo,
                    15.0,
                    limit=200,
                    epsabs=0.0,
                    epsrel=1e-10,
                )
            return (xi - mean) + 2.0 * (si * integral)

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
