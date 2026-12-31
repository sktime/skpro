"""Fatigue-life (Birnbaum–Saunders) probability distribution for skpro."""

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
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x; c, s) = \frac{\sqrt{x/s} + \sqrt{s/x}}{2 c x}
        \phi\left(\frac{\sqrt{x/s} - \sqrt{s/x}}{c}\right), \quad x > 0
    """,
        "log_pdf": r"""
    The log probability density function is given by:

    .. math::
        \log f(x; c, s) = \log\left(\sqrt{x/s} + \sqrt{s/x}\right)
        - \log(2 c x) - \frac{1}{2}\log(2\pi)
        - \frac{(\sqrt{x/s} - \sqrt{s/x})^2}{2 c^2}, \quad x > 0
    """,
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x; c, s) = \Phi\left(\frac{\sqrt{x/s} - \sqrt{s/x}}{c}\right),
        \quad x > 0
    """,
        "ppf": r"""
    The quantile function (inverse CDF) is given by:

    .. math::
        F^{-1}(p; c, s) = \frac{s}{4}\left(
            c \, z_p + \sqrt{c^2 z_p^2 + 4}
        \right)^2, \quad z_p = \Phi^{-1}(p), \; p \in (0, 1)
    """,
        "mean": r"""
    The expected value is given by:

    .. math::
        \mathbb{E}[X] = s \left(1 + \frac{c^2}{2}\right)
    """,
        "var": r"""
    The variance is given by:

    .. math::
        \mathrm{Var}(X) = s^2 c^2 \left(1 + \frac{5 c^2}{4}\right)
    """,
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

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for FatigueLife."""
        params1 = {"c": 2.0, "scale": 1.0}
        params2 = {"c": 1.5, "scale": 2.0}
        return [params1, params2]
