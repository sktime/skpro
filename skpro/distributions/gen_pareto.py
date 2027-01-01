"""Generalized Pareto probability distribution for skpro."""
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
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "broadcast_init": "on",
    }

    # documentation hooks for formula injection
    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x) = \frac{1}{s}
        \left(1 + c \frac{x - \mu}{s}\right)^{-1 / c - 1}

    for :math:`c \neq 0`, and by
    :math:`f(x) = \frac{1}{s} e^{-(x - \mu) / s}` for
    :math:`c = 0`. Here :math:`c` is the shape parameter
    ``c``, :math:`s` is the scale parameter ``scale``, and
    :math:`\mu` is the location parameter ``mu``. The support
    is :math:`x \geq \mu` for :math:`c \geq 0`, and
    :math:`\mu \leq x \leq \mu - s / c` for :math:`c < 0`.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = -\log s
        - \left(\frac{1}{c} + 1\right)
        \log\left(1 + c \frac{x - \mu}{s}\right)

    for :math:`c \neq 0`, and by
    :math:`\log f(x) = -\log s - (x - \mu) / s` for
    :math:`c = 0`, on the support stated for the pdf.
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = 1 - \left(1 + c \frac{x - \mu}{s}\right)^{-1 / c}

    for :math:`c \neq 0`, and by
    :math:`F(x) = 1 - e^{-(x - \mu) / s}` for :math:`c = 0`,
    on the support stated for the pdf.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = \mu + \frac{s}{c}
        \left[(1 - p)^{-c} - 1\right]

    for :math:`c \neq 0`, and by
    :math:`F^{-1}(p) = \mu - s \log(1 - p)` for
    :math:`c = 0`, where :math:`0 \leq p < 1`.
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \mu + \frac{s}{1 - c},
        \quad c < 1
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \frac{s^2}{(1 - c)^2 (1 - 2 c)},
        \quad c < \frac{1}{2}
    """,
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
        import numpy as np

        c = self._bc_params["c"]
        mu = self._bc_params["mu"]
        scale = self._bc_params["scale"]
        v = genpareto.var(c, loc=mu, scale=scale)
        return np.where(np.isnan(v), np.inf, v)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for GeneralizedPareto."""
        params1 = {"c": 0.5, "scale": 1.0, "mu": 0.0}
        params2 = {"c": 1.0, "scale": 2.0, "mu": 1.0}
        return [params1, params2]
