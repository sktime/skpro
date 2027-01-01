"""Burr XII probability distribution for skpro."""

from scipy.stats import burr12, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class BurrXII(_ScipyAdapter):
    r"""Burr XII probability distribution.

    The Burr XII distribution is a continuous probability distribution with two
    shape parameters :math:`c > 0`, :math:`d > 0` and a scale parameter
    :math:`s > 0` (``scale``). Its probability density function (PDF) is:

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

    References
    ----------
    .. [1] SciPy documentation, ``scipy.stats.burr12``.
       https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.burr12.html

    Examples
    --------
    >>> from skpro.distributions import BurrXII
    >>>
    >>> d = BurrXII(c=2, d=3, scale=1)
    """

    _tags = {
        "authors": ["arnavk23"],
        "distr:measuretype": "continuous",
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by (see ``scipy.stats.burr12``):

    .. math::
        f(x; c, d, s) = \frac{c d}{s} \left(\frac{x}{s}\right)^{c - 1}
        \left(1 + \left(\frac{x}{s}\right)^c\right)^{-d - 1},
        \quad x > 0

    where :math:`s` is the ``scale`` parameter.
    """,
        "log_pdf": r"""
    The log probability density function is given by (taking the natural
    logarithm of the PDF; see ``scipy.stats.burr12``):

    .. math::
        \log f(x; c, d, s) = \log(c d) - \log(s)
        + (c - 1)\log\left(\frac{x}{s}\right)
        - (d + 1)\log\left(1 + \left(\frac{x}{s}\right)^c\right),
        \quad x > 0

    where :math:`s` is the ``scale`` parameter.
    """,
        "cdf": r"""
    The cumulative distribution function is given by (see ``scipy.stats.burr12``):

    .. math::
        F(x; c, d, s) = 1 - \left(1 + \left(\frac{x}{s}\right)^c\right)^{-d},
        \quad x > 0

    where :math:`s` is the ``scale`` parameter.
    """,
        "ppf": r"""
    The quantile function (inverse CDF) is obtained by inverting the CDF
    (see ``scipy.stats.burr12``):

    .. math::
        F^{-1}(p; c, d, s) = s \left((1 - p)^{-1/d} - 1\right)^{1/c},
        \quad p \in [0, 1)

    where :math:`s` is the ``scale`` parameter.
    """,
        "mean": r"""
    The expected value is given by (for :math:`c d > 1`; see ``scipy.stats.burr12``):

    .. math::
        \mathbb{E}[X] = s \, d \, B\left(1 + \frac{1}{c}, d - \frac{1}{c}\right)

    where :math:`s` is the ``scale`` parameter and :math:`B` is the beta function.
    """,
        "var": r"""
    The variance is given by (for :math:`c d > 2`; see ``scipy.stats.burr12``):

    .. math::
        \mathrm{Var}(X) = s^2 \left[
            d \, B\left(1 + \frac{2}{c}, d - \frac{2}{c}\right)
            - d^2 B\left(1 + \frac{1}{c}, d - \frac{1}{c}\right)^2
        \right]

    where :math:`s` is the ``scale`` parameter and :math:`B` is the beta function.
    """,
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

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for BurrXII."""
        params1 = {"c": 2.0, "d": 3.0, "scale": 1.0}
        params2 = {"c": 4.0, "d": 2.0, "scale": 2.0}
        return [params1, params2]
