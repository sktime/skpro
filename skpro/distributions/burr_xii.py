"""Burr XII probability distribution for skpro."""

from scipy.stats import burr12, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class BurrXII(_ScipyAdapter):
    r"""Burr XII probability distribution.

    The Burr XII distribution is a continuous probability distribution with two
    shape parameters $c > 0$, $d > 0$ and a scale parameter $s > 0$.
    Its probability density function (PDF) is:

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

    # documentation hooks for formula injection
    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x) = \frac{c d}{s} \left(\frac{x}{s}\right)^{c - 1}
        \left[1 + \left(\frac{x}{s}\right)^c\right]^{-d - 1},
        \quad x > 0

    where :math:`c` and :math:`d` are the shape parameters
    ``c`` and ``d``, and :math:`s` is the scale parameter
    ``scale``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \log c + \log d - \log s
        + (c - 1) \log\left(\frac{x}{s}\right)
        - (d + 1) \log\left[1 + \left(\frac{x}{s}\right)^c\right],
        \quad x > 0

    where :math:`c` and :math:`d` are the shape parameters
    ``c`` and ``d``, and :math:`s` is the scale parameter
    ``scale``.
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = 1 - \left[1 + \left(\frac{x}{s}\right)^c\right]^{-d},
        \quad x \geq 0

    where :math:`c` and :math:`d` are the shape parameters
    ``c`` and ``d``, and :math:`s` is the scale parameter
    ``scale``.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = s \left[(1 - p)^{-1 / d} - 1\right]^{1 / c},
        \quad 0 \leq p < 1

    where :math:`c` and :math:`d` are the shape parameters
    ``c`` and ``d``, and :math:`s` is the scale parameter
    ``scale``.
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = s \,
        \frac{\Gamma\left(1 + \frac{1}{c}\right)
        \Gamma\left(d - \frac{1}{c}\right)}{\Gamma(d)},
        \quad c d > 1

    where :math:`\Gamma` is the gamma function, :math:`c` and :math:`d`
    are the shape parameters ``c`` and ``d``, and :math:`s` is the scale
    parameter ``scale``.
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = s^2 \left[
        \frac{\Gamma\left(1 + \frac{2}{c}\right)
        \Gamma\left(d - \frac{2}{c}\right)}{\Gamma(d)}
        - \left(
        \frac{\Gamma\left(1 + \frac{1}{c}\right)
        \Gamma\left(d - \frac{1}{c}\right)}{\Gamma(d)}
        \right)^2 \right],
        \quad c d > 2

    where :math:`c` and :math:`d` are the shape parameters
    ``c`` and ``d``, and :math:`s` is the scale parameter
    ``scale``.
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
