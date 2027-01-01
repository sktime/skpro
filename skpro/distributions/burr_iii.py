"""Burr III probability distribution for skpro."""

from scipy.stats import burr, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class BurrIII(_ScipyAdapter):
    r"""Burr III probability distribution.

    The Burr III distribution is a continuous probability distribution with two
    shape parameters :math:`c > 0` and :math:`d > 0` and a scale parameter
    :math:`s > 0` (``scale``). Its probability density function (PDF) is:

    .. math::
        f(x; c, d, s) = \frac{c d}{s} \left(\frac{x}{s}\right)^{-c-1}
        \left[1 + \left(\frac{x}{s}\right)^{-c}\right]^{-d-1}, \quad x > 0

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
    .. [1] SciPy documentation, ``scipy.stats.burr``.
       https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.burr.html

    Examples
    --------
    >>> from skpro.distributions import BurrIII
    >>>
    >>> d = BurrIII(c=2, d=3, scale=1)
    """

    _tags = {
        "authors": ["arnavk23"],
        "distr:measuretype": "continuous",
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by (see ``scipy.stats.burr``):

    .. math::
        f(x; c, d, s) = \frac{c d}{s} \left(\frac{x}{s}\right)^{-c - 1}
        \left(1 + \left(\frac{x}{s}\right)^{-c}\right)^{-d - 1},
        \quad x > 0

    where :math:`s` is the ``scale`` parameter.
    """,
        "log_pdf": r"""
    The log probability density function is given by (taking the natural
    logarithm of the PDF; see ``scipy.stats.burr``):

    .. math::
        \log f(x; c, d, s) = \log(c d) - \log(s)
        - (c + 1)\log\left(\frac{x}{s}\right)
        - (d + 1)\log\left(1 + \left(\frac{x}{s}\right)^{-c}\right),
        \quad x > 0

    where :math:`s` is the ``scale`` parameter.
    """,
        "cdf": r"""
    The cumulative distribution function is given by (see ``scipy.stats.burr``):

    .. math::
        F(x; c, d, s) = \left(1 + \left(\frac{x}{s}\right)^{-c}\right)^{-d},
        \quad x > 0

    where :math:`s` is the ``scale`` parameter.
    """,
        "ppf": r"""
    The quantile function (inverse CDF) is obtained by inverting the CDF
    (see ``scipy.stats.burr``):

    .. math::
        F^{-1}(p; c, d, s) = s \left(p^{-1/d} - 1\right)^{-1/c},
        \quad p \in (0, 1)

    where :math:`s` is the ``scale`` parameter.
    """,
        "mean": r"""
    The expected value is given by (for :math:`c > 1`; see ``scipy.stats.burr``):

    .. math::
        \mathbb{E}[X] = s \, d \, B\left(d + \frac{1}{c}, 1 - \frac{1}{c}\right)

    where :math:`s` is the ``scale`` parameter and :math:`B` is the beta function.
    """,
        "var": r"""
    The variance is given by (for :math:`c > 2`; see ``scipy.stats.burr``):

    .. math::
        \mathrm{Var}(X) = s^2 \left[
            d \, B\left(d + \frac{2}{c}, 1 - \frac{2}{c}\right)
            - d^2 B\left(d + \frac{1}{c}, 1 - \frac{1}{c}\right)^2
        \right]

    where :math:`s` is the ``scale`` parameter and :math:`B` is the beta function.
    """,
    }

    def __init__(self, c, d=1.0, scale=1.0, index=None, columns=None):
        self.c = c
        self.d = d
        self.scale = scale
        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return burr

    def _get_scipy_param(self):
        c = self._bc_params["c"]
        d = self._bc_params["d"]
        scale = self._bc_params["scale"]
        return [], {"c": c, "d": d, "scale": scale}

    def _var(self):
        """Return the variance of the Burr III distribution.

        Variance is infinite for c <= 2 (second moment diverges), else finite.
        Note: Returns inf for c=2 (mathematically correct) when scipy returns nan.
        """
        import numpy as np

        c = self.c if hasattr(self, "c") else self._bc_params["c"]
        if c <= 2:
            return np.inf
        return super()._var()

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for BurrIII."""
        params1 = {"c": 2.0, "d": 3.0, "scale": 1.0}
        params2 = {"c": 3.0, "d": 2.0, "scale": 2.0}
        return [params1, params2]
