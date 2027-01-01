"""F probability distribution for skpro."""

from scipy.stats import f, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class FDist(_ScipyAdapter):
    r"""F (Fisher-Snedecor) probability distribution.

    The F-distribution (Fisher-Snedecor distribution) is a continuous probability
    distribution that arises frequently as the null distribution of a test statistic,
    especially in ANOVA. It is parameterized by two degrees of freedom parameters
    :math:`d_1 > 0` (``dfn``, numerator) and :math:`d_2 > 0` (``dfd``, denominator).
    Its probability density function (PDF) is:

    .. math::
        f(x; d_1, d_2) =
        \frac{\sqrt{\frac{(d_1 x)^{d_1} d_2^{d_2}}{(d_1 x + d_2)^{d_1 + d_2}}}}
        {x \cdot B\left(\frac{d_1}{2}, \frac{d_2}{2}\right)}, \quad x > 0

    where :math:`B` is the beta function.

    Parameters
    ----------
    dfn : float
        Degrees of freedom numerator
    dfd : float
        Degrees of freedom denominator

    References
    ----------
    .. [1] SciPy documentation, ``scipy.stats.f``.
       https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.f.html

    Examples
    --------
    >>> from skpro.distributions import FDist
    >>>
    >>> d = FDist(dfn=5, dfd=2)
    """

    _tags = {
        "authors": ["arnavk23"],
        "distr:measuretype": "continuous",
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by (see ``scipy.stats.f``):

    .. math::
        f(x; d_1, d_2) =
        \frac{\sqrt{\frac{(d_1 x)^{d_1} d_2^{d_2}}{(d_1 x + d_2)^{d_1 + d_2}}}}
        {x \, B\left(\frac{d_1}{2}, \frac{d_2}{2}\right)}, \quad x > 0

    where :math:`d_1` is ``dfn``, :math:`d_2` is ``dfd``, and :math:`B` is
    the beta function.
    """,
        "log_pdf": r"""
    The log probability density function is given by (taking the natural
    logarithm of the PDF; see ``scipy.stats.f``):

    .. math::
        \log f(x; d_1, d_2) = \frac{d_1}{2}\log(d_1) + \frac{d_2}{2}\log(d_2)
        + \left(\frac{d_1}{2} - 1\right)\log(x)
        - \frac{d_1 + d_2}{2}\log(d_1 x + d_2)
        - \log B\left(\frac{d_1}{2}, \frac{d_2}{2}\right), \quad x > 0

    where :math:`d_1` is ``dfn``, :math:`d_2` is ``dfd``, and :math:`B` is
    the beta function.
    """,
        "cdf": r"""
    The cumulative distribution function is given by (see ``scipy.stats.f``):

    .. math::
        F(x; d_1, d_2) = I_{\frac{d_1 x}{d_1 x + d_2}}
        \left(\frac{d_1}{2}, \frac{d_2}{2}\right), \quad x > 0

    where :math:`d_1` is ``dfn``, :math:`d_2` is ``dfd``, and :math:`I_z(a, b)`
    is the regularized incomplete beta function.
    """,
        "ppf": r"""
    The quantile function (inverse CDF) satisfies (see ``scipy.stats.f``):

    .. math::
        I_{\frac{d_1 F^{-1}(p)}{d_1 F^{-1}(p) + d_2}}
        \left(\frac{d_1}{2}, \frac{d_2}{2}\right) = p, \quad p \in [0, 1)

    where :math:`d_1` is ``dfn``, :math:`d_2` is ``dfd``, and :math:`I_z(a, b)`
    is the regularized incomplete beta function.
    """,
        "mean": r"""
    The expected value is given by (for :math:`d_2 > 2`; see ``scipy.stats.f``):

    .. math::
        \mathbb{E}[X] = \frac{d_2}{d_2 - 2}

    where :math:`d_2` is ``dfd``.
    """,
        "var": r"""
    The variance is given by (for :math:`d_2 > 4`; see ``scipy.stats.f``):

    .. math::
        \mathrm{Var}(X) = \frac{2 d_2^2 (d_1 + d_2 - 2)}{d_1 (d_2 - 2)^2 (d_2 - 4)}

    where :math:`d_1` is ``dfn`` and :math:`d_2` is ``dfd``.
    """,
    }

    def __init__(self, dfn, dfd, index=None, columns=None):
        self.dfn = dfn
        self.dfd = dfd
        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return f

    def _get_scipy_param(self):
        dfn = self._bc_params["dfn"]
        dfd = self._bc_params["dfd"]
        return [], {"dfn": dfn, "dfd": dfd}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for FDist."""
        params1 = {"dfn": 5.0, "dfd": 2.0}
        params2 = {"dfn": 10.0, "dfd": 5.0}
        return [params1, params2]
