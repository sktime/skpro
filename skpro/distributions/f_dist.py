"""F probability distribution for skpro."""

from scipy.stats import f, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class FDist(_ScipyAdapter):
    r"""F (Fisher-Snedecor) probability distribution.

    The F-distribution (Fisher-Snedecor distribution) is a continuous probability
    distribution that arises frequently as the null distribution of a test statistic,
    especially in ANOVA. It is parameterized by two degrees of freedom parameters
    $d_1 > 0$ (numerator) and $d_2 > 0$ (denominator). Its probability density
    function (PDF) is:

    .. math::
        f(x; d_1, d_2) =
        \frac{\sqrt{\frac{(d_1 x)^{d_1} d_2^{d_2}}{(d_1 x + d_2)^{d_1 + d_2}}}}
        {x \cdot B\left(\frac{d_1}{2}, \frac{d_2}{2}\right)}, \quad x > 0

    where $B$ is the beta function.

    Parameters
    ----------
    dfn : float
        Degrees of freedom numerator
    dfd : float
        Degrees of freedom denominator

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

    # documentation hooks for formula injection
    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x) = \frac{1}{x \, B\left(\frac{d_1}{2}, \frac{d_2}{2}\right)}
        \sqrt{\frac{(d_1 x)^{d_1} d_2^{d_2}}
        {(d_1 x + d_2)^{d_1 + d_2}}},
        \quad x > 0

    where :math:`d_1` is the numerator degrees of freedom
    ``dfn``, :math:`d_2` is the denominator degrees of freedom
    ``dfd``, and :math:`B` is the beta function.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \frac{d_1}{2} \log(d_1 x)
        + \frac{d_2}{2} \log d_2
        - \frac{d_1 + d_2}{2} \log(d_1 x + d_2)
        - \log x - \log B\left(\frac{d_1}{2}, \frac{d_2}{2}\right),
        \quad x > 0
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = I_{\frac{d_1 x}{d_1 x + d_2}}
        \left(\frac{d_1}{2}, \frac{d_2}{2}\right),
        \quad x \geq 0

    where :math:`I_z(a, b)` is the regularized incomplete
    beta function.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p) = \frac{d_2 \, y}{d_1 (1 - y)},
        \quad y = I^{-1}_p\left(\frac{d_1}{2}, \frac{d_2}{2}\right)

    where :math:`I^{-1}_p(a, b)` is the inverse, in :math:`z`,
    of the regularized incomplete beta function
    :math:`I_z(a, b)`.
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \frac{d_2}{d_2 - 2},
        \quad d_2 > 2
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \frac{2 d_2^2 (d_1 + d_2 - 2)}
        {d_1 (d_2 - 2)^2 (d_2 - 4)},
        \quad d_2 > 4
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
