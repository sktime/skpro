"""Levy probability distribution for skpro."""

from scipy.stats import levy

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Levy(_ScipyAdapter):
    r"""Levy probability distribution.

    The Levy distribution is parametrized by location :math:`\mu` and
    scale :math:`c`, such that the pdf is

    .. math:: f(x) = \sqrt{\frac{c}{2\pi}} \frac{e^{-c/(2(x-\mu))}}{(x-\mu)^{3/2}}

    The location :math:`\mu` is represented by the parameter ``mu``,
    and the scale :math:`c` by the parameter ``scale``.

    Parameters
    ----------
    mu : float or array of float (1D or 2D)
        Location parameter of the distribution.
    scale : float or array of float (1D or 2D), must be positive
        Scale parameter of the distribution.
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.levy import Levy
    >>> dist = Levy(mu=0.0, scale=1.0)
    >>> mu = dist.mean()
    """

    _tags = {
        "authors": ["direkkakkar319-ops", "arnavk23", "fkiraly"],
        "distr:measuretype": "continuous",
        "capabilities:exact": ["pdf", "log_pdf", "cdf", "ppf"],
        "capabilities:undefined": ["mean", "var"],
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x) = \sqrt{\frac{c}{2\pi}}
        \frac{e^{-c / (2(x - \mu))}}{(x - \mu)^{3/2}},
        \quad x > \mu

    where :math:`\mu` is ``mu`` and :math:`c` is ``scale``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \frac{1}{2} \log\left(\frac{c}{2\pi}\right)
        - \frac{c}{2(x - \mu)} - \frac{3}{2} \log(x - \mu),
        \quad x > \mu
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x) = \operatorname{erfc}
        \left(\sqrt{\frac{c}{2(x - \mu)}}\right),
        \quad x > \mu

    where :math:`\operatorname{erfc}` is the complementary
    error function.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p; \mu, c) = \mu
        + \frac{c}{2 \left[\operatorname{erfc}^{-1}(p)\right]^2}

    where :math:`\operatorname{erfc}^{-1}` is the inverse
    complementary error function.
    """,
    }

    def __init__(self, mu=0.0, scale=1.0, index=None, columns=None):
        self.mu = mu
        self.scale = scale
        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self):
        return levy

    def _get_scipy_param(self):
        mu = self._bc_params["mu"]
        scale = self._bc_params["scale"]
        return [], {"loc": mu, "scale": scale}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {"mu": 0.0, "scale": 1.0}
        params2 = {"mu": 1.0, "scale": 2.0}
        return [params1, params2]
