# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Gumbel Left probability distribution."""

from scipy.stats import gumbel_l, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class GumbelL(_ScipyAdapter):
    r"""Gumbel Left probability distribution.

    The Gumbel Left distribution is a continuous probability distribution with two
    parameters: location parameter $\mu$ and scale parameter $\sigma > 0$.
    Its probability density function (PDF) is:

    .. math::
        f(x; \mu, \sigma) =
            \frac{1}{\sigma}
            \exp\left(
                \frac{x - \mu}{\sigma}
                - \exp\left(\frac{x - \mu}{\sigma}\right)
            \right)

    Parameters
    ----------
    mu : float or array of float (1D or 2D)
        Location parameter
    sigma : float or array of float (1D or 2D), must be positive
        Scale parameter
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    References
    ----------
    .. [1] SciPy documentation, ``scipy.stats.gumbel_l``.
       https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gumbel_l.html

    Examples
    --------
    >>> from skpro.distributions import GumbelL
    >>> gumbel_l_dist = GumbelL(mu=0.0, sigma=1.0)
    >>> gumbel_l_dist.mean()  # doctest: +SKIP
    np.float64(-0.5772156649015329)
    >>> gumbel_l_dist.var()  # doctest: +SKIP
    np.float64(1.6449340668482264)
    """

    _tags = {
        "authors": ["an1k3sh"],
        "distr:measuretype": "continuous",
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x; \mu, \sigma) = \frac{1}{\sigma}
        \exp\left(z - \exp(z)\right),
        \quad z = \frac{x - \mu}{\sigma}
    """,
        "log_pdf": r"""
    The log probability density function is given by:

    .. math::
        \log f(x; \mu, \sigma) = -\log(\sigma) + z - \exp(z),
        \quad z = \frac{x - \mu}{\sigma}
    """,
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x; \mu, \sigma) = 1 - \exp\left(
            -\exp\left(\frac{x - \mu}{\sigma}\right)\right)
    """,
        "ppf": r"""
    The quantile function (inverse CDF) is given by:

    .. math::
        F^{-1}(p; \mu, \sigma) = \mu + \sigma \log\left(-\log(1 - p)\right),
        \quad p \in (0, 1)
    """,
        "mean": r"""
    The expected value is given by:

    .. math::
        \mathbb{E}[X] = \mu - \sigma \gamma

    where :math:`\gamma \approx 0.57721` is the Euler-Mascheroni constant.
    """,
        "var": r"""
    The variance is given by:

    .. math::
        \mathrm{Var}(X) = \frac{\pi^2}{6} \sigma^2
    """,
    }

    def __init__(self, mu=0.0, sigma=1.0, index=None, columns=None):
        self.mu = mu
        self.sigma = sigma
        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return gumbel_l

    def _get_scipy_param(self):
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]
        return [], {"loc": mu, "scale": sigma}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        import pandas as pd

        # array case examples
        params1 = {"mu": [0.0, 1.0, 2.0], "sigma": [1.0, 1.5, 2.0]}
        params2 = {
            "mu": 2.0,
            "sigma": 0.5,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }

        # scalar case examples
        params3 = {"mu": 0.0, "sigma": 1.0}

        return [params1, params2, params3]
