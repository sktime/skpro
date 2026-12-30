# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Gompertz probability distribution."""

__author__ = ["abdulsobur"]

import pandas as pd
from scipy.stats import gompertz, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Gompertz(_ScipyAdapter):
    r"""Gompertz distribution.

    Most methods wrap ``scipy.stats.gompertz``.

    The Gompertz distribution is parametrized by shape parameter :math:`c`
    and scale parameter :math:`s` (``scale``), such that the pdf in
    standardized form (:math:`s = 1`) is

    .. math:: f(x, c) = c \exp(x) \exp(-c (e^x - 1))

    for :math:`x \ge 0` and :math:`c > 0`.

    Parameters
    ----------
    c : float or array of float (1D or 2D)
        shape parameter of the distribution, must be positive
    scale : float or array of float (1D or 2D), default=1
        scale parameter of the distribution, must be positive
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    References
    ----------
    .. [1] SciPy documentation, ``scipy.stats.gompertz``.
       https://docs.scipy.org/doc/scipy/reference/generated/scipy.stats.gompertz.html

    Examples
    --------
    >>> from skpro.distributions.gompertz import Gompertz
    >>>
    >>> d = Gompertz(c=[[1, 1], [2, 3], [4, 5]], scale=2)
    """

    _tags = {
        "capabilities:approx": ["energy", "pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x; c, s) = \frac{c}{s} \exp\left(\frac{x}{s}\right)
        \exp\left(-c \left(\exp\left(\frac{x}{s}\right) - 1\right)\right),
        \quad x \ge 0

    where :math:`s` is the ``scale`` parameter.
    """,
        "log_pdf": r"""
    The log probability density function is given by:

    .. math::
        \log f(x; c, s) = \log\left(\frac{c}{s}\right) + \frac{x}{s}
        - c \left(\exp\left(\frac{x}{s}\right) - 1\right), \quad x \ge 0

    where :math:`s` is the ``scale`` parameter.
    """,
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x; c, s) = 1 - \exp\left(
            -c \left(\exp\left(\frac{x}{s}\right) - 1\right)\right),
        \quad x \ge 0

    where :math:`s` is the ``scale`` parameter.
    """,
        "ppf": r"""
    The quantile function (inverse CDF) is given by:

    .. math::
        F^{-1}(p; c, s) = s \log\left(1 - \frac{\log(1 - p)}{c}\right),
        \quad p \in [0, 1)

    where :math:`s` is the ``scale`` parameter.
    """,
        "mean": r"""
    The expected value is given by:

    .. math::
        \mathbb{E}[X] = s e^{c} E_1(c), \qquad
        E_1(c) = \int_c^\infty \frac{e^{-u}}{u}\,du

    where :math:`s` is the ``scale`` parameter and :math:`E_1` is the
    exponential integral. In floating-point evaluation, avoid forming
    :math:`e^c` and :math:`E_1(c)` separately for large :math:`c` because of
    overflow and underflow.
    """,
    }

    def __init__(self, c, scale=1, index=None, columns=None):
        self.c = c
        self.scale = scale

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return gompertz

    def _get_scipy_param(self):
        c = self._bc_params["c"]
        scale = self._bc_params["scale"]

        return [], {"c": c, "scale": scale}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {"c": [[1, 1], [2, 3], [4, 5]], "scale": 2}
        params2 = {
            "c": 1.5,
            "scale": 2.5,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        params3 = {"c": 2.1, "scale": 1.2}

        return [params1, params2, params3]
