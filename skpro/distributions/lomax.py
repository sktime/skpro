# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Lomax (Pareto Type II) probability distribution."""

__author__ = ["nimuthuSW"]

import numpy as np
import pandas as pd
from scipy.stats import lomax, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Lomax(_ScipyAdapter):
    r"""Lomax (Pareto Type II) distribution.

    Most methods wrap ``scipy.stats.lomax``.

    This distribution is univariate, without correlation between dimensions
    for the array-valued case.

    The Lomax distribution is a heavy-tailed, shifted Pareto distribution
    supported on the non-negative real line :math:`[0, \infty)`. It is
    parametrized by a shape parameter :math:`\alpha > 0` and a scale
    parameter :math:`\lambda > 0`, such that the cumulative distribution
    function (CDF) is given by:

    .. math:: F(x) = 1 - \left(1 + \frac{x}{\lambda}\right)^{-\alpha}, \quad x \geq 0

    The shape parameter :math:`\alpha` is represented by the parameter
    ``alpha``, and the scale parameter :math:`\lambda` by ``scale``.

    Parameters
    ----------
    alpha : float or array of float (1D or 2D), must be positive, default=3.0
        shape parameter of the Lomax distribution
    scale : float or array of float (1D or 2D), must be positive, default=1.0
        scale parameter of the Lomax distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.lomax import Lomax
    >>>
    >>> d = Lomax(alpha=[[2, 3], [4, 5]], scale=2.0)
    >>> mean = d.mean()
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["nimuthuSW"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": [
            "mean",
            "var",
            "pdf",
            "log_pdf",
            "cdf",
            "ppf",
            "energy",
        ],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    # documentation hooks for formula injection
    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x; \alpha, \lambda) = \frac{\alpha}{\lambda}
        \left(1 + \frac{x}{\lambda}\right)^{-(\alpha + 1)}, \quad x \geq 0

    and :math:`0` for :math:`x < 0`, where :math:`\alpha` is ``alpha`` and
    :math:`\lambda` is ``scale``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x; \alpha, \lambda) = \log(\alpha) - \log(\lambda)
        - (\alpha + 1) \log\left(1 + \frac{x}{\lambda}\right), \quad x \geq 0

    and :math:`-\infty` for :math:`x < 0`.
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x; \alpha, \lambda) = 1 - \left(1 + \frac{x}{\lambda}\right)^{-\alpha},
        \quad x \geq 0

    and :math:`0` for :math:`x < 0`.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p; \alpha, \lambda) = \lambda \left((1 - p)^{-1/\alpha} - 1\right),
        \quad p \in [0, 1]
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \begin{cases}
        \dfrac{\lambda}{\alpha - 1} & \alpha > 1 \\
        \infty & \alpha \leq 1
        \end{cases}
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \mathrm{Var}[X] = \begin{cases}
        \dfrac{\alpha \lambda^2}{(\alpha - 1)^2 (\alpha - 2)} & \alpha > 2 \\
        \infty & \alpha \leq 2
        \end{cases}
    """,
        #
        "energy": r"""
    For :math:`\alpha > 1`, the self-energy (Gini mean difference) is:

    .. math::
        \mathbb{E}[|X - Y|] = \frac{2 \alpha \lambda}{(\alpha - 1)(2\alpha - 1)}

    and the cross-energy with respect to a point :math:`x` is:

    .. math::
        \mathbb{E}[|X - x|] = \begin{cases}
        \dfrac{\lambda}{\alpha - 1} - x & x \leq 0 \\
        x + \dfrac{\lambda}{\alpha - 1}
        \left(2\left(1 + \dfrac{x}{\lambda}\right)^{1 - \alpha} - 1\right) & x > 0
        \end{cases}

    For :math:`\alpha \leq 1`, both quantities are :math:`\infty`.
    """,
    }

    def __init__(self, alpha=3.0, scale=1.0, index=None, columns=None):
        self.alpha = alpha
        self.scale = scale

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return lomax

    def _get_scipy_param(self):
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)

        return [alpha], {"scale": scale}

    def _energy_self(self):
        r"""Compute self-energy for the Lomax distribution.

        For i.i.d. :math:`X, Y \sim \mathrm{Lomax}(\alpha, \lambda)` with
        :math:`\alpha > 1`,

        .. math::
            \mathbb{E}[|X - Y|]
            = 2 \int_0^\infty F(t)(1 - F(t)) \, dt
            = \frac{2 \alpha \lambda}{(\alpha - 1)(2\alpha - 1)}.

        For :math:`\alpha \leq 1`, the expectation is infinite.
        """
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)

        alpha_safe = np.where(alpha > 1.0, alpha, 2.0)
        energy = (
            2.0 * alpha_safe * scale / ((alpha_safe - 1.0) * (2.0 * alpha_safe - 1.0))
        )
        energy = np.where(alpha <= 1.0, np.inf, energy)

        if np.ndim(energy) > 1:
            energy = energy.sum(axis=1)

        return energy

    def _energy_x(self, x):
        r"""Compute expected absolute distance from x for the Lomax distribution.

        For :math:`X \sim \mathrm{Lomax}(\alpha, \lambda)` with :math:`\alpha > 1`:

        * for :math:`x \leq 0`, :math:`\mathbb{E}[|X - x|] = \mathbb{E}[X] - x`;
        * for :math:`x > 0`, using
          :math:`\mathbb{E}[|X - x|] = \mathbb{E}[X] - x + 2 \int_0^x F(t) \, dt`,
          we obtain
          :math:`x + \frac{\lambda}{\alpha - 1}
          \left(2(1 + x / \lambda)^{1 - \alpha} - 1\right)`.

        For :math:`\alpha \leq 1`, the expectation is infinite.
        """
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        scale = np.asarray(self._bc_params["scale"], dtype=float)
        x = np.asarray(x, dtype=float)

        alpha_safe = np.where(alpha > 1.0, alpha, 2.0)
        mean = scale / (alpha_safe - 1.0)
        x_pos = np.where(x > 0.0, x, 0.0)

        tail = np.exp((1.0 - alpha_safe) * np.log1p(x_pos / scale))
        energy_pos = x_pos + mean * (2.0 * tail - 1.0)
        energy_neg = mean - x

        energy = np.where(x > 0.0, energy_pos, energy_neg)
        energy = np.where(alpha <= 1.0, np.inf, energy)
        energy = np.where(np.isnan(x), np.nan, energy)

        if np.ndim(energy) > 1:
            energy = energy.sum(axis=1)

        return energy

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"alpha": [[2.5, 3.0], [4.0, 5.0], [3.5, 6.0]], "scale": 2.0}
        params2 = {
            "alpha": 3.0,
            "scale": [[1.0, 2.0], [3.0, 4.0], [0.5, 1.5]],
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"alpha": 2.5, "scale": 1.5}
        return [params1, params2, params3]
