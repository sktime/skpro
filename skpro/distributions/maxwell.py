# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Maxwell probability distribution."""

__author__ = ["khushiYadav-01"]

import numpy as np
import pandas as pd
from scipy.special import erf
from scipy.stats import maxwell, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Maxwell(_ScipyAdapter):
    r"""Maxwell (Maxwell-Boltzmann) distribution.

    Most methods wrap ``scipy.stats.maxwell``.

    This distribution is univariate, without correlation between dimensions
    for the array-valued case.

    The Maxwell distribution is the distribution of the length of a
    3-dimensional vector whose components are independent normal with
    mean 0 and standard deviation :math:`a`. It is supported on
    non-negative values.

    The Maxwell distribution is parametrized by a scale parameter :math:`a`,
    such that the pdf is

    .. math:: f(x) = \sqrt{\frac{2}{\pi}} \frac{x^2}{a^3}
                    \exp\left(-\frac{x^2}{2a^2}\right), x \geq 0 otherwise 0

    The scale parameter :math:`a` is represented by the parameter ``scale``.

    Parameters
    ----------
    scale : float or array of float (1D or 2D), must be positive, default=1.0
        scale parameter of the Maxwell distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.maxwell import Maxwell
    >>>
    >>> d = Maxwell(scale=[[1, 2], [3, 4]])
    >>> mean = d.mean()
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["khushiYadav-01"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    # documentation hooks for formula injection
    _formula_docs = {
        "pdf": r"""
    The probability density function is given by:

    .. math::
        f(x; a) = \sqrt{\frac{2}{\pi}} \frac{x^2}{a^3}
        \exp\left(-\frac{x^2}{2a^2}\right), \quad x \geq 0

    where :math:`a` is ``scale``.
    """,
        #
        "log_pdf": r"""
    The log-density is given by:

    .. math::
        \log f(x) = \frac{1}{2} \log\left(\frac{2}{\pi}\right)
        + 2 \log(x) - 3 \log(a) - \frac{x^2}{2a^2}, \quad x > 0
    """,
        #
        "cdf": r"""
    The cumulative distribution function is given by:

    .. math::
        F(x; a) = \operatorname{erf}\left(\frac{x}{\sqrt{2} a}\right)
        - \sqrt{\frac{2}{\pi}} \frac{x}{a}
        \exp\left(-\frac{x^2}{2a^2}\right), \quad x \geq 0

    where :math:`\operatorname{erf}` is the error function.
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = 2 a \sqrt{\frac{2}{\pi}}
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \frac{a^2 (3\pi - 8)}{\pi}
    """,
        #
        "energy": r"""
    The self-energy is:

    .. math::
        \mathbb{E}[|X - Y|] = a \, \frac{7 - 4\sqrt{2}}{\sqrt{\pi}}

    and, with :math:`z = x / a`, the energy w.r.t. a point :math:`x \geq 0` is:

    .. math::
        \mathbb{E}[|X - x|] = a \left( 2 z \operatorname{erf}
        \left(\frac{z}{\sqrt{2}}\right)
        - z - 2\sqrt{\frac{2}{\pi}}
        + 4\sqrt{\frac{2}{\pi}} \exp\left(-\frac{z^2}{2}\right) \right)

    For :math:`x < 0` it is :math:`\mathbb{E}[X] - x`, since the support
    is non-negative.
    """,
    }

    def __init__(self, scale=1.0, index=None, columns=None):
        self.scale = scale

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return maxwell

    def _get_scipy_param(self):
        scale = self._bc_params["scale"]
        return [], {"scale": scale}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        For Maxwell(scale=a), :math:`\mathbb{E}|X-Y| = a (7 - 4\sqrt{2}) / \sqrt{\pi}`,
        from evaluating :math:`2 \int_0^\infty F(t) (1 - F(t)) dt` in closed form.
        """
        scale = self._bc_params["scale"]
        energy_arr = scale * (7 - 4 * np.sqrt(2)) / np.sqrt(np.pi)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        With :math:`z = x / a` and :math:`x \geq 0`,
        :math:`\mathbb{E}|X-x| = a (2 z \operatorname{erf}(z/\sqrt{2}) - z
        - 2\sqrt{2/\pi} + 4\sqrt{2/\pi} \exp(-z^2/2))`, from
        :math:`\mathbb{E}[X] + x (2F(x) - 1) - 2 \int_0^x t f(t) dt`.
        Below the support (:math:`x < 0`) it is just :math:`\mathbb{E}[X] - x`.
        """
        scale = self._bc_params["scale"]
        c = np.sqrt(2 / np.pi)
        # Far in the tail (z >= 10) erf and the exp term have saturated, so
        # the energy is x - E[X]. Going via z there would overflow for tiny
        # scales, e.g. Maxwell(scale=1e-310).energy(1.0), so only form z
        # where the closed form is actually used.
        x_arr, scale_arr = np.broadcast_arrays(x, scale)
        tail = x_arr / 10 >= scale_arr
        z = np.divide(
            x_arr,
            scale_arr,
            out=np.zeros(x_arr.shape, dtype=float),
            where=~(x_arr < 0) & ~tail,
        )
        energy_pos = scale_arr * (
            2 * z * erf(z / np.sqrt(2)) - z - 2 * c + 4 * c * np.exp(-0.5 * z**2)
        )
        mean = scale_arr * (2 * c)
        energy_arr = np.where(
            x_arr < 0,
            mean - x_arr,
            np.where(tail, x_arr - mean, energy_pos),
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"scale": [[1, 2], [3, 4]]}
        params2 = {
            "scale": 1.5,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"scale": 2}
        return [params1, params2, params3]
