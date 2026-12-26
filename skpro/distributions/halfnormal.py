# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Half-Normal probability distribution."""

import numpy as np
import pandas as pd
from scipy.special import erf
from scipy.stats import halfnorm, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class HalfNormal(_ScipyAdapter):
    r"""Half-Normal distribution.

    Most methods wrap ``scipy.stats.halfnorm``.

    This distribution is univariate, without correlation between dimensions
    for the array-valued case.

    The distribution is `cut off` at :math:`\( x = 0 \)`. There is no mass assigned to
    negative values; they are entirely excluded from the distribution.

    The half-normal distribution is parametrized by the standard deviation
    :math:`\sigma`, such that the pdf is

    .. math:: f(x) = \frac{\sqrt{2}}{\sigma \sqrt{\pi}}
                    \exp\left(-\frac{x^2}{2\sigma^2}\right), x>0 otherwise 0

    The standard deviation :math:`\sigma` is represented by the parameter ``sigma``.

    Parameters
    ----------
    sigma : float or array of float (1D or 2D), must be positive
        standard deviation of the half-normal distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.halfnormal import HalfNormal
    >>>
    >>> hn = HalfNormal(sigma=1)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["SaiRevanth25"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, sigma, index=None, columns=None):
        self.sigma = sigma

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return halfnorm

    def _get_scipy_param(self):
        sigma = self._bc_params["sigma"]
        return [], {"scale": sigma}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        For :math:`X, Y` i.i.d. HalfNormal(:math:`\sigma`),

        .. math:: \mathbb{E}|X - Y|
            = \frac{2\sigma}{\sqrt{\pi}} \left(2 - \sqrt{2}\right).

        Derivation: write :math:`X = |U|`, :math:`Y = |V|` with
        :math:`U, V` i.i.d. :math:`N(0, \sigma^2)`. Then
        :math:`||U| - |V|| = \min(|U - V|, |U + V|)`, and
        :math:`(U \pm V) / \sqrt{2}` are independent
        :math:`N(0, \sigma^2)`, so the self-energy is
        :math:`\sqrt{2}` times the expected minimum of two i.i.d.
        half-normals, which evaluates to the formula above
        (see ``energy_formulae.md``).
        """
        sigma = self._bc_params["sigma"]
        energy_arr = (2 * sigma / np.sqrt(np.pi)) * (2 - np.sqrt(2))
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        For :math:`X` HalfNormal(:math:`\sigma`) with mean
        :math:`\mu = \sigma\sqrt{2/\pi}`,

        .. math:: \mathbb{E}|X - x| =
            \begin{cases}
            \mu - x, & x \leq 0, \\
            x\left(2\,\mathrm{erf}\left(\frac{x}{\sigma\sqrt{2}}\right) - 1\right)
            + \mu\left(2e^{-x^2/(2\sigma^2)} - 1\right), & x > 0.
            \end{cases}

        This follows from
        :math:`\mathbb{E}|X - x| = \mu - 2\mathbb{E}[X \mathbf{1}_{X<x}]
        + x(2F(x) - 1)` with :math:`F(x) = \mathrm{erf}(x/(\sigma\sqrt{2}))`
        and :math:`\mathbb{E}[X \mathbf{1}_{X<x}]
        = \mu\left(1 - e^{-x^2/(2\sigma^2)}\right)` for :math:`x > 0`.
        """
        sigma = self._bc_params["sigma"]
        mu = sigma * np.sqrt(2 / np.pi)
        energy_pos = x * (2 * erf(x / (sigma * np.sqrt(2))) - 1) + mu * (
            2 * np.exp(-(x**2) / (2 * sigma**2)) - 1
        )
        energy_arr = np.where(x > 0, energy_pos, mu - x)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"sigma": [[1, 2], [3, 4]]}
        params2 = {
            "sigma": 1,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"sigma": 2}
        return [params1, params2, params3]
