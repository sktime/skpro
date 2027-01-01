# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Half-Normal probability distribution."""

import numpy as np
import pandas as pd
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

        For HalfNormal(sigma),
        :math:`\mathbb{E}[|X - Y|] = \frac{2(2 - \sqrt{2})}{\sqrt{\pi}} \sigma`.
        """
        sigma = np.asarray(self._bc_params["sigma"], dtype=float)
        energy_arr = (2.0 * (2.0 - np.sqrt(2.0)) / np.sqrt(np.pi)) * sigma
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        For standardized :math:`Z \sim \mathrm{HalfNormal}(1)` and :math:`z = x / \sigma`:
        - if :math:`z \le 0`: :math:`\sqrt{2/\pi} - z`
        - if :math:`z > 0`:
          :math:`z(2 F_Z(z) - 1) + \sqrt{2/\pi}(2 e^{-z^2/2} - 1)`
        """
        sigma = np.asarray(self._bc_params["sigma"], dtype=float)
        z = x / sigma
        zp = np.maximum(z, 0.0)
        c = np.sqrt(2.0 / np.pi)
        pos = zp * (2.0 * halfnorm.cdf(zp) - 1.0) + c * (
            2.0 * np.exp(-0.5 * zp**2) - 1.0
        )
        std_energy = np.where(z <= 0.0, c - z, pos)
        energy_arr = sigma * std_energy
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
