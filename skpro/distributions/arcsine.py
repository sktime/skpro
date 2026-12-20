# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Arcsine probability distribution."""

import numpy as np
import pandas as pd
from scipy.stats import arcsine, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class Arcsine(_ScipyAdapter):
    r"""Arcsine distribution.

    Continuous probability distribution supported on the interval
    between ``lower`` and ``upper``.

    Most methods wrap ``scipy.stats.arcsine``.

    Parameters
    ----------
    lower : float or array of float (1D or 2D), default=0
        Lower bound of the distribution.
    upper : float or array of float (1D or 2D), default=1
        Upper bound of the distribution. Must be greater than lower.
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.arcsine import Arcsine
    >>> d = Arcsine(lower=0, upper=2)
    >>> float(d.mean())
    1.0
    >>> float(d.var())
    0.5
    """

    _tags = {
        "authors": ["stackSentinel-32"],
        "capabilities:approx": ["energy"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, lower=0, upper=1, index=None, columns=None):
        self.lower = lower
        self.upper = upper

        super().__init__(index=index, columns=columns)

        lower = np.asarray(self._bc_params["lower"], dtype=float)
        upper = np.asarray(self._bc_params["upper"], dtype=float)

        if not np.all(np.isfinite(lower)) or not np.all(np.isfinite(upper)):
            raise ValueError("Distribution bounds must be finite.")

        if np.any(lower >= upper):
            raise ValueError(
                "The upper bound must be strictly greater than the lower bound."
            )

        with np.errstate(over="ignore"):
            width = upper - lower
        if not np.all(np.isfinite(width)):
            raise ValueError("Distribution bounds must have a finite width.")

    def _get_scipy_object(self) -> rv_continuous:
        return arcsine

    def _get_scipy_param(self):
        lower = np.asarray(self._bc_params["lower"], dtype=float)
        upper = np.asarray(self._bc_params["upper"], dtype=float)

        return [], {"loc": lower, "scale": upper - lower}

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {
            "lower": [[0, 1], [2, 3], [4, 5]],
            "upper": 10,
        }
        params2 = {
            "lower": -1,
            "upper": 2,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        params3 = {"lower": 0, "upper": 1}

        return [params1, params2, params3]
