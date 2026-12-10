# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Log-Gamma probability distribution."""

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import loggamma, rv_continuous

from skpro.distributions.adapters.scipy import _ScipyAdapter


class LogGamma(_ScipyAdapter):
    r"""Log-Gamma Distribution.

    Most methods wrap ``scipy.stats.loggamma``.

    The Log-Gamma distribution is a continuous probability distribution
    whose logarithm is related to the gamma distribution. It is useful
    in extreme value theory and reliability analysis.

    The Log-Gamma distribution is parameterized by the shape parameter
    :math:`c`, such that the pdf is

    .. math:: f(x) = \frac{\exp(cx - \exp(x))}{\Gamma(c)}

    where :math:`\Gamma(c)` is the Gamma function.

    The shape parameter :math:`c` is represented by the parameter ``c``.

    Parameters
    ----------
    c : float or array of float (1D or 2D), must be positive
        shape parameter of the log-gamma distribution
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.loggamma import LogGamma
    >>>
    >>> d = LogGamma(c=[[1, 2], [3, 4], [5, 6]])
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["ali-john"],
        # estimator tags
        # --------------
        "capabilities:approx": ["energy", "pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, c, index=None, columns=None):
        self.c = c

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return loggamma

    def _get_scipy_param(self):
        c = self._bc_params["c"]

        return [c], {}

    def _energy_self(self):
        """Energy of self, w.r.t. self (expected |X-Y| for i.i.d. X,Y ~ LogGamma)."""
        import numpy as np
        from scipy.integrate import quad

        c = np.asarray(self._bc_params["c"])
        c_b = np.broadcast_to(c, c.shape)
        result = np.empty_like(c_b, dtype=float)
        it = np.nditer(
            [c_b, result],
            flags=["multi_index"],
            op_flags=[["readonly"], ["writeonly"]],
        )
        for cc, out in it:
            cc_val = cc.item()

            def integrand(x, cc_val=cc_val):
                F = _cdf(x, cc_val)
                return 2 * F * (1 - F)

            # integrate over the bulk of the mass; with infinite bounds, quad
            # misses the mass for large c, where it is narrow and far from 0
            lo, hi = _bulk_bounds(cc_val)
            val, _ = quad(
                integrand, lo, hi, points=_break_points(cc_val, lo, hi), limit=200
            )
            out[...] = val
        # Always flatten to 1D of length n_rows for DataFrame compatibility
        n_rows = 1 if self.index is None else len(self.index)
        result = np.asarray(result).reshape(-1)
        if result.shape[0] != n_rows:
            result = result.reshape(n_rows, -1).sum(axis=1)
        if self.index is None and n_rows == 1:
            return result.item()
        return result

    def _energy_x(self, x):
        """Energy of self, w.r.t. a constant frame x.

        Expected |X-x| for X ~ LogGamma.
        """
        import numpy as np
        from scipy.integrate import quad
        from scipy.special import digamma

        c = np.asarray(self._bc_params["c"])
        x = np.asarray(x)
        c_b, x_b = np.broadcast_arrays(c, x)
        result = np.empty_like(c_b, dtype=float)
        it = np.nditer(
            [c_b, x_b, result],
            flags=["multi_index"],
            op_flags=[["readonly"], ["readonly"], ["writeonly"]],
        )
        for cc, x0, out in it:
            cc_val = cc.item()
            x0_val = x0.item()

            # E|X - x| = E[X] - x + 2 int_{-inf}^x F(t) dt, with E[X] = digamma(c);
            # F is integrated over the bulk of the mass only, see _energy_self
            lo, hi = _bulk_bounds(cc_val)
            val = digamma(cc_val) - x0_val
            if x0_val > lo:
                upper = min(x0_val, hi)
                integral, _ = quad(
                    _cdf,
                    lo,
                    upper,
                    args=(cc_val,),
                    points=_break_points(cc_val, lo, upper),
                    limit=200,
                )
                val += 2 * (integral + max(x0_val - hi, 0.0))
            out[...] = val
        # Always flatten to 1D of length n_rows for DataFrame compatibility
        n_rows = 1 if self.index is None else len(self.index)
        result = np.asarray(result).reshape(-1)
        if result.shape[0] != n_rows:
            result = result.reshape(n_rows, -1).sum(axis=1)
        if self.index is None and n_rows == 1:
            return result.item()
        return result

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"c": [[1, 2], [3, 4]]}
        params2 = {
            "c": 2,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"c": 1.5}

        return [params1, params2, params3]


def _bulk_bounds(c, eps=1e-12):
    """Return an interval holding all but ``2 * eps`` of the mass of LogGamma(c)."""
    return _lower_ppf(eps, c), loggamma.isf(eps, c)


def _lower_ppf(p, c):
    """Return the ``p``-quantile of LogGamma(c), finite also for small ``c``.

    Older scipy versions compute the quantile as ``log(gammaincinv(c, p))``, which
    is ``-inf`` for small ``c``, where ``gammaincinv`` underflows. In that case, the
    lower-tail asymptote ``F(x) ~ exp(c * x) / Gamma(c + 1)`` is inverted instead.
    """
    q = loggamma.ppf(p, c)
    if not np.isfinite(q):
        q = (np.log(p) + gammaln(c + 1)) / c
    return q


def _break_points(c, lo, hi):
    """Return break points for quad on ``[lo, hi]``: the median, and -40.

    -40 is where ``_cdf`` switches to the lower-tail asymptote; for small ``c``, the
    cdf there is still far from 0, and its shape changes from there to 0.
    """
    return [p for p in (_lower_ppf(0.5, c), -40.0) if lo < p < hi] or None


def _cdf(x, c):
    """Return the cdf of LogGamma(c) at ``x``, also in the far lower tail.

    Older scipy versions compute the cdf as ``gammainc(c, exp(x))``, which is 0 for
    ``x`` below about -745, where ``exp(x)`` underflows, though for small ``c`` much
    of the mass lies there. For ``x < -40``, the lower-tail asymptote
    ``exp(c * x) / Gamma(c + 1)`` is used instead, its relative error is about
    ``exp(x)``, below double precision.
    """
    if x < -40:
        return np.exp(c * x - gammaln(c + 1))
    return loggamma.cdf(x, c)
