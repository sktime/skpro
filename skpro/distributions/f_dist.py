"""F probability distribution for skpro."""

import numpy as np
from scipy.special import betainc, betaln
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
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "broadcast_init": "on",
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

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Computed analytically for :math:`d_2 > 2` via Beta functions;
        returns :math:`\infty` for :math:`d_2 \le 2`.
        """
        dfn = np.asarray(self._bc_params["dfn"], dtype=float)
        dfd = np.asarray(self._bc_params["dfd"], dtype=float)
        a = dfn / 2.0
        b = dfd / 2.0
        finite = b > 1.0
        safe_b = np.where(finite, b, 2.0)
        log_ratio = (
            betaln(2.0 * a + 1.0, 2.0 * safe_b - 2.0)
            - betaln(a, safe_b)
            - betaln(a + 1.0, safe_b - 1.0)
        )
        energy_arr = np.where(
            finite,
            4.0 * (safe_b / a) * np.exp(log_ratio) / (safe_b - 1.0),
            np.inf,
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Computed analytically for :math:`d_2 > 2` via regularized incomplete
        Beta functions; returns :math:`\infty` for :math:`d_2 \le 2`.
        """
        dfn = np.asarray(self._bc_params["dfn"], dtype=float)
        dfd = np.asarray(self._bc_params["dfd"], dtype=float)
        a = dfn / 2.0
        b = dfd / 2.0
        finite = b > 1.0
        safe_b = np.where(finite, b, 2.0)
        mean = safe_b / (safe_b - 1.0)
        x_arr = np.asarray(x, dtype=float)
        pos = x_arr > 0.0
        safe_x = np.where(pos, x_arr, 1.0)
        is_inf = np.isposinf(safe_x)
        fin_x = np.where(is_inf, 1.0, safe_x)
        u = np.where(is_inf, 1.0, (a * fin_x) / (a * fin_x + safe_b))
        cdf_u = betainc(a, safe_b, u)
        part_u = betainc(a + 1.0, safe_b - 1.0, u)
        inside = fin_x * (2.0 * cdf_u - 1.0) + mean * (1.0 - 2.0 * part_u)
        energy_pos = np.where(is_inf, np.inf, inside)
        energy_arr = np.where(finite, np.where(pos, energy_pos, mean - x_arr), np.inf)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return test parameters for FDist."""
        params1 = {"dfn": 5.0, "dfd": 2.0}
        params2 = {"dfn": 10.0, "dfd": 5.0}
        return [params1, params2]
