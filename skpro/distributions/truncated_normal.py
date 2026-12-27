# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Truncated Normal probability distribution."""

import numpy as np
import pandas as pd
from scipy.special import logsumexp
from scipy.stats import norm, rv_continuous, truncnorm

from skpro.distributions.adapters.scipy import _ScipyAdapter


class TruncatedNormal(_ScipyAdapter):
    """A truncated normal probability distribution.

    Most methods wrap ``scipy.stats.truncnorm``.
    It truncates the normal distribution at
    the abscissa ``l_trunc`` and ``r_trunc``.

    Note: The truncation parameters passed
    is internally shifted to be centred at
    mean and scaled by sigma.

    Parameters
    ----------
    mu : float or array of float (1D or 2D)
        mean of the normal distribution
    sigma : float or array of float (1D or 2D), must be positive
        standard deviation of the normal distribution
    l_trunc : float or array of float (1D or 2D)
        Left truncation abscissa.
    r_trunc : float or array of float (1D or 2D)
        Right truncation abscissa.
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.truncated_normal import TruncatedNormal
    >>>
    >>> d = TruncatedNormal(\
            mu=[[0, 1], [2, 3], [4, 5]],\
            sigma= 1,\
            l_trunc= [[-0.1,0.5],[1.5,2.4],[4.1,5]],\
            r_trunc= [[0.8,2],[4,5],[5,7]]\
        )
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["ShreeshaM07"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, mu, sigma, l_trunc, r_trunc, index=None, columns=None):
        self.mu = mu
        self.sigma = sigma
        self.l_trunc = l_trunc
        self.r_trunc = r_trunc

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_continuous:
        return truncnorm

    def _get_scipy_param(self):
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]
        l_trunc = self._bc_params["l_trunc"]
        r_trunc = self._bc_params["r_trunc"]

        # shift it to be centred at mu and sigma
        a = (l_trunc - mu) / sigma
        b = (r_trunc - mu) / sigma

        return [], {
            "loc": mu,
            "scale": sigma,
            "a": a,
            "b": b,
        }

    @staticmethod
    def _log_norm_interval(lo, hi):
        """Return log(Phi(hi) - Phi(lo)) safely across all tails."""
        lo_arr = np.asarray(lo, dtype=float)
        hi_arr = np.asarray(hi, dtype=float)
        use_sf = lo_arr >= 0.0
        use_cdf = hi_arr <= 0.0
        # Safe values for each branch to avoid invalid log/expm1 inputs
        lo_sf = np.where(use_sf, lo_arr, 0.0)
        hi_sf = np.where(use_sf, hi_arr, 1.0)
        l_sf_lo = norm.logsf(lo_sf)
        l_sf_hi = norm.logsf(hi_sf)
        diff_sf = np.minimum(l_sf_hi - l_sf_lo, 0.0)
        neg_sf = -np.expm1(diff_sf)
        log_sf_branch = np.where(
            neg_sf > 0.0,
            l_sf_lo + np.log(np.where(neg_sf > 0.0, neg_sf, 1.0)),
            -np.inf,
        )

        lo_c = np.where(use_cdf, lo_arr, -1.0)
        hi_c = np.where(use_cdf, hi_arr, 0.0)
        l_c_lo = norm.logcdf(lo_c)
        l_c_hi = norm.logcdf(hi_c)
        diff_c = np.minimum(l_c_lo - l_c_hi, 0.0)
        neg_c = -np.expm1(diff_c)
        log_c_branch = np.where(
            neg_c > 0.0,
            l_c_hi + np.log(np.where(neg_c > 0.0, neg_c, 1.0)),
            -np.inf,
        )

        mid_diff = np.maximum(norm.cdf(hi_arr) - norm.cdf(lo_arr), 0.0)
        log_mid_branch = np.where(
            mid_diff > 0.0, np.log(np.where(mid_diff > 0.0, mid_diff, 1.0)), -np.inf
        )
        return np.where(
            use_sf, log_sf_branch, np.where(use_cdf, log_c_branch, log_mid_branch)
        )

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Computed analytically with log-space tail handling:
        :math:`\mathbb{E}[|X - Y|] = \frac{2\sigma}{Z^2}\left[
        \frac{\Phi(b\sqrt{2}) - \Phi(a\sqrt{2})}{\sqrt{\pi}}
        - Z(\phi(a) + \phi(b))\right]`
        where :math:`a = (l - \mu)/\sigma`, :math:`b = (r - \mu)/\sigma`,
        and :math:`Z = \Phi(b) - \Phi(a)`.
        """
        mu = np.asarray(self._bc_params["mu"], dtype=float)
        sigma = np.asarray(self._bc_params["sigma"], dtype=float)
        l_trunc = np.asarray(self._bc_params["l_trunc"], dtype=float)
        r_trunc = np.asarray(self._bc_params["r_trunc"], dtype=float)
        a = (l_trunc - mu) / sigma
        b = (r_trunc - mu) / sigma

        log_z = self._log_norm_interval(a, b)
        log_d2 = self._log_norm_interval(a * np.sqrt(2.0), b * np.sqrt(2.0))
        term1 = np.exp(log_d2 - 2.0 * log_z - 0.5 * np.log(np.pi))
        term2 = np.exp(
            logsumexp(np.stack([norm.logpdf(a), norm.logpdf(b)], axis=0), axis=0)
            - log_z
        )
        energy_arr = 2.0 * sigma * (term1 - term2)

        narrow = (b - a) < 0.1
        if np.any(narrow):
            u, w = np.polynomial.legendre.leggauss(40)
            energy_arr = np.array(energy_arr, dtype=float, copy=True)
            a_b, b_b, s_b = np.broadcast_arrays(a, b, sigma)
            narrow_b = np.broadcast_to(narrow, energy_arr.shape)
            for idx in np.argwhere(narrow_b):
                t_idx = tuple(idx)
                ai = float(a_b[t_idx])
                bi = float(b_b[t_idx])
                si = float(s_b[t_idx])
                ts = ai + (bi - ai) * (u + 1.0) / 2.0
                cdf_vals = truncnorm.cdf(ts, ai, bi)
                val = si * (bi - ai) * float(np.sum(w * cdf_vals * (1.0 - cdf_vals)))
                if energy_arr.ndim == 0:
                    energy_arr = np.asarray(val, dtype=float)
                else:
                    energy_arr[t_idx] = val
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Computed analytically with log-space tail handling:
        for :math:`l < x < r` and :math:`z = (x - \mu)/\sigma`,
        :math:`\mathbb{E}[|X - x|] = (x - \mu)(2F(x) - 1)
        + \frac{\sigma}{Z}(2\phi(z) - \phi(a) - \phi(b))`.
        """
        mu = np.asarray(self._bc_params["mu"], dtype=float)
        sigma = np.asarray(self._bc_params["sigma"], dtype=float)
        l_trunc = np.asarray(self._bc_params["l_trunc"], dtype=float)
        r_trunc = np.asarray(self._bc_params["r_trunc"], dtype=float)
        x_arr = np.asarray(x, dtype=float)

        a = (l_trunc - mu) / sigma
        b = (r_trunc - mu) / sigma
        log_z = self._log_norm_interval(a, b)
        pa_z = np.exp(norm.logpdf(a) - log_z)
        pb_z = np.exp(norm.logpdf(b) - log_z)
        mean = mu + sigma * (pa_z - pb_z)

        in_sup = (x_arr > l_trunc) & (x_arr < r_trunc)
        xc = np.clip(x_arr, l_trunc, r_trunc)
        zc = (xc - mu) / sigma
        f_xc = np.where(
            in_sup,
            np.clip(np.exp(self._log_norm_interval(a, zc) - log_z), 0.0, 1.0),
            0.0,
        )
        pz_z = np.exp(norm.logpdf(zc) - log_z)
        inside = (xc - mu) * (2.0 * f_xc - 1.0) + sigma * (2.0 * pz_z - pa_z - pb_z)
        energy_arr = np.where(
            x_arr <= l_trunc,
            mean - x_arr,
            np.where(x_arr >= r_trunc, x_arr - mean, inside),
        )

        narrow = ((b - a) < 0.1) & in_sup
        if np.any(narrow):
            u, w = np.polynomial.legendre.leggauss(40)
            energy_arr = np.array(energy_arr, dtype=float, copy=True)
            a_b, b_b, s_b, z_b = np.broadcast_arrays(a, b, sigma, zc)
            narrow_b = np.broadcast_to(narrow, energy_arr.shape)
            for idx in np.argwhere(narrow_b):
                t_idx = tuple(idx)
                ai = float(a_b[t_idx])
                bi = float(b_b[t_idx])
                si = float(s_b[t_idx])
                zi = float(z_b[t_idx])
                t_lo = ai + (zi - ai) * (u + 1.0) / 2.0
                t_hi = zi + (bi - zi) * (u + 1.0) / 2.0
                i_lo = (zi - ai) / 2.0 * float(np.sum(w * truncnorm.cdf(t_lo, ai, bi)))
                i_hi = (bi - zi) / 2.0 * float(np.sum(w * truncnorm.sf(t_hi, ai, bi)))
                val = si * (i_lo + i_hi)
                if energy_arr.ndim == 0:
                    energy_arr = np.asarray(val, dtype=float)
                else:
                    energy_arr[t_idx] = val
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {
            "mu": [[0, 1], [2, 3], [4, 5]],
            "sigma": 1,
            "l_trunc": [[-0.1, 0.5], [1.5, 2.4], [4.1, 5]],
            "r_trunc": [[0.8, 2], [4, 5], [5, 7]],
        }
        params2 = {
            "mu": 0,
            "sigma": 1,
            "l_trunc": [-10, -5],
            "r_trunc": [5, 10],
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"mu": 1, "sigma": 2, "l_trunc": -3, "r_trunc": 5}
        return [params1, params2, params3]
