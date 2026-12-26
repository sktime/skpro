# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Negative binomial probability distribution."""

import pandas as pd
from numpy.typing import ArrayLike
import numpy as np
from scipy.special import hyp2f1
from scipy.stats import nbinom, rv_discrete

from skpro.distributions.adapters.scipy import _ScipyAdapter


class NegativeBinomial(_ScipyAdapter):
    """Negative binomial distribution.

    Most methods wrap ``scipy.stats.nbinom``.

    Parameters
    ----------
    mu : ArrayLike
        mean of the distribution.
    alpha: ArrayLike
        dispersion of distribution.

    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions import NegativeBinomial
    >>>
    >>> distr = NegativeBinomial(mu=1.0, alpha=1.0)
    """

    _formula_docs = {
        "pmf": r"""
    For mean :math:`\mu` and dispersion :math:`\alpha`, the probability mass
    function is

    .. math::
        \mathbb{P}(X = k) = \frac{\Gamma(k + \alpha)}{k! \, \Gamma(\alpha)}
        \left(\frac{\alpha}{\alpha + \mu}\right)^{\alpha}
        \left(\frac{\mu}{\alpha + \mu}\right)^{k},
        \quad k = 0, 1, 2, \dots
    """,
        #
        "log_pmf": r"""
    For mean :math:`\mu` and dispersion :math:`\alpha`, the log-pmf is

    .. math::
        \log \mathbb{P}(X = k)
        = \log \Gamma(k + \alpha) - \log(k!) - \log \Gamma(\alpha)
        + \alpha \log\left(\frac{\alpha}{\alpha + \mu}\right)
        + k \log\left(\frac{\mu}{\alpha + \mu}\right)
    """,
        #
        "cdf": r"""
    For mean :math:`\mu` and dispersion :math:`\alpha`, the cumulative
    distribution function is

    .. math::
        F(x) = \sum_{i=0}^{\lfloor x \rfloor} \mathbb{P}(X = i)
        = I_{\alpha / (\alpha + \mu)}(\alpha, \lfloor x \rfloor + 1),
        \quad x \geq 0

    where :math:`I` is the regularized incomplete beta function.
    Further, :math:`F(x) = 0` for :math:`x < 0`.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(q) = \min\{k \in \{0, 1, 2, \dots\} : F(k) \geq q\}
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \mu
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \mu + \frac{\mu^2}{\alpha}
    """,
    }

    _tags = {
        # packaging info
        # --------------
        "authors": ["tingiskhan"],
        # estimator tags
        # --------------
        "capabilities:approx": [],
        "capabilities:exact": ["mean", "var", "pmf", "log_pmf", "cdf", "ppf", "energy"],
        "distr:measuretype": "discrete",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, mu: ArrayLike, alpha: ArrayLike, index=None, columns=None):
        self.mu = mu
        self.alpha = alpha

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self) -> rv_discrete:
        return nbinom

    def _get_scipy_param(self) -> dict:
        mu = self._bc_params["mu"]
        alpha = self._bc_params["alpha"]

        n = alpha
        p = alpha / (alpha + mu)

        return [n, p], {}

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Computed analytically using the Pfaff-transformed Gauss hypergeometric
        representation:
        :math:`\mathbb{E}[|X - Y|] = \frac{2\mu}{2 - p}
        \,{}_2F_1\!\left(\tfrac{1}{2}, 1 - \alpha; 2;
        \frac{4(1 - p)}{(2 - p)^2}\right)`
        with :math:`p = \alpha / (\alpha + \mu)`.
        """
        mu = np.asarray(self._bc_params["mu"], dtype=float)
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        zero_mu = mu == 0.0
        safe_mu = np.where(zero_mu, 1.0, mu)
        p = alpha / (alpha + safe_mu)
        q = safe_mu / (alpha + safe_mu)
        z = 4.0 * q / (2.0 - p) ** 2
        hyp_val = hyp2f1(0.5, 1.0 - alpha, 2.0, z)
        energy_arr = np.where(
            zero_mu,
            0.0,
            (2.0 * safe_mu / (2.0 - p)) * hyp_val,
        )
        # hyp2f1 returns nan for large alpha (around >= 1e4); fall back to direct CDF*SF sum
        bad = ~zero_mu & ~np.isfinite(energy_arr)
        if np.any(bad):
            energy_arr = np.array(energy_arr, dtype=float, copy=True)
            mu_b, alpha_b, p_b = np.broadcast_arrays(safe_mu, alpha, p)
            bad_b = np.broadcast_to(bad, energy_arr.shape)
            for idx in np.argwhere(bad_b):
                t = tuple(idx)
                a_i = float(alpha_b[t])
                p_i = float(p_b[t])
                k_max = int(nbinom.isf(1e-18, a_i, p_i))
                ks = np.arange(k_max + 1)
                val = 2.0 * float(
                    np.sum(nbinom.cdf(ks, a_i, p_i) * nbinom.sf(ks, a_i, p_i))
                )
                if energy_arr.ndim == 0:
                    energy_arr = np.asarray(val, dtype=float)
                else:
                    energy_arr[t] = val
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Uses the exact identity
        :math:`\mathbb{E}[|X - x|] = x(2F(\lfloor x \rfloor) - 1)
        + \mu - 2\mu F_{\mathrm{NB}(\alpha + 1, p)}(\lfloor x \rfloor - 1)`
        for :math:`x \ge 0`, and :math:`\mu - x` for :math:`x < 0`.
        """
        mu = np.asarray(self._bc_params["mu"], dtype=float)
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        p = alpha / (alpha + mu)
        x_arr = np.asarray(x, dtype=float)
        k = np.floor(x_arr)
        non_neg = k >= 0.0
        k_safe = np.where(non_neg, k, 0.0)
        cdf_k = nbinom.cdf(k_safe, alpha, p)
        has_prev = k >= 1.0
        k_prev = np.where(has_prev, k - 1.0, 0.0)
        part = np.where(has_prev, mu * nbinom.cdf(k_prev, alpha + 1.0, p), 0.0)
        inside = x_arr * (2.0 * cdf_k - 1.0) + mu - 2.0 * part
        energy_arr = np.where(non_neg, inside, mu - x_arr)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {"mu": [[1, 1], [2, 3], [4, 5]], "alpha": 2.0}
        params2 = {
            "mu": 1.0,
            "alpha": 2.0,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        return [params1, params2]
