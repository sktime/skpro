# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

"""Skew-Normal probability distribution."""

import numpy as np
from scipy.integrate import quad
from scipy.special import owens_t
from scipy.stats import norm, skewnorm

from skpro.distributions.adapters.scipy._distribution import _ScipyAdapter


class SkewNormal(_ScipyAdapter):
    r"""Skew-Normal Probability Distribution.

    The skew-normal distribution generalizes the normal distribution by introducing
    a shape parameter :math:`\\alpha` to control skewness. It is parameterized by
    ``mu``, ``sigma``, and ``alpha``:

    .. math:: f(x; \alpha, \\mu, \\sigma) = \frac{2}{\\sigma}
          \\phi\\left(\frac{x - \\mu}{\\sigma}\right)
          \\Phi\\left(\alpha \frac{x - \\mu}{\\sigma}\right)

    where :math:`\\phi` and :math:`\\Phi` are the pdf and cdf of the standard normal
    distribution, respectively, :math:`\\mu` is the location parameter,
    :math:`\\sigma` is the scale parameter (must be positive), and
    :math:`\alpha` is the shape parameter controlling skewness.

    Parameters
    ----------
    mu : float
        Location parameter of the distribution (mean shift).
    sigma : float
        Scale parameter of the distribution (standard deviation), must be positive.
    alpha : float
        Skewness parameter of the distribution:
        - A positive value skews to the right.
        - A negative value skews to the left.
        - A value of zero results in a standard normal distribution.
    index : array-like, optional, default=None
        Index for the distribution, providing pandas-like indexing for rows.
    columns : array-like, optional, default=None
        Columns for the distribution, providing pandas-like indexing for columns.

    Examples
    --------
    >>> from skpro.distributions import SkewNormal
    >>> s = SkewNormal(mu=0, sigma=1, alpha=3)
    """

    _tags = {
        "authors": ["Spinachboul"],
        "python_dependencies": ["scipy"],
        "distr:measuretype": "continuous",
        "capabilities:approx": [],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf", "ppf", "energy"],
        "broadcast_init": "on",
    }

    def __init__(self, mu, sigma, alpha=0, index=None, columns=None):
        self.mu = mu
        self.sigma = sigma
        self.alpha = alpha
        self.index = index
        self.columns = columns

        super().__init__(index=index, columns=columns)

    def _get_scipy_object(self):
        return skewnorm

    def _get_scipy_param(self):
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]
        alpha = self._bc_params["alpha"]

        return [], {
            "loc": mu,
            "scale": sigma,
            "a": alpha,
        }

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        Uses the closed form :math:`2\sigma / \sqrt{\pi}` when :math:`\alpha = 0`
        and deterministic 1D quadrature on the standardized distribution
        :math:`2\sigma \int_{-\infty}^{\infty} F_0(t)(1 - F_0(t))\,dt` otherwise.
        """
        sigma = np.asarray(self._bc_params["sigma"], dtype=float)
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)

        def self_energy_cell(s, a):
            if a == 0.0:
                return 2.0 * s / np.sqrt(np.pi)
            integral, _ = quad(
                lambda t: skewnorm.cdf(t, a) * skewnorm.sf(t, a),
                -np.inf,
                np.inf,
                limit=200,
                epsabs=1e-11,
                epsrel=1e-10,
            )
            return 2.0 * s * integral

        vec_energy = np.vectorize(self_energy_cell, otypes=[float])
        energy_arr = vec_energy(sigma, alpha)
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        Uses the exact identity with :math:`z = (x - \mu)/\sigma` and
        :math:`\delta = \alpha / \sqrt{1 + \alpha^2}`:

        .. math::
            \mathbb{E}[|X - x|] = (x - \mu)(2F(x) - 1)
            + \sigma \left[
                4\phi(z)\Phi(\alpha z)
                + \delta\sqrt{\frac{2}{\pi}}
                \left(1 - 2\Phi\!\left(z\sqrt{1 + \alpha^2}\right)\right)
            \right]
        """
        mu = np.asarray(self._bc_params["mu"], dtype=float)
        sigma = np.asarray(self._bc_params["sigma"], dtype=float)
        alpha = np.asarray(self._bc_params["alpha"], dtype=float)
        x_arr = np.asarray(x, dtype=float)
        z = (x_arr - mu) / sigma
        cdf_val = norm.cdf(z) - 2.0 * owens_t(z, alpha)
        delta = alpha / np.sqrt(1.0 + alpha**2)
        energy_arr = (x_arr - mu) * (2.0 * cdf_val - 1.0) + sigma * (
            4.0 * norm.pdf(z) * norm.cdf(alpha * z)
            + delta
            * np.sqrt(2.0 / np.pi)
            * (1.0 - 2.0 * norm.cdf(z * np.sqrt(1.0 + alpha**2)))
        )
        if energy_arr.ndim > 0:
            energy_arr = energy_arr.sum(axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        r"""Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict
            Parameters to create testing instances of the class. Each dict represents
            parameters to construct a test instance:
            - `MyClass(**params)` or `MyClass(**params[i])` creates a valid test.
            - `create_test_instance` uses the first (or only) dictionary in `params`.
        """
        return [
            {"mu": -1, "sigma": 2},
            {"mu": 0, "sigma": 1, "alpha": -2},
        ]
