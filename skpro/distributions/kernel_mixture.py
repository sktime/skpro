# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Kernel mixture distribution (kernel density estimate)."""

__author__ = ["amaydixit11"]

import numpy as np
import pandas as pd
from scipy.special import erf

from skpro.distributions.base import BaseDistribution

_KERNEL_VARIANCE = {
    "gaussian": 1.0,
    "epanechnikov": 1.0 / 5.0,
    "tophat": 1.0 / 3.0,
    "cosine": 1.0 - 8.0 / (np.pi**2),
    "linear": 1.0 / 6.0,
}


def _normal_abs_mean(delta, sigma):
    """Return E|Z| for Z normal with mean delta and standard deviation sigma."""
    if sigma == 0:  # A subnormal bandwidth can round to zero after scaling.
        return np.abs(delta)
    # In the tails the exponential term vanishes even if z**2 overflows.
    with np.errstate(over="ignore", under="ignore"):
        z = delta / sigma
        density = np.sqrt(2 / np.pi) * np.exp(-0.5 * z**2)
        return delta * erf(z / np.sqrt(2)) + sigma * density


class KernelMixture(BaseDistribution):
    r"""Kernel mixture distribution, a.k.a. kernel density estimate.

    This distribution represents a smooth nonparametric density estimate
    as a weighted mixture of kernel functions centered at support points:

    .. math::

        f(x) = \sum_{i=1}^{n} w_i \frac{1}{h} K\!\left(\frac{x - x_i}{h}\right)

    where :math:`K` is the kernel function, :math:`h` is the bandwidth,
    :math:`x_i` are the support points, and :math:`w_i` are the weights
    (summing to 1).

    This is a vectorized special case of ``Mixture`` where all components
    share a common kernel type and bandwidth. Unlike ``Mixture``, it does
    not create per-component distribution objects, making it efficient
    for large numbers of support points (e.g., kernel density estimation).

    Parameters
    ----------
    support : array-like, 1D
        Support points (data) on which the kernel density is centered.
        A 1D array, support points are shared across all marginals.
    h : float, or str ``"scott"`` or ``"silverman"``, default=1.0
        Bandwidth of the kernel.
        If float, used directly as the bandwidth parameter ``h``.
        If ``"scott"``, bandwidth is computed as
        ``n**(-1/5) * std(support, ddof=1)``.
        If ``"silverman"``, bandwidth is computed as
        ``(4/(3*n))**(1/5) * std(support, ddof=1)``.
    kernel : str or ``BaseDistribution``, default="gaussian"
        The kernel function to use.
        If str, must be one of the built-in kernels:
        ``"gaussian"``, ``"epanechnikov"``, ``"tophat"``,
        ``"cosine"``, ``"linear"``.
        If a ``BaseDistribution`` instance, it is used as a zero-centered,
        unit-scale kernel. The distribution must be scalar (0D).
    weights : array-like (1D or 2D) or None, default=None
        Weights for each support point. If None, uniform weights are used.
        If 1D, must have length ``n`` (same as ``support``), and the same
        weights are shared across all distribution instances.
        If 2D, must have shape ``(n_instances, n)``, providing a separate
        weight vector for each distribution instance (row of ``index``).
        All weights must be non-negative; each row must sum to a positive
        value. Internally, weights are row-normalized to sum to 1.
    random_state : int, np.random.Generator, or None, default=None
        Controls randomness for reproducible sampling.
        If int, used as seed for ``np.random.default_rng``.
        If ``np.random.Generator``, used directly.
        If None, a fresh unseeded ``default_rng()`` is created at init.

        .. note::

            When ``kernel`` is a ``BaseDistribution`` instance, the kernel's
            own RNG is used for noise generation and is **not** controlled
            by ``random_state``.  Only the support-point selection is
            reproducible in that case.

    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions.kernel_mixture import KernelMixture
    >>> import numpy as np
    >>> import pandas as pd

    Scalar distribution with built-in Gaussian kernel:

    >>> support = np.array([0.0, 1.0, 2.0, 3.0, 4.0])
    >>> km = KernelMixture(support=support, h=0.5, kernel="gaussian")
    >>> float(km.mean())
    2.0
    >>> pdf_val = km.pdf(1.5)

    Using a distribution object as a custom kernel:

    >>> from skpro.distributions.normal import Normal
    >>> km_custom = KernelMixture(
    ...     support=[0.0, 1.0, 2.0],
    ...     h=0.5,
    ...     kernel=Normal(mu=0, sigma=1),
    ... )

    Using weighted support points:

    >>> km_weighted = KernelMixture(
    ...     support=[0.0, 1.0, 2.0],
    ...     h=0.5,
    ...     weights=[0.1, 0.3, 0.6],
    ... )
    >>> pdf_val = km_weighted.pdf(1.0)

    Per-instance (2D) weights for a batch of distributions:

    >>> weights_2d = [[0.5, 0.3, 0.2], [0.1, 0.3, 0.6]]
    >>> km_batch = KernelMixture(
    ...     support=[0.0, 1.0, 2.0],
    ...     h=0.5,
    ...     weights=weights_2d,
    ...     index=pd.RangeIndex(2),
    ...     columns=pd.Index(["y"]),
    ... )
    >>> means = km_batch.mean()

    See Also
    --------
    Mixture : Mixture of arbitrary distribution objects.
    Empirical : Empirical distribution (weighted sum of deltas).

    Notes
    -----
    Evaluation cost is ``O(len(support) * len(x))`` for ``pdf`` and ``cdf``.
    Very large support arrays (e.g. >10 000 points) may be slow.

    For the built-in Gaussian kernel, ``energy(x)`` is exact and linear in the
    number of support points per observation. Self-energy (``energy()``) is
    also exact and takes quadratic time per distinct weight vector.
    Other kernels use the sampling approximation.

    When ``weights`` is 1D (or None), the same weights are shared across all
    distribution instances.  When ``weights`` is 2D, each row of ``index``
    gets its own weight vector, enabling e.g. Nadaraya-Watson conditional
    density estimation where each test point has different kernel weights.
    """

    _tags = {
        "capabilities:approx": ["energy", "ppf", "pdfnorm"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "nonparametric",
        "broadcast_init": "off",
    }

    _VALID_KERNELS = {"gaussian", "epanechnikov", "tophat", "cosine", "linear"}

    def __init__(
        self,
        support,
        h=1.0,
        kernel="gaussian",
        weights=None,
        random_state=None,
        index=None,
        columns=None,
    ):
        self.support = support
        self.h = h
        self.kernel = kernel
        self.weights = weights
        self.random_state = random_state

        if isinstance(random_state, np.random.Generator):
            self._rng = random_state
        elif random_state is not None:
            self._rng = np.random.default_rng(random_state)
        else:
            self._rng = np.random.default_rng()

        if isinstance(kernel, str):
            if kernel not in self._VALID_KERNELS:
                raise ValueError(
                    f"Unknown kernel '{kernel}'. "
                    f"Must be one of {sorted(self._VALID_KERNELS)}."
                )
            self._kernel_mode = "builtin"
        elif isinstance(kernel, BaseDistribution):
            if kernel.ndim != 0:
                raise ValueError(
                    "kernel distribution must be scalar (0D), "
                    f"got ndim={kernel.ndim}."
                )
            kernel_mean = float(np.ravel(np.asarray(kernel.mean()))[0])
            if abs(kernel_mean) > 1e-6:
                import warnings

                warnings.warn(
                    f"kernel distribution has non-zero mean ({kernel_mean}). "
                    "KernelMixture assumes a zero-centered kernel; "
                    "mean() and var() may be incorrect.",
                    UserWarning,
                    stacklevel=2,
                )
            self._kernel_mode = "distribution"
        else:
            raise TypeError(
                f"kernel must be a string or a BaseDistribution instance, "
                f"got {type(kernel).__name__}."
            )

        self._support = np.asarray(support, dtype=float).ravel()
        n = len(self._support)

        if isinstance(h, str):
            import warnings

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)
                std = np.std(self._support, ddof=1)
            if np.isnan(std) or std < 1e-15:
                std = 1.0
            if h == "scott":
                self._h = n ** (-1.0 / 5.0) * std
            elif h == "silverman":
                self._h = (4.0 / (3.0 * n)) ** (1.0 / 5.0) * std
            else:
                raise ValueError(
                    f"Unknown h rule '{h}'. "
                    "Must be a float, 'scott', or 'silverman'."
                )
        else:
            self._h = float(h)
            if self._h <= 0:
                raise ValueError(f"h must be positive, got {self._h}.")

        if weights is None:
            self._weights = np.ones(n) / n
            self._weights_2d = False
        else:
            w = np.asarray(weights, dtype=float)
            if w.ndim == 1:
                if len(w) != n:
                    raise ValueError(
                        f"weights length ({len(w)}) must match "
                        f"support length ({n})."
                    )
                if np.any(w < 0):
                    raise ValueError("All weights must be non-negative.")
                w_sum = np.sum(w)
                if w_sum <= 0:
                    raise ValueError("weights must have positive sum.")
                self._weights = w / w_sum
                self._weights_2d = False
            elif w.ndim == 2:
                if w.shape[1] != n:
                    raise ValueError(
                        f"weights columns ({w.shape[1]}) must match "
                        f"support length ({n})."
                    )
                if np.any(w < 0):
                    raise ValueError("All weights must be non-negative.")
                row_sums = w.sum(axis=1, keepdims=True)
                if np.any(row_sums <= 0):
                    raise ValueError("Each row of weights must have positive sum.")
                self._weights = w / row_sums
                self._weights_2d = True
            else:
                raise ValueError("weights must be 1D or 2D array-like.")

        super().__init__(index=index, columns=columns)

        if self.kernel == "gaussian":
            exact = self.get_tag("capabilities:exact") + ["energy"]
            approx = self.get_tag("capabilities:approx").copy()
            approx.remove("energy")
            self.set_tags(
                **{"capabilities:approx": approx, "capabilities:exact": exact}
            )

    def _init_shape_bc(self, index=None, columns=None):
        if self._weights_2d and index is None:
            n_rows = self._weights.shape[0]
            index = pd.RangeIndex(n_rows)
            self._index = index

        if index is None and columns is None:
            self._shape = ()
        else:
            n_rows = len(index) if index is not None else 1
            n_cols = len(columns) if columns is not None else 1
            if self._weights_2d and self._weights.shape[0] != n_rows:
                raise ValueError(
                    f"weights rows ({self._weights.shape[0]}) must match "
                    f"index length ({n_rows})."
                )
            self._shape = (n_rows, n_cols)

    def _kernel_pdf(self, u):
        """Evaluate kernel pdf K(u), vectorized."""
        if self._kernel_mode == "distribution":
            u_arr = np.asarray(u, dtype=float)
            return np.asarray(self.kernel._pdf(u_arr), dtype=float).reshape(u_arr.shape)

        if self.kernel == "gaussian":
            return np.exp(-0.5 * u**2) / np.sqrt(2 * np.pi)
        elif self.kernel == "epanechnikov":
            return np.where(np.abs(u) <= 1, 0.75 * (1 - u**2), 0.0)
        elif self.kernel == "tophat":
            return np.where(np.abs(u) <= 1, 0.5, 0.0)
        elif self.kernel == "cosine":
            return np.where(
                np.abs(u) <= 1,
                (np.pi / 4) * np.cos(np.pi * u / 2),
                0.0,
            )
        elif self.kernel == "linear":
            return np.where(np.abs(u) <= 1, 1 - np.abs(u), 0.0)
        else:
            raise ValueError(f"Unsupported kernel '{self.kernel}'.")

    def _kernel_cdf(self, u):
        """Evaluate kernel cdf, vectorized."""
        if self._kernel_mode == "distribution":
            u_arr = np.asarray(u, dtype=float)
            return np.asarray(self.kernel._cdf(u_arr), dtype=float).reshape(u_arr.shape)

        if self.kernel == "gaussian":
            return 0.5 * (1 + erf(u / np.sqrt(2)))
        elif self.kernel == "epanechnikov":
            cdf_inner = 0.5 + 0.75 * u - 0.25 * u**3
            return np.where(u < -1, 0.0, np.where(u > 1, 1.0, cdf_inner))
        elif self.kernel == "tophat":
            cdf_inner = 0.5 * (1 + u)
            return np.where(u < -1, 0.0, np.where(u > 1, 1.0, cdf_inner))
        elif self.kernel == "cosine":
            cdf_inner = 0.5 + 0.5 * np.sin(np.pi * u / 2)
            return np.where(u < -1, 0.0, np.where(u > 1, 1.0, cdf_inner))
        elif self.kernel == "linear":
            cdf_low = 0.5 * (1 + u) ** 2
            cdf_high = 1 - 0.5 * (1 - u) ** 2
            cdf_inner = np.where(u <= 0, cdf_low, cdf_high)
            return np.where(u < -1, 0.0, np.where(u > 1, 1.0, cdf_inner))
        else:
            raise ValueError(f"Unsupported kernel '{self.kernel}'.")

    def _kernel_sample(self, size, rng):
        """Sample from the kernel distribution."""
        if self._kernel_mode == "distribution":
            if self.random_state is not None:
                import warnings

                warnings.warn(
                    "random_state does not control reproducibility when "
                    "kernel is a BaseDistribution instance. The kernel's "
                    "own RNG is used for noise generation.",
                    UserWarning,
                    stacklevel=3,
                )
            n_total = int(np.prod(size)) if isinstance(size, tuple) else size
            samples_df = self.kernel.sample(n_total)
            samples = samples_df.values.ravel()
            if isinstance(size, tuple):
                return samples.reshape(size)
            return samples

        if self.kernel == "gaussian":
            return rng.standard_normal(size)
        elif self.kernel == "tophat":
            return rng.uniform(-1, 1, size)
        elif self.kernel == "epanechnikov":
            return self._rejection_sample(size, lambda u: 1 - u**2, rng)
        elif self.kernel == "cosine":
            return self._rejection_sample(size, lambda u: np.cos(np.pi * u / 2), rng)
        elif self.kernel == "linear":
            return rng.triangular(-1, 0, 1, size)
        else:
            raise ValueError(f"Unsupported kernel '{self.kernel}'.")

    @staticmethod
    def _rejection_sample(size, accept_fn, rng):
        """Rejection-sample from uniform(-1,1) with given acceptance function."""
        n_total = int(np.prod(size)) if isinstance(size, tuple) else size
        samples = np.empty(n_total)
        count = 0
        while count < n_total:
            proposal = rng.uniform(-1, 1, n_total - count)
            accept_prob = accept_fn(proposal)
            accepted = proposal[rng.random(n_total - count) < accept_prob]
            n_accept = min(len(accepted), n_total - count)
            samples[count : count + n_accept] = accepted[:n_accept]
            count += n_accept
        return samples.reshape(size) if isinstance(size, tuple) else samples

    def _kernel_variance(self):
        """Return the variance of the kernel function."""
        if self._kernel_mode == "distribution":
            var_val = self.kernel.var()
            if hasattr(var_val, "values"):
                return float(var_val.values.ravel()[0])
            return float(var_val)
        return _KERNEL_VARIANCE[self.kernel]

    def _mean(self):
        r"""Return expected value of the distribution.

        For a kernel mixture:
        :math:`\mathbb{E}[X] = \sum_i w_i x_i`
        """
        if self._weights_2d:
            mean_vals = self._weights @ self._support
            return np.broadcast_to(mean_vals[:, None], self.shape).copy()
        mean_val = np.sum(self._weights * self._support)
        if self.ndim > 0:
            return np.full(self.shape, mean_val)
        return mean_val

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        For a kernel mixture, by the law of total variance:
        :math:`\mathrm{Var}[X] = h^2 \mathrm{Var}[K] + \sum_i w_i (x_i - \mu)^2`
        """
        h = self._h
        kernel_var = self._kernel_variance()
        if self._weights_2d:
            means = self._weights @ self._support
            deviations = self._support[None, :] - means[:, None]
            weighted_var = np.sum(self._weights * deviations**2, axis=1)
            var_vals = h**2 * kernel_var + weighted_var
            return np.broadcast_to(var_vals[:, None], self.shape).copy()
        mean_val = np.sum(self._weights * self._support)
        weighted_var = np.sum(self._weights * (self._support - mean_val) ** 2)
        var_val = h**2 * kernel_var + weighted_var
        if self.ndim > 0:
            return np.full(self.shape, var_val)
        return var_val

    def _support_blocks(self):
        """Yield slices to bound the size of intermediate energy arrays."""
        block_size = 128
        for start in range(0, len(self._support), block_size):
            yield slice(start, start + block_size)

    def _energy_terms(self, left, right, factor):
        """Return distances grouped by the scale to restore after weighting."""
        h = self._h
        terms = {}
        with np.errstate(over="ignore", under="ignore"):
            # A very wide kernel needs room for both the difference and spread.
            if h > np.finfo(float).max / 4:
                return {4.0: _normal_abs_mean(left / 4 - right / 4, factor * (h / 4))}

            delta = left - right
            tiny = np.finfo(float).tiny
            if h < tiny:
                # Scale up before weighting. For |delta| < 1, delta / tiny
                # stays finite. Farther out the spread has no effect at this precision.
                near = np.abs(delta) < 1.0
                scaled = np.where(near, delta, 0.0) / tiny
                values = _normal_abs_mean(scaled, factor * (h / tiny))
                terms[tiny] = np.where(near, values, 0.0)
                distances = np.where(near, 0.0, np.abs(delta))
            else:
                distances = _normal_abs_mean(delta, factor * h)

            # Only rescale overflowing pairs. Two large centers can be identical.
            overflow = np.isinf(distances)
            if np.any(overflow):
                scaled = _normal_abs_mean(left / 4 - right / 4, factor * (h / 4))
                terms[4.0] = np.where(overflow, scaled, 0.0)
                distances = np.where(overflow, 0.0, distances)
            terms[1.0] = distances
        return terms

    def _gaussian_energy(self, x=None):
        """Average absolute normal differences in blocks of support points."""
        weights = self._weights
        if x is not None and self._weights_2d:
            weights = weights[:, None, :]

        totals = {}
        with np.errstate(under="ignore"):
            for block in self._support_blocks():
                centers = self._support[block]
                if x is None:
                    # Two independent components have difference variance 2 h^2.
                    terms = self._energy_terms(
                        centers[:, None], self._support, np.sqrt(2)
                    )
                else:
                    terms = self._energy_terms(x[..., None], centers, 1.0)
                for scale, values in terms.items():
                    if x is None:
                        values = weights @ values.T
                    partial = np.sum(weights[..., block] * values, axis=-1)
                    totals[scale] = totals.get(scale, 0.0) + partial
            return sum(scale * total for scale, total in totals.items())

    def _energy_self(self):
        """Return E|X-Y| for two independent draws from the mixture."""
        if self.kernel != "gaussian":
            return super()._energy_self()

        energy = self._gaussian_energy()
        if self.ndim == 0:
            return float(energy)
        # All columns of a row share its mixture weights.
        return np.broadcast_to(energy * self.shape[1], (self.shape[0],))

    def _energy_x(self, x):
        """Return E|X-x| by averaging the component energies."""
        if self.kernel != "gaussian":
            return super()._energy_x(x)

        energy = self._gaussian_energy(x)
        if self.ndim == 0:
            return float(energy)
        return energy.sum(axis=1)

    def _pdf(self, x):
        """Probability density function."""
        h = self._h
        support = self._support
        weights = self._weights

        if self.ndim == 0:
            x_val = float(x)
            u = (x_val - support) / h
            return np.sum(weights * self._kernel_pdf(u)) / h

        x_flat = x.ravel()
        u = (x_flat[:, None] - support[None, :]) / h
        K = self._kernel_pdf(u)

        if self._weights_2d:
            n_rows, n_cols = self.shape
            w_exp = np.repeat(weights, n_cols, axis=0)
            pdf_flat = np.sum(w_exp * K, axis=1) / h
        else:
            pdf_flat = np.sum(weights[None, :] * K, axis=1) / h
        return pdf_flat.reshape(x.shape)

    def _log_pdf(self, x):
        """Logarithmic probability density function."""
        pdf_val = self._pdf(x)
        if np.isscalar(pdf_val):
            pdf_val = max(pdf_val, 1e-300)
        else:
            pdf_val = np.clip(pdf_val, 1e-300, None)
        return np.log(pdf_val)

    def _cdf(self, x):
        """Cumulative distribution function."""
        h = self._h
        support = self._support
        weights = self._weights

        if self.ndim == 0:
            x_val = float(x)
            u = (x_val - support) / h
            return np.sum(weights * self._kernel_cdf(u))

        x_flat = x.ravel()
        u = (x_flat[:, None] - support[None, :]) / h
        K_cdf = self._kernel_cdf(u)

        if self._weights_2d:
            n_rows, n_cols = self.shape
            w_exp = np.repeat(weights, n_cols, axis=0)
            cdf_flat = np.sum(w_exp * K_cdf, axis=1)
        else:
            cdf_flat = np.sum(weights[None, :] * K_cdf, axis=1)
        return cdf_flat.reshape(x.shape)

    def _sample(self, n_samples=None):
        """Sample from the distribution."""
        rng = self._rng
        h = self._h
        support = self._support
        weights = self._weights

        if n_samples is None:
            n_draw = 1
        else:
            n_draw = n_samples

        if self.ndim == 0:
            idx = rng.choice(len(support), size=n_draw, p=weights)
            centers = support[idx]
            noise = self._kernel_sample(n_draw, rng)
            samples = centers + h * noise

            if n_samples is None:
                return float(samples[0])
            return pd.DataFrame(samples, columns=self.columns)

        n_rows, n_cols = self.shape
        n_support = len(support)
        samples = np.empty((n_draw, n_rows, n_cols))

        if self._weights_2d:
            for i in range(n_rows):
                count = n_draw * n_cols
                idx = rng.choice(n_support, size=count, p=weights[i])
                centers = support[idx]
                noise = self._kernel_sample(count, rng)
                samples[:, i, :] = (centers + h * noise).reshape(n_draw, n_cols)
        else:
            total = n_draw * n_rows * n_cols
            idx = rng.choice(n_support, size=total, p=weights)
            centers = support[idx]
            noise = self._kernel_sample(total, rng)
            samples = (centers + h * noise).reshape(n_draw, n_rows, n_cols)

        if n_samples is None:
            return pd.DataFrame(samples[0], index=self.index, columns=self.columns)

        spl_index = pd.MultiIndex.from_product([range(n_draw), self.index])
        return pd.DataFrame(
            samples.reshape(n_draw * n_rows, n_cols),
            index=spl_index,
            columns=self.columns,
        )

    def _iloc(self, rowidx=None, colidx=None):
        """Subset distribution by integer row/column indices."""
        from skpro.distributions.base._base import is_scalar_notnone

        if is_scalar_notnone(rowidx) and is_scalar_notnone(colidx):
            return self._iat(rowidx, colidx)
        if is_scalar_notnone(rowidx):
            rowidx = pd.Index([rowidx])
        if is_scalar_notnone(colidx):
            colidx = pd.Index([colidx])

        index = self.index
        columns = self.columns

        if rowidx is not None:
            index_subset = index.take(rowidx)
        else:
            index_subset = index

        if colidx is not None:
            columns_subset = columns.take(colidx)
        else:
            columns_subset = columns

        if self._weights_2d and rowidx is not None:
            weights_subset = self._weights[rowidx]
        else:
            weights_subset = self.weights

        return KernelMixture(
            support=self.support,
            h=self.h,
            kernel=self.kernel,
            weights=weights_subset,
            random_state=self.random_state,
            index=index_subset,
            columns=columns_subset,
        )

    def _iat(self, rowidx=None, colidx=None):
        """Subset distribution to a single scalar element."""
        if self._weights_2d:
            weights_scalar = self._weights[rowidx]
        else:
            weights_scalar = self.weights

        return KernelMixture(
            support=self.support,
            h=self.h,
            kernel=self.kernel,
            weights=weights_scalar,
            random_state=self.random_state,
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        params1 = {
            "support": [0.0, 1.0, 2.0, 3.0, 4.0],
            "h": 0.5,
            "kernel": "gaussian",
        }
        params2 = {
            "support": [0.0, 1.0, 2.0, 3.0, 4.0],
            "h": 1.0,
            "kernel": "gaussian",
            "index": pd.RangeIndex(3),
            "columns": pd.Index(["a", "b"]),
        }
        params3 = {
            "support": [-1.0, 0.0, 1.0, 2.0],
            "h": 0.8,
            "kernel": "epanechnikov",
            "weights": [0.1, 0.4, 0.4, 0.1],
        }
        params4 = {
            "support": np.linspace(-2, 2, 20),
            "h": "scott",
            "kernel": "tophat",
        }
        params5 = {
            "support": [0.0, 1.0, 2.0],
            "h": 0.5,
            "kernel": "cosine",
            "index": pd.RangeIndex(2),
            "columns": pd.Index(["x"]),
        }
        params6 = {
            "support": [0.0, 1.0, 2.0, 3.0],
            "h": 0.5,
            "kernel": "gaussian",
            "weights": [
                [0.1, 0.2, 0.3, 0.4],
                [0.4, 0.3, 0.2, 0.1],
                [0.25, 0.25, 0.25, 0.25],
            ],
            "index": pd.RangeIndex(3),
            "columns": pd.Index(["y"]),
        }
        params7 = {
            "support": [-1.0, 0.0, 1.0],
            "h": 0.8,
            "kernel": "epanechnikov",
            "weights": [[0.5, 0.3, 0.2], [0.1, 0.1, 0.8]],
            "index": pd.RangeIndex(2),
            "columns": pd.Index(["a", "b"]),
        }
        return [params1, params2, params3, params4, params5, params6, params7]
