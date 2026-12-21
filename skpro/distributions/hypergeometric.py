# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Hypergeometric probability distribution."""

import math

import numpy as np
import pandas as pd
from scipy.special import gammaln
from scipy.stats import hypergeom, rv_discrete

from skpro.distributions.adapters.scipy import _ScipyAdapter

_INT64_MIN = np.iinfo(np.int64).min
_INT64_MAX = np.iinfo(np.int64).max
_INT64_MIN_FLOAT = float(_INT64_MIN)
_INT64_MAX_EXCL_FLOAT = float(1 << 63)
_LARGE_M_THRESHOLD = 1 << 53
_EXACT_SUM_N_EFF_LIMIT = 10_000


def _contains_bool(val) -> bool:
    """Check whether a scalar, sequence, or array-like contains boolean values."""
    if isinstance(val, (bool, np.bool_)):
        return True
    if isinstance(val, np.ndarray):
        if val.dtype == np.bool_:
            return True
        if val.dtype == object:
            return any(_contains_bool(el) for el in val.flat)
        return False
    if isinstance(val, pd.DataFrame):
        return any(
            dt == np.bool_ or (dt == object and _contains_bool(col.to_numpy()))
            for dt, (_, col) in zip(val.dtypes, val.items())
        )
    if isinstance(val, (pd.Series, pd.Index)):
        return _contains_bool(val.to_numpy())
    if isinstance(val, (list, tuple)):
        return any(_contains_bool(el) for el in val)
    return False


def _validate_int64_param(bc_val, raw_val, name: str) -> np.ndarray:
    """Validate an integer distribution parameter and safely cast to int64."""
    if _contains_bool(raw_val):
        raise ValueError(f"Parameter '{name}' must be an integer, not a boolean.")

    arr = np.asarray(bc_val)

    if arr.dtype == np.bool_:
        raise ValueError(f"Parameter '{name}' must be an integer, not a boolean.")

    if np.issubdtype(arr.dtype, np.signedinteger):
        if arr.dtype.itemsize > 8 and np.any((arr < _INT64_MIN) | (arr > _INT64_MAX)):
            raise ValueError(f"Parameter '{name}' must be within int64 range.")
        return arr.astype(np.int64)

    if np.issubdtype(arr.dtype, np.unsignedinteger):
        if np.any(arr > _INT64_MAX):
            raise ValueError(f"Parameter '{name}' must be within int64 range.")
        return arr.astype(np.int64)

    if np.issubdtype(arr.dtype, np.floating):
        if not np.all(np.isfinite(arr)):
            raise ValueError(f"Parameter '{name}' must be finite.")
        if not np.all(np.floor(arr) == arr):
            raise ValueError(f"Parameter '{name}' must be integer-valued.")
        if np.any((arr < _INT64_MIN_FLOAT) | (arr >= _INT64_MAX_EXCL_FLOAT)):
            raise ValueError(f"Parameter '{name}' must be within int64 range.")
        return arr.astype(np.int64)

    if arr.dtype == object:
        converted = []
        for el in arr.flat:
            if isinstance(el, (bool, np.bool_)):
                raise ValueError(
                    f"Parameter '{name}' must be an integer, not a boolean."
                )
            if isinstance(el, (int, np.integer)):
                val_int = int(el)
                if val_int < _INT64_MIN or val_int > _INT64_MAX:
                    raise ValueError(f"Parameter '{name}' must be within int64 range.")
                converted.append(val_int)
            elif isinstance(el, (float, np.floating)):
                if not np.isfinite(el):
                    raise ValueError(f"Parameter '{name}' must be finite.")
                if np.floor(el) != el:
                    raise ValueError(f"Parameter '{name}' must be integer-valued.")
                val_int = int(el)
                if val_int < _INT64_MIN or val_int > _INT64_MAX:
                    raise ValueError(f"Parameter '{name}' must be within int64 range.")
                converted.append(val_int)
            else:
                raise ValueError(f"Parameter '{name}' must be integer-valued.")
        return np.array(converted, dtype=np.int64).reshape(arr.shape)

    raise ValueError(f"Parameter '{name}' must be integer-valued.")


def _log_comb_gammaln(a: int, b: int) -> float:
    """Compute log(C(a, b)) using float64 gammaln without int64 overflow."""
    af = float(a)
    bf = float(b)
    return float(gammaln(af + 1.0) - gammaln(bf + 1.0) - gammaln(af - bf + 1.0))


def _large_M_log_pmf_scalar(k_val, M_val, n_val, N_val) -> float:
    """Compute overflow-safe log-PMF for large population size M >= 2**53."""
    if isinstance(k_val, (int, np.integer)):
        k = int(k_val)
    else:
        if np.isnan(k_val):
            return float("nan")
        if not np.isfinite(k_val) or np.floor(k_val) != k_val:
            return float("-inf")
        k = int(k_val)

    M = int(M_val)
    n = int(n_val)
    N = int(N_val)

    if k < max(0, n + N - M) or k > min(n, N):
        return float("-inf")

    if N > M - N:
        N = M - N
        k = n - k
    if n > M - n:
        n = M - n
        k = N - k
    if n < N:
        n, N = N, n

    if N <= _EXACT_SUM_N_EFF_LIMIT:
        res = sum(math.log1p(-n / (M - i)) for i in range(N - k)) + sum(
            math.log(n - j)
            + math.log(N - j)
            - math.log(j + 1)
            - math.log(M - N + k - j)
            for j in range(k)
        )
        return min(0.0, res)

    res = (
        _log_comb_gammaln(n, k)
        + _log_comb_gammaln(M - n, N - k)
        - _log_comb_gammaln(M, N)
    )
    return min(0.0, res)


class Hypergeometric(_ScipyAdapter):
    r"""Hypergeometric distribution.

    Discrete probability distribution modeling the number of Type I (success)
    objects drawn without replacement from a finite population.

    Most methods wrap ``scipy.stats.hypergeom``.
    The Hypergeometric distribution is parameterized by the total population
    size :math:`M`, the number of Type I objects in the population :math:`n`,
    and the number of draws without replacement :math:`N`, such that the
    probability mass function (PMF) is given by:

    .. math::
        P(X = k) = \frac{\binom{n}{k} \binom{M - n}{N - k}}{\binom{M}{N}},
        \quad \max(0, N + n - M) \leq k \leq \min(n, N)

    Parameters
    ----------
    M : int or array of int (1D or 2D)
        Total number of objects in the population. Must be a positive integer
        (:math:`M \geq 1`).
    n : int or array of int (1D or 2D)
        Total number of Type I (success) objects in the population. Must be an
        integer satisfying :math:`0 \leq n \leq M`.
    N : int or array of int (1D or 2D)
        Number of draws without replacement from the population. Must be an
        integer satisfying :math:`0 \leq N \leq M`.
    index : pd.Index, optional, default = RangeIndex
        Row index for the distribution when array-valued.
    columns : pd.Index, optional, default = RangeIndex
        Column index for the distribution when array-valued.

    Examples
    --------
    Scalar finite-population sampling (20 animals, 7 dogs, 12 drawn):

    >>> from skpro.distributions.hypergeometric import Hypergeometric
    >>> d = Hypergeometric(M=20, n=7, N=12)
    >>> float(d.mean())
    4.2

    2D array broadcasting across multiple populations:

    >>> d_arr = Hypergeometric(M=[[20, 40], [20, 50]], n=10, N=4)
    >>> d_arr.mean()
         0    1
    0  2.0  1.0
    1  2.0  0.8
    """

    _formula_docs = {
        "pmf": r"""
    For population size :math:`M`, number of Type I objects :math:`n`, and
    number of draws :math:`N`, the probability mass function is

    .. math::
        \mathbb{P}(X = k)
        = \frac{\binom{n}{k} \binom{M - n}{N - k}}{\binom{M}{N}},
        \quad k \in \{\max(0, N + n - M), \dots, \min(n, N)\}

    and :math:`\mathbb{P}(X = k) = 0` otherwise.
    """,
        #
        "log_pmf": r"""
    For population size :math:`M`, number of Type I objects :math:`n`, and
    number of draws :math:`N`, the log-pmf is

    .. math::
        \log \mathbb{P}(X = k)
        = \log \binom{n}{k} + \log \binom{M - n}{N - k} - \log \binom{M}{N}
    """,
        #
        "cdf": r"""
    For population size :math:`M`, number of Type I objects :math:`n`, and
    number of draws :math:`N`, the cumulative distribution function is

    .. math::
        F(x) = \sum_{k = \max(0, N + n - M)}^{\lfloor x \rfloor}
        \frac{\binom{n}{k} \binom{M - n}{N - k}}{\binom{M}{N}}

    with :math:`F(x) = 0` for :math:`x < \max(0, N + n - M)` and
    :math:`F(x) = 1` for :math:`x \geq \min(n, N)`.
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(q) = \min\{k \in \{\max(0, N + n - M), \dots, \min(n, N)\}
        : F(k) \geq q\}
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = N \frac{n}{M}
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = N \frac{n}{M} \frac{M - n}{M} \frac{M - N}{M - 1}

    for :math:`M > 1`, and :math:`\text{Var}(X) = 0` for :math:`M = 1`.
    """,
    }

    _tags = {
        # packaging info
        # --------------
        "authors": ["stackSentinel-32"],
        # estimator tags
        # --------------
        "capabilities:approx": ["energy"],
        "capabilities:exact": ["mean", "var", "pmf", "log_pmf", "cdf", "ppf"],
        "distr:measuretype": "discrete",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, M, n, N, index=None, columns=None):
        self.M = M
        self.n = n
        self.N = N

        super().__init__(index=index, columns=columns)

        M_arr = _validate_int64_param(self._bc_params["M"], M, "M")
        n_arr = _validate_int64_param(self._bc_params["n"], n, "n")
        N_arr = _validate_int64_param(self._bc_params["N"], N, "N")

        if np.any(M_arr < 1):
            raise ValueError("Parameter 'M' must be a positive integer (M >= 1).")

        if np.any(n_arr < 0):
            raise ValueError("Parameter 'n' must be a non-negative integer (n >= 0).")

        if np.any(N_arr < 0):
            raise ValueError("Parameter 'N' must be a non-negative integer (N >= 0).")

        if np.any(n_arr > M_arr):
            raise ValueError("Parameter 'n' must satisfy 0 <= n <= M.")

        if np.any(N_arr > M_arr):
            raise ValueError("Parameter 'N' must satisfy 0 <= N <= M.")

        self._bc_params["M"] = M_arr
        self._bc_params["n"] = n_arr
        self._bc_params["N"] = N_arr

    def _subset_param(self, val, rowidx=None, colidx=None, coerce_scalar=False):
        """Subset distribution parameter while preserving int64 dtype."""
        if val is None:
            return None
        arr = np.array(val)
        if len(arr.shape) == 2 and rowidx is not None:
            arr = arr[rowidx, :]
        if len(arr.shape) == 1 and colidx is not None:
            arr = arr[colidx]
        if len(arr.shape) >= 2 and colidx is not None:
            arr = arr[:, colidx]
        if np.issubdtype(arr.dtype, np.integer):
            arr = arr.astype(np.int64, copy=False)
        if coerce_scalar:
            arr = arr[(0,) * len(arr.shape)]
        return arr

    def _get_scipy_object(self) -> rv_discrete:
        return hypergeom

    def _get_scipy_param(self):
        M = self._bc_params["M"].astype(np.int64, copy=False)
        n = self._bc_params["n"].astype(np.int64, copy=False)
        N = self._bc_params["N"].astype(np.int64, copy=False)

        return [], {"M": M, "n": n, "N": N}

    def _log_pmf(self, x):
        M = self._bc_params["M"]
        if np.all(M < _LARGE_M_THRESHOLD):
            return super()._log_pmf(x)

        n = self._bc_params["n"]
        N = self._bc_params["N"]
        x_arr = np.asarray(x)
        x_bc, M_bc, n_bc, N_bc = np.broadcast_arrays(x_arr, M, n, N)
        large_mask = M_bc >= _LARGE_M_THRESHOLD

        if np.all(large_mask):
            res = np.empty(x_bc.shape, dtype=float)
        else:
            M_safe = np.where(large_mask, 1, M_bc)
            n_safe = np.where(large_mask, 0, n_bc)
            N_safe = np.where(large_mask, 0, N_bc)
            res = np.array(
                hypergeom.logpmf(x_bc, M=M_safe, n=n_safe, N=N_safe),
                dtype=float,
                copy=True,
            )

        for idx in np.argwhere(large_mask):
            t = tuple(idx)
            res[t] = _large_M_log_pmf_scalar(x_bc[t], M_bc[t], n_bc[t], N_bc[t])

        if x_bc.ndim == 0:
            return np.float64(res[()])
        return res

    def _pmf(self, x):
        M = self._bc_params["M"]
        if np.all(M < _LARGE_M_THRESHOLD):
            return super()._pmf(x)

        n = self._bc_params["n"]
        N = self._bc_params["N"]
        x_arr = np.asarray(x)
        x_bc, M_bc, n_bc, N_bc = np.broadcast_arrays(x_arr, M, n, N)
        large_mask = M_bc >= _LARGE_M_THRESHOLD

        if np.all(large_mask):
            res = np.exp(self._log_pmf(x))
        else:
            M_safe = np.where(large_mask, 1, M_bc)
            n_safe = np.where(large_mask, 0, n_bc)
            N_safe = np.where(large_mask, 0, N_bc)
            res = np.array(
                hypergeom.pmf(x_bc, M=M_safe, n=n_safe, N=N_safe),
                dtype=float,
                copy=True,
            )
            for idx in np.argwhere(large_mask):
                t = tuple(idx)
                res[t] = math.exp(
                    _large_M_log_pmf_scalar(x_bc[t], M_bc[t], n_bc[t], N_bc[t])
                )

        if x_bc.ndim == 0:
            return np.float64(res[()])
        return res

    def _var(self):
        M = self._bc_params["M"]
        with np.errstate(divide="ignore", invalid="ignore"):
            res = super()._var()
        if np.any(M == 1):
            res = np.where(M == 1, 0.0, res)
            if np.ndim(M) == 0:
                res = float(res)
        return res

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # 2D array broadcasting case
        params1 = {
            "M": [[20, 25], [30, 35], [40, 50]],
            "n": 10,
            "N": [[5, 8], [10, 12], [15, 20]],
        }
        # scalar with explicit index and columns
        params2 = {
            "M": 20,
            "n": 7,
            "N": 12,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # pure scalar case
        params3 = {"M": 20, "n": 7, "N": 12}

        return [params1, params2, params3]
