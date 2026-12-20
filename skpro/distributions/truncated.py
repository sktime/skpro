"""Truncated distributions."""

from typing import Tuple, Union

import numpy as np
import pandas as pd

from skpro.distributions.base import BaseDistribution
from skpro.distributions.base._base import is_scalar_notnone


class TruncatedDistribution(BaseDistribution):
    r"""A truncated distribution.

    Given a univariate distribution, this distribution samples from the base
    distribution but truncates the values to lie between a specified lower and
    upper bound.
    Mathematically, it can be expressed as:

    .. math::
        Y \sim f(y \vert y \in I) = \frac{f(y)}{P(Y \in I)},

    where :math:`I` is the interval defined by the bounds and ``interval_type``,
    :math:`P(Y \in I)` is the total probability mass within that interval and
    :math:`f(y)` is the probability mass/density function.

    Parameters
    ----------
    distribution : BaseDistribution
        The distribution to truncate.

    lower : Union[float, int], optional
        The lower bound below which values are truncated.
        By default, this bound is exclusive (see ``interval_type``).

    upper : Union[float, int], optional
        The upper bound above which values are truncated.
        By default, this bound is inclusive (see ``interval_type``).

    interval_type : str, default="(]"
        Defines the inclusivity of the bounds. Must be one of:

        - "[]" : Closed interval (inclusive lower, inclusive upper).
        - "()" : Open interval (exclusive lower, exclusive upper).
        - "[)" : Half-open (inclusive lower, exclusive upper).
        - "(]" : Half-open (exclusive lower, inclusive upper).

    Examples
    --------
    >>> from skpro.distributions import Normal, TruncatedDistribution
    >>>
    >>> base = Normal(mu=1.0, sigma=1.0)
    >>> truncated = TruncatedDistribution(base, lower=0.0, upper=5.0)
    >>> samples = truncated.sample(1000)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["tingiskhan"],
        # estimator tags
        # --------------
        "capabilities:approx": ["energy", "mean", "var"],
        "capabilities:exact": [
            "ppf",
            "log_pmf",
            "log_pdf",
            "pmf",
            "pdf",
            "cdf",
        ],
        "distr:measuretype": "mixed",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(
        self,
        distribution: BaseDistribution,
        *,
        lower: Union[float, int] = None,
        upper: Union[float, int] = None,
        interval_type: str = "(]",
        index=None,
        columns=None,
    ):
        self.distribution = distribution
        self.lower = lower
        self.upper = upper
        self.interval_type = interval_type

        valid_intervals = {"[]", "()", "[)", "(]"}
        if interval_type not in valid_intervals:
            raise ValueError(f"interval_type must be one of {valid_intervals}")

        self._inclusive_lower = interval_type.startswith("[")
        self._inclusive_upper = interval_type.endswith("]")

        super().__init__(
            index=index if index is not None else distribution.index,
            columns=columns if columns is not None else distribution.columns,
        )

        # the capabilities of this (self) distribution are exact
        # if and only if the capabilities of the inner distribution are exact
        self_exact_capas = self.get_tag("capabilities:exact", []).copy()
        self_approx_capas = self.get_tag("capabilities:approx", []).copy()
        distr_exact_capas = distribution.get_tag("capabilities:exact", []).copy()
        for capa in self_exact_capas:
            if capa not in distr_exact_capas:
                self_exact_capas.remove(capa)
                self_approx_capas.append(capa)

        self.set_tags(**{"capabilities:exact": self_exact_capas})
        self.set_tags(**{"capabilities:approx": self_approx_capas})

        # the measure type of this distribution is discrete if the inner distribution
        # is discrete, and it is continuous if the inner distribution is continuous;
        # if the measure type of the inner distribution is mixed,
        # the result is indeterminate, but we keep it as mixed for API reasons
        inner_measuretype = distribution.get_tag("distr:measuretype", "mixed")
        self.set_tags(**{"distr:measuretype": inner_measuretype})

        inner_paramtype = distribution.get_tag("distr:paramtype", "parametric")
        if inner_paramtype != "parametric":
            self.set_tags(**{"distr:paramtype": inner_paramtype})

    def _get_low_high_prob(self) -> Tuple[float, float]:
        prob_at_lower = (
            self.distribution.cdf(self.lower) if self.lower is not None else 0.0
        )
        prob_at_upper = (
            self.distribution.cdf(self.upper) if self.upper is not None else 1.0
        )

        if self.get_tag("distr:measuretype") != "continuous":
            if self.lower is not None and self._inclusive_lower:
                prob_at_lower -= self.distribution.pmf(self.lower)

            if self.upper is not None and not self._inclusive_upper:
                prob_at_upper -= self.distribution.pmf(self.upper)

        return prob_at_lower, prob_at_upper

    def _calculate_density(self, x: np.ndarray, fun, as_log: bool):
        inf = float("inf")

        lower_bound = self.lower if self.lower is not None else -inf
        upper_bound = self.upper if self.upper is not None else inf

        if self._inclusive_lower:
            flag_lower = x >= lower_bound
        else:
            flag_lower = x > lower_bound

        if self._inclusive_upper:
            flag_upper = x <= upper_bound
        else:
            flag_upper = x < upper_bound

        is_valid = flag_lower & flag_upper

        prob_base = fun(x)
        cdf_lower, cdf_upper = self._get_low_high_prob()

        normalizer = cdf_upper - cdf_lower

        if as_log:
            prob_truncated = prob_base - np.log(normalizer)
        else:
            prob_truncated = prob_base / normalizer

        return np.where(is_valid, prob_truncated, -inf if as_log else 0.0)

    def _ppf(self, p):
        prob_at_lower, prob_at_upper = self._get_low_high_prob()
        factor = prob_at_upper - prob_at_lower
        offset = prob_at_lower

        shifted_p = p * factor + offset

        # NB: some parameterizations of discrete distributions may lead to rounding
        # errors, causing "off-by-one" issues in the quantile function. As a
        # workaround we subtract a small epsilon value.
        eps = np.finfo(p.dtype).eps
        shifted_p = np.clip(shifted_p - eps, 0.0, 1.0)

        return self.distribution.ppf(shifted_p)

    def _cdf(self, x):
        prob_at_lower, prob_at_upper = self._get_low_high_prob()
        cdf = (self.distribution.cdf(x) - prob_at_lower) / (
            prob_at_upper - prob_at_lower
        )
        return np.clip(cdf, 0.0, 1.0)

    def _log_pdf(self, x):
        return self._calculate_density(x, self.distribution.log_pdf, as_log=True)

    def _pdf(self, x):
        return self._calculate_density(x, self.distribution.pdf, as_log=False)

    def _pmf(self, x):
        return self._calculate_density(x, self.distribution.pmf, as_log=False)

    def _log_pmf(self, x):
        return self._calculate_density(x, self.distribution.log_pmf, as_log=True)

    def _construct_subset(
        self,
        distribution,
        lower,
        upper,
        index=None,
        columns=None,
    ):
        """Construct a subset instance of ``type(self)``."""
        return type(self)(
            distribution=distribution,
            lower=lower,
            upper=upper,
            interval_type=self.interval_type,
            index=index,
            columns=columns,
        )

    def _subset_bound(self, val, name, rowidx, colidx, coerce_scalar=False):
        """Subset a truncation bound parameter, handling None and broadcasting."""
        if val is None or np.ndim(val) == 0:
            if coerce_scalar and isinstance(val, np.ndarray):
                return val.item()
            return val
        return self._subset_param(
            self._bc_params[name],
            rowidx=rowidx,
            colidx=colidx,
            coerce_scalar=coerce_scalar,
        )

    def _iloc(self, rowidx=None, colidx=None):
        if is_scalar_notnone(rowidx) and is_scalar_notnone(colidx):
            return self._iat(rowidx, colidx)
        if is_scalar_notnone(rowidx):
            rowidx = pd.Index([rowidx])
        if is_scalar_notnone(colidx):
            colidx = pd.Index([colidx])

        if self.ndim == 0 and (rowidx is not None or colidx is not None):
            raise IndexError(
                f"index {rowidx}, {colidx} is out of bounds for scalar distribution"
            )

        distr = (
            self.distribution
            if self.distribution.ndim == 0
            else self.distribution.iloc[rowidx, colidx]
        )
        lower = self._subset_bound(self.lower, "lower", rowidx=rowidx, colidx=colidx)
        upper = self._subset_bound(self.upper, "upper", rowidx=rowidx, colidx=colidx)

        def _subset_index(idx, subs):
            if subs is None:
                return idx
            if isinstance(subs, slice):
                return idx[subs]
            return idx.take(subs)

        new_index = _subset_index(self.index, rowidx)
        new_columns = _subset_index(self.columns, colidx)

        return self._construct_subset(
            distribution=distr,
            lower=lower,
            upper=upper,
            index=new_index,
            columns=new_columns,
        )

    def _iat(self, rowidx=None, colidx=None):
        if rowidx is None or colidx is None:
            raise ValueError("iat method requires both row and column index")
        if (
            not is_scalar_notnone(rowidx)
            or not is_scalar_notnone(colidx)
            or isinstance(rowidx, bool)
            or isinstance(colidx, bool)
        ):
            raise ValueError("iat method requires scalar row and column indices")

        if self.ndim == 0:
            if rowidx != 0 or colidx != 0:
                raise IndexError(
                    f"index {rowidx}, {colidx} is out of bounds for scalar distribution"
                )
            distr_iat = (
                self.distribution
                if self.distribution.ndim == 0
                else self.distribution.iat[0, 0]
            )
        else:
            # Validate positional bounds against self and resolve negative indices
            _ = self.index[rowidx]
            _ = self.columns[colidx]
            distr_iat = (
                self.distribution.iat[0, 0]
                if self.distribution.ndim == 0
                else self.distribution.iat[rowidx, colidx]
            )

        lower_iat = self._subset_bound(
            self.lower, "lower", rowidx=rowidx, colidx=colidx, coerce_scalar=True
        )
        upper_iat = self._subset_bound(
            self.upper, "upper", rowidx=rowidx, colidx=colidx, coerce_scalar=True
        )

        return self._construct_subset(
            distribution=distr_iat,
            lower=lower_iat,
            upper=upper_iat,
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):  # noqa: D102
        import pandas as pd

        from skpro.distributions import Normal, Poisson

        # scalar
        dist = Poisson(mu=1.0)
        params1 = {
            "distribution": dist,
            "lower": 0,
            "upper": 5,
        }

        # array
        idx = pd.Index([1, 2])
        cols = pd.Index(["a", "b"])
        n_array = Poisson(mu=[[1, 2], [3, 4]], columns=cols, index=idx)
        params2 = {
            "distribution": n_array,
            "lower": 0,
            "upper": 5,
            "index": idx,
            "columns": cols,
        }

        # scalar
        dist = Normal(mu=1.0, sigma=1.0)
        params3 = {
            "distribution": dist,
            "lower": 0,
            "upper": 5,
        }

        # array
        idx = pd.Index([1, 2])
        cols = pd.Index(["a", "b"])
        n_array = Normal(mu=[[1, 2], [3, 4]], sigma=1.0, columns=cols, index=idx)
        params4 = {
            "distribution": n_array,
            "lower": 0,
            "upper": 5,
            "index": idx,
            "columns": cols,
        }

        # scalar and interval_type: [)
        dist = Normal(mu=1.0, sigma=1.0)
        params5 = {
            "distribution": dist,
            "lower": 0,
            "upper": 5,
            "interval_type": "[)",
        }

        # array and interval_type: []
        idx = pd.Index([1, 2])
        cols = pd.Index(["a", "b"])
        n_array = Poisson(mu=[[1, 2], [3, 4]], columns=cols, index=idx)
        params6 = {
            "distribution": n_array,
            "lower": 0,
            "upper": 5,
            "interval_type": "[]",
            "index": idx,
            "columns": cols,
        }

        # array and interval_type: ()
        idx = pd.Index([1, 2])
        cols = pd.Index(["a", "b"])
        n_array = Normal(mu=[[1, 2], [3, 4]], sigma=1.0, columns=cols, index=idx)
        params7 = {
            "distribution": n_array,
            "lower": 0,
            "upper": 5,
            "interval_type": "()",
            "index": idx,
            "columns": cols,
        }

        # interval_type: (]
        dist = Poisson(mu=1.0)
        params8 = {
            "distribution": dist,
            "lower": 0,
            "upper": 5,
            "interval_type": "(]",
        }

        return [
            params1,
            params2,
            params3,
            params4,
            params5,
            params6,
            params7,
            params8,
        ]
