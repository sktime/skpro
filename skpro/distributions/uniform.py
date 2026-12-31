# copyright: sktime developers, BSD-3-Clause License (see LICENSE file)
"""Uniform probability distribution."""

import numpy as np
import pandas as pd

from skpro.distributions.base import BaseDistribution


class Uniform(BaseDistribution):
    r"""Continuous uniform distribution.

    The uniform distribution is parameterized by lower and upper bounds of interval,
    :math:`a` and :math`b`, such that the pdf is

    .. math:: f(x) = \frac{1}{b - a} \text{ for } a \leq x \leq b, \text{ and } 0 \text{ otherwise}

    The lower bound :math:`a` is represented by the parameter ``lower``,
    and the upper bound :math:`b` by the parameter ``upper``.

    Parameters
    ----------
    lower : float
        Lower bound of the distribution.
    upper : float, must be greater than lower
        Upper bound of the distribution.
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> from skpro.distributions import Uniform
    >>>
    >>> u = Uniform(lower=0, upper=5)
    """  # noqa E501

    _formula_docs = {
        "pdf": r"""
    For lower bound :math:`a` and upper bound :math:`b`,
    the probability density function is given by:

    .. math::
        f(x) =
        \begin{cases}
            \frac{1}{b - a}, & a \le x \le b \\
            0, & \text{otherwise}
        \end{cases}
    """,
        #
        "log_pdf": r"""
    For lower bound :math:`a` and upper bound :math:`b`,
    the log-density is given by:

    .. math::
        \log f(x) =
        \begin{cases}
            -\log(b - a), & a \le x \le b \\
            -\infty, & \text{otherwise}
        \end{cases}
    """,
        #
        "cdf": r"""
    For lower bound :math:`a` and upper bound :math:`b`,
    the cumulative distribution function is given by:

    .. math::
        F(x) =
        \begin{cases}
            0, & x < a \\
            \frac{x - a}{b - a}, & a \le x \le b \\
            1, & x > b
        \end{cases}
    """,
        #
        "ppf": r"""
    The quantile function (inverse cdf) is:

    .. math::
        F^{-1}(p; a, b) = a + p (b - a), \quad 0 \le p \le 1
    """,
        #
        "mean": r"""
    The expected value is:

    .. math::
        \mathbb{E}[X] = \frac{a + b}{2}
    """,
        #
        "var": r"""
    The variance is:

    .. math::
        \text{Var}(X) = \frac{(b - a)^2}{12}
    """,
        #
        "energy": r"""
    The self-energy is:

    .. math::
        \mathbb{E}[|X - Y|] = \frac{b - a}{3}

    The energy w.r.t. a constant :math:`x` is:

    .. math::
        \mathbb{E}[|X - x|] =
        \begin{cases}
            \left| x - \frac{a + b}{2} \right|, & x < a \text{ or } x > b \\
            \frac{(b - x)^2 + (a - x)^2}{2(b - a)}, & a \le x \le b
        \end{cases}
    """,
    }

    _tags = {
        "authors": ["an20805", "Vidit-lab"],
        "capabilities:approx": ["pdfnorm"],
        "capabilities:exact": ["pdf", "log_pdf", "cdf", "ppf", "mean", "var", "energy"],
        "distr:measuretype": "continuous",
        "distr:paramtype": "parametric",
        "broadcast_init": "on",
    }

    def __init__(self, lower, upper, index=None, columns=None):
        self.lower = lower
        self.upper = upper

        super().__init__(index=index, columns=columns)

        if self.ndim == 0 and lower >= upper:
            raise ValueError(
                "Error in Uniform distribution parameters, "
                "upper bound must be strictly greater than "
                "lower bound."
            )
        else:
            # use 2D broadcasted params for checking
            lower = self._bc_params["lower"]
            upper = self._bc_params["upper"]

            if np.any(lower >= upper):
                raise ValueError(
                    "Error in Uniform distribution parameters, "
                    "upper bound must be strictly greater than "
                    "lower bound."
                )

    def _pdf(self, x):
        """Probability density function.

        Parameters
        ----------
        x : 2D np.ndarray, same shape as ``self``
            values to evaluate the pdf at

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            pdf values at the given points
        """
        lower = self._bc_params["lower"]
        upper = self._bc_params["upper"]

        in_bounds = np.logical_and(x >= lower, x <= upper)
        pdf_arr = in_bounds / (upper - lower)
        return pdf_arr

    def _log_pdf(self, x):
        """Logarithmic probability density function.

        Parameters
        ----------
        x : 2D np.ndarray, same shape as ``self``
            values to evaluate the log of the pdf at

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            log pdf values at the given points
        """
        lower = self._bc_params["lower"]
        upper = self._bc_params["upper"]

        in_bounds = np.logical_and(x >= lower, x <= upper)
        log_pdf_arr = np.where(in_bounds, -np.log(upper - lower), -np.inf)
        return log_pdf_arr

    def _cdf(self, x):
        """Cumulative distribution function.

        Parameters
        ----------
        x : 2D np.ndarray, same shape as ``self``
            values to evaluate the cdf at

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            cdf values at the given points
        """
        lower = self._bc_params["lower"]
        upper = self._bc_params["upper"]

        in_bounds = (x >= lower) & (x <= upper)
        above_bound = x > upper

        cdf_arr = in_bounds * (x - lower) / (upper - lower) + above_bound
        return cdf_arr

    def _ppf(self, p):
        """Quantile function = percent point function = inverse cdf.

        Parameters
        ----------
        p : 2D np.ndarray, same shape as ``self``
            values to evaluate the ppf at

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            ppf values at the given points
        """
        lower = self._bc_params["lower"]
        upper = self._bc_params["upper"]

        ppf_arr = lower + p * (upper - lower)
        return ppf_arr

    def _mean(self):
        """Return expected value of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            expected value of distribution (entry-wise)
        """
        lower = self._bc_params["lower"]
        upper = self._bc_params["upper"]

        mean_arr = (lower + upper) / 2
        return mean_arr

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            variance of the distribution (entry-wise)
        """
        lower = self._bc_params["lower"]
        upper = self._bc_params["upper"]

        var_arr = (upper - lower) ** 2 / 12
        return var_arr

    def _energy_self(self):
        r"""Energy of self, w.r.t. self.

        :math:`\mathbb{E}[|X-Y|]`, where :math:`X, Y` are i.i.d. copies of self.

        Private method, to be implemented by subclasses.

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            energy values w.r.t. the given points
        """
        lower = self._bc_params["lower"]
        upper = self._bc_params["upper"]

        energy_arr = (upper - lower) / 3  # Expected absolute difference

        if energy_arr.ndim > 0:
            energy_arr = np.sum(energy_arr, axis=1)
        return energy_arr

    def _energy_x(self, x):
        r"""Energy of self, w.r.t. a constant frame x.

        :math:`\mathbb{E}[|X-x|]`, where :math:`X` is a copy of self,
        and :math:`x` is a constant.

        Private method, to be implemented by subclasses.

        Parameters
        ----------
        x : 2D np.ndarray, same shape as ``self``
            values to compute energy w.r.t. to

        Returns
        -------
        2D np.ndarray, same shape as ``self``
            energy values w.r.t. the given points
        """
        a = self._bc_params["lower"]
        b = self._bc_params["upper"]

        dtype = np.result_type(a, b, x, np.float64)
        if dtype.kind == "O":  # Mixed numeric pandas extension columns
            floats = [v.dtype for v in (a, b, x) if v.dtype.kind == "f"]
            dtype = np.result_type(np.float64, *floats)

        integer_bounds = all(
            v.dtype.kind in "iu"
            or (
                v.dtype.kind == "O"
                and pd.api.types.infer_dtype(v, skipna=False) == "integer"
            )
            for v in (a, b)
        )
        if integer_bounds and (np.any(a < -(2**53)) or np.any(b > 2**53)):
            # Keep adjacent integers distinct without expanding a wide interval.
            origin = np.clip(0, a.astype(object), b.astype(object))
            a, b = (np.subtract(v, origin, dtype=object) for v in (a, b))
            if pd.api.types.infer_dtype(x, skipna=False) == "integer":
                x = np.subtract(x, origin, dtype=object)
            else:
                # Translate the endpoints exactly. For floating observations
                # subtract the representable part first, then its rounding error.
                rounded = np.asarray(origin, dtype=dtype)
                as_int = np.frompyfunc(int, 1, 1)
                residual = origin - as_int(rounded)
                translated = (
                    np.asarray(x, dtype=dtype)
                    - rounded
                    - np.asarray(residual, dtype=dtype)
                )
                if x.dtype.kind == "O" and x.size > 1:
                    # A floating entry must not round its integer neighbours.
                    values, offsets = np.broadcast_arrays(x, origin)
                    is_integer = np.frompyfunc(pd.api.types.is_integer, 1, 1)
                    mask = is_integer(values).astype(bool)
                    translated[mask] = as_int(values[mask]) - as_int(offsets[mask])
                x = translated

        a, b, x = (np.asarray(v, dtype=dtype) for v in (a, b, x))
        clipped = np.clip(x, a, b)
        # Normalize the interval by a power of two before squaring distances.
        # For points outside it, add the distance to the nearest endpoint.
        _, exponent = np.frexp(np.maximum(np.abs(a), np.abs(b)))
        lo, hi, y = (np.ldexp(v, -exponent) for v in (a, b, clipped))
        inside = ((hi - y) ** 2 + (y - lo) ** 2) / (2 * (hi - lo))
        # Scale small terms up together to round subnormal sums only once.
        outside = np.abs(x - clipped)
        scale = np.minimum(0, np.maximum(exponent, np.frexp(outside)[1]))
        normalized = np.ldexp(inside, exponent - scale) + np.ldexp(outside, -scale)
        energy_arr = np.ldexp(normalized, scale)

        if energy_arr.ndim > 0:
            energy_arr = np.sum(energy_arr, axis=1)
        return energy_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"lower": 0, "upper": [5, 10]}
        params2 = {
            "lower": -5,
            "upper": 5,
            "index": pd.Index([1, 3, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"lower": 0, "upper": 3}

        return [params1, params2, params3]
