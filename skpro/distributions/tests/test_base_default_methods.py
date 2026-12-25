"""Test class for default methods.

This is not for direct use, but for testing whether the defaulting in various
methods works.

Testing works via TestAllDistributions which discovers the classes in
here, executes the public methods in interface conformance tests,
which in turn triggers the fallback defaults.
"""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
# adapted from sktime

__author__ = ["fkiraly"]

from unittest.mock import patch

import numpy as np
import pandas as pd
import pytest
from scipy.optimize import bisect
from scipy.special import erfinv

from skpro.distributions.base import BaseDistribution
from skpro.tests.test_switch import run_test_module_changed
from skpro.utils.estimator_checks import check_estimator


# normal distribution with exact implementations removed
class _DistrDefaultMethodTester(BaseDistribution):
    """Tester distribution for default methods.

    Example
    -------
    >>> # dummy example to keep testing framework happy
    """

    _tags = {
        "capabilities:approx": ["pdfnorm", "mean", "var", "energy", "log_pdf", "cdf"],
        "capabilities:exact": ["pdf", "ppf"],
        "distr:measuretype": "continuous",
        "broadcast_init": "on",
    }

    def __init__(self, mu, sigma, index=None, columns=None):
        self.mu = mu
        self.sigma = sigma

        super().__init__(index=index, columns=columns)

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
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        icdf_arr = mu + sigma * np.sqrt(2) * erfinv(2 * p - 1)
        return icdf_arr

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
        mu = self._bc_params["mu"]
        sigma = self._bc_params["sigma"]

        pdf_arr = np.exp(-0.5 * ((x - mu) / sigma) ** 2)
        pdf_arr = pdf_arr / (sigma * np.sqrt(2 * np.pi))
        return pdf_arr

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"mu": [[0, 1], [2, 3], [4, 5]], "sigma": 1}
        params2 = {
            "mu": 0,
            "sigma": 1,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"mu": 1, "sigma": 2}
        return [params1, params2, params3]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_base_default():
    """Test default methods.

    The _DistributionDefaultMethodTester class is not detected
    by TestAllDistributions (it is private), so we need to test it explicitly.

    check_estimator invokes a TestAllDistributions call.
    """
    check_estimator(_DistrDefaultMethodTester, raise_exceptions=True)


# normal distribution with only sample method
class _DistrDefaultMethodTesterOnlySample(BaseDistribution):
    """Tester distribution for default methods."""

    _tags = {
        "capabilities:approx": [
            "pdfnorm",
            "mean",
            "var",
            "energy",
            "log_pdf",
            "cdf",
            "pdf",
            "ppf",
        ],
        "capabilities:exact": [],
        "distr:measuretype": "continuous",
        "broadcast_init": "on",
    }

    def __init__(self, mu, sigma, index=None, columns=None):
        self.mu = mu
        self.sigma = sigma

        super().__init__(index=index, columns=columns)

    def _sample(self, n_samples=None):
        """Sample from the distribution.

        Parameters
        ----------
        n_samples : int, optional, default = None
            number of samples to draw from the distribution

        Returns
        -------
        pd.DataFrame
            samples from the distribution
        """
        if self.ndim == 0:
            if n_samples is None:
                return np.random.normal(loc=self.mu, scale=self.sigma)
            res = np.random.normal(loc=self.mu, scale=self.sigma, size=n_samples)
            return pd.DataFrame(res)
        # else: self.ndim is 2
        if n_samples is None:
            res_shape = self.shape
            vals = np.random.normal(loc=self.mu, scale=self.sigma, size=res_shape)
            return pd.DataFrame(vals, index=self.index, columns=self.columns)
        # else: n_samples is given
        res_shape = (n_samples * self.shape[0], self.shape[1])
        vals = np.random.normal(loc=self.mu, scale=self.sigma, size=res_shape)
        multiindes = pd.MultiIndex.from_product(np.arange(n_samples), self.index)
        return pd.DataFrame(vals, index=multiindes, columns=self.columns)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # array case examples
        params1 = {"mu": [[0, 1], [2, 3], [4, 5]], "sigma": 1}
        params2 = {
            "mu": 0,
            "sigma": 1,
            "index": pd.Index([1, 2, 5]),
            "columns": pd.Index(["a", "b"]),
        }
        # scalar case examples
        params3 = {"mu": 1, "sigma": 2}
        return [params1, params2, params3]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_base_default_minimal_cdf():
    """Test default cdf method."""
    minimal_n = _DistrDefaultMethodTesterOnlySample(mu=0, sigma=1)
    assert minimal_n.cdf(0) < minimal_n.cdf(100)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_ppf_fallback_out_of_range_probabilities():
    """The generic ppf fallback returns NaN for invalid probabilities."""
    from skpro.distributions.mixture import Mixture
    from skpro.distributions.normal import Normal

    scalar = Mixture(
        distributions=[
            ("n1", Normal(mu=0, sigma=1)),
            ("n2", Normal(mu=1, sigma=1)),
        ]
    )
    array = Mixture(
        distributions=[
            ("n1", Normal(mu=[[0, 1]], sigma=1)),
            ("n2", Normal(mu=[[1, 2]], sigma=1)),
        ]
    )

    for probability in (-0.1, 1.1):
        assert np.isnan(scalar.ppf(probability))
        ppf = array.ppf(np.full(array.shape, probability))
        assert np.isnan(ppf.to_numpy()).all()

    for probability in (-0.1, np.nan):
        mixed_ppf = array.ppf(np.array([[probability, 0.5]]))
        assert np.isnan(mixed_ppf.iloc[0, 0])
        assert np.isfinite(mixed_ppf.iloc[0, 1])


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("p", [0.05, 0.5, 0.95, 1.0])
def test_ppf_fallback_same_as_scipy_bisect(p):
    """The generic ppf fallback returns exactly the same as scipy bisect."""
    from skpro.distributions.delta import Delta
    from skpro.distributions.mixture import Mixture
    from skpro.distributions.normal import Normal
    from skpro.distributions.poisson import Poisson
    from skpro.distributions.uniform import Uniform

    components = [
        [Normal(mu=-20, sigma=1), Normal(mu=20, sigma=1)],  # cdf is almost flat at 0
        [Uniform(lower=0, upper=1), Uniform(lower=2, upper=3)],
        [Delta(c=1), Delta(c=2)],
        [Poisson(mu=2), Poisson(mu=9)],
    ]
    for dists in components:
        mixture = Mixture(dists)
        expected = bisect(lambda x: mixture.cdf(x) - p, -1e6, 1e6)  # noqa: B023
        assert mixture.ppf(p) == expected


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize(
    "index, columns",
    [
        (pd.RangeIndex(3), pd.Index(["b", "a"])),
        (pd.Index([0, 0, 1]), pd.Index(["b", "a"])),
        (
            pd.MultiIndex.from_product([["a"], [0, 1, 2]]),
            pd.MultiIndex.from_product([["b", "a"], [0]]),
        ),
    ],
    ids=["unsorted-columns", "duplicate-index", "multiindex"],
)
def test_ppf_fallback_array(index, columns):
    """The generic ppf fallback is correct in each entry, for any index."""
    from skpro.distributions.mixture import Mixture
    from skpro.distributions.normal import Normal

    # 1e9 is outside the initial search range
    mu = [[0.0, 100.0], [1.0, -1e9], [1e9, 2.0]]
    normal = Normal(mu=mu, sigma=2, index=index, columns=columns)
    # this is the same distribution as normal, but it has no exact ppf
    mixture = Mixture([normal, normal])

    p = np.array([[0.1, 0.5], [0.9, 0.001], [0.3, 0.999]])
    pd.testing.assert_frame_equal(mixture.ppf(p), normal.ppf(p), rtol=1e-11)

    assert mixture.iloc[:, []].ppf(0.5).shape == (3, 0)
    assert mixture.iloc[[], :].ppf(0.5).shape == (0, 2)

    # max number of iterations also applies if there are multiple columns
    mixture.set_tags(bisect_iter=1)
    with pytest.raises(RuntimeError, match="converge"):
        mixture.ppf(p)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_ppf_fallback_evaluates_rows_together():
    """The generic ppf fallback does not need more cdf calls for more rows."""
    from skpro.distributions.normal import Normal

    # calls the fallback directly, as Normal has an exact ppf
    normal = Normal(mu=np.arange(50).reshape(-1, 1), sigma=1)
    with patch.object(Normal, "_cdf", autospec=True, side_effect=Normal._cdf) as cdf:
        ppf = BaseDistribution._ppf(normal, np.full((50, 1), 0.9))
    np.testing.assert_allclose(ppf, normal.ppf(0.9))
    assert cdf.call_count < 100


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_ppf_fallback_cdf_not_reaching_p():
    """The generic ppf fallback terminates if cdf does not reach p."""
    from skpro.distributions.delta import Delta
    from skpro.distributions.mixture import Mixture

    class _LimitedCdf(BaseDistribution):
        """Distribution with cdf between 0.01 and 0.99."""

        def _cdf(self, x):
            assert np.isfinite(x)  # fails instead of an infinite loop
            return 0.5 + 0.49 * np.tanh(x)

    ppf = [_LimitedCdf().ppf(p) for p in [0.0, 0.5, 1.0]]
    np.testing.assert_array_equal(ppf, [-np.inf, 0, np.inf])

    # very large values are still found
    for c in [5e307, -5e307]:
        np.testing.assert_allclose(Mixture([Delta(c=c), Delta(c=c)]).ppf(0.5), c)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("nan_from, nan_to", [(-1e7, -10), (-1, 1), (10, 1e7)])
def test_ppf_fallback_nan_cdf(nan_from, nan_to):
    """The generic ppf fallback raises an error if cdf is nan where it is needed."""

    class _NanCdf(BaseDistribution):
        """Distribution with nan cdf in part of the range."""

        def _cdf(self, x):
            return np.nan if nan_from < x < nan_to else 0.5 + 0.5 * np.tanh(x)

    with pytest.raises(ValueError, match="nan"):
        _NanCdf().ppf(0.5)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_head_negative_n():
    """Test that head(-k) returns all rows except last k."""
    import pandas as pd

    from skpro.distributions.normal import Normal

    idx = pd.RangeIndex(10)

    mu = pd.Series(range(10), index=idx)
    sigma = pd.Series([1] * 10, index=idx)

    d = Normal(mu=mu, sigma=sigma)

    result = d.head(-2)

    assert len(result) == max(len(d) - 2, 0)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("n", [-1, -3, -4, -10])
def test_tail_negative_n(n):
    """Test that tail(-k) returns all rows except the first k, as in pandas."""
    from skpro.distributions.normal import Normal

    idx = pd.Index(["a", "b", "c", "d"])
    mu = np.array([[0, 1], [2, 3], [4, 5], [6, 7]])

    d = Normal(mu=mu, sigma=1, index=idx, columns=["u", "v"])
    expected_index = pd.DataFrame(mu, index=idx).tail(n).index

    result = d.tail(n)

    assert result.shape == (len(expected_index), 2)
    assert (result.index == expected_index).all()
