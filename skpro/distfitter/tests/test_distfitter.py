"""Tests for the distfitter module."""

import numpy as np
import pandas as pd
import pytest

from skpro.distfitter import MOMFitter
from skpro.distributions.gumbel_r import GumbelR
from skpro.distributions.laplace import Laplace
from skpro.distributions.logistic import Logistic
from skpro.distributions.lognormal import LogNormal
from skpro.distributions.normal import Normal
from skpro.distributions.normal_mixture import NormalMixture
from skpro.distributions.t import TDistribution


def test_get_params_deep_with_dist_cls():
    """get_params(deep=True) works when dist is a distribution class.

    Requires scikit-base>=1.0.1 (sktime/skbase#559).
    """
    fitter = MOMFitter(dist=Normal, mean_name="mu", std_name="sigma")
    params = fitter.get_params(deep=True)

    assert params["dist"] is Normal
    assert "dist__" not in params


@pytest.mark.parametrize(
    "dist, dist_params",
    [
        (Normal, None),
        (Laplace, None),
        (Laplace(mu=0.0, scale=1.0), None),
        (Logistic, None),
        (TDistribution, {"df": 5}),
        (GumbelR, None),
    ],
)
def test_momfitter_matches_sample_moments(dist, dist_params):
    """Test that mean and variance of the fitted distribution match the sample.

    Failure case: the sample standard deviation was used as scale parameter,
    also where the scale parameter is not the standard deviation.
    """
    X = pd.DataFrame([1.0, 2.0, 4.0, 7.0, 11.0])

    fitted = MOMFitter(dist=dist, dist_params=dist_params).fit(X).proba()

    np.testing.assert_allclose(fitted.mean(), X[0].mean(), rtol=1e-6)
    np.testing.assert_allclose(fitted.var(), X[0].var(), rtol=1e-6)


def test_momfitter_infinite_variance():
    """Test that sample moments are plugged in if the variance is not finite."""
    X = pd.DataFrame([1.0, 2.0, 4.0, 7.0, 11.0])

    fitter = MOMFitter(dist=TDistribution, dist_params={"df": 2})
    fitted = fitter.fit(X).proba()

    assert fitted.mu == X[0].mean()
    assert np.isclose(fitted.sigma, X[0].std())


@pytest.mark.parametrize("scale", [1.0, 1e-5])
def test_momfitter_not_location_scale(scale):
    """Test that sample moments are plugged in if ``dist`` is not location-scale."""
    X = scale * pd.DataFrame([1.0, 2.0, 4.0, 7.0, 11.0])

    fitted = MOMFitter(dist=LogNormal).fit(X).proba()

    assert np.isclose(fitted.mu, X[0].mean(), rtol=1e-6, atol=0)
    assert np.isclose(fitted.sigma, X[0].std(), rtol=1e-6, atol=0)


def test_momfitter_constant_data_with_fixed_scale():
    """Test that constant data does not cause a division by zero."""
    X = pd.DataFrame([1.0, 1.0])
    dist_params = {"pi": [1.0], "mu": [1.0], "sigma": [1.0]}

    fitted = MOMFitter(dist=NormalMixture, dist_params=dist_params).fit(X).proba()

    assert fitted.sigma == [1.0]


@pytest.mark.parametrize("seed", [0, 1, 3])
def test_momfitter_large_mean(seed):
    """Test that rounding of a large mean does not prevent matching the variance."""
    noise = np.random.default_rng(seed).normal(size=50)
    X = pd.DataFrame(1e11 + noise)

    fitted = MOMFitter(dist=GumbelR).fit(X).proba()

    np.testing.assert_allclose(fitted.var(), X[0].var(), rtol=1e-6)


def test_momfitter_non_scalar_instance():
    """Test that a distribution instance with index and columns can be used."""
    X = pd.DataFrame([1.0, 2.0, 4.0, 7.0, 11.0])
    dist = Normal(mu=[[0.0], [1.0]], sigma=1.0, index=pd.RangeIndex(2), columns=["a"])

    fitted = MOMFitter(dist=dist).fit(X).proba()

    assert fitted.shape == (2, 1)
    np.testing.assert_allclose(fitted.mean(), X[0].mean())
    np.testing.assert_allclose(fitted.var(), X[0].var())
