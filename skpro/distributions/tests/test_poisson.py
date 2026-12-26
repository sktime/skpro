# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Regression tests for Poisson energy."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import poisson

from skpro.distributions import Poisson


@pytest.mark.parametrize("mu", [0.0, 0.0001, 1.5, 20.0])
def test_poisson_energy(mu):
    """Compare both energies with direct summation including the upper tail."""
    dist = Poisson(mu=mu)
    k = np.arange(120)
    p = poisson.pmf(k, mu)
    expected = p @ np.abs(k[:, None] - k) @ p
    np.testing.assert_allclose(dist.energy(), expected, rtol=1e-12)
    for x in [-1.0, 0.0, 1.5, 20.0]:
        np.testing.assert_allclose(dist.energy(x), p @ np.abs(k - x), rtol=1e-12)


def test_poisson_self_energy_float16():
    """Doubling the rate should not overflow the input array's dtype."""
    mu = np.array([[40000]], dtype=np.float16)
    expected = Poisson(mu=mu.astype(float)).energy()
    with np.errstate(over="raise", invalid="raise"):
        actual = Poisson(mu=mu).energy()
    pd.testing.assert_frame_equal(actual, expected)


def test_poisson_self_energy_large_rate():
    """At extreme rates the normal limit is accurate to float precision."""
    mu = 1e308
    with np.errstate(over="raise", invalid="raise"):
        energy = Poisson(mu=mu).energy()
    np.testing.assert_allclose(energy, 2 * np.sqrt(mu / np.pi), rtol=1e-14)


def test_poisson_energy_at_zero_large_rate():
    """Energy against zero equals the mean even if twice the mean overflows."""
    mu = 1e308
    with np.errstate(over="raise", invalid="raise"):
        assert Poisson(mu=mu).energy(0.0) == mu


@pytest.mark.parametrize("mu", [1e16, 1e308])
def test_poisson_energy_at_mean_large_rate(mu):
    """At the mean, the central mass gives the normal limit to float precision."""
    with np.errstate(over="raise", invalid="raise"):
        energy = Poisson(mu=mu).energy(mu)
    np.testing.assert_allclose(energy, np.sqrt(mu) * np.sqrt(2 / np.pi), rtol=1e-14)


def test_poisson_energy_large_and_ordinary_rates():
    """Large off-center observations and ordinary inputs can share a batch."""
    mu = np.array([[1e308], [1.5], [1e12]])
    x = pd.DataFrame([[1e307], [1.5], [1e12 + 1e6]])
    with np.errstate(over="raise", invalid="raise"):
        energy = Poisson(mu=mu).energy(x)
    # At the mean 1.5 the energy is 2 * 1.5 * P(X=1).
    at_mean = 4.5 * np.exp(-1.5)
    # For k = 1e12 + 1e6, use mpmath at 100 decimal digits. Evaluate
    # f(t) = exp(k*log(t) - t - loggamma(k+1)) at t = 1e12 for the mass
    # and integrate f from 1e12 to infinity for the CDF, using t = k + u*sqrt(k).
    mass = 2.419706438622688e-7
    cdf = 0.8413448670538447
    offset = 1e6 * (2 * cdf - 1)
    expected = [1e308 - 1e307, at_mean, offset + 2e12 * mass]
    np.testing.assert_allclose(energy["energy"], expected, rtol=1e-12)


@pytest.mark.parametrize("x", [-np.inf, np.inf])
def test_poisson_energy_infinite_input(x):
    """The distance to either infinity is infinite."""
    assert np.isposinf(Poisson(mu=1.5).energy(x))


def test_poisson_energy_sums_columns():
    """For nonnegative samples, energy against zero is the mean."""
    mu = pd.DataFrame([[0.0001, 0.0], [2.0, 4.0]], index=["a", "b"])
    dist = Poisson(mu=mu.to_numpy(), index=mu.index, columns=mu.columns)
    pd.testing.assert_frame_equal(
        dist.energy(mu * 0), mu.sum(axis=1).to_frame("energy")
    )
