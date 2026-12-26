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
