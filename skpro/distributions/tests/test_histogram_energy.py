# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the closed-form energy of the Histogram distribution.

The generic distribution suite only checks that energy is produced with the
right shape and sign. These tests compare against independent references:
``Uniform`` for a one-bin histogram, and numerical integration of the
piecewise-uniform density otherwise. Regression tests for #1268.
"""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad

from skpro.distributions import Histogram, Uniform

BINS = [-2.0, 0.5, 1.0, 5.0]
MASS = [0.5, 0.25, 0.25]


def _energy_x_ref(bins, mass, x):
    """E|X - x| by integrating |t - x| against the piecewise-uniform density."""
    res = 0.0
    for a, b, m in zip(bins[:-1], bins[1:], mass):
        pts = [x] if a < x < b else None
        res += m / (b - a) * quad(lambda t: abs(t - x), a, b, points=pts)[0]
    return res


def _energy_self_ref(bins, mass):
    """E|X - Y| = 2 * int F (1 - F) dt, with F piecewise linear."""
    cdf = np.concatenate([[0.0], np.cumsum(mass)])

    def integrand(t):
        F = np.interp(t, bins, cdf)
        return F * (1 - F)

    return 2 * quad(integrand, bins[0], bins[-1], points=bins[1:-1])[0]


@pytest.mark.parametrize("x", [-1.0, 0.0, 0.25, 0.5, 0.9, 1.0, 2.0])
def test_one_bin_histogram_energy_matches_uniform(x):
    """A one-bin histogram is a uniform distribution, energies must agree."""
    h = Histogram(bins=[0.0, 1.0], bin_mass=[1.0])
    u = Uniform(lower=0.0, upper=1.0)

    assert np.isclose(float(h.energy(x)), float(u.energy(x)))
    assert np.isclose(float(h.energy()), float(u.energy()))


@pytest.mark.parametrize("x", [-3.0, -2.0, 0.0, 0.5, 0.7, 1.0, 3.0, 4.99, 5.0, 6.0])
def test_histogram_energy_scalar(x):
    """Scalar energy matches integration, including the first and last bin."""
    h = Histogram(bins=BINS, bin_mass=MASS)

    assert np.isclose(float(h.energy(x)), _energy_x_ref(BINS, MASS, x))
    assert np.isclose(float(h.energy()), _energy_self_ref(BINS, MASS))


def test_histogram_energy_array():
    """Array energy matches integration, one row per point in a different bin."""
    xs = [-2.0, 0.7, 1.0, 3.0, 5.0]
    x_df = pd.DataFrame(xs)
    n = len(xs)
    h = Histogram(
        bins=[[BINS]] * n,
        bin_mass=[[MASS]] * n,
        index=x_df.index,
        columns=x_df.columns,
    )

    energy_x = h.energy(x_df).values.ravel()
    expected_x = [_energy_x_ref(BINS, MASS, x) for x in xs]
    np.testing.assert_allclose(energy_x, expected_x)

    energy_self = h.energy().values.ravel()
    np.testing.assert_allclose(energy_self, _energy_self_ref(BINS, MASS))
