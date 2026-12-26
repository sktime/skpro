# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the HalfNormal analytic energy formula.

The generic distribution suite only checks that ``energy`` produces a value;
it does not check correctness against a known value. These tests pin the
hand-derived closed form (see ``energy_formulae.md``) to exact values and
cross-check it against a seeded Monte Carlo estimate.
"""

import numpy as np
import pandas as pd
from scipy.special import erf

from skpro.distributions import HalfNormal


def test_energy_self_closed_form():
    """Self-energy is ``(2 * sigma / sqrt(pi)) * (2 - sqrt(2))``."""
    for sigma in [0.5, 1.0, 2.0, 3.7]:
        d = HalfNormal(sigma=[[sigma]])
        expected = (2 * sigma / np.sqrt(np.pi)) * (2 - np.sqrt(2))
        assert np.isclose(d.energy().values[0, 0], expected)


def test_energy_x_closed_form():
    """Cross-energy matches the erf closed form, incl. ``x <= 0``."""
    sigma = 2.0
    mu = sigma * np.sqrt(2 / np.pi)
    xs = np.array([[-1.0], [0.0], [0.5], [2.0], [10.0]])
    d = HalfNormal(sigma=[[sigma]] * len(xs))

    expected = np.where(
        xs > 0,
        xs * (2 * erf(xs / (sigma * np.sqrt(2))) - 1)
        + mu * (2 * np.exp(-(xs**2) / (2 * sigma**2)) - 1),
        mu - xs,
    )
    result = d.energy(pd.DataFrame(xs)).values
    assert np.allclose(result, expected)

    # at x = 0, E|X - 0| = E[X] = mean, since X >= 0 a.s.
    assert np.isclose(result[1, 0], d.mean().values[0, 0])


def test_energy_matches_monte_carlo():
    """Analytic energy agrees with a seeded Monte Carlo estimate."""
    rng = np.random.default_rng(42)
    sigma = 1.3
    samples = np.abs(rng.normal(0, sigma, size=(200_000, 2)))

    d = HalfNormal(sigma=[[sigma]])
    mc_self = np.abs(samples[:, 0] - samples[:, 1]).mean()
    assert np.isclose(d.energy().values[0, 0], mc_self, rtol=0.01)

    x = 0.7
    mc_x = np.abs(samples[:, 0] - x).mean()
    assert np.isclose(d.energy(pd.DataFrame([[x]])).values[0, 0], mc_x, rtol=0.01)
