"""Tests for Maxwell distribution."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.integrate import quad
from scipy.stats import maxwell

from skpro.distributions import maxwell as maxwell_module
from skpro.distributions.maxwell import Maxwell
from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_maxwell_scalar_matches_scipy():
    """Maxwell scalar pdf/cdf/ppf should match scipy implementation."""
    scale = 2.5
    dist = Maxwell(scale=scale)

    x = 1.7
    p = 0.8

    assert_allclose(dist.pdf(x), maxwell.pdf(x, scale=scale), rtol=1e-12)
    assert_allclose(dist.cdf(x), maxwell.cdf(x, scale=scale), rtol=1e-12)
    assert_allclose(dist.ppf(p), maxwell.ppf(p, scale=scale), rtol=1e-12)

    # x < 0 is outside the support
    assert_allclose(dist.pdf(-1.0), 0.0, atol=1e-15)
    assert_allclose(dist.cdf(-1.0), 0.0, atol=1e-15)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_maxwell_mean_var_closed_form():
    """Maxwell mean and variance should match the closed form formulas."""
    scale = np.array([[1.0, 2.0], [3.0, 4.0]])
    index = pd.Index([10, 20])
    columns = pd.Index(["a", "b"])
    dist = Maxwell(scale=scale, index=index, columns=columns)

    expected_mean = 2 * scale * np.sqrt(2 / np.pi)
    expected_var = scale**2 * (3 * np.pi - 8) / np.pi

    mean = dist.mean()
    var = dist.var()

    assert mean.shape == (2, 2)
    assert (mean.index == index).all()
    assert (mean.columns == columns).all()
    assert_allclose(mean.to_numpy(), expected_mean, rtol=1e-12)
    assert_allclose(var.to_numpy(), expected_var, rtol=1e-12)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_maxwell_energy_self_exact():
    """Self-energy should match the closed form and quadrature of 2*F*(1-F)."""
    scale = np.array([[1.0, 2.0], [3.0, 0.5]])
    dist = Maxwell(scale=scale)

    # E|X - Y| = scale * (7 - 4*sqrt(2)) / sqrt(pi), summed over columns
    expected = (scale * (7 - 4 * np.sqrt(2)) / np.sqrt(np.pi)).sum(axis=1)
    assert_allclose(dist.energy()["energy"].to_numpy(), expected, rtol=1e-12)

    # independent check: numerical integration for a single scale
    a = 1.7
    integral, _ = quad(
        lambda t: 2 * maxwell.cdf(t, scale=a) * maxwell.sf(t, scale=a),
        0,
        np.inf,
    )
    assert_allclose(Maxwell(scale=a).energy(), integral, rtol=1e-10)

    # seeded Monte Carlo should land close to the exact value
    rng = np.random.default_rng(42)
    spl = maxwell.rvs(scale=a, size=(2, 200_000), random_state=rng)
    mc = np.abs(spl[0] - spl[1]).mean()
    assert_allclose(Maxwell(scale=a).energy(), mc, rtol=0.01)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("x", [-2.0, -0.1, 0.0, 0.3, 1.0, 2.5, 10.0])
def test_maxwell_energy_x_exact(x):
    """Energy w.r.t. x should match quadrature of E|X - x|, incl. x < 0."""
    a = 1.7
    # split at x: quad does not accept break points with an infinite bound
    lo, _ = quad(lambda t: abs(t - x) * maxwell.pdf(t, scale=a), 0, max(x, 0.0))
    hi, _ = quad(lambda t: abs(t - x) * maxwell.pdf(t, scale=a), max(x, 0.0), np.inf)
    expected = lo + hi
    assert_allclose(Maxwell(scale=a).energy(x), expected, rtol=1e-10)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("scale", [1e-308, 1e-310])
def test_maxwell_energy_x_tiny_scale(scale):
    """Energy at x >> scale is x - mean, without overflow in x / scale."""
    # mean is negligible at these scales, so E|X - 1| is 1 to machine precision
    assert_allclose(Maxwell(scale=scale).energy(1.0), 1.0, rtol=1e-12)

    # same in the array case, next to an ordinary scale
    dist = Maxwell(scale=[[scale, 1.0]])
    expected = 1.0 + Maxwell(scale=1.0).energy(1.0)
    assert_allclose(dist.energy([[1.0, 1.0]])["energy"].to_numpy(), [expected])


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("scale", [0.01, 1.7, 100.0])
def test_maxwell_energy_x_tail_switch(scale, monkeypatch):
    """At the z = 10 tail switch, energy is x - mean on both sides."""
    dist = Maxwell(scale=scale)
    mean = 2 * scale * np.sqrt(2 / np.pi)

    # spy on erf: the values agree on both sides of the switch, so pin
    # the branch itself -- below it erf sees z / sqrt(2), at and above
    # it z is never formed and erf only sees the masked-out 0
    erf_args = []
    real_erf = maxwell_module.erf

    def erf_spy(arg):
        erf_args.append(np.asarray(arg, dtype=float))
        return real_erf(arg)

    monkeypatch.setattr(maxwell_module, "erf", erf_spy)

    for z in [10 - 1e-6, 10.0, 10 + 1e-6]:
        x = z * scale
        erf_args.clear()
        assert_allclose(dist.energy(x), x - mean, rtol=1e-12)
        expected_arg = z / np.sqrt(2) if z < 10 else 0.0
        assert_allclose(erf_args, [expected_arg], rtol=1e-12)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_maxwell_energy_x_array_and_tag():
    """Array energy sums over columns; energy is tagged exact, not approx."""
    scale = np.array([[1.0, 2.0], [3.0, 0.5]])
    x = pd.DataFrame([[-1.0, 0.0], [2.0, 10.0]])
    dist = Maxwell(scale=scale)

    expected = []
    for row in range(2):
        row_energy = 0.0
        for col in range(2):
            a, xi = scale[row, col], x.iloc[row, col]
            lo, _ = quad(
                lambda t, a=a, xi=xi: abs(t - xi) * maxwell.pdf(t, scale=a),
                0,
                max(xi, 0.0),
            )
            hi, _ = quad(
                lambda t, a=a, xi=xi: abs(t - xi) * maxwell.pdf(t, scale=a),
                max(xi, 0.0),
                np.inf,
            )
            row_energy += lo + hi
        expected.append(row_energy)
    assert_allclose(dist.energy(x)["energy"].to_numpy(), expected, rtol=1e-10)

    tags = Maxwell.get_class_tags()
    assert "energy" in tags["capabilities:exact"]
    assert "energy" not in tags["capabilities:approx"]
