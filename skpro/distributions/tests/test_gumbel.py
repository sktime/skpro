"""Tests for Gumbel distribution."""

import pytest

from skpro.distributions.gumbel import Gumbel
from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_gumbel_skew_parameter():
    """Test that Gumbel raises ValueError for invalid skew parameter."""
    with pytest.raises(
        ValueError, match='skew parameter must be either "right" or "left".'
    ):
        Gumbel(mu=0, beta=1, skew="invalid_skew")


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_gumbel_methods():
    """Test basic methods of Gumbel distribution do not raise errors."""
    dist_r = Gumbel(mu=0.0, beta=1.0, skew="right")
    dist_l = Gumbel(mu=0.0, beta=1.0, skew="left")

    # Check that they return values and not errors
    assert dist_r.mean() is not None
    assert dist_r.var() is not None
    assert dist_l.mean() is not None
    assert dist_l.var() is not None

    # check broadcast
    dist_b = Gumbel(mu=[[1, 1], [2, 3], [4, 5]], beta=2, skew="right")
    assert dist_b.shape == (3, 2)


def _energy_x_by_quadrature(mu, beta, skew, x):
    """E|X - x| by integrating |t - x| against the scipy Gumbel pdf."""
    from scipy.integrate import quad
    from scipy.stats import gumbel_l, gumbel_r

    rv = (gumbel_r if skew == "right" else gumbel_l)(loc=mu, scale=beta)
    lo, hi = rv.ppf(1e-15), rv.isf(1e-15)
    points = [x] if lo < x < hi else None
    val, _ = quad(lambda t: abs(t - x) * rv.pdf(t), lo, hi, points=points, limit=200)
    return val


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("skew", ["right", "left"])
@pytest.mark.parametrize("x", [-6.0, -1.3, 0.0, 0.7, 2.5, 9.0])
def test_gumbel_energy_x_matches_quadrature(skew, x):
    """Closed-form E|X - x| matches numerical integration, for both skews."""
    import numpy as np

    from skpro.distributions import GumbelL, GumbelR

    mu, beta = 0.4, 1.7
    d = Gumbel(mu=mu, beta=beta, skew=skew)
    expected = _energy_x_by_quadrature(mu, beta, skew, x)
    assert np.isclose(d.energy(x), expected, rtol=1e-8)

    d_named = GumbelR(mu=mu, sigma=beta) if skew == "right" else GumbelL(mu, beta)
    assert np.isclose(d_named.energy(x), expected, rtol=1e-8)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("skew", ["right", "left"])
def test_gumbel_energy_self_closed_form(skew):
    """Self-energy is 2 * beta * log(2), and matches E|X - Y| by quadrature."""
    import numpy as np
    from scipy.integrate import quad

    beta = 1.7
    d = Gumbel(mu=0.4, beta=beta, skew=skew)
    assert np.isclose(d.energy(), 2 * beta * np.log(2))

    # E|X - Y| = 2 * int F(t) (1 - F(t)) dt for i.i.d. X, Y
    from scipy.stats import gumbel_l, gumbel_r

    rv = (gumbel_r if skew == "right" else gumbel_l)(loc=0.4, scale=beta)
    lo, hi = rv.ppf(1e-15), rv.isf(1e-15)
    integral, _ = quad(lambda t: rv.cdf(t) * rv.sf(t), lo, hi, limit=200)
    assert np.isclose(d.energy(), 2 * integral, rtol=1e-8)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_gumbel_energy_x_far_tails():
    """Far from the bulk, E|X - x| tends to |E[X] - x|, without inf or nan."""
    import numpy as np

    d = Gumbel(mu=0.0, beta=1.0, skew="right")
    mean = d.mean()
    # z = 1000: exp(-z) underflows to 0 and E_1(0) is infinite
    assert np.isclose(d.energy(1000.0), 1000.0 - mean)
    # z = -1000: exp(-z) overflows, E_1 of it is 0
    assert np.isclose(d.energy(-1000.0), mean + 1000.0)

    # z = -709: exp(-z) is finite but huge, and the unused tail term must not
    # overflow when it is multiplied by the scale
    d = Gumbel(mu=0.0, beta=100.0, skew="right")
    with np.errstate(over="raise"):
        assert np.isclose(d.energy(-70900.0), d.mean() + 70900.0)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_gumbel_energy_sums_over_columns():
    """For a 2D distribution, energy is the per-row sum of the column energies."""
    import numpy as np
    import pandas as pd

    mu = [[0.0, 1.0], [2.0, -1.0]]
    beta = [[1.0, 2.0], [0.5, 1.5]]
    d = Gumbel(mu=mu, beta=beta, skew="left")
    x = pd.DataFrame([[0.3, -0.2], [1.0, 4.0]])

    expected_x = [
        sum(Gumbel(mu[i][j], beta[i][j], "left").energy(x.iloc[i, j]) for j in range(2))
        for i in range(2)
    ]
    expected_self = [2 * np.log(2) * sum(row) for row in beta]
    assert np.allclose(d.energy(x).values[:, 0], expected_x)
    assert np.allclose(d.energy().values[:, 0], expected_self)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("skew", ["right", "left"])
def test_gumbel_energy_x_large_location_and_x(skew):
    """energy(x) depends on x - mu only, and stays finite for x near the max."""
    import numpy as np

    sign = 1.0 if skew == "right" else -1.0
    # offsets exactly representable next to 1e16 (spacing 2 there)
    for d in [2.0, 32.0, -6.0]:
        ref = Gumbel(mu=0.0, beta=1.0, skew=skew).energy(sign * d)
        far = Gumbel(mu=sign * 1e16, beta=1.0, skew=skew).energy(sign * (1e16 + d))
        assert np.isclose(far, ref, rtol=1e-12, atol=0)

    # x - mu = 1e308: the energy is about 1e308, not an overflow to inf
    d = Gumbel(mu=0.0, beta=1.0, skew=skew)
    assert np.isclose(d.energy(sign * 1e308), 1e308)
    assert np.isclose(d.energy(-sign * 1e308), 1e308)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_gumbel_energy_x_extreme_scale_and_difference():
    """No overflow for a tiny scale, or for x - mu beyond the float range."""
    import numpy as np

    from skpro.distributions.gumbel_r import GumbelR

    with np.errstate(over="raise", invalid="raise"):
        # sigma = 1e-310: (x - mu) / sigma overflows, the energy is about |x - mu|
        d = GumbelR(mu=0.0, sigma=1e-310)
        assert np.isclose(d.energy(1.0), 1.0)
        assert np.isclose(d.energy(-1.0), 1.0)

        # x - mu = 1.8e308 overflows, but the energy (about 1.54e308) does not.
        # E|X - x| scales with sigma: it is sigma times the standard energy at z.
        got = GumbelR(mu=-9e307, sigma=5e307).energy(9e307)
        ref = 5e307 * GumbelR(mu=0.0, sigma=1.0).energy(3.6)  # z = 1.8e308 / 5e307
        assert np.isfinite(got)
        assert np.isclose(got, ref, rtol=1e-9)
