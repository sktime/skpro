"""Regression tests for Gompertz energy."""

import numpy as np
import pandas as pd
import pytest
from scipy.integrate import quad_vec

from skpro.distributions.gompertz import Gompertz
from skpro.tests.test_switch import run_test_module_changed

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)


def test_gompertz_energy():
    """Compare row sums to integration in the cumulative hazard coordinate."""
    c = np.array([[0.5, 1.0], [2.0, 800.0]])
    scale = np.array([[1.0, 2.0], [0.5, 1.0]])
    x = pd.DataFrame([[-1.0, 0.5], [0.0, 0.001]], index=["a", "b"])
    dist = Gompertz(c=c, scale=scale, index=x.index, columns=x.columns)

    # U = c * (exp(X / scale) - 1) is standard exponential.
    # For self-energy, integrate 2 F(X) (1 - F(X)) dX.
    def self_integrand(u):
        return 2 * np.exp(-u) * (-np.expm1(-u)) * scale / (c + u)

    def cross_integrand(u):
        return np.abs(scale * np.log1p(u / c) - x.values) * np.exp(-u)

    for actual, integrand in [
        (dist.energy(), self_integrand),
        (dist.energy(x), cross_integrand),
    ]:
        expected = quad_vec(integrand, 0, np.inf)[0].sum(axis=1)
        pd.testing.assert_frame_equal(
            actual, pd.DataFrame({"energy": expected}, index=x.index), rtol=1e-8
        )


@pytest.mark.parametrize(
    "c, x, expected",
    [
        (5e-324, 0.5, 743.3628562564797),
        (5e-324, 37.0, 706.8628562564797),
        (800.0, 0.0, 0.0012484413916743504),
        (800.0, 1000.0, 999.9987515586083),
        (2.5e-308, 710.0, 2.2984594386884916),
    ],
)
def test_gompertz_energy_extremes(c, x, expected):
    """Check the energy for subnormal shapes and large shapes or observations."""
    # Reference values from the survival integral evaluated at 90-digit precision.
    with np.errstate(over="raise", invalid="raise"):
        assert Gompertz(c=c).energy(x) == pytest.approx(expected, rel=1e-12)


def test_gompertz_self_energy_subnormal():
    """Check self-energy when both scaled exponential integrals are large."""
    scale = 2.5
    # As c tends to zero, H(c) - H(2c) tends to log(2).
    with np.errstate(over="raise", invalid="raise"):
        actual = Gompertz(c=5e-324, scale=scale).energy()
    assert actual == pytest.approx(2 * scale * np.log(2), rel=1e-12)
