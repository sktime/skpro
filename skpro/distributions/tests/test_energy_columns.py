"""Tests that energy of 2D distributions sums over columns."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.integrate import quad

from skpro.distributions.inversegamma import InverseGamma
from skpro.distributions.inversegaussian import InverseGaussian
from skpro.distributions.loggamma import LogGamma
from skpro.distributions.truncated_normal import TruncatedNormal
from skpro.tests.test_switch import run_test_module_changed

# each case: skpro distribution class, 2 x 2 parameters, scipy frozen distribution
CASES = [
    (
        InverseGamma,
        {"alpha": [[3.0, 5.0], [4.0, 2.5]], "beta": [[1.0, 2.0], [0.5, 3.0]]},
        lambda p: stats.invgamma(p["alpha"], scale=p["beta"]),
    ),
    (
        InverseGaussian,
        {"mu": [[1.0, 2.0], [0.5, 3.0]], "scale": [[1.0, 0.5], [2.0, 1.5]]},
        lambda p: stats.invgauss(p["mu"], scale=p["scale"]),
    ),
    (
        LogGamma,
        {"c": [[1.0, 3.0], [0.5, 2.0]]},
        lambda p: stats.loggamma(p["c"]),
    ),
    (
        TruncatedNormal,
        {
            "mu": [[0.0, 1.0], [2.0, 3.0]],
            "sigma": [[1.0, 2.0], [0.5, 3.0]],
            "l_trunc": [[-1.0, 0.0], [1.5, 2.0]],
            "r_trunc": [[1.0, 3.0], [4.0, 10.0]],
        },
        lambda p: stats.truncnorm(
            (p["l_trunc"] - p["mu"]) / p["sigma"],
            (p["r_trunc"] - p["mu"]) / p["sigma"],
            loc=p["mu"],
            scale=p["sigma"],
        ),
    ),
]


def _entry_energy(frozen, x=None):
    """E|X-x|, or E|X-Y| for i.i.d. X, Y if x is None, from the scipy distribution."""
    lo, hi = frozen.support()
    if x is None:
        # E|X-Y| = 2 int F(1-F)
        val, _ = quad(lambda t: 2 * frozen.cdf(t) * frozen.sf(t), lo, hi, limit=200)
        return val
    # E|X-x| = int_{-inf}^x F + int_x^inf (1-F)
    left, _ = quad(frozen.cdf, lo, x, limit=200)
    right, _ = quad(frozen.sf, x, hi, limit=200)
    return left + right


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("cls, params, scipy_distr", CASES)
def test_energy_sums_over_columns(cls, params, scipy_distr):
    """Row-wise energy of a 2D distribution is the sum of its entry-wise energies."""
    params = {k: np.asarray(v) for k, v in params.items()}
    index = pd.Index([0, 1])
    columns = pd.Index(["a", "b"])
    d = cls(**params, index=index, columns=columns)

    x = np.asarray(d.ppf(pd.DataFrame([[0.3, 0.6], [0.8, 0.2]], index, columns)))
    x_df = pd.DataFrame(x, index=index, columns=columns)

    expected_self = np.zeros(2)
    expected_x = np.zeros(2)
    for i in range(2):
        for j in range(2):
            frozen = scipy_distr({k: v[i, j] for k, v in params.items()})
            expected_self[i] += _entry_energy(frozen)
            expected_x[i] += _entry_energy(frozen, x[i, j])

    np.testing.assert_allclose(d.energy().values[:, 0], expected_self, rtol=1e-6)
    np.testing.assert_allclose(d.energy(x_df).values[:, 0], expected_x, rtol=1e-6)
