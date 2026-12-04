"""Tests energy of distributions whose mass is far from 0 relative to their spread."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest
from scipy import stats
from scipy.integrate import quad

from skpro.distributions.chi_squared import ChiSquared
from skpro.distributions.gamma import Gamma
from skpro.distributions.loggamma import LogGamma
from skpro.distributions.lognormal import LogNormal
from skpro.distributions.weibull import Weibull
from skpro.tests.test_switch import run_test_module_changed

# each case: skpro distribution class, 1 x 2 parameters, scipy frozen distribution
# the second column is concentrated far from 0, where integrating over the support
# with an infinite bound used to miss the mass and return an energy close to 0
CASES = [
    (
        Gamma,
        {"alpha": [[2.0, 500.0]], "beta": [[0.5, 1.0]]},
        lambda p: stats.gamma(p["alpha"], scale=1 / p["beta"]),
    ),
    (
        ChiSquared,
        {"dof": [[3.0, 400.0]]},
        lambda p: stats.chi2(p["dof"]),
    ),
    (
        LogNormal,
        {"mu": [[0.0, 10.0]], "sigma": [[1.0, 0.01]]},
        lambda p: stats.lognorm(p["sigma"], scale=np.exp(p["mu"])),
    ),
    (
        Weibull,
        {"scale": [[2.0, 1000.0]], "k": [[1.5, 50.0]]},
        lambda p: stats.weibull_min(p["k"], scale=p["scale"]),
    ),
    (
        LogGamma,
        {"c": [[2.0, 500.0]]},
        lambda p: stats.loggamma(p["c"]),
    ),
]


def _entry_energy(frozen, x=None):
    """E|X-x|, or E|X-Y| for i.i.d. X, Y if x is None, by quadrature over quantiles.

    Uses E|X-Y| = 2 int_0^1 (2p - 1) ppf(p) dp and E|X-x| = int_0^1 |ppf(p) - x| dp,
    which do not depend on where the mass of the distribution lies.
    """
    if x is None:
        val, _ = quad(lambda p: 2 * (2 * p - 1) * frozen.ppf(p), 0, 1, limit=200)
        return val
    val, _ = quad(
        lambda p: abs(frozen.ppf(p) - x), 0, 1, points=[frozen.cdf(x)], limit=200
    )
    return val


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("cls, params, scipy_distr", CASES)
def test_energy_concentrated_far_from_zero(cls, params, scipy_distr):
    """Energy is correct for each entry, including entries concentrated far from 0."""
    params = {k: np.asarray(v) for k, v in params.items()}
    index = pd.Index([0])
    columns = pd.Index(["a", "b"])
    d = cls(**params, index=index, columns=columns)

    frozen = [scipy_distr({k: v[0, j] for k, v in params.items()}) for j in range(2)]
    x = np.array([[frozen[0].ppf(0.3), frozen[1].ppf(0.3)]])
    x_df = pd.DataFrame(x, index=index, columns=columns)

    # entry-wise, on the scalar distributions
    for j in range(2):
        d_j = d.iat[0, j]
        assert d_j.energy() == pytest.approx(_entry_energy(frozen[j]), rel=1e-5)
        assert d_j.energy(x[0, j]) == pytest.approx(
            _entry_energy(frozen[j], x[0, j]), rel=1e-5
        )

    # row-wise, summed over columns
    expected_self = sum(_entry_energy(f) for f in frozen)
    expected_x = sum(_entry_energy(f, x[0, j]) for j, f in enumerate(frozen))
    np.testing.assert_allclose(d.energy().values[:, 0], [expected_self], rtol=1e-5)
    np.testing.assert_allclose(d.energy(x_df).values[:, 0], [expected_x], rtol=1e-5)
