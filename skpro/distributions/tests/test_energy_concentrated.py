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


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize(
    "distr, expected",
    [
        # 2 Gamma(a + 1/2) / (sqrt(pi) Gamma(a)), with Gamma(a + 1/2) / Gamma(a)
        # = sqrt(a) (1 - 1 / (8 a) + ...) for large a
        (Gamma(alpha=1e16, beta=1.0), 2 / np.sqrt(np.pi) * 1e8),
        (ChiSquared(dof=2e16), 4 / np.sqrt(np.pi) * 1e8),
        # 2 scale Gamma(1 + 1/k) (1 - 2^(-1/k)) -> 2 scale log(2) / k for large k
        (Weibull(scale=1e17, k=1e17), 2 * np.log(2)),
        (Weibull(scale=1e15, k=1e15), 2 * np.log(2)),
        (Weibull(scale=1e308, k=1e308), 2 * np.log(2)),
    ],
)
def test_energy_large_shape(distr, expected):
    """Closed-form energy keeps its precision for very large shape parameters."""
    assert distr.energy() == pytest.approx(expected, rel=1e-10)


def _loggamma_energy_x_pdf(c, x):
    """E|X-x| for X ~ LogGamma(c), from the log-space pdf, stable for any scipy."""
    from scipy.special import gammaln

    def pdf(t):
        with np.errstate(over="ignore"):
            return np.exp(c * t - np.exp(t) - gammaln(c))

    below, _ = quad(lambda t: (x - t) * pdf(t), -np.inf, x, limit=200)
    above, _ = quad(lambda t: (t - x) * pdf(t), x, np.inf, limit=200)
    return below + above


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
# E|X-Y| for X, Y ~ LogGamma(c), as 2 int_0^1 (2p - 1) ppf(p) dp with scipy 1.17
@pytest.mark.parametrize(
    "c, expected_self",
    [
        (1e-4, 10000.000164451345),
        (1e-3, 1000.0016407361284),
        (0.01, 100.01603771053078),
    ],
)
def test_energy_loggamma_small_c_old_scipy(monkeypatch, c, expected_self):
    """LogGamma energy for small c, with the quantile and cdf of older scipy.

    scipy < 1.10 computes the LogGamma quantile as log(gammaincinv(c, p)), which is
    -inf for small c and p, and the cdf as gammainc(c, exp(x)), which is 0 below
    about x = -745, where much of the mass lies for small c. Both are emulated here,
    since the test env may be newer.
    """
    from scipy.special import gammainc, gammaincinv

    d = LogGamma(c=c)
    xs = [0.0, -1000.0]
    expected_x = [_loggamma_energy_x_pdf(c, x) for x in xs]

    def old_ppf(q, c):
        with np.errstate(divide="ignore"):
            return np.log(gammaincinv(c, q))

    def old_cdf(x, c):
        return gammainc(c, np.exp(x))

    monkeypatch.setattr(stats.loggamma, "ppf", old_ppf)
    monkeypatch.setattr(stats.loggamma, "cdf", old_cdf)
    assert not np.isfinite(stats.loggamma.ppf(1e-12, c))
    assert stats.loggamma.cdf(-1000.0, c) == 0.0

    for x, expected in zip(xs, expected_x):
        assert d.energy(x) == pytest.approx(expected, rel=1e-9)
    assert d.energy() == pytest.approx(expected_self, rel=1e-9)
