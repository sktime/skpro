"""Tests for the Student's t-distribution."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import subprocess
import sys
import textwrap

import numpy as np
import pytest
import scipy.special
from scipy.integrate import quad
from scipy.stats import norm
from scipy.stats import t as student_t

from skpro.distributions.t import TDistribution
from skpro.tests.test_switch import run_test_module_changed

# betaincc exists only since scipy 1.12.0, while skpro allows
# scipy >= 1.2.0 - the huge-df tail accuracy tests below are
# only meaningful where it exists
_HAS_BETAINCC = hasattr(scipy.special, "betaincc")


def _energy_by_quadrature(mu, sigma, df, x=None):
    """Energy by numerical integration in the standardised variable.

    Returns E|X-x| if x is passed, else E|X-Y| for i.i.d. X, Y.
    """
    kwargs = {"epsabs": 1e-13, "epsrel": 1e-13, "limit": 500}
    if x is None:
        # E|X-Y| = 2 sigma int F(1-F), F symmetric around 0
        integrand = lambda z: student_t.cdf(z, df) * student_t.sf(z, df)  # noqa: E731
        return 4 * sigma * quad(integrand, 0, np.inf, **kwargs)[0]
    # E|Z-a| = int_{-inf}^a F + int_a^inf (1-F)
    a = (x - mu) / sigma
    left = quad(lambda z: student_t.cdf(z, df), -np.inf, a, **kwargs)[0]
    right = quad(lambda z: student_t.sf(z, df), a, np.inf, **kwargs)[0]
    return sigma * (left + right)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("df", [0.5, 1])
def test_t_energy_infinite_without_mean(df):
    """Energy is infinite when df <= 1, since E|X| does not exist."""
    d = TDistribution(mu=1, sigma=2, df=df)
    assert d.energy() == np.inf
    assert d.energy(0.0) == np.inf

    d2 = TDistribution(mu=[[0, 1]], sigma=1, df=[[df, 3]])
    assert np.isinf(d2.energy().values).all()
    assert np.isinf(d2.energy(0.0).values).all()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("df", [1 + 1e-12, 1 + 2**-52])
def test_t_energy_df_just_above_one(df):
    """Energy for df slightly above 1 is huge, as for the Cauchy limit, not finite."""
    # for df -> 1+: E|X-Y| ~ 4 sigma / (pi (df-1)), E|X-x| ~ 2 sigma / (pi (df-1))
    d = TDistribution(mu=1, sigma=2, df=df)
    np.testing.assert_allclose(d.energy(), 8 / (np.pi * (df - 1)), rtol=1e-6)
    np.testing.assert_allclose(d.energy(3.0), 4 / (np.pi * (df - 1)), rtol=1e-6)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize(
    "mu, sigma, df, x",
    [
        (100, 0.1, 10, 100.05),
        (50, 0.01, 5, 50.02),
        (9.25, 0.059, 29.7, 9.0),
    ],
)
def test_t_energy_vs_quadrature(mu, sigma, df, x):
    """Energy agrees with quadrature, also for small scale relative to location."""
    d = TDistribution(mu=mu, sigma=sigma, df=df)
    expected_self = _energy_by_quadrature(mu, sigma, df)
    expected_x = _energy_by_quadrature(mu, sigma, df, x)
    np.testing.assert_allclose(d.energy(), expected_self, rtol=1e-7)
    np.testing.assert_allclose(d.energy(x), expected_x, rtol=1e-7)

    # 2D case with a second column of different parameters sums the columns
    d2 = TDistribution(mu=[[mu, 0]], sigma=[[sigma, 1]], df=[[df, 3]])
    other_self = _energy_by_quadrature(0, 1, 3)
    other_x = _energy_by_quadrature(0, 1, 3, 0.5)
    np.testing.assert_allclose(
        d2.energy().values, [[expected_self + other_self]], rtol=1e-7
    )
    np.testing.assert_allclose(
        d2.energy([[x, 0.5]]).values, [[expected_x + other_x]], rtol=1e-7
    )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("df", [341, 342, 342.5, 343, 1000])
def test_t_pdf_cdf_large_df(df):
    """pdf and cdf agree with scipy for large df, where gamma overflows.

    Regression test for #1321: pdf and cdf returned 0, 0.5, or nan
    for df >= 342, since gamma((df + 1) / 2) and gamma(df / 2)
    overflow to inf above arguments of about 171.6.
    """
    d = TDistribution(mu=1, sigma=2, df=df)
    for x in [-3.0, -1.0, 0.0, 1.0, 2.0, 5.0]:
        x_std = (x - 1) / 2
        np.testing.assert_allclose(
            float(d.pdf(x)), student_t.pdf(x_std, df) / 2, rtol=1e-10
        )
        np.testing.assert_allclose(
            float(d.cdf(x)), student_t.cdf(x_std, df), rtol=1e-10
        )

    # array case, with df in the overflow region
    d2 = TDistribution(mu=[[0, 0]], sigma=1, df=[[342, 1000]])
    expected_pdf = [[student_t.pdf(1.0, 342), student_t.pdf(1.0, 1000)]]
    expected_cdf = [[student_t.cdf(1.0, 342), student_t.cdf(1.0, 1000)]]
    np.testing.assert_allclose(d2.pdf(1.0).values, expected_pdf, rtol=1e-10)
    np.testing.assert_allclose(d2.cdf(1.0).values, expected_cdf, rtol=1e-10)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_t_pdf_cdf_huge_df_approaches_normal():
    """pdf and cdf approach the normal distribution for huge df."""
    d = TDistribution(mu=0, sigma=1, df=1e6)
    np.testing.assert_allclose(float(d.pdf(1.0)), norm.pdf(1.0), rtol=1e-5)
    np.testing.assert_allclose(float(d.cdf(1.0)), norm.cdf(1.0), rtol=1e-5)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_t_cdf_near_median_precision():
    """cdf is accurate near the median, where df / (df + x**2) rounds to 1.

    Regression test for #1321: evaluating the incomplete beta function
    only at z = df / (df + x**2) collapses the cdf to exactly 0.5
    near the median, since z rounds to exactly 1 there.
    The cdf must use the complementary argument x**2 / (df + x**2)
    in that regime, which stays accurate.
    """
    # Cauchy case, against the closed form 0.5 + arctan(x) / pi -
    # scipy's cdf is itself off by about 1.6e-9 at this point
    d = TDistribution(mu=0, sigma=1, df=1)
    expected = 0.5 + np.arctan(1e-8) / np.pi
    np.testing.assert_allclose(float(d.cdf(1e-8)), expected, rtol=0, atol=1e-12)
    np.testing.assert_allclose(float(d.cdf(-1e-8)), 1 - expected, rtol=0, atol=1e-12)

    # near-median sweep against scipy, for small and large df
    for df in [2, 3, 5, 10, 100, 1e4, 1e8]:
        d = TDistribution(mu=0, sigma=1, df=df)
        for x in [-1e-6, -1e-8, 1e-8, 1e-6, 0.01]:
            np.testing.assert_allclose(
                float(d.cdf(x)), student_t.cdf(x, df), rtol=0, atol=1e-12
            )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("df", [1e12, 1e16])
def test_t_cdf_huge_df_precision(df):
    """cdf approaches the normal cdf for huge df, without collapsing to 0.5.

    Regression test for #1321: for df of about 1e12 and above,
    df + x**2 rounds to df in floating point, so z = df / (df + x**2)
    is exactly 1 and the cdf returned exactly 0.5 for all x.
    """
    d = TDistribution(mu=0, sigma=1, df=df)
    for x in [-2.0, -1.0, -0.5, 0.5, 1.0, 2.0]:
        np.testing.assert_allclose(
            float(d.cdf(x)), student_t.cdf(x, df), rtol=0, atol=1e-12
        )
        np.testing.assert_allclose(float(d.cdf(x)), norm.cdf(x), rtol=0, atol=1e-9)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize(
    "df, x",
    [
        (1, -1e8),
        (1, -1e12),
        (1, -1e16),
        (1, -1e20),
        (5, -1e8),
        (5, -1e12),
        (5, -1e20),
        (30, -1e8),
    ],
)
def test_t_cdf_far_negative_tail_precision(df, x):
    """cdf is accurate in the far negative tail, without collapsing to 0.

    Regression test for #1321: evaluating the negative tail from the
    central probability, as 0.5 - 0.5 * central, rounds central to 1
    in the far tail, so the cdf returned exactly 0 where the true
    value is small but representable. The tail must be evaluated
    directly as 0.5 * I_z(df/2, 0.5) in that regime.
    """
    d = TDistribution(mu=0, sigma=1, df=df)
    # atol=0 is set explicitly: all reference values are far below
    # 1e-8, so the assertions must bind purely through rtol -
    # an implementation returning exactly 0 has to fail them
    np.testing.assert_allclose(
        float(d.cdf(x)), student_t.cdf(x, df), rtol=1e-9, atol=0
    )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("df", [100, 342, 1000])
def test_t_cdf_accurate_and_monotone_below_sqrt_df(df):
    """cdf is accurate and monotone in the lower tail for x**2 close to df.

    Regression test for #1321: forming the tail from the central
    probability throughout the x**2 < df regime collapses the cdf
    to exactly 0 for large df, since the central probability rounds
    to 1 although the tail is still representable - e.g., for
    df = 342, the cdf at x = -15 returned 0 instead of 9.7e-40,
    and dropped from 1e-53 to 0 at x just above -sqrt(342).
    The tail must be evaluated directly in that regime.
    """
    d = TDistribution(mu=0, sigma=1, df=df)
    # accuracy at points inside the formerly collapsed regime
    for x in [-np.sqrt(df) * 0.999, -np.sqrt(df) * 0.9, -np.sqrt(df) * 0.75]:
        np.testing.assert_allclose(
            float(d.cdf(float(x))), student_t.cdf(x, df), rtol=1e-9
        )
    # the literal boundary pair from the round-4 review: the branch
    # switch sits between these two adjacent float64 inputs, and the
    # old code returned ~1e-53 on the first and exactly 0 on the second
    if df == 342:
        pair = [-18.493242008906929, -18.493242008906925]
        pair_vals = []
        for x in pair:
            pair_vals.append(float(d.cdf(float(x))))
            np.testing.assert_allclose(pair_vals[-1], student_t.cdf(x, df), rtol=1e-9)
        # accuracy alone does not bind this: the true gap between the
        # two values (~2e-67) is smaller than the rtol allows, so
        # assert the cdf does not decrease across the pair directly
        assert pair_vals[1] >= pair_vals[0]
    # monotonicity on a dense grid spanning the regime boundary
    xs = np.sort(
        np.concatenate(
            [
                -np.logspace(-3, 2, 100),
                np.linspace(-np.sqrt(df) * 1.05, -np.sqrt(df) * 0.9, 50),
                np.linspace(-2, 0, 20),
            ]
        )
    )
    vals = np.array([float(d.cdf(float(x))) for x in xs])
    assert np.all(np.diff(vals) >= 0)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.skipif(
    not _HAS_BETAINCC,
    reason="huge-df tail accuracy requires scipy.special.betaincc (>= 1.12)",
)
@pytest.mark.parametrize(
    "df, x",
    [
        (1e15, -6.0),
        (1e15, -8.0),
        (1e16, -6.0),
        (1e16, -8.0),
        (1e17, -6.0),
        (1e17, -8.0),
        (1e18, -6.0),
        (1e18, -8.0),
        (1e20, -6.0),
        (1e20, -8.0),
        (1e20, -10.0),
        (1e308, -6.0),
    ],
)
def test_t_cdf_huge_df_tail_precision(df, x):
    """cdf is accurate in the tail for huge df, where z rounds to 1.

    Regression test for #1321: for df of about 1e15 and above, the
    tail at moderate |x| is already too small to be formed from the
    central probability, and evaluating the incomplete beta function
    at z = df / (df + x**2) breaks down as well - z is coarsely
    quantized near 1, and rounds to exactly 1 once df + x**2
    swallows x**2, which returned a cdf of exactly 0.5, e.g.,
    0.5 instead of 9.9e-10 for df = 1e20, x = -6.
    The tail must be evaluated from the complementary argument
    zc = x**2 / (df + x**2), which retains full precision.
    """
    d = TDistribution(mu=0, sigma=1, df=df)
    # atol=0 is set explicitly: the assertions must bind purely
    # through rtol - an implementation returning 0.5 has to fail them
    np.testing.assert_allclose(
        float(d.cdf(x)), student_t.cdf(x, df), rtol=1e-9, atol=0
    )
    # independent check against the normal limit, which the
    # t-distribution approaches for these df
    np.testing.assert_allclose(float(d.cdf(x)), norm.cdf(x), rtol=1e-9, atol=0)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.skipif(
    not _HAS_BETAINCC,
    reason="huge-df tail accuracy requires scipy.special.betaincc (>= 1.12)",
)
@pytest.mark.parametrize("df", [1e17, 1e20])
def test_t_cdf_huge_df_monotone_and_upper_tail(df):
    """cdf is monotone for huge df, without a plateau at 0.5.

    Companion to test_t_cdf_huge_df_tail_precision, covering the
    upper tail and the regime in which z = df / (df + x**2)
    rounds to exactly 1.
    """
    d = TDistribution(mu=0, sigma=1, df=df)
    xs = np.unique(
        np.concatenate([np.linspace(-10, 10, 401), [-8.0, -6.0, 6.0, 8.0]])
    )
    vals = np.array([float(d.cdf(float(x))) for x in xs])
    assert np.all(np.diff(vals) >= 0)
    # upper tail at x = 6, recovered from the cdf - recovering it by
    # subtraction from 1 limits the attainable relative accuracy
    # to about 1e-7 at a tail of 1e-9, so rtol is set accordingly
    np.testing.assert_allclose(
        1 - float(d.cdf(6.0)), student_t.sf(6.0, df), rtol=1e-6, atol=0
    )
    np.testing.assert_allclose(
        float(d.cdf(8.0)), student_t.cdf(8.0, df), rtol=0, atol=1e-12
    )


# Checked in a fresh interpreter by test_t_cdf_without_betaincc_fallback
# below: betaincc is hidden from scipy.special, then the module is
# imported and the cdf evaluated. The fallback must stay accurate in
# the far tail and in the round-4 regime (df = 342), is looser (10%)
# at df = 1e15, and at df = 1e20 it collapses to 0.5 - the
# pre-betaincc behaviour - but must stay finite and in [0, 1].
_NO_BETAINCC_CHECK = """
    import numpy as np
    import scipy.special as _sp

    # guard: on scipy < 1.12 betaincc does not exist, and an
    # unconditional del would raise AttributeError before the
    # import under test is even attempted
    if hasattr(_sp, "betaincc"):
        del _sp.betaincc
    from skpro.distributions.t import TDistribution
    from scipy.stats import t as _student_t

    for df, x, rtol in [
        (342, -15.0, 1e-9),
        (342, -6.0, 1e-9),
        (1, -1e12, 1e-9),
        (5, -1e20, 1e-9),
        (1e15, -6.0, 0.1),
    ]:
        got = float(TDistribution(mu=0, sigma=1, df=df).cdf(x))
        ref = _student_t.cdf(x, df)
        assert np.isfinite(got) and 0.0 <= got <= 1.0, (df, x, got)
        assert abs(got - ref) <= rtol * ref, (df, x, got, ref)
    got = float(TDistribution(mu=0, sigma=1, df=1e20).cdf(-6.0))
    assert np.isfinite(got) and 0.0 <= got <= 1.0, got
    print("FALLBACK_OK")
    """


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_t_cdf_without_betaincc_fallback():
    """TDistribution imports and cdfs stay usable without betaincc.

    Regression test for #1321: betaincc exists only since scipy 1.12.0,
    while skpro allows scipy >= 1.2.0, so importing the module must not
    fail on older scipy. Simulates the absence of betaincc in a fresh
    interpreter and checks the fallback behaviour (see _NO_BETAINCC_CHECK).
    """
    proc = subprocess.run(
        [sys.executable, "-c", textwrap.dedent(_NO_BETAINCC_CHECK)],
        capture_output=True,
        text=True,
        timeout=180,
    )
    assert proc.returncode == 0, proc.stderr
    assert "FALLBACK_OK" in proc.stdout


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_t_cdf_far_negative_tail_cauchy_closed_form():
    """Far negative Cauchy tail agrees with the closed form 1 / (pi * |x|)."""
    d = TDistribution(mu=0, sigma=1, df=1)
    for x in [-1e12, -1e16, -1e20]:
        np.testing.assert_allclose(
            float(d.cdf(x)), 1 / (np.pi * abs(x)), rtol=1e-9, atol=0
        )


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_t_energy_large_df_approaches_normal():
    """Energy for huge df is finite and close to that of the normal distribution."""
    d = TDistribution(mu=100, sigma=0.1, df=1e12)
    np.testing.assert_allclose(d.energy(), 0.2 / np.sqrt(np.pi), rtol=1e-6)
    expected_x = 0.1 * (0.5 * (2 * norm.cdf(0.5) - 1) + 2 * norm.pdf(0.5))
    np.testing.assert_allclose(d.energy(100.05), expected_x, rtol=1e-6)
