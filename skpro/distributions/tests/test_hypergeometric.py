# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the Hypergeometric distribution."""

import math

import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom

from skpro.distributions import Hypergeometric
from skpro.distributions.hypergeometric import _log_pmf_loader


@pytest.mark.parametrize(
    "M, n, N",
    [
        (20, 7, 12),
        (50, 10, 15),
        (10, 5, 5),
        (30, 1, 10),
    ],
)
def test_hypergeometric_scipy_parity_scalar(M, n, N):
    """Check scalar distribution methods against scipy.stats.hypergeom."""
    d = Hypergeometric(M=M, n=n, N=N)
    ref = hypergeom(M=M, n=n, N=N)

    np.testing.assert_allclose(d.mean(), ref.mean())
    np.testing.assert_allclose(d.var(), ref.var())

    k_min = max(0, N + n - M)
    k_max = min(n, N)
    for k in range(k_min, k_max + 1):
        np.testing.assert_allclose(d.pmf(k), ref.pmf(k))
        np.testing.assert_allclose(d.log_pmf(k), ref.logpmf(k))
        np.testing.assert_allclose(d.cdf(k), ref.cdf(k))

    for q in [0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]:
        np.testing.assert_allclose(d.ppf(q), ref.ppf(q))


def test_hypergeometric_scipy_parity_2d_dataframe():
    """Check 2D broadcasting, label preservation, and scipy parity."""
    index = pd.Index(["r1", "r2"])
    columns = pd.Index(["c1", "c2"])
    M = np.array([[20, 25], [30, 40]])
    n = np.array([[7, 10], [12, 15]])
    N = 10

    d = Hypergeometric(M=M, n=n, N=N, index=index, columns=columns)
    ref = hypergeom(M=M, n=n, N=N)

    expected_mean = pd.DataFrame(ref.mean(), index=index, columns=columns)
    expected_var = pd.DataFrame(ref.var(), index=index, columns=columns)
    pd.testing.assert_frame_equal(d.mean(), expected_mean)
    pd.testing.assert_frame_equal(d.var(), expected_var)

    x = pd.DataFrame([[3, 4], [4, 5]], index=index, columns=columns)
    q = pd.DataFrame([[0.25, 0.5], [0.75, 0.9]], index=index, columns=columns)

    pd.testing.assert_frame_equal(
        d.pmf(x), pd.DataFrame(ref.pmf(x), index=index, columns=columns)
    )
    pd.testing.assert_frame_equal(
        d.log_pmf(x), pd.DataFrame(ref.logpmf(x), index=index, columns=columns)
    )
    pd.testing.assert_frame_equal(
        d.cdf(x), pd.DataFrame(ref.cdf(x), index=index, columns=columns)
    )
    pd.testing.assert_frame_equal(
        d.ppf(q), pd.DataFrame(ref.ppf(q), index=index, columns=columns)
    )


@pytest.mark.parametrize(
    "M, n, N, expected_val",
    [
        (10, 0, 5, 0),
        (10, 10, 5, 5),
        (10, 5, 0, 0),
        (10, 5, 10, 5),
        (1, 0, 0, 0),
        (1, 1, 0, 0),
        (1, 0, 1, 0),
        (1, 1, 1, 1),
    ],
)
def test_hypergeometric_degenerate_edge_cases(M, n, N, expected_val):
    """Check finite-population degenerate edge cases (n=0, n=M, N=0, N=M, M=1)."""
    d = Hypergeometric(M=M, n=n, N=N)

    np.testing.assert_allclose(d.mean(), float(expected_val))
    np.testing.assert_allclose(d.var(), 0.0)
    np.testing.assert_allclose(d.pmf(expected_val), 1.0)
    np.testing.assert_allclose(d.pmf(expected_val + 1), 0.0)
    np.testing.assert_allclose(d.pmf(expected_val - 1), 0.0)
    np.testing.assert_allclose(d.cdf(expected_val), 1.0)
    np.testing.assert_allclose(d.cdf(expected_val - 1), 0.0)
    np.testing.assert_allclose(d.ppf(0.5), float(expected_val))


def test_hypergeometric_support_boundaries():
    """Check probabilities outside the finite-population support."""
    # M=20, n=12, N=15 -> support is [max(0, 15+12-20), min(12, 15)] = [7, 12]
    d = Hypergeometric(M=20, n=12, N=15)

    for k_below in [-1, 0, 6]:
        np.testing.assert_allclose(d.pmf(k_below), 0.0)
        np.testing.assert_allclose(d.cdf(k_below), 0.0)

    for k_above in [13, 15, 20]:
        np.testing.assert_allclose(d.pmf(k_above), 0.0)
        np.testing.assert_allclose(d.cdf(k_above), 1.0)

    assert d.pmf(7) > 0.0
    assert d.pmf(12) > 0.0
    np.testing.assert_allclose(d.cdf(12), 1.0)


def test_hypergeometric_small_int_dtypes_and_exact_floats():
    """Check small integer dtypes (int8/uint8) and exact integer-valued floats."""
    M_i8 = np.array([[100, 120]], dtype=np.int8)
    n_i8 = np.array([[40, 60]], dtype=np.int8)
    N_i8 = np.array([[50, 80]], dtype=np.int8)

    d_i8 = Hypergeometric(M=M_i8, n=n_i8, N=N_i8)
    ref = hypergeom(
        M=M_i8.astype(np.int64), n=n_i8.astype(np.int64), N=N_i8.astype(np.int64)
    )
    np.testing.assert_allclose(d_i8.mean().to_numpy(), ref.mean())
    np.testing.assert_allclose(d_i8.var().to_numpy(), ref.var())

    M_u8 = np.array([[200, 250]], dtype=np.uint8)
    n_u8 = np.array([[100, 125]], dtype=np.uint8)
    N_u8 = np.array([[50, 100]], dtype=np.uint8)
    d_u8 = Hypergeometric(M=M_u8, n=n_u8, N=N_u8)
    ref_u8 = hypergeom(
        M=M_u8.astype(np.int64), n=n_u8.astype(np.int64), N=N_u8.astype(np.int64)
    )
    np.testing.assert_allclose(d_u8.mean().to_numpy(), ref_u8.mean())
    np.testing.assert_allclose(d_u8.var().to_numpy(), ref_u8.var())

    # Exact integer-valued floats should be accepted cleanly
    d_flt = Hypergeometric(M=20.0, n=7.0, N=12.0)
    d_int = Hypergeometric(M=20, n=7, N=12)
    np.testing.assert_allclose(d_flt.mean(), d_int.mean())
    np.testing.assert_allclose(d_flt.var(), d_int.var())
    np.testing.assert_allclose(d_flt.pmf(4), d_int.pmf(4))


@pytest.mark.parametrize(
    "M, n, N",
    [
        # M <= 0
        (0, 0, 0),
        (-5, 0, 0),
        # n < 0 or N < 0
        (10, -1, 5),
        (10, 5, -1),
        # n > M or N > M
        (10, 11, 5),
        (10, 5, 11),
        # Non-integer floats
        (10.5, 5, 5),
        (10, 5.2, 5),
        (10, 5, 5.8),
        # Non-finite floats
        (np.nan, 5, 5),
        (10, np.nan, 5),
        (10, 5, np.nan),
        (np.inf, 5, 5),
        (10, np.inf, 5),
        (10, 5, -np.inf),
        # Booleans
        (True, 0, 0),
        (10, True, 5),
        (10, 5, False),
        (np.bool_(True), 0, 0),
        # Out of int64 range
        (2**63, 5, 5),
        (10**20, 5, 5),
        (float(1 << 63), 5, 5),
        (np.uint64(2**63), 5, 5),
        # Invalid entries inside 2D arrays
        ([[10, 0], [20, 30]], 5, 5),
        ([[10, 20], [20, 30]], [[5, 25], [5, 5]], 5),
        ([[10, 20], [20, 30]], 5, [[5, 25], [5, 5]]),
        ([[10, 20], [20, 30]], [[-1, 5], [5, 5]], 5),
        ([[10.0, 20.5], [20.0, 30.0]], 5, 5),
        ([[True, 20], [20, 30]], 5, 5),
    ],
)
def test_hypergeometric_invalid_params(M, n, N):
    """Check that invalid parameters raise ValueError."""
    with pytest.raises(ValueError):
        Hypergeometric(M=M, n=n, N=N)


def test_hypergeometric_object_array_longdouble_precision():
    """Check object-array np.longdouble integers preserve >53-bit precision."""
    if np.finfo(np.longdouble).nmant <= 53:
        pytest.skip("Platform longdouble does not exceed 53-bit significand.")

    exact_val = 9007199254740993  # 2**53 + 1
    M = np.array([np.longdouble("9007199254740993")], dtype=object)
    d = Hypergeometric(M=M, n=1, N=1)

    assert int(d._bc_params["M"].flat[0]) == exact_val
    assert d._bc_params["M"].dtype == np.int64


def test_hypergeometric_int64_max_subsetting_and_dataframe_eval():
    """Check int64 max M survives iloc/loc subsetting and DataFrame evaluation."""
    max_i64 = (1 << 63) - 1
    index = pd.Index(["r0"])
    columns = pd.Index(["c0"])
    d = Hypergeometric(M=[[max_i64]], n=1, N=1, index=index, columns=columns)

    cell_iloc = d.iloc[0, 0]
    assert int(cell_iloc._bc_params["M"]) == max_i64
    assert cell_iloc._bc_params["M"].dtype == np.int64

    sub_loc = d.loc[index, columns]
    assert int(sub_loc._bc_params["M"][0, 0]) == max_i64
    assert sub_loc._bc_params["M"].dtype == np.int64

    x = pd.DataFrame([[0]], index=index, columns=columns)
    log_pmf_df = d.log_pmf(x)
    pmf_df = d.pmf(x)

    assert isinstance(log_pmf_df, pd.DataFrame)
    assert isinstance(pmf_df, pd.DataFrame)
    assert np.isfinite(log_pmf_df.iloc[0, 0])
    assert np.isclose(log_pmf_df.iloc[0, 0], -1.0 / max_i64, rtol=1e-12, atol=0)
    assert np.isclose(pmf_df.iloc[0, 0], 1.0)


def test_hypergeometric_large_M_overflow_safe_pmf_and_log_pmf():
    """Check overflow-safe log_pmf and pmf at M=2**63-1 and control M=20."""
    max_i64 = (1 << 63) - 1
    d_large = Hypergeometric(M=max_i64, n=1, N=1)

    lp0 = d_large.log_pmf(0)
    assert np.isfinite(lp0)
    assert np.isclose(lp0, -1.0 / max_i64, rtol=1e-12, atol=0)
    assert np.isclose(d_large.log_pmf(1), -math.log(max_i64), rtol=1e-12, atol=0)
    assert np.isclose(d_large.pmf(0), 1.0)
    assert np.isneginf(d_large.log_pmf(-1))
    assert np.isneginf(d_large.log_pmf(2))
    assert np.isneginf(d_large.log_pmf(0.5))
    assert d_large.pmf(-1) == 0.0
    assert d_large.pmf(2) == 0.0

    # Mixed array combining small-M fast path and large-M overflow-safe path
    d_mixed = Hypergeometric(M=[[20, max_i64]], n=1, N=1)
    x_mixed = pd.DataFrame([[0, 0]])
    lp_mixed = d_mixed.log_pmf(x_mixed)
    pmf_mixed = d_mixed.pmf(x_mixed)
    assert np.isclose(lp_mixed.iloc[0, 0], hypergeom.logpmf(0, M=20, n=1, N=1))
    assert np.isclose(lp_mixed.iloc[0, 1], -1.0 / max_i64, rtol=1e-12, atol=0)
    assert np.isclose(pmf_mixed.iloc[0, 0], hypergeom.pmf(0, M=20, n=1, N=1))
    assert np.isclose(pmf_mixed.iloc[0, 1], 1.0)

    # Ordinary control case matches scipy.stats.hypergeom
    d_ctrl = Hypergeometric(M=20, n=7, N=12)
    ref_ctrl = hypergeom(M=20, n=7, N=12)
    for k in range(8):
        np.testing.assert_allclose(d_ctrl.log_pmf(k), ref_ctrl.logpmf(k))
        np.testing.assert_allclose(d_ctrl.pmf(k), ref_ctrl.pmf(k))


def _exact_log_pmf_product(M: int, n: int, N: int, k: int) -> float:
    """Reference exact finite-product log-PMF for testing large-M Loader path."""
    if N > M - N:
        N = M - N
        k = n - k
    if n > M - n:
        n = M - n
        k = N - k
    if n < N:
        n, N = N, n
    return sum(math.log1p(-n / (M - i)) for i in range(N - k)) + sum(
        math.log(n - j) + math.log(N - j) - math.log(j + 1) - math.log(M - N + k - j)
        for j in range(k)
    )


@pytest.mark.parametrize(
    "M, n, N, ks",
    [
        (1 << 53, 10_001, 10_001, [0, 1, 2]),
        (1 << 60, 20_000, 20_000, [0, 1, 2]),
        ((1 << 63) - 1, 20_000, 20_000, [0, 1, 2]),
        # Symmetry check where n > M - n and N > M - N with N_eff = 10_001
        (1 << 53, (1 << 53) - 10_001, (1 << 53) - 10_001, [(1 << 53) - 20_002]),
    ],
)
def test_hypergeometric_large_M_loader_path(M, n, N, ks):
    """Check Loader path (M >= 2**53, N_eff > 10_000) against exact product."""
    d = Hypergeometric(M=M, n=n, N=N)
    for k in ks:
        expected_lp = _exact_log_pmf_product(M, n, N, k)
        actual_lp = d.log_pmf(k)
        assert np.isfinite(actual_lp)
        assert np.isclose(actual_lp, expected_lp, rtol=1e-10, atol=0)
        assert np.isclose(d.pmf(k), math.exp(expected_lp), rtol=1e-10, atol=0)


@pytest.mark.parametrize(
    "M, n, N, k",
    [
        # Both (a == 0 or b == 0) and (c == 0 or d == 0)
        (10, 4, 6, 0),  # a=0, d=0
        (10, 4, 4, 4),  # b=0, c=0
        (20, 8, 12, 0),  # a=0, d=0
        # Single boundary zero cases
        (30, 10, 12, 0),  # a=0 (c>0, d>0)
        (30, 10, 12, 10),  # b=0 (c>0, d>0)
        (30, 12, 10, 10),  # c=0 (a>0, b>0)
        (30, 20, 22, 12),  # d=0 (a>0, b>0)
        # Interior cases (a, b, c, d > 0) including small (<15) and large (>=15) counts
        (30, 10, 12, 4),
        (50, 20, 25, 10),
        (500, 120, 180, 45),
        (10_000, 3_000, 4_000, 1_200),
        (10_000, 3_000, 4_000, 1_100),
    ],
)
def test_hypergeometric_loader_parity_with_scipy(M, n, N, k):
    """Check _log_pmf_loader matches scipy.stats.hypergeom on moderate inputs."""
    actual = _log_pmf_loader(M, n, N, k)
    expected = float(hypergeom.logpmf(k, M=M, n=n, N=N))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)


def _exact_log_pmf_product(M: int, n: int, N: int, k: int) -> float:
    """Reference exact finite-product log-PMF for testing large-M Loader path."""
    if N > M - N:
        N = M - N
        k = n - k
    if n > M - n:
        n = M - n
        k = N - k
    if n < N:
        n, N = N, n
    return sum(math.log1p(-n / (M - i)) for i in range(N - k)) + sum(
        math.log(n - j)
        + math.log(N - j)
        - math.log(j + 1)
        - math.log(M - N + k - j)
        for j in range(k)
    )


@pytest.mark.parametrize(
    "M, n, N, ks",
    [
        (1 << 53, 10_001, 10_001, [0, 1, 2]),
        (1 << 60, 20_000, 20_000, [0, 1, 2]),
        ((1 << 63) - 1, 20_000, 20_000, [0, 1, 2]),
        # Symmetry check where n > M - n and N > M - N with N_eff = 10_001
        (1 << 53, (1 << 53) - 10_001, (1 << 53) - 10_001, [(1 << 53) - 20_002]),
    ],
)
def test_hypergeometric_large_M_loader_path(M, n, N, ks):
    """Check Loader path (M >= 2**53, N_eff > 10_000) against exact product."""
    d = Hypergeometric(M=M, n=n, N=N)
    for k in ks:
        expected_lp = _exact_log_pmf_product(M, n, N, k)
        actual_lp = d.log_pmf(k)
        assert np.isfinite(actual_lp)
        assert np.isclose(actual_lp, expected_lp, rtol=1e-10, atol=0)
        assert np.isclose(d.pmf(k), math.exp(expected_lp), rtol=1e-10, atol=0)


@pytest.mark.parametrize(
    "M, n, N, k",
    [
        # Both (a == 0 or b == 0) and (c == 0 or d == 0)
        (10, 4, 6, 0),  # a=0, d=0
        (10, 4, 4, 4),  # b=0, c=0
        (20, 8, 12, 0),  # a=0, d=0
        # Single boundary zero cases
        (30, 10, 12, 0),  # a=0 (c>0, d>0)
        (30, 10, 12, 10),  # b=0 (c>0, d>0)
        (30, 12, 10, 10),  # c=0 (a>0, b>0)
        (30, 20, 22, 12),  # d=0 (a>0, b>0)
        # Interior cases (a, b, c, d > 0) including small (<15) and large (>=15) counts
        (30, 10, 12, 4),
        (50, 20, 25, 10),
        (500, 120, 180, 45),
        (10_000, 3_000, 4_000, 1_200),
        (10_000, 3_000, 4_000, 1_100),
    ],
)
def test_hypergeometric_loader_parity_with_scipy(M, n, N, k):
    """Check _log_pmf_loader matches scipy.stats.hypergeom on moderate inputs."""
    actual = _log_pmf_loader(M, n, N, k)
    expected = float(hypergeom.logpmf(k, M=M, n=n, N=N))
    np.testing.assert_allclose(actual, expected, rtol=1e-12, atol=1e-12)
