# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the Hypergeometric distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import hypergeom

from skpro.distributions import Hypergeometric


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
