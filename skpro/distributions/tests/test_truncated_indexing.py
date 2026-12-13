# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for indexing on TruncatedDistribution and LeftTruncated."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions import LeftTruncated, Normal, Poisson, TruncatedDistribution
from skpro.tests.test_switch import run_test_module_changed


@pytest.fixture
def index_and_columns():
    idx = pd.Index(["r0", "r1"])
    cols = pd.Index(["c0", "c1"])
    return idx, cols


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_left_truncated_iat_and_scalar_iloc(index_and_columns):
    """Test LeftTruncated iat and scalar iloc behavior."""
    idx, cols = index_and_columns
    lt_2d = LeftTruncated(
        Poisson(mu=[[1.0, 2.0], [3.0, 4.0]], index=idx, columns=cols), lower=0
    )

    # 1. Scalar indexing via iat, iloc, loc, and at
    for r, r_lbl in enumerate(idx):
        for c, c_lbl in enumerate(cols):
            cell_iat = lt_2d.iat[r, c]
            cell_iloc = lt_2d.iloc[r, c]
            cell_loc = lt_2d.loc[r_lbl, c_lbl]
            cell_at = lt_2d.at[r_lbl, c_lbl]

            for cell in (cell_iat, cell_iloc, cell_loc, cell_at):
                assert isinstance(cell, LeftTruncated)
                assert cell.ndim == 0

            expected_pmf = lt_2d.pmf(2).iloc[r, c]
            for cell in (cell_iat, cell_iloc, cell_loc, cell_at):
                np.testing.assert_allclose(cell.pmf(2), expected_pmf)

    assert lt_2d.iat[-1, -1].pmf(2) == lt_2d.iat[1, 1].pmf(2)

    # 2. Row and column slice indexing
    row_sub = lt_2d.iloc[0]
    assert isinstance(row_sub, LeftTruncated)
    assert row_sub.shape == (1, 2)
    assert list(row_sub.index) == ["r0"]
    assert list(row_sub.columns) == ["c0", "c1"]

    col_sub = lt_2d.iloc[:, 1]
    assert isinstance(col_sub, LeftTruncated)
    assert col_sub.shape == (2, 1)
    assert list(col_sub.index) == ["r0", "r1"]
    assert list(col_sub.columns) == ["c1"]

    # 3. Scalar LeftTruncated
    lt_scalar = LeftTruncated(Poisson(mu=2.0), lower=0)
    assert lt_scalar.iat[0, 0].ndim == 0
    assert lt_scalar.iloc[0, 0].ndim == 0
    with pytest.raises(IndexError):
        lt_scalar.iat[1, 0]
    with pytest.raises(IndexError):
        lt_scalar.iloc[0]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_truncated_distribution_iat_and_scalar_iloc(index_and_columns):
    """Test TruncatedDistribution iat and scalar iloc behavior."""
    idx, cols = index_and_columns
    tr_2d = TruncatedDistribution(
        Normal([[0.0, 1.0], [2.0, 3.0]], 1.0, index=idx, columns=cols),
        lower=-1.0,
        upper=1.0,
    )

    # 1. Scalar indexing via iat, iloc, loc, and at
    for r, r_lbl in enumerate(idx):
        for c, c_lbl in enumerate(cols):
            cell_iat = tr_2d.iat[r, c]
            cell_iloc = tr_2d.iloc[r, c]
            cell_loc = tr_2d.loc[r_lbl, c_lbl]
            cell_at = tr_2d.at[r_lbl, c_lbl]

            for cell in (cell_iat, cell_iloc, cell_loc, cell_at):
                assert isinstance(cell, TruncatedDistribution)
                assert cell.ndim == 0

            expected_cdf = tr_2d.cdf(0.5).iloc[r, c]
            for cell in (cell_iat, cell_iloc, cell_loc, cell_at):
                np.testing.assert_allclose(cell.cdf(0.5), expected_cdf)

    assert tr_2d.iat[-1, -1].cdf(0.5) == tr_2d.iat[1, 1].cdf(0.5)

    # 2. Row and column slice indexing
    row_sub = tr_2d.iloc[0]
    assert isinstance(row_sub, TruncatedDistribution)
    assert row_sub.shape == (1, 2)
    assert list(row_sub.index) == ["r0"]
    assert list(row_sub.columns) == ["c0", "c1"]

    col_sub = tr_2d.iloc[:, 1]
    assert isinstance(col_sub, TruncatedDistribution)
    assert col_sub.shape == (2, 1)
    assert list(col_sub.index) == ["r0", "r1"]
    assert list(col_sub.columns) == ["c1"]

    # 3. Scalar TruncatedDistribution
    tr_scalar = TruncatedDistribution(Normal(0.0, 1.0), lower=-1.0, upper=1.0)
    assert tr_scalar.iat[0, 0].ndim == 0
    assert tr_scalar.iloc[0, 0].ndim == 0
    with pytest.raises(IndexError):
        tr_scalar.iat[0, 1]
    with pytest.raises(IndexError):
        tr_scalar.iloc[0]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_truncated_broadcast_bounds_and_scalar_inner_indexing(index_and_columns):
    """Test indexing when bounds broadcast or inner distribution is scalar."""
    idx, cols = index_and_columns

    # Broadcasted (2, 1) lower and (1, 2) upper bounds
    tr_bc_bounds = TruncatedDistribution(
        Normal([[0.0, 1.0], [2.0, 3.0]], 1.0, index=idx, columns=cols),
        lower=[[-1.0], [0.0]],
        upper=[[1.0, 2.0]],
    )
    expected_cdf = tr_bc_bounds.cdf(0.5)
    for r in range(2):
        for c in range(2):
            np.testing.assert_allclose(
                tr_bc_bounds.iat[r, c].cdf(0.5), expected_cdf.iloc[r, c]
            )
    assert tr_bc_bounds.iloc[1].shape == (1, 2)
    assert tr_bc_bounds.iloc[:, 1].shape == (2, 1)

    # LeftTruncated with broadcasted (2, 1) lower
    lt_bc_bounds = LeftTruncated(
        Poisson(mu=[[1.0, 2.0], [3.0, 4.0]], index=idx, columns=cols),
        lower=[[0], [1]],
    )
    np.testing.assert_allclose(
        lt_bc_bounds.iat[1, 1].pmf(2), lt_bc_bounds.pmf(2).iloc[1, 1]
    )

    # 2D wrapper around a scalar inner distribution
    base_scalar = Poisson(mu=2.0)
    lt_scalar_inner = LeftTruncated(base_scalar, lower=0, index=idx, columns=cols)
    assert lt_scalar_inner.iat[0, 1].ndim == 0
    assert lt_scalar_inner.iloc[0].shape == (1, 2)
    assert lt_scalar_inner.iloc[:, 1].shape == (2, 1)
    expected_scalar_pmf = LeftTruncated(base_scalar, lower=0).pmf(2)
    np.testing.assert_allclose(lt_scalar_inner.iat[0, 1].pmf(2), expected_scalar_pmf)
    with pytest.raises(IndexError):
        lt_scalar_inner.iat[5, 0]
