"""Tests for quantile-parameterized distributions."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions.qpd import QPD_B, QPD_S, QPD_U
from skpro.distributions.qpd_empirical import QPD_Empirical
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(QPD_B),
    reason="run test only if softdeps are present and incrementally (if requested)",  #
)
def test_qpd_b_simple_use():
    """Test simple use of qpd with bounded mode."""
    qpd = QPD_B(
        alpha=0.2,
        qv_low=[1, 2],
        qv_median=[3, 4],
        qv_high=[5, 6],
        lower=0,
        upper=10,
    )

    qpd.mean()


@pytest.mark.skipif(
    not run_test_for_class(QPD_B),
    reason="run test only if softdeps are present and incrementally (if requested)",  #
)
def test_qpd_b_pdf():
    """Test pdf of qpd with bounded mode."""
    # these parameters should produce a uniform on -0.5, 0.5
    qpd_linear = QPD_B(
        alpha=0.2,
        qv_low=-0.3,
        qv_median=0,
        qv_high=0.3,
        lower=-0.5,
        upper=0.5,
    )
    x = np.linspace(-0.45, 0.45, 100)
    pdf_vals = [qpd_linear.pdf(x_) for x_ in x]
    np.testing.assert_allclose(pdf_vals, 1.0, rtol=1e-5)


@pytest.mark.skipif(
    not run_test_for_class(QPD_S),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_qpd_s_simple_use():
    """Test simple use of qpd with semi-bounded mode."""
    qpd = QPD_S(
        alpha=0.2,
        qv_low=[1, 2],
        qv_median=[3, 4],
        qv_high=[5, 6],
        lower=0,
    )

    qpd.mean()


@pytest.mark.skipif(
    not run_test_for_class(QPD_U),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_qpd_u_simple_use():
    """Test simple use of qpd with un-bounded mode."""
    qpd = QPD_U(
        alpha=0.2,
        qv_low=[1, 2],
        qv_median=[3, 4],
        qv_high=[5, 6],
    )

    qpd.mean()


def test_qpd_empirical_weights_are_per_instance():
    """Weights must use each instance's own quantile levels, see #1418."""
    idx = pd.MultiIndex.from_tuples(
        [(0.2, 0), (0.5, 0), (0.6, 0), (0.5, 1), (0.9, 1)],
        names=["alpha", "sample"],
    )
    quantiles = pd.DataFrame({"a": [0.0, 10.0, 20.0, 0.0, 10.0]}, index=idx)

    both = QPD_Empirical(quantiles, index=pd.RangeIndex(2), columns=pd.Index(["a"]))
    only0 = QPD_Empirical(
        quantiles.loc[(slice(None), 0), :],
        index=pd.RangeIndex(1),
        columns=pd.Index(["a"]),
    )

    # exact MultiIndex alignment, weights sum to 1 per instance
    pd.testing.assert_index_equal(both.weights.index, quantiles.index)
    np.testing.assert_allclose(both.weights.values, [0.35, 0.2, 0.45, 0.7, 0.3])
    np.testing.assert_allclose(
        both.weights.groupby(level="sample").sum().values, [1.0, 1.0]
    )

    # instance 0 is unaffected by instance 1's levels
    np.testing.assert_allclose(both.mean().values.ravel(), [11.0, 3.0])
    np.testing.assert_allclose(both.var().values.ravel(), [79.0, 21.0])
    np.testing.assert_allclose(
        both.energy().values.ravel()[0], only0.energy().values.ravel()[0]
    )
    np.testing.assert_allclose(both.cdf(0.0).values.ravel(), [0.35, 0.7])
    np.testing.assert_allclose(both.cdf(10.0).values.ravel(), [0.55, 1.0])
    np.testing.assert_allclose(both.ppf(0.5).values.ravel(), [10.0, 0.0])
    np.testing.assert_allclose(both.ppf(0.8).values.ravel(), [20.0, 10.0])


def test_qpd_empirical_uniform_levels_unchanged():
    """Uniform quantile levels across instances keep the existing weights."""
    idx = pd.MultiIndex.from_product(
        [[0.2, 0.5, 0.8], [0, 1]], names=["alpha", "sample"]
    )
    quantiles = pd.DataFrame({"a": [0.0, 1.0, 2.0, 3.0, 4.0, 5.0]}, index=idx)

    dist = QPD_Empirical(quantiles, index=pd.RangeIndex(2), columns=pd.Index(["a"]))

    np.testing.assert_allclose(dist.weights.values, [0.35, 0.35, 0.3, 0.3, 0.35, 0.35])


def test_qpd_empirical_weights_align_with_shuffled_rows():
    """Weights stay aligned to rows when input rows are not sorted."""
    idx = pd.MultiIndex.from_tuples(
        [(0.6, 0), (0.9, 1), (0.2, 0), (0.5, 1), (0.5, 0)],
        names=["alpha", "sample"],
    )
    quantiles = pd.DataFrame({"a": [20.0, 10.0, 0.0, 0.0, 10.0]}, index=idx)

    dist = QPD_Empirical(quantiles, index=pd.RangeIndex(2), columns=pd.Index(["a"]))

    pd.testing.assert_index_equal(dist.weights.index, quantiles.index)
    np.testing.assert_allclose(dist.weights.values, [0.45, 0.3, 0.35, 0.7, 0.2])
    np.testing.assert_allclose(dist.mean().values.ravel(), [11.0, 3.0])


def test_qpd_empirical_sample_heterogeneous_levels():
    """sample() works when instances have different quantile levels."""
    idx = pd.MultiIndex.from_tuples(
        [(0.2, 0), (0.8, 0), (0.5, 1)], names=["alpha", "sample"]
    )
    quantiles = pd.DataFrame({"a": [0.0, 2.0, 4.0]}, index=idx)

    dist = QPD_Empirical(quantiles, index=pd.RangeIndex(2), columns=pd.Index(["a"]))
    sample = dist.sample(5)

    assert not sample.isna().any().any()
    # instance 1 has a single level, so its sample is always that value
    assert (sample.xs(1, level=1)["a"] == 4.0).all()
    assert set(sample.xs(0, level=1)["a"]) <= {0.0, 2.0}
