"""Tests for quantile-parameterized distributions."""

import numpy as np
import pytest

from skpro.distributions.qpd import QPD_B, QPD_S, QPD_U
from skpro.distributions.qpd_histogram import HistogramQPD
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


@pytest.mark.skipif(
    not run_test_for_class(HistogramQPD),
    reason="run test only if softdeps are present and incrementally (if requested)",  #
)
def test_histogram_qpd_multiindex_quantiles():
    """Test HistogramQPD with quantile frames of 3+ index levels, see #1388."""
    import pandas as pd

    alphas = [0.1, 0.5, 0.9]
    inst = pd.MultiIndex.from_product([["s1", "s2"], [0, 1]], names=["series", "time"])
    levels = pd.MultiIndex.from_tuples(
        [(a, *i) for a in alphas for i in inst],
        names=["quantile", "series", "time"],
    )
    base = np.arange(len(inst), dtype=float) * 10
    vals = np.concatenate([base + k for k in (-1, 0, 1)])
    q = pd.DataFrame({"y": vals}, index=levels)

    var_expected = {
        "uniform": 0.5208333333333333,
        "none": 0.3333333333333333,
        "mass": 0.4666666666666667,
    }

    for tails in ["uniform", "none", "mass"]:
        d = HistogramQPD(q, tails=tails)
        assert d.index.equals(inst)

        np.testing.assert_allclose(d.mean()["y"], base, atol=1e-9)
        np.testing.assert_allclose(d.ppf(0.5)["y"], base, atol=1e-6)
        np.testing.assert_allclose(d.var()["y"], var_expected[tails], atol=1e-6)
