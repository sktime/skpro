"""Tests for the Kumaraswamy distribution against known special cases."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import beta

from skpro.distributions import Kumaraswamy
from skpro.tests.test_switch import run_test_for_class

X = np.array([0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 0.99])
P = np.array([0.001, 0.1, 0.25, 0.5, 0.75, 0.9, 0.999])


@pytest.mark.skipif(
    not run_test_for_class(Kumaraswamy),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "a, b, beta_a, beta_b",
    [(1.0, 2.5, 1.0, 2.5), (3.0, 1.0, 3.0, 1.0), (1.0, 1.0, 1.0, 1.0)],
)
def test_kumaraswamy_beta_special_cases(a, b, beta_a, beta_b):
    """Kumaraswamy(1, b) is Beta(1, b), and Kumaraswamy(a, 1) is Beta(a, 1)."""
    d = Kumaraswamy(a=a, b=b)
    ref = beta(beta_a, beta_b)

    for x in X:
        np.testing.assert_allclose(d.pdf(x), ref.pdf(x), rtol=1e-10)
        np.testing.assert_allclose(d.log_pdf(x), ref.logpdf(x), rtol=1e-10)
        np.testing.assert_allclose(d.cdf(x), ref.cdf(x), rtol=1e-10)
    for p in P:
        np.testing.assert_allclose(d.ppf(p), ref.ppf(p), rtol=1e-8)

    np.testing.assert_allclose(d.mean(), ref.mean(), rtol=1e-10)
    np.testing.assert_allclose(d.var(), ref.var(), rtol=1e-10)


@pytest.mark.skipif(
    not run_test_for_class(Kumaraswamy),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_kumaraswamy_support_bounds():
    """Density is zero and cdf is 0 or 1 outside of the unit interval."""
    idx = pd.RangeIndex(2)
    cols = pd.Index(["a", "b"])
    d = Kumaraswamy(a=[[2.0, 0.5], [3.0, 1.5]], b=2.0, index=idx, columns=cols)

    below = pd.DataFrame(-0.5, index=idx, columns=cols)
    above = pd.DataFrame(1.5, index=idx, columns=cols)

    assert (d.pdf(below).values == 0).all()
    assert (d.pdf(above).values == 0).all()
    assert np.isneginf(d.log_pdf(above).values).all()
    assert (d.cdf(below).values == 0).all()
    assert (d.cdf(above).values == 1).all()


@pytest.mark.skipif(
    not run_test_for_class(Kumaraswamy),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_kumaraswamy_log_pdf_at_endpoints():
    """Log-density is finite at the endpoints where the density is finite."""
    # density is b at x=0 if a=1, and a at x=1 if b=1
    np.testing.assert_allclose(Kumaraswamy(a=1.0, b=2.5).log_pdf(0.0), np.log(2.5))
    np.testing.assert_allclose(Kumaraswamy(a=3.0, b=1.0).log_pdf(1.0), np.log(3.0))


@pytest.mark.skipif(
    not run_test_for_class(Kumaraswamy),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_kumaraswamy_var_non_negative():
    """Variance is not negative due to rounding if it is close to zero."""
    assert Kumaraswamy(a=1e8, b=1.0).var() >= 0
