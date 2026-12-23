import numpy as np

from skpro.distributions import Rayleigh


def test_rayleigh_pdf_overflow_and_inf():
    """Ensure Rayleigh.pdf handles inf, negative, nan, and extreme scales."""
    d = Rayleigh(scale=1.0)
    assert d.pdf(-1.0) == 0.0
    assert not np.signbit(float(d.pdf(-1.0)))
    assert d.pdf(np.inf) == 0.0
    assert d.pdf(1e200) == 0.0
    assert np.isnan(d.pdf(np.nan))

    d_small = Rayleigh(scale=1e-200)
    assert d_small.pdf(1.0) == 0.0
    assert np.isclose(d_small.pdf(1e-200), np.exp(-0.5) / 1e-200)
    assert np.isclose(d_small.pdf(4e-199), 1.47e-146, rtol=1e-2, atol=0)

    d_tiny = Rayleigh(scale=1e-310)
    assert d_tiny.pdf(1.0) == 0.0

    d_large = Rayleigh(scale=1e200)
    assert np.isclose(d_large.pdf(1e200), np.exp(-0.5) / 1e200, atol=0)
