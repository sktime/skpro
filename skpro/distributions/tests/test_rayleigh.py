import numpy as np
from skpro.distributions import Rayleigh


def test_rayleigh_pdf_overflow_and_inf():
    """Ensure Rayleigh.pdf returns 0.0 (not nan/-0.0) at inf, negative, and tiny scale."""
    d = Rayleigh(scale=1.0)
    assert d.pdf(-1.0) == 0.0
    assert not np.signbit(float(d.pdf(-1.0)))
    assert d.pdf(np.inf) == 0.0
    assert d.pdf(1e200) == 0.0

    d_small = Rayleigh(scale=1e-200)
    assert d_small.pdf(1.0) == 0.0
    assert np.isnan(d.pdf(np.nan))
