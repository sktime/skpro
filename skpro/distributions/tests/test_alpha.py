# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Unit tests for the Alpha distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import alpha as sp_alpha

from skpro.distributions import Alpha


@pytest.mark.parametrize("a", [1.5, 2.5, 4.0])
def test_alpha_scalar_matches_scipy(a):
    """Scalar Alpha pdf, log_pdf, cdf, and ppf match scipy.stats.alpha."""
    dist = Alpha(a=a)
    xs = [0.2, 0.5, 1.0, 2.0]
    ps = [0.1, 0.5, 0.9]
    for x in xs:
        assert np.isclose(dist.pdf(x), sp_alpha.pdf(x, a), rtol=1e-12)
        assert np.isclose(dist.log_pdf(x), sp_alpha.logpdf(x, a), rtol=1e-12)
        assert np.isclose(dist.cdf(x), sp_alpha.cdf(x, a), rtol=1e-12)
    for p in ps:
        assert np.isclose(dist.ppf(p), sp_alpha.ppf(p, a), rtol=1e-12)


def test_alpha_array_shapes_and_indices():
    """Array-valued Alpha preserves index/columns and broadcasts."""
    idx = pd.Index([10, 20])
    cols = pd.Index(["a", "b"])
    dist = Alpha(a=[[2.0, 3.0], [4.0, 5.0]], index=idx, columns=cols)
    cdf = dist.cdf(pd.DataFrame([[0.5, 1.0], [1.5, 2.0]], index=idx, columns=cols))
    assert cdf.index.equals(idx)
    assert cdf.columns.equals(cols)
    assert np.all((cdf.to_numpy() >= 0.0) & (cdf.to_numpy() <= 1.0))
