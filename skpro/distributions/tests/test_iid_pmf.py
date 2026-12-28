# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for pmf and log_pmf of the IID distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import norm, poisson

from skpro.distributions import IID, Normal, Poisson, ZeroInflated
from skpro.tests.test_switch import run_test_for_class

INDEX = pd.Index([1, 2, 5])
COLUMNS = pd.Index(["a", "b"])
X = np.array([[0, 1], [2, 3], [4, 7]])


@pytest.mark.skipif(
    not run_test_for_class(IID),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("mu", [2, [2, 5]])
def test_iid_pmf_discrete(mu):
    """IID of a discrete distribution, scalar or row, has pmf of the component."""
    d = IID(Poisson(mu=mu), index=INDEX, columns=COLUMNS)
    x = pd.DataFrame(X, index=INDEX, columns=COLUMNS)

    pmf = d.pmf(x)
    assert pmf.index.equals(INDEX)
    assert pmf.columns.equals(COLUMNS)
    np.testing.assert_allclose(pmf, poisson.pmf(X, mu))
    np.testing.assert_allclose(d.log_pmf(x), poisson.logpmf(X, mu))


@pytest.mark.skipif(
    not run_test_for_class(IID),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_iid_pmf_mixed():
    """IID of a mixed distribution has the point mass of the component."""
    zi = ZeroInflated(p=0.7, distribution=Normal(mu=0, sigma=1))
    d = IID(zi, index=INDEX, columns=COLUMNS)

    np.testing.assert_allclose(d.pmf(X), np.where(X == 0, 0.3, 0.0))
    # continuous part is unaffected
    expected_pdf = 0.7 * norm.pdf(X[1:])
    np.testing.assert_allclose(d.pdf(X).iloc[1:], expected_pdf)
