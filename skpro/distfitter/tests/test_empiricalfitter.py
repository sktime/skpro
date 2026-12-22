# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for EmpiricalFitter."""

import numpy as np
import pandas as pd
import pytest

from skpro.distfitter import EmpiricalFitter
from skpro.distributions.empirical import Empirical


@pytest.mark.parametrize("skip_init_sorted", [False, True])
def test_empirical_fitter_returns_empirical_distribution(skip_init_sorted):
    """Test EmpiricalFitter wraps sample in Empirical with matching moments."""
    values = np.array([1.0, 2.0, 3.0, 4.0, 5.0])
    X = pd.DataFrame(values)

    fitter = EmpiricalFitter(skip_init_sorted=skip_init_sorted)
    fitted = fitter.fit(X)
    assert fitted is fitter

    dist = fitter.proba()
    assert isinstance(dist, Empirical)
    assert np.isclose(dist.mean(), np.mean(values))
    assert np.isclose(dist.var(), np.var(values, ddof=0))
