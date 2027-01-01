"""Numerical regression tests for the logistic distribution."""

import numpy as np
import pandas as pd
import pytest
from scipy.stats import logistic as scipy_logistic

from skpro.distributions import Logistic


@pytest.mark.parametrize("x", [-np.inf, -800.0, -400.0, 0.0, 400.0, np.inf])
def test_logistic_pdf_matches_scipy_in_tails(x):
    """The PDF should not overflow when its final value is representable."""
    distribution = Logistic(mu=0, scale=1)
    np.testing.assert_allclose(
        distribution.pdf(x), scipy_logistic.pdf(x), rtol=1e-12, atol=0
    )
    np.testing.assert_allclose(
        distribution.log_pdf(x), scipy_logistic.logpdf(x), rtol=1e-12, atol=0
    )


def test_logistic_pdf_preserves_labels_for_broadcast_inputs():
    """The stable expression should support different location and scale values."""
    loc = np.array([[1.0, 3.0], [0.0, -3.0]])
    scale = np.array([1.0, 2.0])
    index, columns = ["first", "second"], ["left", "right"]
    x = pd.DataFrame(
        loc + scale * [[-400.0, 0.0], [400.0, -800.0]], index=index, columns=columns
    )
    distribution = Logistic(mu=loc, scale=scale, index=index, columns=columns)
    actual = distribution.pdf(x)
    expected = scipy_logistic.pdf(x.to_numpy(), loc=loc, scale=scale)
    pd.testing.assert_index_equal(actual.index, x.index)
    pd.testing.assert_index_equal(actual.columns, x.columns)
    np.testing.assert_allclose(actual.to_numpy(), expected, rtol=1e-12, atol=0)
