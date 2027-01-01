"""Tests for the Pareto distribution."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

from decimal import Decimal

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.stats import pareto

from skpro.distributions.pareto import Pareto


@pytest.mark.parametrize(
    "scale, alpha, x",
    [(2, 3, 4), (2.0, 1.5, -1.0), (2.0, 2000.0, 2.001)],
)
def test_pareto_pdf_scalar(scale, alpha, x):
    """Density stays finite at valid inputs and zero below the support."""
    distribution = Pareto(scale=scale, alpha=alpha)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = distribution.pdf(x)

    assert_allclose(result, pareto.pdf(x, alpha, scale=scale))


def test_pareto_pdf_array_integer_inputs():
    """Integer parameters and a DataFrame of integer inputs work together."""
    scale = [[2, 3, 4]]
    alpha = 3
    index, columns = pd.Index(["row"]), pd.Index(["a", "b", "c"])
    data = pd.DataFrame([[2, 4, 5]], index=index, columns=columns)
    distribution = Pareto(scale=scale, alpha=alpha, index=index, columns=columns)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        result = distribution.pdf(data)

    expected = pd.DataFrame(
        pareto.pdf(data, alpha, scale=scale), index=index, columns=columns
    )
    pd.testing.assert_frame_equal(result, expected)


def test_pareto_pdf_below_tiny_scale():
    """An out-of-support point has zero density even for tiny scales."""
    distribution = Pareto(scale=1e-310, alpha=1.0)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert distribution.pdf(-1.0) == 0.0


@pytest.mark.parametrize(
    "scale, alpha, x", [(1e-320, 0.04, 2e-310), (1e-300, 0.01, 1e300)]
)
def test_pareto_pdf_extreme_intermediate_values(scale, alpha, x):
    """The density remains representable when intermediate ratios do not."""
    expected = (
        Decimal(alpha) / Decimal(x) * (Decimal(scale) / Decimal(x)) ** Decimal(alpha)
    )
    distribution = Pareto(scale=scale, alpha=alpha)

    with np.errstate(over="raise", invalid="raise", divide="raise"):
        assert_allclose(distribution.pdf(x), float(expected), rtol=1e-12, atol=0)
        assert_allclose(distribution.log_pdf(x), float(expected.ln()), rtol=1e-12)
