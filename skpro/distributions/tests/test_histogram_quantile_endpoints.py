"""Tests for Histogram quantile endpoints."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest

from skpro.distributions.histogram import Histogram


@pytest.mark.parametrize("array", [False, True], ids=["scalar", "dataframe"])
def test_histogram_ppf_one_returns_last_edge(array):
    """The upper quantile is the last edge even when cumulative mass rounds down."""
    bins = list(range(11))
    mass = [0.1] * 10

    with np.errstate(divide="raise"):
        if array:
            index = pd.Index(["row"])
            columns = pd.Index(["column"])
            hist = Histogram(
                bins=[[bins]], bin_mass=[[mass]], index=index, columns=columns
            )
            probability = pd.DataFrame([[1.0]], index=index, columns=columns)
            actual = hist.ppf(probability).iat[0, 0]
        else:
            hist = Histogram(bins=bins, bin_mass=mass)
            actual = hist.ppf(1.0)

    assert actual == bins[-1]
