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


@pytest.mark.parametrize(
    "bins, mass",
    [([0, 1.00006], [1.0]), ([0, 0.5, 1.00006], [0.5, 0.5])],
    ids=["one-bin", "two-bins"],
)
def test_histogram_ppf_does_not_decrease_at_upper_edge(bins, mass):
    """Rounding an interior quantile must not put it above the upper edge."""
    index = pd.Index(["row"])
    columns = pd.Index(["column"])
    hist = Histogram(bins=[[bins]], bin_mass=[[mass]], index=index, columns=columns)
    near_upper = pd.DataFrame([[0.999999]], index=index, columns=columns)
    upper = pd.DataFrame([[1.0]], index=index, columns=columns)

    actual_upper = hist.ppf(upper).iat[0, 0]
    assert actual_upper == bins[-1]
    assert hist.ppf(near_upper).iat[0, 0] <= actual_upper


def test_histogram_scalar_ppf_near_one_with_cumulative_rounding():
    bins = list(range(12))
    bin_mass = [0.09] * 10 + [0.10000000000000003]
    hist = Histogram(bins=bins, bin_mass=bin_mass)

    with np.errstate(divide="raise"):
        q_upper = hist.ppf(1.0)
        q_near = hist.ppf(np.nextafter(1.0, 0.0))

    assert q_upper == bins[-1]
    assert q_near <= q_upper
