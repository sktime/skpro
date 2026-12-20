"""Test cases for the MultiIndex functionality of the BaseDistribution.

Uses the Normal distribution, but is intended to trigger the base layer.
"""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions.histogram import Histogram
from skpro.distributions.normal import Normal
from skpro.tests.test_switch import run_test_module_changed


@pytest.fixture
def normal_dist():
    ix = pd.MultiIndex.from_product([(1, 2), (2, 3)])
    return Normal(np.array([[1, 2], [2, 3], [4, 5], [6, 7]]), 2, index=ix)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_partial_level(normal_dist):
    result = normal_dist.loc[1]
    expected_index = pd.MultiIndex.from_tuples([(1, 2), (1, 3)])
    np.testing.assert_array_equal(result.index, expected_index)
    assert result.mean().shape == (2, 2)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_full_tuple(normal_dist):
    result = normal_dist.loc[(2, 2)]
    expected_index = pd.MultiIndex.from_tuples([(2, 2)])
    np.testing.assert_array_equal(result.index, expected_index)
    assert result.mean().shape == (1, 2)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_list_of_keys(normal_dist):
    result = normal_dist.loc[[(1, 2), (2, 3)]]
    expected_index = pd.MultiIndex.from_tuples([(1, 2), (2, 3)])
    np.testing.assert_array_equal(result.index, expected_index)
    assert result.mean().shape == (2, 2)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_iloc_single_row(normal_dist):
    result = normal_dist.iloc[0]
    expected_index = pd.MultiIndex.from_tuples([(1, 2)])
    np.testing.assert_array_equal(result.index, expected_index)
    assert result.mean().shape == (1, 2)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_iloc_multiple_rows(normal_dist):
    result = normal_dist.iloc[[0, 3]]
    expected_index = pd.MultiIndex.from_tuples([(1, 2), (2, 3)])
    np.testing.assert_array_equal(result.index, expected_index)
    assert result.mean().shape == (2, 2)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_iloc_column_slice(normal_dist):
    result = normal_dist.iloc[:, 1]
    expected_index = normal_dist.index
    assert result.mean().shape == (4, 1)
    np.testing.assert_array_equal(result.index, expected_index)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_row_col(normal_dist):
    result = normal_dist.loc[(1, 2), :]
    expected_index = pd.MultiIndex.from_tuples([(1, 2)])
    assert result.mean().shape == (1, 2)
    np.testing.assert_array_equal(result.index, expected_index)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_list_of_tuple_keys_with_columns(normal_dist):
    """A list of row label tuples plus a column key selects those rows.

    #1388: the two-key form ``loc[[("s1", 0)], ["y"]]`` was read as one
    MultiIndex row label, which raised ``KeyError``.
    """
    result = normal_dist.loc[[(1, 2)], [0]]
    expected_index = pd.MultiIndex.from_tuples([(1, 2)])
    np.testing.assert_array_equal(result.index, expected_index)
    assert result.mean().shape == (1, 1)
    assert result.mean().iloc[0, 0] == 1


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_ppf_multiindex_uses_the_generic_fallback(normal_dist):
    """``ppf`` on a MultiIndex distribution without a native ``_ppf``.

    #1388: the generic bisection fallback calls ``self.loc[[ix], [col]]``
    with a tuple, which raised ``KeyError`` on a MultiIndex.
    """
    from skpro.distributions.mixture import Mixture

    mixture = Mixture([("a", normal_dist), ("b", normal_dist)], weights=[0.5, 0.5])
    result = mixture.ppf(0.5)
    assert result.shape == normal_dist.mean().shape
    np.testing.assert_allclose(result, normal_dist.ppf(0.5), rtol=1e-3)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_missing_column_label_raises_keyerror(normal_dist):
    """Absent column labels raise KeyError instead of selecting the last column."""
    with pytest.raises(KeyError):
        normal_dist.loc[:, [99]]
    with pytest.raises(KeyError):
        normal_dist.loc[[(1, 2)], [99]]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_histogram_missing_column_label_raises_keyerror():
    """Absent Histogram column labels raise KeyError instead of using -1."""
    hist = Histogram(
        bins=[[[0, 1], [0, 1]]],
        bin_mass=[[[0.5], [0.5]]],
        index=["r0"],
        columns=["a", "b"],
    )
    with pytest.raises(KeyError):
        hist.loc[:, ["missing"]]
    result = hist.loc[:, ["a"]]
    assert list(result.columns) == ["a"]
    assert result.mean().shape == (1, 1)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_scalar_distribution_tuple_key():
    """Full-slice tuple keys on a scalar distribution return the distribution."""
    dist = Normal(0.0, 1.0)
    assert dist.loc[:, :] is dist


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("level_selector", [[2, 3], np.array([2, 3])])
def test_loc_two_level_tuple_with_level_selector(level_selector):
    """A two-level tuple with a per-level selector selects matching rows."""
    ix = pd.MultiIndex.from_product([(1, 2), (2, 3)])
    dist = Normal(np.array([[1, 2], [2, 3], [4, 5], [6, 7]]), 2, index=ix)
    result = dist.loc[(1, level_selector)]
    expected_index = pd.MultiIndex.from_tuples([(1, 2), (1, 3)])
    np.testing.assert_array_equal(result.index, expected_index)
    assert list(result.columns) == [0, 1]
    assert result.mean().shape == (2, 2)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("level_selector", [[0, 1], np.array([0, 1])])
def test_loc_tuple_with_level_selector(level_selector):
    """A tuple with per-level list or ndarray selectors selects matching rows."""
    ix = pd.MultiIndex.from_tuples([("s1", 0, "t"), ("s1", 1, "t"), ("s2", 0, "u")])
    dist = Normal(np.array([[1, 2], [2, 3], [4, 5]]), 2, index=ix)
    result = dist.loc[("s1", level_selector, "t")]
    expected_index = pd.MultiIndex.from_tuples([("s1", 0, "t"), ("s1", 1, "t")])
    np.testing.assert_array_equal(result.index, expected_index)
    assert result.mean().shape == (2, 2)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_duplicate_axis_labels():
    """Scalar .loc selections preserve all rows/columns with duplicate labels."""
    idx = pd.Index(["r", "r"])
    cols = pd.Index(["a", "a"])
    dist = Normal(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        1.0,
        index=idx,
        columns=cols,
    )
    result = dist.loc["r"]
    assert result.mean().shape == (2, 2)
    np.testing.assert_array_equal(result.index, idx)
    result = dist.loc[:, "a"]
    assert result.mean().shape == (2, 2)
    np.testing.assert_array_equal(result.columns, cols)
    with pytest.raises(KeyError):
        dist.loc["missing", :]
    with pytest.raises(KeyError):
        dist.loc[:, "missing"]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_histogram_duplicate_axis_labels():
    """Histogram scalar .loc keeps duplicate row/column labels."""
    hist = Histogram(
        bins=[[[0, 1], [0, 1]], [[0, 1], [0, 1]]],
        bin_mass=[[[0.5], [0.5]], [[0.5], [0.5]]],
        index=["r", "r"],
        columns=["a", "a"],
    )
    result = hist.loc["r"]
    assert result.mean().shape == (2, 2)
    result = hist.loc[:, "a"]
    assert result.mean().shape == (2, 2)
    with pytest.raises(KeyError):
        hist.loc["missing", :]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_loc_at_missing_scalar_labels_raise_keyerror():
    """Two-scalar .loc lookups reject absent row or column labels."""
    dist = Normal(
        np.array([[1.0, 2.0], [3.0, 4.0]]),
        1.0,
        index=pd.Index(["r", "s"]),
        columns=pd.Index(["a", "b"]),
    )
    with pytest.raises(KeyError):
        dist.loc["missing", "a"]
    with pytest.raises(KeyError):
        dist.loc["r", "missing"]
    assert dist.loc["r", "a"].mean() == pytest.approx(1.0)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("level_selector", [[0, 1], np.array([0, 1])])
def test_loc_deeper_index_partial_tuple_with_level_selector(level_selector):
    """A partial tuple with a per-level selector works on deeper MultiIndexes."""
    ix = pd.MultiIndex.from_tuples(
        [("s1", 0, "t"), ("s1", 1, "t"), ("s2", 0, "u")]
    )
    dist = Normal(
        np.array([[1.0], [2.0], [4.0]]), 2.0, index=ix, columns=["y"]
    )
    result = dist.loc[("s1", level_selector)]
    expected_index = pd.MultiIndex.from_tuples([("s1", 0, "t"), ("s1", 1, "t")])
    np.testing.assert_array_equal(result.index, expected_index)
    assert list(result.columns) == ["y"]
    assert result.mean().shape == (2, 1)
    separate = dist.loc[[("s1", 0)], ["y"]]
    expected_one = pd.MultiIndex.from_tuples([("s1", 0, "t")])
    np.testing.assert_array_equal(separate.index, expected_one)
    assert list(separate.columns) == ["y"]
    assert separate.mean().shape == (1, 1)
