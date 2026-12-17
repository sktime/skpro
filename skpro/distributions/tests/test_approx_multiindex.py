"""Tests for Monte Carlo default methods of distributions with pd.MultiIndex rows."""

import numpy as np
import pandas as pd
import pytest

from skpro.distributions import Normal
from skpro.tests.test_switch import run_test_module_changed


def _normal(index):
    columns = pd.Index(["x", "y"])
    mu = np.arange(12.0).reshape(6, 2)
    return Normal(mu=mu, sigma=1.0, index=index, columns=columns)


INDICES = [
    pd.RangeIndex(6),
    pd.MultiIndex.from_product([["a", "b"], [0, 1, 2]], names=["g", "t"]),
    pd.MultiIndex.from_product([["a"], ["b", "c"], [0, 1, 2]]),
    # categorical level with an unused category "c", see observed=True in groupby
    pd.MultiIndex.from_arrays(
        [
            pd.Categorical(list("aaabbb"), categories=["a", "b", "c"]),
            [0, 1, 2, 0, 1, 2],
        ]
    ),
]
IDS = ["range", "multi2", "multi3", "multi_categorical"]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("index", INDICES, ids=IDS)
def test_pdfnorm_default_multiindex(index):
    """Test that the Monte Carlo default of pdfnorm respects row pd.MultiIndex."""
    d = _normal(index)
    res = d.pdfnorm(a=2)

    assert isinstance(res, pd.DataFrame)
    assert res.shape == (6, 2)
    assert res.index.equals(index)
    assert res.columns.equals(d.columns)
    # exact value for Normal(sigma=1) is 1 / (2 * sqrt(pi)), approx 0.282
    np.testing.assert_allclose(res.values, 1 / (2 * np.sqrt(np.pi)), atol=0.05)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.filterwarnings("ignore::UserWarning")
@pytest.mark.parametrize("index", INDICES, ids=IDS)
def test_energy_default_multiindex(index):
    """Test that the Monte Carlo default of energy respects row pd.MultiIndex."""
    d = _normal(index)
    res = d._energy_default()
    exact = d.energy()

    assert isinstance(res, pd.DataFrame)
    assert res.shape == (6, 1)
    assert res.index.equals(index)
    assert not res.isna().any().any()
    np.testing.assert_allclose(res.values, exact.values, rtol=0.15)


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.filterwarnings("ignore::UserWarning")
def test_mc_defaults_keep_rows_with_missing_index_label():
    """Test that rows with a missing (NaN) index label are not dropped."""
    index = pd.MultiIndex.from_arrays(
        [["a", "a", "a", "b", "b", "b"], [0.0, 1.0, np.nan, 0.0, 1.0, 2.0]]
    )
    d = _normal(index)

    res_pdfnorm = d.pdfnorm(a=2)
    res_energy = d._energy_default()

    for res in [res_pdfnorm, res_energy]:
        assert len(res) == 6
        # compare via to_frame, since MultiIndex.equals treats NaN labels as unequal
        assert res.index.to_frame(index=False).equals(index.to_frame(index=False))
        assert not res.isna().any().any()
