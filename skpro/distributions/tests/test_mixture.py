# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for the Mixture distribution."""

__author__ = ["VividhDesign"]

import numpy as np
import pytest
from scipy.stats import norm

from skpro.distributions import Mixture, Normal
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_mixture_scalar_respects_weights():
    """Scalar mixture moments, pdf and cdf must use the mixture weights."""
    w = [0.9, 0.1]
    m = Mixture([Normal(mu=0, sigma=1), Normal(mu=10, sigma=1)], weights=w)

    assert m.ndim == 0
    # mean = sum w_i mu_i; var = sum w_i (sigma_i^2 + mu_i^2) - mean^2
    np.testing.assert_allclose(m.mean(), 1.0)
    np.testing.assert_allclose(m.var(), 0.9 * 1 + 0.1 * 101 - 1.0)

    x = 5.0
    np.testing.assert_allclose(m.cdf(x), w[0] * norm.cdf(x) + w[1] * norm.cdf(x - 10))
    np.testing.assert_allclose(m.pdf(x), w[0] * norm.pdf(x) + w[1] * norm.pdf(x - 10))


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_mixture_iat_matches_array_entry():
    """A scalar entry from iat must agree with the corresponding array entry."""
    n1 = Normal(mu=[[0.0, 1.0], [2.0, 3.0]], sigma=1)
    n2 = Normal(mu=[[10.0, 11.0], [12.0, 13.0]], sigma=2)
    m = Mixture([n1, n2], weights=[0.7, 0.3])

    x = np.full((2, 2), 4.0)
    s = m.iat[1, 0]
    np.testing.assert_allclose(s.mean(), m.mean().iloc[1, 0])
    np.testing.assert_allclose(s.var(), m.var().iloc[1, 0])
    np.testing.assert_allclose(s.cdf(4.0), m.cdf(x).iloc[1, 0])
    np.testing.assert_allclose(s.pdf(4.0), m.pdf(x).iloc[1, 0])


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_mixture_array_keeps_column_order():
    """Array mixture methods must return the columns of self, in the same order.

    The weighted average was computed by a groupby over column labels,
    which sorted the columns, e.g., ["b", "a"] came back as ["a", "b"].
    """
    import pandas as pd

    cols = pd.Index(["b", "a"])
    n1 = Normal(
        mu=[[0.0, 100.0], [1.0, 101.0]], sigma=[[1.0, 2.0], [1.5, 2.5]], columns=cols
    )
    n2 = Normal(
        mu=[[2.0, 104.0], [3.0, 105.0]], sigma=[[3.0, 4.0], [3.5, 4.5]], columns=cols
    )
    w = [0.25, 0.75]
    m = Mixture([n1, n2], weights=w)

    mu1, mu2 = n1.mean().to_numpy(), n2.mean().to_numpy()
    v1, v2 = n1.var().to_numpy(), n2.var().to_numpy()
    mean_exp = w[0] * mu1 + w[1] * mu2
    var_exp = w[0] * (v1 + mu1**2) + w[1] * (v2 + mu2**2) - mean_exp**2

    x = pd.DataFrame([[0.5, 101.0], [2.0, 103.0]], columns=cols)
    pdf_exp = w[0] * n1.pdf(x).to_numpy() + w[1] * n2.pdf(x).to_numpy()
    cdf_exp = w[0] * n1.cdf(x).to_numpy() + w[1] * n2.cdf(x).to_numpy()

    for res, exp in [
        (m.mean(), mean_exp),
        (m.var(), var_exp),
        (m.pdf(x), pdf_exp),
        (m.cdf(x), cdf_exp),
        (m.log_pdf(x), np.log(pdf_exp)),
    ]:
        assert isinstance(res, pd.DataFrame)
        assert list(res.columns) == ["b", "a"]
        np.testing.assert_allclose(res.to_numpy(), exp)


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_mixture_array_propagates_nan_like_scalar():
    """An undefined component mean makes the mixture mean undefined.

    For array distributions, nan in a component was treated as 0 in the weighted
    sum, so a mixture of Cauchy and Normal(10, 1) had mean 5 instead of nan,
    unlike the scalar case.
    """
    from skpro.distributions import Cauchy

    m_arr = Mixture(
        [Cauchy(mu=[[0.0]], scale=1.0), Normal(mu=[[10.0]], sigma=1.0)],
    )
    m_scalar = Mixture([Cauchy(mu=0.0, scale=1.0), Normal(mu=10.0, sigma=1.0)])

    assert np.isnan(m_scalar.mean())
    assert np.isnan(m_arr.mean().iloc[0, 0])

    # one component with infinite variance, so the mixture variance is infinite
    assert np.isposinf(m_scalar.var())
    assert np.isposinf(m_arr.var().iloc[0, 0])


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_mixture_array_components_with_different_label_order():
    """Components with index or columns of self in another order are aligned.

    The weighted average is computed by position, so a component with
    columns ["b", "a"] in a mixture with columns ["a", "b"] was averaged
    with the wrong entries, e.g., mean [52, 51] instead of [1, 102].
    """
    import pandas as pd

    idx = pd.Index([0, 1])
    cols = pd.Index(["a", "b"])
    n1 = Normal(
        mu=[[0.0, 100.0], [1.0, 101.0]],
        sigma=[[1.0, 2.0], [1.5, 2.5]],
        index=idx,
        columns=cols,
    )
    # same entries as n1 labels, but rows and columns in another order
    n2 = Normal(
        mu=[[105.0, 3.0], [104.0, 2.0]],
        sigma=[[4.5, 3.5], [4.0, 3.0]],
        index=pd.Index([1, 0]),
        columns=pd.Index(["b", "a"]),
    )
    w = [0.25, 0.75]
    m = Mixture([n1, n2], weights=w)

    # expected values, computed label-wise in the order of self
    def _al(df):
        return df.loc[idx, cols].to_numpy()

    mu1, mu2 = _al(n1.mean()), _al(n2.mean())
    v1, v2 = _al(n1.var()), _al(n2.var())
    mean_exp = w[0] * mu1 + w[1] * mu2
    var_exp = w[0] * (v1 + mu1**2) + w[1] * (v2 + mu2**2) - mean_exp**2
    np.testing.assert_allclose(mean_exp, [[1.5, 103.0], [2.5, 104.0]])

    x = pd.DataFrame([[0.5, 101.0], [2.0, 103.0]], index=idx, columns=cols)
    pdf_exp = w[0] * _al(n1.pdf(x)) + w[1] * _al(n2.pdf(x))
    cdf_exp = w[0] * _al(n1.cdf(x)) + w[1] * _al(n2.cdf(x))

    for res, exp in [
        (m.mean(), mean_exp),
        (m.var(), var_exp),
        (m.pdf(x), pdf_exp),
        (m.cdf(x), cdf_exp),
        (m.log_pdf(x), np.log(pdf_exp)),
        (m.pdf(x.to_numpy()), pdf_exp),
        (m.cdf(x.to_numpy()), cdf_exp),
    ]:
        assert list(res.index) == list(idx)
        assert list(res.columns) == list(cols)
        np.testing.assert_allclose(res.to_numpy(), exp)

    # subsetting by label selects the same entry in every component
    np.testing.assert_allclose(m.loc[1, "b"].mean(), mean_exp[1, 1])
    np.testing.assert_allclose(m.iat[0, 1].var(), var_exp[0, 1])
    x_sub = x.loc[[1], ["b"]]
    np.testing.assert_allclose(m.cdf(x_sub).to_numpy(), cdf_exp[[1]][:, [1]])


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_mixture_duplicate_columns_stay_positional():
    """With duplicate column labels in self, components are combined by position.

    Aligning by label would map both columns ["a", "a"] of self to column "a"
    of a component with columns ["a", "b"], and drop its column "b".
    """
    n1 = Normal(mu=[[0.0, 100.0]], sigma=1, columns=["a", "a"])
    n2 = Normal(mu=[[2.0, 104.0]], sigma=1, columns=["a", "b"])
    m = Mixture([n1, n2])

    np.testing.assert_allclose(m.mean().to_numpy(), [[1.0, 102.0]])


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_mixture_iloc_keeps_indep_flags():
    """Subsetting or aligning a Mixture keeps its indep_rows and indep_cols.

    A nested Mixture with columns in another order is aligned via iloc,
    which rebuilt it with indep_rows=indep_cols=True, changing how it samples.
    """
    from skpro.distributions import Delta

    d1 = Delta(c=[[0.0, 0.0]], columns=["b", "a"])
    d2 = Delta(c=[[10.0, 10.0]], columns=["b", "a"])
    inner = Mixture([d1, d2], indep_rows=False, indep_cols=False)

    sub = inner.iloc[:, [1, 0]]
    assert sub.get_params()["indep_rows"] is False
    assert sub.get_params()["indep_cols"] is False

    # blocked sampling picks a component per draw, so the draws vary,
    # with probability 1 - 2 ** -199
    outer = Mixture([inner], columns=["a", "b"])
    spl = outer.sample(200)
    assert spl["a"].nunique() == 2
    assert (spl["a"] == spl["b"]).all()


def _mixture_label_cases():
    """Mixtures whose components have labels of self in another order."""
    import pandas as pd

    reordered = Mixture(
        [
            Normal(
                mu=[[0.0, 100.0], [1.0, 101.0]],
                sigma=[[1.0, 2.0], [1.5, 2.5]],
                index=pd.Index([0, 1]),
                columns=pd.Index(["a", "b"]),
            ),
            Normal(
                mu=[[105.0, 3.0], [104.0, 2.0]],
                sigma=[[4.5, 3.5], [4.0, 3.0]],
                index=pd.Index([1, 0]),
                columns=pd.Index(["b", "a"]),
            ),
        ],
        weights=[0.25, 0.75],
    )
    duplicate = Mixture(
        [
            Normal(mu=[[0.0, 100.0]], sigma=1.0, columns=["a", "a"]),
            Normal(mu=[[2.0, 104.0]], sigma=2.0, columns=["a", "b"]),
        ]
    )
    duplicate_subset_unique = Mixture(
        [
            Normal(mu=[[0.0, 10.0, 20.0]], sigma=1.0, columns=["a", "a", "b"]),
            Normal(mu=[[100.0, 200.0, 300.0]], sigma=2.0, columns=["b", "c", "a"]),
        ]
    )
    inner = Mixture(
        [
            Normal(mu=[[10.0, 0.0], [11.0, 1.0]], sigma=1.0, columns=["b", "a"]),
            Normal(mu=[[20.0, 5.0], [21.0, 6.0]], sigma=2.0, columns=["b", "a"]),
        ],
        weights=[0.4, 0.6],
    )
    nested = Mixture(
        [
            Normal(mu=[[50.0, 60.0], [51.0, 61.0]], sigma=3.0, columns=["a", "b"]),
            inner,
        ]
    )
    return [reordered, duplicate, duplicate_subset_unique, nested]


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize(
    "case",
    range(len(_mixture_label_cases())),
    ids=["reordered", "duplicate", "duplicate_subset_unique", "nested"],
)
def test_mixture_iloc_commutes_with_methods(case):
    """Subsetting a mixture selects the same entries as subsetting its results.

    For any rows and columns, m.iloc[rows, cols].method() must equal
    m.method().iloc[rows, cols]. Rebuilding the subset realigned components
    whose labels became unique in the subset, e.g., columns ["a", "a", "b"]
    and ["b", "c", "a"], subset to columns 0 and 2.
    """
    m = _mixture_label_cases()[case]
    n_rows, n_cols = m.shape
    x = np.arange(n_rows * n_cols, dtype=float).reshape(n_rows, n_cols) * 7.0 - 3.0

    all_rows = list(range(n_rows))
    row_sels = [all_rows, all_rows[::-1], [n_rows - 1]]
    col_sels = [[j] for j in range(n_cols)]
    col_sels += [list(range(n_cols))[::-1], [0, n_cols - 1]]

    full = {
        "mean": m.mean().to_numpy(),
        "var": m.var().to_numpy(),
        "pdf": m.pdf(x).to_numpy(),
        "cdf": m.cdf(x).to_numpy(),
    }
    for rows in row_sels:
        for cols in col_sels:
            sub = m.iloc[rows, cols]
            x_sub = x[np.ix_(rows, cols)]
            res = {
                "mean": sub.mean(),
                "var": sub.var(),
                "pdf": sub.pdf(x_sub),
                "cdf": sub.cdf(x_sub),
            }
            for method, val in res.items():
                np.testing.assert_allclose(
                    val.to_numpy(),
                    full[method][np.ix_(rows, cols)],
                    err_msg=f"{method}, rows={rows}, cols={cols}",
                )
            assert list(sub.columns) == list(m.columns[cols])
            assert list(sub.index) == list(m.index[rows])
