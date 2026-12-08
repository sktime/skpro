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


def _make_component(kind, index, columns, mu):
    """Component of type ``kind`` with entries ``mu``, used in label tests."""
    import pandas as pd

    from skpro.distributions import Delta, Empirical

    if kind == "Normal":
        return Normal(mu=mu, sigma=mu / 20 + 1, index=index, columns=columns)
    if kind == "Delta":
        return Delta(c=mu, index=index, columns=columns)
    if kind == "Empirical":
        spl = [pd.DataFrame(mu * f, index=index, columns=columns) for f in [0.9, 1.1]]
        return Empirical(pd.concat(spl, keys=range(2)))
    # nested Mixture
    n1 = Normal(mu=mu, sigma=1.0, index=index, columns=columns)
    n2 = Normal(mu=mu + 2, sigma=2.0, index=index, columns=columns)
    return Mixture([n1, n2])


@pytest.mark.skipif(
    not run_test_for_class(Mixture),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("kind", ["Normal", "Empirical", "Delta", "Mixture"])
@pytest.mark.parametrize("labels", ["same", "reordered", "mismatched", "duplicate"])
def test_mixture_methods_and_subsets_by_label_situation(kind, labels):
    """Mixture results, and results of its subsets, use the right component entries.

    The second component has the labels of self ("same"), the labels of self
    in another order ("reordered", combined by label), other labels
    ("mismatched", combined by position), or self has duplicate labels
    ("duplicate", combined by position).

    For ``iloc`` with integer lists, a single row and ``iat``, the subset must
    give the subset of the full results.
    Not covered: slices and boolean masks, which ``BaseDistribution.iloc``
    does not support, and subsets of mixtures with duplicate labels whose
    labels become unique and reordered in the subset.
    """
    import pandas as pd

    idx, cols = pd.Index([0, 1, 2]), pd.Index(["a", "b", "c"])
    mu1 = np.arange(9.0).reshape(3, 3)
    mu2 = np.arange(1.0, 10.0).reshape(3, 3) * 10

    cols1 = pd.Index(["a", "a", "b"]) if labels == "duplicate" else cols
    if labels == "reordered":
        idx2, cols2 = pd.Index([2, 0, 1]), pd.Index(["c", "a", "b"])
    elif labels == "mismatched":
        idx2, cols2 = pd.Index([10, 11, 12]), pd.Index(["x", "y", "z"])
    else:
        idx2, cols2 = idx, cols

    c1 = Normal(mu=mu1, sigma=1.0, index=idx, columns=cols1)
    c2 = _make_component(kind, idx2, cols2, mu2)
    w = [0.25, 0.75]
    m = Mixture([("c1", c1), ("c2", c2)], weights=w)

    # entries of c2 used for the entries of m, in the order of m
    def _al(arr):
        if labels != "reordered":
            return np.asarray(arr)
        df = pd.DataFrame(np.asarray(arr), index=idx2, columns=cols2)
        return df.loc[idx, cols].to_numpy()

    x = np.arange(9.0).reshape(3, 3) * 9 + 2
    # x at the entries of c2, in the order of c2
    x2 = x
    if labels == "reordered":
        x2 = pd.DataFrame(x, index=idx, columns=cols).loc[idx2, cols2].to_numpy()

    m1, m2 = np.asarray(c1.mean()), _al(c2.mean())
    v1, v2 = np.asarray(c1.var()), _al(c2.var())
    mean_exp = w[0] * m1 + w[1] * m2
    exp = {
        "mean": mean_exp,
        "var": w[0] * (v1 + m1**2) + w[1] * (v2 + m2**2) - mean_exp**2,
        "cdf": w[0] * np.asarray(c1.cdf(x)) + w[1] * _al(c2.cdf(x2)),
    }
    if kind in ["Normal", "Mixture"]:
        exp["pdf"] = w[0] * np.asarray(c1.pdf(x)) + w[1] * _al(c2.pdf(x2))

    def _call(d, method, x_):
        if method in ["mean", "var"]:
            return np.asarray(getattr(d, method)(), dtype=float)
        return np.asarray(getattr(d, method)(x_), dtype=float)

    for method, val in exp.items():
        np.testing.assert_allclose(_call(m, method, x), val, err_msg=method)

    selectors = [([2, 0], None), (None, [2, 0]), ([1, 2], [2, 0]), (None, [0, 1])]
    selectors += [(None, [0, 2]), (1, None)]
    for rows, cols_sel in selectors:
        r = np.atleast_1d(np.arange(3)[rows] if rows is not None else np.arange(3))
        c = np.atleast_1d(
            np.arange(3)[cols_sel] if cols_sel is not None else np.arange(3)
        )
        if cols_sel is None:
            sub = m.iloc[rows]
        elif rows is None:
            sub = m.iloc[:, cols_sel]
        else:
            sub = m.iloc[rows, cols_sel]
        x_sub = x[np.ix_(r, c)]
        for method, val in exp.items():
            np.testing.assert_allclose(
                _call(sub, method, x_sub),
                val[np.ix_(r, c)],
                err_msg=f"{method}, rows={rows}, cols={cols_sel}",
            )
        # DataFrame x, matched to the subset by label
        if sub.columns.is_unique:
            x_df = pd.DataFrame(x_sub, index=sub.index, columns=sub.columns)
            np.testing.assert_allclose(
                sub.cdf(x_df).to_numpy(), exp["cdf"][np.ix_(r, c)]
            )

    s = m.iat[1, 2]
    for method, val in exp.items():
        np.testing.assert_allclose(_call(s, method, x[1, 2]), val[1, 2], err_msg=method)
