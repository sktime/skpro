# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Mixture distribution."""

import numpy as np
import pandas as pd
from skbase.base import BaseMetaObject

from skpro.distributions.base import BaseDistribution
from skpro.distributions.base._base import is_scalar_notnone


class Mixture(BaseMetaObject, BaseDistribution):
    """Mixture of distributions.

    Parameters
    ----------
    distributions : list of tuples (str, BaseDistribution) or BaseDistribution
        list of mixture components
    weights : list of float, optional, default = None
        list of mixture weights, will be normalized to sum to 1
        if not provided, uniform mixture is assumed
    indep_rows : bool, optional, default = True
        if True, rows are sampled independently from the mixture components.
        If False, the same component is used for all rows.
        Relevant only in ``sample`` method and non-marginal outputs.
    indep_cols : bool, optional, default = True
        if True, columns are sampled independently from the mixture components.
        If False, the same component is used for all columns.
        Relevant only in ``sample`` method and non-marginal outputs.
    index : pd.Index, optional, default = inferred from component distributions
    columns : pd.Index, optional, default = inferred from component distributions

    Examples
    --------
    >>> from skpro.distributions.mixture import Mixture
    >>> from skpro.distributions.normal import Normal

    >>> n1 = Normal(mu=[[0, 1], [2, 3], [4, 5]], sigma=1)
    >>> n2 = Normal(mu=3, sigma=2, index=n1.index, columns=n1.columns)
    >>> m = Mixture(distributions=[("n1", n1), ("n2", n2)], weights=[0.3, 0.7])
    >>> mixture_sample = m.sample(n_samples=10)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["fkiraly"],
        # estimator tags
        # --------------
        "capabilities:approx": ["pdfnorm", "energy", "ppf"],
        "capabilities:exact": ["mean", "var", "pdf", "log_pdf", "cdf"],
        "distr:measuretype": "mixed",
        "distr:paramtype": "composite",
        "named_object_parameters": "_distributions",
    }

    def __init__(
        self,
        distributions,
        weights=None,
        indep_rows=True,
        indep_cols=True,
        index=None,
        columns=None,
    ):
        self.distributions = distributions
        self.weights = weights
        self.indep_rows = indep_rows
        self.indep_cols = indep_cols

        self._distributions = self._coerce_to_named_object_tuples(distributions)
        n_dists = len(self._distributions)

        if weights is None:
            self._weights = np.ones(n_dists) / n_dists
        else:
            self._weights = np.array(weights) / np.sum(weights)

        if index is None:
            index = self._distributions[0][1].index

        if columns is None:
            columns = self._distributions[0][1].columns

        super().__init__(index=index, columns=columns)

    def _aligned_distributions(self):
        """Return the components, with index and columns in the order of self.

        Components may have the same index or columns as self, in a different
        order. Methods of the mixture combine the components by position,
        so each such component is reordered to the index and columns of self.
        Components whose labels are not a reordering of the labels of self
        are returned as they are.
        """
        dists = self._distributions
        if self.ndim == 0:
            return dists

        def _indexer(labels, target):
            if labels.equals(target) or len(labels) != len(target):
                return None
            if not labels.is_unique or not target.is_unique:
                return None
            ix = labels.get_indexer(target)
            if (ix < 0).any():
                return None
            return ix

        aligned = []
        for name, d in dists:
            if d.ndim > 0:
                row_ix = _indexer(d.index, self.index)
                col_ix = _indexer(d.columns, self.columns)
                if row_ix is not None or col_ix is not None:
                    if row_ix is None:
                        row_ix = np.arange(len(d.index))
                    if col_ix is None:
                        col_ix = np.arange(len(d.columns))
                    d = d.iloc[row_ix, col_ix]
            aligned.append((name, d))
        return aligned

    def _iloc(self, rowidx=None, colidx=None):
        if is_scalar_notnone(rowidx) and is_scalar_notnone(colidx):
            return self._iat(rowidx, colidx)
        if is_scalar_notnone(rowidx):
            rowidx = pd.Index([rowidx])
        if is_scalar_notnone(colidx):
            colidx = pd.Index([colidx])

        weights = self.weights

        index_subset = self.index if rowidx is None else self.index.take(rowidx)
        columns_subset = self.columns if colidx is None else self.columns.take(colidx)

        # subset the components as used by self, i.e., aligned to self,
        # then give them the labels of the subset. Otherwise, the subset
        # could align them differently, e.g., if its labels became unique.
        dists_subset = [
            (name, _relabel(d.iloc[rowidx, colidx], index_subset, columns_subset))
            for name, d in self._aligned_distributions()
        ]

        return Mixture(
            distributions=dists_subset,
            weights=weights,
            indep_rows=self.indep_rows,
            indep_cols=self.indep_cols,
            index=index_subset,
            columns=columns_subset,
        )

    def _iat(self, rowidx=None, colidx=None):
        dists = self._aligned_distributions()
        weights = self.weights

        dists_subset = [(x[0], x[1].iat[rowidx, colidx]) for x in dists]

        return Mixture(distributions=dists_subset, weights=weights)

    def _mean(self):
        r"""Return expected value of the distribution.

        Let :math:`X` be a random variable with the distribution of `self`.
        Returns the expectation :math:`\mathbb{E}[X]`

        Returns
        -------
        pd.DataFrame with same rows, columns as `self`
        expected value of distribution (entry-wise)
        """
        return self._average("mean")

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        Let :math:`X` be a random variable with the distribution of `self`.
        Returns :math:`\mathbb{V}[X] = \mathbb{E}\left(X - \mathbb{E}[X]\right)^2`

        Returns
        -------
        pd.DataFrame with same rows, columns as `self`
        variance of distribution (entry-wise)
        """
        weights = self._weights
        var_mean = self._average("var")
        mixture_mean = self._average("mean")

        means = [d.mean() for _, d in self._aligned_distributions()]
        mean_var = [(m - mixture_mean) ** 2 for m in means]

        if self.ndim > 0:
            var_mean_var = self._average_df(mean_var, weights=weights)
        else:
            var_mean_var = np.average(mean_var, weights=weights)

        # if a component has infinite variance, so has the mixture,
        # even if the mean, hence var_mean_var, is undefined
        return np.where(np.isposinf(var_mean), np.inf, var_mean + var_mean_var)

    def _average(self, method, x=None, weights=None):
        """Average a method over the mixture components."""
        if x is None:
            args = ()
        else:
            args = (x,)

        vals = [getattr(d, method)(*args) for _, d in self._aligned_distributions()]

        if weights is None:
            weights = self._weights

        if self.ndim > 0:
            return self._average_df(vals, weights=weights)
        else:
            return np.average(vals, weights=weights)

    def _average_df(self, df_list, weights=None):
        """Average a list of `pd.DataFrame` objects, with weights."""
        if weights is None and hasattr(self, "_weights"):
            weights = self._weights
        elif weights is None:
            weights = np.ones(len(df_list)) / len(df_list)

        # weighted sum by position, entries of the components refer to the
        # same entries of self, see _aligned_distributions.
        # Returns a numpy array, the public methods add index and columns of self.
        # A label based sum, e.g., via groupby, would sort the columns,
        # and would treat nan in a component as 0.
        arr_weighted = [
            np.asarray(df, dtype=float) * w for df, w in zip(df_list, weights)
        ]
        return np.sum(arr_weighted, axis=0)

    def _pdf(self, x):
        """Probability density function."""
        return self._average("pdf", x)

    def _cdf(self, x):
        """Cumulative distribution function."""
        return self._average("cdf", x)

    def _sample(self, n_samples=None):
        """Sample from the distribution.

        Parameters
        ----------
        n_samples : int, optional, default = None
            number of samples to draw from the distribution

        Returns
        -------
        pd.DataFrame
            samples from the distribution

            * if ``n_samples`` is ``None``:
            returns a sample that contains a single sample from ``self``,
            in ``pd.DataFrame`` mtype format convention, with ``index`` and ``columns``
            as ``self``
            * if n_samples is ``int``:
            returns a ``pd.DataFrame`` that contains ``n_samples`` i.i.d.
            samples from ``self``, in ``pd-multiindex`` mtype format convention,
            with same ``columns`` as ``self``, and row ``MultiIndex`` that is product
            of ``RangeIndex(n_samples)`` and ``self.index``
        """
        indep_rows = self.indep_rows
        indep_cols = self.indep_cols

        if n_samples is None:
            N = 1
        else:
            N = n_samples

        # deal with fully dependent case
        if not indep_rows and not indep_cols or self.ndim == 0:
            return self._sample_blocked(n_samples=n_samples)

        # we know that indep_rows and indep_cols are True, and self.ndim > 0
        rd_size = list(self.shape)
        full_size = list(self.shape)
        rd_size[0] *= N
        full_size[0] *= N

        if indep_rows:
            rd_size[0] = 1
        if indep_cols:
            rd_size[1] = 1

        n_dist = len(self._distributions)
        selector = np.random.choice(n_dist, size=rd_size, p=self._weights)
        indicators = [selector == i for i in range(n_dist)]
        indicators = [np.broadcast_to(ind, full_size) for ind in indicators]

        dists = [d[1] for d in self._aligned_distributions()]
        raw_samples = [d.sample(N).values for d in dists]
        masked_samples = [ind * raw for ind, raw in zip(indicators, raw_samples)]
        masked_samples = np.array(masked_samples)
        sample = masked_samples.sum(axis=0)

        if n_samples is None:
            spl_index = self.index
        else:
            spl_index = pd.MultiIndex.from_product([range(N), self.index])

        spl = pd.DataFrame(sample, index=spl_index, columns=self.columns)
        return spl

    def _sample_blocked(self, n_samples):
        """Sample from the distribution with blocked rows and columns."""
        if n_samples is None:
            N = 1
        else:
            N = n_samples

        n_dist = len(self._distributions)

        selector = np.random.choice(n_dist, size=N, p=self._weights)

        dists = self._aligned_distributions()
        samples = [dists[i][1].sample() for i in selector]

        if n_samples is None:
            return samples[0]
        elif self.ndim > 0:
            return pd.concat(samples, axis=0, keys=range(N))
        else:  # if self.ndim == 0 and n_samples is not None
            return pd.DataFrame(samples, columns=self.columns)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        from skpro.distributions.normal import Normal

        # 2D array case
        index = pd.RangeIndex(3)
        columns = pd.Index(["a", "b"])
        normal1 = Normal(mu=0, sigma=1, index=index, columns=columns)
        normal2 = Normal(mu=[[0, 1], [2, 3], [4, 5]], sigma=1, columns=columns)

        dists = [("normal1", normal1), ("normal2", normal2)]
        dists2 = [normal1, normal2]  # to check case without names

        params1 = {"distributions": dists}
        params2 = {"distributions": dists2, "weights": [0.3, 0.7]}

        # scalar case
        normal3 = Normal(mu=0, sigma=1)
        normal4 = Normal(mu=3, sigma=2)
        dists = [("normal3", normal3), ("normal4", normal4)]
        dists2 = [normal3, normal4]

        params3 = {"distributions": dists2}
        params4 = {"distributions": dists, "weights": [0.3, 0.7]}

        # more than 2 distributions
        normal5 = Normal(mu=[[0, 1], [2, 3], [4, 5]], sigma=2, columns=columns)
        normal6 = Normal(mu=[[0, 1], [2, 3], [4, 5]], sigma=0.5, columns=columns)
        dists3 = [normal1, normal2, normal5, normal6]
        params5 = {"distributions": dists3}

        return [params1, params2, params3, params4, params5]


def _relabel(distr, index, columns):
    """Return ``distr`` with index and columns replaced, entries unchanged."""
    if distr.ndim == 0:
        return distr
    if distr.index.equals(index) and distr.columns.equals(columns):
        return distr
    if isinstance(distr, Mixture):
        # relabel the components too, so the mixture does not realign them
        dists = [
            (name, _relabel(d, index, columns))
            for name, d in distr._aligned_distributions()
        ]
        return Mixture(
            distributions=dists,
            weights=distr.weights,
            indep_rows=distr.indep_rows,
            indep_cols=distr.indep_cols,
            index=index,
            columns=columns,
        )
    return distr.clone().set_params(index=index, columns=columns)
