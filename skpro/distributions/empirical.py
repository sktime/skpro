# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Empirical distribution."""

import numpy as np
import pandas as pd

from skpro.distributions.base import BaseDistribution


class Empirical(BaseDistribution):
    r"""Empirical distribution, or weighted sum of delta distributions.

    This distribution represents an empirical distribution, or, more generally,
    a weighted sum of delta distributions.

    The distribution is parameterized by support in ``spl``, and optionally
    weights in ``weights``.

    For the scalar case, the distribution is parameterized as follows:
    let :math:`s_i, i = 1 \dots N` the entries of ``spl``,
    and :math:`w_i, i = 1 \dots N` the entries of ``weights``; if ``weights=None``,
    by default we define :math:`p_i = \frac{1}{N}`, otherwise we
    define :math:`p_i := \frac{w_i}{\sum_{i=1}^N w_i}`

    The distribution is the unique distribution that takes value :math:`s_i` with
    probability :math:`p_i`. In particluar, if ``weights`` was ``None``,
    the distribution is the uniform distribution supported on the :math:`s_i`.

    Parameters
    ----------
    spl : pd.DataFrame
        empirical sample; for scalar distributions, rows are samples;
        for dataframe-like distributions,
        first (lowest) index is sample, further indices are instance indices
    weights : pd.Series, with same index and length as spl, optional, default=None
        if not passed, ``spl`` is assumed to be unweighted
    time_indep : bool, optional, default=True
        if True, ``sample`` will sample individual instance indices independently
        if False, ``sample`` will sample entire instances from ``spl``
    skip_init_sorted : bool, optional, default=False
        if True, skips sorting of empirical samples on init and instead builds
        sorted caches lazily when cdf/ppf/energy are first called.
        Performance flag only, does not change statistical behavior.
    index : pd.Index, optional, default = RangeIndex
    columns : pd.Index, optional, default = RangeIndex

    Examples
    --------
    >>> import pandas as pd
    >>> from skpro.distributions.empirical import Empirical

    >>> spl_idx = pd.MultiIndex.from_product(
    ...     [[0, 1], [0, 1, 2]], names=["sample", "time"]
    ... )
    >>> spl = pd.DataFrame(
    ...     [[0, 1], [2, 3], [10, 11], [6, 7], [8, 9], [4, 5]],
    ...     index=spl_idx,
    ...     columns=["a", "b"],
    ... )
    >>> dist = Empirical(spl)
    >>> empirical_sample = dist.sample(3)

    scalar distribution:
    >>> spl = pd.Series([1, 2, 3, 4, 3])
    >>> dist = Empirical(spl)
    >>> empirical_sample = dist.sample(3)
    """

    _tags = {
        # packaging info
        # --------------
        "authors": ["fkiraly", "marrov"],
        # estimator tags
        # --------------
        "capabilities:approx": [],
        "capabilities:exact": ["mean", "var", "energy", "cdf", "ppf"],
        "distr:measuretype": "discrete",
        "distr:paramtype": "nonparametric",
    }

    def __init__(
        self,
        spl,
        weights=None,
        time_indep=True,
        skip_init_sorted=False,
        index=None,
        columns=None,
    ):
        self.spl = spl
        self.weights = weights
        self.time_indep = time_indep
        self.skip_init_sorted = skip_init_sorted

        index, columns = self._init_index(index, columns)

        super().__init__(index=index, columns=columns)

        self._sorted_initialized = False
        self._spl_array = None
        self._weights_array = None
        self._pos_groups = None

        # initialized sorted samples
        if not skip_init_sorted:
            self._init_sorted()

    def _init_index(self, index, columns):
        """Initialize index and columns.

        Sets the following attributes:

        * ``_spl_indices`` - unique index for samples
        * ``_shape`` - shape of self - 0D or 2D
        * ``_N`` - number of samples
        * only if array distribution: ``_instances``,
          coerced index of ``self``, from ``spl`` index
        """
        spl = self.spl

        is_scalar = not isinstance(spl.index, pd.MultiIndex)
        is_scalar = is_scalar and (spl.ndim <= 1 or spl.shape[1] == 1)

        if is_scalar:
            self._shape = ()
            self._spl_pos = None
            self._spl_sample_codes = None
            _spl_indices = spl.index
            self._spl_indices = _spl_indices
            self._N = len(_spl_indices)
            return None, None

        _instances = spl.index.droplevel(0).unique()
        _spl_indices = spl.index.get_level_values(0).unique()
        self._spl_indices = _spl_indices
        self._N = len(_spl_indices)

        if index is None:
            use_pos = spl.index.has_duplicates or _has_missing_label(_instances)
        else:
            idx_obj = pd.Index(index)
            use_pos = idx_obj.has_duplicates or _has_missing_label(idx_obj)
            if not use_pos and spl.index.has_duplicates:
                inst_idx = spl.index.droplevel(0)
                req_keys = {_normalize_label(lbl) for lbl in idx_obj}
                dup_rows = spl.index.duplicated(keep=False)
                use_pos = any(
                    _normalize_label(lbl) in req_keys for lbl in inst_idx[dup_rows]
                )
        if use_pos:
            self._spl_pos, self._spl_sample_codes, index = self._compute_spl_pos(index)
            self._instances = index
        else:
            self._spl_pos = None
            self._spl_sample_codes = None
            self._instances = _instances
            if index is None:
                index = _instances

        if columns is None:
            columns = spl.columns

        self._shape = (len(index), len(columns))

        return index, columns

    def _compute_spl_pos(self, index):
        """Map each row of ``spl`` to its instance position in ``0..n_rows - 1``.

        Repeated instance labels within each sample are matched to rows in
        order of appearance in ``spl``. Missing sample IDs and missing instance
        labels are normalized to match pandas ``MultiIndex`` semantics while
        preserving original labels, names, and dtypes in outputs. Raises
        ``ValueError`` if rows sharing a label have inconsistent counts across
        samples, if any requested label is absent from any sample, or if
        ``weights.index`` does not equal ``spl.index``.
        """
        spl_idx = self.spl.index
        if self.weights is not None and not self.weights.index.equals(spl_idx):
            raise ValueError(
                "Empirical requires weights.index to equal spl.index when "
                "matching duplicate instance labels by row position."
            )
        # pd.factorize assigns -1 to all missing values (NaN, NaT, NA, None)
        # without needing use_na_sentinel (added in pandas 1.5).
        sample_codes, _ = pd.factorize(spl_idx.get_level_values(0), sort=False)
        sample_code_list = sample_codes.tolist()
        n_samples = len(set(sample_code_list))
        inst_idx = spl_idx.droplevel(0)

        seen = {}
        inst_keys = []
        counts_by_inst = {}
        for sc, raw_inst in zip(sample_code_list, inst_idx):
            norm_inst = _normalize_label(raw_inst)
            key = (sc, norm_inst)
            occ = seen.get(key, 0)
            seen[key] = occ + 1
            inst_keys.append((norm_inst, occ, raw_inst))
            counts_by_inst.setdefault(norm_inst, {})[sc] = occ + 1

        if index is None:
            for norm_inst, sc_counts in counts_by_inst.items():
                if len(sc_counts) != n_samples or len(set(sc_counts.values())) > 1:
                    label = _format_norm_label(norm_inst)
                    raise ValueError(
                        f"Empirical received duplicate or incomplete instance label "
                        f"{label} with inconsistent sample counts across samples; "
                        "cannot match samples to rows unambiguously."
                    )
            pos_map = {}
            orig_rows = []
            spl_pos = np.empty(len(spl_idx), dtype=int)
            for k, (norm_inst, occ, _) in enumerate(inst_keys):
                ik = (norm_inst, occ)
                pos = pos_map.get(ik)
                if pos is None:
                    pos = len(pos_map)
                    pos_map[ik] = pos
                    orig_rows.append(k)
                spl_pos[k] = pos
            index = inst_idx.take(orig_rows)
            return spl_pos, sample_codes, index

        seen_idx = {}
        pos_map = {}
        idx_counts = {}
        for pos, inst in enumerate(index):
            norm_inst = _normalize_label(inst)
            occ = seen_idx.get(norm_inst, 0)
            seen_idx[norm_inst] = occ + 1
            pos_map[(norm_inst, occ)] = pos
            idx_counts[norm_inst] = occ + 1

        for norm_inst, expected in idx_counts.items():
            sc_counts = counts_by_inst.get(norm_inst)
            if (
                not sc_counts
                or len(sc_counts) != n_samples
                or any(c != expected for c in sc_counts.values())
            ):
                got = sorted(set(sc_counts.values())) if sc_counts else []
                present = len(sc_counts) if sc_counts else 0
                label = _format_norm_label(norm_inst)
                raise ValueError(
                    f"Empirical received instance label {label} that cannot be "
                    f"matched unambiguously to index (expected {expected} rows in "
                    f"each of {n_samples} samples, found in {present} samples with "
                    f"counts {got})."
                )

        spl_pos = np.array(
            [pos_map.get((norm_inst, occ), -1) for norm_inst, occ, _ in inst_keys],
            dtype=int,
        )
        return spl_pos, sample_codes, index

    def _init_sorted(self):
        """Initialize sorted version of spl."""
        if self.ndim == 0:
            spl = self.spl.values.flatten()
            sorter = np.argsort(spl)
            spl_sorted = spl[sorter]
            if self.weights is not None:
                weights_sorted = self.weights.values.flatten()[sorter]
            else:
                weights_sorted = np.ones_like(spl)
            self._sorted = spl_sorted
            self._weights = weights_sorted
            self._sorted_initialized = True
            return None

        times = self._instances
        cols = self.columns

        sorted = {}
        weights = {}
        if self._spl_pos is not None:
            pos_groups = self._get_pos_groups()
            spl_col_arrs = {col: self.spl[col].to_numpy() for col in cols}
            w_arr = self.weights.to_numpy() if self.weights is not None else None
            for pos in range(len(self.index)):
                sorted[pos] = {}
                weights[pos] = {}
                rows = pos_groups[pos]
                for col in cols:
                    spl_t = spl_col_arrs[col][rows]
                    sorter = np.argsort(spl_t)
                    sorted[pos][col] = spl_t[sorter]
                    if w_arr is not None:
                        weights[pos][col] = w_arr[rows][sorter]
                    else:
                        weights[pos][col] = np.ones(len(spl_t))
            self._sorted = sorted
            self._weights = weights
            self._sorted_initialized = True
            return None

        for t in times:
            sorted[t] = {}
            weights[t] = {}
            for col in cols:
                sl = (slice(None),) + self._coerce_tuple(t)
                spl_t = self.spl.loc[sl, col].values
                sorter = np.argsort(spl_t)
                spl_t_sorted = spl_t[sorter]
                sorted[t][col] = spl_t_sorted
                if self.weights is not None:
                    weights_t = self.weights.loc[sl].values
                    weights_t_sorted = weights_t[sorter]
                    weights[t][col] = weights_t_sorted
                else:
                    ones = np.ones(len(spl_t_sorted))
                    weights[t][col] = ones

        self._sorted = sorted
        self._weights = weights
        self._sorted_initialized = True

    def _ensure_sorted(self):
        """Ensure sorted samples are initialized."""
        if not getattr(self, "_sorted_initialized", False):
            self._init_sorted()

    def _coerce_tuple(self, x):
        if not isinstance(x, tuple):
            x = (x,)
        return x

    def _get_pos_groups(self):
        """Return cached tuple of row-index arrays grouped by position."""
        if self._pos_groups is None:
            self._pos_groups = _build_pos_groups(self._spl_pos, len(self.index))
        return self._pos_groups

    def _extract_sample_arrays(self, values):
        """Stack per-sample row arrays ordered by position using sample codes."""
        valid = np.flatnonzero(self._spl_pos >= 0)
        if len(valid) == 0:
            return np.stack([], axis=0)
        codes = self._spl_sample_codes[valid]
        order_by_code = np.argsort(codes, kind="stable")
        sorted_codes = codes[order_by_code]
        sorted_rows = valid[order_by_code]
        split_pts = np.flatnonzero(sorted_codes[1:] != sorted_codes[:-1]) + 1
        starts = np.concatenate(([0], split_pts))
        ends = np.concatenate((split_pts, [len(sorted_codes)]))
        # Since valid is ascending and argsort is stable, sorted_rows[starts]
        # gives each sample's first appearance in spl (even for NA code -1).
        group_order = np.argsort(sorted_rows[starts], kind="stable")
        grouped = []
        for g in group_order:
            rows = sorted_rows[starts[g] : ends[g]]
            order = np.argsort(self._spl_pos[rows], kind="stable")
            grouped.append(values[rows][order])
        return np.stack(grouped, axis=0)

    def _get_spl_array(self):
        """Return cached sample array of shape (n_samples, n_instances, n_cols)."""
        if self.ndim == 0:
            return None
        if self._spl_array is not None:
            return self._spl_array

        if self._spl_pos is not None:
            self._spl_array = self._extract_sample_arrays(self.spl.to_numpy())
            return self._spl_array

        spl_values = []
        for spl_ix in self._spl_indices:
            spl_i = self.spl.loc[spl_ix]
            spl_i = spl_i.loc[self.index]
            spl_values.append(spl_i.to_numpy())

        self._spl_array = np.stack(spl_values, axis=0)
        return self._spl_array

    def _get_weights_array(self):
        """Return cached weights array of shape (n_samples, n_instances)."""
        if self.weights is None or self.ndim == 0:
            return None
        if self._weights_array is not None:
            return self._weights_array

        if self._spl_pos is not None:
            self._weights_array = self._extract_sample_arrays(self.weights.to_numpy())
            return self._weights_array

        weights_values = []
        for spl_ix in self._spl_indices:
            weights_i = self.weights.loc[spl_ix]
            weights_i = weights_i.loc[self.index]
            weights_values.append(np.asarray(weights_i))

        self._weights_array = np.stack(weights_values, axis=0)
        return self._weights_array

    def _apply_per_ix(self, func, params, x=None):
        """Apply function per index."""
        self._ensure_sorted()
        sorted = self._sorted
        weights = self._weights

        if self.ndim == 0:
            return func(spl=sorted, weights=weights, x=x, **params)

        index = self.index
        cols = self.columns

        if self._spl_pos is not None:
            res_arr = np.empty((len(index), len(cols)), dtype=object)
            for i in range(len(index)):
                for j, col in enumerate(cols):
                    spl_t = sorted[i][col]
                    weights_t = weights[i][col]
                    if x is None:
                        x_t = None
                    elif hasattr(x, "iloc"):
                        x_t = x.iloc[i, j]
                    else:
                        x_t = x[i, j]
                    res_arr[i, j] = func(spl=spl_t, weights=weights_t, x=x_t, **params)
            return pd.DataFrame(res_arr, index=index, columns=cols).apply(pd.to_numeric)

        res = pd.DataFrame(index=index, columns=cols)
        for i, ix in enumerate(index):
            for j, col in enumerate(cols):
                spl_t = sorted[ix][col]
                weights_t = weights[ix][col]
                if x is None:
                    x_t = None
                elif hasattr(x, "loc"):
                    x_t = x.loc[ix, col]
                else:
                    x_t = x[i, j]
                res.at[ix, col] = func(spl=spl_t, weights=weights_t, x=x_t, **params)
        return res.apply(pd.to_numeric)

    def _slice_ix(self, obj, ix):
        """Slice obj by index ix, applied to MultiIndex levels 1 ... last.

        obj is assumed to have MultiIndex, and slicing occurs on the
        last levels, 1 ... last.

        ix can be a simple index or MultiIndex,
        same number of levels as obj.index.droplevel(0).

        This utility function is needed since pandas cannot do this?

        Parameters
        ----------
        obj : pd.DataFrame or pd.Series, with pd.MultiIndex
            object to slice
        ix : pd.Index or pd.MultiIndex
            index to slice by, loc references

        Returns
        -------
        pd.DataFrame or pd.Series, same type as obj
            obj sliced by levels 1 ... last, subset to levels in ix
        """
        if not isinstance(ix, pd.MultiIndex):
            if isinstance(obj, pd.DataFrame):
                return obj.loc[(slice(None), ix), :]
            else:
                return obj.loc[(slice(None), ix)]

        obj_ix = obj.index
        obj_vals = obj_ix.get_level_values(0).unique()
        if isinstance(ix, pd.MultiIndex):
            prod_ix = [(v,) + i for v in obj_vals for i in ix]
        else:
            prod_ix = [(v,) + (i,) for v in obj_vals for i in ix]
        prod_ix = pd.MultiIndex.from_tuples(prod_ix)

        return obj.loc[prod_ix]

    def _iloc(self, rowidx=None, colidx=None):
        if is_scalar_notnone(rowidx) and is_scalar_notnone(colidx):
            return self._iat(rowidx, colidx)
        if is_scalar_notnone(rowidx):
            rowidx = pd.Index([rowidx])
        if is_scalar_notnone(colidx):
            colidx = pd.Index([colidx])

        index = self.index
        columns = self.columns
        weights = self.weights

        spl_subset = self.spl

        if rowidx is not None:
            rowidx_loc = index[rowidx]
            if self._spl_pos is not None or rowidx_loc.has_duplicates:
                if self._spl_pos is not None:
                    pos_groups = self._get_pos_groups()
                else:
                    spl_pos = self._compute_spl_pos(index)[0]
                    pos_groups = _build_pos_groups(spl_pos, len(index))
                target_pos = np.atleast_1d(np.arange(len(index))[rowidx])
                take_parts = [pos_groups[p] for p in target_pos]
                take_idx = (
                    np.concatenate(take_parts)
                    if take_parts
                    else np.array([], dtype=int)
                )
                spl_subset = self.spl.iloc[take_idx]
                weights_subset = weights.iloc[take_idx] if weights is not None else None
            else:
                # subset multiindex to rowidx by last level
                spl_subset = self._slice_ix(self.spl, rowidx_loc)
                if weights is not None:
                    weights_subset = self._slice_ix(weights, rowidx_loc)
                else:
                    weights_subset = None
            subs_rowidx = rowidx_loc
        else:
            subs_rowidx = index
            weights_subset = weights

        if colidx is not None:
            spl_subset = spl_subset.iloc[:, colidx]
            subs_colidx = columns[colidx]
        else:
            subs_colidx = columns

        return Empirical(
            spl_subset,
            weights=weights_subset,
            time_indep=self.time_indep,
            index=subs_rowidx,
            columns=subs_colidx,
            skip_init_sorted=self.skip_init_sorted,
        )

    def _loc(self, rowidx=None, colidx=None):
        if is_scalar_notnone(rowidx) and is_scalar_notnone(colidx):
            return self._at(rowidx, colidx)
        if is_scalar_notnone(rowidx):
            rowidx = pd.Index([rowidx])
        if is_scalar_notnone(colidx):
            colidx = pd.Index([colidx])

        if rowidx is not None:
            row_iloc = self.index.get_indexer_for(rowidx)
        else:
            row_iloc = None
        if colidx is not None:
            col_iloc = self.columns.get_indexer_for(colidx)
        else:
            col_iloc = None
        return self._iloc(rowidx=row_iloc, colidx=col_iloc)

    def _iat(self, rowidx=None, colidx=None):
        if rowidx is None or colidx is None:
            raise ValueError("iat method requires both row and column index")
        self_subset = self.iloc[[rowidx], [colidx]]
        levels_to_drop = list(range(1, self_subset.spl.index.nlevels))
        spl_subset = self_subset.spl.droplevel(levels_to_drop)
        if self.weights is not None:
            wts_subset = self_subset.weights.droplevel(levels_to_drop)
        else:
            wts_subset = None

        subset_params = {
            "spl": spl_subset,
            "weights": wts_subset,
            "skip_init_sorted": self.skip_init_sorted,
        }
        return type(self)(**subset_params)

    def _energy_default(self, x=None):
        r"""Energy of self, w.r.t. self or a constant frame x.

        Let :math:`X, Y` be i.i.d. random variables with the distribution of `self`.

        If `x` is `None`, returns :math:`\mathbb{E}[|X-Y|]` (per row), "self-energy".
        If `x` is passed, returns :math:`\mathbb{E}[|X-x|]` (per row), "energy wrt x".

        Parameters
        ----------
        x : None or pd.DataFrame, optional, default=None
            if pd.DataFrame, must have same rows and columns as `self`

        Returns
        -------
        pd.DataFrame with same rows as `self`, single column `"energy"`
        each row contains one float, self-energy/energy as described above.
        """
        energy_arr = self._apply_per_ix(_energy_np, {"assume_sorted": True}, x=x)
        if energy_arr.ndim > 0:
            energy_arr = np.sum(energy_arr, axis=1)
        return energy_arr

    def _mean(self):
        r"""Return expected value of the distribution.

        Let :math:`X` be a random variable with the distribution of `self`.
        Returns the expectation :math:`\mathbb{E}[X]`

        Returns
        -------
        pd.DataFrame with same rows, columns as `self`
        expected value of distribution (entry-wise)
        """
        spl = self.spl

        # scalar case
        if self.ndim == 0:
            spl = spl.values.flatten()
            if self.weights is None:
                return np.mean(spl)
            else:
                return np.average(spl, weights=self.weights)

        # dataframe case
        if self._spl_pos is not None:
            if self.weights is None:
                valid = self._spl_pos >= 0
                mean_df = (
                    spl.iloc[valid].groupby(self._spl_pos[valid], sort=True).mean()
                )
                mean_df = mean_df.reindex(range(len(self.index)))
                mean_df.index = self.index
                return mean_df
            pos_groups = self._get_pos_groups()
            spl_arr = spl.to_numpy()
            w_arr = self.weights.to_numpy()
            rows = [
                np.average(
                    spl_arr[pos_groups[pos]],
                    weights=w_arr[pos_groups[pos]],
                    axis=0,
                )
                for pos in range(len(self.index))
            ]
            return pd.DataFrame(rows, index=self.index, columns=spl.columns)

        groupby_levels = list(range(1, spl.index.nlevels))
        if self.weights is None:
            mean_df = spl.groupby(level=groupby_levels, sort=False).mean()
        else:
            mean_df = spl.groupby(level=groupby_levels, sort=False).apply(
                lambda x: np.average(x, weights=self.weights.loc[x.index], axis=0)
            )
            mean_df = pd.DataFrame(mean_df.tolist(), index=mean_df.index)
            mean_df.columns = spl.columns

        mean_df = mean_df.loc[self.index]  # ensure consistent sorting
        return mean_df

    def _var(self):
        r"""Return element/entry-wise variance of the distribution.

        Let :math:`X` be a random variable with the distribution of `self`.
        Returns :math:`\mathbb{V}[X] = \mathbb{E}\left(X - \mathbb{E}[X]\right)^2`

        Returns
        -------
        pd.DataFrame with same rows, columns as `self`
        variance of distribution (entry-wise)
        """
        spl = self.spl
        N = self._N

        # scalar case
        if self.ndim == 0:
            spl = spl.values.flatten()
            if self.weights is None:
                return np.var(spl, ddof=0)
            else:
                mean = self.mean()
                var = np.average((spl - mean) ** 2, weights=self.weights)
                return var

        # dataframe case
        if self._spl_pos is not None:
            if self.weights is None:
                valid = self._spl_pos >= 0
                var_df = (
                    spl.iloc[valid].groupby(self._spl_pos[valid], sort=True).var(ddof=0)
                )
                var_df = var_df.reindex(range(len(self.index)))
                var_df.index = self.index
                return var_df
            pos_groups = self._get_pos_groups()
            mean_arr = self.mean().to_numpy()
            spl_arr = spl.to_numpy()
            w_arr = self.weights.to_numpy()
            rows = [
                np.average(
                    (spl_arr[pos_groups[pos]] - mean_arr[pos]) ** 2,
                    weights=w_arr[pos_groups[pos]],
                    axis=0,
                )
                for pos in range(len(self.index))
            ]
            return pd.DataFrame(rows, index=self.index, columns=spl.columns)

        groupby_levels = list(range(1, spl.index.nlevels))
        if self.weights is None:
            var_df = spl.groupby(level=groupby_levels, sort=False).var(ddof=0)
        else:
            mean = self.mean()
            means = pd.concat([mean] * N, axis=0, keys=self._spl_indices)
            var_df = spl.groupby(level=groupby_levels, sort=False).apply(
                lambda x: np.average(
                    (x - means.loc[x.index]) ** 2,
                    weights=self.weights.loc[x.index],
                    axis=0,
                )
            )
            var_df = pd.DataFrame(
                var_df.tolist(), index=var_df.index, columns=spl.columns
            )

        var_df = var_df.loc[self.index]  # ensure consistent sorting
        return var_df

    def _cdf(self, x):
        """Cumulative distribution function."""
        cdf_val = self._apply_per_ix(_cdf_np, {"assume_sorted": True}, x=x)
        return cdf_val

    def _ppf(self, p):
        """Quantile function = percent point function = inverse cdf."""
        ppf_val = self._apply_per_ix(_ppf_np, {"assume_sorted": True}, x=p)
        return ppf_val

    def _pmf_support(self, lower, upper, max_points=100):
        """Get support points for empirical distribution.

        Parameters
        ----------
        lower : float
            Lower bound for support points
        upper : float
            Upper bound for support points
        max_points : int, optional, default=100
            Maximum number of support points to return

        Returns
        -------
        np.ndarray
            Array of support points within [lower, upper]
        """
        if self.ndim > 0:
            raise NotImplementedError(
                "_pmf_support only applies to scalar (0-dimensional) distributions."
            )

        self._ensure_sorted()

        # Scalar case: filter sorted support points within bounds
        support_points = self._sorted
        mask = (support_points >= lower) & (support_points <= upper)
        filtered_points = support_points[mask]
        # Limit to max_points and return unique values
        unique_points = np.unique(filtered_points)
        return unique_points[:max_points]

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
        if n_samples is None:
            n_samples = 1
            n_samples_was_none = True
        else:
            n_samples_was_none = False

        rng = np.random.default_rng()

        # scalar case
        if self.ndim == 0:
            spl_vals = self.spl.values.flatten()
            if self.weights is not None:
                weights = np.nan_to_num(self.weights.values.flatten(), nan=0.0)
                w_sum = np.sum(weights)
                if w_sum == 0:
                    weights = None
                else:
                    weights = weights / w_sum
            else:
                weights = None
            draws = rng.choice(spl_vals, size=n_samples, replace=True, p=weights)
            if n_samples_was_none:
                return draws[0]
            return pd.DataFrame(draws)

        spl_values = self._get_spl_array()
        n_spl, n_instances, n_cols = spl_values.shape

        if self.time_indep:
            if self.weights is None:
                sample_indices = rng.integers(0, n_spl, size=(n_samples, n_instances))
            else:
                weights_arr = self._get_weights_array()
                sample_indices = np.zeros((n_samples, n_instances), dtype=int)
                for j in range(n_instances):
                    w = np.nan_to_num(weights_arr[:, j], nan=0.0)
                    w_sum = np.sum(w)
                    if w_sum == 0:
                        w = None
                    else:
                        w = w / w_sum
                    sample_indices[:, j] = rng.choice(
                        n_spl, size=n_samples, replace=True, p=w
                    )

            instance_indices = np.arange(n_instances)[np.newaxis, :].repeat(
                n_samples, axis=0
            )
            samples = spl_values[sample_indices, instance_indices, :]
        else:
            if self.weights is None:
                sample_indices = rng.integers(0, n_spl, size=n_samples)
            else:
                weights_arr = self._get_weights_array()
                sample_weights = np.nanmean(weights_arr, axis=1)
                sample_weights = np.nan_to_num(sample_weights, nan=0.0)
                w_sum = np.sum(sample_weights)
                if w_sum == 0:
                    sample_indices = rng.integers(0, n_spl, size=n_samples)
                else:
                    sample_weights = sample_weights / w_sum
                    sample_indices = rng.choice(
                        n_spl, size=n_samples, replace=True, p=sample_weights
                    )
            samples = spl_values[sample_indices, :, :]

        if n_samples_was_none:
            return pd.DataFrame(samples[0], index=self.index, columns=self.columns)

        if isinstance(self.index, pd.MultiIndex):
            frames = [
                pd.DataFrame(samples[i], index=self.index, columns=self.columns)
                for i in range(n_samples)
            ]
            return pd.concat(frames, keys=range(n_samples))

        sample_idx = np.repeat(np.arange(n_samples), n_instances)
        inst_idx = np.tile(self.index, n_samples)
        multi_idx = pd.MultiIndex.from_arrays([sample_idx, inst_idx])
        return pd.DataFrame(
            samples.reshape(-1, n_cols), index=multi_idx, columns=self.columns
        )

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator."""
        # params1 is a DataFrame with simple row multiindex
        spl_idx = pd.MultiIndex.from_product(
            [[0, 1], [0, 1, 2]], names=["sample", "time"]
        )
        spl = pd.DataFrame(
            [[0, 1], [2, 3], [10, 11], [6, 7], [8, 9], [4, 5]],
            index=spl_idx,
            columns=["a", "b"],
        )
        params1 = {
            "spl": spl,
            "weights": None,
            "time_indep": True,
            "index": pd.RangeIndex(3),
            "columns": pd.Index(["a", "b"]),
        }

        # params2 is weighted
        params2 = {
            "spl": spl,
            "weights": pd.Series([0.5, 0.5, 0.5, 1, 1, 1.1], index=spl_idx),
            "time_indep": False,
            "index": pd.RangeIndex(3),
            "columns": pd.Index(["a", "b"]),
        }

        # params3 is scalar, unweighted
        spl_scalar = pd.Series([1, 2, 3, 4, 3])
        params3 = {"spl": spl_scalar}

        # params4 is scalar, weighted
        spl_scalar = pd.DataFrame([1, 2, 3, 4, 3])
        wts_scalar = pd.Series([0.2, 0.2, 0.3, 0.3, 0.1])
        params4 = {"spl": spl_scalar, "weights": wts_scalar}

        # hierarchical MultiIndex, important for sktime
        spl_idx = pd.MultiIndex.from_product(
            [[0, 1], [0, 1, 2], [0, 1]], names=["sample", "instance", "time"]
        )
        param5 = {"spl": pd.DataFrame(np.random.rand(12, 2), index=spl_idx)}

        # hierarchical MultiIndex, important for sktime, weighted
        spl_idx = pd.MultiIndex.from_product(
            [[0, 1], [0, 1, 2], [0, 1]], names=["sample", "instance", "time"]
        )
        weights = pd.Series(list(range(1, 13)), index=spl_idx)
        spl = pd.DataFrame(np.random.rand(12, 2), index=spl_idx)
        param6 = {"spl": spl, "weights": weights}

        return [params1, params2, params3, params4, param5, param6]


def _energy_np(spl, x=None, weights=None, assume_sorted=False):
    r"""Compute sample energy, fast numpy based subroutine.

    Let :math:`X` be the random variable with support being
    values of `spl`, with probability weights `weights`.

    This function then returns :math:`\mathbb{E}[|X-Y|]`, with :math:`Y` an
    independent copy of :math:`X`, if `x` is `None`.

    If `x` is passed, returns :math:`\mathbb{E}[|X-x|]`.

    Parameters
    ----------
    spl : 1D np.ndarray
        empirical sample
    x : None or float, optional, default=None
        if None, computes self-energy, if float, computes energy wrt x
    weights : None or 1D np.ndarray, optional, default=None
        if None, computes unweighted energy, if 1D np.ndarray, computes weighted energy
        if not None, must be of same length as ``spl``, needs not be normalized
    assume_sorted : bool, optional, default=False
        if True, assumes that ``spl`` is sorted in ascending order

    Returns
    -------
    float
        energy as described above
    """
    if weights is None:
        weights = np.ones(len(spl))

    if not assume_sorted:
        sorter = np.argsort(spl)
        spl = spl[sorter]
        weights = weights[sorter]

    w_sum = np.sum(weights)
    weights = weights / w_sum

    spl_diff = np.diff(spl)

    if x is None:
        cum_fwd = np.cumsum(weights[:-1])
        cum_back = np.cumsum(weights[1:][::-1])[::-1]
        energy = 2 * np.sum(cum_fwd * cum_back * spl_diff)
    else:
        spl_diff = np.abs(spl - x)
        energy = np.sum(weights * spl_diff)

    return energy


def _cdf_np(spl, x, weights=None, assume_sorted=False):
    """Compute empirical cdf, fast numpy based subroutine.

    Parameters
    ----------
    spl : 1D np.ndarray
        empirical sample
    x : float
        value at which to evaluate cdf
    weights : None or 1D np.ndarray, optional, default=None
        if None, computes unweighted cdf, if 1D np.ndarray, computes weighted cdf
        if not None, must be of same length as ``spl``, needs not be normalized
    assume_sorted : bool, optional, default=False
        if True, assumes that ``spl`` is sorted in ascending order

    Returns
    -------
    cdf_val float
        cdf-value at x
    """
    if weights is None:
        weights = np.ones(len(spl))

    if not assume_sorted:
        sorter = np.argsort(spl)
        spl = spl[sorter]
        weights = weights[sorter]

    w_sum = np.sum(weights)
    weights = weights / w_sum

    weights_select = weights[spl <= x]
    cdf_val = np.sum(weights_select)

    return cdf_val


def _ppf_np(spl, x, weights=None, assume_sorted=False):
    """Compute empirical ppf, fast numpy based subroutine.

    Parameters
    ----------
    spl : 1D np.ndarray
        empirical sample
    x : float
        probability at which to evaluate ppf
    weights : None or 1D np.ndarray, optional, default=None
        if None, computes unweighted ppf, if 1D np.ndarray, computes weighted ppf
        if not None, must be of same length as ``spl``, needs not be normalized
    assume_sorted : bool, optional, default=False
        if True, assumes that ``spl`` is sorted in ascending order

    Returns
    -------
    ppf_val float
        ppf-value at p
    """
    if weights is None:
        weights = np.ones(len(spl))

    if not assume_sorted:
        sorter = np.argsort(spl)
        spl = spl[sorter]
        weights = weights[sorter]

    w_sum = np.sum(weights)
    weights = weights / w_sum

    cum_weights = np.cumsum(weights)
    ix_val = np.searchsorted(cum_weights, x)
    ppf_val = spl[ix_val]

    return ppf_val


def is_scalar_notnone(obj):
    """Check if obj is scalar and not None."""
    return obj is not None and np.isscalar(obj)


_NA_LABEL = object()


def _build_pos_groups(spl_pos, n_pos):
    """Group row indices by non-negative position in ``0..n_pos - 1``."""
    valid = np.flatnonzero(spl_pos >= 0)
    valid_pos = spl_pos[valid]
    order = np.argsort(valid_pos, kind="stable")
    sorted_pos = valid_pos[order]
    sorted_rows = valid[order]
    bounds = np.searchsorted(sorted_pos, np.arange(n_pos + 1))
    return tuple(sorted_rows[bounds[pos] : bounds[pos + 1]] for pos in range(n_pos))


def _has_missing_label(index):
    """Return True if any active instance label (or tuple element) is missing."""
    if isinstance(index, pd.MultiIndex):
        return any(index.get_level_values(i).isna().any() for i in range(index.nlevels))
    idx = pd.Index(index)
    if idx.isna().any():
        return True
    if idx.dtype == object:
        return any(_contains_missing(lbl) for lbl in idx)
    return False


def _contains_missing(label):
    """Return True if a scalar or nested tuple element is missing (null-safe)."""
    if isinstance(label, tuple):
        return any(_contains_missing(item) for item in label)
    try:
        return bool(pd.isna(label))
    except (TypeError, ValueError):
        return False


def _normalize_label(label):
    """Return a hashable, null-safe key matching pandas MultiIndex NA semantics."""
    if isinstance(label, tuple):
        return tuple(_normalize_label(item) for item in label)
    try:
        if pd.isna(label):
            return _NA_LABEL
    except (TypeError, ValueError):
        pass
    return label


def _format_norm_label(label):
    """Format a normalized label key cleanly for error messages."""
    if label is _NA_LABEL:
        return "NA"
    if isinstance(label, tuple):
        return repr(tuple("NA" if item is _NA_LABEL else item for item in label))
    return repr(label)
