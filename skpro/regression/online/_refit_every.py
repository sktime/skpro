"""Meta-strategy for online learning: refit on full data."""

__author__ = ["fkiraly"]
__all__ = ["OnlineRefitEveryN"]

import pandas as pd

from skpro.regression.base import _DelegatedProbaRegressor


class OnlineRefitEveryN(_DelegatedProbaRegressor):
    """Online regression strategy, updates only after N new data points are seen.

    In ``fit``, behaves like the wrapped regressor.

    In ``update``, runs the wrapped regressor's ``update`` only if
    at least N new data points have been seen since the last
    ``fit`` or ``update``.

    Can be combined with ``OnlineRefit`` to refit on the entire data,
    but only after N new data points have been seen.

    Parameters
    ----------
    estimator : skpro regressor, descendant of BaseProbaRegressor
        regressor to be update-refitted on all data, blueprint
    N : int, default=1
        number of new data points to see before updating the regressor

    Attributes
    ----------
    estimator_ : skpro regressor, descendant of BaseProbaRegressor
        clone of the regressor passed in the constructor, fitted on all data

    Examples
    --------
    ``OnlineRefitEveryN`` wraps a probabilistic regressor so that ``update``
    only updates the wrapped regressor once at least ``N`` new data points have
    been seen. A smaller update batch is buffered until the threshold is reached,
    which can be observed via the ``n_seen_since_last_update_`` attribute.
    Predictions are made on a held-out test set that is used in neither ``fit``
    nor ``update``.

    >>> from sklearn.datasets import load_diabetes
    >>> from sklearn.linear_model import LinearRegression
    >>> from sklearn.model_selection import train_test_split
    >>> from skpro.regression.online import OnlineRefitEveryN
    >>> from skpro.regression.residual import ResidualDouble
    >>>
    >>> X, y = load_diabetes(return_X_y=True, as_frame=True)
    >>> # hold out a test set that is never used in fit or update
    >>> X_rest, X_test, y_rest, y_test = train_test_split(
    ...     X, y, test_size=0.2, random_state=42
    ... )
    >>> # split the rest into a fit batch and a later update batch
    >>> X_init, X_new, y_init, y_new = train_test_split(
    ...     X_rest, y_rest, train_size=0.75, random_state=42
    ... )
    >>>
    >>> # only update once at least N=32 new data points have been seen
    >>> reg = OnlineRefitEveryN(ResidualDouble(LinearRegression()), N=32)
    >>> reg.fit(X_init, y_init)
    OnlineRefitEveryN(...)
    >>> # a small batch is buffered; the wrapped regressor is not updated yet
    >>> _ = reg.update(X_new.iloc[:16], y_new.iloc[:16])
    >>> reg.n_seen_since_last_update_
    16
    >>> # once the buffer reaches N, the regressor updates and the counter resets
    >>> _ = reg.update(X_new.iloc[16:48], y_new.iloc[16:48])
    >>> reg.n_seen_since_last_update_
    0
    >>> # predict on the held-out test set, unseen in fit or update
    >>> y_pred_proba = reg.predict_proba(X_test)
    """

    _tags = {
        "capability:update": True,
        "tests:skip_by_name": [
            "test_non_state_changing_method_contract"
        ],  # TODO: fix in #922
    }

    def __init__(self, estimator, N=1):
        self.estimator = estimator
        self.N = N

        super().__init__()

    def __dynamic_tags__(self):
        """Dynamic tag setter logic for setting tag values conditional on parameters.

        This method should be used for setting dynamic tags only.
        """
        estimator = self.estimator
        tags_to_clone = [
            "capability:missing",
            "capability:survival",
        ]
        self.clone_tags(estimator, tags_to_clone)

    def __post_init__(self):
        """Post-init constructor logic, can be used by inheriting classes.

        This method should be used for:

        * parameter validation
        * initialization logic beyond self.param = param
        * any soft dependency imports in the constructor

        IMPORTANT: no significant compute or memory use should happen in __post_init__,
        memory and compute intensive operations should be in _fit, not __post_init__.
        """
        estimator = self.estimator
        self.estimator_ = estimator.clone()

        self._X = None
        self._y = None
        self._C = None
        self.n_seen_since_last_update_ = 0

    def _fit(self, X, y, C=None):
        """Fit regressor to training data.

        Writes to self:
            Sets fitted model attributes ending in "_".

        Parameters
        ----------
        X : pandas DataFrame
            feature instances to fit regressor to
        y : pandas DataFrame, must be same length as X
            labels to fit regressor to
        C : pd.DataFrame, optional (default=None)
            censoring information for survival analysis,
            should have same column name as y, same length as X and y
            should have entries 0 and 1 (float or int)
            0 = uncensored, 1 = (right) censored
            if None, all observations are assumed to be uncensored
            Can be passed to any probabilistic regressor,
            but is ignored if capability:survival tag is False.

        Returns
        -------
        self : reference to self
        """
        super()._fit(X=X, y=y, C=C)

        # discard data buffered since a previous fit
        self._X = None
        self._y = None
        self._C = None
        self.n_seen_since_last_update_ = 0

        return self

    def _update(self, X, y, C=None):
        """Update regressor with new batch of training data.

        State required:
            Requires state to be "fitted".

        Writes to self:
            Updates fitted model attributes ending in "_".

        Parameters
        ----------
        X : pandas DataFrame
            feature instances to fit regressor to
        y : pandas DataFrame, must be same length as X
            labels to fit regressor to
        C : pd.DataFrame, optional (default=None)
            censoring information for survival analysis,
            should have same column name as y, same length as X and y
            should have entries 0 and 1 (float or int)
            0 = uncensored, 1 = (right) censored
            if None, all observations are assumed to be uncensored
            Can be passed to any probabilistic regressor,
            but is ignored if capability:survival tag is False.

        Returns
        -------
        self : reference to self
        """
        # if only some of the pooled batches have C, the others are uncensored
        if self._X is not None:
            if self._C is None and C is not None:
                self._C = pd.DataFrame(0, index=self._X.index, columns=C.columns)
            elif self._C is not None and C is None:
                C = pd.DataFrame(0, index=X.index, columns=self._C.columns)

        X_pool = self._update_data(self._X, X)
        y_pool = self._update_data(self._y, y)
        C_pool = self._update_data(self._C, C)

        n_seen_now = len(X)
        n_seen_since_last_update = self.n_seen_since_last_update_ + n_seen_now

        if n_seen_since_last_update >= self.N:
            self.estimator_.update(X=X_pool, y=y_pool, C=C_pool)
            self._X = None
            self._y = None
            self._C = None
            self.n_seen_since_last_update_ = 0
        else:
            # remember data until the next update of the wrapped regressor
            self._X = X_pool
            self._y = y_pool
            self._C = C_pool
            self.n_seen_since_last_update_ = n_seen_since_last_update

        return self

    def _update_data(self, X, X_new):
        """Update data with new batch of training data.

        Treats X_new as data with new indices, even if some indices overlap with X.

        Parameters
        ----------
        X : pandas DataFrame
        X_new : pandas DataFrame

        Returns
        -------
        X_updated : pandas DataFrame
            concatenated data, with reset index
        """
        if X is None and X_new is None:
            return None
        if X is None and X_new is not None:
            return X_new.reset_index(drop=True)
        if X is not None and X_new is None:
            return X.reset_index(drop=True)
        # else, both X and X_new are not None
        X_updated = pd.concat([X, X_new], ignore_index=True)
        return X_updated

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return, for use in tests. If no
            special parameters are defined for a value, will return `"default"` set.

        Returns
        -------
        params : dict or list of dict, default = {}
            Parameters to create testing instances of the class
            Each dict are parameters to construct an "interesting" test instance, i.e.,
            `MyClass(**params)` or `MyClass(**params[i])` creates a valid test instance.
            `create_test_instance` uses the first (or only) dictionary in `params`
        """
        from skbase.utils.dependencies import _check_estimator_deps
        from sklearn.linear_model import LinearRegression, Ridge

        from skpro.regression.residual import ResidualDouble
        from skpro.survival.coxph import CoxPH

        regressor = ResidualDouble(LinearRegression())

        params = [{"estimator": regressor}]

        if _check_estimator_deps(CoxPH, severity="none"):
            coxph = CoxPH()
            params.append({"estimator": coxph})
        else:
            ridge = Ridge()
            params.append({"estimator": ResidualDouble(ridge)})

        return params
