"""Meta-strategy for online learning: turn off online update."""

__author__ = ["fkiraly"]
__all__ = ["OnlineDontRefit"]

from skpro.regression.base import _DelegatedProbaRegressor


class OnlineDontRefit(_DelegatedProbaRegressor):
    """Simple online regression strategy, turns off any refitting.

    In ``fit``, behaves like the wrapped regressor.
    In ``update``, does nothing, overriding any other logic.

    This strategy is useful when the wrapped regressor is already an online regressor,
    to create a "no-op" online regressor for comparison.

    Parameters
    ----------
    estimator : skpro regressor, descendant of BaseProbaRegressor
        regressor to be update-refitted on all data, blueprint

    Attributes
    ----------
    estimator_ : skpro regressor, descendant of BaseProbaRegressor
        clone of the regressor passed in the constructor, fitted on all data

    Examples
    --------
    ``OnlineDontRefit`` can wrap a probabilistic regressor to create a
    no-op online regressor that can be fitted normally and used for
    prediction without refitting during updates.

    >>> import pandas as pd
    >>> from skpro.regression.dummy import DummyProbaRegressor
    >>> from skpro.regression.online import OnlineDontRefit
    >>> X = pd.DataFrame({"x": [1, 2, 3]})
    >>> y = pd.DataFrame({"y": [2, 4, 6]})
    >>> estimator = DummyProbaRegressor()
    >>> reg = OnlineDontRefit(estimator)
    >>> reg.fit(X, y)
    OnlineDontRefit(estimator=DummyProbaRegressor())
    >>> y_pred_proba = reg.predict_proba(X)
    >>> X_new = pd.DataFrame({"x": [4, 5]})
    >>> y_new = pd.DataFrame({"y": [8, 10]})
    >>> reg.update(X_new, y_new)
    OnlineDontRefit(estimator=DummyProbaRegressor())
    >>> y_pred_proba = reg.predict_proba(X_new)
    """

    _tags = {
        "capability:update": False,
        "tests:skip_by_name": [
            "test_non_state_changing_method_contract"
        ],  # TODO: fix in #922
    }

    def __init__(self, estimator):
        self.estimator = estimator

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
        self.estimator_ = self.estimator.clone()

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
        return self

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
