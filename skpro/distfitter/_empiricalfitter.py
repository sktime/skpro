"""Empirical distribution fitter."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import pandas as pd

from skpro.distfitter.base import BaseDistFitter


class EmpiricalFitter(BaseDistFitter):
    r"""Fit an Empirical distribution by wrapping the observed sample.

    Constructs a nonparametric :class:`~skpro.distributions.Empirical`
    distribution directly from the sample passed to ``fit``. Currently
    supports univariate samples (single column); multi-column
    inputs pool values into one sample (matching ``NormalFitter``).

    Parameters
    ----------
    skip_init_sorted : bool, optional, default=False
        If True, skips sorting of empirical samples on init and builds
        sorted caches lazily when ``cdf``/``ppf``/``energy`` are first called.
        Performance flag only; does not change statistical behavior.

    Examples
    --------
    >>> import pandas as pd
    >>> from skpro.distfitter import EmpiricalFitter
    >>> X = pd.DataFrame([1.0, 2.0, 3.0, 4.0, 5.0])
    >>> fitter = EmpiricalFitter()
    >>> fitter.fit(X)
    EmpiricalFitter()
    >>> dist = fitter.proba()
    """

    _tags = {
        "authors": ["yxshas565"],
    }

    def __init__(self, skip_init_sorted=False):
        self.skip_init_sorted = skip_init_sorted
        super().__init__()

    def _fit(self, X, C=None):
        """Fit Empirical distribution from sample data.

        Parameters
        ----------
        X : pandas DataFrame
            Sample data to wrap in an Empirical distribution.
        C : ignored

        Returns
        -------
        self : reference to self
        """
        self.spl_ = pd.Series(X.values.ravel(), copy=True)
        return self

    def _proba(self):
        """Return fitted Empirical distribution.

        Returns
        -------
        dist : skpro Empirical distribution (scalar)
        """
        from skpro.distributions.empirical import Empirical

        if self.spl_.empty:
            raise ValueError("Cannot build Empirical distribution from an empty sample.")

        return Empirical(spl=self.spl_.copy(), skip_init_sorted=self.skip_init_sorted)

    @classmethod
    def get_test_params(cls, parameter_set="default"):
        """Return testing parameter settings for the estimator.

        Parameters
        ----------
        parameter_set : str, default="default"
            Name of the set of test parameters to return.

        Returns
        -------
        params : dict or list of dict
            Parameters to create testing instances of the class.
        """
        params1 = {"skip_init_sorted": False}
        params2 = {"skip_init_sorted": True}
        return [params1, params2]
