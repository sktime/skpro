"""Tests for the lifelines survival adapter."""

import numpy as np
import pandas as pd
import pytest

from skpro.survival.coxph import CoxPHlifelines
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class(CoxPHlifelines),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_lifelines_empirical_cdf_matches_survival_function():
    """Test that predict_proba cdf matches the lifelines survival function."""
    from lifelines import CoxPHFitter
    from sklearn.datasets import load_diabetes

    X, y = load_diabetes(return_X_y=True, as_frame=True)
    X = X.iloc[:100]
    y = pd.DataFrame(y.iloc[:100])
    X_test = X.iloc[:5]

    y_pred = CoxPHlifelines().fit(X, y).predict_proba(X_test)

    lifelines_est = CoxPHFitter()
    lifelines_est.fit(pd.concat([X, y], axis=1), duration_col="target")
    surv = lifelines_est.predict_survival_function(X_test)

    # last time point excluded: the adapter puts leftover tail mass there
    for t, surv_t in surv.iloc[:-1].iterrows():
        t_df = pd.DataFrame(t, index=X_test.index, columns=y.columns)
        cdf_skpro = y_pred.cdf(t_df).iloc[:, 0].values
        np.testing.assert_allclose(cdf_skpro, 1 - surv_t.values, atol=1e-6)
