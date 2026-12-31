"""Tests for the lifelines adapter."""

import numpy as np
import pandas as pd
import pytest

from skpro.survival.additive import AalenAdditive
from skpro.survival.coxph import CoxPHlifelines
from skpro.tests.test_switch import run_test_for_class


@pytest.mark.skipif(
    not run_test_for_class([CoxPHlifelines, AalenAdditive]),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
@pytest.mark.parametrize("estimator_cls", [CoxPHlifelines, AalenAdditive])
def test_predict_proba_readonly_survival_function(estimator_cls, monkeypatch):
    """Test predict_proba when lifelines returns a read-only survival function.

    Under pandas 3 copy-on-write, ``DataFrame.values`` can be read-only,
    and ``_clip_surv`` edits its input in place. Failure case of #1316.

    The read-only case is forced here, so the test does not depend on
    the installed pandas version.
    """
    rng = np.random.default_rng(0)
    X = pd.DataFrame({"x": rng.normal(size=50)})
    y = pd.DataFrame({"time": rng.exponential(size=50)})

    est = estimator_cls().fit(X, y)

    lifelines_est = getattr(est, est._estimator_attr)
    predict_survival_function = lifelines_est.predict_survival_function

    def predict_survival_function_readonly(*args, **kwargs):
        survf = predict_survival_function(*args, **kwargs)
        values = survf.to_numpy(copy=True)
        values.flags.writeable = False
        return pd.DataFrame(
            values, index=survf.index, columns=survf.columns, copy=False
        )

    monkeypatch.setattr(
        lifelines_est, "predict_survival_function", predict_survival_function_readonly
    )

    y_pred = est.predict_proba(X)

    assert y_pred.shape == (len(X), 1)


@pytest.mark.skipif(
    not run_test_for_class(CoxPHlifelines),
    reason="run test only if softdeps are present and incrementally (if requested)",
)
def test_lifelines_empirical_cdf_matches_survival_function():
    """Test that predict_proba cdf matches the lifelines survival function.

    Failure case of #1294.
    """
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
