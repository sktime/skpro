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
