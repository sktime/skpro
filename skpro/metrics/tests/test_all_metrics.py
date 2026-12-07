"""Generic tests for probabilistic metrics, all objects of the ``metric`` scitype."""
import numpy as np
import pandas as pd
import pytest
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from skbase.testing import QuickTester

from skpro.distributions import Normal
from skpro.regression.residual import ResidualDouble
from skpro.tests.test_all_estimators import BaseFixtureGenerator, PackageConfig


_TEST_DATA = {}


def _test_data():
    """Fitted regressor and test split, built once and reused by all tests."""
    if "reg" in _TEST_DATA:
        return (
            _TEST_DATA["reg"],
            _TEST_DATA["reg2"],
            _TEST_DATA["X_test"],
            _TEST_DATA["y_test"],
        )

    X, y = load_diabetes(return_X_y=True, as_frame=True)
    y = pd.DataFrame(y)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, random_state=0
    )

    reg = ResidualDouble.create_test_instance()
    reg.fit(X_train, y_train)

    # a second fit with a different column name, to build multivariate predictions
    y_train2 = y_train.copy()
    y_train2.columns = ["foo"]
    reg2 = ResidualDouble.create_test_instance()
    reg2.fit(X_train, y_train2)

    _TEST_DATA.update(reg=reg, reg2=reg2, X_test=X_test, y_test=y_test)
    return reg, reg2, X_test, y_test


def _set_score_params(metric, multi_scores):
    """Set the quantile or interval parameters the metric is evaluated at.

    ``multi_scores`` gives more than one quantile or interval, for the metrics
    that support it. Metrics that take no such parameter are returned unchanged.
    """
    params = {}
    if "alpha" in metric.get_params():
        params["alpha"] = [0.05, 0.5, 0.95] if multi_scores else [0.5]
    if "coverage" in metric.get_params():
        params["coverage"] = [0.7, 0.8, 0.9, 0.99] if multi_scores else 0.9
    if not params:
        return metric
    return metric.clone().set_params(**params)


def _make_y_pred(metric, multivariate, multi_scores):
    """Build ``y_true`` and ``y_pred`` of the kind the metric expects.

    ``multivariate`` gives predictions on two variables, ``multi_scores`` gives
    more than one quantile or interval, for the metrics that support it.
    """
    reg, reg2, X_test, y_test = _test_data()
    scitype = metric.get_tag("scitype:y_pred")

    if scitype == "pred_proba":  # distribution predictions
        cols = ["y"] if not multivariate else ["y", "foo"]
        n = len(y_test)
        mu = pd.DataFrame(
            np.zeros((n, len(cols))), columns=cols, index=y_test.index
        )
        y_pred = Normal(mu=mu, sigma=1.0)
        return y_pred.sample(), y_pred

    if scitype == "pred_quantiles":
        alphas = metric.get_params().get("alpha", [0.5])
        y_pred = reg.predict_quantiles(X_test, alpha=alphas)
        y_true = y_test
        if multivariate:
            y_pred2 = reg2.predict_quantiles(X_test, alpha=alphas)
            y_pred = pd.concat([y_pred, y_pred2], axis=1)
            y_true2 = y_test.copy()
            y_true2.columns = ["foo"]
            y_true = pd.concat([y_true2, y_test], axis=1)
        return y_true, y_pred

    if scitype == "pred_interval":
        coverage = metric.get_params().get("coverage", 0.9)
        y_pred = reg.predict_interval(X_test, coverage=coverage)
        y_true = y_test
        if multivariate:
            y_pred2 = reg2.predict_interval(X_test, coverage=coverage)
            y_pred = pd.concat([y_pred, y_pred2], axis=1)
            y_true2 = y_test.copy()
            y_true2.columns = ["foo"]
            y_true = pd.concat([y_true2, y_test], axis=1)
        return y_true, y_pred

    raise ValueError(f"unknown scitype:y_pred tag: {scitype}")


class TestAllProbaMetrics(PackageConfig, BaseFixtureGenerator, QuickTester):
    """Generic tests for all probabilistic metrics in the package.

    Runs over all objects of the ``metric`` scitype, which includes the
    quantile and interval metrics as well as the distribution metrics
    (``metric_distr``). Behaviour specific to distribution predictions is
    tested in ``TestAllDistrMetrics``.
    """

    # which object types are generated; None=all, or scitype string
    # passed to skpro.registry.all_objects as object_type
    object_type_filter = "metric"

    @pytest.mark.parametrize("multivariate", [True, False])
    @pytest.mark.parametrize("multi_scores", [True, False])
    @pytest.mark.parametrize("multioutput", ["uniform_average", "raw_values"])
    @pytest.mark.parametrize("score_average", [True, False])
    def test_output(
        self, object_instance, score_average, multioutput, multi_scores, multivariate
    ):
        """Test output is correct class and shape for given data."""
        metric = object_instance
        params = {"multioutput": multioutput}
        # only some metrics average over scores, the others have no such parameter
        if "score_average" in metric.get_params():
            params["score_average"] = score_average
        else:
            score_average = True
        metric = _set_score_params(metric.clone().set_params(**params), multi_scores)

        y_true, y_pred = _make_y_pred(metric, multivariate, multi_scores)

        eval_loss = metric(y_true, y_pred)
        index_loss = metric.evaluate_by_index(y_true, y_pred)

        if y_pred.columns.nlevels > 1:
            no_vars = len(y_pred.columns.get_level_values(0).unique())
            no_scores = len(y_pred.columns.get_level_values(1).unique())
        else:  # distribution predictions carry one column per variable
            no_vars = len(y_pred.columns)
            no_scores = 1

        if (
            y_pred.columns.nlevels > 1
            and 0.5 in y_pred.columns.get_level_values(1)
            and metric.get_tag("scitype:y_pred") == "pred_interval"
            and y_pred.columns.nlevels == 2
        ):
            no_scores = no_scores - 1
            no_scores = no_scores / 2  # one interval loss per two quantiles given
            if no_scores == 0:  # if only 0.5 quant, no output to interval loss
                no_vars = 0

        # contract shared by all probabilistic metrics
        assert isinstance(eval_loss, (float, pd.Series, pd.DataFrame))
        assert isinstance(index_loss, (pd.Series, pd.DataFrame))
        assert len(index_loss) == y_pred.shape[0]

        # shape contract of the quantile and interval metrics
        # distribution metrics return a DataFrame instead of a Series for
        # multioutput="raw_values", which the extension contract should settle
        if metric.get_tag("scitype:y_pred") not in ["pred_quantiles", "pred_interval"]:
            return

        if score_average and multioutput == "uniform_average":
            assert isinstance(eval_loss, float)
            assert isinstance(index_loss, pd.Series)
            assert len(index_loss) == y_pred.shape[0]

        if not score_average and multioutput == "uniform_average":
            assert isinstance(eval_loss, pd.Series)
            assert isinstance(index_loss, pd.DataFrame)
            # get two quantiles from each interval so if not score averaging
            # get twice number of unique coverages
            if (
                metric.get_tag("scitype:y_pred") == "pred_quantiles"
                and y_pred.columns.nlevels == 3
            ):
                assert len(eval_loss) == 2 * no_scores
            else:
                assert len(eval_loss) == no_scores

        if not score_average and multioutput == "raw_values":
            assert isinstance(eval_loss, pd.Series)
            assert isinstance(index_loss, pd.DataFrame)
            true_len = no_vars * no_scores
            if (
                metric.get_tag("scitype:y_pred") == "pred_quantiles"
                and y_pred.columns.nlevels == 3
            ):
                assert len(eval_loss) == 2 * true_len
            else:
                assert len(eval_loss) == true_len

        if score_average and multioutput == "raw_values":
            assert isinstance(eval_loss, pd.Series)
            assert isinstance(index_loss, pd.DataFrame)
            assert len(eval_loss) == no_vars

    def test_evaluate_by_index_length(self, object_instance):
        """``evaluate_by_index`` returns one row per instance of ``y_true``."""
        metric = _set_score_params(object_instance, multi_scores=False)
        y_true, y_pred = _make_y_pred(metric, multivariate=False, multi_scores=False)

        index_loss = metric.evaluate_by_index(y_true, y_pred)

        assert isinstance(index_loss, (pd.Series, pd.DataFrame))
        assert len(index_loss) == len(y_true)
