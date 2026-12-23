"""Tests for the survival process logarithmic loss."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd


def test_spll_ignores_infinite_unused_term():
    """Test that SPLL does not return nan when the unused term is infinite.

    Each row uses only one of the two terms: the log-density if uncensored,
    the log-survival if censored. An infinite value in the other term
    must not leak into the result as ``0 * inf = nan``.
    """
    from skpro.distributions import Uniform
    from skpro.metrics import SPLL

    y_true = pd.DataFrame({"t": [0.5, 0.5, 3.0, -1.0]})
    C_true = pd.DataFrame({"t": [0, 1, 0, 1]})
    y_pred = Uniform(lower=0, upper=2, index=y_true.index, columns=y_true.columns)

    res = SPLL().evaluate_by_index(y_true, y_pred, C_true=C_true)

    # row 2 is uncensored outside the support, so the log-density is -inf
    # row 3 is censored below the support, so the survival is 1 and the
    # log-density is -inf
    expected = [np.log(2), -np.log(0.75), np.inf, 0.0]
    np.testing.assert_allclose(res["t"].to_numpy(), expected)
