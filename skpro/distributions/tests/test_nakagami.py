"""Tests for Nakagami distribution."""

# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest
from numpy.testing import assert_allclose
from scipy.stats import halfnorm, nakagami, rayleigh

from skpro.distributions import Nakagami
from skpro.tests.test_switch import run_test_module_changed

pytestmark = pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)


def test_nakagami_scalar_matches_scipy():
    """pdf/log_pdf/cdf/ppf should match scipy, loc fixed at 0."""
    d = Nakagami(nu=1.5, scale=2.0)
    x, p = 1.7, 0.8
    assert_allclose(d.pdf(x), nakagami.pdf(x, 1.5, scale=2.0), rtol=1e-12)
    assert_allclose(d.log_pdf(x), nakagami.logpdf(x, 1.5, scale=2.0), rtol=1e-12)
    assert_allclose(d.cdf(x), nakagami.cdf(x, 1.5, scale=2.0), rtol=1e-12)
    assert_allclose(d.ppf(p), nakagami.ppf(p, 1.5, scale=2.0), rtol=1e-12)
    assert_allclose(d.pdf(-1.0), 0.0, atol=1e-15)
    assert_allclose(d.cdf(-1.0), 0.0, atol=1e-15)


def test_nakagami_mean_var():
    """Mean/var match scipy at moderate nu, stay finite at large nu."""
    nu = np.array([[0.5, 1.0], [2.0, 10.0]])
    scale = np.array([[1.0, 2.0], [3.0, 4.0]])
    index, columns = pd.Index([10, 20]), pd.Index(["a", "b"])
    d = Nakagami(nu=nu, scale=scale, index=index, columns=columns)
    mean, var = d.mean(), d.var()
    assert mean.shape == (2, 2)
    assert (mean.index == index).all() and (mean.columns == columns).all()
    assert_allclose(mean.to_numpy(), nakagami.mean(nu, scale=scale), rtol=1e-10)
    assert_allclose(var.to_numpy(), nakagami.var(nu, scale=scale), rtol=1e-10)
    # E[X^2] = scale^2
    assert_allclose(var.to_numpy() + mean.to_numpy() ** 2, scale**2, rtol=1e-10)

    # scipy overflows here; asymptotic branch must not
    for big_nu in [1e4, 1e6, 1e8]:
        d = Nakagami(nu=big_nu, scale=2.0)
        assert np.isfinite(float(d.mean())) and np.isfinite(float(d.var()))
        assert_allclose(float(d.var()), 4.0 / (4 * big_nu), rtol=1e-3)
        assert_allclose(float(d.mean()), 2.0, rtol=1e-3)


def test_nakagami_special_cases():
    """nu=1/2 is half-normal (sigma=scale), nu=1 is Rayleigh (scale/sqrt(2))."""
    x = 0.9
    assert_allclose(
        Nakagami(nu=0.5, scale=2.0).pdf(x), halfnorm.pdf(x, scale=2.0), rtol=1e-12
    )
    assert_allclose(
        Nakagami(nu=1.0, scale=2.0).pdf(x),
        rayleigh.pdf(x, scale=2.0 / np.sqrt(2)),
        rtol=1e-12,
    )


@pytest.mark.parametrize(
    "nu,scale", [(0, 1), (-1, 1), (1, 0), (1, -2), (np.inf, 1), (1, np.nan)]
)
def test_nakagami_invalid_params(nu, scale):
    """Non-positive or non-finite parameters are rejected."""
    with pytest.raises(ValueError, match="positive and finite"):
        Nakagami(nu=nu, scale=scale)


def test_nakagami_invalid_array_element():
    """One bad element in an array is enough to reject."""
    with pytest.raises(ValueError, match="positive and finite"):
        Nakagami(nu=[[1.0, -1.0]], scale=1.0)


def test_nakagami_broadcast_params_subset():
    """Broadcast params must subset like explicitly expanded ones."""
    d = Nakagami(nu=[[0.5, 1.0]], scale=[[1.0], [2.0]])
    expanded = Nakagami(nu=[[0.5, 1.0], [0.5, 1.0]], scale=[[1.0, 1.0], [2.0, 2.0]])
    x = pd.DataFrame(np.ones((2, 2)))
    assert_allclose(d.pdf(x).to_numpy(), expanded.pdf(x).to_numpy())
    assert_allclose(d.iloc[[0, 1]].mean().to_numpy(), expanded.mean().to_numpy())
    assert_allclose(float(d.iat[1, 0].mean()), float(expanded.iat[1, 0].mean()))
    # constructor params stay as passed, so cloning is unaffected
    assert d.get_params()["nu"] == [[0.5, 1.0]]


def test_nakagami_extreme_params_stay_finite():
    """Tiny nu / huge scale must not underflow or overflow the moments."""
    assert_allclose(
        float(Nakagami(nu=1e-309, scale=1e154).mean()),
        0.5604991216397933,
        rtol=1e-12,
    )
    var = float(Nakagami(nu=1e4, scale=1e155).var())
    assert np.isfinite(var)
    assert_allclose(var, 2.49996874921875e305, rtol=1e-12)
