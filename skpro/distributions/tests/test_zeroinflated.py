"""Tests for ZeroInflated distribution."""

import numpy as np
import pytest

from skpro.distributions import Normal, Poisson, Uniform, ZeroInflated
from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_zeroinflated_capabilities_continuous():
    """Test capability tags when ZeroInflated wraps continuous distribution (#1243)."""
    norm = Normal(mu=1.0, sigma=1.0)
    zi = ZeroInflated(p=0.5, distribution=norm)

    exact = zi.get_tag("capabilities:exact")
    approx = zi.get_tag("capabilities:approx")

    # Continuous base has pdf/log_pdf, no pmf/log_pmf
    assert (
        "pmf" not in exact
    ), "pmf should not be in exact capabilities for continuous base"
    assert (
        "log_pmf" not in exact
    ), "log_pmf should not be in exact capabilities for continuous base"
    assert "pdf" in exact, "pdf should be in exact capabilities"
    assert "log_pdf" in exact, "log_pdf should be in exact capabilities"

    assert "pmf" in approx, "pmf should be moved to approx capabilities"
    assert "log_pmf" in approx, "log_pmf should be moved to approx capabilities"


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_zeroinflated_capabilities_discrete():
    """Test capability tags when ZeroInflated wraps discrete distribution (#1243)."""
    poisson = Poisson(mu=2.0)
    zi = ZeroInflated(p=0.7, distribution=poisson)

    exact = zi.get_tag("capabilities:exact")
    approx = zi.get_tag("capabilities:approx")

    assert "pmf" in exact, "pmf should be in exact capabilities"
    assert "log_pmf" in exact, "log_pmf should be in exact capabilities"
    assert "pdf" not in exact, "pdf should not be in exact capabilities"
    assert "log_pdf" not in exact, "log_pdf should not be in exact capabilities"

    assert "pdf" in approx, "pdf should be moved to approx capabilities"
    assert "log_pdf" in approx, "log_pdf should be moved to approx capabilities"


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("params", ZeroInflated.get_test_params())
def test_zeroinflated_less_than_zero(params):
    """Test boundary behavior for negative values."""
    zi = ZeroInflated(**params)

    v = -1.0
    funcs_and_expected = [
        (zi.cdf, 0.0),
        (zi.pdf, 0.0),
        (zi.pmf, 0.0),
        (zi.log_pdf, -np.inf),
        (zi.log_pmf, -np.inf),
    ]

    for func, expected in funcs_and_expected:
        values = func(v)
        assert (np.asarray(values) == expected).all()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_zeroinflated_ppf_p1():
    """Test that ppf(1.0) matches the base distribution's supremum / ppf(1.0)."""
    # Poisson(mu=2.0) has support up to +inf
    base_p = Poisson(mu=2.0)
    for p_zi in (0.7, 0.2):
        zi_p = ZeroInflated(p=p_zi, distribution=base_p)
        assert np.isinf(zi_p.ppf(1.0))

    # Uniform(0, 5) has upper bound 5.0
    base_u = Uniform(lower=0.0, upper=5.0)
    for p_zi in (0.7, 0.2):
        zi_u = ZeroInflated(p=p_zi, distribution=base_u)
        assert zi_u.ppf(1.0) == base_u.ppf(1.0)
        assert zi_u.ppf(1.0) == 5.0


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_zeroinflated_ppf_out_of_bounds():
    """Test that probabilities outside [0, 1] or NaN return NaN."""
    base = Poisson(mu=2.0)
    zi = ZeroInflated(p=0.7, distribution=base)

    assert np.isnan(float(zi.ppf(-0.1)))
    assert np.isnan(float(zi.ppf(1.1)))
    assert np.isnan(float(zi.ppf(np.nan)))

    # Array distribution check
    mu = np.array([[2.0, 2.0], [2.0, 2.0]])
    base_arr = Poisson(mu=mu)
    zi_arr = ZeroInflated(p=0.7, distribution=base_arr)
    p_grid = np.array([[-0.5, 0.0], [1.0, 1.5]])
    res = zi_arr.ppf(p_grid)
    assert np.isnan(res.iloc[0, 0])
    assert res.iloc[0, 1] == 0.0
    assert np.isinf(res.iloc[1, 0])
    assert np.isnan(res.iloc[1, 1])


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_zeroinflated_ppf_zero_p_zi():
    """Test that p_zi == 0 returns 0.0 for valid p without division by zero."""
    base = Poisson(mu=2.0)
    zi = ZeroInflated(p=0.0, distribution=base)

    assert float(zi.ppf(0.5)) == 0.0
    assert float(zi.ppf(0.0)) == 0.0
    assert float(zi.ppf(1.0)) == 0.0
    assert np.isnan(float(zi.ppf(-0.1)))
    assert np.isnan(float(zi.ppf(1.1)))
    assert np.isnan(float(zi.ppf(np.nan)))


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_zeroinflated_ppf_matches_base_when_p_is_one():
    """Test that p=1 reduces ZeroInflated to the base distribution."""
    base = Uniform(lower=2.0, upper=5.0)
    zi = ZeroInflated(p=1.0, distribution=base)

    assert zi.ppf(0.0) == base.ppf(0.0)
    assert zi.ppf(0.5) == base.ppf(0.5)
    assert zi.ppf(1.0) == base.ppf(1.0)
    assert np.isnan(float(zi.ppf(-0.1)))
    assert np.isnan(float(zi.ppf(1.1)))
    assert np.isnan(float(zi.ppf(np.nan)))


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_zeroinflated_ppf_array_mixed_p_zi():
    """Test elementwise boundary behavior across mixed array p_zi values."""
    base = Uniform(lower=np.full((2, 2), 2.0), upper=np.full((2, 2), 5.0))
    p_zi = np.array([[0.0, 1.0], [0.2, 0.7]])
    zi = ZeroInflated(p=p_zi, distribution=base)

    res_0 = zi.ppf(0.0)
    assert res_0.iloc[0, 0] == 0.0
    assert res_0.iloc[0, 1] == 2.0
    assert res_0.iloc[1, 0] == 0.0
    assert res_0.iloc[1, 1] == 0.0

    res_1 = zi.ppf(1.0)
    assert res_1.iloc[0, 0] == 0.0
    assert res_1.iloc[0, 1] == 5.0
    assert res_1.iloc[1, 0] == 5.0
    assert res_1.iloc[1, 1] == 5.0

    res_nan = zi.ppf(np.nan)
    assert np.isnan(res_nan.values).all()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_zeroinflated_ppf_cdf_roundtrip_discrete():
    """Test ppf(cdf(x)) == x for discrete base distributions without ULP jumps."""
    base = Poisson(mu=2.0)
    for p_zi in (0.05, 0.1, 0.2, 0.3, 0.4, 0.7, 1.0):
        zi = ZeroInflated(p=p_zi, distribution=base)
        for k in (0, 1, 2, 3, 5):
            assert zi.ppf(zi.cdf(k)) == k
