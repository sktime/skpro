# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)
"""Tests for TruncatedDistribution and LeftTruncated."""

import numpy as np
import pytest

from skpro.distributions import (
    LeftTruncated,
    Normal,
    Poisson,
    TruncatedDistribution,
    Uniform,
)
from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_truncated_normal_ppf_bounds():
    """Test that TruncatedDistribution evaluates quantiles correctly at boundaries."""
    # Right-unbounded: lower=0.0, upper=None
    t_unbounded = TruncatedDistribution(Normal(mu=0.0, sigma=1.0), lower=0.0)
    assert np.isposinf(float(t_unbounded.ppf(1.0)))
    assert float(t_unbounded.ppf(0.0)) == 0.0
    assert np.isnan(float(t_unbounded.ppf(-0.5)))
    assert np.isnan(float(t_unbounded.ppf(1.5)))
    assert np.isnan(float(t_unbounded.ppf(np.nan)))

    # Left-unbounded: lower=None, upper=1.0
    t_left_unb = TruncatedDistribution(Normal(mu=0.0, sigma=1.0), upper=1.0)
    assert np.isneginf(float(t_left_unb.ppf(0.0)))
    assert float(t_left_unb.ppf(1.0)) == 1.0

    # Bounded: lower=0.0, upper=1.0
    t_bounded = TruncatedDistribution(Normal(mu=0.0, sigma=1.0), lower=0.0, upper=1.0)
    assert float(t_bounded.ppf(0.0)) == 0.0
    assert float(t_bounded.ppf(1.0)) == 1.0
    assert np.isnan(float(t_bounded.ppf(-0.1)))
    assert np.isnan(float(t_bounded.ppf(1.1)))
    assert np.isnan(float(t_bounded.ppf(np.nan)))


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_truncated_ppf_never_exceeds_bounds():
    """Test that ppf(0.0) and ppf(1.0) stay within [lower, upper] strictly."""
    # Cases where norm.ppf(norm.cdf(upper)) can overshoot by 1 ULP without clamping
    for mu, sigma, lower, upper in [
        (0.0, 1.0, -1.0, 2.0),
        (1.0, 0.5, 0.0, 2.0),
        (-2.0, 1.5, -3.0, 1.0),
    ]:
        t = TruncatedDistribution(Normal(mu=mu, sigma=sigma), lower=lower, upper=upper)
        q0 = float(t.ppf(0.0))
        q1 = float(t.ppf(1.0))
        assert q0 >= lower
        assert q1 <= upper
        assert np.isclose(q0, lower)
        assert np.isclose(q1, upper)

    # Inner bounded distribution strictly inside [lower, upper]
    t_unif = TruncatedDistribution(Uniform(lower=0.0, upper=3.0), lower=0.0, upper=5.0)
    assert float(t_unif.ppf(0.0)) == 0.0
    assert float(t_unif.ppf(1.0)) == 3.0


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_left_truncated_poisson_ppf():
    """Test LeftTruncated with discrete Poisson distribution."""
    lt = LeftTruncated(Poisson(mu=2.0), lower=0)
    assert np.isposinf(float(lt.ppf(1.0)))
    assert np.isnan(float(lt.ppf(-0.5)))
    assert np.isnan(float(lt.ppf(1.5)))
    assert np.isnan(float(lt.ppf(np.nan)))
    assert float(lt.ppf(0.5)) > 0.0
    for k in range(1, 10):
        assert float(lt.ppf(lt.cdf(k))) == k


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("interval_type", ["[]", "(]", "[)", "()"])
def test_truncated_discrete_ppf_cdf_roundtrip_and_endpoints(interval_type):
    """Test discrete ppf(cdf(k)) roundtrips and endpoint bounds for all intervals."""
    lo, hi = 1, 9
    k_min = lo if interval_type.startswith("[") else lo + 1
    k_max = hi if interval_type.endswith("]") else hi - 1

    for mu in (1.2, 2.18, 5.4, 7.861):
        d = TruncatedDistribution(
            Poisson(mu=mu), lower=lo, upper=hi, interval_type=interval_type
        )
        for k in range(k_min, k_max + 1):
            assert float(d.ppf(d.cdf(k))) == k
        q1 = float(d.ppf(1.0))
        assert q1 == k_max
        assert lo <= q1 <= hi
        if not interval_type.endswith("]"):
            assert q1 < hi


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_truncated_array_quantiles():
    """Test TruncatedDistribution with array-valued parameters."""
    mu = np.array([[0.0, 1.0], [2.0, 3.0]])
    sigma = np.ones((2, 2))
    base = Normal(mu=mu, sigma=sigma)
    t = TruncatedDistribution(base, lower=0.0, upper=5.0)

    q0 = t.ppf(0.0)
    q1 = t.ppf(1.0)
    assert np.allclose(q0.to_numpy(), 0.0)
    assert np.allclose(q1.to_numpy(), 5.0)
    assert (q0.to_numpy() >= 0.0).all()
    assert (q1.to_numpy() <= 5.0).all()


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_truncated_capability_tags():
    """Test non-mutating capability filtering for continuous and discrete bases."""
    t_cont = TruncatedDistribution(Normal(mu=0.0, sigma=1.0), lower=0.0, upper=1.0)
    exact_c = t_cont.get_tag("capabilities:exact")
    approx_c = t_cont.get_tag("capabilities:approx")
    assert "pmf" not in exact_c
    assert "log_pmf" not in exact_c
    assert "pmf" in approx_c
    assert "log_pmf" in approx_c
    assert {"pdf", "log_pdf", "cdf", "ppf"}.issubset(exact_c)

    t_disc = TruncatedDistribution(Poisson(mu=2.0), lower=0, upper=5)
    exact_d = t_disc.get_tag("capabilities:exact")
    approx_d = t_disc.get_tag("capabilities:approx")
    assert "pdf" not in exact_d
    assert "log_pdf" not in exact_d
    assert "pdf" in approx_d
    assert "log_pdf" in approx_d
    assert {"pmf", "log_pmf", "cdf", "ppf"}.issubset(exact_d)
