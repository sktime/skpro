"""Tests for the truncated distribution."""

import pytest

from skpro.distributions.kernel_mixture import KernelMixture
from skpro.distributions.normal import Normal
from skpro.distributions.qpd import QPD_Johnson
from skpro.distributions.trafo import TransformedDistribution
from skpro.distributions.truncated import TruncatedDistribution
from skpro.tests.test_switch import run_test_module_changed


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize(
    "distribution",
    [Normal, KernelMixture, QPD_Johnson, TransformedDistribution],
)
def test_truncated_capabilities(distribution):
    """Test that only capabilities exact in the inner distribution are exact."""
    inner = distribution.create_test_instance()
    truncated = TruncatedDistribution(inner, lower=0.1, upper=0.9)

    declared = TruncatedDistribution.get_class_tag("capabilities:exact")
    inner_exact = inner.get_tag("capabilities:exact")
    exact = truncated.get_tag("capabilities:exact")
    approx = truncated.get_tag("capabilities:approx")

    assert exact == [capa for capa in declared if capa in inner_exact]
    assert set(declared) - set(exact) <= set(approx)
