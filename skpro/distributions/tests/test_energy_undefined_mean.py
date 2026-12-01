"""Tests that energy is infinite for distributions without a mean."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pytest

from skpro.registry import all_objects
from skpro.tests.test_switch import run_test_module_changed

UNDEFINED_MEAN = [
    cls
    for cls in all_objects(object_types="distribution", return_names=False)
    if "mean" in (cls.get_class_tag("capabilities:undefined", None) or [])
]


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("cls", UNDEFINED_MEAN, ids=lambda cls: cls.__name__)
def test_energy_infinite_without_mean(cls):
    """Energy is infinite if the mean does not exist, since E|X| is infinite."""
    for d in cls.create_test_instances_and_names()[0]:
        assert np.all(np.isposinf(np.asarray(d.energy(), dtype=float)))
        assert np.all(np.isposinf(np.asarray(d.energy(0.5), dtype=float)))
