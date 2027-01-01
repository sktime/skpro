"""Tests that energy is infinite where the mean is not finite."""
# copyright: skpro developers, BSD-3-Clause License (see LICENSE file)

import numpy as np
import pandas as pd
import pytest

from skpro.distributions import LogLaplace
from skpro.registry import all_objects
from skpro.tests.test_switch import run_test_module_changed


def _mean_undefined_or_exact(cls):
    undefined = cls.get_class_tag("capabilities:undefined", None) or []
    exact = cls.get_class_tag("capabilities:exact", None) or []
    return "mean" in undefined or "mean" in exact


CLASSES = [
    cls
    for cls in all_objects(object_types="distribution", return_names=False)
    if _mean_undefined_or_exact(cls)
]


def _rows_without_finite_mean(d):
    n_rows = 1 if d.ndim == 0 else d.shape[0]
    undefined = d.get_tag("capabilities:undefined", None, raise_error=False)
    if "mean" in (undefined or []):
        return np.ones(n_rows, dtype=bool)
    n_cols = 1 if d.ndim == 0 else d.shape[1]
    mean = np.asarray(d.mean(), dtype=float).reshape(n_rows, n_cols)
    return ~np.isfinite(mean).all(axis=1)


def test_classes_found():
    """Classes with an undefined, or exact and infinite, mean are collected."""
    names = {cls.__name__ for cls in CLASSES}
    assert {"Cauchy", "Levy", "GeneralizedPareto", "LogLaplace"} <= names


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
@pytest.mark.parametrize("cls", CLASSES, ids=lambda cls: cls.__name__)
def test_energy_infinite_without_finite_mean(cls):
    """Energy is infinite in the rows where the mean is not finite."""
    for d in cls.create_test_instances_and_names()[0]:
        inf_rows = _rows_without_finite_mean(d)
        if not inf_rows.any():
            continue
        for energy in [d.energy(), d.energy(0.5)]:
            energy = np.asarray(energy, dtype=float).ravel()
            assert np.all(np.isposinf(energy[inf_rows]))


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_energy_finite_rows_unchanged():
    """Rows with a finite mean keep their energy if another row has none."""
    d = LogLaplace(scale=[[1.0], [2.0]], index=[0, 1], columns=["a"])
    assert list(_rows_without_finite_mean(d)) == [True, False]

    energy = np.asarray(d.energy(0.5), dtype=float).ravel()
    energy_row = np.asarray(d.iloc[[1]].energy(0.5), dtype=float).ravel()
    assert np.isposinf(energy[0])
    np.testing.assert_allclose(energy[1], energy_row[0])


@pytest.mark.skipif(
    not run_test_module_changed("skpro.distributions"),
    reason="run only if skpro.distributions has been changed",
)
def test_energy_zero_rows():
    """Energy of a distribution without rows is empty, also for an exact mean."""
    d = LogLaplace(scale=[[1.0], [2.0]], index=[0, 1], columns=["a"]).iloc[[]]
    x = pd.DataFrame([[0.5], [0.5]], index=[0, 1], columns=["a"]).iloc[[]]
    assert len(d.energy()) == 0
    assert len(d.energy(x)) == 0
