.. _outlier_ref:

Outlier detection
=================

The :mod:`skpro.outlier` module contains outlier detectors based on
probabilistic regressors: a sample is an outlier if its observed value is unusual,
given its predictive distribution.

The detectors can be used with any ``skpro`` probabilistic regressor.
Their interface follows the conventions of ``pyod``.

All outlier detectors in ``skpro`` can be listed using the
``skpro.registry.all_objects`` utility,
using ``object_types="outlier_detector"``, optionally filtered by tags.
Valid tags can be listed using ``skpro.registry.all_tags``.


Detectors
---------

.. currentmodule:: skpro.outlier

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    DensityOutlierDetector
    LossOutlierDetector
    QuantileOutlierDetector


Base
----

.. currentmodule:: skpro.outlier.base

.. autosummary::
    :toctree: auto_generated/
    :template: class.rst

    BaseOutlierDetector
