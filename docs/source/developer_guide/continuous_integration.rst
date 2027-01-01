.. _continuous_integration:

Testing and continuous integration
==================================

This page gives a summary of:

* testing for contributors - code style and local testing
* testing for maintainers - continuous integration

If you are a contributor or developer, ensure that you have set
up your developer environment, and installed a
:doc:`development version </installation>`
of ``skpro``.

``skpro`` uses continuous integration (CI) services on GitHub to automatically check
that new pull requests do not break anything and meet code quality
standards such as a common coding style.

.. contents::
   :local:

Local testing
-------------

If you contribute to ``skpro``, the below gives you a guide on how to
test your code locally before you make a pull request.

We recommend:

* set up code quality checks in your local dev IDE
* learn how to use the ``check_estimator`` utility for estimators and ``skpro`` objects
* advanced contributions: ensure you can run the ``pytest`` test suite locally,
  via your dev IDE or console

Prerequisite: local python environment
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Local testing requires a developer setup of ``skpro``.
If you do not have this already, we recommend you to create a new
virtual environment and install an editable development version of ``skpro``,
see :ref:`installation`.

If you have an environment set up already, ensure you have an editable
development version of ``skpro`` with developer dependencies.
To install, if not already installed, run from the root of your local repository clone:

.. code:: bash

   pip install -e ".[dev]"

This installs an editable `development
version <https://pip.pypa.io/en/stable/reference/pip_install/#editable-installs>`__
of ``skpro`` which will include the changes you make,
together with ``pytest`` and the other testing dependencies.

Code quality checks
~~~~~~~~~~~~~~~~~~~

.. _pre-commit: https://pre-commit.com

We use `pre-commit`_ for code quality checks (a process we also refer to as "linting" checks).

We recommend that you also set this up locally, as it will ensure that you never
run into code quality errors when you make your first PR!
These checks run automatically before you make a new commit.
To set up, navigate to the ``skpro`` folder and install our pre-commit configuration:

.. code:: bash

   pre-commit install

pre-commit should now automatically run whenever you make a commit.

For a detailed guide on code quality and linting for developers, see :ref:`coding_standards`.

Testing objects via ``check_estimator``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

For contributions that are localized to estimators or objects, the ``check_estimator``
utility can be used to run all tests for a single estimator, directly from python
and without ``pytest``. For instance, for the ``Normal`` distribution:

.. code:: python

   from skpro.distributions import Normal
   from skpro.utils import check_estimator

   check_estimator(Normal)

For more details, see the
:doc:`estimator development guide </developer_guide/add_estimators>`.

Test suite runs via ``pytest``
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

The test suite can be run locally via `pytest <https://docs.pytest.org/en/latest/>`__,
which ``skpro`` uses for its testing framework.

From a console with ``pytest`` in the path, from the repository root, run:

.. code:: bash

   python -m pytest skpro

or, via `make <https://www.gnu.org/software/make/>`_ (only unix based OS),
which is also how the tests are run in CI:

.. code:: bash

   make test

Developer IDEs such as PyCharm or VS Code will also automatically recognize
the tests via ``pytest``; refer to the documentation of the IDEs for testing
via the embedded graphical user interface.

Note that, by default, only estimators in changed modules are tested, see below.

Only estimators in changed modules are tested by default
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

By default, ``pytest`` runs in differential testing mode: the estimator tests
(for instance, the tests in ``TestAllDistributions`` or ``TestAllEstimators``) are only run for
estimators whose module has changed compared to the ``main`` branch of the
``origin`` remote. This keeps CI runs on pull requests short.

This mode is switched on through the ``--only_changed_modules True`` option, which
is set in the pytest ``addopts`` section of ``setup.cfg``,
and therefore also applies to local runs.

As a consequence, on a branch without changes to any estimator,
no estimators are selected. In this case, ``pytest`` reports that no tests ran,
or estimator tests are collected with the parameter ``NOTSET``,
for instance ``test_shape[NOTSET]``.

To run the tests for all estimators regardless of changes, pass ``--only_changed_modules False``:

.. code:: bash

   python -m pytest skpro/distributions/tests --only_changed_modules False

Note that, locally, ``origin`` usually points to your fork, so changes are
determined relative to the ``main`` branch of your fork.

Useful ``pytest`` commands and options
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

Run the distribution tests for a specific estimator, for instance the ``Normal`` distribution:

.. code:: bash

   python -m pytest skpro/distributions/tests/test_all_distrs.py -k Normal --only_changed_modules False

Run the general estimator tests for a specific estimator of any type:

.. code:: bash

   python -m pytest skpro/tests/test_all_estimators.py -k Normal --only_changed_modules False

Some further options can make local runs faster or easier to debug:

* ``-k`` selects tests whose name contains the given string, so ``-k Normal``
  also selects tests for ``HalfNormal``, ``LogNormal``, and other estimators
  with ``Normal`` in their name.
* ``--no-cov`` skips the coverage report, which is generated by default.
* ``-n 0`` runs tests in a single process; by default, tests are run in parallel
  using ``pytest-xdist`` (``-n auto``), which makes debugging with ``print``
  or a debugger harder.

Running docstring examples
~~~~~~~~~~~~~~~~~~~~~~~~~~

Doctests of estimators in ``skpro`` are run automatically as part of the test suite via ``pytest``.
This allows control of soft dependency imports in doctests,
so that specific doctests are only run if their dependencies are installed.

The following are idiomatic ways to run doctests:

- For testing a single estimator, the ``check_estimator`` utility (see above) can be used.
  The doctest test is the test with name ``"test_doctest_examples"``.

- To run doctests of all estimators, run from the root directory:

  .. code:: bash

     python -m pytest skpro/tests/test_all_estimators.py::TestAllObjects::test_doctest_examples --only_changed_modules False

Continuous integration
----------------------

Infrastructure overview
~~~~~~~~~~~~~~~~~~~~~~~

This section gives an overview of the infrastructure and continuous
integration services we use.

.. list-table::
   :widths: 25 25 50
   :header-rows: 1

   * - Platforms
     - Operation
     - Configuration
   * - `GitHub Actions <https://docs.github.com/en/actions>`__
     - Build/test/distribute on Linux, MacOS and Windows, run code quality checks
     - `.github/workflows/ <https://github.com/sktime/skpro/blob/main/.github/workflows/>`__
   * - `Read the Docs <https://readthedocs.org>`__
     - Build/deploy documentation
     - `.readthedocs.yml <https://github.com/sktime/skpro/blob/main/.readthedocs.yml>`__
   * - `Codecov <https://codecov.io>`__
     - Test coverage
     - `.github/.codecov.yml <https://github.com/sktime/skpro/blob/main/.github/.codecov.yml>`__, `.coveragerc <https://github.com/sktime/skpro/blob/main/.coveragerc>`__

Additional scripts used for building and testing can be found in
`build_tools/ <https://github.com/sktime/skpro/tree/main/build_tools>`__.

Continuous integration on pull requests
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

When a pull request is opened or updated, the code quality checks and the tests
are run automatically on GitHub Actions, on several operating systems and python versions.
As in local runs, only the estimators in modules changed by the pull request are tested.
In addition, estimators that require their own environment
are tested separately, with their soft dependencies installed.

The results can be found in the "Checks" tab of the pull request.

Test coverage
~~~~~~~~~~~~~

.. _codecov: https://codecov.io
.. _coverage: https://coverage.readthedocs.io/
.. _pytest-cov: https://github.com/pytest-dev/pytest-cov

We use `coverage`_, the `pytest-cov`_ plugin, and `codecov`_ for test coverage.
