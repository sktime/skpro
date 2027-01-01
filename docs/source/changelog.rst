=========
Changelog
=========

All notable changes to this project beginning with version 1.0.0 are
documented in this file. The format is based on
`Keep a Changelog <https://keepachangelog.com/en/1.0.0/>`_ and we adhere
to `Semantic Versioning <https://semver.org/spec/v2.0.0.html>`_. The source
code for all `releases <https://github.com/sktime/skpro/releases>`_
is available on GitHub.

You can also subscribe to ``skpro``'s
`PyPi release <https://libraries.io/pypi/skpro>`_.

For planned changes and upcoming releases, see roadmap in the
`issue tracker <https://github.com/sktime/skpro/issues>`_.


[2.16.3] - 2027-01-01
=====================

Feature and maintenance update. ``numpy 2.6`` compatibility.

Enhancements
~~~~~~~~~~~~

* [ENH] add ``test_non_state_changing_method_contract`` for ``predict`` methods being non-mutating, to ``TestAllRegressors`` (:pr:`1566`) :user:`fkiraly`

Fixes
~~~~~

* [BUG] fix ``OnlineRefitEveryN`` discarding batches smaller than ``N`` (:pr:`1512`) :user:`ARYAN10227`
* [BUG] ``EmpiricalCoverage`` excludes interval endpoints (:pr:`1516`) :user:`Sukhesh-Garg07`
* [BUG] fix ``bw_isj_1d`` bandwidth being too small and dependent on the units of ``y`` (:pr:`1524`) :user:`ashike24`
* [BUG] fix ``NGBoostSurvival`` ignoring user-set natural_gradient param (:pr:`1546`) :user:`Yasser-Ameur`
* [BUG] fix ``BayesianConjugateLinearRegressor.update`` being ignored in pipelines and skipping input checks (:pr:`1550`) :user:`Darsh-Nandu`
* [BUG] fix ``OnlineBatchMixture`` failing if only some pooled batches have censoring data (:pr:`1555`) :user:`Saurav-Gupta-9741`

Maintenance
~~~~~~~~~~~

* [MNT] bump ``numpy`` core dependency bound to ``numpy<2.7`` (:pr:`1547`) :user:`fkiraly`
* [MNT] fix invalid json in ``.all-contributorsrc`` (:pr:`1567`) :user:`jahandadirfan`

Documentation
~~~~~~~~~~~~~

* [DOC] Correct max_features defaults for the survival forests (:pr:`1527`) :user:`chang-pro`
* [DOC] add formula docs to Cauchy distribution (#1120) (:pr:`1519`) :user:`atharvdeshmukh07`
* [DOC] Add explicit formulae via _formula_docs for Alpha (:pr:`1529`) :user:`Somanshu-Jha`

Contributors
~~~~~~~~~~~~

:user:`ARYAN10227`,
:user:`ashike24`,
:user:`atharvdeshmukh07`,
:user:`chang-pro`,
:user:`Darsh-Nandu`,
:user:`fkiraly`,
:user:`Saurav-Gupta-9741`,
:user:`Somanshu-Jha`,
:user:`Sukhesh-Garg07`,
:user:`Yasser-Ameur`


[2.16.2] - 2026-12-20
=====================

Feature and maintenance update. ``scikit-learn 1.10`` compatibility.

Enhancements
~~~~~~~~~~~~

* [ENH] Arcsine distribution using SciPy adapter (:pr:`1414`) :user:`stackSentinel-32`
* [ENH] Generalized Extreme Value (GEV) distribution (:pr:`1401`) :user:`PraptiPatra`
* [ENH] Implement closed-form energy computations for Geometric distribution (:pr:`1415`) :user:`stackSentinel-32`
* [ENH] ``Maxwell`` distribution (:pr:`1396`) :user:`khushiYadav-01`

Fixes
~~~~~

* [BUG] Avoid mutating state during prediction in 4 regressors (:pr:`1403`) :user:`tejas004s`
* [BUG] fix ``MultipleQuantileRegressor`` default ignoring ``alpha``, use quantile loss (:pr:`1409`) :user:`sohammishra864-wq`
* [BUG] fix BaseDistribution.tail for negative n (:pr:`1413`) :user:`ShreyanshuGhosh`

Maintenance
~~~~~~~~~~~

* [MNT] raise ``scikit-learn`` bound to ``scikit-learn<1.11.0`` (:pr:`1391`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`khushiYadav-01`,
:user:`PraptiPatra`,
:user:`ShreyanshuGhosh`,
:user:`sohammishra864-wq`,
:user:`stackSentinel-32`,
:user:`tejas004s`


[2.16.1] - 2026-12-06
=====================

Feature, bugfix, documentation, and maintenance update. Python 3.10 End-of-life.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``skpro`` now no longer supports ``Python 3.10``, after end-of-life.
* ``skpro`` now supports ``pandas 3.1.X``.

Enhancements
~~~~~~~~~~~~

* [ENH] skip doctest printout checks in Gumbel distribution doctests due to version inconsistency in printing (:pr:`1273`) :user:`fkiraly`
* [ENH] stable ``Normal`` survival in upper tail via erfc (:pr:`1258`) :user:`Souravrajvi0`
* [ENH] add ``tests:vm`` tag to ``lifelines`` interfaced estimators (:pr:`1328`) :user:`fkiraly`
* [ENH] tag registry upgrade - full tag documentation, ``user_facing`` field, ``env_marker`` tag (:pr:`1183`) :user:`adity1raut`
* [ENH] add ``tests:specific`` mechanism for VM-based running of estimator specific tests (:pr:`1179`) :user:`adity1raut`
* [ENH] Underestimate indicator and overestimate indicator for quantile prediction metrics (:pr:`1255`) :user:`fkiraly`
* [ENH] for ``scikit-survival`` and ``lifelines`` 3rd party estimators, add private base classes to watched libraries to on-change tests (:pr:`1337`) :user:`fkiraly`

Fixes
~~~~~

* [BUG] fix ``predict_quantiles`` default from ``predict_interval`` mixing up variables for multioutput ``y`` (:pr:`1211`) :user:`VividhDesign`
* [BUG] fix ``MeanScale.mean`` ignoring the scale parameter (:pr:`1188`) :user:`VividhDesign`
* [BUG] Fix ``Pareto`` ``_pdf`` and ``_log_pdf`` returning nonzero values outside support (:pr:`968`) :user:`ANANYA542`
* [BUG] Fix ``ZeroInflated`` capability tags filtering and add ``pdf`` capabilities (:pr:`1244`) :user:`Aadrit555`
* [BUG] fix scalar ``Mixture`` ignoring weights in ``mean``, ``var``, ``pdf`` and ``cdf`` (:pr:`1193`) :user:`VividhDesign`
* [BUG] fix ``sksurv`` (``scikit-survival``) adapter failures for newer ``scikit-survival`` versions (:pr:`1226`) :user:`Mr-Neutr0n`
* [BUG] fix ``TDistribution`` energy for ``df <= 1`` and for small scale (:pr:`1230`) :user:`G26karthik`
* [BUG] prevent generic ppf fallback from hanging on invalid probabilities (:pr:`1236`) :user:`Sneha72893`
* [BUG] fix variable order in default ``_predict_quantiles`` from ``_predict_interval`` (:pr:`1213`) :user:`bernalalexis-try`
* [BUG] fix ``_approx_derivative`` missing division by step size (:pr:`1200`) :user:`havinash-007`
* [BUG] fix ``InverseGamma``, ``InverseGaussian``, ``LogGamma`` and ``TruncatedNormal`` energy averaging instead of summing over columns (:pr:`1272`) :user:`WeiLiuu`
* [BUG] fix ``NormalMixture`` energy to use the component means (:pr:`1209`) :user:`Mudassiruddin7`
* [BUG] fix ``AFTLogNormal`` passing exponentiated ``mu`` to ``LogNormal`` (:pr:`1293`) :user:`sshivanshg`
* [BUG] fix ``AUCalibration`` comparing cdf ranks to row positions instead of cdf values to ranks (:pr:`1283`) :user:`SajalDevX`
* [BUG] fix ``test_unhooked_clean_fallback`` and ``test_placeholder_removal_universal`` never failing (:pr:`1331`) :user:`pratham-vd`
* [BUG] fix incorrect argument in ``GAMRegressor`` tests (:pr:`1336`) :user:`fkiraly`
* [BUG] fix ``lifelines`` adapter ``predict_proba`` failing on read-only survival function under ``pandas 3`` (:pr:`1317`) :user:`pratham-vd`

Documentation
~~~~~~~~~~~~~

* [DOC] add usage example to SPLL survival metric docstring (:pr:`1182`) :user:`cnYui`
* [DOC] improve formatting of metrics docstring for ``multioutput`` output parameter (:pr:`1264`) :user:`fkiraly`
* [DOC] remove broken Hadlock dissertation links in QPD; replace by literature reference (:pr:`1267`) :user:`fkiraly`
* [DOC] add explicit formulae to docstrings of ``Triangular`` distribution (:pr:`1144`) :user:`adity1raut`
* [DOC] add usage example to ``ConcordanceHarrell`` docstring (:pr:`1177`) :user:`SajalDevX`
* [DOC] explicit formula docs for TDistribution (#1120) (:pr:`1227`) :user:`AliaaNasser7`
* [DOC] add usage example to AUCalibration docstring (:pr:`1175`) :user:`cnYui`
* [DOC] add explicit formulae to docstrings of TruncatedPareto distribution (:pr:`1174`) :user:`AliaaNasser7`
* [DOC] usage example in ``GLMRegressor`` docstring (:pr:`1157`) :user:`cnYui`
* [DOC] Add docstring examples to some regression estimators (:pr:`1140`) :user:`Ayushagrawal-cse`
* [DOC] add usage examples to OnlineRefit and OnlineRefitEveryN docstrings (:pr:`1148`) :user:`cnYui`
* [DOC] add usage examples to ``ConditionUncensored`` and ``FitUncensored`` (:pr:`1198`) :user:`spearb0lt`
* [DOC] add explicit formulae to docstrings of Delta distribution (:pr:`1197`) :user:`AliaaNasser7`
* [DOC] usage example in ``LinearizedLogLoss`` docstring (:pr:`1176`) :user:`cnYui`
* [DOC] add explicit formulae to docstrings of ``ChiSquared`` distribution (:pr:`1206`) :user:`spearb0lt`
* [DOC] add explicit formulae to docstrings of ``Gamma`` distribution (:pr:`1300`) :user:`pratham-vd`
* [DOC] add explicit formulae to docstrings of ``Erlang`` distribution (:pr:`1320`) :user:`MohamedO6`
* [DOC] add explicit formulae to docstrings of ``LogNormal``, ``Beta`` and ``Poisson`` distributions (:pr:`1275`) :user:`spearb0lt`
* [DOC] remove phantom `bound` parameter from `CyclicBoosting` (:pr:`1288`) :user:`dylanpulver`
* [DOC] add usage example to ``AFTLogNormal`` docstring (:pr:`1301`) :user:`anikethinge`
* [DOC] add usage example to ``AFTWeibull`` docstring (:pr:`1302`) :user:`anikethinge`
* [DOC] add explicit formulae to ``_formula_docs`` for ``Binomial``, ``NegativeBinomial`` and ``Skellam`` (:pr:`1329`) :user:`spearb0lt`
* [DOC] add explicit formulae to docstrings of ``Levy`` distribution (:pr:`1333`) :user:`MohamedO6`
* [DOC] add usage example to ``CoxPH`` docstring (:pr:`1306`) :user:`anikethinge`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps-dev): Update ``polars`` requirement from ``<1.45.0`` to ``<2.1.0`` (:pr:`1210`) :user:`dependabot[bot]`
* [MNT] raise ``pandas`` bound to ``pandas<3.2.0`` (:pr:`1261`) :user:`fkiraly`
* [MNT] remove support for python 3.10 after end-of-life (:pr:`1262`) :user:`fkiraly`
* [MNT] raise ``polars`` soft dependency bound to ``polars<2.2.0`` (:pr:`1263`) :user:`fkiraly`
* [MNT] raise ``polars`` soft dependency bound to ``polars<2.3.0`` (:pr:`1265`) :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update ``sphinx-design`` requirement from ``<0.7.0`` to ``<0.9.0`` (:pr:`1266`) :user:`dependabot[bot]`
* [MNT] skip linkcheck artifact upload on ``pull_request`` runs (:pr:`1286`) :user:`Me-Priyank`

Contributors
~~~~~~~~~~~~

:user:`Aadrit555`,
:user:`adity1raut`,
:user:`AliaaNasser7`,
:user:`ANANYA542`,
:user:`anikethinge`,
:user:`Ayushagrawal-cse`,
:user:`bernalalexis-try`,
:user:`cnYui`,
:user:`dylanpulver`,
:user:`fkiraly`,
:user:`G26karthik`,
:user:`havinash-007`,
:user:`Me-Priyank`,
:user:`MohamedO6`,
:user:`Mr-Neutr0n`,
:user:`Mudassiruddin7`,
:user:`pratham-vd`,
:user:`SajalDevX`,
:user:`Sneha72893`,
:user:`Souravrajvi0`,
:user:`spearb0lt`,
:user:`sshivanshg`,
:user:`VividhDesign`,
:user:`WeiLiuu`


[2.16.0] - 2026-09-27
=====================

Python 3.15 and ``pandas 3`` compatibility update.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``skpro`` now supports ``Python 3.15``.
* The ``cyclic_boosting`` package is now maintained in ``skpro.libs``.
  ``cyclic_boosting`` is no longer a soft dependency of the ``CyclicBoosting`` regressor.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Inconsistent naming of "distribution" type arguments in various regressors has
been changed to ``dist``. The old argument names have now been removed.

Users should update their code to use ``dist`` instead of ``distribution`` or
``distr_type``, in regressors ``ResidualDouble``, ``CyclicBoosting``,
``OndilOnlineGamlss``, ``GLMRegressor``, and ``GlumRegressor``.

Enhancements
~~~~~~~~~~~~

* [ENH] ensure conditional execution of object-specific tests (:pr:`1143`) :user:`adity1raut`
* [ENH] make string coercion in ``scikit-learn`` adapter ``pandas 3`` compatible (:pr:`1147`) :user:`fkiraly`
* [ENH] upgraded ``craft`` utility, namespace hook (:pr:`1169`) :user:`fkiraly`
* [ENH] Fork ``cyclic_boosting`` package into ``skpro`` and update ``NumPy`` compatibility (:pr:`1092`) :user:`utsab345`

Documentation
~~~~~~~~~~~~~

* [DOC] add usage examples to ``ARDRegression`` and ``BayesianRidge`` docstrings (:pr:`1139`) :user:`cnYui`
* [DOC] add explicit formulae to docstrings of Pareto distribution (:pr:`1156`) :user:`AliaaNasser7`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Bump ``actions/setup-python`` from ``6`` to ``7`` (:pr:`1141`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``sphinx-gallery`` requirement from ``<0.22.0`` to ``<0.23.0`` (:pr:`1159`) :user:`dependabot[bot]`
* [MNT] add historical dependencies test matrix (:pr:`1163`) :user:`fkiraly`
* [MNT] python 3.15 support and testing (:pr:`1162`) :user:`fkiraly`
* [MNT] dependency upper bound monitor (:pr:`1170`) :user:`fkiraly`
* [MNT] 2.16.0 deprecations and change actions (:pr:`1167`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`adity1raut`,
:user:`AliaaNasser7`,
:user:`cnYui`,
:user:`fkiraly`,
:user:`utsab345`


[2.15.1] - 2026-09-11
=====================

Patch with dependency bound updates.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``scikit-learn`` bounds have been updated to ``>=0.24.0,<1.10.0``.
* ``numpy`` bounds have been updated to ``>=1.21.0,<2.5``.


[2.15.0] - 2026-09-10
=====================

Highlights
~~~~~~~~~~

* multiple new distribution fitters (:pr:`1110`) :user:`patelchaitany`
* ``NaiveProbaRegressor`` using distribution fitter (:pr:`1108`) :user:`patelchaitany`
* ``StackingProbaRegressor`` - probabilistic stacking ensemble (:pr:`1075`) :user:`Ashish-Kumar-Dash`

Enhancements
~~~~~~~~~~~~

* [ENH] ``StackingProbaRegressor`` - probabilistic stacking ensemble (:pr:`1075`) :user:`Ashish-Kumar-Dash`
* [ENH] Add ``distfitter`` scitype to base class registry (:pr:`1093`) :user:`utsab345`
* [ENH] Add ``__dynamic_tags__`` and ``__post_init__`` to base framework (:pr:`1094`) :user:`utsab345`
* [ENH] robustify ``__post_init__`` contract, move constructor code to ``__post_init__`` (:pr:`1103`) :user:`fkiraly`
* [ENH] Add formula docstring injection hooks for distribution methods (:pr:`698`) :user:`Tusharjamdade`
* [ENH] Implement dynamic docstring formula injection for distributions (:pr:`1024`) :user:`KaranSinghDev`, :user:`fkiraly`
* [ENH] add test that all classes have docstrings and at least one doctest example (:pr:`1121`) :user:`fkiraly`
* [ENH] Move docstring formula injection tests to ``TestAllDistributions`` (:pr:`1127`) :user:`fkiraly`
* [ENH] ``Triangular`` distribution via ``_ScipyAdapter`` with exact energy (:pr:`1116`) :user:`Ashish-Kumar-Dash`
* [ENH] expand distfitter module with 5 new distribution fitters (:pr:`1110`) :user:`patelchaitany`
* [ENH] ``NaiveProbaRegressor`` using distribution fitter (:pr:`1108`) :user:`patelchaitany`
* [ENH] ``TruncatedPareto``: add closed-form ``mean`` and ``var`` (:pr:`1114`) :user:`binggao1230`
* [ENH] add tag skip mechanism to test framework, skip estimators with missing docstrings (:pr:`1133`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Bump ``actions/setup-node`` from ``6`` to ``7`` (:pr:`1112`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump ``actions/setup-python`` from ``6`` to ``7`` (:pr:`1113`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update polars requirement from ``<1.43.0`` to ``<1.44.0`` (:pr:`1115`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update scikit-base requirement from ``<1.1.0,>=0.6.1`` to ``>=0.6.1,<1.2.0`` (:pr:`1117`) :user:`dependabot[bot]`
* [MNT] remove extraneous material from package wheel (:pr:`1128`) :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update polars requirement from ``<1.44.0`` to ``<1.45.0`` (:pr:`1131`) :user:`dependabot[bot]`
* [MNT] add documentation link checker to CI (:pr:`1130`) :user:`siddharth7113`

Documentation
~~~~~~~~~~~~~

* [DOC] distribution fitters API reference (:pr:`1099`) :user:`fkiraly`
* [DOC] fix ``MultipleQuantileRegressor`` docstring formatting issues (:pr:`1107`) :user:`fkiraly`
* [DOC] Fix Histogram docstring formatting (:pr:`1101`) :user:`Kushagra651`
* [DOC] fix docstring example formatting in distributions (:pr:`1118`) :user:`fkiraly`
* [DOC] add distribution formula hooks to extension template (:pr:`1119`) :user:`fkiraly`
* [DOC] Fix typo in introduction.rst: correct "hyperparamter" to "hyperparameter" (:pr:`985`) :user:`AMAN-sharma07`
* [DOC] Add formula docs for ``Uniform`` distribution (:pr:`1123`) :user:`Vidit-lab`
* [DOC] add ``Gompertz`` to distributions API reference (:pr:`1125`) :user:`Ashish-Kumar-Dash`
* [DOC] add explicit formulae to _formula_docs for Logistic and Weibull distributions (:pr:`1124`) :user:`itsnevu`
* [DOC] add missing ``Examples`` sections to distribution docstrings (:pr:`1126`) :user:`Ashish-Kumar-Dash`

Fixes
~~~~~

* [BUG] fix Bayesian regressors overwriting ``__init__`` parameters (:pr:`1104`) :user:`molloyzak13`
* [BUG] fix ``test_discrete_pmf_plotting`` failing (:pr:`1106`) :user:`Mr-Neutr0n`
* [BUG] burr iii implementation was using the wrong ``scipy`` method (:pr:`953`) :user:`hrshx3o5o6`
* [BUG] fix missing ``Cauchy`` import in distributions ``__init__`` (:pr:`1122`) :user:`Ashish-Kumar-Dash`

Contributors
~~~~~~~~~~~~

:user:`AMAN-sharma07`,
:user:`Ashish-Kumar-Dash`,
:user:`binggao1230`,
:user:`fkiraly`,
:user:`hrshx3o5o6`,
:user:`itsnevu`,
:user:`KaranSinghDev`,
:user:`Kushagra651`,
:user:`molloyzak13`,
:user:`Mr-Neutr0n`,
:user:`patelchaitany`,
:user:`siddharth7113`,
:user:`Tusharjamdade`,
:user:`utsab345`,
:user:`Vidit-lab`


[2.14.0] - 2026-07-01
=====================

Highlights
~~~~~~~~~~

* distribution fitters - framework and first examples (:pr:`924`) :user:`patelchaitany`
* ``VotingProbaRegressor`` - heterogeneous ensemble compositor (:pr:`1069`) :user:`Ashish-Kumar-Dash`
*  ``HistogramQPD`` - histogram quantile-parametrized distribution (:pr:`1078`) :user:`siddharth7113`
* added online ``update`` to ``BaggingRegressor`` (:pr:`1064`) :user:`patelchaitany`
* ``Gumbel`` (Type I Extreme Value) probability distribution (:pr:`840`) :user:`direkkakkar319-ops`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

A new object type, distribution fitter (``distfitter``), has been added to ``skpro``.
An extension template is available in ``extension_templates``.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Inconsistent naming of "distribution" type arguments in various regressors has
been changed to ``dist``. The old argument names are still accepted,
but will be removed in version 2.16.0.
Users should update their code to use ``dist`` instead of ``distribution`` or
``distr_type``, in regressors ``ResidualDouble``, ``CyclicBoosting``,
``OndilOnlineGamlss``, ``GLMRegressor``, and ``GlumRegressor``.

Enhancements
~~~~~~~~~~~~

* [ENH] ``VotingProbaRegressor`` - heterogeneous ensemble compositor (:pr:`1069`) :user:`Ashish-Kumar-Dash`
* [ENH] distribution fitters - framework and first examples (:pr:`924`) :user:`patelchaitany`
* [ENH] ``Gumbel`` (Type I Extreme Value) probability distribution (:pr:`840`) :user:`direkkakkar319-ops`
* [ENH] ``HistogramQPD`` - histogram quantile-parametrized distribution (:pr:`1078`) :user:`siddharth7113`
* [ENH] add online update to ``BaggingRegressor`` (:pr:`1064`) :user:`patelchaitany`
* [ENH] all regressors to use ``dist`` kwarg for distribution inputs (:pr:`1008`) :user:`joshdunnlime`

Fixes
~~~~~

* [BUG] Fixing bounds in ``cdf`` in ``TruncatedDistribution``  (:pr:`1081`) :user:`siddharth7113`
* [BUG] fix ``HalfNormal``, ``HalfCauchy``, ``HalfLogistic`` passing scale as positional arg (:pr:`940`) :user:`ANANYA542`
* [BUG] fix ``HalfCauchy`` scipy mapping and add dedicated tests (towards #22) (:pr:`954`) :user:`kunal14901`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Bump ``codecov/codecov-action`` from ``6`` to ``7`` (:pr:`1067`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``sphinx-gallery`` requirement from ``<0.21.0`` to ``<0.22.0`` (:pr:`1061`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``sphinx-issues`` requirement from ``<6.0.0`` to ``<7.0.0`` (:pr:`1060`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update ``polars`` requirement from ``<1.37.0`` to ``<1.42.0`` (:pr:`1063`) :user:`dependabot[bot]`
* [MNT] move frozen 2024 dependencies test to ``uv`` dependency freeze mechanism from dedicated depset (:pr:`1070`) :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update ``polars`` requirement from ``<1.42.0`` to ``<1.43.0`` (:pr:`1080`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump ``actions/checkout`` from ``6`` to ``7`` (:pr:`1074`) :user:`dependabot[bot]`
* [MNT] lint ``distributions`` import (:pr:`1089`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] update installation guide (:pr:`1058`) :user:`anhtnt90dev`
* [DOC] add missing ``Gumbel`` distribution to distributions API reference (:pr:`1088`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`ANANYA542`,
:user:`anhtnt90dev`,
:user:`Ashish-Kumar-Dash`,
:user:`direkkakkar319-ops`,
:user:`fkiraly`,
:user:`joshdunnlime`,
:user:`kunal14901`,
:user:`patelchaitany`,
:user:`siddharth7113`


[2.13.0] - 2026-05-30
=====================

Highlights
~~~~~~~~~~

* ``OnlineBatchMixture`` online mixture regression (:pr:`900`) :user:`patelchaitany`
* new ``update`` capability in ``GridSearchCV`` and ``RandomizedSearchCV`` (:pr:`1053`) :user:`patelchaitany`
* MDN regressor: Improved Losses (:pr:`1042`) :user:`joshdunnlime`
* Gompertz distribution (:pr:`1043`) :user:`smilingprogrammer`

Enhancements
~~~~~~~~~~~~

* [ENH] Refactor ``CyclicBoosting`` to eliminate feature validation code duplication (:pr:`917`) :user:`MayankSharma-2812`
* [ENH] ``OnlineBatchMixture`` online mixture regression (:pr:`900`) :user:`patelchaitany`
* [ENH] Remove redundant method overrides in ``Skellam`` and ``FDist`` (:pr:`963`) :user:`ANANYA542`
* [ENH] Deduplicate ``_random_ss_ix`` helper function (:pr:`1004`) :user:`krsatyamthakur-droid`
* [ENH] Migrate base class registry to a class based structure and lookup logic (:pr:`925`) :user:`codeit-ronit`
* [ENH] Refactor metric classes to one class per file (:pr:`1035`) :user:`fkiraly`
* [ENH] Gompertz distribution (:pr:`1043`) :user:`smilingprogrammer`
* [ENH] MDN Improved Losses (:pr:`1042`) :user:`joshdunnlime`
* [ENH] Added ``update`` capability in ``GridSearchCV`` and ``RandomizedSearchCV`` (:pr:`1053`) :user:`patelchaitany`

Fixes
~~~~~

* [BUG] Fix GeneralizedPareto ``__dict__`` hack causing sklearn.clone() to return wrong parametersc (:pr:`893`) :user:`direkkakkar319-ops`
* [BUG] Fix wrong chi-squared identity in ``ChiSquared._energy_x`` (:pr:`965`) :user:`ANANYA542`
* [BUG] Fix incorrect handling of negative ``n`` in ``BaseDistribution.head`` (:pr:`923`) :user:`mohityadav8`
* [BUG] Fix missing negative sign in SPLL metric calculates negative loss for censored data (:pr:`1032`) :user:`KaranSinghDev`
* [BUG] Fix operator precedence in ``Histogram._check_single_array_distr`` (:pr:`1031`) :user:`Unknown-Shiva`
* [BUG] Use ``pdf`` instead of ``log_pdf`` in ``SquaredDistrLoss`` (:pr:`935`) :user:`Mahaveerjain-18`, :user:`MayankSharma-2812`
* [BUG] Fix ``SquaredDistrLoss``: use pdf instead of log_pdf in loss formula (:pr:`937`) :user:`MayankSharma-2812`

Maintenance
~~~~~~~~~~~

* [MNT] in release workflow, require ``check_tag`` before releasing (:pr:`920`) :user:`fkiraly`
* [MNT] Remove legacy test utilities module (#908) (:pr:`946`) :user:`krsatyamthakur-droid`
* [MNT] [Dependabot](deps): Bump codecov/codecov-action from 5 to 6 (:pr:`1000`) :user:`dependabot[bot]`
* [MNT] Fix project URLs in ``pyproject.toml`` (:pr:`1007`) :user:`kabirvashisht4-glitch`
* [MNT] allow ``scikit-base<1.1`` in the dependencies (:pr:`1040`) :user:`fkiraly`
* [MNT] add empty ``CONTRIBUTORS.md`` to initialize contributors workflow (:pr:`1044`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Bump actions/dependency-review-action from 4 to 5 (:pr:`1048`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] Add missing ``LogNormal`` distribution to API reference (:pr:`992`) :user:`maniktyagi04`
* [DOC] delete dead documentation page docs/introduction.rst (:pr:`1026`) :user:`kabirvashisht4-glitch`
* [DOC] Fix broken link in dependencies.rst (:pr:`1034`) :user:`kabirvashisht4-glitch`

Contributors
~~~~~~~~~~~~

:user:`ANANYA542`,
:user:`codeit-ronit`,
:user:`direkkakkar319-ops`,
:user:`fkiraly`,
:user:`joshdunnlime`,
:user:`kabirvashisht4-glitch`,
:user:`KaranSinghDev`,
:user:`krsatyamthakur-droid`,
:user:`Mahaveerjain-18`,
:user:`maniktyagi04`,
:user:`MayankSharma-2812`,
:user:`mohityadav8`,
:user:`patelchaitany`,
:user:`smilingprogrammer`,
:user:`Unknown-Shiva`


[2.12.0] - 2026-03-14
=====================

Highlights
~~~~~~~~~~

* Nadaraya Watson CDE regressor (:pr:`772`) :user:`patelchaitany`
* Mixture Density Network regressor (:pr:`796`) :user:`joshdunnlime`
* ``KernelMixture`` distribution for kernel density estimation (:pr:`721`) :user:`amaydixit11`
* performance improvements in ``EnbpiRegressor`` (:pr:`704`) :user:`marrov`
* zero-inflated probability distribution compositor (:pr:`648`) :user:`Khushmagrawal`
* new probability distributions: BurrIII, BurrXII, Cauchy, FDist, FatigueLife,
  GeneralizedPareto, Gumbel, Levy, Rayleigh,
  Skellam, TruncatedPareto (:pr:`690`, :pr:`728`, :pr:`754`, :pr:`778`)
  :user:`an1k3sh`, :user:`arnavk23`, :user:`KaranSinghDev`, :user:`patelchaitany`

Enhancements
~~~~~~~~~~~~

* [ENH] Add explicit energy computations for multiple distributions (:pr:`688`) :user:`arnavk23`
* [ENH] Add BurrIII, BurrXII, FDist, FatigueLife, GeneralizedPareto, Levy, Skellam, TruncatedPareto distributions (:pr:`690`) :user:`arnavk23`
* [ENH] in ``XGBoostLSS``, expose underlying parameters when ``n_trail=0`` (:pr:`672`) :user:`joshdunnlime`
* [ENH] Optimize ``EnbpiRegressor`` through faster sampling in ``Empirical`` (:pr:`704`) :user:`marrov`
* [ENH] analytic computations for energy of some distributions (:pr:`691`) :user:`arnavk23`
* [ENH] ``_pmf_support`` method for ``BaseDistribution`` returning inspectable mass support (:pr:`711`) :user:`arnavk23`
* [ENH] zero-inflated distribution (:pr:`648`) :user:`Khushmagrawal`
* [ENH] systematically move distribution author credits to tag system (:pr:`774`) :user:`fkiraly`
* [ENH] Cauchy probability distribution (:pr:`754`) :user:`patelchaitany`
* [ENH] exact ``_log_pdf`` for ``Uniform`` distribution (:pr:`784`) :user:`Ashish-Kumar-Dash`
* [ENH] ``KernelMixture`` distribution for kernel density estimation (:pr:`721`) :user:`amaydixit11`
* [ENH] Delete dead code in legacy module ``utils.py`` (:pr:`823`) :user:`Ahmed-Zahran02`
* [ENH] Refactor registry tags to class-based system  (:pr:`769`) :user:`codeit-ronit`
* [ENH] Gumbel Left and Gumbel Right Distributions (:pr:`728`) :user:`an1k3sh`
* [ENH] ``MDNRegressor`` (Mixture Density Network) (:pr:`796`) :user:`joshdunnlime`
* [ENH] Extend ``KernelMixture`` to support 2D per-instance weights (:pr:`841`) :user:`patelchaitany`
* [ENH] Rayleigh Distribution with analytical energy calculation (:pr:`778`) :user:`KaranSinghDev`
* [ENH] Add pdfnorm to test coverage and fix handling in scalar case (:pr:`712`) :user:`arnavk23`
* [ENH] Nadaraya Watson CDE regressor (:pr:`772`) :user:`patelchaitany`
* [ENH] Update ``TestAllRegressors`` to check against parameter mutation in non-state changing methods (:pr:`872`) :user:`Ahmed-Zahran02`
* [ENH] Remove invasive print statements from ``BayesianLinearRegressor`` (:pr:`882`) :user:`krsatyamthakur-droid`
* [ENH] Fix incorrect PMF plotting (:pr:`714`) :user:`arnavk23`
* [ENH] ``get_test_params`` uses ``self`` instead of ``cls`` in several metric classes (:pr:`876`) :user:`OmAmbole009`
* [ENH] move testing of ``mapie`` based classes to own vm (:pr:`911`) :user:`fkiraly`
* [ENH] move testing of ``ngboost`` based classes to own vm (:pr:`912`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] add missing ``Uniform`` distribution to API reference (:pr:`702`) :user:`fkiraly`
* [DOC] fix broken community links in README (:pr:`752`) :user:`kabirvashisht4-glitch`
* [DOC] Fix typo variancee → variance in BaseDistribution warning message (:pr:`734`) :user:`sabasiddique1`
* [DOC] Reorder API reference on composite distributions (:pr:`773`) :user:`fkiraly`
* [DOC] Fix typo in docstrings: "logartihms" -> "logarithms" (:pr:`813`) :user:`MayankSharma-2812`
* [DOC] Fix grammar: needs to be -> must be in error messages (:pr:`833`) :user:`MayankSharma-2812`
* [DOC] Fix incorrect sktime references in API reference docs (:pr:`844`) :user:`MBKKHAN`
* [DOC] API reference for tags (:pr:`799`) :user:`sakun15`
* [DOC] API reference for tags (:pr:`877`) :user:`Mushfiqur719`
* [DOC] Fix broken sktime governance link in governance.rst (:pr:`873`) :user:`kabirvashisht4-glitch`
* [DOC] Fix broken Git documentation link in dependencies.rst (:pr:`888`) :user:`kabirvashisht4-glitch`
* [DOC] Fix typos across the docs (:pr:`904`) :user:`Ahmed-Zahran02`
* [DOC] Fix undefined variable ``y_test`` in README quickstart (:pr:`820`) :user:`direkkakkar319-ops`

Fixes
~~~~~

* [BUG] Fix ``XGBoostLSS`` wrapper parameterization (:pr:`700`) :user:`marrov`
* [BUG] Fix MultiIndex quantile bug in BaseDistribution.loc indexing (:pr:`697`) :user:`arnavk23`
* [BUG] Fix Laplace energy_self calculation and docstring typos (:pr:`720`) :user:`Ashish-Kumar-Dash`
* [BUG] Update GLM Normal and Gamma distribution parameter calculations to use self.scale_ (:pr:`718`) :user:`amaydixit11`
* [BUG] Replace assert with proper TypeError in head and tail methods (:pr:`739`) :user:`Abhishek242004`
* [BUG] Fix incorrect mean formula in Pareto distribution (:pr:`744`) :user:`Ashish-Kumar-Dash`
* [BUG] ``BaseGridSearch``: Ensure censoring data (C) is passed in all refit loops (:pr:`746`) :user:`ashnaaseth2325-oss`
* [BUG] fix transformer chaining in regression pipeline (:pr:`780`) :user:`ashnaaseth2325-oss`
* [BUG] Fix ResidualDouble using wrong estimator in CV residuals (:pr:`781`) :user:`WHOIM1205`
* [BUG] fix NGBoostRegressor ignoring user-set natural_gradient param (:pr:`789`) :user:`patelchaitany`
* [BUG] Fix ``_check_C`` using wrong converter store ``_y_converter_store`` -> ``_C_converter_store`` (:pr:`750`) :user:`kindler-king`
* [BUG] fix wrong converter stores in ``predict`` and ``_check_C`` (:pr:`797`) :user:`WHOIM1205`
* [BUG] Fix missing raise before TypeError in Pipeline._check_steps (:pr:`807`) :user:`Sanchit2662`
* [BUG] in ``ResidualDouble.predict_proba``, fix in place mutation of ``distr_params`` (:pr:`861`) :user:`WHOIM1205`
* [BUG] Fix ``Levy`` distribution to conform with ``scipy`` interface (:pr:`880`) :user:`direkkakkar319-ops`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update numpy requirement from ``<2.4,>=1.21.0`` to ``>=1.21.0,<2.5`` (:pr:`695`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update sphinx-gallery requirement from ``<0.20.0`` to ``<0.21.0`` (:pr:`694`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update sphinx requirement from ``!=7.2.0,<9.0.0`` to ``!=7.2.0,<10.0.0`` (:pr:`693`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump styfle/cancel-workflow-action from ``0.12.1`` to ``0.13.0`` (:pr:`703`) :user:`dependabot[bot]`
* [MNT] Delete unused workflow ``cancel.yml`` (:pr:`705`) :user:`fkiraly`
* [MNT] migrate all CI environments to ``uv`` (:pr:`707`) :user:`fkiraly`
* [MNT] CI job at mid-2024 state (:pr:`708`) :user:`fkiraly`
* [MNT] allow ``pandas 3.0`` (:pr:`706`) :user:`fkiraly`
* [MNT] remove dead code in ``parametric`` module (:pr:`716`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Bump actions/download-artifact from 7 to 8 (:pr:`775`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/upload-artifact from 6 to 7 (:pr:`776`) :user:`dependabot[bot]`
* [MNT] Remove legacy ``skpro/tests/utils.py`` module. (:pr:`902`) :user:`Ahmed-Zahran02`

Contributors
~~~~~~~~~~~~

:user:`Abhishek242004`,
:user:`Ahmed-Zahran02`,
:user:`amaydixit11`,
:user:`an1k3sh`,
:user:`arnavk23`,
:user:`Ashish-Kumar-Dash`,
:user:`ashnaaseth2325-oss`,
:user:`codeit-ronit`,
:user:`dependabot[bot]`,
:user:`direkkakkar319-ops`,
:user:`fkiraly`,
:user:`joshdunnlime`,
:user:`kabirvashisht4-glitch`,
:user:`KaranSinghDev`,
:user:`Khushmagrawal`,
:user:`kindler-king`,
:user:`krsatyamthakur-droid`,
:user:`marrov`,
:user:`MayankSharma-2812`,
:user:`MBKKHAN`,
:user:`Mushfiqur719`,
:user:`OmAmbole009`,
:user:`patelchaitany`,
:user:`sabasiddique1`,
:user:`sakun15`,
:user:`Sanchit2662`,
:user:`WHOIM1205`

[2.11.0] - 2025-12-17
=====================

Highlights
~~~~~~~~~~

* ``pygam`` GAM regressor interface (:pr:`636`, :pr:`638`) :user:`ravjot07`, :user:`Omswastik-11`
* ``glum`` Generalized Linear Models (GlumRegressor) (:pr:`646`) :user:`Omswastik-11`
* ``ondil`` online GAMLSS (:pr:`637`) :user:`arnavk23`
* ``mapie>=1.0`` estimators (:pr:`665`) :user:`Omswastik-11`
* new distributions: Geometric, Inverse Gaussian, Log-Gamma (:pr:`635`, :pr:`663`, :pr:`669`) :user:`ali-john`, :user:`aryabhatta-dey`,  :user:`Omswastik-11`

Enhancements
~~~~~~~~~~~~

* [ENH] estimator dependency management and individual CI (:pr:`626`) :user:`fkiraly`
* [ENH] ``pygam`` regressor interface (:pr:`636`, :pr:`638`) :user:`ravjot07`, :user:`Omswastik-11`
* [ENH] ``glum`` Generalized Linear Models (GlumRegressor) (:pr:`646`) :user:`Omswastik-11`
* [ENH] Geometric Distribution (:pr:`663`) :user:`aryabhatta-dey`
* [ENH] Inverse Gaussian distribution (:pr:`635`) :user:`Omswastik-11`
* [ENH] ``mapie>1.0`` interface (:pr:`665`) :user:`Omswastik-11`
* [ENH] moved ``BaseDistribution.sample`` method to boilerplate layered design (:pr:`650`) :user:`smilingprogrammer`
* [ENH] ``ondil`` online GAMLSS (:pr:`637`) :user:`arnavk23`
* [ENH] move ``scikit-survival`` estimators to VM based testing (:pr:`664`) :user:`Omswastik-11`
* [ENH] Add ``interval_type`` for configurable bounds in ``TruncatedDistribution`` (:pr:`667`) :user:`Khushmagrawal`
* [ENH] Log-Gamma Distribution (:pr:`669`) :user:`ali-john`
* [ENH] estimator tag for extra testing dependencies (:pr:`681`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] add GC.OS sponsoring badge to README (:pr:`620`) :user:`fkiraly`
* [DOC] minor improvements to distributions documentation and changelog (:pr:`641`) :user:`fkiraly`
* [DOC] add missing API reference entry for ``GAMRegressor`` (:pr:`658`) :user:`neha222222`
* [ENH] censoring indicator conventions (:pr:`677`) :user:`arnavk23`
* [DOC] add missing parameter doc for ``TransformedDistribution`` (:pr:`686`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update polars requirement from ``<1.34.0`` to ``<1.35.0`` (:pr:`607`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update polars requirement from ``<1.35.0`` to ``<1.36.0`` (:pr:`627`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/upload-artifact from ``4`` to ``5`` (:pr:`624`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/download-artifact from ``5`` to ``6`` (:pr:`623`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/checkout from ``5`` to ``6`` (:pr:`640`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/checkout from ``5`` to ``6`` (:pr:`649`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps-dev): Update polars requirement from ``<1.36.0`` to ``<1.37.0`` (:pr:`679`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/upload-artifact from ``5`` to ``6`` (:pr:`684`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump actions/download-artifact from ``6`` to ``7`` (:pr:`685`) :user:`dependabot[bot]`
* [MNT] remove conflicting dependencies from ``all_extras`` (:pr:`625`) :user:`fkiraly`
* [MNT] remove dead legacy module ``workflow`` (:pr:`629`) :user:`fkiraly`
* [MNT] update notebook CI test python version to 3.11 (:pr:`642`) :user:`fkiraly`
* [MNT] Added allcontributors workflow (:pr:`632`) :user:`ParamThakkar123`
* [MNT] simplify release wheel test CI job (:pr:`680`) :user:`fkiraly`

Fixes
~~~~~

* [BUG] fix sporadic ``GLMRegressor`` failures (:pr:`628`) :user:`SimonBlanke`
* [BUG] Fix ``GLMRegressor`` class  (:pr:`655`) :user:`Omswastik-11`
* [BUG] Handle ``Hurdle`` values less than zero properly (:pr:`652`) :user:`tingiskhan`
* [BUG] ``XGBoostLSS`` dynamic dependencies: add optuna to ``python_dependencies`` when ``n_trials != 0`` (:pr:`643`) :user:`ravjot07`
* [BUG] Ensure gamma/poission always get positive ``y`` in doctest (:pr:`660`) :user:`Omswastik-11`

Contributors
~~~~~~~~~~~~

:user:`ali-john`,
:user:`arnavk23`,
:user:`aryabhatta-dey`,
:user:`fkiraly`,
:user:`Khushmagrawal`,
:user:`neha222222`,
:user:`Omswastik-11`,
:user:`ParamThakkar123`,
:user:`ravjot07`,
:user:`SimonBlanke`,
:user:`smilingprogrammer`,
:user:`tingiskhan`


[2.10.0] - 2025-10-09
=====================

Python 3.14 compatibility, Python 3.9 end-of-life.

Feature, bugfix, and maintenance release.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``skpro`` is now compatible with ``python 3.14``.
* ``skpro`` no longer supports ``python 3.9``.
* ``scikit-learn`` bounds have been updated to ``>=0.24.0,<1.8.0``.
* ``scikit-base`` bounds have been updated to ``>=0.6.1,<0.14.0``.

Enhancements
~~~~~~~~~~~~

* [ENH] ``TransformedDistribution`` and ``TransformedTargetRegressor`` ``cdf`` support (:pr:`611`) :user:`fkiraly`, :user:`joshdunnlime`
* [ENH] export all distributions in ``skpro.distributions``, minor fixes to API reference (:pr:`598`) :user:`fkiraly`
* [ENH] Add Beta Distribution to ``XGBoostLSS`` (:pr:`599`) :user:`joshdunnlime`
* [ENH] Allow ``n_trials=0`` for fast optimisation-free training of ``XGBoostLSS`` (:pr:`600`) :user:`joshdunnlime`
* [ENH] extend ``BaggingRegressor`` to survival models (:pr:`319`) :user:`fkiraly`
* [ENH] distributions approximate ``pdf`` and ``log_pdf`` via ``cdf`` numerical derivative if not implemented (:pr:`610`) :user:`fkiraly`
* [ENH] ``pandas.Multiindex`` support for distributions (:pr:`580`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] python 3.14 compatibility and python 3.9 end-of-life (:pr:`618`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] improve docstring formatting for description of censoring variable ``C`` (:pr:`604`) :user:`fkiraly`
* [DOC] minor docstring formatting in survival predictor extension template (:pr:`606`) :user:`fkiraly`
* [DOC] minor documentation improvements (:pr:`609`) :user:`fkiraly`

Fixes
~~~~~

* [BUG] fix approximate ``cdf`` for distributions without implementation (:pr:`613`) :user:`fkiraly`
* [BUG] fix ``TransformedDistribution._iloc`` by passing ``inverse_transform`` (:pr:`614`) :user:`joshdunnlime`
* [BUG] fixes to ``TransformedDistribution`` subsetting (:pr:`616`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`joshdunnlime`


[2.9.4] - 2025-09-18
====================

Feature, maintenance, and bugfix release.

Enhancements
~~~~~~~~~~~~

* [ENH] replace apply linalg norm with native pandas ufuncs (:pr:`592`) :user:`joshdunnlime`

Maintenance
~~~~~~~~~~~

* [MNT] Check versions in  wheels workflow (:pr:`583`) :user:`szepeviktor`
* [MNT] update ``numpy`` bound to ``numpy<2.4`` (:pr:`584`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update ``polars`` requirement from ``<1.33.0`` to ``<1.34.0`` (:pr:`587`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump ``actions/setup-python`` from 5 to 6 (:pr:`590`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] improved docstring for ``HistBinnedProbaRegressor`` (:pr:`586`) :user:`fkiraly`

Fixes
~~~~~

* [BUG] fix ``HistBinnedRegressor.predict`` return type (:pr:`585`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`joshdunnlime`,
:user:`szepeviktor`


[2.9.3] - 2025-08-17
====================

Feature, maintenance, and bugfix release.

Enhancements
~~~~~~~~~~~~

* [ENH] Moves epsilon offset logic to `TruncatedDistribution` from `Hurdle` (:pr:`577`) :user:`tingiskhan`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update ``polars`` requirement from ``<1.32.0`` to ``<1.33.0`` by @dependabot[bot] in https://github.com/sktime/skpro/pull/572
* [MNT] [Dependabot](deps): Bump ``actions/download-artifact`` from 4 to 5 (:pr:`579`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump ``actions/checkout`` from 4 to 5 (:pr:`581`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] fix badge link to license in README (:pr:`575`) :user:`fkiraly`
* [DOC] corrected and improved docstring for ``MeanScale`` distribution family (:pr:`578`) :user:`fkiraly`

Fixes
~~~~~

* [BUG] correctly set tags for ``Poisson`` distribution (:pr:`570`) :user:`fkiraly`
* [BUG] fix ``pdf`` and ``pmf`` default return type in scalar case (:pr:`574`) :user:`fkiraly`
* [BUG] Addresses stochasticity of Hurdle tests (:pr:`568`) :user:`tingiskhan`
* [BUG] correctly set tags of ``Hurdle`` and ``Truncated`` depending on inner distribution (:pr:`569`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`tingiskhan`


[2.9.2] - 2025-07-23
====================

Feature release: transformed distribution, new distributions, and probabilistic ``TransformedTargetRegressor``.

Enhancements
~~~~~~~~~~~~

* [ENH] transformed distribution (:pr:`555`) :user:`fkiraly`
* [ENH] ``Hurdle`` and ``LeftTruncatedDiscrete`` distributions (:pr:`557`) :user:`tingiskhan`
* [ENH] Negative Binomial distribution (:pr:`560`) :user:`tingiskhan`
* [ENH] probabilistic ``TransformedTargetRegressor`` (:pr:`558`) :user:`fkiraly`
* [ENH] verbose printout for ``check_estimator`` in ``raise_exceptions`` case (:pr:`562`) :user:`fkiraly`
* [ENH] ``MAPIE<1.0`` bound for legacy ``MapieRegressor`` (:pr:`564`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update polars requirement from ``<1.25.0`` to ``<1.30.0`` (:pr:`550`) :user:`@dependabot[bot]`
* [MNT] [Dependabot](deps): Update pandas requirement from ``<2.3.0,>=1.1.0`` to ``>=1.1.0,<2.4.0`` (:pr:`551`) :user:`@dependabot[bot]`
* [MNT] [Dependabot](deps): Update polars requirement from ``<1.30.0`` to ``<1.32.0``  (:pr:`553`) :user:`@dependabot[bot]`

Fixes
~~~~~

* [BUG] correct warning message for distribution ``cdf`` in approximate case (:pr:`556`) :user:`fkiraly`


[2.9.1] - 2025-05-08
====================

Minor feature, maintenance, and bugfix release.

Enhancements
~~~~~~~~~~~~

* [ENH] ``MultiQuantileRegressor`` sensible defaults (:pr:`536`) :user:`fkiraly`
* [ENH] sync probabilistic metrics with ``sktime`` (:pr:`537`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update ``polars`` requirement from ``<1.21.0`` to ``<1.23.0`` (:pr:`528`) :user:`dependabot`
* [MNT] [Dependabot](deps): Update ``sphinx-gallery`` requirement from ``<0.19.0`` to ``<0.20.0`` (:pr:`529`) :user:`dependabot`
* [MNT] remove ``tj-actions`` (:pr:`534`) :user:`fkiraly`
* [MNT] move release to trusted publishers (:pr:`533`) :user:`fkiraly`
* [MNT] remove deprecated ``pkg_import_alias`` from private soft dependency checker tests (:pr:`539`) :user:`fkiraly`
* [MNT] reduce dependencies in ``all_extras`` dependency sets (:pr:`541`) :user:`fkiraly`
* [MNT] update release wheel build runner to ``ubuntu-latest`` (:pr:`547`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] fix typo in changelog (:pr:`532`) :user:`fkiraly`

Fixes
~~~~~

* [BUG] fix ``MapieRegressor`` dependency check, and ``BaseProbaRegressor._predict_proba`` default (:pr:`540`) :user:`fkiraly`
* [BUG] fix ``NgboostRegressor`` not working with custom ``sklearn`` estimator (:pr:`542`) :user:`fkiraly`
* [BUG] fix ``all_objects`` lookup in case a tag is used that is not scitype specific (:pr:`538`) :user:`fkiraly`
* [BUG] fix doctest runs in testing framework (:pr:`543`) :user:`fkiraly`


[2.9.0] - 2025-01-26
====================

Feature and maintenance release.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``scikit-learn`` bounds have been updated to ``>=0.24.0,<1.7.0``.
* ``numpy`` bounds have been updated to ``>=1.21.0,<2.3``.
* ``polars`` (data container soft dependency) bounds have been updated to ``<1.21.0``.

Enhancements
~~~~~~~~~~~~

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Erlang Distribution (:pr:`518`) :user:`RUPESH-KUMAR01`
* [ENH] Skew-Normal Distribution (:pr:`512`) :user:`spinachboul`

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Bayesian Linear Regression using Normal Conjugate Prior (:pr:`500`) :user:`meraldoantonio`
* [ENH] minor reorder or Bayesian regressors (:pr:`515`) :user:`fkiraly`
* [ENH] interface for ``xgboostlss`` regressors (:pr:`522`) :user:`fkiraly`


Maintenance
~~~~~~~~~~~

* [MNT] replace ``skpro`` copy of dependency checkers by ``skbase`` (:pr:`508`) :user:`fkiraly`
* [MNT] Update CODEOWNERS file (:pr:`507`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update ``polars`` requirement from ``<1.14.0`` to ``<1.21.0`` (:pr:`511`, :pr:`519`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``numpy`` requirement from ``<2.2,>=1.21.0`` to ``>=1.21.0,<2.3`` (:pr:`505`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``scikit-learn`` requirement from ``<1.6.0,>=0.24.0`` to ``>=0.24.0,<1.7.0`` (:pr:`506`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] extension templates: instruction preamble (:pr:`521`) :user:`fkiraly`
* [DOC] improved docstring for the ``TDistribution`` (:pr:`523`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`meraldoantonio`,
:user:`RUPESH-KUMAR01`,
:user:`spinachboul`


[2.8.0] - 2024-11-17
====================

Feature and maintenance release.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``scikit-base`` bounds have been updated to ``>=0.6.1,<0.13.0``.
* ``pymc`` is now a soft dependency, for probabilistic regressors.
* ``polars`` (data container soft dependency) bounds have been updated to ``<1.14.0``.

Enhancements
~~~~~~~~~~~~

* [ENH] Creating a new Bayesian Regressor with ``pymc`` as a backend (:pr:`358`) :user:`meraldoantonio`
* [ENH] add suite test for docstring and ``get_test_params`` coverage (:pr:`482`) :user:`fkiraly`
* [ENH] Synchronize dependency checker with ``sktime`` counterpart (:pr:`490`) :user:`meraldoantonio`

Maintenance
~~~~~~~~~~~

* [MNT] fix failing ``code-quality`` CI step (:pr:`483`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update ``scikit-base`` requirement from ``<0.12.0,>=0.6.1`` to ``>=0.6.1,<0.13.0`` (:pr:`483`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``sphinx-gallery`` requirement from ``<0.18.0`` to ``<0.19.0`` (:pr:`481`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``sphinx-issues`` requirement from ``<5.0.0`` to ``<6.0.0`` (:pr:`484`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``polars`` requirement from ``<1.10.0`` to ``<1.14.0`` (:pr:`491`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Bump codecov/codecov-action from ``4`` to ``5`` (:pr:`494`) :user:`dependabot[bot]`

Documentation
~~~~~~~~~~~~~

* [DOC] in docstring, rename ``Example``  to ``Examples`` sections (:pr:`487`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`meraldoantonio`


[2.7.0] - 2024-10-08
====================

Maintenance release with ``python 3.13`` support.

Also contains:

* new ``update`` unified interface point for probabilistic regressors,
  to enable online learning and Bayesian updates in models
* dependency updates

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``skpro`` is now compatible with ``python 3.13``.
* ``scikit-base`` bounds have been updated to ``>=0.6.1,<0.12.0``.
* ``polars`` (data container soft dependency) bounds have been updated to ``<1.10.0``.
* dead (unimported) soft dependencies have been removed: ``attrs``, ``tabulate``, ``uncertainties``.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Probabilistic regressors and time-to-event predictors now have an ``update`` method.
The ``update`` method is the unified interface point for incremental fitting strategies,
such as online learning, efficient re-fit strategies, or Bayesian updates.

Whether a non-trivial ``update`` method is implemented depends on the specific estimator,
this can be inspected via the ``capability:update`` tag of the estimator.

Estimators without a dedicated ``update`` method, that is, those with
``capability:update=False``, implement the trivial ``update`` where no update
is performed, with the internal estimator state remaining unchanged.

Enhancements
~~~~~~~~~~~~

* [ENH] online update capability for probabilistic regressors (:pr:`462`) :user:`fkiraly`
* [ENH] online refitting strategy after N data points (:pr:`469`) :user:`fkiraly`
* [ENH] ``datatypes`` examples - docstrings, deepcopy (:pr:`466`) :user:`fkiraly`
* [ENH] sync proba predict utils with ``sktime`` (:pr:`465`) :user:`fkiraly`
* [ENH] minor refactor - remove unnecessary `__init__` methods in `datatypes` module (:pr:`475`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] ``python 3.13`` support, add ``3.13`` to CI test matrix (:pr:`471`) :user:`fkiraly`
* [MNT] differential testing - handle non-package changes in ``pyproject.toml`` (:pr:`472`) :user:`fkiraly`
* [MNT] change macos runners to ``macos-latest`` version (:pr:`477`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update ``scikit-base`` requirement from ``<0.10.0,>=0.6.1`` to ``>=0.6.1,<0.12.0`` (:pr:`468`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``polars`` requirement from ``<1.7.0`` to ``<1.10.0`` (:pr:`473`) :user:`dependabot[bot]`


[2.6.0] - 2024-09-08
====================

Maintenance release with scheduled deprecations and updates.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``numpy`` bounds have been updated to ``>=1.21.0,<2.2``.
* ``scikit-base`` bounds have been updated to ``>=0.6.1,<0.10.0``.

Enhancements
~~~~~~~~~~~~

* [ENH] refactor ``datatypes`` mtypes - checkers, converters (:pr:`392`) :user:`fkiraly`
* [ENH] refactor ``datatypes`` mtypes - example fixtures (:pr:`458`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update ``scikit-base`` requirement from ``<0.9.0,>=0.6.1`` to ``>=0.6.1,<0.10.0`` (:pr:`454`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update ``numpy`` requirement from ``<2.1,>=1.21.0`` to ``>=1.21.0,<2.2`` (:pr:`453`) :user:`dependabot[bot]`


[2.5.1] - 2024-09-07
====================

Minor feature and bugfix release.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``polars`` (data container and parallelization back-end) bounds have been updated to ``<1.7.0``

Enhancements
~~~~~~~~~~~~

* [ENH] Polars adapter enhancements (:pr:`449`) :user:`julian-fong`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update polars requirement from ``<1.5.0`` to ``<1.7.0`` (:pr:`456`) :user:`dependabot[bot]`

Fixes
~~~~~

* [BUG] changelog utility: fix termination condition to retrieve merged PR (:pr:`448`) :user:`fkiraly`
* [BUG] Update ``skpro.utils.git_diff`` to fix issue with encoding  (:pr:`452`) :user:`julian-fong`
* [BUG] fix variance bug in ``DummyProbaRegressor`` (:pr:`455`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] minor updates to ``README.md`` (:pr:`451`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`julian-fong`

[2.5.0] - 2024-08-02
====================

Maintenance release with scheduled deprecations and updates.

Kindly also note the python 3.8 End-of-life warning below.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``polars`` (data container soft dependency) bounds have been updated to ``<1.5.0``.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

Python 3.8 End-of-life
^^^^^^^^^^^^^^^^^^^^^^

``skpro`` now requires Python version ``>=3.9``.
No errors will be raised on Python 3.8, but test coverage and support for
Python 3.8 has been dropped.

Kindly note for context: python 3.8 will reach end of life
in October 2024, and multiple ``skpro`` core dependencies,
including ``scikit-learn``, have already dropped support for 3.8.

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* In QPD distributions, deprecated parameters ``dist_shape``, ``version``
  have been removed entirely. Instead of ``version``, users should use
  ``base_dist``. Instead of ``dist_shape``, users should pass an ``skpro``
  distribution to ``base_dist``, with the desired shape parameters.

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* in probabilistic regressor tuners ``GridSearchCV``, ``RandomizedSearchCV``,
  use of ``joblib`` backend specific parameters ``n_jobs``,
  ``pre_dispatch`` have been removed.
  Users should pass backend parameters via the ``backend_params`` parameter instead.
* in ``GLMRegressor``, parameters have been reordered to be consistent with
  the docstring, after a deprecation period.

Contents
~~~~~~~~

* [MNT] python 3.8 end-of-life - remove 3.8 support and tags (:pr:`443`) :user:`fkiraly`
* [MNT] 2.5.0 deprecations and change actions (:pr:`443`) :user:`fkiraly`
* [MNT] ensure ``CyclicBoosting`` is consistent with deprecations in ``QPD_Johnson`` (:pr:`446`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update ``polars`` requirement from ``<1.3.0`` to ``<1.5.0``(:pr:`442`) :user:`dependabot[bot]`
* [MNT] release workflow: Upgrade deprecated pypa action parameter #6878 (:pr:`445`) :user:`szepeviktor`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`szepviktor`


[2.4.2] - 2024-08-02
====================

Highlights
~~~~~~~~~~

* Multiclass classification reduction using Histograms (:pr:`410`) :user:`ShreeshaM07`
* ``DummyProbaRegressor`` - probabilistic dummy regressor (:pr:`437`) :user:`julian-fong`
* new probability distributions interfaced: Inverse Gamma, Truncated Normal (:pr:`415`, :pr:`421`) :user:`meraldoantonio`, :user:`ShreeshaM07`
* various ``numpy 2`` compatibility fixes (:pr:`414`, :pr:`436`) :user:`ShreeshaM07`, :user:`fkiraly`

Enhancements
~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Syncing datatypes module ``_check.py`` and ``_convert.py`` with ``sktime`` (:pr:`432`) :user:`julian-fong`

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Inverse Gamma distribution (:pr:`415`) :user:`meraldoantonio`
* [ENH] Truncated Normal distribution (:pr:`421`) :user:`ShreeshaM07`

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Multiclass classification reduction using Histograms (:pr:`410`) :user:`ShreeshaM07`
* [ENH] ``DummyProbaRegressor`` - probabilistic dummy regressor (:pr:`437`) :user:`julian-fong`

Test framework
^^^^^^^^^^^^^^

* [ENH] differential testing for CI tests (:pr:`435`) :user:`fkiraly`

Fixes
~~~~~

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] Histogram Distribution: address ``np.broadcast_arrays`` deprecation of writable return in ``numpy 2.0.0`` (:pr:`414`) :user:`ShreeshaM07`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update scikit-survival requirement from ``<0.23.0`` to ``<0.24.0`` (:pr:`419`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update polars requirement from ``<0.21.0`` to ``<1.1.0`` (:pr:`418`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update polars requirement from ``<1.1.0`` to ``<1.2.0`` (:pr:`420`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update polars requirement from ``<1.2.0`` to ``<1.3.0`` (:pr:`425`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update sphinx-gallery requirement from ``<0.17.0`` to ``<0.18.0`` (:pr:`431`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update sphinx requirement from ``!=7.2.0,<8.0.0`` to ``!=7.2.0,<9.0.0`` (:pr:`438`) :user:`dependabot[bot]`
* [MNT] sync differential testing utilities with ``sktime`` (:pr:`434`) :user:`fkiraly`
* [MNT] fix ``numpy 2`` incompatibility of ``Pareto`` distribution (:pr:`436`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`julian-fong`,
:user:`meraldoantonio`,
:user:`ShreeshaM07`


[2.4.1] - 2024-06-26
====================

Maintenance hotfix release with ``scipy 1.14.X`` compatibility.


[2.4.0] - 2024-06-23
====================

Maintenance release with ``numpy 2.0.X`` compatibility, scheduled
deprecations and updates.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``numpy`` bounds have been updated to ``>=1.21.0,<2.1.0``.

Contents
~~~~~~~~

* [MNT] increase ``numpy`` bound to ``numpy < 2.1``, ``numpy 2`` compatibility
  (:pr:`393`) :user:`fkiraly`
* [MNT] 2.4.0 deprecations and change actions (:pr:`404`) :user:`fkiraly`


[2.3.2] - 2024-06-22
====================

Highlights
~~~~~~~~~~

* ``GLM`` now supports multiple ``distributions`` and ``link`` function
  (:pr:`384`) :user:`ShreeshaM07`
* new metrics: interval width, area under calibration curve (:pr:`391`) :user:`fkiraly`
* histogram distribution (:pr:`382`) :user:`ShreeshaM07`
* new distributions with non-negative support:
  Half Normal, Half Cauchy, Half Logistic, Log Laplace, Pareto
  (:pr:`363`, :pr:`371`, :pr:`373`, :pr:`374`, :pr:`396`)
  :user:`SaiRevanth25`, :user:`sukjingitsit`
* mean-scale family of distributions, composable with any real distribution
  (:pr:`282`) :user:`fkiraly`

Enhancements
~~~~~~~~~~~~

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] mean-scale family of distributions, composite (:pr:`282`) :user:`fkiraly`
* [ENH] Half Normal Distribution (:pr:`363`) :user:`SaiRevanth25`
* [ENH] Half Cauchy Distribution (:pr:`371`) :user:`SaiRevanth25`
* [ENH] Half Logistic Distribution (:pr:`373`) :user:`SaiRevanth25`
* [ENH] Log Laplace Distribution (:pr:`374`) :user:`SaiRevanth25`
* [ENH] Histogram distribution (:pr:`382`) :user:`ShreeshaM07`
* [ENH] Pareto distribution (:pr:`396`) :user:`sukjingitsit`

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``GLM`` with multiple ``distributions`` and ``link`` function support (:pr:`384`) :user:`ShreeshaM07`
* [ENH] interval width and area under calibration curve metrics (:pr:`391`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [ENH] Tests for polars support for estimators (:pr:`370`) :user:`julian-fong`

Fixes
~~~~~

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix ``test_methods_p`` logic when ``shuffle`` is ``True`` (:pr:`381`) :user:`ShreeshaM07`
* [BUG] ensure ``index`` and ``columns`` are taken into account in broadcasting if ``bc_params`` are set (:pr:`403`) :user:`fkiraly`

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] bugfix when ``None`` was specified for ``max_iter`` parameter in sklearn regressors (:pr:`386`) :user:`julian-fong`

Survival and time-to-event prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* [BUG] bugfix on #387 - changed paramset 3 to use ``ConditionUncensored`` instead of ``CoxPH`` (:pr:`388`) :user:`julian-fong`

Maintenance
~~~~~~~~~~~

* [MNT] Deprecation message for ``CyclicBoosting`` changes (:pr:`320`) :user:`setoguchi-naoki`
* [MNT] make ``BaseArrayDistribution`` private (:pr:`401`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] fix typo in survival models API reference (:pr:`368`) :user:`fkiraly`
* [DOC] add ``scipy`` reference to interfaced distributions (:pr:`379`) :user:`fkiraly`
* [DOC] in API reference, order distributions by support (:pr:`400`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`julian-fong`,
:user:`SaiRevanth25`,
:user:`setoguchi-naoki`,
:user:`ShreeshaM07`,
:user:`sukjingitsit`


[2.3.1] - 2024-05-26
====================

Maintenance release with ``scikit-learn 1.5.X`` and ``scikit-base 0.8.X``
compatibility and minor enhancements.

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``scikit-base`` bounds have been updated to ``>=0.6.1,<0.9.0``.
* ``scikit-learn`` bounds have been updated to ``>=0.24.0,<1.6.0``.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

* in probabilistic regressor tuners ``GridSearchCV``, ``RandomizedSearchCV``,
  use of ``joblib`` backend specific parameters ``n_jobs``,
  ``pre_dispatch`` has been deprecated, and will be removed in ``skpro`` 2.5.0.
  Users should pass backend parameters via the ``backend_params`` parameter instead.

Enhancements
~~~~~~~~~~~~

* [ENH] make ``get_packages_with_changed_specs`` safe to mutation of return
  (:pr:`348`) :user:`fkiraly`
* [ENH] EnbPI regressor for conformal prediction
  intervals (:pr:`343`) :user:`fkiraly`
* [ENH] improved default function to plot via ``BaseDistribution.plot``,
  depending on distribution type (:pr:`353`) :user:`fkiraly`
* [ENH] iid array distribution (:pr:`347`) :user:`fkiraly`
* [ENH] Correct algorithm in ``EnbpiRegressor`` (:pr:`351`) :user:`fkiraly`
* [ENH] Gamma Distribution (:pr:`355`) :user:`ShreeshaM07`
* [ENH] Alpha distribution (:pr:`356`) :user:`SaiRevanth25`

Fixes
~~~~~

* [BUG] fix ``test_run_test_for_class`` test logic (:pr:`345`) :user:`fkiraly`
* [BUG] fix ``random_state`` handling in ``BootstrapRegressor``
  (:pr:`344`) :user:`fkiraly`
* [BUG] fix ``spl`` index when subsetting ``Empirical`` distribution
  via ``iat`` (:pr:`352`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] isolate imports in ``changelog.py`` build util (:pr:`339`) :user:`fkiraly`
* [MNT] remove legacy base modules (:pr:`80`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Update sphinx-design requirement from ``<0.6.0`` to
  ``<0.7.0`` (:pr:`357`) :user:`dependabot[bot]`
* [MNT] [Dependabot](deps): Update scikit-learn requirement from ``<1.5.0,>=0.24.0``
  to ``>=0.24.0,<1.6.0`` (:pr:`354`) :user:`dependabot[bot]`
* [MNT] Update ``scikit-base`` requirement from
  ``<0.8.0,>=0.6.1`` to ``>=0.6.1,<0.9.0`` (:pr:`366`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] minor docs improvements (:pr:`359`) :user:`fkiraly`
* [DOC] fix download shields in readme (:pr:`360`) :user:`fkiraly`
* [DOC] fixing download shields in README (:pr:`361`) :user:`fkiraly`
* [DOC] fixing download shields in README (:pr:`362`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~

:user:`fkiraly`,
:user:`SaiRevanth25`,
:user:`ShreeshaM07`


[2.3.0] - 2024-05-16
====================

Highlights
~~~~~~~~~~

* new tutorial notebooks for survival prediction and probability distributions (:pr:`303`, :pr:`305`) :user:`fkiraly`
* interface to ``ngboost`` probabilistic regressor and survival predictor (:pr:`215`, :pr:`301`, :pr:`309`, :pr:`332`) :user:`ShreeshaM07`
* interface to Poisson regressor from ``sklearn`` (:pr:`213`) :user:`nilesh05apr`
* probability distributions rearchitecture, including scalar valued distributions, e.g., ``Normal(mu=0, sigma=1)`` - see "core interface changes"
* probability distributions: illustrative and didactic plotting functionality, e.g., ``my_normal.plot("pdf")`` (:pr:`275`) :user:`fkiraly`
* more distributions: beta, chi-squared, delta, exponential, uniform - :user:`an20805`,
  :user:`malikrafsan`, :user:`ShreeshaM07`, :user:`sukjingitsit`

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Probability distributions have been rearchitected with API improvements:

* all changes are fully downwards compatible with the previous API.
* distributions can now be scalar valued, e.g., ``Normal(mu=0, sigma=1)``.
  More generally, all distributions behave as scalar distributions if
  ``index`` and ``columns`` are not passed and all parameters passed are scalar.
  or scalar-like. In this case, methods such as ``pdf``,
  ``cdf`` or ``sample`` will return scalar (float) values instead of ``pd.DataFrame``.
* ``ndim`` and ``shape`` - distributions now possess an ``ndim`` property, which evaluates to 0 for
  scalar distributions, and 2 otherwise. The ``shape`` property evaluates to
  the empty tuple for scalar distributions, and to a 2-tuple with the shape for
  array-like distributions. This is in line with ``numpy`` conventions.
* ``plot`` - distributions now have a ``plot`` method, which can be used to plot any
  method of the distribution. The method is called as ``my_distr.plot("pdf")``
  or ``my_distribution.plot("cdf")``, or similar.
  If the distribution is scalar, this will create a single ``matplotlib`` plot in
  an ``ax`` object. DataFrame-like distributions will create a plot for each
  marginal component, returning ``fig`` with an array of ``ax`` objects, of same
  shape as the distribution object.
* ``head``, ``tail`` - distributions now possess ``head`` and ``tail`` methods,
  which return the first
  and last ``n`` rows of the distribution, respectively. This is useful for
  inspecting the distribution object in a Jupyter notebook, in particular when
  combined with ``plot``.
* ``at``, ``iat`` - distributions now possess ``at`` and ``iat`` subsetters,
  which can be used to
  subset a DataFrame-like distribution to a scalar distribution at a given
  integer index or location index, respectively.
* ``pdf``, ``pmf`` - all distributions
  now possess a ``pdf`` and ``pmf`` method, for probability density
  function and probability mass function. These are available for all distributions,
  continuous, discrete, and mixed. ``pdf`` returns the density of the continuous part
  of the distribution, ``pmf`` the mass of the discrete part. Continuous distributions
  will return 0 for ``pmf``, discrete distributions will return 0 for ``pdf``.
  Logarithmic versions of these methods are available as ``log_pdf`` and ``log_pmf``,
  these may be more numerically stable.
* ``surv``, ``haz`` - distributions now possess
  shorthand methods to return survival function evaluates,
  ``surv``, and hazard function evaluates, ``haz``. These are available for
  all distributions. In case of mixed distributions, hazard is computed with the
  continuous part of the distribution.
* ``distr:paramtype`` tag - distributions are now annotated with a new public tag:
  ``distr:paramtype`` indicates whether
  the distribution is ``"parametric"``, ``"non-parametric"``, or ``"composite"``.
  Parametric distributions have only numpy array-like or categorical parameters.
  Non-parametric distributions may have further types of parameters such as data-like,
  but no distributions. Composite distributions have other distributions as parameters.
* ``to_df``, ``get_params_df`` - parametric distributions
  now provide methods ``to_df``, ``get_params_df``,
  which allow to return distribution parameters coerced to ``DataFrame``, or ``dict``
  of ``DataFrame``, keyed by parameter names, respectively.
* the extension contract for distributions has been changed to a boilerplate layered
  design. Extenders will now implement private methods such as ``_pdf``, ``_cdf``,
  instead of overriding the public interface. This allows for more flexibility in
  boilerplate design, and ensures more consistent behavior across distributions.
  The new extension contract is documented in the new ``skpro`` extension template,
  ``extension_templates/distributions.py``.

Deprecations and removals
~~~~~~~~~~~~~~~~~~~~~~~~~

* At version 2.4.0, the ``bound`` parameter will be removed
  from the ``CyclicBoosting`` probabilistic
  supervised regression estimator, and will be replaced by use of ``lower`` or
  ``upper``. To retain previous behaviour, users should replace ``bound="U"``
  with ``upper=None`` and ``lower=None``; ``bound="L"`` with ``upper=None`` and
  ``lower`` set to the value of the lower bound; and ``bound="B"`` with both
  ``upper`` and ``lower`` set to the respective values.
  To silence the warnings and prevent exceptions occurring from 2.4.0,
  users should not explicitly set ``bounds``, and ensure values for any subsequent
  parameters are set as keyword arguments, not positional arguments.

Enhancements
~~~~~~~~~~~~

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] probability distributions - boilerplate refactor (:pr:`265`) :user:`fkiraly`
* [ENH] probability distributions: convenience feature to coerce ``index`` and ``columns`` to ``pd.Index`` (:pr:`276`) :user:`fkiraly`
* [ENH] distribution ``quantile`` method for scalar distributions (:pr:`277`) :user:`fkiraly`
* [ENH] systematic suite tests for scalar probability distributions (:pr:`278`) :user:`fkiraly`
* [ENH] scalar test cases for probability distributions (:pr:`279`) :user:`fkiraly`
* [ENH] activate tests for distribution base class defaults (:pr:`266`) :user:`fkiraly`
* [ENH] probability distributions: illustrative and didactic plotting functionality (:pr:`275`) :user:`fkiraly`
* [ENH] Uniform Continuous distribution (:pr:`223`) :user:`an20805`
* [ENH] Chi-Squared Distribution (:pr:`217`) :user:`sukjingitsit`
* [ENH] Adapter for Scipy Distributions (:pr:`287`) :user:`malikrafsan`
* [ENH] simplify coercion in ``BaseDistribution._log_pdf`` and ``_pdf`` default (:pr:`293`) :user:`fkiraly`
* [ENH] Beta Distribution (:pr:`298`) :user:`malikrafsan`
* [ENH] distributions: ``pmf`` and ``log_pmf`` method (:pr:`295`) :user:`fkiraly`
* [ENH] Delta distribution (:pr:`299`) :user:`fkiraly`
* [ENH] distributions: survival and hazard function and defaults (:pr:`294`) :user:`fkiraly`
* [ENH] improved ``Empirical`` distribution - scalar mode, new API compatibility (:pr:`307`) :user:`fkiraly`
* [ENH] increase distribution default ``plot`` resolution (:pr:`308`) :user:`fkiraly`
* [ENH] distribution ``get_params`` in data frame format (:pr:`285`) :user:`fkiraly`
* [ENH] ``head`` and ``tail`` for distribution objects (:pr:`310`) :user:`fkiraly`
* [ENH] full support of hierarchical ``MultiIndex`` ``index`` in ``Empirical`` distribution, tests (:pr:`314`) :user:`fkiraly`
* [ENH] ``at`` and ``iat`` subsetters for distributions (:pr:`274`) :user:`fkiraly`
* [ENH] ``Exponential`` distribution (:pr:`325`) :user:`ShreeshaM07`
* [ENH] ``Mixture`` distribution upgrade - refactor to new extension interface, support scalar case (:pr:`315`) :user:`fkiraly`
* [ENH] native implementation of Johnson QPD family, explicit pdf (:pr:`327`) :user:`fkiraly`
* [ENH] improved defaults for ``BaseDistribution`` ``_mean``, ``_var``, and ``_energy_x`` (:pr:`330`) :user:`fkiraly`

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] interface to ``ngboost`` (:pr:`215`) :user:`ShreeshaM07`
* [ENH] interfacing Poisson regressor from sklearn (:pr:`213`) :user:`nilesh05apr`
* [ENH] refactor ``NGBoostRegressor`` to inherit ``NGBoostAdapter`` (:pr:`309`) :user:`ShreeshaM07`
* [ENH] ``Exponential`` dist in ``NGBoostRegressor``, ``NGBoostSurvival`` (:pr:`332`) :user:`ShreeshaM07`

Survival and time-to-event prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* [ENH] Delta point prediction baseline regressor (:pr:`300`) :user:`fkiraly`
* [ENH] Interface ``NGBSurvival`` from ``ngboost`` (:pr:`301`) :user:`ShreeshaM07`
* [ENH] in ``ConditionUncensored`` reducer, ensure coercion to float of ``C`` (:pr:`318`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [MNT] faster collection of differential tests through caching, test if pyproject change (:pr:`296`) :user:`fkiraly`

Fixes
~~~~~

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] bugfixes for distribution base class default methods (:pr:`281`) :user:`fkiraly`
* [BUG] fix ``Empirical`` index to be ``pd.MultiIndex`` for hierarchical data index (:pr:`286`) :user:`fkiraly`
* [BUG] update Johnson QPDistributions with bugfixes and vectorization (cyclic-boosting ver.1.4.0) (:pr:`232`) :user:`setoguchi-naoki`
* [BUG] ``BaseDistribution._var``: fix missing factor 2 in Monte Carlo variance default method (:pr:`331`) :user:`fkiraly`

Survival and time-to-event prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* [BUG] fix ``CoxPH`` handling of ``statsmodels`` ``status`` variable (:pr:`306`) :user:`fkiraly`
* [BUG] fix survival metrics if ``C_true=None`` is passed (:pr:`316`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Update ``sphinx-gallery`` requirement from ``<0.16.0`` to ``<0.17.0`` (:pr:`288`) :user:`dependabot[bot]`
* [MNT] move GHA runners consistently to ``ubuntu-latest``, ``windows-latest``, ``macos-13`` (:pr:`272`) :user:`fkiraly`
* [MNT] set macos runner for release workflow to ``macos-13`` (:pr:`273`) :user:`fkiraly`
* [MNT] fix binder environment (:pr:`297`) :user:`fkiraly`
* [MNT] moving ensemble regressors to ``regression.ensemble`` (:pr:`302`) :user:`fkiraly`
* [MNT] remove ``findiff`` soft dependency (:pr:`328`) :user:`fkiraly`
* [MNT] deprecation handling for ``CyclicBoosting`` (:pr:`329`) :user:`fkiraly`, :user:`setoguchi-naoki`
* [MNT] fix repository variables in changelog generator (:pr:`333`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] add ``zenodo`` citation badge in README (:pr:`262`) :user:`fkiraly`
* [DOC] fix typo in changelog link (:pr:`263`) :user:`fkiraly`
* [DOC] typo fixes in Fisk AFT docstring (:pr:`264`) :user:`fkiraly`
* [DOC] fix minor typos in the changelog (:pr:`268`) :user:`fkiraly`
* [DOC] fixes to extension templates (:pr:`270`) :user:`fkiraly`
* [DOC] remove legacy examples (:pr:`271`) :user:`fkiraly`
* [DOC] correcting 2024 changelog dates (:pr:`280`) :user:`fkiraly`
* [DOC] add missing contributors to ``all-contributorsrc`` - :user:`an20805`, :user:`duydl`, :user:`sukjingitsit` (:pr:`284`) :user:`fkiraly`
* [DOC] tutorial notebook for probability distributions (:pr:`303`) :user:`fkiraly`
* [DOC] tutorial notebook for survival prediction (:pr:`305`) :user:`fkiraly`
* [DOC] visualizations for first intro vignette in intro notebook and minor updates (:pr:`311`) :user:`fkiraly`
* [DOC] improve docstrings of metrics (:pr:`317`) :user:`fkiraly`
* [DOC] Fix typos throughout the codebase (:pr:`338`) :user:`szepeviktor`

Contributors
~~~~~~~~~~~~

:user:`an20805`,
:user:`fkiraly`,
:user:`malikrafsan`,
:user:`nilesh05apr`,
:user:`setoguchi-naoki`,
:user:`ShreeshaM07`,
:user:`sukjingitsit`,
:user:`szepeviktor`


[2.2.2] - 2024-04-20
====================

Highlights
~~~~~~~~~~

* ``lifelines`` predictive survival regressors are available as ``skpro`` estimators:
  accelerated failure time (Fisk, Log-normal, Weibull), CoxPH variants,
  Aalen additive model (:pr:`247`, :pr:`258`, :pr:`260`) :user:`fkiraly`
* ``scikit-survival`` predictive survival regressors are available as ``skpro`` estimators:
  CoxPH variants, CoxNet, survival tree and forest, survival gradient boosting (:pr:`237`) :user:`fkiraly`
* GLM regressor using ``statsmodels`` ``GLM``, with Gaussian link (:pr:`222`) :user:`julian-fong`
* various survival type distributions added: log-normal, logistic, Fisk (=log-logistic), Weibull
  (:pr:`218`, :pr:`241`, :pr:`242`, :pr:`259`) :user:`bhavikar`, :user:`malikrafsan`, :user:`fkiraly`
* Poisson distribution added (:pr:`226`) :user:`fkiraly`


Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* Probability distributions (``BaseDistribution``) now have a ``len`` method,
  which returns the number of number of rows of the distribution, this is the same
  as the ``len`` of a ``pd.DataFrame`` returned by ``sample``.
* the interface now supports discrete distributions and those with integer support.
  Such distributions implement ``pmf`` and ``log_pmf`` methods.

Enhancements
~~~~~~~~~~~~

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Log-normal probability distribution (:pr:`218`) :user:`bhavikar`
* [ENH] Poisson distribution (:pr:`226`) :user:`fkiraly`
* [ENH] make ``Empirical`` distribution compatible with multi-index rows (:pr:`233`) :user:`fkiraly`
* [ENH] empirical quantile parameterized distribution (:pr:`236`) :user:`fkiraly`
* [ENH] add ``len`` of ``BaseDistribution``, test ``shape``, ``len``, indices (:pr:`239`) :user:`fkiraly`
* [ENH] Logistic distribution (:pr:`241`) :user:`malikrafsan`
* [ENH] Weibull distribution (:pr:`242`) :user:`malikrafsan`
* [ENH] delegator class for distributions (:pr:`252`) :user:`fkiraly`
* [ENH] Johnson QP-distributions - add some missing capability tags (:pr:`253`) :user:`fkiraly`
* [ENH] remove stray ``_get_bc_params`` from ``LogNormal`` (:pr:`256`) :user:`fkiraly`
* [ENH] Fisk distribution aka log-logistic distribution (:pr:`259`) :user:`fkiraly`

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``GLMRegressor`` using statsmodels ``GLM`` with Gaussian link (:pr:`222`) :user:`julian-fong`
* [ENH] added test parameters for probabilistic metrics (:pr:`234`) :user:`fkiraly`

Survival and time-to-event prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* [ENH] adapter to ``scikit-survival``, all distributional survival regressors interfaced (:pr:`237`) :user:`fkiraly`
* [ENH] adapter to ``lifelines``, most distributional survival regressors interfaced (:pr:`247`) :user:`fkiraly`
* [ENH] log-normal AFT model from ``lifelines`` (:pr:`258`) :user:`fkiraly`
* [ENH] log-logistic/Fisk AFT model from ``lifelines`` (:pr:`260`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [ENH] refactor test scenario creation to be lazy rather than on module load (:pr:`245`) :user:`fkiraly`

Fixes
~~~~~

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] bugfixes to QPD distributions - ``QPD_U``, ``QPD_S`` (:pr:`194`) :user:`fkiraly`
* [BUG] fixes to lognormal distribution  (:pr:`261`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] documentation improvement for probabilistic metrics (:pr:`234`) :user:`fkiraly`
* [DOC] add :user:`julian-fong` to ``all-contributorsrc`` (:pr:`238`) :user:`fkiraly`
* [DOC] docstring with mathematical description for ``QPD_Empirical`` (:pr:`253`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] fix version pointer in readthedocs ``json`` (:pr:`225`) :user:`fkiraly`
* [MNT] fix broken api source links in latest docs version (:pr:`243`) :user:`duydl`

Contributors
~~~~~~~~~~~~

:user:`bhavikar`,
:user:`duydl`,
:user:`fkiraly`,
:user:`julian-fong`,
:user:`malikrafsan`


[2.2.1] - 2024-03-03
====================

Minor bugfix and maintenance release.

Contents
~~~~~~~~

* [ENH] migrate tests of distribution prediction metrics to ``skbase`` class
  (:pr:`208`) :user:`fkiraly`
* [BUG] fix dispatching of censoring information in probabilistic metrics
  (:pr:`208`) :user:`fkiraly`
* [BUG] fix missing location/scale in ``TDistribution`` (:pr:`210`) :user:`ivarzap`


[2.2.0] - 2024-02-08
====================

Highlights
~~~~~~~~~~

* interface to ``cyclic_boosting`` package (:pr:`144`) :user:`setoguchi-naoki`, :user:`FelixWick`
* framework support for probabilistic survival/time-to-event prediction with right censored data (:pr:`157`) :user:`fkiraly`
* basic set of time-to-event prediction estimators and survival prediction metrics (:pr:`161`, :pr:`198`) :user:`fkiraly`
* Johnson Quantile-Parameterized Distributions (QPD) with bounded and unbounded mode (:pr:`144`) :user:`setoguchi-naoki`, :user:`FelixWick`
* abstract parallelization backend, for benchmarking and tuning (:pr:`160`) :user:`fkiraly`, :user:`hazrulakmal`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``pandas`` bounds have been updated to ``>=1.1.0,<2.3.0``.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* estimators and objects now record author and maintainer information in the new
  tags ``"authors"`` and ``"maintainers"``. This is required only for estimators
  in ``skpro`` proper and compatible third party packages. It is also used to generate
  mini-package headers used in lookup functionality of the ``skpro`` webpage.
* the ``model_selection`` and ``benchmarking`` utilities now support abstract
  parallelization backends via the ``backend`` and ``backend_params`` arguments.
  This has been standardized to use the same backend options and syntax as the
  abstract parallelization backend in ``sktime``.

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* all probabilistic regressors now accept an argument ``C`` in ``fit``,
  to pass censoring information. This is for API compatibility with survival
  and is ignored when passed to non-survival regressors, corresponding to the
  naive reduction strategy of "ignoring censoring information".
* existing pipelines, tuners and ensemble methods have been extended to support
  survival prediction - if ``C`` if passed, it is passed to the underlying
  components.

Survival and time-to-event prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* support for probabilistic survival or time-to-event prediction estimators
  with right censored data has been introduced. The interface and base class
  is identical to the tabular probabilistic regression interface, with the
  addition of a ``C`` argument to the ``fit`` methods.
  Regressors that genuinely support survival prediction have the
  ``capability: survival`` tag set to ``True`` in their metadata.
* an extension template for survival prediction has been added to the
  ``skpro`` extension templates, in ``extension_templates``
* the interface for probabilistic performance metrics has been extended to
  also accept censoring information, which can be passed via the optional ``C_true``
  argument, to all performance metrics. Metrics genuinely supporting survival
  prediction have the ``capability: survival`` tag set to ``True``. Other metrics
  still take the ``C_true`` argument, but ignore it. This corresponds to the
  naive reduction strategy of "ignoring censoring information".
* for pipelining and tuning, the existing compositors in ``model_selection``
  and ``regression.compose`` can be used, see above.
* for benchmarking, the existing benchmarking framework in ``benchmarking``
  can be used, it has been extended to support survival prediction and censoring
  information.

Enhancements
~~~~~~~~~~~~

BaseObject and base framework
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] author and maintainer tags, tags documented in regressor extension template
  (:pr:`187`) :user:`fkiraly`

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Johnson Quantile-Parameterized Distributions (QPD) with bounded and
  unbounded mode (:pr:`144`) :user:`setoguchi-naoki`, :user:`FelixWick`

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] Cyclic boosting interface (:pr:`144`) :user:`setoguchi-naoki`, :user:`FelixWick`
* [ENH] abstract parallelization backend, refactor of ``evaluate`` and tuners,
  extend evaluate and tuners to survival predictors (:pr:`160`) :user:`fkiraly`, :user:`hazrulakmal`

Survival and time-to-event prediction
~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~~

* [ENH] support for survival/time-to-event prediction, statsmodels Cox PH model
  (:pr:`157`) :user:`fkiraly`
* [ENH] survival prediction compositor - reducers to tabular probabilistic regression
  (:pr:`161`) :user:`fkiraly`
* [ENH] survival prediction metrics - framework support and tests, SPLL, Harrell C
  (:pr:`198`) :user:`fkiraly`

Fixes
~~~~~

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] fix API non-compliance in ``sklearn`` variance prediction adapter (:pr:`192`) :user:`fkiraly`
* [BUG] fix defaulting logic for ``_predict_interval`` and ``_predict_quantiles`` when only ``_predict_var`` is implemented (:pr:`191`) :user:`fkiraly`
* [BUG] fix ``CyclicBoosting._predict_quantiles`` (:pr:`195`) :user:`fkiraly`
* [BUG] fix fallback for ``pdfnorm`` method, add metrics to tests (:pr:`204`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [BUG] fix lookup for specialized test classes (:pr:`189`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] API reference for performance metrics (:pr:`206`) :user:`fkiraly`
* [DOC] README update for 2.2.0 (:pr:`207`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Bump styfle/cancel-workflow-action from ``0.12.0`` to ``0.12.1`` (:pr:`183`) :user:`dependabot`
* [MNT] skip ``CyclicBoosting`` and QPD tests until #189 failures are resolved (:pr:`193`) :user:`fkiraly`
* [MNT] [Dependabot](deps-dev): Update pandas requirement from ``<2.2.0,>=1.1.0`` to ``>=1.1.0,<2.3.0`` (:pr:`182`) :user:`dependabot`
* [MNT] [Dependabot](deps): Bump codecov/codecov-action from 3 to 4 by (:pr:`201`) :user:`dependabot`
* [MNT] [Dependabot](deps): Bump pre-commit/action from ``3.0.0`` to ``3.0.1`` (:pr:`202`) :user:`dependabot`

Contributors
~~~~~~~~~~~~

:user:`FelixWick`,
:user:`fkiraly`,
:user:`hazrulakmal`,
:user:`setoguchi-naoki`


[2.1.3] - 2023-01-22
====================

``sklearn`` compatibility update:

* compatibility with ``sklearn 1.4.X``
* addition of ``feature_names_in_`` and ``n_features_in_`` default attributes
  to ``BaseProbaRegressor``, written to ``self`` in ``fit``

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``sklearn`` bounds have been updated to ``<1.4.0,>=0.24.0``.

Core interface changes
~~~~~~~~~~~~~~~~~~~~~~

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* probabilistic regressors will now always save attributes ``feature_names_in_``
  and ``n_features_in_`` to ``self`` in ``fit``.
  ``feature_names_in_`` is an 1D ``np.ndarray`` of feature names seen in ``fit``,
  ``n_features_in_`` is an ``int``, and equal to ``len(feature_names_in_)``.
* this ensures compatibility with ``sklearn``, where these attributes are expected.
* the new attributes can also be queried via the existing ``get_fitted_params``
  interface.

Enhancements
~~~~~~~~~~~~

* [ENH] in ``BaseRegressorProba.fit``, use ``"feature_names"`` metadata field
  to store feature names and write to ``self`` in ``fit`` (:pr:`180`) :user:`dependabot`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Bump ``actions/dependency-review-action``
  from 3 to 4 (:pr:`178`) :user:`dependabot`
* [MNT] [Dependabot](deps-dev): Update polars requirement from ``<0.20.0``
  to ``<0.21.0`` (:pr:`176`) :user:`dependabot`
* [MNT] [Dependabot](deps-dev): Update ``sphinx-issues`` requirement
  from ``<4.0.0`` to ``<5.0.0`` (:pr:`179`) :user:`dependabot`
* [MNT] [Dependabot](deps-dev): Update ``scikit-learn`` requirement
  from ``<1.4.0,>=0.24.0`` to ``>=0.24.0,<1.5.0`` (:pr:`177`) :user:`dependabot`


[2.1.2] - 2024-01-07
====================

Highlights
~~~~~~~~~~

* ``sklearn`` based probabilistic regressors - Gaussian processes, Bayesian linear regression (:pr:`166`) :user:`fkiraly`
* ``SklearnProbaReg`` - general interface adapter to ``sklearn`` regressors with variance prediction model (:pr:`163`) :user:`fkiraly`

Dependency changes
~~~~~~~~~~~~~~~~~~

* ``scikit-base`` bounds have been updated to ``<0.8.0,>=0.6.1``.
* ``polars`` (data container soft dependency) bounds have been updated to allow python 3.12.

Enhancements
~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``n_features`` and ``feature_names`` metadata field for table mtypes (:pr:`150`) :user:`fkiraly`
* [ENH] ``check_is_mtype`` dict type return, improved input check error messages in ``BaseRegressorProba`` (:pr:`151`) :user:`fkiraly`

Probability distributions
^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] adapter from ``scipy`` ``rv_discrete`` to ``skpro`` ``Empirical`` (:pr:`155`) :user:`fkiraly`

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``sklearn`` wrappers to str-coerce columns of ``pd.DataFrame`` before passing (:pr:`148`) :user:`fkiraly`
* [ENH] clean up copy-paste leftovers in ``BaseProbaRegressor`` (:pr:`156`) :user:`fkiraly`
* [ENH] adapter for ``sklearn`` probabilistic regressors (:pr:`163`) :user:`fkiraly`
* [ENH] add tags to ``SklearnProbaReg`` (:pr:`168`) :user:`fkiraly`
* [ENH] interfacing all concrete ``sklearn`` probabilistic regressors (:pr:`166`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [ENH] scenario tests for mixed ``pandas`` column index types (:pr:`145`) :user:`fkiraly`
* [ENH] scitype inference utility, test class register, test class test condition (:pr:`159`) :user:`fkiraly`

Fixes
~~~~~

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [BUG] in probabilistic regressors, ensure correct index treatment if ``X: pd.DataFrame`` and ``y: np.ndarray`` are passed (:pr:`146`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] update ``AUTHORS.rst`` file (:pr:`147`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] [Dependabot](deps): Bump ``actions/upload-artifact`` from 3 to 4 (:pr:`154`) :user:`dependabot`
* [MNT] [Dependabot](deps): Bump ``actions/download-artifact`` from 3 to 4 (:pr:`153`) :user:`dependabot`
* [MNT] [Dependabot](deps): Bump ``actions/setup-python`` from 4 to 5 (:pr:`152`) :user:`dependabot`
* [MNT] [Dependabot](deps-dev): Update ``sphinx-gallery`` requirement from ``<0.15.0`` to ``<0.16.0`` (:pr:`149`) :user:`dependabot`
* [MNT] [Dependabot](deps-dev): Update ``scikit-base`` requirement from ``<0.7.0,>=0.6.1`` to ``>=0.6.1,<0.8.0`` (:pr:`169`) :user:`dependabot`
* [MNT] adding ``codecov.yml`` and turning coverage reports informational (:pr:`165`) :user:`fkiraly`
* [MNT] handle deprecation of ``pandas.DataFrame.applymap`` (:pr:`170`) :user:`fkiraly`
* [MNT] handle ``polars`` deprecations (:pr:`171`) :user:`fkiraly`


[2.1.1] - 2023-11-02
====================

Highlights
~~~~~~~~~~

* probabilistic regressor: multiple quantile regression (:pr:`108`) :user:`Ram0nB`
* probabilistic regressor: interface to ``MapieRegressor`` from ``mapie`` package
  (:pr:`136`) :user:`fkiraly`
* framework support for ``polars`` via mtypes (:pr:`130`) :user:`fkiraly`

Enhancements
~~~~~~~~~~~~

Data types, checks, conversions
^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] ``polars`` mtypes for data tables (:pr:`130`) :user:`fkiraly`

Probabilistic regression
^^^^^^^^^^^^^^^^^^^^^^^^

* [ENH] probabilistic regressors - input checks and support for more input types
  (:pr:`129`) :user:`fkiraly`
* [ENH] multiple quantile regression (:pr:`108`) :user:`Ram0nB`
* [ENH] interface ``MapieRegressor`` from ``mapie`` (:pr:`136`) :user:`fkiraly`

Test framework
^^^^^^^^^^^^^^

* [ENH] integrate ``check_estimator`` with ``TestAllEstimators`` and
  ``TestAllRegressors`` for python command line estimator testing
  (:pr:`138`) :user:`fkiraly`
* [ENH] improved conditional testing (:pr:`140`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] fix math in ``plotting`` docstrings (:pr:`121`) :user:`fkiraly`
* [DOC] improved probabilistic tabular regressor extension template
  (:pr:`137`) :user:`fkiraly`
* [DOC] typo fixes in regression extension template (:pr:`139`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] point readthedocs ``json`` switcher variable to GitHub
  (:pr:`125`) :user:`fkiraly`
* [MNT] change test OS versions to latest (:pr:`126`) :user:`fkiraly`

Fixes
~~~~~

* [BUG] fix test fixture generation logic (:pr:`142`) :user:`fkiraly`
* [BUG] fix retrieval in ``all_objects`` if ``filter_tags`` is provided
  (:pr:`141`) :user:`fkiraly`

Contributors
~~~~~~~~~~~~
:user:`fkiraly`,
:user:`Ram0nB`


[2.1.0] - 2023-10-09
====================

Python 3.12 compatibility release.

Contents
~~~~~~~~

* [MNT] [Dependabot](deps-dev): Update ``numpy`` requirement from
  ``<1.25,>=1.21.0`` to ``>=1.21.0,<1.27`` (:pr:`118`) :user:`dependabot`
* [MNT] Python 3.12 support - for ``skpro`` release 2.1.0 (:pr:`109`) :user:`fkiraly`


[2.0.1] - 2023-10-08
====================

Release with minor maintenance actions and enhancements.

Enhancements
~~~~~~~~~~~~

* [ENH] basic "test all estimators" suite (:pr:`89`) :user:`fkiraly`

Documentation
~~~~~~~~~~~~~

* [DOC] improvements to notebook 1 (:pr:`106`) :user:`fkiraly`

Maintenance
~~~~~~~~~~~

* [MNT] address deprecation of ``skbase.testing.utils.deep_equals``
  (:pr:`111`) :user:`fkiraly`
* [MNT] activate ``dependabot`` for version updates and maintenance
  (:pr:`110`) :user:`fkiraly`
* [MNT] [Dependabot](deps): Bump ``styfle/cancel-workflow-action`` from 0.9.1 to 0.12.0
  (:pr:`113`) :user:`dependabot`
* [MNT] [Dependabot](deps): Bump ``actions/dependency-review-action`` from 1 to 3
  (:pr:`114`) :user:`dependabot`
* [MNT] [Dependabot](deps): Bump ``actions/checkout`` from 3 to 4
  (:pr:`115`) :user:`dependabot`
* [MNT] [Dependabot](deps): Bump ``actions/download-artifact`` from 2 to 3
  (:pr:`116`) :user:`dependabot`
* [MNT] [Dependabot](deps): Bump ``actions/upload-artifact`` from 2 to 3
  (:pr:`117`) :user:`dependabot`


[2.0.0] - 2023-09-13
====================

Re-release of ``skpro``, newly rearchitected using ``skbase``!

Try out ``skpro v2`` on `Binder <https://mybinder.org/v2/gh/sktime/skpro/main?filepath=examples>`_!

Contributions, bug reports, and feature requests are welcome on the `issue tracker <https://github.com/sktime/skpro/issues>`_

or on the `community Discord <https://discord.com/invite/54ACzaFsn7>`_.

Contributors
~~~~~~~~~~~~
:user:`Alex-JG3`,
:user:`fkiraly`,
:user:`frthjf`

[1.0.1] - 2019-02-18
====================

First stable release of ``skpro``, last release before hiatus.

[1.0.0b] - 2017-12-08
=====================

First public release (beta) of ``skpro``.
