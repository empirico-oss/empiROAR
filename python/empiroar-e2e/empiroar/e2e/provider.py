"""The ``empiroar-e2e`` testkit provider bundle.

``providers.definitions: [empiroar.e2e.provider:e2e_provider]`` replaces the
per-entity enumeration in the repository-root ``testkit.settings.yaml``. The
declaration lives next to the code that owns it, so adding a strategy or a
check to a case is a one-file change.

The bundle is exposed as a *function*, not a module-level instance: importing
this module must stay inert (and ``python/AGENTS.md`` forbids re-exporting from
``__init__.py``, so the package root is not an option either). The resolver calls
it exactly once per build.

Every entry here is registered because ``build_definitions`` round-trips each
``TestCase`` back through the string-keyed ``CaseConfig``, so a case's strategy
and check *names* must be resolvable at build time.
"""

from __future__ import annotations

from empiroar.e2e.cases.multicombo_gwas_e2e.checks import (
    ComboGwasRows,
    MulticomboManifestStatus,
    MulticomboSummaryLine,
    SingleVariantComboParity,
)
from empiroar.e2e.cases.multicombo_gwas_e2e.invocation import (
    MulticomboCliStrategy,
    PlantedCohortGwasStrategy,
    PlantedCohortWgrStrategy,
)
from empiroar.e2e.cases.pheno_assoc_grid_perf.case import pheno_assoc_grid_perf_case
from empiroar.e2e.cases.pheno_assoc_grid_perf.checks import (
    PhenoAssocDuration,
    PhenoAssocGridRows,
)
from empiroar.e2e.cases.pheno_assoc_grid_perf.invocation import PhenoAssocGridStrategy
from empiroar.testkit.provider import TestkitDefinitions


def e2e_provider() -> TestkitDefinitions:
    """Return every case, strategy, and check this suite ships."""
    return TestkitDefinitions(
        cases=(pheno_assoc_grid_perf_case(),),
        case_files=("cases/multicombo_gwas_e2e/case.yaml",),
        strategies=(
            PhenoAssocGridStrategy,
            PlantedCohortWgrStrategy,
            PlantedCohortGwasStrategy,
            MulticomboCliStrategy,
        ),
        checks=(
            PhenoAssocDuration,
            PhenoAssocGridRows,
            MulticomboSummaryLine,
            MulticomboManifestStatus,
            ComboGwasRows,
            SingleVariantComboParity,
        ),
    )
