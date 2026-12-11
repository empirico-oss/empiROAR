"""Typed Python API for the ``empiroar-simulation`` prototype.

Turns a tskit ``.trees`` file into a ROAR genotype dataset, optionally against a
synthetic reference with realistic alt-major orientation and optionally with a
seeded missingness mask. The work happens in Rust; this package builds a JSON
config, hands it to the ``empiroar.simulation._simulation`` extension, and parses
the result document it returns.

Author the file with ``msprime.sim_ancestry`` / ``sim_mutations`` (or any other
tskit writer), then pass the path. Empiroar never imports msprime.
``pip install empiroar[simulation]`` is the ROAR pipeline, not a simulator: if
you do not already have msprime, you cannot simulate here, but you can still
ingest a ``.trees`` file from a colleague. ``convert --from trees`` /
``trees_to_roar`` take the same path-in shape. Use a nucleotide mutation model
(for example ``msprime.JC69()``) unless you pass
``AlleleLabelling.RELABEL_NON_NUCLEOTIDE``. Isolated samples decode as missing.

    from empiroar.simulation import (
        ChromSpec,
        SimulateCohortConfig,
        simulate_cohort_to_roar,
    )

    result = simulate_cohort_to_roar(
        SimulateCohortConfig(
            trees_path="chr21.trees",
            output_path="chr21.roar",
            chroms=ChromSpec("chr21:0-48174152"),
            reference_fasta="chr21.sim.fasta",
        )
    )
    print(result.dataset_path, result.total_seconds)

# Why ``empiroar.simulation`` and not ``empiroar.experimental.simulation``

The prototype belongs behind the experimental boundary, but
``empiroar/experimental/`` is a *regular* package: it has an ``__init__.py``, so
a separate distribution cannot contribute a subtree into it without shadowing it
on install. ``empiroar/simulation/`` is the only path a distribution of its own
can own under the ``empiroar`` namespace, which makes this a layout constraint
rather than a statement about stability. The stability contract is the one the
Rust crate declares: subcommands, config keys and result schemas may change
without a deprecation cycle.

# Why its own extension module

``pip install empiroar[simulation]`` brings its own native extension rather than
adding entry points to ``empiroar.core._empiroar``. ``tskit`` vendors its C
sources and runs ``bindgen``, which needs ``libclang`` on the build host; folding
it into the base extension would put that cost into every ``empiroar`` wheel,
container image and release binary for a path only a simulated cohort reaches.
"""

from __future__ import annotations

from importlib.metadata import PackageNotFoundError
from importlib.metadata import version as _dist_version

try:
    __version__ = _dist_version("empiroar-simulation")
except PackageNotFoundError:  # pragma: no cover - dev tree before install
    __version__ = "0.0.0"

from empiroar.simulation.configs import (
    DEFAULT_ALT_MAJOR_FRACTION,
    DEFAULT_ALT_MAJOR_SEED,
    DEFAULT_CHROM,
    DEFAULT_MISSINGNESS_SEED,
    AddMissingnessConfig,
    AlleleLabelling,
    ChromLayout,
    ChromSpec,
    MissingnessStep,
    PlanPolicy,
    ReferenceFromTreeConfig,
    ReferenceUnalignedVariants,
    SimulateCohortConfig,
    SingleChrom,
    TreesToRoarConfig,
    WriteTuning,
)
from empiroar.simulation.errors import (
    SimulationConfigError,
    SimulationError,
    SimulationResultError,
    SimulationRunError,
)
from empiroar.simulation.results import (
    AddMissingnessResult,
    ChromWriteSummary,
    ConversionReport,
    Gaps,
    PlanIrregularities,
    PlanSummary,
    PositionIrregularity,
    ReferenceFromTreeResult,
    ReferenceTally,
    RunIrregularities,
    SimulateCohortResult,
    SkippedVariant,
    StepTiming,
    StepTimings,
    TreesToRoarResult,
)
from empiroar.simulation.runner import (
    add_missingness,
    reference_from_tree,
    simulate_cohort_to_roar,
    trees_to_roar,
)

# The repository's convention is that ``__init__.py`` files do not re-export.
# This one does, and declares ``__all__`` to do it, because ``empiroar.simulation``
# is the import path the issue specifies as public and because the package is
# marked PEP 561: without an explicit export list a type checker treats every one
# of these names as private to its defining module and flags each use of
# ``from empiroar.simulation import ...``. The same reasoning applies to
# ``empiroar.testkit``, which does the same thing.
__all__ = [
    "DEFAULT_ALT_MAJOR_FRACTION",
    "DEFAULT_ALT_MAJOR_SEED",
    "DEFAULT_CHROM",
    "DEFAULT_MISSINGNESS_SEED",
    "AddMissingnessConfig",
    "AddMissingnessResult",
    "AlleleLabelling",
    "ChromLayout",
    "ChromSpec",
    "ChromWriteSummary",
    "ConversionReport",
    "Gaps",
    "MissingnessStep",
    "PlanIrregularities",
    "PlanPolicy",
    "PlanSummary",
    "PositionIrregularity",
    "ReferenceFromTreeConfig",
    "ReferenceFromTreeResult",
    "ReferenceTally",
    "ReferenceUnalignedVariants",
    "RunIrregularities",
    "SimulateCohortConfig",
    "SimulateCohortResult",
    "SimulationConfigError",
    "SimulationError",
    "SimulationResultError",
    "SimulationRunError",
    "SingleChrom",
    "SkippedVariant",
    "StepTiming",
    "StepTimings",
    "TreesToRoarConfig",
    "TreesToRoarResult",
    "WriteTuning",
    "__version__",
    "add_missingness",
    "reference_from_tree",
    "simulate_cohort_to_roar",
    "trees_to_roar",
]
