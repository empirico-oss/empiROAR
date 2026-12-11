"""Pairwise Mendelian randomization: the Python face of `empiroar-causal-inference`.

Mirrors Rust's ``empiroar::experimental::causal_inference``. Every name here is
re-exported from :mod:`empiroar.core` and :mod:`empiroar.results`, where the
implementations live -- this module adds no behaviour, only a path that says what
the surface is. The runtime gate sits on the readers (see
:mod:`empiroar.core.experimental`); the typed run surface
``MrConfig.run()`` is deliberately ungated, so importing from here or from the
flat modules is the same call under the same policy.

**Nothing here is stable.** Result schemas, method identifiers, config field names,
and these class names may change with no deprecation cycle. Parquet written by one
version is readable by that version and nothing more.

    from empiroar.experimental.causal_inference import MrConfig, MrResults
    handle = config.run()                     # ungated typed run
    results = MrResults.from_run(handle)     # gated experimental reader
"""

from empiroar.core import (
    MrConfig,
    PairwiseMrCounts,
)
from empiroar.results import (
    MrInstrumentRecord,
    MrInstrumentsResults,
    MrResultRecord,
    MrResults,
    PairwiseMrRunMetadata,
)

__all__ = [
    "MrConfig",
    "MrInstrumentRecord",
    "MrInstrumentsResults",
    "MrResultRecord",
    "MrResults",
    "PairwiseMrCounts",
    "PairwiseMrRunMetadata",
]
