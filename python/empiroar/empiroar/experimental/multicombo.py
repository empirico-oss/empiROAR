"""Composite genotypes: the Python face of `empiroar experimental multicombo`.

Mirrors Rust's ``empiroar::experimental::multicombo``. This module adds no
behaviour, only a path that says what the surface is. A run writes a roar
dataset, which ``RoarDataset`` reads like any other; ``MulticomboResults``
reads the run sidecar and the per-combo manifest.

**Nothing here is stable.** Flag names, the manifest layout, and this class
name may change with no deprecation cycle.

    from empiroar.experimental.multicombo import MulticomboConfig, MulticomboResults
    handle = config.run()
    results = MulticomboResults.from_run(handle)
    meta = results.metadata.get(handle.run_id)
    skipped = [r for r in results.manifest_records() if r.status == "skipped"]
"""

from empiroar.core import MulticomboConfig
from empiroar.results import MulticomboResults

__all__ = [
    "MulticomboConfig",
    "MulticomboResults",
]
