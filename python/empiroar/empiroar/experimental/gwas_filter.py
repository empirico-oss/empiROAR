"""GWAS and meta results filter: the Python face of `empiroar-gwas-filter`.

Mirrors Rust's ``empiroar::experimental::gwas_filter``. This module adds no
behaviour, only a path that says what the surface is. The input root's first
Hive level decides the tree: ``sample_set_id=`` keeps rows on ``p_value``,
``phenotype_id=`` keeps rows on ``meta_p_value``. ``GwasFilterResults`` reads
the sidecar, not the tree.

**Nothing here is stable.** Flag names, the output partition, and this class
name may change with no deprecation cycle.

    from empiroar.experimental.gwas_filter import GwasFilterConfig
    handle = config.run()
"""

from empiroar.core import GwasFilterConfig

__all__ = [
    "GwasFilterConfig",
]
