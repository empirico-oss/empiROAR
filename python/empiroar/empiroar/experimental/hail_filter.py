"""Hail Table GWAS filter: the Python face of `empiroar experimental hail-filter`.

Mirrors the CLI flag surface. The engine is not wired yet; constructing a
config and calling ``run()`` reaches the not-implemented stub.

**Nothing here is stable.** Flag names, the output partition, and this class
name may change with no deprecation cycle.

    from empiroar.experimental.hail_filter import HailFilterConfig
"""

from empiroar.core import HailFilterConfig

__all__ = [
    "HailFilterConfig",
]
