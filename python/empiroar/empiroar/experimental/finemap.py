"""Summary-statistics fine-mapping: the Python face of `empiroar-finemap`.

Mirrors Rust's ``empiroar::experimental::finemap``. ``FinemapSusiexConfig``
runs ``empiroar experimental finemap-susiex``, a port of SuSiEx (Yuan et al.
2024, MIT). ``SusiexResults`` reads its sidecar and credible-set tables.

**Nothing here is stable.** Flag names, table columns, and these class names may
change with no deprecation cycle.

    from empiroar.experimental.finemap import FinemapSusiexConfig, SusiexResults
    handle = FinemapSusiexConfig(gwas, "ldl", cohort, out, region=["1:1-500000"]).run()
    results = SusiexResults.from_run(handle)
"""

from empiroar.core import FinemapSusiexConfig
from empiroar.results import SusiexResults, SusiexRunMetadata

__all__ = [
    "FinemapSusiexConfig",
    "SusiexResults",
    "SusiexRunMetadata",
]
