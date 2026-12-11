"""Prototype analyses, opted into rather than inherited.

The Python counterpart to Rust's ``empiroar::experimental``. A Rust consumer opts
into these analyses with a cargo feature; a wheel installer cannot, because cargo
features do not survive packaging -- ``pyo3-empiroar`` therefore ships them in its
default set and this package is where they are named as what they are.

Two things do the gating, and they are independent:

* **This import path.** ``from empiroar.experimental.causal_inference import
  MrResults`` states the opt-in in the caller's own committed code, where a reviewer
  sees it. The flat :mod:`empiroar.core` / :mod:`empiroar.results` names still
  resolve; this is the path to prefer, not a lock.
* **The runtime policy**, :mod:`empiroar.core.experimental`, which warns by default
  and can be turned into a hard refusal with ``EMPIROAR_EXPERIMENTAL=deny``. That
  one is a lock, and it applies whichever path reached the surface.

Nothing under this package makes the promises ``gwas`` or ``ld`` do: schemas, method
ids, flag and field names, and whether an analysis exists at all may change with no
deprecation cycle.
"""

from empiroar.core.experimental import (
    POLICY_ENV,
    ExperimentalDeniedError,
    ExperimentalInfo,
    ExperimentalPolicy,
    ExperimentalWarning,
    experimental,
    experimental_info,
    experimental_policy,
    is_experimental,
    require_experimental,
)
from empiroar.core.warnings import EmpiroarWarning
from empiroar.experimental import (
    causal_inference,
    finemap,
    gwas_filter,
    hail_filter,
    multicombo,
)

__all__ = [
    "EmpiroarWarning",
    "ExperimentalDeniedError",
    "ExperimentalInfo",
    "ExperimentalPolicy",
    "ExperimentalWarning",
    "POLICY_ENV",
    "causal_inference",
    "finemap",
    "gwas_filter",
    "hail_filter",
    "multicombo",
    "experimental",
    "experimental_info",
    "experimental_policy",
    "is_experimental",
    "require_experimental",
]
