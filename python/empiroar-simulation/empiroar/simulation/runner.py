"""Calling the native extension: one JSON document in, one JSON document out.

# Why a document rather than arguments

The prototype's cross-language contract is defined exactly once, by the
``#[serde(default, deny_unknown_fields)]`` derives on its Rust config structs and
the ``Serialize`` derives on its results. Mirroring those fields as extension
arguments would put a second definition of the same contract in the one place
where drift is invisible -- a field the extension forgot to forward would compile,
run, and produce a dataset configured differently from what was asked for.
Handing the document straight across means a key this package renames is rejected
by name and line, and a field added in Rust arrives the moment a dataclass names
it.

# Why the failures are re-raised rather than returned

The extension's three exception types say which side of the boundary failed. They
are translated into this package's own here so the config document travels with
them: it is what makes a failed run reproducible by hand, and nothing else holds
it once the call returns.
"""

from __future__ import annotations

import json
from typing import Callable, Mapping, TypeVar

from empiroar.simulation import _simulation
from empiroar.simulation.configs import (
    AddMissingnessConfig,
    ReferenceFromTreeConfig,
    SimulateCohortConfig,
    TreesToRoarConfig,
)
from empiroar.simulation.errors import (
    SimulationConfigError,
    SimulationResultError,
    SimulationRunError,
)
from empiroar.simulation.results import (
    AddMissingnessResult,
    ReferenceFromTreeResult,
    SimulateCohortResult,
    TreesToRoarResult,
)

ResultT = TypeVar("ResultT")


def _invoke(
    operation: Callable[[str], str],
    payload: Mapping[str, object],
    parse: Callable[[Mapping[str, object]], ResultT],
) -> ResultT:
    """Run one operation over its config document and parse what it returns.

    The document is pretty-printed with sorted keys so that a copy taken from
    :attr:`SimulationRunError.config_json` is directly re-runnable.
    """
    config_json = json.dumps(payload, indent=2, sort_keys=True)
    try:
        document = operation(config_json)
    except _simulation.ConfigError as rejected:
        raise SimulationConfigError(
            str(rejected), config_json=config_json
        ) from rejected
    except _simulation.RunError as failed:
        raise SimulationRunError(str(failed), config_json=config_json) from failed
    except _simulation.ResultEncodingError as unencodable:
        raise SimulationResultError(str(unencodable)) from unencodable
    return _parse(document, parse)


def _parse(
    document: str,
    parse: Callable[[Mapping[str, object]], ResultT],
) -> ResultT:
    try:
        decoded = json.loads(document)
    except json.JSONDecodeError as error:
        raise SimulationResultError(
            f"the operation succeeded but its result is not one JSON document: {error}",
            document=document,
        ) from error
    if not isinstance(decoded, dict):
        raise SimulationResultError(
            f"the operation returned a JSON {type(decoded).__name__} where the "
            f"result object was expected",
            document=document,
        )
    raw: Mapping[str, object] = {str(key): value for key, value in decoded.items()}
    try:
        return parse(raw)
    except SimulationResultError as error:
        # Re-raised so the message keeps the field path the field-level check
        # produced while gaining the document it came from, which is what makes a
        # version skew readable rather than merely named.
        raise SimulationResultError(str(error), document=document) from error


def reference_from_tree(config: ReferenceFromTreeConfig) -> ReferenceFromTreeResult:
    """Write a synthetic reference FASTA and ``.fai`` for a tree sequence's sites.

    Pass one of the two-pass reference workflow. Its ``policy`` must be the same
    one :func:`trees_to_roar` is later given: the reference pass writes the plan
    fingerprint beside the FASTA and an ingest whose plan does not match is
    rejected.

    ``result.timings`` holds per-step wall-clock seconds measured in Rust, not by
    Python around the call.
    """
    return _invoke(
        _simulation.reference_from_tree,
        config.to_json_dict(),
        ReferenceFromTreeResult.from_json,
    )


def trees_to_roar(config: TreesToRoarConfig) -> TreesToRoarResult:
    """Write a tree sequence as a ROAR dataset.

    With ``config.reference_fasta`` set, rows are oriented against that reference
    and the result carries the shared writer stack's
    :class:`~empiroar.simulation.results.ConversionReport`; without it the dataset
    is Tier C and the REF/ALT labels are the decoder's provisional ones.

    ``result.timings`` holds per-step wall-clock seconds measured in Rust, not by
    Python around the call.
    """
    return _invoke(
        _simulation.trees_to_roar,
        config.to_json_dict(),
        TreesToRoarResult.from_json,
    )


def add_missingness(config: AddMissingnessConfig) -> AddMissingnessResult:
    """Rewrite a ROAR dataset with a seeded missingness mask.

    Reads any ROAR dataset, not only one this pipeline wrote, and always writes a
    new one: the output is cleared before it is written, so masking in place would
    delete the input.

    ``result.timings`` holds per-step wall-clock seconds measured in Rust, not by
    Python around the call.
    """
    return _invoke(
        _simulation.add_missingness,
        config.to_json_dict(),
        AddMissingnessResult.from_json,
    )


def simulate_cohort_to_roar(config: SimulateCohortConfig) -> SimulateCohortResult:
    """Run the reference pass, the ingest and the optional mask over one plan.

    Prefer this over calling the three in sequence. The plan is built once and
    handed to every pass, so the reference and the dataset cannot disagree about
    positions or REF/ALT labelling, and ``result.dataset_path`` names the dataset
    to read without the caller having to work out whether a mask ran.

    ``result.timings`` holds per-step wall-clock seconds measured in Rust, not by
    Python around the call; steps are prefixed with the pass that recorded them,
    and ``result.total_seconds`` is the whole run.
    """
    return _invoke(
        _simulation.simulate_cohort_to_roar,
        config.to_json_dict(),
        SimulateCohortResult.from_json,
    )
