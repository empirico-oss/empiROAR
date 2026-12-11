"""Type-to-reader registry for empiroar outputs."""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Protocol, runtime_checkable

from empiroar.results import (
    GwasResults,
    LdClumpResults,
    LdPairsResults,
    MetaResults,
    MrInstrumentsResults,
    MrResults,
    PhenoAssocResults,
    RoarDataset,
    RoarDatasetSummary,
    WgrResults,
)

from empiroar.testkit.core.checks.base import OutputReader

ReaderFactory = Callable[[str], OutputReader]

DEFAULT_READERS: dict[str, ReaderFactory] = {
    "gwas_results": GwasResults.from_path,
    "loco_offsets": WgrResults.from_path,
    "meta_results": MetaResults.from_path,
    "roar_dataset": RoarDataset.from_path,
    "pheno_assoc_results": PhenoAssocResults.from_path,
    "ld_pairs": LdPairsResults.from_path,
    "ld_clump": LdClumpResults.from_path,
    # `from_run_root`, not `from_path`: a pairwise-MR run writes each table into its
    # own subdirectory of one output root with the metadata sidecar beside them, and
    # `get_reader` is handed that root. The reader owns the subdirectory, which is
    # what lets one run emit two readable tables.
    "mr_results": MrResults.from_run_root,
    "mr_instruments": MrInstrumentsResults.from_run_root,
}


def get_reader(
    output_type: str,
    path: str,
    readers: Mapping[str, ReaderFactory],
) -> OutputReader:
    """Construct the read-side object for a declared output type.

    ``readers`` is the build-scoped output-type reader mapping
    (``plugins.readers``).
    """
    try:
        factory = readers[output_type]
    except KeyError as exc:
        known = ", ".join(sorted(readers))
        raise ValueError(
            f"unknown output type {output_type!r}; known types: {known}"
        ) from exc
    return factory(path)


def known_output_types(readers: Mapping[str, ReaderFactory]) -> tuple[str, ...]:
    return tuple(sorted(readers))


@runtime_checkable
class _HasRoarSummary(Protocol):
    @property
    def summary(self) -> RoarDatasetSummary | None: ...


def read_roar_summary(reader: object) -> RoarDatasetSummary | None:
    """Read a ROAR dataset's ``metadata.json`` summary from an output reader.

    Checks written outside this repository (the external E2E suite) call this
    instead of reaching into ``RoarDataset`` themselves. The reader's attribute
    layout has changed between releases, and keeping the lookup here lets it
    change in the same pull request as the reader, rather than breaking the
    suite after the fact.

    Example:
        >>> reader = get_reader("roar_dataset", path, DEFAULT_READERS)
        >>> summary = read_roar_summary(reader)
        >>> sample_ids = summary.sample_ids if summary is not None else []

    Args:
        reader: A reader for a ``roar_dataset`` output, as returned by
            :func:`get_reader`.

    Returns:
        The parsed summary, or ``None`` when the dataset has no
        ``metadata.json``.

    Raises:
        TypeError: ``reader`` has no dataset summary (it is not a ROAR reader).
    """
    if not isinstance(reader, _HasRoarSummary):
        raise TypeError(
            f"{type(reader).__name__} has no ROAR dataset summary; "
            "read_roar_summary expects a roar_dataset reader"
        )
    return reader.summary
