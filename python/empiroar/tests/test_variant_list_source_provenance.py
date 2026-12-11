"""``VariantListSourceProvenance``: parsing, wire round trip, schema alignment.

The payloads are the serde shapes the Rust
``empiroar_identity::variant_source::VariantListSourceProvenance`` writes:
``analysis_sample_set_id`` and ``partition_sample_set_id`` are omitted when
``None`` and ``owner_run_ids`` when empty.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
from dataclasses import dataclass
from typing import get_args

import pytest

from empiroar.results.records.metadata import (
    VariantListSourceKind,
    VariantListSourceProvenance,
    _to_dict,
    from_dict,
)

_ENVELOPE_SCHEMA = (
    pathlib.Path(__file__).resolve().parents[3]
    / "crates"
    / "empiroar"
    / "schemas"
    / "run_metadata_envelope.schema.json"
)

FILE_ENTRY = {
    "kind": "file",
    "path": "s3://bucket/lists/keep.txt",
    "resolved_file_count": 1,
    "id_count": 1200,
    "id_digest": "3f9a0c11d27e4b85",
}
PRUNE_ROOT_ENTRY = {
    "kind": "prune_root",
    "path": "s3://bucket/prune",
    "partition_sample_set_id": "EUR",
    "owner_run_ids": ["prune-a", "prune-b"],
    "resolved_file_count": 22,
    "id_count": 48311,
    "id_digest": "00c4e1f2a9b8d7e6",
}
INLINE_ENTRY = {
    "kind": "inline",
    "path": "inline",
    "resolved_file_count": 0,
    "id_count": 3,
    "id_digest": "ffffffffffffffff",
}
PER_SAMPLE_SET_ENTRY = {
    "analysis_sample_set_id": "AFR",
    "kind": "prune_partition",
    "path": "s3://bucket/prune/sample_set_id=AFR",
    "partition_sample_set_id": "AFR",
    "owner_run_ids": ["prune-a"],
    "resolved_file_count": 21,
    "id_count": 51002,
    "id_digest": "0000000000000000",
}


@dataclass(frozen=True, slots=True)
class _Inputs:
    variant_list_sources: list[VariantListSourceProvenance]


def _parse(raw: dict[str, object]) -> VariantListSourceProvenance:
    record = from_dict(VariantListSourceProvenance, raw)
    assert isinstance(record, VariantListSourceProvenance)
    return record


def test_file_entry_parses_with_absent_optionals() -> None:
    record = _parse(FILE_ENTRY)
    assert record.kind == "file"
    assert record.path == "s3://bucket/lists/keep.txt"
    assert record.resolved_file_count == 1
    assert record.id_count == 1200
    assert record.id_digest == "3f9a0c11d27e4b85"
    assert record.analysis_sample_set_id is None
    assert record.partition_sample_set_id is None
    assert record.owner_run_ids == ()


def test_prune_root_entry_parses_owners_and_partition() -> None:
    record = _parse(PRUNE_ROOT_ENTRY)
    assert record.kind == "prune_root"
    assert record.partition_sample_set_id == "EUR"
    assert record.owner_run_ids == ("prune-a", "prune-b")
    assert record.analysis_sample_set_id is None


def test_inline_entry_parses_with_no_files() -> None:
    record = _parse(INLINE_ENTRY)
    assert record.kind == "inline"
    assert record.path == "inline"
    assert record.resolved_file_count == 0
    assert record.owner_run_ids == ()


def test_per_sample_set_entry_parses_its_analysis_sample_set() -> None:
    record = _parse(PER_SAMPLE_SET_ENTRY)
    assert record.kind == "prune_partition"
    assert record.analysis_sample_set_id == "AFR"
    assert record.partition_sample_set_id == "AFR"
    assert record.owner_run_ids == ("prune-a",)


@pytest.mark.parametrize(
    "raw",
    [FILE_ENTRY, PRUNE_ROOT_ENTRY, INLINE_ENTRY, PER_SAMPLE_SET_ENTRY],
    ids=["file", "prune_root", "inline", "per_sample_set"],
)
def test_to_dict_reproduces_the_rust_wire_shape(raw: dict[str, object]) -> None:
    assert _parse(raw).to_dict() == raw


def test_nested_entries_keep_the_wire_shape() -> None:
    raw = {"variant_list_sources": [FILE_ENTRY, PER_SAMPLE_SET_ENTRY]}
    inputs = from_dict(_Inputs, raw)
    assert isinstance(inputs, _Inputs)
    assert all(
        isinstance(entry, VariantListSourceProvenance)
        for entry in inputs.variant_list_sources
    )
    assert _to_dict(inputs) == raw


def test_an_unknown_kind_is_rejected() -> None:
    with pytest.raises(ValueError, match="glob"):
        _parse({**FILE_ENTRY, "kind": "glob"})


def test_fields_match_the_envelope_def() -> None:
    envelope = json.loads(_ENVELOPE_SCHEMA.read_text())
    definition = envelope["$defs"]["VariantListSourceProvenance"]
    assert definition["properties"]["kind"]["enum"] == list(
        get_args(VariantListSourceKind)
    )
    names = {f.name for f in dataclasses.fields(VariantListSourceProvenance)}
    assert names == set(definition["properties"])
    required = {
        f.name
        for f in dataclasses.fields(VariantListSourceProvenance)
        if f.default is dataclasses.MISSING
    }
    assert required == set(definition["required"])
