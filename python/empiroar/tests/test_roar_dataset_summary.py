"""`hard_calls` in roar `metadata.json`, as `RoarDatasetSummary` reads it.

The literal shapes are the ones empiroar_core::hard_call_rule::HardCallRule
serializes; the convert test reads what the Rust writer actually produced.
"""

from __future__ import annotations

import json
import pathlib
import re

import pytest

from empiroar.core import ConvertConfig
from empiroar.dev.fixtures import write_mini_plink
from empiroar.results import HardCallRule, RoarDataset
from empiroar.results.records.roar import roar_dataset_summary_from_dict

_BASE: dict[str, object] = {
    "total_sample_count": 1,
    "total_entity_count": 0,
    "sample_ids": ["s1"],
    "description": "d",
    "file_mappings": [],
    "package_version": "0.0.0",
    "last_updated_utc": "2026-01-01T00:00:00Z",
}


def test_descriptor_preserves_entity_type_and_file_row_counts() -> None:
    mapping = {
        "chrom": "chr1",
        "min_pos": 1,
        "max_pos": 10,
        "file_path": "chrom=chr1/part.parquet",
        "row_count": 3,
    }
    metadata = roar_dataset_summary_from_dict(
        {**_BASE, "genetic_entity_type": "gene_burden", "file_mappings": [mapping]}
    )

    assert metadata.genetic_entity_type == "gene_burden"
    assert metadata.file_mappings[0].row_count == 3
    assert metadata.to_dict()["genetic_entity_type"] == "gene_burden"
    assert metadata.to_dict()["file_mappings"] == [mapping]


def test_legacy_descriptor_defaults_to_variants_and_unknown_file_counts() -> None:
    metadata = roar_dataset_summary_from_dict(
        {
            **_BASE,
            "file_mappings": [
                {
                    "chrom": "chr1",
                    "min_pos": 1,
                    "max_pos": 10,
                    "file_path": "chrom=chr1/part.parquet",
                }
            ],
        }
    )

    assert metadata.genetic_entity_type == "variant"
    assert metadata.file_mappings[0].row_count == 0


def test_descriptor_can_omit_total_count_for_footer_fallback() -> None:
    raw = {key: value for key, value in _BASE.items() if key != "total_entity_count"}

    metadata = roar_dataset_summary_from_dict(raw)

    assert metadata.total_entity_count is None
    assert metadata.to_dict()["total_entity_count"] is None


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (
            {"rule": "file", "field": "GT"},
            HardCallRule(rule="file", field="GT"),
        ),
        (
            {"rule": "probability", "min_probability": 0.9, "field": "probabilities"},
            HardCallRule(
                rule="probability", field="probabilities", min_probability=0.9
            ),
        ),
        (
            {"rule": "dosage", "max_dosage_distance": 0.1, "field": "DS"},
            HardCallRule(rule="dosage", field="DS", max_dosage_distance=0.1),
        ),
        (
            {"rule": "file", "field": "mixed"},
            HardCallRule(rule="file", field="mixed"),
        ),
    ],
)
def test_hard_calls_read_and_write_the_metadata_json_shape(
    raw: dict[str, object], expected: HardCallRule
) -> None:
    metadata = roar_dataset_summary_from_dict({**_BASE, "hard_calls": raw})

    assert metadata.hard_calls == expected
    assert metadata.to_dict()["hard_calls"] == raw


def test_metadata_without_hard_calls_reads_as_unknown() -> None:
    metadata = roar_dataset_summary_from_dict(dict(_BASE))

    assert metadata.hard_calls is None
    assert metadata.to_dict()["hard_calls"] is None


def test_null_hard_calls_reads_as_unknown() -> None:
    metadata = roar_dataset_summary_from_dict({**_BASE, "hard_calls": None})

    assert metadata.hard_calls is None


# What both metadata.json readers accept: None is refused, a string is the
# recorded form it reads back as. Copied from READER_PARITY in
# crates/empiroar-core/tests/core/hard_call_rule_test.rs; change both together.
_READER_PARITY: list[tuple[str, str | None]] = [
    (
        '{"rule":"dosage","max_dosage_distance":0.5,"field":"DS"}',
        '{"rule":"dosage","max_dosage_distance":0.5,"field":"DS"}',
    ),
    (
        '{"rule":"probability","min_probability":1,"field":"GP"}',
        '{"rule":"probability","min_probability":1.0,"field":"GP"}',
    ),
    ('{"rule":"dosage","max_dosage_distance":0.5000004,"field":"DS"}', None),
    ('{"rule":"dosage","max_dosage_distance":-0.0000004,"field":"DS"}', None),
    ('{"rule":"probability","min_probability":1.0000004,"field":"GP"}', None),
    ('{"rule":"probability","min_probability":1.5,"field":"GP"}', None),
    (
        '{"rule":"file","field":"GT","min_probability":0.9}',
        '{"rule":"file","field":"GT"}',
    ),
    (
        '{"rule":"file","field":"genotypes","max_dosage_distance":"x"}',
        '{"rule":"file","field":"genotypes"}',
    ),
    (
        '{"rule":"probability","min_probability":0.9,"max_dosage_distance":0.1,"field":"GP"}',
        '{"rule":"probability","min_probability":0.9,"field":"GP"}',
    ),
    (
        '{"rule":"dosage","max_dosage_distance":0.1,"min_probability":"x","field":"DS"}',
        '{"rule":"dosage","max_dosage_distance":0.1,"field":"DS"}',
    ),
    (
        '{"rule":"dosage","max_dosage_distance":0,"field":"hard-call track"}',
        '{"rule":"dosage","max_dosage_distance":0.0,"field":"hard-call track"}',
    ),
    (
        '{"rule":"dosage","max_dosage_distance":0.1000004,"field":"mixed"}',
        '{"rule":"dosage","max_dosage_distance":0.1,"field":"mixed"}',
    ),
    (
        '{"rule":"probability","min_probability":-0.0,"field":"probabilities"}',
        '{"rule":"probability","min_probability":0.0,"field":"probabilities"}',
    ),
    (
        '{"rule":"file","field":"GT","note":1}',
        '{"rule":"file","field":"GT"}',
    ),
    ('{"rule":"file","field":"FT"}', None),
    ('{"rule":"file","field":"gt"}', None),
    ('{"rule":"file","field":1}', None),
    ('{"rule":"file"}', None),
    ('{"rule":"guess","field":"GT"}', None),
    ('{"rule":"Dosage","max_dosage_distance":0.1,"field":"DS"}', None),
    ('{"field":"GT"}', None),
    ('{"rule":"probability","field":"GP"}', None),
    ('{"rule":"dosage","field":"DS"}', None),
    ('{"rule":"dosage","max_dosage_distance":"0.1","field":"DS"}', None),
    ('{"rule":"dosage","max_dosage_distance":null,"field":"DS"}', None),
    ('{"rule":"probability","min_probability":true,"field":"GP"}', None),
    ('"dosage"', None),
    ("[]", None),
]


@pytest.mark.parametrize(("raw", "expected"), _READER_PARITY)
def test_the_reader_accepts_and_refuses_the_parity_matrix(
    raw: str, expected: str | None
) -> None:
    metadata = {**_BASE, "hard_calls": json.loads(raw)}
    if expected is None:
        with pytest.raises(ValueError):
            roar_dataset_summary_from_dict(metadata)
        return

    hard_calls = roar_dataset_summary_from_dict(metadata).hard_calls

    assert hard_calls is not None
    assert json.dumps(hard_calls.to_dict(), separators=(",", ":")) == expected


@pytest.mark.parametrize(
    ("raw", "message"),
    [
        ("dosage", "hard_calls must be an object or null, got 'dosage'"),
        (
            {"rule": "guess", "field": "GT"},
            "hard_calls has unknown rule 'guess'; expected file, probability or dosage",
        ),
        (
            {"rule": "file", "field": "FT"},
            "hard_calls has unknown field 'FT'; expected one of GT, DS, GP, "
            "probabilities, hard-call track, genotypes, mixed",
        ),
        (
            {"rule": "dosage", "max_dosage_distance": "0.1", "field": "DS"},
            "hard_calls rule 'dosage' needs a numeric max_dosage_distance, got '0.1'",
        ),
        (
            {"rule": "probability", "min_probability": True, "field": "GP"},
            "hard_calls rule 'probability' needs a numeric min_probability, got True",
        ),
        (
            {"rule": "dosage", "max_dosage_distance": 0.5000004, "field": "DS"},
            "hard_calls max_dosage_distance must be between 0 and 0.5, got 0.5000004",
        ),
    ],
)
def test_a_refusal_names_the_bad_value(raw: object, message: str) -> None:
    with pytest.raises(ValueError, match=re.escape(message)):
        roar_dataset_summary_from_dict({**_BASE, "hard_calls": raw})


def test_a_plink_convert_records_file_over_the_genotypes(
    tmp_path: pathlib.Path,
) -> None:
    bed, bim, fam = write_mini_plink(tmp_path / "plink")
    roar = tmp_path / "mini.roar"
    ConvertConfig(
        str(roar) + "/",
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        write_mode="overwrite",
        threads=1,
    ).run()

    dataset = RoarDataset.from_path(str(roar))

    summary = dataset.summary
    assert summary is not None
    assert summary.hard_calls == HardCallRule(rule="file", field="genotypes")
