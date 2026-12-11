"""``MulticomboResults`` over a real ``experimental multicombo`` run.

The run reads the checked-in two-chromosome LOCO cohort
(``tests/loco_oracle/fixtures/cohort.roar``), which stores ``chr2:9229:G:T``,
so the spec's ``chr2:9229:T:G`` resolves as a swapped term.
"""

from __future__ import annotations

import json
import pathlib

import pyarrow
import pytest

from empiroar.core import EmpiroarError, MulticomboConfig
from empiroar.results import MulticomboResults
from empiroar.results.records.multicombo import (
    MulticomboDroppedCondition,
    MulticomboManifestRecord,
    MulticomboTermRecord,
)

_COHORT = (
    pathlib.Path(__file__).resolve().parents[3]
    / "tests"
    / "loco_oracle"
    / "fixtures"
    / "cohort.roar"
)


def _combo(name: str, *conditions: tuple[int, list[tuple[str, int]]]) -> str:
    return json.dumps(
        {
            "type": "multicombo",
            "name": name,
            "default_value": 0,
            "conditions": [
                {
                    "output_value": value,
                    "variant_calls": [{"variant": v, "call": c} for v, c in terms],
                }
                for value, terms in conditions
            ],
        }
    )


CROSS = _combo(
    "cross",
    (1, [("2:16222:G:T", 1), ("chr1:9503:G:C", 1)]),
    (1, [("2:16222:G:T", 1), ("chr1:9503:G:C", 1)]),
)
SWAPPED = _combo("swapped", (1, [("chr2:9229:T:G", 2)]))
ABSENT = _combo("absent", (1, [("chr2:99999:A:G", 1)]))


def _run(tmp: pathlib.Path, *combos: str) -> str:
    jsonl = tmp / "combos.jsonl"
    jsonl.write_text("\n".join(combos) + "\n", encoding="utf-8")
    output = str(tmp / "combos.roar")
    config = MulticomboConfig(
        str(_COHORT), str(jsonl), output, threads=1, run_id="reader-run"
    )
    config.run()
    return output


@pytest.fixture(scope="module")
def written(tmp_path_factory: pytest.TempPathFactory) -> MulticomboResults:
    output = _run(tmp_path_factory.mktemp("multicombo"), CROSS, SWAPPED, ABSENT)
    return MulticomboResults.from_path(output)


def test_manifest_is_a_lazy_dataset_in_jsonl_order(
    written: MulticomboResults,
) -> None:
    dataset = written.manifest()
    assert isinstance(dataset, pyarrow.dataset.Dataset)
    table = dataset.to_table(columns=["name", "status", "skip_reason"])
    assert table.to_pylist() == [
        {"name": "cross", "status": "ok", "skip_reason": None},
        {"name": "swapped", "status": "ok", "skip_reason": None},
        {"name": "absent", "status": "skipped", "skip_reason": "absent_variant"},
    ]


def test_records_carry_placement_dropped_conditions_and_terms(
    written: MulticomboResults,
) -> None:
    cross, swapped, absent = written.manifest_records()

    assert (cross.entity_id, cross.anchor_chrom, cross.anchor_position) == (
        "combo:cross",
        "chr1",
        9503,
    )
    assert cross.chromosomes == ("chr1", "chr2")
    assert cross.partition == "chr1"
    assert (cross.run_id, cross.missing_policy, cross.allele_swap_remap) == (
        "reader-run",
        "null-if-ambiguous",
        True,
    )
    assert cross.dropped_conditions == (MulticomboDroppedCondition(2, 1),)
    counts = (cross.n_value_0, cross.n_value_1, cross.n_value_2, cross.n_null)
    assert sum(c or 0 for c in counts) == 5200

    assert swapped.terms == (
        MulticomboTermRecord(
            variant="chr2:9229:T:G",
            dataset_id="chr2:9229:G:T",
            term_match="swapped",
            swap_ambiguous=False,
            palindromic_swap=False,
        ),
    )

    assert absent.skip_reason == "absent_variant"
    assert (absent.n_value_0, absent.cohort_carrier_freq) == (None, None)
    assert [t.term_match for t in absent.terms] == ["absent"]


def test_an_all_skipped_run_still_leaves_a_readable_manifest(
    tmp_path: pathlib.Path,
) -> None:
    with pytest.raises(EmpiroarError, match="absent variant"):
        _run(tmp_path, ABSENT)

    (record,) = MulticomboResults.from_path(
        str(tmp_path / "combos.roar")
    ).manifest_records()
    assert isinstance(record, MulticomboManifestRecord)
    assert (record.name, record.status) == ("absent", "skipped")


def test_an_output_without_a_manifest_raises(tmp_path: pathlib.Path) -> None:
    with pytest.raises(FileNotFoundError):
        MulticomboResults.from_path(str(tmp_path)).manifest()
