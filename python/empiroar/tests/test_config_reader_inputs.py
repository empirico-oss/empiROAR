"""Native result chaining: generated configs accept readers as inputs.

Every generated tool config takes its input artifacts as path strings; the
fields the xtask reader-input table annotates additionally accept one of the
closed set of results readers (``RoarDataset``, ``GwasResults``,
``WgrResults``), which stand in for their ``output_path`` and record where
the path came from in ``input_provenance``. These tests pin that native
surface end to end:

- acceptance and the recorded provenance, on required and optional fields;
- rejection of the wrong reader kind, of arbitrary objects, and of readers
  on non-annotated fields (which keep their plain string extraction);
- duck typing: any object whose ``__empiroar_input__`` reports an accepted
  kind is taken, not only the reader classes;
- round trips through ``to_dict()``, pickle, and JSON, plus the rule that
  keeps the persisted record truthful: a provenance entry whose path no
  longer matches the field is rejected, not silently carried;
- argv exclusion: provenance is lineage, never a CLI parameter;
- a real native chain — convert, ``RoarDataset.from_run``, variant-filter —
  the exact shape a chained caller writes.

The stub↔runtime alignment for the accepted kinds lives in the ast guards
in ``test_tool_readers.py``; the per-field acceptance rules are declared
once in the xtask tool table (see ``xtask/README.md``).
"""

from __future__ import annotations

import json
import pathlib
import pickle
from typing import Any

import pytest
from empiroar.core import ConvertConfig, GwasConfig, VariantFilterConfig, WgrConfig
from empiroar.core._empiroar import RunHandle
from empiroar.dev.fixtures import write_mini_plink
from empiroar.results import GwasResults, RoarDataset, WgrResults, open_results


def _write_roar_metadata(dataset_dir: pathlib.Path) -> None:
    """Write a minimal real ``metadata.json``, as a roar-writing run would.

    Same fixture shape as ``test_tool_readers.py``: a roar dataset directory
    is identified by its catalog, so the dataset opens with metadata rather
    than as a bare directory.
    """
    dataset_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "total_sample_count": 2,
        "total_entity_count": 10,
        "sample_ids": ["s1", "s2"],
        "description": "reader input test dataset",
        "file_mappings": [],
    }
    (dataset_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")


@pytest.fixture
def roar_dataset(tmp_path: pathlib.Path) -> RoarDataset:
    """A bare-path ``RoarDataset``: a real catalog, no run identity."""
    dataset_dir = tmp_path / "dataset"
    _write_roar_metadata(dataset_dir)
    return RoarDataset.from_path(str(dataset_dir))


@pytest.fixture
def gwas_results(tmp_path: pathlib.Path) -> GwasResults:
    """A ``GwasResults`` opened through the tool table, as a run's caller would."""
    output_dir = tmp_path / "gwas-out"
    output_dir.mkdir()
    return open_results(GwasConfig.tool(), str(output_dir))


@pytest.fixture
def wgr_results(tmp_path: pathlib.Path) -> WgrResults:
    """A ``WgrResults`` opened through the tool table, as a run's caller would."""
    output_dir = tmp_path / "wgr-out"
    output_dir.mkdir()
    return open_results(WgrConfig.tool(), str(output_dir))


# --- Acceptance ----------------------------------------------------------------


def test_annotated_input_accepts_the_reader_and_records_provenance(
    roar_dataset: RoarDataset, tmp_path: pathlib.Path
) -> None:
    """A reader stands in for its ``output_path`` and says where it came from.

    The stored field stays a plain string (the value every CLI, argv, and
    engine path consumes), and the provenance mapping records the full
    reference the reader reported — the same dict
    ``__empiroar_input__`` returns, keyed by the field it fed.
    """
    config = VariantFilterConfig(input=roar_dataset, output=str(tmp_path / "f"))

    assert isinstance(config.input, str)
    assert config.input == roar_dataset.output_path
    assert config.input_provenance == {"input": roar_dataset.__empiroar_input__()}


def test_optional_annotated_input_accepts_the_reader_and_keeps_none_semantics(
    roar_dataset: RoarDataset, wgr_results: WgrResults
) -> None:
    """``loco_root`` takes a ``WgrResults``; an unset one records no entry.

    ``None`` means "no upstream loco scores", not an empty reference, so the
    provenance mapping carries no key for it. A config chaining both fields
    records both upstreams.
    """
    chained = GwasConfig(roar_dataset, "/p", "/o", loco_root=wgr_results)

    assert chained.loco_root == wgr_results.output_path
    assert chained.input_provenance == {
        "genetic_data": roar_dataset.__empiroar_input__(),
        "loco_root": wgr_results.__empiroar_input__(),
    }

    unset = GwasConfig(roar_dataset, "/p", "/o", loco_root=None)
    assert unset.loco_root is None
    assert "loco_root" not in unset.input_provenance


# --- Rejection -----------------------------------------------------------------


def test_the_wrong_reader_kind_is_rejected_with_the_field_union_message(
    gwas_results: GwasResults, tmp_path: pathlib.Path
) -> None:
    """A ``GwasResults`` is a reader, but the wrong one for ``input``.

    The message names the field's accepted union and the kind the object
    reported (not the object's type): it tells a chaining caller which reader
    this field wants.
    """
    with pytest.raises(TypeError) as excinfo:
        VariantFilterConfig(input=gwas_results, output=str(tmp_path / "f"))

    assert (
        str(excinfo.value)
        == "VariantFilterConfig.input accepts str | RoarDataset; got GwasResults"
    )


@pytest.mark.parametrize(
    "value",
    [42, pathlib.Path("/data/raw.roar")],
    ids=lambda value: type(value).__name__,
)
def test_non_reader_objects_are_rejected(value: object, tmp_path: pathlib.Path) -> None:
    """Only ``str`` and the protocol reach the field; ``Path`` included.

    ``os.PathLike`` is a deliberate non-goal: the config stores strings, so
    a ``Path`` is an error naming its type rather than a silent coercion.
    """
    with pytest.raises(TypeError) as excinfo:
        VariantFilterConfig(input=value, output=str(tmp_path / "f"))

    assert str(excinfo.value) == (
        f"VariantFilterConfig.input accepts str | RoarDataset; "
        f"got {type(value).__name__}"
    )


def test_non_annotated_fields_keep_plain_string_extraction(
    roar_dataset: RoarDataset,
) -> None:
    """Only the table-annotated fields gain the reader surface.

    ``include_samples`` stays a plain string field, so a reader there gets
    the ordinary pyo3 cast error — not the union message, which is what
    separates "this field takes readers" from "this one does not".
    """
    with pytest.raises(TypeError) as excinfo:
        VariantFilterConfig("in", "out", include_samples=roar_dataset)

    assert "accepts" not in str(excinfo.value)


def test_reader_class_is_rejected_with_config_and_field() -> None:
    """A reader type cannot supply an instance path; name the faulty argument."""
    with pytest.raises(TypeError) as excinfo:
        VariantFilterConfig(input=RoarDataset, output="out")
    assert str(excinfo.value) == (
        "VariantFilterConfig.input accepts str | RoarDataset; got type"
    )


def test_a_string_input_records_no_provenance() -> None:
    """A plain string config is byte-for-byte what it was before chaining."""
    config = VariantFilterConfig("in", "out")

    assert config.input_provenance == {}
    assert config.to_cli_tokens() == [
        "variant-filter",
        "--input",
        "in",
        "--output",
        "out",
        "--rows-per-batch",
        "1000",
        "--batches-per-file",
        "10",
        "--genotype-compression",
        "zstd",
        "--write-mode",
        "error-if-exists",
        "--resource-profile-interval",
        "10",
    ]


# --- Duck typing ---------------------------------------------------------------


class _ChainedDataset:
    """A minimal protocol implementer: the check is on the reported kind."""

    def __empiroar_input__(self) -> dict[str, Any]:
        return {
            "kind": "RoarDataset",
            "path": "/chain/raw",
            "tool": "convert",
            "run_id": "native-1",
            "workflow_run_id": None,
        }


def test_any_object_reporting_an_accepted_kind_is_accepted(
    tmp_path: pathlib.Path,
) -> None:
    """The runtime check is duck-typed, so a future ``ToolRun`` passes too.

    The extension never imports a reader class; it calls
    ``__empiroar_input__`` and checks the ``kind`` the object reports
    against the field's accepted set. Any object can therefore stand in,
    which is what keeps the forward-compatibility path (delegating through
    ``ToolRun.get_results()``) open without a Rust change.
    """
    config = VariantFilterConfig(input=_ChainedDataset(), output=str(tmp_path / "f"))

    assert config.input == "/chain/raw"
    assert config.input_provenance == {"input": _ChainedDataset().__empiroar_input__()}


class _MalformedReference:
    """A protocol implementer whose return is not a valid input reference."""

    def __empiroar_input__(self) -> dict[str, Any]:
        return {
            "kind": "RoarDataset",
            "tool": None,
            "run_id": None,
            "workflow_run_id": None,
        }


def test_a_malformed_input_reference_is_rejected(
    tmp_path: pathlib.Path,
) -> None:
    """A reference missing required keys fails loudly, naming the protocol.

    The shape is the persisted record too, so a bad return must not silently
    produce provenance that cannot round-trip.
    """
    with pytest.raises(TypeError) as excinfo:
        VariantFilterConfig(input=_MalformedReference(), output=str(tmp_path / "f"))

    message = str(excinfo.value)
    assert "returned an invalid input reference" in message
    assert "missing key 'path'" in message


# --- Round trips and truthfulness ----------------------------------------------


def test_provenance_round_trips_through_dict_pickle_and_json(
    roar_dataset: RoarDataset, tmp_path: pathlib.Path
) -> None:
    """The persisted record survives every rebuild channel a caller uses.

    ``to_dict()`` feeds ``type(c)(**...)`` and the workflows round trip;
    pickle is the batch/serialization path; JSON-safety is what the run-state
    backend's nested validation relies on.
    """
    config = VariantFilterConfig(input=roar_dataset, output=str(tmp_path / "f"))

    rebuilt = type(config)(**config.to_dict())
    assert rebuilt.input_provenance == config.input_provenance

    restored = pickle.loads(pickle.dumps(config))
    assert restored.input_provenance == config.input_provenance

    json.dumps(config.to_dict(), allow_nan=False)


def test_stale_supplied_provenance_is_rejected(
    roar_dataset: RoarDataset, tmp_path: pathlib.Path
) -> None:
    """A rebuilt config with a changed path must not keep the old lineage.

    ``to_dict()`` carries provenance, so a caller that rebuilds a config with
    a different input (a batcher, a rerun script) would otherwise persist a
    record naming an upstream the config does not consume. The mismatch is
    rejected: drop the entry explicitly when the path really changes.
    """
    config = VariantFilterConfig(input=roar_dataset, output=str(tmp_path / "f"))
    changed = {**config.to_dict(), "input": "/other/path"}

    with pytest.raises(ValueError, match="does not match"):
        VariantFilterConfig(**changed)


@pytest.mark.parametrize("path", ["/raw", "it's", "a\\b", "multi\nline", "\x00"])
def test_stale_path_error_uses_python_repr(path: str) -> None:
    """Use Python quoting for actionable diagnostics, including control bytes.

    Args:
        path: Original reference path whose repr must appear in the error.
    """
    config = VariantFilterConfig(input=RoarDataset(path), output="out")
    replacement = "other\tpath"
    with pytest.raises(ValueError) as excinfo:
        type(config)(**{**config.to_dict(), "input": replacement})
    assert str(excinfo.value) == (
        f"VariantFilterConfig.input_provenance['input'] path {path!r} does not "
        f"match VariantFilterConfig.input = {replacement!r}"
    )


def test_supplied_provenance_must_name_an_annotated_field(
    tmp_path: pathlib.Path,
) -> None:
    """Only reader-annotated fields have provenance, so anything else is a typo."""
    values = VariantFilterConfig("in", "out").to_dict()
    values["input_provenance"] = {
        "include_samples": {
            "kind": "RoarDataset",
            "path": "/x",
            "tool": None,
            "run_id": None,
            "workflow_run_id": None,
        }
    }

    with pytest.raises(ValueError, match="unknown input field"):
        VariantFilterConfig(**values)


def test_a_field_cannot_get_a_reader_and_supplied_provenance(
    roar_dataset: RoarDataset, tmp_path: pathlib.Path
) -> None:
    """Two sources for one field's lineage would disagree; pass one."""
    config = VariantFilterConfig(input=roar_dataset, output=str(tmp_path / "f"))

    with pytest.raises(ValueError, match="pass one"):
        VariantFilterConfig(
            input=roar_dataset,
            output=str(tmp_path / "f"),
            input_provenance=config.input_provenance,
        )


# --- argv exclusion ------------------------------------------------------------


def test_repointing_to_a_reader_reports_the_provenance_collision(
    roar_dataset: RoarDataset, tmp_path: pathlib.Path
) -> None:
    """Explain how to replace lineage when deriving from a chained config.

    Args:
        roar_dataset: Original input reader with a different path.
        tmp_path: Isolated directory for the replacement reader's catalog.
    """
    replacement_path = tmp_path / "replacement"
    _write_roar_metadata(replacement_path)
    replacement = RoarDataset.from_path(str(replacement_path))
    config = VariantFilterConfig(input=roar_dataset, output="out")
    with pytest.raises(ValueError) as excinfo:
        type(config)(**{**config.to_dict(), "input": replacement})
    assert str(excinfo.value) == (
        "VariantFilterConfig.input received a reader and an input_provenance entry; "
        "pass one (drop the 'input' entry from input_provenance to use the reader)"
    )
    values = config.to_dict()
    del values["input_provenance"]["input"]
    rebuilt = type(config)(**{**values, "input": replacement})
    assert rebuilt.input_provenance == {"input": replacement.__empiroar_input__()}


def test_provenance_never_reaches_the_cli(
    roar_dataset: RoarDataset, tmp_path: pathlib.Path
) -> None:
    """The chained config renders exactly the argv its string twin renders.

    Provenance is lineage bookkeeping, not a tool parameter: nothing lands
    in ``to_cli_tokens()`` (or ``into_args``), so the engine and every
    subprocess invocation see a plain path. A leak would surface as a new
    flag token — a *value* token (a path under a pytest tmp dir) may carry
    any substring, so only ``--``-prefixed tokens are checked for the name.
    """
    output = str(tmp_path / "f")
    chained = VariantFilterConfig(input=roar_dataset, output=output)
    plain = VariantFilterConfig(roar_dataset.output_path, output)

    assert chained.to_cli_tokens() == plain.to_cli_tokens()
    assert not any(
        token.startswith("--") and "provenance" in token
        for token in chained.to_cli_tokens()
    )


# --- Deprecated aliases ---------------------------------------------------------


def test_deprecated_alias_provenance_keys_the_canonical_name(
    roar_dataset: RoarDataset,
) -> None:
    """A reader through ``genetic_data_path`` records under ``genetic_data``.

    Aliases resolve before the reader extraction runs, so the provenance key
    is the canonical field the table annotated — a rerun of the same call
    through the canonical keyword produces the same record.
    """
    with pytest.warns(DeprecationWarning, match="genetic_data"):
        config = GwasConfig(
            genetic_data_path=roar_dataset, phenotype_data="/p", output="/o"
        )

    assert config.genetic_data == roar_dataset.output_path
    assert config.input_provenance == {
        "genetic_data": roar_dataset.__empiroar_input__()
    }


# --- Native chain --------------------------------------------------------------
#
# The motivating chain on the real engine: convert writes a roar dataset,
# ``from_run`` opens it with its native run identity, and variant-filter
# accepts the reader while its argv carries only the path. Every engine run
# pins ``threads=1``: the whole pytest process shares one global Rayon pool
# whose budget every native run must agree on (see test_runs.py).


@pytest.fixture(scope="module")
def convert_handle(tmp_path_factory: pytest.TempPathFactory) -> Any:
    """Convert the mini PLINK triplet to ROAR through the tool surface."""
    work = tmp_path_factory.mktemp("native_chain")
    bed, bim, fam = write_mini_plink(work / "plink")
    return ConvertConfig(
        str(work / "raw.roar") + "/",
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        write_mode="overwrite",
        threads=1,
    ).run()


def test_a_native_chain_runs_and_records_the_upstream_run(
    convert_handle: Any, tmp_path: pathlib.Path
) -> None:
    """Convert → ``from_run`` → variant-filter, with truthful lineage.

    This is the feature's acceptance shape on the native API: the chained
    config runs (the reader resolved to a plain path for the engine), and
    its provenance names the upstream convert run — the tool, the native
    run id, and no workflow id (this chain never went through workflows).
    """
    raw = RoarDataset.from_run(convert_handle)
    config = VariantFilterConfig(
        input=raw,
        output=str(tmp_path / "filtered.roar"),
        threads=1,
        write_mode="overwrite",
    )

    handle = config.run()

    assert isinstance(handle, RunHandle)
    assert handle.output_path == str(tmp_path / "filtered.roar")
    assert handle.config is config
    reference = config.input_provenance["input"]
    assert reference == raw.__empiroar_input__()
    assert reference["kind"] == "RoarDataset"
    assert reference["tool"] == "convert"
    assert reference["run_id"] == convert_handle.run_id
    assert reference["workflow_run_id"] is None
