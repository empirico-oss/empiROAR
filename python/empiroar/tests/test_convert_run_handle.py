"""Tests for native run handles and the RoarDataset reader.

``from_run`` rides the native ``RunHandle``: the handle a
``config.run()`` call returns, whose tool identity names the reader
its output feeds. Legacy Python wrapper handles carried ``command_kind``
and no tool identity; from_run must reject that shape by name rather than
raising an ``AttributeError``.
"""

from __future__ import annotations

import json
import pathlib
from typing import Any

import pyarrow
import pyarrow.parquet as pq
import pytest

import empiroar.core._empiroar as _ext
from empiroar.core import (
    BurdenConfig,
    ConvertConfig,
    LdConfig,
    MulticomboConfig,
    SampleConfig,
    VariantFilterConfig,
)
from empiroar.dev.fixtures import write_mini_plink
from empiroar.results import (
    GwasResults,
    LdClumpResults,
    LdPairsResults,
    MetaResults,
    MrInstrumentsResults,
    MrResults,
    MulticomboResults,
    PhenoAssocResults,
    RoarDataset,
    WgrResults,
    open_results,
)
from empiroar.results.filesystem import ResultStorage


def test_roar_dataset_from_path_reads_metadata_json(tmp_path: pathlib.Path) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    metadata = {
        "total_sample_count": 2,
        "total_entity_count": 10,
        "sample_ids": ["s1", "s2"],
        "description": "test dataset",
        "file_mappings": [
            {
                "chrom": "chr1",
                "min_pos": 1,
                "max_pos": 100,
                "file_path": "chr1/part-00000.parquet",
            }
        ],
        "package_version": "0.0.0",
        "last_updated_utc": "2026-01-01T00:00:00Z",
    }
    (dataset_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")

    dataset = RoarDataset.from_path(str(dataset_dir))
    assert dataset.output_path == str(dataset_dir)
    summary = dataset.summary
    assert summary is not None
    assert summary.total_sample_count == 2
    assert summary.total_entity_count == 10
    assert summary.sample_ids == ["s1", "s2"]
    assert summary.description == "test dataset"
    assert len(summary.file_mappings) == 1
    assert summary.file_mappings[0].chrom == "chr1"


def test_roar_dataset_from_path_reads_remote_metadata_json(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    dataset_dir = tmp_path / "dataset"
    dataset_dir.mkdir()
    metadata = {
        "total_sample_count": 1,
        "total_entity_count": 5,
        "sample_ids": ["remote-sample"],
        "description": "remote dataset",
        "file_mappings": [],
    }
    (dataset_dir / "metadata.json").write_text(json.dumps(metadata), encoding="utf-8")
    storage = ResultStorage.from_local(str(dataset_dir))
    specs: list[Any] = []

    def create_storage(
        cls: type[ResultStorage], spec: Any, **kwargs: Any
    ) -> ResultStorage:
        specs.append(spec)
        return storage

    monkeypatch.setattr(ResultStorage, "create", classmethod(create_storage))
    dataset = RoarDataset.from_path("s3://empiroar-tests/dataset")

    assert dataset.output_path == "s3://empiroar-tests/dataset"
    summary = dataset.summary
    assert summary is not None
    assert summary.total_sample_count == 1
    assert summary.total_entity_count == 5
    assert summary.description == "remote dataset"
    assert len(specs) == 1
    assert specs[0].scheme == _ext.Scheme.S3


# --- Native-handle fixtures ---------------------------------------------------
#
# The native RunHandle is frozen and not constructible from Python — runs are
# its only source — so every from_run test obtains its handle from a real
# (small) engine run through the tool surface. Every engine run
# pins ``threads=1``: the whole pytest process shares one global Rayon pool
# whose budget every native run must agree on (see test_ld.py's module
# docstring), and 1 is the budget the suite's first in-process run installs.


@pytest.fixture(scope="module")
def convert_handle(
    tmp_path_factory: pytest.TempPathFactory,
) -> _ext.RunHandle[_ext.ConvertConfig, RoarDataset]:
    """Convert the mini PLINK triplet through the native tool surface."""
    work = tmp_path_factory.mktemp("roar_run_handles")
    bed, bim, fam = write_mini_plink(work / "plink")
    roar = work / "mini.roar"
    return ConvertConfig(
        str(roar) + "/",
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        write_mode="overwrite",
        threads=1,
    ).run()


@pytest.fixture(scope="module")
def mini_roar(
    convert_handle: _ext.RunHandle[_ext.ConvertConfig, RoarDataset],
) -> str:
    """The mini roar dataset the module's other tool runs read."""
    return pathlib.Path(convert_handle.output_path).as_posix()


@pytest.fixture(scope="module")
def ld_handle(
    mini_roar: str, tmp_path_factory: pytest.TempPathFactory
) -> _ext.RunHandle[_ext.LdConfig, LdPairsResults]:
    """A cheap foreign-tool handle: the ld tool writes a pairs table, no roar
    dataset — wrong for every reader this module exercises."""
    pairs_path = tmp_path_factory.mktemp("roar_run_handles") / "pairs.parquet"
    return LdConfig(
        mini_roar, str(pairs_path), r2=0.0, window_kb=100_000, threads=1
    ).run()


def test_roar_dataset_from_run_opens_the_runs_output(
    tmp_path: pathlib.Path,
) -> None:
    """A convert run's handle opens the roar dataset the run wrote, including
    its run metadata."""
    work = tmp_path / "from_run"
    bed, bim, fam = write_mini_plink(work / "plink")
    roar = work / "dataset.roar"
    handle = ConvertConfig(
        str(roar) + "/",
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        description="dataset from a native run",
        write_mode="overwrite",
        threads=1,
    ).run()

    dataset = RoarDataset.from_run(handle)

    assert isinstance(dataset, RoarDataset)
    assert dataset.output_path == handle.output_path
    summary = dataset.summary
    assert summary is not None
    assert summary.description == "dataset from a native run"
    assert summary.sample_ids == ["IND1", "IND2"]


def _burden_definitions(scratch: pathlib.Path) -> str:
    """Write a one-gene burden-definition parquet over the mini variants.

    The five columns are the aggregator's whole contract: gene / burden_id /
    transcript_id / freq, plus the member variant ids as
    ``burden_positions_list``.
    """
    table = pyarrow.table(
        {
            "gene": ["GENE1"],
            "burden_id": ["lof"],
            "transcript_id": ["GENE1_t1"],
            "freq": [0.01],
            "burden_positions_list": [
                ["chr1:1000:A:T", "chr1:1100:A:T", "chr2:2000:A:T"]
            ],
        }
    )
    target = scratch / "burdens.parquet"
    pq.write_table(table, str(target))
    return str(target)


def _combos_jsonl(scratch: pathlib.Path, variant: str, name: str) -> str:
    """Write a one-combo multicombo definition: 1 for a carrier of ``variant``."""
    combo = {
        "type": "multicombo",
        "name": name,
        "default_value": 0,
        "conditions": [
            {"output_value": 1, "variant_calls": [{"variant": variant, "call": [1, 2]}]}
        ],
    }
    target = scratch / f"{name}.jsonl"
    target.write_text(json.dumps(combo) + "\n", encoding="utf-8")
    return str(target)


def _roar_config(
    config_cls: type,
    *,
    source: str,
    output: pathlib.Path,
    scratch: pathlib.Path,
) -> Any:
    """Build one roar-writing tool's config over the mini fixture.

    Args:
        config_cls: one of the five roar-writing config classes.
        source: the mini roar dataset path (ignored by convert, which reads
            the PLINK triplet it writes into ``scratch``).
        output: where the run writes its roar dataset.
        scratch: per-test scratch dir (PLINK triplet, burden and combo
            definitions).
    """
    out = f"{output}/"
    if config_cls is ConvertConfig:
        bed, bim, fam = write_mini_plink(scratch / "plink")
        return ConvertConfig(
            out,
            bed=str(bed),
            bim=str(bim),
            fam=str(fam),
            write_mode="overwrite",
            threads=1,
        )
    if config_cls is VariantFilterConfig:
        return VariantFilterConfig(source, out, write_mode="overwrite", threads=1)
    if config_cls is SampleConfig:
        return SampleConfig(
            input=source,
            output=out,
            count=1,
            seed=5,
            threads=1,
            write_mode="overwrite",
        )
    if config_cls is BurdenConfig:
        return BurdenConfig(
            input=source,
            burdens=_burden_definitions(scratch),
            output=out,
            write_mode="overwrite",
            threads=1,
        )
    if config_cls is MulticomboConfig:
        return MulticomboConfig(
            source,
            _combos_jsonl(scratch, "chr1:1000:A:T", "carrier"),
            out,
            write_mode="overwrite",
            threads=1,
        )
    raise AssertionError(f"not a roar-writing tool config: {config_cls}")


def _run_roar_tool(config: Any) -> Any:
    """Run a roar-writing tool's config through its own tool surface."""
    return config.run()


@pytest.mark.parametrize(
    "config_cls",
    [
        ConvertConfig,
        VariantFilterConfig,
        SampleConfig,
        BurdenConfig,
        MulticomboConfig,
    ],
)
def test_roar_dataset_from_run_accepts_every_roar_tool(
    config_cls: type, mini_roar: str, tmp_path: pathlib.Path
) -> None:
    """The five roar-writing tools share one typed reader.

    Five tools write roar datasets — convert, variant-filter, sample, burden,
    experimental multicombo — and they share the one typed reader. A handle from each tool's own run must
    open that run's dataset, through the same tool-to-reader table
    :func:`open_results` reads, so ``from_run`` and the table can never disagree
    about which tools feed ``RoarDataset``.
    """
    config = _roar_config(
        config_cls, source=mini_roar, output=tmp_path / "out.roar", scratch=tmp_path
    )
    handle = _run_roar_tool(config)

    dataset = RoarDataset.from_run(handle)

    assert isinstance(dataset, RoarDataset)
    assert dataset.output_path == handle.output_path
    summary = dataset.summary
    assert summary is not None
    if config_cls is BurdenConfig or config_cls is MulticomboConfig:
        kind = "gene_burden" if config_cls is BurdenConfig else "composite"
        assert summary.genetic_entity_type == kind
        with pytest.raises(ValueError, match=f"non-variant.*{kind}"):
            dataset.variants.to_arrow()
    else:
        assert summary.genetic_entity_type == "variant"
        assert dataset.variants.to_arrow().num_rows == summary.total_entity_count
    # The delegation contract: from_run resolves the reader through the shared
    # table, so the two paths open the same dataset for the same handle.
    shared = open_results(handle.tool, handle.output_path)
    assert isinstance(shared, RoarDataset)
    assert shared.output_path == dataset.output_path
    assert shared.summary == dataset.summary


def test_multicombo_all_skipped_raises_and_records_its_summary(
    mini_roar: str, tmp_path: pathlib.Path
) -> None:
    """A run whose every combo is skipped fails through PyO3, yet leaves the
    manifest and a failed sidecar that still carries the run's counts."""
    output = tmp_path / "skipped.roar"
    config = MulticomboConfig(
        mini_roar,
        _combos_jsonl(tmp_path, "chr9:1:A:T", "absent"),
        str(output),
        threads=1,
        run_id="all-skipped",
    )

    with pytest.raises(RuntimeError, match="all 1 combos were skipped"):
        config.run()

    assert (output / "_empiroar" / "multicombo_manifest.parquet").is_file()
    record = MulticomboResults.from_path(str(output)).metadata.get("all-skipped")
    assert record.status == "failed"
    summary = record.analysis_specific.summary
    assert summary is not None
    assert summary.n_written == 0
    assert summary.n_skipped_absent == summary.n_combos == 1
    assert summary.n_skipped_multiallelic_swap == 0
    assert summary.skipped_absent_names == ["absent"]


def test_roar_dataset_from_run_rejects_other_tools(
    ld_handle: _ext.RunHandle[_ext.LdConfig, LdPairsResults],
) -> None:
    """A run whose tool does not write a roar dataset is rejected by name, not
    silently opened as one."""
    with pytest.raises(TypeError, match="from_run expects a run of tool"):
        RoarDataset.from_run(ld_handle)


def test_roar_dataset_from_run_rejects_non_handles() -> None:
    with pytest.raises(TypeError, match="native RunHandle"):
        RoarDataset.from_run("convert")  # type: ignore[arg-type]


# One entry per from_run reader except LdPairsResults: the ld handle is that
# reader's OWN tool (a real pairs run), so its wrong-tool rejection is driven
# with a clump handle in test_ld.py instead. For every reader listed here the
# ld handle is foreign: its tool writes a pairs parquet, none of these
# readers' outputs.
_ALL_FROM_RUN_READERS = [
    GwasResults,
    MetaResults,
    WgrResults,
    PhenoAssocResults,
    MrResults,
    MrInstrumentsResults,
    LdClumpResults,
    RoarDataset,
]


@pytest.mark.parametrize("reader_cls", _ALL_FROM_RUN_READERS)
def test_every_reader_rejects_a_wrong_tool_handle(
    reader_cls: type,
    ld_handle: _ext.RunHandle[_ext.LdConfig, LdPairsResults],
) -> None:
    """Every from_run validates tool identity (the runtime complement of the
    static ``RunHandle[C, R]`` narrowing pyright enforces). Validation
    raises before any reader opens, so no reader guesses a layout from a path
    the wrong tool wrote."""
    with pytest.raises(TypeError, match="from_run expects a run of tool"):
        reader_cls.from_run(ld_handle)
