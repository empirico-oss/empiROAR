"""Sidecars written by the Rust writer read back through the public readers
without losing a key.

``fixtures/run_metadata/{analysis}/metadata/`` holds one ``fixture-completed``
and one ``fixture-failed`` document per analysis (plus any
``fixture-completed-*`` or ``fixture-failed-*`` shape listed in
``EXTRA_RUN_IDS``), written through a real
``RunSession`` by each crate's golden test and checked against the analysis
schema there. Regenerate with ``EMPIROAR_UPDATE_RUN_METADATA_FIXTURES=1 cargo
test <the golden test>``.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
from collections.abc import Callable
from types import UnionType
from typing import Union, get_args, get_origin, get_type_hints

import pytest
from empiroar.results.records.metadata import GwasRunMetadata
from empiroar.results.results import (
    GrmResults,
    GwasConditionalResults,
    GwasResults,
    LdClumpResults,
    LdPairsResults,
    LdPruneResults,
    MetaResults,
    MrResults,
    MulticomboResults,
    PcaProjectResults,
    PcaResults,
    PhenoAssocResults,
    SampleQcResults,
    SusiexResults,
    VariantQcResults,
    WgrResults,
)

FIXTURES = pathlib.Path(__file__).parent / "fixtures" / "run_metadata"
HISTORICAL = pathlib.Path(__file__).parent / "fixtures" / "run_metadata_historical"
RUN_IDS = {"fixture-completed", "fixture-failed"}
# Further shapes an analysis pins beside the two shared goldens.
EXTRA_RUN_IDS = {
    "gwas": {"fixture-completed-explicit-width"},
    "multicombo": {"fixture-failed-all-skipped"},
}


def _assert_typed(value: object, path: str) -> None:
    """Walk a parsed record and assert each field holds its annotated type.

    ``to_dict() == raw`` proves value fidelity but cannot detect a nested
    section that failed to coerce into its dataclass: ``_to_dict`` renders a
    raw mapping unchanged, so an uncoerced dict still round-trips the
    document. This walk resolves every dataclass field's type hints and
    checks each non-``None`` value (and each element of its collections)
    against the annotation whenever that annotation names a non-builtin
    class — the Python dataclasses and the native pyo3 value classes alike —
    then recurses into dataclass values. Builtin annotations (``str``,
    ``int``, ``float``, ``bool``) are not checked: the walk pins structural
    coercion, not incidental builtin representation. Mapping-annotated fields
    are skipped too: the WGR golden fixture writes ``level0_cache_rel_paths``
    as a JSON array where the dataclass annotates ``dict[str, str] | None``
    (a pre-existing annotation/wire mismatch, and every dict-annotated value
    type in these records is a builtin anyway), so a dict arm could only fail
    on that mismatch, not on a coercion bug.
    """
    if dataclasses.is_dataclass(value) and not isinstance(value, type):
        for name, annotation in get_type_hints(type(value)).items():
            _assert_typed_annotation(getattr(value, name), annotation, f"{path}.{name}")


def _assert_typed_annotation(value: object, annotation: object, path: str) -> None:
    """Check ``value`` against one resolved annotation, recursing through it."""
    if value is None:
        return
    origin = get_origin(annotation)
    args = get_args(annotation)
    if origin is Union or origin is UnionType:
        members = [member for member in args if member is not type(None)]
        if len(members) == 1:
            # The dominant shape: `X | None`. Recurse so nested collections
            # and dataclasses stay walked.
            _assert_typed_annotation(value, members[0], path)
            return
        # A wider union only has to satisfy one member; members that carry no
        # checkable class constrain nothing.
        for member in members:
            if _annotation_accepts(value, member):
                return
        raise AssertionError(f"{path}: {type(value)!r} matches no union member")
    if origin is list:
        assert isinstance(value, list), path
        for index, element in enumerate(value):
            _assert_typed_annotation(element, args[0], f"{path}[{index}]")
        return
    if origin is tuple:
        if len(args) == 2 and args[1] is Ellipsis:
            assert isinstance(value, tuple), path
            for index, element in enumerate(value):
                _assert_typed_annotation(element, args[0], f"{path}[{index}]")
        else:
            # Fixed-arity pairs, e.g. the prune per-chromosome
            # (name, stats) tuples the native record exposes.
            assert isinstance(value, tuple) and len(value) == len(args), path
            for index, (element, member) in enumerate(zip(value, args, strict=True)):
                _assert_typed_annotation(element, member, f"{path}[{index}]")
        return
    if isinstance(annotation, type) and annotation.__module__ != "builtins":
        assert isinstance(value, annotation), (
            f"{path}: {type(value)!r} is not {annotation.__name__}"
        )
        # A coerced dataclass field may itself hold nested typed sections.
        _assert_typed(value, path)


def _annotation_accepts(value: object, annotation: object) -> bool:
    """Whether ``value`` structurally satisfies one union member.

    Builtin classes are wildcards (the walk never pins builtin
    representation), parameterized generics match by their origin, and any
    other annotation shape constrains nothing.
    """
    if isinstance(annotation, type):
        return annotation.__module__ == "builtins" or isinstance(value, annotation)
    origin = get_origin(annotation)
    return origin is None or isinstance(value, origin)


def _mr_run_root(root: str) -> MrResults:
    # A failed MR run can leave only `metadata/`; `from_run_root` needs the table
    # directory to exist, so a copy of the fixture root gets an empty one.
    (pathlib.Path(root) / "mr_results").mkdir(exist_ok=True)
    return MrResults.from_run_root(root)


READERS: dict[str, Callable[[str], object]] = {
    "gwas": GwasResults.from_path,
    "wgr": WgrResults.from_path,
    "meta-ivw-fe": MetaResults.from_path,
    "meta-ivw-re-dl": MetaResults.from_path,
    "pheno-assoc": PhenoAssocResults.from_path,
    "mr": _mr_run_root,
    "ld": LdPairsResults.from_path,
    "ld-prune": LdPruneResults.from_path,
    "ld-clump": LdClumpResults.from_path,
    "pca": PcaResults.from_path,
    "pca-project": PcaProjectResults.from_path,
    "grm": GrmResults.from_path,
    "variant-qc": VariantQcResults.from_path,
    "sample-qc": SampleQcResults.from_path,
    "gwas-conditional": GwasConditionalResults.from_path,
    "finemap-susiex": SusiexResults.from_path,
    "multicombo": MulticomboResults.from_path,
}


def _sidecars() -> list[pathlib.Path]:
    return sorted(FIXTURES.glob("*/metadata/*.jsonl"))


def _copy_root(analysis: str, destination: pathlib.Path) -> pathlib.Path:
    return pathlib.Path(shutil.copytree(FIXTURES / analysis, destination / analysis))


@pytest.mark.parametrize(
    "sidecar", _sidecars(), ids=lambda path: f"{path.parts[-3]}/{path.stem}"
)
def test_reader_round_trips_the_rust_sidecar(
    sidecar: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    raw = json.loads(sidecar.read_text())
    analysis = sidecar.parts[-3]
    reader = READERS[analysis](str(_copy_root(analysis, tmp_path)))
    record = reader.metadata.get(raw["run_id"])
    assert record.to_dict() == raw  # type: ignore[attr-defined]
    # Value fidelity alone cannot see a nested section that stayed a raw
    # mapping (to_dict renders dicts unchanged); the typed walk proves every
    # section actually coerced into its dataclass / native record.
    _assert_typed(record, analysis)  # type: ignore[attr-defined]


@pytest.mark.parametrize(
    "sidecar", _sidecars(), ids=lambda path: f"{path.parts[-3]}/{path.stem}"
)
def test_reader_still_returns_notes_from_a_legacy_sidecar(
    sidecar: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Current writers do not emit `--notes`, but sidecars from earlier
    releases carry it. Every reader keeps returning it unchanged."""
    raw = json.loads(sidecar.read_text())
    assert "notes" not in raw
    legacy = {**raw, "notes": "written by an earlier release"}
    analysis = sidecar.parts[-3]
    root = _copy_root(analysis, tmp_path)
    (root / "metadata" / sidecar.name).write_text(json.dumps(legacy) + "\n")
    record = READERS[analysis](str(root)).metadata.get(raw["run_id"])
    assert record.notes == "written by an earlier release"  # type: ignore[attr-defined]
    assert record.to_dict() == legacy  # type: ignore[attr-defined]


@pytest.mark.parametrize("run_id", sorted(RUN_IDS))
def test_variant_qc_reader_still_reads_pre_1201_sidecars(
    run_id: str, tmp_path: pathlib.Path
) -> None:
    """Read the frozen variant-qc sidecars written before ``--sample-file`` was removed.

    The CLI does not accept ``--sample-file``, so new runs do not report the
    top-level ``sample_file`` parameter_resolution entry, but sidecars written
    by earlier releases still carry it beside every set's nested
    ``sample_file``. They live under ``run_metadata_historical`` because the
    shared goldens are regenerated from the current writer
    (``EMPIROAR_UPDATE_RUN_METADATA_FIXTURES=1``), which would silently drop
    this evidence. Going through the reader makes a reader regression, not only
    a fixture change, fail here.
    """
    root = pathlib.Path(
        shutil.copytree(HISTORICAL / "variant-qc-pre-1201", tmp_path / "variant-qc")
    )
    raw = json.loads(
        (root / "metadata" / f"variant_qc_run__{run_id}.jsonl").read_text()
    )
    record = VariantQcResults.from_path(str(root)).metadata.get(run_id)
    assert record.to_dict() == raw
    _assert_typed(record, "variant-qc-pre-1201")

    legacy = [e for e in record.parameter_resolution if e.name == "sample_file"]
    assert len(legacy) == 1
    assert legacy[0].kind == "parameter"
    assert legacy[0].origin == "default"
    assert legacy[0].value == []

    sets = {s.name: s for s in record.analysis_specific.parameters.sample_sets}
    assert sets["EUR"].sample_file == "/data/eur.txt"
    assert sets["EUR"].all_samples is False
    assert sets["all_samples"].sample_file is None
    assert sets["all_samples"].all_samples is True


@pytest.mark.parametrize("run_id", sorted(RUN_IDS))
def test_sample_qc_current_sidecars_drop_only_the_retired_sample_file_entry(
    run_id: str, tmp_path: pathlib.Path
) -> None:
    """The current writer's goldens omit the removed top-level entry only.

    The per-set ``sample_file`` stays because named sets still record their
    source under that nested key.
    """
    record = SampleQcResults.from_path(
        str(_copy_root("sample-qc", tmp_path))
    ).metadata.get(run_id)
    assert "sample_file" not in [e.name for e in record.parameter_resolution]
    sets = {s.name: s for s in record.analysis_specific.parameters.sample_sets}
    assert sets["EUR"].sample_file == "/data/eur.txt"


@pytest.mark.parametrize("run_id", sorted(RUN_IDS))
def test_variant_qc_current_sidecars_drop_only_the_retired_sample_file_entry(
    run_id: str, tmp_path: pathlib.Path
) -> None:
    """The current writer's goldens omit the removed top-level entry only.

    The per-set ``sample_file`` stays because named sets still record their
    source, so this pins exactly the part of the shape that the removed flag
    produced.
    """
    record = VariantQcResults.from_path(
        str(_copy_root("variant-qc", tmp_path))
    ).metadata.get(run_id)
    assert "sample_file" not in [e.name for e in record.parameter_resolution]
    sets = {s.name: s for s in record.analysis_specific.parameters.sample_sets}
    assert sets["EUR"].sample_file == "/data/eur.txt"


def test_every_analysis_pins_a_completed_and_a_failed_sidecar() -> None:
    assert {path.name for path in FIXTURES.iterdir()} == set(READERS)
    for analysis in READERS:
        run_ids = {
            json.loads(path.read_text())["run_id"]
            for path in (FIXTURES / analysis / "metadata").glob("*.jsonl")
        }
        assert run_ids == RUN_IDS | EXTRA_RUN_IDS.get(analysis, set()), analysis


def test_gwas_sidecars_read_the_schedule_each_flag_wrote(
    tmp_path: pathlib.Path,
) -> None:
    metadata = GwasResults.from_path(str(_copy_root("gwas", tmp_path))).metadata
    budgeted = metadata.get("fixture-completed").analysis_specific.scheduling
    explicit = metadata.get(
        "fixture-completed-explicit-width"
    ).analysis_specific.scheduling
    failed = metadata.get("fixture-failed").analysis_specific.scheduling
    assert budgeted is not None and explicit is not None and failed is not None
    assert budgeted.estimated.source == "budget"
    assert budgeted.estimated.width == 2
    assert budgeted.estimated.budget_bytes == (4 << 30) + (256 << 20)
    assert budgeted.executed is not None and budgeted.executed.width == 1
    assert budgeted.observed is not None
    assert budgeted.observed.peak_rss_bytes == 4 << 30
    assert explicit.estimated.source == "explicit"
    assert explicit.estimated.budget_bytes is None
    assert explicit.observed is None
    assert failed.estimated == budgeted.estimated
    assert failed.executed is None and failed.observed is None


_AUTO_ESTIMATE = {
    "source": "auto",
    "width": 2,
    "budget_bytes": 4 << 30,
    "baseline_bytes": 3 << 30,
    "per_phenotype_bytes": 256 << 20,
    "availability_pass_bytes": 1 << 30,
}


@pytest.mark.parametrize(
    ("raw", "valid"),
    [
        (_AUTO_ESTIMATE, True),
        ({**_AUTO_ESTIMATE, "source": "budget"}, True),
        ({"source": "explicit", "width": 2}, True),
        ({"source": "explicit", "width": 2, "budget_bytes": 1}, False),
        (
            {
                "source": "budget",
                "width": 2,
                "budget_bytes": 1,
                "per_phenotype_bytes": 1,
            },
            False,
        ),
        ({"source": "auto", "width": 2}, False),
    ],
)
def test_a_schedule_estimate_ties_its_budget_fields_to_its_source(
    raw: dict[str, object], valid: bool
) -> None:
    from empiroar.results.records.metadata import SchedulingEstimate, from_dict

    if valid:
        estimate = from_dict(SchedulingEstimate, raw)
        assert isinstance(estimate, SchedulingEstimate)
        assert estimate.to_dict() == raw
        return
    with pytest.raises(ValueError, match="estimate"):
        from_dict(SchedulingEstimate, raw)


def test_a_schedule_without_executed_slices_has_no_observed_peak() -> None:
    from empiroar.results.records.metadata import SchedulingMetadata, from_dict

    raw = {
        "estimated": {"source": "explicit", "width": 2},
        "observed": {"peak_rss_bytes": 1 << 30},
    }
    with pytest.raises(ValueError, match="executed"):
        from_dict(SchedulingMetadata, raw)


def _meta_root(tmp_path: pathlib.Path, *sidecars: pathlib.Path) -> MetaResults:
    metadata = tmp_path / "metadata"
    metadata.mkdir()
    for sidecar in sidecars:
        shutil.copy(sidecar, metadata / sidecar.name)
    return MetaResults.from_path(str(tmp_path))


def test_meta_reads_each_aggregator_sidecar_under_one_root(
    tmp_path: pathlib.Path,
) -> None:
    fe = FIXTURES / "meta-ivw-fe" / "metadata" / "meta_ivw_fe__fixture-completed.jsonl"
    re_dl = (
        FIXTURES
        / "meta-ivw-re-dl"
        / "metadata"
        / "meta_ivw_re_dl__fixture-failed.jsonl"
    )
    results = _meta_root(tmp_path, fe, re_dl)
    listed = sorted(pathlib.Path(p).name for p in results.metadata.list_files())
    assert listed == [fe.name, re_dl.name]
    assert results.metadata.get("fixture-completed").analysis_type == "meta_ivw_fe"
    assert results.metadata.get("fixture-failed").analysis_type == "meta_ivw_re_dl"


def test_meta_refuses_a_run_id_both_aggregators_wrote(tmp_path: pathlib.Path) -> None:
    results = _meta_root(
        tmp_path,
        FIXTURES / "meta-ivw-fe" / "metadata" / "meta_ivw_fe__fixture-completed.jsonl",
        FIXTURES
        / "meta-ivw-re-dl"
        / "metadata"
        / "meta_ivw_re_dl__fixture-completed.jsonl",
    )
    with pytest.raises(ValueError, match="several metadata files"):
        results.metadata.get("fixture-completed")
    with pytest.raises(FileNotFoundError, match="meta_ivw_re_dl__missing.jsonl"):
        results.metadata.get("missing")


def test_meta_per_phenotype_reads_as_typed_cohort_counts(
    tmp_path: pathlib.Path,
) -> None:
    from empiroar.results.records.metadata import PhenotypeCohorts

    golden = (
        FIXTURES / "meta-ivw-fe" / "metadata" / "meta_ivw_fe__fixture-completed.jsonl"
    )
    raw = json.loads(golden.read_text())
    raw["analysis_specific"]["per_phenotype"] = [
        {"phenotype_id": "t2d", "n_cohorts_contributing": 1, "cohorts_missing": ["AFR"]}
    ]
    sidecar = tmp_path / golden.name
    sidecar.write_text(json.dumps(raw))
    root = tmp_path / "root"
    root.mkdir()
    record = _meta_root(root, sidecar).metadata.get(raw["run_id"])
    assert record.analysis_specific.per_phenotype == [
        PhenotypeCohorts(
            phenotype_id="t2d", n_cohorts_contributing=1, cohorts_missing=["AFR"]
        )
    ]
    assert record.to_dict() == raw


def test_gwas_sidecars_read_fisher_routes_as_typed_counts(
    tmp_path: pathlib.Path,
) -> None:
    from empiroar.results.records.metadata import FisherRouteCounts

    root = _copy_root("gwas", tmp_path)
    metadata = GwasResults.from_path(str(root)).metadata
    stats = (
        metadata.get("fixture-completed")
        .analysis_specific.sample_sets[0]
        .regression_stats
    )
    assert stats is not None
    routes = stats.n_fisher_exact_by_route
    assert isinstance(routes, FisherRouteCounts)
    assert sum(dataclasses.asdict(routes).values()) == stats.n_fisher_exact
    raw = json.loads(
        (root / "metadata" / "gwas_run__fixture-completed.jsonl").read_text()
    )
    raw_routes = raw["analysis_specific"]["sample_sets"][0]["regression_stats"][
        "n_fisher_exact_by_route"
    ]
    assert dataclasses.asdict(routes) == raw_routes


def _read_gwas_sidecar(
    tmp_path: pathlib.Path, run_id: str
) -> tuple[dict, GwasRunMetadata]:
    root = _copy_root("gwas", tmp_path)
    sidecar = root / "metadata" / f"gwas_run__{run_id}.jsonl"
    raw = json.loads(sidecar.read_text())
    return raw, GwasResults.from_path(str(root)).metadata.get(run_id)


def test_gwas_phenotype_stats_read_as_typed_records_and_round_trip(
    tmp_path: pathlib.Path,
) -> None:
    from empiroar.results.records.metadata import (
        FisherRouteCounts,
        PhenotypeRegressionStats,
    )

    raw, record = _read_gwas_sidecar(tmp_path, "fixture-completed")
    for sample_set in record.analysis_specific.sample_sets:
        phenotype_stats = sample_set.phenotype_stats
        assert phenotype_stats is not None
        (entry,) = phenotype_stats
        assert isinstance(entry, PhenotypeRegressionStats)
        assert isinstance(entry.n_fisher_exact_by_route, FisherRouteCounts)
        assert entry.results_count == sample_set.results_count
        assert sample_set.regression_stats is not None
        assert entry.n_spa_tests == sample_set.regression_stats.n_spa_tests
    assert record.to_dict() == raw
    _assert_typed(record, "gwas")


def test_a_failed_gwas_sidecar_round_trips_its_error_message(
    tmp_path: pathlib.Path,
) -> None:
    raw, record = _read_gwas_sidecar(tmp_path, "fixture-failed")
    assert record.status == "failed"
    assert (
        record.analysis_specific.error_message
        == (raw["analysis_specific"]["error_message"])
    )
    assert record.analysis_specific.error_message
    assert record.to_dict() == raw


def test_a_sidecar_without_fisher_routes_reads_none_and_writes_nothing() -> None:
    from empiroar.results.records.metadata import RegressionStatistics, from_dict

    stats = from_dict(
        RegressionStatistics,
        {
            "n_score_tests": 1,
            "n_firth_regressions": 0,
            "n_fisher_exact": 2,
            "n_linear_regressions": 0,
            "processing_time_seconds": 0.5,
        },
    )
    assert isinstance(stats, RegressionStatistics)
    assert stats.n_fisher_exact_by_route is None
    assert "n_fisher_exact_by_route" not in stats.to_dict()
