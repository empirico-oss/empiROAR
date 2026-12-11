"""Tests for empiroar.core.runs (conditional GWAS wrappers) and the typed runs.

The only Python wrappers left in ``core/runs.py`` are the conditional-GWAS
pair (no native ``Tool`` descriptor backs them yet); every other tool runs
through the instance shorthand
``config.run()`` and returns the native frozen ``RunHandle``.
"""

from __future__ import annotations

import pathlib
import types

import pytest

import empiroar.core._empiroar as _ext
from empiroar.core import (
    ConvertConfig,
    GwasConditionalConfig,
    GwasConditionalLociConfig,
    GwasConfig,
    LdClumpConfig,
    LdConfig,
    LdPruneConfig,
    PhenoAssocConfig,
    SampleConfig,
)
from empiroar.core._empiroar import RunHandle
from empiroar.core.runs import (
    ConditionalLociRunHandle,
    ConditionalRunHandle,
    run_gwas_conditional,
    run_gwas_conditional_loci,
)
from empiroar.dev.fixtures import write_mini_plink
from empiroar.results import (
    LdClumpResults,
    LdPairsResults,
    LdPruneResults,
    PhenoAssocResults,
    RoarDataset,
)


# --- Retained conditional-GWAS wrappers --------------------------------------
#
# The conditional entry points remain because no generated Tool descriptor
# covers them; these pin the wrapper contract by monkeypatching the native
# call they delegate to.


def test_run_gwas_conditional_returns_handle_with_run_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = GwasConditionalConfig(
        base=GwasConfig("/g", "/p", "/out", phenotypes=["y"]),
    )
    monkeypatch.setattr(
        _ext, "run_gwas_conditional", lambda _cfg: "cond-run-1", raising=True
    )
    handle = run_gwas_conditional(config)
    assert isinstance(handle, ConditionalRunHandle)
    assert handle.run_id == "cond-run-1"
    assert handle.output_path == "/out"
    assert handle.command_kind == "gwas-conditional"
    assert handle.config is config


def test_run_gwas_conditional_loci_returns_handle_with_run_root(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    config = GwasConditionalLociConfig(
        base=GwasConfig("/g", "/p", "/out", phenotypes=["y"]),
        gwas_output="/out/gwas_results",
    )
    monkeypatch.setattr(
        _ext,
        "run_gwas_conditional_loci",
        lambda _cfg: ("cond-loci-run-1", "/out/conditional_loci/root"),
        raising=True,
    )
    handle = run_gwas_conditional_loci(config)
    assert isinstance(handle, ConditionalLociRunHandle)
    assert handle.run_id == "cond-loci-run-1"
    # The loci handle reports the engine-resolved run root, not the raw output.
    assert handle.output_path == "/out/conditional_loci/root"
    assert handle.config is config


def test_core_runs_exposes_only_the_conditional_gwas_surface() -> None:
    """Every tool runs through ``config.run()``, so the Python
    wrappers module keeps only the conditional-GWAS pair.

    The native frozen handle's immutability is pinned by
    ``test_run_handle_is_frozen`` below; this test pins the exact run-like
    surface of the module: any new run-like entry point or handle type would
    be dead duplication of a generated tool.
    """
    import empiroar.core.runs as runs_module

    retained = {
        "ConditionalRunHandle",
        "ConditionalLociRunHandle",
        "run_gwas_conditional",
        "run_gwas_conditional_loci",
    }
    # Module-level imports (dataclass, Literal, _ext, experimental) remain as
    # implementation details; the check is that every run-like entry point or
    # handle type left on the module is one of the four conditional-GWAS names.
    run_like = {
        name
        for name in dir(runs_module)
        if not name.startswith("_")
        and (name.startswith(("run_", "pc_")) or name.endswith("Handle"))
    }
    assert run_like == retained


def test_retained_native_run_entry_points_are_registered_and_declared() -> None:
    """The surviving module-level native run entry points must stay registered
    on the extension and declared in the generated stub.

    Every generated tool runs through ``config.run()``, so the
    only module-level native entry points left are the conditional-GWAS pair
    (no ``Tool`` descriptor covers them yet) and ``run_cli``. Registration and
    declaration must move together: a stub section without a registration
    would hand pyright a surface the module does not carry, and a registration
    without a stub declaration would hide it from type checking.
    """
    import ast
    import pathlib

    for retained in ("run_gwas_conditional", "run_gwas_conditional_loci", "run_cli"):
        assert callable(getattr(_ext, retained)), f"{retained} must stay registered"

    # The generated stub lives beside the compiled extension it describes.
    stub_path = pathlib.Path(_ext.__file__).resolve().parent / "_empiroar.pyi"
    tree = ast.parse(stub_path.read_text(encoding="utf-8"), filename=str(stub_path))
    declared = {
        node.name
        for node in tree.body
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))
    }
    assert {"run_gwas_conditional", "run_gwas_conditional_loci", "run_cli"} <= declared


# --- Tool.run / RunHandle ---------------------------------------------------
#
# Representative native fixtures through the typed run surface: convert (the
# string return shape), sample (the unit shape), and the LD family (the
# triple shape with a single report summary and list-valued prune / clump
# summaries). This is the only run surface; there are no Python
# wrappers. Every engine run pins ``threads=1``: the whole pytest process
# shares one global Rayon pool whose budget every native run must agree on
# (see test_ld.py's module docstring), and 1 is the budget the suite's
# first in-process run installs.


@pytest.fixture(scope="module")
def convert_handle(tmp_path_factory: pytest.TempPathFactory) -> pathlib.Path:
    """Build the mini roar through the tool surface itself (the convert arm).

    Returns the roar path; the convert-arm handle semantics are asserted in
    ``test_tool_run_convert_returns_the_string_shape`` against its own run.
    """
    work = tmp_path_factory.mktemp("tool_run")
    bed, bim, fam = write_mini_plink(work / "plink")
    roar = work / "mini.roar"
    ConvertConfig(
        str(roar) + "/",
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        write_mode="overwrite",
        threads=1,
    ).run()
    return roar


def test_tool_run_convert_returns_the_string_shape(tmp_path: pathlib.Path) -> None:
    """Convert reports a run id and no summary: the string return shape."""
    bed, bim, fam = write_mini_plink(tmp_path / "plink")
    output = str(tmp_path / "convert.roar") + "/"
    config = ConvertConfig(
        output,
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        write_mode="overwrite",
        threads=1,
    )
    handle = config.run()

    assert isinstance(handle, RunHandle)
    assert isinstance(handle.run_id, str)
    assert handle.run_id
    assert handle.tool == ConvertConfig.tool()
    assert handle.tool.name == "convert"
    assert handle.output_path == output
    assert handle.config is config
    # The summary side channel is gone: a handle carries identity only, and
    # its run information is the persisted v2 metadata envelope.
    assert not hasattr(handle, "summary")


def test_tool_run_sample_reports_the_id_that_names_its_log(
    convert_handle: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Sample reports the run id bound before dispatch; it names the run log."""
    out = tmp_path / "sampled.roar"
    config = SampleConfig(
        input=str(convert_handle),
        output=str(out),
        count=2,
        seed=5,
        threads=1,
        write_mode="overwrite",
    )
    handle = config.run()

    assert isinstance(handle.run_id, str)
    assert (out / "logs" / f"sample_run__{handle.run_id}.log").is_file()
    assert handle.tool == SampleConfig.tool()
    assert handle.output_path == str(out)
    assert handle.config is config
    assert not hasattr(handle, "summary")


def test_tool_run_ld_returns_the_report_summary(
    convert_handle: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The window LD report carries one typed ``LdReportSummary``."""
    pairs_path = tmp_path / "pairs.parquet"
    handle = LdConfig(
        str(convert_handle),
        str(pairs_path),
        r2=0.0,
        window_kb=100_000,
        threads=1,
    ).run()

    assert isinstance(handle.run_id, str)
    assert handle.run_id
    record = LdPairsResults.from_run(handle).metadata.get(handle.run_id)
    summary = record.analysis_specific.summary
    assert isinstance(summary, _ext.LdReportSummary)
    assert summary.package_version
    # Variant accounting invariants, as the dataclass end-to-end test pins.
    assert summary.total_input == summary.total_qc_pass + summary.total_dropped_qc
    assert handle.output_path == str(pairs_path)


def test_tool_run_ld_prune_returns_the_summary_list(
    convert_handle: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Prune summaries are a list of the typed value classes."""
    out_dir = tmp_path / "pruned"
    handle = LdPruneConfig(
        str(convert_handle), str(out_dir), window_kb=100_000, threads=1
    ).run()

    assert isinstance(handle.run_id, str)
    assert handle.run_id
    record = LdPruneResults.from_run(handle).metadata.get(handle.run_id)
    sample_sets = record.analysis_specific.sample_sets
    assert isinstance(sample_sets, list)
    assert len(sample_sets) == 1
    summary = sample_sets[0]
    assert isinstance(summary, _ext.LdPruneSampleSetSummary)
    assert summary.sample_set_id == "all_samples"
    # The per-chromosome pairs carry the real nested serde value class, not a
    # plain mapping: the non-empty check keeps the loop from passing vacuously.
    assert summary.per_chromosome
    for _name, chrom_stats in summary.per_chromosome:
        assert isinstance(chrom_stats, _ext.LdPruneChromosomeStats)
    assert handle.output_path == str(out_dir)


def test_tool_run_ld_clump_returns_recorded_parquet_paths(
    convert_handle: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """Clump summaries keep the recorded parquet path the reader follows."""
    assoc_path = tmp_path / "assoc.tsv"
    # The mini fixture's three variants; make chr1:1000 a genome-wide lead so
    # at least one clump is emitted.
    assoc_path.write_text(
        "SNP\tP\nchr1:1000:A:T\t1e-9\nchr1:1100:A:T\t1e-3\nchr2:2000:A:T\t2e-1\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "clumps"
    handle = LdClumpConfig(
        str(convert_handle),
        str(out_dir),
        assoc=str(assoc_path),
        clump_p1=5e-8,
        clump_p2=1e-2,
        clump_kb=1000,
        r2=0.1,
        output_layout="hive",
        threads=1,
    ).run()

    assert isinstance(handle.run_id, str)
    assert handle.run_id
    record = LdClumpResults.from_run(handle).metadata.get(handle.run_id)
    units = record.analysis_specific.units
    assert isinstance(units, list)
    assert len(units) == 1
    summary = units[0]
    assert isinstance(summary, _ext.LdClumpUnitSummary)
    assert summary.num_clumps >= 1
    # The recorded path is relative and hive-shaped, and resolves to a file.
    assert summary.parquet_path == (
        "sample_set_id=all_samples/phenotype_id=phenotype/clumps.parquet"
    )
    assert (out_dir / summary.parquet_path).is_file()


def test_tool_run_pheno_assoc_handle_identity_matches_the_sidecar(
    tmp_path: pathlib.Path,
) -> None:
    """The pheno-assoc handle's id is the sidecar's id; the envelope is richer.

    Regression guard for the identity cutover: the run's information is read
    from the v2 metadata envelope (``analysis_specific``), never from a handle
    summary. Two real runs over the 80-sample TSV fixture the native marker
    test drives — one with the default generated id, one with a
    caller-assigned id — pin that the handle's id always names the sidecar the
    engine stamped and that the envelope carries the counts.
    """
    predictors = tmp_path / "predictors.tsv"
    responses = tmp_path / "responses.tsv"
    predictors.write_text(
        "person_id\tldl\n" + "".join(f"s{i}\t{i / 10}\n" for i in range(80)),
        encoding="utf-8",
    )
    responses.write_text(
        "person_id\tt2d\n" + "".join(f"s{i}\t{0.5 * i / 10}\n" for i in range(80)),
        encoding="utf-8",
    )

    for run_id in (None, "user-pheno-1"):
        out = tmp_path / f"pheno-out-{run_id or 'default'}"
        config = PhenoAssocConfig(
            str(predictors),
            str(responses),
            str(out),
            threads=1,
            run_id=run_id,
        )
        handle = config.run()

        assert isinstance(handle, RunHandle)
        assert isinstance(handle.run_id, str)
        assert handle.run_id  # the default run mints a generated id
        if run_id is not None:
            assert handle.run_id == run_id
        # The handle's id names the sidecar: the on-disk pairing between the
        # handle and the run's metadata.
        sidecar = out / "metadata" / f"pheno_assoc_run__{handle.run_id}.jsonl"
        assert sidecar.is_file()
        # The envelope carries the counts; the reader loads the record and
        # its counts by run id.
        reader = PhenoAssocResults.from_run(handle)
        record = reader.metadata.get(handle.run_id)
        assert record.analysis_specific.n_predictors == 1
        assert record.analysis_specific.total_results_count == 1


# --- Config.run() instance shorthand ------------------------------------------


def _tool_backed_config_classes() -> list[type]:
    """Discover configs for this build; the callable filter excludes RunHandle.tool."""
    return [
        cls
        for name in dir(_ext)
        if isinstance(cls := getattr(_ext, name), type)
        and callable(getattr(cls, "tool", None))
    ]


@pytest.mark.parametrize(
    "config_class",
    _tool_backed_config_classes(),
    ids=lambda config_class: config_class.__name__,
)
def test_every_tool_backed_config_exposes_instance_run(config_class: type) -> None:
    """Check each tool-backed config_class exposes the generated shorthand."""
    assert callable(getattr(config_class, "run", None))


def test_config_run_rejects_a_foreign_receiver() -> None:
    """Reject a foreign config receiver before dispatching to the engine."""
    with pytest.raises(TypeError):
        SampleConfig.run(GwasConfig("g.roar", "p.parquet", "out/"))


def test_config_run_matches_tool_run_handle_semantics(
    convert_handle: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    """The shorthand and `Tool.run` return the same handle shape for one config."""
    out = tmp_path / "sampled.roar"
    config = SampleConfig(
        input=str(convert_handle),
        output=str(out),
        count=2,
        seed=7,
        threads=1,
        write_mode="overwrite",
    )
    via_shorthand = config.run()
    via_tool = SampleConfig.tool().run(config)

    for handle in (via_shorthand, via_tool):
        assert isinstance(handle, RunHandle)
        assert handle.tool == SampleConfig.tool()
        assert isinstance(handle.run_id, str)
        assert handle.output_path == str(out)
        assert handle.config is config


def test_config_run_convert_keeps_the_typed_handle_and_reader(
    tmp_path: pathlib.Path,
) -> None:
    """Convert a fixture under tmp_path and resolve its typed reader from the handle."""
    bed, bim, fam = write_mini_plink(tmp_path / "plink")
    output = str(tmp_path / "convert.roar") + "/"
    config = ConvertConfig(
        output,
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        write_mode="overwrite",
        threads=1,
    )
    handle = config.run()

    assert isinstance(handle, RunHandle)
    assert isinstance(handle.run_id, str)
    assert handle.run_id
    assert handle.tool == ConvertConfig.tool()
    assert handle.output_path == output
    assert handle.config is config
    dataset = RoarDataset.from_run(handle)
    assert dataset.output_path == output


def test_run_handle_is_runtime_subscriptable() -> None:
    # The stub's `RunHandle[C, R]` must also evaluate at runtime, like
    # `Tool[...]`: the pyclass is generic.
    two_parameters = RunHandle[GwasConfig, None]
    assert isinstance(two_parameters, types.GenericAlias)
    assert two_parameters.__origin__ is RunHandle
    assert two_parameters.__args__ == (GwasConfig, None)
    # `types.GenericAlias` is arity-permissive by design: the runtime class
    # never validates parameter count, so a three-argument subscript still
    # constructs an alias. Retained to document that the two-arity contract
    # lives in the generated stub, not the runtime class.
    three_arguments = RunHandle[GwasConfig, None, None]
    assert three_arguments.__args__ == (GwasConfig, None, None)


def test_run_handle_is_frozen(
    convert_handle: pathlib.Path, tmp_path: pathlib.Path
) -> None:
    out = tmp_path / "frozen.roar"
    handle = SampleConfig(
        input=str(convert_handle),
        output=str(out),
        count=1,
        seed=1,
        threads=1,
        write_mode="overwrite",
    ).run()
    with pytest.raises(AttributeError):
        handle.run_id = "other"  # type: ignore[misc]
