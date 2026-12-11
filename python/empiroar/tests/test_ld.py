"""Tests for the LD Python API: configs, typed runs, summaries, loaders.

Native in-process engine runs pass ``threads=1``: the whole pytest process
shares one global Rayon pool whose budget every native run must agree on
(a differing budget is a named conflict), and 1 is the budget
the suite's first in-process run installs. Mocked-handle tests never reach
the engine, so their configs carry no budget.
"""

from __future__ import annotations

import dataclasses
import json
import pathlib
import shutil
from collections.abc import Iterator
from types import SimpleNamespace

import pyarrow
import pyarrow.fs
import pyarrow.parquet as pq
import pytest
from obstore.store import MemoryStore

import empiroar.core._empiroar as _ext
from empiroar.core import (
    LdChromosomeStats,
    LdClumpConfig,
    LdClumpUnitSummary,
    LdConfig,
    LdPruneConfig,
    LdReportSummary,
)
from empiroar.results import (
    LdClumpResults,
    LdClumpRunMetadata,
    LdPairsResults,
    LdPruneResults,
    LdPruneRunMetadata,
    LdReportRunMetadata,
)
from empiroar.results.accessors.metadata import MetadataAccessor
from empiroar.results.filesystem import ResultStorage
from empiroar.results.filters import chroms
from empiroar.results.location import (
    ResultLocation,
    ipc_bytes_to_schema,
    result_location_from_path,
)
from empiroar.results.records.ld_prune import LdPrunePartition
from empiroar.results.records.results import ResultSet
from empiroar.results.results import _metadata_root
from empiroar.dev.fixtures import write_mini_plink

# --- Config construction / validation ---------------------------------------


def test_ld_config_defaults() -> None:
    # A gate must be set explicitly (there is no silent r² default); everything
    # else keeps its historical default.
    cfg = LdConfig("/g.roar", "/out/pairs.parquet", r2=0.2)
    assert cfg.genetic_data == "/g.roar"
    assert cfg.output == "/out/pairs.parquet"
    assert cfg.window_kb == 1000
    assert cfg.window_variants == 1000
    assert cfg.r2 == pytest.approx(0.2)
    assert cfg.all_by_all is False
    assert cfg.metrics == "r2"
    assert cfg.dense_fast_path == "auto"
    assert cfg.ld_pack_mode == "all"
    assert cfg.extended_metrics is False
    assert cfg.partition_shard_rows == 0


@pytest.mark.parametrize(
    ("config_type", "kwargs", "report_key"),
    [
        (LdConfig, {}, "window_r2"),
        (LdPruneConfig, {}, "r2_threshold"),
        (LdClumpConfig, {"gwas_results": "/gw"}, "clump_r2"),
    ],
)
def test_ld_r2_keyword_renders_canonical_flag_and_preserves_report_key(
    config_type: type[LdConfig] | type[LdPruneConfig] | type[LdClumpConfig],
    kwargs: dict[str, str],
    report_key: str,
) -> None:
    config = config_type("/g", "/o", r2=0.25, **kwargs)
    tokens = config.to_cli_tokens()
    assert tokens[tokens.index("--r2") + 1] == "0.25"

    report = {entry["name"]: entry for entry in config.parameter_report()}
    assert report[report_key]["value"] == 0.25
    assert report[report_key]["origin"] == "explicit"
    assert report[report_key]["source"] == "python"


def test_ld_config_accepts_extended_metrics() -> None:
    cfg = LdConfig("/g", "/o", r2=0.2, extended_metrics=True)
    assert cfg.extended_metrics is True


def test_ld_config_accepts_partition_shard_rows() -> None:
    cfg = LdConfig("/g", "/o", r2=0.2, partition_shard_rows=1_000)
    assert cfg.partition_shard_rows == 1_000


def test_ld_config_inter_chrom_defaults_off_and_accepts() -> None:
    assert LdConfig("/g", "/o", r2=0.2).inter_chrom is False
    cfg = LdConfig("/g", "/o", r2=0.2, inter_chrom=True)
    assert cfg.inter_chrom is True
    assert "--inter-chrom" in cfg.to_cli_tokens()


def test_ld_config_icld_mem_budget_mib_defaults_none_and_renders() -> None:
    assert LdConfig("/g", "/o", r2=0.2).icld_mem_budget_mib is None
    cfg = LdConfig("/g", "/o", r2=0.2, inter_chrom=True, icld_mem_budget_mib=32768)
    assert cfg.icld_mem_budget_mib == 32768
    tokens = cfg.to_cli_tokens()
    assert "--icld-mem-budget-mib" in tokens
    assert "32768" in tokens


def test_ld_config_progress_defaults() -> None:
    cfg = LdConfig("/g", "/o", r2=0.2)
    assert cfg.report_progress is False
    assert cfg.progress_interval_secs == 10


def test_ld_config_accepts_progress_options() -> None:
    cfg = LdConfig("/g", "/o", r2=0.2, report_progress=True, progress_interval_secs=30)
    assert cfg.report_progress is True
    assert cfg.progress_interval_secs == 30


def test_ld_config_rejects_no_gate() -> None:
    # No gate and no all_by_all leaves nothing to emit; the constructor must
    # fail fast rather than silently backfilling an r² default.
    with pytest.raises(ValueError, match="no LD emit gate"):
        LdConfig("/g", "/o")


def test_ld_config_all_by_all_leaves_r2_unset() -> None:
    # Only the engine resolves all_by_all to a zero r² gate.
    cfg = LdConfig("/g", "/o", all_by_all=True)
    assert cfg.all_by_all is True
    assert cfg.r2 is None


def test_ld_config_all_by_all_renders_only_all_by_all_flag() -> None:
    cfg = LdConfig("/g", "/o", all_by_all=True)
    tokens = cfg.to_cli_tokens()
    assert "--all-by-all" in tokens
    assert "--r2" not in tokens


def test_ld_config_all_by_all_conflicts_with_r2() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        LdConfig("/g", "/o", all_by_all=True, r2=0.2)


def test_ld_config_all_by_all_conflicts_with_dprime_gate() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        LdConfig("/g", "/o", metrics="r2,dprime", all_by_all=True, window_dprime=0.5)


@pytest.mark.parametrize(
    "gate",
    ["window_dprime", "window_dprime_minor", "window_dprime_signed"],
)
def test_ld_config_rejects_window_dprime_without_dprime_metrics(gate: str) -> None:
    with pytest.raises(ValueError, match=f"{gate} requires"):
        LdConfig("/g", "/o", **{gate: 0.3})  # type: ignore[arg-type]


def test_ld_config_accepts_window_dprime_gates_with_dprime_metrics() -> None:
    cfg = LdConfig(
        "/g",
        "/o",
        metrics="r2,dprime",
        window_dprime=0.8,
        window_dprime_minor=0.5,
        window_dprime_signed=-0.5,
    )
    assert cfg.window_dprime == pytest.approx(0.8)
    assert cfg.window_dprime_minor == pytest.approx(0.5)
    assert cfg.window_dprime_signed == pytest.approx(-0.5)


def test_ld_config_dprime_only_disables_r2_gate() -> None:
    # A D' gate can run on its own without an r² gate.
    cfg = LdConfig("/g", "/o", metrics="r2,dprime", window_dprime=0.5)
    assert cfg.r2 is None
    assert cfg.window_dprime == pytest.approx(0.5)


def test_ld_config_explicit_r2_kept_alongside_dprime_gate() -> None:
    cfg = LdConfig("/g", "/o", metrics="r2,dprime", r2=0.2, window_dprime=0.5)
    assert cfg.r2 == pytest.approx(0.2)
    assert cfg.window_dprime == pytest.approx(0.5)


def test_ld_config_r2_zero_is_preserved() -> None:
    # r2=0.0 means "emit every in-window pair" and must be preserved
    # (not confused with the unset/None default-resolution path).
    cfg = LdConfig("/g", "/o", r2=0.0)
    assert cfg.r2 == pytest.approx(0.0)


def test_ld_config_r2_none_without_dprime_gate_is_rejected() -> None:
    # `r2=None` with no D' gate and no all_by_all leaves no active emit
    # gate, so the constructor rejects it (there is no silent r² backfill).
    with pytest.raises(ValueError, match="no LD emit gate"):
        LdConfig("/g", "/o", metrics="r2,dprime", r2=None)


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("metrics", "bogus"),
        ("metrics", "R2,Dprime"),
        ("dense_fast_path", "sometimes"),
        ("ld_pack_mode", "half"),
    ],
)
def test_ld_config_rejects_bad_enum(field: str, value: str) -> None:
    with pytest.raises(ValueError, match=field):
        LdConfig("/g", "/o", r2=0.2, **{field: value})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"r2": 1.5}, "r2"),
        ({"r2": -0.1}, "r2"),
        ({"window_kb": 0}, "window_kb"),
        ({"window_variants": 1}, "window_variants"),
        ({"metrics": "r2,dprime", "window_dprime": 1.2}, "window_dprime"),
        ({"metrics": "r2,dprime", "window_dprime": -0.1}, "window_dprime"),
        ({"metrics": "r2,dprime", "window_dprime_minor": 1.2}, "window_dprime_minor"),
        ({"metrics": "r2,dprime", "window_dprime_minor": -1.2}, "window_dprime_minor"),
        ({"metrics": "r2,dprime", "window_dprime_signed": 1.2}, "window_dprime_signed"),
        (
            {"metrics": "r2,dprime", "window_dprime_signed": -1.2},
            "window_dprime_signed",
        ),
    ],
)
def test_ld_config_rejects_out_of_range_numerics(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        LdConfig("/g", "/o", **kwargs)  # type: ignore[arg-type]


def test_ld_config_rejects_index_region_without_index_variant() -> None:
    with pytest.raises(ValueError, match="index_region requires at least one"):
        LdConfig("/g", "/o", r2=0.2, index_region=(100, 200))


def test_ld_config_rejects_index_region_with_reversed_bounds() -> None:
    with pytest.raises(ValueError, match="must be >= start"):
        LdConfig(
            "/g",
            "/o",
            r2=0.2,
            index_variant=["chr1:150:A:T"],
            index_region=(200, 100),
        )


def test_ld_config_rejects_index_region_across_chromosomes() -> None:
    # Mirrors the CLI single-chromosome guard so Python callers get the same
    # early error instead of silently scanning one chromosome's span.
    with pytest.raises(ValueError, match="single chromosome"):
        LdConfig(
            "/g",
            "/o",
            r2=0.2,
            index_variant=["chr1:150:A:T", "chr2:150:A:T"],
            index_region=(100, 200),
        )


def test_ld_prune_config_defaults() -> None:
    cfg = LdPruneConfig("/g.roar", "/out")
    assert cfg.r2 == pytest.approx(0.1)
    assert cfg.window_kb == 10_000
    assert cfg.window_variants == 1024
    assert cfg.prune_mode == "greedy"
    assert cfg.r2_bound_skip == "exact"


def test_ld_prune_config_rejects_include_samples_with_sample_set() -> None:
    with pytest.raises(ValueError, match="mutually exclusive"):
        LdPruneConfig("/g", "/o", include_samples="s.txt", sample_set={"a": "b"})


def test_ld_prune_config_rejects_bad_prune_mode() -> None:
    with pytest.raises(ValueError, match="prune_mode"):
        LdPruneConfig("/g", "/o", prune_mode="turbo")


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"r2": 1.5}, "r2"),
        ({"r2": -0.1}, "r2"),
        ({"window_kb": 0}, "window_kb"),
        ({"window_variants": 1}, "window_variants"),
    ],
)
def test_ld_prune_config_rejects_out_of_range_numerics(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        LdPruneConfig("/g", "/o", **kwargs)  # type: ignore[arg-type]


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({"gwas_results": "gw", "clump_p2": 1.5}, "clump_p2"),
        ({"gwas_results": "gw", "r2": 1.5}, "r2"),
        # A p-value threshold of exactly 0 admits no variant, so it would make the
        # run a silent no-op. The p-value gates are (0, 1] while r2 is [0, 1]. Match
        # the range message specifically: with p2=0 the ordering rule would also
        # fire, and a bare field-name match would pass on the wrong error.
        (
            {"gwas_results": "gw", "clump_p1": 0.0},
            r"clump_p1 must be in \(0\.0, 1\.0\]",
        ),
        (
            {"gwas_results": "gw", "clump_p2": 0.0},
            r"clump_p2 must be in \(0\.0, 1\.0\]",
        ),
        (
            {"gwas_results": "gw", "clump_p1": 0.1, "clump_p2": 0.01},
            "clump_p1",
        ),
        ({"gwas_results": "gw", "clump_kb": 0}, "clump_kb"),
    ],
)
def test_ld_clump_config_rejects_out_of_range_numerics(
    kwargs: dict[str, object], match: str
) -> None:
    with pytest.raises(ValueError, match=match):
        LdClumpConfig("/g", "/o", **kwargs)  # type: ignore[arg-type]


def test_ld_clump_config_requires_exactly_one_pvalue_source() -> None:
    with pytest.raises(ValueError, match="exactly one"):
        LdClumpConfig("/g", "/o")
    with pytest.raises(ValueError, match="exactly one"):
        LdClumpConfig("/g", "/o", gwas_results="gw", assoc="a.txt")
    with pytest.raises(ValueError, match="exactly one"):
        LdClumpConfig("/g", "/o", gwas_results="gw", parquet_results="p", assoc="a.txt")


def test_ld_clump_config_accepts_single_pvalue_source() -> None:
    gw = LdClumpConfig("/g", "/o", gwas_results="gw")
    assert gw.gwas_results == "gw"
    assert gw.assoc is None
    assoc = LdClumpConfig("/g", "/o", assoc="a.txt")
    assert assoc.assoc == "a.txt"
    assert assoc.clump_id_field == "SNP"
    assert assoc.clump_p_field == "P"


def test_ld_clump_config_parquet_source_requires_mapping_fields() -> None:
    with pytest.raises(ValueError, match="parquet_variant_id_field"):
        LdClumpConfig("/g", "/o", parquet_results="p", parquet_p_field="P")


def test_ld_clump_config_accepts_parquet_source() -> None:
    cfg = LdClumpConfig(
        "/g",
        "/o",
        parquet_results="p",
        parquet_variant_id_field="rsid",
        parquet_p_field="pval",
        parquet_chrom_field="contig",
        parquet_pos_field="bp",
        parquet_effect_size_field="beta",
    )
    assert cfg.parquet_results == "p"
    assert cfg.parquet_variant_id_field == "rsid"
    assert cfg.parquet_effect_size_field == "beta"
    assert cfg.gwas_results is None
    assert cfg.assoc is None


# --- Typed runs --------------------------------------------------------------
#
# There are no per-tool Python wrappers: every LD run goes through
# ``config.run()`` (same for prune/clump) and returns the native
# frozen handle, which carries identity only (``run_id``/``output_path``) — the
# tool-specific payloads are the persisted v2 metadata envelopes, read back
# through the results readers. Payload-parsing parity of the value types lives
# in ``test_metadata_value_types.py``; the end-to-end runs below close the drift
# loop against the real Rust serde output.

_REPORT_SUMMARY_JSON = """
{
  "window_kb": 1000, "window_variants": 100, "window_r2": 0.2,
  "metrics": "r2", "dense_fast_path": "auto",
  "dense_fast_path_enabled": true, "pack_mode": "all",
  "sample_count_for_ld": 100, "total_input": 6, "total_dropped_qc": 2,
  "total_qc_pass": 4, "total_pairs": 3, "total_unique_variants": 3,
  "total_comparisons": 5,
  "total_r2_bound_skipped": 0, "r2_bound_skip": "exact",
  "per_chromosome": [
    {"chromosome": "chr1", "input": 6, "qc_pass": 4, "dropped_qc": 2,
     "pairs_emitted": 3, "unique_variants": 3, "comparisons": 5,
     "dense_packed_pairs": 0, "dense_packed_missing_pairs": 0,
     "bitset_missing_pairs": 0, "sparse_pairs": 5, "r2_bound_skipped": 0}
  ],
  "elapsed_seconds": 0.5, "package_version": "0.0.0"
}
"""

_PRUNE_SUMMARY_JSON = """
[{
  "sample_set_id": "all_samples", "r2_threshold": 0.1, "window_kb": 10000,
  "window_variants": 1024, "prune_mode": "parallel", "prune_batch_size": 0,
  "prune_prefetch_depth": 0, "prune_decode_width": 0, "prune_tile_blocks": 0,
  "prune_tile_halo_blocks": 0, "prune_wave_blocks": 0, "dense_fast_path": "auto",
  "dense_fast_path_enabled": true, "tie_break": "maf_then_seq",
  "source_path": "/g.roar", "sample_count_for_ld": 100,
  "variant_qc": {"min_mac": null, "max_mac": null}, "total_input": 10,
  "total_qc_pass": 10, "total_kept": 8, "total_pruned": 2,
  "per_chromosome": [["chr1", {"input": 10, "qc_pass": 10, "kept": 8,
     "pruned": 2, "comparisons": 9, "skipped_dead": 0,
     "dense_packed_variants": 0, "dense_packed_pairs": 0,
     "dense_packed_missing_pairs": 0, "sparse_pairs": 9,
     "miss_bitset_variants": 0, "bitset_missing_pairs": 0, "rounds": 0,
     "r2_bound_skipped": 0}]],
  "elapsed_seconds": 1.0, "package_version": "0.0.0",
  "pruned_at_utc": "2024-01-01T00:00:00Z"
}]
"""

_CLUMP_SUMMARY_JSON = """
[{
  "sample_set_id": "all_samples", "phenotype_id": "phen1", "clump_p1": 1e-4,
  "clump_p2": 1e-2, "clump_r2": 0.5, "clump_kb": 250, "clump_mode": "parallel",
  "sample_count_for_ld": 100, "significant_records": 6,
  "panel_matched_variants": 5, "working_set_variants": 5, "num_clumps": 2,
  "sum_in_window_candidates": 4, "num_members": 3, "num_unassigned": 0,
  "total_comparisons": 10, "r2_bound_skipped": 0, "elapsed_seconds": 0.2,
  "package_version": "0.0.0",
  "clumped_at_utc": "2024-01-01T00:00:00Z"
}]
"""


# --- Result loaders (synthetic parquet fixtures) -----------------------------


def _write_pairs_parquet(path: pathlib.Path, *, with_dprime: bool) -> None:
    cols: dict[str, object] = {
        "variant1": ["chr1:1:A:T", "chr1:1:A:T"],
        "variant2": ["chr1:2:A:T", "chr1:3:A:T"],
        "r2": [0.9, 0.4],
    }
    if with_dprime:
        cols["dprime"] = [0.95, 0.5]
    pq.write_table(pyarrow.table(cols), str(path))


def _envelope(
    *,
    analysis_type: str,
    run_id: str,
    output_root: str,
    analysis_specific: dict[str, object],
    status: str = "ok",
) -> dict[str, object]:
    return {
        "metadata_schema_version": 3,
        "parameter_resolution": [],
        "analysis_type": analysis_type,
        "run_id": run_id,
        "created_at": "2026-01-01T00:00:00Z",
        "output_root": output_root,
        "duration_seconds": 1.25,
        "tool_version": "0.0.0",
        "git_commit_hash": "abc",
        "machine_info": {
            "os": "linux",
            "arch": "x86_64",
            "num_cpus": 4,
            "cpu_info": "test",
            "blas_backend": "mkl",
        },
        "tags": ["cohort"],
        "description": "window report",
        "notes": "kept",
        "status": status,
        "analysis_specific": analysis_specific,
    }


def _write_sidecar(
    root: pathlib.Path, prefix: str, document: dict[str, object]
) -> None:
    meta = root / "metadata"
    meta.mkdir(parents=True, exist_ok=True)
    run_id = document["run_id"]
    (meta / f"{prefix}__{run_id}.jsonl").write_text(
        json.dumps(document) + "\n", encoding="utf-8"
    )


def test_ld_pairs_results_loads_single_file(tmp_path: pathlib.Path) -> None:
    pairs_path = tmp_path / "pairs.parquet"
    _write_pairs_parquet(pairs_path, with_dprime=True)
    results = LdPairsResults.from_path(str(pairs_path))
    rs = results.results.take()
    assert len(rs) == 2
    first = rs[0]
    assert first.variant1 == "chr1:1:A:T"
    assert first.r2 == pytest.approx(0.9)
    assert first.dprime == pytest.approx(0.95)
    # Opening pairs must not require a sidecar. The catalog is a separate read.
    assert results.metadata.list_files() == []


def test_ld_pairs_metadata_keeps_sidecar_inside_parquet_directory(
    tmp_path: pathlib.Path,
) -> None:
    """A sharded directory named ``*.parquet`` owns ``metadata/`` itself."""
    shard_dir = tmp_path / "pairs.parquet"
    shard_dir.mkdir()
    pq.write_table(
        pyarrow.table(
            {
                "variant1": ["chr1:1:A:T"],
                "variant2": ["chr1:2:A:T"],
                "r2": [0.9],
            }
        ),
        str(shard_dir / "part-0000.parquet"),
    )
    summary = json.loads(_REPORT_SUMMARY_JSON)
    _write_sidecar(
        shard_dir,
        "ld_run",
        _envelope(
            analysis_type="ld",
            run_id="sharded-1",
            output_root=str(shard_dir),
            analysis_specific={
                "inputs": {
                    "genetic_data_path": "/g.roar",
                    "output_path": str(shard_dir),
                    "partitioned": True,
                },
                "parameters": {
                    "window_kb": 1000,
                    "window_variants": 100,
                    "window_r2": 0.2,
                    "metrics": "r2",
                    "dense_fast_path": "auto",
                    "pack_mode": "all",
                    "r2_bound_skip": "exact",
                    "inter_chrom": False,
                    "partition_shard_rows": 1,
                    "num_threads": 2,
                },
                "summary": summary,
            },
        ),
    )
    loaded = LdPairsResults.from_path(str(shard_dir)).metadata.get("sharded-1")
    assert isinstance(loaded, LdReportRunMetadata)
    assert loaded.analysis_specific.inputs.partitioned is True


def _not_found_location(path: str) -> ResultLocation:
    """A resolved location whose filesystem reports the path as missing.

    ``from_path`` cannot open a local path that does not exist: storage
    canonicalizes it first. The parent rule still has to handle ``NotFound``
    once a location exists, including remote URIs that have no local file.
    """
    existing = result_location_from_path(".", schema_ipc=_ext.ld_pairs_schema_ipc())
    info = pyarrow.fs.FileInfo(path, type=pyarrow.fs.FileType.NotFound)

    class _Filesystem:
        def get_file_info(self, _prefix: str) -> pyarrow.fs.FileInfo:
            return info

    return dataclasses.replace(
        existing,
        output_path=path,
        storage=dataclasses.replace(
            existing.storage,
            filesystem=_Filesystem(),  # type: ignore[arg-type]
            root_prefix=path,
        ),
    )


def test_metadata_root_follows_suffix_when_the_path_is_missing(
    tmp_path: pathlib.Path,
) -> None:
    missing = tmp_path / "pairs.parquet"
    assert _metadata_root(_not_found_location(str(missing))) == str(tmp_path)
    assert _metadata_root(_not_found_location("pairs.parquet")) == "."
    assert (
        _metadata_root(_not_found_location("s3://bucket/pairs.parquet"))
        == "s3://bucket"
    )
    assert (
        _metadata_root(_not_found_location("s3://bucket/prefix/pairs.parquet"))
        == "s3://bucket/prefix"
    )
    assert (
        _metadata_root(_not_found_location("gs://bucket/pairs.parquet"))
        == "gs://bucket"
    )
    assert _metadata_root(_not_found_location("/out/ld")) == "/out/ld"


def test_ld_pairs_from_path_reads_metadata_for_file_and_sharded_directory(
    tmp_path: pathlib.Path,
) -> None:
    sidecar = (
        pathlib.Path(__file__).parent
        / "fixtures"
        / "run_metadata"
        / "ld"
        / "metadata"
        / "ld_run__fixture-completed.jsonl"
    )
    single = tmp_path / "single" / "pairs.parquet"
    single.parent.mkdir()
    _write_pairs_parquet(single, with_dprime=False)
    sharded = tmp_path / "sharded.parquet"
    sharded.mkdir()
    for output, metadata_root in (
        (single, single.parent),
        (sharded, sharded),
    ):
        (metadata_root / "metadata").mkdir()
        shutil.copy(sidecar, metadata_root / "metadata" / sidecar.name)
        loaded = LdPairsResults.from_path(str(output)).metadata.get("fixture-completed")
        assert loaded.run_id == "fixture-completed", output


def test_ld_pairs_metadata_reads_parent_sidecar(tmp_path: pathlib.Path) -> None:
    pairs_path = tmp_path / "pairs.parquet"
    _write_pairs_parquet(pairs_path, with_dprime=False)
    summary = json.loads(_REPORT_SUMMARY_JSON)
    _write_sidecar(
        tmp_path,
        "ld_run",
        _envelope(
            analysis_type="ld",
            run_id="cohort-1",
            output_root=str(tmp_path),
            analysis_specific={
                "inputs": {
                    "genetic_data_path": "/g.roar",
                    "output_path": str(pairs_path),
                    "partitioned": False,
                },
                "parameters": {
                    "window_kb": 1000,
                    "window_variants": 100,
                    "window_r2": 0.2,
                    "metrics": "r2",
                    "dense_fast_path": "auto",
                    "pack_mode": "all",
                    "r2_bound_skip": "exact",
                    "inter_chrom": False,
                    "partition_shard_rows": 0,
                    "num_threads": 2,
                },
                "summary": summary,
            },
        ),
    )
    loaded = LdPairsResults.from_path(str(pairs_path)).metadata.get("cohort-1")
    assert isinstance(loaded, LdReportRunMetadata)
    assert loaded.analysis_type == "ld"
    assert loaded.description == "window report"
    assert loaded.notes == "kept"
    assert loaded.tags == ["cohort"]
    assert loaded.analysis_specific.inputs.partitioned is False
    assert loaded.analysis_specific.parameters.window_r2 == pytest.approx(0.2)
    assert loaded.analysis_specific.summary is not None
    assert loaded.analysis_specific.summary.total_pairs == 3
    assert loaded.analysis_specific.summary.per_chromosome[0].chromosome == "chr1"


def test_ld_prune_metadata_nests_sample_sets(tmp_path: pathlib.Path) -> None:
    _write_sidecar(
        tmp_path,
        "ld_prune_run",
        _envelope(
            analysis_type="ld-prune",
            run_id="prune-1",
            output_root=str(tmp_path),
            analysis_specific={
                "inputs": {
                    "genetic_data_path": "/g.roar",
                    "output_dir": str(tmp_path),
                },
                "parameters": {
                    "r2_threshold": 0.1,
                    "window_kb": 1000,
                    "window_variants": 100,
                    "prune_mode": "parallel",
                    "dense_fast_path": "auto",
                    "pack_mode": "all",
                    "r2_bound_skip": "exact",
                    "num_threads": 2,
                },
                "sample_sets": json.loads(_PRUNE_SUMMARY_JSON),
            },
        ),
    )
    loaded = LdPruneResults.from_path(str(tmp_path)).metadata.get("prune-1")
    assert isinstance(loaded, LdPruneRunMetadata)
    assert loaded.analysis_specific.parameters.prune_mode == "parallel"
    assert loaded.analysis_specific.sample_sets[0].total_kept == 8
    assert loaded.analysis_specific.sample_sets[0].per_chromosome[0][0] == "chr1"
    # The payload's row predates the write receipts: an older mapping
    # without the path keys surfaces the empty-string default on all
    # three (the run-scoped reader treats an all-empty triple as
    # "nothing recorded", never a directory discovery).
    older_stats = loaded.analysis_specific.sample_sets[0].per_chromosome[0][1]
    assert older_stats.prune_in_path == ""
    assert older_stats.prune_out_path == ""
    assert older_stats.clusters_path == ""


def test_ld_clump_metadata_nests_units(tmp_path: pathlib.Path) -> None:
    units = json.loads(_CLUMP_SUMMARY_JSON)
    units[0]["parquet_path"] = "all_samples__phen1.clumps.parquet"
    _write_sidecar(
        tmp_path,
        "ld_clump_run",
        _envelope(
            analysis_type="ld-clump",
            run_id="clump-1",
            output_root=str(tmp_path),
            status="failed",
            analysis_specific={
                "inputs": {
                    "genetic_data_path": "/g.roar",
                    "output_dir": str(tmp_path),
                    "pvalue_source": "gwas:/gwas",
                },
                "parameters": {
                    "clump_p1": 1e-4,
                    "clump_p2": 1e-2,
                    "clump_r2": 0.5,
                    "clump_kb": 250,
                    "clump_mode": "parallel",
                    "output_layout": "flat",
                    "r2_bound_skip": "exact",
                },
                "units": units,
            },
        ),
    )
    loaded = LdClumpResults.from_path(str(tmp_path)).metadata.get("clump-1")
    assert isinstance(loaded, LdClumpRunMetadata)
    assert loaded.status == "failed"
    assert loaded.analysis_specific.inputs.pvalue_source == "gwas:/gwas"
    assert loaded.analysis_specific.units[0].num_clumps == 2
    assert (
        loaded.analysis_specific.units[0].parquet_path
        == "all_samples__phen1.clumps.parquet"
    )


def test_ld_pairs_results_r2_only_has_null_dprime(tmp_path: pathlib.Path) -> None:
    pairs_path = tmp_path / "pairs.parquet"
    _write_pairs_parquet(pairs_path, with_dprime=False)
    results = LdPairsResults.from_path(str(pairs_path))
    rows = list(results.results.to_records())
    assert len(rows) == 2
    assert all(r.dprime is None for r in rows)


def _write_clumps_dir(root: pathlib.Path) -> None:
    root.mkdir(parents=True, exist_ok=True)
    schema = LdClumpResults.get_schema()
    table = pyarrow.table(
        {
            "chrom": ["chr1"],
            "lead_variant_id": ["chr1:100:A:T"],
            "lead_position": [100],
            "lead_p_value": [1e-8],
            "lead_effect_size": [0.42],
            "in_window_candidates": [3],
            "n_clumped": [2],
            "nsig": [2],
            "s05": [2],
            "s01": [1],
            "s001": [1],
            "s0001": [0],
            "members": ["chr1:101:A:T(0.8),chr1:102:A:T(0.6)"],
        },
        schema=schema,
    )
    pq.write_table(table, str(root / "all_samples__phen1.clumps.parquet"))


def test_ld_clump_results_loads_directory(tmp_path: pathlib.Path) -> None:
    clump_dir = tmp_path / "clumps"
    _write_clumps_dir(clump_dir)
    results = LdClumpResults.from_path(str(clump_dir))
    rs = results.results.take()
    assert len(rs) == 1
    assert rs[0].lead_variant_id == "chr1:100:A:T"
    assert rs[0].n_clumped == 2
    assert results.results.count_rows() == 1


def _write_clump_leads(path: pathlib.Path, *, leads: int) -> None:
    """Write a schema-correct clumps parquet with ``leads`` rows at ``path``."""
    path.parent.mkdir(parents=True, exist_ok=True)
    schema = LdClumpResults.get_schema()
    table = pyarrow.table(
        {
            "chrom": ["chr1"] * leads,
            "lead_variant_id": [f"chr1:{100 + i}:A:T" for i in range(leads)],
            "lead_position": [100 + i for i in range(leads)],
            "lead_p_value": [1e-8] * leads,
            "lead_effect_size": [0.42] * leads,
            "in_window_candidates": [3] * leads,
            "n_clumped": [2] * leads,
            "nsig": [2] * leads,
            "s05": [2] * leads,
            "s01": [1] * leads,
            "s001": [1] * leads,
            "s0001": [0] * leads,
            "members": ["chr1:200:A:T(0.8)"] * leads,
        },
        schema=schema,
    )
    pq.write_table(table, str(path))


def _write_hive_clump_unit(
    root: pathlib.Path,
    *,
    sample_set: str,
    phenotype: str,
    leads: int,
) -> None:
    """Write one ``sample_set_id=.../phenotype_id=.../clumps.parquet`` unit."""
    _write_clump_leads(
        root
        / f"sample_set_id={sample_set}"
        / f"phenotype_id={phenotype}"
        / "clumps.parquet",
        leads=leads,
    )


def _clump_assoc(tmp_path: pathlib.Path) -> pathlib.Path:
    """A text assoc table making ``chr1:1000:A:T`` a genome-wide lead.

    The same three-variant table the end-to-end clump tests below use; the
    from_run regressions run it once per phenotype into one shared directory.
    """
    assoc = tmp_path / "assoc.tsv"
    assoc.write_text(
        "SNP\tP\nchr1:1000:A:T\t1e-9\nchr1:1100:A:T\t1e-3\nchr2:2000:A:T\t2e-1\n",
        encoding="utf-8",
    )
    return assoc


def _run_clump(
    mini_roar: str,
    output: pathlib.Path,
    *,
    assoc: pathlib.Path,
    phenotype: str,
    output_layout: str = "flat",
):
    """Run one clump unit through the native tool surface and return the handle."""
    return LdClumpConfig(
        mini_roar,
        str(output),
        assoc=str(assoc),
        assoc_phenotype=phenotype,
        clump_p1=5e-8,
        clump_p2=1e-2,
        clump_kb=1000,
        r2=0.1,
        output_layout=output_layout,
        threads=1,
    ).run()


def _recorded_report_summary(handle: _ext.RunHandle) -> LdReportSummary:
    """Read a report run's typed summary from its persisted v2 envelope.

    The same ``LdReportSummary`` value type is read through the real run-scoped
    metadata reader, so a serde/record drift still fails the assertion.
    """
    record = LdPairsResults.from_run(handle).metadata.get(handle.run_id)
    summary = record.analysis_specific.summary
    assert summary is not None
    return summary


def _recorded_clump_units(handle: _ext.RunHandle) -> list[LdClumpUnitSummary]:
    """Read a clump run's recorded unit summaries from its envelope."""
    record = LdClumpResults.from_run(handle).metadata.get(handle.run_id)
    return record.analysis_specific.units


def test_ld_clump_from_run_reads_only_this_runs_units_hive(
    mini_roar: str, tmp_path: pathlib.Path
) -> None:
    """from_run reads only the units this run recorded, not the whole directory.

    Large-scale clumping shares one output directory across many runs (like
    GWAS). Two real runs into one hive-layout directory record different units;
    each run's handle must read back exactly its own unit, where the directory
    read folds both.
    """
    assoc = _clump_assoc(tmp_path)
    clump_dir = tmp_path / "clumps_shared"
    handle_a = _run_clump(
        mini_roar, clump_dir, assoc=assoc, phenotype="phenA", output_layout="hive"
    )
    handle_b = _run_clump(
        mini_roar, clump_dir, assoc=assoc, phenotype="phenB", output_layout="hive"
    )
    assert _recorded_clump_units(handle_a)[0].parquet_path == (
        "sample_set_id=all_samples/phenotype_id=phenA/clumps.parquet"
    )
    assert _recorded_clump_units(handle_b)[0].parquet_path == (
        "sample_set_id=all_samples/phenotype_id=phenB/clumps.parquet"
    )

    results = LdClumpResults.from_run(handle_a)
    files = results.results.list_files()
    assert len(files) == 1
    assert files[0].endswith("phenotype_id=phenA/clumps.parquet")
    # The residue only a real writer's hive file can pin: the recorded parquet
    # actually reads back, and the `_clump_assoc` table makes chr1:1000:A:T
    # the lead of its clump.
    leads = list(results.results.to_records())
    assert leads
    assert leads[0].lead_variant_id == "chr1:1000:A:T"

    # from_path (no handle) still reads the whole shared directory: both runs.
    assert len(LdClumpResults.from_path(str(clump_dir)).results.list_files()) == 2


def test_ld_clump_from_run_reads_only_this_runs_units_flat(
    mini_roar: str, tmp_path: pathlib.Path
) -> None:
    """Flat layout: recorded file basenames scope the readback the same way."""
    assoc = _clump_assoc(tmp_path)
    clump_dir = tmp_path / "clumps_shared_flat"
    handle_a = _run_clump(mini_roar, clump_dir, assoc=assoc, phenotype="phenA")
    handle_b = _run_clump(mini_roar, clump_dir, assoc=assoc, phenotype="phenB")
    assert (
        _recorded_clump_units(handle_a)[0].parquet_path
        == "all_samples__phenA.clumps.parquet"
    )
    assert (
        _recorded_clump_units(handle_b)[0].parquet_path
        == "all_samples__phenB.clumps.parquet"
    )

    results = LdClumpResults.from_run(handle_a)
    assert [f.split("/")[-1] for f in results.results.list_files()] == [
        "all_samples__phenA.clumps.parquet"
    ]
    assert LdClumpResults.from_path(str(clump_dir)).results.count_rows() == (
        LdClumpResults.from_run(handle_a).results.count_rows()
        + LdClumpResults.from_run(handle_b).results.count_rows()
    )


def test_ld_clump_from_run_without_recorded_units_reads_empty(
    mini_roar: str, tmp_path: pathlib.Path
) -> None:
    """No recorded units -> an empty scoped read, never the directory.

    A clump run whose p-value source discovers no units (here: an
    unpartitioned parquet source whose p-values all exceed ``clump_p2``)
    records an empty ``units`` list in its metadata envelope. Its scoped read
    must stay empty even though another run's parquet sits in the same
    shared directory.
    """
    # A first run leaves one recorded unit in the shared directory.
    assoc = _clump_assoc(tmp_path)
    clump_dir = tmp_path / "clumps_legacy"
    first = _run_clump(mini_roar, clump_dir, assoc=assoc, phenotype="phenA")
    assert _recorded_clump_units(first)[0].parquet_path

    # The second run discovers no units: every p-value exceeds clump_p2.
    src_dir = tmp_path / "assoc_parquet"
    src_dir.mkdir(parents=True, exist_ok=True)
    table = pyarrow.table(
        {
            "rsid": ["chr1:1000:A:T", "chr1:1100:A:T"],
            "contig": ["1", "1"],
            "bp": [1000, 1100],
            "pval": [0.9, 0.8],
        }
    )
    pq.write_table(table, str(src_dir / "data.parquet"))
    empty = LdClumpConfig(
        mini_roar,
        str(clump_dir),
        parquet_results=str(src_dir),
        parquet_variant_id_field="rsid",
        parquet_p_field="pval",
        parquet_chrom_field="contig",
        parquet_pos_field="bp",
        clump_p1=5e-8,
        clump_p2=1e-2,
        clump_kb=1000,
        r2=0.1,
        threads=1,
    ).run()
    assert _recorded_clump_units(empty) == []
    assert empty.run_id

    # The scoped read stays empty — the first run's unit stays out — while
    # the cumulative directory read still sees it.
    results = LdClumpResults.from_run(empty)
    assert results.run_id == empty.run_id
    assert results.results.list_files() == []
    assert results.results.count_rows() == 0
    assert LdClumpResults.from_path(str(clump_dir)).results.count_rows() == 1


# --- Run-scoped clump reads through persisted metadata envelopes --------------


def _clump_sidecar_units(*parquet_paths: str) -> list[dict[str, object]]:
    """Sidecar ``analysis_specific.units`` entries, one per recorded path."""
    units = []
    for path in parquet_paths:
        unit = json.loads(_CLUMP_SUMMARY_JSON)[0]
        unit["parquet_path"] = path
        units.append(unit)
    return units


def _clump_unit_without_recorded_path() -> dict[str, object]:
    """A legacy unit entry predating the recorded ``parquet_path``."""
    return json.loads(_CLUMP_SUMMARY_JSON)[0]


def _clump_unit_with_empty_path() -> dict[str, object]:
    """A skipped unit: append mode found the parquet already there.

    The row stays in ``units`` but records an empty path, so the run id does
    not claim a file it did not write.
    """
    unit = json.loads(_CLUMP_SUMMARY_JSON)[0]
    unit["parquet_path"] = ""
    return unit


def _write_clump_run_sidecar(
    root: pathlib.Path,
    run_id: str,
    *,
    output_root: str,
    units: list[dict[str, object]],
) -> None:
    """Write one ``ld_clump_run__{run_id}.jsonl`` envelope under ``root``."""
    _write_sidecar(
        root,
        "ld_clump_run",
        _envelope(
            analysis_type="ld-clump",
            run_id=run_id,
            output_root=output_root,
            analysis_specific={
                "inputs": {
                    "genetic_data_path": "/g.roar",
                    "output_dir": output_root,
                    "pvalue_source": "gwas:/gwas",
                },
                "parameters": {
                    "clump_p1": 1e-4,
                    "clump_p2": 1e-2,
                    "clump_r2": 0.5,
                    "clump_kb": 250,
                    "clump_mode": "parallel",
                    "output_layout": "flat",
                    "r2_bound_skip": "exact",
                },
                "units": units,
            },
        ),
    )


def _forbid_listing(*_args: object, **_kwargs: object) -> object:
    """Fail any storage listing: run-scoped reads must not discover files.

    Patched over :meth:`ResultStorage.iter_objects` — the one enumeration
    path the results layer has — so a scoped read (clump or prune) that
    silently fell back to directory discovery fails loudly instead of
    folding in another run's files.
    """
    raise AssertionError("run-scoped clump/prune reads must not list the output store")


class _SpyMetadataAccessor:
    """Metadata-accessor double that records ``get`` calls and delegates.

    Wraps a real accessor so the envelopes it serves are genuine, while the
    test can assert exactly which run ids were requested and can inject a
    metadata source the reader's own location cannot see.
    """

    def __init__(self, real: MetadataAccessor[LdClumpRunMetadata]) -> None:
        self._real = real
        self.get_calls: list[str] = []

    def get(self, run_id: str) -> LdClumpRunMetadata:
        """Record the request, then serve the wrapped accessor's envelope."""
        self.get_calls.append(run_id)
        return self._real.get(run_id)

    def list_files(self) -> list[str]:
        return self._real.list_files()

    def to_records(self) -> Iterator[LdClumpRunMetadata]:
        return self._real.to_records()


def test_ld_clump_for_run_reads_only_recorded_files_flat(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``for_run`` scopes one run's recorded files out of a shared directory.

    Two runs record one unit each into the same flat directory, beside an
    unrelated unit no run recorded: the scoped reader lists only its own
    run's file, the cumulative reader lists all three, and neither scoped
    read ever enumerates the store — the recorded paths are authoritative.
    """
    shared = tmp_path / "clumps_shared_flat"
    _write_clump_leads(shared / "all_samples__phenA.clumps.parquet", leads=1)
    _write_clump_leads(shared / "all_samples__phenB.clumps.parquet", leads=2)
    _write_clump_leads(shared / "all_samples__orphan.clumps.parquet", leads=4)
    _write_clump_run_sidecar(
        shared,
        "run-a",
        output_root=str(shared),
        units=_clump_sidecar_units("all_samples__phenA.clumps.parquet"),
    )
    _write_clump_run_sidecar(
        shared,
        "run-b",
        output_root=str(shared),
        units=_clump_sidecar_units("all_samples__phenB.clumps.parquet"),
    )

    cumulative = LdClumpResults.from_path(str(shared))
    assert len(cumulative.results.list_files()) == 3

    with monkeypatch.context() as patch:
        patch.setattr(ResultStorage, "iter_objects", _forbid_listing)
        scoped = cumulative.for_run("run-a")
        assert scoped.run_id == "run-a"
        assert scoped.results.list_files() == [
            str(shared / "all_samples__phenA.clumps.parquet")
        ]
        assert scoped.results.count_rows() == 1
        assert [r.lead_variant_id for r in scoped.results.to_records()] == [
            "chr1:100:A:T"
        ]
        # Filtering narrows within the recorded set; it cannot broaden it.
        filtered = scoped.results.filter(chroms("chr1"))
        assert filtered.list_files() == [
            str(shared / "all_samples__phenA.clumps.parquet")
        ]
        assert filtered.count_rows() == 1

    # Repeated for_run scopes afresh from metadata, and the cumulative reader
    # is never mutated by scoping.
    assert cumulative.for_run("run-b").results.count_rows() == 2
    assert len(cumulative.results.list_files()) == 3
    # A scoped reader re-scopes to another run the same way.
    assert scoped.for_run("run-b").results.count_rows() == 2


def test_ld_clump_for_run_reads_only_recorded_files_hive(
    tmp_path: pathlib.Path,
) -> None:
    """Hive layout: the recorded partition scopes the read, and ``partitions``
    agrees with it."""
    shared = tmp_path / "clumps_shared_hive"
    _write_hive_clump_unit(shared, sample_set="all_samples", phenotype="phenA", leads=1)
    _write_hive_clump_unit(shared, sample_set="all_samples", phenotype="phenB", leads=2)
    _write_hive_clump_unit(shared, sample_set="other_set", phenotype="phenX", leads=5)
    _write_clump_run_sidecar(
        shared,
        "run-a",
        output_root=str(shared),
        units=_clump_sidecar_units(
            "sample_set_id=all_samples/phenotype_id=phenA/clumps.parquet"
        ),
    )
    _write_clump_run_sidecar(
        shared,
        "run-b",
        output_root=str(shared),
        units=_clump_sidecar_units(
            "sample_set_id=all_samples/phenotype_id=phenB/clumps.parquet"
        ),
    )

    cumulative = LdClumpResults.from_path(str(shared))
    assert len(cumulative.results.list_files()) == 3

    scoped = cumulative.for_run("run-a")
    expected = (
        shared / "sample_set_id=all_samples" / "phenotype_id=phenA" / "clumps.parquet"
    )
    assert scoped.results.list_files() == [str(expected)]
    assert scoped.results.partitions() == [
        {"sample_set_id": "all_samples", "phenotype_id": "phenA"}
    ]
    assert scoped.results.count_rows() == 1
    assert cumulative.for_run("run-b").results.partitions() == [
        {"sample_set_id": "all_samples", "phenotype_id": "phenB"}
    ]


@pytest.mark.parametrize(
    ("case", "units"),
    [
        pytest.param("no-units", [], id="no-units"),
        pytest.param(
            "skipped-unit", [_clump_unit_with_empty_path()], id="skipped-unit"
        ),
        pytest.param(
            "legacy-unit",
            [_clump_unit_without_recorded_path()],
            id="legacy-unit",
        ),
    ],
)
def test_ld_clump_for_run_without_recorded_paths_reads_empty(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    units: list[dict[str, object]],
) -> None:
    """A run that recorded no paths reads as empty, never as the directory.

    The three ways a run can record nothing — an empty ``units`` list (a
    p-value source that discovered no units), a skipped unit (append mode
    found the parquet already there, so the row keeps an empty path), and a
    legacy envelope from before paths were recorded — must all yield a
    schema-correct empty dataset even when another run's parquet sits in the
    same shared directory, and must never discover it by listing.
    """
    shared = tmp_path / f"clumps_{case}"
    _write_clump_leads(shared / "all_samples__other.clumps.parquet", leads=3)
    _write_clump_run_sidecar(
        shared, "recorded-empty", output_root=str(shared), units=units
    )

    with monkeypatch.context() as patch:
        patch.setattr(ResultStorage, "iter_objects", _forbid_listing)
        scoped = LdClumpResults.from_path(str(shared)).for_run("recorded-empty")
        assert scoped.run_id == "recorded-empty"
        assert scoped.results.list_files() == []
        assert scoped.results.partitions() == []
        assert scoped.results.count_rows() == 0
        assert list(scoped.results.to_records()) == []
        assert list(scoped.results.to_result_sets()) == []
        # A filter cannot surface the unrelated unit either.
        still_empty = scoped.results.filter(chroms("chr1"))
        assert still_empty.list_files() == []
        assert still_empty.count_rows() == 0
        # The dataset handoff the dataframe integrations consume is a real,
        # schema-correct, zero-file dataset.
        handoff = scoped.results._empiroar_dataset_handoff_for_integrations()
        assert handoff.dataset.files == []
        assert handoff.dataset.count_rows() == 0
        assert handoff.dataset.to_table().num_rows == 0
        assert handoff.dataset.to_table().schema == LdClumpResults.get_schema()

    # The cumulative directory read still sees the unrelated unit.
    assert LdClumpResults.from_path(str(shared)).results.count_rows() == 3


@pytest.mark.parametrize(
    "streaming",
    [pytest.param(True, id="streaming"), pytest.param(False, id="materialized")],
)
def test_ld_clump_for_run_without_recorded_paths_take_materializes_empty(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """A zero-batch recorded-empty read materializes ``take()`` as empty.

    ``take`` unions one ``ResultSet`` per Arrow batch, and a run that
    recorded no paths produces zero batches in both streaming and
    materialized mode — the union's empty identity is what the read must
    settle into, never a ``TypeError`` and never a fallback that discovers
    the unrelated unit sitting in the same shared directory. The recorded
    empty shape itself is owned by the three-case ``recorded-empty`` matrix
    above; once the file list is empty, ``take()`` does not depend on
    which case produced it, so this test uses the ``units=[]`` sidecar.
    """
    shared = tmp_path / "clumps_take_no_units"
    _write_clump_leads(shared / "all_samples__other.clumps.parquet", leads=3)
    _write_clump_run_sidecar(
        shared, "recorded-empty", output_root=str(shared), units=[]
    )

    with monkeypatch.context() as patch:
        patch.setattr(ResultStorage, "iter_objects", _forbid_listing)
        results = (
            LdClumpResults.from_path(str(shared)).for_run("recorded-empty").results
        )
        assert results.count_rows() == 0
        empty = results.take(streaming=streaming)
        assert isinstance(empty, ResultSet)
        assert len(empty) == 0
        assert empty.count_rows() == 0
        assert list(empty) == []
        assert empty.to_dicts() == []
        # Filtering cannot surface the unrelated unit in either mode.
        filtered = results.filter(chroms("chr1")).take(streaming=streaming)
        assert isinstance(filtered, ResultSet)
        assert len(filtered) == 0
        assert filtered.to_dicts() == []


@pytest.mark.parametrize(
    "streaming",
    [pytest.param(True, id="streaming"), pytest.param(False, id="materialized")],
)
def test_ld_clump_for_run_take_filtered_to_zero_materializes_empty(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    streaming: bool,
) -> None:
    """A recorded nonempty unit filtered to no rows takes as empty too.

    The recorded file is read without discovery, the filter matches none of
    its rows, and the resulting zero-batch read must materialize through
    the same empty identity as a recorded-empty run — a real source that
    yields no batches is not an error.
    """
    shared = tmp_path / "clumps_take_filtered_zero"
    _write_clump_leads(shared / "all_samples__phenA.clumps.parquet", leads=2)
    _write_clump_run_sidecar(
        shared,
        "run-a",
        output_root=str(shared),
        units=_clump_sidecar_units("all_samples__phenA.clumps.parquet"),
    )

    with monkeypatch.context() as patch:
        patch.setattr(ResultStorage, "iter_objects", _forbid_listing)
        results = LdClumpResults.from_path(str(shared)).for_run("run-a").results
        assert results.count_rows() == 2
        empty = results.filter(chroms("chrX")).take(streaming=streaming)
        assert isinstance(empty, ResultSet)
        assert len(empty) == 0
        assert empty.to_dicts() == []


def test_ld_clump_for_run_dedupes_repeated_recorded_paths(
    tmp_path: pathlib.Path,
) -> None:
    """Identical recorded paths collapse to one file, in recorded order.

    No writer records one path twice; the dedupe is insurance so a malformed
    or hand-edited envelope cannot double-read a file.
    """
    shared = tmp_path / "clumps_dedup"
    _write_clump_leads(shared / "all_samples__phenA.clumps.parquet", leads=1)
    _write_clump_leads(shared / "all_samples__phenB.clumps.parquet", leads=2)
    _write_clump_run_sidecar(
        shared,
        "dup-run",
        output_root=str(shared),
        units=_clump_sidecar_units(
            "all_samples__phenA.clumps.parquet",
            "all_samples__phenA.clumps.parquet",
            "all_samples__phenB.clumps.parquet",
        ),
    )

    scoped = LdClumpResults.from_path(str(shared)).for_run("dup-run")
    assert scoped.results.list_files() == [
        str(shared / "all_samples__phenA.clumps.parquet"),
        str(shared / "all_samples__phenB.clumps.parquet"),
    ]
    # The duplicated file is read once, not twice.
    assert scoped.results.count_rows() == 3


def test_ld_clump_for_run_resolves_against_the_recorded_output_root(
    tmp_path: pathlib.Path,
) -> None:
    """The envelope's ``output_root`` — not the opened path — resolves files.

    Opening through a metadata-only alias (say, a mirror holding the run
    sidecars) still scopes the run: recorded paths resolve against the
    persisted root, and the originating metadata accessor survives on the
    scoped reader.
    """
    data_root = tmp_path / "data_root"
    _write_clump_leads(data_root / "all_samples__phenA.clumps.parquet", leads=1)
    alias_root = tmp_path / "meta_alias"
    alias_root.mkdir()
    _write_clump_run_sidecar(
        alias_root,
        "alias-run",
        output_root=str(data_root),
        units=_clump_sidecar_units("all_samples__phenA.clumps.parquet"),
    )

    origin = LdClumpResults.from_path(str(alias_root))
    scoped = origin.for_run("alias-run")
    assert scoped.results.list_files() == [
        str(data_root / "all_samples__phenA.clumps.parquet")
    ]
    assert scoped.results.count_rows() == 1
    # The originating metadata accessor object survives the re-scope, so the
    # alias access path keeps serving metadata.
    assert scoped.metadata is origin.metadata
    assert scoped.metadata.get("alias-run").run_id == "alias-run"


def test_ld_clump_for_run_injected_metadata_accessor_supplies_rescoping(
    tmp_path: pathlib.Path,
) -> None:
    """A custom metadata accessor injected on the origin supplies re-scoping.

    The reader is opened through an alias directory whose own metadata store
    is empty, and a spy accessor serving the envelopes from the data root is
    injected over it. The scoped reader must keep that exact accessor:
    rebuilding one from the location would lose the injected source, and the
    future re-scope would fail on an envelope the rebuilt accessor cannot
    see. ``metadata.get`` runs once per scope.
    """
    data_root = tmp_path / "clumps_injected_data"
    _write_clump_leads(data_root / "all_samples__phenA.clumps.parquet", leads=1)
    _write_clump_leads(data_root / "all_samples__phenB.clumps.parquet", leads=2)
    _write_clump_run_sidecar(
        data_root,
        "run-a",
        output_root=str(data_root),
        units=_clump_sidecar_units("all_samples__phenA.clumps.parquet"),
    )
    _write_clump_run_sidecar(
        data_root,
        "run-b",
        output_root=str(data_root),
        units=_clump_sidecar_units("all_samples__phenB.clumps.parquet"),
    )
    alias_root = tmp_path / "clumps_injected_alias"
    alias_root.mkdir()

    origin = LdClumpResults.from_path(str(alias_root))
    spy = _SpyMetadataAccessor(LdClumpResults.from_path(str(data_root)).metadata)
    origin.metadata = spy

    # The injected accessor supplies the first scope ...
    scoped = origin.for_run("run-a")
    # ... and, retained on the scoped reader, the future re-scope.
    rescoped = scoped.for_run("run-b")
    assert scoped.metadata is spy
    assert rescoped.metadata is spy
    assert rescoped.run_id == "run-b"
    assert rescoped.results.count_rows() == 2
    # Exactly one metadata.get per scope: run-a, then run-b.
    assert spy.get_calls == ["run-a", "run-b"]


def test_ld_clump_for_run_resolves_remote_output_root_prefixes(
    tmp_path: pathlib.Path,
) -> None:
    """Remote envelopes resolve to bucket-qualified filesystem paths.

    No credentials are needed: resolving the recorded paths and building the
    dataset from an explicit file list never touch the store.
    """
    local_root = tmp_path / "clumps_local_sidecar"
    local_root.mkdir()
    _write_clump_run_sidecar(
        local_root,
        "remote-run",
        output_root="gs://bucket/clump-root",
        units=_clump_sidecar_units(
            "sample_set_id=all_samples/phenotype_id=phenA/clumps.parquet"
        ),
    )
    _write_clump_run_sidecar(
        local_root,
        "remote-empty",
        output_root="gs://bucket/clump-root",
        units=[],
    )

    scoped = LdClumpResults.from_path(str(local_root)).for_run("remote-run")
    assert scoped.results.list_files() == [
        "bucket/clump-root/sample_set_id=all_samples/phenotype_id=phenA/clumps.parquet"
    ]
    assert scoped.results.partitions() == [
        {"sample_set_id": "all_samples", "phenotype_id": "phenA"}
    ]

    empty = LdClumpResults.from_path(str(local_root)).for_run("remote-empty")
    assert empty.results.list_files() == []
    assert empty.results.count_rows() == 0


def test_ld_clump_from_run_delegates_to_metadata(
    tmp_path: pathlib.Path,
) -> None:
    """``from_run`` adds only the handle's identity, run id, and output path.

    The recorded paths come from the run's metadata envelope — the handle's
    summary is never consulted (the namespace below deliberately carries no
    ``summary`` attribute).
    """
    shared = tmp_path / "clumps_delegation"
    _write_clump_leads(shared / "all_samples__phenA.clumps.parquet", leads=1)
    _write_clump_run_sidecar(
        shared,
        "run-a",
        output_root=str(shared),
        units=_clump_sidecar_units("all_samples__phenA.clumps.parquet"),
    )

    handle = SimpleNamespace(
        tool=LdClumpConfig.tool(), run_id="run-a", output_path=str(shared)
    )
    reader = LdClumpResults.from_run(handle)
    assert reader.run_id == "run-a"
    assert reader.results.list_files() == [
        str(shared / "all_samples__phenA.clumps.parquet")
    ]
    # Delegating through from_path lands on the same scoped read.
    assert (
        LdClumpResults.from_path(str(shared)).for_run("run-a").results.list_files()
        == reader.results.list_files()
    )

    # Wrong-tool validation still precedes everything else.
    with pytest.raises(TypeError, match="from_run expects a run of tool 'ld-clump'"):
        LdClumpResults.from_run(
            SimpleNamespace(
                tool=LdConfig.tool(), run_id="run-a", output_path=str(shared)
            )
        )

    # A run id with no envelope is a missing-metadata error, not a directory
    # read.
    with pytest.raises(FileNotFoundError):
        LdClumpResults.from_path(str(shared)).for_run("no-such-run")


# --- Prune partition records: cumulative listing and metadata-only scoping ----


def _write_prune_member(
    root: pathlib.Path, sample_set: str, chrom: str, name: str
) -> None:
    """Write one prune partition member file into a Hive-style tree."""
    partition = root / f"sample_set_id={sample_set}" / f"chrom={chrom}"
    partition.mkdir(parents=True, exist_ok=True)
    (partition / name).write_text("member", encoding="utf-8")


def _prune_member_path(
    root: pathlib.Path, sample_set: str, chrom: str, name: str
) -> str:
    """The PyArrow filesystem path of one member under a local root."""
    return str(root / f"sample_set_id={sample_set}" / f"chrom={chrom}" / name)


def _prune_receipts(sample_set: str, chrom: str) -> tuple[str, str, str]:
    """Base (unnumbered) output-relative receipts for one partition."""
    return (
        f"sample_set_id={sample_set}/chrom={chrom}/prune.in",
        f"sample_set_id={sample_set}/chrom={chrom}/prune.out",
        f"sample_set_id={sample_set}/chrom={chrom}/clusters.tsv",
    )


def _prune_chrom_stats(
    receipts: tuple[str, str, str] | None = None,
) -> dict[str, object]:
    """One chromosome stats mapping, optionally carrying write receipts.

    Without ``receipts`` the row predates the write-receipt fields (the
    native serde defaults surface empty paths); with them the three paths are
    set exactly as a run's envelope recorded them — including partially, for
    the partial-triple rejection.
    """
    stats: dict[str, object] = json.loads(_PRUNE_SUMMARY_JSON)[0]["per_chromosome"][0][
        1
    ]
    if receipts is not None:
        stats["prune_in_path"], stats["prune_out_path"], stats["clusters_path"] = (
            receipts
        )
    return stats


def _prune_sample_set(
    sample_set_id: str, per_chromosome: list[tuple[str, dict[str, object]]]
) -> dict[str, object]:
    """A sidecar ``analysis_specific.sample_sets`` entry."""
    sample_set = json.loads(_PRUNE_SUMMARY_JSON)[0]
    sample_set["sample_set_id"] = sample_set_id
    sample_set["per_chromosome"] = [[chrom, stats] for chrom, stats in per_chromosome]
    return sample_set


def _write_prune_run_sidecar(
    root: pathlib.Path,
    run_id: str,
    *,
    output_root: str,
    sample_sets: list[dict[str, object]],
) -> None:
    """Write one ``ld_prune_run__{run_id}.jsonl`` envelope under ``root``."""
    _write_sidecar(
        root,
        "ld_prune_run",
        _envelope(
            analysis_type="ld-prune",
            run_id=run_id,
            output_root=output_root,
            analysis_specific={
                "inputs": {
                    "genetic_data_path": "/g.roar",
                    "output_dir": output_root,
                },
                "parameters": {
                    "r2_threshold": 0.1,
                    "window_kb": 1000,
                    "window_variants": 100,
                    "prune_mode": "parallel",
                    "dense_fast_path": "auto",
                    "pack_mode": "all",
                    "r2_bound_skip": "exact",
                    "num_threads": 2,
                },
                "sample_sets": sample_sets,
            },
        ),
    )


def test_ld_prune_partitions_groups_base_and_numeric_parts(
    tmp_path: pathlib.Path,
) -> None:
    """Complete triples from the directory: base first, numeric parts ascending.

    Sample set and chromosome ids sort lexicographically (``a`` before
    ``b``, ``chr1`` before ``chr10`` before ``chr2``) while part suffixes
    sort numerically (``part-2`` before ``part-10``, which lexicographic
    order would reverse). Parts never cross-pair: every record carries the
    three paths of exactly its own part, verbatim.
    """
    root = tmp_path / "prune"
    for name in ("prune.in", "prune.out", "clusters.tsv"):
        _write_prune_member(root, "a", "chr1", name)
        _write_prune_member(root, "a", "chr10", name)
        _write_prune_member(root, "a", "chr2", name)
        _write_prune_member(root, "b", "chr1", name)
    for part in ("part-1", "part-2", "part-10"):
        for name in ("prune.in", "prune.out", "clusters.tsv"):
            _write_prune_member(root, "a", "chr1", f"{name}.{part}")
    # Unrelated content never becomes a record: the claim marker, notes, an
    # unrecognized member name, and the metadata sidecar.
    _write_prune_member(root, "a", "chr2", ".claim")
    _write_prune_member(root, "a", "chr2", "notes.txt")
    _write_prune_member(root, "b", "chr1", "unrelated.parquet")
    (root / "metadata").mkdir()
    (root / "metadata" / "ld_prune_run__x.jsonl").write_text("{}", encoding="utf-8")

    def record(sample_set: str, chrom: str, name: str) -> LdPrunePartition:
        return LdPrunePartition(
            sample_set,
            chrom,
            _prune_member_path(root, sample_set, chrom, f"prune.in{name}"),
            _prune_member_path(root, sample_set, chrom, f"prune.out{name}"),
            _prune_member_path(root, sample_set, chrom, f"clusters.tsv{name}"),
        )

    assert LdPruneResults.from_path(str(root)).partitions() == [
        record("a", "chr1", ""),
        record("a", "chr1", ".part-1"),
        record("a", "chr1", ".part-2"),
        record("a", "chr1", ".part-10"),
        record("a", "chr10", ""),
        record("a", "chr2", ""),
        record("b", "chr1", ""),
    ]


def test_ld_prune_partitions_rejects_incomplete_filesets(
    tmp_path: pathlib.Path,
) -> None:
    """A recognized file set missing a companion fails naming what is absent.

    ``prune.in.part-2`` and ``prune.out.part-2`` without ``clusters.tsv``
    would silently lose a run's cluster output, so the partition, the part,
    and the missing name are all in the error.
    """
    root = tmp_path / "prune"
    _write_prune_member(root, "all_samples", "chr1", "prune.in.part-2")
    _write_prune_member(root, "all_samples", "chr1", "prune.out.part-2")

    with pytest.raises(ValueError, match="part-2") as err:
        LdPruneResults.from_path(str(root)).partitions()
    assert "clusters.tsv" in str(err.value)
    assert "sample_set_id=all_samples/chrom=chr1" in str(err.value)


def test_ld_prune_partitions_rejects_malformed_part_names(
    tmp_path: pathlib.Path,
) -> None:
    """A base name followed by ``.part-`` and non-digits is malformed, not ignored.

    ``prune.in.part-x`` and ``prune.in.part-`` look like attempts at part
    members; ignoring them could hide a truncated write, so they fail loudly
    while genuinely unrelated names (``prune.inx``) stay ignored.
    """
    for bad in ("prune.in.part-x", "prune.in.part-"):
        root = tmp_path / f"prune_{bad.replace('.', '_')}"
        for name in ("prune.in", "prune.out", "clusters.tsv"):
            _write_prune_member(root, "all_samples", "chr1", name)
        _write_prune_member(root, "all_samples", "chr1", bad)
        with pytest.raises(ValueError, match="malformed"):
            LdPruneResults.from_path(str(root)).partitions()

    unrelated = tmp_path / "prune_unrelated_names"
    for name in ("prune.in", "prune.out", "clusters.tsv"):
        _write_prune_member(unrelated, "all_samples", "chr1", name)
    _write_prune_member(unrelated, "all_samples", "chr1", "prune.inx")
    _write_prune_member(unrelated, "all_samples", "chr1", "prune.in.claims")
    assert [
        (p.sample_set_id, p.chrom)
        for p in LdPruneResults.from_path(str(unrelated)).partitions()
    ] == [("all_samples", "chr1")]


def test_ld_prune_partitions_rejects_duplicate_part_members(
    tmp_path: pathlib.Path,
) -> None:
    """Two spellings of one part index are one duplicate member, not a pair.

    ``part-1`` and ``part-01`` both parse to part 1: silently overwriting
    the first would hide which file the run actually wrote.
    """
    root = tmp_path / "prune"
    for name in ("prune.in", "prune.out", "clusters.tsv"):
        _write_prune_member(root, "all_samples", "chr1", name)
    for name in (
        "prune.in.part-1",
        "prune.in.part-01",
        "prune.out.part-1",
        "clusters.tsv.part-1",
    ):
        _write_prune_member(root, "all_samples", "chr1", name)

    with pytest.raises(ValueError, match="duplicate"):
        LdPruneResults.from_path(str(root)).partitions()


def test_ld_prune_partitions_ignores_claim_only_directories_and_empty_roots(
    tmp_path: pathlib.Path,
) -> None:
    """A partition dir holding only a claim marker records nothing; neither
    does an existing empty output root (an empty listing, not an error)."""
    claimed = tmp_path / "prune_claimed"
    _write_prune_member(claimed, "all_samples", "chr1", ".claim")
    assert LdPruneResults.from_path(str(claimed)).partitions() == []

    empty = tmp_path / "prune_empty"
    empty.mkdir()
    assert LdPruneResults.from_path(str(empty)).partitions() == []


def test_ld_prune_partitions_on_a_fake_remote_storage_yields_bucket_qualified_paths() -> (
    None
):
    """The cumulative reader lists a fake remote without cloud credentials.

    A MemoryStore swapped over the s3 construction carries the real listing
    semantics (bucket-excluded, prefix-inclusive keys), so the records come
    back as bucket-qualified PyArrow paths — the same shape a real s3 output
    directory produces.
    """
    store = MemoryStore()
    for name in ("prune.in", "prune.out", "clusters.tsv"):
        store.put(f"out/prune/sample_set_id=a/chrom=1/{name}", b"member")
    storage = dataclasses.replace(
        ResultStorage.from_s3(bucket="bkt", root_prefix="out/prune"), _store=store
    )
    location = ResultLocation(
        "s3://bkt/out/prune",
        storage,
        ipc_bytes_to_schema(_ext.ld_pairs_schema_ipc()),
    )

    assert LdPruneResults(location).partitions() == [
        LdPrunePartition(
            "a",
            "1",
            "bkt/out/prune/sample_set_id=a/chrom=1/prune.in",
            "bkt/out/prune/sample_set_id=a/chrom=1/prune.out",
            "bkt/out/prune/sample_set_id=a/chrom=1/clusters.tsv",
        )
    ]


def test_ld_prune_for_run_returns_only_the_recorded_triples(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """``for_run`` resolves exactly the triples one run's envelope recorded.

    Two runs share one output directory with disjoint chromosome receipts:
    the scoped reader returns only its own run's files, in recorded order,
    and never enumerates the store — the recorded paths are authoritative.
    """
    shared = tmp_path / "prune_shared"
    for chrom in ("chr1", "chr2"):
        for name in ("prune.in", "prune.out", "clusters.tsv"):
            _write_prune_member(shared, "all_samples", chrom, name)
    _write_prune_run_sidecar(
        shared,
        "run-a",
        output_root=str(shared),
        sample_sets=[
            _prune_sample_set(
                "all_samples",
                [
                    (
                        "chr1",
                        _prune_chrom_stats(_prune_receipts("all_samples", "chr1")),
                    )
                ],
            )
        ],
    )
    _write_prune_run_sidecar(
        shared,
        "run-b",
        output_root=str(shared),
        sample_sets=[
            _prune_sample_set(
                "all_samples",
                [
                    (
                        "chr2",
                        _prune_chrom_stats(_prune_receipts("all_samples", "chr2")),
                    )
                ],
            )
        ],
    )

    with monkeypatch.context() as patch:
        patch.setattr(ResultStorage, "iter_objects", _forbid_listing)
        scoped = LdPruneResults.from_path(str(shared)).for_run("run-a")
        assert scoped.run_id == "run-a"
        assert scoped.partitions() == [
            LdPrunePartition(
                "all_samples",
                "chr1",
                _prune_member_path(shared, "all_samples", "chr1", "prune.in"),
                _prune_member_path(shared, "all_samples", "chr1", "prune.out"),
                _prune_member_path(shared, "all_samples", "chr1", "clusters.tsv"),
            )
        ]
        # The scoped reader's storage reflects the recorded root: local
        # filesystem, no scheme prefix.
        assert isinstance(scoped.filesystem, pyarrow.fs.LocalFileSystem)
        assert scoped.uri_prefix is None
        # A scoped reader re-scopes afresh from metadata to the other run.
        rescoped = scoped.for_run("run-b")
        assert rescoped.partitions() == [
            LdPrunePartition(
                "all_samples",
                "chr2",
                _prune_member_path(shared, "all_samples", "chr2", "prune.in"),
                _prune_member_path(shared, "all_samples", "chr2", "prune.out"),
                _prune_member_path(shared, "all_samples", "chr2", "clusters.tsv"),
            )
        ]

    # The cumulative listing still sees both runs' partitions, and the
    # reader this scope came from is unmutated.
    assert [p.chrom for p in LdPruneResults.from_path(str(shared)).partitions()] == [
        "chr1",
        "chr2",
    ]


def test_ld_prune_for_run_retains_the_originating_metadata_accessor(
    tmp_path: pathlib.Path,
) -> None:
    """The scoped prune reader carries the originating accessor object.

    Like the clump reader, scoping must not rebuild an equivalent-by-path
    accessor: the originating object survives onto the scoped reader and
    across repeated re-scopes, so custom or injected metadata sources keep
    supplying records.
    """
    shared = tmp_path / "prune_accessor_retained"
    for chrom in ("chr1", "chr2"):
        for name in ("prune.in", "prune.out", "clusters.tsv"):
            _write_prune_member(shared, "all_samples", chrom, name)
    for run_id, chrom in (("run-a", "chr1"), ("run-b", "chr2")):
        _write_prune_run_sidecar(
            shared,
            run_id,
            output_root=str(shared),
            sample_sets=[
                _prune_sample_set(
                    "all_samples",
                    [
                        (
                            chrom,
                            _prune_chrom_stats(_prune_receipts("all_samples", chrom)),
                        )
                    ],
                )
            ],
        )

    cumulative = LdPruneResults.from_path(str(shared))
    scoped = cumulative.for_run("run-a")
    assert scoped.metadata is cumulative.metadata
    rescoped = scoped.for_run("run-b")
    assert rescoped.metadata is cumulative.metadata
    # The retained accessor still serves the fresh record for the new scope.
    assert rescoped.metadata.get("run-b").run_id == "run-b"


@pytest.mark.parametrize(
    ("case", "sample_sets"),
    [
        pytest.param("no-sample-sets", [], id="no-sample-sets"),
        pytest.param(
            "legacy-rows",
            [_prune_sample_set("all_samples", [("chr1", _prune_chrom_stats())])],
            id="legacy-rows",
        ),
        pytest.param(
            "all-empty-rows",
            [
                _prune_sample_set(
                    "all_samples", [("chr1", _prune_chrom_stats(("", "", "")))]
                )
            ],
            id="all-empty-rows",
        ),
    ],
)
def test_ld_prune_for_run_without_recorded_triples_reads_empty(
    tmp_path: pathlib.Path,
    monkeypatch: pytest.MonkeyPatch,
    case: str,
    sample_sets: list[dict[str, object]],
) -> None:
    """A run that recorded no triples reads empty, never as the directory.

    The three ways a run can record nothing — no sample sets, envelopes
    from before receipts existed, and write-time-skipped chromosomes whose
    rows stay empty — all yield ``[]`` even when another run's complete
    triple sits in the same shared directory, and never discover it by
    listing.
    """
    shared = tmp_path / f"prune_{case}"
    for name in ("prune.in", "prune.out", "clusters.tsv"):
        _write_prune_member(shared, "all_samples", "chr1", name)
    _write_prune_run_sidecar(
        shared,
        "recorded-empty",
        output_root=str(shared),
        sample_sets=sample_sets,
    )

    with monkeypatch.context() as patch:
        patch.setattr(ResultStorage, "iter_objects", _forbid_listing)
        scoped = LdPruneResults.from_path(str(shared)).for_run("recorded-empty")
        assert scoped.run_id == "recorded-empty"
        assert scoped.partitions() == []

    # The cumulative directory read still sees the unrelated triple.
    assert [p.chrom for p in LdPruneResults.from_path(str(shared)).partitions()] == [
        "chr1"
    ]


def test_ld_prune_for_run_rejects_partial_recorded_triples(
    tmp_path: pathlib.Path,
) -> None:
    """A partially populated triple names the run, sample set, chromosome,
    and the members it is missing — a partial claim is never a record."""
    shared = tmp_path / "prune_partial"
    _write_prune_run_sidecar(
        shared,
        "partial-run",
        output_root=str(shared),
        sample_sets=[
            _prune_sample_set(
                "all_samples",
                [
                    (
                        "chr1",
                        _prune_chrom_stats(
                            (
                                "sample_set_id=all_samples/chrom=chr1/prune.in",
                                "",
                                "sample_set_id=all_samples/chrom=chr1/clusters.tsv",
                            )
                        ),
                    )
                ],
            )
        ],
    )

    with pytest.raises(ValueError) as err:
        LdPruneResults.from_path(str(shared)).for_run("partial-run")
    message = str(err.value)
    assert "partial-run" in message
    assert "all_samples" in message
    assert "chr1" in message
    assert "prune.out" in message


def test_ld_prune_for_run_resolves_a_recorded_remote_root_without_io(
    tmp_path: pathlib.Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A recorded s3 root resolves to bucket-qualified paths, without I/O.

    Resolving the recorded paths and building the records never touch the
    store, and the scoped reader's own storage reflects the recorded root
    rather than the local path the reader was opened through.
    """
    local = tmp_path / "prune_remote_sidecar"
    local.mkdir()
    _write_prune_run_sidecar(
        local,
        "remote-run",
        output_root="s3://bkt/out/prune",
        sample_sets=[
            _prune_sample_set(
                "all_samples",
                [
                    (
                        "chr1",
                        _prune_chrom_stats(
                            (
                                "sample_set_id=all_samples/chrom=chr1/prune.in.part-3",
                                "sample_set_id=all_samples/chrom=chr1/prune.out.part-3",
                                "sample_set_id=all_samples/chrom=chr1/clusters.tsv.part-3",
                            )
                        ),
                    )
                ],
            )
        ],
    )

    with monkeypatch.context() as patch:
        patch.setattr(ResultStorage, "iter_objects", _forbid_listing)
        origin = LdPruneResults.from_path(str(local))
        scoped = origin.for_run("remote-run")
        assert scoped.partitions() == [
            LdPrunePartition(
                "all_samples",
                "chr1",
                "bkt/out/prune/sample_set_id=all_samples/chrom=chr1/prune.in.part-3",
                "bkt/out/prune/sample_set_id=all_samples/chrom=chr1/prune.out.part-3",
                "bkt/out/prune/sample_set_id=all_samples/chrom=chr1/clusters.tsv.part-3",
            )
        ]
        # The recorded root — not the local sidecar path — is what the
        # scoped reader's storage is rooted at.
        assert origin.uri_prefix is None
        assert scoped.uri_prefix == "s3://"


def test_ld_prune_for_run_missing_recorded_local_root_raises_file_not_found(
    tmp_path: pathlib.Path,
) -> None:
    """A recorded local root that is gone is a clear absence, not an obstore
    construction error naming neither the run nor the root."""
    shared = tmp_path / "prune_gone_root"
    shared.mkdir()
    _write_prune_run_sidecar(
        shared,
        "gone-run",
        output_root=str(tmp_path / "gone_root"),
        sample_sets=[
            _prune_sample_set(
                "all_samples",
                [
                    (
                        "chr1",
                        _prune_chrom_stats(_prune_receipts("all_samples", "chr1")),
                    )
                ],
            )
        ],
    )

    with pytest.raises(FileNotFoundError, match="gone_root"):
        LdPruneResults.from_path(str(shared)).for_run("gone-run")


def test_ld_clump_for_run_missing_recorded_local_root_raises_file_not_found(
    tmp_path: pathlib.Path,
) -> None:
    """The clump scoped reader shares the same clear absence error.

    Both run-scoped readers resolve recorded paths through one shared
    helper, so a vanished local output root reads the same for clump and
    prune alike.
    """
    shared = tmp_path / "clumps_gone_root"
    shared.mkdir()
    _write_clump_run_sidecar(
        shared,
        "gone-run",
        output_root=str(tmp_path / "gone_root"),
        units=_clump_sidecar_units("all_samples__phenA.clumps.parquet"),
    )

    with pytest.raises(FileNotFoundError, match="gone_root"):
        LdClumpResults.from_path(str(shared)).for_run("gone-run")


def test_ld_prune_for_run_recorded_local_file_root_raises_file_not_found(
    tmp_path: pathlib.Path,
) -> None:
    """A recorded local root that is a regular file is an absence, not a root.

    The recorded root must be a directory to resolve the recorded
    output-relative receipts against: a path occupied by a regular file
    cannot hold the recorded sample-set tree, so the scoped read is refused
    with the same clear error a vanished root gets instead of resolving
    receipts against a file.
    """
    occupied = tmp_path / "occupied_root"
    occupied.write_text("a regular file, not a directory")
    shared = tmp_path / "prune_file_root"
    shared.mkdir()
    _write_prune_run_sidecar(
        shared,
        "file-run",
        output_root=str(occupied),
        sample_sets=[
            _prune_sample_set(
                "all_samples",
                [
                    (
                        "chr1",
                        _prune_chrom_stats(_prune_receipts("all_samples", "chr1")),
                    )
                ],
            )
        ],
    )

    with pytest.raises(FileNotFoundError, match="occupied_root"):
        LdPruneResults.from_path(str(shared)).for_run("file-run")


def test_ld_prune_from_path_missing_local_root_keeps_its_construction_error(
    tmp_path: pathlib.Path,
) -> None:
    """The cumulative reader's missing-root contract is unchanged.

    Only the run-scoped reads translate a vanished local root: a cumulative
    ``from_path`` still surfaces obstore's construction error, exactly as it
    did before the scoped readers existed.
    """
    from obstore.exceptions import GenericError

    with pytest.raises(GenericError):
        LdPruneResults.from_path(str(tmp_path / "missing_prune_root"))


def test_ld_prune_from_run_delegates_to_metadata_and_rejects_unknown_runs(
    tmp_path: pathlib.Path,
) -> None:
    """``from_run`` adds only the handle's identity, run id, and output path.

    The recorded triples come from the run's metadata envelope; a wrong tool
    is rejected before anything is opened, and an unknown run id is a
    missing-metadata error rather than a directory read.
    """
    shared = tmp_path / "prune_delegation"
    for name in ("prune.in", "prune.out", "clusters.tsv"):
        _write_prune_member(shared, "all_samples", "chr1", name)
    _write_prune_run_sidecar(
        shared,
        "run-a",
        output_root=str(shared),
        sample_sets=[
            _prune_sample_set(
                "all_samples",
                [
                    (
                        "chr1",
                        _prune_chrom_stats(_prune_receipts("all_samples", "chr1")),
                    )
                ],
            )
        ],
    )

    handle = SimpleNamespace(
        tool=LdPruneConfig.tool(), run_id="run-a", output_path=str(shared)
    )
    reader = LdPruneResults.from_run(handle)
    assert reader.run_id == "run-a"
    delegated = LdPruneResults.from_path(str(shared)).for_run("run-a").partitions()
    assert reader.partitions() == delegated

    with pytest.raises(TypeError, match="from_run expects a run of tool 'ld-prune'"):
        LdPruneResults.from_run(
            SimpleNamespace(
                tool=LdClumpConfig.tool(), run_id="run-a", output_path=str(shared)
            )
        )

    with pytest.raises(FileNotFoundError):
        LdPruneResults.from_run(
            SimpleNamespace(
                tool=LdPruneConfig.tool(), run_id="no-such-run", output_path=str(shared)
            )
        )


def test_ld_readers_reject_a_wrong_tool_handle(tmp_path: pathlib.Path) -> None:
    """Cross-reading a clump handle as pairs fails closed by tool name.

    This is the only pin of `LdPairsResults.from_run` wrong-tool rejection
    (`test_convert_run_handle.py` deliberately leaves it out of its reader
    matrix and points here). The identity arm of `_require_run_tool` fires
    before any reader opens, so the handle never touches an engine run: the
    same SimpleNamespace pattern as the prune delegation test stands in for a
    native handle whose tool names another reader.
    """
    with pytest.raises(TypeError, match="from_run expects a run of tool 'ld'"):
        LdPairsResults.from_run(
            SimpleNamespace(
                tool=LdClumpConfig.tool(), run_id="run-a", output_path=str(tmp_path)
            )
        )


def test_ld_pairs_results_to_pandas(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("pandas")
    pairs_path = tmp_path / "pairs.parquet"
    _write_pairs_parquet(pairs_path, with_dprime=True)
    results = LdPairsResults.from_path(str(pairs_path))
    df = results.results.to_pandas()
    # The loader uses the superset reader schema (so one loader covers classic,
    # dprime, extended, and index-mode outputs); a classic file surfaces the
    # extended columns as nulls.
    assert list(df.columns) == [
        "variant1",
        "variant2",
        "r2",
        "dprime",
        "r_signed",
        "dprime_signed",
        "phase",
        "aaf1",
        "aaf2",
        "index_variant",
        "neighbor_variant",
    ]
    assert len(df) == 2
    assert df["r_signed"].isna().all()
    assert df["phase"].isna().all()


def test_ld_clump_results_to_polars(tmp_path: pathlib.Path) -> None:
    pytest.importorskip("polars")
    clump_dir = tmp_path / "clumps"
    _write_clumps_dir(clump_dir)
    results = LdClumpResults.from_path(str(clump_dir))
    df = results.results.to_polars(lazy=False)
    assert df.height == 1
    assert "lead_variant_id" in df.columns


# --- End-to-end engine run (drift guard against Rust serde output) -----------


@pytest.fixture(scope="module")
def mini_roar(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Convert the mini PLINK triplet to a roar dataset for LD engine runs."""
    from empiroar.core import ConvertConfig

    work = tmp_path_factory.mktemp("ld_mini")
    plink_dir = work / "plink"
    bed, bim, fam = write_mini_plink(plink_dir)
    roar = work / "mini.roar"
    ConvertConfig(
        str(roar) + "/",
        bed=str(bed),
        bim=str(bim),
        fam=str(fam),
        write_mode="overwrite",
        threads=1,
    ).run()
    return str(roar)


def test_run_ld_end_to_end_summary_aligns_with_the_value_type(
    mini_roar: str, tmp_path: pathlib.Path
) -> None:
    pairs_path = tmp_path / "pairs.parquet"
    handle = LdConfig(
        mini_roar,
        str(pairs_path),
        r2=0.0,
        window_kb=100_000,
        threads=1,
        run_id="ld-python-annotated",
    ).run()
    summary = _recorded_report_summary(handle)
    assert isinstance(summary, LdReportSummary)
    assert handle.run_id == "ld-python-annotated"
    recorded = LdPairsResults.from_path(str(pairs_path)).metadata.get(handle.run_id)
    assert recorded.run_id == handle.run_id
    # A renamed/removed Rust field fails the native value-type conversion.
    assert summary.package_version
    # Variant accounting invariants: input decomposes into survivors plus QC
    # drops, and every emitted pair contributes at most two distinct endpoints.
    assert summary.total_input == summary.total_qc_pass + summary.total_dropped_qc
    assert summary.total_unique_variants <= summary.total_qc_pass
    assert summary.total_unique_variants <= 2 * summary.total_pairs
    for chrom_stats in summary.per_chromosome:
        assert isinstance(chrom_stats, LdChromosomeStats)
        assert chrom_stats.input == chrom_stats.qc_pass + chrom_stats.dropped_qc
        assert chrom_stats.unique_variants <= chrom_stats.qc_pass
        assert chrom_stats.unique_variants <= 2 * chrom_stats.pairs_emitted

    # The pairs parquet is loadable through the results API. from_run's native
    # handle surface has its own tests above; this one guards the typed run /
    # value-type pair, so the tail reads by path.
    results = LdPairsResults.from_path(str(pairs_path))
    assert results.results.count_rows() >= 0


def _pair_set(pairs_path: pathlib.Path) -> set[tuple[str, str]]:
    table = pq.read_table(pairs_path, columns=["variant1", "variant2"])
    return set(
        zip(
            table.column("variant1").to_pylist(),
            table.column("variant2").to_pylist(),
            strict=True,
        )
    )


def _write_bed(bed_path: pathlib.Path, variants: list[list[int]]) -> None:
    """Write a SNP-major PLINK .bed from per-variant ALT dosages (0/1/2)."""
    magic = bytes([0x6C, 0x1B, 0x01])
    # 2 -> hom A1/ALT (0b00), 1 -> het (0b10), 0 -> hom A2/REF (0b11).
    code = {2: 0b00, 1: 0b10, 0: 0b11}
    body = bytearray()
    for dosages in variants:
        for i in range(0, len(dosages), 4):
            packed = 0
            for j, d in enumerate(dosages[i : i + 4]):
                packed |= code[d] << (2 * j)
            body.append(packed)
    bed_path.write_bytes(magic + bytes(body))


@pytest.fixture(scope="module")
def ld_pairs_roar(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Roar dataset with enough samples/correlation to emit real LD pairs.

    The 2-sample ``mini_roar`` fixture is too small to survive QC and produce
    pairs, so index-variant parity checks need a slightly richer input. Three
    chr1 variants (all MAF 0.5, perfectly correlated) guarantee an all-by-all
    triangle of pairs to compare the index-mode subset against.
    """
    from empiroar.core import ConvertConfig

    work = tmp_path_factory.mktemp("ld_pairs")
    plink_dir = work / "plink"
    plink_dir.mkdir(parents=True, exist_ok=True)

    positions = (1000, 1100, 1200)
    bim_lines = [f"1\tchr1:{pos}:A:T\t0\t{pos}\tA\tT" for pos in positions]
    (plink_dir / "pairs.bim").write_text("\n".join(bim_lines) + "\n")

    n_samples = 8
    fam_lines = [f"FAM1\tIND{i}\t0\t0\t1\t-9" for i in range(n_samples)]
    (plink_dir / "pairs.fam").write_text("\n".join(fam_lines) + "\n")

    dosages = [0, 1, 2, 1, 0, 1, 2, 1]
    _write_bed(plink_dir / "pairs.bed", [dosages, dosages, dosages])

    roar = work / "pairs.roar"
    ConvertConfig(
        str(roar) + "/",
        bed=str(plink_dir / "pairs.bed"),
        bim=str(plink_dir / "pairs.bim"),
        fam=str(plink_dir / "pairs.fam"),
        write_mode="overwrite",
        threads=1,
    ).run()
    return str(roar)


def test_run_ld_index_variant_mode_end_to_end(
    ld_pairs_roar: str, tmp_path: pathlib.Path
) -> None:
    """Index-variant mode is reachable from Python and matches the all-by-all subset.

    Exercises the ``index_variants`` kwarg end-to-end (pyo3 config -> bridge ->
    engine -> serde summary) and guards the exposure: the emitted pairs must be
    exactly the all-by-all pairs that touch the requested index variant, and the
    summary must report the match counts.
    """
    index = "chr1:1000:A:T"

    all_pairs_path = tmp_path / "all.parquet"
    LdConfig(
        ld_pairs_roar,
        str(all_pairs_path),
        r2=0.0,
        window_kb=100_000,
        threads=1,
    ).run()
    expected = {p for p in _pair_set(all_pairs_path) if index in p}
    assert expected, "fixture must produce at least one pair touching the index"

    index_pairs_path = tmp_path / "index.parquet"
    handle = LdConfig(
        ld_pairs_roar,
        str(index_pairs_path),
        r2=0.0,
        window_kb=100_000,
        index_variant=[index],
        threads=1,
    ).run()

    summary = _recorded_report_summary(handle)
    assert summary.index_variants_requested == 1
    assert summary.index_variants_matched == 1
    assert summary.index_variants_missing == []

    emitted = _pair_set(index_pairs_path)
    assert emitted == expected
    # No neighbor-vs-neighbor pairs leak through in index mode.
    assert all(index in pair for pair in emitted)


def test_run_ld_all_by_all_end_to_end(
    ld_pairs_roar: str, tmp_path: pathlib.Path
) -> None:
    """all_by_all=True runs end to end through Python (double-emit regression).

    If the constructor stored r2=0.0 alongside all_by_all, the run would
    reject the conflicting flags instead of emitting the full triangle.
    """
    pairs_path = tmp_path / "all_by_all.parquet"
    handle = LdConfig(
        ld_pairs_roar,
        str(pairs_path),
        all_by_all=True,
        window_kb=100_000,
        threads=1,
    ).run()
    assert isinstance(_recorded_report_summary(handle), LdReportSummary)
    # The fixture's three variants are all in-window, so all-by-all emits the
    # full C(3,2)=3 triangle.
    assert _pair_set(pairs_path)


def test_run_ld_variant_set_all_by_all_end_to_end(
    ld_pairs_roar: str, tmp_path: pathlib.Path
) -> None:
    """variant_set with no index emits LD strictly among the set members."""
    set_ids = ["chr1:1000:A:T", "chr1:1200:A:T"]
    pairs_path = tmp_path / "set.parquet"
    handle = LdConfig(
        ld_pairs_roar,
        str(pairs_path),
        all_by_all=True,
        variant_set=set_ids,
        threads=1,
    ).run()
    emitted = _pair_set(pairs_path)
    # Exactly the one within-set pair; the middle variant (1100) is excluded.
    assert emitted == {("chr1:1000:A:T", "chr1:1200:A:T")}
    # Both set members resident and matched; none missing.
    summary = _recorded_report_summary(handle)
    assert summary.index_variants_matched == 2
    assert summary.index_variants_missing == []


def test_run_ld_variant_set_index_vs_set_end_to_end(
    ld_pairs_roar: str, tmp_path: pathlib.Path
) -> None:
    """index_variant + variant_set emits only anchor-vs-set pairs."""
    pairs_path = tmp_path / "index_set.parquet"
    LdConfig(
        ld_pairs_roar,
        str(pairs_path),
        all_by_all=True,
        index_variant=["chr1:1000:A:T"],
        variant_set=["chr1:1100:A:T", "chr1:1200:A:T"],
        threads=1,
    ).run()
    emitted = _pair_set(pairs_path)
    # Anchor 1000 vs each of {1100, 1200}; the set-vs-set pair (1100,1200) is
    # excluded.
    assert emitted == {
        ("chr1:1000:A:T", "chr1:1100:A:T"),
        ("chr1:1000:A:T", "chr1:1200:A:T"),
    }
    assert ("chr1:1100:A:T", "chr1:1200:A:T") not in emitted


def test_run_ld_variant_set_r2_gate_composes_end_to_end(
    ld_pairs_roar: str, tmp_path: pathlib.Path
) -> None:
    """A named set honors an r2 gate instead of requiring all_by_all.

    The fixture's variants are perfectly correlated (r2=1). A gate at 0.5 keeps
    the within-set pair (r2 >= 0.5), proving the r² gate composes with the set
    restriction without all_by_all. Rust-side r2/D' filtering parity (a
    threshold that actually removes some pairs) is covered by the engine tests.
    """
    pairs_path = tmp_path / "set_gated.parquet"
    handle = LdConfig(
        ld_pairs_roar,
        str(pairs_path),
        r2=0.5,
        variant_set=["chr1:1000:A:T", "chr1:1200:A:T"],
        threads=1,
    ).run()
    # No all_by_all, yet the gate admits the perfect within-set pair.
    assert _recorded_report_summary(handle).window_r2 == pytest.approx(0.5)
    assert _pair_set(pairs_path) == {("chr1:1000:A:T", "chr1:1200:A:T")}


def test_run_ld_variant_set_missing_member_reported_end_to_end(
    ld_pairs_roar: str, tmp_path: pathlib.Path
) -> None:
    """An absent set member is reported as missing, not fatal."""
    pairs_path = tmp_path / "set_missing.parquet"
    handle = LdConfig(
        ld_pairs_roar,
        str(pairs_path),
        all_by_all=True,
        variant_set=["chr1:1000:A:T", "chr1:1200:A:T", "chr1:999999:A:T"],
        threads=1,
    ).run()
    summary = _recorded_report_summary(handle)
    assert summary.index_variants_matched == 2
    assert summary.index_variants_missing == ["chr1:999999:A:T"]
    assert _pair_set(pairs_path) == {("chr1:1000:A:T", "chr1:1200:A:T")}


def test_run_ld_index_variant_missing_id_reported(
    ld_pairs_roar: str, tmp_path: pathlib.Path
) -> None:
    """A requested index variant absent from the input is reported, not fatal."""
    pairs_path = tmp_path / "missing.parquet"
    handle = LdConfig(
        ld_pairs_roar,
        str(pairs_path),
        r2=0.0,
        window_kb=100_000,
        index_variant=["chr1:999999:A:T"],
        threads=1,
    ).run()

    summary = _recorded_report_summary(handle)
    assert summary.index_variants_requested == 1
    assert summary.index_variants_matched == 0
    assert summary.index_variants_missing == ["chr1:999999:A:T"]
    assert _pair_set(pairs_path) == set()


def test_run_ld_partitioned_output_matches_single_file(
    ld_pairs_roar: str, tmp_path: pathlib.Path
) -> None:
    """partition_shard_rows shards output into chrom=<C>/part-NNNN.parquet.

    Guards the full chain (pyo3 config -> bridge -> engine -> sharded sink ->
    results loader): the sharded directory holds chrom-partitioned part files,
    and LdPairsResults reads exactly the same pairs the single-file run emits.
    """
    single_path = tmp_path / "single.parquet"
    LdConfig(
        ld_pairs_roar, str(single_path), r2=0.0, window_kb=100_000, threads=1
    ).run()
    expected = _pair_set(single_path)
    assert expected, "fixture must emit at least one pair"

    sharded_dir = tmp_path / "sharded"
    handle = LdConfig(
        ld_pairs_roar,
        str(sharded_dir),
        r2=0.0,
        window_kb=100_000,
        partition_shard_rows=1,  # one row per shard -> forces rolling
        threads=1,
    ).run()

    # Output is a directory of chrom=<C>/part-NNNN.parquet shards.
    assert sharded_dir.is_dir()
    chrom_dirs = [p for p in sharded_dir.iterdir() if p.name.startswith("chrom=")]
    assert chrom_dirs, "expected at least one chrom= partition directory"
    part_files = list(sharded_dir.glob("chrom=*/part-*.parquet"))
    assert len(part_files) >= len(expected), (
        "one-row shards should produce at least one part file per emitted pair"
    )

    # The results loader reads the sharded directory transparently and returns
    # exactly the single-file pair set.
    results = LdPairsResults.from_run(handle)
    sharded_pairs = {(r.variant1, r.variant2) for r in results.results.to_records()}
    assert sharded_pairs == expected


@pytest.fixture(scope="module")
def ld_signed_roar(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Roar dataset with a positively- and a negatively-coupled variant pair.

    Three chr1 variants over 8 samples: A and B share the same ALT-dosage
    vector (positive coupling); C is the allele-swapped complement of A
    (negative coupling). Lets the extended-metrics test assert both signs and
    the coupled-allele letters end to end.
    """
    from empiroar.core import ConvertConfig

    work = tmp_path_factory.mktemp("ld_signed")
    plink_dir = work / "plink"
    plink_dir.mkdir(parents=True, exist_ok=True)

    # Distinct ref/alt letters so phase-allele assertions are unambiguous.
    bim_lines = [
        "1\tchr1:1000:C:G\t0\t1000\tC\tG",
        "1\tchr1:1100:A:T\t0\t1100\tA\tT",
        "1\tchr1:1200:G:A\t0\t1200\tG\tA",
    ]
    (plink_dir / "signed.bim").write_text("\n".join(bim_lines) + "\n")

    n_samples = 8
    fam_lines = [f"FAM1\tIND{i}\t0\t0\t1\t-9" for i in range(n_samples)]
    (plink_dir / "signed.fam").write_text("\n".join(fam_lines) + "\n")

    a = [2, 2, 2, 0, 0, 0, 1, 1]
    b = list(a)
    # c = 2 - a (dosage complement) -> perfectly anti-correlated with a.
    c = [2 - d for d in a]
    _write_bed(plink_dir / "signed.bed", [a, b, c])

    roar = work / "signed.roar"
    ConvertConfig(
        str(roar) + "/",
        bed=str(plink_dir / "signed.bed"),
        bim=str(plink_dir / "signed.bim"),
        fam=str(plink_dir / "signed.fam"),
        write_mode="overwrite",
        threads=1,
    ).run()
    return str(roar)


def test_run_ld_extended_metrics_end_to_end(
    ld_signed_roar: str, tmp_path: pathlib.Path
) -> None:
    """extended_metrics=True is reachable from Python and yields signed metrics.

    Guards the full chain (pyo3 config -> engine -> parquet -> results loader):
    the pairs carry r_signed / dprime_signed / phase / aaf1 / aaf2, the unsigned
    r2/dprime are unchanged, and the sign/haplotype-coupling matches the
    constructed positive (A-B) and negative (A-C) pairs.
    """
    pairs_path = tmp_path / "ext.parquet"
    handle = LdConfig(
        ld_signed_roar,
        str(pairs_path),
        r2=0.0,
        window_kb=100_000,
        metrics="r2,dprime",
        extended_metrics=True,
        threads=1,
    ).run()

    table = pq.read_table(pairs_path)
    cols = set(table.column_names)
    assert {
        "r_signed",
        "dprime_signed",
        "phase",
        "aaf1",
        "aaf2",
    } <= cols

    rows = {(r["variant1"], r["variant2"]): r for r in table.to_pylist()}
    ab = rows[("chr1:1000:C:G", "chr1:1100:A:T")]
    ac = rows[("chr1:1000:C:G", "chr1:1200:G:A")]

    # Each ALT frequency is 0.5, so ALT is the (tie-kept) minor allele; the
    # minor-referenced phase is "minor1 minor2 / other1 other2" when positive.
    # A-B positively coupled: r_signed > 0, minors G (var1) and T (var2) -> GT/CA.
    assert ab["r_signed"] > 0
    assert ab["r_signed"] == pytest.approx(ab["r2"] ** 0.5)
    assert ab["dprime_signed"] > 0
    assert ab["phase"] == "GT/CA"
    assert ab["aaf1"] == pytest.approx(0.5)
    assert ab["aaf2"] == pytest.approx(0.5)

    # A-C negatively coupled: r_signed < 0, minors crossed -> GG/CA.
    assert ac["r_signed"] < 0
    assert ac["r_signed"] == pytest.approx(-(ac["r2"] ** 0.5))
    assert ac["dprime_signed"] < 0
    assert ac["phase"] == "GG/CA"
    assert ac["aaf1"] == pytest.approx(0.5)
    assert ac["aaf2"] == pytest.approx(0.5)

    # The typed results loader surfaces the new fields.
    results = LdPairsResults.from_run(handle)
    rec = next(
        r
        for r in results.results.to_records()
        if (r.variant1, r.variant2) == ("chr1:1000:C:G", "chr1:1200:G:A")
    )
    assert rec.r_signed is not None and rec.r_signed < 0
    assert rec.phase == "GG/CA"
    assert rec.aaf1 == pytest.approx(0.5) and rec.aaf2 == pytest.approx(0.5)


def test_run_ld_dprime_only_no_r2_gate_end_to_end(
    ld_pairs_roar: str, tmp_path: pathlib.Path
) -> None:
    """A D'-only run (r2=None) runs end to end without an r² sentinel.

    Guards the independence contract the CLI/pyo3 resolution promises: setting
    only window_dprime disables the r² gate (summary.window_r2 is None) yet the
    perfectly-linked fixture pairs (D'=1) are still emitted.
    """
    pairs_path = tmp_path / "dprime_only.parquet"
    handle = LdConfig(
        ld_pairs_roar,
        str(pairs_path),
        r2=None,
        window_kb=100_000,
        metrics="r2,dprime",
        window_dprime=0.5,
        threads=1,
    ).run()
    summary = _recorded_report_summary(handle)
    assert summary.window_r2 is None
    assert summary.window_dprime == pytest.approx(0.5)
    # The fixture's three variants are perfectly linked (D'=1), so the D' gate
    # alone emits the full triangle.
    assert _pair_set(pairs_path)


def test_run_ld_prune_presweep_skip_omits_occupied_rows_and_claims_nothing(
    ld_inter_chrom_roar: str, tmp_path: pathlib.Path
) -> None:
    """A pre-sweep-skipped chromosome leaves no row and claims none of its files.

    Run 1 (default mode) writes both chromosomes and records their base
    receipts; freeing one chromosome's directory and rerunning with
    ``append-skip-existing`` makes run 2's envelope carry exactly the freed
    chromosome (fresh base receipts), no row at all for the occupied one,
    ``skipped_partitions == 1``, and no ``.claim`` beside the occupied
    files.
    """
    out_dir = tmp_path / "prune"
    handle1 = LdPruneConfig(
        ld_inter_chrom_roar, str(out_dir), window_kb=100_000, threads=1
    ).run()
    record1 = LdPruneResults.from_path(str(out_dir)).metadata.get(handle1.run_id)
    assert isinstance(record1, LdPruneRunMetadata)
    (run1,) = record1.analysis_specific.sample_sets
    assert [name for name, _ in run1.per_chromosome] == ["chr1", "chr2"]
    for name, stats in run1.per_chromosome:
        # Default-mode receipts are base (unnumbered) names that resolve
        # under the recorded output root to the real files.
        assert stats.prune_in_path == f"sample_set_id=all_samples/chrom={name}/prune.in"
        assert (
            stats.prune_out_path == f"sample_set_id=all_samples/chrom={name}/prune.out"
        )
        assert (
            stats.clusters_path
            == f"sample_set_id=all_samples/chrom={name}/clusters.tsv"
        )
        for path in (stats.prune_in_path, stats.prune_out_path, stats.clusters_path):
            assert (out_dir / path).is_file(), path

    # Free chr2's partition; chr1 stays occupied by run 1's files.
    shutil.rmtree(out_dir / "sample_set_id=all_samples" / "chrom=chr2")

    handle2 = LdPruneConfig(
        ld_inter_chrom_roar,
        str(out_dir),
        window_kb=100_000,
        write_mode="append-skip-existing",
        threads=1,
    ).run()
    record2 = LdPruneResults.from_path(str(out_dir)).metadata.get(handle2.run_id)
    assert isinstance(record2, LdPruneRunMetadata)
    assert record2.analysis_specific.skipped_partitions == 1
    (run2,) = record2.analysis_specific.sample_sets
    # Pre-sweep skip: the occupied chromosome has no row (its absence is
    # the record), and the freed chromosome carries fresh base receipts.
    assert [name for name, _ in run2.per_chromosome] == ["chr2"]
    _name, chr2_stats = run2.per_chromosome[0]
    assert chr2_stats.prune_in_path == "sample_set_id=all_samples/chrom=chr2/prune.in"
    assert chr2_stats.prune_out_path == "sample_set_id=all_samples/chrom=chr2/prune.out"
    assert (
        chr2_stats.clusters_path == "sample_set_id=all_samples/chrom=chr2/clusters.tsv"
    )
    for path in (
        chr2_stats.prune_in_path,
        chr2_stats.prune_out_path,
        chr2_stats.clusters_path,
    ):
        assert (out_dir / path).is_file(), path
    # The occupied chromosome was never claimed and its files are
    # untouched run-1 output.
    chr1_dir = out_dir / "sample_set_id=all_samples" / "chrom=chr1"
    assert not (chr1_dir / ".claim").exists()
    assert (chr1_dir / "prune.in").is_file()


def test_ld_prune_config_rejects_removed_append_naive_write_mode(
    ld_inter_chrom_roar: str, tmp_path: pathlib.Path
) -> None:
    """Removed write-mode spellings raise ``ValueError`` at construction.

    ``append-naive`` was removed: passing it must fail with
    the same generic invalid-value error the
    CLI produces — instead of reaching a run that would merge rows across
    runs. Both historical spellings are refused and name the three
    surviving modes.
    """
    for spelling in ("append-naive", "appendnaive"):
        with pytest.raises(ValueError, match="Invalid write mode") as excinfo:
            LdPruneConfig(
                ld_inter_chrom_roar,
                str(tmp_path / "prune"),
                window_kb=100_000,
                write_mode=spelling,
                run_id="n1",
                threads=1,
            )
        for mode in ("error-if-exists", "overwrite", "append-skip-existing"):
            assert mode in str(excinfo.value), (spelling, mode)


def test_run_ld_clump_end_to_end_summary_aligns_with_the_value_type(
    mini_roar: str, tmp_path: pathlib.Path
) -> None:
    """Real ld-clump run against the mini roar via an ``--assoc`` p-value source.

    Closes the drift loop for clump: the summary value type is converted from
    the actual Rust serde output (not mocked JSON), so a renamed/removed field
    fails here. Uses a text assoc table (chrom/pos derived from the variant id)
    to avoid needing a full GWAS parquet fixture.
    """
    assoc_path = tmp_path / "assoc.tsv"
    # The mini fixture's three variants; make chr1:1000 a genome-wide lead so at
    # least one clump is emitted.
    assoc_path.write_text(
        "SNP\tP\nchr1:1000:A:T\t1e-9\nchr1:1100:A:T\t1e-3\nchr2:2000:A:T\t2e-1\n",
        encoding="utf-8",
    )
    out_dir = tmp_path / "clump_out"
    handle = LdClumpConfig(
        mini_roar,
        str(out_dir),
        assoc=str(assoc_path),
        clump_p1=5e-8,
        clump_p2=1e-2,
        clump_kb=1000,
        r2=0.1,
        threads=1,
    ).run()
    assert handle.tool.name == "ld-clump"
    assert handle.run_id
    # Clump unit summaries are value types in the persisted envelope.
    units = _recorded_clump_units(handle)
    assert len(units) == 1
    summary = units[0]
    assert isinstance(summary, LdClumpUnitSummary)
    assert summary.sample_set_id == "all_samples"
    assert summary.phenotype_id == "phenotype"
    assert summary.package_version
    assert summary.num_clumps >= 1

    # The clumps parquet is loadable through the results API. This test guards
    # the typed run / value-type pair (from_run's native-handle surface has its
    # own tests above), so the tail reads by path.
    results = LdClumpResults.from_path(str(out_dir))
    leads = list(results.results.to_records())
    assert leads
    assert leads[0].lead_variant_id == "chr1:1000:A:T"


def test_run_ld_clump_end_to_end_parquet_source_carries_effect(
    mini_roar: str, tmp_path: pathlib.Path
) -> None:
    """Real ld-clump run against the mini roar via a column-mapped parquet.

    Exercises ``parquet_results`` with user-renamed columns and an effect-size
    column; asserts the lead's effect is carried through to the output
    ``lead_effect_size``.
    """
    src_dir = tmp_path / "assoc_parquet"
    src_dir.mkdir(parents=True, exist_ok=True)
    # Non-canonical column names + a beta column; contig uses the bare "1"/"2"
    # form to exercise chromosome canonicalization.
    table = pyarrow.table(
        {
            "rsid": ["chr1:1000:A:T", "chr1:1100:A:T", "chr2:2000:A:T"],
            "contig": ["1", "1", "2"],
            "bp": [1000, 1100, 2000],
            "pval": [1e-9, 1e-3, 2e-1],
            "beta": [0.73, -0.10, 0.02],
        }
    )
    pq.write_table(table, str(src_dir / "data.parquet"))

    out_dir = tmp_path / "clump_out_parquet"
    handle = LdClumpConfig(
        mini_roar,
        str(out_dir),
        parquet_results=str(src_dir),
        parquet_variant_id_field="rsid",
        parquet_p_field="pval",
        parquet_chrom_field="contig",
        parquet_pos_field="bp",
        parquet_effect_size_field="beta",
        assoc_sample_set="all_samples",
        assoc_phenotype="phenotype",
        clump_p1=5e-8,
        clump_p2=1e-2,
        clump_kb=1000,
        r2=0.1,
        threads=1,
    ).run()
    assert _recorded_clump_units(handle)[0].num_clumps >= 1

    results = LdClumpResults.from_run(handle)
    leads = list(results.results.to_records())
    assert leads
    lead = leads[0]
    assert lead.lead_variant_id == "chr1:1000:A:T"
    assert lead.lead_effect_size == pytest.approx(0.73)


@pytest.fixture(scope="module")
def ld_inter_chrom_roar(tmp_path_factory: pytest.TempPathFactory) -> str:
    """Two-chromosome roar for inter-chromosomal LD runs.

    chr1 carries A and B (perfect intra-chromosomal LD); chr2 carries Z with
    the same dosage vector, so Z is in perfect LD with both A and B across
    chromosomes. All three share MAF 0.5, so the prune's keep-higher-MAF rule
    falls to the earlier genome-wide seq (A, then B).
    """
    from empiroar.core import ConvertConfig

    work = tmp_path_factory.mktemp("ld_inter_chrom")
    plink_dir = work / "plink"
    plink_dir.mkdir(parents=True, exist_ok=True)

    bim_lines = [
        "1\tchr1:1000:A:T\t0\t1000\tA\tT",
        "1\tchr1:1100:A:T\t0\t1100\tA\tT",
        "2\tchr2:2000:A:T\t0\t2000\tA\tT",
    ]
    (plink_dir / "ic.bim").write_text("\n".join(bim_lines) + "\n")

    n_samples = 8
    fam_lines = [f"FAM1\tIND{i}\t0\t0\t1\t-9" for i in range(n_samples)]
    (plink_dir / "ic.fam").write_text("\n".join(fam_lines) + "\n")

    dosages = [2, 2, 2, 0, 0, 0, 1, 1]
    _write_bed(plink_dir / "ic.bed", [dosages, dosages, dosages])

    roar = work / "ic.roar"
    ConvertConfig(
        str(roar) + "/",
        bed=str(plink_dir / "ic.bed"),
        bim=str(plink_dir / "ic.bim"),
        fam=str(plink_dir / "ic.fam"),
        write_mode="overwrite",
        threads=1,
    ).run()
    return str(roar)


def test_run_ld_inter_chrom_end_to_end(
    ld_inter_chrom_roar: str, tmp_path: pathlib.Path
) -> None:
    """inter_chrom=True emits only cross-chromosome pairs, end to end.

    Guards the full chain (pyo3 config -> bridge -> engine -> parquet): the two
    perfect-LD cross-chromosome pairs (A-Z, B-Z) pass the gate, and the
    intra-chromosomal chr1 pair (A-B) is never emitted.
    """
    pairs_path = tmp_path / "icld.parquet"
    handle = LdConfig(
        ld_inter_chrom_roar,
        str(pairs_path),
        r2=0.5,
        inter_chrom=True,
        threads=1,
    ).run()
    summary = _recorded_report_summary(handle)
    assert isinstance(summary, LdReportSummary)

    emitted = _pair_set(pairs_path)
    # Every emitted pair spans two different chromosomes.
    for v1, v2 in emitted:
        assert v1.split(":")[0] != v2.split(":")[0], (v1, v2)
    assert emitted == {
        ("chr1:1000:A:T", "chr2:2000:A:T"),
        ("chr1:1100:A:T", "chr2:2000:A:T"),
    }
    assert summary.total_pairs == 2


def _pearson_r2(x: list[int], y: list[int]) -> float:
    """Squared Pearson correlation of two complete dosage vectors.

    For biallelic missing-free genotypes this is exactly the r2 empiroar (and
    PLINK) report, so it serves as an independent oracle for the emitted value.
    """
    n = len(x)
    mx = sum(x) / n
    my = sum(y) / n
    cov = sum((a - mx) * (b - my) for a, b in zip(x, y, strict=True))
    vx = sum((a - mx) ** 2 for a in x)
    vy = sum((b - my) ** 2 for b in y)
    return (cov * cov) / (vx * vy)


def test_run_ld_inter_chrom_r2_matches_pearson_oracle(
    tmp_path: pathlib.Path,
) -> None:
    """Emitted cross-chromosome r2 matches a hand-computed Pearson oracle.

    A partially-correlated cross-chromosome pair (r2 ~= 0.667) exercises the
    real numeric path rather than the perfect-LD degenerate case, confirming the
    inter-chrom kernel reuses the same r2 computation as the window scan.
    """
    from empiroar.core import ConvertConfig

    x = [2, 2, 1, 0, 0, 1, 2, 0]  # chr1 dosages
    y = [2, 1, 1, 0, 0, 1, 2, 1]  # chr2 dosages, partially correlated
    expected_r2 = _pearson_r2(x, y)

    plink_dir = tmp_path / "plink"
    plink_dir.mkdir(parents=True, exist_ok=True)
    (plink_dir / "p.bim").write_text(
        "1\tchr1:1000:A:T\t0\t1000\tA\tT\n2\tchr2:2000:A:T\t0\t2000\tA\tT\n"
    )
    (plink_dir / "p.fam").write_text(
        "\n".join(f"FAM1\tIND{i}\t0\t0\t1\t-9" for i in range(len(x))) + "\n"
    )
    _write_bed(plink_dir / "p.bed", [x, y])

    roar = tmp_path / "p.roar"
    ConvertConfig(
        str(roar) + "/",
        bed=str(plink_dir / "p.bed"),
        bim=str(plink_dir / "p.bim"),
        fam=str(plink_dir / "p.fam"),
        write_mode="overwrite",
        threads=1,
    ).run()

    pairs_path = tmp_path / "icld.parquet"
    LdConfig(
        str(roar),
        str(pairs_path),
        r2=0.01,
        metrics="r2",
        inter_chrom=True,
        threads=1,
    ).run()

    table = pq.read_table(pairs_path, columns=["variant1", "variant2", "r2"])
    rows = table.to_pylist()
    assert len(rows) == 1
    row = rows[0]
    assert {row["variant1"], row["variant2"]} == {"chr1:1000:A:T", "chr2:2000:A:T"}
    assert row["r2"] == pytest.approx(expected_r2, rel=1e-6)
