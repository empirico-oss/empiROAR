//! Generated `.pyi` stubs: shared methods, settings stubs, and class replacement.

use std::collections::BTreeMap;

use anyhow::{Context, Result};

use super::pyo3_config::{constructor_parameter_type, py_default, python_type, required};
use super::render_model::{ArgField, Kind, parse_args_structs, parse_embed_defaults};
use super::{TOOLS, ToolDescriptor};

/// Methods every config class gets for free, in stub form. Appended verbatim to both
/// generated and hand-written config classes so the two stay in step.
pub(crate) const GENERATED_STUB_METHODS: &str = concat!(
    "    def to_cli_tokens(self) -> list[str]: ...\n",
    "    def to_cli_str(self) -> str: ...\n",
    "    def to_dict(self) -> dict[str, Any]: ...\n",
    "    def explicit_parameters(self) -> set[str]: ...\n",
    "    def parameter_report(self) -> list[dict[str, Any]]: ...\n",
    "    def __getnewargs_ex__(\n",
    "        self,\n",
    "    ) -> tuple[tuple[object, ...], dict[str, object]]: ...\n",
    "    def __getstate__(self) -> None: ...\n",
    // Wrapped to the form `ruff format` emits. A one-line signature makes
    // `just py-format-check` rewrite the generated stub.
    "    def __reduce_ex__(\n",
    "        self, protocol: SupportsIndex\n",
    "    ) -> tuple[Any, tuple[Any, ...], set[str]]: ...\n",
    "    def __setstate__(self, state: set[str]) -> None: ...\n",
);

/// The summary value-type class stubs, one per engine-run summary the
/// extension carries as frozen PyO3 classes. Each entry is `(class name, stub
/// body)`; the field surface is the dataclass field set it replaces, pinned
/// field-for-field by `python/empiroar/tests/test_metadata_value_types.py`.
///
/// The six metadata records (the LD payload classes and
/// `PairwiseMrCounts`) declare the serde-backed mapping surface
/// (`from_dict`/`to_dict`). There are no `list_from_json` parsers because
/// the per-unit summary files they read are not produced. Pheno/MR run
/// information is the v2 metadata envelope, so no stub class exists for the
/// pheno/MR summary projections; `drop_retired_class_sections` removes such
/// sections from a previously generated stub.
///
/// The stubs live in `_empiroar.pyi` itself, not as `TYPE_CHECKING` imports
/// of the Python dataclasses: these declarations and the extension's
/// registrations must name the same classes. The `tool()` lines do not name
/// them because no summary binding remains; the records reach callers
/// through the results readers' metadata accessors.
///
/// Returns are concrete class names rather than `Self`: the frozen
/// pyclasses cannot be subclassed, so the concrete name is strictly more
/// precise.
pub(crate) const SUMMARY_VALUE_TYPE_STUBS: &[(&str, &str)] = &[
    (
        "LdChromosomeStats",
        concat!(
            "class LdChromosomeStats:\n",
            "    \"\"\"Per-chromosome counters from a window LD report.\n",
            "\n",
            "    A frozen value type converted from the engine's own summary struct.\n",
            "    \"\"\"\n",
            "\n",
            "    chromosome: str\n",
            "    qc_pass: int\n",
            "    pairs_emitted: int\n",
            "    comparisons: int\n",
            "    dense_packed_pairs: int\n",
            "    dense_packed_missing_pairs: int\n",
            "    bitset_missing_pairs: int\n",
            "    sparse_pairs: int\n",
            "    r2_bound_skipped: int\n",
            "    input: int\n",
            "    \"\"\"Pre-QC decoded variants; 0 on older payloads.\"\"\"\n",
            "    dropped_qc: int\n",
            "    \"\"\"Variants removed by QC; 0 on older payloads.\"\"\"\n",
            "    unique_variants: int\n",
            "    \"\"\"Distinct variants in at least one emitted pair; 0 on older payloads.\"\"\"\n",
            "\n",
            "    @classmethod\n",
            "    def from_dict(cls, data: Mapping[str, Any]) -> LdChromosomeStats:\n",
            "        \"\"\"Build one per-chromosome record from a JSON-compatible mapping.\n",
            "\n",
            "        Args:\n",
            "            data: the mapping a run's metadata carries for this\n",
            "                chromosome. Unknown keys are ignored; omitted fields\n",
            "                fall back to the engine serde defaults.\n",
            "        \"\"\"\n",
            "\n",
            "    def to_dict(self) -> dict[str, Any]:\n",
            "        \"\"\"The canonical serde wire shape, as a detached mapping.\"\"\"\n",
        ),
    ),
    (
        "LdReportSummary",
        concat!(
            "class LdReportSummary:\n",
            "    \"\"\"Aggregate summary of a window pairwise LD report (``empiroar ld``).\n",
            "\n",
            "    Enum-valued fields (``metrics``, ``dense_fast_path``, ``pack_mode``,\n",
            "    ``r2_bound_skip``)\n",
            "    carry the Rust ``serde`` snake_case serialization, which is **not**\n",
            "    always identical to the config kwarg / CLI-flag strings. In particular\n",
            "    ``metrics=\"r2,dprime\"`` (config) surfaces here as ``\"r2_dprime\"``.\n",
            "    Single-word variants (``\"r2\"``, ``\"auto\"``, ``\"on\"``, ``\"off\"``,\n",
            "    ``\"all\"``, ``\"gated\"``) coincide with the config strings.\n",
            "    \"\"\"\n",
            "\n",
            "    window_kb: int\n",
            "    window_variants: int\n",
            "    window_r2: float | None\n",
            "    metrics: str\n",
            "    dense_fast_path: str\n",
            "    dense_fast_path_enabled: bool\n",
            "    pack_mode: str\n",
            "    sample_count_for_ld: int\n",
            "    total_pairs: int\n",
            "    total_comparisons: int\n",
            "    total_r2_bound_skipped: int\n",
            "    r2_bound_skip: str\n",
            "    per_chromosome: list[LdChromosomeStats]\n",
            "    elapsed_seconds: float\n",
            "    package_version: str\n",
            "    index_variants_requested: int\n",
            "    index_variants_matched: int\n",
            "    index_variants_missing: list[str]\n",
            "    total_input: int\n",
            "    total_dropped_qc: int\n",
            "    total_qc_pass: int\n",
            "    total_unique_variants: int\n",
            "    window_dprime: float | None\n",
            "    window_dprime_minor: float | None\n",
            "    window_dprime_signed: float | None\n",
            "\n",
            "    @classmethod\n",
            "    def from_json(cls, raw: str) -> LdReportSummary:\n",
            "        \"\"\"Parse one serialized engine ``LdReportSummary`` payload.\n",
            "\n",
            "        Args:\n",
            "            raw: the JSON object a run returns and records, including\n",
            "                older payloads that predate the defaulted fields.\n",
            "        \"\"\"\n",
            "\n",
            "    @classmethod\n",
            "    def from_dict(cls, data: Mapping[str, Any]) -> LdReportSummary:\n",
            "        \"\"\"Build the report summary from a JSON-compatible mapping.\n",
            "\n",
            "        Args:\n",
            "            data: the ``analysis_specific.summary`` mapping a run's\n",
            "                metadata carries, including older payloads that\n",
            "                predate the defaulted fields.\n",
            "        \"\"\"\n",
            "\n",
            "    def to_dict(self) -> dict[str, Any]:\n",
            "        \"\"\"The canonical serde wire shape, as a detached mapping.\"\"\"\n",
        ),
    ),
    (
        "LdPruneChromosomeStats",
        concat!(
            "class LdPruneChromosomeStats:\n",
            "    \"\"\"Per-chromosome counters from an LD pruning run.\n",
            "\n",
            "    A frozen value type converted from the engine's own summary struct.\n",
            "    \"\"\"\n",
            "\n",
            "    input: int\n",
            "    qc_pass: int\n",
            "    kept: int\n",
            "    pruned: int\n",
            "    comparisons: int\n",
            "    skipped_dead: int\n",
            "    dense_packed_variants: int\n",
            "    dense_packed_pairs: int\n",
            "    dense_packed_missing_pairs: int\n",
            "    sparse_pairs: int\n",
            "    miss_bitset_variants: int\n",
            "    bitset_missing_pairs: int\n",
            "    rounds: int\n",
            "    r2_bound_skipped: int\n",
            "    prune_in_path: str\n",
            "    \"\"\"The ``prune.in`` this run wrote for the chromosome,\n",
            "    relative to the run's recorded ``output_root``; empty when\n",
            "    this run wrote nothing here (write-time skips) and on older\n",
            "    payloads.\"\"\"\n",
            "    prune_out_path: str\n",
            "    \"\"\"Same contract as ``prune_in_path``, for ``prune.out``.\"\"\"\n",
            "    clusters_path: str\n",
            "    \"\"\"Same contract as ``prune_in_path``, for ``clusters.tsv``.\"\"\"\n",
            "\n",
            "    @classmethod\n",
            "    def from_dict(cls, data: Mapping[str, Any]) -> LdPruneChromosomeStats:\n",
            "        \"\"\"Build one per-chromosome record from a JSON-compatible\n",
            "        mapping.\n",
            "\n",
            "        Args:\n",
            "            data: the chromosome's stats mapping inside a sample\n",
            "                set's ``per_chromosome`` pair. Unknown keys are ignored;\n",
            "                omitted counters fall back to the engine serde\n",
            "                defaults.\n",
            "        \"\"\"\n",
            "\n",
            "    def to_dict(self) -> dict[str, Any]:\n",
            "        \"\"\"The canonical serde wire shape, as a detached mapping.\"\"\"\n",
        ),
    ),
    (
        "LdPruneSampleSetSummary",
        concat!(
            "class LdPruneSampleSetSummary:\n",
            "    \"\"\"Per-sample-set summary of an LD pruning run (``empiroar ld-prune``).\n",
            "\n",
            "    Enum-valued fields (``prune_mode``, ``dense_fast_path``, ``tie_break``)\n",
            "    carry the Rust ``serde`` snake_case serialization, which is **not**\n",
            "    always identical to the config kwarg / CLI-flag strings. In particular\n",
            "    ``prune_mode=\"approx-mis\"`` (config) surfaces here as ``\"approx_mis\"``,\n",
            "    and ``\"parallel-tiling\"`` as ``\"parallel_tiling\"``. ``\"parallel\"``/\n",
            "    ``\"greedy\"`` coincide.\n",
            "\n",
            "    ``variant_qc`` is left as a plain mapping (the resolved QC thresholds)\n",
            "    to stay forward-compatible with the Rust ``SampleSetVariantQcConfig``.\n",
            "    \"\"\"\n",
            "\n",
            "    sample_set_id: str\n",
            "    r2_threshold: float\n",
            "    window_kb: int\n",
            "    window_variants: int\n",
            "    prune_mode: str\n",
            "    prune_batch_size: int\n",
            "    prune_prefetch_depth: int\n",
            "    prune_decode_width: int\n",
            "    prune_tile_blocks: int\n",
            "    prune_tile_halo_blocks: int\n",
            "    prune_wave_blocks: int\n",
            "    dense_fast_path: str\n",
            "    dense_fast_path_enabled: bool\n",
            "    tie_break: str\n",
            "    source_path: str\n",
            "    sample_count_for_ld: int\n",
            "    variant_qc: dict[str, Any]\n",
            "    total_input: int\n",
            "    total_qc_pass: int\n",
            "    total_kept: int\n",
            "    total_pruned: int\n",
            "    per_chromosome: list[tuple[str, LdPruneChromosomeStats]]\n",
            "    elapsed_seconds: float\n",
            "    description: str | None\n",
            "    package_version: str\n",
            "    pruned_at_utc: str\n",
            "\n",
            "    @classmethod\n",
            "    def from_dict(cls, data: Mapping[str, Any]) -> LdPruneSampleSetSummary:\n",
            "        \"\"\"Build one sample-set summary from a JSON-compatible mapping.\n",
            "\n",
            "        Args:\n",
            "            data: one entry of the ``analysis_specific.sample_sets``\n",
            "                list a run's metadata carries. Unknown keys are\n",
            "                ignored (a ``description`` key among them -- the\n",
            "                envelope owns descriptions); omitted fields fall back\n",
            "                to the engine serde defaults, including ``variant_qc``\n",
            "                for older payloads.\n",
            "        \"\"\"\n",
            "\n",
            "    def to_dict(self) -> dict[str, Any]:\n",
            "        \"\"\"The canonical serde wire shape, as a detached mapping.\n",
            "\n",
            "        ``per_chromosome`` serializes as arrays of two-element\n",
            "        arrays; no payload ``description`` key is ever emitted.\n",
            "        \"\"\"\n",
        ),
    ),
    (
        "LdClumpUnitSummary",
        concat!(
            "class LdClumpUnitSummary:\n",
            "    \"\"\"Per-``(sample_set, phenotype)`` summary of a clumping run\n",
            "    (``ld-clump``).\n",
            "\n",
            "    A frozen value type converted from the engine's own summary struct.\n",
            "    \"\"\"\n",
            "\n",
            "    sample_set_id: str\n",
            "    phenotype_id: str\n",
            "    clump_p1: float\n",
            "    clump_p2: float\n",
            "    clump_r2: float\n",
            "    clump_kb: int\n",
            "    clump_mode: str\n",
            "    sample_count_for_ld: int\n",
            "    significant_records: int\n",
            "    panel_matched_variants: int\n",
            "    working_set_variants: int\n",
            "    num_clumps: int\n",
            "    sum_in_window_candidates: int\n",
            "    num_members: int\n",
            "    num_unassigned: int\n",
            "    total_comparisons: int\n",
            "    r2_bound_skipped: int\n",
            "    elapsed_seconds: float\n",
            "    description: str | None\n",
            "    package_version: str\n",
            "    clumped_at_utc: str\n",
            "    parquet_path: str\n",
            "    \"\"\"This unit's clump parquet path, relative to the run's\n",
            "    recorded ``output_root``; empty on older runs, skipped units,\n",
            "    and units that wrote nothing.\"\"\"\n",
            "\n",
            "    @classmethod\n",
            "    def from_dict(cls, data: Mapping[str, Any]) -> LdClumpUnitSummary:\n",
            "        \"\"\"Build one clumping unit summary from a JSON-compatible\n",
            "        mapping.\n",
            "\n",
            "        Args:\n",
            "            data: one entry of the ``analysis_specific.units`` list a\n",
            "                run's metadata carries. Unknown keys are ignored; an\n",
            "                absent ``parquet_path`` defaults to the engine's\n",
            "                empty string (older runs did not record one).\n",
            "        \"\"\"\n",
            "\n",
            "    def to_dict(self) -> dict[str, Any]:\n",
            "        \"\"\"The canonical serde wire shape, as a detached mapping.\"\"\"\n",
        ),
    ),
    // (PhenoAssocSummary has no stub class: pheno/MR run information is the
    // v2 metadata envelope. `drop_retired_class_sections` below removes any
    // section that a previously generated stub still carries.)
    (
        "PairwiseMrCounts",
        concat!(
            "class PairwiseMrCounts:\n",
            "    \"\"\"Pair accounting from a pairwise-MR run.\n",
            "\n",
            "    ``declined`` is the only measure of what a screen saved: a declined\n",
            "    pair emits no result row, so it is otherwise indistinguishable from\n",
            "    a pair never attempted.\n",
            "\n",
            "    **A prototype payload.** A frozen value type converted from the\n",
            "    engine's own summary struct.\n",
            "    \"\"\"\n",
            "\n",
            "    estimates: int\n",
            "    failed_fits: int\n",
            "    caveated_fits: int\n",
            "    declined: int\n",
            "    self_pairs_skipped: int\n",
            "    failed_exposures: int\n",
            "    exposures_without_instruments: int\n",
            "    pairs_abandoned: int\n",
            "\n",
            "    @classmethod\n",
            "    def from_json(cls, raw: str) -> PairwiseMrCounts:\n",
            "        \"\"\"Parse one serialized engine ``CausalCounts`` payload.\n",
            "\n",
            "        Args:\n",
            "            raw: the ``counts`` object of a ``PairwiseMrSummary``.\n",
            "        \"\"\"\n",
            "\n",
            "    @classmethod\n",
            "    def from_dict(cls, data: Mapping[str, Any]) -> PairwiseMrCounts:\n",
            "        \"\"\"Build the pair accounting from a JSON-compatible mapping.\n",
            "\n",
            "        Args:\n",
            "            data: the ``analysis_specific.counts`` mapping a run's\n",
            "                metadata carries; fully defaulted, so an empty\n",
            "                mapping yields all-zero counters.\n",
            "        \"\"\"\n",
            "\n",
            "    def to_dict(self) -> dict[str, Any]:\n",
            "        \"\"\"The canonical serde wire shape, as a detached mapping.\"\"\"\n",
        ),
    ),
    // (MrSummary has no stub class; see the PhenoAssocSummary note above. The
    // MR envelope's `analysis_specific.counts` record, PairwiseMrCounts, is the
    // native MR type.)
];

/// The pheno/MR summary classes have no runtime class, registration or
/// export, so a stub that still declares them hands pyright a surface the
/// compiled module does not carry. Removing the [`SUMMARY_VALUE_TYPE_STUBS`]
/// rows alone would leave any previously generated section behind — this
/// list is what removes it from an old stub.
const RETIRED_STUB_CLASSES: &[&str] = &["PhenoAssocSummary", "MrSummary"];

/// Drop the stub sections of the [`RETIRED_STUB_CLASSES`], each running
/// from its column-0 `class <name>:` header to the next column-0 `class` /
/// `def` boundary — the same section boundary the def-based drops use.
///
/// The leading-newline marker anchors the match to top-level headers (an
/// indented `class X:` inside a body never matches), and the cut keeps that
/// newline so the surviving neighbors stay separated by the stub's one
/// blank line — ruff's own spacing, which keeps `just py-format` a no-op
/// over the migrated stub. Idempotent by construction: a stub without the
/// sections (a first run's output, or the minimal test fixtures) is
/// unchanged.
pub(crate) fn drop_retired_class_sections(mut source: String) -> String {
    for name in RETIRED_STUB_CLASSES {
        let marker = format!("\nclass {name}:");
        while let Some(separator) = source.find(&marker) {
            // The class header starts one byte past the separator newline,
            // which stays behind as the blank line of the surviving text.
            let start = separator + 1;
            let rest = &source[start..];
            let next_class = rest.find("\nclass ");
            let next_function = rest.find("\ndef ");
            let end = [next_class, next_function]
                .into_iter()
                .flatten()
                .min()
                .map(|index| start + index + 1)
                .unwrap_or(source.len());
            source.replace_range(start..end, "");
        }
    }
    source
}

/// Drop the `TYPE_CHECKING` imports of the summary dataclasses: the summary
/// bindings in `tool()` stubs name the extension's own classes, which
/// [`SUMMARY_VALUE_TYPE_STUBS`] declares in the stub itself. An import of
/// the same names would shadow them.
///
/// Exact-match line removal, so a first run migrates the stub and later
/// runs (and stubs that never had the imports, like the minimal test
/// fixtures) are a no-op.
fn drop_summary_type_imports(source: String) -> String {
    source
        .replace(
            concat!(
                "    from empiroar.core.ld.summaries import (\n",
                "        LdClumpUnitSummary,\n",
                "        LdPruneSampleSetSummary,\n",
                "        LdReportSummary,\n",
                "    )\n",
            ),
            "",
        )
        .replace(
            "    from empiroar.core.runs import MrSummary, PhenoAssocSummary\n",
            "",
        )
}

/// Ensure the stub imports `Mapping` from `collections.abc`: the metadata
/// records' `from_dict` declarations name it in their parameter types.
///
/// The prologue is otherwise preserved verbatim from the existing stub, so
/// this is the one generator-owned edit that keeps the import present.
/// `Mapping` sorts after `Callable`, so the rewritten line stays
/// isort-clean. Idempotent: an import already naming `Mapping` (a first
/// run's output feeding a later run) leaves the source untouched, and an
/// unknown `collections.abc` import shape is left alone rather than
/// guessed at.
pub(crate) fn ensure_supports_index_import(mut source: String) -> String {
    // The method signatures already name SupportsIndex. Key on the typing
    // import so a regenerated stub still gains the name.
    const NEEDLE: &str = "Protocol, TypeVar";
    if source.contains("Protocol, SupportsIndex, TypeVar") {
        return source;
    }
    if let Some(index) = source.find(NEEDLE) {
        source.replace_range(
            index..index + NEEDLE.len(),
            "Protocol, SupportsIndex, TypeVar",
        );
    }
    source
}

pub(crate) fn ensure_mapping_import(mut source: String) -> String {
    const CALLABLE_ONLY: &str = "from collections.abc import Callable\n";
    const CALLABLE_AND_MAPPING: &str = "from collections.abc import Callable, Mapping\n";
    const MAPPING_ONLY: &str = "from collections.abc import Mapping\n";

    if source.contains(CALLABLE_ONLY) {
        return source.replacen(CALLABLE_ONLY, CALLABLE_AND_MAPPING, 1);
    }
    if source.contains("from collections.abc import") {
        return source;
    }
    // No `collections.abc` import at all (the synthetic xtask fixtures, or a
    // future prologue rewrite): anchor ahead of the `typing` import the
    // generated surface requires anyway — sorted position — or the top of
    // the file.
    if let Some(index) = source.find("from typing import") {
        source.insert_str(index, MAPPING_ONLY);
    } else if !source.contains("import Mapping") {
        source.insert_str(0, MAPPING_ONLY);
    }
    source
}

/// Rewrite the stub's hand-written `TYPE_CHECKING` reader-import block from
/// the tool table's `results` bindings.
///
/// The prologue block predates the table (it was written when the readers
/// were first typed), so nothing else keeps it honest: binding a tool to a
/// reader — ld-prune to `LdPruneResults` — must also import that name, or
/// the pyright-checked stub references an undefined class in every
/// `Tool[Config, Reader, ...]` binding that names it. The body is
/// regenerated as the sorted, de-duplicated set of every `results` the
/// table binds (`RoarDataset` covers four tools but imports once); a stub
/// without the block (the synthetic xtask fixtures carry no hand-written
/// prologue) is left unchanged.
pub(crate) fn ensure_results_reader_imports(mut source: String) -> String {
    const OPEN: &str = "    from empiroar.results.results import (\n";
    // The close marker spans the newline that ends the last name line: the
    // replaced range is the whole body plus its terminating `    )`.
    const CLOSE: &str = "\n    )\n";
    let Some(start) = source.find(OPEN) else {
        return source;
    };
    let body_start = start + OPEN.len();
    let Some(offset) = source[body_start..].find(CLOSE) else {
        // An import block with no closing paren after the open is not the
        // shape this migration owns; leave it untouched rather than guess.
        return source;
    };
    let end = body_start + offset + CLOSE.len();
    let mut names: Vec<&str> = TOOLS.iter().filter_map(|tool| tool.results).collect();
    names.sort_unstable();
    names.dedup();
    let mut body = String::new();
    for name in names {
        body.push_str("        ");
        body.push_str(name);
        body.push_str(",\n");
    }
    source.replace_range(start..end, &format!("{OPEN}{body}    )\n"));
    source
}

/// Import provenance's pure-Python shape only for typing, preserving core's
/// runtime import boundary and leaving prologue-free synthetic stubs alone.
fn ensure_input_ref_import(mut source: String) -> String {
    const IMPORT: &str = "    from empiroar.core.inputs import InputRef\n";
    let Some(block) = source.find("if TYPE_CHECKING:\n") else {
        return source;
    };
    if source.contains(IMPORT) {
        return source;
    }
    let start = block + "if TYPE_CHECKING:\n".len();
    let position = source[start..]
        .find("    import pyarrow\n\n")
        .map(|offset| start + offset + "    import pyarrow\n\n".len())
        .or_else(|| {
            source[start..]
                .find("    from empiroar.results.records.results import (")
                .map(|offset| start + offset)
        })
        .unwrap_or(start);
    source.insert_str(position, IMPORT);
    source
}

/// Module-level run entry points the extension does not register. Their
/// hand-authored stub sections are dropped in step with the pyfunctions so
/// the stub does not declare a missing surface. `pc_project` never carried the `run_` prefix but
/// is the same superseded surface; the conditional-GWAS pair and `run_cli`
/// stay registered in the extension, so they are deliberately absent here.
pub(crate) const SUPERSEDED_RUN_ENTRY_POINT_STUBS: &[&str] = &[
    "run_gwas",
    "run_meta",
    "run_wgr",
    "run_pca",
    "run_grm",
    "run_king",
    "pc_project",
    "run_convert",
    "run_burden",
    "run_variant_filter",
    "run_sample",
    "run_ld",
    "run_ld_prune",
    "run_ld_clump",
    "run_mr",
    "run_pheno_assoc",
];

/// Drop the stub sections of the module-level run entry points the extension
/// does not register: a stub that still declares them hands pyright a surface
/// the compiled module does not carry.
///
/// Each section runs from its `def <name>(` line to the next top-level `def`
/// or `class` (the same boundary [`replace_class_header`] uses), so the cut
/// removes the signature, docstring, and body while the blank line ahead of
/// the def becomes the separator of the surviving neighbors. Idempotent by
/// construction — a stub that already dropped them (or never carried them,
/// like the minimal test fixtures) is a no-op — and exact-name keyed on the
/// trailing `(`, so `run_gwas` never matches `run_gwas_conditional`.
fn drop_superseded_run_entry_point_stubs(mut source: String) -> String {
    for name in SUPERSEDED_RUN_ENTRY_POINT_STUBS {
        let marker = format!("def {name}(");
        while let Some(start) = source.find(&marker) {
            let rest = &source[start + marker.len()..];
            let next_def = rest.find("\ndef ");
            let next_class = rest.find("\nclass ");
            let end = [next_def, next_class]
                .into_iter()
                .flatten()
                .min()
                .map(|index| start + marker.len() + index + 1)
                .unwrap_or(source.len());
            source.replace_range(start..end, "");
        }
    }
    source
}

/// The metadata and QC schema helpers added alongside the v2 run envelope,
/// plus the multicombo manifest schema.
/// Keep these declarations in the generator rather than editing the generated
/// stub: the native module registers them in pyo3-empiroar/src/lib.rs.
const RUN_METADATA_HELPER_STUBS: &[(&str, &str)] = &[
    (
        "variant_qc_results_schema_ipc",
        "def variant_qc_results_schema_ipc() -> bytes:\n    \"\"\"Return the variant-qc results Arrow schema as an IPC stream.\"\"\"\n    ...\n",
    ),
    (
        "sample_qc_results_schema_ipc",
        "def sample_qc_results_schema_ipc() -> bytes:\n    \"\"\"Return the sample-qc results Arrow schema as an IPC stream.\"\"\"\n    ...\n",
    ),
    (
        "canonical_chromosome",
        "def canonical_chromosome(chrom: str) -> str | None:\n    \"\"\"Canonical chromosome name (``chr1``..``chrM``), or ``None`` if unrecognised.\n\n    Args:\n        chrom: Chromosome spelling such as ``\"1\"``, ``\"chr1\"``, ``\"X\"`` or ``\"MT\"``.\n            Exact match: no whitespace trimming and no zero-padded digits.\n    \"\"\"\n    ...\n",
    ),
    (
        "chromosome_sort_key",
        "def chromosome_sort_key(chrom: str) -> int:\n    \"\"\"Natural-order key: 1..22, X=23, Y=24, M=25, unrecognised=99.\n\n    Args:\n        chrom: Chromosome spelling, with or without a ``chr`` prefix.\n    \"\"\"\n    ...\n",
    ),
    (
        "run_metadata_file_names",
        "def run_metadata_file_names(run_id: str) -> dict[str, str]:\n    \"\"\"Sidecar file names keyed by analysis type.\"\"\"\n    ...\n",
    ),
    (
        "ld_report_output_root",
        "def ld_report_output_root(output: str, partitioned: bool) -> str:\n    \"\"\"Directory owning metadata for an LD report output.\"\"\"\n    ...\n",
    ),
    (
        "resolve_run_log_location",
        "def resolve_run_log_location(config: ToolConfig[Any]) -> dict[str, str | bool | None]:\n    \"\"\"Run-log location of a generated config (Rust naming rules).\"\"\"\n    ...\n",
    ),
    (
        "multicombo_manifest_schema_ipc",
        "def multicombo_manifest_schema_ipc() -> bytes:\n    \"\"\"Return the multicombo manifest Arrow schema as an IPC stream.\"\"\"\n    ...\n",
    ),
];

fn ensure_run_metadata_helper_stubs(mut source: String) -> String {
    let block = RUN_METADATA_HELPER_STUBS
        .iter()
        .filter(|(name, _)| !source.contains(&format!("def {name}(")))
        .map(|(_, stub)| format!("{stub}\n"))
        .collect::<String>();
    if !block.is_empty() {
        if let Some(index) = source.find("def gwas_results_schema_ipc(") {
            source.insert_str(index, &block);
        } else {
            source.push_str(&block);
        }
    }
    source
}

/// The tool run surface: the `Tool` class with its `run` method, and the
/// `RunHandle` class it returns. Each entry is `(full class header, stub
/// body)`; the header (not a bare `class <name>:`) is the key because both
/// classes carry `Generic` bases.
///
/// Generated rather than hand-authored so the stub cannot drift from the
/// extension: `run`'s signature and `RunHandle`'s accessors mirror the
/// pyclasses in `crates/pyo3-empiroar/src/tool.rs`. The `Tool` body keeps the
/// text of the earlier hand-written block verbatim, so regenerating a stub
/// that predates `run` only adds lines.
///
/// As with [`SUMMARY_VALUE_TYPE_STUBS`], each body ends with its final
/// line's newline and the renderer adds exactly one more.
const TOOL_SURFACE_STUBS: &[(&str, &str)] = &[
    (
        "class Tool(Generic[C, R_co]):",
        concat!(
            "class Tool(Generic[C, R_co]):\n",
            "    \"\"\"Descriptor for one empiroar CLI tool.\n",
            "\n",
            "    Reaches Python only through the generated `Config.tool()` classmethods and\n",
            "    :func:`tool_by_name`; it is not constructible directly. Identity is the\n",
            "    tool name: descriptors of the same tool compare equal, hash alike, and key\n",
            "    one dict slot.\n",
            "    \"\"\"\n",
            "\n",
            "    @property\n",
            "    def name(self) -> str:\n",
            "        \"\"\"The tool's unique name: the clap token of its subcommand.\"\"\"\n",
            "\n",
            "    @property\n",
            "    def config_type(self) -> type[C]:\n",
            "        \"\"\"The generated config class this tool runs.\"\"\"\n",
            "\n",
            "    def output_path(self, config: C) -> str:\n",
            "        \"\"\"The output path `config` will write.\n",
            "\n",
            "        Args:\n",
            "            config: a config of exactly this tool's `config_type`; anything\n",
            "                else raises `TypeError`.\n",
            "        \"\"\"\n",
            "\n",
            "    def run(self, config: C) -> RunHandle[C, R_co]:\n",
            "        \"\"\"Run `config` through this tool's engine, in process.\n",
            "\n",
            "        One analysis at a time (a concurrent run raises), the\n",
            "        GIL released while the engine runs, and a pending\n",
            "        `KeyboardInterrupt` observed mid-run.\n",
            "\n",
            "        Args:\n",
            "            config: a config of exactly this tool's `config_type`; anything\n",
            "                else raises `TypeError` before any engine work starts.\n",
            "\n",
            "        Returns:\n",
            "            The frozen run handle: the tool, the exact config, the run id\n",
            "            bound before dispatch, and the output path. The run's\n",
            "            tool-specific information is the persisted v2 metadata\n",
            "            envelope.\n",
            "\n",
            "        Raises:\n",
            "            EmpiroarError: If the engine run fails.\n",
            "            KeyboardInterrupt: If the run is cancelled or interrupted.\n",
            "        \"\"\"\n",
        ),
    ),
    (
        "class RunHandle(Generic[C, R_co]):",
        concat!(
            "class RunHandle(Generic[C, R_co]):\n",
            "    \"\"\"The typed result of one `Tool.run` call.\n",
            "\n",
            "    Not constructible from Python: runs are the only source of handles.\n",
            "    The run id is bound before dispatch: the config's `run_id`, or a\n",
            "    generated one. It names the run log and, where the tool writes one,\n",
            "    the run record. A handle carries identity only: the run's\n",
            "    tool-specific information is the persisted v2 metadata envelope,\n",
            "    read back through the results readers.\n",
            "    \"\"\"\n",
            "\n",
            "    @property\n",
            "    def tool(self) -> Tool[C, R_co]:\n",
            "        \"\"\"The tool descriptor that ran the config.\"\"\"\n",
            "\n",
            "    @property\n",
            "    def config(self) -> C:\n",
            "        \"\"\"The exact config object the run consumed.\"\"\"\n",
            "\n",
            "    @property\n",
            "    def run_id(self) -> str:\n",
            "        \"\"\"The run's id, bound before dispatch.\"\"\"\n",
            "\n",
            "    @property\n",
            "    def output_path(self) -> str:\n",
            "        \"\"\"The output path the run wrote (the config's `output`).\"\"\"\n",
        ),
    ),
];

/// Migrate the preserved stub text from the three-arity tool surface to the
/// two-arity one, ahead of [`ensure_tool_surface_stubs`].
///
/// `ensure_tool_surface_stubs` keys its replace-or-insert on the full
/// class header, so a stub that still carries the old
/// `Generic[C, R_co, S_co]` headers would not match the two-arity keys:
/// the surface classes would be *inserted* beside the stale ones instead
/// of replacing them, duplicating `Tool` and `RunHandle`. Running this
/// migration first turns every old spelling into the replacement path.
///
/// The replacements are exact strings — the three-arity spellings as earlier
/// stubs wrote them — so a partially edited stub fails loudly (the header
/// replace then refuses the missing key) rather than being pattern-guessed
/// at. Idempotent by construction: every replacement targets text the
/// first pass's output does not contain.
pub(crate) fn migrate_tool_surface_arity(mut source: String) -> String {
    // The type-parameter comment and TypeVar block: the `S` parameter is gone
    // with the summary side channel; `C` and `R_co` keep their spellings.
    const OLD_TYPEVAR_BLOCK: &str = concat!(
        "# The `Tool` descriptor's type parameters: `C` the config class the tool\n",
        "# runs, `R` the results reader its output feeds (stub-only: the binding lives in\n",
        "# `empiroar.results`), and `S` the run summary a handle would carry. `R` and\n",
        "# `S` exist only in this stub — the runtime class is generic so `Tool[...]`\n",
        "# subscripts at runtime, but it carries no reader state. `C` is invariant\n",
        "# (it appears in both `config_type`'s return and `output_path`'s parameter);\n",
        "# `R` and `S` are covariant, and `S` carries a PEP 696 default of `None`, so\n",
        "# the two-parameter subscripts the summary-less tools use describe the same\n",
        "# type as the explicit three-parameter form.\n",
        "C = TypeVar(\"C\")\n",
        "R_co = TypeVar(\"R_co\", covariant=True)\n",
        "S_co = TypeVar(\"S_co\", covariant=True, default=None)\n",
    );
    const NEW_TYPEVAR_BLOCK: &str = concat!(
        "# The `Tool` descriptor's type parameters: `C` the config class the tool\n",
        "# runs, `R` the results reader its output feeds (stub-only: the binding\n",
        "# lives in `empiroar.results`). `R` exists only in this stub — the runtime\n",
        "# class is generic so `Tool[...]` subscripts at runtime, but it carries\n",
        "# no reader state. `C` is invariant (it appears in both `config_type`'s\n",
        "# return and `output_path`'s parameter); `R` is covariant.\n",
        "C = TypeVar(\"C\")\n",
        "R_co = TypeVar(\"R_co\", covariant=True)\n",
    );
    source = source.replace(OLD_TYPEVAR_BLOCK, NEW_TYPEVAR_BLOCK);
    source = source.replace(
        "class Tool(Generic[C, R_co, S_co]):",
        "class Tool(Generic[C, R_co]):",
    );
    source = source.replace(
        "class RunHandle(Generic[C, R_co, S_co]):",
        "class RunHandle(Generic[C, R_co]):",
    );
    // The preserved protocol and lookup annotations normalize with the
    // surface they feed.
    source = source.replace(
        "    def tool(cls) -> Tool[Any, R_co, Any]:",
        "    def tool(cls) -> Tool[Any, R_co]:",
    );
    source = source.replace(
        "def tool_by_name(name: str) -> Tool[Any, Any, Any]:",
        "def tool_by_name(name: str) -> Tool[Any, Any]:",
    );
    source
}

/// Declare the tool run surface in the stub, replacing each class already
/// present (such as a hand-written `Tool` block without `run`) and inserting the missing
/// ones — `RunHandle` lands between `Tool` and the hand-written `ToolConfig`
/// protocol, directly after the descriptor that returns it.
///
/// Byte-idempotent with the replace path, like
/// [`ensure_summary_value_type_stubs`]: a re-run replaces each class in
/// place and reproduces the same bytes.
fn ensure_tool_surface_stubs(mut source: String) -> Result<String> {
    let mut missing: Vec<&str> = Vec::new();
    for (header, stub) in TOOL_SURFACE_STUBS {
        if source.contains(header) {
            source = replace_class_header(source, header, &format!("{stub}\n"))?;
        } else {
            missing.push(stub);
        }
    }
    if missing.is_empty() {
        return Ok(source);
    }
    let block = missing
        .iter()
        .map(|stub| format!("{stub}\n"))
        .collect::<String>();
    // The hand-written protocol carries bases too, so the anchor must name
    // them; the handle lands directly after the descriptor that returns it.
    let anchor = "\nclass ToolConfig(Protocol[R_co]):";
    if let Some(index) = source.find(anchor) {
        source.insert_str(index + 1, &block);
    } else {
        // Synthetic minimal stubs (the xtask test fixtures) carry no
        // hand-written prologue; appending keeps those fixtures usable. No
        // leading blank line: the next `replace_class` pass over the
        // preceding class would consume it, breaking idempotency.
        if !source.ends_with('\n') {
            source.push('\n');
        }
        source.push_str(&block);
    }
    Ok(source)
}

/// Declare each summary value type in the stub, replacing any class already
/// present and inserting the missing ones before the hand-written
/// `EmpiroarError` class (the anchor the stub has carried since before the
/// tool surface existed; matched without the colon so the class's own
/// spelling cannot break the search).
///
/// Each stub body ends with its final line's newline, so the renderers add
/// exactly one more — a single blank line between classes — and
/// re-rendering a previously inserted block reproduces the same bytes:
/// `replace_class` consumes everything up to the next `class` keyword,
/// separator newlines included, so the replacement must carry its own.
fn ensure_summary_value_type_stubs(mut source: String) -> Result<String> {
    let mut missing: Vec<&str> = Vec::new();
    for (class, stub) in SUMMARY_VALUE_TYPE_STUBS {
        if source.contains(&format!("class {class}:")) {
            source = replace_class(source, class, &format!("{stub}\n"))?;
        } else {
            missing.push(stub);
        }
    }
    if missing.is_empty() {
        return Ok(source);
    }
    let block = missing
        .iter()
        .map(|stub| format!("{stub}\n"))
        .collect::<String>();
    let anchor = "\nclass EmpiroarError";
    if let Some(index) = source.find(anchor) {
        source.insert_str(index + 1, &block);
    } else {
        // Synthetic minimal stubs (the xtask test fixtures) carry no
        // hand-written prologue; appending keeps those fixtures usable. No
        // leading blank line: the next `replace_class` pass over the
        // preceding class would consume it, breaking idempotency.
        if !source.ends_with('\n') {
            source.push('\n');
        }
        source.push_str(&block);
    }
    Ok(source)
}

/// Ruff's default line length; the workspace sets no override.
const RUFF_LINE_LENGTH: usize = 88;

/// One keyword parameter of a generated `__init__`, in the bytes `ruff format`
/// leaves alone: a `Literal[...]` annotation too long for one line is split
/// inside its brackets, members on one line when they fit and one per line
/// with a trailing comma when they do not.
pub(crate) fn optional_parameter(name: &str, ty: &str, default: &str) -> String {
    let line = format!("        {name}: {ty} = {default},");
    let Some(members) = ty
        .strip_prefix("Literal[")
        .and_then(|rest| rest.strip_suffix(']'))
        .filter(|_| line.len() > RUFF_LINE_LENGTH)
    else {
        return line;
    };
    let inner = format!("            {members}");
    let body = if inner.len() > RUFF_LINE_LENGTH {
        members
            .split(", ")
            .map(|member| format!("            {member},"))
            .collect::<Vec<_>>()
            .join("\n")
    } else {
        inner
    };
    format!("        {name}: Literal[\n{body}\n        ] = {default},")
}

pub(crate) fn render_stub_class(
    tool: &ToolDescriptor,
    fields: &[ArgField],
    embed_defaults: &BTreeMap<String, String>,
) -> Result<String> {
    let config = tool.config;
    // The typed `tool()` return: `R` from the table (`None` for a reader-less
    // tool). Every tool is two-arity — a run's tool-specific information is
    // the persisted metadata envelope, so the descriptor carries no summary
    // parameter. (The stub's `S_co` stays declared, defaulted to `None`,
    // until the coordinated arity cutover; a two-parameter subscript
    // describes the same type as the explicit three-parameter form.)
    let results = tool.results.unwrap_or("None");
    let tool_return = format!("Tool[{config}, {results}]");
    // The `tool()` line is emitted in ruff's stub style — no blank line
    // before the next `def` — so `just py-format` and
    // `cargo xtask codegen --check` agree on the same bytes. A return
    // annotation too long for one line is emitted in ruff's wrapped form
    // (the parameter exploded with the magic trailing comma), which is
    // exactly what ruff formats such a line to; 88 is ruff's default line
    // length (the workspace sets no override). No current return crosses
    // it, but a future reader binding may, so the wrapped shape stays the
    // documented twin of the single line.
    let tool_stub = if format!("    def tool(cls) -> {tool_return}: ...").len() > RUFF_LINE_LENGTH {
        format!("    def tool(\n        cls,\n    ) -> {tool_return}: ...")
    } else {
        format!("    def tool(cls) -> {tool_return}: ...")
    };
    // Emit per tool, not in GENERATED_STUB_METHODS: conditional-GWAS wrappers
    // share that block but have no tool descriptor or instance run method.
    let run_return = format!("RunHandle[{config}, {results}]");
    let run_stub = if format!("    def run(self) -> {run_return}: ...").len() > RUFF_LINE_LENGTH {
        format!("    def run(\n        self,\n    ) -> {run_return}: ...")
    } else {
        format!("    def run(self) -> {run_return}: ...")
    };
    let mut all = fields.to_vec();
    all.extend(ArgField::global_cli_fields());
    let properties = all
        .iter()
        .filter(|field| !(config == "ConvertConfig" && field.name == "from"))
        .map(|field| {
            let ty = python_type(field);
            let declaration = if matches!(field.kind(), Kind::Compression) {
                format!("    {}: (\n        {ty}\n    )", field.name)
            } else {
                format!("    {}: {ty}", field.name)
            };
            match &field.summary {
                Some(summary) => format!(
                    "{declaration}\n    \"\"\"{}\"\"\"",
                    summary.replace('\\', "\\\\").replace("\"\"\"", "\\\"\"\"")
                ),
                None => declaration,
            }
        })
        .collect::<Vec<_>>()
        .join("\n");
    let required_parameters = fields
        .iter()
        .filter(|field| required(field))
        .map(|field| {
            format!(
                "        {}: {},",
                field.name,
                constructor_parameter_type(tool, field)
            )
        })
        .collect::<Vec<_>>()
        .join("\n");
    let optional = all
        .iter()
        .filter(|field| !(required(field) || config == "ConvertConfig" && field.name == "from"))
        .map(|field| -> Result<String> {
            let ty = constructor_parameter_type(tool, field);
            let default = py_default(field, embed_defaults)?;
            if matches!(field.kind(), Kind::Compression) {
                let (left, right) = ty.split_once(" | ").expect("compression union type");
                Ok(format!(
                    "        {}: {left}\n        | {right} = {default},",
                    field.name
                ))
            } else {
                Ok(optional_parameter(&field.name, &ty, &default))
            }
        })
        .collect::<Result<Vec<_>>>()?
        .join("\n");
    let reserved = if config == "ConvertConfig" {
        "        **kwargs: object,\n    ) -> None: ...\n    def __getattr__(self, name: Literal[\"from\"]) -> str: ...\n"
    } else {
        "    ) -> None: ...\n"
    };
    Ok(format!(
        "class {config}:\n{properties}\n    input_provenance: dict[str, InputRef]\n\n    @classmethod\n{tool_stub}\n{run_stub}\n    def __init__(\n        self,\n{required_parameters}\n        *,\n{optional}\n        input_provenance: Mapping[str, InputRef] | None = None,\n{reserved}{GENERATED_STUB_METHODS}\n"
    ))
}

/// `replace_class` for classes with bases: the start marker is the full
/// header line (e.g. `class Tool(Generic[C, R_co, S_co]):`), while the end
/// search is the same next `class` / `def` boundary.
fn replace_class_header(mut source: String, header: &str, replacement: &str) -> Result<String> {
    let start = source
        .find(header)
        .with_context(|| format!("stub is missing {header}"))?;
    let rest = &source[start + header.len()..];
    // Boundaries that end this class's replacement range: the next top-level
    // class or function, and the begin marker of the generated settings-stub
    // section. The section may directly follow the last config class, so
    // without the marker boundary a class replacement would consume the
    // marker, orphan the section's tail, and duplicate it on the next run's
    // append. The class/function patterns include their preceding newline
    // (skipped via `+ 1`); the section marker starts with `#` and is its own
    // boundary at `+ 0`.
    let next = [
        rest.find("\nclass ").map(|index| index + 1),
        rest.find("\ndef ").map(|index| index + 1),
        rest.find(&format!("\n{SETTINGS_STUBS_BEGIN}"))
            .map(|index| index + 1),
    ]
    .into_iter()
    .flatten()
    .min()
    .map(|index| start + header.len() + index)
    .unwrap_or(source.len());
    source.replace_range(start..next, replacement);
    Ok(source)
}

/// Seeds an empty `class Config:` header for every table tool the stub does
/// not declare yet, so the `replace_class` pass can render it. The header
/// lands before the first later table tool's class that is present (keeping
/// table order), or is appended when none is.
pub(crate) fn ensure_config_class_headers(mut source: String) -> String {
    for (index, tool) in TOOLS.iter().enumerate() {
        let header = format!("class {}:", tool.config);
        if source.contains(&header) {
            continue;
        }
        let anchor = TOOLS[index + 1..]
            .iter()
            .find_map(|later| source.find(&format!("class {}:", later.config)));
        match anchor {
            Some(position) => source.insert_str(position, &format!("{header}\n")),
            None => {
                // Config classes stay above the settings section. A header
                // after the end marker is rewritten back here, and ruff then
                // drops the blank line that rewrite inserts.
                if let Some(position) = source.find(SETTINGS_STUBS_BEGIN) {
                    let at = source[..position].trim_end_matches('\n').len();
                    source.insert_str(at, &format!("\n\n{header}\n"));
                } else {
                    if !source.ends_with('\n') {
                        source.push('\n');
                    }
                    source.push_str(&format!("\n{header}\n"));
                }
            }
        }
    }
    source
}

fn relocate_classes_before_settings(source: &str) -> String {
    let Some(section) = source.find(SETTINGS_STUBS_BEGIN) else {
        return source.to_string();
    };
    let Some(end_at) = source.rfind(SETTINGS_STUBS_END) else {
        return source.to_string();
    };
    let after = end_at + SETTINGS_STUBS_END.len();
    let stranded = source[after..].trim().trim_start_matches('\n');
    if !stranded.starts_with("class ") {
        return source.to_string();
    }
    let head = source[..section].trim_end_matches('\n');
    let section_text = source[section..after].trim_end_matches('\n');
    format!("{head}\n\n{stranded}\n{section_text}\n")
}

fn replace_class(source: String, class: &str, replacement: &str) -> Result<String> {
    replace_class_header(source, &format!("class {class}:"), replacement)
}

fn add_generated_methods_to_handwritten_class(
    mut source: String,
    class: &str,
    locus_strategy_type: Option<&str>,
) -> Result<String> {
    let start_marker = format!("class {class}:");
    let Some(start) = source.find(&start_marker) else {
        return Ok(source);
    };
    let rest = &source[start + start_marker.len()..];
    // Same boundary set as `replace_class`: the next class, or the begin
    // marker of the generated settings-stub section when the section
    // directly follows the hand-written class (the `+ 1` / `+ 0` split
    // matches the newline-inclusive class pattern vs. the `#` marker).
    let end = [
        rest.find("\nclass ")
            .map(|index| start + start_marker.len() + index + 1),
        rest.find(SETTINGS_STUBS_BEGIN)
            .map(|index| start + start_marker.len() + index),
    ]
    .into_iter()
    .flatten()
    .min()
    .unwrap_or(source.len());
    // Drop any previously appended block before re-appending, so growing
    // `GENERATED_STUB_METHODS` reaches hand-written classes instead of being skipped
    // as already-present.
    let class_end = source[start..end]
        .find("\n    def to_cli_tokens(")
        .map_or_else(
            || source[start..end].trim_end().len(),
            |index| source[start..start + index].trim_end().len(),
        )
        + start;
    let mut declaration = source[start..class_end].to_string();
    if let Some(ty) = locus_strategy_type {
        declaration = declaration
            .lines()
            .map(|line| {
                let trimmed = line.trim_start();
                if let Some(annotation) = trimmed.strip_prefix("locus_strategy: ") {
                    let indent = &line[..line.len() - trimmed.len()];
                    let (_, default) = annotation.split_once(" = ").unwrap_or((annotation, ""));
                    if default.is_empty() {
                        format!("{indent}locus_strategy: {ty}")
                    } else {
                        format!("{indent}locus_strategy: {ty} = {default}")
                    }
                } else {
                    line.to_string()
                }
            })
            .collect::<Vec<_>>()
            .join("\n");
    }
    source.replace_range(
        start..end,
        &format!("{declaration}\n{GENERATED_STUB_METHODS}\n"),
    );
    Ok(source)
}

/// Marker line that opens the generated settings-stub section of the `.pyi`.
pub(crate) const SETTINGS_STUBS_BEGIN: &str =
    "# @generated settings-stubs begin (source: GENERATED_SETTINGS_STUBS in xtask/src/main.rs)";

/// Marker line that closes the generated settings-stub section.
pub(crate) const SETTINGS_STUBS_END: &str = "# @generated settings-stubs end";

/// Stubs for the typed process-settings surface, emitted as
/// one delimited section at the end of `_empiroar.pyi`.
///
/// These declarations are not clap-derived — the settings view lives in the
/// hand-written PyO3 module `pyo3-empiroar/src/settings.rs`, outside the
/// generated `*Config` projections — so unlike the config classes there is
/// nothing to render from `args.rs`. Keeping the text here still honors the
/// repository rule that generated files are never edited by hand: the block
/// is the single source of truth, `cargo xtask codegen` re-emits it
/// idempotently, and `--check` (CI) flags any drift, including deletion.
const GENERATED_SETTINGS_STUBS: &str = r##"# The typed process-settings surface: the hand-written
# PyO3 view, the narrow inspect/configure functions, and the get_logger
# level query, exposed to Python through the wrapper module
# ``empiroar.core.settings``. Unlike the config projections above, these are
# not clap-derived, so the stub text is one fixed generator-owned block
# rather than rendered from ``args.rs``.

class ProcessSettingsError(EmpiroarError):
    """Raised when process settings resolve or apply incorrectly.

    Covers the settings-shaped failures of the typed surface:
    an invalid typed explicit input, a missing or invalid selected settings
    document, an invalid typed environment value, an alias conflict, and
    every typed logging initialization failure raised by the typed run
    preflight (``config.run()``) — an unopenable or remote (URI) log
    file, an unmappable ``EMPIROAR_LOG_LEVEL=NOTSET``, and a later request
    conflicting with the process configuration already applied (refused by
    name). Never a process exit.
    """

class SourcedValue:
    """One resolved process-settings value plus its provenance label.

    ``value`` is the effective value (``int`` count, ``str`` level or policy
    spelling, or ``None`` for an unset ``logging.file``); ``source`` is the
    provenance grammar string: ``"explicit"``, ``"env(NAME)"``,
    ``"yaml(path, key)"``, ``"default"``, or ``"derived"``.
    """

    @property
    def value(self) -> int | str | None:
        """The effective value."""
    @property
    def source(self) -> str:
        """Where the value came from, in the provenance grammar."""

class RuntimeSettings:
    """The resolved ``runtime`` section of a process settings snapshot."""

    @property
    def threads(self) -> SourcedValue:
        """Effective ``runtime.threads`` and its source."""
    @property
    def storage_workers(self) -> SourcedValue:
        """Effective ``runtime.storage_workers`` and its source.

        The only ``derived`` field: ``max(1, effective threads)`` by default.
        """

class BlasSettings:
    """The resolved ``blas`` policy section of a process settings snapshot.

    The value is the policy — ``"auto"`` or an explicit count — not a backend
    promise; application and verification belong to the BLAS resource owner.
    """

    @property
    def threads(self) -> SourcedValue:
        """Effective ``blas.threads`` and its source."""

class LoggingSettings:
    """The resolved ``logging`` section of a process settings snapshot."""

    @property
    def level(self) -> SourcedValue:
        """Unified ``logging.level`` and source, using normalized spelling."""
    @property
    def format(self) -> SourcedValue:
        """Effective ``logging.format`` (``"plain"``/``"json"``) and source."""
    @property
    def target(self) -> SourcedValue:
        """Effective ``logging.target`` (``"stderr"``/``"stdout"``) and source."""
    @property
    def file(self) -> SourcedValue:
        """Effective ``logging.file`` and its source; ``None`` means unset."""

class ProcessSettings:
    """The immutable typed view of one resolved process settings snapshot.

    Built by :func:`inspect_process_settings` and
    :func:`configure_process_settings`; every field carries its effective
    value and source, including the ``"auto"`` BLAS policy and an unset
    ``logging.file``. :meth:`to_dict` renders the exact stable JSON the
    ``empiroar --show-effective-settings`` CLI prints.
    """

    @property
    def quiet(self) -> bool:
        """Echo of the resolution profile that shaped defaults and fallbacks."""
    @property
    def runtime(self) -> RuntimeSettings:
        """The resolved ``runtime`` section."""
    @property
    def blas(self) -> BlasSettings:
        """The resolved ``blas`` policy section."""
    @property
    def logging(self) -> LoggingSettings:
        """The resolved ``logging`` section."""
    def to_dict(self) -> dict[str, Any]:
        """The snapshot as the stable dict the CLI ``--show-effective-settings`` prints."""

def inspect_process_settings(
    *,
    settings_file: str | None = None,
    threads: int | None = None,
    storage_workers: int | None = None,
    blas_threads: int | Literal["auto"] | None = None,
    log_level: str | None = None,
    log_format: str | None = None,
    log_target: str | None = None,
    log_file: str | None = None,
) -> ProcessSettings:
    """Inspect the effective process settings without initializing a resource.

    Resolves the selected ``settings_file`` path plus the typed explicit
    process fields against the captured environment, layered
    ``explicit > env > YAML > default`` through the Rust resolver, and returns
    the immutable snapshot view. A pure query: no logger, Rayon pool,
    storage runtime, or BLAS policy is created, and the selection recorded by
    :func:`configure_process_settings` is neither read nor changed.

    Args:
        settings_file: Explicitly selected settings document (beats
            ``EMPIROAR_SETTINGS_FILE``; empty is an error, never "unset").
        threads: Explicit ``runtime.threads`` override (positive).
        storage_workers: Explicit ``runtime.storage_workers`` override.
        blas_threads: Explicit ``blas.threads`` policy: a positive int or
            the literal ``"auto"``.
        log_level: Unified level, case-insensitive: ``"OFF"``, ``"ERROR"``,
            ``"WARN"``/``"WARNING"``, ``"INFO"``, ``"DEBUG"``, ``"TRACE"``,
            or ``"CRITICAL"``/``"FATAL"``. ``"NOTSET"`` is not a process level.
        log_format: ``"plain"`` or ``"json"``.
        log_target: ``"stderr"`` or ``"stdout"``.
        log_file: Explicit log file path (non-empty, local; a URI is
            refused).

    Returns:
        The resolved snapshot view.

    Raises:
        ProcessSettingsError: Naming the offending input for an empty
            ``settings_file``, a missing or invalid selected document, an
            unknown YAML key, an invalid typed environment value, an alias
            conflict, or an invalid explicit value.
    """
    ...

def configure_process_settings(
    *,
    settings_file: str | None = None,
    threads: int | None = None,
    storage_workers: int | None = None,
    blas_threads: int | Literal["auto"] | None = None,
    log_level: str | None = None,
    log_format: str | None = None,
    log_target: str | None = None,
    log_file: str | None = None,
) -> ProcessSettings:
    """Record the explicit process selection for the typed runs.

    The typed run surface is ``config.run()`` (plus the two
    conditional-GWAS wrappers). Validates the same typed request as
    :func:`inspect_process_settings`
    first (a bad input raises immediately, before anything is recorded),
    records it as the process selection, and returns the resolved view of
    what was recorded. The environment is captured once here, so a later
    ``os.environ`` change cannot leak into the recorded selection; the next
    typed run applies it. Existing process-managed Python loggers update
    immediately; per-logger overrides are preserved. No native resource is
    initialized here, and a
    request conflicting with the process configuration already applied fails
    by name in the run preflight, before work. ``run_cli`` keeps the CLI
    resolution path (argv plus the current environment) and does not consult
    this selection; :func:`inspect_process_settings` is likewise a pure
    query.

    Args: as :func:`inspect_process_settings`.

    Returns:
        The resolved view of the recorded selection.

    Raises:
        ProcessSettingsError: As :func:`inspect_process_settings` — the
            request is validated before anything is recorded.
    """
    ...

def effective_python_log_level() -> str:
    """The Python translation of ``logging.level`` for ``get_logger``.

    Resolves the same request the typed run preflight (``config.run()``)
    would — the recorded process selection when present, otherwise the lazily
    captured environment (including ``EMPIROAR_SETTINGS_FILE``) — and returns
    the translated spelling (``"OFF"``, ``"DEBUG"``, ``"INFO"``, ``"WARNING"``,
    ``"ERROR"``, or ``"CRITICAL"``). ``TRACE`` translates to ``DEBUG``.
    A pure query: no logger, Rayon pool, storage runtime, or BLAS policy is
    initialized. Unrelated process fields are not resolved.

    Raises:
        ValueError: For an invalid or empty ``EMPIROAR_LOG_LEVEL`` value —
            the error ``get_logger`` has always raised for that input.
        ProcessSettingsError: Naming invalid selected YAML. A missing selected
            file is deferred to full inspection or native-run preflight.
    """
    ...

"##;
// The trailing blank line above is load-bearing: ruff format (just py-format)
// requires one blank line between the last function body and the section's
// end-marker comment, so the generated text must already carry it — otherwise
// py-format and `cargo xtask codegen --check` would fight over the file.

/// The assembled settings-stub section: begin marker, block, end marker,
/// with the file's final newline included.
fn settings_stubs_block() -> String {
    format!("{SETTINGS_STUBS_BEGIN}\n{GENERATED_SETTINGS_STUBS}{SETTINGS_STUBS_END}\n")
}

/// Replace or append the generated settings-stub section in the `.pyi`.
///
/// The section is generator-owned exactly like the clap projections, so this
/// repairs every form of drift instead of trusting whatever text the file
/// already carries:
///
/// - **present** (stale or hand-edited): the region from the begin marker
///   through the end marker (or through EOF when the end marker itself is
///   gone) is re-emitted from [`GENERATED_SETTINGS_STUBS`];
/// - **absent** (deleted, or not yet generated): the current block is
///   appended after the existing content, separated by one blank line.
///
/// Both paths produce byte-identical output for an already-current file,
/// which is what keeps `cargo xtask codegen` idempotent and `--check`
/// authoritative for this section too.
fn replace_or_append_settings_stubs(mut source: String) -> String {
    let block = settings_stubs_block();
    let Some(start) = source.find(SETTINGS_STUBS_BEGIN) else {
        // Absent: append after the existing content, normalizing the tail to
        // exactly one trailing newline plus the one blank line separator.
        let mut restored = source.trim_end_matches('\n').to_owned();
        if restored.is_empty() {
            return block;
        }
        restored.push_str("\n\n");
        restored.push_str(&block);
        return restored;
    };
    // Present: cut through the end marker and its newline (or through EOF
    // when the section was truncated mid-way) and re-emit the block.
    let end = match source[start..].rfind(SETTINGS_STUBS_END) {
        Some(offset) => {
            let marker_end = start + offset + SETTINGS_STUBS_END.len();
            match source.as_bytes().get(marker_end) {
                Some(b'\n') => marker_end + 1,
                _ => marker_end,
            }
        }
        None => source.len(),
    };
    source.replace_range(start..end, &block);
    source
}

pub(crate) fn generated_pyi(
    existing: &str,
    args_source: &str,
    defaults_source: &str,
) -> Result<String> {
    let structs = parse_args_structs(args_source)?;
    let embed_defaults = parse_embed_defaults(defaults_source)?;
    let mut output = ensure_config_class_headers(existing.to_string());
    output = relocate_classes_before_settings(&output);
    for tool in &TOOLS {
        output = replace_class(
            output,
            tool.config,
            &render_stub_class(tool, &structs[tool.args], &embed_defaults)?,
        )?;
    }
    // The stub's reader imports must track the `results` bindings the loop
    // above just rendered: the hand-written `TYPE_CHECKING` block is the
    // only import site for the reader classes, so a newly bound reader
    // without this step leaves the stub referencing an undefined name.
    output = ensure_results_reader_imports(output);
    output = ensure_input_ref_import(output);
    output = add_generated_methods_to_handwritten_class(output, "GwasConditionalConfig", None)?;
    let locus_strategy_type = structs
        .get("GwasConditionalLociArgs")
        .and_then(|fields| fields.iter().find(|field| field.name == "locus_strategy"))
        .map(python_type);
    output = add_generated_methods_to_handwritten_class(
        output,
        "GwasConditionalLociConfig",
        locus_strategy_type.as_deref(),
    )?;
    // The run surface: `Tool.run` and `RunHandle` are generated beside
    // the configs, so the stub tracks the extension's pyclasses. The arity
    // migration runs first: the surface ensure keys on the full class
    // headers, so an old three-arity header must already be rewritten or
    // the ensure would insert a duplicate class beside it.
    output = migrate_tool_surface_arity(output);
    output = ensure_tool_surface_stubs(output)?;
    // The summary value types are extension classes: declare them in the stub
    // and stop importing the Python dataclasses for them.
    output = drop_summary_type_imports(output);
    // The records' `from_dict` declarations name `Mapping`; the import must
    // land before the stubs that use it.
    output = ensure_mapping_import(output);
    // `__reduce_ex__` overrides `object.__reduce_ex__`, whose protocol
    // parameter is `SupportsIndex`. An `int` override fails pyright.
    output = ensure_supports_index_import(output);
    // The pheno/MR summary classes are not exposed: drop any previously
    // generated section before the records are ensured, so a stale stub
    // converges rather than carrying declarations for classes the extension
    // does not register.
    output = drop_retired_class_sections(output);
    output = ensure_summary_value_type_stubs(output)?;
    // The module-level run entry points the extension does not register: drop
    // their hand-authored sections so the stub cannot keep declaring a surface
    // the compiled module does not register.
    output = drop_superseded_run_entry_point_stubs(output);
    output = ensure_run_metadata_helper_stubs(output);
    // Last so the appended settings section can never land inside a region
    // the postprocessors above still rewrite.
    output = replace_or_append_settings_stubs(output);
    Ok(output)
}
