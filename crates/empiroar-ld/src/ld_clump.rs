//! `empiroar ld-clump` engine: turn GWAS association p-values plus
//! genotype LD into clumps. The parquet and TSV files are the result
//! contract. The `.clumped` companion reuses the PLINK 1.9 header and is
//! not a drop-in for `TOTAL` or the histogram.
//!
//! ## What clumping is
//!
//! Clumping groups correlated significant variants around independent
//! "lead" (index) signals. An index is the most significant variant in its
//! locus; every other significant variant within `--clump-kb` and above the
//! `--r2` LD threshold is absorbed into that index's clump and
//! removed from further consideration. The result is one clump per
//! independent association.
//!
//! ## Exactness and the two strategies
//!
//! The lead set is the **lexicographically-first maximal independent set**
//! of the per-chromosome conflict graph (vertices: `p <= clump_p1`
//! variants; edges: within `clump_kb` AND `r2 > clump_r2`; priority:
//! `(p asc, seq asc)`). Unlike LD pruning, clumping has a single exact
//! solution, so the two interchangeable strategies behind [`ClumpMode`]
//! produce **identical** clumps:
//!
//! - [`ClumpMode::Greedy`] — the documented single-threaded index sweep
//!   ([`greedy`]).
//! - [`ClumpMode::Parallel`] — deterministic parallel priority-MIS
//!   ([`priority_mis`]); same lead set, independent of thread count.
//!
//! Both feed the shared member-assignment + reporting passes in
//! [`resolve`], so the only difference is how the leads are found.
//!
//! ## Working set
//!
//! Only variants with `p <= clump_p2` participate, so the genotype decode
//! is restricted to that allowlist (reusing the LD-prune
//! [`source`](crate::ld_prune) decode path). The resident set per
//! `(phenotype, sample_set, chromosome)` is therefore small, and the
//! dominant parallel axis is the block decode plus the within-chromosome
//! MIS edge build.

use crate::ld_prune::R2BoundSkip;
use empiroar_genotype_io::decode_io_stats::{DecodeIoSnapshot, PageProbeSnapshot};
use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
use std::collections::{BTreeMap, HashMap, HashSet};
use std::error::Error;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use log::info;
use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use arrow::array::{ArrayRef, Float64Array, StringArray, UInt32Array};
use arrow::datatypes::{DataType, Field, Schema};
use empiroar_parquet::{
    record_batch_by_name, ParquetWriteOptions, PartitionedSchema, PreparedTableWrite,
};
use empiroar_storage::{create_storage_backend, is_remote, StorageBackend, WriteMode};

use crate::ld_prune::model::PreparedVariant;
use crate::ld_prune::source::decode_block_range;
use empiroar_genotype_io::genetic_entity_repo::{BlockPlanRequest, GenotypeRepository};
use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;

mod greedy;
mod model;
mod priority_mis;
mod profile;
mod pvalues;
mod resolve;

#[cfg(test)]
mod tests;

pub use model::{ClumpMode, ClumpOutputLayout};
pub use pvalues::{
    ClumpInput, ClumpUnitKey, DelimitedTextPValueSource, PValueRecord, PValueSource,
    ParquetColumns, ParquetPValueSource, TextColumns,
};
pub use resolve::{Clump, ClumpBins, ClumpMember};

use model::{ChromClumpContext, ChromosomeClumper};

/// Block size used when planning genotype decode for clumping. Matches the
/// LD-prune default so block decode amortises parquet row-group cost.
///
/// Treated as a lower bound rather than an exact size, because the plan is
/// row-group aligned (see the `row_group_aligned` call in the group planner).
const LD_CLUMP_BLOCK_VARIANTS: usize = 4096;

/// Configuration for one `empiroar ld-clump` invocation.
#[derive(Debug, Clone)]
pub struct ClumpConfig {
    /// Path to the input Roar parquet genotype directory.
    pub genetic_data_path: String,
    /// Directory where per-unit clump outputs are written.
    pub output_dir: PathBuf,
    /// Index (lead) significance threshold (PLINK `--clump-p1`).
    pub p1: f64,
    /// Member/reporting significance threshold (PLINK `--clump-p2`).
    pub p2: f64,
    /// Minimum genotypic r² for clump membership (PLINK `--clump-r2`).
    pub r2_threshold: f64,
    /// Clump window in kilobases (PLINK `--clump-kb`).
    pub clump_kb: u32,
    /// Lead-selection strategy.
    pub clump_mode: ClumpMode,
    /// Which pairs skip exact r² because their genotype r² upper bound is
    /// below `r2_threshold`; see [`R2BoundSkip`].
    pub r2_bound_skip: R2BoundSkip,
    /// Optional chromosome allowlist; empty = all chromosomes. Applied at the
    /// p-value source's scan filter (discovery-time partition pruning) as well
    /// as the block plan.
    pub target_chromosomes: Vec<String>,
    /// Output layout for the clump results.
    pub output_layout: ClumpOutputLayout,
    /// How an existing unit is handled. Default is
    /// [`WriteMode::ErrorIfExists`].
    pub write_mode: WriteMode,

    /// LD reference sample subsets keyed by `sample_set_id`. A clump unit
    /// whose `sample_set_id` is absent falls back to [`Self::default_sample_ids`].
    pub sample_sets: Vec<ClumpSampleSet>,
    /// LD reference applied to units whose `sample_set_id` is not in
    /// [`Self::sample_sets`]. `None` means "use every sample in the input
    /// Roar".
    pub default_sample_ids: Option<Vec<String>>,
    /// Variant QC applied while decoding the LD reference. Clumping uses no
    /// MAF/MAC filter by default (PLINK parity); only the zero-variance
    /// auto-drop applies.
    pub variant_qc: SampleSetVariantQcConfig,
}

/// LD reference sample subset for one `sample_set_id`.
#[derive(Debug, Clone)]
pub struct ClumpSampleSet {
    pub sample_set_id: String,
    /// `None` means "use every sample in the input Roar".
    pub sample_ids: Option<Vec<String>>,
}

/// Validate clumping thresholds and their cross-field ordering.
///
/// The two p-value gates take `(0.0, 1.0]` while the r² floor takes the closed
/// `[0.0, 1.0]`, and the asymmetry is deliberate rather than an oversight: an r²
/// floor of `0.0` is the meaningful "impose no LD gate" setting, whereas a
/// p-value *threshold* of `0.0` admits no variant at all, so it would turn the
/// run into a silent no-op — no lead is significant enough to open a clump. `1.0`
/// stays legal on both because "admit everything" is a real request.
///
/// This is the single definition for both entry points. `empiroar ld-clump`
/// reaches it through `validate_config`, and `LdClumpConfig.__init__` through the
/// generated projection, which is what stops the two from drifting: the binding
/// would hand-roll exactly this `(0.0, 1.0]` rule while the engine checked the
/// closed range, so `--clump-p1 0` would pass the CLI and fail in Python.
pub fn validate_clump_parameters(
    p1: f64,
    p2: f64,
    r2_threshold: f64,
    clump_kb: u32,
) -> Result<(), String> {
    if !(0.0..=1.0).contains(&r2_threshold) {
        return Err(format!("r2 must be in [0.0, 1.0], got {r2_threshold}"));
    }
    for (value, field) in [(p1, "clump_p1"), (p2, "clump_p2")] {
        if !(value > 0.0 && value <= 1.0) {
            return Err(format!("{field} must be in (0.0, 1.0], got {value}"));
        }
    }
    if p1 > p2 {
        return Err(format!("clump_p1 ({p1}) must be <= clump_p2 ({p2})"));
    }
    if clump_kb == 0 {
        return Err("clump_kb must be > 0".into());
    }
    Ok(())
}

/// Validate the p-value source selection and, when `--parquet-results` is the
/// source, its column mapping — the single definition shared by the CLI and the
/// `LdClumpConfig.__init__` binding so the two cannot drift.
///
/// Rules:
/// - exactly one of `gwas_results` / `assoc` / `parquet_results` must be set;
/// - a `parquet_results` source requires `parquet_p_field`,
///   `parquet_chrom_field`, and `parquet_pos_field`, plus exactly one of
///   `parquet_variant_id_field` (a pre-formed id) or the
///   `parquet_ref_field` + `parquet_alt_field` pair (compose the id).
///
/// Messages name the Python kwargs; the CLI wraps them with an `ld-clump:`
/// prefix so the flag form is still discoverable.
#[allow(clippy::too_many_arguments)]
pub fn validate_clump_pvalue_source(
    has_gwas_results: bool,
    has_assoc: bool,
    has_parquet_results: bool,
    has_parquet_variant_id_field: bool,
    has_parquet_ref_field: bool,
    has_parquet_alt_field: bool,
    has_parquet_p_field: bool,
    has_parquet_chrom_field: bool,
    has_parquet_pos_field: bool,
) -> Result<(), String> {
    let source_count = [has_gwas_results, has_assoc, has_parquet_results]
        .into_iter()
        .filter(|&set| set)
        .count();
    if source_count != 1 {
        return Err(
            "provide exactly one p-value source: gwas_results, assoc, or parquet_results".into(),
        );
    }
    if !has_parquet_results {
        return Ok(());
    }
    // The id mapping is checked first so a bare `parquet_results` (no columns)
    // is guided to the id field before the other required columns.
    let composes = has_parquet_ref_field || has_parquet_alt_field;
    match (has_parquet_variant_id_field, composes) {
        (true, true) => {
            return Err("map either parquet_variant_id_field or a \
                 parquet_ref_field/parquet_alt_field pair to compose the id, not both"
                .into());
        }
        (false, false) => {
            return Err(
                "parquet_results requires parquet_variant_id_field, or both \
                 parquet_ref_field and parquet_alt_field to compose the id"
                    .into(),
            );
        }
        (false, true) if !(has_parquet_ref_field && has_parquet_alt_field) => {
            return Err(
                "composing a variant id needs both parquet_ref_field and parquet_alt_field".into(),
            );
        }
        _ => {}
    }
    for (present, field) in [
        (has_parquet_p_field, "parquet_p_field"),
        (has_parquet_chrom_field, "parquet_chrom_field"),
        (has_parquet_pos_field, "parquet_pos_field"),
    ] {
        if !present {
            return Err(format!("parquet_results requires {field}"));
        }
    }
    Ok(())
}

/// Per-unit counters returned by the engine and nested under
/// `analysis_specific.units` in the run sidecar.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ClumpUnitSummary {
    pub sample_set_id: String,
    pub phenotype_id: String,
    pub clump_p1: f64,
    pub clump_p2: f64,
    pub clump_r2: f64,
    pub clump_kb: u32,
    pub clump_mode: ClumpMode,
    pub sample_count_for_ld: u32,
    /// Distinct `p <= clump_p2` association records the source yielded for this
    /// unit, before intersecting with the LD panel. The numerator of panel
    /// coverage.
    pub significant_records: usize,
    /// Association variants that matched a panel variant and were decoded (the
    /// working set actually clumped). Equal to [`Self::working_set_variants`];
    /// surfaced under a coverage-oriented name so `panel_matched_variants /
    /// significant_records` reads as the panel coverage fraction.
    pub panel_matched_variants: usize,
    /// Variants with `p <= clump_p2` present in the genotype data (the
    /// working set actually decoded).
    pub working_set_variants: usize,
    pub num_clumps: usize,
    /// Sum over leads of in-window `p <= clump_p2` candidates evaluated for
    /// membership. This is empiroar's own window metric and does **not**
    /// equal PLINK's summed `TOTAL` (which also counts non-significant
    /// r²-correlated neighbours that empiroar never decodes).
    pub sum_in_window_candidates: u64,
    /// Total clumped members. Equals the summed size of PLINK's `SP2` lists.
    pub num_members: usize,
    /// `p < clump_p2` variants that joined no clump.
    pub num_unassigned: usize,
    pub total_comparisons: u64,
    /// In-window pairs skipped during lead selection via the genotype r² bound.
    pub r2_bound_skipped: u64,
    pub elapsed_seconds: f64,
    pub package_version: String,
    pub clumped_at_utc: String,
    /// This unit's clump parquet path, relative to the run's output directory
    /// — the `output_root` its metadata envelope records. Recorded so a
    /// reader can load back exactly the units a single run wrote — clump
    /// runs share one output directory at scale (one file per unit,
    /// accumulated across runs like GWAS), so globbing the directory would
    /// fold in other runs' units. Flat layout:
    /// `<ss>__<pheno>.clumps.parquet`; Hive layout:
    /// `sample_set_id=<ss>/phenotype_id=<pheno>/clumps.parquet`.
    ///
    /// Defaulted so run JSON produced before the path was recorded still
    /// deserializes; a recorded-empty path (older runs, skipped units) reads
    /// as an empty dataset, never as a directory glob.
    #[serde(default)]
    pub parquet_path: String,
}

/// Aggregate per-unit result.
#[derive(Debug, Default)]
struct ClumpUnitResult {
    clumps: Vec<Clump>,
    /// Distinct `p <= p2` records the source yielded for the unit.
    significant_records: usize,
    working_set_variants: usize,
    sum_in_window_candidates: u64,
    num_members: usize,
    num_unassigned: usize,
    total_comparisons: u64,
    r2_bound_skipped: u64,
    sample_count_for_ld: u32,
}

/// Per-unit summaries plus units left untouched by `append-skip-existing`.
///
/// A skipped unit stays in `summaries` with an empty `parquet_path`.
/// `skipped_units` is what a new run id records so that unit is not reported
/// as written.
#[derive(Debug)]
pub struct LdClumpRun {
    pub summaries: Vec<ClumpUnitSummary>,
    pub skipped_units: usize,
}

impl std::ops::Deref for LdClumpRun {
    type Target = [ClumpUnitSummary];

    fn deref(&self) -> &Self::Target {
        &self.summaries
    }
}

/// Run clumping for every `(sample_set, phenotype)` unit the p-value source
/// yields, writing outputs and returning per-unit summaries.
pub fn run_ld_clump(
    repo: &dyn GenotypeRepository,
    repo_total_samples: u32,
    pvalue_source: &dyn PValueSource,
    config: &ClumpConfig,
) -> Result<LdClumpRun, Box<dyn Error>> {
    validate_config(config)?;
    check_cancelled()?;
    let entity_type = repo.genetic_entity_type();
    if !entity_type.is_positional() {
        return Err(format!(
            "ld-clump is defined only for positional entities; dataset entity type is \
             {entity_type}."
        )
        .into());
    }
    let output_storage = open_clump_output_storage(&config.output_dir)?;
    let decode_io_at_start = DecodeIoSnapshot::capture();
    let mut decode_guard = crate::parquet_ld::DecodeStatsGuard {
        started: &decode_io_at_start,
        armed: true,
    };

    // Cheap up-front discovery: plan the unit grid before any rows are read, so
    // selectors have already pruned it and the fan-out sees only the units to
    // clump.
    let unit_keys = pvalue_source.discover_units()?;
    if unit_keys.is_empty() {
        info!(
            "ld-clump: no (sample_set, phenotype) units with p <= {} found",
            config.p2
        );
        return Ok(LdClumpRun {
            summaries: Vec::new(),
            skipped_units: 0,
        });
    }
    info!(
        "ld-clump: discovered {} (sample_set, phenotype) unit(s) to clump",
        unit_keys.len()
    );

    let chrom_filter: Option<HashSet<String>> = if config.target_chromosomes.is_empty() {
        None
    } else {
        Some(config.target_chromosomes.iter().cloned().collect())
    };
    let sample_ids_by_set: HashMap<&str, &Option<Vec<String>>> = config
        .sample_sets
        .iter()
        .map(|s| (s.sample_set_id.as_str(), &s.sample_ids))
        .collect();

    // Group unit keys by sample-set so genotype blocks are planned once per
    // distinct LD subset (invariant: block planning stays per-sample-set and is
    // never moved inside the per-unit loop).
    let mut keys_by_set: BTreeMap<String, Vec<ClumpUnitKey>> = BTreeMap::new();
    for key in unit_keys {
        keys_by_set
            .entry(key.sample_set_id.clone())
            .or_default()
            .push(key);
    }

    let strategy = build_strategy(config.clump_mode);

    // A guard reported once, on the first non-empty unit, if association ids do
    // not overlap the panel at all (the silent "zero clumps" failure mode).
    let overlap_guard = OverlapGuard::default();

    let overall_start = std::time::Instant::now();

    // Flatten the (sample_set -> keys) grid into a single ordered list of prep
    // jobs so the prep phase parallelizes across the whole unit grid, not just
    // within one sample set. Only the subset *size* travels with each job (it is
    // the r² denominator); the subset id list itself stays borrowed from the
    // config, because cloning a 450k-sample id list per unit costs more than the
    // clumping does.
    let prep_jobs: Vec<(ClumpUnitKey, u32)> = keys_by_set
        .into_iter()
        .flat_map(|(sample_set_id, set_keys)| {
            let total_samples_for_ld =
                match sample_ids_for_set(&sample_ids_by_set, config, &sample_set_id) {
                    Some(ids) => ids.len() as u32,
                    None => repo_total_samples,
                };
            set_keys
                .into_iter()
                .map(move |key| (key, total_samples_for_ld))
        })
        .collect();

    let total_units = prep_jobs.len();

    // ---- Phase 1: prep (parallel across units, cheap) --------------------
    //
    // Each closure loads its own unit on demand and immediately reduces it to
    // the compact lookups the clump kernel needs (`p_by_id` / `effect_by_id`),
    // dropping the raw record vector. Peak memory is therefore one unit's
    // `p <= p2` records per *thread* plus the reduced maps per unit, not the raw
    // records of every unit in the batch — which is what makes a batch of
    // hundreds of phenotypes per call viable.
    //
    // Block planning is deliberately *not* done here. It moved to phase 1.5, so
    // a batch of units that share an LD sample subset also shares one plan and
    // one decode of the panel; see [`DecodeGroup`].
    let prep_counter = std::sync::atomic::AtomicUsize::new(0);
    let prepped: Vec<Result<PreppedUnit, Box<dyn Error + Send + Sync>>> = prep_jobs
        .par_iter()
        .map(|(key, total_samples_for_ld)| {
            empiroar_core::cancel::check_cancelled()?;
            let unit =
                pvalue_source
                    .load_unit(key)
                    .map_err(|e| -> Box<dyn Error + Send + Sync> {
                        format!(
                            "ld-clump: failed to load unit '{}' / '{}': {e}",
                            key.sample_set_id, key.phenotype_id
                        )
                        .into()
                    })?;

            let idx = prep_counter.fetch_add(1, std::sync::atomic::Ordering::Relaxed) + 1;
            info!(
                "ld-clump [{idx}/{total_units}]: sample_set='{}' phenotype='{}' \
                 candidate p<=p2 records={} (mode={:?})",
                unit.sample_set_id,
                unit.phenotype_id,
                unit.records.len(),
                config.clump_mode,
            );

            Ok(prep_unit(unit, *total_samples_for_ld))
        })
        .collect();

    let prepped: Vec<PreppedUnit> = prepped
        .into_iter()
        .map(|r| r.map_err(|e| -> Box<dyn Error> { e.to_string().into() }))
        .collect::<Result<_, _>>()?;

    // ---- Phase 1.5: decode groups (block planning, once per group) --------
    //
    // A parquet **data page is the atomic read unit**, and the genotype panel
    // carries one multi-MiB `genotypes` page per row group, so a row group that
    // holds a single wanted variant still costs its whole page. The `RowFilter`
    // the selection plan pushes down suppresses *materialization*, not the page
    // read. Measured on a biobank-scale imputed panel geometry, one phenotype's clump
    // working set (~0.7% of panel rows, but spread over ~37% of the row groups)
    // reads ~231 bytes for every byte it uses.
    //
    // That amplification is why a per-unit plan cannot scale: N phenotypes each
    // independently pull the same ~37% of the panel, so I/O grows linearly in N
    // even though the first unit already covered most of the pages the rest
    // need. A decode group bounds the N. Units that share an LD sample subset
    // are planned against the *union* of their significant variant ids and
    // decode each selected row group **once**; every member then clumps against
    // its own compacted view of the shared variants. The clumps are
    // byte-identical to a per-unit decode (see [`ChromClumpContext`]); only the
    // number of times the panel is read changes.
    let concurrency = rayon::current_num_threads().max(1);
    let mut units_by_set: BTreeMap<&str, Vec<usize>> = BTreeMap::new();
    for (unit_idx, prepped_unit) in prepped.iter().enumerate() {
        units_by_set
            .entry(prepped_unit.sample_set_id.as_str())
            .or_default()
            .push(unit_idx);
    }

    // (sample subset, present-id scope, subset size, member unit indices) per
    // group. The subset is borrowed from the config. The scope is owned so it
    // outlives every parallel `plan_blocks`.
    let group_specs: Vec<(Option<&[String]>, Option<croaring::Bitmap>, u32, Vec<usize>)> =
        units_by_set
            .into_iter()
            .flat_map(|(sample_set_id, members)| {
                let sample_ids = sample_ids_for_set(&sample_ids_by_set, config, sample_set_id);
                let decode_scope = crate::parquet_ld::sample_decode_scope(repo, sample_ids);
                let total_samples_for_ld = prepped[members[0]].total_samples_for_ld;
                plan_decode_groups(
                    sample_set_id,
                    &members,
                    &prepped,
                    total_samples_for_ld,
                    concurrency,
                )
                .into_iter()
                .map(|group| {
                    (
                        sample_ids,
                        decode_scope.clone(),
                        total_samples_for_ld,
                        group,
                    )
                })
                .collect::<Vec<_>>()
            })
            .collect();

    let groups: Vec<Result<DecodeGroup, Box<dyn Error + Send + Sync>>> = group_specs
        .par_iter()
        .enumerate()
        .map(
            |(group_idx, (sample_ids, decode_scope, total_samples_for_ld, members))| {
                let decode_scope = decode_scope.as_ref();
                empiroar_core::cancel::check_cancelled()?;
                // Union of the members' significant variant ids. The strict plan
                // (not `pruning_hint()`) carries both pruning dimensions:
                //   1. `variant_positions_by_chrom`, which drives file- and
                //      row-group-level min/max skipping in `plan_blocks`, and
                //   2. `variant_id_set`, which `plan_blocks` pushes down as a
                //      parquet `RowFilter` so a selected row group materializes the
                //      heavy `genotypes` blob only for wanted rows instead of
                //      decoding every panel variant in the group.
                // On a dense genome-wide panel min/max pruning cannot skip an
                // on-chromosome row group (dense positions -> the bounding box
                // always overlaps), so the RowFilter is what keeps deserialization
                // proportional to the working set.
                let mut union_ids: Vec<String> = Vec::new();
                for &unit_idx in members.iter() {
                    union_ids.extend(prepped[unit_idx].p_by_id.keys().cloned());
                }
                let union_candidates = union_ids.len();
                let selection_plan = VariantSelectionPlan::new(None, Vec::new(), Some(union_ids));
                let union_distinct = selection_plan
                    .variant_id_set()
                    .map(|ids| ids.len())
                    .unwrap_or(0);

                // `row_group_aligned` is what makes the RowFilter above actually
                // apply. Pushdown is only legal for a segment covering a whole row
                // group — a partial segment is served by slicing the decoded rows, and
                // a filter that removes rows breaks that arithmetic — so an unaligned
                // plan silently drops the filter on both row groups every block
                // boundary lands in. With 4096-variant blocks over a 1000-variant
                // row-group panel that is ~40% of touched row groups decoding every
                // genotype payload they hold; measured at 42x the working set's own
                // payload before aligning, 1.6x after.
                let mut request = BlockPlanRequest::new(LD_CLUMP_BLOCK_VARIANTS)
                    .row_group_aligned(true)
                    .with_selection_plan(&selection_plan);
                if let Some(ids) = sample_ids {
                    request = request.with_sample_filter(ids);
                }
                if let Some(scope) = decode_scope {
                    request = request.with_decode_scope(scope);
                }
                let blocks =
                    repo.plan_blocks(&request)
                        .map_err(|e| -> Box<dyn Error + Send + Sync> {
                            format!(
                                "ld-clump: plan_blocks failed for decode group {group_idx} \
                         (sample_set='{}', {} unit(s)): {e}",
                                prepped[members[0]].sample_set_id,
                                members.len()
                            )
                            .into()
                        })?;

                // Own the blocks so they outlive the flat parallel phase (the flat
                // work-list borrows across the whole group vec, not just this
                // closure's stack).
                let mut by_chrom: HashMap<String, Vec<BlockMetadata>> = HashMap::new();
                for block in &blocks {
                    by_chrom
                        .entry(block.chromosome.clone())
                        .or_default()
                        .push(block.clone());
                }
                if let Some(filter) = chrom_filter.as_ref() {
                    by_chrom.retain(|chrom, _| filter.contains(chrom));
                }
                for chrom_blocks in by_chrom.values_mut() {
                    chrom_blocks.sort_by_key(|b: &BlockMetadata| b.block_index);
                }
                let selected_blocks: usize = by_chrom.values().map(|b| b.len()).sum();
                info!(
                "ld-clump: decode group {group_idx} sample_set='{}' units={} union working set \
                 {union_distinct} distinct id(s) of {union_candidates} per-unit id(s) \
                 ({:.2}x sharing) -> {selected_blocks} block(s) across {} chromosome(s) after \
                 position pruning",
                prepped[members[0]].sample_set_id,
                members.len(),
                union_candidates as f64 / union_distinct.max(1) as f64,
                by_chrom.len(),
            );

                Ok(DecodeGroup {
                    total_samples_for_ld: *total_samples_for_ld,
                    unit_indices: members.clone(),
                    by_chrom,
                    selection_plan,
                })
            },
        )
        .collect();

    let groups: Vec<DecodeGroup> = groups
        .into_iter()
        .map(|r| r.map_err(|e| -> Box<dyn Error> { e.to_string().into() }))
        .collect::<Result<_, _>>()?;

    // ---- Phase 2: flat parallel shared decode + clump --------------------
    //
    // One global work-list of `(decode group, chromosome)` jobs under a single
    // `par_iter`, so rayon keeps all cores fed until the last dense chromosome
    // finishes regardless of group boundaries — a slow group does not strand
    // the pool at the tail. Each job decodes its chromosome's union working set
    // once and then fans its member units out over rayon as well; the nested
    // `par_iter` composes via work-stealing, so even a single-group batch (the
    // maximum-sharing case) still uses every core for the r² work.
    let jobs: Vec<(usize, &str)> = groups
        .iter()
        .enumerate()
        .flat_map(|(gi, group)| group.by_chrom.keys().map(move |c| (gi, c.as_str())))
        .collect();

    // Decode-I/O counters are process-cumulative, so the only bracket that is
    // exact under concurrency is one spanning the entire parallel region. Summing
    // per-job brackets inflates every total by the mean concurrency (see
    // `profile::report`).
    let io_before_phase2 = profile::enabled().then(DecodeIoSnapshot::capture);
    let page_probe_before = profile::enabled().then(PageProbeSnapshot::capture);
    let phase2_start = std::time::Instant::now();
    let chrom_outcomes: Vec<(usize, ChromOutcome)> = jobs
        .par_iter()
        .flat_map_iter(|(group_idx, chrom)| {
            clump_group_chrom(
                *group_idx,
                &groups[*group_idx],
                &prepped,
                chrom,
                config,
                strategy.as_ref(),
            )
        })
        .collect();
    profile::report(phase2_start.elapsed(), io_before_phase2, page_probe_before);

    // ---- Phase 3: reduce + write (per unit, after the parallel region) ---
    //
    // Bucket the chromosome outcomes back by unit, then aggregate, sort, build
    // the summary, and write. Writes run in parallel over units too: the hive
    // layout writes disjoint partitions and the flat layout writes disjoint
    // filename prefixes, so there is no contention.
    let mut outcomes_by_unit: Vec<Vec<ChromOutcome>> =
        (0..prepped.len()).map(|_| Vec::new()).collect();
    for (unit_idx, outcome) in chrom_outcomes {
        outcomes_by_unit[unit_idx].push(outcome);
    }

    let summaries: Vec<Result<(ClumpUnitSummary, bool), Box<dyn Error + Send + Sync>>> = prepped
        .par_iter()
        .zip(outcomes_by_unit.into_par_iter())
        .map(|(prepped_unit, outcomes)| {
            empiroar_core::cancel::check_cancelled()?;
            let result = reduce_unit(prepped_unit, outcomes);
            overlap_guard.observe(prepped_unit, &result);
            let elapsed = prepped_unit.prep_started.elapsed().as_secs_f64();

            let summary = ClumpUnitSummary {
                sample_set_id: prepped_unit.sample_set_id.clone(),
                phenotype_id: prepped_unit.phenotype_id.clone(),
                clump_p1: config.p1,
                clump_p2: config.p2,
                clump_r2: config.r2_threshold,
                clump_kb: config.clump_kb,
                clump_mode: config.clump_mode,
                sample_count_for_ld: result.sample_count_for_ld,
                significant_records: result.significant_records,
                panel_matched_variants: result.working_set_variants,
                working_set_variants: result.working_set_variants,
                num_clumps: result.clumps.len(),
                sum_in_window_candidates: result.sum_in_window_candidates,
                num_members: result.num_members,
                num_unassigned: result.num_unassigned,
                total_comparisons: result.total_comparisons,
                r2_bound_skipped: result.r2_bound_skipped,
                elapsed_seconds: elapsed,
                package_version: empiroar_runtime::package_version().to_string(),
                clumped_at_utc: chrono::Utc::now().to_rfc3339(),
                parquet_path: unit_relative_parquet_path(
                    config.output_layout,
                    &prepped_unit.sample_set_id,
                    &prepped_unit.phenotype_id,
                ),
            };

            info!(
                "ld-clump: '{}' / '{}' -> {} clumps, {} members, {} unassigned, \
                 {}/{} panel-matched ({:.2}s)",
                prepped_unit.sample_set_id,
                prepped_unit.phenotype_id,
                summary.num_clumps,
                summary.num_members,
                summary.num_unassigned,
                summary.panel_matched_variants,
                summary.significant_records,
                elapsed,
            );

            let written = write_unit_outputs(
                config,
                output_storage.as_ref(),
                &prepped_unit.sample_set_id,
                &prepped_unit.phenotype_id,
                &result.clumps,
            )
            .map_err(|e| -> Box<dyn Error + Send + Sync> {
                format!("ld-clump: failed to write unit outputs: {e}").into()
            })?;
            let mut summary = summary;
            let skipped = written.is_none();
            summary.parquet_path = written.unwrap_or_default();
            Ok((summary, skipped))
        })
        .collect();

    let finished: Vec<(ClumpUnitSummary, bool)> = summaries
        .into_iter()
        .map(|r| r.map_err(|e| -> Box<dyn Error> { e.to_string().into() }))
        .collect::<Result<_, _>>()?;
    let skipped_units = finished.iter().filter(|(_, skipped)| *skipped).count();
    let mut summaries: Vec<ClumpUnitSummary> =
        finished.into_iter().map(|(summary, _)| summary).collect();

    // Stable, run-independent order of the returned summaries (and the JSON
    // array surfaced through pyo3): the flat parallel phases complete in
    // scheduler-dependent order, so sort by unit key before returning.
    summaries.sort_by(|a, b| {
        a.sample_set_id
            .cmp(&b.sample_set_id)
            .then(a.phenotype_id.cmp(&b.phenotype_id))
    });

    info!(
        "ld-clump: {} unit(s) clumped ({} skipped) in {:.2}s",
        summaries.len(),
        skipped_units,
        overall_start.elapsed().as_secs_f64()
    );
    decode_guard.armed = false;
    crate::parquet_ld::log_decode_stats(&decode_io_at_start);
    Ok(LdClumpRun {
        summaries,
        skipped_units,
    })
}

fn check_cancelled() -> Result<(), Box<dyn Error>> {
    if empiroar_core::cancel::is_cancelled() {
        Err(Box::new(empiroar_core::cancel::Cancelled))
    } else {
        Ok(())
    }
}

/// One-shot loud warning when the first non-empty unit's association ids do not
/// overlap the LD panel at all — the silent "zero clumps everywhere" failure
/// mode, almost always a `chr`-prefix or ref/alt-orientation id-convention
/// mismatch between the summary statistics and the panel.
#[derive(Default)]
struct OverlapGuard {
    fired: std::sync::atomic::AtomicBool,
}

impl OverlapGuard {
    fn observe(&self, prepped: &PreppedUnit, result: &ClumpUnitResult) {
        // Only meaningful on a unit that actually had significant records: an
        // empty unit says nothing about id conventions.
        if result.significant_records == 0 || result.working_set_variants > 0 {
            return;
        }
        // First unit to hit zero overlap despite having significant records.
        if self
            .fired
            .compare_exchange(
                false,
                true,
                std::sync::atomic::Ordering::SeqCst,
                std::sync::atomic::Ordering::SeqCst,
            )
            .is_err()
        {
            return;
        }
        let sample_id = prepped.example_variant_id.as_deref().unwrap_or("<none>");
        log::warn!(
            "ld-clump: unit '{}' / '{}' has {} significant association records but ZERO of them \
             matched a panel variant. The association ids likely do not match the panel's id \
             convention (e.g. 'chr1:…' vs '1:…', or a ref/alt orientation difference). Example \
             association id: '{}'. All units will yield no clumps until the ids align.",
            prepped.sample_set_id,
            prepped.phenotype_id,
            result.significant_records,
            sample_id,
        );
    }
}

fn validate_config(config: &ClumpConfig) -> Result<(), Box<dyn Error>> {
    validate_clump_parameters(config.p1, config.p2, config.r2_threshold, config.clump_kb)
        .map_err(Into::into)
}

fn build_strategy(mode: ClumpMode) -> Box<dyn ChromosomeClumper> {
    match mode {
        ClumpMode::Greedy => Box::new(greedy::GreedyClumper),
        ClumpMode::Parallel => Box::new(priority_mis::PriorityMisClumper),
    }
}

/// A unit prepped for the flat clump phase.
///
/// Holds only what the per-chromosome kernel and the summary need, so a large
/// batch of units can be resident at once: the raw `p <= p2` record vector is
/// dropped at the end of [`prep_unit`] and only the deduped per-variant lookups
/// survive. On a phenome-wide run that vector is the dominant per-unit cost
/// (~100 bytes x every significant record), and none of it is read after prep.
///
/// Block plans live on the [`DecodeGroup`] this unit belongs to, not here: a
/// group of units shares one plan and one decode of the panel.
struct PreppedUnit {
    sample_set_id: String,
    phenotype_id: String,
    total_samples_for_ld: u32,
    /// Most-significant p-value per variant id (dedup keeps the smallest). Its
    /// key set *is* this unit's working-set allowlist — both are built from the
    /// unit's significant records — so it doubles as the membership filter that
    /// carves the unit's view out of a shared decode.
    p_by_id: HashMap<String, f64>,
    /// Effect size in lockstep with the retained (most significant) p-value.
    effect_by_id: HashMap<String, Option<f64>>,
    /// Distinct significant records for this unit (dedup by id): the coverage
    /// numerator, independent of whether they are in the panel.
    significant_records: usize,
    /// Largest per-chromosome significant-record count, an upper bound on the
    /// variants one `(unit, chromosome)` decode can hold. Feeds the decode-group
    /// memory sizing in [`plan_decode_groups`]; not otherwise used.
    max_chrom_records: usize,
    /// One association id, kept only for the zero-overlap diagnostic in
    /// [`OverlapGuard`] once the records are gone.
    example_variant_id: Option<String>,
    /// Start of this unit's prep, used to approximate per-unit wall time in the
    /// flattened flow (elapsed is metadata only).
    prep_started: std::time::Instant,
}

/// Build a [`PreppedUnit`] from a loaded unit, then drop the unit's raw records.
/// Runs in the prep phase (parallel across units); no genotype decode and no
/// block planning happen here.
fn prep_unit(unit: ClumpInput, total_samples_for_ld: u32) -> PreppedUnit {
    let prep_started = std::time::Instant::now();
    let mut p_by_id: HashMap<String, f64> = HashMap::with_capacity(unit.records.len());
    // Effect size keyed by variant id, kept in lockstep with the retained
    // (most significant) p-value so the lead output reports the effect of the
    // same record that decided the lead p-value.
    let mut effect_by_id: HashMap<String, Option<f64>> = HashMap::with_capacity(unit.records.len());
    for r in &unit.records {
        // Keep the most significant p-value if a variant id repeats.
        let mut is_new_best = false;
        p_by_id
            .entry(r.variant_id.clone())
            .and_modify(|p| {
                if r.p_value < *p {
                    *p = r.p_value;
                    is_new_best = true;
                }
            })
            .or_insert_with(|| {
                is_new_best = true;
                r.p_value
            });
        if is_new_best {
            effect_by_id.insert(r.variant_id.clone(), r.effect_size);
        }
    }
    let significant_records = p_by_id.len();
    let example_variant_id = unit.records.first().map(|r| r.variant_id.clone());
    // Upper bound on the variants a single (unit, chromosome) decode can yield.
    // Scoped so the borrow of `unit.records` ends before the fields move out.
    let max_chrom_records = {
        let mut records_by_chrom: HashMap<&str, usize> = HashMap::new();
        for r in &unit.records {
            *records_by_chrom.entry(r.chrom.as_str()).or_insert(0) += 1;
        }
        records_by_chrom.values().copied().max().unwrap_or(0)
    };

    // `unit.records` is dropped on return: `p_by_id` / `effect_by_id` carry
    // everything the clump kernel needs, and the raw vector is much the larger.
    PreppedUnit {
        sample_set_id: unit.sample_set_id,
        phenotype_id: unit.phenotype_id,
        total_samples_for_ld,
        p_by_id,
        effect_by_id,
        significant_records,
        max_chrom_records,
        example_variant_id,
        prep_started,
    }
}

/// A set of units that share one decode of the panel.
///
/// Members share an LD sample subset — so the decoded genotypes, and the MAF/QC
/// derived from them, are identical for all of them — and are planned against
/// the *union* of their significant variant ids. Phase 2 decodes a chromosome's
/// union working set once per group; each member then clumps against a compacted
/// borrow view of just its own variants, so the clumps are byte-identical to a
/// per-unit decode.
struct DecodeGroup {
    /// Samples in the LD subset — the r² denominator, shared by all members.
    total_samples_for_ld: u32,
    /// Indices into the prepped-unit vector.
    unit_indices: Vec<usize>,
    /// Union block plan grouped by chromosome, `block_index`-ordered.
    by_chrom: HashMap<String, Vec<BlockMetadata>>,
    /// The plan the blocks were selected with. Retained because its
    /// `variant_id_set` *is* the group's union allowlist, so the decode's
    /// post-filter needs no second copy of the ids.
    selection_plan: VariantSelectionPlan,
}

/// Pin the number of units per shared decode group. A positive integer wins over
/// the [`DECODE_MEMORY_BUDGET_MB_ENV`] derivation; `1` restores the historical
/// one-decode-per-unit behaviour.
const DECODE_GROUP_UNITS_ENV: &str = "EMPIROAR_LD_CLUMP_DECODE_GROUP";
/// Resident-genotype budget (MiB) the derived decode-group size targets.
const DECODE_MEMORY_BUDGET_MB_ENV: &str = "EMPIROAR_LD_CLUMP_DECODE_MEMORY_MB";
/// Fraction of detected system RAM the decode budget defaults to.
///
/// The decoded genotypes are by far the largest allocation in a clump run —
/// sumstats frames are per-unit and small, and the r2 kernels work in place over
/// the borrowed payloads — so half of RAM is a defensible default. The other
/// half absorbs the transient parquet read buffers, the panel-position index,
/// and whatever else shares the node.
const DECODE_MEMORY_BUDGET_RAM_FRACTION: f64 = 0.5;
/// Budget used when system RAM cannot be detected. Deliberately small: an
/// under-sized budget only costs I/O amortization, whereas an over-sized one on
/// an unknown machine risks the OOM killer mid-run.
const FALLBACK_DECODE_MEMORY_BUDGET_MB: usize = 8 * 1024;
/// Resident bytes per (variant, sample) for a decoded roaring genotype.
///
/// Panel-dependent, and the spread is wide: 0.0167 B/sample/variant on a
/// sparser imputed panel (7.54 KiB of roaring payload per variant) and
/// 0.0441 on a denser one (19.47 KiB/variant, measured over a chromosome of
/// ~225k variants x ~450k samples). This constant sits above
/// the denser measurement so the derivation does not under-budget there; the
/// real safety margin comes from [`plan_decode_groups`] costing a group's union
/// working set as if the members were **disjoint**, which overstates it by the
/// overlap factor (2-5x on correlated phenotypes).
///
/// # Known to be low for clumping, deliberately unchanged
///
/// Both calibrations above average over *all* panel variants. A clump working set
/// is not an average sample of the panel: it is the variants that reached
/// `clump_p2`, which are overwhelmingly common variants, and a common variant's
/// roaring bitmap is dense where a rare variant's is a small array container. A
/// 4-unit phenome-wide run over the denser panel (~450k samples) materialised
/// 302,650 variants carrying 29.5 GB of decoded payload — **97.5 KiB/variant, or
/// 0.216 B/sample/variant, 4.3x this constant**. So the budget under-models
/// resident bytes for exactly the workload it sizes.
///
/// It is left at 0.05 because correcting it alone would be half a fix and would
/// shrink groups ~4.3x (proportionally more panel passes). The other half is the
/// `job_concurrency * max_chrom_records` term in [`plan_decode_groups`], which is
/// pessimistic in the opposite direction: the in-flight jobs are `job_concurrency`
/// *distinct* chromosomes, not that many copies of the worst one, so summing 16
/// different chromosomes is ~1.8x less than 16x chr1. The two errors partly
/// cancel, and the residual is a RAM-vs-panel-passes trade-off that wants a
/// deliberate decision plus an OOM-margin measurement, not a constant bump.
const DECODE_BYTES_PER_SAMPLE_PER_VARIANT: f64 = 0.05;

/// Default resident-genotype budget in MiB: a fraction of detected system RAM,
/// or [`FALLBACK_DECODE_MEMORY_BUDGET_MB`] when detection fails.
///
/// A flat default cannot work here. The budget divided by
/// `job_concurrency * worst_chrom_records * bytes_per_variant` *is* the decode
/// group size, so a fixed 8 GiB silently pinned phenome-wide runs on
/// large-working-set panels to groups of ~2 — reading the panel ~4,000 times for
/// an 8,000-phenotype run where a 128 GiB node affords groups of ~19.
fn default_decode_memory_budget_mb() -> usize {
    match empiroar_runtime::run_metadata::detect_total_ram_bytes() {
        Some(total_bytes) => {
            let budget_mb = (total_bytes as f64 * DECODE_MEMORY_BUDGET_RAM_FRACTION
                / (1024.0 * 1024.0)) as usize;
            budget_mb.max(FALLBACK_DECODE_MEMORY_BUDGET_MB)
        }
        None => FALLBACK_DECODE_MEMORY_BUDGET_MB,
    }
}

/// Positive-integer env override, or `None` when unset/blank/unparseable.
fn env_positive_usize(key: &str) -> Option<usize> {
    std::env::var(key)
        .ok()?
        .trim()
        .parse::<usize>()
        .ok()
        .filter(|v| *v > 0)
}

/// The LD sample subset for one `sample_set_id`, borrowed from the config.
/// `None` means "every sample in the panel".
fn sample_ids_for_set<'a>(
    by_set: &HashMap<&str, &'a Option<Vec<String>>>,
    config: &'a ClumpConfig,
    sample_set_id: &str,
) -> Option<&'a [String]> {
    match by_set.get(sample_set_id) {
        Some(ids) => (*ids).as_deref(),
        None => config.default_sample_ids.as_deref(),
    }
}

/// Partition one LD sample subset's units into shared decode groups.
///
/// A group is the I/O amortization unit — it reads each selected row group once
/// instead of once per member — and simultaneously the peak-memory multiplier,
/// because a `(group, chromosome)` job holds the group's whole union working set
/// for that chromosome while its members clump. Bigger is strictly better for
/// I/O and strictly worse for RSS, so groups are packed against a
/// resident-genotype budget expressed as a **record cap** per in-flight job:
///
/// ```text
/// cap_records = budget / (job_concurrency * subset_samples * bytes_per_sample_per_variant)
/// ```
///
/// `job_concurrency` is how many `(group, chromosome)` jobs rayon can have in
/// flight, and `bytes_per_variant` scales with the subset size — a 5k-sample
/// subset and a 450k-sample subset differ ~90x per variant, so a fixed unit
/// count would be wrong for one of them.
///
/// # Why pack rather than divide
///
/// The obvious implementation — derive one group size from the subset's worst
/// unit, then chunk — is defeated by a single outlier. Phenome-wide hit counts
/// are heavy-tailed, so one phenotype with a huge `max_chrom_records` drives the
/// derived size to 1 for *every* unit in the subset, including the thousands of
/// small ones, and the shared decode silently degenerates to a per-unit decode.
/// Modelling an 8,000-phenotype run over a dense imputed panel (~450k samples,
/// lognormal working sets, one outlier at ~353k records on its worst
/// chromosome): global-worst chunking yields groups of 1 and 8,000 panel passes,
/// whereas packing yields 1,075 passes at a 32 GiB budget and 520 at 64 GiB.
///
/// So members are sorted by `max_chrom_records` descending and packed greedily,
/// each group sized by *its own* worst member. Heavy units cluster into small
/// groups and the long tail packs into large ones. Sorting descending is what
/// makes the greedy step correct: the head of the remaining list is the group's
/// worst member, so `cap_records / worst` is exactly how many it can hold.
///
/// Ties break on unit index so the partition is deterministic. Group composition
/// does not affect any reported statistic — each member clumps against a
/// compacted borrow view of only its own working set — it only decides which
/// decode a unit rides along with.
fn plan_decode_groups(
    sample_set_id: &str,
    members: &[usize],
    prepped: &[PreppedUnit],
    total_samples_for_ld: u32,
    job_concurrency: usize,
) -> Vec<Vec<usize>> {
    let n_units = members.len();
    if n_units <= 1 {
        return vec![members.to_vec()];
    }

    // A pin keeps the original unit order so `=1` is exactly the historical
    // one-decode-per-unit behaviour, byte-for-byte.
    if let Some(pinned) = env_positive_usize(DECODE_GROUP_UNITS_ENV) {
        let size = pinned.min(n_units);
        info!(
            "ld-clump: sample_set='{sample_set_id}' {n_units} unit(s) -> shared decode groups of \
             <={size} unit(s) ({DECODE_GROUP_UNITS_ENV} override)"
        );
        return members.chunks(size).map(<[usize]>::to_vec).collect();
    }

    let (budget_mb, budget_source) = match env_positive_usize(DECODE_MEMORY_BUDGET_MB_ENV) {
        Some(explicit) => (explicit, "explicit"),
        None => (
            default_decode_memory_budget_mb(),
            "auto, ~50% of detected RAM",
        ),
    };
    let budget_bytes = budget_mb as f64 * 1024.0 * 1024.0;
    let bytes_per_record =
        (total_samples_for_ld.max(1) as f64 * DECODE_BYTES_PER_SAMPLE_PER_VARIANT).max(1.0);
    let cap_records = budget_bytes / (job_concurrency as f64 * bytes_per_record);

    let mut ordered: Vec<usize> = members.to_vec();
    ordered.sort_by_key(|&unit_idx| {
        (
            std::cmp::Reverse(prepped[unit_idx].max_chrom_records),
            unit_idx,
        )
    });

    let mut groups: Vec<Vec<usize>> = Vec::new();
    let mut cursor = 0;
    while cursor < ordered.len() {
        // Sorted descending, so the head bounds the whole group's per-member
        // resident set.
        let worst_records = prepped[ordered[cursor]].max_chrom_records.max(1) as f64;
        let take =
            ((cap_records / worst_records).floor().max(1.0) as usize).min(ordered.len() - cursor);
        groups.push(ordered[cursor..cursor + take].to_vec());
        cursor += take;
    }

    let largest = groups.iter().map(Vec::len).max().unwrap_or(0);
    let smallest = groups.iter().map(Vec::len).min().unwrap_or(0);
    let worst_records_overall = ordered
        .first()
        .map(|&unit_idx| prepped[unit_idx].max_chrom_records)
        .unwrap_or(0);
    info!(
        "ld-clump: sample_set='{sample_set_id}' {n_units} unit(s) -> {} shared decode group(s) \
         (largest {largest} unit(s), smallest {smallest}), so each selected row group is read once \
         per group instead of once per unit. Sizing: {budget_mb} MiB budget ({budget_source}), \
         {job_concurrency}-way job concurrency, {total_samples_for_ld} sample(s) -> \
         {cap_records:.0} record(s) resident per in-flight job; heaviest unit has \
         {worst_records_overall} record(s) on one chromosome. Override with \
         {DECODE_GROUP_UNITS_ENV} or {DECODE_MEMORY_BUDGET_MB_ENV}.",
        groups.len(),
    );
    groups
}

/// Phase 3 reduce: aggregate a unit's per-chromosome outcomes into a single
/// [`ClumpUnitResult`], sorting clumps into deterministic genome order.
fn reduce_unit(prepped: &PreppedUnit, outcomes: Vec<ChromOutcome>) -> ClumpUnitResult {
    let mut result = ClumpUnitResult {
        sample_count_for_ld: prepped.total_samples_for_ld,
        significant_records: prepped.significant_records,
        ..Default::default()
    };
    for outcome in outcomes {
        result.working_set_variants += outcome.working_set_variants;
        result.sum_in_window_candidates += outcome.sum_in_window_candidates;
        result.num_members += outcome.num_members;
        result.num_unassigned += outcome.num_unassigned;
        result.total_comparisons += outcome.comparisons;
        result.r2_bound_skipped += outcome.r2_bound_skipped;
        result.clumps.extend(outcome.clumps);
    }

    // Deterministic genome order, independent of the order chromosome jobs
    // completed: chromosome sort key, then lead position.
    result.clumps.sort_by(|a, b| {
        empiroar_core::chromosome::sort_key(&a.chrom)
            .cmp(&empiroar_core::chromosome::sort_key(&b.chrom))
            .then(a.chrom.cmp(&b.chrom))
            .then(a.lead_position.cmp(&b.lead_position))
            .then(a.lead_variant_id.cmp(&b.lead_variant_id))
    });
    result
}

/// Per-chromosome clumping outcome.
struct ChromOutcome {
    clumps: Vec<Clump>,
    working_set_variants: usize,
    sum_in_window_candidates: u64,
    num_members: usize,
    num_unassigned: usize,
    comparisons: u64,
    r2_bound_skipped: u64,
}

/// Phase 2 kernel: decode one chromosome's union working set for a decode group
/// **once**, then clump every member unit against it. Returns `(unit index,
/// outcome)` pairs for the members that had variants on this chromosome.
///
/// This is where the I/O amortization happens: `decode_block_range` runs once per
/// `(group, chromosome)` instead of once per `(unit, chromosome)`, so the parquet
/// pages behind the group's selected row groups are read once for the whole
/// group. Because the panel's `genotypes` column carries one multi-MiB page per
/// row group and the clump working set is sparse within it, that read — not the
/// r² kernel — is what a phenome-wide clump run spends its wall clock on.
fn clump_group_chrom(
    group_idx: usize,
    group: &DecodeGroup,
    prepped: &[PreppedUnit],
    chrom: &str,
    config: &ClumpConfig,
    strategy: &dyn ChromosomeClumper,
) -> Vec<(usize, ChromOutcome)> {
    // Abandon the job before its decode rather than mid-flight: the reduce phase
    // re-checks and fails the run, so the dropped outcomes are never written.
    if empiroar_core::cancel::is_cancelled() {
        return Vec::new();
    }
    let Some(blocks_for_chrom) = group.by_chrom.get(chrom) else {
        return Vec::new();
    };
    let Some(union_allowlist) = group.selection_plan.variant_id_set() else {
        return Vec::new();
    };
    let job_start = std::time::Instant::now();
    // `decode_block_range` takes borrows; the owned blocks live in the decode
    // group for the whole flat phase, so a cheap borrow slice suffices here.
    let block_refs: Vec<&BlockMetadata> = blocks_for_chrom.iter().collect();
    let decode_guard = profile::start(profile::Phase::Decode);
    let per_block = decode_block_range(
        chrom,
        &block_refs,
        0,
        block_refs.len(),
        &config.variant_qc,
        group.total_samples_for_ld,
        Some(union_allowlist),
        false, // dense fast path off: sparse working set, croaring kernel suffices
        false,
    );

    // The shared, position-sorted union working set. `PreparedVariant::seq` is
    // deliberately left untouched: `seq` is per-unit in the compacted views
    // below, and nothing in the clump path reads the field.
    let mut shared: Vec<PreparedVariant> = per_block.into_iter().flatten().collect();
    if shared.is_empty() {
        return Vec::new();
    }
    shared.sort_by_key(|v| v.position);
    let decode_elapsed = decode_guard.elapsed();
    drop(decode_guard);
    let working_set = shared.len();

    let bp_radius = (config.clump_kb as u64) * 1000 - 1;
    let kernel_start = std::time::Instant::now();
    let outcomes: Vec<(usize, ChromOutcome)> = group
        .unit_indices
        .par_iter()
        .filter_map(|&unit_idx| {
            clump_unit_chrom(
                &prepped[unit_idx],
                chrom,
                &shared,
                bp_radius,
                config,
                strategy,
            )
            .map(|outcome| (unit_idx, outcome))
        })
        .collect();
    let kernel_elapsed = kernel_start.elapsed();

    profile::record_job(
        group_idx,
        chrom,
        group.unit_indices.len(),
        block_refs.len(),
        working_set,
        decode_elapsed,
        kernel_elapsed,
        job_start.elapsed(),
    );
    outcomes
}

/// Clump one unit's share of a chromosome that its decode group already decoded.
///
/// The unit gets a *compacted borrow view* of the shared variants: exactly its
/// own working set, still in ascending position order, re-indexed from 0. That
/// compaction is what keeps every reported statistic identical to a per-unit
/// decode — `window_bounds`, `in_window_candidates = hi - lo`, `comparisons`,
/// `r2_bound_skipped` and the lead set itself all see precisely the variants a
/// per-unit decode would have produced — while the multi-KB roaring payloads are
/// never copied.
fn clump_unit_chrom(
    prepped: &PreppedUnit,
    chrom: &str,
    shared: &[PreparedVariant],
    bp_radius: u64,
    config: &ClumpConfig,
    strategy: &dyn ChromosomeClumper,
) -> Option<ChromOutcome> {
    // `p_by_id`'s key set *is* this unit's allowlist, so membership is the
    // filter and the p-value lookups below cannot miss.
    let variants: Vec<&PreparedVariant> = shared
        .iter()
        .filter(|v| prepped.p_by_id.contains_key(v.genotype.variant_id.as_str()))
        .collect();
    let n = variants.len();
    if n == 0 {
        return None;
    }

    let mut p_by_seq = Vec::with_capacity(n);
    let mut effect_by_seq: Vec<Option<f64>> = Vec::with_capacity(n);
    let mut lead_eligible = Vec::with_capacity(n);
    for v in &variants {
        let p = prepped.p_by_id[v.genotype.variant_id.as_str()];
        p_by_seq.push(p);
        effect_by_seq.push(
            prepped
                .effect_by_id
                .get(v.genotype.variant_id.as_str())
                .copied()
                .flatten(),
        );
        lead_eligible.push(p <= config.p1);
    }

    let ctx = ChromClumpContext {
        chrom,
        variants: &variants,
        p_by_seq: &p_by_seq,
        effect_by_seq: &effect_by_seq,
        lead_eligible: &lead_eligible,
        total_samples: prepped.total_samples_for_ld,
        bp_radius,
        r2_threshold: config.r2_threshold,
        r2_bound_skip: config.r2_bound_skip,
    };

    let select_guard = profile::start(profile::Phase::Select);
    let leads = strategy.select_leads(&ctx);
    drop(select_guard);
    let assign_guard = profile::start(profile::Phase::Assign);
    let resolved = resolve::assign_clumps(&ctx, &leads.is_lead, config.p2);
    drop(assign_guard);
    let sum_in_window_candidates = resolved
        .clumps
        .iter()
        .map(|c| c.in_window_candidates as u64)
        .sum();

    Some(ChromOutcome {
        working_set_variants: n,
        sum_in_window_candidates,
        num_members: resolved.assigned_members,
        num_unassigned: resolved.unassigned,
        comparisons: leads.comparisons + resolved.comparisons,
        r2_bound_skipped: leads.r2_bound_skipped,
        clumps: resolved.clumps,
    })
}

// --- output writers ---

/// This unit's clump parquet path, relative to the output directory, for the
/// configured layout. Deterministic from `(unit, layout)` — independent of the
/// clumping result — so the summary can record it before the write. The writers
/// derive their own paths from the same sanitizers, so the two stay in lockstep.
fn unit_relative_parquet_path(
    layout: ClumpOutputLayout,
    sample_set_id: &str,
    phenotype_id: &str,
) -> String {
    match layout {
        ClumpOutputLayout::Flat => format!(
            "{}__{}.clumps.parquet",
            sanitize_filename(sample_set_id),
            sanitize_filename(phenotype_id)
        ),
        ClumpOutputLayout::Hive => format!(
            "sample_set_id={}/phenotype_id={}/clumps.parquet",
            sanitize_partition(sample_set_id),
            sanitize_partition(phenotype_id)
        ),
    }
}

fn open_clump_output_storage(output_dir: &Path) -> Result<Arc<dyn StorageBackend>, Box<dyn Error>> {
    let uri = output_dir.to_string_lossy();
    if !is_remote(&uri) {
        std::fs::create_dir_all(output_dir).map_err(|e| {
            format!(
                "ld-clump: failed to create output directory '{}': {e}",
                output_dir.display()
            )
        })?;
    }
    // A remote output consumes the accepted storage policy; a local
    // output never consults the owner.
    create_storage_backend(&uri).map_err(|e| e.to_string().into())
}

fn write_unit_outputs(
    config: &ClumpConfig,
    storage: &dyn StorageBackend,
    sample_set_id: &str,
    phenotype_id: &str,
    clumps: &[Clump],
) -> Result<Option<String>, Box<dyn Error>> {
    let root = config.output_dir.to_str().ok_or_else(|| {
        format!(
            "ld-clump output directory is not valid UTF-8: {}",
            config.output_dir.display()
        )
    })?;
    let (dir, stem, relative_dir) = match config.output_layout {
        ClumpOutputLayout::Flat => {
            let prefix = format!(
                "{}__{}",
                sanitize_filename(sample_set_id),
                sanitize_filename(phenotype_id)
            );
            (root.to_string(), format!("{prefix}.clumps"), String::new())
        }
        ClumpOutputLayout::Hive => {
            let sample_set = empiroar_storage::partition_encoding::build_partition_segment(
                "sample_set_id",
                sanitize_partition(sample_set_id).as_str(),
            )?;
            let phenotype = empiroar_storage::partition_encoding::build_partition_segment(
                "phenotype_id",
                sanitize_partition(phenotype_id).as_str(),
            )?;
            let dir = storage.join_path(&storage.join_path(root, &sample_set), &phenotype);
            (
                dir,
                "clumps".to_string(),
                format!("{sample_set}/{phenotype}"),
            )
        }
    };
    let parquet_name = format!("{stem}.parquet");
    let parquet_path = storage.join_path(&dir, &parquet_name);
    // The unit is the unnumbered parquet file; directory occupancy must not decide skip or refuse.
    match config.write_mode {
        WriteMode::AppendSkipExisting
            if storage
                .file_exists(&parquet_path)
                .map_err(|err| err.to_string())? =>
        {
            info!("ld-clump: skipping existing unit {sample_set_id}/{phenotype_id}");
            return Ok(None);
        }
        WriteMode::Overwrite => remove_unit_stem_files(storage, &dir, &stem)?,
        _ => {}
    }
    prepare_clump_parquet(storage, &parquet_path, config.write_mode)?;
    // The user's write mode was applied to this unit's file above; the
    // exact-file constructor only prepares the slot, so directory occupancy
    // is never a signal and no other unit's files in `dir` are touched.
    let prepared = PreparedTableWrite::exact_file(
        storage,
        &dir,
        &parquet_name,
        &PartitionedSchema::from_file(make_ld_clump_schema(), &[])?,
    )?;
    let written_name = prepared.file_name().to_string();
    let relative = if relative_dir.is_empty() {
        written_name.clone()
    } else {
        format!("{relative_dir}/{written_name}")
    };
    let tsv_name = written_name.replace(".parquet", ".tsv");
    let clumped_name = clumped_companion(&written_name);
    write_object(
        storage,
        &storage.join_path(&dir, &tsv_name),
        clumps_tsv_bytes(clumps),
    )?;
    let batch = clumps_record_batch(clumps)?;
    prepared.write(
        storage,
        std::slice::from_ref(&batch),
        &ParquetWriteOptions::default(),
    )?;
    write_object(
        storage,
        &storage.join_path(&dir, &clumped_name),
        plink_clumped_bytes(clumps),
    )?;
    info!(
        "ld-clump: wrote {} ({} clumps)",
        storage.join_path(&dir, &written_name),
        clumps.len()
    );
    Ok(Some(relative))
}

/// Apply write mode to one clump parquet file; directory creation is the
/// exact-file constructor's job.
///
/// A missing file proceeds. `overwrite` has already removed
/// this unit's stem. `error-if-exists` refuses the file about to be written.
/// `append-skip-existing` has already returned when the unnumbered parquet
/// exists. Directory occupancy is not a signal.
/// Flat default keeps the historical `{unit}.clumped` name. A numbered part and
/// the hive `clumps.parquet` name keep the parquet stem so the three files stay
/// aligned.
fn clumped_companion(parquet_name: &str) -> String {
    if let Some(prefix) = parquet_name.strip_suffix(".clumps.parquet") {
        return format!("{prefix}.clumped");
    }
    parquet_name.replace(".parquet", ".clumped")
}

/// Files that belong to this unit's stem: the unnumbered trio and every
/// `{stem}.part-<n>.parquet|.tsv|.clumped`. Another phenotype's stem is left
/// alone. Hive units share a partition directory, so this is not `remove_dir_all`.
/// A name that is not there is already gone: GCS reports that as NotFound.
fn remove_unit_stem_files(
    storage: &dyn StorageBackend,
    dir: &str,
    stem: &str,
) -> Result<(), Box<dyn Error>> {
    let mut names = vec![
        format!("{stem}.parquet"),
        format!("{stem}.tsv"),
        clumped_companion(&format!("{stem}.parquet")),
    ];
    let part_prefix = format!("{stem}.part-");
    for name in storage.list_directory(dir).map_err(|err| err.to_string())? {
        let Some(rest) = name.strip_prefix(&part_prefix) else {
            continue;
        };
        let Some((index, ext)) = rest.split_once('.') else {
            continue;
        };
        if index.parse::<u64>().is_ok() && matches!(ext, "parquet" | "tsv" | "clumped") {
            names.push(name);
        }
    }
    for name in names {
        let path = storage.join_path(dir, &name);
        // Local remove is missing-tolerant. GCS delete of an absent object is
        // NotFound, so a partial unit (parquet without its companions) must
        // not fail overwrite.
        if !storage.file_exists(&path).map_err(|err| err.to_string())? {
            continue;
        }
        storage.remove_file(&path).map_err(|err| err.to_string())?;
    }
    Ok(())
}

/// Apply the user's write mode to this one unit's parquet file.
///
/// Only `error-if-exists` needs a check here: refusing the file about to
/// be written. The other modes were already handled by the caller, and
/// directory creation belongs to [`PreparedTableWrite::exact_file`], which
/// runs right after this check — one owner, so no unit pays for a second
/// `create_dir_all`.
fn prepare_clump_parquet(
    storage: &dyn StorageBackend,
    parquet_path: &str,
    mode: WriteMode,
) -> Result<(), Box<dyn Error>> {
    let exists = storage
        .file_exists(parquet_path)
        .map_err(|err| err.to_string())?;
    if mode == WriteMode::ErrorIfExists && exists {
        return Err(format!("ld-clump output already exists: {parquet_path}").into());
    }
    Ok(())
}

/// Native per-clump TSV (one row per lead).
fn clumps_tsv_bytes(clumps: &[Clump]) -> Vec<u8> {
    let mut out = String::from(
        "chrom\tlead_variant_id\tlead_position\tlead_p_value\tlead_effect_size\tin_window_candidates\tn_clumped\tnsig\ts05\ts01\ts001\ts0001\tmembers\n",
    );
    for c in clumps {
        let members = format_member_list(c);
        let lead_effect = match c.lead_effect_size {
            Some(e) => format!("{e:.6e}"),
            None => String::new(),
        };
        out.push_str(&format!(
            "{}\t{}\t{}\t{:.6e}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            c.chrom,
            c.lead_variant_id,
            c.lead_position,
            c.lead_p_value,
            lead_effect,
            c.in_window_candidates,
            c.n_clumped(),
            c.bins.nsig,
            c.bins.s05,
            c.bins.s01,
            c.bins.s001,
            c.bins.s0001,
            members,
        ));
    }
    out.into_bytes()
}

/// `.clumped` text with the PLINK 1.9 header.
///
/// `F` is `1` because the run has one p-value source. Each `SP2` entry is
/// the variant id immediately followed by `(1)`; that `(1)` is the PLINK
/// file number, not an r². `TOTAL` is the assigned-member count, and the
/// histogram bins only those members. PLINK's `TOTAL` also counts
/// r² partners with `p >= --clump-p2`, which this run never loads, so the
/// file is not a drop-in comparison.
fn plink_clumped_bytes(clumps: &[Clump]) -> Vec<u8> {
    let mut out = String::from(" CHR\tF\tSNP\tBP\tP\tTOTAL\tNSIG\tS05\tS01\tS001\tS0001\tSP2\n");
    for c in clumps {
        let sp2 = if c.members.is_empty() {
            "NONE".to_string()
        } else {
            c.members
                .iter()
                .map(|m| format!("{}(1)", m.variant_id))
                .collect::<Vec<_>>()
                .join(",")
        };
        let chr_num = empiroar_core::chromosome::sort_key(&c.chrom);
        out.push_str(&format!(
            "{}\t1\t{}\t{}\t{:.3e}\t{}\t{}\t{}\t{}\t{}\t{}\t{}\n",
            chr_num,
            c.lead_variant_id,
            c.lead_position,
            c.lead_p_value,
            c.n_clumped(),
            c.bins.nsig,
            c.bins.s05,
            c.bins.s01,
            c.bins.s001,
            c.bins.s0001,
            sp2,
        ));
    }
    out.into_bytes()
}

fn format_member_list(c: &Clump) -> String {
    if c.members.is_empty() {
        return String::new();
    }
    c.members
        .iter()
        .map(|m| format!("{}({:.4})", m.variant_id, m.r2))
        .collect::<Vec<_>>()
        .join(",")
}

/// Arrow schema of the native per-clump parquet (one row per lead).
///
/// One row per clump lead. `members` is a comma-separated `id(r2)` list
/// (see [`format_member_list`]); `nsig`/`s05`/`s01`/`s001`/`s0001` are the
/// PLINK significance histogram bins.
pub fn make_ld_clump_schema() -> Arc<Schema> {
    Arc::new(Schema::new(vec![
        Field::new("chrom", DataType::Utf8, false),
        Field::new("lead_variant_id", DataType::Utf8, false),
        Field::new("lead_position", DataType::UInt32, false),
        Field::new("lead_p_value", DataType::Float64, false),
        // Nullable: only populated when the p-value source maps an
        // effect-size column (e.g. `--parquet-effect-size-field`).
        Field::new("lead_effect_size", DataType::Float64, true),
        Field::new("in_window_candidates", DataType::UInt32, false),
        Field::new("n_clumped", DataType::UInt32, false),
        Field::new("nsig", DataType::UInt32, false),
        Field::new("s05", DataType::UInt32, false),
        Field::new("s01", DataType::UInt32, false),
        Field::new("s001", DataType::UInt32, false),
        Field::new("s0001", DataType::UInt32, false),
        Field::new("members", DataType::Utf8, false),
    ]))
}

fn write_object(
    storage: &dyn StorageBackend,
    uri: &str,
    bytes: Vec<u8>,
) -> Result<(), Box<dyn Error>> {
    storage.write_file(uri, bytes).map_err(|e| e.to_string())?;
    Ok(())
}

/// Build the one-row-per-lead clump [`arrow::record_batch::RecordBatch`], shared
/// by the flat and Hive writers so the column set has one definition.
fn clumps_record_batch(
    clumps: &[Clump],
) -> Result<arrow::record_batch::RecordBatch, Box<dyn Error>> {
    let schema = make_ld_clump_schema();

    let chrom: ArrayRef = Arc::new(StringArray::from(
        clumps.iter().map(|c| c.chrom.as_str()).collect::<Vec<_>>(),
    ));
    let lead_id: ArrayRef = Arc::new(StringArray::from(
        clumps
            .iter()
            .map(|c| c.lead_variant_id.as_str())
            .collect::<Vec<_>>(),
    ));
    let lead_pos: ArrayRef = Arc::new(UInt32Array::from(
        clumps
            .iter()
            .map(|c| c.lead_position as u32)
            .collect::<Vec<_>>(),
    ));
    let lead_p: ArrayRef = Arc::new(Float64Array::from(
        clumps.iter().map(|c| c.lead_p_value).collect::<Vec<_>>(),
    ));
    let lead_effect: ArrayRef = Arc::new(Float64Array::from(
        clumps
            .iter()
            .map(|c| c.lead_effect_size)
            .collect::<Vec<_>>(),
    ));
    let in_window_candidates: ArrayRef = Arc::new(UInt32Array::from(
        clumps
            .iter()
            .map(|c| c.in_window_candidates)
            .collect::<Vec<_>>(),
    ));
    let n_clumped: ArrayRef = Arc::new(UInt32Array::from(
        clumps
            .iter()
            .map(|c| c.n_clumped() as u32)
            .collect::<Vec<_>>(),
    ));
    let nsig: ArrayRef = Arc::new(UInt32Array::from(
        clumps
            .iter()
            .map(|c| c.bins.nsig as u32)
            .collect::<Vec<_>>(),
    ));
    let s05: ArrayRef = Arc::new(UInt32Array::from(
        clumps.iter().map(|c| c.bins.s05 as u32).collect::<Vec<_>>(),
    ));
    let s01: ArrayRef = Arc::new(UInt32Array::from(
        clumps.iter().map(|c| c.bins.s01 as u32).collect::<Vec<_>>(),
    ));
    let s001: ArrayRef = Arc::new(UInt32Array::from(
        clumps
            .iter()
            .map(|c| c.bins.s001 as u32)
            .collect::<Vec<_>>(),
    ));
    let s0001: ArrayRef = Arc::new(UInt32Array::from(
        clumps
            .iter()
            .map(|c| c.bins.s0001 as u32)
            .collect::<Vec<_>>(),
    ));
    let members: ArrayRef = Arc::new(StringArray::from(
        clumps.iter().map(format_member_list).collect::<Vec<_>>(),
    ));

    // By name, not by position: `nsig`, `s05`, `s01`, `s001`, `s0001` are five
    // consecutive UInt32 columns, so a positional `RecordBatch::try_new` would
    // accept any permutation of them and silently mislabel the significance
    // histogram.
    let batch = record_batch_by_name(
        &schema,
        vec![
            ("chrom", chrom),
            ("lead_variant_id", lead_id),
            ("lead_position", lead_pos),
            ("lead_p_value", lead_p),
            ("lead_effect_size", lead_effect),
            ("in_window_candidates", in_window_candidates),
            ("n_clumped", n_clumped),
            ("nsig", nsig),
            ("s05", s05),
            ("s01", s01),
            ("s001", s001),
            ("s0001", s0001),
            ("members", members),
        ],
    )?;
    Ok(batch)
}

/// Filesystem-safe form of an id: keep alphanumerics + dataset-friendly
/// punctuation, replace everything else with `_`.
fn sanitize_filename(raw: &str) -> String {
    raw.chars()
        .map(|c| match c {
            c if c.is_ascii_alphanumeric() => c,
            '-' | '_' | '.' | '=' => c,
            _ => '_',
        })
        .collect()
}

/// Partition-value form of an id: same policy as [`sanitize_filename`] but
/// without `=` (which would be misread as a nested partition segment).
fn sanitize_partition(raw: &str) -> String {
    raw.chars()
        .map(|c| match c {
            c if c.is_ascii_alphanumeric() => c,
            '-' | '_' | '.' => c,
            _ => '_',
        })
        .collect()
}
