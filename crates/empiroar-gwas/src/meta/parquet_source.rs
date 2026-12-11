//! Replay-mode source: read a partitioned empiroar GWAS Parquet tree and
//! drive a [`MetaSink`] with column-projected `MetaInputRow` batches.
//!
//! This is the offline counterpart to the inline observer. The seam at the
//! sink is the same; only the row-source side is different.
//!
//! # Reused primitives
//!
//! - [`ParquetFileLoader`](crate::genetic_entity_repo::ParquetFileLoader)
//!   handles unified local-and-GCS Parquet reads. Replay opens each object
//!   by footer range and decodes one bounded batch of one row group at a
//!   time. A remote data read is a range GET, not a whole-object download.
//! - When `--target-chromosomes` or `--phenotypes` is set, discover walks
//!   Hive prefixes with [`StorageBackend::list_directory`], the same
//!   delimiter listing `experimental gwas-filter` uses. A selected
//!   chromosome or phenotype is a prefix, so an unselected directory is not
//!   listed and its footer is not read. A selected leaf level is built into
//!   paths rather than found by listing its parent. Independent listings run
//!   a bounded number at a time. A requested value missing from one cohort
//!   is skipped. A name no cohort wrote a parquet for is logged and dropped.
//!   It is an error only when every requested name on that axis is absent.
//!   A repeated name is selected once.
//!   The writer emits `sample_set_id/phenotype_id/chrom`; a cohort whose next
//!   level is `chrom=` is the older `sample_set_id/chrom/phenotype_id`. Each
//!   cohort walks both orders over its own children, so a cohort that holds
//!   both reads both, as on the prefix list. A leaf still lists every
//!   `*.parquet` in that directory. A Hive-named regular file lists empty.
//!   With both filters omitted, discover uses one
//!   [`StorageBackend::list_all_objects_with_prefix`] of the root: delimiter
//!   calls per directory are the expensive path on a full tree. It keeps only
//!   objects at the depth the walk lists,
//!   `sample_set_id=X/{phenotype_id=P/chrom=C | chrom=C/phenotype_id=P}/F.parquet`;
//!   a parquet deeper or shallower than that is ignored on both paths.
//!   Neither path calls `list_directory` on `metadata/` or `read_file`s a
//!   sidecar. The unfiltered path parses only `sample_set_id=*/<hive child>/...`
//!   objects, so `metadata/` and `logs/` are never parsed. Discover does not
//!   refuse `minor_legacy` or `pending`.
//! - [`parquet::arrow::ProjectionMask::leaves`] decodes only the columns
//!   the meta sink reads (up to 18 columns of the GWAS schema, including
//!   `effect_allele`, the 2x2 contingency cells, and `min_cell_count` needed
//!   for Fisher-exact SE back-calculation and the `meta_mcc` output).
//!   `p_value` and `error_kind` are projected when the file wrote them, so a
//!   null emitted headline is not pooled; a reduced schema that omitted them
//!   is still readable. `effect_allele` is required.
//!
//! # Cohort order
//!
//! `InverseVarianceFE::render_direction` emits the per-cohort direction
//! string in `cohort_idx` order. Object-store list ordering is not that
//! order. Slot order does not come from a sidecar.
//!
//! Slot order is `cohort_filter` when the caller set `--cohorts`. A listed
//! id with no partition keeps its slot, is logged, and is recorded on the
//! sidecar. It contributes `?` and does not shift the ids after it. The run
//! fails when none of the listed ids remain, and when `--require-all-cohorts`
//! is set and any listed id has no partition. An empty or repeated list is an
//! error. When the filter is omitted, slots are every `sample_set_id`
//! directory with a `phenotype_id=` or `chrom=` child, in alphabetical order,
//! including one with no partition for the chromosome or phenotype
//! selection. Both discover paths apply that rule; a listed id without such
//! a child is absent. The paths give the same slots with one exception: the
//! unfiltered prefix list sees only objects, so on any backend a cohort whose
//! Hive directories hold no file is not slotted by it, while the filtered
//! walk, which lists directories, may slot it. One info line states that
//! order. A leaf subdirectory whose name ends in `.parquet`, such as a
//! Spark-style `chrom=C/part.parquet/`, is planned by the filtered walk but
//! not by the unfiltered listing; its footer cannot be read, so the walk's
//! discover refuses the run before any write. Discover does not open `metadata/` and does
//! not read a GWAS sidecar.
//!
//! # Firth standard error
//!
//! Replay recomputes the LRT width (`|beta| / sqrt(chi_square)`) for every
//! cohort. It does not read `analysis_specific.parameters.firth_se`. A
//! cohort whose stored SE was the curvature SE is recomputed. The recorded
//! policy is `lrt_recomputed`. `firth_se_sources` names the no-sidecar
//! recovery column (`chi_square`, `p_value`, `mixed`), never `stored_wald`
//! or `certified_lrt`. The headline-column refusal still applies unless
//! `--allow-missing-headline-columns` is set.
//!
//! # Parallelism and memory
//!
//! Replay overlaps `(chrom, phenotype_id)` groups up to the resident-group
//! cap, `min(threads, 4)`. `--threads` sizes that cap and the staging writer
//! pool. It does not start one worker per core. Each group owns one
//! position merge. A variant is emitted when its position is strictly below
//! every cohort file's next unread position. A leaf with several parquet
//! files keeps one cursor per file, so one finished file does not release a
//! variant another file of that cohort has not emitted.
//!
//! The merge key is `position`; `genetic_entity_id` pools rows within one
//! position. Each cohort file feeds the merge one decoded batch at a time
//! (8,192 rows by default), and each feed goes to the open file with the
//! smallest next position. A fresh GWAS leaf is in non-decreasing position
//! order, so it streams: drained rows are stored as they leave the merge,
//! and a sorted group holds about one batch per file, not the chromosome.
//! A repeated boundary position stays held until a later cursor moves past
//! it, and its copies collapse in one pool. Order inside one batch is free.
//! A file with a row or next position strictly behind an earlier batch's
//! greatest position, such as a leaf compaction appended to, drops the
//! window, deletes any staged batches from that pass, and re-reads every
//! cohort file from row group 0 through the same batch reader. Every row
//! group is decoded. A footer skip is not used: production GWAS files
//! include `p_value`, and parquet omits NaN from min/max, so the footer
//! cannot prove the headline gate is quiet. The re-read holds that one
//! unsorted group for the second pass only. A band past 250,000 unresolved
//! variants spills to a local run under the sink's run-scoped staging
//! directory and is merged at group end; a sorted tree does not reach it.
//! Row values match a serial full-group drain. A group that did not spill
//! writes its `(phenotype_id, chrom)` file in `(position, genetic_entity_id)`
//! order on either path; variants at or below the greatest spilled position
//! are written at group end. One variant id at two positions while both are
//! held in memory fails the group. A group that fails or is cancelled
//! deletes the rows it staged.
//!
//! Each row-group open and each batch read takes a permit from a
//! process-wide GET budget (default 16). Discover reads every footer for
//! its schema checks and keeps only column presence. A file whose suffix
//! read fails at discover fails finish, named by path with its error, before
//! anything is written. The scheduler reads a group's footers again shortly
//! before that group opens, outside the GET budget, and passes them into the
//! row-group reader. A footer read that fails or panics then fails its
//! group, and so does a footer whose `p_value`, `error_kind`, or
//! `chi_square` presence differs from what discover gated.
//! `--threads` sizes the resident-group cap, not one worker per core.
//! Inline meta streams without this scheduler; only the meta replay an
//! `append-skip-existing` GWAS resume runs uses it.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;
use std::sync::Arc;

use log::{info, warn};

use crate::meta::cohort_resolver::CohortResolver;
use crate::meta::metadata::FirthSeProvenance;
use crate::meta::sink::MetaSink;
use empiroar_genotype_io::genetic_entity_repo::ParquetFileLoader;
use empiroar_storage::partition_columns::{CHROM, PHENOTYPE_ID, SAMPLE_SET_ID};
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::StorageBackend;

mod arrow_batch;
mod cohort;
#[cfg(test)]
mod recording_store;
mod row_view;
mod scheduler;

use crate::meta::replay_schedule::ReplaySchedule;
use cohort::{
    check_firth_se_recoverable, cohort_file_schemas, resolve_cohort_set, CohortFileSchema,
    CohortListing, ColumnPresence, PartialEntry,
};
use rayon::prelude::*;
use scheduler::drive_scheduled;

pub use scheduler::DriveStats;
pub(crate) use scheduler::UndiscardedStagedRows;

/// Delimiter listings in flight at once on the Hive walk. Each is one
/// object-store round trip, so a walk over thousands of phenotype
/// directories is bound by latency, not bandwidth.
const LIST_CONCURRENCY: usize = 16;

/// Keep parquet leaves under `root` and resolve the cohort slots.
///
/// Both chromosome and phenotype empty is one prefix list of the root: a
/// delimiter call per directory is the expensive path on a full tree. A
/// selection on either axis walks Hive prefixes. Slots resolve before the
/// axis checks, so a `--cohorts` list whose every id is absent names those
/// ids, not an axis the walk never opened, and an axis error carries the
/// `--cohorts` warnings. A requested phenotype or
/// chromosome no cohort wrote a parquet for is logged and dropped. It is an
/// error only when every requested name on that axis is absent. A repeated
/// chromosome or phenotype is selected once.
fn list_partitions(
    root: &str,
    storage: &dyn StorageBackend,
    cohort_filter: Option<&[String]>,
    chromosomes: &[String],
    phenotypes: &[String],
) -> Result<
    (
        BTreeMap<String, Vec<PartialEntry>>,
        Vec<String>,
        Vec<String>,
    ),
    Box<dyn Error>,
> {
    let chromosomes = distinct(chromosomes);
    let phenotypes = distinct(phenotypes);
    let cohorts = cohort_filter.unwrap_or(&[]);
    let listing = if chromosomes.is_empty() && phenotypes.is_empty() {
        list_flat_partitions(root, storage, cohorts)?
    } else {
        list_hive_partitions(root, storage, cohorts, &chromosomes, &phenotypes)?
    };
    let (slots, warnings) = resolve_cohort_set(&listing, cohort_filter)?;
    if listing.seen.is_empty() {
        return Err(no_partitions_under(root));
    }
    require_requested_somewhere(&listing.entries, root, PHENOTYPE_ID, &phenotypes, |entry| {
        entry.phenotype_id.as_str()
    })
    .and_then(|()| {
        require_requested_somewhere(&listing.entries, root, CHROM, &chromosomes, |entry| {
            entry.chrom.as_str()
        })
    })
    .map_err(|axis_error| with_cohort_warnings(axis_error, &warnings))?;
    Ok((listing.entries, slots, warnings))
}

/// `error` followed by the `--cohorts` warnings, which the caller never
/// logs once listing fails.
fn with_cohort_warnings(error: Box<dyn Error>, warnings: &[String]) -> Box<dyn Error> {
    if warnings.is_empty() {
        return error;
    }
    format!("{error}; {}", warnings.join("; ")).into()
}

/// The error for a root that holds no replay leaf.
fn no_partitions_under(root: &str) -> Box<dyn Error> {
    format!(
        "no `sample_set_id=*/phenotype_id=*/chrom=*/*.parquet` or \
         `sample_set_id=*/chrom=*/phenotype_id=*/*.parquet` files found under '{root}'"
    )
    .into()
}

/// `values` in first-seen order, each once.
fn distinct(values: &[String]) -> Vec<String> {
    let mut seen = BTreeSet::new();
    values
        .iter()
        .filter(|value| seen.insert(value.as_str()))
        .cloned()
        .collect()
}

/// A supplied `--cohorts` list names at least one id, each once. The
/// resolver keeps one index per name, so a repeat would leave an empty slot.
fn check_cohort_filter(filter: &[String]) -> Result<(), Box<dyn Error>> {
    if filter.is_empty() {
        return Err("cohort filter must not be empty when supplied".into());
    }
    let mut seen = BTreeSet::new();
    let repeated: Vec<&str> = filter
        .iter()
        .map(String::as_str)
        .filter(|cohort| !seen.insert(*cohort))
        .collect();
    if repeated.is_empty() {
        return Ok(());
    }
    Err(format!(
        "--cohorts lists {} repeated cohort id(s): {}",
        repeated.len(),
        repeated.join(", ")
    )
    .into())
}

/// Walk the Hive prefixes a chromosome or phenotype selection names.
///
/// `--cohorts` is the same selection on `sample_set_id`, so an excluded
/// cohort is not listed. Each cohort walks both writer orders over its own
/// children, so a cohort holding both reads both. A cohort directory with
/// neither `phenotype_id=` nor `chrom=` children is not seen, as on the
/// prefix list. A selected middle value is kept only when the cohort listing
/// has it. A selected leaf axis
/// is built into paths and listed directly, so its middle directory is not
/// listed; a leaf that does not exist lists empty. An unselected leaf axis
/// lists each middle directory. Each round of independent listings runs
/// [`LIST_CONCURRENCY`] at a time. `metadata/` is not a sample-set child
/// and is not opened.
fn list_hive_partitions(
    root: &str,
    storage: &dyn StorageBackend,
    cohorts: &[String],
    chromosomes: &[String],
    phenotypes: &[String],
) -> Result<CohortListing, Box<dyn Error>> {
    let cohort_selection = Selection::new(SAMPLE_SET_ID, cohorts)?;
    let chrom_selection = Selection::new(CHROM, chromosomes)?;
    let phenotype_selection = Selection::new(PHENOTYPE_ID, phenotypes)?;
    check_cancelled()?;
    let root_dir = HiveDir {
        path: root.to_string(),
        relative: String::new(),
    };
    let root_names = storage
        .list_directory(root)
        .map_err(|error| format!("failed to list '{root}': {error}"))?;
    let cohort_dirs: Vec<(String, HiveDir)> = cohort_selection
        .keep(&root_names)
        .into_iter()
        .map(|(cohort, name)| (cohort, root_dir.child(storage, &name)))
        .collect();

    let cohort_children = list_each(storage, cohort_dirs.iter().map(|(_, dir)| dir))?;
    let mut seen = BTreeSet::new();
    let mut leaves = Vec::new();
    let mut unlisted_middles = Vec::new();
    for ((cohort, cohort_dir), children) in cohort_dirs.iter().zip(&cohort_children) {
        if !children.iter().any(|name| is_hive_child(name)) {
            info!(
                "Replay source: '{}' has neither {PHENOTYPE_ID}= nor {CHROM}= children; \
                 it is treated as absent from the GWAS output",
                cohort_dir.path
            );
            continue;
        }
        seen.insert(cohort.clone());
        for order in [
            MiddleOrder::PhenotypeThenChrom,
            MiddleOrder::ChromThenPhenotype,
        ] {
            let (middle_selection, leaf_selection) = match order {
                MiddleOrder::PhenotypeThenChrom => (&phenotype_selection, &chrom_selection),
                MiddleOrder::ChromThenPhenotype => (&chrom_selection, &phenotype_selection),
            };
            for (value, name) in middle_selection.keep(children) {
                let middle = HiveMiddle {
                    cohort,
                    order,
                    value,
                    dir: cohort_dir.child(storage, &name),
                };
                if leaf_selection.segments.is_empty() {
                    unlisted_middles.push(middle);
                    continue;
                }
                for (leaf_value, segment) in &leaf_selection.segments {
                    leaves.push(middle.leaf(storage, leaf_value, segment));
                }
            }
        }
    }

    let middle_children = list_each(storage, unlisted_middles.iter().map(|middle| &middle.dir))?;
    for (middle, names) in unlisted_middles.iter().zip(&middle_children) {
        for (value, name) in children_named(names, middle.order.leaf_column()) {
            leaves.push(middle.leaf(storage, &value, &name));
        }
    }

    let leaf_names = list_each(storage, leaves.iter().map(|leaf| &leaf.dir))?;
    let mut entries: BTreeMap<String, Vec<PartialEntry>> = BTreeMap::new();
    for (leaf, names) in leaves.into_iter().zip(leaf_names) {
        for name in names.iter().filter(|name| name.ends_with(".parquet")) {
            entries
                .entry(leaf.cohort.to_string())
                .or_default()
                .push(PartialEntry {
                    chrom: leaf.chrom.clone(),
                    phenotype_id: leaf.phenotype_id.clone(),
                    relative_path: format!("{}/{name}", leaf.dir.relative),
                });
        }
    }
    Ok(CohortListing {
        seen,
        entries,
        unplanned_reason: "with no GWAS partition for the selected chromosome or phenotype",
    })
}

/// A Hive directory: the backend path to list, and the same directory
/// relative to the replay root, which the parquet loader opens against.
struct HiveDir {
    path: String,
    relative: String,
}

impl HiveDir {
    fn child(&self, storage: &dyn StorageBackend, name: &str) -> Self {
        let relative = if self.relative.is_empty() {
            name.to_string()
        } else {
            format!("{}/{name}", self.relative)
        };
        Self {
            path: storage.join_path(&self.path, name),
            relative,
        }
    }
}

/// A selected middle directory under one cohort.
struct HiveMiddle<'a> {
    cohort: &'a str,
    order: MiddleOrder,
    value: String,
    dir: HiveDir,
}

impl<'a> HiveMiddle<'a> {
    fn leaf(&self, storage: &dyn StorageBackend, value: &str, name: &str) -> HiveLeaf<'a> {
        let (chrom, phenotype_id) = match self.order {
            MiddleOrder::PhenotypeThenChrom => (value.to_string(), self.value.clone()),
            MiddleOrder::ChromThenPhenotype => (self.value.clone(), value.to_string()),
        };
        HiveLeaf {
            cohort: self.cohort,
            chrom,
            phenotype_id,
            dir: self.dir.child(storage, name),
        }
    }
}

/// A leaf directory whose `*.parquet` children are replay inputs.
struct HiveLeaf<'a> {
    cohort: &'a str,
    chrom: String,
    phenotype_id: String,
    dir: HiveDir,
}

/// Requested values of one Hive column, each with its rendered segment.
/// Empty selects every child. The caller passes each value once.
struct Selection {
    column: &'static str,
    segments: Vec<(String, String)>,
}

impl Selection {
    fn new(column: &'static str, values: &[String]) -> Result<Self, Box<dyn Error>> {
        let segments = values
            .iter()
            .map(|value| {
                build_partition_segment(column, value)
                    .map(|segment| (value.clone(), segment))
                    .map_err(|error| format!("invalid {column} '{value}': {error}").into())
            })
            .collect::<Result<_, Box<dyn Error>>>()?;
        Ok(Self { column, segments })
    }

    /// `(value, child name)` pairs of one listing that this selection keeps.
    /// A requested value the listing lacks is skipped.
    fn keep(&self, names: &[String]) -> Vec<(String, String)> {
        if self.segments.is_empty() {
            return children_named(names, self.column);
        }
        let listed: BTreeSet<&str> = names.iter().map(String::as_str).collect();
        self.segments
            .iter()
            .filter(|(_, segment)| listed.contains(segment.as_str()))
            .cloned()
            .collect()
    }
}

/// `list_directory` of each dir, in input order, with at most
/// [`LIST_CONCURRENCY`] calls in flight. A Hive-named regular file on local
/// disk lists empty, as that prefix does on an object store.
fn list_each<'a>(
    storage: &dyn StorageBackend,
    dirs: impl Iterator<Item = &'a HiveDir>,
) -> Result<Vec<Vec<String>>, Box<dyn Error>> {
    check_cancelled()?;
    let paths: Vec<&str> = dirs.map(|dir| dir.path.as_str()).collect();
    if paths.is_empty() {
        return Ok(Vec::new());
    }
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(paths.len().min(LIST_CONCURRENCY))
        .build()?;
    pool.install(|| {
        paths
            .par_iter()
            .map(
                |path| -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
                    if empiroar_core::cancel::is_cancelled() {
                        return Err(Box::new(empiroar_core::cancel::Cancelled));
                    }
                    match storage.list_directory(path) {
                        Err(error) if is_not_a_directory(error.as_ref()) => Ok(Vec::new()),
                        listed => listed
                            .map_err(|error| format!("failed to list '{path}': {error}").into()),
                    }
                },
            )
            .collect::<Result<Vec<_>, _>>()
    })
    .map_err(|error| error as Box<dyn Error>)
}

/// An error whose source chain holds an [`std::io::ErrorKind::NotADirectory`].
fn is_not_a_directory(error: &(dyn Error + 'static)) -> bool {
    std::iter::successors(Some(error), |&error| error.source()).any(|error| {
        error
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io| io.kind() == std::io::ErrorKind::NotADirectory)
    })
}

/// Log requested names no cohort wrote. An empty `missing` is success. Every
/// requested name absent is the error that names those segments.
fn log_absent_requested(
    root: &str,
    column: &str,
    missing: &[String],
    none_kept: bool,
) -> Result<(), Box<dyn Error>> {
    if missing.is_empty() {
        return Ok(());
    }
    info!(
        "Replay source: skipping {} requested {} absent from every selected cohort: {}",
        missing.len(),
        column,
        missing.join(", ")
    );
    if none_kept {
        return Err(format!(
            "requested {column} not found in any selected cohort under '{root}': {}",
            missing.join(", ")
        )
        .into());
    }
    Ok(())
}

/// A requested name that the walk found no parquet for.
///
/// A cohort that lacks the directory contributes nothing. A listed directory
/// with no parquet under the other requested axis is the same miss. A value
/// no cohort wrote is logged and dropped when another requested value wrote
/// a file. It is an error only when none of the requested values wrote a file.
fn require_requested_somewhere(
    entries: &BTreeMap<String, Vec<PartialEntry>>,
    root: &str,
    column: &str,
    requested: &[String],
    value_of: impl Fn(&PartialEntry) -> &str,
) -> Result<(), Box<dyn Error>> {
    let mut seen = BTreeSet::new();
    for parts in entries.values() {
        for entry in parts {
            seen.insert(value_of(entry));
        }
    }
    let mut missing = Vec::new();
    let mut kept = 0usize;
    for value in requested {
        if seen.contains(value.as_str()) {
            kept += 1;
            continue;
        }
        let segment = build_partition_segment(column, value)
            .map_err(|error| format!("invalid {column} '{value}': {error}"))?;
        missing.push(segment);
    }
    log_absent_requested(root, column, &missing, kept == 0)
}

/// One streaming list of the root, kept to the layout the Hive walk reads.
/// Used only when chromosome and phenotype are both unfiltered.
///
/// Listed objects are already relative to `root`; each kept object is the
/// loader path as listed. Only `sample_set_id=*/<hive child>/...` objects
/// are parsed, so `metadata/` and `logs/` are not. Only a `*.parquet`
/// directly in a leaf ([`parse_hive_object`]) is a replay
/// input; a file deeper or shallower than that is ignored, as on the walk.
fn list_flat_partitions(
    root: &str,
    storage: &dyn StorageBackend,
    cohorts: &[String],
) -> Result<CohortListing, Box<dyn Error>> {
    check_cancelled()?;
    let objects = storage
        .list_all_objects_with_prefix(root)
        .map_err(|error| format!("failed to list objects under '{root}': {error}"))?;
    let allowed: BTreeSet<&str> = cohorts.iter().map(String::as_str).collect();
    let is_allowed = |cohort: &str| allowed.is_empty() || allowed.contains(cohort);
    let mut seen = BTreeSet::new();
    let mut entries: BTreeMap<String, Vec<PartialEntry>> = BTreeMap::new();
    for object in objects {
        // The prefix list has no directory entries. Any object below a Hive
        // child stands in for the directory the walk would list.
        let Some(cohort) = cohort_with_hive_child(&object).filter(|cohort| is_allowed(cohort))
        else {
            continue;
        };
        if !seen.contains(cohort) {
            seen.insert(cohort.to_string());
        }
        let Some((chrom, phenotype_id)) = parse_hive_object(&object) else {
            continue;
        };
        entries
            .entry(cohort.to_string())
            .or_default()
            .push(PartialEntry {
                chrom: chrom.to_string(),
                phenotype_id: phenotype_id.to_string(),
                relative_path: object,
            });
    }
    Ok(CohortListing {
        seen,
        entries,
        unplanned_reason: "with Hive directories but no leaf parquet",
    })
}

/// A `phenotype_id=` or `chrom=` name. A cohort directory with one is a
/// replay cohort and gets a slot.
fn is_hive_child(name: &str) -> bool {
    [PHENOTYPE_ID, CHROM].iter().any(|column| {
        name.strip_prefix(column)
            .is_some_and(|rest| rest.starts_with('='))
    })
}

/// The `sample_set_id` of a root-relative object whose first segment is the
/// cohort and whose second is a [`is_hive_child`] name.
fn cohort_with_hive_child(object: &str) -> Option<&str> {
    let mut segments = object.split('/');
    let cohort = segments
        .next()?
        .strip_prefix(SAMPLE_SET_ID)?
        .strip_prefix('=')?;
    (!cohort.is_empty() && segments.next().is_some_and(is_hive_child)).then_some(cohort)
}

#[derive(Clone, Copy)]
enum MiddleOrder {
    PhenotypeThenChrom,
    ChromThenPhenotype,
}

impl MiddleOrder {
    fn leaf_column(self) -> &'static str {
        match self {
            Self::PhenotypeThenChrom => CHROM,
            Self::ChromThenPhenotype => PHENOTYPE_ID,
        }
    }
}

/// `chrom` and `phenotype_id` of a root-relative replay leaf object.
///
/// A leaf object is exactly `sample_set_id=X/phenotype_id=P/chrom=C/F.parquet`
/// or the older `sample_set_id=X/chrom=C/phenotype_id=P/F.parquet`, the
/// paths the Hive walk lists. Any other depth is not a replay leaf. The
/// caller checks the cohort segment.
fn parse_hive_object(path: &str) -> Option<(&str, &str)> {
    let mut segments = path.split('/').skip(1);
    let (middle, leaf, file) = (segments.next()?, segments.next()?, segments.next()?);
    if segments.next().is_some() || !file.ends_with(".parquet") {
        return None;
    }
    match (hive_value(middle, PHENOTYPE_ID), hive_value(leaf, CHROM)) {
        (Some(phenotype_id), Some(chrom)) => Some((chrom, phenotype_id)),
        _ => Some((hive_value(middle, CHROM)?, hive_value(leaf, PHENOTYPE_ID)?)),
    }
}

/// The non-empty value of a `column=value` segment.
fn hive_value<'a>(segment: &'a str, column: &str) -> Option<&'a str> {
    segment
        .strip_prefix(column)?
        .strip_prefix('=')
        .filter(|value| !value.is_empty())
}

/// `(value, child name)` for every non-empty `column=` child, by value.
fn children_named(names: &[String], column: &str) -> Vec<(String, String)> {
    let prefix = format!("{column}=");
    let mut found: Vec<(String, String)> = names
        .iter()
        .filter_map(|name| {
            let value = name.strip_prefix(&prefix)?;
            (!value.is_empty()).then(|| (value.to_string(), name.clone()))
        })
        .collect();
    found.sort_by(|left, right| left.0.cmp(&right.0));
    found
}

pub(super) fn check_cancelled() -> Result<(), Box<dyn Error>> {
    if empiroar_core::cancel::is_cancelled() {
        Err(Box::new(empiroar_core::cancel::Cancelled))
    } else {
        Ok(())
    }
}

/// Columns the meta sink reads from each GWAS Parquet file. Used to build a
/// `ProjectionMask` per file so non-meta columns (`score_*`, `firth_*`,
/// `error_details`, `failure_category`, etc. -- over half of the GWAS schema
/// width) are not decoded. The 2x2 contingency cells and `min_cell_count` are
/// read so `meta_mcc` can be reduced.
///
/// `p_value`, `error_kind`, and `chi_square` are not in this list. A reduced
/// `--output-schema` (and pre-change files) may omit any of them; absence is
/// not a missing column. They are projected only when the file schema has
/// them ([`OPTIONAL_HEADLINE_COLUMNS`]).
pub(crate) const META_PROJECTION_COLUMNS: &[&str] = &[
    "genetic_entity_id",
    "position",
    "beta",
    "standard_error",
    "regression_type",
    "effect_allele",
    "n_samples",
    "n_cases",
    "n_controls",
    "n_alt_alleles",
    "n_ref_alleles",
    "n_alt_cases",
    "n_alt_controls",
    "n_ref_cases",
    "n_ref_controls",
    "min_cell_count",
];

/// Headline columns projected only when the file wrote them. Order is fixed
/// so a present column lands at a stable offset after [`META_PROJECTION_COLUMNS`].
pub(crate) const OPTIONAL_HEADLINE_COLUMNS: &[&str] = &["p_value", "error_kind", "chi_square"];

/// `(phenotype_id, chrom)` groups in a listed tree, before any skip drop.
///
/// Append-skip-existing compares "every planned partition already exists"
/// against this list, not against the leaves that remain after the drop.
fn planned_partition_pairs(entries: &BTreeMap<String, Vec<PartialEntry>>) -> Vec<(String, String)> {
    let mut groups = BTreeSet::new();
    for parts in entries.values() {
        for entry in parts {
            groups.insert((entry.phenotype_id.clone(), entry.chrom.clone()));
        }
    }
    groups.into_iter().collect()
}

/// One leaf `*.parquet` file at a known partition. Holds no footer: the
/// drive reads a group's footers when that group is about to open.
#[derive(Debug)]
pub(super) struct PartitionEntry {
    pub(super) cohort_idx: u16,
    pub(super) chrom: Arc<str>,
    pub(super) phenotype_id: Arc<str>,
    /// Path relative to the source's `root` (the same shape
    /// `ParquetFileLoader::open_builder` consumes).
    pub(super) parquet_relative_path: String,
    /// What discover's headline gate and Firth SE source saw. A footer the
    /// drive re-reads with different presence fails its group.
    columns: ColumnPresence,
}

/// Replay source. Owns the cohort resolver, the file loader, and the sorted
/// partition list. Built by [`Self::discover`]; consumed by [`Self::drive`].
pub struct ParquetGwasResultsSource {
    file_loader: ParquetFileLoader,
    pub(super) resolver: Arc<CohortResolver>,
    partitions: Vec<PartitionEntry>,
    /// The run's Firth SE policy and each resolved cohort's recovery source.
    /// Recorded on the meta sidecar. Replay always records
    /// `lrt_recomputed`.
    firth_se: FirthSeProvenance,
}

impl ParquetGwasResultsSource {
    /// Discover cohort/chrom/phenotype/file partitions under `root`.
    ///
    /// Slot order is `cohort_filter` when set. A listed id with no partition
    /// keeps its slot. The run fails when none remain. When omitted, slots
    /// are the `sample_set_id` directories with a Hive child, in alphabetical
    /// order.
    /// Discover does not open `metadata/`. Replay recomputes the LRT width
    /// for every cohort and does not read a GWAS sidecar.
    pub fn discover(
        root: &str,
        storage: Arc<dyn StorageBackend>,
        cohort_filter: Option<&[String]>,
    ) -> Result<Self, Box<dyn Error>> {
        Self::list_for_headline_policy(root, storage, cohort_filter, false, &[], &[], false)?
            .finish(&[])
    }

    #[cfg(test)]
    pub(crate) fn discover_with_headline_policy(
        root: &str,
        storage: Arc<dyn StorageBackend>,
        cohort_filter: Option<&[String]>,
        allow_missing_headline_columns: bool,
        chromosomes: &[String],
        phenotypes: &[String],
        require_all_cohorts: bool,
    ) -> Result<Self, Box<dyn Error>> {
        Self::list_for_headline_policy(
            root,
            storage,
            cohort_filter,
            allow_missing_headline_columns,
            chromosomes,
            phenotypes,
            require_all_cohorts,
        )?
        .finish(&[])
    }

    /// List the selected tree and resolve cohorts, without a footer read.
    ///
    /// [`ListedReplaySource::finish`] reads the footers that remain after a
    /// skip drop. Append-skip-existing uses
    /// [`ListedReplaySource::listed_partitions`] to scan the meta output
    /// between the two calls, so a partition it will skip is not footer-read.
    /// This is the only GWAS listing; finish does not list again.
    ///
    /// `allow_missing_headline_columns` pools a file that wrote neither
    /// `p_value` nor `error_kind`. The default refuses that file at finish:
    /// a salvage beta would otherwise enter the pool as a finished headline.
    ///
    /// Empty `chromosomes` and `phenotypes` are one prefix list of the root.
    /// A non-empty list walks Hive prefixes, and an unselected directory is
    /// not listed. A requested phenotype or chromosome missing from one
    /// cohort is skipped. A name no cohort wrote a parquet for is dropped
    /// and logged. It is an error only when every requested name on that
    /// axis is absent.
    ///
    /// With `cohort_filter` omitted, every `sample_set_id` directory with a
    /// `phenotype_id=` or `chrom=` child is a slot, including one with no
    /// partition for the selection. With it set, an excluded cohort is not
    /// listed, and a requested id with no partition keeps its slot and is a
    /// warning ([`ListedReplaySource::cohort_warnings`]). It is an error when
    /// the filter is empty or repeats an id, when none remain, and when
    /// `require_all_cohorts` is set and any listed id has no partition.
    pub fn list_for_headline_policy(
        root: &str,
        storage: Arc<dyn StorageBackend>,
        cohort_filter: Option<&[String]>,
        allow_missing_headline_columns: bool,
        chromosomes: &[String],
        phenotypes: &[String],
        require_all_cohorts: bool,
    ) -> Result<ListedReplaySource, Box<dyn Error>> {
        check_cancelled()?;
        if let Some(filter) = cohort_filter {
            check_cohort_filter(filter)?;
        }
        // Resolve runs inside the listing, before the empty-tree check, so a
        // `--cohorts` list whose every id is absent names those ids.
        let (entries_by_cohort, cohorts, cohort_warnings) = list_partitions(
            root,
            storage.as_ref(),
            cohort_filter,
            chromosomes,
            phenotypes,
        )?;
        if entries_by_cohort.is_empty() {
            if cohort_warnings.is_empty() {
                return Err(no_partitions_under(root));
            }
            return Err(format!(
                "--cohorts: no listed id has a replay parquet: {}",
                cohort_warnings.join("; ")
            )
            .into());
        }
        for warning in &cohort_warnings {
            warn!("{warning}");
        }
        // The flag means every listed id contributes. A missing partition
        // cannot. The default path still pools the ids that remain, with
        // the missing ids kept as `?` slots.
        if require_all_cohorts && !cohort_warnings.is_empty() {
            return Err(format!(
                "--require-all-cohorts is set and {}",
                cohort_warnings.join("; ")
            )
            .into());
        }
        let listed_partitions = planned_partition_pairs(&entries_by_cohort);
        let file_loader =
            ParquetFileLoader::from_root_path(root).map_err(|e| -> Box<dyn Error> {
                format!("failed to construct parquet loader for '{}': {}", root, e).into()
            })?;
        let order_source = if cohort_filter.is_some() {
            "--cohorts"
        } else {
            "alphabetical partition names"
        };
        info!(
            "Replay source: {} cohort(s) under '{}', slot order from {}: {}",
            cohorts.len(),
            root,
            order_source,
            cohorts.join(", ")
        );
        Ok(ListedReplaySource {
            root: root.to_string(),
            entries_by_cohort,
            cohorts,
            cohort_warnings,
            listed_partitions,
            file_loader,
            allow_missing_headline_columns,
        })
    }
}

/// A GWAS listing whose footers have not been read.
///
/// Built by [`ParquetGwasResultsSource::list_for_headline_policy`]. The
/// caller may scan the meta output against [`Self::listed_partitions`], then
/// [`Self::finish`] drops those leaves before the footer scan. Finish does
/// not list the GWAS tree again.
pub struct ListedReplaySource {
    root: String,
    entries_by_cohort: BTreeMap<String, Vec<PartialEntry>>,
    /// Slot order, including ids with no partition.
    cohorts: Vec<String>,
    cohort_warnings: Vec<String>,
    listed_partitions: Vec<(String, String)>,
    file_loader: ParquetFileLoader,
    allow_missing_headline_columns: bool,
}

impl ListedReplaySource {
    /// `(phenotype_id, chrom)` groups in the listing, before any skip drop.
    ///
    /// Chromosome and phenotype filters already applied. Append-skip-existing
    /// scans the meta output against this list. "Every planned partition
    /// already exists" compares against it, not against the leaves that
    /// remain after [`Self::finish`].
    pub fn listed_partitions(&self) -> &[(String, String)] {
        &self.listed_partitions
    }

    /// Up to two entries for `--cohorts` ids with no partition to pool: ids
    /// absent from the output, then ids with no parquet, worded by the
    /// listing (a selection miss on the Hive walk, Hive directories without
    /// a leaf parquet on the unfiltered list). Empty when the filter was
    /// omitted or every id has a partition. The replay command records these
    /// as the sidecar `warnings`.
    pub fn cohort_warnings(&self) -> &[String] {
        &self.cohort_warnings
    }

    /// Footer-read the leaves that `skip` does not name, and build the source.
    ///
    /// `skip` is `(phenotype_id, chrom)` pairs already present in the meta
    /// output. Those files are not footer-read. A cohort whose every file
    /// was skipped still occupies its resolver slot, because the slot was
    /// resolved from the listing. An empty `skip` reads every listed file.
    /// Firth SE discovery runs on the files that remain.
    pub fn finish(
        mut self,
        skip: &[(String, String)],
    ) -> Result<ParquetGwasResultsSource, Box<dyn Error>> {
        check_cancelled()?;
        if !skip.is_empty() {
            let skip: BTreeSet<(&str, &str)> = skip
                .iter()
                .map(|(phenotype_id, chrom)| (phenotype_id.as_str(), chrom.as_str()))
                .collect();
            for parts in self.entries_by_cohort.values_mut() {
                parts.retain(|entry| {
                    !skip.contains(&(entry.phenotype_id.as_str(), entry.chrom.as_str()))
                });
            }
        }
        let cohort_idx: BTreeMap<String, u16> = self
            .cohorts
            .iter()
            .enumerate()
            .map(|(i, name)| (name.clone(), i as u16))
            .collect();
        // Every remaining footer, before the first accept. Refusal, including
        // a footer that could not be read, exits here and writes nothing. A
        // skipped leaf is already gone, so it is not opened. Sources name the
        // recovery column; they do not select a stored or certified width.
        // The plan keeps each file's column presence, not its footer.
        let cohort_schemas = cohort_file_schemas(&self.file_loader, &self.entries_by_cohort)?;
        // No sidecar map: every cohort takes the recompute arm. The headline
        // gate refuses a file that wrote neither `p_value` nor
        // `error_kind` unless the caller opted in. A sibling that kept one
        // of those columns does not cover the reduced file. A cohort whose
        // every file was skipped has no remaining schema and is not refused.
        let firth_se = check_firth_se_recoverable(
            &self.root,
            &cohort_schemas,
            self.allow_missing_headline_columns,
        )?;

        let mut partitions: Vec<PartitionEntry> = Vec::new();
        // Intern Arc<str> per distinct chrom and per distinct phenotype so the
        // pivot's VariantKey clones map to a single atomic increment instead
        // of a fresh allocation. Single source of truth per group.
        let mut chrom_pool: BTreeMap<String, Arc<str>> = BTreeMap::new();
        let mut phenotype_pool: BTreeMap<String, Arc<str>> = BTreeMap::new();
        let mut discovered = cohort_schemas
            .iter()
            .flat_map(CohortFileSchema::file_columns);
        for (cohort, parts) in self.entries_by_cohort {
            let idx = *cohort_idx.get(&cohort).ok_or_else(|| {
                format!("listed cohort '{cohort}' under '{}' has no slot", self.root)
            })?;
            for p in parts {
                let columns = match discovered.next() {
                    Some((path, columns)) if path == p.relative_path => columns,
                    _ => {
                        return Err(format!(
                            "discover has no column presence for '{}' under '{}'",
                            p.relative_path, self.root
                        )
                        .into())
                    }
                };
                let chrom = chrom_pool
                    .entry(p.chrom.clone())
                    .or_insert_with(|| Arc::from(p.chrom.as_str()))
                    .clone();
                let phenotype_id = phenotype_pool
                    .entry(p.phenotype_id.clone())
                    .or_insert_with(|| Arc::from(p.phenotype_id.as_str()))
                    .clone();
                partitions.push(PartitionEntry {
                    cohort_idx: idx,
                    chrom,
                    phenotype_id,
                    parquet_relative_path: p.relative_path,
                    columns,
                });
            }
        }
        // Sort so drive() walks groups deterministically: by chromosome,
        // then phenotype, then cohort (declaration order), then file path.
        partitions.sort_by(|a, b| {
            a.chrom
                .cmp(&b.chrom)
                .then_with(|| a.phenotype_id.cmp(&b.phenotype_id))
                .then_with(|| a.cohort_idx.cmp(&b.cohort_idx))
                .then_with(|| a.parquet_relative_path.cmp(&b.parquet_relative_path))
        });

        let resolver = Arc::new(CohortResolver::new(self.cohorts));

        Ok(ParquetGwasResultsSource {
            file_loader: self.file_loader,
            resolver,
            partitions,
            firth_se,
        })
    }
}

impl ParquetGwasResultsSource {
    /// Firth SE policy and per-cohort sources from discover. The replay
    /// command copies this onto the meta sidecar.
    pub fn firth_se_provenance(&self) -> &FirthSeProvenance {
        &self.firth_se
    }

    /// Cohort identity registered with this source. Same `Arc` callers pass
    /// to [`MetaSinkBuilder`](crate::meta::sink_builder::MetaSinkBuilder) so
    /// source and sink share one source of truth.
    pub fn resolver(&self) -> &Arc<CohortResolver> {
        &self.resolver
    }

    /// Walk `(chrom, phenotype_id)` groups with the derived replay schedule.
    ///
    /// Each group reads cohort files one decoded batch at a time, drains a
    /// position merge, and stores its own partition. Counters merge into `sink`
    /// only for groups that return `Ok`. The streaming inline path does not
    /// call this; a GWAS resume's meta replay does.
    ///
    /// Errors propagate; the caller wraps in
    /// [`crate::meta::replay_driver::MetaReplayDriver`] to convert them
    /// into a soft-fail [`crate::meta::sink::MetaRunOutcome`].
    pub fn drive(self, sink: &mut MetaSink) -> Result<(), Box<dyn Error>> {
        self.drive_in_run(
            sink,
            ReplaySchedule::from_threads(rayon::current_num_threads()),
        )
    }

    /// [`Self::drive`] with an explicit schedule, spilling under the sink's
    /// staging directory, or the system temporary directory when it has
    /// none. Each drive spills in a directory of its own there.
    pub(crate) fn drive_in_run(
        self,
        sink: &mut MetaSink,
        schedule: ReplaySchedule,
    ) -> Result<(), Box<dyn Error>> {
        let spill_root = sink
            .staging_repo()
            .map(|repo| repo.staging_dir().to_path_buf())
            .unwrap_or_else(std::env::temp_dir);
        let stats = self.drive_with_schedule(sink, schedule, spill_root)?;
        info!(
            "Replay phase: drive finished, peak_footers_held={}",
            stats.peak_footers_held
        );
        Ok(())
    }

    /// [`Self::drive`] with an explicit schedule and spill root. Tests pass
    /// one worker when they need the serial path.
    pub fn drive_with_schedule(
        self,
        sink: &mut MetaSink,
        schedule: ReplaySchedule,
        spill_root: std::path::PathBuf,
    ) -> Result<scheduler::DriveStats, Box<dyn Error>> {
        let Self {
            file_loader,
            resolver: _,
            partitions,
            firth_se: _,
        } = self;
        drive_scheduled(file_loader, partitions, sink, schedule, spill_root)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_storage::LocalStorageBackend;
    use std::sync::Mutex;

    /// Local storage that records the listings and reads discover issues.
    #[derive(Default)]
    struct RecordingStorage {
        inner: LocalStorageBackend,
        listed: Mutex<Vec<String>>,
        reads: Mutex<Vec<String>>,
        flat_lists: Mutex<u32>,
        prefix_objects: Mutex<Vec<String>>,
        /// Added to every `list_directory`, so overlapping calls are visible.
        list_delay: std::time::Duration,
        in_flight: std::sync::atomic::AtomicUsize,
        max_in_flight: std::sync::atomic::AtomicUsize,
        /// `list_directory` of this path fails.
        fail_listing: Option<std::path::PathBuf>,
        /// `list_directory` of this path requests cancellation, then lists.
        cancel_on_listing: Option<std::path::PathBuf>,
    }

    impl RecordingStorage {
        /// Most `list_directory` calls that overlapped.
        fn max_in_flight(&self) -> usize {
            self.max_in_flight.load(std::sync::atomic::Ordering::SeqCst)
        }

        /// Paths passed to `list_directory`, in call order.
        fn listed(&self) -> Vec<String> {
            self.listed.lock().expect("listed").clone()
        }

        /// Paths passed to `read_file`, in call order.
        fn reads(&self) -> Vec<String> {
            self.reads.lock().expect("reads").clone()
        }

        /// Number of `list_all_objects_with_prefix` calls.
        fn flat_lists(&self) -> u32 {
            *self.flat_lists.lock().expect("flat")
        }

        /// Every object those prefix lists returned.
        fn prefix_objects(&self) -> Vec<String> {
            self.prefix_objects.lock().expect("prefix objects").clone()
        }
    }

    impl StorageBackend for RecordingStorage {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.exists(path)
        }
        fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
            use std::sync::atomic::Ordering::SeqCst;
            self.listed.lock().expect("listed").push(path.to_string());
            let target = Some(std::path::Path::new(path));
            if self.fail_listing.as_deref() == target {
                return Err("injected listing failure".into());
            }
            if self.cancel_on_listing.as_deref() == target {
                empiroar_core::cancel::request_cancel();
            }
            let now = self.in_flight.fetch_add(1, SeqCst) + 1;
            self.max_in_flight.fetch_max(now, SeqCst);
            std::thread::sleep(self.list_delay);
            let names = self.inner.list_directory(path);
            self.in_flight.fetch_sub(1, SeqCst);
            names
        }
        fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.is_directory(path)
        }
        fn create_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.create_dir_all(path)
        }
        fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            self.inner.supports_exact_file_removal()
        }
        fn write_file(
            &self,
            path: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.write_file(path, data)
        }
        fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
            self.reads.lock().expect("reads").push(path.to_string());
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source_path: &str,
            destination_path: &std::path::Path,
        ) -> Result<(), Box<dyn Error + Send + Sync>> {
            self.inner.copy_file_to_local(source_path, destination_path)
        }
        fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.file_exists(path)
        }
        fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
            *self.flat_lists.lock().expect("flat") += 1;
            let objects = self.inner.list_all_objects_with_prefix(prefix)?;
            self.prefix_objects
                .lock()
                .expect("prefix objects")
                .extend(objects.iter().cloned());
            Ok(objects)
        }
    }

    /// An unselected chromosome is a prefix the walk does not open.
    /// `list_all_objects_with_prefix` of the root is the old full-tree scan.
    #[test]
    fn discover_does_not_list_an_unselected_chromosome() {
        let dir = tempfile::tempdir().unwrap();
        for chrom in ["chr1", "chr2"] {
            for phenotype in ["pheA", "pheB"] {
                let leaf = dir
                    .path()
                    .join("sample_set_id=pop1")
                    .join(format!("phenotype_id={phenotype}"))
                    .join(format!("chrom={chrom}"));
                std::fs::create_dir_all(&leaf).unwrap();
                write_minimal_parquet(&leaf.join("data.parquet"));
            }
        }
        let storage = Arc::new(RecordingStorage::default());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage.clone(),
            None,
            false,
            &["chr1".to_string()],
            &["pheA".to_string()],
            false,
        )
        .expect("selected prefixes exist");
        assert_eq!(source.partitions.len(), 1);
        assert!(source
            .partitions
            .iter()
            .all(|entry| entry.chrom.as_ref() == "chr1" && entry.phenotype_id.as_ref() == "pheA"));
        assert_eq!(storage.flat_lists(), 0);
        let listed = storage.listed();
        assert!(
            listed.iter().all(|path| !path.contains("chrom=chr2")),
            "unselected chromosome was listed: {listed:?}"
        );
        assert!(
            listed
                .iter()
                .all(|path| !path.contains("phenotype_id=pheB")),
            "unselected phenotype was listed: {listed:?}"
        );
        let cohort_dir = dir.path().join("sample_set_id=pop1");
        let cohort_listed = listed
            .iter()
            .filter(|path| std::path::Path::new(path) == cohort_dir)
            .count();
        assert_eq!(
            cohort_listed, 1,
            "cohort directory listed {cohort_listed} times: {listed:?}"
        );
    }

    /// A phenotype no cohort listed is dropped after the cohort listings.
    /// The walk must not open that directory, or the other phenotype
    /// directories, to reach the skip: that listing is the hang on a tree
    /// of thousands. A name that does exist is still walked.
    #[test]
    fn missing_phenotype_does_not_list_sibling_directories() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            for phenotype in ["pheA", "pheB"] {
                let leaf = dir
                    .path()
                    .join(format!("sample_set_id={cohort}"))
                    .join(format!("phenotype_id={phenotype}"))
                    .join("chrom=chr1");
                std::fs::create_dir_all(&leaf).unwrap();
                write_minimal_parquet(&leaf.join("data.parquet"));
            }
        }
        let storage = Arc::new(RecordingStorage::default());
        let error = match ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage.clone(),
            Some(&["pop1".to_string(), "pop2".to_string()]),
            false,
            &["chr1".to_string()],
            &["missing".to_string()],
            false,
        ) {
            Err(error) => error,
            Ok(_) => panic!("a phenotype no cohort listed must be an error"),
        };
        let message = error.to_string();
        assert!(
            message.contains("phenotype_id=missing"),
            "error should name the missing phenotype: {message}"
        );
        let listed = storage.listed();
        assert!(
            listed.iter().all(|path| !path.contains("phenotype_id=")),
            "missing phenotype listed a sibling directory: {listed:?}"
        );
        assert_eq!(
            listed
                .iter()
                .filter(|path| path.contains("sample_set_id="))
                .count(),
            2,
            "both selected cohorts are listed before the error: {listed:?}"
        );
    }

    /// A missing name beside a name that exists is skipped. The walk opens
    /// the existing directory and does not open the missing one, or the
    /// other phenotype directories.
    #[test]
    fn mixed_phenotype_selection_keeps_present_names_and_skips_missing() {
        let dir = tempfile::tempdir().unwrap();
        for phenotype in ["pheA", "pheB"] {
            let leaf = dir
                .path()
                .join("sample_set_id=pop1")
                .join(format!("phenotype_id={phenotype}"))
                .join("chrom=chr1");
            std::fs::create_dir_all(&leaf).unwrap();
            write_minimal_parquet(&leaf.join("data.parquet"));
        }
        let storage = Arc::new(RecordingStorage::default());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage.clone(),
            Some(&["pop1".to_string()]),
            true,
            &["chr1".to_string()],
            &["pheA".to_string(), "missing".to_string()],
            false,
        )
        .expect("pheA exists, so the missing sibling is skipped");
        assert_eq!(source.partitions.len(), 1);
        assert_eq!(source.partitions[0].phenotype_id.as_ref(), "pheA");
        let listed = storage.listed();
        assert!(
            listed.iter().any(|path| path.contains("phenotype_id=pheA")),
            "present phenotype was not walked: {listed:?}"
        );
        assert!(
            listed
                .iter()
                .all(|path| !path.contains("phenotype_id=missing")
                    && !path.contains("phenotype_id=pheB")),
            "missing or unselected phenotype was listed: {listed:?}"
        );
    }

    /// Both filters empty is one prefix list. Delimiter walks of the GWAS
    /// tree are the expensive path, so that case must not call
    /// `list_directory` on a sample-set prefix. Discover does not call
    /// `list_directory` on `metadata/` and does not `read_file` a sidecar,
    /// even when `metadata/gwas_run__*.jsonl` and `logs/` are present. The
    /// prefix list still returns those names; the kept partitions must not.
    #[test]
    fn discover_without_axis_filters_uses_one_prefix_list() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            let leaf = dir
                .path()
                .join(format!("sample_set_id={cohort}"))
                .join("phenotype_id=phe")
                .join("chrom=chr1");
            std::fs::create_dir_all(&leaf).unwrap();
            write_minimal_parquet(&leaf.join("data.parquet"));
        }
        let metadata = dir.path().join("metadata");
        std::fs::create_dir_all(&metadata).unwrap();
        std::fs::write(
            metadata.join("gwas_run__run-pop1.jsonl"),
            "{\"run_id\":\"run-pop1\",\"analysis_specific\":{\"sample_set_ids\":[\"pop1\"],\"effect_allele_orientation\":\"alt\"}}\n",
        )
        .unwrap();
        let logs = dir.path().join("logs");
        std::fs::create_dir_all(&logs).unwrap();
        std::fs::write(logs.join("gwas_run__run-pop1.log"), "log\n").unwrap();
        let storage = Arc::new(RecordingStorage::default());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage.clone(),
            Some(&["pop1".to_string()]),
            true,
            &[],
            &[],
            false,
        )
        .expect("prefix list");
        assert_eq!(source.partitions.len(), 1);
        assert_eq!(source.resolver.cohorts(), &["pop1"]);
        assert_eq!(source.partitions[0].cohort_idx, 0);
        assert!(
            source
                .partitions
                .iter()
                .all(|entry| entry.parquet_relative_path.starts_with("sample_set_id=")),
            "discover kept a metadata or logs path: {:?}",
            source
                .partitions
                .iter()
                .map(|entry| entry.parquet_relative_path.as_str())
                .collect::<Vec<_>>()
        );
        assert_eq!(storage.flat_lists(), 1);
        let prefix_objects = storage.prefix_objects();
        assert!(
            prefix_objects.iter().any(|path| {
                path.contains("metadata/gwas_run__run-pop1.jsonl")
                    || path.contains("metadata\\gwas_run__run-pop1.jsonl")
            }),
            "prefix list omitted the metadata jsonl: {prefix_objects:?}"
        );
        assert!(
            prefix_objects.iter().any(|path| {
                path.contains("logs/gwas_run__run-pop1.log")
                    || path.contains("logs\\gwas_run__run-pop1.log")
            }),
            "prefix list omitted the logs file: {prefix_objects:?}"
        );
        let listed = storage.listed();
        assert!(
            listed
                .iter()
                .all(|path| path != "metadata" && !path.ends_with("/metadata")),
            "discover listed metadata/: {listed:?}"
        );
        assert_eq!(
            listed.len(),
            0,
            "sample-set list_directory calls: {listed:?}"
        );
        let reads = storage.reads();
        assert!(
            reads
                .iter()
                .all(|path| !path.contains("/metadata/") && !path.ends_with(".jsonl")),
            "discover read a sidecar: {reads:?}"
        );
    }

    /// `--cohorts` is a Hive prefix. The excluded cohort directory is not listed.
    #[test]
    fn discover_does_not_list_an_unselected_cohort() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop9"] {
            let leaf = dir
                .path()
                .join(format!("sample_set_id={cohort}"))
                .join("chrom=chr1")
                .join("phenotype_id=phe");
            std::fs::create_dir_all(&leaf).unwrap();
            write_minimal_parquet(&leaf.join("data.parquet"));
        }
        let storage = Arc::new(RecordingStorage::default());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage.clone(),
            Some(&["pop1".to_string()]),
            true,
            &["chr1".to_string()],
            &[],
            false,
        )
        .expect("selected cohort");
        assert_eq!(source.partitions.len(), 1);
        let listed = storage.listed();
        assert!(
            listed
                .iter()
                .all(|path| !path.contains("sample_set_id=pop9")),
            "unselected cohort was listed: {listed:?}"
        );
    }

    /// A cohort that holds both Hive orders contributes the files of both on
    /// the walk, as on the prefix list.
    #[test]
    fn hive_walk_reads_both_orders_under_one_cohort() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "pheA", "chr1");
        write_empty_leaf(dir.path(), "pop1", "pheA", "chr2");
        write_chrom_first_leaf(dir.path(), "pop1", "chr1", "pheB");
        write_chrom_first_leaf(dir.path(), "pop1", "chr2", "pheB");
        let root = dir.path().to_str().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let expected: BTreeSet<_> = planned_leaves(
            &ParquetGwasResultsSource::discover(root, storage.clone(), None).unwrap(),
        )
        .into_iter()
        .filter(|(_, chrom, _, _)| chrom == "chr1")
        .collect();
        let walked = ParquetGwasResultsSource::discover_with_headline_policy(
            root,
            storage,
            None,
            true,
            &["chr1".to_string()],
            &[],
            false,
        )
        .expect("a cohort mixing both orders replays");
        assert_eq!(expected.len(), 2);
        assert_eq!(planned_leaves(&walked), expected);
    }

    /// A cohort directory that holds only a non-Hive sibling gets no slot,
    /// as on the prefix list.
    #[test]
    fn a_cohort_with_no_hive_child_gets_no_slot() {
        let dir = tempfile::tempdir().unwrap();
        let cohort = dir.path().join("sample_set_id=pop1");
        std::fs::create_dir_all(&cohort).unwrap();
        write_minimal_parquet(&cohort.join("data.parquet"));
        write_empty_leaf(dir.path(), "pop2", "Q", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            None,
            true,
            &["chr1".to_string()],
            &[],
            false,
        )
        .expect("a parquet sibling is skipped");
        assert_eq!(source.resolver.cohorts(), &["pop2"]);
        assert_eq!(source.partitions.len(), 1);
        assert_eq!(source.partitions[0].cohort_idx, 0);
    }

    fn write_chrom_first_leaf(root: &std::path::Path, cohort: &str, chrom: &str, phenotype: &str) {
        let leaf = root
            .join(format!("sample_set_id={cohort}"))
            .join(format!("chrom={chrom}"))
            .join(format!("phenotype_id={phenotype}"));
        std::fs::create_dir_all(&leaf).unwrap();
        write_minimal_parquet(&leaf.join("data.parquet"));
    }

    /// `(cohort, chrom, phenotype_id, relative path)` for every planned leaf.
    fn planned_leaves(
        source: &ParquetGwasResultsSource,
    ) -> BTreeSet<(String, String, String, String)> {
        source
            .partitions
            .iter()
            .map(|entry| {
                (
                    source.resolver.cohorts()[entry.cohort_idx as usize].clone(),
                    entry.chrom.to_string(),
                    entry.phenotype_id.to_string(),
                    entry.parquet_relative_path.clone(),
                )
            })
            .collect()
    }

    /// Each cohort walks in its own writer order. A mixed-vintage tree
    /// replays on the Hive walk as it does on the prefix list.
    #[test]
    fn hive_walk_reads_cohorts_written_in_different_orders() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "Q", "chr1");
        write_chrom_first_leaf(dir.path(), "pop2", "chr1", "Q");
        write_chrom_first_leaf(dir.path(), "pop2", "chr2", "Q");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            None,
            true,
            &["chr1".to_string()],
            &[],
            false,
        )
        .expect("each cohort uses one order");
        let cohorts_chroms: BTreeSet<(String, String)> = planned_leaves(&source)
            .into_iter()
            .map(|(cohort, chrom, _, _)| (cohort, chrom))
            .collect();
        assert_eq!(
            cohorts_chroms,
            BTreeSet::from([
                ("pop1".to_string(), "chr1".to_string()),
                ("pop2".to_string(), "chr1".to_string()),
            ])
        );
    }

    /// A `--cohorts` id whose directory is empty keeps its slot on the Hive
    /// walk and is reported absent, the same as an id with no directory.
    #[test]
    fn hive_walk_keeps_a_slot_for_an_empty_cohort_directory() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "Q", "chr1");
        std::fs::create_dir_all(dir.path().join("sample_set_id=pop2")).unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let listed = ParquetGwasResultsSource::list_for_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            Some(&["pop1".to_string(), "pop2".to_string()]),
            true,
            &["chr1".to_string()],
            &[],
            false,
        )
        .expect("an empty cohort directory is not an error");
        assert_eq!(listed.cohorts, ["pop1", "pop2"]);
        assert_eq!(
            listed.entries_by_cohort.keys().collect::<Vec<_>>(),
            ["pop1"]
        );
        assert_eq!(
            listed.cohort_warnings(),
            ["--cohorts lists 1 cohort(s) absent from the GWAS output partitions: pop2"]
        );
    }

    /// A `--cohorts` id whose directory exists but has nothing for the
    /// selection is not reported as absent from the output.
    #[test]
    fn a_listed_cohort_without_the_selection_is_not_reported_absent() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "P", "chr1");
        write_empty_leaf(dir.path(), "pop2", "Q", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let listed = ParquetGwasResultsSource::list_for_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            Some(&["pop1".to_string(), "pop2".to_string(), "gone".to_string()]),
            true,
            &[],
            &["P".to_string()],
            false,
        )
        .expect("pop1 has the selection");
        assert_eq!(listed.cohorts, ["pop1", "pop2", "gone"]);
        assert_eq!(
            listed.cohort_warnings(),
            [
                "--cohorts lists 1 cohort(s) absent from the GWAS output partitions: gone",
                "--cohorts lists 1 cohort(s) with no GWAS partition for the selected \
                 chromosome or phenotype: pop2",
            ]
        );
    }

    /// With no axis selected, a `--cohorts` id whose Hive directories hold
    /// only a non-parquet object or a `*.parquet` directory is not blamed on
    /// a chromosome or phenotype selection.
    #[test]
    fn unfiltered_list_reports_a_cohort_without_a_leaf_parquet() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "p", "chr1");
        let leaf = |cohort: &str| {
            dir.path()
                .join(format!("sample_set_id={cohort}"))
                .join("phenotype_id=p")
                .join("chrom=chr1")
        };
        std::fs::create_dir_all(leaf("pop2")).unwrap();
        std::fs::write(leaf("pop2").join("_SUCCESS"), b"").unwrap();
        let spark_dir = leaf("pop3").join("part.parquet");
        std::fs::create_dir_all(&spark_dir).unwrap();
        std::fs::write(spark_dir.join("part-0.parquet"), b"").unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let listed = ParquetGwasResultsSource::list_for_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            Some(&["pop1", "pop2", "pop3"].map(String::from)),
            true,
            &[],
            &[],
            false,
        )
        .expect("pop1 has a leaf parquet");
        assert_eq!(listed.cohorts, ["pop1", "pop2", "pop3"]);
        assert_eq!(
            listed.cohort_warnings(),
            ["--cohorts lists 2 cohort(s) with Hive directories but no leaf parquet: pop2, pop3"]
        );
    }

    /// An unfiltered `--cohorts` list where no id has a parquet names the
    /// ids, not the root: another cohort under the root has a parquet.
    #[test]
    fn unfiltered_list_with_no_usable_cohort_names_the_ids() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "p", "chr1");
        let leaf = dir
            .path()
            .join("sample_set_id=pop2")
            .join("phenotype_id=p")
            .join("chrom=chr1");
        std::fs::create_dir_all(&leaf).unwrap();
        std::fs::write(leaf.join("_SUCCESS"), b"").unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let message = ParquetGwasResultsSource::list_for_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            Some(&["gone", "pop2"].map(String::from)),
            true,
            &[],
            &[],
            false,
        )
        .err()
        .expect("no listed id has a parquet")
        .to_string();
        assert_eq!(
            message,
            "--cohorts: no listed id has a replay parquet: \
             --cohorts lists 1 cohort(s) absent from the GWAS output partitions: gone; \
             --cohorts lists 1 cohort(s) with Hive directories but no leaf parquet: pop2"
        );
    }

    /// A Hive walk whose selection no listed id wrote keeps the axis error
    /// and names the `--cohorts` ids it could not use.
    #[test]
    fn hive_axis_error_names_the_listed_ids_without_a_partition() {
        let dir = tempfile::tempdir().unwrap();
        let leaf = dir.path().join("sample_set_id=pop1").join("chrom=chr1");
        std::fs::create_dir_all(&leaf).unwrap();
        std::fs::write(leaf.join("_SUCCESS"), b"").unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let message = ParquetGwasResultsSource::list_for_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            Some(&["gone", "pop1"].map(String::from)),
            true,
            &["chr1".to_string()],
            &[],
            false,
        )
        .err()
        .expect("no listed id has chr1")
        .to_string();
        assert!(message.contains("chrom=chr1"), "{message}");
        assert!(message.contains("gone"), "{message}");
    }

    /// With both axes selected, leaf paths are built from the selection. A
    /// phenotype directory is not listed to find its chromosome children,
    /// and only the selected leaves are listed.
    #[test]
    fn selected_leaves_are_listed_without_listing_their_middle_directory() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            for phenotype in ["pheA", "pheB"] {
                for chrom in ["chr1", "chr2"] {
                    write_empty_leaf(dir.path(), cohort, phenotype, chrom);
                }
            }
        }
        let storage = Arc::new(RecordingStorage::default());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage.clone(),
            None,
            true,
            &["chr1".to_string()],
            &["pheA".to_string()],
            false,
        )
        .expect("selected leaves exist");
        assert_eq!(source.partitions.len(), 2);
        let listed = storage.listed();
        let last_segment = |path: &String| {
            std::path::Path::new(path)
                .file_name()
                .and_then(|name| name.to_str())
                .unwrap_or_default()
                .to_string()
        };
        assert!(
            listed
                .iter()
                .all(|path| !last_segment(path).starts_with("phenotype_id=")),
            "a phenotype directory was listed: {listed:?}"
        );
        let leaves: BTreeSet<std::path::PathBuf> = listed
            .iter()
            .filter(|path| last_segment(path).starts_with("chrom="))
            .map(std::path::PathBuf::from)
            .collect();
        let expected: BTreeSet<std::path::PathBuf> = ["pop1", "pop2"]
            .iter()
            .map(|cohort| {
                dir.path()
                    .join(format!("sample_set_id={cohort}"))
                    .join("phenotype_id=pheA")
                    .join("chrom=chr1")
            })
            .collect();
        assert_eq!(leaves, expected);
        assert_eq!(listed.len(), 1 + 2 + 2, "root, cohorts, leaves: {listed:?}");
    }

    /// Independent leaf listings overlap, and never more than
    /// [`LIST_CONCURRENCY`] at once.
    #[test]
    fn leaf_listings_run_concurrently_up_to_the_cap() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            for phenotype in 0..20 {
                write_empty_leaf(dir.path(), cohort, &format!("phe{phenotype}"), "chr1");
            }
        }
        let storage = Arc::new(RecordingStorage {
            list_delay: std::time::Duration::from_millis(20),
            ..RecordingStorage::default()
        });
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage.clone(),
            None,
            true,
            &["chr1".to_string()],
            &[],
            false,
        )
        .expect("every leaf exists");
        assert_eq!(source.partitions.len(), 40);
        let peak = storage.max_in_flight();
        assert!(
            (2..=LIST_CONCURRENCY).contains(&peak),
            "peak in-flight listings: {peak}"
        );
    }

    /// The Hive walk plans the same leaves and slots as the prefix list for
    /// that selection, with the same absent-id warning, on both writer
    /// orders and with gaps in one cohort. `stale` has no Hive child and gets
    /// no slot. `hollow` has a Hive directory and no parquet, and gets one;
    /// its warning names the selection on the walk only.
    /// `deep` holds its only parquet one level below the cohort, and pop1
    /// holds a parquet in a subdirectory of a leaf: neither is a replay leaf.
    #[test]
    fn hive_walk_matches_the_prefix_list_for_each_selection() {
        type Writer = fn(&std::path::Path, &str, &str, &str);
        let phenotype_first: Writer =
            |root, cohort, phenotype, chrom| write_empty_leaf(root, cohort, phenotype, chrom);
        let chrom_first: Writer =
            |root, cohort, phenotype, chrom| write_chrom_first_leaf(root, cohort, chrom, phenotype);
        let selections: [(&[&str], &[&str]); 4] = [
            (&["chr1"], &[]),
            (&[], &["pheA"]),
            (&["chr2"], &["pheB"]),
            (&["chr1", "chr2"], &["pheA", "pheB"]),
        ];
        // pop1 has every selection, so the warnings name only stale, hollow
        // and deep.
        let filter = ["pop1", "stale", "hollow", "deep"].map(String::from);
        for (write, hollow_leaf) in [
            (phenotype_first, "phenotype_id=pheA/chrom=chr1"),
            (chrom_first, "chrom=chr1/phenotype_id=pheA"),
        ] {
            let dir = tempfile::tempdir().unwrap();
            for phenotype in ["pheA", "pheB"] {
                for chrom in ["chr1", "chr2"] {
                    write(dir.path(), "pop1", phenotype, chrom);
                    if (phenotype, chrom) != ("pheB", "chr2") {
                        write(dir.path(), "pop2", phenotype, chrom);
                    }
                }
            }
            for sibling in [
                dir.path().join("sample_set_id=stale"),
                dir.path().join("sample_set_id=hollow").join(hollow_leaf),
            ] {
                std::fs::create_dir_all(&sibling).unwrap();
                std::fs::write(sibling.join("notes.txt"), b"").unwrap();
            }
            for nested in [
                dir.path()
                    .join("sample_set_id=deep")
                    .join("extra")
                    .join(hollow_leaf),
                dir.path()
                    .join("sample_set_id=pop1")
                    .join(hollow_leaf)
                    .join("sub"),
            ] {
                std::fs::create_dir_all(&nested).unwrap();
                std::fs::write(nested.join("nested.parquet"), b"").unwrap();
            }
            let root = dir.path().to_str().unwrap();
            let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
            let list =
                |cohorts: Option<&[String]>, chromosomes: &[String], phenotypes: &[String]| {
                    ParquetGwasResultsSource::list_for_headline_policy(
                        root,
                        storage.clone(),
                        cohorts,
                        true,
                        chromosomes,
                        phenotypes,
                        false,
                    )
                    .unwrap()
                };
            let absent = "--cohorts lists 2 cohort(s) absent from the GWAS output partitions: \
                          stale, deep";
            assert_eq!(
                list(Some(&filter), &[], &[]).cohort_warnings(),
                [
                    absent,
                    "--cohorts lists 1 cohort(s) with Hive directories but no leaf parquet: \
                     hollow",
                ]
            );
            let walk_warnings = [
                absent,
                "--cohorts lists 1 cohort(s) with no GWAS partition for the selected \
                 chromosome or phenotype: hollow",
            ];
            let everything = planned_leaves(&list(None, &[], &[]).finish(&[]).unwrap());
            assert!(
                everything
                    .iter()
                    .all(|(_, _, _, path)| !path.ends_with("nested.parquet")),
                "a nested parquet was planned: {everything:?}"
            );
            let flat_slots =
                ParquetGwasResultsSource::discover(root, storage.clone(), None).unwrap();
            assert_eq!(flat_slots.resolver.cohorts(), ["hollow", "pop1", "pop2"]);
            for (chromosomes, phenotypes) in selections {
                let chromosomes: Vec<String> = chromosomes.iter().map(|c| c.to_string()).collect();
                let phenotypes: Vec<String> = phenotypes.iter().map(|p| p.to_string()).collect();
                assert_eq!(
                    list(Some(&filter), &chromosomes, &phenotypes).cohort_warnings(),
                    walk_warnings,
                    "{chromosomes:?} {phenotypes:?}"
                );
                let walked = list(None, &chromosomes, &phenotypes).finish(&[]).unwrap();
                assert_eq!(
                    walked.resolver.cohorts(),
                    flat_slots.resolver.cohorts(),
                    "{chromosomes:?} {phenotypes:?}"
                );
                let expected: BTreeSet<_> = everything
                    .iter()
                    .filter(|(_, chrom, phenotype, _)| {
                        (chromosomes.is_empty() || chromosomes.contains(chrom))
                            && (phenotypes.is_empty() || phenotypes.contains(phenotype))
                    })
                    .cloned()
                    .collect();
                assert_eq!(
                    planned_leaves(&walked),
                    expected,
                    "{chromosomes:?} {phenotypes:?}"
                );
            }
        }
    }

    /// The one documented difference between the paths: a cohort whose Hive
    /// directories hold no file is not in an object listing, so the prefix
    /// list does not slot it, and the walk, which lists directories, does.
    #[test]
    fn a_cohort_with_only_empty_hive_directories_is_slotted_by_the_walk_only() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "pheA", "chr1");
        std::fs::create_dir_all(
            dir.path()
                .join("sample_set_id=empty")
                .join("phenotype_id=pheA")
                .join("chrom=chr1"),
        )
        .unwrap();
        let root = dir.path().to_str().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let flat = ParquetGwasResultsSource::discover(root, storage.clone(), None).unwrap();
        assert_eq!(flat.resolver.cohorts(), ["pop1"]);
        let walked = ParquetGwasResultsSource::discover_with_headline_policy(
            root,
            storage,
            None,
            true,
            &["chr1".to_string()],
            &[],
            false,
        )
        .unwrap();
        assert_eq!(walked.resolver.cohorts(), ["empty", "pop1"]);
        assert_eq!(planned_leaves(&walked), planned_leaves(&flat));
    }

    /// The second documented difference: a leaf child is a name, so the walk
    /// plans a Spark-style `part.parquet/` directory, while the prefix list
    /// sees the files inside it one level too deep and drops them. The walk
    /// then cannot read that planned path's footer and refuses the run.
    #[test]
    fn a_leaf_directory_named_parquet_is_planned_by_the_walk_only() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "pheA", "chr1");
        let spark_dir = "sample_set_id=pop1/phenotype_id=pheA/chrom=chr2/part.parquet";
        std::fs::create_dir_all(dir.path().join(spark_dir)).unwrap();
        std::fs::write(dir.path().join(spark_dir).join("part-00000.parquet"), b"").unwrap();
        let root = dir.path().to_str().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let flat = ParquetGwasResultsSource::discover(root, storage.clone(), None).unwrap();
        assert_eq!(flat.partitions.len(), 1);
        let error = ParquetGwasResultsSource::discover_with_headline_policy(
            root,
            storage,
            None,
            true,
            &[],
            &["pheA".to_string()],
            false,
        )
        .err()
        .expect("the walk plans the directory and refuses its footer");
        assert!(error.to_string().contains(spark_dir), "{error}");
    }

    /// A `--gwas-output` that does not exist names the root on the walk, as
    /// on the prefix list, rather than a requested axis value.
    #[test]
    fn a_missing_root_names_the_root_on_both_paths() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().join("missing");
        let root = root.to_str().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        for chromosomes in [Vec::new(), vec!["chr1".to_string()]] {
            let error = ParquetGwasResultsSource::list_for_headline_policy(
                root,
                storage.clone(),
                None,
                true,
                &chromosomes,
                &[],
                false,
            )
            .err()
            .expect("a missing root must error");
            let message = error.to_string();
            assert!(
                message.starts_with("no `sample_set_id=") && message.contains(root),
                "{chromosomes:?}: {message}"
            );
        }
    }

    /// A regular file with a Hive name is not a directory. Object stores list
    /// such a prefix as empty; the walk on local disk does the same, so a
    /// filtered replay plans what the prefix list plans for that selection.
    #[test]
    fn a_hive_named_file_is_an_empty_listing_on_the_walk() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_empty_leaf(dir.path(), cohort, "pheA", "chr1");
            write_empty_leaf(dir.path(), cohort, "pheB", "chr2");
        }
        write_chrom_first_leaf(dir.path(), "pop2", "chr1", "pheC");
        let cohort = dir.path().join("sample_set_id=pop1");
        for file in [
            dir.path().join("sample_set_id=pop3.tar.gz"),
            cohort.join("phenotype_id=junk.txt"),
            cohort.join("chrom=junk.txt"),
        ] {
            std::fs::write(file, b"").unwrap();
        }
        let root = dir.path().to_str().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let flat = ParquetGwasResultsSource::discover(root, storage.clone(), None).unwrap();
        assert_eq!(flat.resolver.cohorts(), ["pop1", "pop2"]);
        let everything = planned_leaves(&flat);
        for (chromosomes, phenotypes) in [
            (vec!["chr1".to_string()], Vec::new()),
            (Vec::new(), vec!["pheA".to_string()]),
            (vec!["chr1".to_string()], vec!["pheC".to_string()]),
            (
                vec!["chr1".to_string()],
                vec!["pheA".to_string(), "junk.txt".to_string()],
            ),
        ] {
            let walked = ParquetGwasResultsSource::discover_with_headline_policy(
                root,
                storage.clone(),
                None,
                true,
                &chromosomes,
                &phenotypes,
                false,
            )
            .unwrap_or_else(|error| panic!("{chromosomes:?} {phenotypes:?}: {error}"));
            assert_eq!(walked.resolver.cohorts(), flat.resolver.cohorts());
            let expected: BTreeSet<_> = everything
                .iter()
                .filter(|(_, chrom, phenotype, _)| {
                    (chromosomes.is_empty() || chromosomes.contains(chrom))
                        && (phenotypes.is_empty() || phenotypes.contains(phenotype))
                })
                .cloned()
                .collect();
            assert!(!expected.is_empty());
            assert_eq!(
                planned_leaves(&walked),
                expected,
                "{chromosomes:?} {phenotypes:?}"
            );
        }
    }

    /// A listed cohort without a slot is a listing bug. Finish reports it by
    /// name instead of panicking on the slot lookup.
    #[test]
    fn finish_names_a_listed_cohort_without_a_slot() {
        let dir = tempfile::tempdir().unwrap();
        let root = dir.path().to_str().unwrap();
        write_empty_leaf(dir.path(), "orphan", "P", "chr1");
        let listed = ListedReplaySource {
            root: root.to_string(),
            entries_by_cohort: BTreeMap::from([(
                "orphan".to_string(),
                vec![PartialEntry {
                    chrom: "chr1".to_string(),
                    phenotype_id: "P".to_string(),
                    relative_path: "sample_set_id=orphan/phenotype_id=P/chrom=chr1/data.parquet"
                        .to_string(),
                }],
            )]),
            cohorts: vec!["pop1".to_string()],
            cohort_warnings: Vec::new(),
            listed_partitions: Vec::new(),
            file_loader: ParquetFileLoader::from_root_path(root).unwrap(),
            allow_missing_headline_columns: true,
        };
        let error = listed
            .finish(&[])
            .err()
            .expect("a cohort without a slot must error");
        assert!(error.to_string().contains("'orphan'"), "{error}");
    }

    /// `list_all_objects_with_prefix` returns root-relative paths. A
    /// relative root that prefixes `sample_set_id=` must not be stripped
    /// from them again.
    #[test]
    fn a_relative_root_named_sample_keeps_the_partition_path() {
        let storage = Arc::new(empiroar_storage::InMemoryStorageBackend::new());
        let leaf = "sample_set_id=pop1/phenotype_id=phe/chrom=chr1/part.parquet";
        storage
            .write_file(&format!("sample/{leaf}"), Vec::new())
            .unwrap();
        for chromosomes in [Vec::new(), vec!["chr1".to_string()]] {
            let listed = ParquetGwasResultsSource::list_for_headline_policy(
                "sample",
                storage.clone(),
                None,
                true,
                &chromosomes,
                &[],
                false,
            )
            .expect("one leaf");
            let paths: Vec<&str> = listed.entries_by_cohort["pop1"]
                .iter()
                .map(|entry| entry.relative_path.as_str())
                .collect();
            assert_eq!(paths, [leaf], "{chromosomes:?}");
        }
    }

    #[test]
    fn discover_returns_empty_error_when_no_parquet_present() {
        let dir = tempfile::tempdir().unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let err = ParquetGwasResultsSource::discover(dir.path().to_str().unwrap(), storage, None)
            .err()
            .expect("must error on empty root");
        assert!(err.to_string().contains("no `sample_set_id="));
    }

    #[test]
    fn discover_groups_multiple_files_per_partition() {
        // Pre-compaction / legacy append-naive layout: a single (cohort, chrom,
        // phenotype) leaf can hold multiple `*.parquet` files (UUID-named
        // by the staging writer). discover() must surface every file as a
        // distinct PartitionEntry under the same group so drive() reads
        // them all.
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            for chrom in ["chr1", "chr2"] {
                for phen in ["pheA", "pheB"] {
                    let leaf = dir
                        .path()
                        .join(format!("sample_set_id={cohort}"))
                        .join(format!("chrom={chrom}"))
                        .join(format!("phenotype_id={phen}"));
                    std::fs::create_dir_all(&leaf).unwrap();
                    // Two parquet files in this leaf to exercise the
                    // multi-file-per-partition contract.
                    write_minimal_parquet(&leaf.join("aaa.parquet"));
                    write_minimal_parquet(&leaf.join("bbb.parquet"));
                    // Plus a non-parquet file that must be ignored.
                    std::fs::write(leaf.join("notes.txt"), b"").unwrap();
                }
            }
        }
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source =
            ParquetGwasResultsSource::discover(dir.path().to_str().unwrap(), storage, None)
                .expect("discover");
        // 2 cohorts * 2 chroms * 2 phenotypes * 2 files = 16 entries.
        assert_eq!(source.partitions.len(), 16);
        assert_eq!(source.resolver.cohorts(), &["pop1", "pop2"]);
    }

    #[test]
    fn discover_orders_cohorts_alphabetically_when_cohorts_is_omitted() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["zeta", "alpha"] {
            let leaf = dir
                .path()
                .join(format!("sample_set_id={cohort}"))
                .join("chrom=chr1")
                .join("phenotype_id=phe");
            std::fs::create_dir_all(&leaf).unwrap();
            write_minimal_parquet(&leaf.join("data.parquet"));
        }
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source =
            ParquetGwasResultsSource::discover(dir.path().to_str().unwrap(), storage, None)
                .expect("discover");
        assert_eq!(source.resolver.cohorts(), &["alpha", "zeta"]);
    }

    /// A zero-row parquet whose only column is `error_kind`. Finish reads its
    /// footer, the headline gate passes, and it names no Firth SE source.
    fn write_minimal_parquet(path: &std::path::Path) {
        let schema = Arc::new(arrow::datatypes::Schema::new(vec![
            arrow::datatypes::Field::new("error_kind", arrow::datatypes::DataType::Utf8, true),
        ]));
        let file = std::fs::File::create(path).unwrap();
        parquet::arrow::ArrowWriter::try_new(file, schema, None)
            .unwrap()
            .close()
            .unwrap();
    }

    fn write_empty_leaf(root: &std::path::Path, cohort: &str, phenotype: &str, chrom: &str) {
        let leaf = root
            .join(format!("sample_set_id={cohort}"))
            .join(format!("phenotype_id={phenotype}"))
            .join(format!("chrom={chrom}"));
        std::fs::create_dir_all(&leaf).unwrap();
        write_minimal_parquet(&leaf.join("data.parquet"));
    }

    /// A phenotype present in one of two cohorts is kept. The cohort that
    /// lacks the directory contributes nothing and keeps its resolver slot.
    #[test]
    fn discover_keeps_a_phenotype_present_in_one_cohort() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "P", "chr1");
        write_empty_leaf(dir.path(), "pop1", "P", "chr2");
        write_empty_leaf(dir.path(), "pop1", "Q", "chr1");
        write_empty_leaf(dir.path(), "pop1", "Q", "chr2");
        write_empty_leaf(dir.path(), "pop2", "Q", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            None,
            true,
            &[],
            &["P".to_string()],
            false,
        )
        .expect("phenotype P exists in pop1");
        assert_eq!(source.resolver.cohorts(), &["pop1", "pop2"]);
        assert_eq!(source.partitions.len(), 2);
        assert!(source
            .partitions
            .iter()
            .all(|entry| { entry.phenotype_id.as_ref() == "P" && entry.cohort_idx == 0 }));
        assert!(source
            .partitions
            .iter()
            .any(|entry| entry.chrom.as_ref() == "chr1"));
        assert!(source
            .partitions
            .iter()
            .any(|entry| entry.chrom.as_ref() == "chr2"));
    }

    /// A chromosome missing under one cohort's phenotype is skipped. The
    /// cohort that has it keeps its partition.
    #[test]
    fn discover_keeps_a_chromosome_present_in_one_cohort() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "Q", "chr1");
        write_empty_leaf(dir.path(), "pop1", "Q", "chr2");
        write_empty_leaf(dir.path(), "pop2", "Q", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            None,
            true,
            &["chr2".to_string()],
            &[],
            false,
        )
        .expect("chr2 exists under pop1");
        assert_eq!(source.resolver.cohorts(), &["pop1", "pop2"]);
        assert_eq!(source.partitions.len(), 1);
        let only = &source.partitions[0];
        assert_eq!(only.chrom.as_ref(), "chr2");
        assert_eq!(only.phenotype_id.as_ref(), "Q");
        assert_eq!(only.cohort_idx, 0);
    }

    /// Hive walk with chromosomes and phenotypes set, the production replay
    /// shape. A listed `sample_set_id` with no directory keeps its slot. The
    /// present ids stay in flag order. Every listed id absent names those ids.
    /// The leaves are empty bytes, so this stops at the listing: finish would
    /// open those footers, and the cohort decision is already made.
    #[test]
    fn discover_hive_path_skips_an_absent_cohort_and_errors_when_none_remain() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "Q", "chr1");
        write_empty_leaf(dir.path(), "pop2", "Q", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let root = dir.path().to_str().unwrap();
        let listed = ParquetGwasResultsSource::list_for_headline_policy(
            root,
            storage.clone(),
            Some(&[
                "mid".to_string(),
                "pop2".to_string(),
                "sas".to_string(),
                "pop1".to_string(),
            ]),
            true,
            &["chr1".to_string()],
            &["Q".to_string()],
            false,
        )
        .expect("present cohorts are enough");
        assert_eq!(listed.cohorts, ["mid", "pop2", "sas", "pop1"]);
        assert_eq!(
            listed.cohort_warnings(),
            ["--cohorts lists 2 cohort(s) absent from the GWAS output partitions: mid, sas"]
        );

        let err = ParquetGwasResultsSource::list_for_headline_policy(
            root,
            storage,
            Some(&["mid".to_string(), "sas".to_string()]),
            true,
            &["chr1".to_string()],
            &["Q".to_string()],
            false,
        )
        .err()
        .expect("every requested cohort absent");
        let message = err.to_string();
        assert!(
            message.contains("none have a GWAS output partition"),
            "{message}"
        );
        assert!(
            message.contains("mid") && message.contains("sas"),
            "{message}"
        );
    }

    /// A requested value no cohort has is an error naming the segment, not
    /// the empty-tree message.
    #[test]
    fn discover_errors_when_a_requested_phenotype_is_in_no_cohort() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "Q", "chr1");
        write_empty_leaf(dir.path(), "pop2", "Q", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let err = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            None,
            true,
            &[],
            &["missing".to_string()],
            false,
        )
        .err()
        .expect("phenotype missing from every cohort");
        let message = err.to_string();
        assert!(
            message.contains("phenotype_id=missing"),
            "unexpected error: {message}"
        );
        assert!(
            !message.contains("no `sample_set_id="),
            "missing selection must not be the empty-tree error: {message}"
        );
    }

    /// A phenotype directory that a cohort listed, with no parquet under the
    /// requested chromosome, is the same miss as a name the listing omitted.
    /// The names that have a parquet must still be discovered.
    #[test]
    fn listed_phenotype_without_parquet_is_skipped() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "kept", "chr1");
        let empty = dir
            .path()
            .join("sample_set_id=pop1")
            .join("phenotype_id=empty_pheno")
            .join("chrom=chr1");
        std::fs::create_dir_all(&empty).unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            None,
            true,
            &["chr1".to_string()],
            &["kept".to_string(), "empty_pheno".to_string()],
            false,
        )
        .expect("an empty phenotype directory must not fail the selection");
        assert_eq!(source.partitions.len(), 1);
        assert_eq!(source.partitions[0].phenotype_id.as_ref(), "kept");
    }

    #[test]
    fn discover_errors_when_a_requested_chromosome_is_in_no_cohort() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "Q", "chr1");
        write_empty_leaf(dir.path(), "pop2", "Q", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let err = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            None,
            true,
            &["missing".to_string()],
            &[],
            false,
        )
        .err()
        .expect("chromosome missing from every cohort");
        let message = err.to_string();
        assert!(
            message.contains("chrom=missing"),
            "unexpected error: {message}"
        );
        assert!(
            !message.contains("no `sample_set_id="),
            "missing selection must not be the empty-tree error: {message}"
        );
    }

    fn discover_chromosomes(
        root: &std::path::Path,
        chromosomes: &[&str],
    ) -> Result<BTreeSet<String>, Box<dyn Error>> {
        let chromosomes: Vec<String> = chromosomes.iter().map(|c| (*c).to_string()).collect();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        ParquetGwasResultsSource::discover_with_headline_policy(
            root.to_str().unwrap(),
            storage,
            None,
            true,
            &chromosomes,
            &[],
            false,
        )
        .map(|source| {
            source
                .partitions
                .iter()
                .map(|entry| entry.chrom.to_string())
                .collect()
        })
    }

    /// Meta matches the requested name verbatim against `chrom=` directories.
    /// A canonical request does not reach a legacy bare `chrom=1` tree, and a
    /// total miss is the same error as any other absent chromosome.
    #[test]
    fn canonical_request_does_not_match_legacy_bare_chromosome_directories() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "P", "1");
        let err = discover_chromosomes(dir.path(), &["chr1"])
            .expect_err("a legacy chrom=1 tree has no chrom=chr1 directory");
        assert!(
            err.to_string()
                .contains("requested chrom not found in any selected cohort")
                && err.to_string().contains("chrom=chr1"),
            "unexpected error: {err}"
        );
    }

    /// A partial miss keeps the chromosomes that exist and drops the rest.
    #[test]
    fn partially_absent_chromosome_request_keeps_the_present_chromosome() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "P", "chr1");
        write_empty_leaf(dir.path(), "pop1", "P", "2");
        let kept = discover_chromosomes(dir.path(), &["chr1", "chr2"]).unwrap();
        assert_eq!(kept, BTreeSet::from(["chr1".to_string()]));
    }

    /// An all-chromosomes request reads whatever `chrom=` directories exist,
    /// so a legacy bare tree is consumed with its bare labels.
    #[test]
    fn all_chromosomes_request_reads_legacy_bare_chromosome_directories() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "P", "1");
        let kept = discover_chromosomes(dir.path(), &[]).unwrap();
        assert_eq!(kept, BTreeSet::from(["1".to_string()]));
    }

    /// Both axes set, and the phenotype exists in only one cohort. The other
    /// cohort contributes nothing. That is not an error.
    #[test]
    fn discover_keeps_a_partial_phenotype_when_both_axes_are_set() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "P", "chr1");
        write_empty_leaf(dir.path(), "pop2", "Q", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let listed = ParquetGwasResultsSource::list_for_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            None,
            true,
            &["chr1".to_string()],
            &["P".to_string()],
            false,
        )
        .expect("P exists in pop1");
        // An omitted filter keeps a slot for the cohort that wrote no
        // selected parquet and records no warning.
        assert!(listed.cohort_warnings().is_empty());
        let source = listed.finish(&[]).unwrap();
        assert_eq!(source.resolver.cohorts(), &["pop1", "pop2"]);
        assert_eq!(source.partitions.len(), 1);
        assert_eq!(source.partitions[0].phenotype_id.as_ref(), "P");
        assert_eq!(source.partitions[0].cohort_idx, 0);
    }

    /// Chrom-first layout, chromosome present under one cohort only.
    #[test]
    fn discover_keeps_a_partial_chromosome_on_chrom_first_layout() {
        let dir = tempfile::tempdir().unwrap();
        for (cohort, chrom) in [("pop1", "chr2"), ("pop2", "chr1")] {
            let leaf = dir
                .path()
                .join(format!("sample_set_id={cohort}"))
                .join(format!("chrom={chrom}"))
                .join("phenotype_id=Q");
            std::fs::create_dir_all(&leaf).unwrap();
            write_minimal_parquet(&leaf.join("data.parquet"));
        }
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            None,
            true,
            &["chr2".to_string()],
            &["Q".to_string()],
            false,
        )
        .expect("chr2 exists under pop1");
        assert_eq!(source.resolver.cohorts(), &["pop1", "pop2"]);
        assert_eq!(source.partitions.len(), 1);
        assert_eq!(source.partitions[0].chrom.as_ref(), "chr2");
    }

    /// Both axes omitted is the prefix list. A `--cohorts` id with no parquet
    /// keeps its slot. A list whose every id is absent names those ids.
    #[test]
    fn discover_flat_path_skips_absent_cohorts_and_errors_when_none_remain() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "Q", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let root = dir.path().to_str().unwrap();
        let listed = ParquetGwasResultsSource::list_for_headline_policy(
            root,
            storage.clone(),
            Some(&["pop1".to_string(), "missing".to_string()]),
            true,
            &[],
            &[],
            false,
        )
        .expect("a present cohort is enough");
        assert_eq!(listed.cohorts, ["pop1", "missing"]);
        assert_eq!(
            listed.cohort_warnings(),
            ["--cohorts lists 1 cohort(s) absent from the GWAS output partitions: missing"]
        );

        let err = ParquetGwasResultsSource::discover_with_headline_policy(
            root,
            storage,
            Some(&["mid".to_string(), "sas".to_string()]),
            true,
            &[],
            &[],
            false,
        )
        .err()
        .expect("every requested cohort absent");
        let message = err.to_string();
        assert!(
            message.contains("none have a GWAS output partition"),
            "unexpected error: {message}"
        );
        assert!(
            message.contains("mid") && message.contains("sas"),
            "{message}"
        );
    }

    /// pop2's leaf is not parquet, so its footer read fails. Its schema is
    /// unknown, so the headline gate cannot clear it. Finish refuses it by
    /// path before the plan is built, instead of leaving it for the drive.
    #[test]
    fn finish_refuses_a_file_whose_footer_read_failed() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "qt", "chr1");
        let corrupt = dir
            .path()
            .join("sample_set_id=pop2")
            .join("phenotype_id=qt")
            .join("chrom=chr1");
        std::fs::create_dir_all(&corrupt).unwrap();
        std::fs::write(corrupt.join("part-0.parquet"), b"not parquet").unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let message =
            ParquetGwasResultsSource::discover(dir.path().to_str().unwrap(), storage, None)
                .err()
                .expect("an unreadable footer must fail finish")
                .to_string();
        assert!(
            message.contains("sample_set_id=pop2/phenotype_id=qt/chrom=chr1/part-0.parquet"),
            "{message}"
        );
        assert!(
            message.contains("Failed to create parquet reader"),
            "the refusal must carry the read error: {message}"
        );
    }

    /// A skip set known before the schema scan drops those leaves, and the
    /// cohort whose every file was skipped still occupies its resolver slot.
    /// The full plan is the listing, not the leaves that remain.
    #[test]
    fn discover_does_not_footer_read_a_skipped_partition() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "qt", "chr1");
        write_empty_leaf(dir.path(), "pop1", "bmi", "chr1");
        // A directory named like a parquet fails a footer read, which fails
        // finish. The skip must drop it before that read.
        let unreadable = dir
            .path()
            .join("sample_set_id=pop2")
            .join("phenotype_id=qt")
            .join("chrom=chr1")
            .join("data.parquet");
        std::fs::create_dir_all(&unreadable).unwrap();
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let listed = ParquetGwasResultsSource::list_for_headline_policy(
            dir.path().to_str().unwrap(),
            storage.clone(),
            Some(&["pop1".to_string(), "pop2".to_string()]),
            true,
            &["chr1".to_string()],
            &[],
            false,
        )
        .expect("both cohorts have a partition before the skip");
        assert_eq!(
            listed.listed_partitions(),
            &[
                ("bmi".to_string(), "chr1".to_string()),
                ("qt".to_string(), "chr1".to_string()),
            ]
        );
        let source = listed
            .finish(&[("qt".to_string(), "chr1".to_string())])
            .expect("skip drops leaves after the cohort set is resolved");
        assert_eq!(source.resolver.cohorts(), &["pop1", "pop2"]);
        assert_eq!(source.partitions.len(), 1);
        assert_eq!(source.partitions[0].phenotype_id.as_ref(), "bmi");
        assert_eq!(source.partitions[0].cohort_idx, 0);
        assert!(
            source
                .partitions
                .iter()
                .all(|entry| !entry.parquet_relative_path.contains("phenotype_id=qt")),
            "a skipped leaf must not remain on the plan"
        );
    }

    /// A repeated chromosome or phenotype is one selection, not an error,
    /// and does not plan a leaf twice.
    #[test]
    fn a_repeated_chromosome_or_phenotype_is_selected_once() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "P", "chr1");
        write_empty_leaf(dir.path(), "pop1", "Q", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let repeated = |value: &str| vec![value.to_string(), value.to_string()];
        for (chromosomes, phenotypes) in [
            (Vec::new(), repeated("P")),
            (repeated("chr1"), repeated("P")),
        ] {
            let listed = ParquetGwasResultsSource::list_for_headline_policy(
                dir.path().to_str().unwrap(),
                storage.clone(),
                None,
                true,
                &chromosomes,
                &phenotypes,
                false,
            )
            .expect("a repeated value is selected once");
            assert_eq!(
                listed.listed_partitions(),
                [("P".to_string(), "chr1".to_string())]
            );
            assert_eq!(listed.entries_by_cohort["pop1"].len(), 1, "{chromosomes:?}");
        }
    }

    /// A supplied `--cohorts` list with no ids is an error on both paths, not
    /// an omitted filter.
    #[test]
    fn an_empty_cohort_filter_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "pop1", "P", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        for chromosomes in [Vec::new(), vec!["chr1".to_string()]] {
            let error = ParquetGwasResultsSource::list_for_headline_policy(
                dir.path().to_str().unwrap(),
                storage.clone(),
                Some(&[]),
                true,
                &chromosomes,
                &[],
                false,
            )
            .err()
            .expect("an empty filter must error");
            assert_eq!(
                error.to_string(),
                "cohort filter must not be empty when supplied"
            );
        }
    }

    /// A repeated `--cohorts` id is one error on both paths: the resolver
    /// keeps one index per name, so a repeat would leave an empty slot.
    #[test]
    fn a_repeated_cohort_id_is_an_error() {
        let dir = tempfile::tempdir().unwrap();
        write_empty_leaf(dir.path(), "EUR", "P", "chr1");
        write_empty_leaf(dir.path(), "AFR", "P", "chr1");
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let filter = ["EUR", "AFR", "EUR"].map(String::from);
        for chromosomes in [Vec::new(), vec!["chr1".to_string()]] {
            let error = ParquetGwasResultsSource::list_for_headline_policy(
                dir.path().to_str().unwrap(),
                storage.clone(),
                Some(&filter),
                true,
                &chromosomes,
                &[],
                false,
            )
            .err()
            .expect("a repeated id must error");
            assert_eq!(
                error.to_string(),
                "--cohorts lists 1 repeated cohort id(s): EUR"
            );
        }
    }

    /// Two cohorts of `phenotypes` chr1 leaves each, and the path of one of
    /// them. A chr1 selection lists every leaf in one round.
    fn leaf_round_fixture(root: &std::path::Path, phenotypes: usize) -> std::path::PathBuf {
        for cohort in ["pop1", "pop2"] {
            for phenotype in 0..phenotypes {
                write_empty_leaf(root, cohort, &format!("phe{phenotype}"), "chr1");
            }
        }
        root.join("sample_set_id=pop1")
            .join("phenotype_id=phe0")
            .join("chrom=chr1")
    }

    fn list_chr1(storage: Arc<RecordingStorage>, root: &std::path::Path) -> Box<dyn Error> {
        match ParquetGwasResultsSource::list_for_headline_policy(
            root.to_str().unwrap(),
            storage,
            None,
            true,
            &["chr1".to_string()],
            &[],
            false,
        ) {
            Err(error) => error,
            Ok(_) => panic!("the listing must fail"),
        }
    }

    /// A failed leaf listing in the middle of a round fails discover and
    /// names that path.
    #[test]
    fn a_failed_leaf_listing_fails_discover_and_names_the_path() {
        let dir = tempfile::tempdir().unwrap();
        let failing = leaf_round_fixture(dir.path(), 20);
        let storage = Arc::new(RecordingStorage {
            fail_listing: Some(failing.clone()),
            ..RecordingStorage::default()
        });
        let error = list_chr1(storage, dir.path());
        assert_eq!(
            error.to_string(),
            format!(
                "failed to list '{}': injected listing failure",
                failing.display()
            )
        );
    }

    /// Cancellation requested by one leaf listing stops the listings of the
    /// same round that have not started, and discover returns the cancel.
    #[test]
    fn cancellation_during_a_listing_round_returns_cancelled() {
        if !crate::test_support::rerun_in_fresh_process(
            module_path!(),
            "cancellation_during_a_listing_round_returns_cancelled",
        ) {
            return;
        }
        struct Reset;
        impl Drop for Reset {
            fn drop(&mut self) {
                empiroar_core::cancel::reset_cancel();
            }
        }
        let _reset = Reset;
        let dir = tempfile::tempdir().unwrap();
        let leaves = 2 * 40;
        let cancelling = leaf_round_fixture(dir.path(), 40);
        let storage = Arc::new(RecordingStorage {
            list_delay: std::time::Duration::from_millis(20),
            cancel_on_listing: Some(cancelling),
            ..RecordingStorage::default()
        });
        let error = list_chr1(storage.clone(), dir.path());
        assert!(
            error
                .downcast_ref::<empiroar_core::cancel::Cancelled>()
                .is_some(),
            "{error}"
        );
        let listed_leaves = storage
            .listed()
            .iter()
            .filter(|path| path.ends_with("chrom=chr1"))
            .count();
        assert!(
            listed_leaves < leaves,
            "every leaf was listed after the cancel: {listed_leaves}"
        );
    }
}
