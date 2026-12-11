//! Genome-wide locus discovery for the stepwise-conditional loci mode.
//!
//! Reads an existing partitioned GWAS Parquet output (produced by a prior
//! `empiroar gwas` run) for a single `(sample_set_id, phenotype_id)` target,
//! keeps only the genome-wide significant variants, and groups them into
//! independent association loci per chromosome. Each discovered locus becomes
//! one region in which the downstream stepwise-conditional decomposition runs.
//!
//! Two locus-shaping strategies are supported (selectable per run):
//!
//! - [`LocusStrategy::FixedMerge`] is faithful to the reference
//!   `_get_gwas_loci_unique` sketch: greedily open a fixed `+/- buffer_bp`
//!   window around the most significant unclaimed hit, drop every hit inside,
//!   iterate until none remain, then interval-merge any overlapping windows
//!   (keeping the best-p variant per merged locus).
//! - [`LocusStrategy::Adaptive`] additionally grows a locus outward while
//!   contiguous significant signal remains near a boundary, so a very broad,
//!   strong peak can expand well beyond `2 * buffer_bp` (capped by
//!   `max_locus_span_bp`). The fixed window is the floor.
//!
//! # The read path
//!
//! Discovery runs once per run, but on a genome-wide GWAS output it is a large
//! fixed cost, so the read is shaped to move as few bytes as possible:
//!
//! 1. **One narrow LIST.** The target's files live under
//!    `sample_set_id=<s>/phenotype_id=<p>/chrom=<c>/`, so the listing prefix is
//!    built down to the `phenotype_id` level instead of listing the output root
//!    and filtering client-side. On a tree holding many sample sets and
//!    phenotypes that is the difference between listing the run's own partition
//!    and listing every partition anyone has ever written there. The prefix must
//!    follow [`partition_columns::gwas_partition_column_names`] order
//!    (`sample_set_id`, `phenotype_id`, `chrom`): a prefix in any other order
//!    matches nothing and surfaces only as "no GWAS Parquet files found".
//! 2. **Row-group pruning, then column-chunk range reads.** A remote
//!    `ParquetFileLoader::open_builder` downloads the *whole object* before any
//!    `ProjectionMask` or `with_row_groups` is applied, so those save decode CPU
//!    and zero network bytes. The remote path therefore uses
//!    `ParquetObjectReader` + `ParquetRecordBatchStreamBuilder`, whose footer read
//!    is followed by range reads of only the selected column chunks. Discovery
//!    wants `p_value <= locus_p_threshold`, and a genome-wide result file's row
//!    groups are overwhelmingly non-significant, so the footer's `p_value`
//!    minimum prunes most of them before a byte of data is fetched.
//!    The pruning itself is
//!    [`empiroar_genotype_io::row_group_pruning::admitted_row_groups`], shared
//!    with the sumstats readers; it lives in `empiroar-genotype-io` because that
//!    is the one crate both this crate and `empiroar-sumstats` already depend on.
//!    `empiroar-sumstats` deliberately refuses an `empiroar-gwas` dependency;
//!    this crate depends on it so a missing discovery column uses the same
//!    `SumstatError::MissingColumns` as the other GWAS readers.
//!    The footer is fetched exactly once per file: the builder that read it is
//!    the same builder the row-group read is built from. Re-opening a builder to
//!    read the pruned groups would re-fetch the footer, which on a small file can
//!    cost more than the whole-object download it replaced.
//! 3. **Bounded-concurrency per-file reads.** Remote files are read
//!    [`DISCOVERY_FILE_CONCURRENCY`] at a time and reassembled by submission
//!    index, so the candidate list does not depend on which read finished first.
//!    The reassembly is for reproducibility of the candidate list (and of the
//!    logs and diffs taken from it), not for the loci: those are invariant under
//!    candidate order, because [`discover_from_candidates`] groups through a
//!    `BTreeMap` and orders within a chromosome by the total
//!    `(p_value, position, variant_id)` key.
//!
//! The local path keeps the synchronous `File`-backed reader -- it crosses no
//! network, so only the row-group pruning and the projection (both decode
//! savings) carry over -- but reads its files through rayon, which preserves
//! input order because the iterator is indexed.
//!
//! Every remote read is booked to
//! [`DISCOVERY_ROW_GROUP`](empiroar_storage::s3_io_profiling::phases::DISCOVERY_ROW_GROUP)
//! so an `s3-io-profiling` run accounts for discovery's footer and column-chunk
//! bytes instead of leaving them off the report.

use std::collections::BTreeMap;
use std::error::Error;

use log::info;

use empiroar_identity::variant_utils::RegionalInterval;
use empiroar_storage::StorageBackend;

/// How discovered loci are shaped from the significant-variant set.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum LocusStrategy {
    /// Fixed `+/- buffer_bp` window per lead, then interval-merge overlaps.
    /// Faithful to the reference `_get_gwas_loci_unique` sketch.
    FixedMerge,
    /// Fixed window as a floor, then grow outward while contiguous significant
    /// signal remains within `extend_gap_bp` of a boundary (up to
    /// `max_locus_span_bp`), then interval-merge overlaps. Captures very broad
    /// peaks as single large loci.
    Adaptive,
}

impl LocusStrategy {
    /// Parse the CLI/Python spelling (`fixed-merge` / `adaptive`).
    pub fn parse(value: &str) -> Result<Self, Box<dyn Error>> {
        match value {
            "fixed-merge" => Ok(LocusStrategy::FixedMerge),
            "adaptive" => Ok(LocusStrategy::Adaptive),
            other => Err(format!(
                "unknown locus strategy '{other}' (expected 'fixed-merge' or 'adaptive')"
            )
            .into()),
        }
    }

    /// Canonical CLI/Python spelling.
    pub fn label(&self) -> &'static str {
        match self {
            LocusStrategy::FixedMerge => "fixed-merge",
            LocusStrategy::Adaptive => "adaptive",
        }
    }
}

/// A genome-wide significant variant considered for locus discovery.
#[derive(Debug, Clone)]
pub struct LeadCandidate {
    pub variant_id: String,
    pub chrom: String,
    pub position: u32,
    pub p_value: f64,
}

/// A discovered association locus: the merged interval, its lead (best-p)
/// variant, and the other significant variants absorbed into it.
#[derive(Debug, Clone)]
pub struct LocusRegion {
    /// Stable, per-run-unique identifier, e.g. `label_chr1_1000_2000`.
    pub locus_id: String,
    /// The genomic interval this locus spans.
    pub interval: RegionalInterval,
    /// Best-p variant across the merged locus (`chr:pos:ref:alt`).
    pub lead_variant: String,
    /// Best-p variant's p-value.
    pub lead_p_value: f64,
    /// Other significant variant ids absorbed into this locus (lead excluded).
    pub other_variant_ids: Vec<String>,
    /// P-values of `other_variant_ids`, index-aligned.
    pub other_variant_pvalues: Vec<f64>,
    /// Number of significant variants in the locus (lead + others).
    pub n_significant: usize,
    /// Discovery-shape accounting: how this locus's interval was formed. Lets
    /// the report explain what (if anything) the adaptive strategy did beyond
    /// the fixed floor.
    pub shape: LocusShape,
}

/// How a locus interval was shaped during discovery.
///
/// Every locus starts from a `+/- buffer_bp` "floor" window around its
/// best-p hit. `FixedMerge` only ever widens that via the second-pass overlap
/// merge; `Adaptive` may additionally *grow* a window outward while contiguous
/// significant signal remains within `extend_gap_bp` of a boundary, before the
/// same overlap merge runs. These counters make that difference observable
/// (e.g. "adaptive grew this locus in 3 extension steps beyond the fixed
/// floor").
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct LocusShape {
    /// Span (bp) of the fixed `+/- buffer_bp` floor window of the seed lead,
    /// before any adaptive growth or overlap merge.
    pub floor_span_bp: u32,
    /// Span (bp) of the seed window after adaptive growth but before the
    /// overlap-merge pass. Equals `floor_span_bp` for `FixedMerge`.
    pub grown_span_bp: u32,
    /// Number of adaptive boundary-extension steps taken (0 for `FixedMerge`
    /// and for adaptive windows that never grew).
    pub extension_steps: usize,
    /// Number of source windows merged into this locus by the overlap-merge
    /// pass (1 = no merge; >1 = this many pre-merge windows collapsed).
    pub merged_window_count: usize,
}

impl LocusShape {
    /// Whether the adaptive strategy grew the seed window beyond its floor.
    pub fn adaptively_grew(&self) -> bool {
        self.extension_steps > 0 && self.grown_span_bp > self.floor_span_bp
    }
}

/// Parameters that shape locus discovery.
#[derive(Debug, Clone)]
pub struct DiscoveryParams {
    pub strategy: LocusStrategy,
    /// Half-window (base pairs) opened on each side of a lead.
    pub buffer_bp: u32,
    /// Adaptive only: keep extending a boundary while a significant variant
    /// lies within this gap of it.
    pub extend_gap_bp: u32,
    /// Adaptive only: hard cap on total locus span (base pairs).
    pub max_locus_span_bp: u32,
    /// Keep variants with `p_value <= locus_p_threshold`.
    pub locus_p_threshold: f64,
    /// Optional label prefixed onto every `locus_id`.
    pub region_label: Option<String>,
}

/// The column whose row-group statistics prune the read.
pub(super) const P_VALUE_COLUMN: &str = "p_value";

/// Columns discovery decodes from each GWAS Parquet file. `chrom` is recovered
/// from the partition path, so it is not projected.
///
/// Order is presentation only: every leaf is resolved by name (see
/// [`discovery_read::DiscoveryLeaves::resolve`]), so reordering or extending this list cannot
/// silently point the pruning at a different column.
pub(super) const DISCOVERY_PROJECTION_COLUMNS: &[&str] =
    &["genetic_entity_id", "position", P_VALUE_COLUMN];

/// Max in-flight per-file reads on the remote discovery path.
///
/// Bounded so a genome-wide output (one file per chromosome, more once the
/// writer shards) does not open hundreds of concurrent object-store requests.
/// The reads run on the shared storage runtime the composition root's
/// accepted policy sized (acquired lazily on the first remote read), so a
/// small multiple keeps the workers busy without oversubscribing -- the
/// same reasoning, and the same value, as `plan_blocks`'
/// `REMOTE_FOOTER_CONCURRENCY`.
pub(super) const DISCOVERY_FILE_CONCURRENCY: usize = 16;

/// Read the significant-variant set for `(sample_set_id, phenotype_id)` from a
/// prior GWAS output tree, then discover loci per chromosome.
///
/// `target_chromosomes` (when non-empty) restricts discovery to those chroms.
/// Each is canonicalized and must have a partition under the target, or the
/// call fails before any file is read.
pub fn discover_loci(
    gwas_output: &str,
    storage: &dyn StorageBackend,
    sample_set_id: &str,
    phenotype_id: &str,
    target_chromosomes: &[String],
    params: &DiscoveryParams,
) -> Result<Vec<LocusRegion>, Box<dyn Error>> {
    let candidates = discovery_read::read_significant_candidates(
        gwas_output,
        storage,
        sample_set_id,
        phenotype_id,
        target_chromosomes,
        params.locus_p_threshold,
    )?;
    info!(
        "Locus discovery: {} significant variants (p <= {:.3e}) for sample_set={} phenotype={}",
        candidates.len(),
        params.locus_p_threshold,
        sample_set_id,
        phenotype_id
    );
    Ok(discover_from_candidates(candidates, params))
}

#[path = "discovery_read/mod.rs"]
mod discovery_read;
#[path = "discovery_windows.rs"]
mod discovery_windows;

/// Discover loci from an already-loaded significant-variant set. Split from
/// the reader so the algorithm is unit-testable without Parquet fixtures.
pub fn discover_from_candidates(
    candidates: Vec<LeadCandidate>,
    params: &DiscoveryParams,
) -> Vec<LocusRegion> {
    // Collapse duplicate variant ids to one candidate (best/min p-value). A
    // partitioned GWAS tree can legitimately repeat a `genetic_entity_id`
    // across part files (e.g. overlapping row groups or re-run appends); left
    // unmerged, each copy would be counted independently and inflate
    // `n_significant` (and could seed spurious windows). Keying on variant id
    // and keeping the strongest hit makes discovery robust to that.
    let candidates = discovery_windows::dedup_candidates_keep_best_p(candidates);

    // Group by chromosome; loci never cross chromosome boundaries.
    let mut by_chrom: BTreeMap<String, Vec<LeadCandidate>> = BTreeMap::new();
    for c in candidates {
        by_chrom.entry(c.chrom.clone()).or_default().push(c);
    }

    let mut loci: Vec<LocusRegion> = Vec::new();
    for (chrom, chrom_candidates) in by_chrom {
        let windows = match params.strategy {
            LocusStrategy::FixedMerge => {
                discovery_windows::fixed_windows(&chrom_candidates, params.buffer_bp)
            }
            LocusStrategy::Adaptive => {
                discovery_windows::adaptive_windows(&chrom_candidates, params)
            }
        };
        let merged = discovery_windows::merge_windows(windows);
        for window in &merged {
            loci.push(discovery_windows::resolve_locus(
                &chrom,
                &chrom_candidates,
                window,
                params.region_label.as_deref(),
            ));
        }
    }
    loci
}
