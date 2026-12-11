//! Dataset metadata record types and chromosome mapping order.

use empiroar_core::chromosome::selection::{ChromosomeSelection, ChromosomeSelectionError};
use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_runtime::run_metadata::ResourceProfileSummary;

/// Metadata for a parquet dataset
/// Only really needed for genetic data, phenotype and covariate data doesn not require so much management
#[derive(Clone, serde::Serialize, serde::Deserialize)]
pub struct ParquetDatasetMetadata {
    /// Total number of samples in the dataset
    pub total_sample_count: usize,
    /// Total number of entities (variants) in the dataset
    pub total_entity_count: usize,
    /// Ordered sample IDs (same order as in the data)
    pub sample_ids: Vec<String>,
    /// User description of the dataset
    pub description: String,
    /// Mapping of chromosome regions to parquet files
    pub file_mappings: Vec<ChromosomeFileMapping>,
    /// On-disk `.roar` format version; distinct from `package_version`.
    ///
    /// Legacy datasets without the field read as
    /// [`empiroar_core::LEGACY_ROAR_FORMAT_VERSION`] (`1`). Governs reader
    /// compatibility (see [`empiroar_core::check_reader_compatibility`]).
    #[serde(default = "empiroar_core::roar_format_version::legacy_roar_format_version")]
    pub roar_format_version: u32,
    /// Package version that created/updated this dataset
    #[serde(default)]
    pub package_version: String,
    /// Last update timestamp in ISO 8601 UTC format
    #[serde(default)]
    pub last_updated_utc: String,
    /// Total wall-clock duration for the run that produced this metadata, in seconds.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub duration_seconds: Option<f64>,
    /// Optional resource profile summary for the run.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub resource_profile: Option<ResourceProfileSummary>,
    /// True when convert used `--reference` for allele alignment.
    #[serde(default)]
    pub reference_used: bool,
    /// True when convert applied full-cohort minor-allele bitmap encoding.
    #[serde(default)]
    pub minor_allele_encoded: bool,
    /// Policy for unaligned reference exceptions during convert (`keep` or `drop`).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub reference_unaligned_variants: Option<String>,
    /// Kind of genetic entity every row identifies (dataset-wide constant).
    ///
    /// Persisted as its `snake_case` name (`"variant"`, `"gene_burden"`,
    /// `"composite"`).
    /// Legacy `metadata.json` written before this field reads as `Variant` via
    /// `#[serde(default)]`.
    #[serde(default)]
    pub genetic_entity_type: empiroar_core::genetic_entity_type::GeneticEntityType,
    /// How the stored hard calls were made. Absent when no single rule is known
    /// for every partition: a dataset written before the key existed, a writer
    /// that states no rule (such as burden output), or a merge with such data.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub hard_calls: Option<HardCallRule>,
}

impl ParquetDatasetMetadata {
    /// The coding contract this dataset was written under: what a writer that
    /// derives a dataset from it carries forward. An unrecognised
    /// `reference_unaligned_variants` string reads as `None`, since the policy
    /// records how the input was built and no derived writer acts on it.
    pub fn coding(&self) -> DatasetCodingMetadata {
        DatasetCodingMetadata {
            reference_used: self.reference_used,
            minor_allele_encoded: self.minor_allele_encoded,
            reference_unaligned_variants: self
                .reference_unaligned_variants
                .as_deref()
                .and_then(empiroar_core::ReferenceUnalignedVariants::from_metadata_str),
            genetic_entity_type: self.genetic_entity_type,
            hard_calls: self.hard_calls,
        }
    }
}

/// Dataset-wide genotype coding contract stamped into `metadata.json`.
///
/// Bundles the coding fields every metadata writer must agree on so a new
/// coding field is added in one value object rather than threaded as another
/// positional argument through each writer signature. The append-uniformity
/// contract for these fields lives in [`require_uniform_on_append`].
#[derive(Debug, Clone, Copy, PartialEq, Eq, Default)]
pub struct DatasetCodingMetadata {
    /// True when convert used `--reference` for allele alignment.
    pub reference_used: bool,
    /// True when convert applied full-cohort minor-allele bitmap encoding.
    pub minor_allele_encoded: bool,
    /// Policy for unaligned reference exceptions during convert.
    pub reference_unaligned_variants: Option<empiroar_core::ReferenceUnalignedVariants>,
    /// Kind of genetic entity every row in this dataset identifies.
    ///
    /// A `.roar` dataset is homogeneous: convert/import writes `Variant`, the
    /// gene-burden writer writes `GeneBurden`. Carried at the dataset level
    /// (not per row) and enforced uniform on append, so position/allele
    /// consumers branch once per dataset instead of per row.
    pub genetic_entity_type: empiroar_core::genetic_entity_type::GeneticEntityType,
    /// How the hard calls were made; `None` when the writer cannot state one.
    /// Merged on append by [`merge_hard_calls_on_append`], not
    /// [`require_uniform_on_append`], because absence is a value.
    pub hard_calls: Option<HardCallRule>,
}

impl DatasetCodingMetadata {
    /// Canonical Tier-C parquet-ALT dataset: no reference alignment, no minor
    /// encoding, no unaligned-variant policy. Matches the defaults `build_dataset`
    /// stamps when no coding is configured.
    pub const TIER_C: Self = Self {
        reference_used: false,
        minor_allele_encoded: false,
        reference_unaligned_variants: None,
        genetic_entity_type: empiroar_core::genetic_entity_type::GeneticEntityType::Variant,
        hard_calls: None,
    };

    pub fn new(
        reference_used: bool,
        minor_allele_encoded: bool,
        reference_unaligned_variants: Option<empiroar_core::ReferenceUnalignedVariants>,
    ) -> Self {
        Self {
            reference_used,
            minor_allele_encoded,
            reference_unaligned_variants,
            genetic_entity_type: empiroar_core::genetic_entity_type::GeneticEntityType::Variant,
            hard_calls: None,
        }
    }

    pub fn with_hard_calls(self, hard_calls: Option<HardCallRule>) -> Self {
        Self { hard_calls, ..self }
    }
}

/// Mapping of chromosome region to parquet file
#[derive(Debug, serde::Serialize, serde::Deserialize, Clone, PartialEq, Eq)]
pub struct ChromosomeFileMapping {
    /// Chromosome name
    pub chrom: String,
    /// Minimum position in the file
    pub min_pos: u32,
    /// Maximum position in the file
    pub max_pos: u32,
    /// Relative path to the parquet file from the dataset root
    pub file_path: String,
    /// Number of variant rows in this file.
    ///
    /// Lets `total_entity_count` be derived as the sum over (deduplicated)
    /// mappings rather than accumulated separately, which keeps concurrent /
    /// re-run metadata commits idempotent. Legacy `metadata.json`
    /// written before this field read as `0`, so a reader must tolerate a
    /// zero count; the parquet footers always carry row-group row counts.
    #[serde(default)]
    pub row_count: usize,
}

/// How many repeated paths the open-time warning names.
const NAMED_REPEATS: usize = 5;

/// Leave one mapping per file path. A later mapping identical to an earlier
/// one in chromosome and position range is dropped, and its path returned,
/// in file-map order; the kept mapping takes the repeat's row count when
/// its own is 0 (metadata written before row counts). A later mapping that
/// disagrees with the earlier one is a [`RepeatedPathConflict`]: which one
/// describes the file cannot be told. Opening a dataset and merging
/// metadata on a write both go through this.
pub(crate) fn drop_repeated_paths(
    mappings: &mut Vec<ChromosomeFileMapping>,
) -> Result<Vec<String>, Box<RepeatedPathConflict>> {
    let mut first: std::collections::HashMap<String, (usize, usize)> =
        std::collections::HashMap::new();
    let mut kept: Vec<ChromosomeFileMapping> = Vec::with_capacity(mappings.len());
    let mut repeats = Vec::new();
    for (at, mapping) in mappings.drain(..).enumerate() {
        let Some(&(earlier_at, earlier)) = first.get(&mapping.file_path) else {
            first.insert(mapping.file_path.clone(), (at, kept.len()));
            kept.push(mapping);
            continue;
        };
        let earlier = &mut kept[earlier];
        let range = |m: &ChromosomeFileMapping| (m.chrom.clone(), m.min_pos, m.max_pos);
        if range(earlier) != range(&mapping) {
            return Err(Box::new(RepeatedPathConflict {
                earlier: (earlier_at, earlier.clone()),
                later: (at, mapping),
            }));
        }
        if earlier.row_count == 0 {
            earlier.row_count = mapping.row_count;
        }
        repeats.push(mapping.file_path);
    }
    *mappings = kept;
    Ok(repeats)
}

/// Two mappings of one file path that disagree in chromosome or range, each
/// with its position in the file map [`drop_repeated_paths`] was given.
/// Displayed, it is the open-time refusal of the dataset's `metadata.json`.
#[derive(Debug)]
pub(crate) struct RepeatedPathConflict {
    earlier: (usize, ChromosomeFileMapping),
    later: (usize, ChromosomeFileMapping),
}

impl RepeatedPathConflict {
    /// The refusal of a metadata write whose file map is the dataset's
    /// first `stored` mappings followed by this write's: which entry is
    /// stored and which is new, and that `metadata.json` is unchanged.
    pub(crate) fn refusing_a_write(&self, stored: usize) -> String {
        let path = &self.later.1.file_path;
        let (earlier, later) = (entry(&self.earlier.1), entry(&self.later.1));
        let conflict = match (self.earlier.0 < stored, self.later.0 < stored) {
            (true, true) => format!(
                "the stored metadata.json lists file '{path}' twice with different entries: \
                 {earlier} and {later}. Keep the entry that describes the file, remove the \
                 other from file_mappings in metadata.json, and retry"
            ),
            (true, false) => format!(
                "this write's entry for file '{path}' ({later}) disagrees with the dataset's \
                 stored entry ({earlier}). Write to a new output path, or use overwrite to \
                 rewrite the dataset"
            ),
            _ => format!(
                "this write produced two different entries for file '{path}': {earlier} and \
                 {later}"
            ),
        };
        format!("Refused to write metadata.json, which is unchanged: {conflict}")
    }
}

impl std::fmt::Display for RepeatedPathConflict {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(
            f,
            "metadata.json lists file '{}' twice with different entries: {} and {}. Keep the \
             entry that describes the file and remove the other from file_mappings",
            self.later.1.file_path,
            entry(&self.earlier.1),
            entry(&self.later.1)
        )
    }
}

/// A mapping's chromosome and position range, as the conflict messages name it.
fn entry(mapping: &ChromosomeFileMapping) -> String {
    format!("{} {}-{}", mapping.chrom, mapping.min_pos, mapping.max_pos)
}

/// The warning for `repeats`, the paths [`drop_repeated_paths`] dropped:
/// how many, the first few, how to fix `metadata.json`, and, when
/// `stored_total` is `Some`, that the dataset's variant count stays as
/// stored because an entry has no row count to re-count it from.
pub(crate) fn repeated_paths_warning(repeats: &[String], stored_total: Option<usize>) -> String {
    let named = repeats
        .iter()
        .take(NAMED_REPEATS)
        .map(|path| format!("'{path}'"))
        .collect::<Vec<_>>()
        .join(", ");
    let more = repeats.len().saturating_sub(NAMED_REPEATS);
    let more = if more > 0 {
        format!(" and {more} more")
    } else {
        String::new()
    };
    let total = match stored_total {
        Some(total) => format!(
            ". total_entity_count stays as stored ({total}): an entry has no row count to \
             re-count it from, so it may count a repeated file twice"
        ),
        None => String::new(),
    };
    format!(
        "metadata.json lists {} file path(s) a second time with identical entries ({named}{more}); \
         each file is read once. Remove the repeated entries from file_mappings in metadata.json \
         to silence this warning{total}",
        repeats.len()
    )
}

/// The partitions to export, in the only order a `.bim` may present them.
///
/// **Always sorted.** Returning `mappings` unchanged when every entry is
/// non-empty, and sorting only as a fallback for malformed metadata, would make
/// the export order the *arrival* order of the partitions that wrote them. After
/// a concurrent multi-process convert that is a race: the same
/// dataset, exported twice, yields two different `.bim` orders and two different
/// `.bed` byte streams, and neither is wrong in a way any check would notice.
///
/// It is not only a reproducibility problem. PLINK's own tools expect variants
/// grouped by chromosome and ascending within one, and `--make-bed` on an
/// unsorted `.bim` is a documented way to get a silently mis-joined dataset. So
/// the sort is the contract. A "preserve a valid-looking order" branch would
/// preserve something that was never guaranteed to be an order.
///
/// Empty `chrom` or `file_path` entries are still dropped: a partition with no
/// path cannot be read and one with no chromosome cannot be placed. That case is
/// still logged, because metadata arriving malformed says something about the
/// writer.
pub fn ordered_file_mappings(mappings: &[ChromosomeFileMapping]) -> Vec<ChromosomeFileMapping> {
    let mut usable: Vec<ChromosomeFileMapping> = mappings
        .iter()
        .filter(|m| !m.file_path.is_empty() && !m.chrom.is_empty())
        .cloned()
        .collect();
    if usable.len() != mappings.len() {
        log::warn!(
            "Ignoring {} metadata file mapping(s) with an empty chromosome or path",
            mappings.len() - usable.len()
        );
    }
    // Total and stable: `chromosome::compare` orders the canonical set, `min_pos`
    // separates partitions of one chromosome, and `file_path` breaks the
    // remaining tie so two partitions sharing a start position cannot swap
    // between runs.
    usable.sort_by(|a, b| {
        empiroar_core::chromosome::compare(&a.chrom, &b.chrom)
            .then(a.min_pos.cmp(&b.min_pos))
            .then_with(|| a.file_path.cmp(&b.file_path))
    });
    usable
}

/// Resolve a non-empty `--chromosomes` request against the chromosomes an input
/// holds, for ingest and export alike.
///
/// Every named chromosome must be present: a request the input cannot satisfy
/// (typo, bad shard assignment, wrong build) is an error before anything is
/// written, rather than a quietly smaller output. `21` and `chr21` both name
/// `chr21`; a present alias spelling of a requested chromosome is rejected.
/// See [`ChromosomeSelection::resolve`].
///
/// The error names no flag; callers prefix `--chromosomes:` themselves.
pub fn resolve_chromosome_subset<'a>(
    requested: &[String],
    available: impl IntoIterator<Item = &'a str>,
) -> Result<ChromosomeSelection, ChromosomeSelectionError> {
    let available: Vec<String> = available
        .into_iter()
        .filter(|chrom| !chrom.is_empty())
        .map(str::to_string)
        .collect();
    ChromosomeSelection::parse(requested.iter().map(String::as_str))?.resolve(&available)
}

/// Summary for a single written parquet file.
#[derive(Debug, Clone)]
pub struct ParquetFileWriteSummary {
    /// Number of rows written to the file
    pub rows_written: usize,
    /// Minimum genomic position observed in this file
    pub min_pos: u32,
    /// Maximum genomic position observed in this file
    pub max_pos: u32,
    /// Relative parquet file path from dataset root
    pub relative_file_path: String,
}

/// Aggregate write results for one chromosome partition write call.
#[derive(Debug, Clone)]
pub struct ChromPartitionWriteResult {
    /// Total rows written for this chromosome call
    pub rows_written: usize,
    /// Number of parquet files actually written — i.e. non-empty windows.
    ///
    /// A reporting number only. An empty window (every variant in it filtered
    /// away) produces no file and is not counted here, so this is **not** a
    /// safe amount to advance an append cursor by — use [`Self::indices_consumed`].
    pub files_written: usize,
    /// Number of `part-<N>.parquet` indices this call reserved.
    ///
    /// Every window in `start_file_index .. start_file_index + indices_consumed`
    /// was assigned to this call, whether or not it produced a file. A caller
    /// that appends more partitions to the same chromosome **must** advance its
    /// cursor by this, not by [`Self::files_written`]: an empty middle window
    /// makes `files_written` smaller than the span of indices already handed
    /// out, and advancing by the smaller number makes the next call reuse — and
    /// therefore overwrite — a live part file.
    pub indices_consumed: usize,
    /// Metadata mappings for newly written files
    pub file_mappings: Vec<ChromosomeFileMapping>,
}

/// Metadata for filtered variant conversion
#[derive(serde::Serialize, serde::Deserialize)]
pub struct FilteredMetadata {
    /// Whether filtering was applied
    pub filter_applied: bool,
    /// Filter criteria used
    pub filters: crate::variant_row_filter::VariantFilterCriteria,
    /// Sample set ID used for QC calculations (if applicable)
    pub filter_sample_set: Option<String>,
    /// Total variants in input
    pub total_variants_input: usize,
    /// Variants that passed all filters
    pub variants_passed: usize,
    /// Variants that were filtered out
    pub variants_filtered: usize,
    /// Breakdown of rejections by filter type
    pub filter_breakdown: std::collections::HashMap<String, usize>,
    /// Package version that created this metadata
    pub package_version: String,
    /// Timestamp when filtering was performed
    pub filtered_at_utc: String,
}

#[cfg(test)]
mod tests {
    use super::resolve_chromosome_subset;

    /// A write's conflicting repeat is named by where its two entries come
    /// from: the stored file map, this write, or one of each. The open
    /// names the file map's two entries alone.
    #[test]
    fn a_conflicting_repeat_names_where_its_entries_come_from() {
        use super::{drop_repeated_paths, ChromosomeFileMapping};
        let at = |max_pos| ChromosomeFileMapping {
            chrom: "chr1".to_string(),
            min_pos: 1,
            max_pos,
            file_path: "part-0.parquet".to_string(),
            row_count: 10,
        };
        let conflict = || drop_repeated_paths(&mut vec![at(100), at(200)]).unwrap_err();
        for (stored, says) in [
            (
                1,
                "this write's entry for file 'part-0.parquet' (chr1 1-200) disagrees with the \
                 dataset's stored entry (chr1 1-100)",
            ),
            (
                2,
                "the stored metadata.json lists file 'part-0.parquet' twice with different \
                 entries: chr1 1-100 and chr1 1-200. Keep the entry",
            ),
            (
                0,
                "this write produced two different entries for file 'part-0.parquet': chr1 \
                 1-100 and chr1 1-200",
            ),
        ] {
            let message = conflict().refusing_a_write(stored);
            assert!(message.starts_with("Refused to write metadata.json, which is unchanged: "));
            assert!(message.contains(says), "{stored} stored: {message}");
        }
        assert_eq!(
            conflict().to_string(),
            "metadata.json lists file 'part-0.parquet' twice with different entries: chr1 \
             1-100 and chr1 1-200. Keep the entry that describes the file and remove the other \
             from file_mappings"
        );
    }

    fn names(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| v.to_string()).collect()
    }

    fn error_text<'a>(requested: &[&str], available: impl IntoIterator<Item = &'a str>) -> String {
        resolve_chromosome_subset(&names(requested), available)
            .unwrap_err()
            .to_string()
    }

    #[test]
    fn a_fully_present_subset_resolves_in_request_order() {
        let selection =
            resolve_chromosome_subset(&names(&["chr3", "chr1"]), ["chr1", "chr2", "chr3"]).unwrap();
        assert_eq!(selection.as_slice(), names(&["chr3", "chr1"]).as_slice());
    }

    #[test]
    fn bare_and_prefixed_spellings_name_the_same_chromosome() {
        let selection =
            resolve_chromosome_subset(&names(&["21", "chr22"]), ["chr21", "chr22"]).unwrap();
        assert_eq!(selection.as_slice(), names(&["chr21", "chr22"]).as_slice());
    }

    #[test]
    fn a_partly_present_subset_is_an_error_naming_the_absent_chromosome() {
        assert_eq!(
            error_text(&["chr21", "chrX", "chrY"], ["chr21", "chr22"]),
            "'chrX' is not in the dataset. Dataset chromosomes: chr21, chr22."
        );
    }

    #[test]
    fn a_subset_matching_nothing_lists_deduplicated_available_in_natural_order() {
        assert_eq!(
            error_text(&["chr9"], ["chr10", "chr2", "", "chr2", "chr1"]),
            "'chr9' is not in the dataset. Dataset chromosomes: chr1, chr2, chr10."
        );
    }

    #[test]
    fn an_alias_spelling_of_a_requested_chromosome_is_an_error() {
        assert!(error_text(&["chr1"], ["1", "chr1", "chr2"])
            .starts_with("Dataset chromosome partitions are not canonical: 1."),);
    }

    #[test]
    fn an_unrecognised_token_is_an_error() {
        assert!(error_text(&["chrUn"], ["chr1"]).contains("'chrUn'"));
    }
}
