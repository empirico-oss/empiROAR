use std::collections::HashSet;
use std::error::Error;
use std::io::BufRead;

mod allowlists;

pub(crate) use allowlists::require_explicit_ids;
pub use allowlists::{Allowlist, SampleSetAllowlist, SampleSetAllowlists, VariantListSelection};

/// `--variant-list` accepts intervals. A later id-only load of that same
/// source must not report the QC explicit-id refusal.
pub(crate) const VARIANT_LIST_INTERVAL_NOT_AN_ALLOWLIST: &str =
    "variant list contains a regional interval and is not an id allowlist";

// Re-export SampleSet from sample_utils for backward compatibility
pub use crate::sample_utils::SampleSet;

/// Comprehensive variant filtering options for GWAS analysis
///
/// Note: Cannot derive Clone due to VariantFilterCriteria containing function pointers
#[derive(Debug)]
pub enum VariantFilter {
    /// Filter based on explicit list of variant IDs
    VariantIds(HashSet<String>),
    /// Filter based on chromosome and position range
    PositionRange {
        /// Chromosome name (e.g., "chr21")
        chromosome: String,
        /// Start position (inclusive)
        start_pos: u32,
        /// End position (inclusive)
        end_pos: u32,
    },
    /// Complex filtering with multiple criteria
    Criteria(VariantFilterCriteria),
}

/// Comprehensive variant filtering criteria
///
/// Supports filtering by multiple attributes simultaneously with logical combinations.
/// All criteria are combined with AND logic - variants must satisfy ALL specified criteria.
///
/// Note: This struct cannot derive Clone or Debug due to the custom_predicate field.
#[derive(Default)]
pub struct VariantFilterCriteria {
    /// Filter by specific variant IDs
    pub variant_ids: Option<HashSet<String>>,

    /// Filter by chromosomes (include any of these chromosomes)
    pub chromosomes: Option<HashSet<String>>,

    /// Filter by position ranges on specific chromosomes
    pub position_ranges: Option<Vec<ChromosomeRegion>>,

    /// Filter by reference alleles (include any of these ref alleles)
    pub ref_alleles: Option<HashSet<String>>,

    /// Filter by alternate alleles (include any of these alt alleles)  
    pub alt_alleles: Option<HashSet<String>>,

    /// Filter by variant types (SNV, Indel, etc.)
    pub variant_types: Option<HashSet<VariantType>>,

    /// Filter by minimum minor allele frequency (if available)
    pub min_maf: Option<f64>,

    /// Filter by maximum minor allele frequency (if available)
    pub max_maf: Option<f64>,

    /// Include only biallelic variants
    pub biallelic_only: Option<bool>,

    /// Custom predicate function for advanced filtering
    /// Note: This field makes the struct non-Clone and non-Debug, use with caution
    pub custom_predicate: Option<Box<dyn Fn(&str) -> bool + Send + Sync>>,
}

/// Chromosome region specification for position-based filtering
#[derive(Debug, Clone)]
pub struct ChromosomeRegion {
    /// Chromosome name (e.g., "chr21", "21", "X")
    pub chromosome: String,
    /// Start position (inclusive)
    pub start_pos: u32,
    /// End position (inclusive)  
    pub end_pos: u32,
}

/// Canonical genomic interval used for regional analyses.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RegionalInterval {
    /// Canonical chromosome name (e.g. `chr1`, `chrX`).
    pub chromosome: String,
    /// Start position (inclusive, 1-based).
    pub start_pos: u32,
    /// End position (inclusive, 1-based).
    pub end_pos: u32,
}

impl RegionalInterval {
    /// Returns true when this interval overlaps another interval on the same chromosome.
    pub fn overlaps(&self, other: &RegionalInterval) -> bool {
        self.chromosome == other.chromosome
            && self.start_pos <= other.end_pos
            && self.end_pos >= other.start_pos
    }
}

/// `chr:start-end`, the form [`parse_regional_analyses`] accepts.
impl std::fmt::Display for RegionalInterval {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}:{}-{}", self.chromosome, self.start_pos, self.end_pos)
    }
}

/// Parse one or more regional intervals from a comma-separated string.
///
/// Accepted format per interval: `chr:start-end` where chromosome can be any
/// spelling accepted by [`empiroar_core::chromosome::canonical`].
pub fn parse_regional_analyses(raw: &str) -> Result<Vec<RegionalInterval>, Box<dyn Error>> {
    let mut intervals = Vec::new();
    for token in raw.split(',').map(str::trim).filter(|s| !s.is_empty()) {
        intervals.push(parse_single_interval(token)?);
    }
    if intervals.is_empty() {
        return Err("No intervals provided for regional analyses".into());
    }
    Ok(intervals)
}

fn parse_single_interval(token: &str) -> Result<RegionalInterval, Box<dyn Error>> {
    let (raw_chromosome, range) = token.split_once(':').ok_or_else(|| {
        format!(
            "Invalid regional interval '{}': expected format chr:start-end",
            token
        )
    })?;
    let (raw_start, raw_end) = range.split_once('-').ok_or_else(|| {
        format!(
            "Invalid regional interval '{}': expected format chr:start-end",
            token
        )
    })?;
    let chromosome = empiroar_core::chromosome::canonical(raw_chromosome)
        .map(|c| c.into_owned())
        .ok_or_else(|| {
            format!(
                "Invalid chromosome '{}' in interval '{}'",
                raw_chromosome, token
            )
        })?;
    let start_pos = raw_start.trim().parse::<u32>().map_err(|_| {
        format!(
            "Invalid start coordinate '{}' in interval '{}'",
            raw_start, token
        )
    })?;
    let end_pos = raw_end.trim().parse::<u32>().map_err(|_| {
        format!(
            "Invalid end coordinate '{}' in interval '{}'",
            raw_end, token
        )
    })?;
    if start_pos == 0 || end_pos == 0 {
        return Err(format!(
            "Coordinates must be positive in interval '{}': got {}-{}",
            token, start_pos, end_pos
        )
        .into());
    }
    if start_pos > end_pos {
        return Err(format!(
            "Invalid interval '{}': start ({}) exceeds end ({})",
            token, start_pos, end_pos
        )
        .into());
    }
    Ok(RegionalInterval {
        chromosome,
        start_pos,
        end_pos,
    })
}

/// Variant type classification
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
pub enum VariantType {
    /// Single nucleotide variant (SNV)
    Snv,
    /// Insertion
    Insertion,
    /// Deletion
    Deletion,
    /// Multi-nucleotide variant
    Mnv,
    /// Complex structural variant
    Complex,
}

impl Clone for VariantFilter {
    fn clone(&self) -> Self {
        match self {
            VariantFilter::VariantIds(ids) => VariantFilter::VariantIds(ids.clone()),
            VariantFilter::PositionRange {
                chromosome,
                start_pos,
                end_pos,
            } => VariantFilter::PositionRange {
                chromosome: chromosome.clone(),
                start_pos: *start_pos,
                end_pos: *end_pos,
            },
            VariantFilter::Criteria(criteria) => {
                // Clone everything except the custom predicate
                let new_criteria = VariantFilterCriteria {
                    variant_ids: criteria.variant_ids.clone(),
                    chromosomes: criteria.chromosomes.clone(),
                    position_ranges: criteria.position_ranges.clone(),
                    ref_alleles: criteria.ref_alleles.clone(),
                    alt_alleles: criteria.alt_alleles.clone(),
                    variant_types: criteria.variant_types.clone(),
                    min_maf: criteria.min_maf,
                    max_maf: criteria.max_maf,
                    biallelic_only: criteria.biallelic_only,
                    custom_predicate: None, // Cannot clone function pointers
                };

                if criteria.custom_predicate.is_some() {
                    log::warn!(
                        "Cloning VariantFilter with custom predicate - predicate will be lost"
                    );
                }

                VariantFilter::Criteria(new_criteria)
            }
        }
    }
}

impl std::fmt::Debug for VariantFilterCriteria {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("VariantFilterCriteria")
            .field("variant_ids", &self.variant_ids)
            .field("chromosomes", &self.chromosomes)
            .field("position_ranges", &self.position_ranges)
            .field("ref_alleles", &self.ref_alleles)
            .field("alt_alleles", &self.alt_alleles)
            .field("variant_types", &self.variant_types)
            .field("min_maf", &self.min_maf)
            .field("max_maf", &self.max_maf)
            .field("biallelic_only", &self.biallelic_only)
            .field(
                "custom_predicate",
                &self.custom_predicate.as_ref().map(|_| "Some(<function>)"),
            )
            .finish()
    }
}

impl VariantFilterCriteria {
    /// Create a new empty filter criteria
    pub fn new() -> Self {
        Self::default()
    }

    /// Add variant IDs to filter
    pub fn with_variant_ids(mut self, variant_ids: Vec<String>) -> Self {
        self.variant_ids = Some(variant_ids.into_iter().collect());
        self
    }

    /// Add chromosomes to filter
    pub fn with_chromosomes(mut self, chromosomes: Vec<String>) -> Self {
        self.chromosomes = Some(chromosomes.into_iter().collect());
        self
    }

    /// Add a position range to filter
    pub fn with_position_range(mut self, chromosome: String, start_pos: u32, end_pos: u32) -> Self {
        let region = ChromosomeRegion {
            chromosome,
            start_pos,
            end_pos,
        };
        match self.position_ranges {
            Some(ref mut ranges) => ranges.push(region),
            None => self.position_ranges = Some(vec![region]),
        }
        self
    }

    /// Add reference alleles to filter
    pub fn with_ref_alleles(mut self, ref_alleles: Vec<String>) -> Self {
        self.ref_alleles = Some(ref_alleles.into_iter().collect());
        self
    }

    /// Add alternate alleles to filter
    pub fn with_alt_alleles(mut self, alt_alleles: Vec<String>) -> Self {
        self.alt_alleles = Some(alt_alleles.into_iter().collect());
        self
    }

    /// Add variant types to filter
    pub fn with_variant_types(mut self, variant_types: Vec<VariantType>) -> Self {
        self.variant_types = Some(variant_types.into_iter().collect());
        self
    }

    /// Set minor allele frequency range
    pub fn with_maf_range(mut self, min_maf: Option<f64>, max_maf: Option<f64>) -> Self {
        self.min_maf = min_maf;
        self.max_maf = max_maf;
        self
    }

    /// Set biallelic only filter
    pub fn with_biallelic_only(mut self, biallelic_only: bool) -> Self {
        self.biallelic_only = Some(biallelic_only);
        self
    }

    /// Add custom predicate function
    pub fn with_custom_predicate<F>(mut self, predicate: F) -> Self
    where
        F: Fn(&str) -> bool + Send + Sync + 'static,
    {
        self.custom_predicate = Some(Box::new(predicate));
        self
    }

    /// Check if a variant ID matches all criteria
    pub fn matches_variant(&self, variant_id: &str) -> bool {
        // Check variant IDs filter first (most efficient)
        if let Some(ref ids) = self.variant_ids {
            if !ids.contains(variant_id) {
                return false;
            }
        }

        // Parse variant ID only if needed for other filters
        let parsed = if self.chromosomes.is_some()
            || self.position_ranges.is_some()
            || self.ref_alleles.is_some()
            || self.alt_alleles.is_some()
            || self.variant_types.is_some()
            || self.biallelic_only.is_some()
        {
            VariantFilter::parse_variant_id(variant_id)
        } else {
            None
        };

        // Check chromosomes filter
        if let Some(ref chroms) = self.chromosomes {
            if let Some((ref chrom, _, _, _)) = parsed {
                if !chroms.contains(chrom) {
                    return false;
                }
            } else {
                return false; // Invalid variant ID format
            }
        }

        // Check position ranges filter
        if let Some(ref ranges) = self.position_ranges {
            if let Some((ref chrom, pos, _, _)) = parsed {
                let matches_any_range = ranges.iter().any(|range| {
                    range.chromosome == *chrom && pos >= range.start_pos && pos <= range.end_pos
                });
                if !matches_any_range {
                    return false;
                }
            } else {
                return false; // Invalid variant ID format
            }
        }

        // Check reference alleles filter
        if let Some(ref ref_alleles) = self.ref_alleles {
            if let Some((_, _, ref ref_allele, _)) = parsed {
                if !ref_alleles.contains(ref_allele) {
                    return false;
                }
            } else {
                return false; // Invalid variant ID format
            }
        }

        // Check alternate alleles filter
        if let Some(ref alt_alleles) = self.alt_alleles {
            if let Some((_, _, _, ref alt_allele)) = parsed {
                if !alt_alleles.contains(alt_allele) {
                    return false;
                }
            } else {
                return false; // Invalid variant ID format
            }
        }

        // Check variant types filter
        if let Some(ref types) = self.variant_types {
            if let Some((_, _, ref ref_allele, ref alt_allele)) = parsed {
                let variant_type = Self::classify_variant_type(ref_allele, alt_allele);
                if !types.contains(&variant_type) {
                    return false;
                }
            } else {
                return false; // Invalid variant ID format
            }
        }

        // Check biallelic filter
        if let Some(biallelic_only) = self.biallelic_only {
            if biallelic_only {
                if let Some((_, _, _, ref alt_allele)) = parsed {
                    // Biallelic means simple variants (no commas in alt allele)
                    if alt_allele.contains(',') {
                        return false;
                    }
                } else {
                    return false; // Invalid variant ID format
                }
            }
        }

        // Check custom predicate
        if let Some(ref predicate) = self.custom_predicate {
            if !predicate(variant_id) {
                return false;
            }
        }

        // Note: MAF filtering requires allele frequency data which is not available
        // from variant ID alone. This would need to be implemented at the repository level
        // with access to population genetics data.

        true
    }

    /// Classify variant type based on ref and alt alleles
    pub fn classify_variant_type(ref_allele: &str, alt_allele: &str) -> VariantType {
        let ref_len = ref_allele.len();
        let alt_len = alt_allele.len();

        if ref_len == 1 && alt_len == 1 {
            VariantType::Snv
        } else if ref_len == 1 && alt_len > 1 {
            VariantType::Insertion
        } else if ref_len > 1 && alt_len == 1 {
            VariantType::Deletion
        } else if ref_len > 1 && alt_len > 1 && ref_len == alt_len {
            VariantType::Mnv
        } else {
            VariantType::Complex
        }
    }
}

/// Convenience functions for creating common variant filters
impl VariantFilter {
    /// Create a filter for SNVs only
    pub fn snvs_only() -> Self {
        VariantFilter::Criteria(
            VariantFilterCriteria::new().with_variant_types(vec![VariantType::Snv]),
        )
    }

    /// Create a filter for a specific chromosome
    pub fn chromosome(chromosome: String) -> Self {
        VariantFilter::Criteria(VariantFilterCriteria::new().with_chromosomes(vec![chromosome]))
    }

    /// Create a filter for multiple chromosomes
    pub fn chromosomes(chromosomes: Vec<String>) -> Self {
        VariantFilter::Criteria(VariantFilterCriteria::new().with_chromosomes(chromosomes))
    }

    /// Create a filter for biallelic variants only
    pub fn biallelic_only() -> Self {
        VariantFilter::Criteria(VariantFilterCriteria::new().with_biallelic_only(true))
    }

    /// Create a filter for insertions and deletions
    pub fn indels_only() -> Self {
        VariantFilter::Criteria(
            VariantFilterCriteria::new()
                .with_variant_types(vec![VariantType::Insertion, VariantType::Deletion]),
        )
    }

    /// Create a filter excluding specific variant types
    pub fn exclude_types(exclude_types: Vec<VariantType>) -> Self {
        let all_types = vec![
            VariantType::Snv,
            VariantType::Insertion,
            VariantType::Deletion,
            VariantType::Mnv,
            VariantType::Complex,
        ];

        let included_types: Vec<_> = all_types
            .into_iter()
            .filter(|t| !exclude_types.contains(t))
            .collect();

        VariantFilter::Criteria(VariantFilterCriteria::new().with_variant_types(included_types))
    }
}

impl VariantFilter {
    /// Parse variant ID in the format "chr21:35051694:C:T" to extract components.
    ///
    /// Thin delegate to the single [`empiroar_core::variant_id::parse`] contract;
    /// returns `None` for RSIDs or any non-CPRA id.
    pub fn parse_variant_id(variant_id: &str) -> Option<(String, u32, String, String)> {
        empiroar_core::variant_id::parse(variant_id)
            .map(|v| (v.chrom, v.position, v.ref_allele, v.alt_allele))
    }

    /// Create a filter from a list of variant IDs
    pub fn from_variant_ids(variant_ids: Vec<String>) -> Self {
        VariantFilter::VariantIds(variant_ids.into_iter().collect())
    }

    /// Load variant IDs from a file (one per line, # comments stripped).
    pub fn from_file(path: &str) -> Result<Self, Box<dyn Error>> {
        let ids = load_id_set_from_file(path)?;
        Ok(VariantFilter::VariantIds(ids))
    }

    /// Create a filter for a position range on a chromosome
    pub fn from_position_range(chromosome: String, start_pos: u32, end_pos: u32) -> Self {
        VariantFilter::PositionRange {
            chromosome,
            start_pos,
            end_pos,
        }
    }

    /// Create a filter from comprehensive criteria
    pub fn from_criteria(criteria: VariantFilterCriteria) -> Self {
        VariantFilter::Criteria(criteria)
    }

    /// Check if a variant ID matches this filter
    pub fn matches_variant(&self, variant_id: &str) -> bool {
        match self {
            VariantFilter::VariantIds(ids) => ids.contains(variant_id),
            VariantFilter::PositionRange {
                chromosome,
                start_pos,
                end_pos,
            } => {
                if let Some((chrom, pos, _, _)) = Self::parse_variant_id(variant_id) {
                    &chrom == chromosome && pos >= *start_pos && pos <= *end_pos
                } else {
                    false
                }
            }
            VariantFilter::Criteria(criteria) => criteria.matches_variant(variant_id),
        }
    }
}

/// Load a set of IDs from a text file (one per line, # comments stripped, whitespace trimmed).
pub fn load_id_set_from_file(path: &str) -> Result<HashSet<String>, Box<dyn Error>> {
    let file =
        std::fs::File::open(path).map_err(|e| format!("Failed to open file '{}': {}", path, e))?;
    let reader = std::io::BufReader::new(file);

    let mut ids: HashSet<String> = HashSet::new();
    for (idx, line) in reader.lines().enumerate() {
        let line = line.map_err(|e| {
            format!(
                "Failed to read ID file '{}' at line {}: {}",
                path,
                idx + 1,
                e
            )
        })?;
        let trimmed = line.split('#').next().unwrap_or("").trim();
        if !trimmed.is_empty() {
            ids.insert(trimmed.to_string());
        }
    }

    if ids.is_empty() {
        return Err(format!("No IDs found in file: {}", path).into());
    }

    Ok(ids)
}

// ---------------------------------------------------------------------------
// Variant-list user input parsing.
//
// `--variant-list <FILE_OR_IDS>` accepts either a path to a one-id-per-line
// file or an inline comma-separated list. The helpers below take the raw
// argument value, decide which shape it is, and return either:
//   - a [`HashSet<String>`] of variant IDs (for QC allowlists), or
//   - a [`ParsedVariantTargets`] with the variant IDs and any embedded
//     regional intervals (for GWAS variant selection).
//
// These live here (not in CLI) because the same parsing semantics are
// reused by the variant-QC filter, the GWAS variant selector, and the
// streaming runner. The CLI just hands us a string and asks once.
// ---------------------------------------------------------------------------

/// Split-result of [`split_variant_tokens`]: variant IDs and any regional
/// intervals embedded among the tokens (e.g. `chr1:100-200`).
#[derive(Debug, Default)]
pub struct ParsedVariantTargets {
    pub variant_ids: Vec<String>,
    pub regional_intervals: Vec<RegionalInterval>,
    /// Where the tokens came from. `None` for a token list that was not read
    /// from a user argument.
    pub provenance: Option<crate::variant_source::VariantListSourceProvenance>,
}

/// Lightweight tag identifying how a variant-list filter was supplied.
/// Returned for telemetry/metadata reporting; does not affect parsing.
///
/// A local path is checked with no setup; a remote `raw` path is checked
/// through the process's accepted storage policy, so an unconfigured
/// process fails with the named missing-policy error before any store or
/// client is constructed.
///
/// An `ld-prune` output root and one of its `sample_set_id=` partitions are
/// paths too. Recording either as an inline list would hide which root was
/// applied. A directory whose name contains a comma stays `inline_csv`: that
/// name is the id list, and recording it would put the ids in the sidecar.
pub fn variant_list_filter_source_marker(raw: &str) -> Result<String, Box<dyn Error>> {
    match classify_list_argument(raw)? {
        ListArgument::File => Ok(raw.to_string()),
        ListArgument::Directory if !raw.contains(',') => Ok(raw.to_string()),
        _ if raw.contains(',') => Ok("inline_csv".to_string()),
        _ => Ok("inline_variant_id".to_string()),
    }
}

/// What a file-or-inline-ids argument names on storage.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum ListArgument {
    File,
    Directory,
    /// Nothing on storage, including a value the filesystem rejects as a
    /// name (an inline id list longer than `NAME_MAX` is the common case).
    Absent,
}

/// Probe `raw` as a storage path for a flag that also accepts inline ids.
///
/// A permission failure or a regular file where a parent directory would be
/// is still an error: only "no such path" and "not a valid filename" mean
/// the value may be inline ids.
pub(crate) fn classify_list_argument(raw: &str) -> Result<ListArgument, Box<dyn Error>> {
    let not_a_name = |e: &std::io::Error| e.kind() == std::io::ErrorKind::InvalidFilename;
    match empiroar_storage::file_exists(raw) {
        Ok(true) => return Ok(ListArgument::File),
        Ok(false) => {}
        Err(e) if not_a_name(&e) => return Ok(ListArgument::Absent),
        Err(e) => return Err(e.into()),
    }
    match empiroar_storage::path_is_directory(raw) {
        Ok(true) => Ok(ListArgument::Directory),
        Ok(false) => Ok(ListArgument::Absent),
        Err(e) if not_a_name(&e) => Ok(ListArgument::Absent),
        Err(e) => Err(e.into()),
    }
}

/// Parse a one-id-per-line file body. Strips `#`-prefixed comments and
/// trims whitespace; empty lines are ignored.
pub fn parse_variant_id_list(contents: &str) -> Vec<String> {
    contents
        .lines()
        .map(|line| line.split('#').next().unwrap_or("").trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect()
}

/// Parse an inline comma-separated variant-id string. Trims and drops
/// empty entries.
pub fn parse_inline_variant_id_csv(raw: &str) -> Vec<String> {
    raw.split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Heuristic: does `raw` look like a filesystem path the user fat-fingered?
/// Used to produce a friendlier error when an inline-CSV value looks like
/// a path but no such file exists.
pub fn looks_like_variant_list_path_candidate(raw: &str) -> bool {
    raw.contains('/')
        || raw.contains('\\')
        || [".txt", ".tsv", ".csv", ".list"]
            .iter()
            .any(|ext| raw.ends_with(ext))
}

/// Sort a flat token list into variant IDs and regional intervals. Tokens
/// that parse as a single regional interval (`chrN:start-end`) become
/// intervals; everything else stays as a variant ID. Errors if the
/// resulting set is empty.
///
/// Accepts the resolver's ordered `&[Arc<str>]` view so a GWAS selection
/// does not copy those ids into a `Vec<String>` before splitting. Owned
/// `String` tokens still work.
pub fn split_variant_tokens(
    tokens: impl IntoIterator<Item = impl AsRef<str>>,
) -> Result<ParsedVariantTargets, Box<dyn Error>> {
    let mut parsed = ParsedVariantTargets::default();
    for token in tokens {
        let token = token.as_ref();
        match single_regional_interval(token) {
            Some(interval) => parsed.regional_intervals.push(interval),
            None => parsed.variant_ids.push(token.to_string()),
        }
    }
    if parsed.variant_ids.is_empty() && parsed.regional_intervals.is_empty() {
        return Err("No variant IDs or regional intervals were provided".into());
    }
    Ok(parsed)
}

/// The interval `token` names when it is exactly one `chrN:start-end`.
pub(crate) fn single_regional_interval(token: &str) -> Option<RegionalInterval> {
    let mut intervals = parse_regional_analyses(token).ok()?;
    (intervals.len() == 1).then(|| intervals.swap_remove(0))
}

/// Resolve a `--variant-list <FILE_OR_IDS>` argument into typed targets.
/// Tries the file path first; falls back to inline CSV; emits a friendly
/// "looks like a missing file" error when the value contains path
/// separators but cannot be opened.
///
/// A local source needs no setup; a remote source is read through the
/// process's accepted storage policy, so an unconfigured process fails
/// with the named missing-policy error before any store or client is
/// constructed.
///
/// An `ld-prune` output root, or one `sample_set_id=` partition of it, is
/// resolved through [`crate::variant_source::VariantSourceResolver`] for
/// the implicit cohort. Regional intervals come only from a file or an
/// inline list: a prune receipt holds variant ids. The returned
/// [`ParsedVariantTargets::provenance`] is that resolution, for the
/// implicit cohort.
pub fn parse_variant_targets_from_arg_source(
    source: &str,
    flag_name: &str,
) -> Result<ParsedVariantTargets, Box<dyn Error>> {
    parse_variant_targets_for(
        source,
        &crate::variant_source::SampleSetBinding::Cohort,
        flag_name,
    )
}

/// [`parse_variant_targets_from_arg_source`] for one analysis sample set.
///
/// `binding` selects the partition of an `ld-prune` output root. A file and
/// an inline list ignore it. The provenance is attributed to `binding` when
/// it names a sample set.
pub fn parse_variant_targets_for(
    source: &str,
    binding: &crate::variant_source::SampleSetBinding,
    flag_name: &str,
) -> Result<ParsedVariantTargets, Box<dyn Error>> {
    let resolved = crate::variant_source::VariantSourceResolver::for_value(source, flag_name)?
        .resolve(
            source,
            binding,
            crate::variant_source::InlineIds::Accepted,
            flag_name,
        )?;
    let mut parsed = split_variant_tokens(resolved.ids())?;
    let mut provenance = resolved.provenance().clone();
    if let crate::variant_source::SampleSetBinding::SampleSet(id) = binding {
        provenance = provenance.for_analysis_sample_set(id.clone());
    }
    parsed.provenance = Some(provenance);
    Ok(parsed)
}

/// Resolve a `--region <REGIONS>` argument into intervals.
///
/// A value naming an existing file is read with one interval per line; `#`
/// comments and blank lines are skipped, and a line may itself hold
/// comma-separated intervals. Any other value is parsed inline as
/// comma-separated `chr:start-end` intervals. Errors if nothing parses.
///
/// Follows the [`parse_variant_targets_from_arg_source`] contract: a local
/// source needs no setup; a remote source consumes the accepted policy.
pub fn load_regional_intervals(
    source: &str,
    flag_name: &str,
) -> Result<Vec<RegionalInterval>, Box<dyn Error>> {
    if classify_list_argument(source)? != ListArgument::File {
        return parse_regional_analyses(source)
            .map_err(|e| format!("Invalid {} value '{}': {}", flag_name, source, e).into());
    }
    let contents = empiroar_storage::read_text_file(source)
        .map_err(|e| format!("Failed to read {} file '{}': {}", flag_name, source, e))?;
    let mut intervals = Vec::new();
    for (idx, line) in contents.lines().enumerate() {
        let body = line.split('#').next().unwrap_or("").trim();
        if body.is_empty() {
            continue;
        }
        let parsed = parse_regional_analyses(body).map_err(|e| {
            format!(
                "Invalid {} file '{}' at line {}: {}",
                flag_name,
                source,
                idx + 1,
                e
            )
        })?;
        intervals.extend(parsed);
    }
    if intervals.is_empty() {
        return Err(format!(
            "{} file '{}' did not contain any intervals",
            flag_name, source
        )
        .into());
    }
    Ok(intervals)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::TempDir;

    #[test]
    fn test_load_id_set_strips_comments_blanks_and_whitespace() {
        let temp_dir = TempDir::new().unwrap();
        let file_path = temp_dir.path().join("ids.txt");

        let mut file = std::fs::File::create(&file_path).unwrap();
        writeln!(file, "id_1").unwrap();
        writeln!(file, "id_2 # inline comment").unwrap();
        writeln!(file, "# leading comment line").unwrap();
        writeln!(file).unwrap();
        writeln!(file, "  id_3  ").unwrap();
        writeln!(file, "id_4").unwrap();

        let ids = load_id_set_from_file(file_path.to_str().unwrap()).unwrap();
        assert_eq!(ids.len(), 4);
        assert!(ids.contains("id_1"));
        assert!(ids.contains("id_2"));
        assert!(ids.contains("id_3"));
        assert!(ids.contains("id_4"));
    }

    #[test]
    fn test_load_id_set_invalid_utf8_reports_line_and_path() {
        // Cohort/variant-list inputs must fail loudly on bad bytes rather than
        // silently truncating the set. Error must cite the file path and the
        // 1-indexed line number so operators can locate the bad row.
        let temp_dir = TempDir::new().unwrap();
        let file_path = temp_dir.path().join("bad_utf8.txt");

        let mut bytes: Vec<u8> = Vec::new();
        bytes.extend_from_slice(b"id_1\n");
        bytes.extend_from_slice(b"id_2\n");
        bytes.extend_from_slice(&[b'i', b'd', 0xFF, b'_', b'3', b'\n']);
        bytes.extend_from_slice(b"id_4\n");
        std::fs::write(&file_path, &bytes).unwrap();

        let path_str = file_path.to_str().unwrap();
        let err = load_id_set_from_file(path_str)
            .expect_err("invalid UTF-8 must surface as Err, not silent truncation");
        let msg = err.to_string();
        assert!(
            msg.contains("line 3"),
            "error must cite 1-indexed line number; got: {msg}"
        );
        assert!(
            msg.contains(path_str),
            "error must cite the file path; got: {msg}"
        );
    }

    #[test]
    fn parse_regional_analyses_accepts_single_interval() {
        let parsed = parse_regional_analyses("chr1:100-200").expect("single interval should parse");
        assert_eq!(
            parsed,
            vec![RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 100,
                end_pos: 200
            }]
        );
    }

    #[test]
    fn parse_regional_analyses_accepts_multiple_and_normalizes_chromosomes() {
        let parsed = parse_regional_analyses("1:10-20, X:30-40").expect("multi interval");
        assert_eq!(
            parsed,
            vec![
                RegionalInterval {
                    chromosome: "chr1".to_string(),
                    start_pos: 10,
                    end_pos: 20
                },
                RegionalInterval {
                    chromosome: "chrX".to_string(),
                    start_pos: 30,
                    end_pos: 40
                }
            ]
        );
    }

    #[test]
    fn parse_regional_analyses_rejects_invalid_shapes() {
        assert!(parse_regional_analyses("chr1-100-200").is_err());
        assert!(parse_regional_analyses("chr1:100").is_err());
        assert!(parse_regional_analyses("chr1:200-100").is_err());
        assert!(parse_regional_analyses("chr1:0-100").is_err());
        assert!(parse_regional_analyses("chr99:1-10").is_err());
    }

    #[test]
    fn parse_inline_variant_id_csv_trims_and_drops_empty() {
        let ids = parse_inline_variant_id_csv(" chr1:1:A:T , , chr1:2:G:C ");
        assert_eq!(
            ids,
            vec!["chr1:1:A:T".to_string(), "chr1:2:G:C".to_string()]
        );
    }

    #[test]
    fn parse_variant_id_list_strips_comments_and_blank_lines() {
        let body = "# header line\nchr1:1:A:T\n\n  chr1:2:G:C # trailing comment\n";
        let ids = parse_variant_id_list(body);
        assert_eq!(
            ids,
            vec!["chr1:1:A:T".to_string(), "chr1:2:G:C".to_string()]
        );
    }

    #[test]
    fn split_variant_tokens_separates_intervals_from_ids() {
        let parsed = split_variant_tokens(vec![
            "chr1:1:A:T".to_string(),
            "chr1:100-200".to_string(),
            "chr2:5:G:C".to_string(),
        ])
        .expect("mixed list parses");
        assert_eq!(
            parsed.variant_ids,
            vec!["chr1:1:A:T".to_string(), "chr2:5:G:C".to_string()]
        );
        assert_eq!(parsed.regional_intervals.len(), 1);
        assert_eq!(parsed.regional_intervals[0].chromosome, "chr1");
        assert_eq!(parsed.regional_intervals[0].start_pos, 100);
        assert_eq!(parsed.regional_intervals[0].end_pos, 200);
    }

    #[test]
    fn source_marker_keeps_a_file_path_and_redacts_inline_lists() {
        let mut file = tempfile::NamedTempFile::new().expect("temp file");
        writeln!(file, "chr1:1:A:T").expect("write");
        let path = file.path().to_str().expect("utf8");
        assert_eq!(
            variant_list_filter_source_marker(path).expect("marker"),
            path
        );

        let inline = "chr1:1:A:T,chr1:2:G:C";
        assert_eq!(
            variant_list_filter_source_marker(inline).expect("marker"),
            "inline_csv"
        );
        assert_eq!(
            variant_list_filter_source_marker("chr1:1:A:T").expect("marker"),
            "inline_variant_id"
        );
    }

    #[test]
    fn source_marker_redacts_a_directory_whose_name_contains_a_comma() {
        let dir = std::env::temp_dir().join(format!("empiroar_ids,extra_{}", std::process::id()));
        std::fs::create_dir_all(&dir).expect("directory");
        let raw = dir.to_str().expect("utf8");
        assert_eq!(
            variant_list_filter_source_marker(raw).expect("marker"),
            "inline_csv"
        );
        let _ = std::fs::remove_dir_all(&dir);
    }

    #[test]
    fn arg_source_rejects_a_directory_instead_of_reading_its_name_as_an_inline_id() {
        let parent = tempfile::tempdir().expect("temp dir");
        let dir = parent.path().join("prune");
        std::fs::create_dir(&dir).expect("directory");
        let raw = dir.to_str().expect("utf8");

        let err = parse_variant_targets_from_arg_source(raw, "--variant-list")
            .expect_err("a plain directory is not a variant list");
        let msg = err.to_string();
        assert!(msg.contains("is a directory"), "{msg}");
        assert!(msg.contains("not an ld-prune output"), "{msg}");
        assert!(msg.contains("--variant-list"), "{msg}");
    }

    /// Longer than `NAME_MAX` (255 bytes), so probing it as a path fails
    /// with `ENAMETOOLONG`.
    fn long_inline_values() -> (String, String) {
        let csv = (1..=40)
            .map(|pos| format!("chr1:{pos}:A:T"))
            .collect::<Vec<_>>()
            .join(",");
        let structural_id = format!("chr1:100:{}:T", "A".repeat(300));
        assert!(csv.len() > 255 && structural_id.len() > 255);
        (csv, structural_id)
    }

    #[test]
    fn arg_source_parses_inline_values_longer_than_a_filename() {
        let (csv, structural_id) = long_inline_values();

        let parsed = parse_variant_targets_from_arg_source(&csv, "--variant-list")
            .expect("a long inline list is ids, not a path");
        assert_eq!(parsed.variant_ids.len(), 40);

        let parsed = parse_variant_targets_from_arg_source(&structural_id, "--variant-list")
            .expect("a long inline id is an id, not a path");
        assert_eq!(parsed.variant_ids, vec![structural_id]);

        assert_eq!(
            variant_list_filter_source_marker(&csv).expect("marker"),
            "inline_csv"
        );
    }

    #[test]
    fn looks_like_variant_list_path_candidate_detects_path_shapes() {
        assert!(looks_like_variant_list_path_candidate("variants.txt"));
        assert!(looks_like_variant_list_path_candidate("/abs/path/foo.list"));
        assert!(looks_like_variant_list_path_candidate("dir/file.csv"));
        assert!(!looks_like_variant_list_path_candidate("chr1:1:A:T"));
        assert!(!looks_like_variant_list_path_candidate(
            "chr1:1:A:T,chr1:2:G:C"
        ));
    }
}
