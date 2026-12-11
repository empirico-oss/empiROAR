//! Cohort discovery for the replay Parquet source: partition-path parse,
//! caller-supplied slot order, and Firth-SE recovery.
//!
//! [`ParquetGwasResultsSource::discover`] lists the tree and builds the
//! partition plan. This module owns the decisions that plan is built from:
//! which cohorts exist, in which order, and which Firth SE each
//! file pools. Slot order and Firth SE do not come from
//! `metadata/gwas_run__*.jsonl`. Schema refusal happens here, before the
//! first accept.

use std::collections::{BTreeMap, BTreeSet};
use std::error::Error;

use log::info;

use crate::meta::metadata::{CohortFirthSeSource, FirthSeProvenance};
use crate::meta::replay_schedule::DEFAULT_INFLIGHT_GETS;
use empiroar_genotype_io::genetic_entity_repo::{CachedParquetFooter, ParquetFileLoader};

/// One parquet leaf the listing found.
#[derive(Debug, Clone)]
pub(super) struct PartialEntry {
    pub(super) chrom: String,
    pub(super) phenotype_id: String,
    /// Path relative to the source root. The loader re-opens this path.
    pub(super) relative_path: String,
}

/// What one discover listing found, before slots resolve.
pub(super) struct CohortListing {
    /// Every `sample_set_id` the listing saw with a `phenotype_id=` or
    /// `chrom=` child, including one with no parquet for the selection.
    pub(super) seen: BTreeSet<String>,
    /// Parquet leaves per cohort. A key is in `seen`.
    pub(super) entries: BTreeMap<String, Vec<PartialEntry>>,
    /// Warning reason for a listed `--cohorts` id in `seen` with no entry.
    /// It names what this listing looked for.
    pub(super) unplanned_reason: &'static str,
}

/// Which optional headline columns one file schema wrote. The headline gate
/// and the Firth SE source are decided from this at discover.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(super) struct ColumnPresence {
    chi_square: bool,
    p_value: bool,
    error_kind: bool,
}

impl ColumnPresence {
    pub(super) fn of(schema: &arrow::datatypes::Schema) -> Self {
        Self {
            chi_square: schema.index_of("chi_square").is_ok(),
            p_value: schema.index_of("p_value").is_ok(),
            error_kind: schema.index_of("error_kind").is_ok(),
        }
    }
}

impl std::fmt::Display for ColumnPresence {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        let present: Vec<&str> = [
            (self.p_value, "p_value"),
            (self.error_kind, "error_kind"),
            (self.chi_square, "chi_square"),
        ]
        .into_iter()
        .filter_map(|(present, name)| present.then_some(name))
        .collect();
        write!(f, "[{}]", present.join(", "))
    }
}

/// Column presence for one file.
struct FileColumnPresence {
    relative_path: String,
    columns: ColumnPresence,
}

impl FileColumnPresence {
    fn of(relative_path: &str, footer: &CachedParquetFooter) -> Self {
        Self {
            relative_path: relative_path.to_string(),
            columns: ColumnPresence::of(footer.arrow_schema()),
        }
    }
}

/// Column presence for one cohort, known from every footer.
pub(super) struct CohortFileSchema {
    cohort: String,
    files: Vec<FileColumnPresence>,
}

impl CohortFileSchema {
    /// Each file's path and column presence, in the cohort's listing order.
    pub(super) fn file_columns(&self) -> impl Iterator<Item = (&str, ColumnPresence)> {
        self.files
            .iter()
            .map(|file| (file.relative_path.as_str(), file.columns))
    }
}

/// Paths whose footers one scan call holds at once. A footer is tens of KB,
/// so a whole tree's footers held together would be gigabytes.
const FOOTER_SCAN_CHUNK: usize = DEFAULT_INFLIGHT_GETS * 64;

/// Read every parquet footer and record whether `chi_square`, `p_value`,
/// and `error_kind` are in each file schema. Column presence is a file
/// property, not a row property. `parts` is list order, which is unsorted,
/// so the first footer is not the cohort schema.
///
/// Footers are dropped once their presence is recorded; the drive reads a
/// group's footers again when it opens that group. Schemas follow `entries`
/// order, cohorts with no part omitted, and files follow each cohort's
/// part order. A path whose read failed
/// has no schema for the headline gate to clear, so the scan refuses and
/// names such paths with their errors, before any accept. Remote suffix
/// reads run [`DEFAULT_INFLIGHT_GETS`] at a time.
pub(super) fn cohort_file_schemas(
    loader: &ParquetFileLoader,
    entries: &BTreeMap<String, Vec<PartialEntry>>,
) -> Result<Vec<CohortFileSchema>, Box<dyn Error>> {
    let parts: Vec<(&str, &str)> = entries
        .iter()
        .flat_map(|(cohort, parts)| {
            parts
                .iter()
                .map(move |part| (cohort.as_str(), part.relative_path.as_str()))
        })
        .collect();
    info!("Replay phase: reading {} parquet footer(s)", parts.len());
    let mut files_by_cohort: BTreeMap<&str, Vec<FileColumnPresence>> = BTreeMap::new();
    let mut unreadable = Vec::new();
    for chunk in parts.chunks(FOOTER_SCAN_CHUNK) {
        let paths: Vec<String> = chunk.iter().map(|(_, path)| path.to_string()).collect();
        let footers = loader
            .parquet_footers(&paths, DEFAULT_INFLIGHT_GETS)
            .map_err(|error| format!("failed to read parquet footers: {error}"))?;
        if footers.len() != paths.len() {
            return Err(format!(
                "parquet footer scan returned {} result(s) for {} path(s)",
                footers.len(),
                paths.len()
            )
            .into());
        }
        for (&(cohort, path), footer) in chunk.iter().zip(footers) {
            match footer {
                Ok(footer) => files_by_cohort
                    .entry(cohort)
                    .or_default()
                    .push(FileColumnPresence::of(path, &footer)),
                Err(cause) => unreadable.push((path, cause)),
            }
        }
    }
    super::check_cancelled()?;
    if !unreadable.is_empty() {
        return Err(unreadable_footers_refusal(&unreadable).into());
    }
    Ok(entries
        .iter()
        .filter(|(_, parts)| !parts.is_empty())
        .map(|(cohort, _)| CohortFileSchema {
            cohort: cohort.clone(),
            files: files_by_cohort.remove(cohort.as_str()).unwrap_or_default(),
        })
        .collect())
}

/// Names the first [`NAMED_UNREADABLE_FOOTERS`] paths, each with its read
/// error. A tree-wide read failure would otherwise put every path into one
/// message.
fn unreadable_footers_refusal(paths: &[(&str, String)]) -> String {
    let named = paths[..paths.len().min(NAMED_UNREADABLE_FOOTERS)]
        .iter()
        .map(|(path, cause)| format!("{path} ({cause})"))
        .collect::<Vec<_>>()
        .join(", ");
    let more = paths.len().saturating_sub(NAMED_UNREADABLE_FOOTERS);
    let more = if more > 0 {
        format!(", and {more} more")
    } else {
        String::new()
    };
    format!(
        "failed to read the parquet footer of {} file(s): {named}{more}",
        paths.len()
    )
}

const NAMED_UNREADABLE_FOOTERS: usize = 20;

/// Decide each cohort's Firth SE source before the first accept.
/// Writes nothing.
///
/// Firth SE does not come from a GWAS sidecar, so every cohort takes the
/// no-sidecar arm: recompute the LRT width, and record `chi_square`, `p_value`, or
/// `mixed` when a file has one of those columns. A file
/// that wrote neither `p_value` nor `error_kind` is refused unless
/// `allow_missing_headline_columns` is set, including a file that also
/// omitted `chi_square` and a reduced sibling beside a full file. A cohort
/// with no recoverable column still recomputes and records no source;
/// `certified_lrt` and `stored_wald` are not selected.
pub(super) fn check_firth_se_recoverable(
    root: &str,
    schemas: &[CohortFileSchema],
    allow_missing_headline_columns: bool,
) -> Result<FirthSeProvenance, Box<dyn Error>> {
    let mut sources = Vec::with_capacity(schemas.len());
    for schema in schemas {
        if !allow_missing_headline_columns {
            if let Some(file) = schema
                .files
                .iter()
                .find(|file| !file.columns.p_value && !file.columns.error_kind)
            {
                return Err(
                    headline_columns_refusal(root, &schema.cohort, &file.relative_path).into(),
                );
            }
        }
        if let Some(source) = no_sidecar_source(schema) {
            sources.push(CohortFirthSeSource {
                cohort: schema.cohort.clone(),
                source: source.to_string(),
            });
        }
    }
    Ok(FirthSeProvenance::lrt_recomputed(sources))
}

/// Recoverable-column label for a cohort with no Firth sidecar. `None` when
/// no file has `chi_square` or `p_value`: that cohort still
/// recomputes, and it is not an LRT certificate.
fn no_sidecar_source(schema: &CohortFileSchema) -> Option<&'static str> {
    if recoverable_files(schema).next().is_none() {
        return None;
    }
    Some(recoverable_cohort_source(schema))
}

/// Source that covers the recoverable files. `chi_square` when every one of
/// them has that column, `p_value` when every one has `p_value`, otherwise
/// `mixed`. A recoverable file is one that has either column.
fn recoverable_cohort_source(schema: &CohortFileSchema) -> &'static str {
    let recoverable: Vec<_> = recoverable_files(schema).collect();
    if recoverable.iter().all(|file| file.columns.chi_square) {
        "chi_square"
    } else if recoverable.iter().all(|file| file.columns.p_value) {
        "p_value"
    } else {
        "mixed"
    }
}

fn recoverable_files(
    schema: &CohortFileSchema,
) -> impl Iterator<Item = &FileColumnPresence> + Clone {
    schema
        .files
        .iter()
        .filter(|file| file.columns.chi_square || file.columns.p_value)
}

/// A file wrote neither `p_value` nor `error_kind`. Chi-square does
/// not replace those columns: a reduced schema would pool a salvage beta
/// that a full file drops as a null headline.
fn headline_columns_refusal(root: &str, cohort: &str, relative_path: &str) -> String {
    format!(
        "cohort '{cohort}' file '{relative_path}' under '{root}' has neither p_value nor \
         error_kind. A reduced --output-schema that drops both columns pools a salvage beta \
         that a full file would drop as a null headline. Re-run gwas with those columns, or \
         pass --allow-missing-headline-columns to pool the file anyway."
    )
}

/// Slot order from a discover listing and the optional `cohort_filter`.
///
/// `cohort_filter` is both the cohorts to pool and the slot order. A listed
/// id with no partition keeps its slot, so `direction` has one character per
/// listed id in every chunk. The second return value is one warning per
/// kind of miss, in flag order: an id the listing never saw, and an id it
/// saw with no parquet, worded by the listing's `unplanned_reason`. The
/// caller logs them and records them on the sidecar. Every id absent from the
/// listing is an error: there
/// is nothing to pool. The caller has already refused an empty or repeated
/// filter. When the filter is omitted, slots are every `sample_set_id` the
/// listing saw, in alphabetical order,
/// and there are no warnings: a cohort with no partition for the selection
/// keeps its slot and contributes `?`. Slot order does not come from a GWAS
/// sidecar, so a sidecar that lists the reverse does not move a slot.
pub(super) fn resolve_cohort_set(
    listing: &CohortListing,
    cohort_filter: Option<&[String]>,
) -> Result<(Vec<String>, Vec<String>), Box<dyn Error>> {
    if let Some(filter) = cohort_filter {
        let mut absent = Vec::new();
        let mut unselected = Vec::new();
        for c in filter {
            if listing.entries.contains_key(c) {
                continue;
            }
            if listing.seen.contains(c) {
                unselected.push(c.as_str());
            } else {
                absent.push(c.as_str());
            }
        }
        // Ids the listing saw with nothing for the selection leave the
        // chromosome or phenotype check to name the value no cohort wrote.
        if absent.len() == filter.len() {
            return Err(format!(
                "--cohorts lists {} cohort(s) and none have a GWAS output partition: {}",
                absent.len(),
                absent.join(", ")
            )
            .into());
        }
        // Every listed id stays a slot, including one with no parquet. A
        // missing id contributes `?` and does not shift the ids after it.
        let warnings = [
            (absent, "absent from the GWAS output partitions"),
            (unselected, listing.unplanned_reason),
        ]
        .into_iter()
        .filter(|(ids, _)| !ids.is_empty())
        .map(|(ids, reason)| {
            format!(
                "--cohorts lists {} cohort(s) {reason}: {}",
                ids.len(),
                ids.join(", ")
            )
        })
        .collect();
        return Ok((filter.to_vec(), warnings));
    }

    Ok((listing.seen.iter().cloned().collect(), Vec::new()))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::meta::metadata::FirthSeRunPolicy;
    use crate::meta::parquet_source::ParquetGwasResultsSource;
    use arrow::array::ArrayRef;
    use arrow::record_batch::RecordBatch;
    use empiroar_storage::{LocalStorageBackend, StorageBackend};
    use std::sync::Arc;

    fn names(cohorts: &[&str]) -> Vec<String> {
        cohorts.iter().map(|c| c.to_string()).collect()
    }

    /// A listing that saw `seen` and found parquet under `with_parquet`.
    fn listing(seen: &[&str], with_parquet: &[&str]) -> CohortListing {
        CohortListing {
            seen: seen.iter().map(|c| c.to_string()).collect(),
            entries: with_parquet
                .iter()
                .map(|c| (c.to_string(), Vec::new()))
                .collect(),
            unplanned_reason: "with no parquet",
        }
    }

    #[test]
    fn cohort_filter_validates_against_discovered_set() {
        let err = resolve_cohort_set(
            &listing(&["pop1", "pop2"], &["pop1", "pop2"]),
            Some(&["pop3".to_string(), "pop4".to_string()]),
        )
        .expect_err("a filter whose every id is absent must error");
        let msg = err.to_string();
        assert!(msg.contains("pop3, pop4"), "{msg}");
        assert!(msg.contains("none have a GWAS output partition"), "{msg}");
    }

    #[test]
    fn cohort_filter_drops_absent_ids_and_keeps_flag_order() {
        let (order, warnings) = resolve_cohort_set(
            &listing(&["pop1", "pop2"], &["pop1", "pop2"]),
            Some(&[
                "mid".to_string(),
                "pop2".to_string(),
                "sas".to_string(),
                "pop1".to_string(),
            ]),
        )
        .unwrap();
        assert_eq!(
            order,
            vec![
                "mid".to_string(),
                "pop2".to_string(),
                "sas".to_string(),
                "pop1".to_string()
            ]
        );
        assert_eq!(
            warnings,
            ["--cohorts lists 2 cohort(s) absent from the GWAS output partitions: mid, sas"]
        );
    }

    #[test]
    fn cohort_filter_preserves_user_order() {
        let (order, warnings) = resolve_cohort_set(
            &listing(&["pop1", "pop2"], &["pop1", "pop2"]),
            Some(&["pop2".to_string(), "pop1".to_string()]),
        )
        .unwrap();
        assert_eq!(order, vec!["pop2".to_string(), "pop1".to_string()]);
        assert!(warnings.is_empty());
    }

    /// With the filter omitted, a cohort the listing saw keeps its slot
    /// even when it has no parquet for the selection.
    #[test]
    fn omitted_cohorts_flag_slots_every_seen_cohort_alphabetically() {
        let (order, warnings) =
            resolve_cohort_set(&listing(&["EUR", "AFR", "SAS"], &["EUR", "AFR"]), None).unwrap();
        assert_eq!(order, ["AFR", "EUR", "SAS"]);
        assert!(warnings.is_empty());
    }

    fn write_reduced_gwas_parquet(dir: &std::path::Path, cohort: &str, include_p_value: bool) {
        write_cohort_parquet(dir, cohort, "data.parquet", false, include_p_value);
    }

    /// Chi-square and a stored SE, with neither `p_value` nor `error_kind`.
    /// The headline gate refuses this file.
    fn write_chi_square_without_headline_columns(
        dir: &std::path::Path,
        cohort: &str,
        file_name: &str,
    ) {
        use arrow::array::{Float32Array, StringArray, UInt32Array};
        use arrow::datatypes::{DataType, Field, Schema};
        use parquet::arrow::ArrowWriter;

        let relative = format!("sample_set_id={cohort}/chrom=chr1/phenotype_id=phe/{file_name}");
        let path = dir.join(&relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut fields = vec![
            Field::new("genetic_entity_id", DataType::Utf8, false),
            Field::new("position", DataType::UInt32, false),
            Field::new("beta", DataType::Float32, true),
            Field::new("standard_error", DataType::Float32, true),
            Field::new("regression_type", DataType::Utf8, false),
            Field::new("effect_allele", DataType::Utf8, false),
            Field::new("chi_square", DataType::Float64, true),
        ];
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(vec!["chr1:100:A:G"])),
            Arc::new(UInt32Array::from(vec![100u32])),
            Arc::new(Float32Array::from(vec![Some(0.25_f32)])),
            Arc::new(Float32Array::from(vec![Some(0.4_f32)])),
            Arc::new(StringArray::from(vec!["FirthRegression"])),
            Arc::new(StringArray::from(vec!["G"])),
            Arc::new(arrow::array::Float64Array::from(vec![Some(12.0_f64)])),
        ];
        let counts = UInt32Array::from(vec![10u32]);
        for name in [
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
        ] {
            fields.push(Field::new(name, DataType::UInt32, false));
            arrays.push(Arc::new(counts.clone()));
        }
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    /// `file_name` is the leaf name. `full` writes `chi_square`, `p_value`,
    /// and `error_kind`. Otherwise both headline columns are omitted unless
    /// `include_p_value` is set.
    fn write_cohort_parquet(
        dir: &std::path::Path,
        cohort: &str,
        file_name: &str,
        full: bool,
        include_p_value: bool,
    ) {
        write_cohort_parquet_columns(dir, cohort, file_name, full, full || include_p_value);
    }

    /// Chi-square without `p_value`, and a stored SE that may be omitted.
    /// `error_kind` is present so the headline gate does not refuse the file.
    fn write_lrt_file_without_p_value(
        dir: &std::path::Path,
        cohort: &str,
        include_standard_error: bool,
    ) {
        use arrow::array::{Float32Array, StringArray, UInt32Array};
        use arrow::datatypes::{DataType, Field, Schema};
        use parquet::arrow::ArrowWriter;

        let relative = format!("sample_set_id={cohort}/chrom=chr1/phenotype_id=phe/data.parquet");
        let path = dir.join(&relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let se = if include_standard_error {
            Some(0.4_f32)
        } else {
            None
        };
        let fields = vec![
            Field::new("genetic_entity_id", DataType::Utf8, false),
            Field::new("position", DataType::UInt32, false),
            Field::new("beta", DataType::Float32, true),
            Field::new("standard_error", DataType::Float32, true),
            Field::new("regression_type", DataType::Utf8, false),
            Field::new("effect_allele", DataType::Utf8, false),
            Field::new("error_kind", DataType::Utf8, true),
            Field::new("chi_square", DataType::Float64, true),
            Field::new("n_samples", DataType::UInt32, false),
            Field::new("n_cases", DataType::UInt32, false),
            Field::new("n_controls", DataType::UInt32, false),
            Field::new("n_alt_alleles", DataType::UInt32, false),
            Field::new("n_ref_alleles", DataType::UInt32, false),
            Field::new("n_alt_cases", DataType::UInt32, false),
            Field::new("n_alt_controls", DataType::UInt32, false),
            Field::new("n_ref_cases", DataType::UInt32, false),
            Field::new("n_ref_controls", DataType::UInt32, false),
            Field::new("min_cell_count", DataType::UInt32, false),
        ];
        let counts = UInt32Array::from(vec![10u32]);
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(vec!["chr1:100:A:G"])),
            Arc::new(UInt32Array::from(vec![100u32])),
            Arc::new(Float32Array::from(vec![Some(0.25_f32)])),
            Arc::new(Float32Array::from(vec![se])),
            Arc::new(StringArray::from(vec!["FirthRegression"])),
            Arc::new(StringArray::from(vec!["G"])),
            Arc::new(StringArray::from(vec![None::<&str>])),
            Arc::new(arrow::array::Float64Array::from(vec![None::<f64>])),
        ];
        for _ in 0..10 {
            arrays.push(Arc::new(counts.clone()));
        }
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    /// Column presence is independent: `chi_square` without `p_value` is a
    /// real reduced schema the mixed-source case needs.
    fn write_cohort_parquet_columns(
        dir: &std::path::Path,
        cohort: &str,
        file_name: &str,
        include_chi_square: bool,
        include_p_value: bool,
    ) {
        use arrow::array::{Float32Array, StringArray, UInt32Array};
        use arrow::datatypes::{DataType, Field, Schema};
        use parquet::arrow::ArrowWriter;

        let relative = format!("sample_set_id={cohort}/chrom=chr1/phenotype_id=phe/{file_name}");
        let path = dir.join(&relative);
        std::fs::create_dir_all(path.parent().unwrap()).unwrap();
        let mut fields = vec![
            Field::new("genetic_entity_id", DataType::Utf8, false),
            Field::new("position", DataType::UInt32, false),
            Field::new("beta", DataType::Float32, true),
            Field::new("standard_error", DataType::Float32, true),
            Field::new("regression_type", DataType::Utf8, false),
            Field::new("effect_allele", DataType::Utf8, false),
        ];
        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(StringArray::from(vec!["chr1:100:A:G"])),
            Arc::new(UInt32Array::from(vec![100u32])),
            Arc::new(Float32Array::from(vec![Some(0.25_f32)])),
            Arc::new(Float32Array::from(vec![Some(0.4_f32)])),
            Arc::new(StringArray::from(vec!["FirthRegression"])),
            Arc::new(StringArray::from(vec!["G"])),
        ];
        if include_p_value {
            fields.push(Field::new("p_value", DataType::Float64, true));
            arrays.push(Arc::new(arrow::array::Float64Array::from(vec![Some(
                1e-4_f64,
            )])));
            fields.push(Field::new("error_kind", DataType::Utf8, true));
            arrays.push(Arc::new(StringArray::from(vec![None::<&str>])));
        }
        if include_chi_square {
            fields.push(Field::new("chi_square", DataType::Float64, true));
            arrays.push(Arc::new(arrow::array::Float64Array::from(vec![Some(
                12.0_f64,
            )])));
            // Chi-square does not replace the headline columns. A file that
            // keeps chi-square and is meant to discover also writes
            // `error_kind`. A refusal fixture uses `write_cohort_parquet`.
            if !include_p_value {
                fields.push(Field::new("error_kind", DataType::Utf8, true));
                arrays.push(Arc::new(StringArray::from(vec![None::<&str>])));
            }
        }
        let counts = UInt32Array::from(vec![10u32]);
        for name in [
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
        ] {
            fields.push(Field::new(name, DataType::UInt32, false));
            arrays.push(Arc::new(counts.clone()));
        }
        let schema = Arc::new(Schema::new(fields));
        let batch = RecordBatch::try_new(schema.clone(), arrays).unwrap();
        let mut writer =
            ArrowWriter::try_new(std::fs::File::create(path).unwrap(), schema, None).unwrap();
        writer.write(&batch).unwrap();
        writer.finish().unwrap();
    }

    fn write_firth_sidecar(
        dir: &std::path::Path,
        run_id: &str,
        cohorts: &[&str],
        trait_type: Option<&str>,
        firth_threshold: f64,
        firth_se: Option<&str>,
    ) {
        let mut parameters = serde_json::json!({
            "trait_type": trait_type,
            "firth_threshold": firth_threshold,
        });
        if let Some(firth_se) = firth_se {
            parameters["firth_se"] = serde_json::json!(firth_se);
        }
        write_sidecar_parameters(dir, run_id, cohorts, parameters);
    }

    fn write_sidecar_parameters(
        dir: &std::path::Path,
        run_id: &str,
        cohorts: &[&str],
        parameters: serde_json::Value,
    ) {
        let metadata_dir = dir.join("metadata");
        std::fs::create_dir_all(&metadata_dir).unwrap();
        let envelope = serde_json::json!({
            "run_id": run_id,
            "analysis_specific": {
                "sample_set_ids": cohorts,
                "effect_allele_orientation": "alt",
                "parameters": parameters,
            },
        });
        std::fs::write(
            metadata_dir.join(format!("gwas_run__{run_id}.jsonl")),
            format!("{}\n", serde_json::to_string(&envelope).unwrap()),
        )
        .unwrap();
    }

    /// A remote tree of more than one file discovers schemas from footer ranges.
    /// A whole-object GET is the path `open_builder` takes; discover must not.
    #[test]
    fn discover_schema_scan_uses_footer_ranges_on_a_remote_tree() {
        use object_store::path::Path as ObjectPath;

        crate::test_support::accept_test_storage_policy();
        let dir = tempfile::tempdir().unwrap();
        write_cohort_parquet(dir.path(), "EUR", "a.parquet", true, true);
        write_cohort_parquet(dir.path(), "AFR", "b.parquet", true, true);
        let store = Arc::new(RecordingDiscoverStore::new());
        let runtime = empiroar_storage::storage_runtime().expect("accepted policy");
        for (cohort, file_name) in [("EUR", "a.parquet"), ("AFR", "b.parquet")] {
            let relative =
                format!("sample_set_id={cohort}/chrom=chr1/phenotype_id=phe/{file_name}");
            let bytes = std::fs::read(dir.path().join(&relative)).unwrap();
            runtime
                .block_on(object_store::ObjectStoreExt::put(
                    &store.inner,
                    &ObjectPath::from(relative),
                    bytes::Bytes::from(bytes).into(),
                ))
                .expect("stage parquet");
        }
        let loader =
            ParquetFileLoader::new_remote(Arc::clone(&store) as Arc<dyn object_store::ObjectStore>);
        let entries = BTreeMap::from([
            (
                "EUR".to_string(),
                vec![PartialEntry {
                    chrom: "chr1".to_string(),
                    phenotype_id: "phe".to_string(),
                    relative_path: "sample_set_id=EUR/chrom=chr1/phenotype_id=phe/a.parquet"
                        .to_string(),
                }],
            ),
            (
                "AFR".to_string(),
                vec![PartialEntry {
                    chrom: "chr1".to_string(),
                    phenotype_id: "phe".to_string(),
                    relative_path: "sample_set_id=AFR/chrom=chr1/phenotype_id=phe/b.parquet"
                        .to_string(),
                }],
            ),
        ]);
        let schemas = cohort_file_schemas(&loader, &entries).expect("footer schema scan");
        assert_eq!(schemas.len(), 2);
        assert!(
            store.whole_object_gets() == 0,
            "discover must not download_remote; observed {}",
            store.whole_object_gets()
        );
        assert!(
            store.range_gets() >= 2,
            "each file pays for a footer range, got {}",
            store.range_gets()
        );
    }

    #[derive(Debug)]
    struct RecordingDiscoverStore {
        inner: object_store::memory::InMemory,
        whole_object_gets: std::sync::atomic::AtomicUsize,
        range_gets: std::sync::atomic::AtomicUsize,
    }

    impl RecordingDiscoverStore {
        fn new() -> Self {
            Self {
                inner: object_store::memory::InMemory::new(),
                whole_object_gets: std::sync::atomic::AtomicUsize::new(0),
                range_gets: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn whole_object_gets(&self) -> usize {
            self.whole_object_gets
                .load(std::sync::atomic::Ordering::SeqCst)
        }

        fn range_gets(&self) -> usize {
            self.range_gets.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl std::fmt::Display for RecordingDiscoverStore {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            write!(f, "RecordingDiscoverStore")
        }
    }

    #[async_trait::async_trait]
    impl object_store::ObjectStore for RecordingDiscoverStore {
        async fn put_opts(
            &self,
            location: &object_store::path::Path,
            payload: object_store::PutPayload,
            opts: object_store::PutOptions,
        ) -> object_store::Result<object_store::PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &object_store::path::Path,
            opts: object_store::PutMultipartOptions,
        ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &object_store::path::Path,
            options: object_store::GetOptions,
        ) -> object_store::Result<object_store::GetResult> {
            if !options.head {
                if options.range.is_none() {
                    self.whole_object_gets
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                } else {
                    self.range_gets
                        .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
                }
            }
            self.inner.get_opts(location, options).await
        }

        fn delete_stream(
            &self,
            locations: futures::stream::BoxStream<
                'static,
                object_store::Result<object_store::path::Path>,
            >,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>>
        {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
        {
            self.inner.list(prefix)
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&object_store::path::Path>,
        ) -> object_store::Result<object_store::ListResult> {
            self.inner.list_with_delimiter(prefix).await
        }

        async fn copy_opts(
            &self,
            from: &object_store::path::Path,
            to: &object_store::path::Path,
            options: object_store::CopyOptions,
        ) -> object_store::Result<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    /// A sidecar token no longer certifies the headline. A file with neither
    /// `p_value` nor `error_kind` is refused whether the unused fixture says
    /// `lrt` or `wald`.
    #[test]
    fn discover_refuses_a_chi_square_file_without_headline_columns_even_when_a_sidecar_token_is_present(
    ) {
        for token in ["lrt", "wald"] {
            let dir = tempfile::tempdir().unwrap();
            write_chi_square_without_headline_columns(dir.path(), "pop1", "data.parquet");
            write_firth_sidecar(
                dir.path(),
                "run-tokened",
                &["pop1"],
                Some("binary"),
                0.05,
                Some(token),
            );
            let msg = discover_error(dir.path());
            assert!(
                msg.contains("p_value") && msg.contains("error_kind"),
                "token {token} must not certify the headline: {msg}"
            );
        }
    }

    #[test]
    fn discover_refuses_a_file_missing_both_headline_columns_when_firth_se_is_absent() {
        let dir = tempfile::tempdir().unwrap();
        write_chi_square_without_headline_columns(dir.path(), "pop1", "data.parquet");
        write_firth_sidecar(
            dir.path(),
            "run-absent",
            &["pop1"],
            Some("binary"),
            0.05,
            None,
        );
        let msg = discover_error(dir.path());
        assert!(msg.contains("p_value"), "{msg}");
        assert!(msg.contains("error_kind"), "{msg}");
        assert!(msg.contains("--allow-missing-headline-columns"), "{msg}");
        assert!(msg.contains("pop1"), "{msg}");
    }

    /// A file with neither `p_value` nor `error_kind` is refused even when
    /// it also omitted `chi_square`. The unused sidecar does not open it.
    #[test]
    fn discover_refuses_a_file_with_neither_headline_column_and_no_chi_square() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_reduced_gwas_parquet(dir.path(), cohort, false);
        }
        write_firth_sidecar(
            dir.path(),
            "run-absent",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            None,
        );
        let msg = discover_error(dir.path());
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
        assert!(msg.contains("pop1") || msg.contains("pop2"), "{msg}");
    }

    /// A `wald` sidecar is an unused fixture. The reduced files are still
    /// refused, and the error does not cite the token.
    #[test]
    fn discover_refuses_a_reduced_file_whose_sidecar_says_wald() {
        let dir = tempfile::tempdir().unwrap();
        write_reduced_gwas_parquet(dir.path(), "pop1", false);
        write_reduced_gwas_parquet(dir.path(), "pop2", false);
        write_firth_sidecar(
            dir.path(),
            "run-explicit-wald",
            &["pop1", "pop2"],
            None,
            0.05,
            Some("wald"),
        );
        let msg = discover_error(dir.path());
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
        assert!(!msg.contains("wald"), "{msg}");
    }

    /// An `lrt` sidecar on a file with neither headline column is not a
    /// certificate. Discover refuses the file.
    #[test]
    fn discover_does_not_certify_a_reduced_file_whose_sidecar_says_lrt() {
        let dir = tempfile::tempdir().unwrap();
        write_reduced_gwas_parquet(dir.path(), "pop1", false);
        write_reduced_gwas_parquet(dir.path(), "pop2", false);
        write_firth_sidecar(
            dir.path(),
            "run-lrt",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            Some("lrt"),
        );
        let msg = discover_error(dir.path());
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
        assert!(!msg.contains("certified"), "{msg}");
    }

    /// Replay every partition under `dir` through IVW-FE with
    /// `min_cohorts = 2`, collecting the pooled rows.
    fn replay_ivw_fe(
        dir: &std::path::Path,
    ) -> (
        Vec<crate::meta::result_record::MetaResult>,
        crate::meta::sink::MetaCounters,
    ) {
        replay_ivw_fe_selected(dir, false, &[], 2, false)
    }

    /// `n_cohorts` is the resolver's slot count, as the sink builder sets it.
    fn replay_ivw_fe_selected(
        dir: &std::path::Path,
        allow_missing_headline_columns: bool,
        phenotypes: &[String],
        min_cohorts: usize,
        require_all_cohorts: bool,
    ) -> (
        Vec<crate::meta::result_record::MetaResult>,
        crate::meta::sink::MetaCounters,
    ) {
        use crate::meta::aggregator::InverseVarianceFE;
        use crate::meta::replay_driver::MetaReplayDriver;
        use crate::meta::result_record::MetaResult;
        use crate::meta::sink::{MetaSink, MinCohortFilter};
        use crate::results_repo::ResultsRepository;
        use std::sync::Mutex;

        struct RecordingRepo(Mutex<Vec<MetaResult>>);
        impl ResultsRepository<MetaResult> for RecordingRepo {
            fn store_batch(&self, results: &[MetaResult]) -> Result<(), Box<dyn Error>> {
                self.0.lock().unwrap().extend_from_slice(results);
                Ok(())
            }
            fn finalize(&self) -> Result<(), Box<dyn Error>> {
                Ok(())
            }
        }

        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.to_str().unwrap(),
            storage,
            None,
            allow_missing_headline_columns,
            &[],
            phenotypes,
            false,
        )
        .expect("discover");
        let resolver = source.resolver().clone();
        let repo = Arc::new(RecordingRepo(Mutex::new(Vec::new())));
        let sink = MetaSink::new(
            Arc::new(InverseVarianceFE::new(resolver.clone())),
            resolver.clone(),
            MinCohortFilter {
                min_cohorts,
                require_all_cohorts,
                n_cohorts: resolver.len(),
            },
            repo.clone(),
            crate::meta::regression_allowlist::RegressionAllowlist::ALL,
        )
        .with_min_cohort_mcc(0);
        let outcome = MetaReplayDriver::new(source, sink).run();
        assert!(
            outcome.error_message.is_none(),
            "{:?}",
            outcome.error_message
        );
        let rows = std::mem::take(&mut *repo.0.lock().unwrap());
        (rows, outcome.counters)
    }

    /// A reduced file has a positive stored SE and no recoverable chi-square.
    /// The headline flag admits it. Replay still selects recompute. The row
    /// path keeps that stored width as a Wald fallback. The `lrt` sidecar is
    /// an unused fixture and is not a certificate.
    #[test]
    fn reduced_fixture_keeps_a_positive_stored_se_as_wald_fallback() {
        let dir = tempfile::tempdir().unwrap();
        write_reduced_gwas_parquet(dir.path(), "pop1", false);
        write_firth_sidecar(
            dir.path(),
            "run-lrt",
            &["pop1"],
            Some("binary"),
            0.05,
            Some("lrt"),
        );
        // One study must carry its stored width through unchanged; there is
        // no need to duplicate the pooled-SE formula to check the fallback.
        let (rows, counters) = replay_ivw_fe_selected(dir.path(), true, &[], 1, false);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].n_studies, 1);
        assert_eq!(rows[0].meta_se, 0.4_f32);
        assert_eq!(counters.n_firth_se_recomputed, 0);
        assert_eq!(counters.n_firth_se_wald_fallback, 1);
        assert_eq!(counters.n_firth_se_dropped, 0);
    }

    /// `pop3` wrote only another phenotype. With `--cohorts` omitted it
    /// keeps its slot under a phenotype selection, so `direction` is `++?`
    /// and require-all skips the variant, as when the cohort wrote no row.
    #[test]
    fn require_all_skips_a_variant_a_slotted_cohort_did_not_write() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2", "pop3"] {
            write_cohort_parquet(dir.path(), cohort, "data.parquet", true, false);
        }
        let pop3 = dir.path().join("sample_set_id=pop3").join("chrom=chr1");
        std::fs::rename(
            pop3.join("phenotype_id=phe"),
            pop3.join("phenotype_id=other"),
        )
        .unwrap();
        let selected = names(&["phe"]);

        let (rows, _) = replay_ivw_fe_selected(dir.path(), false, &selected, 2, false);
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].direction, "++?");

        let (rows, counters) = replay_ivw_fe_selected(dir.path(), false, &selected, 2, true);
        assert!(rows.is_empty());
        assert_eq!(counters.n_skipped_min_cohorts, 1);
    }

    /// A `wald` sidecar is not read: both rows recompute from `chi_square`.
    #[test]
    fn wald_sidecar_fixture_counts_both_rows_as_recomputed() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_cohort_parquet(dir.path(), cohort, "data.parquet", true, false);
        }
        write_firth_sidecar(
            dir.path(),
            "run-wald",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            Some("wald"),
        );
        let (rows, counters) = replay_ivw_fe(dir.path());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].n_studies, 2);
        assert_eq!(counters.n_firth_se_recomputed, 2);
        assert_eq!(counters.n_firth_se_dropped, 0);
    }

    /// An `lrt` file that omitted `p_value` must not invert the absent-column
    /// sentinel. With no stored SE the row is dropped.
    #[test]
    fn lrt_replay_drops_a_row_whose_p_value_column_is_absent_and_stores_no_se() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_lrt_file_without_p_value(dir.path(), cohort, false);
        }
        write_firth_sidecar(
            dir.path(),
            "run-lrt",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            Some("lrt"),
        );
        let (rows, counters) = replay_ivw_fe(dir.path());
        assert!(rows.is_empty());
        assert_eq!(counters.n_firth_se_dropped, 2);
        assert_eq!(counters.n_firth_se_recomputed, 0);
        assert_eq!(counters.n_firth_se_wald_fallback, 0);
    }

    /// A sidecar that records no token is unread. Chi-square is present, so
    /// both rows recompute.
    #[test]
    fn absent_token_fixture_counts_both_rows_as_recomputed() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_cohort_parquet(dir.path(), cohort, "data.parquet", true, false);
        }
        write_firth_sidecar(
            dir.path(),
            "run-absent",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            None,
        );
        let (rows, counters) = replay_ivw_fe(dir.path());
        assert_eq!(rows.len(), 1);
        assert_eq!(rows[0].n_studies, 2);
        assert_eq!(counters.n_firth_se_recomputed, 2);
        assert_eq!(counters.n_firth_se_dropped, 0);
    }

    /// `--cohorts` keeps the listed cohort. The unused sidecar fixtures are
    /// not opened. A reduced file is admitted only because the headline flag
    /// is set, and that cohort records no source.
    #[test]
    fn discover_filters_cohorts_without_reading_either_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        write_reduced_gwas_parquet(dir.path(), "pop1", false);
        write_reduced_gwas_parquet(dir.path(), "pop2", false);
        write_firth_sidecar(
            dir.path(),
            "run-kept",
            &["pop1"],
            Some("binary"),
            0.05,
            None,
        );
        write_firth_sidecar(
            dir.path(),
            "run-other",
            &["pop2"],
            Some("binary"),
            0.05,
            Some("lrt"),
        );
        let filter = names(&["pop1"]);
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source = ParquetGwasResultsSource::discover_with_headline_policy(
            dir.path().to_str().unwrap(),
            storage,
            Some(&filter),
            true,
            &[],
            &[],
            false,
        )
        .expect("a sidecar token does not select the cohort");
        assert_eq!(source.resolver.cohorts(), &["pop1"]);
        let firth_se = source.firth_se_provenance();
        assert_eq!(firth_se.policy, FirthSeRunPolicy::LrtRecomputed);
        assert!(firth_se.sources.is_empty());
    }

    fn discover_error(dir: &std::path::Path) -> String {
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let err = match ParquetGwasResultsSource::discover(dir.to_str().unwrap(), storage, None) {
            Err(err) => err.to_string(),
            Ok(_) => panic!("discover must refuse"),
        };
        assert!(
            !dir.join("phenotype_id=phe").exists(),
            "refusal must happen before any meta file is written"
        );
        err
    }

    fn discovered_firth_se(dir: &std::path::Path) -> (FirthSeRunPolicy, Vec<(String, String)>) {
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source = ParquetGwasResultsSource::discover(dir.to_str().unwrap(), storage, None)
            .expect("discover");
        let firth_se = source.firth_se_provenance();
        let sources = firth_se
            .sources
            .iter()
            .map(|s| (s.cohort.clone(), s.source.clone()))
            .collect();
        (firth_se.policy, sources)
    }

    /// Two full-file sidecars listing both cohorts, one per `firth_se`.
    fn write_two_sidecars(dir: &std::path::Path, first: Option<&str>, second: Option<&str>) {
        for cohort in ["pop1", "pop2"] {
            write_cohort_parquet(dir, cohort, "data.parquet", true, false);
        }
        for (run_id, firth_se) in [("run-a", first), ("run-b", second)] {
            write_firth_sidecar(
                dir,
                run_id,
                &["pop1", "pop2"],
                Some("binary"),
                0.05,
                firth_se,
            );
        }
    }

    /// Disagreeing `firth_se` tokens are unread. Both cohorts recompute from
    /// chi-square and the policy is `lrt_recomputed`.
    #[test]
    fn discover_recomputes_when_sidecars_disagree_on_firth_se() {
        let dir = tempfile::tempdir().unwrap();
        write_two_sidecars(dir.path(), Some("wald"), Some("lrt"));
        let (policy, sources) = discovered_firth_se(dir.path());
        assert_eq!(policy, FirthSeRunPolicy::LrtRecomputed);
        assert_eq!(sources.len(), 2);
        assert!(sources.iter().all(|(_, source)| source == "chi_square"));
    }

    /// A missing token beside `wald` is the same unread pair. Chi-square
    /// still names the source.
    #[test]
    fn discover_recomputes_a_missing_token_beside_wald() {
        let dir = tempfile::tempdir().unwrap();
        write_two_sidecars(dir.path(), None, Some("wald"));
        let (policy, sources) = discovered_firth_se(dir.path());
        assert_eq!(policy, FirthSeRunPolicy::LrtRecomputed);
        assert!(sources.iter().all(|(_, source)| source == "chi_square"));
    }

    #[test]
    fn discover_recomputes_when_sidecars_agree_on_wald() {
        let dir = tempfile::tempdir().unwrap();
        write_two_sidecars(dir.path(), Some("wald"), Some("wald"));
        let (policy, sources) = discovered_firth_se(dir.path());
        assert_eq!(policy, FirthSeRunPolicy::LrtRecomputed);
        assert!(sources.iter().all(|(_, source)| source == "chi_square"));
    }

    /// `lrt` beside a missing token does not open a reduced file. Neither
    /// body is read. The refusal names the missing headline columns.
    #[test]
    fn discover_refuses_lrt_beside_a_missing_token_on_a_reduced_file() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_reduced_gwas_parquet(dir.path(), cohort, false);
        }
        for (run_id, firth_se) in [("a-lrt", Some("lrt")), ("b-absent", None)] {
            write_firth_sidecar(
                dir.path(),
                run_id,
                &["pop1", "pop2"],
                Some("binary"),
                0.05,
                firth_se,
            );
        }
        let msg = discover_error(dir.path());
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
    }

    /// An unrecognized token is unread. The files still discover.
    #[test]
    fn discover_ignores_an_unknown_token_in_a_later_sidecar() {
        let dir = tempfile::tempdir().unwrap();
        write_two_sidecars(dir.path(), Some("lrt"), Some("approx"));
        let (policy, sources) = discovered_firth_se(dir.path());
        assert_eq!(policy, FirthSeRunPolicy::LrtRecomputed);
        assert!(sources.iter().all(|(_, source)| source == "chi_square"));
    }

    /// Quantitative and binary sidecars are both unread. Both cohorts have
    /// chi-square, so both record that source.
    #[test]
    fn a_quantitative_sidecar_does_not_change_the_recompute_source() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_cohort_parquet(dir.path(), cohort, "data.parquet", true, false);
        }
        write_firth_sidecar(
            dir.path(),
            "a-binary",
            &["pop1"],
            Some("binary"),
            0.05,
            Some("lrt"),
        );
        write_firth_sidecar(
            dir.path(),
            "b-qt",
            &["pop1", "pop2"],
            Some("quantitative"),
            0.05,
            Some("wald"),
        );
        let (policy, sources) = discovered_firth_se(dir.path());
        assert_eq!(policy, FirthSeRunPolicy::LrtRecomputed);
        assert_eq!(
            sources,
            [
                ("pop1".to_string(), "chi_square".to_string()),
                ("pop2".to_string(), "chi_square".to_string()),
            ]
        );
    }

    /// A full file recomputes even when the unused sidecar records no token.
    #[test]
    fn discover_recomputes_a_full_file_whose_sidecar_records_no_token() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_cohort_parquet(dir.path(), cohort, "data.parquet", true, false);
        }
        write_firth_sidecar(
            dir.path(),
            "run-prechange",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            None,
        );
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source =
            ParquetGwasResultsSource::discover(dir.path().to_str().unwrap(), storage, None)
                .expect("an unread sidecar does not select the stored SE");
        assert_eq!(
            source.firth_se_provenance().policy,
            FirthSeRunPolicy::LrtRecomputed
        );
    }

    #[test]
    fn discover_does_not_refuse_a_file_that_has_p_value() {
        let dir = tempfile::tempdir().unwrap();
        write_reduced_gwas_parquet(dir.path(), "pop1", true);
        write_reduced_gwas_parquet(dir.path(), "pop2", true);
        write_firth_sidecar(
            dir.path(),
            "run-lrt",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            Some("lrt"),
        );
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source =
            ParquetGwasResultsSource::discover(dir.path().to_str().unwrap(), storage, None)
                .expect("p_value covers every lrt file");
        assert!(source
            .firth_se_provenance()
            .sources
            .iter()
            .all(|s| s.source == "p_value"));
    }

    /// No sidecar is not an LRT certificate. A file with neither headline
    /// column is refused.
    #[test]
    fn a_reduced_cohort_with_no_sidecar_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        write_reduced_gwas_parquet(dir.path(), "pop1", false);
        write_reduced_gwas_parquet(dir.path(), "pop2", false);
        let msg = discover_error(dir.path());
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
    }

    #[test]
    fn discover_refuses_a_quantitative_sidecar_on_a_reduced_file() {
        let dir = tempfile::tempdir().unwrap();
        write_reduced_gwas_parquet(dir.path(), "pop1", false);
        write_reduced_gwas_parquet(dir.path(), "pop2", false);
        write_firth_sidecar(
            dir.path(),
            "run-qt",
            &["pop1", "pop2"],
            Some("quantitative"),
            0.05,
            None,
        );
        let msg = discover_error(dir.path());
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
    }

    /// Chi-square without `p_value` or `error_kind` is refused for every
    /// unused sidecar, including one that selected SPA. The body is not read.
    #[test]
    fn discover_refuses_a_headline_gap_whatever_the_sidecar_says() {
        let cases = [
            serde_json::json!({"binary_correction": "spa"}),
            serde_json::json!({"binary_correction": "none"}),
            serde_json::json!({"binary_correction": "spa-firth"}),
            serde_json::json!({"binary_correction": "firth"}),
            serde_json::json!({"binary_correction": "from-a-newer-build"}),
            serde_json::json!({"spa_enabled": true}),
            serde_json::json!({"spa_enabled": false}),
        ];
        for extra in cases {
            let dir = tempfile::tempdir().unwrap();
            for cohort in ["pop1", "pop2"] {
                write_chi_square_without_headline_columns(dir.path(), cohort, "data.parquet");
            }
            let mut parameters = serde_json::json!({
                "trait_type": "binary",
                "firth_threshold": 0.05,
            });
            for (key, value) in extra.as_object().unwrap() {
                parameters[key] = value.clone();
            }
            write_sidecar_parameters(dir.path(), "run", &["pop1", "pop2"], parameters);
            let msg = discover_error(dir.path());
            assert!(
                msg.contains("p_value") && msg.contains("error_kind"),
                "{extra}: {msg}"
            );
        }
    }

    /// A quantitative sidecar is unread. A reduced file is still refused.
    #[test]
    fn discover_refuses_a_qt_sidecar_on_a_reduced_file() {
        let dir = tempfile::tempdir().unwrap();
        write_reduced_gwas_parquet(dir.path(), "pop1", false);
        write_reduced_gwas_parquet(dir.path(), "pop2", false);
        write_firth_sidecar(
            dir.path(),
            "run-QT",
            &["pop1", "pop2"],
            Some("QT"),
            0.05,
            None,
        );
        let msg = discover_error(dir.path());
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
    }

    /// A reduced sibling beside a full file is refused. The full file's
    /// chi-square does not cover the sibling.
    #[test]
    fn discover_refuses_a_reduced_sibling_beside_a_full_file() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_cohort_parquet(dir.path(), cohort, "aaa.parquet", true, false);
            write_cohort_parquet(dir.path(), cohort, "bbb.parquet", false, false);
        }
        write_firth_sidecar(
            dir.path(),
            "run-mixed-schema",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            None,
        );
        let msg = discover_error(dir.path());
        assert!(msg.contains("bbb.parquet"), "{msg}");
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
    }

    /// `LRT` is not read. The reduced files are refused on the headline gate.
    #[test]
    fn discover_refuses_uppercase_lrt_on_a_reduced_file() {
        let dir = tempfile::tempdir().unwrap();
        write_reduced_gwas_parquet(dir.path(), "pop1", false);
        write_reduced_gwas_parquet(dir.path(), "pop2", false);
        write_firth_sidecar(
            dir.path(),
            "run-upper-lrt",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            Some("LRT"),
        );
        let msg = discover_error(dir.path());
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
    }

    /// `approx` is not read. The reduced files are refused on the headline gate.
    #[test]
    fn discover_refuses_an_unknown_firth_se_token_on_a_reduced_file() {
        let dir = tempfile::tempdir().unwrap();
        write_reduced_gwas_parquet(dir.path(), "pop1", false);
        write_reduced_gwas_parquet(dir.path(), "pop2", false);
        write_firth_sidecar(
            dir.path(),
            "run-approx",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            Some("approx"),
        );
        let msg = discover_error(dir.path());
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
        assert!(!msg.contains("approx"), "{msg}");
    }

    /// A chi-square file with no headline columns is refused even when a
    /// sibling has `p_value`. `write_cohort_parquet` is the reduced writer;
    /// `write_cohort_parquet_columns` adds `error_kind` beside chi-square.
    #[test]
    fn discover_refuses_a_reduced_file_beside_a_p_value_file() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_cohort_parquet(dir.path(), cohort, "reduced.parquet", false, false);
            write_cohort_parquet_columns(dir.path(), cohort, "p.parquet", false, true);
        }
        let msg = discover_error(dir.path());
        assert!(msg.contains("reduced.parquet"), "{msg}");
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
    }

    /// One file has only `chi_square`; the sibling has only `p_value`. The
    /// chi-square file also has `error_kind`, so the headline gate is quiet.
    /// Every file is recoverable, but neither column is the cohort source.
    #[test]
    fn discover_records_mixed_when_siblings_split_chi_square_and_p_value() {
        let dir = tempfile::tempdir().unwrap();
        for cohort in ["pop1", "pop2"] {
            write_cohort_parquet_columns(dir.path(), cohort, "chi.parquet", true, false);
            write_cohort_parquet_columns(dir.path(), cohort, "p.parquet", false, true);
        }
        write_firth_sidecar(
            dir.path(),
            "run-split-columns",
            &["pop1", "pop2"],
            Some("binary"),
            0.05,
            Some("lrt"),
        );
        let storage: Arc<dyn StorageBackend> = Arc::new(LocalStorageBackend::new());
        let source =
            ParquetGwasResultsSource::discover(dir.path().to_str().unwrap(), storage, None)
                .expect("a split lrt cohort still pools");
        let sources = &source.firth_se_provenance().sources;
        assert_eq!(sources.len(), 2);
        assert!(
            sources.iter().all(|s| s.source == "mixed"),
            "expected mixed, got {sources:?}"
        );
    }

    /// Sidecar says `lrt`. `bbb.parquet` has neither headline column. The
    /// sibling's chi-square does not cover it, and the token is not read.
    #[test]
    fn discover_refuses_a_reduced_file_in_a_mixed_schema_cohort() {
        let dir = tempfile::tempdir().unwrap();
        write_cohort_parquet(dir.path(), "pop1", "aaa.parquet", true, false);
        write_cohort_parquet(dir.path(), "pop1", "bbb.parquet", false, false);
        write_firth_sidecar(
            dir.path(),
            "run-mixed-lrt",
            &["pop1"],
            Some("binary"),
            0.05,
            Some("lrt"),
        );
        let msg = discover_error(dir.path());
        assert!(msg.contains("bbb.parquet"), "{msg}");
        assert!(
            msg.contains("p_value") && msg.contains("error_kind"),
            "{msg}"
        );
    }
}
