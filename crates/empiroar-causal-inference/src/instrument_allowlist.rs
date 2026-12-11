//! A per-exposure instrument allowlist, read from a long-form parquet file.
//!
//! # Why the analysis takes one
//!
//! `ivw_fe` assumes independent instruments and nothing in this crate measures LD
//! (see [`crate::ld_source`]), so correlated instruments understate the standard
//! error. Clumping needs genotypes, which the pairwise MR stage deliberately does
//! not read — its input is a GWAS parquet tree. The allowlist is how an externally
//! computed selection gets in: run `empiroar ld-clump`, derive a list of lead
//! variants per trait, and the run fits only those.
//!
//! Deferring to a supplied file means empiroar cannot vouch for *how* the
//! selection was made. What it can do is refuse a file it cannot use, which is
//! why the contract below is enforced at load rather than discovered mid-run.
//!
//! # The format, and why it is long rather than one file per trait
//!
//! Two columns — `exposure_id`, `variant_id` — one row per (exposure, instrument).
//! Extra columns are ignored, so a file carrying the `chrom` and `lead_p_value` it
//! was derived from needs no projection first.
//!
//! One file per trait is the obvious alternative and is what `ld-clump` itself
//! emits (`<sample_set_id>__<phenotype_id>.clumps.parquet`, whose phenotype is
//! recorded *only* in that name, through a lossy `sanitize_filename`). Reading that
//! layout directly would mean recovering a trait id by reversing a non-injective
//! map, and at 15,000 traits it is 15,000 object-store round trips before the first
//! fit. One file with the trait as a *column* is one read and one unambiguous key.
//!
//! # What an absent exposure means: nothing, because the run refuses it
//!
//! An allowlist covering some exposures and not others has two readings — "fit the
//! rest unrestricted" and "the rest have no instruments" — and they differ by
//! whether a typo produces an unclumped estimate or no estimate. Rather than pick,
//! [`InstrumentAllowlist::require_covers`] refuses the run before the first read
//! and names the absent ids. Widening the panel therefore means regenerating the
//! allowlist, which is the intended trade: the alternative is a run whose
//! independence assumption holds for some rows and not others, with nothing in the
//! output saying which.
//!
//! # The trap this module cannot check
//!
//! Matching is string equality, and a variant id is not normalized anywhere in
//! empiroar: `empiroar_core::variant_id::parse` accepts both `1:100:A:G` and
//! `chr1:100:A:G`, and GWAS trees in the wild use both. An allowlist written with
//! the wrong prefix parses cleanly, matches nothing, and — before this module
//! existed — would have produced valid empty tables and a successful exit.
//!
//! So the run reports the match count per exposure and warns on any exposure that
//! matched none, and [`crate::runner::run_pairwise_mr`] fails a run where *no*
//! exposure matched anything. One trait whose instruments are all missing is
//! possible; a whole panel is a spelling mismatch.
//!
//! # What is not re-validated here
//!
//! An exposure id's legality as a Hive partition value is
//! [`crate::results::validate_trait_id`]'s rule, and whether an id is in the panel
//! at all is the panel's. This module owns the file format, the two column
//! contracts, and coverage.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::datatypes::Schema;
use log::info;

use empiroar_genotype_io::genetic_entity_repo::ParquetFileLoader;
use empiroar_storage::partition_columns;

use crate::error::CausalError;
use crate::parquet_columns::StringColumn;
use crate::results::validate_trait_id;

/// The trait an instrument set belongs to. A role, unlike the columns of `P`:
/// instruments are selected from the exposure alone.
const EXPOSURE_ID_COLUMN: &str = "exposure_id";
/// The instrument, as `chr:pos:ref:alt`.
const VARIANT_ID_COLUMN: &str = "variant_id";

/// Which variants may instrument which exposure.
///
/// Read once, at construction, then answered from memory: the lookup sits on the
/// per-exposure read path, so a file read per query would put I/O inside the
/// fan-out.
#[derive(Debug, Clone)]
pub struct InstrumentAllowlist {
    by_exposure: HashMap<Arc<str>, HashSet<Arc<str>>>,
    /// Distinct `(exposure, variant)` pairs, which is not the file's row count when
    /// the file repeats one.
    n_entries: usize,
    path: String,
}

impl InstrumentAllowlist {
    /// Read the file, validating every rule the module docs set out.
    /// Read the allowlist parquet at `path` (local file or remote
    /// `scheme://bucket/...` path).
    ///
    /// A remote path consumes the process's accepted storage policy (see
    /// `empiroar_storage::configure_storage_policy`); a local path never
    /// consults the storage owner.
    pub fn read(path: &str) -> Result<Self, CausalError> {
        // `ParquetFileLoader` is root-plus-relative, so the file is addressed as its
        // own parent plus its name. Split on the last `/` rather than through
        // `std::path::Path`, because a remote `gs://bucket/dir/a.parquet` is not a
        // filesystem path and `Path` would mangle the scheme's `//`. A bare
        // `a.parquet` gets `.` rather than an error, so nobody has to type `./`.
        let (root, file_name) = match path.rsplit_once('/') {
            Some((parent, name)) if !name.is_empty() => (parent, name),
            Some(_) => {
                return Err(Self::read_error(format!(
                    "instrument allowlist path '{path}' ends in '/', so it names a \
                     directory; supply the parquet file itself"
                )))
            }
            None => (".", path),
        };

        let loader = ParquetFileLoader::from_root_path(root).map_err(|e| {
            Self::read_error(format!("failed to open instrument allowlist '{path}': {e}"))
        })?;
        let builder = loader.open_builder(file_name).map_err(|e| {
            Self::read_error(format!("failed to read instrument allowlist '{path}': {e}"))
        })?;

        let schema = builder.schema().clone();
        let (exposure_index, variant_index) = Self::column_indices(&schema, path)?;

        let reader = builder.build().map_err(|e| {
            Self::read_error(format!("failed to read instrument allowlist '{path}': {e}"))
        })?;

        let mut by_exposure: HashMap<Arc<str>, HashSet<Arc<str>>> = HashMap::new();
        // Interned because a variant instruments many traits and a trait has many
        // instruments: without this, N rows hold 2N id allocations rather than one
        // per distinct id. Interning is also where per-id validation happens, so a
        // file repeating one bad id is checked once.
        let mut exposures: HashMap<String, Arc<str>> = HashMap::new();
        let mut variants: HashMap<String, Arc<str>> = HashMap::new();
        let mut n_rows = 0usize;

        for batch in reader {
            let batch = batch.map_err(|e| {
                Self::read_error(format!("failed to read instrument allowlist '{path}': {e}"))
            })?;
            let exposure_column =
                Self::string_column(&batch, exposure_index, EXPOSURE_ID_COLUMN, path)?;
            let variant_column =
                Self::string_column(&batch, variant_index, VARIANT_ID_COLUMN, path)?;

            for row in 0..batch.num_rows() {
                // Absolute, not batch-local: a row number that resets every row group
                // cannot be used to find the row in the file.
                let row_number = n_rows + row;
                let exposure_id = Self::required_value(
                    &exposure_column,
                    row,
                    row_number,
                    EXPOSURE_ID_COLUMN,
                    path,
                )?;
                let variant_id = Self::required_value(
                    &variant_column,
                    row,
                    row_number,
                    VARIANT_ID_COLUMN,
                    path,
                )?;

                let exposure = Self::intern(&mut exposures, exposure_id, |value| {
                    // The same rule the panel's ids pass, delegated rather than
                    // restated: an allowlist must not name a trait the writer could
                    // not turn into a partition directory.
                    validate_trait_id(partition_columns::EXPOSURE_ID, value)
                })?;
                let variant = Self::intern(&mut variants, variant_id, |value| {
                    // The load path derives alleles from the id and the harmonizer
                    // derives the LD orientation from them, so an id that does not
                    // parse cannot instrument anything. Refused here rather than
                    // silently matching nothing.
                    if empiroar_core::variant_id::parse(value).is_none() {
                        return Err(Self::read_error(format!(
                            "instrument allowlist '{path}' row {row_number}: variant id \
                             '{value}' is not chr:pos:ref:alt, so it cannot name a variant \
                             in a GWAS tree (an RSID-keyed list cannot be harmonized)"
                        )));
                    }
                    Ok(())
                })?;

                // Deduped rather than refused, for the reason `PairPlan::explicit`
                // gives for a repeated pair: a list assembled from several sources can
                // legitimately name one entry twice.
                by_exposure.entry(exposure).or_default().insert(variant);
            }
            n_rows += batch.num_rows();
        }

        if by_exposure.is_empty() {
            return Err(Self::read_error(format!(
                "instrument allowlist '{path}' contains no rows; an empty allowlist \
                 admits no instrument for any exposure, which is not a run"
            )));
        }

        let n_entries = by_exposure.values().map(HashSet::len).sum();
        info!(
            "read {n_entries} instrument allowlist entries over {} exposures from {path} \
             ({n_rows} rows)",
            by_exposure.len()
        );

        Ok(InstrumentAllowlist {
            by_exposure,
            n_entries,
            path: path.to_string(),
        })
    }

    /// Build one directly, for callers that produce a selection without a file.
    ///
    /// The value object is the seam, not a trait: loading is fallible I/O done once
    /// by the caller, so a second producer builds one of these rather than
    /// implementing an interface.
    pub fn from_entries<E, V>(entries: impl IntoIterator<Item = (E, V)>) -> Self
    where
        E: Into<Arc<str>>,
        V: Into<Arc<str>>,
    {
        let mut by_exposure: HashMap<Arc<str>, HashSet<Arc<str>>> = HashMap::new();
        for (exposure, variant) in entries {
            by_exposure
                .entry(exposure.into())
                .or_default()
                .insert(variant.into());
        }
        let n_entries = by_exposure.values().map(HashSet::len).sum();
        InstrumentAllowlist {
            by_exposure,
            n_entries,
            path: String::new(),
        }
    }

    /// May `variant_id` instrument `exposure_id`?
    ///
    /// An exposure the allowlist does not mention admits nothing. That is only
    /// reachable when [`Self::require_covers`] was not consulted — the run calls it
    /// before the first read precisely so this case does not decide anything.
    pub fn admits(&self, exposure_id: &str, variant_id: &str) -> bool {
        self.by_exposure
            .get(exposure_id)
            .is_some_and(|variants| variants.contains(variant_id))
    }

    /// Refuse a panel the allowlist does not fully cover.
    ///
    /// Called before any read, so the operator learns the allowlist is stale from an
    /// error rather than from a run that quietly fit fewer pairs.
    pub fn require_covers(&self, exposure_ids: &[Arc<str>]) -> Result<(), CausalError> {
        let missing: Vec<&str> = exposure_ids
            .iter()
            .filter(|id| !self.by_exposure.contains_key(id.as_ref()))
            .map(|id| id.as_ref())
            .collect();
        if missing.is_empty() {
            return Ok(());
        }
        // Capped: at 15,000 exposures the whole list is not a message, and the count
        // is what says how stale the file is.
        const NAMED: usize = 10;
        let named = missing
            .iter()
            .take(NAMED)
            .copied()
            .collect::<Vec<_>>()
            .join(", ");
        let elided = missing.len().saturating_sub(NAMED);
        let suffix = if elided > 0 {
            format!(" and {elided} more")
        } else {
            String::new()
        };
        Err(Self::read_error(format!(
            "instrument allowlist '{}' covers {} of {} panel exposures; absent: {named}{suffix}. \
             Supply an entry for every exposure, or narrow the panel with --exposures",
            self.path,
            exposure_ids.len() - missing.len(),
            exposure_ids.len()
        )))
    }

    /// Distinct `(exposure, variant)` pairs.
    pub fn n_entries(&self) -> usize {
        self.n_entries
    }

    /// Exposures the file mentions, which may exceed the panel.
    pub fn n_exposures(&self) -> usize {
        self.by_exposure.len()
    }

    fn intern(
        interned: &mut HashMap<String, Arc<str>>,
        value: &str,
        validate: impl FnOnce(&str) -> Result<(), CausalError>,
    ) -> Result<Arc<str>, CausalError> {
        if let Some(existing) = interned.get(value) {
            return Ok(existing.clone());
        }
        validate(value)?;
        let id: Arc<str> = Arc::from(value);
        interned.insert(value.to_string(), id.clone());
        Ok(id)
    }

    /// A present, non-empty cell.
    ///
    /// Null and empty are one error rather than two: both name no trait and no
    /// variant, and a file with either is malformed in the same way.
    fn required_value<'b>(
        column: &'b StringColumn,
        row: usize,
        row_number: usize,
        name: &str,
        path: &str,
    ) -> Result<&'b str, CausalError> {
        if column.is_null(row) {
            return Err(Self::read_error(format!(
                "instrument allowlist '{path}' row {row_number}: column '{name}' is null"
            )));
        }
        let value = column.value(row);
        if value.trim().is_empty() {
            return Err(Self::read_error(format!(
                "instrument allowlist '{path}' row {row_number}: column '{name}' is empty"
            )));
        }
        Ok(value)
    }

    fn column_indices(schema: &Schema, path: &str) -> Result<(usize, usize), CausalError> {
        // Both missing names reported at once: a file with two wrong headers is one
        // fix, not two runs.
        let mut missing = Vec::new();
        let mut index_of = |name: &str| match schema.index_of(name) {
            Ok(index) => Some(index),
            Err(_) => {
                missing.push(name.to_string());
                None
            }
        };
        let exposure = index_of(EXPOSURE_ID_COLUMN);
        let variant = index_of(VARIANT_ID_COLUMN);
        match (exposure, variant) {
            (Some(exposure), Some(variant)) => Ok((exposure, variant)),
            _ => Err(Self::read_error(format!(
                "instrument allowlist '{path}' is missing column(s): {}. Expected \
                 {EXPOSURE_ID_COLUMN}, {VARIANT_ID_COLUMN}",
                missing.join(", ")
            ))),
        }
    }

    /// A string column in whichever layout the writer chose, wrapped in this reader's
    /// error.
    ///
    /// The layout is the *writer's* choice, not the data's — polars, which this
    /// analysis's user guide recommends for building an allowlist, emits `LargeUtf8` —
    /// so accepting only `Utf8` refused the file the docs told the reader to produce.
    /// See [`crate::parquet_columns`] for what stays strict.
    fn string_column(
        batch: &arrow::record_batch::RecordBatch,
        index: usize,
        name: &str,
        path: &str,
    ) -> Result<StringColumn, CausalError> {
        StringColumn::read(batch, index, name)
            .map_err(|detail| Self::read_error(format!("instrument allowlist '{path}': {detail}")))
    }

    /// The input being unavailable or malformed aborts the run rather than
    /// classifying one pair's result, which is why this is not an `Analysis` kind —
    /// the same reasoning as [`CausalError::TraitCorrelation`].
    fn read_error(detail: String) -> CausalError {
        CausalError::InstrumentAllowlist(detail)
    }
}

#[cfg(test)]
mod tests {
    /// Test-only budget (the 12b-12e allowance): every fixture path in
    /// this module is local, so the count is never consulted.
    use super::*;
    use std::fs;
    use std::sync::Arc as StdArc;

    use arrow::array::{Float64Builder, LargeStringBuilder, StringBuilder};
    use arrow::datatypes::DataType;
    use arrow::datatypes::{Field, Schema as ArrowSchema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use tempfile::TempDir;

    fn ids(values: &[&str]) -> Vec<Arc<str>> {
        values.iter().map(|v| Arc::from(*v)).collect()
    }

    /// The two required columns, both nullable so a test can write a null.
    fn write_entries(dir: &TempDir, rows: &[(Option<&str>, Option<&str>)]) -> String {
        let schema = StdArc::new(ArrowSchema::new(vec![
            Field::new(EXPOSURE_ID_COLUMN, DataType::Utf8, true),
            Field::new(VARIANT_ID_COLUMN, DataType::Utf8, true),
        ]));
        let mut exposures = StringBuilder::new();
        let mut variants = StringBuilder::new();
        for (exposure, variant) in rows {
            match exposure {
                Some(value) => exposures.append_value(value),
                None => exposures.append_null(),
            }
            match variant {
                Some(value) => variants.append_value(value),
                None => variants.append_null(),
            }
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                StdArc::new(exposures.finish()),
                StdArc::new(variants.finish()),
            ],
        )
        .expect("fixture batch");
        write_batch(dir, "allowlist.parquet", schema, batch)
    }

    fn ok_rows(dir: &TempDir, rows: &[(&str, &str)]) -> String {
        let owned: Vec<(Option<&str>, Option<&str>)> = rows
            .iter()
            .map(|(exposure, variant)| (Some(*exposure), Some(*variant)))
            .collect();
        write_entries(dir, &owned)
    }

    fn write_batch(
        dir: &TempDir,
        name: &str,
        schema: StdArc<ArrowSchema>,
        batch: RecordBatch,
    ) -> String {
        let path = dir.path().join(name);
        let file = fs::File::create(&path).expect("fixture file");
        let mut writer = ArrowWriter::try_new(file, schema, None).expect("fixture writer");
        writer.write(&batch).expect("fixture batch writes");
        writer.close().expect("fixture parquet closes");
        path.to_str().expect("utf8 path").to_string()
    }

    fn read_error_message(path: &str) -> String {
        match InstrumentAllowlist::read(path) {
            Ok(_) => panic!("expected the read to fail"),
            Err(err) => err.to_string(),
        }
    }

    #[test]
    fn an_entry_admits_its_own_variant_and_nothing_else() {
        let dir = TempDir::new().expect("temp dir");
        let path = ok_rows(
            &dir,
            &[
                ("bmi", "chr1:100:A:T"),
                ("bmi", "chr2:500:G:C"),
                ("ldl", "chr1:100:A:T"),
            ],
        );
        let allowlist = InstrumentAllowlist::read(&path).expect("read succeeds");

        assert!(allowlist.admits("bmi", "chr1:100:A:T"));
        assert!(allowlist.admits("bmi", "chr2:500:G:C"));
        assert!(allowlist.admits("ldl", "chr1:100:A:T"));
        // Per exposure, not a global variant set: the same variant instrumenting one
        // trait says nothing about another.
        assert!(!allowlist.admits("ldl", "chr2:500:G:C"));
        // An exposure the file never mentioned admits nothing.
        assert!(!allowlist.admits("sbp", "chr1:100:A:T"));
        assert_eq!(allowlist.n_entries(), 3);
        assert_eq!(allowlist.n_exposures(), 2);
    }

    /// Rule 6. A list assembled from several sources can name one entry twice, and
    /// fitting it twice is not a different analysis.
    #[test]
    fn a_repeated_entry_is_deduped_rather_than_refused() {
        let dir = TempDir::new().expect("temp dir");
        let path = ok_rows(
            &dir,
            &[
                ("bmi", "chr1:100:A:T"),
                ("bmi", "chr1:100:A:T"),
                ("bmi", "chr2:500:G:C"),
            ],
        );
        let allowlist = InstrumentAllowlist::read(&path).expect("read succeeds");

        assert_eq!(allowlist.n_entries(), 2, "the duplicate counts once");
        assert!(allowlist.admits("bmi", "chr1:100:A:T"));
    }

    /// Rule 1. Both missing names are reported together, because a file with two wrong
    /// headers is one fix rather than two runs.
    #[test]
    fn a_file_missing_both_columns_names_both() {
        let dir = TempDir::new().expect("temp dir");
        let schema = StdArc::new(ArrowSchema::new(vec![
            Field::new("trait", DataType::Utf8, true),
            Field::new("rsid", DataType::Utf8, true),
        ]));
        let mut a = StringBuilder::new();
        let mut b = StringBuilder::new();
        a.append_value("bmi");
        b.append_value("chr1:100:A:T");
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![StdArc::new(a.finish()), StdArc::new(b.finish())],
        )
        .expect("fixture batch");
        let path = write_batch(&dir, "wrong.parquet", schema, batch);

        let message = read_error_message(&path);
        assert!(message.contains(EXPOSURE_ID_COLUMN), "{message}");
        assert!(message.contains(VARIANT_ID_COLUMN), "{message}");
    }

    /// Rule 1 again, on type rather than presence: a numeric `variant_id` is not a
    /// variant id, and reading it as one would silently match nothing.
    #[test]
    fn a_wrongly_typed_column_is_refused() {
        let dir = TempDir::new().expect("temp dir");
        let schema = StdArc::new(ArrowSchema::new(vec![
            Field::new(EXPOSURE_ID_COLUMN, DataType::Utf8, true),
            Field::new(VARIANT_ID_COLUMN, DataType::Float64, true),
        ]));
        let mut exposures = StringBuilder::new();
        let mut variants = Float64Builder::new();
        exposures.append_value("bmi");
        variants.append_value(100.0);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                StdArc::new(exposures.finish()),
                StdArc::new(variants.finish()),
            ],
        )
        .expect("fixture batch");
        let path = write_batch(&dir, "typed.parquet", schema, batch);

        let message = read_error_message(&path);
        assert!(message.contains(VARIANT_ID_COLUMN), "{message}");
        assert!(message.contains("expected"), "{message}");
    }

    /// The layout polars writes by default. Refusing it would refuse the file produced
    /// by the tool the user guide's own recipe uses, which is a contract gap rather than
    /// a validation.
    #[test]
    fn a_large_utf8_file_reads_like_a_utf8_one() {
        let dir = TempDir::new().expect("temp dir");
        let schema = StdArc::new(ArrowSchema::new(vec![
            Field::new(EXPOSURE_ID_COLUMN, DataType::LargeUtf8, true),
            Field::new(VARIANT_ID_COLUMN, DataType::LargeUtf8, true),
        ]));
        let mut exposures = LargeStringBuilder::new();
        let mut variants = LargeStringBuilder::new();
        exposures.append_value("bmi");
        variants.append_value("chr1:100:A:T");
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                StdArc::new(exposures.finish()),
                StdArc::new(variants.finish()),
            ],
        )
        .expect("fixture batch");
        let path = write_batch(&dir, "large.parquet", schema, batch);

        let allowlist = InstrumentAllowlist::read(&path).expect("large utf8 is a string column");
        assert!(allowlist.admits("bmi", "chr1:100:A:T"));
    }

    /// Rule 2, both halves. The row number is the file's, so it can be used to find
    /// the row.
    #[test]
    fn a_null_or_empty_cell_is_refused_with_its_row_number() {
        let dir = TempDir::new().expect("temp dir");
        let null_path = write_entries(
            &dir,
            &[
                (Some("bmi"), Some("chr1:100:A:T")),
                (Some("bmi"), None),
                (Some("ldl"), Some("chr2:500:G:C")),
            ],
        );
        let message = read_error_message(&null_path);
        assert!(message.contains("row 1"), "{message}");
        assert!(message.contains("null"), "{message}");

        let empty_dir = TempDir::new().expect("temp dir");
        let empty_path = write_entries(
            &empty_dir,
            &[
                (Some("bmi"), Some("chr1:100:A:T")),
                (Some("   "), Some("chr2:500:G:C")),
            ],
        );
        let message = read_error_message(&empty_path);
        assert!(message.contains("row 1"), "{message}");
        assert!(message.contains("empty"), "{message}");
    }

    /// Rule 3. Delegated to the writer's own partition rule rather than restated, so
    /// an allowlist cannot name a trait the run could not write a directory for.
    #[test]
    fn an_exposure_id_the_writer_would_refuse_is_refused_here() {
        let dir = TempDir::new().expect("temp dir");
        let path = ok_rows(&dir, &[("Body mass index (BMI)", "chr1:100:A:T")]);

        let message = read_error_message(&path);
        assert!(
            message.contains("Body mass index (BMI)"),
            "the offending id is named: {message}"
        );
    }

    /// Rule 4. An RSID-keyed list is the realistic version of this mistake: it is what
    /// most public GWAS summary statistics are keyed by, and it can never match an
    /// empiroar tree.
    #[test]
    fn an_rsid_keyed_allowlist_is_refused_rather_than_matching_nothing() {
        let dir = TempDir::new().expect("temp dir");
        let path = ok_rows(&dir, &[("bmi", "rs12345")]);

        let message = read_error_message(&path);
        assert!(message.contains("rs12345"), "{message}");
        assert!(message.contains("chr:pos:ref:alt"), "{message}");
    }

    /// Rule 5. An empty file admits nothing for anyone, which is not a run anybody
    /// meant to ask for.
    #[test]
    fn an_empty_file_is_refused() {
        let dir = TempDir::new().expect("temp dir");
        let path = write_entries(&dir, &[]);

        let message = read_error_message(&path);
        assert!(message.contains("no rows"), "{message}");
    }

    /// A directory where a file belongs, which is the shape of a mistake that would
    /// otherwise surface as an opaque parquet error.
    #[test]
    fn a_trailing_slash_is_refused_as_a_directory() {
        let message = read_error_message("some/dir/");
        assert!(message.contains("names a directory"), "{message}");
    }

    /// Rule 7. The absent ids are named, and the covered/total counts say how stale
    /// the file is.
    #[test]
    fn a_panel_the_allowlist_does_not_cover_is_refused_and_the_gap_named() {
        let dir = TempDir::new().expect("temp dir");
        let path = ok_rows(&dir, &[("bmi", "chr1:100:A:T"), ("ldl", "chr2:500:G:C")]);
        let allowlist = InstrumentAllowlist::read(&path).expect("read succeeds");

        allowlist
            .require_covers(&ids(&["bmi", "ldl"]))
            .expect("a fully covered panel passes");

        let err = allowlist
            .require_covers(&ids(&["bmi", "ldl", "sbp"]))
            .expect_err("an uncovered panel is refused");
        let message = err.to_string();
        assert!(message.contains("sbp"), "{message}");
        assert!(message.contains("2 of 3"), "{message}");
    }

    /// The message stays a message at panel scale: the count carries the size and the
    /// names stop after ten.
    #[test]
    fn a_wholly_uncovered_panel_elides_the_names_but_keeps_the_count() {
        let dir = TempDir::new().expect("temp dir");
        let path = ok_rows(&dir, &[("bmi", "chr1:100:A:T")]);
        let allowlist = InstrumentAllowlist::read(&path).expect("read succeeds");

        let panel: Vec<Arc<str>> = (0..25)
            .map(|i| Arc::from(format!("t{i}").as_str()))
            .collect();
        let message = allowlist
            .require_covers(&panel)
            .expect_err("an uncovered panel is refused")
            .to_string();
        assert!(message.contains("0 of 25"), "{message}");
        assert!(message.contains("and 15 more"), "{message}");
    }

    /// The `chr`-prefix trap, as an executable statement: nothing in this module can
    /// catch it, because both spellings are valid variant ids. This test exists to pin
    /// that the mismatch is silent *here*, which is why the runner checks the match
    /// count instead.
    #[test]
    fn a_prefix_mismatch_reads_cleanly_and_admits_nothing() {
        let dir = TempDir::new().expect("temp dir");
        let path = ok_rows(&dir, &[("bmi", "chr1:100:A:T")]);
        let allowlist = InstrumentAllowlist::read(&path).expect("both spellings are valid ids");

        assert!(allowlist.admits("bmi", "chr1:100:A:T"));
        assert!(
            !allowlist.admits("bmi", "1:100:A:T"),
            "matching is string equality, so the unprefixed spelling is a different id"
        );
    }

    /// `from_entries` is the seam a producer without a file uses, so it must agree with
    /// the reader about what an entry is.
    #[test]
    fn entries_built_in_memory_behave_like_a_read_file() {
        let allowlist = InstrumentAllowlist::from_entries([
            ("bmi", "chr1:100:A:T"),
            ("bmi", "chr1:100:A:T"),
            ("ldl", "chr2:500:G:C"),
        ]);

        assert_eq!(allowlist.n_entries(), 2);
        assert_eq!(allowlist.n_exposures(), 2);
        assert!(allowlist.admits("bmi", "chr1:100:A:T"));
        assert!(!allowlist.admits("bmi", "chr2:500:G:C"));
    }
}
