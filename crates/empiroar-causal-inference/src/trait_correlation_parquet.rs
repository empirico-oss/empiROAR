//! A [`TraitCorrelationSource`] over a parquet file of pairwise correlations.
//!
//! # The format, and why it is long rather than wide
//!
//! Three columns — `trait_a`, `trait_b`, `correlation` — one row per unordered
//! pair. A wide matrix (one column per trait) is the obvious alternative and is
//! wrong at the scale that matters: at 15,000 traits it is a 15,001-column
//! parquet file, and the trait ids become *column names*, which puts them under
//! parquet's identifier rules rather than the partition charset they are already
//! checked against.
//!
//! Long form also matches what the producers emit. A bivariate LD-score
//! regression reports per-pair, and so does `pheno-assoc` — whose correlation
//! output [`TraitCorrelationSource`]'s own docs name as a plausible `P`.
//!
//! # Neither column is a role
//!
//! `P` is symmetric and no cell has an outcome in it, so the columns are `a`/`b`
//! rather than exposure/outcome or predictor/response. Each row fills **both**
//! `(a, b)` and `(b, a)`, so a file may carry one triangle or both. A file
//! carrying both with disagreeing values is rejected rather than resolved by
//! last-write-wins: which of the two a reader happened to see last is not a
//! basis for deciding which pairs get screened.
//!
//! # What an absent pair means
//!
//! Absent off-diagonal pairs read as **0.0** and an absent diagonal as 1.0. This
//! is load-bearing, because [`crate::screen`] declines a pair whose `|P|` falls
//! *below* a floor: an absent pair therefore reads as uncorrelated and is
//! declined. That is the safe direction — a pair whose correlation was never
//! measured is not screened *in* on the strength of a value nobody supplied — but
//! it does mean a **truncated** `P` silently shrinks the run rather than failing
//! it. So the count of pairs actually read is reported to the caller, which is
//! what makes a short file visible.
//!
//! # Validation is not re-implemented here
//!
//! Square, symmetric, unit-diagonal, and `|r| <= 1` are all checked by
//! [`TraitCorrelation::new`] through `validate_correlation_matrix`, and "every
//! trait the run needs is present in `P`" by [`TraitCorrelation::subset`]'s index
//! resolution. This module owns the file format and nothing else.

use std::collections::HashMap;
use std::sync::Arc;

use arrow::array::Array;
use arrow::datatypes::Schema;
use log::info;
use ndarray::Array2;

use empiroar_genotype_io::genetic_entity_repo::ParquetFileLoader;

use crate::error::CausalError;
use crate::network::{TraitCorrelation, TraitCorrelationSource};
use crate::parquet_columns::{float64_column, StringColumn};

/// The `a` side of a pair. Not a role — see the module docs.
pub const TRAIT_A_COLUMN: &str = "trait_a";
/// The `b` side of a pair.
pub const TRAIT_B_COLUMN: &str = "trait_b";
/// The correlation between the pair, in `[-1, 1]`.
pub const CORRELATION_COLUMN: &str = "correlation";

/// Reads `P` from a parquet file of `(trait_a, trait_b, correlation)` rows.
///
/// The file is read once, at construction: `correlation` is then answered from
/// memory for whatever trait order a caller asks for. Reading per call would put
/// a file read inside the per-run setup of every stage that consults `P`.
#[derive(Debug, Clone)]
pub struct ParquetTraitCorrelationSource {
    /// Both orientations of every pair read, so a lookup needs no ordering
    /// convention. Symmetry is established at read time.
    pairs: HashMap<(Arc<str>, Arc<str>), f64>,
    /// Distinct trait ids seen in the file, for the diagnostic a caller reports.
    n_traits_in_file: usize,
    path: String,
}

impl ParquetTraitCorrelationSource {
    /// Read the file and index its pairs.
    /// Read the trait-correlation parquet at `path` (local file or remote
    /// `scheme://bucket/...` path).
    ///
    /// A remote path consumes the process's accepted storage policy (see
    /// `empiroar_storage::configure_storage_policy`); a local path never
    /// consults the storage owner — the same contract
    /// [`InstrumentAllowlist::read`](crate::InstrumentAllowlist::read)
    /// carries.
    pub fn read(path: &str) -> Result<Self, CausalError> {
        // `ParquetFileLoader` is root-plus-relative, so the file is addressed as its
        // own parent plus its name. Splitting explicitly rather than passing the file
        // as the root with an empty relative path: the latter happens to work locally
        // (`join("")` is the directory itself) and leans on object-store prefix
        // behaviour remotely, which is not a property worth depending on.
        //
        // A bare `p.parquet` has no parent, and rejecting it would make the operator
        // type `./p.parquet` for a file in the working directory -- so the parent
        // defaults to `.` rather than erroring. Split on the last `/` rather than via
        // `std::path::Path` because a remote `gs://bucket/dir/p.parquet` is not a
        // filesystem path and `Path` would mangle the scheme's `//`.
        let (root, file_name) = match path.rsplit_once('/') {
            Some((parent, name)) if !name.is_empty() => (parent, name),
            // Trailing slash: a directory was given where a file is required.
            Some(_) => {
                return Err(Self::read_error(format!(
                    "trait correlation path '{path}' ends in '/', so it names a \
                     directory; supply the parquet file itself"
                )))
            }
            None => (".", path),
        };
        let loader = ParquetFileLoader::from_root_path(root).map_err(|e| {
            Self::read_error(format!(
                "failed to open trait correlations at '{path}': {e}"
            ))
        })?;
        let builder = loader.open_builder(file_name).map_err(|e| {
            Self::read_error(format!(
                "failed to read trait correlations at '{path}': {e}"
            ))
        })?;

        let schema = builder.schema().clone();
        let (a_index, b_index, r_index) = Self::column_indices(&schema, path)?;

        let reader = builder.build().map_err(|e| {
            Self::read_error(format!(
                "failed to read trait correlations at '{path}': {e}"
            ))
        })?;

        let mut pairs: HashMap<(Arc<str>, Arc<str>), f64> = HashMap::new();
        // Interned so K² pairs over K traits hold K id allocations, not 2K².
        let mut ids: HashMap<String, Arc<str>> = HashMap::new();

        for batch in reader {
            let batch = batch.map_err(|e| {
                Self::read_error(format!(
                    "failed to read trait correlations at '{path}': {e}"
                ))
            })?;
            let a = Self::string_column(&batch, a_index, TRAIT_A_COLUMN, path)?;
            let b = Self::string_column(&batch, b_index, TRAIT_B_COLUMN, path)?;
            let r = Self::float_column(&batch, r_index, CORRELATION_COLUMN, path)?;

            for row in 0..batch.num_rows() {
                if a.is_null(row) || b.is_null(row) || r.is_null(row) {
                    return Err(Self::read_error(format!(
                        "trait correlations at '{path}' have a null in row {row}; a pair with \
                         no correlation should be absent from the file rather than null, \
                         because absent reads as uncorrelated and null has no reading"
                    )));
                }
                let a_id = Self::intern(&mut ids, a.value(row));
                let b_id = Self::intern(&mut ids, b.value(row));
                let value = r.value(row);

                Self::insert_symmetric(&mut pairs, a_id, b_id, value, path)?;
            }
        }

        let n_traits_in_file = ids.len();
        info!(
            "read {} trait-correlation pairs over {n_traits_in_file} traits from {path}",
            pairs.len()
        );

        Ok(ParquetTraitCorrelationSource {
            pairs,
            n_traits_in_file,
            path: path.to_string(),
        })
    }

    /// Distinct traits the file mentioned. Compare against the panel size to spot
    /// a `P` that covers fewer traits than the run does — every missing pair reads
    /// as uncorrelated and is therefore declined by a screen.
    pub fn n_traits_in_file(&self) -> usize {
        self.n_traits_in_file
    }

    /// Pairs read, counting each unordered pair once per orientation present.
    pub fn n_pairs(&self) -> usize {
        self.pairs.len()
    }

    fn intern(ids: &mut HashMap<String, Arc<str>>, value: &str) -> Arc<str> {
        ids.entry(value.to_string())
            .or_insert_with(|| Arc::from(value))
            .clone()
    }

    /// Fill both orientations, refusing a contradiction.
    fn insert_symmetric(
        pairs: &mut HashMap<(Arc<str>, Arc<str>), f64>,
        a: Arc<str>,
        b: Arc<str>,
        value: f64,
        path: &str,
    ) -> Result<(), CausalError> {
        for (first, second) in [(a.clone(), b.clone()), (b, a)] {
            if let Some(&existing) = pairs.get(&(first.clone(), second.clone())) {
                // Exact inequality rather than a tolerance: two rows for one pair
                // should be the same number written twice, not two estimates.
                if existing != value {
                    return Err(Self::read_error(format!(
                        "trait correlations at '{path}' give ({first}, {second}) both \
                         {existing} and {value}; a symmetric matrix cannot hold two values \
                         for one pair, and picking whichever was read last would decide \
                         which pairs get screened by file order"
                    )));
                }
            }
            pairs.insert((first, second), value);
        }
        Ok(())
    }

    fn column_indices(schema: &Schema, path: &str) -> Result<(usize, usize, usize), CausalError> {
        // Every missing column named at once, matching how the sumstats reader
        // reports a projection gap: a file with two wrong names is one fix.
        let mut missing = Vec::new();
        let mut index_of = |name: &str| match schema.index_of(name) {
            Ok(index) => Some(index),
            Err(_) => {
                missing.push(name.to_string());
                None
            }
        };
        let a = index_of(TRAIT_A_COLUMN);
        let b = index_of(TRAIT_B_COLUMN);
        let r = index_of(CORRELATION_COLUMN);
        match (a, b, r) {
            (Some(a), Some(b), Some(r)) => Ok((a, b, r)),
            _ => Err(Self::read_error(format!(
                "trait correlations at '{path}' are missing column(s): {}. Expected \
                 {TRAIT_A_COLUMN}, {TRAIT_B_COLUMN}, {CORRELATION_COLUMN}",
                missing.join(", ")
            ))),
        }
    }

    /// A string column in whichever layout the writer chose, wrapped in this reader's
    /// error. `P` is a file somebody else wrote — most plausibly with polars, which
    /// emits `LargeUtf8` — so the layout is not this reader's to assume; see
    /// [`crate::parquet_columns`].
    fn string_column(
        batch: &arrow::record_batch::RecordBatch,
        index: usize,
        name: &str,
        path: &str,
    ) -> Result<StringColumn, CausalError> {
        StringColumn::read(batch, index, name)
            .map_err(|detail| Self::read_error(format!("trait correlations at '{path}': {detail}")))
    }

    fn float_column(
        batch: &arrow::record_batch::RecordBatch,
        index: usize,
        name: &str,
        path: &str,
    ) -> Result<arrow::array::Float64Array, CausalError> {
        float64_column(batch, index, name)
            .map_err(|detail| Self::read_error(format!("trait correlations at '{path}': {detail}")))
    }

    /// The input being unavailable or malformed aborts the run rather than
    /// classifying one pair's result, which is why this is not an `Analysis` kind —
    /// see [`CausalError::TraitCorrelation`].
    fn read_error(detail: String) -> CausalError {
        CausalError::TraitCorrelation(detail)
    }
}

impl TraitCorrelationSource for ParquetTraitCorrelationSource {
    /// Assemble `P` over `trait_ids`, in that order.
    ///
    /// The order is the caller's, because row `i` has to be the same trait the run
    /// calls index `i`. Absent pairs read as 0.0 and the diagonal as 1.0 — see the
    /// module docs for why that is the safe direction and what it costs.
    fn correlation(&self, trait_ids: &[Arc<str>]) -> Result<TraitCorrelation, CausalError> {
        let n = trait_ids.len();
        let mut p = Array2::zeros((n, n));
        for (i, a) in trait_ids.iter().enumerate() {
            p[[i, i]] = 1.0;
            for (j, b) in trait_ids.iter().enumerate().skip(i + 1) {
                let value = self
                    .pairs
                    .get(&(a.clone(), b.clone()))
                    .copied()
                    .unwrap_or(0.0);
                p[[i, j]] = value;
                p[[j, i]] = value;
            }
        }
        // `new` is what checks the result is a usable correlation matrix; this
        // module does not restate those rules.
        TraitCorrelation::new(trait_ids.to_vec(), p).map_err(|e| {
            Self::read_error(format!(
                "trait correlations from '{}' do not form a valid matrix over the run's \
                 traits: {e}",
                self.path
            ))
        })
    }
}

#[cfg(test)]
mod tests {
    /// Test-only budget (the 12b-12e allowance): every fixture path in
    /// this module is local, so the count is never consulted.
    use super::*;
    use std::fs;
    use std::sync::Arc as StdArc;

    use approx::assert_abs_diff_eq;
    use arrow::array::{Float64Builder, StringBuilder};
    use arrow::datatypes::DataType;
    use arrow::datatypes::{Field, Schema as ArrowSchema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use tempfile::TempDir;

    /// `set_current_dir` is process-wide, so the one test that uses it takes this
    /// rather than racing any future sibling that also does.
    static CWD_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

    fn ids(values: &[&str]) -> Vec<Arc<str>> {
        values.iter().map(|v| Arc::from(*v)).collect()
    }

    fn write_pairs(dir: &TempDir, rows: &[(&str, &str, f64)]) -> String {
        write_pairs_named(dir, "p.parquet", rows)
    }

    fn write_pairs_named(dir: &TempDir, name: &str, rows: &[(&str, &str, f64)]) -> String {
        let schema = StdArc::new(ArrowSchema::new(vec![
            Field::new(TRAIT_A_COLUMN, DataType::Utf8, true),
            Field::new(TRAIT_B_COLUMN, DataType::Utf8, true),
            Field::new(CORRELATION_COLUMN, DataType::Float64, true),
        ]));
        let mut a = StringBuilder::new();
        let mut b = StringBuilder::new();
        let mut r = Float64Builder::new();
        for (left, right, value) in rows {
            a.append_value(left);
            b.append_value(right);
            r.append_value(*value);
        }
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                StdArc::new(a.finish()),
                StdArc::new(b.finish()),
                StdArc::new(r.finish()),
            ],
        )
        .expect("fixture batch");

        let path = dir.path().join(name);
        let file = fs::File::create(&path).expect("fixture file");
        let mut writer = ArrowWriter::try_new(file, schema, None).expect("fixture writer");
        writer.write(&batch).expect("fixture batch writes");
        writer.close().expect("fixture parquet closes");
        path.to_str().expect("utf8 path").to_string()
    }

    /// The layout polars writes by default, which is what a caller most plausibly builds
    /// `P` with. Refusing it would refuse a file for its offset width rather than its
    /// contents — the same defect the instrument-allowlist reader was found to have when
    /// its documented recipe was run for real.
    #[test]
    fn a_large_utf8_file_reads_like_a_utf8_one() {
        let dir = TempDir::new().expect("temp dir");
        let schema = StdArc::new(ArrowSchema::new(vec![
            Field::new(TRAIT_A_COLUMN, DataType::LargeUtf8, true),
            Field::new(TRAIT_B_COLUMN, DataType::LargeUtf8, true),
            Field::new(CORRELATION_COLUMN, DataType::Float64, true),
        ]));
        let mut a = arrow::array::LargeStringBuilder::new();
        let mut b = arrow::array::LargeStringBuilder::new();
        let mut r = Float64Builder::new();
        a.append_value("bmi");
        b.append_value("ldl");
        r.append_value(0.3);
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                StdArc::new(a.finish()),
                StdArc::new(b.finish()),
                StdArc::new(r.finish()),
            ],
        )
        .expect("fixture batch");

        let path = dir.path().join("large.parquet");
        let file = fs::File::create(&path).expect("fixture file");
        let mut writer = ArrowWriter::try_new(file, schema, None).expect("fixture writer");
        writer.write(&batch).expect("fixture batch writes");
        writer.close().expect("fixture parquet closes");

        let source = ParquetTraitCorrelationSource::read(path.to_str().expect("utf8 path"))
            .expect("large utf8 is a string column");
        let p = source
            .correlation(&ids(&["bmi", "ldl"]))
            .expect("matrix assembles");
        assert_abs_diff_eq!(p.get(0, 1), 0.3, epsilon = 1e-12);
    }

    /// One triangle is enough: each row fills both orientations, so `P` comes back
    /// symmetric from a file that states each pair once.
    #[test]
    fn one_triangle_yields_a_symmetric_matrix() {
        let dir = TempDir::new().expect("temp dir");
        let path = write_pairs(&dir, &[("bmi", "ldl", 0.3), ("bmi", "sbp", -0.2)]);
        let source = ParquetTraitCorrelationSource::read(&path).expect("read succeeds");

        let p = source
            .correlation(&ids(&["bmi", "ldl", "sbp"]))
            .expect("matrix assembles");
        assert_abs_diff_eq!(p.get(0, 1), 0.3, epsilon = 1e-12);
        assert_abs_diff_eq!(p.get(1, 0), 0.3, epsilon = 1e-12);
        assert_abs_diff_eq!(p.get(0, 2), -0.2, epsilon = 1e-12);
        assert_abs_diff_eq!(p.get(2, 0), -0.2, epsilon = 1e-12);
        // Unstated pair reads as uncorrelated; diagonal as 1.
        assert_abs_diff_eq!(p.get(1, 2), 0.0, epsilon = 1e-12);
        for i in 0..3 {
            assert_abs_diff_eq!(p.get(i, i), 1.0, epsilon = 1e-12);
        }
    }

    /// The caller's order is the matrix's order, because row `i` has to be the
    /// trait the run calls index `i`.
    #[test]
    fn the_matrix_follows_the_requested_trait_order() {
        let dir = TempDir::new().expect("temp dir");
        let path = write_pairs(&dir, &[("bmi", "ldl", 0.3)]);
        let source = ParquetTraitCorrelationSource::read(&path).expect("read succeeds");

        let forward = source
            .correlation(&ids(&["bmi", "ldl"]))
            .expect("assembles");
        let reversed = source
            .correlation(&ids(&["ldl", "bmi"]))
            .expect("assembles");
        assert_eq!(forward.trait_ids(), &ids(&["bmi", "ldl"])[..]);
        assert_eq!(reversed.trait_ids(), &ids(&["ldl", "bmi"])[..]);
        // The value follows the pair, not the position.
        assert_abs_diff_eq!(forward.get(0, 1), 0.3, epsilon = 1e-12);
        assert_abs_diff_eq!(reversed.get(0, 1), 0.3, epsilon = 1e-12);
    }

    /// Both orientations present and agreeing is fine — a producer emitting the
    /// full square should not have to be told to emit a triangle.
    #[test]
    fn both_orientations_agreeing_are_accepted() {
        let dir = TempDir::new().expect("temp dir");
        let path = write_pairs(&dir, &[("bmi", "ldl", 0.3), ("ldl", "bmi", 0.3)]);
        let source = ParquetTraitCorrelationSource::read(&path).expect("read succeeds");
        let p = source
            .correlation(&ids(&["bmi", "ldl"]))
            .expect("assembles");
        assert_abs_diff_eq!(p.get(0, 1), 0.3, epsilon = 1e-12);
    }

    /// Two values for one pair is rejected rather than resolved: whichever row was
    /// read last is not a basis for deciding which pairs a screen declines.
    #[test]
    fn both_orientations_disagreeing_are_rejected() {
        let dir = TempDir::new().expect("temp dir");
        let path = write_pairs(&dir, &[("bmi", "ldl", 0.3), ("ldl", "bmi", 0.9)]);
        let err = ParquetTraitCorrelationSource::read(&path).expect_err("must reject");
        let rendered = err.to_string();
        assert!(rendered.contains("0.3"), "{rendered}");
        assert!(rendered.contains("0.9"), "{rendered}");
        assert!(
            matches!(err, CausalError::TraitCorrelation(_)),
            "a malformed input aborts the run rather than classifying a fit: {err:?}"
        );
    }

    /// Every missing column named at once, so a file with two wrong names is one
    /// fix rather than two rounds.
    #[test]
    fn missing_columns_are_all_named() {
        let dir = TempDir::new().expect("temp dir");
        let schema = StdArc::new(ArrowSchema::new(vec![Field::new(
            TRAIT_A_COLUMN,
            DataType::Utf8,
            true,
        )]));
        let mut a = StringBuilder::new();
        a.append_value("bmi");
        let batch = RecordBatch::try_new(schema.clone(), vec![StdArc::new(a.finish())])
            .expect("fixture batch");
        let path = dir.path().join("p.parquet");
        let file = fs::File::create(&path).expect("fixture file");
        let mut writer = ArrowWriter::try_new(file, schema, None).expect("writer");
        writer.write(&batch).expect("writes");
        writer.close().expect("closes");

        let err = ParquetTraitCorrelationSource::read(path.to_str().expect("utf8"))
            .expect_err("must reject");
        let rendered = err.to_string();
        assert!(rendered.contains(TRAIT_B_COLUMN), "{rendered}");
        assert!(rendered.contains(CORRELATION_COLUMN), "{rendered}");
    }

    /// A correlation outside `[-1, 1]` is caught, and by `TraitCorrelation::new`
    /// rather than by a rule restated here.
    #[test]
    fn an_out_of_range_correlation_is_refused_when_the_matrix_is_assembled() {
        let dir = TempDir::new().expect("temp dir");
        let path = write_pairs(&dir, &[("bmi", "ldl", 1.5)]);
        let source = ParquetTraitCorrelationSource::read(&path).expect("read succeeds");
        let err = source
            .correlation(&ids(&["bmi", "ldl"]))
            .expect_err("must reject");
        assert!(err.to_string().contains("1.5"), "{err}");
    }

    /// A trait absent from `P` is not an error: it reads as uncorrelated, which is
    /// the documented behaviour a screen then declines on. The counts are what make
    /// a short file visible to an operator.
    #[test]
    fn a_trait_absent_from_the_file_reads_as_uncorrelated_and_is_counted() {
        let dir = TempDir::new().expect("temp dir");
        let path = write_pairs(&dir, &[("bmi", "ldl", 0.4)]);
        let source = ParquetTraitCorrelationSource::read(&path).expect("read succeeds");
        assert_eq!(source.n_traits_in_file(), 2);
        // Both orientations of the one pair.
        assert_eq!(source.n_pairs(), 2);

        let p = source
            .correlation(&ids(&["bmi", "ldl", "never_measured"]))
            .expect("assembles");
        assert_abs_diff_eq!(p.get(0, 2), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(p.get(1, 2), 0.0, epsilon = 1e-12);
        assert_abs_diff_eq!(p.get(2, 2), 1.0, epsilon = 1e-12);
    }

    /// A null has no reading: absent means uncorrelated, so a producer that means
    /// "unmeasured" should omit the row rather than write a null into it.
    #[test]
    fn a_null_is_rejected_rather_than_read_as_zero() {
        let dir = TempDir::new().expect("temp dir");
        let schema = StdArc::new(ArrowSchema::new(vec![
            Field::new(TRAIT_A_COLUMN, DataType::Utf8, true),
            Field::new(TRAIT_B_COLUMN, DataType::Utf8, true),
            Field::new(CORRELATION_COLUMN, DataType::Float64, true),
        ]));
        let mut a = StringBuilder::new();
        let mut b = StringBuilder::new();
        let mut r = Float64Builder::new();
        a.append_value("bmi");
        b.append_value("ldl");
        r.append_null();
        let batch = RecordBatch::try_new(
            schema.clone(),
            vec![
                StdArc::new(a.finish()),
                StdArc::new(b.finish()),
                StdArc::new(r.finish()),
            ],
        )
        .expect("fixture batch");
        let path = dir.path().join("p.parquet");
        let file = fs::File::create(&path).expect("fixture file");
        let mut writer = ArrowWriter::try_new(file, schema, None).expect("writer");
        writer.write(&batch).expect("writes");
        writer.close().expect("closes");

        let err = ParquetTraitCorrelationSource::read(path.to_str().expect("utf8"))
            .expect_err("must reject");
        assert!(err.to_string().contains("null"), "{err}");
    }

    /// The reader addresses a file as parent-plus-name, so a sibling file in the
    /// same directory is not picked up.
    #[test]
    fn only_the_named_file_is_read() {
        let dir = TempDir::new().expect("temp dir");
        write_pairs_named(&dir, "other.parquet", &[("bmi", "sbp", 0.9)]);
        let path = write_pairs_named(&dir, "p.parquet", &[("bmi", "ldl", 0.4)]);

        let source = ParquetTraitCorrelationSource::read(&path).expect("read succeeds");
        assert_eq!(source.n_traits_in_file(), 2);
        let p = source
            .correlation(&ids(&["bmi", "ldl", "sbp"]))
            .expect("assembles");
        assert_abs_diff_eq!(p.get(0, 1), 0.4, epsilon = 1e-12);
        assert_abs_diff_eq!(p.get(0, 2), 0.0, epsilon = 1e-12);
    }

    /// A file in the working directory, named without `./`. Rejecting this would
    /// make an operator type `./p.parquet` for the obvious case.
    #[test]
    fn a_bare_filename_resolves_against_the_working_directory() {
        let dir = TempDir::new().expect("temp dir");
        write_pairs(&dir, &[("bmi", "ldl", 0.3)]);

        // Serialized against other tests via the guard below: `set_current_dir` is
        // process-wide, so two tests changing it concurrently would flake.
        let _guard = CWD_LOCK.lock().expect("cwd lock");
        let original = std::env::current_dir().expect("cwd");
        std::env::set_current_dir(dir.path()).expect("chdir");
        let read = ParquetTraitCorrelationSource::read("p.parquet");
        std::env::set_current_dir(original).expect("restore cwd");

        let source = read.expect("a bare filename is resolvable");
        assert_eq!(source.n_traits_in_file(), 2);
    }

    /// A directory where a file is required, which a trailing slash always means.
    #[test]
    fn a_path_ending_in_a_slash_is_refused_as_a_directory() {
        let err = ParquetTraitCorrelationSource::read("some/dir/").expect_err("must reject");
        let rendered = err.to_string();
        assert!(rendered.contains("names a directory"), "{rendered}");
    }
}
