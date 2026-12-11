//! File open, cohort leaf discovery, and projection setup for the GWAS parquet source.
//!
//! Discovery lists the root once and recovers `sample_set_id`, `phenotype_id`,
//! and `chrom` from the Hive path. Projection setup resolves a declared column
//! list against a file's Arrow schema, and row-group admission uses that
//! projection. Row decoding stays with the source.

use std::collections::{BTreeMap, HashMap};
use std::sync::Arc;

use arrow::datatypes::Schema;
use parquet::file::metadata::RowGroupMetaData;

use empiroar_genotype_io::genetic_entity_repo::ParquetFileLoader;
use empiroar_genotype_io::row_group_pruning;
use empiroar_storage::partition_encoding::{
    build_partition_segment, parse_partition_segment, PartitionValue,
};
use empiroar_storage::{partition_columns, StorageBackend};

use crate::columns::{gwas, ExpectedColumn};
use crate::error::SumstatError;
use crate::source::VariantFilter;

use super::LeafFile;

/// Partition values recovered from a leaf path.
pub(super) struct LeafPath {
    pub(super) sample_set_id: String,
    pub(super) phenotype_id: String,
    pub(super) chrom: String,
}

/// Every data leaf under one sample set, grouped by phenotype, from one listing.
pub(super) struct SampleSetLeaves {
    /// `BTreeMap` rather than `HashMap` so the discover-all panel order is sorted
    /// without a separate sort, and so it is stable across runs.
    pub(super) by_phenotype: BTreeMap<String, Vec<LeafFile>>,
    /// Whether the root contained *any* recognisable data leaf, for any sample set.
    ///
    /// Tracked during the one walk rather than recovered by a second listing: on a
    /// cloud store a list is an API round trip over the whole prefix, and the only
    /// thing the second one established was whether any leaf exists at all. It is
    /// what separates "wrong root" from "wrong trait".
    pub(super) any_partitions: bool,
}

/// Walk `root` once, keeping the data leaves belonging to `sample_set_id`.
///
/// The single leaf-walk both public constructors build from, so there is no second
/// definition of what counts as a leaf that could drift from this one.
pub(super) fn walk_leaves(
    root: &str,
    storage: &dyn StorageBackend,
    sample_set_id: &str,
) -> Result<SampleSetLeaves, SumstatError> {
    let objects = storage
        .list_all_objects_with_prefix(root)
        .map_err(|e| SumstatError::Io(format!("failed to list objects under '{root}': {e}")))?;

    let mut by_phenotype: BTreeMap<String, Vec<LeafFile>> = BTreeMap::new();
    // Interned across the whole panel, so K traits on the same chromosome share one
    // `Arc<str>` rather than one each, and every row they emit shares it in turn.
    let mut chrom_pool: HashMap<String, Arc<str>> = HashMap::new();
    let mut any_partitions = false;

    for relative in objects {
        if !relative.ends_with(".parquet") {
            continue;
        }
        let Some(parsed) = parse_leaf_path(&relative) else {
            continue;
        };
        any_partitions = true;
        if parsed.sample_set_id != sample_set_id {
            continue;
        }
        let chrom = chrom_pool
            .entry(parsed.chrom.clone())
            .or_insert_with(|| Arc::from(parsed.chrom.as_str()))
            .clone();
        by_phenotype
            .entry(parsed.phenotype_id)
            .or_default()
            .push(LeafFile {
                relative_path: relative,
                chrom,
            });
    }

    // Sorted so repeated reads return rows in a stable order. Nothing downstream
    // requires it, which is exactly why it is worth having: a reader whose order
    // drifts between runs makes a diff of two runs unreadable for reasons unrelated
    // to the analysis.
    for files in by_phenotype.values_mut() {
        files.sort_by(|a, b| a.relative_path.cmp(&b.relative_path));
    }

    Ok(SampleSetLeaves {
        by_phenotype,
        any_partitions,
    })
}

/// Refuse a trait id the results writer could never write, before any pair work.
///
/// Goes through the writer's own [`build_partition_segment`] rather than the laxer
/// `validate_partition_value` — see [`GwasParquetSumstatSource::discover`]'s docs
/// for why that distinction matters.
pub(super) fn validate_trait_id_is_partition_safe(trait_id: &str) -> Result<(), SumstatError> {
    build_partition_segment(partition_columns::OUTCOME_ID, trait_id).map_err(|e| {
        SumstatError::Io(format!(
            "trait id '{trait_id}' cannot be a partition value, so results for it could \
             never be written: {e}. Supply an explicit partition-safe trait id."
        ))
    })?;
    Ok(())
}

pub(crate) fn open_loader(root: &str) -> Result<ParquetFileLoader, SumstatError> {
    ParquetFileLoader::from_root_path(root)
        .map_err(|e| SumstatError::Io(format!("failed to open '{root}' for parquet reads: {e}")))
}

/// Parse `…/sample_set_id=X/phenotype_id=Y/chrom=Z/part.parquet`.
///
/// Returns `None` for any path that does not carry all three, which is how
/// sidecar directories (`metadata/`, `logs/`) and unrelated files are skipped
/// without naming them: a `metadata/gwas_run__*.jsonl` has no `chrom=` segment,
/// so it cannot be mistaken for data. Matching on the partition *structure*
/// rather than on a denylist of directory names means a new sidecar directory
/// does not need this function to learn about it.
pub(super) fn parse_leaf_path(relative: &str) -> Option<LeafPath> {
    let mut sample_set_id = None;
    let mut phenotype_id = None;
    let mut chrom = None;

    for segment in relative.split('/') {
        // Cheap reject before the validating parse: the vast majority of
        // segments are not `column=value` at all.
        if !segment.contains('=') {
            continue;
        }
        let Ok((column, value)) = parse_partition_segment(segment) else {
            continue;
        };
        // A null partition cannot identify a trait or a chromosome, so a leaf
        // carrying the sentinel is not a leaf this reader can attribute.
        let PartitionValue::Value(value) = value else {
            return None;
        };
        match column {
            partition_columns::SAMPLE_SET_ID => sample_set_id = Some(value.to_string()),
            partition_columns::PHENOTYPE_ID => phenotype_id = Some(value.to_string()),
            partition_columns::CHROM => chrom = Some(value.to_string()),
            _ => {}
        }
    }

    Some(LeafPath {
        sample_set_id: sample_set_id?,
        phenotype_id: phenotype_id?,
        chrom: chrom?,
    })
}

/// Resolve a projection to leaf column indices, reporting **every** missing
/// column rather than the first.
///
/// One run should tell an operator the whole gap: a schema drift that renames
/// three columns is one fix, not three rounds of "and now this one".
pub(crate) fn projection_indices(
    schema: &Schema,
    projection: &'static [ExpectedColumn],
    path: &str,
) -> Result<Vec<usize>, SumstatError> {
    crate::columns::resolve_columns(path, projection.iter().map(|column| column.name), |name| {
        schema.index_of(name).ok()
    })
}

/// File-leaf indices of the optional columns this file actually has.
///
/// Absence is the CPRA fallback, not an error, so a missing name is skipped.
/// Appended after the required indices, which is what keeps [`leaf_of`] stable.
pub(super) fn present_optional_indices(
    schema: &Schema,
    optional: &'static [ExpectedColumn],
) -> Vec<usize> {
    optional
        .iter()
        .filter_map(|column| schema.index_of(column.name).ok())
        .collect()
}

/// Which row groups could contain admitted rows, by their min/max statistics.
///
/// # Why only `position` and `p_value`
///
/// These are the two criteria parquet keeps a usable statistic for.
/// [`VariantFilter::ids`] is the criterion that narrows a load the most — a few
/// hundred variants out of a million — but there is no row-group statistic for
/// set membership, so it cannot skip anything. That asymmetry is why
/// [`VariantFilter::with_position_range`] exists.
///
/// # The safety rule
///
/// A group is skipped **only** on positive evidence that it cannot match.
/// Absent statistics, an unexpected statistic type, and absent min/max all fall
/// through to "read it" — because the cost of reading a group needlessly is
/// time, and the cost of skipping one wrongly is a silently missing instrument.
///
/// # Why `declaration` is a parameter
///
/// `projected[i]` is the file leaf index of `declaration[i]`, so resolving a column
/// to its statistics needs *this read's* declaration — not a fixed one. Hardcoding
/// [`gwas::LOAD_PROJECTION`] happened to work for a scan because
/// [`gwas::SCAN_PROJECTION`] is an ordered prefix of it, which is a coincidence of
/// the current constants rather than a property anything enforces: reorder
/// `LOAD_PROJECTION`, or add a column to `SCAN_PROJECTION`, and the pruning would
/// silently read a different column's min/max and skip groups on the wrong
/// evidence. That failure loses instruments with no error, which is the outcome
/// this whole function's safety rule exists to avoid — so the declaration is
/// threaded through rather than assumed.
pub(crate) fn admitted_row_groups(
    row_groups: &[RowGroupMetaData],
    projected: &[usize],
    declaration: &'static [ExpectedColumn],
    filter: &VariantFilter,
) -> Vec<usize> {
    let position_leaf = leaf_of(projected, declaration, gwas::POSITION);
    let p_value_leaf = leaf_of(projected, declaration, gwas::P_VALUE);
    admitted_row_groups_by_leaf(row_groups, position_leaf, p_value_leaf, filter)
}

/// Row-group pruning by the resolved file-leaf indices of the position and
/// p-value columns, shared by every parquet source.
///
/// The GWAS reader threads its projection's declaration through
/// [`admitted_row_groups`] and resolves the two leaves there; the column-mapped
/// clumping source knows the two file-leaf indices directly. Both converge on
/// [`row_group_pruning::admitted_row_groups`], which is where the safety rule
/// (skip a group only on positive evidence it cannot match; absent or unexpected
/// statistics fall through to "read it") now lives.
///
/// This function survives as the [`VariantFilter`]-shaped adapter onto it: the
/// filter is a sumstats type, so the shared helper takes the two criteria as
/// plain values. Conditional locus discovery in `empiroar-gwas` is the third
/// caller, and it cannot depend on this crate — see that module's doc for why
/// the shared home is `empiroar-genotype-io` rather than either reader's crate.
pub(crate) fn admitted_row_groups_by_leaf(
    row_groups: &[RowGroupMetaData],
    position_leaf: Option<usize>,
    p_value_leaf: Option<usize>,
    filter: &VariantFilter,
) -> Vec<usize> {
    row_group_pruning::admitted_row_groups(
        row_groups,
        position_leaf,
        p_value_leaf,
        filter.position_range(),
        filter.max_p_value(),
    )
}

/// The row-group column index for `name`, or `None` when this read did not
/// project it.
///
/// Row-group metadata is indexed by the **file's** leaf order, not by the
/// projection's, so the projected index list is what maps one to the other:
/// `projected[i]` is the file leaf index of `declaration[i]`.
pub(super) fn leaf_of(
    projected: &[usize],
    declaration: &[ExpectedColumn],
    name: &str,
) -> Option<usize> {
    let position = declaration.iter().position(|c| c.name == name)?;
    projected.get(position).copied()
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;
    use std::path::Path;

    use empiroar_storage::LocalStorageBackend;
    use tempfile::TempDir;

    use crate::parquet_source::GwasParquetSumstatSource;
    use crate::source::SumstatSource;

    use std::fs;
    use std::sync::Arc;

    use arrow::array::{ArrayRef, Float32Builder, Float64Builder, StringBuilder, UInt32Builder};
    use arrow::datatypes::{DataType, Field, Schema};
    use arrow::record_batch::RecordBatch;
    use parquet::arrow::ArrowWriter;
    use parquet::file::properties::WriterProperties;

    use crate::columns::gwas;
    use crate::error::SumstatError;

    /// One fixture row, mirroring the sixteen columns of
    /// [`gwas::LOAD_PROJECTION`].
    ///
    /// A struct with named fields rather than a tuple, for the reason
    /// `CountColumns` gives: eleven `u32`s in a row are silently transposable, and
    /// a fixture that transposed `n_alt_cases` with `n_ref_cases` would still
    /// produce a plausible cell SE and quietly assert the wrong number.
    #[derive(Debug, Clone)]
    pub(crate) struct FixtureRow {
        pub(crate) variant_id: Option<&'static str>,
        pub(crate) position: u32,
        /// `None` writes a null headline cell.
        pub(crate) p_value: Option<f64>,
        pub(crate) beta: Option<f32>,
        pub(crate) standard_error: Option<f32>,
        pub(crate) regression_type: &'static str,
        pub(crate) n_samples: u32,
        pub(crate) n_cases: u32,
        pub(crate) n_controls: u32,
        pub(crate) n_alt_alleles: u32,
        pub(crate) n_ref_alleles: u32,
        pub(crate) n_alt_cases: u32,
        pub(crate) n_alt_controls: u32,
        pub(crate) n_ref_cases: u32,
        pub(crate) n_ref_controls: u32,
        pub(crate) min_cell_count: u32,
        /// `None` means the file has no allele columns. `Some((effect, other))`
        /// writes them; a `None` inside the pair is a null cell.
        alleles: Option<(Option<&'static str>, Option<&'static str>)>,
    }

    impl FixtureRow {
        /// A usable quantitative row, for tests that vary one field.
        pub(crate) fn quantitative(variant_id: &'static str, position: u32) -> Self {
            FixtureRow {
                variant_id: Some(variant_id),
                position,
                p_value: Some(1e-10),
                beta: Some(0.25),
                standard_error: Some(0.05),
                regression_type: "LinearRegression",
                n_samples: 10_000,
                n_cases: 0,
                n_controls: 0,
                n_alt_alleles: 3_000,
                n_ref_alleles: 7_000,
                n_alt_cases: 0,
                n_alt_controls: 0,
                n_ref_cases: 0,
                n_ref_controls: 0,
                min_cell_count: 0,
                alleles: None,
            }
        }

        pub(crate) fn with_alleles(
            mut self,
            effect: Option<&'static str>,
            other: Option<&'static str>,
        ) -> Self {
            self.alleles = Some((effect, other));
            self
        }
    }

    /// The **physical** GWAS schema for the projected columns: the sixteen the
    /// reader asks for, and deliberately *not* `sample_set_id` / `phenotype_id` /
    /// `chrom`, which the real writer strips into the Hive path.
    ///
    /// Building the fixture without them is what makes every test here a
    /// regression against the `ld-clump` defect class — a reader that projected a
    /// partition column would fail on this fixture exactly as it fails on real
    /// output.
    ///
    /// Allele columns are appended only when a row carries them, so a fixture
    /// that omits them is an older file (or a subset that dropped them) and the
    /// reader must fall back to the id.
    fn fixture_schema(with_alleles: bool) -> Arc<Schema> {
        let mut fields = Vec::new();
        for column in gwas::LOAD_PROJECTION {
            // The reader drops a null id. The production column is non-nullable;
            // the fixture allows a null cell so that drop can be written.
            let nullable = column.nullable || column.name == gwas::GENETIC_ENTITY_ID;
            fields.push(Field::new(column.name, column.data_type.clone(), nullable));
        }
        if with_alleles {
            for column in gwas::ALLELE_PROJECTION {
                fields.push(Field::new(
                    column.name,
                    column.data_type.clone(),
                    column.nullable,
                ));
            }
        }
        Arc::new(Schema::new(fields))
    }

    fn fixture_batch(rows: &[FixtureRow]) -> RecordBatch {
        let mut variant_id = StringBuilder::new();
        let mut position = UInt32Builder::new();
        let mut p_value = Float64Builder::new();
        let mut beta = Float32Builder::new();
        let mut standard_error = Float32Builder::new();
        let mut regression_type = StringBuilder::new();
        let mut counts: Vec<UInt32Builder> = (0..10).map(|_| UInt32Builder::new()).collect();

        for row in rows {
            variant_id.append_option(row.variant_id);
            position.append_value(row.position);
            p_value.append_option(row.p_value);
            beta.append_option(row.beta);
            standard_error.append_option(row.standard_error);
            regression_type.append_value(row.regression_type);
            for (builder, value) in counts.iter_mut().zip([
                row.n_samples,
                row.n_cases,
                row.n_controls,
                row.n_alt_alleles,
                row.n_ref_alleles,
                row.n_alt_cases,
                row.n_alt_controls,
                row.n_ref_cases,
                row.n_ref_controls,
                row.min_cell_count,
            ]) {
                builder.append_value(value);
            }
        }

        let mut arrays: Vec<ArrayRef> = vec![
            Arc::new(variant_id.finish()),
            Arc::new(position.finish()),
            Arc::new(p_value.finish()),
            Arc::new(beta.finish()),
            Arc::new(standard_error.finish()),
            Arc::new(regression_type.finish()),
        ];
        for mut builder in counts {
            arrays.push(Arc::new(builder.finish()));
        }
        let with_alleles = rows.iter().any(|row| row.alleles.is_some());
        if with_alleles {
            let mut effect = StringBuilder::new();
            let mut other = StringBuilder::new();
            for row in rows {
                let (effect_allele, other_allele) = row.alleles.unwrap_or((None, None));
                effect.append_option(effect_allele);
                other.append_option(other_allele);
            }
            arrays.push(Arc::new(effect.finish()));
            arrays.push(Arc::new(other.finish()));
        }
        RecordBatch::try_new(fixture_schema(with_alleles), arrays)
            .expect("fixture batch matches its schema")
    }

    /// Write one leaf file at
    /// `<root>/sample_set_id=…/phenotype_id=…/chrom=…/<name>.parquet`.
    pub(crate) fn write_leaf(
        root: &Path,
        sample_set_id: &str,
        phenotype_id: &str,
        chrom: &str,
        name: &str,
        rows: &[FixtureRow],
        max_row_group_size: usize,
    ) {
        let dir = root
            .join(format!("sample_set_id={sample_set_id}"))
            .join(format!("phenotype_id={phenotype_id}"))
            .join(format!("chrom={chrom}"));
        fs::create_dir_all(&dir).expect("fixture directory");
        let file = fs::File::create(dir.join(format!("{name}.parquet"))).expect("fixture file");
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(max_row_group_size))
            .build();
        let schema = fixture_schema(rows.iter().any(|row| row.alleles.is_some()));
        let mut writer =
            ArrowWriter::try_new(file, schema, Some(properties)).expect("fixture parquet writer");
        writer
            .write(&fixture_batch(rows))
            .expect("fixture batch writes");
        writer.close().expect("fixture parquet closes");
    }

    /// A one-file tree with the supplied rows on chromosome 1.
    pub(crate) fn tree(rows: &[FixtureRow]) -> TempDir {
        let dir = TempDir::new().expect("temp dir");
        write_leaf(dir.path(), "all", "bmi", "1", "part-0", rows, 1024);
        dir
    }

    /// Twenty rows at positions 100, 110, … 290, written as **four row groups of
    /// five** — so groups cover 100-140, 150-190, 200-240, 250-290 and a window
    /// can fall inside one group, span two, or miss all four.
    pub(crate) fn ascending_position_tree() -> TempDir {
        let rows: Vec<FixtureRow> = (0..20)
            .map(|i| FixtureRow::quantitative("1:0:A:G", 100 + i * 10))
            .collect();
        let dir = TempDir::new().expect("temp dir");
        write_leaf(dir.path(), "all", "bmi", "1", "part-0", &rows, 5);
        dir
    }

    /// The same shape with ascending p-values (`1e-20` … `1e-1`), so whole row
    /// groups fall on one side of a significance threshold.
    pub(crate) fn ascending_p_value_tree() -> TempDir {
        let rows: Vec<FixtureRow> = (0..20)
            .map(|i| {
                let mut row = FixtureRow::quantitative("1:0:A:G", 100 + i * 10);
                row.p_value = Some(10f64.powi(-(20 - i as i32)));
                row
            })
            .collect();
        let dir = TempDir::new().expect("temp dir");
        write_leaf(dir.path(), "all", "bmi", "1", "part-0", &rows, 5);
        dir
    }

    /// [`ascending_position_tree`] written with statistics **disabled**, which is
    /// what a reader must tolerate by reading every group rather than skipping on
    /// absent evidence.
    pub(crate) fn ascending_position_tree_without_statistics() -> TempDir {
        let rows: Vec<FixtureRow> = (0..20)
            .map(|i| FixtureRow::quantitative("1:0:A:G", 100 + i * 10))
            .collect();
        let dir = TempDir::new().expect("temp dir");
        let leaf = dir
            .path()
            .join("sample_set_id=all")
            .join("phenotype_id=bmi")
            .join("chrom=1");
        fs::create_dir_all(&leaf).expect("fixture directory");
        let file = fs::File::create(leaf.join("part-0.parquet")).expect("fixture file");
        let properties = WriterProperties::builder()
            .set_max_row_group_row_count(Some(5))
            .set_statistics_enabled(parquet::file::properties::EnabledStatistics::None)
            .build();
        let schema = fixture_schema(rows.iter().any(|row| row.alleles.is_some()));
        let mut writer =
            ArrowWriter::try_new(file, schema, Some(properties)).expect("fixture parquet writer");
        writer.write(&fixture_batch(&rows)).expect("batch writes");
        writer.close().expect("parquet closes");
        dir
    }

    pub(crate) fn source(dir: &TempDir) -> GwasParquetSumstatSource {
        GwasParquetSumstatSource::discover(
            dir.path().to_str().expect("utf8 path"),
            &LocalStorageBackend,
            "all",
            "bmi",
            None,
        )
        .expect("discovery succeeds")
    }

    #[test]
    fn discovery_finds_the_leaf_and_takes_its_trait_id_from_the_phenotype() {
        let dir = tree(&[FixtureRow::quantitative("1:100:A:G", 100)]);
        let source = source(&dir);
        assert_eq!(source.trait_id(), "bmi");
        assert_eq!(source.n_files(), 1);
    }

    /// A trait id becomes a Hive partition value, so one the writer would refuse
    /// has to fail at construction — not after K² pairs have been fitted.
    #[test]
    fn a_trait_id_that_cannot_be_a_partition_value_is_rejected_at_construction() {
        let dir = tree(&[FixtureRow::quantitative("1:100:A:G", 100)]);
        let err = GwasParquetSumstatSource::discover(
            dir.path().to_str().expect("utf8 path"),
            &LocalStorageBackend,
            "all",
            "bmi",
            Some("Body mass index (BMI)"),
        )
        .expect_err("must reject");
        let rendered = err.to_string();
        assert!(rendered.contains("Body mass index (BMI)"), "{rendered}");
        assert!(rendered.contains("partition value"), "{rendered}");
    }

    /// An explicit partition-safe id is what a caller supplies *instead*, and it
    /// becomes the source's trait id.
    #[test]
    fn an_explicit_trait_id_overrides_the_phenotype_id() {
        let dir = tree(&[FixtureRow::quantitative("1:100:A:G", 100)]);
        let source = GwasParquetSumstatSource::discover(
            dir.path().to_str().expect("utf8 path"),
            &LocalStorageBackend,
            "all",
            "bmi",
            Some("body_mass_index"),
        )
        .expect("discovery succeeds");
        assert_eq!(source.trait_id(), "body_mass_index");
    }

    /// A wrong root and a wrong phenotype are different mistakes with different
    /// fixes, so they must not report the same error.
    #[test]
    fn a_wrong_root_and_a_wrong_phenotype_are_reported_differently() {
        let empty = TempDir::new().expect("temp dir");
        let err = GwasParquetSumstatSource::discover(
            empty.path().to_str().expect("utf8 path"),
            &LocalStorageBackend,
            "all",
            "bmi",
            None,
        )
        .expect_err("must reject");
        assert!(
            matches!(err, SumstatError::NoPartitionsFound { .. }),
            "{err:?}"
        );

        let populated = tree(&[FixtureRow::quantitative("1:100:A:G", 100)]);
        let err = GwasParquetSumstatSource::discover(
            populated.path().to_str().expect("utf8 path"),
            &LocalStorageBackend,
            "all",
            "not_a_phenotype",
            None,
        )
        .expect_err("must reject");
        assert!(matches!(err, SumstatError::TraitNotFound { .. }), "{err:?}");
    }

    /// A tree carrying several phenotypes under one sample set, plus one under a
    /// different sample set that no panel for `"all"` may pick up.
    fn panel_tree() -> TempDir {
        let dir = TempDir::new().expect("temp dir");
        let rows = [FixtureRow::quantitative("1:100:A:G", 100)];
        // Written out of alphabetical order so a sorted panel is a real assertion
        // rather than an accident of insertion order.
        for phenotype in ["ldl", "bmi", "sbp"] {
            write_leaf(dir.path(), "all", phenotype, "1", "part-0", &rows, 1024);
            write_leaf(dir.path(), "all", phenotype, "2", "part-0", &rows, 1024);
        }
        write_leaf(dir.path(), "other_set", "bmi", "1", "part-0", &rows, 1024);
        dir
    }

    /// Wraps a backend and counts prefix listings, so "one listing for the whole
    /// panel" is executable rather than asserted in prose.
    ///
    /// Every other method delegates untouched: the point of the double is the
    /// count, not substituted behaviour, so the panel it discovers has to be the
    /// one the real backend would have produced.
    struct CountingBackend {
        inner: LocalStorageBackend,
        listings: std::sync::atomic::AtomicUsize,
    }

    impl CountingBackend {
        fn new() -> Self {
            CountingBackend {
                inner: LocalStorageBackend,
                listings: std::sync::atomic::AtomicUsize::new(0),
            }
        }

        fn listings(&self) -> usize {
            self.listings.load(std::sync::atomic::Ordering::SeqCst)
        }
    }

    impl StorageBackend for CountingBackend {
        fn list_all_objects_with_prefix(
            &self,
            prefix: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.listings
                .fetch_add(1, std::sync::atomic::Ordering::SeqCst);
            self.inner.list_all_objects_with_prefix(prefix)
        }

        fn exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.exists(path)
        }
        fn list_directory(
            &self,
            path: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.list_directory(path)
        }
        fn is_directory(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.is_directory(path)
        }
        fn create_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.create_dir_all(path)
        }
        fn remove_dir_all(
            &self,
            path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_dir_all(path)
        }
        fn remove_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.remove_file(path)
        }
        fn supports_exact_file_removal(&self) -> bool {
            self.inner.supports_exact_file_removal()
        }
        fn write_file(
            &self,
            path: &str,
            data: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.write_file(path, data)
        }
        fn read_file(
            &self,
            path: &str,
        ) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.read_file(path)
        }
        fn copy_file_to_local(
            &self,
            source: &str,
            destination: &Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            self.inner.copy_file_to_local(source, destination)
        }
        fn file_exists(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.file_exists(path)
        }
        fn has_parquet_files(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            self.inner.has_parquet_files(path)
        }
        fn join_path(&self, base: &str, component: &str) -> String {
            self.inner.join_path(base, component)
        }
    }

    /// The reason `discover_panel` exists. A loop over `discover` costs one full
    /// listing of the whole GWAS root per trait, which on an object store is one
    /// API sweep of the entire prefix per trait — paid before any analysis starts
    /// and growing with the panel.
    #[test]
    fn a_panel_costs_one_listing_and_a_loop_over_discover_costs_one_each() {
        let dir = panel_tree();
        let root = dir.path().to_str().expect("utf8 path");

        let batched = CountingBackend::new();
        let panel = GwasParquetSumstatSource::discover_panel(root, &batched, "all", None)
            .expect("panel discovery succeeds");
        assert_eq!(panel.len(), 3);
        assert_eq!(
            batched.listings(),
            1,
            "the whole panel must come from a single listing"
        );

        let looped = CountingBackend::new();
        for phenotype in ["bmi", "ldl", "sbp"] {
            GwasParquetSumstatSource::discover(root, &looped, "all", phenotype, None)
                .expect("discovery succeeds");
        }
        assert_eq!(
            looped.listings(),
            3,
            "this is the cost the panel constructor exists to avoid"
        );
    }

    /// The batch constructor must resolve the same files as the per-trait one —
    /// otherwise it is a second, divergent definition of what a leaf is.
    #[test]
    fn a_panel_resolves_the_same_files_as_discover_per_trait() {
        let dir = panel_tree();
        let root = dir.path().to_str().expect("utf8 path");

        let panel =
            GwasParquetSumstatSource::discover_panel(root, &LocalStorageBackend, "all", None)
                .expect("panel discovery succeeds");

        for source in &panel {
            let individual = GwasParquetSumstatSource::discover(
                root,
                &LocalStorageBackend,
                "all",
                source.trait_id(),
                None,
            )
            .expect("discovery succeeds");
            assert_eq!(source.n_files(), individual.n_files());
            let panel_paths: Vec<&str> = source
                .files
                .iter()
                .map(|f| f.relative_path.as_str())
                .collect();
            let individual_paths: Vec<&str> = individual
                .files
                .iter()
                .map(|f| f.relative_path.as_str())
                .collect();
            assert_eq!(panel_paths, individual_paths, "{}", source.trait_id());
        }
    }

    /// Discover-all takes every phenotype under the requested sample set — and
    /// only that sample set — in sorted order, so two runs over one tree agree on
    /// which trait is index `i`.
    #[test]
    fn discover_all_takes_every_phenotype_of_one_sample_set_in_sorted_order() {
        let dir = panel_tree();
        let panel = GwasParquetSumstatSource::discover_panel(
            dir.path().to_str().expect("utf8 path"),
            &LocalStorageBackend,
            "all",
            None,
        )
        .expect("panel discovery succeeds");

        let ids: Vec<&str> = panel.iter().map(|s| s.trait_id()).collect();
        assert_eq!(ids, vec!["bmi", "ldl", "sbp"]);
        // Two chromosomes each, and nothing from `other_set`.
        assert!(panel.iter().all(|s| s.n_files() == 2), "{panel:?}");
    }

    /// An explicit selection fixes the order, because the caller's index `i` is
    /// what a trait-correlation matrix's row `i` has to line up with.
    #[test]
    fn an_explicit_selection_preserves_the_callers_order() {
        let dir = panel_tree();
        let selection = vec!["sbp".to_string(), "bmi".to_string()];
        let panel = GwasParquetSumstatSource::discover_panel(
            dir.path().to_str().expect("utf8 path"),
            &LocalStorageBackend,
            "all",
            Some(&selection),
        )
        .expect("panel discovery succeeds");

        let ids: Vec<&str> = panel.iter().map(|s| s.trait_id()).collect();
        assert_eq!(ids, vec!["sbp", "bmi"]);
    }

    /// Every absent trait is named in one error, not the first one found: an
    /// operator correcting a long trait list wants the whole set in one run.
    #[test]
    fn a_panel_names_every_missing_trait_at_once() {
        let dir = panel_tree();
        let selection = vec![
            "bmi".to_string(),
            "not_a_trait".to_string(),
            "also_missing".to_string(),
        ];
        let err = GwasParquetSumstatSource::discover_panel(
            dir.path().to_str().expect("utf8 path"),
            &LocalStorageBackend,
            "all",
            Some(&selection),
        )
        .expect_err("must reject");

        match &err {
            SumstatError::TraitsNotFound { trait_ids, .. } => {
                assert_eq!(trait_ids, &["not_a_trait", "also_missing"]);
            }
            other => panic!("expected TraitsNotFound, got {other:?}"),
        }
        let rendered = err.to_string();
        assert!(rendered.contains("not_a_trait"), "{rendered}");
        assert!(rendered.contains("also_missing"), "{rendered}");
    }

    /// Why `discover_panel` needs no partition-safety check on the ids it
    /// discovers, and what happens instead.
    ///
    /// `parse_leaf_path` only yields a value that passed `validate_partition_value`
    /// and is not the null sentinel — exactly `build_partition_segment`'s
    /// acceptance condition — so a discovered phenotype id is partition-safe by
    /// construction and a check would be unreachable. A directory name the charset
    /// rejects is not a leaf at all, so the trait is *absent* rather than reported,
    /// and an explicit selection naming it gets `TraitsNotFound`.
    ///
    /// This is not a tree empiroar's own GWAS writer can produce — it validates
    /// through the same builder — which is why absence is an acceptable outcome
    /// rather than something needing its own error.
    #[test]
    fn a_phenotype_directory_the_charset_rejects_is_not_a_leaf_at_all() {
        assert!(
            parse_leaf_path(
                "sample_set_id=all/phenotype_id=Body mass index (BMI)/chrom=1/part-0.parquet"
            )
            .is_none(),
            "a value outside the partition charset must not parse as a leaf"
        );

        let dir = TempDir::new().expect("temp dir");
        let rows = [FixtureRow::quantitative("1:100:A:G", 100)];
        write_leaf(
            dir.path(),
            "all",
            "Body mass index (BMI)",
            "1",
            "part-0",
            &rows,
            1024,
        );
        write_leaf(dir.path(), "all", "bmi", "1", "part-0", &rows, 1024);
        let root = dir.path().to_str().expect("utf8 path");

        // Discover-all sees only the readable one.
        let panel =
            GwasParquetSumstatSource::discover_panel(root, &LocalStorageBackend, "all", None)
                .expect("panel discovery succeeds");
        let ids: Vec<&str> = panel.iter().map(|s| s.trait_id()).collect();
        assert_eq!(ids, vec!["bmi"]);

        // Naming it explicitly reports it missing rather than silently succeeding.
        let selection = vec!["Body mass index (BMI)".to_string()];
        let err = GwasParquetSumstatSource::discover_panel(
            root,
            &LocalStorageBackend,
            "all",
            Some(&selection),
        )
        .expect_err("must reject");
        assert!(
            matches!(err, SumstatError::TraitsNotFound { .. }),
            "{err:?}"
        );
    }

    /// A wrong root stays distinguishable from a wrong trait in the panel form
    /// too, and an explicitly empty selection is refused rather than producing a
    /// run that fits nothing and reports success.
    #[test]
    fn a_panel_rejects_an_empty_root_and_an_empty_selection() {
        let empty = TempDir::new().expect("temp dir");
        let err = GwasParquetSumstatSource::discover_panel(
            empty.path().to_str().expect("utf8 path"),
            &LocalStorageBackend,
            "all",
            None,
        )
        .expect_err("must reject");
        assert!(
            matches!(err, SumstatError::NoPartitionsFound { .. }),
            "{err:?}"
        );

        let dir = panel_tree();
        let err = GwasParquetSumstatSource::discover_panel(
            dir.path().to_str().expect("utf8 path"),
            &LocalStorageBackend,
            "all",
            Some(&[]),
        )
        .expect_err("must reject");
        assert!(matches!(err, SumstatError::TraitNotFound { .. }), "{err:?}");
    }

    /// Sidecar directories are skipped by partition *structure*, not by a denylist
    /// of names, so a `metadata/` sidecar cannot be mistaken for data and a new
    /// sidecar directory needs no change here.
    #[test]
    fn sidecar_paths_without_partition_segments_are_ignored() {
        assert!(parse_leaf_path("metadata/gwas_run__abc.jsonl").is_none());
        assert!(parse_leaf_path("logs/run.log").is_none());
        // Present but incomplete: no `chrom=`.
        assert!(parse_leaf_path("sample_set_id=all/phenotype_id=bmi/part-0.parquet").is_none());

        let parsed = parse_leaf_path("sample_set_id=all/phenotype_id=bmi/chrom=1/part-0.parquet")
            .expect("a complete leaf parses");
        assert_eq!(parsed.sample_set_id, "all");
        assert_eq!(parsed.phenotype_id, "bmi");
        assert_eq!(parsed.chrom, "1");
    }

    /// The pruning columns resolve against **this read's** declaration, not a fixed
    /// one.
    ///
    /// `projected[i]` is the file leaf index of `declaration[i]`, so a resolution that
    /// assumed `LOAD_PROJECTION` was right for a scan only by coincidence: the scan
    /// projection is an ordered prefix of the load's first three columns. Reorder
    /// either constant and the pruning would read a *different* column's min/max and
    /// skip groups on the wrong evidence — losing instruments with no error, which is
    /// the outcome the pruning's safety rule exists to prevent.
    ///
    /// A deliberately reordered declaration pins the property
    /// [`admitted_row_groups`] now relies on: resolution follows the declaration it
    /// is handed. What this test does *not* do by itself is catch a caller passing
    /// the wrong declaration — the scan-path equivalence test above is the net for
    /// that, since it reads through `SCAN_PROJECTION` and would disagree with a full
    /// read the moment resolution landed on another column.
    #[test]
    fn pruning_columns_resolve_against_the_reads_own_declaration() {
        // File leaves 0, 1, 2 are id, position, p_value — the real layout.
        let reordered = vec![
            gwas::SCAN_PROJECTION[2].clone(), // p_value declared first
            gwas::SCAN_PROJECTION[1].clone(), // position second
            gwas::SCAN_PROJECTION[0].clone(), // id third
        ];
        // A reader asking in that order gets those file leaves in that order.
        let projected = vec![2, 1, 0];

        assert_eq!(
            leaf_of(&projected, &reordered, gwas::P_VALUE),
            Some(2),
            "p_value is declared first, so it resolves to the leaf the projection put first"
        );
        assert_eq!(leaf_of(&projected, &reordered, gwas::POSITION), Some(1));

        // And the two real projections both resolve to the file's own leaf indices.
        for declaration in [gwas::LOAD_PROJECTION, gwas::SCAN_PROJECTION] {
            let straight: Vec<usize> = (0..declaration.len()).collect();
            assert_eq!(
                leaf_of(&straight, declaration, gwas::POSITION),
                Some(1),
                "position is the second column of both projections"
            );
            assert_eq!(leaf_of(&straight, declaration, gwas::P_VALUE), Some(2));
        }

        // A column this read did not project has no statistics to consult.
        assert_eq!(leaf_of(&[0, 1, 2], gwas::SCAN_PROJECTION, gwas::BETA), None);
    }

    /// A projection that resolves against nothing must name **every** missing
    /// column, so one run reports the whole gap rather than one round per column.
    #[test]
    fn a_missing_projection_column_names_all_of_them() {
        let schema = Schema::new(vec![Field::new(
            gwas::GENETIC_ENTITY_ID,
            DataType::Utf8,
            false,
        )]);
        let err = projection_indices(&schema, gwas::SCAN_PROJECTION, "a/b.parquet")
            .expect_err("must reject");
        match err {
            SumstatError::MissingColumns { ref missing, .. } => {
                assert_eq!(missing, &vec![gwas::POSITION, gwas::P_VALUE]);
                assert!(err.to_string().contains("--output-schema"), "{err}");
            }
            other => panic!("expected MissingColumns, got {other:?}"),
        }
    }
}
