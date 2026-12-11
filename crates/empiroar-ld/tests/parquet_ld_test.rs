use croaring::Bitmap;
use empiroar_core::genotype_orientation::VariantOrientation;
use std::collections::HashMap;
use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use tempfile::TempDir;

use arrow::array::{
    BinaryBuilder, BooleanBuilder, Float64Array, StringArray, StringBuilder, UInt32Array,
};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::arrow_writer::ArrowWriter;

use empiroar_core::genetic_entity_type::GeneticEntityType;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::roaring_bit_counts::LdSign;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, BlockPlanRequest, GenericResult, GeneticEntityIterator, GenotypeRepository,
    ParquetGenotypeRepository,
};
use empiroar_genotype_io::genotype_call_serialization::{
    GenotypeSerializer, PortableGenotypeSerializer,
};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_ld::ld_prune::{DenseFastPath, PackMode, R2BoundSkip};
use empiroar_ld::packed_dense::{
    calculate_ld_metrics_dense, calculate_ld_metrics_signed_dense, calculate_r2_dense,
    pack_bitmaps, PackedPlanes, DENSE_PACK_THRESHOLD,
};
use empiroar_storage::WriteMode;

use empiroar_ld::parquet_ld::{
    calculate_ld, calculate_ld_from_parquet, extract_position, make_ld_schema, IndexPairing,
    IndexTargets, LDConfig, LdMetrics, LdReportSummary,
};

/// Serializes every test in this binary that mutates the process-global
/// `EMPIROAR_ICLD_TRANCHE_VARIANTS` override.
///
/// The variable is read inside the engine (`inter_chrom::resolve_tranche_variants`)
/// at the start of each run, so two tests setting it concurrently would each
/// observe the other's value. It is declared at module scope rather than inside
/// one test function so that *every* env-mutating test in this harness shares
/// the same lock — a per-function lock only serializes that function against
/// itself. A test added under `parquet_ld_test/` that sets
/// `EMPIROAR_ICLD_TRANCHE_VARIANTS` must take this lock.
static ICLD_TRANCHE_ENV_LOCK: std::sync::Mutex<()> = std::sync::Mutex::new(());

/// Compact variant description used by the integration fixtures. Holds
/// arbitrary hets / alt_homs / missings index sets so each test can hand
/// the writer exactly the bitmaps its math derives.
struct VariantSpec {
    id: String,
    pos: u32,
    hets: Vec<u32>,
    alt_homs: Vec<u32>,
    missings: Vec<u32>,
}

impl VariantSpec {
    fn new(
        id: &str,
        pos: u32,
        hets: impl IntoIterator<Item = u32>,
        alt_homs: impl IntoIterator<Item = u32>,
        missings: impl IntoIterator<Item = u32>,
    ) -> Self {
        Self {
            id: id.to_string(),
            pos,
            hets: hets.into_iter().collect(),
            alt_homs: alt_homs.into_iter().collect(),
            missings: missings.into_iter().collect(),
        }
    }
}

fn bitmap_from(samples: &[u32]) -> Bitmap {
    let mut bm = Bitmap::new();
    for &s in samples {
        bm.add(s);
    }
    bm
}

/// Write a parquet file containing the given variants. The schema matches
/// `process_batch` in `src/parquet_ld.rs`: columns `id` (Utf8),
/// `pos` (UInt32), `genotypes` (Binary).
fn write_variants_parquet(temp_dir: &TempDir, filename: &str, variants: &[VariantSpec]) -> PathBuf {
    let file_path = temp_dir.path().join(filename);
    let file = File::create(&file_path).unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("pos", DataType::UInt32, false),
        Field::new("genotypes", DataType::Binary, false),
    ]));

    let mut writer = ArrowWriter::try_new(file, schema.clone(), None).unwrap();
    let serializer = PortableGenotypeSerializer;

    let mut id_builder = StringBuilder::new();
    let mut pos_builder = UInt32Array::builder(variants.len());
    let mut genotypes_builder = BinaryBuilder::new();

    for v in variants {
        id_builder.append_value(&v.id);
        pos_builder.append_value(v.pos);
        let genotype = ETXRoaringGenotype::from_bitmaps(
            v.id.clone(),
            bitmap_from(&v.hets),
            bitmap_from(&v.alt_homs),
            bitmap_from(&v.missings),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        let serialized = serializer.serialize(&genotype).unwrap();
        genotypes_builder.append_value(&serialized);
    }

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(id_builder.finish()),
            Arc::new(pos_builder.finish()),
            Arc::new(genotypes_builder.finish()),
        ],
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    file_path
}

/// Like [`VariantSpec`] but also carries the per-row parquet orientation flags
/// (`encoded_allele_is_alt` / `encoded_allele_flip`). Used to build a
/// minor-allele-encoded dataset whose stored ALT slot is the complement of the
/// original ALT (`flip = true`) so the ALT-centric sign correction can be
/// exercised end-to-end.
struct OrientedVariantSpec {
    inner: VariantSpec,
    encoded_allele_is_alt: bool,
    encoded_allele_flip: bool,
}

impl OrientedVariantSpec {
    fn new(inner: VariantSpec, encoded_allele_is_alt: bool, encoded_allele_flip: bool) -> Self {
        Self {
            inner,
            encoded_allele_is_alt,
            encoded_allele_flip,
        }
    }
}

/// Write a parquet file that additionally carries the `encoded_allele_is_alt` /
/// `encoded_allele_flip` boolean columns so the repository reconstructs the
/// stored orientation (mirrors what `empiroar convert` writes for a
/// minor-allele-encoded dataset). The stored genotype bitmaps are unchanged;
/// only the orientation flags differ from [`write_variants_parquet`].
fn write_variants_parquet_oriented(
    temp_dir: &TempDir,
    filename: &str,
    variants: &[OrientedVariantSpec],
) -> PathBuf {
    let file_path = temp_dir.path().join(filename);
    let file = File::create(&file_path).unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("pos", DataType::UInt32, false),
        Field::new("genotypes", DataType::Binary, false),
        Field::new("encoded_allele_is_alt", DataType::Boolean, false),
        Field::new("encoded_allele_flip", DataType::Boolean, false),
    ]));

    let mut writer = ArrowWriter::try_new(file, schema.clone(), None).unwrap();
    let serializer = PortableGenotypeSerializer;

    let mut id_builder = StringBuilder::new();
    let mut pos_builder = UInt32Array::builder(variants.len());
    let mut genotypes_builder = BinaryBuilder::new();
    let mut is_alt_builder = BooleanBuilder::new();
    let mut flip_builder = BooleanBuilder::new();

    for v in variants {
        id_builder.append_value(&v.inner.id);
        pos_builder.append_value(v.inner.pos);
        let genotype = ETXRoaringGenotype::from_bitmaps(
            v.inner.id.clone(),
            bitmap_from(&v.inner.hets),
            bitmap_from(&v.inner.alt_homs),
            bitmap_from(&v.inner.missings),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        genotypes_builder.append_value(serializer.serialize(&genotype).unwrap());
        is_alt_builder.append_value(v.encoded_allele_is_alt);
        flip_builder.append_value(v.encoded_allele_flip);
    }

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(id_builder.finish()),
            Arc::new(pos_builder.finish()),
            Arc::new(genotypes_builder.finish()),
            Arc::new(is_alt_builder.finish()),
            Arc::new(flip_builder.finish()),
        ],
    )
    .unwrap();
    writer.write(&batch).unwrap();
    writer.finish().unwrap();
    file_path
}

struct FileMappingSpec {
    chrom: &'static str,
    file_path: &'static str,
    min_pos: u32,
    max_pos: u32,
}

/// Write a `metadata.json` describing the prepared parquet files. The
/// integration runner reads this file before scheduling chromosome work.
fn write_metadata(temp_dir: &TempDir, total_samples: u32, mappings: &[FileMappingSpec]) -> PathBuf {
    write_metadata_with_encoding(temp_dir, total_samples, mappings, false)
}

/// Like [`write_metadata`] but marks the dataset `minor_allele_encoded`, so the
/// LD reporter derives a non-`STANDARD` `DatasetGenotypeCoding` and applies the
/// ALT-centric sign correction using each row's `encoded_allele_flip`.
fn write_metadata_encoded(
    temp_dir: &TempDir,
    total_samples: u32,
    mappings: &[FileMappingSpec],
) -> PathBuf {
    write_metadata_with_encoding(temp_dir, total_samples, mappings, true)
}

fn write_metadata_with_encoding(
    temp_dir: &TempDir,
    total_samples: u32,
    mappings: &[FileMappingSpec],
    minor_allele_encoded: bool,
) -> PathBuf {
    let mappings_json: Vec<String> = mappings
        .iter()
        .map(|m| {
            format!(
                r#"{{"chrom":"{}","file_path":"{}","min_pos":{},"max_pos":{}}}"#,
                m.chrom, m.file_path, m.min_pos, m.max_pos
            )
        })
        .collect();
    let metadata = format!(
        r#"{{
    "total_sample_count": {total_samples},
    "total_entity_count": {n_variants},
    "sample_ids": [],
    "description": "Test dataset",
    "minor_allele_encoded": {minor_allele_encoded},
    "file_mappings": [{mappings}]
}}"#,
        total_samples = total_samples,
        n_variants = 1.max(mappings.len()),
        minor_allele_encoded = minor_allele_encoded,
        mappings = mappings_json.join(","),
    );

    let metadata_path = temp_dir.path().join("metadata.json");
    let mut file = File::create(&metadata_path).unwrap();
    file.write_all(metadata.as_bytes()).unwrap();
    metadata_path
}

#[derive(Debug, Clone, PartialEq)]
struct LDRow {
    variant1: String,
    variant2: String,
    r2: f64,
    dprime: f64,
}

/// Read every row of a written LD parquet, preserving the on-disk order so
/// pair counts and per-pair values can be asserted exactly.
fn read_ld_parquet_rows(path: &Path) -> Vec<LDRow> {
    let file = File::open(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let mut rows = Vec::new();
    for batch_result in reader {
        let batch = batch_result.unwrap();
        let v1 = batch
            .column_by_name("variant1")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let v2 = batch
            .column_by_name("variant2")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let r2 = batch
            .column_by_name("r2")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let dp = batch
            .column_by_name("dprime")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        for i in 0..batch.num_rows() {
            rows.push(LDRow {
                variant1: v1.value(i).to_string(),
                variant2: v2.value(i).to_string(),
                r2: r2.value(i),
                dprime: dp.value(i),
            });
        }
    }
    rows
}

/// Convenience: build perfect-LD bitmaps (no hets, identical alt-hom support,
/// no missingness) for the given alt-hom indices. r² = 1.0, d' = 1.0
/// algebraically (verified by hand-computation in the kernel-level
/// `test_ld_metrics_perfect_ld_caps_metrics_at_one`).
fn perfect_ld_pair(id1: &str, pos1: u32, id2: &str, pos2: u32) -> Vec<VariantSpec> {
    let alt: Vec<u32> = (0..50).collect();
    vec![
        VariantSpec::new(id1, pos1, [], alt.clone(), []),
        VariantSpec::new(id2, pos2, [], alt, []),
    ]
}

fn create_test_parquet_file(temp_dir: &TempDir, filename: &str) -> PathBuf {
    create_test_parquet_file_at(temp_dir.path(), filename)
}

fn create_test_parquet_file_at(dir: &Path, filename: &str) -> PathBuf {
    let file_path = dir.join(filename);
    let file = File::create(&file_path).unwrap();

    let schema = Arc::new(Schema::new(vec![
        Field::new("id", DataType::Utf8, false),
        Field::new("pos", DataType::UInt32, false),
        Field::new("genotypes", DataType::Binary, false),
    ]));

    let mut writer = ArrowWriter::try_new(file, schema.clone(), None).unwrap();

    let mut id_builder = StringBuilder::new();
    let mut pos_builder = UInt32Array::builder(3);
    let mut genotypes_builder = BinaryBuilder::new();

    id_builder.append_value("chr1:1000:A:T");
    id_builder.append_value("chr1:1100:G:C");
    id_builder.append_value("chr1:1200:A:G");

    pos_builder.append_value(1000);
    pos_builder.append_value(1100);
    pos_builder.append_value(1200);

    for i in 0..3 {
        let mut hets = Bitmap::new();
        let mut alt_homs = Bitmap::new();
        let mut missings = Bitmap::new();

        for j in 0..100 {
            if j % 4 == 1 {
                hets.add(j);
            } else if j % 4 == 2 {
                alt_homs.add(j);
            } else if j % 4 == 3 {
                missings.add(j);
            }
        }

        let genotype = ETXRoaringGenotype::from_bitmaps(
            format!("chr1:{}:A:T", 1000 + i * 100),
            hets,
            alt_homs,
            missings,
            VariantOrientation::PROVISIONAL_PLINK,
        );

        let serializer = PortableGenotypeSerializer;
        let serialized = serializer.serialize(&genotype).unwrap();
        genotypes_builder.append_value(&serialized);
    }

    let id_array = id_builder.finish();
    let pos_array = pos_builder.finish();
    let genotypes_array = genotypes_builder.finish();

    let batch = RecordBatch::try_new(
        schema,
        vec![
            Arc::new(id_array),
            Arc::new(pos_array),
            Arc::new(genotypes_array),
        ],
    )
    .unwrap();

    writer.write(&batch).unwrap();
    writer.finish().unwrap();

    file_path
}

fn create_test_metadata(temp_dir: &TempDir) -> PathBuf {
    let metadata_path = temp_dir.path().join("metadata.json");
    let mut file = File::create(&metadata_path).unwrap();

    let metadata = r#"{
        "total_sample_count": 100,
        "total_entity_count": 1000,
        "sample_ids": ["sample_1", "sample_2", "sample_3"],
        "description": "Test dataset",
        "file_mappings": [
            {
                "chrom": "1",
                "file_path": "chr1.parquet",
                "min_pos": 1000,
                "max_pos": 2000
            },
            {
                "chrom": "1",
                "file_path": "chr1_part2.parquet",
                "min_pos": 2001,
                "max_pos": 3000
            }
        ]
    }"#;

    file.write_all(metadata.as_bytes()).unwrap();
    metadata_path
}

/// Read `(variant1, variant2, r2)` from an LD parquet regardless of whether
/// it carries a `dprime` column. Preserves on-disk order.
fn read_ld_parquet_r2(path: &Path) -> Vec<(String, String, f64)> {
    let file = File::open(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let mut rows = Vec::new();
    for batch_result in reader {
        let batch = batch_result.unwrap();
        let v1 = batch
            .column_by_name("variant1")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let v2 = batch
            .column_by_name("variant2")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let r2 = batch
            .column_by_name("r2")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        for i in 0..batch.num_rows() {
            rows.push((
                v1.value(i).to_string(),
                v2.value(i).to_string(),
                r2.value(i),
            ));
        }
    }
    rows
}

/// A heterogeneous fixture: a dense variant, a sparse variant, and variants
/// carrying missingness, so dense/sparse/fused-missing/bitset-missing kernel
/// routes are all exercised within one chromosome.
fn mixed_fixture() -> Vec<VariantSpec> {
    vec![
        // Dense, no missing.
        VariantSpec::new("chr1:1000:A:T", 1000, [], (0..50).collect::<Vec<_>>(), []),
        // Dense het with missingness.
        VariantSpec::new(
            "chr1:1100:G:C",
            1100,
            (0..40).collect::<Vec<_>>(),
            [],
            (95..100).collect::<Vec<_>>(),
        ),
        // Sparse, with missingness.
        VariantSpec::new(
            "chr1:1200:A:G",
            1200,
            [],
            (0..5).collect::<Vec<_>>(),
            (50..55).collect::<Vec<_>>(),
        ),
        // Dense het, no missing.
        VariantSpec::new("chr1:1300:C:T", 1300, (10..60).collect::<Vec<_>>(), [], []),
    ]
}

/// Five variants 100 bp apart on chr1 with distinct alt-hom support so the
/// pairwise r² values differ (a stronger parity target than uniform perfect
/// LD). Positions: 1000, 1100, 1200, 1300, 1400.
fn varied_five_variants() -> Vec<VariantSpec> {
    (0..5)
        .map(|i| {
            let pos = 1000 + i * 100;
            let alt: Vec<u32> = (0..(10 + i * 7)).collect();
            VariantSpec::new(&format!("chr1:{pos}:A:T"), pos, [], alt, [])
        })
        .collect()
}

fn write_varied_five(temp_dir: &TempDir) {
    write_variants_parquet(temp_dir, "chr1.parquet", &varied_five_variants());
    write_metadata(
        temp_dir,
        100,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 1400,
        }],
    );
}

// Stage files are included, not submodules, so this binary's test paths stay
// `parquet_ld_test::<test>`. Included files share this module in both
// directions. They live under parquet_ld_test/ because Cargo auto-discovers
// every tests/*.rs as its own integration binary, and that binary cannot see
// the helpers defined here.
include!("parquet_ld_test/pipeline_and_windows.rs");
include!("parquet_ld_test/schema_and_pipeline.rs");
include!("parquet_ld_test/index_variant.rs");
include!("parquet_ld_test/extended_metrics.rs");
include!("parquet_ld_test/variant_set.rs");
include!("parquet_ld_test/inter_chrom.rs");
include!("parquet_ld_test/inter_chrom_oracle.rs");
include!("parquet_ld_test/overlap_refuse.rs");
