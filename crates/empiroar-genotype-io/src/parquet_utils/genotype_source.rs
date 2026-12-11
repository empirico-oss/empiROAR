//! Genotype-level data source trait and parquet rendering adapter.
//!
//! Splits the producer concern (emit oriented variant rows) from the renderer
//! concern (serialize a batch to an Arrow `RecordBatch` matching the parquet
//! schema). A reordering decorator can then wrap any `GenotypeBatchSource` and
//! apply per-variant bitmap remap without paying for a deserialize/reserialize
//! round-trip.
//!
//! Invariants:
//! - A `GenotypeBatch` is row-aligned: each [`OrientedVariantRow`] owns allele
//!   labels, orientation flags once, and mirrored genotype bitmaps.
//! - `get_sample_ids()` is the canonical ordering for all bitmap indices in
//!   every returned genotype. Downstream metadata writers must read sample IDs
//!   through this method, never from an out-of-band cache.
//! - `next_batch(chrom, start, count)` returns at most `count` items from the
//!   chromosome's static variant ordering starting at index `start`. An empty
//!   batch (zero rows) is the well-defined "no more variants" signal.

use std::io;
use std::sync::Arc;

use arrow::array::{
    Array, ArrayRef, BinaryBuilder, BooleanArray, BooleanBuilder, StringArray, StringBuilder,
    UInt32Array, UInt32Builder,
};
use arrow::datatypes::Schema;
use arrow::record_batch::RecordBatch;

use crate::genotype_call_serialization::{GenotypeSerializer, PortableGenotypeSerializer};
use crate::parquet_utils::oriented_variant_row::OrientedVariantRow;
use crate::parquet_utils::variant_info::{build_info_array, read_info_from_batch, RoarVariantInfo};
use crate::parquet_utils::VariantSource;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{OrientationMismatch, VariantOrientation};
use empiroar_core::hard_call_rule::HardCallRule;

/// Canonical genotype-identity column name (format v3+).
pub const GENETIC_ENTITY_ID_COLUMN: &str = "genetic_entity_id";

/// Legacy genotype-identity column name (format v2 and earlier).
pub const LEGACY_ID_COLUMN: &str = "id";

/// Resolve the genotype-identity `StringArray`, preferring the canonical
/// `genetic_entity_id` column (format v3+) and falling back to the legacy `id`
/// column (v2 datasets) so existing `.roar` datasets remain readable without
/// re-conversion. Single decode-path shim: every batch reader routes identity
/// lookups through this helper rather than re-deriving the fallback.
#[inline]
pub fn genetic_entity_id_array(batch: &RecordBatch) -> Option<&StringArray> {
    batch
        .column_by_name(GENETIC_ENTITY_ID_COLUMN)
        .or_else(|| batch.column_by_name(LEGACY_ID_COLUMN))
        .and_then(|c| c.as_any().downcast_ref::<StringArray>())
}

/// Resolve which identity column name is present in a parquet schema, preferring
/// the canonical `genetic_entity_id` (v3+) over the legacy `id` (v2). Used to
/// build projection masks and row filters that must name an existing column.
pub fn resolve_id_column_name(schema: &parquet::schema::types::SchemaDescriptor) -> &'static str {
    if schema
        .columns()
        .iter()
        .any(|col| col.name() == GENETIC_ENTITY_ID_COLUMN)
    {
        GENETIC_ENTITY_ID_COLUMN
    } else {
        LEGACY_ID_COLUMN
    }
}

/// Map a canonical column list onto the identity name actually present in
/// `schema`: the `genetic_entity_id` placeholder resolves to whichever identity
/// column the file carries (v3 canonical or v2 legacy), all other names pass
/// through unchanged. Single source of truth for projection-mask column lists.
pub fn resolve_projection_columns<'a>(
    schema: &parquet::schema::types::SchemaDescriptor,
    columns: &'a [&'a str],
) -> Vec<&'a str> {
    let id_column = resolve_id_column_name(schema);
    columns
        .iter()
        .copied()
        .map(|name| {
            if name == GENETIC_ENTITY_ID_COLUMN {
                id_column
            } else {
                name
            }
        })
        .collect()
}

/// Per-variant label fields stored alongside the genotype bitmap.
///
/// Names (`ref_allele`, `alt_allele`) avoid the `ref` keyword; serialized
/// parquet column names are still `ref` / `alt` via the adapter below.
///
/// Provisional-allele contract for decoders: emit `alt_allele = A1`,
/// `ref_allele = A2` until a reference-alignment decorator finalizes labels.
/// Orientation lives on [`OrientedVariantRow`], not here.
#[derive(Debug, Clone, PartialEq)]
pub struct VariantMetadata {
    pub chrom: String,
    pub pos: u32,
    pub id: String,
    pub ref_allele: String,
    pub alt_allele: String,
    pub info: RoarVariantInfo,
}

impl VariantMetadata {
    /// Provisional PLINK labels: A1 as `alt_allele`, A2 as `ref_allele`.
    pub fn provisional_plink(chrom: String, pos: u32, id: String, a1: String, a2: String) -> Self {
        Self {
            chrom,
            pos,
            id,
            ref_allele: a2,
            alt_allele: a1,
            info: RoarVariantInfo::empty(),
        }
    }

    /// Recover label fields from a parquet row, using stored columns when present
    /// and falling back to `id` parsing for pre-branch shards missing columns.
    pub fn from_record_batch_row(batch: &RecordBatch, row: usize, fallback_chrom: &str) -> Self {
        let id = genetic_entity_id_array(batch)
            .and_then(|a| a.is_valid(row).then(|| a.value(row)))
            .unwrap_or("");

        let mut parsed = Self::from_variant_id(id, fallback_chrom);

        if let Some(chrom_col) = batch
            .column_by_name("chrom")
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        {
            if chrom_col.is_valid(row) {
                parsed.chrom = chrom_col.value(row).to_string();
            }
        }

        if let Some(pos_col) = batch
            .column_by_name("pos")
            .and_then(|c| c.as_any().downcast_ref::<UInt32Array>())
        {
            if pos_col.is_valid(row) {
                parsed.pos = pos_col.value(row);
            }
        }

        if let Some(ref_col) = batch
            .column_by_name("ref")
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        {
            if ref_col.is_valid(row) {
                parsed.ref_allele = ref_col.value(row).to_string();
            }
        }

        if let Some(alt_col) = batch
            .column_by_name("alt")
            .and_then(|c| c.as_any().downcast_ref::<StringArray>())
        {
            if alt_col.is_valid(row) {
                parsed.alt_allele = alt_col.value(row).to_string();
            }
        }

        parsed.info = read_info_from_batch(batch, row);
        parsed
    }

    /// Parse `chrom:pos:ref:alt` ids; used when alignment columns are absent.
    pub fn from_variant_id(variant_id: &str, fallback_chrom: &str) -> Self {
        if let Some((chrom, pos, ref_allele, alt_allele)) =
            empiroar_identity::variant_utils::VariantFilter::parse_variant_id(variant_id)
        {
            Self {
                chrom,
                pos,
                id: variant_id.to_string(),
                ref_allele,
                alt_allele,
                info: RoarVariantInfo::empty(),
            }
        } else {
            Self {
                chrom: fallback_chrom.to_string(),
                pos: 0,
                id: variant_id.to_string(),
                ref_allele: "N".to_string(),
                alt_allele: "N".to_string(),
                info: RoarVariantInfo::empty(),
            }
        }
    }
}

/// Resolve `encoded_allele_is_alt` for one parquet row using a batch-cached column.
pub fn encoded_allele_is_alt_at_row(col: Option<&BooleanArray>, row: usize) -> bool {
    col.and_then(|c| c.is_valid(row).then(|| c.value(row)))
        .unwrap_or(VariantOrientation::PRE_BRANCH_ENCODED_ALLELE_IS_ALT)
}

/// Resolve `encoded_allele_flip` for one parquet row using a batch-cached column.
pub fn encoded_allele_flip_at_row(col: Option<&BooleanArray>, row: usize) -> bool {
    col.and_then(|c| c.is_valid(row).then(|| c.value(row)))
        .unwrap_or(VariantOrientation::DEFAULT_ENCODED_ALLELE_FLIP)
}

/// Read orientation flags from one parquet row.
pub fn orientation_from_record_batch_row(batch: &RecordBatch, row: usize) -> VariantOrientation {
    let (encoded_is_alt_col, encoded_flip_col) = parquet_orientation_arrays(batch);
    VariantOrientation::from_parquet_columns(
        encoded_allele_is_alt_at_row(encoded_is_alt_col, row),
        encoded_allele_flip_at_row(encoded_flip_col, row),
    )
}

/// Cache orientation column views once per batch before row iteration.
pub fn parquet_orientation_arrays(
    batch: &RecordBatch,
) -> (Option<&BooleanArray>, Option<&BooleanArray>) {
    (
        batch
            .column_by_name("encoded_allele_is_alt")
            .and_then(|c| c.as_any().downcast_ref::<BooleanArray>()),
        batch
            .column_by_name("encoded_allele_flip")
            .and_then(|c| c.as_any().downcast_ref::<BooleanArray>()),
    )
}

/// Attach parquet orientation flags to a deserialized genotype.
pub fn apply_parquet_orientation_columns(
    genotype: &mut ETXRoaringGenotype,
    encoded_is_alt: Option<&BooleanArray>,
    encoded_flip: Option<&BooleanArray>,
    row: usize,
) {
    VariantOrientation::from_parquet_columns(
        encoded_allele_is_alt_at_row(encoded_is_alt, row),
        encoded_allele_flip_at_row(encoded_flip, row),
    )
    .apply_to_genotype(genotype);
}

/// Build one oriented row from a parquet record batch row.
///
/// Parquet orientation columns are authoritative on load; the genotype blob
/// carries no orientation payload.
pub fn oriented_row_from_record_batch(
    batch: &RecordBatch,
    row: usize,
    fallback_chrom: &str,
    genotype: ETXRoaringGenotype,
) -> OrientedVariantRow {
    let metadata = VariantMetadata::from_record_batch_row(batch, row, fallback_chrom);
    let orientation = orientation_from_record_batch_row(batch, row);
    OrientedVariantRow::new(metadata, orientation, genotype)
}

/// Parquet columns read by the metadata-preserving block decode path.
///
/// The identity column is named canonically (`genetic_entity_id`); the
/// projection builder maps it to the legacy `id` name for v2 datasets.
pub const METADATA_DECODE_COLUMNS: &[&str] = &[
    "chrom",
    "pos",
    GENETIC_ENTITY_ID_COLUMN,
    "ref",
    "alt",
    "encoded_allele_is_alt",
    "encoded_allele_flip",
    "info",
    "genotypes",
];

/// A batch of oriented variant rows.
#[derive(Debug, Default)]
pub struct GenotypeBatch {
    pub rows: Vec<OrientedVariantRow>,
}

impl GenotypeBatch {
    pub fn new(rows: Vec<OrientedVariantRow>) -> Self {
        Self { rows }
    }

    pub fn len(&self) -> usize {
        self.rows.len()
    }

    pub fn is_empty(&self) -> bool {
        self.rows.is_empty()
    }

    pub fn ensure_all_consistent(&self) -> Result<(), OrientationMismatch> {
        for row in &self.rows {
            row.ensure_consistent()?;
        }
        Ok(())
    }
}

/// A source that produces `GenotypeBatch` values without any parquet
/// awareness. Any input format (PLINK, an existing `.roar` dataset, future
/// VCF/BGEN) implements this; the parquet writer never sees the concrete
/// type.
pub trait GenotypeBatchSource: Sync {
    /// Rows `[start, start + count)` of `chrom`, in chromosome-local ordinal
    /// space. Stateless random access: called concurrently and out of order.
    ///
    /// An `Ok` batch with zero rows means *there is nothing there* — the window
    /// starts past the end of the chromosome. It must never mean "the read
    /// failed": the writer treats a short batch as the end of the data and
    /// commits it, so a failure reported as an empty batch becomes a silently
    /// truncated dataset with a zero exit code. Return `Err` instead.
    ///
    /// Returning *fewer* rows than requested is legitimate and distinct from
    /// both cases above — a decorator may deliberately drop variants (see
    /// `ReferenceAligningSource`), which is why the row count alone cannot tell
    /// the writer whether a read succeeded.
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch>;

    fn get_chromosomes(&self) -> Vec<String>;

    fn get_variants_per_chrom(&self, chrom: &str) -> usize;

    fn get_sample_ids(&self) -> Vec<String>;

    /// How this source makes its hard calls, when it can state that itself.
    /// `None` leaves the rule to the caller, which knows it for every source
    /// that does not override this.
    fn hard_calls(&self) -> Option<HardCallRule> {
        None
    }
}

/// Adapter that turns any `GenotypeBatchSource` into the `VariantSource`
/// trait that the parquet writer consumes.
pub struct ParquetSerializingSource<S: GenotypeBatchSource> {
    inner: S,
    serializer: PortableGenotypeSerializer,
}

impl<S: GenotypeBatchSource> ParquetSerializingSource<S> {
    pub fn new(inner: S) -> Self {
        Self {
            inner,
            serializer: PortableGenotypeSerializer,
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }
}

impl<S: GenotypeBatchSource> VariantSource for ParquetSerializingSource<S> {
    fn generate_batch(
        &self,
        chrom: &str,
        start: usize,
        count: usize,
        schema: Arc<Schema>,
    ) -> io::Result<RecordBatch> {
        let mut batch = self.inner.next_batch(chrom, start, count)?;
        for row in &mut batch.rows {
            optimize_run_containers(row.genotype_mut());
        }
        // An inconsistent batch would panic here. It is a real failure of the
        // source's contract, so it travels the same channel as any other.
        genotype_batch_to_record_batch(&batch, &self.serializer, schema).map_err(|e| {
            io::Error::other(format!(
                "batch for {chrom} rows [{start}, {}) cannot be stored: {e}",
                start + count
            ))
        })
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.inner.get_chromosomes()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.inner.get_variants_per_chrom(chrom)
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.inner.get_sample_ids()
    }
}

/// Share one source across many concurrent readers.
///
/// The fan-out that drives ingest is per chromosome, while a source owns a
/// whole *file*: a genome-wide PLINK triplet serves every chromosome, so
/// without this impl the only way to hand a source to 23 rayon tasks is to
/// construct it 23 times and parse the file 23 times.
///
/// It is a hard requirement rather than an optimisation for any format whose
/// records are not independent — a PGEN LD-compressed record references the
/// most recent non-LD record, which can sit in the *previous* chromosome, so
/// such a file can never be split by chromosome across separate sources.
///
/// `?Sized` so `Arc<dyn GenotypeBatchSource>` works as well as `Arc<Concrete>`.
/// Every method takes `&self` on a `Sync` trait, so sharing adds no
/// synchronisation of its own. The extra `Send` bound is what `Arc<S>: Sync`
/// requires and is not implied by the trait: whichever thread drops the last
/// handle runs `S`'s destructor, so a source holding a thread-affine resource is
/// correctly excluded here rather than at that drop.
impl<S: GenotypeBatchSource + Send + ?Sized> GenotypeBatchSource for std::sync::Arc<S> {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        self.as_ref().next_batch(chrom, start, count)
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.as_ref().get_chromosomes()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.as_ref().get_variants_per_chrom(chrom)
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.as_ref().get_sample_ids()
    }

    fn hard_calls(&self) -> Option<HardCallRule> {
        self.as_ref().hard_calls()
    }
}

/// Serve a boxed source, whatever it borrows.
///
/// The lifetime is named rather than left to default to `'static`, because a source
/// may borrow the file it reads: `empiroar-trees` hands out windows over a borrowed
/// tree sequence so that dropping the source frees the sequence, and a `'static`
/// box would put that back to leaking one per source. Relaxing it costs nothing —
/// `Box<dyn Trait>` coerces into `Box<dyn Trait + 'a>` — and every owning source
/// keeps working unchanged.
impl<'a> GenotypeBatchSource for Box<dyn GenotypeBatchSource + 'a> {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        self.as_ref().next_batch(chrom, start, count)
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.as_ref().get_chromosomes()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.as_ref().get_variants_per_chrom(chrom)
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.as_ref().get_sample_ids()
    }

    fn hard_calls(&self) -> Option<HardCallRule> {
        self.as_ref().hard_calls()
    }
}

fn optimize_run_containers(genotype: &mut ETXRoaringGenotype) {
    genotype.hets.run_optimize();
    genotype.encoded_homs.run_optimize();
    genotype.missings.run_optimize();
}

/// Build a `RecordBatch` from a `GenotypeBatch` using the configured serializer.
///
/// Refuses a row with inconsistent orientation or overlapping genotype classes.
pub fn genotype_batch_to_record_batch(
    batch: &GenotypeBatch,
    serializer: &PortableGenotypeSerializer,
    schema: Arc<Schema>,
) -> Result<RecordBatch, Box<dyn std::error::Error + Send + Sync>> {
    batch.ensure_all_consistent()?;

    let mut chrom_builder = StringBuilder::new();
    let mut pos_builder = UInt32Builder::new();
    let mut genetic_entity_id_builder = StringBuilder::new();
    let mut ref_builder = StringBuilder::new();
    let mut alt_builder = StringBuilder::new();
    let mut encoded_is_alt_builder = BooleanBuilder::new();
    let mut encoded_flip_builder = BooleanBuilder::new();
    let mut geno_builder = BinaryBuilder::new();

    for row in &batch.rows {
        let md = row.metadata();
        let orientation = row.orientation();
        chrom_builder.append_value(&md.chrom);
        pos_builder.append_value(md.pos);
        genetic_entity_id_builder.append_value(&md.id);
        ref_builder.append_value(&md.ref_allele);
        alt_builder.append_value(&md.alt_allele);
        encoded_is_alt_builder.append_value(orientation.encoded_allele_is_alt);
        encoded_flip_builder.append_value(orientation.encoded_allele_flip);
        geno_builder.append_value(serializer.serialize(row.genotype())?);
    }

    let info_array = build_info_array(
        &batch
            .rows
            .iter()
            .map(|row| row.metadata().info.clone())
            .collect::<Vec<_>>(),
    );

    Ok(RecordBatch::try_new(
        schema,
        vec![
            Arc::new(chrom_builder.finish()) as ArrayRef,
            Arc::new(pos_builder.finish()),
            Arc::new(genetic_entity_id_builder.finish()),
            Arc::new(ref_builder.finish()),
            Arc::new(alt_builder.finish()),
            Arc::new(encoded_is_alt_builder.finish()),
            Arc::new(encoded_flip_builder.finish()),
            info_array,
            Arc::new(geno_builder.finish()),
        ],
    )
    .expect("RecordBatch construction with matched schema cannot fail"))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::genotype_call_serialization::PortableGenotypeSerializer;
    use crate::parquet_utils::{make_genotypes_schema, SimulatedGenotypeSource};
    use arrow::array::{BinaryArray, StringArray, StructArray, UInt32Array};
    use croaring::Bitmap;

    #[test]
    fn v3_write_schema_uses_canonical_identity_column() {
        // The writer always emits format v3, whose identity column is the
        // canonical `genetic_entity_id`; the legacy `id` name must be gone so a
        // fresh dataset cannot be mistaken for v2 by the read-compat shim.
        let schema = make_genotypes_schema();
        assert!(
            schema.field_with_name(GENETIC_ENTITY_ID_COLUMN).is_ok(),
            "v3 schema must carry the canonical genetic_entity_id column"
        );
        assert!(
            schema.field_with_name(LEGACY_ID_COLUMN).is_err(),
            "v3 schema must not carry the legacy id column"
        );
    }

    #[test]
    fn parquet_serializing_source_emits_canonical_encoding() {
        let schema = make_genotypes_schema();
        let adapted = ParquetSerializingSource::new(SimulatedGenotypeSource);
        let serializer = PortableGenotypeSerializer;

        let chrom = "chr1";
        let start = 0usize;
        let count = 10usize;
        let batch = adapted
            .generate_batch(chrom, start, count, schema.clone())
            .unwrap();

        assert_eq!(batch.num_rows(), count);
        assert!(batch.column_by_name("info").is_some());

        let chrom_col = batch
            .column_by_name("chrom")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let pos_col = batch
            .column_by_name("pos")
            .unwrap()
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap();
        let id_col = genetic_entity_id_array(&batch).unwrap();
        let ref_col = batch
            .column_by_name("ref")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let alt_col = batch
            .column_by_name("alt")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let geno_col = batch
            .column_by_name("genotypes")
            .unwrap()
            .as_any()
            .downcast_ref::<BinaryArray>()
            .unwrap();

        for i in 0..count {
            let global_index = start + i;
            let expected_pos = 100_000 + global_index as u32;
            let expected_id = format!("{}:{}:A:T", chrom, expected_pos);

            assert_eq!(chrom_col.value(i), chrom, "chrom drift at row {i}");
            assert_eq!(pos_col.value(i), expected_pos, "pos drift at row {i}");
            assert_eq!(id_col.value(i), expected_id, "id drift at row {i}");
            assert_eq!(ref_col.value(i), "A", "ref drift at row {i}");
            assert_eq!(alt_col.value(i), "T", "alt drift at row {i}");

            let mut hets = Bitmap::new();
            let mut alt_homs = Bitmap::new();
            let mut missings = Bitmap::new();
            for j in 0..100u32 {
                match j % 4 {
                    1 => hets.add(j),
                    2 => alt_homs.add(j),
                    3 => missings.add(j),
                    _ => {}
                }
            }
            let expected = ETXRoaringGenotype::from_bitmaps(
                expected_id,
                hets,
                alt_homs,
                missings,
                VariantOrientation::PROVISIONAL_PLINK,
            );
            let expected_bytes = serializer.serialize(&expected).unwrap();
            assert_eq!(
                geno_col.value(i),
                expected_bytes.as_slice(),
                "genotype payload drift at row {i}"
            );
        }
    }

    #[test]
    fn parquet_serializing_source_delegates_metadata_accessors() {
        let adapted = ParquetSerializingSource::new(SimulatedGenotypeSource);
        assert_eq!(adapted.get_chromosomes().len(), 5);
        assert_eq!(adapted.get_variants_per_chrom("chr1"), 10);
        let sample_ids = adapted.get_sample_ids();
        assert_eq!(sample_ids.len(), 100);
        assert_eq!(sample_ids[0], "sample_1");
        assert_eq!(sample_ids[99], "sample_100");
    }

    #[test]
    fn orientation_from_record_batch_row_reads_columns() {
        let schema = make_genotypes_schema();
        let batch = ParquetSerializingSource::new(SimulatedGenotypeSource)
            .generate_batch("chr1", 0, 1, schema)
            .unwrap();

        let orientation = orientation_from_record_batch_row(&batch, 0);
        assert!(orientation.encoded_allele_is_alt);
        assert!(!orientation.encoded_allele_flip);

        let md = VariantMetadata::from_record_batch_row(&batch, 0, "chr1");
        assert_eq!(md.chrom, "chr1");
        assert_eq!(md.info, RoarVariantInfo::empty());
    }

    #[test]
    fn orientation_from_record_batch_row_defaults_pre_branch_schema() {
        let schema = Arc::new(Schema::new(vec![
            arrow::datatypes::Field::new("chrom", arrow::datatypes::DataType::Utf8, false),
            arrow::datatypes::Field::new("pos", arrow::datatypes::DataType::UInt32, false),
            arrow::datatypes::Field::new("id", arrow::datatypes::DataType::Utf8, false),
            arrow::datatypes::Field::new("ref", arrow::datatypes::DataType::Utf8, false),
            arrow::datatypes::Field::new("alt", arrow::datatypes::DataType::Utf8, false),
            arrow::datatypes::Field::new("genotypes", arrow::datatypes::DataType::Binary, false),
        ]));

        let chrom = StringArray::from(vec!["chr1"]);
        let pos = UInt32Array::from(vec![1_000u32]);
        let id = StringArray::from(vec!["chr1:1000:A:T"]);
        let ref_a = StringArray::from(vec!["A"]);
        let alt_a = StringArray::from(vec!["T"]);
        let geno = BinaryArray::from(vec![b"x".as_slice()]);

        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(chrom) as ArrayRef,
                Arc::new(pos),
                Arc::new(id),
                Arc::new(ref_a),
                Arc::new(alt_a),
                Arc::new(geno),
            ],
        )
        .expect("batch");

        let orientation = orientation_from_record_batch_row(&batch, 0);
        assert!(
            orientation.encoded_allele_is_alt,
            "pre-branch main schema assumes provisional PLINK orientation"
        );

        let md = VariantMetadata::from_record_batch_row(&batch, 0, "chr1");
        assert_eq!(md.chrom, "chr1");
        assert_eq!(md.pos, 1_000);
        assert_eq!(md.ref_allele, "A");
        assert_eq!(md.alt_allele, "T");
    }

    fn single_column_batch(field_name: &str) -> RecordBatch {
        let schema = Arc::new(Schema::new(vec![arrow::datatypes::Field::new(
            field_name,
            arrow::datatypes::DataType::Utf8,
            false,
        )]));
        RecordBatch::try_new(
            schema,
            vec![Arc::new(StringArray::from(vec!["chr1:1000:A:T"])) as ArrayRef],
        )
        .expect("batch")
    }

    #[test]
    fn genetic_entity_id_array_reads_canonical_v3_column() {
        let batch = single_column_batch(GENETIC_ENTITY_ID_COLUMN);
        let ids = genetic_entity_id_array(&batch).expect("canonical column resolves");
        assert_eq!(ids.value(0), "chr1:1000:A:T");
    }

    #[test]
    fn genetic_entity_id_array_falls_back_to_legacy_v2_id_column() {
        // v2 datasets store the identity under `id`; the shim must still resolve
        // it so existing `.roar` datasets remain readable without re-conversion.
        let batch = single_column_batch(LEGACY_ID_COLUMN);
        let ids = genetic_entity_id_array(&batch).expect("legacy column resolves");
        assert_eq!(ids.value(0), "chr1:1000:A:T");
    }

    #[test]
    fn genetic_entity_id_array_prefers_canonical_over_legacy() {
        let schema = Arc::new(Schema::new(vec![
            arrow::datatypes::Field::new(
                GENETIC_ENTITY_ID_COLUMN,
                arrow::datatypes::DataType::Utf8,
                false,
            ),
            arrow::datatypes::Field::new(LEGACY_ID_COLUMN, arrow::datatypes::DataType::Utf8, false),
        ]));
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["canonical"])) as ArrayRef,
                Arc::new(StringArray::from(vec!["legacy"])),
            ],
        )
        .expect("batch");
        let ids = genetic_entity_id_array(&batch).expect("resolves");
        assert_eq!(ids.value(0), "canonical");
    }

    #[test]
    fn oriented_row_from_record_batch_rejects_orientation_drift() {
        let schema = make_genotypes_schema();
        let encoded_is_alt = BooleanArray::from(vec![false]);
        let encoded_flip = BooleanArray::from(vec![true]);
        let batch = RecordBatch::try_new(
            schema,
            vec![
                Arc::new(StringArray::from(vec!["chr1"])) as ArrayRef,
                Arc::new(UInt32Array::from(vec![5u32])),
                Arc::new(StringArray::from(vec!["chr1:5:A:G"])),
                Arc::new(StringArray::from(vec!["A"])),
                Arc::new(StringArray::from(vec!["G"])),
                Arc::new(encoded_is_alt) as ArrayRef,
                Arc::new(encoded_flip) as ArrayRef,
                build_info_array(&[RoarVariantInfo::empty()]),
                Arc::new(BinaryArray::from(vec![b"x".as_slice()])),
            ],
        )
        .expect("batch");

        let mut genotype = ETXRoaringGenotype::new("chr1:5:A:G".to_string());
        genotype.set_encoded_allele_is_alt(true);
        genotype.set_encoded_allele_flip(false);

        let err = OrientedVariantRow::try_new(
            VariantMetadata::from_record_batch_row(&batch, 0, "chr1"),
            orientation_from_record_batch_row(&batch, 0),
            genotype,
        )
        .unwrap_err();
        assert!(!err.expected.encoded_allele_is_alt);
        assert!(err.expected.encoded_allele_flip);
    }

    #[test]
    fn from_variant_id_uses_splitn_parsing() {
        let id = "chr1:100:A:DEL:AGG";
        let md = VariantMetadata::from_variant_id(id, "chrX");
        assert_eq!(md.chrom, "chr1");
        assert_eq!(md.pos, 100);
        assert_eq!(md.ref_allele, "A");
        assert_eq!(md.alt_allele, "DEL:AGG");
    }

    #[test]
    fn genotype_batch_rejects_inconsistent_row_before_write() {
        let md = VariantMetadata {
            chrom: "chr1".into(),
            pos: 1,
            id: "v".into(),
            ref_allele: "A".into(),
            alt_allele: "T".into(),
            info: RoarVariantInfo::empty(),
        };
        let genotype = ETXRoaringGenotype::new("v".into());
        let mut row = OrientedVariantRow::new(md, VariantOrientation::PROVISIONAL_PLINK, genotype);
        row.genotype_mut().set_encoded_allele_is_alt(false);
        let batch = GenotypeBatch::new(vec![row]);
        assert!(genotype_batch_to_record_batch(
            &batch,
            &PortableGenotypeSerializer,
            make_genotypes_schema(),
        )
        .is_err());
    }

    #[test]
    fn info_column_is_struct_with_null_variant_qc() {
        let schema = make_genotypes_schema();
        let batch = ParquetSerializingSource::new(SimulatedGenotypeSource)
            .generate_batch("chr1", 0, 1, schema)
            .unwrap();
        let info = batch
            .column_by_name("info")
            .unwrap()
            .as_any()
            .downcast_ref::<StructArray>()
            .unwrap();
        assert_eq!(info.len(), 1);
        assert!(info.is_valid(0));
    }
}
