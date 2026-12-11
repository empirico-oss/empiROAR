//! Format-neutral allele alignment abstractions and the reference-aligning
//! `GenotypeBatchSource` decorator.

use std::collections::HashMap;
use std::io;
use std::sync::{Arc, Mutex};

use rayon::prelude::*;
use serde::{Deserialize, Serialize};

use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_core::ReferenceUnalignedVariants;
use empiroar_genotype_io::genetic_entity_repo::ROW_PAR_THRESHOLD;
use empiroar_genotype_io::parquet_utils::genotype_source::{
    GenotypeBatch, GenotypeBatchSource, VariantMetadata,
};

/// Provenance for a kept variant's REF/ALT orientation.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub enum AlignmentStatus {
    /// No reference genome was supplied; labels use the PLINK default (A1=ALT).
    NoReference,
    /// Reference confirmed A1 is ALT (encoded allele matches ALT).
    Aligned,
    /// Reference confirmed A1 is REF; REF/ALT labels were swapped.
    Swapped,
}

impl AlignmentStatus {
    /// Branch-cheap orientation flag derived once at construction.
    pub fn encoded_allele_is_alt(self) -> bool {
        matches!(self, Self::NoReference | Self::Aligned)
    }
}

/// Why a variant was skipped during reference alignment.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(rename_all = "PascalCase")]
pub enum SkipReason {
    /// Orientation could not be resolved: both A1/A2 column orders matched the
    /// reference span (e.g. a homopolymer coincidence), or no reference was
    /// available under `--bim-ref-allele unknown`.
    Ambiguous,
    /// The reference matched neither allele under `--bim-ref-allele unknown`, or
    /// a structural `--ref-from-id` / BIM failure left no trustworthy orientation.
    Mismatch,
    /// An explicit `--bim-ref-allele a1|a2` or `--ref-from-id` orientation
    /// disagreed with the supplied FASTA. Kept under `Keep` (honored override)
    /// or skipped under `Drop`; distinct from [`Self::Mismatch`] provisional
    /// fallback on the unknown-orientation path.
    ExplicitReferenceConflict,
    Multiallelic,
}

impl SkipReason {
    pub fn as_str(self) -> &'static str {
        match self {
            Self::Ambiguous => "Ambiguous",
            Self::Mismatch => "Mismatch",
            Self::ExplicitReferenceConflict => "ExplicitReferenceConflict",
            Self::Multiallelic => "Multiallelic",
        }
    }
}

/// Alleles observed in the source file before reference alignment.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct ObservedAlleles {
    pub chrom: String,
    pub pos: u32,
    /// Source variant id (`chrom:pos:ref:alt` or an opaque label such as an
    /// RSID). Consumed by `--ref-from-id` orientation; otherwise carried for
    /// diagnostics.
    pub id: String,
    /// First observed allele (PLINK A1; provisional `alt_allele`).
    pub a1: String,
    /// Second observed allele (PLINK A2; provisional `ref_allele`).
    pub a2: String,
}

impl ObservedAlleles {
    /// Recover observed alleles from a decoder's provisional metadata.
    ///
    /// Contract: decoders emit `alt_allele = A1`, `ref_allele = A2`.
    pub fn from_provisional_metadata(md: &VariantMetadata) -> Self {
        Self {
            chrom: md.chrom.clone(),
            pos: md.pos,
            id: md.id.clone(),
            a1: md.alt_allele.clone(),
            a2: md.ref_allele.clone(),
        }
    }
}

/// Why a kept variant carries the orientation it does: a reference-confirmed
/// (or no-reference default) status, or the unaligned fallback annotated with
/// the exception that forced it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum KeptProvenance {
    /// Reference-confirmed orientation, or the no-reference PLINK default.
    /// Counts into `kept_by_status`.
    Aligned(AlignmentStatus),
    /// Kept via the unaligned fallback policy. Drives `info.reference_alignment`
    /// and the `fallback_by_exception` bucket instead of `kept_by_status`.
    Fallback(SkipReason),
}

/// A kept variant row: relabeled REF/ALT, its decode orientation, and why it
/// was kept. `Keep` and the fallback path share one shape so metadata,
/// orientation, and report bucketing each live in a single place.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct KeptAlignment {
    pub ref_allele: String,
    pub alt_allele: String,
    /// True when the decoder's counted allele (A1) is labeled ALT. When A1 is
    /// resolved as REF (a `Swapped` orientation, e.g. `--bim-ref-allele a1`),
    /// this is false and dosage must be read against REF, not ALT.
    pub encoded_allele_is_alt: bool,
    pub provenance: KeptProvenance,
}

/// Alignment outcome for one variant. Skips carry no allele labels.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum AlleleAlignment {
    Kept(KeptAlignment),
    Skip(SkipReason),
}

impl AlleleAlignment {
    pub fn keep(ref_allele: String, alt_allele: String, status: AlignmentStatus) -> Self {
        Self::Kept(KeptAlignment {
            encoded_allele_is_alt: status.encoded_allele_is_alt(),
            ref_allele,
            alt_allele,
            provenance: KeptProvenance::Aligned(status),
        })
    }

    /// Kept via the unaligned fallback, annotated with the exception that
    /// forced it. `encoded_allele_is_alt` tracks whether A1 landed on ALT.
    pub fn fallback(
        ref_allele: String,
        alt_allele: String,
        encoded_allele_is_alt: bool,
        exception: SkipReason,
    ) -> Self {
        Self::Kept(KeptAlignment {
            ref_allele,
            alt_allele,
            encoded_allele_is_alt,
            provenance: KeptProvenance::Fallback(exception),
        })
    }

    pub fn apply_to_metadata(&self, md: &mut VariantMetadata) {
        let AlleleAlignment::Kept(kept) = self else {
            return;
        };
        md.ref_allele.clone_from(&kept.ref_allele);
        md.alt_allele.clone_from(&kept.alt_allele);
        md.id = format!(
            "{}:{}:{}:{}",
            md.chrom, md.pos, kept.ref_allele, kept.alt_allele
        );
        // Provenance is authoritative: a reference-confirmed (or no-reference)
        // outcome must clear any stale annotation from a prior alignment pass
        // (roar re-convert), or `info.reference_alignment` would contradict
        // `kept_by_status` for a row that flipped from fallback to aligned.
        md.info.reference_alignment = match kept.provenance {
            KeptProvenance::Fallback(exception) => Some(exception.as_str().to_string()),
            KeptProvenance::Aligned(_) => None,
        };
    }
}

/// Reference sequence lookup (DIP). Implementations must be `Sync` for parallel
/// convert batches.
pub trait ReferenceGenome: Send + Sync {
    fn reference_span_at(&self, chrom: &str, pos: u32, len: usize) -> Option<String>;

    /// Single reference base at `pos`, on the whole-genome convert hot path.
    ///
    /// SNV orientation compares one base; this avoids the per-variant `String`
    /// allocation that [`Self::reference_span_at`] incurs for a 1-base lookup.
    /// The default delegates to `reference_span_at` so existing implementations
    /// keep working; performance-sensitive backends should override it.
    fn reference_base_at(&self, chrom: &str, pos: u32) -> Option<u8> {
        self.reference_span_at(chrom, pos, 1)
            .and_then(|span| span.bytes().next())
    }
}

/// Per-format allele alignment policy (DIP).
pub trait AlleleAligner: Send + Sync {
    fn align(
        &self,
        observed: &ObservedAlleles,
        reference: Option<&dyn ReferenceGenome>,
        unaligned_policy: ReferenceUnalignedVariants,
    ) -> AlleleAlignment;
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct SkippedVariant {
    pub chrom: String,
    pub pos: u32,
    pub a1: String,
    pub a2: String,
    pub reason: SkipReason,
}

/// Maximum skipped-variant records persisted in `conversion_report.json`.
/// Skip tallies in `skip_counts` remain complete regardless.
pub const SKIPPED_VARIANTS_SAMPLE_LIMIT: usize = 1000;

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct BatchAlignmentReport {
    pub kept_by_status: HashMap<AlignmentStatus, usize>,
    pub skip_counts: HashMap<SkipReason, usize>,
    pub fallback_by_exception: HashMap<SkipReason, usize>,
    pub skipped_variants: Vec<SkippedVariant>,
}

#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct ConversionReport {
    pub kept_by_status: HashMap<AlignmentStatus, usize>,
    pub skip_counts: HashMap<SkipReason, usize>,
    #[serde(default)]
    pub fallback_by_exception: HashMap<SkipReason, usize>,
    pub skipped_variants: Vec<SkippedVariant>,
    /// True when `total_skipped` exceeds `skipped_variants.len()`.
    #[serde(default)]
    pub skipped_variants_truncated: bool,
    pub total_input: usize,
    pub total_kept: usize,
    pub total_skipped: usize,
}

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ConversionReportMetadata {
    pub reference_path: Option<String>,
    pub package_version: String,
    pub created_at_utc: String,
    pub report: ConversionReport,
}

/// Thread-safe accumulator merged after convert completes.
pub struct ConversionReportAccumulator {
    inner: Arc<Mutex<BatchAlignmentReport>>,
    total_input: std::sync::atomic::AtomicUsize,
}

impl ConversionReportAccumulator {
    pub fn new() -> Self {
        Self {
            inner: Arc::new(Mutex::new(BatchAlignmentReport::default())),
            total_input: std::sync::atomic::AtomicUsize::new(0),
        }
    }

    pub fn merge_batch(&self, batch: BatchAlignmentReport, input_rows: usize) {
        self.total_input
            .fetch_add(input_rows, std::sync::atomic::Ordering::Relaxed);
        let mut inner = self.inner.lock().unwrap();
        for (status, count) in batch.kept_by_status {
            *inner.kept_by_status.entry(status).or_insert(0) += count;
        }
        for (reason, count) in batch.skip_counts {
            *inner.skip_counts.entry(reason).or_insert(0) += count;
        }
        for (reason, count) in batch.fallback_by_exception {
            *inner.fallback_by_exception.entry(reason).or_insert(0) += count;
        }
        let remaining = SKIPPED_VARIANTS_SAMPLE_LIMIT.saturating_sub(inner.skipped_variants.len());
        if remaining > 0 {
            let take = batch.skipped_variants.len().min(remaining);
            inner
                .skipped_variants
                .extend(batch.skipped_variants.into_iter().take(take));
        }
    }

    pub fn finish(&self) -> ConversionReport {
        let batch = self.inner.lock().unwrap().clone();
        let total_input = self.total_input.load(std::sync::atomic::Ordering::Relaxed);
        let total_skipped: usize = batch.skip_counts.values().sum();
        let total_fallback: usize = batch.fallback_by_exception.values().sum();
        let total_kept: usize =
            batch.kept_by_status.values().copied().sum::<usize>() + total_fallback;
        let skipped_variants_truncated = total_skipped > batch.skipped_variants.len();
        ConversionReport {
            kept_by_status: batch.kept_by_status,
            skip_counts: batch.skip_counts,
            fallback_by_exception: batch.fallback_by_exception,
            skipped_variants: batch.skipped_variants,
            skipped_variants_truncated,
            total_input,
            total_kept,
            total_skipped,
        }
    }
}

impl Default for ConversionReportAccumulator {
    fn default() -> Self {
        Self::new()
    }
}

/// Persist `conversion_report.json` under a roar dataset prefix.
pub fn write_conversion_report_with_storage(
    base_path: &str,
    reference_path: Option<&str>,
    report: &ConversionReport,
    storage: &dyn empiroar_storage::StorageBackend,
) -> std::io::Result<()> {
    let metadata = ConversionReportMetadata {
        reference_path: reference_path.map(str::to_string),
        package_version: empiroar_runtime::package_version().to_string(),
        created_at_utc: chrono::Utc::now().to_rfc3339(),
        report: report.clone(),
    };

    let metadata_path = storage.join_path(base_path, "conversion_report.json");
    let metadata_bytes = serde_json::to_vec_pretty(&metadata).map_err(|e| {
        std::io::Error::other(format!("Failed to serialize conversion report: {e}"))
    })?;
    storage
        .write_file(&metadata_path, metadata_bytes)
        .map_err(|e| std::io::Error::other(e.to_string()))
}

/// Decorates a `GenotypeBatchSource` with reference-aware allele relabeling.
///
/// Skipped variants are dropped from the batch; tallies merge into `report`.
pub struct ReferenceAligningSource<S: GenotypeBatchSource> {
    inner: S,
    aligner: Arc<dyn AlleleAligner>,
    /// Optional FASTA reference. `None` when orientation comes solely from the
    /// variant id (`--ref-from-id`) or an explicit `--bim-ref-allele a1|a2`
    /// declaration; the aligner receives `None` and orients without a span
    /// lookup.
    reference: Option<Arc<dyn ReferenceGenome>>,
    report: Arc<ConversionReportAccumulator>,
    unaligned_policy: ReferenceUnalignedVariants,
}

impl<S: GenotypeBatchSource> ReferenceAligningSource<S> {
    pub fn wrap(
        inner: S,
        aligner: Arc<dyn AlleleAligner>,
        reference: Option<Arc<dyn ReferenceGenome>>,
        report: Arc<ConversionReportAccumulator>,
        unaligned_policy: ReferenceUnalignedVariants,
    ) -> Self {
        Self {
            inner,
            aligner,
            reference,
            report,
            unaligned_policy,
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    fn align_batch(&self, batch: GenotypeBatch) -> GenotypeBatch {
        let input_rows = batch.len();
        if input_rows == 0 {
            return batch;
        }

        let aligner = Arc::clone(&self.aligner);
        let reference = self.reference.clone();
        let unaligned_policy = self.unaligned_policy;

        let outcomes: Vec<(AlleleAlignment, ObservedAlleles)> = batch
            .rows
            .par_iter()
            .with_min_len(ROW_PAR_THRESHOLD)
            .map(|row| {
                let observed = ObservedAlleles::from_provisional_metadata(row.metadata());
                let alignment = aligner.align(&observed, reference.as_deref(), unaligned_policy);
                (alignment, observed)
            })
            .collect();

        let mut kept_rows = Vec::with_capacity(input_rows);
        let mut batch_report = BatchAlignmentReport::default();

        for ((alignment, observed), mut row) in outcomes.into_iter().zip(batch.rows.into_iter()) {
            match alignment {
                AlleleAlignment::Kept(ref kept) => {
                    let encoded_allele_is_alt = kept.encoded_allele_is_alt;
                    let provenance = kept.provenance;
                    alignment.apply_to_metadata(row.metadata_mut());
                    let variant_id = row.metadata().id.clone();
                    let encoded_flip = row.orientation().encoded_allele_flip;
                    row.set_orientation(VariantOrientation {
                        encoded_allele_is_alt,
                        encoded_allele_flip: encoded_flip,
                    });
                    row.genotype_mut().variant_id = variant_id;
                    match provenance {
                        KeptProvenance::Aligned(status) => {
                            *batch_report.kept_by_status.entry(status).or_insert(0) += 1;
                        }
                        KeptProvenance::Fallback(exception) => {
                            *batch_report
                                .fallback_by_exception
                                .entry(exception)
                                .or_insert(0) += 1;
                        }
                    }
                    kept_rows.push(row);
                }
                AlleleAlignment::Skip(reason) => {
                    *batch_report.skip_counts.entry(reason).or_insert(0) += 1;
                    batch_report.skipped_variants.push(SkippedVariant {
                        chrom: observed.chrom,
                        pos: observed.pos,
                        a1: observed.a1,
                        a2: observed.a2,
                        reason,
                    });
                }
            }
        }

        self.report.merge_batch(batch_report, input_rows);
        GenotypeBatch::new(kept_rows)
    }
}

impl<S: GenotypeBatchSource> GenotypeBatchSource for ReferenceAligningSource<S> {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let batch = self.inner.next_batch(chrom, start, count)?;
        Ok(self.align_batch(batch))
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

    fn hard_calls(&self) -> Option<HardCallRule> {
        self.inner.hard_calls()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::convert::PlinkAlleleAligner;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_genotype_io::parquet_utils::genotype_source::{
        GenotypeBatch, GenotypeBatchSource,
    };

    struct FixedReference {
        base: char,
    }

    impl ReferenceGenome for FixedReference {
        fn reference_span_at(&self, _chrom: &str, _pos: u32, len: usize) -> Option<String> {
            Some(std::iter::repeat_n(self.base, len).collect())
        }
    }

    #[test]
    fn keep_status_and_bool_stay_consistent() {
        for status in [
            AlignmentStatus::NoReference,
            AlignmentStatus::Aligned,
            AlignmentStatus::Swapped,
        ] {
            let alignment = AlleleAlignment::keep("G".into(), "A".into(), status);
            if let AlleleAlignment::Kept(kept) = alignment {
                assert_eq!(kept.encoded_allele_is_alt, status.encoded_allele_is_alt());
                assert_eq!(kept.provenance, KeptProvenance::Aligned(status));
            } else {
                panic!("expected Kept");
            }
        }
    }

    /// Provisional metadata (A1=alt, A2=ref) at chr1:100 with the given prior
    /// `reference_alignment` annotation.
    fn metadata_with_annotation(prior: Option<&str>) -> VariantMetadata {
        let mut md = VariantMetadata::provisional_plink(
            "chr1".into(),
            100,
            "chr1:100:G:A".into(),
            "A".into(),
            "G".into(),
        );
        md.info.reference_alignment = prior.map(str::to_string);
        md
    }

    #[test]
    fn apply_to_metadata_relabels_and_annotates_only_fallback() {
        // Aligned/Swapped/NoReference relabel REF/ALT + id and leave the
        // annotation unset.
        for status in [
            AlignmentStatus::NoReference,
            AlignmentStatus::Aligned,
            AlignmentStatus::Swapped,
        ] {
            let mut md = metadata_with_annotation(None);
            AlleleAlignment::keep("G".into(), "A".into(), status).apply_to_metadata(&mut md);
            assert_eq!(md.ref_allele, "G");
            assert_eq!(md.alt_allele, "A");
            assert_eq!(md.id, "chr1:100:G:A");
            assert_eq!(
                md.info.reference_alignment, None,
                "{status:?} must not annotate reference_alignment"
            );
        }

        // Fallback records the exception string.
        let mut md = metadata_with_annotation(None);
        AlleleAlignment::fallback("G".into(), "A".into(), true, SkipReason::Mismatch)
            .apply_to_metadata(&mut md);
        assert_eq!(md.info.reference_alignment.as_deref(), Some("Mismatch"));
    }

    /// Regression: on roar re-convert, a row that was a fallback on pass 1 but
    /// becomes reference-confirmed on pass 2 must clear the stale annotation so
    /// `info.reference_alignment` cannot contradict `kept_by_status`.
    #[test]
    fn apply_to_metadata_clears_stale_fallback_annotation_when_aligned() {
        let mut md = metadata_with_annotation(Some("Mismatch"));
        AlleleAlignment::keep("G".into(), "A".into(), AlignmentStatus::Aligned)
            .apply_to_metadata(&mut md);
        assert_eq!(
            md.info.reference_alignment, None,
            "aligned outcome must clear the prior fallback annotation"
        );
    }

    #[test]
    fn apply_to_metadata_skip_is_noop() {
        let mut md = metadata_with_annotation(Some("Ambiguous"));
        let before = md.clone();
        AlleleAlignment::Skip(SkipReason::Multiallelic).apply_to_metadata(&mut md);
        assert_eq!(md.ref_allele, before.ref_allele);
        assert_eq!(md.alt_allele, before.alt_allele);
        assert_eq!(md.id, before.id);
        assert_eq!(md.info.reference_alignment, before.info.reference_alignment);
    }

    use empiroar_genotype_io::parquet_utils::OrientedVariantRow;

    struct AgGenotypeSource;

    impl GenotypeBatchSource for AgGenotypeSource {
        fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
            let mut rows = Vec::new();
            for i in 0..count {
                let pos = 100_000 + (start + i) as u32;
                let id = format!("{}:{}:A:G", chrom, pos);
                rows.push(OrientedVariantRow::provisional_plink(
                    chrom.to_string(),
                    pos,
                    id.clone(),
                    "A".into(),
                    "G".into(),
                    ETXRoaringGenotype::new(id),
                ));
            }
            Ok(GenotypeBatch::new(rows))
        }

        fn get_chromosomes(&self) -> Vec<String> {
            vec!["chr1".into()]
        }

        fn get_variants_per_chrom(&self, _chrom: &str) -> usize {
            10
        }

        fn get_sample_ids(&self) -> Vec<String> {
            vec!["s1".into()]
        }
    }

    #[test]
    fn decorator_filters_skips_and_relabels_kept_rows() {
        let inner = AgGenotypeSource;
        let report = Arc::new(ConversionReportAccumulator::new());
        let reference: Arc<dyn ReferenceGenome> = Arc::new(FixedReference { base: 'G' });
        let aligner: Arc<dyn AlleleAligner> = Arc::new(PlinkAlleleAligner::default());
        let decorator = ReferenceAligningSource::wrap(
            inner,
            aligner,
            Some(reference),
            Arc::clone(&report),
            ReferenceUnalignedVariants::Drop,
        );

        let batch = decorator.next_batch("chr1", 0, 10).unwrap();
        assert_eq!(batch.len(), 10);
        for row in &batch.rows {
            let md = row.metadata();
            assert_eq!(md.ref_allele, "G");
            assert_eq!(md.alt_allele, "A");
            assert!(row.orientation().encoded_allele_is_alt);
        }

        let summary = report.finish();
        assert_eq!(summary.total_input, 10);
        assert_eq!(summary.total_kept, 10);
        assert_eq!(summary.total_skipped, 0);
        assert!(!summary.skipped_variants_truncated);
    }

    #[test]
    fn default_accumulator_matches_new_and_reports_empty() {
        // `Default` must be equivalent to `new()`: a fresh accumulator with
        // no merged batches finishes to an all-zero report.
        let report = ConversionReportAccumulator::default().finish();
        assert_eq!(report.total_input, 0);
        assert_eq!(report.total_kept, 0);
        assert_eq!(report.total_skipped, 0);
        assert!(report.skipped_variants.is_empty());
        assert!(!report.skipped_variants_truncated);
    }

    #[test]
    fn conversion_report_caps_skipped_variant_details() {
        let acc = ConversionReportAccumulator::new();
        let mut batch = BatchAlignmentReport::default();
        let excess = SKIPPED_VARIANTS_SAMPLE_LIMIT + 5;
        *batch.skip_counts.entry(SkipReason::Mismatch).or_insert(0) = excess;
        batch.skipped_variants = (0..excess)
            .map(|i| SkippedVariant {
                chrom: "chr1".into(),
                pos: i as u32 + 1,
                a1: "A".into(),
                a2: "G".into(),
                reason: SkipReason::Mismatch,
            })
            .collect();
        acc.merge_batch(batch, excess);

        let report = acc.finish();
        assert_eq!(report.total_skipped, excess);
        assert_eq!(report.skipped_variants.len(), SKIPPED_VARIANTS_SAMPLE_LIMIT);
        assert!(report.skipped_variants_truncated);
    }

    #[test]
    fn conversion_report_caps_across_multiple_batches() {
        let acc = ConversionReportAccumulator::new();
        for batch_idx in 0..2 {
            let mut batch = BatchAlignmentReport::default();
            let batch_skips = 600;
            *batch.skip_counts.entry(SkipReason::Mismatch).or_insert(0) += batch_skips;
            batch.skipped_variants = (0..batch_skips)
                .map(|i| SkippedVariant {
                    chrom: "chr1".into(),
                    pos: batch_idx * 1000 + i as u32 + 1,
                    a1: "A".into(),
                    a2: "G".into(),
                    reason: SkipReason::Mismatch,
                })
                .collect();
            acc.merge_batch(batch, batch_skips);
        }

        let report = acc.finish();
        assert_eq!(report.total_skipped, 1200);
        assert_eq!(report.skipped_variants.len(), SKIPPED_VARIANTS_SAMPLE_LIMIT);
        assert!(report.skipped_variants_truncated);
    }

    #[test]
    fn conversion_report_serializes_truncated_flag() {
        let report = ConversionReport {
            kept_by_status: HashMap::new(),
            skip_counts: HashMap::from([(SkipReason::Mismatch, 1200)]),
            fallback_by_exception: HashMap::new(),
            skipped_variants: Vec::new(),
            skipped_variants_truncated: true,
            total_input: 1200,
            total_kept: 0,
            total_skipped: 1200,
        };

        let json = serde_json::to_string(&report).expect("serialize");
        assert!(json.contains("\"skipped_variants_truncated\":true"));

        let parsed: ConversionReport = serde_json::from_str(&json).expect("deserialize");
        assert!(parsed.skipped_variants_truncated);
        assert_eq!(parsed.total_skipped, 1200);
    }
}
