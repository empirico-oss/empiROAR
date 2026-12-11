//! LD pair parquet schema, batch materialization, and chromosome completion.
//!
//! Owns the output backend (`single file` or `chrom=` shards), the column
//! layout, and the close/cancellation contract. The scan and the
//! inter-chromosomal sink append through this surface; they do not open
//! parquet writers themselves.

use std::collections::HashSet;
use std::io;
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, StringBuilder};
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;

use crate::ld_prune::{DenseFastPath, PackMode, R2BoundSkip};
use crate::ld_stream::{
    pair_ld_metrics_icld, pair_ld_metrics_signed_icld, pair_ld_metrics_signed_with_planes,
    pair_ld_metrics_with_planes, pair_r2_icld, pair_r2_with_planes, PairCounters, PreparedVariant,
};
use crate::sharded_sink::{
    append_output_batch, is_output_error, output_error, LdPairWriter, SingleFileWriter,
};
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_core::roaring_bit_counts::LdSign;
use empiroar_parquet::{
    CancellationClose, ParallelParquetSink, ParquetWriteOptions, PartitionedShardSink,
};
use serde::{Deserialize, Serialize};

use super::config::LdMetrics;

/// Splits a `chr:pos:ref:alt` variant id into its `(ref, alt)` alleles.
///
/// Returns `("", "")` when the id does not have the canonical four
/// colon-delimited fields; extended-metrics output then carries empty allele
/// strings rather than failing the run.
pub(super) fn parse_ref_alt(variant_id: &str) -> (&str, &str) {
    let mut parts = variant_id.rsplitn(3, ':');
    let alt = parts.next().unwrap_or("");
    let ref_allele = parts.next().unwrap_or("");
    // `parts.next()` here is the `chr:pos` remainder; ignore it. Guard against
    // ids with fewer than the expected fields.
    if parts.next().is_none() || ref_allele.is_empty() {
        return ("", "");
    }
    (ref_allele, alt)
}

/// Evaluate a pair's `(r², D', sign)` under the requested metrics and mode.
///
/// The `(r², D')` values are bit-identical across `need_signed` on the same
/// inputs. `sign` is [`LdSign::Zero`] unless `need_signed` is set (classic
/// runs never read it). `need_signed` is set either by extended-metrics output
/// (which emits `r_signed` / `dprime_signed`) or by a signed `D'` filter gate
/// (`window_dprime_minor` / `window_dprime_signed`); both need the covariance
/// direction, which the r²-only kernels discard.
#[inline]
pub(super) fn compute_pair_metrics(
    vi: &PreparedVariant,
    vj: &PreparedVariant,
    total_samples: u32,
    metrics: LdMetrics,
    need_signed: bool,
) -> (f64, f64, LdSign) {
    compute_pair_metrics_with(vi, vj, total_samples, metrics, need_signed, false)
}

/// ICLD uses packed planes whenever they exist (no 4096-carrier gate).
pub(super) fn compute_pair_metrics_icld(
    vi: &PreparedVariant,
    vj: &PreparedVariant,
    total_samples: u32,
    metrics: LdMetrics,
    need_signed: bool,
) -> (f64, f64, LdSign) {
    compute_pair_metrics_with(vi, vj, total_samples, metrics, need_signed, true)
}

fn compute_pair_metrics_with(
    vi: &PreparedVariant,
    vj: &PreparedVariant,
    total_samples: u32,
    metrics: LdMetrics,
    need_signed: bool,
    icld: bool,
) -> (f64, f64, LdSign) {
    if need_signed {
        let (r2, d_prime, sign) = if icld {
            pair_ld_metrics_signed_icld(vi, vj, total_samples)
        } else {
            pair_ld_metrics_signed_with_planes(vi, vj, total_samples)
        };
        // r²-only runs still emit r_signed but not dprime_signed; zero the D'
        // magnitude so an r²-only extended run does not surface a D' column.
        let d_prime = if metrics.emits_dprime() { d_prime } else { 0.0 };
        (r2, d_prime, sign)
    } else {
        match metrics {
            LdMetrics::R2 => {
                let r2 = if icld {
                    pair_r2_icld(vi, vj, total_samples)
                } else {
                    pair_r2_with_planes(vi, vj, total_samples)
                };
                (r2, 0.0, LdSign::Zero)
            }
            LdMetrics::R2Dprime => {
                let (r2, d_prime) = if icld {
                    pair_ld_metrics_icld(vi, vj, total_samples)
                } else {
                    pair_ld_metrics_with_planes(vi, vj, total_samples)
                };
                (r2, d_prime, LdSign::Zero)
            }
        }
    }
}

/// Per-locus frequency of the *stored* ALT slot over the variant's own observed
/// (non-missing) samples. On a minor-allele-encoded dataset the stored slot is
/// the minor allele, so this is not the original-ALT frequency; use
/// [`variant_orig_alt_freq`] for the minor-allele decision. Returns `0.0` when
/// the variant has no observed samples (degenerate; such a pair yields
/// `LdSign::Zero` from the kernel anyway).
#[inline]
fn variant_stored_alt_freq(v: &PreparedVariant, total_samples: u32) -> f64 {
    let observed = (total_samples as u64).saturating_sub(v.aggs.miss_ct);
    if observed == 0 {
        return 0.0;
    }
    (v.aggs.het_ct as f64 + 2.0 * v.aggs.alt_ct as f64) / (2.0 * observed as f64)
}

/// Per-locus frequency of the *original* ALT allele over the variant's observed
/// (non-missing) samples, computed on the **analyzed subset**.
///
/// The stored aggregates count the stored ALT slot, which is the minor allele on
/// a minor-allele-encoded dataset; when the stored slot is the complement of the
/// original ALT (`requires_complement`), the original-ALT frequency is
/// `1 - stored_freq`. Missingness is orientation-invariant, so `observed` is the
/// same either way. This is the frequency used to decide which allele is the
/// *subset* minor for `window_dprime_minor` re-referencing, so the minor
/// decision follows the analyzed subset rather than the full-cohort storage
/// orientation.
#[inline]
fn variant_orig_alt_freq(
    v: &PreparedVariant,
    total_samples: u32,
    requires_complement: bool,
) -> f64 {
    let stored = variant_stored_alt_freq(v, total_samples);
    if requires_complement {
        1.0 - stored
    } else {
        stored
    }
}

/// Convert a pair's *stored-slot* composite sign into the two referenced signs
/// the reporter needs, given the dataset's storage `coding`:
///
/// - `alt_sign` — referenced to the **original ALT** allele. The kernel sign is
///   relative to whichever dosage sits in each variant's stored ALT slot;
///   flipping it by the XOR of the two loci's `requires_alt_complement` recovers
///   the original-ALT direction. Drives `r_signed` / `dprime_signed` and the
///   `window_dprime_signed` gate, so those outputs are original-ALT-centric
///   regardless of minor-allele encoding.
/// - `minor_sign` — referenced to the **subset minor** allele, decided from the
///   original-ALT frequency over the analyzed subset ([`variant_orig_alt_freq`]),
///   so the minor decision follows the analyzed subset rather than the
///   full-cohort storage orientation. Only computed when `need_minor` is set
///   (the `window_dprime_minor` gate is active or extended metrics are on, since
///   the minor-referenced `phase` / `aaf*` columns require it), else
///   [`LdSign::Zero`].
///
/// Also returns the two per-variant **original-ALT** allele frequencies over the
/// analyzed subset (`aaf_i`, `aaf_j`); these are the same values used for the
/// minor decision and are emitted as the `aaf1` / `aaf2` columns. They are `0.0`
/// when `need_minor` is false (classic runs never read them).
#[inline]
pub(super) fn referenced_signs(
    stored_sign: LdSign,
    vi: &PreparedVariant,
    vj: &PreparedVariant,
    total_samples: u32,
    coding: DatasetGenotypeCoding,
    need_minor: bool,
) -> (LdSign, LdSign, f64, f64) {
    let flip_i = coding.requires_alt_complement(&vi.genotype);
    let flip_j = coding.requires_alt_complement(&vj.genotype);
    let alt_sign = stored_sign.alt_referenced(flip_i, flip_j);
    if need_minor {
        let aaf_i = variant_orig_alt_freq(vi, total_samples, flip_i);
        let aaf_j = variant_orig_alt_freq(vj, total_samples, flip_j);
        let minor_sign = alt_sign.minor_referenced(aaf_i, aaf_j);
        (alt_sign, minor_sign, aaf_i, aaf_j)
    } else {
        (alt_sign, LdSign::Zero, 0.0, 0.0)
    }
}

/// The full coupled-haplotype string for an extended-metrics row, framed on the
/// **minor** allele at each locus (PLINK 1.9 `--r2 in-phase` parity).
///
/// PLINK counts the minor allele (`A1`) at both loci and prints the two
/// haplotypes as `hap1_a1 hap1_a2 / hap2_a1 hap2_a2`, where `hap1` couples the
/// two minor alleles when they are positively associated. This mirrors that:
///
/// - the minor allele at each locus is decided from its original-ALT subset
///   frequency (`aaf`): ALT is minor iff `aaf <= 0.5`, matching
///   [`LdSign::minor_referenced`]'s `> 0.5` major-flip convention;
/// - `minor_sign` is the minor-referenced composite-LD direction:
///   - `Positive` -> `"{minor1}{minor2}/{other1}{other2}"` (minor alleles
///     co-inherited on the first haplotype);
///   - `Negative` -> `"{minor1}{other2}/{other1}{minor2}"`;
///   - `Zero` (degenerate / no covariance) -> `""` (no phase to report).
///
/// `other{1,2}` is the non-minor allele at each locus.
pub(super) fn phase_haplotypes(
    minor_sign: LdSign,
    ref1: &str,
    alt1: &str,
    aaf1: f64,
    ref2: &str,
    alt2: &str,
    aaf2: f64,
) -> String {
    // ALT is the minor allele iff its frequency is `<= 0.5` (the `0.5` tie keeps
    // ALT as minor, matching `minor_referenced`).
    let (minor1, other1) = if aaf1 <= 0.5 {
        (alt1, ref1)
    } else {
        (ref1, alt1)
    };
    let (minor2, other2) = if aaf2 <= 0.5 {
        (alt2, ref2)
    } else {
        (ref2, alt2)
    };
    match minor_sign {
        LdSign::Positive => format!("{minor1}{minor2}/{other1}{other2}"),
        LdSign::Negative => format!("{minor1}{other2}/{other1}{minor2}"),
        LdSign::Zero => String::new(),
    }
}

/// Per-pair output row; variant IDs are kept as indices into the wave's
/// resident buffer so the hot loop never allocates strings.
#[derive(Clone, Copy)]
pub(super) struct PairRow {
    pub(super) left_idx: u32,
    pub(super) right_idx: u32,
    pub(super) r2: f64,
    pub(super) d_prime: f64,
    /// ALT-referenced composite-LD direction. Drives `r_signed` / `dprime_signed`
    /// (kept in the original-ALT frame for GWAS composability). Only populated
    /// (non-`Zero`) when the run is in extended-metrics mode; classic runs leave
    /// it `Zero` and never read it.
    pub(super) sign: LdSign,
    /// Minor-allele-referenced composite-LD direction. Drives the minor-frame
    /// `phase` haplotype string (PLINK `--r2 in-phase` parity). Populated only in
    /// extended-metrics mode (or when the `window_dprime_minor` gate is active);
    /// `Zero` otherwise.
    pub(super) minor_sign: LdSign,
    /// Original-ALT allele frequency of `variant1` over the analyzed subset.
    /// Emitted as `aaf1`; also the value the minor decision was made from.
    pub(super) aaf1: f64,
    /// Original-ALT allele frequency of `variant2` over the analyzed subset.
    /// Emitted as `aaf2`.
    pub(super) aaf2: f64,
}

/// The per-pair metric payload for an inter-chromosomal (tranche-streamed) row.
///
/// It is the [`PairRow`] fields *without* the buffer indices: the streaming
/// scan pairs it with a `(a_local, b_local)` index into the two resident
/// tranches, so the variant IDs are resolved at batch-build time from the
/// tranche slices rather than a single shared buffer.
#[derive(Clone, Copy)]
pub(super) struct InterPairMetric {
    pub(super) r2: f64,
    pub(super) d_prime: f64,
    pub(super) sign: LdSign,
    pub(super) minor_sign: LdSign,
    pub(super) aaf1: f64,
    pub(super) aaf2: f64,
}

/// Output-shape options that control which columns the pairs parquet carries.
///
/// Derived once from [`LDConfig`] and threaded to [`make_ld_schema`] and
/// [`build_pair_metric_batch`] so the schema and the row builder cannot drift.
#[derive(Debug, Clone, Copy)]
pub(super) struct EmitOptions {
    /// Emit `r_signed` (+ `dprime_signed` when D' is computed), the
    /// minor-referenced coupled-haplotype string `phase`, and the per-variant
    /// original-ALT subset frequencies `aaf1` / `aaf2`.
    pub(super) extended: bool,
    /// Emit `index_variant` / `neighbor_variant` identity columns (only set in
    /// index-variant mode, and only when `extended` is also set).
    pub(super) index_identity: bool,
}

/// Per-chromosome counters surfaced in the run summary.
///
/// `input` is the pre-QC decoded variant count (before `--min-mac` /
/// `--min-maf` / missingness / monomorphic filtering) so operators can see
/// how many variants a filter removed; `qc_pass` is the surviving count that
/// entered the window scan. `unique_variants` is the set of chromosome-global
/// variant ordinals that appear as an endpoint of at least one *emitted*
/// (gate-passing) pair — the "N distinct variants across M pairs" figure PLINK
/// surfaces. The ordinal is `interior_base + buf_index`, which is stable and
/// contiguous across waves (the halo continues the position-ordered sequence
/// into the next wave's interior), so a variant seen as a halo right endpoint
/// in one wave and an interior left endpoint in the next dedups to one entry.
#[derive(Debug, Clone, Default)]
pub(super) struct ChromCounters {
    pub(super) input: usize,
    pub(super) qc_pass: usize,
    pub(super) pairs_emitted: usize,
    pub(super) pair_counters: PairCounters,
    pub(super) r2_bound_skipped: u64,
    pub(super) unique_variants: HashSet<u32>,
}

impl ChromCounters {
    /// Numeric fields only. Genome-wide aggregation sums per-chromosome
    /// `unique_variants.len()` instead of merging the ordinal sets: ordinals
    /// restart per chromosome and would collide.
    pub(super) fn add_counts(&mut self, other: &ChromCounters) {
        self.input += other.input;
        self.qc_pass += other.qc_pass;
        self.pairs_emitted += other.pairs_emitted;
        self.pair_counters.merge(&other.pair_counters);
        self.r2_bound_skipped += other.r2_bound_skipped;
    }

    pub(super) fn add(&mut self, other: &ChromCounters) {
        self.add_counts(other);
        self.unique_variants
            .extend(other.unique_variants.iter().copied());
    }
}

/// Per-chromosome statistics written into the run summary.
#[derive(Debug, Clone, Default, Serialize, Deserialize)]
pub struct LdChromosomeStats {
    pub chromosome: String,
    /// Pre-QC decoded variant count on this chromosome (before `--min-mac` /
    /// `--min-maf` / missingness / monomorphic filtering).
    #[serde(default)]
    pub input: usize,
    pub qc_pass: usize,
    /// Variants removed by QC on this chromosome (`input - qc_pass`).
    #[serde(default)]
    pub dropped_qc: usize,
    pub pairs_emitted: usize,
    /// Distinct variants appearing as an endpoint of at least one emitted pair.
    #[serde(default)]
    pub unique_variants: usize,
    pub comparisons: u64,
    pub dense_packed_pairs: u64,
    pub dense_packed_missing_pairs: u64,
    pub bitset_missing_pairs: u64,
    pub sparse_pairs: u64,
    pub r2_bound_skipped: u64,
}

/// Aggregate summary returned by [`calculate_ld`] / [`calculate_ld_from_parquet`].
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct LdReportSummary {
    pub window_kb: u32,
    pub window_variants: usize,
    /// Optional r² gate. `None` means r² did not participate in emission
    /// (the run was gated on `window_dprime*` alone).
    pub window_r2: Option<f64>,
    /// Unsigned `|D'|` OR gate, if set (see [`LDConfig::window_dprime`]).
    #[serde(default)]
    pub window_dprime: Option<f64>,
    /// Minor-referenced signed `D'` OR gate, if set.
    #[serde(default)]
    pub window_dprime_minor: Option<f64>,
    /// ALT-referenced signed `D'` OR gate, if set.
    #[serde(default)]
    pub window_dprime_signed: Option<f64>,
    pub metrics: LdMetrics,
    pub dense_fast_path: DenseFastPath,
    pub dense_fast_path_enabled: bool,
    pub pack_mode: PackMode,
    pub sample_count_for_ld: u32,
    /// Total pre-QC decoded variants across scanned chromosomes.
    #[serde(default)]
    pub total_input: usize,
    /// Total variants removed by QC across scanned chromosomes
    /// (`total_input - total_qc_pass`).
    #[serde(default)]
    pub total_dropped_qc: usize,
    /// Total variants that survived QC and entered the window scan.
    #[serde(default)]
    pub total_qc_pass: usize,
    pub total_pairs: usize,
    /// Total distinct variants appearing in at least one emitted pair, summed
    /// over chromosomes (chromosomes are disjoint, so no cross-chromosome
    /// double counting).
    #[serde(default)]
    pub total_unique_variants: usize,
    pub total_comparisons: u64,
    pub total_r2_bound_skipped: u64,
    pub r2_bound_skip: R2BoundSkip,
    /// Number of distinct index variants requested (0 for a classic
    /// all-by-all run).
    #[serde(default)]
    pub index_variants_requested: usize,
    /// Number of requested index variants that were resident and QC-passing.
    #[serde(default)]
    pub index_variants_matched: usize,
    /// Requested index variant IDs that never appeared (absent from the input
    /// or dropped by QC), sorted for determinism.
    #[serde(default)]
    pub index_variants_missing: Vec<String>,
    pub per_chromosome: Vec<LdChromosomeStats>,
    pub elapsed_seconds: f64,
    pub package_version: String,
    /// Sharded chromosomes left unread because `append-skip-existing` found
    /// parquet already there. `0` on the single-file path and when the mode
    /// did not skip.
    #[serde(default)]
    pub skipped_partitions: usize,
}

/// The reporter's output backend, chosen once from `partition_shard_rows`.
///
/// Both variants expose the same `chrom_writer` / `close` surface so the
/// per-chromosome scan is agnostic to the output shape. `Single` keeps the
/// historical one-flat-file behavior (a shared [`ParallelParquetSink`]);
/// `Sharded` writes `chrom=<C>/part-NNNN.parquet` shards via the generic
/// [`PartitionedShardSink`].
pub(super) enum LdOutput {
    Single(ParallelParquetSink),
    Sharded(PartitionedShardSink),
}

impl LdOutput {
    fn create(
        output_uri: &str,
        storage: Arc<dyn empiroar_storage::StorageBackend>,
        schema: Arc<Schema>,
        partition_shard_rows: u64,
        write_mode: empiroar_storage::WriteMode,
    ) -> io::Result<Self> {
        if partition_shard_rows == 0 {
            crate::ld_output_policy::prepare_single_file(storage.as_ref(), output_uri, write_mode)?;
            Ok(LdOutput::Single(ParallelParquetSink::create(
                output_uri,
                storage,
                schema,
                &ParquetWriteOptions::default(),
            )?))
        } else {
            Ok(LdOutput::Sharded(PartitionedShardSink::create_with_mode(
                output_uri,
                storage,
                "chrom",
                schema,
                ParquetWriteOptions::default(),
                partition_shard_rows,
                write_mode,
            )?))
        }
    }
}

pub(super) fn open_ld_output(
    output_uri: &str,
    storage: Arc<dyn empiroar_storage::StorageBackend>,
    schema: Arc<Schema>,
    partition_shard_rows: u64,
    write_mode: empiroar_storage::WriteMode,
) -> io::Result<LdOutput> {
    LdOutput::create(
        output_uri,
        storage,
        schema,
        partition_shard_rows,
        write_mode,
    )
}

impl LdOutput {
    /// A per-chromosome writer. For the single-file backend every chromosome
    /// borrows the one shared sink; for the sharded backend each chromosome
    /// gets its own rolling shard writer under `chrom=<C>/`.
    /// `Send` because the inter-chromosomal report opens the writer from a
    /// rayon worker and appends to it from many. Both implementations already
    /// satisfy it; the bound only makes that a checked requirement.
    pub(super) fn chrom_writer(
        &self,
        chrom: &str,
    ) -> io::Result<Option<Box<dyn LdPairWriter + Send + '_>>> {
        match self {
            LdOutput::Single(sink) => Ok(Some(Box::new(SingleFileWriter::new(sink)))),
            LdOutput::Sharded(sink) => match sink.partition_writer(chrom) {
                Ok(writer) => Ok(Some(Box::new(writer))),
                Err(err) if err.kind() == io::ErrorKind::AlreadyExists => {
                    log::info!("LD report: skipping chromosome {chrom} (append-skip-existing)");
                    Ok(None)
                }
                Err(err) => Err(err),
            },
        }
    }

    /// Finalize the backend. The sharded backend's shards are already closed by
    /// each chromosome's `LdPairWriter::finish`; only the shared single file
    /// needs an explicit close here.
    fn close(self) -> io::Result<()> {
        match self {
            LdOutput::Single(sink) => sink.close(),
            LdOutput::Sharded(_) => Ok(()),
        }
    }

    fn close_for_cancellation(self) -> io::Result<CancellationClose> {
        match self {
            LdOutput::Single(sink) => sink.close_for_cancellation(),
            LdOutput::Sharded(sink) => {
                sink.stop_accepting()?;
                Ok(CancellationClose::Cancelled)
            }
        }
    }
}

pub(super) fn complete_chromosome<T>(
    writer: Box<dyn LdPairWriter + '_>,
    result: io::Result<T>,
    mut is_cancelled: impl FnMut() -> bool,
) -> io::Result<Option<T>> {
    match result {
        Err(error) if error.kind() == io::ErrorKind::Interrupted => {
            match writer.close_for_cancellation()? {
                CancellationClose::Cancelled => {}
            }
            Err(error)
        }
        Err(error) if is_output_error(&error) => {
            writer.finish()?;
            Err(error)
        }
        Err(error) => {
            log::error!("LD report: tolerated chromosome computation error: {error}");
            writer.finish()?;
            Ok(None)
        }
        Ok(_value) if is_cancelled() => {
            match writer.close_for_cancellation()? {
                CancellationClose::Cancelled => {}
            }
            Err(empiroar_core::cancel::cancelled_io())
        }
        Ok(value) => {
            writer.finish()?;
            if is_cancelled() {
                Err(empiroar_core::cancel::cancelled_io())
            } else {
                Ok(Some(value))
            }
        }
    }
}

pub(super) fn write_output_chunks<T>(
    writer: &mut dyn LdPairWriter,
    rows: &[T],
    chunk_rows: usize,
    mut build_batch: impl FnMut(&[T]) -> io::Result<RecordBatch>,
    mut is_cancelled: impl FnMut() -> bool,
) -> io::Result<()> {
    debug_assert!(chunk_rows > 0);
    for chunk in rows.chunks(chunk_rows) {
        if is_cancelled() {
            return Err(empiroar_core::cancel::cancelled_io());
        }
        let batch = build_batch(chunk)?;
        if is_cancelled() {
            return Err(empiroar_core::cancel::cancelled_io());
        }
        append_output_batch(writer, &batch)?;
    }
    Ok(())
}

pub(super) fn complete_output<T>(
    output: LdOutput,
    result: io::Result<T>,
    mut is_cancelled: impl FnMut() -> bool,
) -> io::Result<T> {
    match result {
        Ok(_value) if is_cancelled() => {
            match output.close_for_cancellation()? {
                CancellationClose::Cancelled => {}
            }
            Err(empiroar_core::cancel::cancelled_io())
        }
        Ok(value) => {
            output.close()?;
            if is_cancelled() {
                Err(empiroar_core::cancel::cancelled_io())
            } else {
                Ok(value)
            }
        }
        Err(error) if error.kind() == io::ErrorKind::Interrupted => {
            match output.close_for_cancellation()? {
                CancellationClose::Cancelled => {}
            }
            Err(error)
        }
        Err(error) => {
            output.close()?;
            Err(error)
        }
    }
}

#[cfg(test)]
mod writer_finalization_tests {
    use super::*;
    use arrow::array::Int32Array;
    use empiroar_parquet::{ParquetWriteOptions, RollingShardWriter};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    use std::fs::File;
    use std::sync::atomic::{AtomicBool, Ordering};

    struct TrackingWriter {
        schema: Arc<Schema>,
        finished: Arc<AtomicBool>,
        cancellation_closed: Arc<AtomicBool>,
        cancel_during_finish: Arc<AtomicBool>,
    }

    struct FooterFailingWriter {
        schema: Arc<Schema>,
    }

    struct CancellingAppendWriter {
        inner: RollingShardWriter,
        appends: Arc<std::sync::atomic::AtomicUsize>,
        cancelled: Arc<AtomicBool>,
        cancellation_closed: Arc<AtomicBool>,
    }

    impl LdPairWriter for CancellingAppendWriter {
        fn schema(&self) -> &Arc<Schema> {
            self.inner.schema()
        }

        fn append_batch(&mut self, batch: &RecordBatch) -> io::Result<()> {
            self.inner.append_batch(batch)?;
            self.appends.fetch_add(1, Ordering::SeqCst);
            self.cancelled.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn finish(self: Box<Self>) -> io::Result<()> {
            self.inner.finish()
        }

        fn close_for_cancellation(self: Box<Self>) -> io::Result<CancellationClose> {
            self.cancellation_closed.store(true, Ordering::SeqCst);
            self.inner.close_for_cancellation()
        }
    }

    impl LdPairWriter for FooterFailingWriter {
        fn schema(&self) -> &Arc<Schema> {
            &self.schema
        }

        fn append_batch(&mut self, _batch: &RecordBatch) -> io::Result<()> {
            Ok(())
        }

        fn finish(self: Box<Self>) -> io::Result<()> {
            Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "injected footer failure",
            ))
        }

        fn close_for_cancellation(self: Box<Self>) -> io::Result<CancellationClose> {
            Err(io::Error::new(
                io::ErrorKind::WriteZero,
                "injected cancellation footer failure",
            ))
        }
    }

    impl LdPairWriter for TrackingWriter {
        fn schema(&self) -> &Arc<Schema> {
            &self.schema
        }

        fn append_batch(&mut self, _batch: &RecordBatch) -> io::Result<()> {
            Ok(())
        }

        fn finish(self: Box<Self>) -> io::Result<()> {
            self.finished.store(true, Ordering::SeqCst);
            self.cancel_during_finish.store(true, Ordering::SeqCst);
            Ok(())
        }

        fn close_for_cancellation(self: Box<Self>) -> io::Result<CancellationClose> {
            self.cancellation_closed.store(true, Ordering::SeqCst);
            Ok(CancellationClose::Cancelled)
        }
    }

    fn tracking_writer(
        cancel_during_finish: Arc<AtomicBool>,
    ) -> (Box<dyn LdPairWriter>, Arc<AtomicBool>, Arc<AtomicBool>) {
        let finished = Arc::new(AtomicBool::new(false));
        let cancellation_closed = Arc::new(AtomicBool::new(false));
        (
            Box::new(TrackingWriter {
                schema: Arc::new(Schema::empty()),
                finished: Arc::clone(&finished),
                cancellation_closed: Arc::clone(&cancellation_closed),
                cancel_during_finish,
            }),
            finished,
            cancellation_closed,
        )
    }

    #[test]
    fn computation_error_is_tolerated_only_after_writer_finishes() {
        let cancellation = Arc::new(AtomicBool::new(false));
        let (writer, finished, _) = tracking_writer(Arc::clone(&cancellation));

        let result =
            complete_chromosome::<()>(writer, Err(io::Error::other("decode failed")), || false)
                .expect("computation error remains tolerated");
        assert!(result.is_none());
        assert!(finished.load(Ordering::SeqCst));
    }

    #[test]
    fn output_error_is_not_downgraded_to_default_chromosome() {
        let cancellation = Arc::new(AtomicBool::new(false));
        let (writer, finished, _) = tracking_writer(Arc::clone(&cancellation));
        let error = output_error(io::Error::other("disk full"));

        let returned = complete_chromosome::<()>(writer, Err(error), || false)
            .expect_err("output error must propagate");
        assert!(is_output_error(&returned));
        assert!(finished.load(Ordering::SeqCst));
    }

    #[test]
    fn batch_materialization_errors_propagate_in_both_output_paths() {
        let invalid_schema = Arc::new(Schema::empty());
        let classic_error = build_pair_metric_batch(
            &invalid_schema,
            &[],
            &[],
            LdMetrics::R2,
            EmitOptions {
                extended: false,
                index_identity: false,
            },
        )
        .expect_err("classic batch must reject an incompatible schema");
        let indexed_error = build_pair_metric_batch_indexed(
            &invalid_schema,
            &[],
            &[],
            LdMetrics::R2,
            EmitOptions {
                extended: false,
                index_identity: true,
            },
            Some(&[]),
        )
        .expect_err("indexed batch must reject an incompatible schema");

        for materialization_error in [classic_error, indexed_error] {
            let cancellation = Arc::new(AtomicBool::new(false));
            let (writer, finished, _) = tracking_writer(cancellation);
            let returned = complete_chromosome::<()>(writer, Err(materialization_error), || false)
                .expect_err("batch materialization failure must propagate");
            assert!(is_output_error(&returned));
            assert!(finished.load(Ordering::SeqCst));
        }
    }

    #[test]
    fn cancellation_after_first_chunk_prevents_second_materialization_and_append() {
        let dir = tempfile::tempdir().expect("temp dir");
        let schema = Arc::new(Schema::new(vec![Field::new(
            "value",
            DataType::Int32,
            false,
        )]));
        let appends = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let materializations = Arc::new(std::sync::atomic::AtomicUsize::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let cancellation_closed = Arc::new(AtomicBool::new(false));
        let mut writer: Box<dyn LdPairWriter> = Box::new(CancellingAppendWriter {
            inner: RollingShardWriter::new(
                dir.path().to_string_lossy().into_owned(),
                empiroar_storage::create_storage_backend(&dir.path().to_string_lossy())
                    .expect("storage"),
                Arc::clone(&schema),
                ParquetWriteOptions::default(),
                1,
            ),
            appends: Arc::clone(&appends),
            cancelled: Arc::clone(&cancelled),
            cancellation_closed: Arc::clone(&cancellation_closed),
        });

        let write_error = write_output_chunks(
            writer.as_mut(),
            &[1usize, 2usize],
            1,
            |_| {
                materializations.fetch_add(1, Ordering::SeqCst);
                RecordBatch::try_new(
                    Arc::clone(&schema),
                    vec![Arc::new(Int32Array::from(vec![1]))],
                )
                .map_err(|error| io::Error::other(error.to_string()))
            },
            || cancelled.load(Ordering::SeqCst),
        )
        .expect_err("second chunk must observe cancellation");
        assert_eq!(write_error.kind(), io::ErrorKind::Interrupted);

        let returned = complete_chromosome::<()>(writer, Err(write_error), || {
            cancelled.load(Ordering::SeqCst)
        })
        .expect_err("cancellation must remain the chromosome result");
        assert_eq!(returned.kind(), io::ErrorKind::Interrupted);
        assert_eq!(materializations.load(Ordering::SeqCst), 1);
        assert_eq!(appends.load(Ordering::SeqCst), 1);
        assert!(cancellation_closed.load(Ordering::SeqCst));
        let shard_count = std::fs::read_dir(dir.path())
            .expect("shard directory")
            .filter_map(Result::ok)
            .filter(|entry| {
                entry.path().extension().and_then(|ext| ext.to_str()) == Some("parquet")
            })
            .count();
        assert_eq!(shard_count, 1, "cancellation must prevent part-0001");
    }

    #[test]
    fn footer_error_replaces_tolerated_computation_result() {
        let writer: Box<dyn LdPairWriter> = Box::new(FooterFailingWriter {
            schema: Arc::new(Schema::empty()),
        });

        let returned = complete_chromosome::<()>(
            writer,
            Err(io::Error::other("tolerable decode failure")),
            || false,
        )
        .expect_err("footer failure must propagate");
        assert_eq!(returned.kind(), io::ErrorKind::WriteZero);
        assert!(returned.to_string().contains("injected footer failure"));
    }

    #[test]
    fn cancellation_footer_error_is_not_hidden_by_interrupted() {
        let writer: Box<dyn LdPairWriter> = Box::new(FooterFailingWriter {
            schema: Arc::new(Schema::empty()),
        });

        let returned =
            complete_chromosome::<()>(writer, Err(empiroar_core::cancel::cancelled_io()), || true)
                .expect_err("footer failure must propagate");
        assert_eq!(returned.kind(), io::ErrorKind::WriteZero);
        assert!(returned
            .to_string()
            .contains("injected cancellation footer failure"));
    }

    #[test]
    fn earlier_chromosome_cancellation_uses_cancellation_close_and_propagates() {
        let cancellation = Arc::new(AtomicBool::new(false));
        let (writer, _, cancellation_closed) = tracking_writer(Arc::clone(&cancellation));

        let returned =
            complete_chromosome::<()>(writer, Err(empiroar_core::cancel::cancelled_io()), || true)
                .expect_err("cancellation must propagate");
        assert_eq!(returned.kind(), io::ErrorKind::Interrupted);
        assert!(cancellation_closed.load(Ordering::SeqCst));
    }

    #[test]
    fn final_chromosome_cancellation_during_finish_cannot_become_success() {
        let cancellation = Arc::new(AtomicBool::new(false));
        let (writer, finished, _) = tracking_writer(Arc::clone(&cancellation));

        let returned =
            complete_chromosome(writer, Ok(7usize), || cancellation.load(Ordering::SeqCst))
                .expect_err("cancellation observed after finish must propagate");
        assert_eq!(returned.kind(), io::ErrorKind::Interrupted);
        assert!(finished.load(Ordering::SeqCst));
    }

    #[test]
    fn flat_output_cancellation_close_writes_readable_footer() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("cancelled-ld.parquet");
        let schema = make_ld_schema(LdMetrics::R2);
        let uri = path.to_string_lossy();
        let storage = empiroar_storage::create_storage_backend(&uri).expect("storage");
        let output = LdOutput::create(
            &uri,
            storage,
            Arc::clone(&schema),
            0,
            empiroar_storage::WriteMode::ErrorIfExists,
        )
        .expect("output");
        let writer = output
            .chrom_writer("1")
            .expect("chrom writer")
            .expect("single-file writer");
        assert_eq!(
            writer
                .close_for_cancellation()
                .expect("stop chromosome writer"),
            CancellationClose::Cancelled
        );
        assert_eq!(
            output.close_for_cancellation().expect("close flat footer"),
            CancellationClose::Cancelled
        );

        let file = File::open(path).expect("flat output exists");
        ParquetRecordBatchReaderBuilder::try_new(file).expect("cancelled output has a footer");
    }

    #[test]
    fn cancellation_before_an_earlier_chromosome_closes_flat_output() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("early-cancelled-ld.parquet");
        let uri = path.to_string_lossy();
        let storage = empiroar_storage::create_storage_backend(&uri).expect("storage");
        let output = LdOutput::create(
            &uri,
            storage,
            make_ld_schema(LdMetrics::R2),
            0,
            empiroar_storage::WriteMode::ErrorIfExists,
        )
        .expect("output");

        let error =
            complete_output::<()>(output, Err(empiroar_core::cancel::cancelled_io()), || true)
                .expect_err("early cancellation must propagate");
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        let file = File::open(path).expect("flat output exists");
        ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("early-cancelled output has a footer");
    }

    #[test]
    fn cancellation_arriving_during_final_output_close_cannot_become_success() {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = dir.path().join("final-cancelled-ld.parquet");
        let uri = path.to_string_lossy();
        let storage = empiroar_storage::create_storage_backend(&uri).expect("storage");
        let output = LdOutput::create(
            &uri,
            storage,
            make_ld_schema(LdMetrics::R2),
            0,
            empiroar_storage::WriteMode::ErrorIfExists,
        )
        .expect("output");
        let checks = std::cell::Cell::new(0usize);

        let error = complete_output(output, Ok(()), || {
            let check = checks.get();
            checks.set(check + 1);
            check > 0
        })
        .expect_err("cancellation observed after close must propagate");
        assert_eq!(error.kind(), io::ErrorKind::Interrupted);
        let file = File::open(path).expect("flat output exists");
        ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("final-cancelled output has a footer");
    }
}

/// Build one Arrow `RecordBatch` from a slice of pair rows (classic /
/// all-by-all path; no index-identity columns). See
/// [`build_pair_metric_batch_indexed`].
pub(super) fn build_pair_metric_batch(
    schema: &Arc<Schema>,
    buf: &[PreparedVariant],
    pairs: &[PairRow],
    metrics: LdMetrics,
    emit: EmitOptions,
) -> io::Result<RecordBatch> {
    build_pair_metric_batch_indexed(schema, buf, pairs, metrics, emit, None)
}

/// Build one Arrow `RecordBatch` from a slice of pair rows.
///
/// Base columns (`variant1`, `variant2`, `r2`, and `dprime` when `metrics`
/// emits it) match the classic PLINK-parity report. When `emit.extended` is
/// set the batch additionally carries `r_signed` (and `dprime_signed` when D'
/// is computed) plus the minor-referenced coupled-haplotype string `phase`
/// (PLINK `--r2 in-phase` parity) and the per-variant original-ALT subset
/// frequencies `aaf1` / `aaf2`. When `emit.index_identity` is set (index-variant
/// mode), `index_variant` / `neighbor_variant` are appended, resolved from
/// `index_flags`. Variant IDs are resolved from `buf[idx].genotype.variant_id`.
pub(super) fn build_pair_metric_batch_indexed(
    schema: &Arc<Schema>,
    buf: &[PreparedVariant],
    pairs: &[PairRow],
    metrics: LdMetrics,
    emit: EmitOptions,
    index_flags: Option<&[bool]>,
) -> io::Result<RecordBatch> {
    let n = pairs.len();
    let mut variant1_builder = StringBuilder::with_capacity(n, n * 16);
    let mut variant2_builder = StringBuilder::with_capacity(n, n * 16);
    let mut r2_builder = Float64Array::builder(n);
    let mut dprime_builder = Float64Array::builder(n);
    let mut r_signed_builder = Float64Array::builder(n);
    let mut dprime_signed_builder = Float64Array::builder(n);
    let mut phase_builder = StringBuilder::with_capacity(n, n * 8);
    let mut aaf1_builder = Float64Array::builder(n);
    let mut aaf2_builder = Float64Array::builder(n);
    let mut index_builder = StringBuilder::with_capacity(n, n * 16);
    let mut neighbor_builder = StringBuilder::with_capacity(n, n * 16);

    let emits_dprime = metrics.emits_dprime();

    for pair in pairs {
        let left = pair.left_idx as usize;
        let right = pair.right_idx as usize;
        let id1 = &buf[left].genotype.variant_id;
        let id2 = &buf[right].genotype.variant_id;
        variant1_builder.append_value(id1);
        variant2_builder.append_value(id2);
        r2_builder.append_value(pair.r2);
        if emits_dprime {
            dprime_builder.append_value(pair.d_prime);
        }

        if emit.extended {
            let mult = pair.sign.multiplier();
            r_signed_builder.append_value(mult * pair.r2.sqrt());
            if emits_dprime {
                dprime_signed_builder.append_value(mult * pair.d_prime);
            }
            let (ref1, alt1) = parse_ref_alt(id1);
            let (ref2, alt2) = parse_ref_alt(id2);
            let phase = phase_haplotypes(
                pair.minor_sign,
                ref1,
                alt1,
                pair.aaf1,
                ref2,
                alt2,
                pair.aaf2,
            );
            phase_builder.append_value(&phase);
            aaf1_builder.append_value(pair.aaf1);
            aaf2_builder.append_value(pair.aaf2);
        }

        if emit.index_identity {
            // Prefer variant1 (the earlier position) as the index when both
            // endpoints are index variants; this is deterministic and the
            // neighbor is always the other endpoint.
            let left_is_index = index_flags.is_some_and(|f| f[left]);
            let (index_id, neighbor_id) = if left_is_index {
                (id1, id2)
            } else {
                (id2, id1)
            };
            index_builder.append_value(index_id);
            neighbor_builder.append_value(neighbor_id);
        }
    }

    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(variant1_builder.finish()),
        Arc::new(variant2_builder.finish()),
        Arc::new(r2_builder.finish()),
    ];
    if emits_dprime {
        columns.push(Arc::new(dprime_builder.finish()));
    }
    if emit.extended {
        columns.push(Arc::new(r_signed_builder.finish()));
        if emits_dprime {
            columns.push(Arc::new(dprime_signed_builder.finish()));
        }
        columns.push(Arc::new(phase_builder.finish()));
        columns.push(Arc::new(aaf1_builder.finish()));
        columns.push(Arc::new(aaf2_builder.finish()));
    }
    if emit.index_identity {
        columns.push(Arc::new(index_builder.finish()));
        columns.push(Arc::new(neighbor_builder.finish()));
    }

    RecordBatch::try_new(Arc::clone(schema), columns)
        .map_err(|e| io::Error::other(format!("Failed to create batch: {e}")))
        .map_err(output_error)
}

/// Build one Arrow `RecordBatch` for an inter-chromosomal tranche pair, where
/// `variant1` comes from `a_tile` and `variant2` from `b_tile`.
///
/// This is the two-slice counterpart of [`build_pair_metric_batch_indexed`]:
/// the streaming ICLD scan holds two separate resident tranches rather than one
/// shared buffer, and never carries index-identity columns (there is no anchor
/// endpoint across chromosomes), so the column set is exactly the classic /
/// extended report. The column order matches [`make_ld_schema_with`] and
/// [`build_pair_metric_batch_indexed`] so the two builders cannot drift.
pub(super) fn build_pair_metric_batch_split(
    schema: &Arc<Schema>,
    a_tile: &[PreparedVariant],
    b_tile: &[PreparedVariant],
    rows: &[(u32, u32, InterPairMetric)],
    metrics: LdMetrics,
    emit: EmitOptions,
) -> io::Result<RecordBatch> {
    debug_assert!(
        !emit.index_identity,
        "inter-chromosomal output never carries index-identity columns"
    );
    let n = rows.len();
    let mut variant1_builder = StringBuilder::with_capacity(n, n * 16);
    let mut variant2_builder = StringBuilder::with_capacity(n, n * 16);
    let mut r2_builder = Float64Array::builder(n);
    let mut dprime_builder = Float64Array::builder(n);
    let mut r_signed_builder = Float64Array::builder(n);
    let mut dprime_signed_builder = Float64Array::builder(n);
    let mut phase_builder = StringBuilder::with_capacity(n, n * 8);
    let mut aaf1_builder = Float64Array::builder(n);
    let mut aaf2_builder = Float64Array::builder(n);

    let emits_dprime = metrics.emits_dprime();

    for &(a_local, b_local, metric) in rows {
        let id1 = &a_tile[a_local as usize].genotype.variant_id;
        let id2 = &b_tile[b_local as usize].genotype.variant_id;
        variant1_builder.append_value(id1);
        variant2_builder.append_value(id2);
        r2_builder.append_value(metric.r2);
        if emits_dprime {
            dprime_builder.append_value(metric.d_prime);
        }

        if emit.extended {
            let mult = metric.sign.multiplier();
            r_signed_builder.append_value(mult * metric.r2.sqrt());
            if emits_dprime {
                dprime_signed_builder.append_value(mult * metric.d_prime);
            }
            let (ref1, alt1) = parse_ref_alt(id1);
            let (ref2, alt2) = parse_ref_alt(id2);
            let phase = phase_haplotypes(
                metric.minor_sign,
                ref1,
                alt1,
                metric.aaf1,
                ref2,
                alt2,
                metric.aaf2,
            );
            phase_builder.append_value(&phase);
            aaf1_builder.append_value(metric.aaf1);
            aaf2_builder.append_value(metric.aaf2);
        }
    }

    let mut columns: Vec<ArrayRef> = vec![
        Arc::new(variant1_builder.finish()),
        Arc::new(variant2_builder.finish()),
        Arc::new(r2_builder.finish()),
    ];
    if emits_dprime {
        columns.push(Arc::new(dprime_builder.finish()));
    }
    if emit.extended {
        columns.push(Arc::new(r_signed_builder.finish()));
        if emits_dprime {
            columns.push(Arc::new(dprime_signed_builder.finish()));
        }
        columns.push(Arc::new(phase_builder.finish()));
        columns.push(Arc::new(aaf1_builder.finish()));
        columns.push(Arc::new(aaf2_builder.finish()));
    }

    RecordBatch::try_new(Arc::clone(schema), columns)
        .map_err(|e| io::Error::other(format!("Failed to create batch: {e}")))
        .map_err(output_error)
}

/// Schema for LD report output. `r2` is the composite genotypic r² (squared
/// Pearson correlation of `{0,1,2}` dosages over jointly non-missing
/// samples); `dprime` is composite-disequilibrium D' and is present only
/// when `metrics` emits it.
///
/// When `emit.extended` is set the schema gains `r_signed` (and `dprime_signed`
/// when D' is computed) plus the minor-referenced coupled-haplotype string
/// `phase` and the per-variant original-ALT subset frequencies `aaf1` / `aaf2`;
/// when `emit.index_identity` is set it also gains `index_variant` /
/// `neighbor_variant`. The column order must match
/// [`build_pair_metric_batch_indexed`] exactly.
pub(super) fn make_ld_schema_with(metrics: LdMetrics, emit: EmitOptions) -> Arc<Schema> {
    let mut fields = vec![
        Field::new("variant1", DataType::Utf8, false),
        Field::new("variant2", DataType::Utf8, false),
        Field::new("r2", DataType::Float64, false),
    ];
    let emits_dprime = metrics.emits_dprime();
    if emits_dprime {
        fields.push(Field::new("dprime", DataType::Float64, false));
    }
    if emit.extended {
        fields.push(Field::new("r_signed", DataType::Float64, false));
        if emits_dprime {
            fields.push(Field::new("dprime_signed", DataType::Float64, false));
        }
        fields.push(Field::new("phase", DataType::Utf8, false));
        fields.push(Field::new("aaf1", DataType::Float64, false));
        fields.push(Field::new("aaf2", DataType::Float64, false));
    }
    if emit.index_identity {
        fields.push(Field::new("index_variant", DataType::Utf8, false));
        fields.push(Field::new("neighbor_variant", DataType::Utf8, false));
    }
    Arc::new(Schema::new(fields))
}

/// Classic-report schema (no extended / index-identity columns). Retained for
/// callers and tests that only need the base columns.
pub fn make_ld_schema(metrics: LdMetrics) -> Arc<Schema> {
    make_ld_schema_with(
        metrics,
        EmitOptions {
            extended: false,
            index_identity: false,
        },
    )
}
