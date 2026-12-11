//! Comparing a cohort's REF alleles against a reference genome, and reporting.
//!
//! # Why this validates instead of aligning
//!
//! PLINK ingest goes through `ReferenceAligningSource` because a `.bim` does not
//! say which of its two alleles is the reference one — that has to be *decided*,
//! and only a FASTA can decide it. VCF says so outright: REF is the reference
//! allele by definition of the format. There is nothing left to decide, so this
//! decorator never relabels an allele, never flips a bitmap, never rewrites an ID,
//! and never drops a row. It looks, counts, and passes the batch through
//! unchanged.
//!
//! What it catches is the case where the *cohort* is wrong: a VCF called against
//! GRCh37 being ingested alongside a GRCh38 reference, a lifted-over file whose
//! REF was not updated, a contig that means something different in the two
//! assemblies. Those produce REF alleles that disagree with the FASTA at a large
//! fraction of sites. A handful of disagreements is normal — a patched region, an
//! N-masked span — which is exactly why this reports a count and leaves the
//! judgement to a person rather than aborting on the first one.
//!
//! # The failure mode worth knowing about
//!
//! A reference the check cannot read from is tallied separately from a reference
//! that disagrees, because otherwise a FASTA naming its contigs `1..22` against a
//! cohort on `chr1..chr22` would produce the most reassuring report in the
//! system: zero mismatches, from zero comparisons. See
//! [`crate::report::ReferenceOutcome`].

use std::io;
use std::sync::Arc;

use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_genotype_io::parquet_utils::genotype_source::{GenotypeBatch, GenotypeBatchSource};

use crate::report::{ReferenceOutcome, VcfIngestTally};

/// Read-only access to a reference genome's bases.
///
/// Structurally identical to `empiroar_convert::convert::ReferenceGenome`, and
/// deliberately a separate trait: `empiroar-vcf` would otherwise have to depend on
/// `empiroar-convert`, which depends on the format crates in turn. `run.rs` adapts
/// the one to the other with a blanket impl, which costs a dozen lines and keeps
/// the dependency edge pointing one way.
pub trait ReferenceSpans: Send + Sync {
    /// The `len` reference bases starting at 1-based `pos`, uppercased, or `None`
    /// when the contig is unknown, the span runs past its end, or the span holds a
    /// byte that is not `ACGTN`.
    fn reference_span_at(&self, chrom: &str, pos: u32, len: usize) -> Option<String>;

    /// The single reference base at 1-based `pos`.
    ///
    /// Most rows in a cohort are SNVs with a 1-base REF, so the default's `String`
    /// allocation is the common case rather than the rare one. Backends that can
    /// answer without allocating should override this.
    fn reference_base_at(&self, chrom: &str, pos: u32) -> Option<u8> {
        self.reference_span_at(chrom, pos, 1)
            .and_then(|span| span.bytes().next())
    }
}

/// Passthrough decorator that tallies REF agreement with a reference genome.
///
/// Wrap this *outside* the VCF source and *inside* minor-allele encoding: it reads
/// `metadata.ref_allele`, which is authoritative from the VCF and untouched by
/// either, so its position in the stack is a matter of clarity rather than
/// correctness.
pub struct VcfReferenceCheck<S: GenotypeBatchSource> {
    inner: S,
    reference: Arc<dyn ReferenceSpans>,
    tally: Arc<VcfIngestTally>,
}

impl<S: GenotypeBatchSource> VcfReferenceCheck<S> {
    /// Wrap `inner`, counting into `tally`.
    pub fn wrap(inner: S, reference: Arc<dyn ReferenceSpans>, tally: Arc<VcfIngestTally>) -> Self {
        Self {
            inner,
            reference,
            tally,
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    /// Compare one row's REF against the reference genome.
    ///
    /// Case-insensitive: a soft-masked FASTA writes repeat regions in lower case,
    /// and treating those as mismatches would report a false positive on every
    /// variant in an intron.
    fn check(&self, chrom: &str, pos: u32, ref_allele: &str) -> ReferenceOutcome {
        if ref_allele.is_empty() {
            // Not representable in VCF, and nothing to compare — the decoder would
            // have refused the record long before this.
            return ReferenceOutcome::Unavailable;
        }
        // A one-base REF is the overwhelming majority, and this avoids allocating a
        // `String` for each of them.
        if ref_allele.len() == 1 {
            let expected = ref_allele.as_bytes()[0].to_ascii_uppercase();
            return match self.reference.reference_base_at(chrom, pos) {
                None => ReferenceOutcome::Unavailable,
                Some(found) if found.to_ascii_uppercase() == expected => ReferenceOutcome::Matched,
                Some(_) => ReferenceOutcome::Mismatched,
            };
        }
        match self
            .reference
            .reference_span_at(chrom, pos, ref_allele.len())
        {
            None => ReferenceOutcome::Unavailable,
            Some(span) if span.eq_ignore_ascii_case(ref_allele) => ReferenceOutcome::Matched,
            Some(_) => ReferenceOutcome::Mismatched,
        }
    }
}

impl<S: GenotypeBatchSource> GenotypeBatchSource for VcfReferenceCheck<S> {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let batch = self.inner.next_batch(chrom, start, count)?;
        // Sequential on purpose. A reference lookup is a couple of indexed reads
        // into an mmap, so a nested rayon fan-out inside a rayon worker would cost
        // more in scheduling than the whole loop costs, and would put every worker
        // in contention on the same two atomics.
        for row in &batch.rows {
            let metadata = row.metadata();
            let outcome = self.check(&metadata.chrom, metadata.pos, &metadata.ref_allele);
            self.tally.record_reference_check(outcome);
        }
        Ok(batch)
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
