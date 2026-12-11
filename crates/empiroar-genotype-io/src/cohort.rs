//! Cohort invariants for sharded ingest: one sample set, disjoint spans, one
//! ordinal space.
//!
//! # What this decides, and when
//!
//! Everything that can be wrong about a *cohort* rather than about one record is
//! decided here, before a single parquet byte is written. A mismatched sample
//! list, a permuted one, two shards claiming the same positions: each is a clean
//! pre-write error naming the two files involved. The alternative is discovering
//! it at the metadata commit, after part files are already on disk and a
//! chromosome claim is already staked.
//!
//! # Why it is shared
//!
//! A glob names **shards of one cohort**: the same samples, in the same column
//! order, partitioning the genome between them. That is the shape imputation
//! pipelines and reference panels ship in, and it is the same shape whether the
//! shards are VCF or BGEN. The rules are a property of ROAR's storage model —
//! genotypes are roaring bitmaps over one master sample order, so a shard whose
//! columns are a permutation of another's would corrupt every genotype in it if
//! concatenated blindly — and not of any container format.
//!
//! # Why the errors are values rather than messages
//!
//! [`CohortError`] carries structured facts, not prose. Each format maps them
//! into its own error type so the remedy names a tool the user actually has:
//! `bcftools sort` cannot rewrite a BGEN, and telling a BGEN user to run it
//! wastes the one line they will read.

use std::collections::HashMap;

use empiroar_core::chromosome;

/// One shard's slice of one chromosome's concatenated ordinal space.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct ShardSpan {
    /// Index into the caller's shard list.
    pub shard: usize,
    /// First cohort-level ordinal this shard answers for.
    pub start: usize,
    /// How many rows it answers for.
    pub rows: usize,
}

impl ShardSpan {
    /// One past the last ordinal this shard answers for.
    pub fn end(&self) -> usize {
        self.start + self.rows
    }

    fn contains(&self, ordinal: usize) -> bool {
        ordinal >= self.start && ordinal < self.end()
    }
}

/// What the cohort rules need to know about one indexed shard.
///
/// Deliberately the smallest surface that answers every question below: a
/// format's anchors, cursor, and decode policy are none of this module's
/// business.
pub trait CohortShard {
    /// The shard's URI, as it should appear in an error.
    fn uri(&self) -> &str;
    /// Sample IDs in column order — the order ROAR bitmaps index into.
    fn sample_ids(&self) -> &[String];
    /// Canonical chromosomes present, in the order the file presents them.
    fn chromosomes(&self) -> &[String];
    /// Emitted rows this shard contributes for `chrom`.
    fn rows_for(&self, chrom: &str) -> usize;
    /// Inclusive `(min, max)` position span for `chrom`, or `None` if absent.
    fn pos_span(&self, chrom: &str) -> Option<(u32, u32)>;
}

/// A cohort invariant that does not hold.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum CohortError {
    /// Two shards carry different samples.
    SampleSetMismatch {
        /// The shard whose sample list is treated as the cohort's.
        reference_uri: String,
        /// The disagreeing shard.
        shard_uri: String,
        /// Sample count in the reference shard.
        reference_count: usize,
        /// Sample count in the disagreeing shard.
        shard_count: usize,
        /// Up to four samples present in the reference but not the shard.
        missing: Vec<String>,
        /// Up to four samples present in the shard but not the reference.
        extra: Vec<String>,
    },
    /// Two shards carry the same samples in different column orders.
    ///
    /// Distinct from [`Self::SampleSetMismatch`] because the cause and the fix
    /// are entirely different, and conflating them sends the user looking for
    /// missing samples that are all present.
    SampleOrderMismatch {
        /// The shard whose sample order is treated as the cohort's.
        reference_uri: String,
        /// The disagreeing shard.
        shard_uri: String,
        /// 1-based sample column where they first differ.
        column: usize,
        /// The sample the reference has there.
        expected: String,
        /// The sample the shard has there.
        found: String,
    },
    /// Two shards claim overlapping positions on one chromosome.
    OverlappingSpans {
        /// The chromosome involved.
        chrom: String,
        /// The earlier shard.
        first_uri: String,
        /// Its inclusive position span.
        first_span: (u32, u32),
        /// The overlapping shard.
        second_uri: String,
        /// Its inclusive position span.
        second_span: (u32, u32),
    },
}

/// Every shard must present the same samples in the same order.
///
/// Returns the cohort's sample list on success, which is the first shard's by
/// definition.
pub fn validate_sample_sets<S: CohortShard>(shards: &[S]) -> Result<Vec<String>, CohortError> {
    let Some(first) = shards.first() else {
        return Ok(Vec::new());
    };
    let reference = first.sample_ids();

    for shard in &shards[1..] {
        let candidate = shard.sample_ids();
        if candidate == reference {
            continue;
        }

        let mut sorted_reference = reference.to_vec();
        sorted_reference.sort();
        let mut sorted_candidate = candidate.to_vec();
        sorted_candidate.sort();

        if sorted_reference == sorted_candidate {
            let first_diff = reference
                .iter()
                .zip(candidate.iter())
                .position(|(a, b)| a != b)
                .unwrap_or(0);
            return Err(CohortError::SampleOrderMismatch {
                reference_uri: first.uri().to_string(),
                shard_uri: shard.uri().to_string(),
                column: first_diff + 1,
                expected: reference[first_diff].clone(),
                found: candidate[first_diff].clone(),
            });
        }

        let missing: Vec<String> = reference
            .iter()
            .filter(|id| sorted_candidate.binary_search(id).is_err())
            .take(4)
            .cloned()
            .collect();
        let extra: Vec<String> = candidate
            .iter()
            .filter(|id| sorted_reference.binary_search(id).is_err())
            .take(4)
            .cloned()
            .collect();
        return Err(CohortError::SampleSetMismatch {
            reference_uri: first.uri().to_string(),
            shard_uri: shard.uri().to_string(),
            reference_count: reference.len(),
            shard_count: candidate.len(),
            missing,
            extra,
        });
    }

    Ok(reference.to_vec())
}

/// Which shards carry which chromosome, and their slices of its ordinal space.
#[derive(Debug, Clone, Default)]
pub struct CohortLayout {
    spans: HashMap<String, Vec<ShardSpan>>,
    rows_per_chrom: HashMap<String, usize>,
    chroms: Vec<String>,
}

impl CohortLayout {
    /// Assign each shard its slice of each chromosome's ordinal space.
    ///
    /// Shards are ordered by position with the URI as tie-break, so ordinals are
    /// reproducible whatever order a glob or an object store returned them in.
    pub fn build<S: CohortShard>(shards: &[S]) -> Result<Self, CohortError> {
        let mut per_chrom: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, shard) in shards.iter().enumerate() {
            for chrom in shard.chromosomes() {
                per_chrom.entry(chrom.clone()).or_default().push(idx);
            }
        }

        let mut spans_by_chrom: HashMap<String, Vec<ShardSpan>> = HashMap::new();
        let mut rows_per_chrom: HashMap<String, usize> = HashMap::new();
        for (chrom, mut shard_indices) in per_chrom {
            shard_indices.sort_by(|a, b| {
                let span_a = shards[*a].pos_span(&chrom);
                let span_b = shards[*b].pos_span(&chrom);
                span_a
                    .cmp(&span_b)
                    .then_with(|| shards[*a].uri().cmp(shards[*b].uri()))
            });

            let mut spans = Vec::with_capacity(shard_indices.len());
            let mut cursor = 0usize;
            let mut previous: Option<(usize, (u32, u32))> = None;
            for idx in shard_indices {
                let rows = shards[idx].rows_for(&chrom);
                let Some(span) = shards[idx].pos_span(&chrom) else {
                    continue;
                };
                // A zero-row span would make `locate_span` answer for an ordinal
                // it holds no rows for, and the reader's `take` would then be 0 —
                // advancing nothing and spinning forever.
                if rows == 0 {
                    continue;
                }
                if let Some((prev_idx, prev_span)) = previous {
                    if span.0 <= prev_span.1 {
                        return Err(CohortError::OverlappingSpans {
                            chrom: chrom.clone(),
                            first_uri: shards[prev_idx].uri().to_string(),
                            first_span: prev_span,
                            second_uri: shards[idx].uri().to_string(),
                            second_span: span,
                        });
                    }
                }
                spans.push(ShardSpan {
                    shard: idx,
                    start: cursor,
                    rows,
                });
                cursor += rows;
                previous = Some((idx, span));
            }
            if spans.is_empty() {
                // Every shard's rows for this chromosome were dropped by policy,
                // so the cohort does not carry it. Inserting the key would
                // advertise a chromosome the writer would plan zero files for.
                continue;
            }
            rows_per_chrom.insert(chrom.clone(), cursor);
            spans_by_chrom.insert(chrom, spans);
        }

        let mut chroms: Vec<String> = spans_by_chrom.keys().cloned().collect();
        chroms.sort_by(|a, b| chromosome::compare(a, b));

        Ok(Self {
            spans: spans_by_chrom,
            rows_per_chrom,
            chroms,
        })
    }

    /// Chromosomes present, in canonical sort order.
    pub fn chromosomes(&self) -> &[String] {
        &self.chroms
    }

    /// Cohort-level row count for `chrom`.
    pub fn rows_per_chrom(&self, chrom: &str) -> usize {
        self.rows_per_chrom.get(chrom).copied().unwrap_or(0)
    }

    /// Rows across every chromosome.
    pub fn total_rows(&self) -> usize {
        self.rows_per_chrom.values().sum()
    }

    /// The shards carrying `chrom`, ascending by position.
    pub fn spans(&self, chrom: &str) -> &[ShardSpan] {
        self.spans.get(chrom).map(Vec::as_slice).unwrap_or(&[])
    }

    /// The span answering for a cohort-level ordinal.
    ///
    /// `partition_point` on span ends: the first span whose end is past the
    /// ordinal is the only candidate. Disjoint spans sorted by position make
    /// this O(log n).
    pub fn locate_span(&self, chrom: &str, ordinal: usize) -> Option<ShardSpan> {
        let spans = self.spans.get(chrom)?;
        let idx = spans.partition_point(|span| span.end() <= ordinal);
        spans
            .get(idx)
            .filter(|span| span.contains(ordinal))
            .copied()
    }

    /// The cohort-wide position span for `chrom`, for the write planner's
    /// overlap check against an existing dataset.
    pub fn pos_span<S: CohortShard>(&self, shards: &[S], chrom: &str) -> Option<(u32, u32)> {
        let spans = self.spans.get(chrom)?;
        let mut result: Option<(u32, u32)> = None;
        for span in spans {
            if let Some((min, max)) = shards[span.shard].pos_span(chrom) {
                result = Some(match result {
                    None => (min, max),
                    Some((lo, hi)) => (lo.min(min), hi.max(max)),
                });
            }
        }
        result
    }
}
