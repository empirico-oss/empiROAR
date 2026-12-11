//! Applying a missingness mask to an existing ROAR dataset.
//!
//! This is a separate operation over ROAR, not a stage of the tree-sequence
//! ingest: the issue specifies `add_missingness` as `.roar -> .roar`, and keeping
//! it there means it composes with any dataset, however it was produced, and that
//! nothing in this module needs to know what a tree sequence is.
//!
//! # Why a decorator
//!
//! [`MissingnessInjectingSource`] wraps another [`GenotypeBatchSource`] rather
//! than being a writer of its own. That is what lets the whole existing write
//! path — minor encoding, parquet serialization, partitioned write, CAS metadata
//! commit — be reused untouched: the mask is one more stage in the same stack
//! that convert and the VCF ingest already drive (see [`crate::align`]).
//!
//! # Determinism, and why a shared RNG would be wrong
//!
//! `next_batch` is called concurrently and out of order from a rayon pool. A
//! single shared generator would therefore hand a different substream to each row
//! depending on which worker got there first, and the mask would differ between
//! two runs over the same input with the same seed — reproducibility is the whole
//! reason the seed exists.
//!
//! So there is no shared generator. Each row gets its own [`ChaCha8Rng`], seeded
//! from a key mixed out of `(seed, chrom, absolute row index)`, which makes the
//! mask a pure function of position in the dataset. Any window, read in any order,
//! on any number of threads, produces the same bits.
//!
//! The row index is the chromosome-local ordinal the inner source defines, which
//! is `start + offset` within a batch. That holds because this decorator sits
//! directly above the ROAR reader: a stage that dropped rows *below* this one
//! would decouple the index from the row it names, so the mask must be applied
//! before anything that filters, never after.
//!
//! # Why the mask is not a per-sample loop
//!
//! Drawing one Bernoulli trial per sample per variant is `O(num_samples)` per
//! row, which at 500k samples and tens of millions of variants is the same
//! mistake as materialising a genotype array. Instead the gaps between selected
//! samples are drawn from the geometric distribution the Bernoulli process
//! implies, so the cost is the number of genotypes actually masked — the same
//! cost model as [`empiroar_trees::trees::TreeCursor::carriers`].

pub mod table;

use std::io;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_genotype_io::parquet_utils::genotype_source::{GenotypeBatch, GenotypeBatchSource};
use empiroar_genotype_io::parquet_utils::RoarGenotypeSource;
use rand::{Rng, SeedableRng};
use rand_chacha::ChaCha8Rng;

use crate::error::{Result, SimulationError};
use crate::missingness::table::MissingnessRates;
use empiroar_trees::plan::policy::{fnv1a64_wide_prime, splitmix64};

/// A [`GenotypeBatchSource`] that masks genotypes of whatever it wraps.
pub struct MissingnessInjectingSource<S: GenotypeBatchSource> {
    inner: S,
    rates: MissingnessRates,
    seed: u64,
    /// Cohort size, read once at construction.
    ///
    /// `get_sample_ids` allocates a `Vec<String>` of the whole cohort, so calling
    /// it per batch would cost more than the masking does. It is also fixed for
    /// the life of a source, so caching it cannot go stale.
    num_samples: u32,
}

impl<S: GenotypeBatchSource> MissingnessInjectingSource<S> {
    pub fn wrap(inner: S, rates: MissingnessRates, seed: u64) -> Self {
        let num_samples = u32::try_from(inner.get_sample_ids().len()).unwrap_or(u32::MAX);
        Self {
            inner,
            rates,
            seed,
            num_samples,
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    pub fn rates(&self) -> MissingnessRates {
        self.rates
    }

    /// The mask for one row, as a function of its position in the dataset.
    ///
    /// Public within the crate so the pipeline can assert reproducibility without
    /// going through a dataset.
    fn row_mask(&self, chrom: &str, row_index: usize) -> Bitmap {
        let mut rng = ChaCha8Rng::seed_from_u64(row_key(self.seed, chrom, row_index));
        sample_mask(&mut rng, self.num_samples, self.rates)
    }
}

impl<S: GenotypeBatchSource> GenotypeBatchSource for MissingnessInjectingSource<S> {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let mut batch = self.inner.next_batch(chrom, start, count)?;
        if self.rates.is_vacuous() || self.num_samples == 0 {
            return Ok(batch);
        }
        for (offset, row) in batch.rows.iter_mut().enumerate() {
            let mask = self.row_mask(chrom, start + offset);
            apply_mask(row.genotype_mut(), &mask);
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

/// Open an existing ROAR dataset through the production read path and wrap it.
///
/// [`RoarGenotypeSource`] is reused rather than reimplemented: it already serves
/// stateless random-access windows off the same parquet decode path GWAS uses, and
/// a second reader here would be a second place for the block-offset arithmetic to
/// be wrong.
///
/// `read_block_size` is the reader's decode block size, not the write batch size;
/// the two are independent, and the writer's windows are what determine output
/// file layout.
///
/// A remote input consumes the process's accepted storage policy (see
/// `empiroar_storage::configure_storage_policy`) — this reader does not
/// select or install a policy itself; a local input never consults the
/// storage owner.
///
/// # Arguments
///
/// * `input_path` — local or remote ROAR dataset root to decorate.
/// * `read_block_size` — maximum variants decoded per reader block.
/// * `rates` — validated variant/sample missingness probabilities.
/// * `seed` — deterministic mask seed.
pub fn masked_roar_source(
    input_path: &str,
    read_block_size: usize,
    rates: MissingnessRates,
    seed: u64,
) -> Result<MissingnessInjectingSource<RoarGenotypeSource>> {
    // The source constructor returns a `Box<dyn Error>` that is neither `Send` nor
    // `Sync`, so it cannot be carried in `SimulationError`'s boxed-source variants;
    // its message is preserved through `io::Error` instead, which is the channel
    // every failure on this path ends up in anyway.
    let source = RoarGenotypeSource::new(input_path, read_block_size).map_err(|e| {
        SimulationError::Io(io::Error::other(format!(
            "failed to open ROAR dataset {input_path} for missingness injection: {e}"
        )))
    })?;
    Ok(MissingnessInjectingSource::wrap(source, rates, seed))
}

/// Move every masked sample into `missings`, out of wherever it was.
///
/// ROAR's three bitmaps are pairwise disjoint and hom-ref is implicit, so a
/// genotype that becomes missing has to be *removed* from `hets` or
/// `encoded_homs` — adding to `missings` alone would leave a sample counted
/// twice, and every downstream count (MAC, MAF, call rate, HWE) reads all three.
///
/// This operates on the stored bitmaps directly, which is what makes it correct
/// for `Swapped` and minor-encoded (`flip`) rows without a decode: whichever
/// class a stored bitmap represents under a given orientation, a missing call
/// belongs in none of them, and the implicit class is always the complement of
/// the three. A sample already in `missings` stays there, since the operation only
/// ever adds.
fn apply_mask(genotype: &mut ETXRoaringGenotype, mask: &Bitmap) {
    genotype.hets.andnot_inplace(mask);
    genotype.encoded_homs.andnot_inplace(mask);
    genotype.missings.or_inplace(mask);
}

/// Sample indices for one row by drawing geometric gaps.
///
/// For a per-genotype probability `p`, the gap to the next selected sample is
/// geometric: `P(gap = k) = (1-p)^(k-1) p`, inverted as
/// `gap = floor(ln U / ln(1-p)) + 1` for `U` uniform on `(0, 1]`. `floor(..) + 1`
/// rather than `ceil(..)` because `ceil` returns 0 at `U = 1`, and a zero gap
/// would select the same sample twice and never terminate.
///
/// `U` is taken as `1 - gen()` so it is never exactly 0: `ln(0)` is `-inf`, whose
/// gap saturates rather than being a number, and relying on that would make the
/// loop's termination an accident of float conversion.
///
/// The gaps ascend, so the indices are fed to croaring through [`Extend`], which
/// drives `roaring_bitmap_add_bulk` behind a context that remembers the container
/// the previous value landed in. A per-value `add` re-descends the top-level index
/// for every sample, and at a high rate over half a million samples that lookup,
/// not the draw, is the cost of the mask.
fn sample_mask(rng: &mut ChaCha8Rng, num_samples: u32, rates: MissingnessRates) -> Bitmap {
    let mut mask = Bitmap::new();
    if num_samples == 0 || rates.is_vacuous() {
        return mask;
    }
    if rates.is_total() {
        mask.add_range(0..num_samples);
        return mask;
    }

    let log_survival = (1.0 - rates.genotype_probability()).ln();
    let limit = i64::from(num_samples);
    let mut index: i64 = -1;
    mask.extend(std::iter::from_fn(|| {
        let u = 1.0 - rng.gen::<f64>();
        let gap = (u.ln() / log_survival).floor() as i64 + 1;
        index = index.saturating_add(gap);
        (index < limit).then_some(index as u32)
    }));
    mask
}

/// The 64-bit seed for one row.
///
/// Hand-mixed rather than hashed with `DefaultHasher`: the standard library
/// explicitly does not promise its output is stable across releases or platforms,
/// and a mask that changes when the toolchain does is not reproducible in the
/// sense the seed advertises. Both primitives are spelled out in
/// [`empiroar_trees::plan::policy`], so this key is a documented function of its
/// inputs.
///
/// The chromosome is mixed in, not just the row index, because ordinals restart
/// at zero per chromosome: without it, row 0 of every chromosome would share a
/// mask, and a cohort with the same variant count on two chromosomes would show
/// correlated missingness across them.
fn row_key(seed: u64, chrom: &str, row_index: usize) -> u64 {
    let mut key = splitmix64(seed);
    key = splitmix64(key ^ fnv1a64_wide_prime(chrom.as_bytes()));
    splitmix64(key ^ row_index as u64)
}

#[cfg(test)]
mod tests {
    use empiroar_core::genotype_orientation::VariantOrientation;
    use empiroar_genotype_io::parquet_utils::genotype_source::VariantMetadata;
    use empiroar_genotype_io::parquet_utils::{OrientedVariantRow, RoarVariantInfo};
    use rayon::prelude::*;

    use super::*;

    const COHORT: u32 = 200;
    const VARIANTS: usize = 60;
    const SEED: u64 = 0xC0FF_EE12_3456_789A;

    /// A source with a deterministic carrier pattern and no missingness of its
    /// own, so anything in `missings` after wrapping was injected here.
    ///
    /// Not a tree sequence: `add_missingness` is defined over ROAR and must not
    /// know what produced its input, so testing it against a `.trees` fixture
    /// would assert a coupling the design forbids.
    struct PatternSource {
        /// Samples pre-marked missing on every row, to check they survive.
        preexisting_missing: Vec<u32>,
    }

    impl PatternSource {
        fn row(&self, chrom: &str, index: usize) -> OrientedVariantRow {
            let pos = 1_000 + index as u32;
            let id = format!("{chrom}:{pos}:A:T");
            // Interleaved hets and alt-homs so both bitmaps hold carriers that a
            // mask has to be able to remove.
            let missings: Bitmap = self.preexisting_missing.iter().copied().collect();
            let mut hets: Bitmap = (0..COHORT).filter(|s| s % 3 == index as u32 % 3).collect();
            let mut alt_homs: Bitmap = (0..COHORT)
                .filter(|s| s % 7 == 1 && !hets.contains(*s))
                .collect();
            // The fixture obeys the invariant it is used to test: a missing call
            // is in exactly one of the three bitmaps.
            hets.andnot_inplace(&missings);
            alt_homs.andnot_inplace(&missings);
            OrientedVariantRow::new(
                VariantMetadata {
                    chrom: chrom.to_string(),
                    pos,
                    id: id.clone(),
                    ref_allele: "A".to_string(),
                    alt_allele: "T".to_string(),
                    info: RoarVariantInfo::empty(),
                },
                VariantOrientation::PROVISIONAL_PLINK,
                ETXRoaringGenotype::from_bitmaps(
                    id,
                    hets,
                    alt_homs,
                    missings,
                    VariantOrientation::PROVISIONAL_PLINK,
                ),
            )
        }
    }

    impl GenotypeBatchSource for PatternSource {
        fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
            let end = (start + count).min(VARIANTS);
            if start >= end {
                return Ok(GenotypeBatch::default());
            }
            Ok(GenotypeBatch::new(
                (start..end).map(|i| self.row(chrom, i)).collect(),
            ))
        }

        fn get_chromosomes(&self) -> Vec<String> {
            vec!["chr1".to_string(), "chr2".to_string()]
        }

        fn get_variants_per_chrom(&self, _chrom: &str) -> usize {
            VARIANTS
        }

        fn get_sample_ids(&self) -> Vec<String> {
            (0..COHORT).map(|i| format!("s{i}")).collect()
        }

        fn hard_calls(&self) -> Option<HardCallRule> {
            Some(HardCallRule::file(
                empiroar_core::hard_call_rule::SourceField::Genotypes,
            ))
        }
    }

    /// Masking changes which calls are missing, not how calls were made.
    #[test]
    fn the_mask_states_the_rule_of_its_input() {
        assert_eq!(source(0.5).hard_calls(), source(0.0).inner.hard_calls());
    }

    fn source(rate: f64) -> MissingnessInjectingSource<PatternSource> {
        MissingnessInjectingSource::wrap(
            PatternSource {
                preexisting_missing: vec![5, 6, 7],
            },
            MissingnessRates::uniform(rate).expect("valid rate"),
            SEED,
        )
    }

    /// Every row's `missings`, keyed by position, read through one window.
    fn masks(
        s: &MissingnessInjectingSource<PatternSource>,
        chrom: &str,
        start: usize,
        count: usize,
    ) -> Vec<(u32, Vec<u32>)> {
        s.next_batch(chrom, start, count)
            .expect("batch")
            .rows
            .iter()
            .map(|r| (r.metadata().pos, r.genotype().missings.to_vec()))
            .collect()
    }

    /// The property the whole design turns on: the mask is a pure function of
    /// position in the dataset, so reading the same rows through different
    /// windows, in a different order, and concurrently, gives identical bitmaps.
    #[test]
    fn the_same_rows_read_out_of_order_and_concurrently_yield_identical_bitmaps() {
        let s = source(0.1);
        let sequential = masks(&s, "chr1", 0, VARIANTS);
        assert_eq!(sequential.len(), VARIANTS);

        // Reversed, overlapping, deliberately unaligned windows.
        let mut windows: Vec<(usize, usize)> =
            (0..VARIANTS).step_by(7).map(|st| (st, 11)).collect();
        windows.push((5, 3));
        windows.reverse();

        let concurrent: Vec<Vec<(u32, Vec<u32>)>> = windows
            .par_iter()
            .map(|(start, count)| masks(&s, "chr1", *start, *count))
            .collect();

        for (window, got) in windows.iter().zip(concurrent) {
            for (pos, mask) in got {
                let expected = sequential
                    .iter()
                    .find(|(p, _)| *p == pos)
                    .map(|(_, m)| m.clone())
                    .expect("position seen in the sequential read");
                assert_eq!(
                    mask, expected,
                    "mask for pos {pos} differs when read through window {window:?}"
                );
            }
        }
    }

    /// The plausible wrong implementation: keying the generator on the offset
    /// within the batch instead of the absolute row index. That passes a
    /// full-window read and fails here.
    #[test]
    fn a_rows_mask_is_keyed_on_its_absolute_index_not_its_batch_offset() {
        let s = source(0.1);
        let whole = masks(&s, "chr1", 0, VARIANTS);
        let single = masks(&s, "chr1", 9, 1);
        assert_eq!(single.len(), 1);
        assert_eq!(
            single[0], whole[9],
            "row 9 read alone must carry the same mask as row 9 of a full read"
        );
    }

    /// Chromosome-local ordinals restart at zero, so the chromosome has to be part
    /// of the key or the same rows would be masked on every chromosome.
    #[test]
    fn the_same_row_index_on_another_chromosome_gets_a_different_mask() {
        let s = source(0.1);
        let chr1 = masks(&s, "chr1", 0, 10);
        let chr2 = masks(&s, "chr2", 0, 10);
        let identical = chr1
            .iter()
            .zip(&chr2)
            .filter(|((_, a), (_, b))| a == b)
            .count();
        assert_eq!(
            identical, 0,
            "no row should share a mask across chromosomes at this rate"
        );
    }

    #[test]
    fn a_different_seed_produces_a_different_mask() {
        let a = source(0.1);
        let b = MissingnessInjectingSource::wrap(
            PatternSource {
                preexisting_missing: vec![5, 6, 7],
            },
            MissingnessRates::uniform(0.1).unwrap(),
            SEED ^ 1,
        );
        assert_ne!(
            masks(&a, "chr1", 0, VARIANTS),
            masks(&b, "chr1", 0, VARIANTS)
        );
    }

    /// The ROAR invariant, asserted directly rather than inferred from a count:
    /// the three bitmaps stay pairwise disjoint after masking.
    #[test]
    fn the_three_bitmaps_stay_pairwise_disjoint_after_masking() {
        let s = source(0.3);
        let batch = s.next_batch("chr1", 0, VARIANTS).expect("batch");
        for row in &batch.rows {
            let g = row.genotype();
            assert_eq!(
                g.hets.and_cardinality(&g.missings),
                0,
                "hets and missings overlap at {}",
                row.metadata().id
            );
            assert_eq!(
                g.encoded_homs.and_cardinality(&g.missings),
                0,
                "encoded_homs and missings overlap at {}",
                row.metadata().id
            );
            assert_eq!(
                g.hets.and_cardinality(&g.encoded_homs),
                0,
                "hets and encoded_homs overlap at {}",
                row.metadata().id
            );
        }
    }

    /// A carrier that is masked must leave the bitmap that held it, not merely
    /// gain a `missings` bit. At probability 1 every carrier is masked, so both
    /// carrier bitmaps must end up empty.
    #[test]
    fn a_masked_carrier_is_removed_from_the_bitmap_that_held_it() {
        let s = MissingnessInjectingSource::wrap(
            PatternSource {
                preexisting_missing: vec![],
            },
            MissingnessRates::uniform(1.0).unwrap(),
            SEED,
        );
        let batch = s.next_batch("chr1", 0, 3).expect("batch");
        for row in &batch.rows {
            let g = row.genotype();
            assert!(g.hets.is_empty(), "hets must be emptied at rate 1.0");
            assert!(g.encoded_homs.is_empty());
            assert_eq!(g.missings.cardinality(), u64::from(COHORT));
        }
    }

    #[test]
    fn a_sample_already_missing_stays_missing() {
        let s = source(0.05);
        let batch = s.next_batch("chr1", 0, VARIANTS).expect("batch");
        for row in &batch.rows {
            for sample in [5u32, 6, 7] {
                assert!(
                    row.genotype().missings.contains(sample),
                    "pre-existing missing sample {sample} was dropped at {}",
                    row.metadata().id
                );
            }
        }
    }

    /// A zero rate must be a bit-identical passthrough, not a degenerate draw.
    #[test]
    fn a_zero_rate_leaves_every_bitmap_untouched() {
        let masked = source(0.0);
        let plain = PatternSource {
            preexisting_missing: vec![5, 6, 7],
        };
        let after = masked.next_batch("chr1", 0, VARIANTS).expect("batch");
        let before = plain.next_batch("chr1", 0, VARIANTS).expect("batch");
        for (a, b) in after.rows.iter().zip(&before.rows) {
            assert_eq!(a.genotype().hets.to_vec(), b.genotype().hets.to_vec());
            assert_eq!(
                a.genotype().encoded_homs.to_vec(),
                b.genotype().encoded_homs.to_vec()
            );
            assert_eq!(
                a.genotype().missings.to_vec(),
                b.genotype().missings.to_vec()
            );
        }
    }

    /// The geometric gap sampler has to reproduce the Bernoulli process it stands
    /// in for; a systematic bias (an off-by-one in the gap, or `ceil` instead of
    /// `floor + 1`) shows up as a mean well away from `p`. Deterministic given the
    /// seed, so the tolerance is generous rather than statistical.
    #[test]
    fn the_masked_fraction_matches_the_requested_rate() {
        let rate = 0.1;
        let s = MissingnessInjectingSource::wrap(
            PatternSource {
                preexisting_missing: vec![],
            },
            MissingnessRates::uniform(rate).unwrap(),
            SEED,
        );
        let batch = s.next_batch("chr1", 0, VARIANTS).expect("batch");
        let masked: u64 = batch
            .rows
            .iter()
            .map(|r| r.genotype().missings.cardinality())
            .sum();
        let total = u64::from(COHORT) * VARIANTS as u64;
        let observed = masked as f64 / total as f64;
        assert!(
            (observed - rate).abs() < 0.01,
            "masked fraction {observed} is not close to the requested {rate}"
        );
    }

    /// Bitmap indices are sample indices, so a mask may never name a sample that
    /// does not exist — an off-by-one at the tail would corrupt the cohort's last
    /// sample or write past it.
    #[test]
    fn a_mask_never_names_a_sample_outside_the_cohort() {
        let s = source(0.5);
        let batch = s.next_batch("chr1", 0, VARIANTS).expect("batch");
        for row in &batch.rows {
            assert!(
                row.genotype()
                    .missings
                    .maximum()
                    .is_none_or(|max| max < COHORT),
                "mask ran past the cohort at {}",
                row.metadata().id
            );
        }
    }

    /// The ascending bulk insert has to leave the same bitmap a per-value `add`
    /// leaves, down to the serialised bytes: the mask is written into a ROAR dataset,
    /// so a different container choice for the same sample indices would be a
    /// different file for the same seed.
    #[test]
    fn the_ascending_insert_builds_the_bitmap_a_per_value_add_would() {
        for rate in [0.01, 0.1, 0.5] {
            let mut rng = ChaCha8Rng::seed_from_u64(SEED);
            let bulk = sample_mask(&mut rng, COHORT, MissingnessRates::uniform(rate).unwrap());
            assert!(!bulk.is_empty(), "rate {rate} masked nothing");
            let mut one_at_a_time = Bitmap::new();
            for sample in bulk.to_vec() {
                one_at_a_time.add(sample);
            }
            assert_eq!(
                bulk.serialize::<croaring::Portable>(),
                one_at_a_time.serialize::<croaring::Portable>(),
                "rate {rate}"
            );
        }
    }

    /// Both degenerate ends of the rate range are handled without drawing from a
    /// degenerate distribution, and the endpoints are exact rather than
    /// approximately exact.
    #[test]
    fn the_rate_endpoints_are_exact() {
        let mut rng = ChaCha8Rng::seed_from_u64(1);
        let none = sample_mask(&mut rng, 32, MissingnessRates::uniform(0.0).unwrap());
        assert!(none.is_empty());
        let all = sample_mask(&mut rng, 32, MissingnessRates::uniform(1.0).unwrap());
        assert_eq!(all.cardinality(), 32);
    }

    /// The decorator has to work over the real reader, not just a test double:
    /// this writes a dataset through the production stack, reopens it with
    /// [`masked_roar_source`], and checks that masking is injected on the way out
    /// and is still a pure function of position after a parquet round trip.
    ///
    /// Minor encoding has run by then, so some rows are stored flipped — which is
    /// exactly the case that a mask operating on decoded genotype classes would
    /// get wrong, and that operating on the stored bitmaps gets right.
    #[test]
    fn masking_an_existing_roar_dataset_reads_through_the_production_path() {
        use crate::align::WriteStack;
        use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
        use empiroar_genotype_io::parquet_utils::{
            commit_metadata_incremental_cas, DatasetCodingMetadata, MetadataContribution,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_str().expect("utf8 path").to_string();
        let storage = empiroar_storage::LocalStorageBackend::new();

        // Tier C and not yet minor-encoded, which is what the decode path hands a
        // first write: the fixture this test needs is an unaligned dataset on
        // disk, and the rewrite stack produces exactly that from an unencoded
        // input.
        let stack = WriteStack::for_roar_rewrite(
            Box::new(PatternSource {
                preexisting_missing: vec![],
            }),
            DatasetCodingMetadata::new(false, false, None),
        );
        let options = GenotypeShardWriteOptions {
            rows_per_batch: 16,
            batches_per_file: 2,
            ..Default::default()
        };
        let summary = stack
            .write_chrom(&base, "chr1", 0, &options, &storage)
            .expect("write chr1");
        assert_eq!(summary.rows_written, VARIANTS);
        commit_metadata_incremental_cas(
            &base,
            MetadataContribution {
                sample_ids: stack.sample_ids(),
                description: "missingness round trip".to_string(),
                new_file_mappings: summary.file_mappings,
                duration_seconds: None,
                resource_profile: None,
                coding: stack.coding(),
            },
            empiroar_storage::WriteMode::Overwrite,
            &storage,
        )
        .expect("commit metadata");

        let masked = masked_roar_source(&base, 8, MissingnessRates::uniform(0.1).unwrap(), SEED)
            .expect("open the written dataset");
        assert_eq!(masked.get_sample_ids().len(), COHORT as usize);

        let read = |start: usize, count: usize| -> Vec<(u32, Vec<u32>)> {
            masked
                .next_batch("chr1", start, count)
                .expect("batch")
                .rows
                .iter()
                .map(|r| (r.metadata().pos, r.genotype().missings.to_vec()))
                .collect()
        };

        let whole = read(0, VARIANTS);
        assert_eq!(whole.len(), VARIANTS);
        assert!(
            whole.iter().any(|(_, m)| !m.is_empty()),
            "the decorator injected no missingness at all"
        );
        for (pos, mask) in read(13, 5) {
            let expected = whole.iter().find(|(p, _)| *p == pos).expect("known row");
            assert_eq!(
                &mask, &expected.1,
                "mask at pos {pos} depends on the window"
            );
        }

        let batch = masked.next_batch("chr1", 0, VARIANTS).expect("batch");
        for row in &batch.rows {
            let g = row.genotype();
            assert_eq!(g.hets.and_cardinality(&g.missings), 0);
            assert_eq!(g.encoded_homs.and_cardinality(&g.missings), 0);
        }
    }

    /// The key mixes all three inputs: changing any one of them must change it.
    /// A key that ignored one would silently correlate masks along that axis.
    #[test]
    fn the_row_key_depends_on_every_input() {
        let base = row_key(7, "chr1", 3);
        assert_ne!(base, row_key(8, "chr1", 3), "seed must matter");
        assert_ne!(base, row_key(7, "chr2", 3), "chromosome must matter");
        assert_ne!(base, row_key(7, "chr1", 4), "row index must matter");
    }

    /// The keys are pinned, because a seed is only worth quoting in a run's
    /// provenance if the mask it names never moves. Every property test above would
    /// still pass under a different mixer or a different byte hash; this one is what
    /// makes "the same seed masks the same genotypes" true across builds.
    #[test]
    fn the_row_key_is_a_pinned_function_of_its_inputs() {
        assert_eq!(row_key(SEED, "chr1", 0), 0x83b9_e594_a6b8_0ef8);
        assert_eq!(row_key(SEED, "chr1", 1), 0xcf74_8e6f_093c_d424);
        assert_eq!(row_key(SEED, "chr2", 0), 0x69f5_385a_4708_dcb8);
        assert_eq!(row_key(7, "chr1", 3), 0x2b77_2bd2_6da0_d6e5);
    }
}
