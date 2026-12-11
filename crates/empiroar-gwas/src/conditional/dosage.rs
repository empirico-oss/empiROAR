//! Dosage extraction for conditioning covariates.

use std::error::Error;

use ahash::AHashMap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};

use super::covariate::ConditioningCovariate;

/// Build a per-sample ALT-dosage vector for `genotype`, aligned to
/// `dataset_sample_ids` order.
///
/// Dosage is `1` for heterozygous carriers and `2` for alternate homozygotes,
/// counting the encoded ALT allele. Missing genotypes are mean-imputed using
/// the mean dosage over non-missing samples so every entry is finite and no
/// samples are dropped when the column joins the covariate design.
///
/// `n_samples` is the number of samples in the dataset; bitmap positions index
/// into `[0, n_samples)`.
pub fn dosage_vector(genotype: &ETXRoaringGenotype, n_samples: usize) -> Vec<f64> {
    let mut dosage = vec![0.0f64; n_samples];

    for idx in genotype.hets.iter() {
        if let Some(slot) = dosage.get_mut(idx as usize) {
            *slot = 1.0;
        }
    }
    for idx in genotype.encoded_homs.iter() {
        if let Some(slot) = dosage.get_mut(idx as usize) {
            *slot = 2.0;
        }
    }

    // Mean-impute missing samples with the mean dosage over non-missing
    // samples. Compute the non-missing mean first, then overwrite.
    let missing_count = genotype.missings.cardinality() as usize;
    if missing_count > 0 && missing_count < n_samples {
        let mut sum = 0.0f64;
        for idx in genotype.hets.iter() {
            if !genotype.missings.contains(idx) {
                sum += 1.0;
            }
        }
        for idx in genotype.encoded_homs.iter() {
            if !genotype.missings.contains(idx) {
                sum += 2.0;
            }
        }
        let non_missing = (n_samples - missing_count) as f64;
        let mean = if non_missing > 0.0 {
            sum / non_missing
        } else {
            0.0
        };
        for idx in genotype.missings.iter() {
            if let Some(slot) = dosage.get_mut(idx as usize) {
                *slot = mean;
            }
        }
    }

    dosage
}

/// Load a variant's genotype from `repo` and produce a
/// [`ConditioningCovariate`] with its dosage aligned to `dataset_sample_ids`.
pub fn conditioning_covariate_for_variant(
    repo: &dyn GenotypeRepository,
    variant_id: &str,
    dataset_sample_ids: &[String],
) -> Result<ConditioningCovariate, Box<dyn Error>> {
    let genotype = repo
        .get_by_variant_id(variant_id)
        .map_err(|e| -> Box<dyn Error> {
            format!("failed to load conditioning variant {variant_id}: {e}").into()
        })?
        .ok_or_else(|| -> Box<dyn Error> {
            format!("conditioning variant not found in dataset: {variant_id}").into()
        })?;

    let dosage = dosage_vector(&genotype, dataset_sample_ids.len());
    Ok(ConditioningCovariate {
        variant_id: variant_id.to_string(),
        dosage,
    })
}

/// Build conditioning covariates for `variant_ids` from `repo`, in request
/// order, with `dosage` aligned to `dataset_sample_ids`.
///
/// Issues a single plural read for the whole id set instead of one read per id.
/// `GenotypeRepository::get_by_variant_ids` plans every id in one `plan_blocks`
/// pass, so N ids cost one planning pass where a per-id loop costs N.
///
/// The network saving is narrower than that ratio. A singular plan is already
/// position-pruned (`VariantSelectionPlan` derives positions from the id, and
/// `plan_blocks` drops any file or row group whose `[min_pos, max_pos]` misses
/// them), so it fetches footers only for the files that could hold its one id.
/// Batching turns `sum over ids of |candidate files for that id|` footer fetches
/// into `|union of those file sets|`, and one row-group read per id into one per
/// distinct row group. Every saved request therefore comes from co-location: ids
/// in disjoint files -- `--variant-covariates` across two chromosomes, say --
/// save no footers at all, and only ids sharing a row group save a row-group
/// read.
///
/// Measured on the 6-variant fixture in this module's tests (2 files, 3 row
/// groups; see `batched_plan_fetches_fewer_footers_and_row_groups_than_the_per_id_loop`):
/// `plan_blocks` calls 6 -> 1, footer fetches 6 -> 2, row-group reads 6 -> 3.
/// Only the last two cross the network. No byte count: `object_store` is not a
/// dependency of this crate.
///
/// Three properties of the plural read that the per-id loop provided for free
/// and that this function has to restore:
///
/// - it yields one chunk per row-group block it had to read (and none for a
///   block whose rows were all filtered out), so every chunk is drained;
/// - it returns genotypes in file/row-group order, so the covariates are
///   re-ordered back to request order. They become design-matrix columns, and a
///   reordering would silently permute the columns of GWAS output;
/// - it simply omits an id the dataset does not carry, so absent ids are
///   detected here and reported with the same error as before.
///
/// A repeated request id yields one covariate per occurrence, matching the
/// per-id loop this replaced.
pub fn conditioning_covariates_for_variants(
    repo: &dyn GenotypeRepository,
    variant_ids: &[String],
    dataset_sample_ids: &[String],
) -> Result<Vec<ConditioningCovariate>, Box<dyn Error>> {
    if variant_ids.is_empty() {
        return Ok(Vec::new());
    }

    // Dosages are keyed by id rather than accumulated positionally because the
    // read order is a storage-layout detail. Converting to a dosage vector here
    // rather than retaining the genotypes keeps peak memory at one f64 column
    // per requested variant, which the returned covariates need anyway.
    let mut dosages: AHashMap<String, Vec<f64>> = AHashMap::with_capacity(variant_ids.len());
    // A plural read names no id in its errors, and a decode failure surfaces
    // mid-iteration, so the requested set is the only context a caller gets.
    let read_error = |e: Box<dyn Error>| -> Box<dyn Error> {
        format!(
            "failed to load conditioning variants ({}): {e}",
            variant_ids.join(", ")
        )
        .into()
    };
    let chunks = repo.get_by_variant_ids(variant_ids).map_err(&read_error)?;
    for chunk in chunks {
        let genotypes = chunk.map_err(&read_error)?;
        for genotype in genotypes {
            // First occurrence wins, matching `get_by_variant_id`, which stops
            // at the first row group holding the id. The entry API keeps this to
            // one hash lookup; `clippy::map_entry` does not flag the
            // `contains_key`/`insert` pair on an `AHashMap`.
            dosages
                .entry(genotype.variant_id.clone())
                .or_insert_with(|| dosage_vector(&genotype, dataset_sample_ids.len()));
        }
    }

    // A repeated request id yields one covariate per occurrence, matching the
    // per-id loop this replaced. The copy is not load-bearing downstream:
    // `ConditioningCovariate::column_name` is `cond::{variant_id}` and
    // `append_conditioning` uses `DataFrame::with_column`, which replaces a
    // same-named column, so repeated occurrences collapse to one design-matrix
    // column however many this returns.
    let mut covariates: Vec<ConditioningCovariate> = Vec::with_capacity(variant_ids.len());
    for variant_id in variant_ids {
        let dosage =
            dosages
                .get(variant_id.as_str())
                .cloned()
                .ok_or_else(|| -> Box<dyn Error> {
                    format!("conditioning variant not found in dataset: {variant_id}").into()
                })?;
        covariates.push(ConditioningCovariate {
            variant_id: variant_id.clone(),
            dosage,
        });
    }

    Ok(covariates)
}

/// Build conditioning covariates for `variant_ids` from the genotype dataset
/// at `genetic_data_path`.
///
/// Opens the parquet genotype repository once, then extracts every variant's
/// ALT dosage aligned to the dataset's master sample order in one batched read.
/// Used by a plain GWAS run (`--variant-covariates`) to condition on a fixed,
/// user-specified set of variants without the stepwise lead-selection loop.
/// Covariates come back in `variant_ids` order; an absent variant is an error.
///
/// A remote dataset consumes the process's accepted storage policy; a
/// local dataset never consults the owner.
pub fn conditioning_covariates_from_variant_ids(
    genetic_data_path: &str,
    variant_ids: &[String],
) -> Result<Vec<ConditioningCovariate>, Box<dyn Error>> {
    if variant_ids.is_empty() {
        return Ok(Vec::new());
    }
    let repo = ParquetGenotypeRepository::new(genetic_data_path)?;
    let dataset_sample_ids = repo.metadata.sample_ids.clone();
    conditioning_covariates_for_variants(&repo, variant_ids, &dataset_sample_ids)
}

#[cfg(test)]
mod tests {
    use super::*;
    use croaring::Bitmap;
    use empiroar_core::genotype_orientation::VariantOrientation;
    use empiroar_genotype_io::genetic_entity_repo::{
        BlockMetadata, BlockPlanRequest, GenericResult, GeneticEntityIterator,
    };
    use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
    use std::any::Any;
    use std::collections::HashSet;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Mutex;

    fn bitmap(indices: &[u32]) -> Bitmap {
        let mut b = Bitmap::new();
        for &i in indices {
            b.add(i);
        }
        b
    }

    const FIXTURE_SAMPLES: usize = 8;

    /// A variant whose only het carrier is sample `index`, so a decoded dosage
    /// vector identifies which variant it came from.
    fn fixture_genotype(variant_id: &str, index: u32) -> ETXRoaringGenotype {
        debug_assert!(
            (index as usize) < FIXTURE_SAMPLES,
            "the carrier index must be a real sample slot for the dosage to identify the variant"
        );
        ETXRoaringGenotype::from_bitmaps(
            variant_id.to_string(),
            bitmap(&[index]),
            Bitmap::new(),
            Bitmap::new(),
            VariantOrientation::default(),
        )
    }

    fn sample_ids(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("S{i:02}")).collect()
    }

    /// Genotype repository double that serves a fixed table laid out in
    /// caller-chosen chunks and counts the reads it is asked for.
    ///
    /// It measures only the shape of the call this module makes -- one plural
    /// read rather than one read per id -- and the consumption contract
    /// (multi-chunk, request order, absent ids, failing chunk). It cannot measure
    /// what that shape costs: the request counts that survive `plan_blocks`
    /// pruning are measured against the real parquet fixture in
    /// `batched_plan_fetches_fewer_footers_and_row_groups_than_the_per_id_loop`.
    ///
    /// Chunking mirrors `ParquetGenotypeRepository::get_by_variant_ids`: one
    /// chunk per stored block that contributed a requested id, storage order,
    /// and no chunk at all for a block none of the requested ids landed in.
    struct RecordingRepo {
        /// Stored blocks in storage order; the analogue of row groups.
        blocks: Vec<Vec<ETXRoaringGenotype>>,
        singular_reads: AtomicUsize,
        plural_reads: AtomicUsize,
        requested: Mutex<Vec<Vec<String>>>,
        /// When set, the plural read yields this error behind its first chunk,
        /// the way a row group that fails to decode surfaces mid-iteration.
        chunk_error: Option<String>,
    }

    impl RecordingRepo {
        fn new(blocks: Vec<Vec<ETXRoaringGenotype>>) -> Self {
            Self {
                blocks,
                singular_reads: AtomicUsize::new(0),
                plural_reads: AtomicUsize::new(0),
                requested: Mutex::new(Vec::new()),
                chunk_error: None,
            }
        }

        fn failing_after_first_chunk(mut self, message: &str) -> Self {
            self.chunk_error = Some(message.to_string());
            self
        }

        fn singular_reads(&self) -> usize {
            self.singular_reads.load(Ordering::SeqCst)
        }

        fn plural_reads(&self) -> usize {
            self.plural_reads.load(Ordering::SeqCst)
        }

        fn requested(&self) -> Vec<Vec<String>> {
            self.requested.lock().expect("requested lock").clone()
        }
    }

    impl GenotypeRepository for RecordingRepo {
        fn get_by_variant_id(&self, variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>> {
            self.singular_reads.fetch_add(1, Ordering::SeqCst);
            Ok(self
                .blocks
                .iter()
                .flatten()
                .find(|genotype| genotype.variant_id == variant_id)
                .cloned())
        }

        fn get_by_variant_ids(
            &self,
            variant_ids: &[String],
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            self.plural_reads.fetch_add(1, Ordering::SeqCst);
            self.requested
                .lock()
                .expect("requested lock")
                .push(variant_ids.to_vec());
            let mut chunks: Vec<GenericResult<Vec<ETXRoaringGenotype>>> = self
                .blocks
                .iter()
                .filter_map(|block| {
                    let matched: Vec<ETXRoaringGenotype> = block
                        .iter()
                        .filter(|genotype| variant_ids.contains(&genotype.variant_id))
                        .cloned()
                        .collect();
                    (!matched.is_empty()).then_some(Ok(matched))
                })
                .collect();
            if let Some(message) = &self.chunk_error {
                // Behind the first chunk, so the failure has to survive chunks
                // the consumer has already drained.
                chunks.insert(1.min(chunks.len()), Err(message.clone().into()));
            }
            Ok(Box::new(chunks.into_iter()))
        }

        fn stream_by_position(
            &self,
            _chromosome: &str,
            _start_pos: u64,
            _end_pos: u64,
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            Ok(Box::new(std::iter::empty()))
        }

        fn stream_variants(
            &self,
            _chunk_size: usize,
            _sample_filter: Option<&[String]>,
        ) -> GenericResult<GeneticEntityIterator<'_>> {
            Ok(Box::new(std::iter::empty()))
        }

        fn plan_blocks(
            &self,
            _request: &BlockPlanRequest<'_>,
        ) -> GenericResult<Vec<BlockMetadata>> {
            // This double serves its reads from `blocks` directly and has no
            // parquet layout to plan over. Returning an empty plan would read as
            // "this dataset holds nothing", silently disagreeing with the reads
            // above; planning belongs on the real fixture.
            unimplemented!("RecordingRepo has no block plan; plan against the parquet fixture")
        }

        fn as_any(&self) -> &dyn Any {
            self
        }
    }

    /// Six variants over three blocks of two, the shape a
    /// `rows_per_batch = 2` dataset produces.
    fn recording_repo() -> RecordingRepo {
        let ids: Vec<String> = (0..6)
            .map(|i| format!("chr1:{}:A:G", 1000 + i * 10))
            .collect();
        let blocks = ids
            .chunks(2)
            .enumerate()
            .map(|(block, chunk)| {
                chunk
                    .iter()
                    .enumerate()
                    .map(|(offset, id)| fixture_genotype(id, (block * 2 + offset) as u32))
                    .collect()
            })
            .collect();
        RecordingRepo::new(blocks)
    }

    fn fixture_ids() -> Vec<String> {
        (0..6)
            .map(|i| format!("chr1:{}:A:G", 1000 + i * 10))
            .collect()
    }

    #[test]
    fn dosage_counts_het_and_alt_hom() {
        let genotype = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            bitmap(&[1, 3]),
            bitmap(&[2]),
            Bitmap::new(),
            VariantOrientation::default(),
        );
        let dosage = dosage_vector(&genotype, 5);
        assert_eq!(dosage, vec![0.0, 1.0, 2.0, 1.0, 0.0]);
    }

    #[test]
    fn dosage_mean_imputes_missing() {
        // samples: 0 het(1), 1 alt_hom(2), 2 missing, 3 ref(0)
        let genotype = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:G".to_string(),
            bitmap(&[0]),
            bitmap(&[1]),
            bitmap(&[2]),
            VariantOrientation::default(),
        );
        let dosage = dosage_vector(&genotype, 4);
        // non-missing mean = (1 + 2 + 0) / 3 = 1.0
        assert_eq!(dosage[2], 1.0);
        assert_eq!(dosage[0], 1.0);
        assert_eq!(dosage[1], 2.0);
        assert_eq!(dosage[3], 0.0);
    }

    /// Every fixture variant carries exactly one het, at sample `index`, so this
    /// pins a covariate to the variant it was decoded from and would catch a
    /// dosage column paired with the wrong id.
    fn assert_dosage_identifies(covariate: &ConditioningCovariate, index: usize) {
        debug_assert!(
            index < FIXTURE_SAMPLES,
            "no fixture variant carries {index}"
        );
        assert_eq!(
            covariate.dosage.len(),
            FIXTURE_SAMPLES,
            "dosage must span the dataset sample order"
        );
        let expected: Vec<f64> = (0..FIXTURE_SAMPLES)
            .map(|sample| if sample == index { 1.0 } else { 0.0 })
            .collect();
        assert_eq!(
            covariate.dosage, expected,
            "dosage for {} must be the one decoded for index {index}",
            covariate.variant_id
        );
    }

    /// The call shape this phase changes: N requested ids reach the repository as
    /// ONE plural read rather than N singular reads. What that saves in requests
    /// depends on pruning and is measured on the real fixture instead; this test
    /// only pins the shape, which is true by construction of the double.
    #[test]
    fn batched_read_costs_one_repository_read_for_all_ids() {
        let repo = recording_repo();
        let ids = fixture_ids();

        let covariates =
            conditioning_covariates_for_variants(&repo, &ids, &sample_ids(FIXTURE_SAMPLES))
                .expect("batched read");

        assert_eq!(covariates.len(), 6, "one covariate per requested id");
        assert_eq!(
            repo.plural_reads(),
            1,
            "6 ids must cost 1 plural read, not 6"
        );
        assert_eq!(
            repo.singular_reads(),
            0,
            "the per-id singular read path must not be used any more"
        );
        assert_eq!(
            repo.requested(),
            vec![ids.clone()],
            "the whole id set must reach the repository in one request"
        );

        // The other half of the measurement: the per-id loop this replaced, run
        // against an identical double. 6 reads before, 1 after.
        let baseline = recording_repo();
        for id in &ids {
            conditioning_covariate_for_variant(&baseline, id, &sample_ids(FIXTURE_SAMPLES))
                .expect("per-variant read");
        }
        assert_eq!(
            baseline.singular_reads(),
            ids.len(),
            "baseline: the per-id loop cost one read per requested id"
        );
        assert_eq!(baseline.plural_reads(), 0, "baseline: never read in bulk");
    }

    /// The plural read yields one chunk per stored block, so a `.next()`-only or
    /// otherwise single-chunk consumer silently drops every variant outside the
    /// first block. Requesting ids from the first and last block of three also
    /// exercises the contract that a block contributing nothing yields no chunk.
    #[test]
    fn covariates_are_flattened_across_every_chunk() {
        let repo = recording_repo();
        let ids = fixture_ids();
        let requested = vec![
            ids[0].clone(),
            ids[1].clone(),
            ids[4].clone(),
            ids[5].clone(),
        ];

        let covariates =
            conditioning_covariates_for_variants(&repo, &requested, &sample_ids(FIXTURE_SAMPLES))
                .expect("multi-chunk read");

        assert_eq!(
            covariates
                .iter()
                .map(|c| c.variant_id.clone())
                .collect::<Vec<_>>(),
            requested,
            "ids from a later chunk must not be dropped"
        );
        assert_dosage_identifies(&covariates[0], 0);
        assert_dosage_identifies(&covariates[1], 1);
        assert_dosage_identifies(&covariates[2], 4);
        assert_dosage_identifies(&covariates[3], 5);
    }

    /// Conditioning covariates become design-matrix columns, so the returned
    /// order must be the request order even though the read returns storage
    /// order. A request that is the exact reverse of storage order fails loudly
    /// if the covariates are appended in read order.
    #[test]
    fn covariates_follow_request_order_not_storage_order() {
        let repo = recording_repo();
        let mut requested = fixture_ids();
        requested.reverse();

        let covariates =
            conditioning_covariates_for_variants(&repo, &requested, &sample_ids(FIXTURE_SAMPLES))
                .expect("reversed request");

        assert_eq!(
            covariates
                .iter()
                .map(|c| c.variant_id.clone())
                .collect::<Vec<_>>(),
            requested,
            "request order must survive the batched read"
        );
        for (position, covariate) in covariates.iter().enumerate() {
            assert_dosage_identifies(covariate, 5 - position);
        }
    }

    /// The plural read just omits an id the dataset does not carry, so the
    /// absent-id check has to be explicit. Losing it would silently condition on
    /// fewer variants than the user asked for.
    #[test]
    fn absent_variant_id_is_an_error_naming_the_variant() {
        let repo = recording_repo();
        let ids = fixture_ids();
        let requested = vec![ids[0].clone(), "chr1:9999:A:G".to_string(), ids[1].clone()];

        let error =
            conditioning_covariates_for_variants(&repo, &requested, &sample_ids(FIXTURE_SAMPLES))
                .expect_err("an absent conditioning variant must not be silently skipped");

        assert_eq!(
            error.to_string(),
            "conditioning variant not found in dataset: chr1:9999:A:G"
        );
    }

    /// A chunk that fails to decode arrives mid-iteration, after earlier chunks
    /// have been drained, and the plural read names no variant in its error where
    /// the singular path named the id it was asked for. The requested set has to
    /// be added back or a corrupt row group is undiagnosable.
    #[test]
    fn failing_chunk_is_reported_with_the_requested_ids() {
        let repo = recording_repo().failing_after_first_chunk("row group 1: corrupt genotype cell");
        let ids = fixture_ids();
        let requested = vec![ids[0].clone(), ids[4].clone()];

        let error =
            conditioning_covariates_for_variants(&repo, &requested, &sample_ids(FIXTURE_SAMPLES))
                .expect_err("a failing chunk must not be swallowed");

        assert_eq!(
            error.to_string(),
            format!(
                "failed to load conditioning variants ({}, {}): row group 1: corrupt genotype cell",
                requested[0], requested[1]
            )
        );
    }

    /// A duplicated request id must yield one covariate per occurrence (the loop
    /// runs once per element), and the plural read returns
    /// each stored row once, so the duplicate has to be re-emitted here.
    #[test]
    fn duplicate_request_ids_emit_one_covariate_per_occurrence() {
        let repo = recording_repo();
        let ids = fixture_ids();
        let requested = vec![ids[3].clone(), ids[0].clone(), ids[3].clone()];

        let covariates =
            conditioning_covariates_for_variants(&repo, &requested, &sample_ids(FIXTURE_SAMPLES))
                .expect("duplicated request");

        assert_eq!(
            covariates
                .iter()
                .map(|c| c.variant_id.clone())
                .collect::<Vec<_>>(),
            requested,
            "a repeated id must appear once per occurrence, in place"
        );
        assert_dosage_identifies(&covariates[0], 3);
        assert_dosage_identifies(&covariates[1], 0);
        assert_dosage_identifies(&covariates[2], 3);
        assert_eq!(covariates[0].dosage, covariates[2].dosage);
    }

    #[test]
    fn empty_request_reads_nothing() {
        let repo = recording_repo();

        let covariates =
            conditioning_covariates_for_variants(&repo, &[], &sample_ids(FIXTURE_SAMPLES))
                .expect("empty request");

        assert!(covariates.is_empty());
        assert_eq!(repo.plural_reads(), 0, "an empty request must not read");
        assert_eq!(repo.singular_reads(), 0);
    }

    /// Build a 6-variant dataset over 2 files, the first holding 2 row groups,
    /// so a plural read really does come back in several chunks and in
    /// file/row-group order rather than request order.
    fn build_multi_row_group_dataset() -> tempfile::TempDir {
        let tmp = tempfile::tempdir().expect("tempdir");
        let roar_dir = tmp.path().join("dataset.roar");
        let genotypes: Vec<ETXRoaringGenotype> = fixture_ids()
            .iter()
            .enumerate()
            .map(|(index, id)| fixture_genotype(id, index as u32))
            .collect();
        ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids(FIXTURE_SAMPLES))
            .output_path(roar_dir.to_str().expect("roar dir path"))
            .description("conditioning covariate batched read fixture")
            .rows_per_batch(2)
            .batches_per_file(2)
            .threads(1)
            .build()
            .expect("build multi-row-group dataset");
        tmp
    }

    /// The requests a plan will cost: distinct candidate files (one parquet
    /// footer fetch each) and distinct row groups (one column-chunk range read
    /// each). Counting distinct `(file, row group)` pairs rather than plan
    /// entries keeps the number independent of how `plan_blocks` packs row groups
    /// into blocks.
    fn plan_footprint(repo: &ParquetGenotypeRepository, variant_ids: &[String]) -> (usize, usize) {
        let plan = VariantSelectionPlan::new(None, Vec::new(), Some(variant_ids.to_vec()));
        // The unbounded block size the id reads use, so no row group is split
        // across blocks and appears twice.
        let blocks = repo
            .plan_blocks(&BlockPlanRequest::new(usize::MAX).with_selection_plan(&plan))
            .expect("plan blocks");
        let mut files: HashSet<&str> = HashSet::new();
        let mut row_groups: HashSet<(&str, usize)> = HashSet::new();
        for segment in blocks.iter().flat_map(|block| block.row_groups.iter()) {
            files.insert(segment.metadata.file_path.as_str());
            row_groups.insert((
                segment.metadata.file_path.as_str(),
                segment.metadata.row_group_index,
            ));
        }
        (files.len(), row_groups.len())
    }

    /// The measurement for this phase, taken on the real parquet fixture because
    /// both plans are position-pruned and only the pruned numbers are the network
    /// cost. The double cannot see this: a pruning regression would leave its
    /// "one plural read" assertion green.
    ///
    /// The batched plan is one `plan_blocks` call against the loop's one per id,
    /// which is the shape of the two code paths rather than something to assert.
    /// What is not structural is what survives pruning, below.
    #[test]
    fn batched_plan_fetches_fewer_footers_and_row_groups_than_the_per_id_loop() {
        let tmp = build_multi_row_group_dataset();
        let roar_dir = tmp.path().join("dataset.roar");
        let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
            .expect("repo open");
        let ids = fixture_ids();

        // Fixture layout the numbers below depend on: positions 1000..1050 at
        // `rows_per_batch(2).batches_per_file(2)`, so file 0 spans 1000-1030 over
        // 2 row groups and file 1 spans 1040-1050 over 1.
        assert_eq!(
            repo.metadata.file_mappings.len(),
            2,
            "fixture must span 2 files"
        );

        assert_eq!(
            plan_footprint(&repo, &ids),
            (2, 3),
            "one plan over all 6 ids reaches 2 footers and 3 row groups"
        );

        let mut loop_total = (0usize, 0usize);
        for id in &ids {
            let single = plan_footprint(&repo, std::slice::from_ref(id));
            assert_eq!(
                single,
                (1, 1),
                "a singular plan is position-pruned to the one file and row group holding {id}"
            );
            loop_total = (loop_total.0 + single.0, loop_total.1 + single.1);
        }
        assert_eq!(
            loop_total,
            (6, 6),
            "the per-id loop pays a footer fetch and a row-group read per id"
        );
    }

    /// End-to-end against the real parquet repository: the batched read must
    /// agree with the per-variant reads it replaced, variant for variant, on a
    /// dataset whose storage order differs from the request order and whose rows
    /// span several row groups and files. The mock can be made to lie about
    /// chunking; this test cannot.
    #[test]
    fn batched_read_matches_per_variant_reads_on_a_real_dataset() {
        let tmp = build_multi_row_group_dataset();
        let roar_dir = tmp.path().join("dataset.roar");
        let repo = ParquetGenotypeRepository::new(roar_dir.to_str().expect("dataset path"))
            .expect("repo open");
        let dataset_sample_ids = repo.metadata.sample_ids.clone();
        // The chunking this exercises is vacuous on a single-file, single-row-group
        // dataset. `batched_plan_...` pins the full layout (2 files, 3 row groups)
        // exactly; requesting all 6 ids here means a consumer that read only the
        // first chunk would come back missing 4 of them.
        assert_eq!(
            repo.metadata.file_mappings.len(),
            2,
            "fixture must span 2 files"
        );

        let mut requested = fixture_ids();
        requested.reverse();

        let batched = conditioning_covariates_for_variants(&repo, &requested, &dataset_sample_ids)
            .expect("batched read");
        let per_variant: Vec<ConditioningCovariate> = requested
            .iter()
            .map(|id| {
                conditioning_covariate_for_variant(&repo, id, &dataset_sample_ids)
                    .expect("per-variant read")
            })
            .collect();

        assert_eq!(batched.len(), per_variant.len());
        for (batched, expected) in batched.iter().zip(per_variant.iter()) {
            assert_eq!(batched.variant_id, expected.variant_id, "column order");
            assert_eq!(
                batched.dosage, expected.dosage,
                "dosage for {} must be unchanged by batching",
                expected.variant_id
            );
        }
    }

    /// The public entry point must keep aligning dosages to
    /// `repo.metadata.sample_ids` and keep erroring on an absent id.
    #[test]
    fn from_variant_ids_aligns_to_dataset_sample_order() {
        let tmp = build_multi_row_group_dataset();
        let roar_dir = tmp.path().join("dataset.roar");
        let path = roar_dir.to_str().expect("dataset path");
        let ids = fixture_ids();
        let requested = vec![ids[5].clone(), ids[2].clone()];

        let covariates = conditioning_covariates_from_variant_ids(path, &requested)
            .expect("covariates from path");

        assert_eq!(
            covariates
                .iter()
                .map(|c| c.variant_id.clone())
                .collect::<Vec<_>>(),
            requested
        );
        assert_dosage_identifies(&covariates[0], 5);
        assert_dosage_identifies(&covariates[1], 2);

        let error = conditioning_covariates_from_variant_ids(path, &["chr1:9999:A:G".to_string()])
            .expect_err("absent id must error");
        assert_eq!(
            error.to_string(),
            "conditioning variant not found in dataset: chr1:9999:A:G"
        );
    }
}
