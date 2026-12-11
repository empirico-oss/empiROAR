//! The write stack for a ROAR-to-ROAR rewrite.
//!
//! One operation reaches this: [`crate::pipeline::missingness`], which reads a
//! written dataset back, injects a seeded mask as the rows stream out, and writes
//! them again. It composes and nothing else — minor encoding is
//! `empiroar-convert`'s and the parquet write is `empiroar-genotype-io`'s.
//!
//! ```text
//! GenotypeBatchSource            the masked reader over a written dataset
//!   -> MinorEncodingSource       told whether the arriving rows are encoded
//!   -> ParquetSerializingSource  renders a batch to Arrow
//!   -> write_chrom_partitions_…  writes one chromosome's part files
//! ```
//!
//! # Why this is not `convert --inject-missingness`
//!
//! It composes roughly what `empiroar-convert`'s `--from roar` path composes, and
//! collapsing the two would be the obvious de-duplication. It is deliberately not
//! done. A mask is destructive and its input is an ordinary `.roar` dataset, so a
//! `convert` flag that injected missingness would be one typo away from rewriting
//! a production cohort with synthetic missing calls — a dataset that then looks
//! entirely normal. Keeping the rewrite inside a prototype crate, reachable only
//! through `add_missingness`, is what makes that mistake unavailable. The
//! duplication that buys is this file and [`crate::pipeline::dataset`]: a stack
//! with one decorator and a chromosome loop.
//!
//! # Why the tier is not the caller's to declare
//!
//! `reference_used` in `metadata.json` is the flag every downstream reader
//! consults to decide whether REF/ALT labels are trustworthy. A mask relabels
//! nothing, so the claim belongs to the *input* dataset and is carried forward
//! from its own `metadata.json` rather than re-derived here — see
//! [`WriteStack::for_roar_rewrite`] for what goes wrong when it is guessed.

use empiroar_convert::convert::wrap_with_minor_encoding;
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource;
use empiroar_genotype_io::parquet_utils::{
    make_genotypes_schema, write_chrom_partitions_with_mappings_with_storage,
    ChromPartitionWriteResult, DatasetCodingMetadata, ParquetSerializingSource, VariantSource,
};
use empiroar_storage::StorageBackend;

use crate::error::Result;

/// A composed write stack over one caller-provided [`GenotypeBatchSource`].
///
/// Owns the source for the whole run rather than being rebuilt per chromosome:
/// `GenotypeBatchSource` is `Sync` random access, so every chromosome worker
/// shares one stack, and the minor-encoding stage's cohort size is read once
/// instead of once per chromosome.
pub struct WriteStack {
    source: ParquetSerializingSource<Box<dyn GenotypeBatchSource>>,
    /// Settled by the constructor from the input dataset's own claims, so what
    /// lands in `metadata.json` and the stages that were actually assembled are
    /// decided together and cannot drift apart.
    coding: DatasetCodingMetadata,
}

impl WriteStack {
    /// Compose the stack over rows read back out of a written ROAR dataset, whose
    /// coding claims `input_coding` carries as `metadata.json` records them.
    ///
    /// The two things a rewrite needs are both facts of the input dataset rather
    /// than of the stack:
    ///
    /// `input_coding.minor_allele_encoded` tells minor encoding that the bitmaps
    /// reaching it are already encoded. Getting that wrong is silent data
    /// corruption, not an error: the flip is re-derived from the stored bitmaps as
    /// if they were ALT-coded, so for a row that is stored flipped the flag comes
    /// back `false` while the bitmaps stay put, and the hom-REF complement held in
    /// `encoded_homs` is then read as alternate homozygotes — every genotype on
    /// that row inverted, in a dataset that looks entirely normal.
    ///
    /// The rest of `input_coding` is carried forward verbatim, because a mask
    /// changes no REF/ALT label: deriving `reference_used` from this stack instead
    /// would recommit a Tier B input as Tier C, discarding the claim that its
    /// labels are reference-anchored along with the unaligned-variant policy
    /// recorded beside them. Only `minor_allele_encoded` is restated, and it is
    /// `true` either way — an already-encoded input passes through encoded, an
    /// unencoded one is encoded on the way out.
    pub fn for_roar_rewrite(
        source: Box<dyn GenotypeBatchSource>,
        input_coding: DatasetCodingMetadata,
    ) -> Self {
        // Minor encoding complements over `0..master_n_samples`, so this must be
        // the cohort size the bitmaps are indexed against — read from the source
        // rather than accepted as an argument, because a caller-supplied count
        // that was too small would silently truncate every hom-ref complement.
        // ROAR bitmaps are u32-indexed, so a cohort that does not fit `u32` is
        // unrepresentable by the format itself and cannot reach this point; the
        // saturating conversion keeps the constructor infallible rather than
        // adding an error path nothing can take.
        let master_n_samples = u32::try_from(source.get_sample_ids().len()).unwrap_or(u32::MAX);
        let encoded =
            wrap_with_minor_encoding(source, master_n_samples, input_coding.minor_allele_encoded);
        Self {
            source: ParquetSerializingSource::new(encoded),
            coding: DatasetCodingMetadata {
                minor_allele_encoded: true,
                ..input_coding
            },
        }
    }

    /// The coding contract this stack actually implements, for
    /// `MetadataContribution::coding`.
    pub fn coding(&self) -> DatasetCodingMetadata {
        self.coding
    }

    /// Sample ids in bitmap-index order, for `MetadataContribution::sample_ids`.
    pub fn sample_ids(&self) -> Vec<String> {
        self.source.get_sample_ids()
    }

    pub fn chromosomes(&self) -> Vec<String> {
        self.source.get_chromosomes()
    }

    pub fn variants_per_chrom(&self, chrom: &str) -> usize {
        self.source.get_variants_per_chrom(chrom)
    }

    /// Write one chromosome's part files, starting at part index
    /// `start_file_index`.
    ///
    /// The caller drives chromosomes and owns the metadata commit; per
    /// chromosome is the smallest unit the writer parallelises over internally,
    /// so there is nothing finer to expose. The schema is built here rather than
    /// cached because it is one small allocation per chromosome and caching it
    /// would put an `arrow` type in this crate's public surface.
    pub fn write_chrom(
        &self,
        base_path: &str,
        chrom: &str,
        start_file_index: usize,
        options: &GenotypeShardWriteOptions,
        storage: &dyn StorageBackend,
    ) -> Result<ChromPartitionWriteResult> {
        Ok(write_chrom_partitions_with_mappings_with_storage(
            base_path,
            chrom,
            start_file_index,
            make_genotypes_schema(),
            &self.source,
            options,
            storage,
        )?)
    }
}

#[cfg(test)]
mod tests {
    use std::io;

    use croaring::Bitmap;
    use empiroar_convert::convert::ReferenceUnalignedVariants;
    use empiroar_core::genetic_entity_type::GeneticEntityType;
    use empiroar_core::genetic_utils::ETXRoaringGenotype;
    use empiroar_core::genotype_orientation::VariantOrientation;
    use empiroar_core::hard_call_rule::{HardCallRule, SourceField};
    use empiroar_genotype_io::parquet_utils::genotype_source::{GenotypeBatch, VariantMetadata};
    use empiroar_genotype_io::parquet_utils::{OrientedVariantRow, RoarVariantInfo};

    use super::*;

    const COHORT: u32 = 10;

    /// One planned row: a position and the three bitmaps at it.
    struct RowSpec {
        pos: u32,
        hets: Vec<u32>,
        alt_homs: Vec<u32>,
        missings: Vec<u32>,
    }

    /// A hand-built source over a fixed row list.
    ///
    /// Deliberately not a ROAR dataset on disk: the composition under test is
    /// generic over its source, and reading one back would couple this test to
    /// the parquet writer for no gain.
    struct ListSource {
        rows: Vec<RowSpec>,
        orientation: VariantOrientation,
    }

    impl ListSource {
        /// Rows as the decode path emits them: provisional PLINK labelling, and
        /// nothing minor-encoded yet.
        fn decoded(rows: Vec<RowSpec>) -> Self {
            Self {
                rows,
                orientation: VariantOrientation::PROVISIONAL_PLINK,
            }
        }

        /// Rows as they come back off a written ROAR dataset, where
        /// `encoded_allele_flip` already describes the stored bitmaps.
        fn already_encoded(rows: Vec<RowSpec>, flip: bool) -> Self {
            Self {
                rows,
                orientation: VariantOrientation {
                    encoded_allele_is_alt: true,
                    encoded_allele_flip: flip,
                },
            }
        }

        fn row(&self, spec: &RowSpec) -> OrientedVariantRow {
            let id = format!("chr1:{}:A:T", spec.pos);
            OrientedVariantRow::new(
                VariantMetadata {
                    chrom: "chr1".to_string(),
                    pos: spec.pos,
                    id: id.clone(),
                    ref_allele: "A".to_string(),
                    alt_allele: "T".to_string(),
                    info: RoarVariantInfo::empty(),
                },
                self.orientation,
                ETXRoaringGenotype::from_bitmaps(
                    id,
                    spec.hets.iter().copied().collect::<Bitmap>(),
                    spec.alt_homs.iter().copied().collect::<Bitmap>(),
                    spec.missings.iter().copied().collect::<Bitmap>(),
                    self.orientation,
                ),
            )
        }
    }

    impl GenotypeBatchSource for ListSource {
        fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
            if chrom != "chr1" {
                return Ok(GenotypeBatch::default());
            }
            let end = (start + count).min(self.rows.len());
            if start >= end {
                return Ok(GenotypeBatch::default());
            }
            Ok(GenotypeBatch::new(
                self.rows[start..end].iter().map(|s| self.row(s)).collect(),
            ))
        }

        fn get_chromosomes(&self) -> Vec<String> {
            vec!["chr1".to_string()]
        }

        fn get_variants_per_chrom(&self, chrom: &str) -> usize {
            if chrom == "chr1" {
                self.rows.len()
            } else {
                0
            }
        }

        fn get_sample_ids(&self) -> Vec<String> {
            (0..COHORT).map(|i| format!("s{i}")).collect()
        }
    }

    /// Three rows with the alt-minor carrier pattern, so minor encoding is a
    /// no-op on the bitmaps.
    fn three_rows() -> ListSource {
        ListSource::decoded(vec![
            RowSpec {
                pos: 100,
                hets: vec![0],
                alt_homs: vec![1],
                missings: vec![9],
            },
            RowSpec {
                pos: 200,
                hets: vec![2],
                alt_homs: vec![],
                missings: vec![],
            },
            RowSpec {
                pos: 300,
                hets: vec![3],
                alt_homs: vec![],
                missings: vec![],
            },
        ])
    }

    /// The row a written ROAR dataset holds when REF turned out to be the minor
    /// allele: `encoded_homs` is the hom-REF complement and the orientation says
    /// so.
    fn one_already_flipped_row() -> Vec<RowSpec> {
        vec![RowSpec {
            pos: 100,
            hets: vec![0],
            alt_homs: vec![1, 7, 8],
            missings: vec![9],
        }]
    }

    /// The reason this constructor exists. Told the input is already encoded, the
    /// stack leaves the row exactly as it found it; told nothing — the
    /// freshly-decoded contract — the flip flag comes back `false` over unchanged
    /// bitmaps, so the hom-REF complement in `encoded_homs` would be committed
    /// as alternate homozygotes and every genotype on the row read back inverted.
    #[test]
    fn a_rewrite_keeps_an_already_encoded_rows_flip_flag_and_bitmaps() {
        let stack = WriteStack::for_roar_rewrite(
            Box::new(ListSource::already_encoded(one_already_flipped_row(), true)),
            DatasetCodingMetadata::new(true, true, Some(ReferenceUnalignedVariants::Keep)),
        );
        let batch = stack.source.inner().next_batch("chr1", 0, 1).unwrap();
        let row = &batch.rows[0];
        assert!(
            row.orientation().encoded_allele_flip,
            "the input's flip describes the stored bitmaps and must survive"
        );
        assert_eq!(row.genotype().hets.to_vec(), vec![0]);
        assert_eq!(row.genotype().encoded_homs.to_vec(), vec![1, 7, 8]);
        assert_eq!(row.genotype().missings.to_vec(), vec![9]);

        let as_if_fresh = WriteStack::for_roar_rewrite(
            Box::new(ListSource::already_encoded(one_already_flipped_row(), true)),
            DatasetCodingMetadata::new(true, false, Some(ReferenceUnalignedVariants::Keep)),
        );
        let mislabelled = as_if_fresh.source.inner().next_batch("chr1", 0, 1).unwrap();
        assert!(
            !mislabelled.rows[0].orientation().encoded_allele_flip,
            "the failure mode being prevented: re-derived from the bitmaps as if \
             they were ALT-coded, the flip is lost while the bitmaps stay put"
        );
        assert_eq!(
            mislabelled.rows[0].genotype().encoded_homs.to_vec(),
            vec![1, 7, 8]
        );
    }

    /// The argument is honoured in both directions: an input that was never
    /// minor-encoded is encoded on the way out, so a rewrite of a Tier C
    /// parquet-ALT dataset produces the same storage as a first write of it.
    #[test]
    fn a_rewrite_of_an_unencoded_input_is_minor_encoded_on_the_way_out() {
        // ac_alt = 2*5 + 1 = 11, ac_ref = 2*3 + 1 = 7, so REF is minor.
        let source = ListSource::decoded(vec![RowSpec {
            pos: 100,
            hets: vec![0],
            alt_homs: vec![2, 3, 4, 5, 6],
            missings: vec![9],
        }]);
        let stack = WriteStack::for_roar_rewrite(
            Box::new(source),
            DatasetCodingMetadata::new(false, false, None),
        );
        let batch = stack.source.inner().next_batch("chr1", 0, 1).unwrap();
        let row = &batch.rows[0];
        assert!(row.orientation().encoded_allele_flip, "ref-minor must flip");
        assert_eq!(
            row.genotype().encoded_homs.to_vec(),
            vec![1, 7, 8],
            "complement of hets ∪ alt_homs ∪ missings over 0..10"
        );
        assert!(
            stack.coding().minor_allele_encoded,
            "the output is encoded whatever the input was"
        );
    }

    /// A mask relabels nothing, so the tier, the unaligned-variant policy, the
    /// entity type and the hard-call rule are the input's and are committed
    /// unchanged — a stack that derived them from itself would recommit a Tier B
    /// input as Tier C.
    #[test]
    fn a_rewrite_commits_the_input_datasets_claims_rather_than_deriving_its_own() {
        let hard_calls = HardCallRule::file(SourceField::Genotypes);
        let input_coding = DatasetCodingMetadata {
            genetic_entity_type: GeneticEntityType::GeneBurden,
            ..DatasetCodingMetadata::new(true, true, Some(ReferenceUnalignedVariants::Drop))
                .with_hard_calls(Some(hard_calls))
        };
        let stack = WriteStack::for_roar_rewrite(Box::new(three_rows()), input_coding);

        let coding = stack.coding();
        assert!(coding.reference_used, "the input's tier claim is carried");
        assert!(coding.minor_allele_encoded);
        assert_eq!(
            coding.reference_unaligned_variants,
            Some(ReferenceUnalignedVariants::Drop)
        );
        assert_eq!(coding.genetic_entity_type, GeneticEntityType::GeneBurden);
        assert_eq!(coding.hard_calls, Some(hard_calls));
    }

    /// End to end through the writer: a rewrite must survive serialization and
    /// read back with its storage orientation intact.
    #[test]
    fn a_rewritten_row_survives_the_round_trip_through_parquet() {
        use empiroar_genotype_io::parquet_utils::{
            commit_metadata_incremental_cas, MetadataContribution, RoarGenotypeSource,
        };

        let dir = tempfile::tempdir().expect("tempdir");
        let base = dir.path().to_str().expect("utf8 path").to_string();
        let storage = empiroar_storage::LocalStorageBackend::new();

        let stack = WriteStack::for_roar_rewrite(
            Box::new(ListSource::already_encoded(one_already_flipped_row(), true)),
            DatasetCodingMetadata::new(true, true, Some(ReferenceUnalignedVariants::Keep)),
        );
        let options = GenotypeShardWriteOptions {
            rows_per_batch: 2,
            batches_per_file: 1,
            ..Default::default()
        };
        let summary = stack
            .write_chrom(&base, "chr1", 0, &options, &storage)
            .expect("write chr1");
        assert_eq!(summary.rows_written, 1);

        commit_metadata_incremental_cas(
            &base,
            MetadataContribution {
                sample_ids: stack.sample_ids(),
                description: "align.rs round trip".to_string(),
                new_file_mappings: summary.file_mappings,
                duration_seconds: None,
                resource_profile: None,
                coding: stack.coding(),
            },
            empiroar_storage::WriteMode::Overwrite,
            &storage,
        )
        .expect("commit metadata");

        let reopened = RoarGenotypeSource::new(&base, 8).expect("reopen dataset");
        assert_eq!(reopened.get_variants_per_chrom("chr1"), 1);
        let batch = reopened.next_batch("chr1", 0, 1).expect("read back");
        let row = &batch.rows[0];
        assert!(
            row.orientation().encoded_allele_flip,
            "the stored flip must survive the parquet columns"
        );
        assert_eq!(row.genotype().encoded_homs.to_vec(), vec![1, 7, 8]);
    }
}
