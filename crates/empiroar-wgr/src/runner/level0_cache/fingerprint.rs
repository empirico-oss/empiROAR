//! What a phenotype's Level 0 blocks were computed from, reduced to digests.
//!
//! A digest must be the same on every run of one build for the same inputs.
//! The manifest header keys the commit and architecture, so the requirement
//! is determinism, not stability across builds: nothing here may depend on a
//! `RandomState` hasher or on hash-set iteration order.
//!
//! Every digest is FNV-1a over little-endian bytes in a fixed order. Floats
//! hash by bit pattern after two canonicalizations: every NaN (the missing
//! value) hashes as one quiet NaN, and `-0.0` hashes as `0.0`. Collections
//! are length-prefixed so adjacent fields cannot trade elements.

use crate::entities::{GramStrategy, WgrError};
use crate::loco_generator::{PhenotypeFoldMetadata, TraitType};
use crate::runner::level0::Level0Selection;
use empiroar_genotype_io::parquet_utils::{ChromosomeFileMapping, ParquetDatasetMetadata};
use empiroar_genotype_io::sidecar::{fnv1a64, Fnv1a64};
use ndarray::{ArrayView1, ArrayView2};
use serde::{Deserialize, Serialize};

const CANONICAL_NAN_BITS: u64 = 0x7ff8_0000_0000_0000;

/// Run-wide inputs, computed once per run.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(in crate::runner) struct Level0RunInputs {
    covariate_columns: Vec<String>,
    covariate_values: u64,
    block_size: usize,
    total_variants: usize,
    variant_plan: u64,
    gram_strategy: GramStrategy,
}

/// One phenotype's inputs, computed once per phenotype.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(in crate::runner) struct Level0PhenotypeInputs {
    trait_type: TraitType,
    values: u64,
    folds: u64,
}

/// Everything one phenotype's Level 0 blocks depend on besides the sample
/// universe, which keys the cache directory.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub(in crate::runner) struct Level0Inputs {
    run: Level0RunInputs,
    phenotype: Level0PhenotypeInputs,
}

impl Level0RunInputs {
    /// `covariates` is the raw matrix every phenotype standardizes from,
    /// read once in place. `variant_plan` is [`variant_plan_digest`].
    pub(in crate::runner) fn new(
        covariate_columns: Vec<String>,
        covariates: ArrayView2<f64>,
        block_size: usize,
        total_variants: usize,
        variant_plan: u64,
        gram_strategy: GramStrategy,
    ) -> Self {
        let mut hasher = Fnv1a64::new();
        write_len(&mut hasher, covariates.nrows());
        write_len(&mut hasher, covariates.ncols());
        covariates
            .iter()
            .for_each(|&value| write_f64(&mut hasher, value));
        Self {
            covariate_columns,
            covariate_values: hasher.finish(),
            block_size,
            total_variants,
            variant_plan,
            gram_strategy,
        }
    }
}

impl Level0PhenotypeInputs {
    /// `values` are the phenotype as loaded, in universe order, with NaN for
    /// a missing sample, so the digest covers missingness too. `folds` are
    /// the phenotype's cross-validation folds.
    pub(in crate::runner) fn new(
        trait_type: TraitType,
        values: ArrayView1<f64>,
        folds: &PhenotypeFoldMetadata,
    ) -> Self {
        let mut hasher = Fnv1a64::new();
        write_len(&mut hasher, values.len());
        values
            .iter()
            .for_each(|&value| write_f64(&mut hasher, value));
        Self {
            trait_type,
            values: hasher.finish(),
            folds: folds_digest(folds),
        }
    }
}

impl Level0Inputs {
    pub(in crate::runner) fn new(run: Level0RunInputs, phenotype: Level0PhenotypeInputs) -> Self {
        Self { run, phenotype }
    }

    /// The first input that differs from `cached`, named for the miss log.
    /// Both sides are destructured without `..` and compared by field name,
    /// so a new input cannot be left out or paired with the wrong field.
    pub(super) fn first_difference(&self, cached: &Self) -> Option<&'static str> {
        let Self { run, phenotype } = self;
        let Level0RunInputs {
            covariate_columns,
            covariate_values,
            block_size,
            total_variants,
            variant_plan,
            gram_strategy,
        } = run;
        let Level0PhenotypeInputs {
            trait_type,
            values,
            folds,
        } = phenotype;
        let Self {
            run: cached_run,
            phenotype: cached_phenotype,
        } = cached;
        let Level0RunInputs {
            covariate_columns: cached_covariate_columns,
            covariate_values: cached_covariate_values,
            block_size: cached_block_size,
            total_variants: cached_total_variants,
            variant_plan: cached_variant_plan,
            gram_strategy: cached_gram_strategy,
        } = cached_run;
        let Level0PhenotypeInputs {
            trait_type: cached_trait_type,
            values: cached_values,
            folds: cached_folds,
        } = cached_phenotype;
        [
            (
                "covariate columns",
                covariate_columns != cached_covariate_columns,
            ),
            (
                "covariate values",
                covariate_values != cached_covariate_values,
            ),
            ("block size", block_size != cached_block_size),
            ("variant count", total_variants != cached_total_variants),
            ("variant selection", variant_plan != cached_variant_plan),
            ("gram strategy", gram_strategy != cached_gram_strategy),
            ("trait type", trait_type != cached_trait_type),
            ("phenotype values", values != cached_values),
            ("fold assignment", folds != cached_folds),
        ]
        .into_iter()
        .find_map(|(name, differs)| differs.then_some(name))
    }
}

/// Which variants Level 0 reads: the dataset (see [`write_dataset`]) and the
/// selection on it. Id sets hash independently of iteration order.
pub(in crate::runner) fn variant_plan_digest(
    dataset: &ParquetDatasetMetadata,
    selection: &Level0Selection<'_>,
) -> Result<u64, WgrError> {
    let mut hasher = Fnv1a64::new();
    write_dataset(&mut hasher, dataset)?;
    match selection {
        Level0Selection::All => hasher.write(&[0]),
        Level0Selection::Survivors(ids) => {
            hasher.write(&[1]);
            write_id_set(&mut hasher, ids.iter().map(String::as_str));
        }
        Level0Selection::Plan(plan) => {
            hasher.write(&[2]);
            let mut chromosomes: Vec<&str> = plan
                .chromosome_filter()
                .into_iter()
                .flatten()
                .map(String::as_str)
                .collect();
            chromosomes.sort_unstable();
            hasher.write(&[u8::from(plan.chromosome_filter().is_some())]);
            write_len(&mut hasher, chromosomes.len());
            chromosomes
                .iter()
                .for_each(|chromosome| write_str(&mut hasher, chromosome));
            write_len(&mut hasher, plan.regional_intervals().len());
            for interval in plan.regional_intervals() {
                write_str(&mut hasher, &interval.chromosome);
                hasher.write(&interval.start_pos.to_le_bytes());
                hasher.write(&interval.end_pos.to_le_bytes());
            }
            match plan.variant_id_set() {
                Some(ids) => {
                    hasher.write(&[1]);
                    write_id_set(&mut hasher, ids.iter().map(String::as_str));
                }
                None => hasher.write(&[0]),
            }
            match plan.allowlist() {
                Some(allowlist) => {
                    hasher.write(&[1]);
                    write_id_set(&mut hasher, allowlist.iter().map(|id| id.as_ref()));
                }
                None => hasher.write(&[0]),
            }
        }
    }
    Ok(hasher.finish())
}

/// The dataset fields that decide what Level 0 decodes: the sample order,
/// every file's path, chromosome, range, and row count, the format version,
/// the genotype coding, and the write time, so a dataset rewritten in place
/// is a different dataset. Destructured without `..`, so a new field must be
/// classified here.
fn write_dataset(hasher: &mut Fnv1a64, dataset: &ParquetDatasetMetadata) -> Result<(), WgrError> {
    let ParquetDatasetMetadata {
        total_sample_count,
        total_entity_count,
        sample_ids,
        file_mappings,
        roar_format_version,
        last_updated_utc,
        reference_used,
        minor_allele_encoded,
        reference_unaligned_variants,
        genetic_entity_type,
        hard_calls,
        // Free text and run telemetry of the writer; a rewrite already moves
        // `last_updated_utc`.
        description: _,
        package_version: _,
        duration_seconds: _,
        resource_profile: _,
    } = dataset;
    write_len(hasher, *total_sample_count);
    write_len(hasher, *total_entity_count);
    write_len(hasher, sample_ids.len());
    sample_ids.iter().for_each(|id| write_str(hasher, id));
    write_len(hasher, file_mappings.len());
    for mapping in file_mappings {
        let ChromosomeFileMapping {
            chrom,
            min_pos,
            max_pos,
            file_path,
            row_count,
        } = mapping;
        write_str(hasher, chrom);
        hasher.write(&min_pos.to_le_bytes());
        hasher.write(&max_pos.to_le_bytes());
        write_str(hasher, file_path);
        write_len(hasher, *row_count);
    }
    hasher.write(&roar_format_version.to_le_bytes());
    write_str(hasher, last_updated_utc);
    hasher.write(&[u8::from(*reference_used), u8::from(*minor_allele_encoded)]);
    match reference_unaligned_variants {
        Some(policy) => {
            hasher.write(&[1]);
            write_str(hasher, policy);
        }
        None => hasher.write(&[0]),
    }
    let encoded = serde_json::to_string(&(genetic_entity_type, hard_calls)).map_err(|e| {
        WgrError::ComputationError(format!("Failed to digest the dataset coding: {e}"))
    })?;
    write_str(hasher, &encoded);
    Ok(())
}

/// Destructured without `..`, so a new fold field must be classified here.
fn folds_digest(folds: &PhenotypeFoldMetadata) -> u64 {
    let PhenotypeFoldMetadata {
        valid_per_fold,
        direct_fold_grams,
        // Derived from `valid_per_fold`.
        valid_cv_sizes: _,
        // Derived from the valid set and the universe-level fold assignment,
        // which is a function of the universe the directory is keyed by.
        missing_indices: _,
        n_missing: _,
        missing_per_fold: _,
        sample_to_fold: _,
    } = folds;
    let mut hasher = Fnv1a64::new();
    hasher.write(&[u8::from(*direct_fold_grams)]);
    write_len(&mut hasher, valid_per_fold.len());
    for fold in valid_per_fold {
        write_len(&mut hasher, fold.len());
        fold.iter()
            .for_each(|&sample| write_len(&mut hasher, sample));
    }
    hasher.finish()
}

/// Count, then the wrapping sum of each id's mixed digest: equal sets hash
/// equal whatever order a hash set yields them in.
///
/// The mix is what makes the sum usable. Raw FNV-1a is near-linear in a
/// trailing byte, so ids that differ in one bit, swapped between two
/// members (`1:100:A:C`, `1:200:A:G` against `1:100:A:G`, `1:200:A:C`),
/// sum to the same value.
fn write_id_set<'a>(hasher: &mut Fnv1a64, ids: impl Iterator<Item = &'a str>) {
    let (count, sum) = ids.fold((0usize, 0u64), |(count, sum), id| {
        (count + 1, sum.wrapping_add(fmix64(fnv1a64(id.as_bytes()))))
    });
    write_len(hasher, count);
    hasher.write(&sum.to_le_bytes());
}

/// MurmurHash3's 64-bit finalizer: a bijection in which every input bit
/// affects every output bit.
fn fmix64(mut h: u64) -> u64 {
    h ^= h >> 33;
    h = h.wrapping_mul(0xff51_afd7_ed55_8ccd);
    h ^= h >> 33;
    h = h.wrapping_mul(0xc4ce_b9fe_1a85_ec53);
    h ^ (h >> 33)
}

fn write_f64(hasher: &mut Fnv1a64, value: f64) {
    let bits = if value.is_nan() {
        CANONICAL_NAN_BITS
    } else if value == 0.0 {
        0
    } else {
        value.to_bits()
    };
    hasher.write(&bits.to_le_bytes());
}

fn write_len(hasher: &mut Fnv1a64, len: usize) {
    hasher.write(&(len as u64).to_le_bytes());
}

fn write_str(hasher: &mut Fnv1a64, text: &str) {
    write_len(hasher, text.len());
    hasher.write(text.as_bytes());
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::loco_generator::PhenotypeValidSamples;
    use ndarray::{array, Array1, ShapeBuilder};

    fn folds(values: &Array1<f64>) -> PhenotypeFoldMetadata {
        let valid = PhenotypeValidSamples::from_phenotype(values);
        PhenotypeFoldMetadata::from_balanced_folds(&valid, values.len(), 2).expect("folds")
    }

    fn phenotype_digest(values: Array1<f64>) -> u64 {
        Level0PhenotypeInputs::new(TraitType::Quantitative, values.view(), &folds(&values)).values
    }

    /// Pinned to a literal computed outside this implementation (FNV-1a/64
    /// over `3u64`, `1.5`, the canonical NaN, and `-2.0`, little-endian), so
    /// the digest is a fixed function of its input: no per-process seed and
    /// no NaN payload can reach it.
    #[test]
    fn value_digest_is_pinned_to_a_literal() {
        assert_eq!(
            format!("{:016x}", phenotype_digest(array![1.5, f64::NAN, -2.0])),
            "4ea4de4da0571146"
        );
    }

    fn set_digest(ids: &[&str]) -> u64 {
        let mut hasher = Fnv1a64::new();
        write_id_set(&mut hasher, ids.iter().copied());
        hasher.finish()
    }

    /// Ids that differ only in one bit of one byte, swapped between two set
    /// members: alleles of two multiallelic splits, or rs suffixes.
    #[test]
    fn swapping_a_differing_byte_between_set_members_changes_the_digest() {
        assert_ne!(
            set_digest(&["1:100:A:C", "1:200:A:G"]),
            set_digest(&["1:100:A:G", "1:200:A:C"])
        );
        assert_ne!(
            set_digest(&["rs100", "rs204"]),
            set_digest(&["rs104", "rs200"])
        );
    }

    /// Pinned to a literal computed outside this implementation (FNV-1a/64
    /// over `2u64` and the wrapping sum of `fmix64(fnv1a64(id))`,
    /// little-endian), so the digest is a fixed function of the set and not
    /// of the order a seeded hash set yields it in.
    #[test]
    fn set_digest_is_pinned_to_a_literal_and_ignores_order() {
        let ids = ["1:100:A:C", "1:200:A:G"];
        assert_eq!(format!("{:016x}", set_digest(&ids)), "cb68d956121e9903");
        assert_eq!(set_digest(&[ids[1], ids[0]]), set_digest(&ids));
    }

    fn dataset() -> ParquetDatasetMetadata {
        ParquetDatasetMetadata {
            total_sample_count: 2,
            total_entity_count: 3,
            sample_ids: vec!["S0".to_string(), "S1".to_string()],
            description: "fixture".to_string(),
            file_mappings: vec![ChromosomeFileMapping {
                chrom: "chr1".to_string(),
                min_pos: 100,
                max_pos: 300,
                file_path: "chrom=chr1/part-0.parquet".to_string(),
                row_count: 3,
            }],
            roar_format_version: 2,
            package_version: "0.1.0".to_string(),
            last_updated_utc: "2026-01-01T00:00:00.000000001+00:00".to_string(),
            duration_seconds: Some(1.5),
            resource_profile: None,
            reference_used: false,
            minor_allele_encoded: false,
            reference_unaligned_variants: None,
            genetic_entity_type: Default::default(),
            hard_calls: None,
        }
    }

    fn plan_digest(dataset: &ParquetDatasetMetadata, selection: Level0Selection<'_>) -> u64 {
        variant_plan_digest(dataset, &selection).expect("digest")
    }

    #[test]
    fn variant_plan_digest_ignores_writer_telemetry_and_tracks_the_layout() {
        let base = plan_digest(&dataset(), Level0Selection::All);
        let edited = |edit: fn(&mut ParquetDatasetMetadata)| {
            let mut dataset = dataset();
            edit(&mut dataset);
            plan_digest(&dataset, Level0Selection::All)
        };

        assert_eq!(edited(|d| d.description = "renamed".to_string()), base);
        assert_eq!(edited(|d| d.package_version = "9.9.9".to_string()), base);
        assert_eq!(edited(|d| d.duration_seconds = None), base);
        assert_ne!(edited(|d| d.last_updated_utc.push('0')), base);
        assert_ne!(edited(|d| d.file_mappings[0].row_count = 4), base);
        assert_ne!(edited(|d| d.sample_ids.reverse()), base);
        assert_ne!(edited(|d| d.minor_allele_encoded = true), base);
    }

    #[test]
    fn variant_plan_digest_tracks_which_survivors_not_how_many() {
        let survivors = |ids: &[&str]| -> std::collections::HashSet<String> {
            ids.iter().map(|id| id.to_string()).collect()
        };
        let digest =
            |ids: &[&str]| plan_digest(&dataset(), Level0Selection::Survivors(&survivors(ids)));
        let ids = ["1:100:A:C", "1:200:A:G", "rs100", "rs204"];
        let mut reversed = ids;
        reversed.reverse();

        assert_eq!(digest(&ids), digest(&reversed));
        assert_ne!(digest(&ids), plan_digest(&dataset(), Level0Selection::All));
        assert_ne!(
            digest(&ids),
            digest(&["1:100:A:G", "1:200:A:C", "rs100", "rs204"])
        );
        assert_ne!(
            digest(&ids),
            digest(&["1:100:A:C", "1:200:A:G", "rs104", "rs200"])
        );
    }

    #[test]
    fn variant_plan_digest_tracks_the_shared_plan() {
        use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
        let plan = |ids: &[&str]| {
            VariantSelectionPlan::new(
                None,
                Vec::new(),
                Some(ids.iter().map(|s| s.to_string()).collect()),
            )
        };
        let digest =
            |plan: &VariantSelectionPlan| plan_digest(&dataset(), Level0Selection::Plan(plan));
        let survivors: std::collections::HashSet<String> = ["a".to_string()].into();

        assert_eq!(digest(&plan(&["a", "b"])), digest(&plan(&["b", "a"])));
        assert_ne!(digest(&plan(&["a", "b"])), digest(&plan(&["a", "c"])));
        assert_ne!(
            digest(&plan(&["a"])),
            plan_digest(&dataset(), Level0Selection::Survivors(&survivors))
        );
    }

    #[test]
    fn variant_plan_digest_tracks_the_plan_chromosomes_intervals_and_allowlist() {
        use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
        use empiroar_identity::variant_utils::{Allowlist, RegionalInterval};
        let chromosomes = |names: &[&str]| Some(names.iter().map(|c| c.to_string()).collect());
        let interval = |start_pos: u32| RegionalInterval {
            chromosome: "chr1".to_string(),
            start_pos,
            end_pos: 500,
        };
        let allowlist = |ids: &[&str]| {
            Allowlist::from_set(
                ids.iter().map(|id| (*id).into()).collect(),
                "test",
                "--variants",
            )
            .unwrap()
        };
        let digest =
            |plan: VariantSelectionPlan| plan_digest(&dataset(), Level0Selection::Plan(&plan));

        let by_chromosome = digest(VariantSelectionPlan::new(
            chromosomes(&["chr1", "chr2"]),
            Vec::new(),
            None,
        ));
        assert_eq!(
            by_chromosome,
            digest(VariantSelectionPlan::new(
                chromosomes(&["chr2", "chr1"]),
                Vec::new(),
                None
            ))
        );
        assert_ne!(
            by_chromosome,
            digest(VariantSelectionPlan::new(
                chromosomes(&["chr1"]),
                Vec::new(),
                None
            ))
        );
        assert_ne!(
            digest(VariantSelectionPlan::new(None, vec![interval(100)], None)),
            digest(VariantSelectionPlan::new(None, vec![interval(101)], None))
        );
        assert_ne!(
            digest(VariantSelectionPlan::new(None, vec![interval(100)], None)),
            digest(VariantSelectionPlan::new(None, Vec::new(), None))
        );
        let listed = |ids: &[&str]| {
            digest(VariantSelectionPlan::with_allowlist(
                None,
                Vec::new(),
                allowlist(ids),
            ))
        };
        assert_eq!(listed(&["a", "b"]), listed(&["b", "a"]));
        assert_ne!(listed(&["a", "b"]), listed(&["a", "c"]));
        assert_ne!(
            listed(&["a", "b"]),
            digest(VariantSelectionPlan::new(
                None,
                Vec::new(),
                Some(vec!["a".into(), "b".into()])
            ))
        );
    }

    #[test]
    fn folds_digest_tracks_a_sample_moving_between_folds() {
        let values = Array1::from_elem(6, 1.0);
        let base = folds(&values);
        let mut moved = base.clone();
        let sample = moved.valid_per_fold[0].pop().unwrap();
        moved.valid_per_fold[1].insert(0, sample);
        let mut direct = base.clone();
        direct.direct_fold_grams = !direct.direct_fold_grams;

        assert_ne!(folds_digest(&moved), folds_digest(&base));
        assert_ne!(folds_digest(&direct), folds_digest(&base));
    }

    #[test]
    fn every_nan_and_both_zeros_hash_alike() {
        let quiet = phenotype_digest(array![0.0, f64::NAN]);
        let payload_nan = f64::from_bits(0x7ff0_0000_0000_0001);
        let negative_nan = f64::from_bits(0xfff8_0000_0000_0000);
        assert_eq!(phenotype_digest(array![-0.0, payload_nan]), quiet);
        assert_eq!(phenotype_digest(array![0.0, negative_nan]), quiet);
    }

    #[test]
    fn a_value_becoming_missing_changes_the_digest() {
        assert_ne!(
            phenotype_digest(array![1.0, 2.0]),
            phenotype_digest(array![1.0, f64::NAN])
        );
    }

    #[test]
    fn covariate_digest_follows_layout_not_storage_order() {
        let row_major = array![[1.0, 2.0], [3.0, 4.0]];
        let column_major =
            ndarray::Array2::from_shape_vec((2, 2).f(), vec![1.0, 3.0, 2.0, 4.0]).unwrap();
        assert!(!column_major.is_standard_layout());
        let transposed = row_major.t().to_owned();
        let digest = |m: ArrayView2<f64>| {
            Level0RunInputs::new(Vec::new(), m, 8, 10, 0, GramStrategy::Independent)
                .covariate_values
        };
        assert_eq!(digest(row_major.view()), digest(column_major.view()));
        assert_ne!(digest(row_major.view()), digest(transposed.view()));
    }

    /// Every input, changed alone, is reported by its own name, and only a
    /// change of order in the covariate columns is still a change.
    #[test]
    fn first_difference_names_each_changed_input() {
        let values = array![1.0, 2.0, 3.0];
        let cached = Level0Inputs::new(
            Level0RunInputs::new(
                vec!["PC1".into(), "PC2".into()],
                ndarray::Array2::zeros((3, 2)).view(),
                8,
                10,
                7,
                GramStrategy::Independent,
            ),
            Level0PhenotypeInputs::new(TraitType::Quantitative, values.view(), &folds(&values)),
        );
        let cases: [(&str, fn(&mut Level0Inputs)); 10] = [
            ("covariate columns", |i| {
                i.run.covariate_columns.pop().map(drop).unwrap()
            }),
            ("covariate columns", |i| i.run.covariate_columns.reverse()),
            ("covariate values", |i| i.run.covariate_values ^= 1),
            ("block size", |i| i.run.block_size += 1),
            ("variant count", |i| i.run.total_variants += 1),
            ("variant selection", |i| i.run.variant_plan ^= 1),
            ("gram strategy", |i| {
                i.run.gram_strategy = GramStrategy::SharedCorrected
            }),
            ("trait type", |i| i.phenotype.trait_type = TraitType::Binary),
            ("phenotype values", |i| i.phenotype.values ^= 1),
            ("fold assignment", |i| i.phenotype.folds ^= 1),
        ];

        assert_eq!(cached.clone().first_difference(&cached), None);
        for (name, change) in cases {
            let mut inputs = cached.clone();
            change(&mut inputs);
            assert_eq!(inputs.first_difference(&cached), Some(name));
            assert_eq!(cached.first_difference(&inputs), Some(name));
        }
    }
}
