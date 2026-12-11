//! Kernel versus a dense reference over every storage orientation tier.
//!
//! Each case starts from dense per-sample calls, encodes them into storage
//! bitmaps for a randomly chosen tier, and checks that core's decode recovers
//! the dense calls. The kernel's output must then equal counts taken directly
//! from the dense calls.

use croaring::Bitmap;
use proptest::prelude::*;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_identity::sample_utils::SampleSet;

use super::accumulator::{Accumulator, CompactIndex, SampleQcCounts};
use super::allele_type::AlleleBucket;
use super::kernel::{accumulate_rows, KernelRow, KernelTuning, SetView};

const HOM_REF: u8 = 0;
const HET: u8 = 1;
const HOM_ALT: u8 = 2;
const MISSING: u8 = 3;

/// A storage layout: dataset coding plus the row flags it is written with.
#[derive(Debug, Clone, Copy)]
struct Tier {
    coding: DatasetGenotypeCoding,
    encoded_allele_is_alt: bool,
    encoded_allele_flip: bool,
}

impl Tier {
    fn new(minor: bool, reference: bool, is_alt: bool, flip: bool) -> Self {
        Self {
            coding: DatasetGenotypeCoding::from_dataset_metadata(minor, reference),
            encoded_allele_is_alt: is_alt,
            encoded_allele_flip: flip,
        }
    }
}

/// Tiers sharing one dataset coding, so any mix of them is a valid dataset.
fn tier_families() -> Vec<Vec<Tier>> {
    vec![
        vec![
            Tier::new(false, false, true, false),
            Tier::new(false, false, false, false),
        ],
        vec![
            Tier::new(false, true, true, false),
            Tier::new(false, true, false, false),
        ],
        vec![
            Tier::new(true, false, true, false),
            Tier::new(true, false, false, true),
            Tier::new(true, false, true, true),
        ],
        vec![
            Tier::new(true, true, true, false),
            Tier::new(true, true, false, true),
        ],
    ]
}

fn encode(calls: &[u8], tier: Tier) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new("v".to_string());
    g.set_encoded_allele_is_alt(tier.encoded_allele_is_alt);
    g.set_encoded_allele_flip(tier.encoded_allele_flip);
    let stored_hom = if tier.coding.requires_alt_complement(&g) {
        HOM_REF
    } else {
        HOM_ALT
    };
    let of = |code: u8| {
        Bitmap::from_iter(
            calls
                .iter()
                .enumerate()
                .filter(|(_, &c)| c == code)
                .map(|(i, _)| i as u32),
        )
    };
    g.hets = of(HET);
    g.encoded_homs = of(stored_hom);
    g.missings = of(MISSING);
    g
}

fn decoded_calls(g: &ETXRoaringGenotype, coding: DatasetGenotypeCoding, n: u32) -> Vec<u8> {
    let universe = Bitmap::from_iter(0..n);
    let decoded = coding
        .into_alt_coded_for_analysis_within(g.clone(), &universe)
        .expect("tier is valid for its coding");
    let d = decoded.genotype();
    (0..n)
        .map(|i| {
            if d.missings.contains(i) {
                MISSING
            } else if d.hets.contains(i) {
                HET
            } else if d.encoded_homs.contains(i) {
                HOM_ALT
            } else {
                HOM_REF
            }
        })
        .collect()
}

fn divide_null(numerator: i64, denominator: i64) -> Option<f64> {
    (denominator != 0).then(|| numerator as f64 / denominator as f64)
}

/// Dosage of one call, or `None` when it is missing.
fn dosage_of(call: u8) -> Option<i64> {
    match call {
        MISSING => None,
        HOM_REF => Some(0),
        HET => Some(1),
        _ => Some(2),
    }
}

/// Hail `sample_qc` computed directly from dense calls.
///
/// `observed`, when present, has one flag per call index and is the same on
/// every variant of this block. A `false` flag skips that sample's call: it
/// adds nothing to call counts and nothing to singleton AC. On a complemented
/// storage row the kernel instead treats an unobserved set member as hom-alt,
/// so `n_singleton` from this reference does not match the kernel once any
/// set member is outside the universe.
fn dense_counts(
    variants: &[(Vec<u8>, AlleleBucket)],
    set: &SampleSet,
    sample: u32,
    observed: Option<&[bool]>,
) -> SampleQcCounts {
    let mut n_called = 0;
    let (mut n_het, mut n_hom_var, mut n_singleton) = (0, 0, 0);
    let mut n_observed = 0;
    let mut alleles = [0i64; AlleleBucket::COUNT];
    let seen = |index: u32| observed.is_none_or(|flags| flags[index as usize]);
    for (calls, bucket) in variants {
        if !seen(sample) {
            continue;
        }
        n_observed += 1;
        let Some(dosage) = dosage_of(calls[sample as usize]) else {
            continue;
        };
        n_called += 1;
        match dosage {
            1 => n_het += 1,
            2 => n_hom_var += 1,
            _ => {}
        }
        alleles[bucket.index()] += dosage;
        if dosage == 1 && set_ac_observed(calls, set, observed) == 1 {
            n_singleton += 1;
        }
    }
    let at = |b: AlleleBucket| alleles[b.index()];
    let (ti, tv) = (at(AlleleBucket::Transition), at(AlleleBucket::Transversion));
    let (ins, del) = (at(AlleleBucket::Insertion), at(AlleleBucket::Deletion));
    SampleQcCounts {
        n_called,
        n_not_called: n_observed - n_called,
        n_hom_ref: n_called - n_het - n_hom_var,
        n_het,
        n_hom_var,
        n_non_ref: n_het + n_hom_var,
        n_singleton,
        n_snp: ti + tv,
        n_insertion: ins,
        n_deletion: del,
        n_transition: ti,
        n_transversion: tv,
        n_star: at(AlleleBucket::Star),
        call_rate: divide_null(n_called, n_observed),
        r_ti_tv: divide_null(ti, tv),
        r_het_hom_var: divide_null(n_het, n_hom_var),
        r_insertion_deletion: divide_null(ins, del),
    }
}

/// ALT allele count of set members whose call was materialized.
///
/// A member with `observed` false contributes nothing. That is the call-only
/// count, not the complemented-row kernel count.
fn set_ac_observed(calls: &[u8], set: &SampleSet, observed: Option<&[bool]>) -> i64 {
    set.samples
        .iter()
        .map(|s| {
            if observed.is_some_and(|flags| !flags[s as usize]) {
                return 0;
            }
            match calls[s as usize] {
                HET => 1,
                HOM_ALT => 2,
                _ => 0,
            }
        })
        .sum()
}

#[derive(Debug, Clone)]
struct Case {
    n_samples: u32,
    family: usize,
    variants: Vec<(Vec<u8>, usize, usize)>,
    subset: Vec<bool>,
}

fn case() -> impl Strategy<Value = Case> {
    (1u32..48, 0usize..4).prop_flat_map(|(n_samples, family)| {
        let n = n_samples as usize;
        let calls = prop::collection::vec(
            prop_oneof![
                6 => Just(HOM_REF),
                3 => Just(HET),
                2 => Just(HOM_ALT),
                1 => Just(MISSING),
            ],
            n,
        );
        (
            prop::collection::vec((calls, 0usize..3, 0usize..AlleleBucket::COUNT), 0..24),
            prop::collection::vec(any::<bool>(), n),
        )
            .prop_map(move |(variants, subset)| Case {
                n_samples,
                family,
                variants,
                subset,
            })
    })
}

/// Tile edges inside the cohort, and a dense threshold that sends every row,
/// no row, or only the denser rows through the sliced counters.
fn tuning() -> impl Strategy<Value = KernelTuning> {
    (
        1u32..=48,
        prop_oneof![Just(0u64), Just(1), Just(4), Just(u64::MAX)],
    )
        .prop_map(|(tile, dense_divisor)| KernelTuning {
            tile,
            dense_divisor,
        })
}

proptest! {
    #![proptest_config(ProptestConfig::with_cases(256))]

    #[test]
    fn kernel_matches_dense_counts_across_tiers(case in case(), tuning in tuning()) {
        let family = &tier_families()[case.family];
        let coding = family[0].coding;
        let n = case.n_samples;

        let subset: Vec<u32> = (0..n).filter(|&i| case.subset[i as usize]).collect();
        let mut sets = vec![SampleSet::all_samples(n, "all".into())];
        if !subset.is_empty() {
            sets.push(SampleSet::from_indices(&subset, "sub".into()));
        }

        let mut dense = Vec::new();
        let mut rows = Vec::new();
        for (calls, tier, bucket) in &case.variants {
            let tier = family[tier % family.len()];
            let g = encode(calls, tier);
            prop_assert_eq!(&decoded_calls(&g, coding, n), calls, "encoding does not round-trip");
            let bucket = AlleleBucket::ALL[*bucket];
            dense.push((calls.clone(), bucket));
            rows.push((g, bucket));
        }

        let index = CompactIndex::from_sample_sets(&sets);
        let views = SetView::from_sample_sets(&sets);
        let mut acc = Accumulator::new(&index, sets.len());
        let kernel_rows: Vec<_> = rows
            .iter()
            .map(|(g, bucket)| KernelRow::new(g, *bucket, coding, true))
            .collect();
        accumulate_rows(&mut acc, &kernel_rows, &index, &views, None, tuning);

        for (k, set) in sets.iter().enumerate() {
            for sample in set.samples.iter() {
                let position = index.position(sample).expect("set member is indexed");
                prop_assert_eq!(
                    acc.derive(position, k),
                    dense_counts(&dense, set, sample, None),
                    "set {} sample {}", set.sample_set_id, sample
                );
            }
        }
    }

    /// Only a subset is evaluated, its samples spread over several roaring
    /// containers, so the index is not the identity and dense rows go through
    /// master-indexed sliced planes.
    #[test]
    fn subset_kernel_matches_dense_counts_across_containers(
        case in case(),
        tuning in tuning(),
        stride in prop_oneof![Just(1u32), Just(997), Just(1_531)],
    ) {
        let family = &tier_families()[case.family];
        let coding = family[0].coding;
        let subset: Vec<u32> = (0..case.n_samples).filter(|&i| case.subset[i as usize]).collect();
        prop_assume!(!subset.is_empty());
        let logical = SampleSet::from_indices(&subset, "sub".into());
        let masters: Vec<u32> = subset.iter().map(|&i| i * stride).collect();
        let sets = [SampleSet::from_indices(&masters, "sub".into())];

        let spread = |bitmap: &Bitmap| bitmap.iter().map(|i| i * stride).collect::<Bitmap>();
        let mut dense = Vec::new();
        let mut rows = Vec::new();
        for (calls, tier, bucket) in &case.variants {
            let mut g = encode(calls, family[tier % family.len()]);
            g.hets = spread(&g.hets);
            g.encoded_homs = spread(&g.encoded_homs);
            g.missings = spread(&g.missings);
            let bucket = AlleleBucket::ALL[*bucket];
            dense.push((calls.clone(), bucket));
            rows.push((g, bucket));
        }

        let index = CompactIndex::from_sample_sets(&sets);
        let views = SetView::from_sample_sets(&sets);
        let mut acc = Accumulator::new(&index, sets.len());
        let kernel_rows: Vec<_> = rows
            .iter()
            .map(|(g, bucket)| KernelRow::new(g, *bucket, coding, true))
            .collect();
        accumulate_rows(&mut acc, &kernel_rows, &index, &views, None, tuning);

        for &sample in &subset {
            let position = index.position(sample * stride).expect("set member is indexed");
            prop_assert_eq!(
                acc.derive(position, 0),
                dense_counts(&dense, &logical, sample, None),
                "stride {} sample {}", stride, sample
            );
        }
    }

    /// A universe that keeps only part of a non-identity index. Out-of-universe
    /// members stay unobserved. In-universe members match a dense reference
    /// that counts only calls whose master is inside the universe, and agree
    /// between the scatter path and the sliced path.
    #[test]
    fn subset_paths_agree_on_a_partial_universe(
        case in case(),
        tuning in tuning(),
        stride in prop_oneof![Just(1u32), Just(997), Just(1_531)],
    ) {
        let family = &tier_families()[case.family];
        let coding = family[0].coding;
        let subset: Vec<u32> = (0..case.n_samples).filter(|&i| case.subset[i as usize]).collect();
        prop_assume!(!subset.is_empty());
        let masters: Vec<u32> = subset.iter().map(|&i| i * stride).collect();
        let logical_set = SampleSet::from_indices(&subset, "sub".into());
        let sets = [SampleSet::from_indices(&masters, "sub".into())];
        let index = CompactIndex::from_sample_sets(&sets);
        prop_assume!(!index.is_identity());
        let span = index.master_span();
        // Even logical samples, and nothing at or past half the master span,
        // so the universe's highest bit sits strictly below `master_span - 1`
        // whenever the span is wider than one sample.
        let cutoff = if span > 1 { span / 2 } else { span };
        let mut universe = Bitmap::new();
        for (logical, &master) in subset.iter().zip(&masters) {
            if logical % 2 == 0 && u64::from(master) < cutoff {
                universe.add(master);
            }
        }
        prop_assume!(universe.cardinality() > 0);
        if span > 1 {
            let max = universe.maximum().expect("universe is non-empty");
            prop_assert!(u64::from(max) < span - 1, "universe max {max} span {span}");
        }

        let spread = |bitmap: &Bitmap| bitmap.iter().map(|i| i * stride).collect::<Bitmap>();
        // Logical calls stay aligned with `subset`. A call is observed only
        // when that sample's master is in the universe. Here the universe is
        // one bitmap for the block, so an in-universe sample is observed on
        // every row and an out-of-universe sample on none.
        let observed: Vec<bool> = (0..case.n_samples)
            .map(|logical| {
                case.subset[logical as usize] && universe.contains(logical * stride)
            })
            .collect();
        let mut dense = Vec::new();
        let mut rows = Vec::new();
        for (calls, tier, bucket) in &case.variants {
            let mut g = encode(calls, family[tier % family.len()]);
            g.hets = spread(&g.hets);
            g.encoded_homs = spread(&g.encoded_homs);
            g.missings = spread(&g.missings);
            let bucket = AlleleBucket::ALL[*bucket];
            dense.push((calls.clone(), bucket));
            rows.push((g, bucket));
        }
        let views = SetView::from_sample_sets(&sets);
        let kernel_rows: Vec<_> = rows
            .iter()
            .map(|(g, bucket)| KernelRow::new(g, *bucket, coding, true))
            .collect();
        let run = |divisor| {
            let mut acc = Accumulator::new(&index, sets.len());
            accumulate_rows(
                &mut acc,
                &kernel_rows,
                &index,
                &views,
                Some(&universe),
                KernelTuning {
                    tile: tuning.tile,
                    dense_divisor: divisor,
                },
            );
            acc
        };
        let sparse = run(0);
        let dense_path = run(u64::MAX);
        let tuned = run(tuning.dense_divisor);
        for &logical in &subset {
            let master = logical * stride;
            let position = index.position(master).expect("set member is indexed");
            let inside = universe.contains(master);
            let tuned_counts = tuned.derive(position, 0);
            let sparse_counts = sparse.derive(position, 0);
            if inside {
                // Call counts come from this sample's own calls on rows where
                // its master is in the universe. Singleton stays on the path
                // comparison: a complemented row counts an unobserved set
                // member as hom-alt, so a call-only AC does not match.
                let mut reference = dense_counts(&dense, &logical_set, logical, Some(&observed));
                reference.n_singleton = tuned_counts.n_singleton;
                prop_assert_eq!(
                    tuned_counts,
                    reference,
                    "stride {} master {}", stride, master
                );
                prop_assert_eq!(
                    tuned_counts,
                    sparse_counts,
                    "stride {} master {}", stride, master
                );
                prop_assert_eq!(
                    dense_path.derive(position, 0),
                    sparse_counts,
                    "stride {} master {}", stride, master
                );
            } else {
                // A sample the universe did not materialize has no call and no
                // singleton. A complemented row still counts that member as
                // hom-alt when deciding the set's AC, which blocks the
                // materialized het; it does not write the counter here.
                prop_assert_eq!(tuned_counts, sparse_counts, "stride {} master {}", stride, master);
                prop_assert_eq!(tuned_counts.n_called, 0, "stride {} master {}", stride, master);
                prop_assert_eq!(tuned_counts.n_not_called, 0, "stride {} master {}", stride, master);
                prop_assert_eq!(tuned_counts.n_het, 0, "stride {} master {}", stride, master);
                prop_assert_eq!(tuned_counts.n_hom_var, 0, "stride {} master {}", stride, master);
                prop_assert_eq!(tuned_counts.n_singleton, 0, "stride {} master {}", stride, master);
                prop_assert_eq!(tuned_counts.call_rate, None, "stride {} master {}", stride, master);
            }
        }
    }

    #[test]
    fn merged_partials_equal_one_pass(case in case()) {
        let family = &tier_families()[case.family];
        let coding = family[0].coding;
        let sets = [SampleSet::all_samples(case.n_samples, "all".into())];
        let index = CompactIndex::from_sample_sets(&sets);
        let views = SetView::from_sample_sets(&sets);
        let rows: Vec<_> = case
            .variants
            .iter()
            .map(|(calls, tier, bucket)| {
                (encode(calls, family[tier % family.len()]), AlleleBucket::ALL[*bucket])
            })
            .collect();

        let mut whole = Accumulator::new(&index, 1);
        let mut left = Accumulator::new(&index, 1);
        let mut right = Accumulator::new(&index, 1);
        let kernel_rows: Vec<_> = rows
            .iter()
            .map(|(g, bucket)| KernelRow::new(g, *bucket, coding, true))
            .collect();
        accumulate_rows(
            &mut whole,
            &kernel_rows,
            &index,
            &views,
            None,
            KernelTuning::DEFAULT,
        );
        for (i, row) in kernel_rows.iter().enumerate() {
            let part = if i % 2 == 0 { &mut left } else { &mut right };
            accumulate_rows(
                part,
                std::slice::from_ref(row),
                &index,
                &views,
                None,
                KernelTuning::DEFAULT,
            );
        }
        left.merge(&right);
        prop_assert_eq!(left.totals(), whole.totals());
        for p in 0..index.len() {
            prop_assert_eq!(left.derive(p, 0), whole.derive(p, 0));
        }
    }
}
