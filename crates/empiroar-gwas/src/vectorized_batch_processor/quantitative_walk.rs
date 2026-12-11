//! One carrier walk per variant for a group of quantitative traits.
//!
//! Non-carriers have dosage 0, so `Σg`, `Σg²`, `Σgy` and `Xᵀg` receive
//! contributions only from alternate homozygotes (2), heterozygotes (1) and
//! mean-imputed missing calls. The walk accumulates, per dosage class:
//!
//! - `Xᵀ` over the group's union cohort, once;
//! - `Σy` of every trait, from one contiguous response row per carrier;
//! - for each trait, the covariate rows and the count of the carriers it
//!   excludes, which its own sums subtract.
//!
//! A trait pays `k` multiply-adds only for the carriers outside its cohort.
//! Its `Xᵀg` is the union sum minus those carriers: bitwise equal to a walk of
//! its own cohort when that cohort is the union, and equal to rounding
//! otherwise, so it depends at rounding level on which traits share its group
//! (locked by `phenotype_slice_equality`). `Σy`, `Σgy` and the class counts do
//! not: their sums add the same carriers in the same order.
//! Mean imputation is cohort-specific, so the missing class keeps unit
//! dosage until each trait applies its own mean.

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;

use super::quantitative_group::QtTraitGroup;
use crate::vectorized_batch_processor::scratch::zero_fill;
use crate::vectorized_batch_processor::RowsByMaster;

/// Carriers read from a bitmap at a time.
const CARRIER_CHUNK: usize = 256;

/// Hom-alt, het and missing, in `resolve_alt_dosage_aligned` precedence.
const N_CLASSES: usize = 3;
const HOM: usize = 0;
const HET: usize = 1;
const MISSING: usize = 2;

/// Dosage of the classes that do not depend on the cohort.
const HOM_DOSAGE: f64 = 2.0;
const HET_DOSAGE: f64 = 1.0;

/// The genotype classes of one harmonized variant.
///
/// The classes of a well-formed genotype are disjoint. A sample in several
/// takes the dosage of the highest class (hom-alt > het > missing), so a
/// class skips the samples of the classes `shadowed_by` it. The lists are
/// empty on the common path and cost no per-carrier lookup.
pub(super) struct GenotypeClasses<'a> {
    bitmaps: [&'a Bitmap; N_CLASSES],
    shadowed_by: [Vec<&'a Bitmap>; N_CLASSES],
}

impl<'a> GenotypeClasses<'a> {
    pub(super) fn new(genotype: &'a ETXRoaringGenotype) -> Self {
        Self::from_bitmaps(&genotype.encoded_homs, &genotype.hets, &genotype.missings)
    }

    pub(super) fn from_bitmaps(homs: &'a Bitmap, hets: &'a Bitmap, missings: &'a Bitmap) -> Self {
        // Container-level tests: nothing is allocated for a clean genotype.
        let mut shadowed_by: [Vec<&Bitmap>; N_CLASSES] = Default::default();
        if homs.intersect(hets) {
            shadowed_by[HET].push(homs);
        }
        if missings.intersect(homs) {
            shadowed_by[MISSING].push(homs);
        }
        if missings.intersect(hets) {
            shadowed_by[MISSING].push(hets);
        }
        Self {
            bitmaps: [homs, hets, missings],
            shadowed_by,
        }
    }
}

/// `Σy` of a group's traits over the carriers of one class.
///
/// A group of one trait is a loop-carried sum over every carrier. Held in the
/// slice it is a load, add and store per carrier; held in a register it is
/// the add alone, in the same order. Larger groups add a response row into
/// the slice, one lane per trait.
struct ResponseSums<'a> {
    lanes: &'a mut [f64],
    single: f64,
}

impl<'a> ResponseSums<'a> {
    fn new(lanes: &'a mut [f64]) -> Self {
        Self { lanes, single: 0.0 }
    }

    #[inline]
    fn add(&mut self, responses: &[f64]) {
        if self.lanes.len() == 1 {
            self.single += responses[0];
        } else {
            for (slot, y) in self.lanes.iter_mut().zip(responses) {
                *slot += y;
            }
        }
    }

    fn finish(self) {
        if let [only] = self.lanes {
            *only += self.single;
        }
    }
}

/// Extends `buffer` with zeros to at least `len`, keeping what it holds.
fn grow_zeroed<T: Copy + Default>(buffer: &mut Vec<T>, len: usize) {
    if buffer.len() < len {
        buffer.resize(len, T::default());
    }
}

#[inline(always)]
fn add(accumulator: &mut [f64], row: &[f64]) {
    for (slot, x) in accumulator.iter_mut().zip(row) {
        *slot += x;
    }
}

/// Sums the covariate rows and response rows of carriers that every trait of
/// the group scores. Not inlined, so the loop holds only its own arguments
/// live and sees its slices as distinct.
#[inline(never)]
fn add_shared_carriers(
    carriers: &[u32],
    group: &QtTraitGroup,
    covariates: RowsByMaster<'_>,
    x_union: &mut [f64],
    sum_y: &mut ResponseSums<'_>,
) {
    for &master in carriers {
        let master = master as usize;
        add(x_union, covariates.master_row(master));
        sum_y.add(group.responses(master));
    }
}

/// Dosage moments of one trait's cohort. `Σy` and `Σy²` are pack-constant.
/// The carrier sum `Xᵀg` goes to a caller buffer, so the kernel can form
/// `gᵀ(I − QQᵀ)g` without scanning non-carriers.
pub(super) struct QtCarrierMoments {
    pub(super) n: u32,
    pub(super) sum_gg: f64,
    pub(super) sum_gy: f64,
}

/// Carriers of a trait's cohort in each class.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct ClassCounts {
    pub(super) hom: u32,
    pub(super) het: u32,
    pub(super) missing: u32,
}

/// Per-thread sums of one group walk, sized on first use.
#[derive(Default)]
pub(super) struct GroupWalk {
    width: usize,
    n_covars: usize,
    /// `[class][covariate]`: `Xᵀ` over the carriers of the union cohort.
    x_union: Vec<f64>,
    /// `[class][trait]`: `Σy` over the carriers of the trait's cohort.
    sum_y: Vec<f64>,
    /// `[class][trait][covariate]`: covariate rows of the carriers the trait
    /// excludes.
    x_excluded: Vec<f64>,
    /// `[class][trait]`: carriers the trait excludes. The `x_excluded` lane
    /// of a zero count is zero.
    n_excluded: Vec<u32>,
    /// Carriers in the union cohort, per class.
    n_union: [u32; N_CLASSES],
}

impl GroupWalk {
    /// Zeroes only the lanes that excluded a carrier, in the layout that
    /// wrote them, so every lane is zero whatever the next group's width.
    fn reset(&mut self, width: usize, n_covars: usize) {
        let k = self.n_covars;
        for (lane, n) in self.n_excluded.iter_mut().enumerate() {
            if *n != 0 {
                *n = 0;
                self.x_excluded[lane * k..(lane + 1) * k].fill(0.0);
            }
        }
        grow_zeroed(&mut self.x_excluded, N_CLASSES * width * n_covars);
        grow_zeroed(&mut self.n_excluded, N_CLASSES * width);
        self.width = width;
        self.n_covars = n_covars;
        zero_fill(&mut self.x_union, N_CLASSES * n_covars);
        zero_fill(&mut self.sum_y, N_CLASSES * width);
        self.n_union = [0; N_CLASSES];
    }

    /// Walks every carrier of `classes` once.
    pub(super) fn run(
        &mut self,
        group: &QtTraitGroup,
        classes: &GenotypeClasses<'_>,
        covariates: RowsByMaster<'_>,
    ) {
        self.reset(group.width(), covariates.n_covars());
        for class in 0..N_CLASSES {
            self.walk_class(class, group, classes, covariates);
        }
    }

    fn walk_class(
        &mut self,
        class: usize,
        group: &QtTraitGroup,
        classes: &GenotypeClasses<'_>,
        covariates: RowsByMaster<'_>,
    ) {
        let bitmap = classes.bitmaps[class];
        if bitmap.is_empty() {
            return;
        }
        let shadowed_by = &classes.shadowed_by[class];
        let (m, k) = (self.width, self.n_covars);
        let full = if m == 64 { u64::MAX } else { (1u64 << m) - 1 };
        let membership = group.membership();
        let x_union = &mut self.x_union[class * k..(class + 1) * k];
        let mut sum_y = ResponseSums::new(&mut self.sum_y[class * m..(class + 1) * m]);
        let x_excluded = &mut self.x_excluded[class * m * k..(class + 1) * m * k];
        let n_excluded = &mut self.n_excluded[class * m..(class + 1) * m];
        let mut n_union = 0u32;
        let mut buffer = [0u32; CARRIER_CHUNK];
        // Carriers of the chunk that every trait scores, awaiting one tight
        // summing loop. They are flushed before any other carrier is summed,
        // so every sum adds its carriers in ascending order.
        let mut shared = [0u32; CARRIER_CHUNK];
        let mut n_shared = 0;
        let mut iter = bitmap.iter();
        loop {
            let n = iter.next_many(&mut buffer);
            if n == 0 {
                break;
            }
            for &master_idx in &buffer[..n] {
                let master = master_idx as usize;
                let Some(member) = membership.get(master) else {
                    continue;
                };
                if member == 0
                    || (!shadowed_by.is_empty()
                        && shadowed_by.iter().any(|higher| higher.contains(master_idx)))
                {
                    continue;
                }
                n_union += 1;
                if member == full {
                    shared[n_shared] = master_idx;
                    n_shared += 1;
                    continue;
                }
                add_shared_carriers(&shared[..n_shared], group, covariates, x_union, &mut sum_y);
                n_shared = 0;
                let row = covariates.master_row(master);
                add(x_union, row);
                sum_y.add(group.responses(master));
                let mut excluded = !member & full;
                while excluded != 0 {
                    let i = excluded.trailing_zeros() as usize;
                    excluded &= excluded - 1;
                    n_excluded[i] += 1;
                    add(&mut x_excluded[i * k..(i + 1) * k], row);
                }
            }
            add_shared_carriers(&shared[..n_shared], group, covariates, x_union, &mut sum_y);
            n_shared = 0;
        }
        sum_y.finish();
        self.n_union[class] = n_union;
    }

    /// Trait `i`'s carriers, whose cohort holds `cohort_n` samples.
    pub(super) fn carriers(&self, i: usize, cohort_n: u32) -> TraitCarriers<'_> {
        let count = |class: usize| self.n_union[class] - self.n_excluded[class * self.width + i];
        TraitCarriers {
            walk: self,
            trait_index: i,
            cohort_n,
            counts: ClassCounts {
                hom: count(HOM),
                het: count(HET),
                missing: count(MISSING),
            },
        }
    }

    /// Fills `x_t_g` with trait `i`'s `Xᵀg` and returns its `Σgy`, given the
    /// dosage of each class.
    fn carrier_sum_gy(&self, i: usize, dosage: [f64; N_CLASSES], x_t_g: &mut Vec<f64>) -> f64 {
        let (m, k) = (self.width, self.n_covars);
        zero_fill(x_t_g, k);
        let mut sum_gy = 0.0;
        for (class, &d) in dosage.iter().enumerate() {
            if d == 0.0 {
                continue;
            }
            let union = &self.x_union[class * k..(class + 1) * k];
            if self.n_excluded[class * m + i] != 0 {
                let excluded = &self.x_excluded[(class * m + i) * k..(class * m + i + 1) * k];
                for ((slot, u), e) in x_t_g.iter_mut().zip(union).zip(excluded) {
                    *slot += d * (u - e);
                }
            } else {
                // `u - 0.0` is `u`, so a clean lane matches the subtraction.
                for (slot, u) in x_t_g.iter_mut().zip(union) {
                    *slot += d * u;
                }
            }
            sum_gy += d * self.sum_y[class * m + i];
        }
        sum_gy
    }
}

/// One trait's carriers in a finished walk. Counts are read first so a trait
/// the row gates drop never forms its moments.
pub(super) struct TraitCarriers<'a> {
    walk: &'a GroupWalk,
    trait_index: usize,
    cohort_n: u32,
    counts: ClassCounts,
}

impl TraitCarriers<'_> {
    pub(super) fn counts(&self) -> ClassCounts {
        self.counts
    }

    /// Hom-alt, het and missing counts.
    fn class_counts(&self) -> (f64, f64, f64) {
        (
            f64::from(self.counts.hom),
            f64::from(self.counts.het),
            f64::from(self.counts.missing),
        )
    }

    /// Dosage of a missing call: the mean called dosage of the cohort.
    fn mean(&self) -> f64 {
        let (hom, het, missing) = self.class_counts();
        super::shared::compute_mean_genotype_from_counts(
            hom,
            het,
            missing,
            f64::from(self.cohort_n),
        )
    }

    #[cfg(test)]
    pub(super) fn sum_g(&self) -> f64 {
        let (hom, het, missing) = self.class_counts();
        HOM_DOSAGE * hom + HET_DOSAGE * het + self.mean() * missing
    }

    /// Moments over the cohort, with `Xᵀg` in `x_t_g`.
    pub(super) fn moments(&self, x_t_g: &mut Vec<f64>) -> QtCarrierMoments {
        let mean = self.mean();
        let (hom, het, missing) = self.class_counts();
        QtCarrierMoments {
            n: self.cohort_n,
            sum_gg: HOM_DOSAGE * HOM_DOSAGE * hom
                + HET_DOSAGE * HET_DOSAGE * het
                + mean * mean * missing,
            sum_gy: self.walk.carrier_sum_gy(
                self.trait_index,
                [HOM_DOSAGE, HET_DOSAGE, mean],
                x_t_g,
            ),
        }
    }
}

#[cfg(test)]
mod tests {
    use croaring::Bitmap;
    use ndarray::Array2;

    use super::super::quantitative_variant::bare_group_of;
    use super::*;

    /// The 3000-sample case holds about 450 hets, more than one chunk.
    const _: () = assert!(3000 * 15 / 100 > CARRIER_CHUNK);

    /// Deterministic xorshift stream, so a failure replays.
    struct Stream(u64);

    impl Stream {
        fn next(&mut self) -> u64 {
            self.0 ^= self.0 << 13;
            self.0 ^= self.0 >> 7;
            self.0 ^= self.0 << 17;
            self.0
        }

        fn unit(&mut self) -> f64 {
            (self.next() >> 11) as f64 / (1u64 << 53) as f64
        }
    }

    /// Per-sample reference: hom-alt > het > missing > hom-ref, with missing
    /// calls imputed to the cohort's called mean. Returns that mean and
    /// `(Σg, Σg², Σgy, Xᵀg)`.
    fn dense_reference(
        cohort: &Bitmap,
        y: &[f64],
        covariates: &Array2<f64>,
        classes: (&Bitmap, &Bitmap, &Bitmap),
    ) -> (f64, (f64, f64, f64, Vec<f64>)) {
        let (homs, hets, missings) = classes;
        let called = |master: u32| {
            if homs.contains(master) {
                Some(2.0)
            } else if hets.contains(master) {
                Some(1.0)
            } else if missings.contains(master) {
                None
            } else {
                Some(0.0)
            }
        };
        let (n_called, called_sum) = cohort
            .iter()
            .filter_map(called)
            .fold((0.0, 0.0), |(n, sum), g| (n + 1.0, sum + g));
        let mean = if n_called > 0.0 {
            called_sum / n_called
        } else {
            0.0
        };
        let (mut sum_g, mut sum_gg, mut sum_gy) = (0.0, 0.0, 0.0);
        let mut x_t_g = vec![0.0; covariates.ncols()];
        for master in cohort.iter() {
            let g = called(master).unwrap_or(mean);
            let master = master as usize;
            sum_g += g;
            sum_gg += g * g;
            sum_gy += g * y[master];
            for (slot, x) in x_t_g.iter_mut().zip(covariates.row(master)) {
                *slot += g * x;
            }
        }
        (mean, (sum_g, sum_gg, sum_gy, x_t_g))
    }

    fn assert_close(label: &str, got: f64, expected: f64) {
        let scale = expected.abs().max(1.0);
        assert!(
            (got - expected).abs() / scale < 1e-12,
            "{label}: {got} vs {expected}"
        );
    }

    /// `width` traits whose cohorts each hold a random `density` fraction of
    /// the `n_master` samples, so a low density gives nearly disjoint cohorts.
    fn random_traits(
        stream: &mut Stream,
        n_master: usize,
        width: usize,
        density: f64,
    ) -> Vec<(Bitmap, Vec<f64>)> {
        (0..width)
            .map(|_| {
                let mut cohort = Bitmap::new();
                let mut y = vec![f64::NAN; n_master];
                for (master, value) in y.iter_mut().enumerate() {
                    if stream.unit() < density {
                        cohort.add(master as u32);
                        *value = stream.unit() - 0.5;
                    }
                }
                (cohort, y)
            })
            .collect()
    }

    fn random_genotype(
        stream: &mut Stream,
        n_master: usize,
        malformed_overlap: bool,
    ) -> (Bitmap, Bitmap, Bitmap) {
        let (mut homs, mut hets, mut missings) = (Bitmap::new(), Bitmap::new(), Bitmap::new());
        for master in 0..n_master as u32 {
            let draw = stream.unit();
            if draw < 0.05 {
                homs.add(master);
            } else if draw < 0.20 {
                hets.add(master);
            } else if draw < 0.30 {
                missings.add(master);
            }
            if malformed_overlap && stream.unit() < 0.08 {
                // A second class on the same sample.
                match stream.next() % 3 {
                    0 => homs.add(master),
                    1 => hets.add(master),
                    _ => missings.add(master),
                }
            }
        }
        (homs, hets, missings)
    }

    /// The shared walk's per-trait sums equal a per-sample scan of each
    /// trait's own cohort, across cohort overlap, covariate counts, group
    /// widths on both sides of the one-byte membership word, malformed
    /// genotypes whose classes intersect, and a class larger than one carrier
    /// chunk. One walk serves every case, as a thread's walk serves groups of
    /// different widths.
    #[test]
    fn group_walk_matches_a_dense_scan_of_each_trait() {
        let mut stream = Stream(0x9E37_79B9_7F4A_7C15);
        let mut walk = GroupWalk::default();
        for &(n_master, k) in &[(700usize, 0usize), (700, 4), (700, 20), (3000, 4)] {
            let mut covariates = Array2::<f64>::zeros((n_master, k));
            for value in covariates.iter_mut() {
                *value = stream.unit() - 0.5;
            }
            for &(width, density) in &[
                (1, 0.9),
                (6, 0.9),
                (6, 0.5),
                (6, 0.05),
                (8, 0.5),
                (9, 0.5),
                (64, 0.4),
            ] {
                for malformed in [false, true] {
                    let traits = random_traits(&mut stream, n_master, width, density);
                    let refs: Vec<(&Bitmap, &[f64])> = traits
                        .iter()
                        .map(|(cohort, y)| (cohort, y.as_slice()))
                        .collect();
                    let group = bare_group_of(&refs);
                    let (homs, hets, missings) = random_genotype(&mut stream, n_master, malformed);
                    walk.run(
                        &group,
                        &GenotypeClasses::from_bitmaps(&homs, &hets, &missings),
                        RowsByMaster::new(&covariates, n_master).expect("rows"),
                    );
                    for (i, (cohort, y)) in traits.iter().enumerate() {
                        let carriers = walk.carriers(i, cohort.cardinality() as u32);
                        let mut x_t_g = Vec::new();
                        let moments = carriers.moments(&mut x_t_g);
                        let (mean, (sum_g, sum_gg, sum_gy, expected_x_t_g)) =
                            dense_reference(cohort, y, &covariates, (&homs, &hets, &missings));
                        let label =
                            format!("n={n_master} k={k} width={width} density={density} malformed={malformed} trait={i}");
                        assert_close(&format!("{label} mean"), carriers.mean(), mean);
                        assert_close(&format!("{label} sum_g"), carriers.sum_g(), sum_g);
                        assert_close(&format!("{label} sum_gg"), moments.sum_gg, sum_gg);
                        assert_close(&format!("{label} sum_gy"), moments.sum_gy, sum_gy);
                        assert_eq!(x_t_g.len(), k);
                        for (col, (got, expected)) in x_t_g.iter().zip(&expected_x_t_g).enumerate()
                        {
                            assert_close(&format!("{label} Xtg[{col}]"), *got, *expected);
                        }
                    }
                }
            }
        }
    }

    /// Where one sample is in several classes, the higher class counts: the
    /// dense scan and the walk agree on which, and on the called counts.
    #[test]
    fn overlapping_classes_resolve_to_the_highest_class() {
        let n_master = 8;
        let cohort: Bitmap = (0..n_master as u32).collect();
        let y = vec![1.0; n_master];
        let homs: Bitmap = [0u32, 1].into_iter().collect();
        let hets: Bitmap = [1u32, 2, 3].into_iter().collect();
        let missings: Bitmap = [0u32, 3, 4].into_iter().collect();
        let group = bare_group_of(&[(&cohort, &y)]);
        let no_covariates = Array2::<f64>::zeros((n_master, 0));
        let mut walk = GroupWalk::default();
        walk.run(
            &group,
            &GenotypeClasses::from_bitmaps(&homs, &hets, &missings),
            RowsByMaster::new(&no_covariates, n_master).expect("rows"),
        );
        let counts = walk.carriers(0, n_master as u32).counts();
        assert_eq!(
            (counts.hom, counts.het, counts.missing),
            (2, 2, 1),
            "hom {{0,1}}, het {{2,3}}, missing {{4}}"
        );
    }
}
