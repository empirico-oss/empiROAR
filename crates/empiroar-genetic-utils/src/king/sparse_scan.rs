//! For a sparse site with background feature vector `b`, write each sample's
//! vector as `b + d`, with `d = 0` for every background sample. Each moment
//! `M` in [`KingCountsU32`] is bilinear, hence its value for a pair is
//!
//! ```text
//! M(b,b) + M(d_hi,b) + M(b,d_lo) + M(d_hi,d_lo).
//! ```
//!
//! Ingest sums the first term once per site and the second once per exceptional
//! sample. Transposing the low sample's second term gives the third. Only the
//! last term needs a stripe write, and only for a pair of exceptions. The
//! identity holds over the integers modulo 2^32, including negative deltas.

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::king_counts::KingCounts;

use super::bitplane::{pack_one, SampleMajorBlock};
use super::counts32::KingCountsU32;
use super::entities::KingError;
use super::kernel::{ALT_HOM, HET, HOM_REF, MISSING};

#[derive(Clone, Copy)]
struct Features {
    called: i8,
    het: i8,
    hom_ref: i8,
    hom_alt: i8,
}

impl Features {
    const fn of(class: u8) -> Self {
        Self {
            called: (class != MISSING) as i8,
            het: (class == HET) as i8,
            hom_ref: (class == HOM_REF) as i8,
            hom_alt: (class == ALT_HOM) as i8,
        }
    }

    const fn minus(self, b: Self) -> Self {
        Self {
            called: self.called - b.called,
            het: self.het - b.het,
            hom_ref: self.hom_ref - b.hom_ref,
            hom_alt: self.hom_alt - b.hom_alt,
        }
    }

    const fn moments(self, r: Self) -> KingCountsU32 {
        KingCountsU32 {
            joint_calls: (self.called * r.called) as u32,
            left_het_called: (self.het * r.called) as u32,
            right_het_called: (self.called * r.het) as u32,
            shared_het: (self.het * r.het) as u32,
            opposite_homs: (self.hom_ref * r.hom_alt + self.hom_alt * r.hom_ref) as u32,
        }
    }
}

struct SiteTerms {
    constant: KingCountsU32,
    margin: [KingCountsU32; 4],
    interaction: [[KingCountsU32; 4]; 4],
}

impl SiteTerms {
    const fn for_background(class: u8) -> Self {
        let b = Features::of(class);
        let constant = b.moments(b);
        let mut margin = [constant; 4];
        let mut interaction = [[constant; 4]; 4];
        let mut left = 0;
        while left < 4 {
            let d = Features::of(left as u8).minus(b);
            margin[left] = d.moments(b);
            let mut right = 0;
            while right < 4 {
                interaction[left][right] = d.moments(Features::of(right as u8).minus(b));
                right += 1;
            }
            left += 1;
        }
        Self {
            constant,
            margin,
            interaction,
        }
    }
}

static TERMS: [SiteTerms; 4] = [
    SiteTerms::for_background(0),
    SiteTerms::for_background(1),
    SiteTerms::for_background(2),
    SiteTerms::for_background(3),
];

#[derive(Clone, Copy)]
struct Exception {
    sample: u32,
    class: u8,
}

struct PairSite {
    background: u8,
    end: usize,
}

/// Postings cost `size_of::<Exception>()` bytes per exception; spreading two
/// dense bit planes across many sites costs `n/4` bytes per site. Route on
/// that marginal cost. Constant and single-exception sites retain no postings.
fn max_rare_for_sparse(n: usize) -> usize {
    n / (4 * size_of::<Exception>())
}

pub(super) struct ClassifiedGenotypes {
    pub(super) n: usize,
    pub(super) dense: Option<SampleMajorBlock>,
    sparse_sites: usize,
    constant: KingCountsU32,
    margins: Vec<KingCountsU32>,
    // Consecutive slices in one buffer, sorted by sample within each site.
    // A site enters this index only if it can have a pair interaction.
    pair_sites: Vec<PairSite>,
    exceptions: Vec<Exception>,
}

impl ClassifiedGenotypes {
    pub(super) fn new(n: usize) -> Self {
        Self {
            n,
            dense: None,
            sparse_sites: 0,
            constant: KingCountsU32::default(),
            margins: Vec::new(),
            pair_sites: Vec::new(),
            exceptions: Vec::new(),
        }
    }

    pub(super) fn n_dense(&self) -> usize {
        self.dense.as_ref().map_or(0, |block| block.n_variants)
    }

    pub(super) fn n_sparse(&self) -> usize {
        self.sparse_sites
    }

    pub(super) fn ingest(&mut self, block: &[ETXRoaringGenotype]) -> Result<(), KingError> {
        let sites = self.n_sparse() as u64 + self.n_dense() as u64 + block.len() as u64;
        if sites > u64::from(u32::MAX) || self.n > u32::MAX as usize {
            return Err(KingError::InvalidInput(format!(
                "KING filtered scan supports up to {} samples and autosomal variants; got {} samples and {sites} variants",
                u32::MAX, self.n
            )));
        }
        self.classify_block(block);
        Ok(())
    }

    /// Resident heap allocations, including unused capacity in the flat index.
    pub(super) fn sparse_bytes(&self) -> usize {
        self.margins.capacity() * size_of::<KingCountsU32>()
            + self.pair_sites.capacity() * size_of::<PairSite>()
            + self.exceptions.capacity() * size_of::<Exception>()
    }

    pub(super) fn has_pair_events(&self) -> bool {
        !self.pair_sites.is_empty()
    }

    #[inline]
    pub(super) fn counts_for_pair(
        &self,
        packed: &KingCountsU32,
        hi: usize,
        lo: usize,
    ) -> KingCounts {
        debug_assert!(hi < self.n && lo < hi);
        let mut total = packed.plus(self.constant);
        if !self.margins.is_empty() {
            total = total
                .plus(self.margins[hi])
                .plus(self.margins[lo].transposed());
        }
        total.as_dense_counts()
    }

    fn ingest_sparse(
        &mut self,
        g: &ETXRoaringGenotype,
        background: u8,
        rare_count: usize,
        n_ref: usize,
        last: u32,
    ) {
        self.sparse_sites += 1;
        let terms = &TERMS[background as usize];
        self.constant = self.constant.plus(terms.constant);
        if rare_count == 0 {
            return;
        }
        // The missing vector is zero, so a missing background has no margins.
        if background != MISSING && self.margins.is_empty() {
            self.margins.resize(self.n, KingCountsU32::default());
        }
        let start = self.exceptions.len();
        let mut record = |bitmap: &Bitmap, class: u8| {
            for sample in bitmap.iter().take_while(|&s| s <= last) {
                if background != MISSING {
                    let margin = &mut self.margins[sample as usize];
                    *margin = margin.plus(terms.margin[class as usize]);
                }
                if rare_count >= 2 {
                    self.exceptions.push(Exception { sample, class });
                }
            }
        };
        let explicit = [
            (HET, &g.hets),
            (ALT_HOM, &g.encoded_homs),
            (MISSING, &g.missings),
        ];
        for (class, bitmap) in explicit {
            if class != background {
                record(bitmap, class);
            }
        }
        if background != HOM_REF && n_ref != 0 {
            // Subtract the common bitmap first, leaving only exceptions before
            // removing the other two explicit classes. No n-sample expansion.
            let mut refs = Bitmap::from_range(0..=last);
            let common_bitmap = explicit
                .iter()
                .find(|(class, _)| *class == background)
                .unwrap()
                .1;
            refs.andnot_inplace(common_bitmap);
            for (class, bitmap) in explicit {
                if class != background {
                    refs.andnot_inplace(bitmap);
                }
            }
            record(&refs, HOM_REF);
        }
        if rare_count >= 2 {
            let exceptions = &mut self.exceptions[start..];
            debug_assert_eq!(exceptions.len(), rare_count);
            exceptions.sort_unstable_by_key(|e| e.sample);
            self.pair_sites.push(PairSite {
                background,
                end: self.exceptions.len(),
            });
        }
    }

    fn classify_block(&mut self, block: &[ETXRoaringGenotype]) {
        let n = self.n;
        if n < 2 || block.is_empty() {
            return;
        }
        let last = (n - 1) as u32;
        let max_rare = max_rare_for_sparse(n);
        let mut dense = Vec::new();
        for g in block {
            let count = |bitmap: &Bitmap| bitmap.range_cardinality(0..=last) as usize;
            let (het, alt, missing) = (count(&g.hets), count(&g.encoded_homs), count(&g.missings));
            let hom_ref = n - het - alt - missing;
            let (common, background) = [
                (hom_ref, HOM_REF),
                (het, HET),
                (alt, ALT_HOM),
                (missing, MISSING),
            ]
            .into_iter()
            .max()
            .unwrap();
            if n - common <= max_rare {
                self.ingest_sparse(g, background, n - common, hom_ref, last);
            } else {
                dense.push(g);
            }
        }
        if !dense.is_empty() {
            let start = self.n_dense();
            let end = start + dense.len();
            let matrix = self
                .dense
                .get_or_insert_with(|| SampleMajorBlock::unbounded(n, end));
            matrix.reserve_variants(end);
            for (offset, g) in dense.into_iter().enumerate() {
                pack_one(matrix, start + offset, g);
            }
        }
    }
}

/// Each stripe owns its higher-index rows; earlier exceptions may be partners
/// but are never visited as row owners in this stripe.
pub(super) fn apply_sparse_rows(
    classified: &ClassifiedGenotypes,
    row_lo: usize,
    rows: &mut [&mut [KingCountsU32]],
) {
    if rows.is_empty() {
        return;
    }
    let row_hi = row_lo + rows.len();
    let mut start = 0;
    for site in &classified.pair_sites {
        let carriers = &classified.exceptions[start..site.end];
        start = site.end;
        if (carriers.last().unwrap().sample as usize) < row_lo
            || carriers[1].sample as usize >= row_hi
        {
            continue;
        }
        let from = 1 + carriers[1..].partition_point(|e| (e.sample as usize) < row_lo);
        let terms = &TERMS[site.background as usize].interaction;
        for (a, hi) in carriers.iter().enumerate().skip(from) {
            if hi.sample as usize >= row_hi {
                break;
            }
            let row = &mut rows[hi.sample as usize - row_lo];
            let interaction = &terms[hi.class as usize];
            for lo in &carriers[..a] {
                let packed = &mut row[lo.sample as usize];
                *packed = packed.plus(interaction[lo.class as usize]);
            }
        }
    }
}

#[cfg(test)]
pub(super) fn apply_sparse_stripe(
    classified: &ClassifiedGenotypes,
    row_lo: usize,
    row_hi: usize,
    counts: &mut [KingCountsU32],
) {
    let mut rows = Vec::with_capacity(row_hi - row_lo);
    let mut rest = counts;
    for hi in row_lo..row_hi {
        let (row, next) = rest.split_at_mut(hi);
        rows.push(row);
        rest = next;
    }
    assert!(rest.is_empty());
    apply_sparse_rows(classified, row_lo, &mut rows);
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::king::kernel::{contribute, pair_index, pair_len};
    use crate::king::simd::accumulate_row_simd_u32;
    use rand::rngs::StdRng;
    use rand::{Rng, SeedableRng};

    fn materialize_all(
        out: &ClassifiedGenotypes,
        triangle: &[KingCountsU32],
        n: usize,
    ) -> Vec<KingCounts> {
        let mut folded = vec![KingCounts::default(); pair_len(n)];
        for i in 1..n {
            for j in 0..i {
                folded[pair_index(i, j)] = out.counts_for_pair(&triangle[pair_index(i, j)], i, j);
            }
        }
        folded
    }

    fn dense_reference(classes: &[Vec<u8>], n: usize) -> Vec<KingCounts> {
        let mut acc = vec![KingCounts::default(); pair_len(n)];
        for row in classes {
            super::super::kernel::accumulate_codes(row, n, &mut acc);
        }
        acc
    }

    fn hom_ref_row(n: usize) -> Vec<u8> {
        vec![HOM_REF; n]
    }

    fn genotypes_from_classes(
        classes: &[Vec<u8>],
    ) -> Vec<empiroar_core::genetic_utils::ETXRoaringGenotype> {
        classes
            .iter()
            .enumerate()
            .map(|(v, row)| {
                let mut g = empiroar_core::genetic_utils::ETXRoaringGenotype::new(format!("v{v}"));
                for (s, &c) in row.iter().enumerate() {
                    let s = s as u32;
                    match c {
                        HET => g.hets.add(s),
                        ALT_HOM => g.encoded_homs.add(s),
                        MISSING => g.missings.add(s),
                        _ => {}
                    }
                }
                g
            })
            .collect()
    }

    /// Full-triangle sparse result via one stripe covering `[1, n)`. Not a
    /// production path: the engine never allocates this slab.
    fn fold_sparse(classes: &[Vec<u8>], n: usize) -> (ClassifiedGenotypes, Vec<KingCounts>) {
        let genos = genotypes_from_classes(classes);
        let mut classified = ClassifiedGenotypes::new(n);
        classified.ingest(&genos).unwrap();
        let mut triangle = vec![KingCountsU32::default(); pair_len(n)];
        apply_sparse_stripe(&classified, 1, n, &mut triangle);
        let folded = materialize_all(&classified, &triangle, n);
        (classified, folded)
    }

    #[test]
    fn all_hom_ref_is_monomorphic_sparse() {
        let n = 4;
        let classes = vec![hom_ref_row(n)];
        let (out, folded) = fold_sparse(&classes, n);
        assert_eq!(out.n_dense(), 0);
        assert_eq!(out.n_sparse(), 1);
        for i in 1..n {
            for j in 0..i {
                let c = folded[pair_index(i, j)];
                assert_eq!(c.homhom, 1);
                assert_eq!(c.ibs0, 0);
                assert_eq!(c.hethet, 0);
                assert_eq!(c.het1_hom2, 0);
                assert_eq!(c.het2_hom1, 0);
                assert_eq!(c.nsnp(), 1);
                assert!(c.kinship().is_nan());
            }
        }
        assert_eq!(folded, dense_reference(&classes, n));
    }

    #[test]
    fn one_rare_het_on_hom_ref_background() {
        // n=66 → max_sparse=2 so a single rare genotype is sparse.
        let n = 66;
        let rare = 3usize;
        let mut row = hom_ref_row(n);
        row[rare] = HET;
        let classes = vec![row];
        let (out, folded) = fold_sparse(&classes, n);
        assert_eq!(out.n_dense(), 0);
        assert_eq!(out.n_sparse(), 1);

        for i in 1..n {
            for j in 0..i {
                let c = folded[pair_index(i, j)];
                if i == rare || j == rare {
                    if i == rare {
                        assert_eq!(c.het2_hom1, 1);
                        assert_eq!(c.het1_hom2, 0);
                    } else {
                        assert_eq!(c.het1_hom2, 1);
                        assert_eq!(c.het2_hom1, 0);
                    }
                    assert_eq!(c.homhom, 0);
                    assert_eq!(c.hethet, 0);
                    assert_eq!(c.ibs0, 0);
                    assert_eq!(c.nsnp(), 1);
                } else {
                    assert_eq!(c.homhom, 1);
                    assert_eq!(c.ibs0, 0);
                    assert_eq!(c.hethet, 0);
                    assert_eq!(c.het1_hom2, 0);
                    assert_eq!(c.het2_hom1, 0);
                }
            }
        }
        assert_eq!(folded, dense_reference(&classes, n));
    }

    #[test]
    fn two_rare_hets_on_hom_ref_background() {
        let n = 66;
        let mut row = hom_ref_row(n);
        row[2] = HET;
        row[5] = HET;
        let classes = vec![row];
        let (out, folded) = fold_sparse(&classes, n);
        assert_eq!(out.n_sparse(), 1);

        let rare_pair = folded[pair_index(5, 2)];
        assert_eq!(rare_pair.hethet, 1);
        assert_eq!(rare_pair.het1_hom2, 0);
        assert_eq!(rare_pair.het2_hom1, 0);
        assert_eq!(rare_pair.homhom, 0);
        assert_eq!(rare_pair.nsnp(), 1);
        assert_eq!(rare_pair.kinship(), 0.5);

        assert_eq!(folded, dense_reference(&classes, n));
    }

    #[test]
    fn rare_alt_hom_on_hom_ref_background() {
        let n = 66;
        let rare = 4usize;
        let mut row = hom_ref_row(n);
        row[rare] = ALT_HOM;
        let classes = vec![row];
        let (out, folded) = fold_sparse(&classes, n);
        assert_eq!(out.n_sparse(), 1);

        for i in 1..n {
            for j in 0..i {
                let c = folded[pair_index(i, j)];
                if i == rare || j == rare {
                    assert_eq!(c.ibs0, 1);
                    assert_eq!(c.homhom, 1);
                    assert_eq!(c.hethet, 0);
                    assert_eq!(c.het1_hom2, 0);
                    assert_eq!(c.het2_hom1, 0);
                } else {
                    assert_eq!(c.homhom, 1);
                    assert_eq!(c.ibs0, 0);
                }
            }
        }
        assert_eq!(folded, dense_reference(&classes, n));
    }

    #[test]
    fn two_rare_missings_on_hom_ref_background() {
        let n = 66;
        let mut row = hom_ref_row(n);
        row[2] = MISSING;
        row[5] = MISSING;
        let classes = vec![row];
        let (_out, folded) = fold_sparse(&classes, n);
        assert_eq!(folded[pair_index(5, 2)], KingCounts::default());
        assert_eq!(folded, dense_reference(&classes, n));
    }

    #[test]
    fn two_rare_missings_on_alt_hom_background() {
        let n = 66;
        let mut row = vec![ALT_HOM; n];
        row[2] = MISSING;
        row[5] = MISSING;
        let classes = vec![row];
        let (_out, folded) = fold_sparse(&classes, n);
        assert_eq!(folded[pair_index(5, 2)], KingCounts::default());
        assert_eq!(folded, dense_reference(&classes, n));
    }

    #[test]
    fn missing_common_with_two_called_samples() {
        // n=66 → max_sparse=2; 64 missing + 2 called is sparse missing-common.
        let n = 66;
        let mut row = vec![MISSING; n];
        row[1] = HOM_REF;
        row[4] = ALT_HOM;
        let classes = vec![row];
        let (out, folded) = fold_sparse(&classes, n);
        assert_eq!(out.n_dense(), 0);
        assert_eq!(out.n_sparse(), 1);

        let pair = folded[pair_index(4, 1)];
        assert_eq!(pair.ibs0, 1);
        assert_eq!(pair.homhom, 1);
        assert_eq!(pair.nsnp(), 1);

        let miss_pair = folded[pair_index(2, 1)];
        assert_eq!(miss_pair, KingCounts::default());

        assert_eq!(folded, dense_reference(&classes, n));
    }

    #[test]
    fn dense_variant_with_too_many_rares_is_not_touched() {
        let n = 66; // max_sparse = 2
        let mut row = hom_ref_row(n);
        // 3 rare hets → not sparse
        row[0] = HET;
        row[1] = HET;
        row[2] = HET;
        let classes = vec![row];
        let genos = genotypes_from_classes(&classes);
        let mut out = ClassifiedGenotypes::new(n);
        out.ingest(&genos).unwrap();
        assert_eq!(out.n_dense(), 1);
        assert_eq!(out.n_sparse(), 0);
        let mut triangle = vec![KingCountsU32::default(); pair_len(n)];
        apply_sparse_stripe(&out, 1, n, &mut triangle);
        assert!(triangle.iter().all(|c| *c == KingCountsU32::default()));
    }

    #[test]
    fn alt_hom_common_with_two_hom_ref_rares() {
        let n = 66;
        let mut row = vec![ALT_HOM; n];
        row[7] = HOM_REF;
        row[15] = HOM_REF;
        let classes = vec![row];
        let (out, folded) = fold_sparse(&classes, n);
        assert_eq!(out.n_sparse(), 1);

        // rare × common → IBS0
        let rc = folded[pair_index(7, 0)];
        assert_eq!(rc.ibs0, 1);
        assert_eq!(rc.homhom, 1);

        // rare × rare (same allele) → homhom, no IBS0
        let rr = folded[pair_index(15, 7)];
        assert_eq!(rr.ibs0, 0);
        assert_eq!(rr.homhom, 1);

        // common × common
        let cc = folded[pair_index(3, 2)];
        assert_eq!(cc.homhom, 1);
        assert_eq!(cc.ibs0, 0);

        assert_eq!(folded, dense_reference(&classes, n));
    }

    #[test]
    fn every_ordered_pair_matches_scalar_on_every_background() {
        let n = 66;
        let classes = [HOM_REF, HET, ALT_HOM, MISSING];
        for background in classes {
            for hi in classes {
                for lo in classes {
                    let mut row = vec![background; n];
                    row[n - 1] = hi;
                    row[0] = lo;
                    let mut genos = genotypes_from_classes(std::slice::from_ref(&row));
                    // Out-of-cohort entries must not affect routing, margins,
                    // or the implicit hom-ref complement.
                    genos[0].hets.add(n as u32);
                    genos[0].encoded_homs.add(n as u32 + 1);
                    genos[0].missings.add(u32::MAX);
                    let mut out = ClassifiedGenotypes::new(n);
                    out.ingest(&genos).unwrap();
                    assert_eq!((out.n_dense(), out.n_sparse()), (0, 1));
                    assert_eq!(out.has_pair_events(), hi != background && lo != background);
                    let mut triangle = vec![KingCountsU32::default(); pair_len(n)];
                    for i in 1..n {
                        apply_sparse_stripe(
                            &out,
                            i,
                            i + 1,
                            &mut triangle[pair_len(i)..pair_len(i + 1)],
                        );
                    }
                    assert_eq!(
                        materialize_all(&out, &triangle, n),
                        dense_reference(&[row], n),
                        "background={background}, higher index={hi}, lower index={lo}"
                    );
                }
            }
        }
    }

    #[test]
    fn property_sparse_plus_dense_matches_full_dense() {
        // Stream multiple blocks through both dense word boundaries and a mix
        // of sparse sites that can and cannot have pair interactions.
        let n = 132;
        let mut rng = StdRng::seed_from_u64(0x4B19_5350);
        let mut classes = Vec::new();
        let max_rare = max_rare_for_sparse(n);
        for site in 0..176 {
            let background = (site / 2 % 4) as u8;
            let mut row = vec![background; n];
            let k = if site % 2 == 0 {
                site / 8 % (max_rare + 1)
            } else {
                max_rare + 1
            };
            for sample in rand::seq::index::sample(&mut rng, n, k) {
                row[sample] = (background + rng.gen_range(1..4)) % 4;
            }
            classes.push(row);
        }
        let mut out = ClassifiedGenotypes::new(n);
        for block in genotypes_from_classes(&classes).chunks(11) {
            out.ingest(block).unwrap();
        }
        assert_eq!((out.n_sparse(), out.n_dense()), (88, 88));
        assert!(out.has_pair_events());
        let mut packed = vec![KingCountsU32::default(); pair_len(n)];
        for hi in 1..n {
            let row = &mut packed[pair_len(hi)..pair_len(hi + 1)];
            accumulate_row_simd_u32(out.dense.as_ref().unwrap(), hi, 0, hi, row);
        }
        for start in (1..n).step_by(7) {
            let end = n.min(start + 7);
            apply_sparse_stripe(
                &out,
                start,
                end,
                &mut packed[pair_len(start)..pair_len(end)],
            );
        }
        assert_eq!(
            materialize_all(&out, &packed, n),
            dense_reference(&classes, n)
        );
    }

    #[test]
    fn sparse_terms_restore_exactly_at_u32_max_variants() {
        // Double-and-add models 2^32 - 1 repeats of each term without storing
        // billions of sites. Negative margins and +/-2 interactions wrap.
        fn repeated(one: KingCountsU32) -> KingCountsU32 {
            (0..32).fold(KingCountsU32::default(), |acc, _| acc.plus(acc).plus(one))
        }
        let n = 66;
        let classes = [HOM_REF, HET, ALT_HOM, MISSING];
        for background in classes {
            for hi in classes {
                for lo in classes {
                    let mut row = vec![background; n];
                    row[0] = lo;
                    row[1] = hi;
                    let mut out = ClassifiedGenotypes::new(n);
                    out.ingest(&genotypes_from_classes(&[row])).unwrap();
                    let mut packed = [KingCountsU32::default()];
                    apply_sparse_stripe(&out, 1, 2, &mut packed);
                    out.constant = repeated(out.constant);
                    for m in &mut out.margins {
                        *m = repeated(*m);
                    }
                    let mut expected = KingCounts::default();
                    contribute(lo, hi, &mut expected);
                    let copies = u64::from(u32::MAX);
                    let expected = KingCounts {
                        ibs0: copies * expected.ibs0,
                        hethet: copies * expected.hethet,
                        het1_hom2: copies * expected.het1_hom2,
                        het2_hom1: copies * expected.het2_hom1,
                        homhom: copies * expected.homhom,
                    };
                    assert_eq!(
                        out.counts_for_pair(&repeated(packed[0]), 1, 0),
                        expected,
                        "background={background}, hi={hi}, lo={lo}"
                    );
                }
            }
        }
    }

    #[test]
    fn exceeding_the_packed_range_fails_before_classification() {
        let mut out = ClassifiedGenotypes::new(4);
        out.sparse_sites = u32::MAX as usize;
        let block = genotypes_from_classes(&[hom_ref_row(4)]);
        assert!(matches!(
            out.ingest(&block),
            Err(KingError::InvalidInput(_))
        ));
        assert_eq!(out.n_sparse(), u32::MAX as usize);
        assert!(out.dense.is_none());
    }

    #[test]
    fn empty_and_small_n_return_zeros() {
        for n in [0, 1, 5] {
            let mut out = ClassifiedGenotypes::new(n);
            out.ingest(&[]).unwrap();
            if n < 2 {
                out.ingest(&genotypes_from_classes(&[vec![HET; n]]))
                    .unwrap();
            }
            assert_eq!(
                (out.n_sparse(), out.n_dense(), out.sparse_bytes()),
                (0, 0, 0)
            );
            assert!(!out.has_pair_events());
            apply_sparse_rows(&out, 0, &mut []);
            if n >= 2 {
                assert_eq!(
                    out.counts_for_pair(&KingCountsU32::default(), 1, 0),
                    KingCounts::default()
                );
            }
        }
    }
}
