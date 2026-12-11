//! Quantitative traits that share one carrier walk per variant.
//!
//! Every trait of a chromosome reads the same genotype bitmaps and the same
//! covariate rows; only its cohort and its response differ. A
//! [`QtTraitGroup`] stores the adjusted responses of up to [`MAX_GROUP`]
//! traits sample-major, so one walk over a variant's carriers reads all of
//! them from one contiguous row. The block is the only copy of the responses:
//! a trait's [`QtPrecomputedPack`] keeps its scalars and its cohort, and the
//! column in the block carries the rest.

use std::cmp::Reverse;

use croaring::Bitmap;

use super::*;

/// Traits per group. The per-sample membership word is at most a `u64`.
const MAX_GROUP: usize = 64;

/// A trait joins a group while its cohort is at least this fraction
/// (numerator, denominator) of the group's union with it. A smaller cohort
/// would make the group pay for the carriers it excludes more than a walk of
/// its own costs.
const MIN_COHORT_FRACTION_OF_UNION: (u64, u64) = (2, 3);

/// One trait's pack and its adjusted response on every master sample, NaN
/// outside the cohort. The response is a transient: a
/// [`QtTraitGroupBuilder`] moves it into the group's block.
pub(super) struct QtTraitFit {
    pub(super) pack: QtPrecomputedPack,
    pub(super) y_by_master: Vec<f64>,
}

/// Which traits of a group score each master sample: bit `i` of a sample's
/// word is set when trait `i` scores it. A walk reads one word per carrier and
/// the scan is bound by memory traffic, so a group of at most 8 traits keeps
/// one byte per sample instead of eight.
#[derive(Debug)]
pub(super) enum Membership {
    Narrow(Vec<u8>),
    Wide(Vec<u64>),
}

impl Membership {
    fn new(n_master: usize, width: usize) -> Self {
        if width <= u8::BITS as usize {
            Self::Narrow(vec![0; n_master])
        } else {
            Self::Wide(vec![0; n_master])
        }
    }

    fn insert(&mut self, master: usize, trait_index: usize) {
        match self {
            Self::Narrow(words) => words[master] |= 1 << trait_index,
            Self::Wide(words) => words[master] |= 1 << trait_index,
        }
    }

    /// The word of `master`, `None` past the last sample.
    #[inline]
    pub(super) fn get(&self, master: usize) -> Option<u64> {
        match self {
            Self::Narrow(words) => words.get(master).map(|&word| u64::from(word)),
            Self::Wide(words) => words.get(master).copied(),
        }
    }

    #[cfg(test)]
    pub(super) fn len(&self) -> usize {
        match self {
            Self::Narrow(words) => words.len(),
            Self::Wide(words) => words.len(),
        }
    }
}

/// Traits scored by one carrier walk.
#[derive(Debug)]
pub(super) struct QtTraitGroup {
    /// Pack `i` owns membership bit `i` and response column `i`.
    packs: Vec<QtPrecomputedPack>,
    member: Membership,
    /// `y[master * packs.len() + i]` is pack `i`'s adjusted response, or 0
    /// outside its cohort so a carrier there adds nothing to its `Σ g y`.
    y: Vec<f64>,
}

impl QtTraitGroup {
    pub(super) fn width(&self) -> usize {
        self.packs.len()
    }

    pub(super) fn packs(&self) -> &[QtPrecomputedPack] {
        &self.packs
    }

    /// Membership words by master sample.
    pub(super) fn membership(&self) -> &Membership {
        &self.member
    }

    /// Every pack's response on `master`.
    #[inline]
    pub(super) fn responses(&self, master: usize) -> &[f64] {
        let m = self.packs.len();
        &self.y[master * m..(master + 1) * m]
    }

    /// Pack `i`'s adjusted response on `master`, `None` outside its cohort.
    #[cfg(test)]
    pub(super) fn response(&self, i: usize, master: usize) -> Option<f64> {
        (self.member.get(master)? >> i & 1 == 1).then(|| self.responses(master)[i])
    }

    /// Pack `i`'s response by master index, NaN outside its cohort.
    #[cfg(test)]
    pub(super) fn y_by_master(&self, i: usize) -> Vec<f64> {
        (0..self.member.len())
            .map(|master| self.response(i, master).unwrap_or(f64::NAN))
            .collect()
    }
}

/// Fills a group's block one trait at a time.
pub(super) struct QtTraitGroupBuilder {
    group: QtTraitGroup,
    width: usize,
}

impl QtTraitGroupBuilder {
    pub(super) fn new(n_master: usize, width: usize) -> Self {
        assert!((1..=MAX_GROUP).contains(&width), "group width {width}");
        Self {
            group: QtTraitGroup {
                packs: Vec::with_capacity(width),
                member: Membership::new(n_master, width),
                y: vec![0.0; n_master * width],
            },
            width,
        }
    }

    pub(super) fn push(&mut self, fit: QtTraitFit) {
        let group = &mut self.group;
        let i = group.packs.len();
        assert!(i < self.width, "group is full");
        for (master, &value) in fit.y_by_master.iter().enumerate() {
            if value.is_finite() {
                group.member.insert(master, i);
                group.y[master * self.width + i] = value;
            }
        }
        group.packs.push(fit.pack);
    }

    pub(super) fn finish(self) -> QtTraitGroup {
        assert_eq!(self.group.packs.len(), self.width, "group is not full");
        self.group
    }
}

/// The groups of one phenotype set on one sample set and chromosome scope.
/// Every group reads the same genotype, so the dataset coding is held here
/// and a variant is harmonized once for all of them.
#[derive(Debug)]
pub(crate) struct QtTraitGroups {
    phenotype_set: String,
    coding: HarmonizationCoding,
    groups: Vec<QtTraitGroup>,
}

impl QtTraitGroups {
    /// Name under which the cache holds one sample set's groups.
    pub(in crate::vectorized_batch_processor) const CACHE_NAME: &'static str = "quantitative";

    /// Identifies the phenotype set a group list scores: the sorted ids.
    pub(super) fn set_key(sorted_phenotype_ids: &[String]) -> String {
        sorted_phenotype_ids.join("\u{1f}")
    }

    pub(super) fn new(
        phenotype_set: String,
        coding: HarmonizationCoding,
        groups: Vec<QtTraitGroup>,
    ) -> Self {
        Self {
            phenotype_set,
            coding,
            groups,
        }
    }

    /// Whether these groups score exactly the phenotype set named `key`.
    pub(super) fn scores(&self, key: &str) -> bool {
        self.phenotype_set == key
    }

    pub(super) fn coding(&self) -> HarmonizationCoding {
        self.coding
    }

    /// The phenotype a ledger record names when a coding mismatch rejects a
    /// variant for every trait, or `None` when no trait survived the sample
    /// floor.
    pub(super) fn first_phenotype(&self) -> Option<&str> {
        self.groups
            .first()
            .map(|group| group.packs[0].phenotype_id.as_str())
    }

    pub(super) fn iter(&self) -> std::slice::Iter<'_, QtTraitGroup> {
        self.groups.iter()
    }

    #[cfg(test)]
    pub(in crate::vectorized_batch_processor) fn pack(
        &self,
        phenotype_id: &str,
    ) -> Option<&QtPrecomputedPack> {
        self.groups
            .iter()
            .flat_map(|group| &group.packs)
            .find(|pack| pack.phenotype_id == phenotype_id)
    }

    #[cfg(test)]
    pub(super) fn group_of(&self, phenotype_id: &str) -> Option<(&QtTraitGroup, usize)> {
        self.groups.iter().find_map(|group| {
            let i = group
                .packs
                .iter()
                .position(|pack| pack.phenotype_id == phenotype_id)?;
            Some((group, i))
        })
    }
}

/// Splits traits into groups that share a walk.
///
/// Traits are visited from the largest cohort down. Each joins the first
/// group it fits, and starts a group of its own otherwise, so an outlier
/// cohort ends up alone and walks exactly as a single trait does. Members of a
/// group, and the groups themselves, are in input order.
pub(super) fn partition_cohorts(cohorts: &[&PhenotypeEligibleCohort]) -> Vec<Vec<usize>> {
    struct Open {
        union: Bitmap,
        union_count: u64,
        members: Vec<usize>,
    }
    let (num, den) = MIN_COHORT_FRACTION_OF_UNION;
    let mut order: Vec<usize> = (0..cohorts.len()).collect();
    order.sort_by_key(|&i| (Reverse(cohorts[i].count()), i));
    let mut open: Vec<Open> = Vec::new();
    for i in order {
        let mask = cohorts[i].mask();
        let count = u64::from(cohorts[i].count());
        // The union with the cohort is at least the union, so a group whose
        // union alone is too large is rejected without forming it.
        let slot = open.iter_mut().find(|group| {
            group.members.len() < MAX_GROUP
                && den * count >= num * group.union_count
                && den * count >= num * group.union.or_cardinality(mask)
        });
        match slot {
            Some(group) => {
                group.union.or_inplace(mask);
                group.union_count = group.union.cardinality();
                group.members.push(i);
            }
            None => open.push(Open {
                union: mask.clone(),
                union_count: count,
                members: vec![i],
            }),
        }
    }
    let mut groups: Vec<Vec<usize>> = open.into_iter().map(|group| group.members).collect();
    for members in &mut groups {
        members.sort_unstable();
    }
    groups.sort_unstable_by_key(|members| members[0]);
    groups
}

#[cfg(test)]
mod tests {
    use super::*;

    fn cohort(range: std::ops::Range<u32>, n: u32) -> PhenotypeEligibleCohort {
        let present: Bitmap = range.collect();
        PhenotypeEligibleCohort::for_quantitative(
            &SampleFilterBuilder::from_sample_count(n),
            &present,
            None,
            |_, _| {},
        )
    }

    fn partition(cohorts: &[PhenotypeEligibleCohort]) -> Vec<Vec<usize>> {
        partition_cohorts(&cohorts.iter().collect::<Vec<_>>())
    }

    #[test]
    fn similar_cohorts_share_a_group_and_an_outlier_walks_alone() {
        let cohorts = [
            cohort(0..990, 1000),
            cohort(10..1000, 1000),
            cohort(0..1000, 1000),
            cohort(0..500, 1000),
        ];
        assert_eq!(partition(&cohorts), vec![vec![0, 1, 2], vec![3]]);
    }

    #[test]
    fn small_similar_cohorts_group_apart_from_large_ones() {
        let cohorts = [
            cohort(0..1000, 1000),
            cohort(0..300, 1000),
            cohort(0..310, 1000),
            cohort(0..995, 1000),
        ];
        assert_eq!(partition(&cohorts), vec![vec![0, 3], vec![1, 2]]);
    }

    #[test]
    fn a_group_holds_at_most_the_membership_word() {
        let cohorts: Vec<_> = (0..MAX_GROUP + 3).map(|_| cohort(0..100, 100)).collect();
        let groups = partition(&cohorts);
        assert_eq!(groups.len(), 2);
        assert_eq!(groups[0].len(), MAX_GROUP);
        assert_eq!(groups[1], vec![MAX_GROUP, MAX_GROUP + 1, MAX_GROUP + 2]);
    }

    #[test]
    fn a_trait_exactly_at_two_thirds_of_the_union_joins() {
        let cohorts = [cohort(0..300, 300), cohort(0..200, 300)];
        assert_eq!(partition(&cohorts), vec![vec![0, 1]]);
        let cohorts = [cohort(0..300, 300), cohort(0..199, 300)];
        assert_eq!(partition(&cohorts), vec![vec![0], vec![1]]);
    }
}
