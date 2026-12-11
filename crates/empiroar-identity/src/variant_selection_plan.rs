use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use crate::variant_utils::{Allowlist, ChromosomeRegion, RegionalInterval, VariantFilter};

/// Unified immutable selection intent for variant planning and row-level guards.
#[derive(Debug, Clone, Default)]
pub struct VariantSelectionPlan {
    chromosome_filter: Option<HashSet<String>>,
    regional_intervals: Vec<RegionalInterval>,
    /// Populated only by [`Self::new`],
    /// [`Self::with_chromosome_filter_without_position_pruning`], and
    /// [`Self::from_variant_filter`]. A [`Self::with_allowlist`] plan leaves
    /// this empty and exposes [`Self::allowlist`] instead.
    variant_id_set: Option<HashSet<String>>,
    /// Shared id set. Cloning the plan clones this outer `Arc` only.
    allowlist: Option<Allowlist>,
    /// Shared so a chromosome override copies the map by `Arc`, not by
    /// rebuilding it from id strings. The getter still returns `&HashMap`.
    variant_positions_by_chrom: Option<Arc<HashMap<String, Vec<u32>>>>,
    regional_interval_map: Option<HashMap<String, Vec<(u32, u32)>>>,
    requested_chromosomes: Option<HashSet<String>>,
}

#[derive(Debug, Clone, Default)]
pub struct PlanningStats {
    pub files_considered: usize,
    pub files_selected: usize,
    pub row_groups_considered: usize,
    pub row_groups_selected: usize,
    pub estimated_rows_considered: usize,
    pub estimated_rows_selected: usize,
}

impl VariantSelectionPlan {
    /// Restrict planning to these ROAR chromosome partitions.
    ///
    /// File selection uses the dataset's `chrom=` directory, so this works for
    /// RSID datasets whose variant ids do not encode a chromosome. It does not
    /// add an id-parsed post-decode check.
    pub fn chromosomes_only(chromosomes: impl IntoIterator<Item = impl Into<String>>) -> Self {
        Self::new(
            Some(chromosomes.into_iter().map(Into::into).collect()),
            vec![],
            None,
        )
    }

    /// Operator chromosome partitions plus an id allowlist, without an
    /// id-derived position index.
    ///
    /// [`Self::new`] rebuilds `variant_positions_by_chrom` by parsing ids.
    /// `plan_blocks` treats a chromosome missing from that map as having no
    /// overlap, so an RSID list would drop every named partition. Callers that
    /// already know the partitions (variant-qc `--chromosomes`) use this
    /// instead: file selection follows `chromosome_filter`, and the id set
    /// stays a row filter. `requested_chromosomes` is the operator set, not
    /// the intersection with chromosomes parsed out of ids.
    ///
    /// GWAS and LD keep [`Self::new`], which still prunes on parsed positions.
    pub fn with_chromosome_filter_without_position_pruning(
        chromosomes: impl IntoIterator<Item = impl Into<String>>,
        variant_ids: Option<Vec<String>>,
    ) -> Self {
        let chromosome_filter: HashSet<String> = chromosomes.into_iter().map(Into::into).collect();
        let variant_id_set = variant_ids.map(|ids| ids.into_iter().collect::<HashSet<String>>());
        Self {
            chromosome_filter: Some(chromosome_filter.clone()),
            regional_intervals: Vec::new(),
            variant_id_set,
            allowlist: None,
            variant_positions_by_chrom: None,
            regional_interval_map: None,
            requested_chromosomes: Some(chromosome_filter),
        }
    }

    /// Chromosomes, intervals, and a shared [`Allowlist`].
    ///
    /// Stores `allowlist` by clone of its outer `Arc`. Does not copy
    /// `Arc<str>` into `String`, so [`Self::variant_id_set`] stays `None`.
    /// Positions are parsed from the borrowed ids. Each chromosome key is
    /// allocated once, on the first id of that chromosome.
    pub fn with_allowlist(
        chromosomes: Option<HashSet<String>>,
        intervals: Vec<RegionalInterval>,
        allowlist: Allowlist,
    ) -> Self {
        let variant_positions_by_chrom = Some(Arc::new(build_variant_positions_by_chrom(
            allowlist.iter().map(|id| id.as_ref()),
        )));
        let regional_interval_map = build_regional_interval_map(&intervals);
        let requested_chromosomes = build_requested_chromosomes(
            chromosomes.as_ref(),
            regional_interval_map.as_ref(),
            variant_positions_by_chrom.as_deref(),
        );
        Self {
            chromosome_filter: chromosomes,
            regional_intervals: intervals,
            variant_id_set: None,
            allowlist: Some(allowlist),
            variant_positions_by_chrom,
            regional_interval_map,
            requested_chromosomes,
        }
    }

    pub fn new(
        chromosome_filter: Option<HashSet<String>>,
        regional_intervals: Vec<RegionalInterval>,
        variant_ids: Option<Vec<String>>,
    ) -> Self {
        let variant_id_set = variant_ids.map(|ids| ids.into_iter().collect::<HashSet<String>>());
        let variant_positions_by_chrom = variant_id_set.as_ref().map(|ids| {
            Arc::new(build_variant_positions_by_chrom(
                ids.iter().map(String::as_str),
            ))
        });
        let regional_interval_map = build_regional_interval_map(&regional_intervals);
        let requested_chromosomes = build_requested_chromosomes(
            chromosome_filter.as_ref(),
            regional_interval_map.as_ref(),
            variant_positions_by_chrom.as_deref(),
        );
        Self {
            chromosome_filter,
            regional_intervals,
            variant_id_set,
            allowlist: None,
            variant_positions_by_chrom,
            regional_interval_map,
            requested_chromosomes,
        }
    }

    /// Copy this plan with a replaced chromosome filter.
    ///
    /// The allowlist and the position map are cloned by `Arc`. A plan built
    /// by [`Self::new`] copies its `HashSet<String>` id set; it is not
    /// converted into an [`Allowlist`]. `requested_chromosomes` is recomputed
    /// from the override plus the existing interval and position maps.
    pub fn with_chromosome_override(&self, chromosomes: Option<HashSet<String>>) -> Self {
        let regional_interval_map = self.regional_interval_map.clone();
        let requested_chromosomes = build_requested_chromosomes(
            chromosomes.as_ref(),
            regional_interval_map.as_ref(),
            self.variant_positions_by_chrom.as_deref(),
        );
        Self {
            chromosome_filter: chromosomes,
            regional_intervals: self.regional_intervals.clone(),
            variant_id_set: self.variant_id_set.clone(),
            allowlist: self.allowlist.clone(),
            variant_positions_by_chrom: self.variant_positions_by_chrom.clone(),
            regional_interval_map,
            requested_chromosomes,
        }
    }

    /// Add regional intervals to an existing plan.
    ///
    /// Keeps every other dimension as built, so a plan from
    /// [`Self::with_chromosome_filter_without_position_pruning`] still has no
    /// id-derived position map. `requested_chromosomes` narrows to the
    /// interval chromosomes.
    pub fn with_regional_intervals(mut self, intervals: Vec<RegionalInterval>) -> Self {
        if intervals.is_empty() {
            return self;
        }
        self.regional_intervals.extend(intervals);
        self.regional_interval_map = build_regional_interval_map(&self.regional_intervals);
        self.requested_chromosomes = build_requested_chromosomes(
            self.chromosome_filter.as_ref(),
            self.regional_interval_map.as_ref(),
            self.variant_positions_by_chrom.as_deref(),
        );
        self
    }

    /// True when the plan has no intervals, or `(chromosome, pos)` lies inside
    /// one. `chromosome` is canonicalized, so `1` matches a `chr1` interval.
    ///
    /// `plan_blocks` prunes row groups by interval but returns every row of a
    /// selected row group, so a reader checks each decoded row here.
    pub fn contains_position(&self, chromosome: &str, pos: u32) -> bool {
        let Some(interval_map) = &self.regional_interval_map else {
            return true;
        };
        let canonical = empiroar_core::chromosome::canonical(chromosome);
        let key = canonical.as_deref().unwrap_or(chromosome);
        interval_map
            .get(key)
            .is_some_and(|ranges| ranges.iter().any(|(s, e)| pos >= *s && pos <= *e))
    }

    pub fn chromosome_filter(&self) -> Option<&HashSet<String>> {
        self.chromosome_filter.as_ref()
    }

    pub fn regional_intervals(&self) -> &[RegionalInterval] {
        &self.regional_intervals
    }

    pub fn variant_id_set(&self) -> Option<&HashSet<String>> {
        self.variant_id_set.as_ref()
    }

    /// Shared allowlist, present only on a [`Self::with_allowlist`] plan.
    pub fn allowlist(&self) -> Option<&Allowlist> {
        self.allowlist.as_ref()
    }

    pub fn variant_positions_by_chrom(&self) -> Option<&HashMap<String, Vec<u32>>> {
        self.variant_positions_by_chrom.as_deref()
    }

    /// True when both plans share the position-map allocation.
    #[cfg(test)]
    pub(crate) fn positions_arc_eq(&self, other: &Self) -> bool {
        match (
            &self.variant_positions_by_chrom,
            &other.variant_positions_by_chrom,
        ) {
            (Some(left), Some(right)) => Arc::ptr_eq(left, right),
            (None, None) => true,
            _ => false,
        }
    }

    pub fn regional_interval_map(&self) -> Option<&HashMap<String, Vec<(u32, u32)>>> {
        self.regional_interval_map.as_ref()
    }

    /// Derive requested chromosomes from all active filter dimensions.
    /// Multiple dimensions are AND-combined by set intersection.
    pub fn requested_chromosomes(&self) -> Option<&HashSet<String>> {
        self.requested_chromosomes.as_ref()
    }

    pub fn has_any_filter(&self) -> bool {
        self.chromosome_filter.is_some()
            || !self.regional_intervals.is_empty()
            || self.variant_id_set.is_some()
            || self.allowlist.is_some()
    }

    pub fn matches_variant_id(
        &self,
        variant_id: &str,
        interval_map: Option<&HashMap<String, Vec<(u32, u32)>>>,
    ) -> bool {
        if let Some(ids) = &self.variant_id_set {
            if !ids.contains(variant_id) {
                return false;
            }
        }
        if let Some(allowlist) = &self.allowlist {
            if !allowlist.contains(variant_id) {
                return false;
            }
        }
        if let Some(interval_map) = interval_map {
            if let Some((chrom, pos, _, _)) = VariantFilter::parse_variant_id(variant_id) {
                return interval_map
                    .get(&chrom)
                    .is_some_and(|ranges| ranges.iter().any(|(s, e)| pos >= *s && pos <= *e));
            }
            return false;
        }
        true
    }

    /// Return a coarser version of this plan suitable for row-group pruning
    /// only. The strict `variant_id_set` and `allowlist` are dropped —
    /// repositories will not apply ID equality at decode time — but the
    /// per-chromosome position information derived from those IDs is
    /// preserved so row-group min/max pruning still works.
    ///
    /// Use this when your pipeline needs to see every row inside the pruned
    /// region for audit or attribution purposes (e.g. `variant_filter`
    /// rejection counts per criterion). Strict consumers (variant_qc, GWAS)
    /// pass the original plan and let the repository push the ID set down
    /// into a parquet `RowFilter`.
    pub fn pruning_hint(&self) -> Self {
        Self {
            chromosome_filter: self.chromosome_filter.clone(),
            regional_intervals: self.regional_intervals.clone(),
            variant_id_set: None,
            allowlist: None,
            variant_positions_by_chrom: self.variant_positions_by_chrom.clone(),
            regional_interval_map: self.regional_interval_map.clone(),
            requested_chromosomes: self.requested_chromosomes.clone(),
        }
    }

    /// Build a selection plan from a [`VariantFilter`], extracting only the parts
    /// that can be pushed down into parquet row-group / file skipping:
    /// chromosomes, position ranges, and explicit variant IDs.
    ///
    /// Predicates that cannot be evaluated from a variant ID alone (allele lists,
    /// variant types, MAF, biallelic, custom predicates) are intentionally ignored
    /// here; callers must keep [`VariantFilter::matches_variant`] as a post-decode
    /// safety net so those predicates still apply.
    pub fn from_variant_filter(filter: &VariantFilter) -> Self {
        match filter {
            VariantFilter::VariantIds(ids) => {
                Self::new(None, vec![], Some(ids.iter().cloned().collect()))
            }
            VariantFilter::PositionRange {
                chromosome,
                start_pos,
                end_pos,
            } => Self::new(
                None,
                vec![RegionalInterval {
                    chromosome: chromosome.clone(),
                    start_pos: *start_pos,
                    end_pos: *end_pos,
                }],
                None,
            ),
            VariantFilter::Criteria(criteria) => {
                let chromosomes = criteria
                    .chromosomes
                    .as_ref()
                    .map(|c| c.iter().cloned().collect());
                let intervals = criteria
                    .position_ranges
                    .as_ref()
                    .map(|ranges| ranges.iter().map(regional_interval_from_region).collect())
                    .unwrap_or_default();
                let variant_ids = criteria
                    .variant_ids
                    .as_ref()
                    .map(|ids| ids.iter().cloned().collect());
                Self::new(chromosomes, intervals, variant_ids)
            }
        }
    }
}

fn regional_interval_from_region(region: &ChromosomeRegion) -> RegionalInterval {
    RegionalInterval {
        chromosome: region.chromosome.clone(),
        start_pos: region.start_pos,
        end_pos: region.end_pos,
    }
}

fn build_regional_interval_map(
    regional_intervals: &[RegionalInterval],
) -> Option<HashMap<String, Vec<(u32, u32)>>> {
    if regional_intervals.is_empty() {
        return None;
    }
    let mut by_chrom = HashMap::<String, Vec<(u32, u32)>>::new();
    for interval in regional_intervals {
        by_chrom
            .entry(interval.chromosome.clone())
            .or_default()
            .push((interval.start_pos, interval.end_pos));
    }
    Some(by_chrom)
}

fn build_requested_chromosomes(
    chromosome_filter: Option<&HashSet<String>>,
    regional_interval_map: Option<&HashMap<String, Vec<(u32, u32)>>>,
    variant_positions_by_chrom: Option<&HashMap<String, Vec<u32>>>,
) -> Option<HashSet<String>> {
    let mut sources: Vec<HashSet<String>> = Vec::new();
    if let Some(explicit) = chromosome_filter {
        sources.push(explicit.clone());
    }
    if let Some(interval_map) = regional_interval_map {
        sources.push(interval_map.keys().cloned().collect());
    }
    if let Some(pos_by_chrom) = variant_positions_by_chrom {
        sources.push(pos_by_chrom.keys().cloned().collect());
    }
    if sources.is_empty() {
        return None;
    }
    let mut requested = sources.remove(0);
    for set in sources {
        requested = requested.intersection(&set).cloned().collect();
    }
    Some(requested)
}

fn build_variant_positions_by_chrom<'a>(
    ids: impl IntoIterator<Item = &'a str>,
) -> HashMap<String, Vec<u32>> {
    let mut by_chrom = HashMap::<String, Vec<u32>>::new();
    for id in ids {
        let Some((chrom, pos)) = empiroar_core::variant_id::chrom_and_position(id) else {
            continue;
        };
        // `entry(chrom.to_string())` allocates and drops a key on every later
        // id of that chromosome. Insert the key only on the first id.
        if let Some(positions) = by_chrom.get_mut(chrom) {
            positions.push(pos);
        } else {
            by_chrom.insert(chrom.to_string(), vec![pos]);
        }
    }
    for positions in by_chrom.values_mut() {
        positions.sort_unstable();
        positions.dedup();
    }
    by_chrom
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn chromosomes_only_restricts_file_selection_without_parsing_ids() {
        let plan = VariantSelectionPlan::chromosomes_only(["chr21", "chr22"]);
        let requested = plan.requested_chromosomes().expect("chromosome set");
        assert_eq!(requested.len(), 2);
        assert!(requested.contains("chr21"));
        assert!(plan.variant_id_set().is_none());
        assert!(plan.matches_variant_id("rs1", None));
    }

    /// RSID ids do not parse to a chromosome. Named partitions must still be
    /// requested, and the position map must not be present to prune them.
    #[test]
    fn chromosomes_only_with_rsid_ids_does_not_prune_named_partitions() {
        let plan = VariantSelectionPlan::with_chromosome_filter_without_position_pruning(
            ["chr21"],
            Some(vec!["rs1".to_string()]),
        );
        let chromosome_filter = plan.chromosome_filter().expect("chromosome filter");
        assert!(chromosome_filter.contains("chr21"));
        assert!(plan.variant_id_set().expect("id allowlist").contains("rs1"));
        assert!(
            plan.variant_positions_by_chrom().is_none(),
            "an id-derived position map must not prune a named chromosome"
        );
        let requested = plan.requested_chromosomes().expect("operator chromosomes");
        assert!(requested.contains("chr21"));
        assert_eq!(requested.len(), 1);
    }

    #[test]
    fn requested_chromosomes_intersects_all_active_dimensions() {
        let chromosome_filter = Some(
            ["chr1".to_string(), "chr2".to_string(), "chr3".to_string()]
                .into_iter()
                .collect(),
        );
        let intervals = vec![
            RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 10,
                end_pos: 20,
            },
            RegionalInterval {
                chromosome: "chr2".to_string(),
                start_pos: 30,
                end_pos: 40,
            },
        ];
        let ids = Some(vec![
            "chr2:33:A:T".to_string(),
            "chr2:39:G:C".to_string(),
            "chr3:50:A:T".to_string(),
        ]);
        let plan = VariantSelectionPlan::new(chromosome_filter, intervals, ids);
        let requested = plan
            .requested_chromosomes()
            .expect("has requested chromosomes");
        assert_eq!(requested.len(), 1);
        assert!(requested.contains("chr2"));
    }

    #[test]
    fn from_variant_filter_extracts_explicit_ids() {
        let mut ids = HashSet::new();
        ids.insert("chr1:100:A:T".to_string());
        ids.insert("chr2:200:G:C".to_string());
        let filter = VariantFilter::VariantIds(ids);
        let plan = VariantSelectionPlan::from_variant_filter(&filter);

        let id_set = plan.variant_id_set().expect("variant id set");
        assert_eq!(id_set.len(), 2);
        let positions = plan
            .variant_positions_by_chrom()
            .expect("positions by chrom");
        assert_eq!(
            positions.get("chr1").map(|v| v.as_slice()),
            Some(&[100u32][..])
        );
        assert_eq!(
            positions.get("chr2").map(|v| v.as_slice()),
            Some(&[200u32][..])
        );
        assert!(plan.has_any_filter());
    }

    #[test]
    fn from_variant_filter_extracts_position_range() {
        let filter = VariantFilter::PositionRange {
            chromosome: "chr3".to_string(),
            start_pos: 1000,
            end_pos: 2000,
        };
        let plan = VariantSelectionPlan::from_variant_filter(&filter);

        let interval_map = plan.regional_interval_map().expect("interval map");
        assert_eq!(
            interval_map.get("chr3").map(|v| v.as_slice()),
            Some(&[(1000, 2000)][..])
        );
        assert!(plan.variant_id_set().is_none());
    }

    #[test]
    fn from_variant_filter_ignores_non_pushdown_criteria() {
        use crate::variant_utils::{ChromosomeRegion, VariantFilterCriteria, VariantType};
        let mut criteria = VariantFilterCriteria::default();
        criteria.chromosomes = Some(["chr5".to_string()].into_iter().collect());
        criteria.position_ranges = Some(vec![ChromosomeRegion {
            chromosome: "chr5".to_string(),
            start_pos: 50,
            end_pos: 60,
        }]);
        criteria.variant_types = Some([VariantType::Snv].into_iter().collect());
        criteria.min_maf = Some(0.05);
        criteria.biallelic_only = Some(true);
        let filter = VariantFilter::Criteria(criteria);

        let plan = VariantSelectionPlan::from_variant_filter(&filter);
        let chrs = plan.chromosome_filter().expect("chromosomes pushed down");
        assert!(chrs.contains("chr5"));
        let intervals = plan.regional_interval_map().expect("intervals pushed down");
        assert_eq!(
            intervals.get("chr5").map(|v| v.as_slice()),
            Some(&[(50, 60)][..])
        );
    }

    #[test]
    fn pruning_hint_clears_id_set_but_preserves_positions() {
        let plan = VariantSelectionPlan::new(
            None,
            vec![],
            Some(vec!["chr1:100:A:T".to_string(), "chr1:200:G:C".to_string()]),
        );
        assert!(plan.variant_id_set().is_some());
        let hint = plan.pruning_hint();
        assert!(
            hint.variant_id_set().is_none(),
            "pruning_hint must drop the strict variant_id_set"
        );
        let positions = hint
            .variant_positions_by_chrom()
            .expect("positions preserved");
        assert_eq!(
            positions.get("chr1").map(|v| v.as_slice()),
            Some(&[100u32, 200][..]),
            "pruning_hint must keep the per-chromosome positions for row-group pruning"
        );
        assert_eq!(
            hint.requested_chromosomes(),
            plan.requested_chromosomes(),
            "pruning_hint must preserve the requested chromosome derivation"
        );
        assert_eq!(hint.regional_intervals(), plan.regional_intervals());
    }

    #[test]
    fn matches_variant_id_respects_id_and_interval_filters() {
        let plan = VariantSelectionPlan::new(
            None,
            vec![RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 100,
                end_pos: 200,
            }],
            Some(vec!["chr1:150:A:T".to_string(), "chr1:250:A:T".to_string()]),
        );
        let interval_map = plan.regional_interval_map().expect("interval map");
        assert!(plan.matches_variant_id("chr1:150:A:T", Some(interval_map)));
        assert!(!plan.matches_variant_id("chr1:250:A:T", Some(interval_map)));
        assert!(!plan.matches_variant_id("chr1:175:A:T", Some(interval_map)));
    }

    fn loaded_allowlist(ids: &[&str]) -> crate::variant_utils::Allowlist {
        use crate::variant_source::SampleSetBinding;
        use crate::variant_utils::SampleSetAllowlists;
        use std::io::Write;

        let mut file = tempfile::NamedTempFile::new().expect("temp file");
        for id in ids {
            writeln!(file, "{id}").expect("write id");
        }
        let path = file.path().to_str().expect("utf8 path");
        SampleSetAllowlists::new(&[], &[], None)
            .load(path, &SampleSetBinding::Cohort, "--variant-list")
            .expect("load allowlist")
            .ids
    }

    #[test]
    fn new_keeps_string_id_set_and_leaves_allowlist_empty() {
        let plan = VariantSelectionPlan::new(
            None,
            vec![],
            Some(vec!["chr1:10:A:T".to_string(), "chr1:20:G:C".to_string()]),
        );
        let ids = plan.variant_id_set().expect("new populates variant_id_set");
        assert!(ids.contains("chr1:10:A:T"));
        assert!(ids.contains("chr1:20:G:C"));
        assert!(plan.allowlist().is_none());
        assert!(plan.has_any_filter());
    }

    #[test]
    fn with_allowlist_leaves_variant_id_set_empty_and_shares_the_arc() {
        let allowlist = loaded_allowlist(&["chr1:10:A:T", "chr1:20:G:C"]);
        let before: Vec<usize> = allowlist
            .iter()
            .map(|id| std::sync::Arc::strong_count(id))
            .collect();
        let plan = VariantSelectionPlan::with_allowlist(None, vec![], allowlist.clone());
        assert!(plan.variant_id_set().is_none());
        let stored = plan.allowlist().expect("allowlist stored");
        assert!(allowlist.ptr_eq(stored));
        assert!(plan.has_any_filter());
        assert!(plan.matches_variant_id("chr1:10:A:T", None));
        assert!(!plan.matches_variant_id("chr1:30:A:T", None));
        let positions = plan
            .variant_positions_by_chrom()
            .expect("positions parsed from borrowed ids");
        assert_eq!(
            positions.get("chr1").map(|v| v.as_slice()),
            Some(&[10u32, 20][..])
        );
        assert!(
            positions.get("rs9").is_none(),
            "an RSID does not contribute a chromosome key"
        );
        let after: Vec<usize> = allowlist
            .iter()
            .map(|id| std::sync::Arc::strong_count(id))
            .collect();
        assert_eq!(
            before, after,
            "building the position map must not clone id Arcs"
        );
    }

    #[test]
    fn chromosome_override_shares_allowlist_and_position_map() {
        let allowlist = loaded_allowlist(&["chr1:10:A:T", "chr2:40:G:C"]);
        let plan = VariantSelectionPlan::with_allowlist(None, vec![], allowlist.clone());
        let before: Vec<usize> = allowlist
            .iter()
            .map(|id| std::sync::Arc::strong_count(id))
            .collect();
        let override_chroms = ["chr2".to_string()].into_iter().collect();
        let overridden = plan.with_chromosome_override(Some(override_chroms));
        assert!(allowlist.ptr_eq(overridden.allowlist().expect("allowlist cloned by Arc")));
        assert!(overridden.variant_id_set().is_none());
        let chromosomes = overridden
            .chromosome_filter()
            .expect("override replaces chromosome filter");
        assert!(chromosomes.contains("chr2"));
        assert!(!chromosomes.contains("chr1"));
        assert!(plan.positions_arc_eq(&overridden));
        let requested = overridden
            .requested_chromosomes()
            .expect("override recomputes requested chromosomes");
        assert!(requested.contains("chr2"));
        assert!(!requested.contains("chr1"));
        let after: Vec<usize> = allowlist
            .iter()
            .map(|id| std::sync::Arc::strong_count(id))
            .collect();
        assert_eq!(
            before, after,
            "override must not clone id strings out of the allowlist"
        );
    }

    #[test]
    fn chromosome_override_of_new_plan_copies_string_id_set() {
        let plan = VariantSelectionPlan::new(
            Some(["chr1".to_string()].into_iter().collect()),
            vec![],
            Some(vec!["chr1:10:A:T".to_string()]),
        );
        let overridden =
            plan.with_chromosome_override(Some(["chr9".to_string()].into_iter().collect()));
        assert!(overridden.allowlist().is_none());
        assert!(overridden
            .variant_id_set()
            .expect("string id set copied")
            .contains("chr1:10:A:T"));
        assert!(overridden
            .chromosome_filter()
            .expect("override")
            .contains("chr9"));
    }

    #[test]
    fn pruning_hint_clears_allowlist_and_keeps_positions() {
        let allowlist = loaded_allowlist(&["chr1:10:A:T"]);
        let plan = VariantSelectionPlan::with_allowlist(None, vec![], allowlist);
        let hint = plan.pruning_hint();
        assert!(hint.allowlist().is_none());
        assert!(hint.variant_id_set().is_none());
        assert!(!hint.matches_variant_id("chr9:1:A:T", None) || hint.allowlist().is_none());
        assert!(hint.matches_variant_id("chr9:1:A:T", None));
        assert!(plan.positions_arc_eq(&hint));
        assert!(hint
            .variant_positions_by_chrom()
            .expect("positions")
            .get("chr1")
            .is_some());
    }

    #[test]
    fn contains_position_is_inclusive_and_canonicalizes_the_chromosome() {
        let plan = VariantSelectionPlan::new(
            None,
            vec![RegionalInterval {
                chromosome: "chr1".to_string(),
                start_pos: 100,
                end_pos: 200,
            }],
            None,
        );
        assert!(plan.contains_position("chr1", 100));
        assert!(plan.contains_position("chr1", 200));
        assert!(plan.contains_position("1", 150));
        assert!(!plan.contains_position("chr1", 99));
        assert!(!plan.contains_position("chr1", 201));
        assert!(!plan.contains_position("chr2", 150));
        assert!(VariantSelectionPlan::default().contains_position("chr9", 1));
    }

    #[test]
    fn with_regional_intervals_keeps_a_chromosome_plan_free_of_position_pruning() {
        let plan = VariantSelectionPlan::with_chromosome_filter_without_position_pruning(
            ["chr1", "chr2"],
            Some(vec!["rs1".to_string()]),
        )
        .with_regional_intervals(vec![RegionalInterval {
            chromosome: "chr2".to_string(),
            start_pos: 10,
            end_pos: 20,
        }]);
        assert!(plan.variant_positions_by_chrom().is_none());
        assert!(plan.variant_id_set().expect("ids kept").contains("rs1"));
        assert_eq!(
            plan.regional_interval_map()
                .and_then(|map| map.get("chr2"))
                .map(Vec::as_slice),
            Some(&[(10, 20)][..])
        );
        let requested = plan.requested_chromosomes().expect("requested");
        assert_eq!(requested.len(), 1);
        assert!(requested.contains("chr2"));
    }
}
