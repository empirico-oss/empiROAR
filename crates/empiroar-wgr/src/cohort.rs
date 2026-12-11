//! Cohort resolution for a WGR run.
//!
//! A cohort is one sample set plus the variant-QC policy that applies to it.
//! Membership stays in the genotype master index (`SampleSet.samples`). The
//! intersected id list the runner fits is derived later, in master order, and
//! is a different index space.

use std::collections::HashSet;
use std::error::Error;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_identity::sample_set_config::{resolve_sample_set_configs, SampleSetVariantQcConfig};
use empiroar_identity::sample_utils::{SampleIndex, SampleSet};
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_identity::variant_source::{SampleSetBinding, VariantListSourceProvenance};
use empiroar_identity::variant_utils::{
    variant_list_filter_source_marker, Allowlist, SampleSetAllowlist, SampleSetAllowlists,
};
use empiroar_variant_ops::{
    SampleSetVariantQcFilter, VariantQcCliPolicy, VariantQcFilterStats, VariantQcGenotypeContext,
};

use crate::entities::WgrVariantQcFilterStatsMetadata;

/// One sample set the WGR runner fits independently.
///
/// `sample_set.samples` is indexed against the genotype master sample list,
/// not against the phenotype/covariate intersection. Do not rebuild it from
/// the intersected id list before calling `SampleSetVariantQcFilter::evaluate`.
#[derive(Debug, Clone)]
pub struct WgrCohort {
    pub sample_set: SampleSet,
    pub source_path: Option<String>,
    pub variant_qc: SampleSetVariantQcConfig,
    pub variant_allowlist: Option<Allowlist>,
    /// How the allowlist was supplied, when one is present.
    pub variant_list_filter_source: Option<String>,
    /// Provenance of the list this cohort applied. `None` when it applied none.
    pub variant_list_source: Option<VariantListSourceProvenance>,
}

impl WgrCohort {
    pub fn sample_set_id(&self) -> &str {
        &self.sample_set.sample_set_id
    }

    /// True when Level 0 must drop variants before the lambda grid is built.
    ///
    /// `--target-chromosomes` is not a per-cohort filter: Level 0 still fits
    /// the whole genome, and the flag only selects which LOCO partitions to
    /// emit. An unfiltered cohort uses `total_entity_count`.
    pub fn has_active_variant_filter(&self) -> bool {
        !self.variant_qc.is_empty() || self.variant_allowlist.is_some()
    }

    /// Master-order sample ids that are in this cohort and in the global
    /// phenotype/covariate intersection.
    pub fn intersected_sample_ids(
        &self,
        master_ids: &[String],
        intersection_mask: &croaring::Bitmap,
    ) -> Vec<String> {
        master_ids
            .iter()
            .enumerate()
            .filter(|(i, _)| {
                self.sample_set.contains(*i as u32) && intersection_mask.contains(*i as u32)
            })
            .map(|(_, id)| id.clone())
            .collect()
    }
}

/// Ordered cohorts plus the run-wide selection plan every cohort shares.
#[derive(Debug, Clone)]
pub struct WgrCohortPlan {
    pub cohorts: Vec<WgrCohort>,
    /// Only the shared variant-id allowlist, and only when every cohort
    /// shares the same allowlist (or `--variants` with no per-set override).
    /// Per-cohort allowlist overrides stay off this plan so `plan_blocks`
    /// cannot drop a variant another cohort still needs.
    pub selection_plan: VariantSelectionPlan,
}

/// Inputs the planner needs from `SimpleWgrConfig` plus the genotype sample index.
pub struct WgrCohortPlanRequest<'a> {
    pub sample_set_id: &'a str,
    pub sample_set_config: Option<&'a str>,
    pub sample_sets: &'a [String],
    pub variant_qc: &'a VariantQcCliPolicy,
    pub variants: Option<&'a str>,
    /// Dataset chromosomes, for the coverage warning. Empty skips it.
    pub dataset_chromosomes: &'a [String],
    pub sample_index: &'a SampleIndex,
}

impl WgrCohortPlan {
    /// Resolve cohorts from CLI/JSONL sample-set config.
    ///
    /// No sample-set config and no variant filter yields one implicit cohort
    /// covering every genotype sample, with empty variant QC. That path must
    /// keep the sample offsets.
    pub fn resolve(request: WgrCohortPlanRequest<'_>) -> Result<Self, Box<dyn Error>> {
        let has_sample_set_source =
            request.sample_set_config.is_some() || !request.sample_sets.is_empty();
        // Level 0 fits the whole genome, so coverage compares the full dataset.
        let mut allowlists = SampleSetAllowlists::new(request.dataset_chromosomes, &[], None);
        let global_variants = load_optional_variant_list(request.variants, &mut allowlists)?;

        if !has_sample_set_source {
            return Self::implicit_cohort(request, global_variants, &mut allowlists);
        }

        let configs = resolve_sample_set_configs(request.sample_set_config, request.sample_sets)?;
        if configs.is_empty() {
            return Err(
                "Sample set configuration resolved empty. Supply --sample-set-config or --sample-set."
                    .into(),
            );
        }

        let mut seen_ids = HashSet::with_capacity(configs.len());
        for config in &configs {
            if !seen_ids.insert(config.sample_set_id.clone()) {
                return Err(format!("Duplicate sample_set_id '{}'", config.sample_set_id).into());
            }
        }

        let sample_sets = empiroar_identity::sample_set_config::create_sample_sets_from_configs(
            &configs,
            request.sample_index,
        )?;

        let mut cohorts = Vec::with_capacity(configs.len());
        for (config, sample_set) in configs.into_iter().zip(sample_sets) {
            if sample_set.sample_count() == 0 {
                return Err(format!(
                    "Sample set '{}' resolved to zero samples in the genotype index",
                    sample_set.sample_set_id
                )
                .into());
            }
            let variant_qc = request
                .variant_qc
                .resolve(&sample_set.sample_set_id, config.variant_qc.as_ref());
            variant_qc.validate(&sample_set.sample_set_id)?;
            let resolved = resolve_allowlist(
                variant_qc.variant_list_filter.as_deref(),
                global_variants.as_ref(),
                &sample_set.sample_set_id,
                &mut allowlists,
            )?;
            cohorts.push(WgrCohort {
                sample_set,
                source_path: Some(config.sample_set_ids),
                variant_qc,
                variant_allowlist: resolved.as_ref().map(|list| list.ids.clone()),
                variant_list_filter_source: resolved
                    .as_ref()
                    .and_then(|list| list.filter_source.clone()),
                variant_list_source: resolved.map(|list| list.provenance),
            });
        }

        Ok(Self {
            selection_plan: shared_selection_plan(&cohorts),
            cohorts,
        })
    }

    fn implicit_cohort(
        request: WgrCohortPlanRequest<'_>,
        global_variants: Option<ResolvedAllowlist>,
        allowlists: &mut SampleSetAllowlists<'_>,
    ) -> Result<Self, Box<dyn Error>> {
        let n = request.sample_index.len() as u32;
        let sample_set = SampleSet::all_samples(n, request.sample_set_id.to_string());
        let variant_qc = request.variant_qc.resolve(request.sample_set_id, None);
        variant_qc.validate(request.sample_set_id)?;
        let resolved = resolve_allowlist(
            variant_qc.variant_list_filter.as_deref(),
            global_variants.as_ref(),
            request.sample_set_id,
            allowlists,
        )?;
        let cohort = WgrCohort {
            sample_set,
            source_path: None,
            variant_qc,
            variant_allowlist: resolved.as_ref().map(|list| list.ids.clone()),
            variant_list_filter_source: resolved
                .as_ref()
                .and_then(|list| list.filter_source.clone()),
            variant_list_source: resolved.as_ref().map(|list| list.provenance.clone()),
        };
        let selection_plan = shared_selection_plan(std::slice::from_ref(&cohort));
        Ok(Self {
            cohorts: vec![cohort],
            selection_plan,
        })
    }
}

/// One resolved allowlist: the ids, the QC source marker, and the sidecar entry.
#[derive(Clone)]
struct ResolvedAllowlist {
    ids: empiroar_identity::variant_utils::Allowlist,
    /// Set when this list came from a per-cohort filter rather than `--variants`.
    filter_source: Option<String>,
    provenance: VariantListSourceProvenance,
}

impl ResolvedAllowlist {
    fn new(allowlist: SampleSetAllowlist, filter_source: Option<String>) -> Self {
        Self {
            ids: allowlist.ids,
            filter_source,
            provenance: allowlist.provenance,
        }
    }
}

fn load_optional_variant_list(
    source: Option<&str>,
    allowlists: &mut SampleSetAllowlists<'_>,
) -> Result<Option<ResolvedAllowlist>, Box<dyn Error>> {
    let Some(source) = source.map(str::trim).filter(|s| !s.is_empty()) else {
        return Ok(None);
    };
    // `--variants` is run-wide. A multi-set prune root must name its partitions
    // and fail here, the same way `pca` refuses an ambiguous root.
    let allowlist = allowlists.load(source, &SampleSetBinding::Cohort, "--variants")?;
    Ok(Some(ResolvedAllowlist::new(allowlist, None)))
}

fn resolve_allowlist(
    per_set_source: Option<&str>,
    global_variants: Option<&ResolvedAllowlist>,
    sample_set_id: &str,
    allowlists: &mut SampleSetAllowlists<'_>,
) -> Result<Option<ResolvedAllowlist>, Box<dyn Error>> {
    if let Some(source) = per_set_source {
        let allowlist = allowlists.load(
            source,
            &SampleSetBinding::SampleSet(sample_set_id.to_string()),
            "--variant-list-override",
        )?;
        let marker = variant_list_filter_source_marker(source)?;
        return Ok(Some(ResolvedAllowlist::new(allowlist, Some(marker))));
    }
    let Some(global) = global_variants else {
        return Ok(None);
    };
    let mut applied = global.clone();
    applied.provenance = applied
        .provenance
        .for_analysis_sample_set(sample_set_id.to_string());
    Ok(Some(applied))
}

/// Variant ids go on the shared plan only when every cohort would apply the
/// same allowlist, so row-group pruning cannot hide a variant from a cohort
/// that still needs it.
///
/// Chromosomes stay off this plan. `--target-chromosomes` selects which LOCO
/// partitions to emit after a whole-genome Level 0 fit. Putting them here
/// would drop those chromosomes from the ridge, and the omitted partitions
/// would then be the full-model prediction.
///
/// Equality is contents, not pointer identity: two files with the same ids
/// still share one plan. The plan receives the first cohort's `Allowlist`,
/// which is the same `Arc` when the resolver already shared it. Differing
/// lists stay off the plan. A per-sample-set list replaces the global list;
/// the two are not intersected.
fn shared_selection_plan(cohorts: &[WgrCohort]) -> VariantSelectionPlan {
    let Some(first) = cohorts
        .first()
        .and_then(|cohort| cohort.variant_allowlist.as_ref())
    else {
        return VariantSelectionPlan::new(None, Vec::new(), None);
    };
    let all_same = cohorts.iter().all(|cohort| {
        cohort
            .variant_allowlist
            .as_ref()
            .is_some_and(|ids| ids == first)
    });
    if !all_same {
        return VariantSelectionPlan::new(None, Vec::new(), None);
    }
    VariantSelectionPlan::with_allowlist(None, Vec::new(), first.clone())
}

/// Per-cohort variant filter attached to one `DefaultWgrRunner`.
///
/// Holds the resolved thresholds, the master-index sample set, and the
/// allowlist. It does not know phenotypes or LOCO. Screening is `&self` so
/// blocks can be screened in parallel; each block yields a [`VariantScreen`]
/// tally that merges associatively.
#[derive(Debug)]
pub struct CohortVariantFilter {
    thresholds: SampleSetVariantQcConfig,
    sample_set: SampleSet,
    allowlist: Option<Allowlist>,
}

impl CohortVariantFilter {
    pub fn from_cohort(cohort: &WgrCohort) -> Self {
        Self {
            thresholds: cohort.variant_qc.clone(),
            sample_set: cohort.sample_set.clone(),
            allowlist: cohort.variant_allowlist.clone(),
        }
    }

    /// Screen one decoded block. Rows outside the allowlist are skipped
    /// without being counted: a row-filter pushdown may already have dropped
    /// some of them, so [`VariantScreen::finish`] derives the allowlist
    /// rejection count from the panel size instead.
    pub fn screen(
        &self,
        ctx: VariantQcGenotypeContext,
        variants: &[ETXRoaringGenotype],
        scratch: &mut ETXRoaringGenotype,
    ) -> VariantScreen {
        let mut screen = VariantScreen::default();
        for variant in variants {
            if self
                .allowlist
                .as_ref()
                .is_some_and(|ids| !ids.contains(&variant.variant_id))
            {
                continue;
            }
            let (passes, contribution) = SampleSetVariantQcFilter::evaluate(
                ctx,
                &self.thresholds,
                &self.sample_set,
                variant,
                scratch,
            );
            screen.stats.merge(&contribution);
            if passes {
                screen.kept.push(variant.variant_id.clone());
            }
        }
        screen
    }

    fn has_allowlist(&self) -> bool {
        self.allowlist.is_some()
    }

    /// Whether this filter's allowlist still contains `variant_id`.
    ///
    /// A filter with no allowlist admits every id. Thresholds are not this
    /// check: those are [`Self::screen`]. The Level 0 monomorphic scan uses
    /// this so a constant site outside the user's list is not recorded as a
    /// drop from that list.
    pub fn admits_variant_id(&self, variant_id: &str) -> bool {
        self.allowlist
            .as_ref()
            .is_none_or(|ids| ids.contains(variant_id))
    }
}

/// Partial result of screening some blocks with a [`CohortVariantFilter`].
#[derive(Debug, Default)]
pub struct VariantScreen {
    kept: Vec<String>,
    stats: VariantQcFilterStats,
}

impl VariantScreen {
    pub fn merge(mut self, mut other: Self) -> Self {
        self.kept.append(&mut other.kept);
        self.stats.merge(&other.stats);
        self
    }

    /// Close the tally against the number of variants in the panel.
    ///
    /// Every allowlisted variant is decoded exactly once (row-filter pushdown
    /// only ever drops non-allowlisted rows), so with an allowlist the
    /// variants that never reached threshold evaluation are exactly the
    /// allowlist rejections, and `total_input` becomes the panel size. In both
    /// cases `total_input = passed + threshold rejections + rejected_by_allowlist`.
    pub fn finish(
        self,
        filter: &CohortVariantFilter,
        panel_variant_count: u64,
    ) -> Result<ScreenedVariants, String> {
        let mut stats = self.stats;
        let rejected_by_allowlist = if filter.has_allowlist() {
            let evaluated = stats.total_input;
            let rejected = panel_variant_count.checked_sub(evaluated).ok_or_else(|| {
                format!(
                    "Variant screening evaluated {evaluated} variants but the panel has \
                     {panel_variant_count}"
                )
            })?;
            stats.total_input = panel_variant_count;
            rejected
        } else {
            0
        };
        let kept_ids: HashSet<String> = self.kept.into_iter().collect();
        Ok(ScreenedVariants {
            kept_ids,
            stats: WgrVariantQcFilterStatsMetadata::from_stats(&stats, rejected_by_allowlist),
        })
    }
}

/// Variants a cohort keeps for Level 0, plus the counters recorded in run
/// metadata.
#[derive(Debug)]
pub struct ScreenedVariants {
    pub kept_ids: HashSet<String>,
    pub stats: WgrVariantQcFilterStatsMetadata,
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_identity::sample_set_config::SampleSetVariantQcConfig;
    use std::io::Write;

    fn index(ids: &[&str]) -> SampleIndex {
        SampleIndex::from_owned(ids.iter().map(|id| (*id).to_string()).collect())
    }

    fn write_ids(dir: &std::path::Path, name: &str, ids: &[&str]) -> String {
        let path = dir.join(name);
        let mut file = std::fs::File::create(&path).unwrap();
        for id in ids {
            writeln!(file, "{id}").unwrap();
        }
        path.to_str().unwrap().to_string()
    }

    fn request<'a>(
        sample_index: &'a SampleIndex,
        sample_set_config: Option<&'a str>,
        sample_sets: &'a [String],
        variant_qc: &'a VariantQcCliPolicy,
        variants: Option<&'a str>,
    ) -> WgrCohortPlanRequest<'a> {
        WgrCohortPlanRequest {
            sample_set_id: "all_samples",
            sample_set_config,
            sample_sets,
            variant_qc,
            variants,
            dataset_chromosomes: &[],
            sample_index,
        }
    }

    #[test]
    fn no_config_is_one_implicit_all_samples_cohort() {
        let sample_index = index(&["s0", "s1", "s2"]);
        let policy = VariantQcCliPolicy::default();
        let plan =
            WgrCohortPlan::resolve(request(&sample_index, None, &[], &policy, None)).unwrap();

        assert_eq!(plan.cohorts.len(), 1);
        assert_eq!(plan.cohorts[0].sample_set_id(), "all_samples");
        assert_eq!(plan.cohorts[0].sample_set.sample_count(), 3);
        assert!(plan.cohorts[0].source_path.is_none());
        assert!(plan.cohorts[0].variant_qc.is_empty());
        assert!(plan.cohorts[0].variant_allowlist.is_none());
        assert!(!plan.selection_plan.has_any_filter());
        assert!((0..3).all(|i| plan.cohorts[0].sample_set.contains(i)));
    }

    #[test]
    fn two_sample_set_entries_keep_ids_and_drop_unknowns() {
        let sample_index = index(&["s0", "s1", "s2", "s3"]);
        let dir = tempfile::tempdir().unwrap();
        let eur = write_ids(dir.path(), "eur.txt", &["s0", "missing", "s1"]);
        let afr = write_ids(dir.path(), "afr.txt", &["s2", "s3", "also-missing"]);
        let overrides = vec![format!("EUR={eur}"), format!("AFR={afr}")];
        let policy = VariantQcCliPolicy::default();
        let plan = WgrCohortPlan::resolve(request(&sample_index, None, &overrides, &policy, None))
            .unwrap();

        assert_eq!(plan.cohorts.len(), 2);
        assert_eq!(plan.cohorts[0].sample_set_id(), "EUR");
        assert_eq!(plan.cohorts[1].sample_set_id(), "AFR");
        assert!(plan.cohorts[0].sample_set.contains(0));
        assert!(plan.cohorts[0].sample_set.contains(1));
        assert!(!plan.cohorts[0].sample_set.contains(2));
        assert_eq!(plan.cohorts[0].sample_set.sample_count(), 2);
        assert_eq!(plan.cohorts[1].sample_set.sample_count(), 2);
        assert_eq!(plan.cohorts[0].source_path.as_deref(), Some(eur.as_str()));
    }

    #[test]
    fn duplicate_sample_set_id_is_an_error() {
        let sample_index = index(&["s0", "s1"]);
        let dir = tempfile::tempdir().unwrap();
        let a = write_ids(dir.path(), "a.txt", &["s0"]);
        let b = write_ids(dir.path(), "b.txt", &["s1"]);
        let jsonl = dir.path().join("sets.jsonl");
        std::fs::write(
            &jsonl,
            format!(
                "{}\n{}\n",
                serde_json::json!({"sample_set_id": "EUR", "sample_set_ids": a}),
                serde_json::json!({"sample_set_id": "EUR", "sample_set_ids": b}),
            ),
        )
        .unwrap();
        let policy = VariantQcCliPolicy::default();
        let err =
            WgrCohortPlan::resolve(request(&sample_index, jsonl.to_str(), &[], &policy, None))
                .unwrap_err();
        assert!(err.to_string().contains("Duplicate sample_set_id"), "{err}");
    }

    #[test]
    fn empty_config_file_is_an_error() {
        let sample_index = index(&["s0"]);
        let dir = tempfile::tempdir().unwrap();
        let jsonl = dir.path().join("empty.jsonl");
        std::fs::write(&jsonl, "# nothing\n").unwrap();
        let policy = VariantQcCliPolicy::default();
        let err =
            WgrCohortPlan::resolve(request(&sample_index, jsonl.to_str(), &[], &policy, None))
                .unwrap_err();
        let msg = err.to_string();
        assert!(
            msg.contains("No valid sample set") || msg.contains("resolved empty"),
            "{msg}"
        );
    }

    #[test]
    fn cli_override_replaces_jsonl_min_mac_for_one_set_only() {
        let sample_index = index(&["s0", "s1"]);
        let dir = tempfile::tempdir().unwrap();
        let eur = write_ids(dir.path(), "eur.txt", &["s0"]);
        let afr = write_ids(dir.path(), "afr.txt", &["s1"]);
        let jsonl = dir.path().join("sets.jsonl");
        std::fs::write(
            &jsonl,
            format!(
                "{}\n{}\n",
                serde_json::json!({
                    "sample_set_id": "EUR",
                    "sample_set_ids": eur,
                    "variant_qc": {"min_mac": 5}
                }),
                serde_json::json!({
                    "sample_set_id": "AFR",
                    "sample_set_ids": afr,
                    "variant_qc": {"min_mac": 5}
                }),
            ),
        )
        .unwrap();
        let mut eur_override = SampleSetVariantQcConfig::default();
        eur_override.min_mac = Some(20);
        let mut policy = VariantQcCliPolicy::default();
        policy
            .sample_set_overrides
            .insert("EUR".to_string(), eur_override);
        let plan =
            WgrCohortPlan::resolve(request(&sample_index, jsonl.to_str(), &[], &policy, None))
                .unwrap();

        assert_eq!(plan.cohorts[0].variant_qc.min_mac, Some(20));
        assert_eq!(plan.cohorts[1].variant_qc.min_mac, Some(5));
    }

    #[test]
    fn shared_allowlist_lands_on_the_selection_plan() {
        let sample_index = index(&["s0", "s1"]);
        let dir = tempfile::tempdir().unwrap();
        let eur = write_ids(dir.path(), "eur.txt", &["s0"]);
        let afr = write_ids(dir.path(), "afr.txt", &["s1"]);
        let variants = dir.path().join("variants.txt");
        std::fs::write(&variants, "chr1:10:A:T\nchr1:20:G:C\n").unwrap();
        let overrides = vec![format!("EUR={eur}"), format!("AFR={afr}")];
        let policy = VariantQcCliPolicy::default();
        let variant_path = variants.to_str().unwrap();
        let plan = WgrCohortPlan::resolve(request(
            &sample_index,
            None,
            &overrides,
            &policy,
            Some(variant_path),
        ))
        .unwrap();

        assert!(plan.cohorts.iter().all(|c| c.variant_allowlist.is_some()));
        let eur = plan.cohorts[0].variant_allowlist.as_ref().unwrap();
        let afr = plan.cohorts[1].variant_allowlist.as_ref().unwrap();
        assert!(eur.ptr_eq(afr));
        let shared = plan
            .selection_plan
            .allowlist()
            .expect("one shared allowlist");
        assert!(shared.ptr_eq(eur));
        assert!(shared.contains("chr1:10:A:T"));
        assert!(shared.contains("chr1:20:G:C"));
        // Chromosomes select LOCO partitions; they must not prune Level 0.
        assert!(plan.selection_plan.chromosome_filter().is_none());
    }

    #[test]
    fn per_cohort_allowlist_override_stays_off_the_shared_plan() {
        let sample_index = index(&["s0", "s1"]);
        let dir = tempfile::tempdir().unwrap();
        let eur = write_ids(dir.path(), "eur.txt", &["s0"]);
        let afr = write_ids(dir.path(), "afr.txt", &["s1"]);
        let eur_vars = dir.path().join("eur_vars.txt");
        std::fs::write(&eur_vars, "chr1:10:A:T\n").unwrap();
        let jsonl = dir.path().join("sets.jsonl");
        std::fs::write(
            &jsonl,
            format!(
                "{}\n{}\n",
                serde_json::json!({
                    "sample_set_id": "EUR",
                    "sample_set_ids": eur,
                    "variant_qc": {"variant_list_filter": eur_vars.to_str().unwrap()}
                }),
                serde_json::json!({
                    "sample_set_id": "AFR",
                    "sample_set_ids": afr
                }),
            ),
        )
        .unwrap();
        let policy = VariantQcCliPolicy::default();
        let plan =
            WgrCohortPlan::resolve(request(&sample_index, jsonl.to_str(), &[], &policy, None))
                .unwrap();

        assert!(plan.selection_plan.allowlist().is_none());
        assert!(plan.cohorts[0].variant_allowlist.is_some());
        assert!(plan.cohorts[1].variant_allowlist.is_none());
    }

    /// Two files are two loads, so the allowlists are distinct `Arc`s even
    /// when the ids match. Sharing must follow the ids, or a regression that
    /// keeps only `Arc::ptr_eq` drops a shared list off the plan.
    #[test]
    fn equal_allowlists_loaded_apart_land_on_the_selection_plan() {
        let sample_index = index(&["s0", "s1"]);
        let dir = tempfile::tempdir().unwrap();
        let eur = write_ids(dir.path(), "eur.txt", &["s0"]);
        let afr = write_ids(dir.path(), "afr.txt", &["s1"]);
        let eur_vars = write_ids(dir.path(), "eur_vars.txt", &["chr1:10:A:T", "chr1:20:G:C"]);
        let afr_vars = write_ids(dir.path(), "afr_vars.txt", &["chr1:20:G:C", "chr1:10:A:T"]);
        let jsonl = dir.path().join("sets.jsonl");
        std::fs::write(
            &jsonl,
            format!(
                "{}\n{}\n",
                serde_json::json!({
                    "sample_set_id": "EUR",
                    "sample_set_ids": eur,
                    "variant_qc": {"variant_list_filter": eur_vars}
                }),
                serde_json::json!({
                    "sample_set_id": "AFR",
                    "sample_set_ids": afr,
                    "variant_qc": {"variant_list_filter": afr_vars}
                }),
            ),
        )
        .unwrap();
        let policy = VariantQcCliPolicy::default();
        let plan =
            WgrCohortPlan::resolve(request(&sample_index, jsonl.to_str(), &[], &policy, None))
                .unwrap();

        let eur_ids = plan.cohorts[0].variant_allowlist.as_ref().unwrap();
        let afr_ids = plan.cohorts[1].variant_allowlist.as_ref().unwrap();
        assert!(
            !eur_ids.ptr_eq(afr_ids),
            "two files are two loads, so the Arcs must differ"
        );
        assert!(eur_ids.contents_eq(afr_ids));
        let shared = plan
            .selection_plan
            .allowlist()
            .expect("equal lists are one selection set");
        assert!(shared.contents_eq(eur_ids));
        assert!(shared.contents_eq(afr_ids));
        assert!(
            shared.ptr_eq(eur_ids),
            "the shared plan keeps the first cohort's Arc"
        );
    }

    #[test]
    fn equal_length_allowlists_that_differ_by_one_id_stay_off_the_plan() {
        let sample_index = index(&["s0", "s1"]);
        let dir = tempfile::tempdir().unwrap();
        let eur = write_ids(dir.path(), "eur.txt", &["s0"]);
        let afr = write_ids(dir.path(), "afr.txt", &["s1"]);
        let eur_vars = write_ids(dir.path(), "eur_vars.txt", &["chr1:10:A:T", "chr1:20:G:C"]);
        let afr_vars = write_ids(dir.path(), "afr_vars.txt", &["chr1:10:A:T", "chr1:30:C:G"]);
        let jsonl = dir.path().join("sets.jsonl");
        std::fs::write(
            &jsonl,
            format!(
                "{}\n{}\n",
                serde_json::json!({
                    "sample_set_id": "EUR",
                    "sample_set_ids": eur,
                    "variant_qc": {"variant_list_filter": eur_vars}
                }),
                serde_json::json!({
                    "sample_set_id": "AFR",
                    "sample_set_ids": afr,
                    "variant_qc": {"variant_list_filter": afr_vars}
                }),
            ),
        )
        .unwrap();
        let policy = VariantQcCliPolicy::default();
        let plan =
            WgrCohortPlan::resolve(request(&sample_index, jsonl.to_str(), &[], &policy, None))
                .unwrap();

        assert!(plan.selection_plan.allowlist().is_none());
        assert_eq!(plan.cohorts[0].variant_allowlist.as_ref().unwrap().len(), 2);
        assert_eq!(plan.cohorts[1].variant_allowlist.as_ref().unwrap().len(), 2);
    }

    /// A per-sample-set list replaces `--variants`. The two lists are not
    /// intersected, and the shared plan stays empty when only one cohort
    /// overrides.
    #[test]
    fn per_sample_set_list_replaces_global_without_intersection() {
        let sample_index = index(&["s0", "s1"]);
        let dir = tempfile::tempdir().unwrap();
        let eur = write_ids(dir.path(), "eur.txt", &["s0"]);
        let afr = write_ids(dir.path(), "afr.txt", &["s1"]);
        let global = write_ids(
            dir.path(),
            "global.txt",
            &["chr1:10:A:T", "chr1:20:G:C", "chr1:30:C:G"],
        );
        let eur_vars = write_ids(dir.path(), "eur_vars.txt", &["chr1:40:T:A"]);
        let jsonl = dir.path().join("sets.jsonl");
        std::fs::write(
            &jsonl,
            format!(
                "{}\n{}\n",
                serde_json::json!({
                    "sample_set_id": "EUR",
                    "sample_set_ids": eur,
                    "variant_qc": {"variant_list_filter": eur_vars}
                }),
                serde_json::json!({
                    "sample_set_id": "AFR",
                    "sample_set_ids": afr
                }),
            ),
        )
        .unwrap();
        let policy = VariantQcCliPolicy::default();
        let plan = WgrCohortPlan::resolve(request(
            &sample_index,
            jsonl.to_str(),
            &[],
            &policy,
            Some(global.as_str()),
        ))
        .unwrap();

        let eur_ids = plan.cohorts[0].variant_allowlist.as_ref().unwrap();
        let afr_ids = plan.cohorts[1].variant_allowlist.as_ref().unwrap();
        assert_eq!(eur_ids.len(), 1);
        assert!(eur_ids.contains("chr1:40:T:A"));
        assert!(!eur_ids.contains("chr1:10:A:T"));
        assert_eq!(afr_ids.len(), 3);
        assert!(afr_ids.contains("chr1:10:A:T"));
        assert!(plan.selection_plan.allowlist().is_none());
        assert!(plan.selection_plan.chromosome_filter().is_none());
    }

    fn genotype(id: &str, hets: &[u32]) -> ETXRoaringGenotype {
        let mut genotype = ETXRoaringGenotype::new(id.to_string());
        for &i in hets {
            genotype.hets.add(i);
        }
        genotype
    }

    fn loaded_allowlist(ids: &[&str]) -> Allowlist {
        let dir = tempfile::tempdir().expect("temp dir");
        let path = write_ids(dir.path(), "allowlist.txt", ids);
        let mut loaded = SampleSetAllowlists::new(&[], &[], None);
        loaded
            .load(&path, &SampleSetBinding::Cohort, "--variants")
            .expect("allowlist")
            .ids
    }

    fn screening_filter(min_mac: Option<u32>, allowlist: Option<&[&str]>) -> CohortVariantFilter {
        let allowlist = allowlist.map(loaded_allowlist);
        CohortVariantFilter {
            thresholds: SampleSetVariantQcConfig {
                min_mac,
                ..SampleSetVariantQcConfig::default()
            },
            sample_set: SampleSet::all_samples(4, "S".to_string()),
            allowlist,
        }
    }

    #[test]
    fn allowlist_rejections_come_from_panel_size_not_decoded_rows() {
        // Pushdown already dropped v3 and v4; v2 was decoded but is not allowlisted.
        let filter = screening_filter(Some(2), Some(&["v0", "v1"]));
        let ctx = VariantQcGenotypeContext::standard(4);
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let decoded = [
            genotype("v0", &[0, 1]),
            genotype("v1", &[0]),
            genotype("v2", &[0, 1]),
        ];

        let screened = filter
            .screen(ctx, &decoded, &mut scratch)
            .finish(&filter, 5)
            .unwrap();

        assert_eq!(screened.kept_ids, HashSet::from(["v0".to_string()]));
        assert_eq!(screened.stats.total_input, 5);
        assert_eq!(screened.stats.passed, 1);
        assert_eq!(screened.stats.rejected_by_min_mac, 1);
        assert_eq!(screened.stats.rejected_by_allowlist, 3);
    }

    #[test]
    fn merged_block_screens_equal_one_screen() {
        let filter = screening_filter(Some(2), None);
        let ctx = VariantQcGenotypeContext::standard(4);
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let variants = [
            genotype("a", &[0, 1]),
            genotype("b", &[0]),
            genotype("c", &[1, 2]),
        ];

        let whole = filter
            .screen(ctx, &variants, &mut scratch)
            .finish(&filter, 3)
            .unwrap();
        let split = filter
            .screen(ctx, &variants[..1], &mut scratch)
            .merge(filter.screen(ctx, &variants[1..], &mut scratch))
            .finish(&filter, 3)
            .unwrap();

        assert_eq!(whole.kept_ids, split.kept_ids);
        assert_eq!(whole.stats, split.stats);
        assert_eq!(whole.stats.total_input, 3);
        assert_eq!(whole.stats.rejected_by_allowlist, 0);
    }

    #[test]
    fn allowlist_screen_rejects_more_evaluations_than_panel_rows() {
        let filter = screening_filter(None, Some(&["a", "b"]));
        let ctx = VariantQcGenotypeContext::standard(4);
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let variants = [genotype("a", &[0]), genotype("b", &[0])];

        let err = filter
            .screen(ctx, &variants, &mut scratch)
            .finish(&filter, 1)
            .unwrap_err();
        assert!(err.contains("panel has 1"), "{err}");
    }
}
