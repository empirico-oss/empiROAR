//! CLI surface → layout-optimization spec resolution.
//!
//! Maps the `convert` CLI surface (`--optimize-layout`,
//! `--sample-set-config`/`--sample-set`,
//! `--covariate-data`) into a single typed enum that the convert
//! orchestrator matches on. This is the only place that knows how the
//! flags interact; downstream code only sees the resolved variant.

use std::collections::{HashMap, HashSet};
use std::error::Error;

use log::{info, warn};
use polars::prelude::DataType;

use crate::optimize_layout::ordering_strategy::CovariateView;
use crate::optimize_layout::{
    HilbertCurveStrategy, OrderingStrategy, SamplePermutation, SingleCovariateStrategy,
};
use empiroar_identity::sample_set_config::{
    read_sample_ids_from_file, resolve_sample_set_configs, MultiAncestrySampleSetConfig,
};
use empiroar_identity::sample_utils::SampleIndex;
use empiroar_repos::covariate_repo::{CovariateRepository, ParquetCovariateRepository};

/// Domain request for layout optimization resolution (CLI-free).
#[derive(Debug, Clone)]
pub struct LayoutOptimizationRequest {
    pub optimize_layout: bool,
    pub sample_set_config: Option<String>,
    pub sample_set: Vec<String>,
    pub covariate_data: Option<String>,
    pub similarity_covariates: String,
    pub sample_id_column: String,
    pub ordering_strategy: String,
}

impl LayoutOptimizationRequest {
    /// Whether the request names anything to order by: layout is on and a
    /// sample-set config, a sample set, or covariate data is given.
    ///
    /// The part of [`LayoutOptimization::resolve`] that needs no file read, for
    /// checks that must not open one. `resolve` can still find nothing to order
    /// in what is named (an empty sample-set config) and return `NoOp`.
    pub fn names_layout_inputs(&self) -> bool {
        self.optimize_layout
            && (self.sample_set_config.is_some()
                || !self.sample_set.is_empty()
                || self.covariate_data.is_some())
    }
}

/// Warning emitted to the log when `--optimize-layout` is on (the default)
/// but neither `--sample-set-config`/`--sample-set` nor `--covariate-data`
/// was supplied. The decorator is skipped; the output preserves source
/// order. Pass `--optimize-layout=false` to silence the warning when the
/// no-op behavior is intentional.
pub const NO_INPUTS_WARNING: &str = "convert: --optimize-layout is on by default but neither --sample-set-config nor --covariate-data was provided; writing unoptimized layout. Pass --optimize-layout=false to silence.";

/// Resolved outcome of the layout-optimization CLI surface.
#[derive(Debug)]
pub enum LayoutOptimization {
    /// User set `--optimize-layout=false`. Decorator is not constructed;
    /// the source flows directly into the parquet adapter.
    Disabled,
    /// `--optimize-layout` is on but neither sample-set nor covariate
    /// inputs were supplied. The decorator is also skipped, and a single
    /// `warn!` line is emitted at the convert entry point to make the
    /// no-op visible to operators.
    NoOp { reason: String },
    /// Optimization is active. Carries the parameters needed to build a
    /// `SamplePermutation` against the dataset's master sample list.
    Active(LayoutOptimizationSpec),
}

/// Parameters needed to build a `SamplePermutation` for an active
/// optimization. Constructed once by `LayoutOptimization::resolve`,
/// consumed by `build_permutation` once the master sample list is known.
pub struct LayoutOptimizationSpec {
    /// Primary blocks. May be empty when only covariate-similarity ordering
    /// is requested (covariate-only mode); in that case `build_permutation`
    /// treats the whole master list as a single block.
    pub groups: Vec<MultiAncestrySampleSetConfig>,
    /// Within-group ordering strategy.
    pub strategy: Box<dyn OrderingStrategy>,
    /// Path to the covariate parquet dataset, or `None` when ordering by
    /// `groups` alone (identity within each block).
    pub covariate_data: Option<String>,
    /// Name of the sample-ID column in `covariate_data`. Required for
    /// alignment when `covariate_data` is `Some`.
    pub sample_id_column: String,
    /// Names of covariates the strategy consults. Only honored when
    /// `covariate_data` is `Some`.
    pub similarity_covariates: Vec<String>,
}

impl std::fmt::Debug for LayoutOptimizationSpec {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LayoutOptimizationSpec")
            .field("groups", &self.groups.len())
            .field("strategy", &self.strategy.name())
            .field("covariate_data", &self.covariate_data)
            .field("similarity_covariates", &self.similarity_covariates)
            .finish()
    }
}

impl LayoutOptimization {
    /// Map a layout optimization request to a resolved outcome.
    ///
    /// The sample-set config read here and the sample-file reads the
    /// active spec later makes all consume the process's accepted storage
    /// policy; nothing in this resolution selects or installs one.
    pub fn resolve(request: &LayoutOptimizationRequest) -> Result<Self, Box<dyn Error>> {
        if !request.optimize_layout {
            return Ok(Self::Disabled);
        }
        if !request.names_layout_inputs() {
            return Ok(Self::NoOp {
                reason: NO_INPUTS_WARNING.to_string(),
            });
        }

        let groups =
            resolve_sample_set_configs(request.sample_set_config.as_deref(), &request.sample_set)?;
        let has_covariates = request.covariate_data.is_some();

        if groups.is_empty() && !has_covariates {
            return Ok(Self::NoOp {
                reason: NO_INPUTS_WARNING.to_string(),
            });
        }

        let similarity_covariates: Vec<String> = request
            .similarity_covariates
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        let strategy = build_strategy(&request.ordering_strategy, &similarity_covariates)?;

        Ok(Self::Active(LayoutOptimizationSpec {
            groups,
            strategy,
            covariate_data: request.covariate_data.clone(),
            sample_id_column: request.sample_id_column.clone(),
            similarity_covariates,
        }))
    }
}

impl LayoutOptimizationSpec {
    /// Build a `SamplePermutation` against the dataset's master sample list.
    /// Loads the covariate view lazily (only when `covariate_data` is set
    /// and a strategy actually needs it).
    pub fn build_permutation(
        &self,
        master_sample_ids: &[String],
    ) -> Result<SamplePermutation, Box<dyn Error>> {
        let master = SampleIndex::from_borrowed(master_sample_ids);

        let group_assignments = if self.groups.is_empty() {
            vec![master_sample_ids.to_vec()]
        } else {
            partition_by_groups(&self.groups, master_sample_ids)?
        };

        let covariate_view = match &self.covariate_data {
            Some(path) => Some(load_covariate_view(
                path,
                master_sample_ids,
                &self.similarity_covariates,
                &self.sample_id_column,
            )?),
            None => None,
        };

        let master_pos: HashMap<&str, usize> = master_sample_ids
            .iter()
            .enumerate()
            .map(|(i, id)| (id.as_str(), i))
            .collect();

        let mut ordered_groups: Vec<Vec<String>> = Vec::with_capacity(group_assignments.len());
        for group in group_assignments {
            let ordered = match &covariate_view {
                Some(view) => {
                    let group_view = subset_covariate_view(view, &group, &master_pos);
                    self.strategy.order_within_group(&group, &group_view)?
                }
                None => group,
            };
            ordered_groups.push(ordered);
        }

        SamplePermutation::from_groups(ordered_groups, &master).map_err(|e| Box::new(e) as _)
    }
}

fn build_strategy(
    name: &str,
    similarity_covariates: &[String],
) -> Result<Box<dyn OrderingStrategy>, Box<dyn Error>> {
    let lower = name.trim().to_lowercase();
    if lower == "hilbert" {
        Ok(Box::new(HilbertCurveStrategy::new(
            similarity_covariates.to_vec(),
            16,
        )))
    } else if let Some(rest) = lower.strip_prefix("single:") {
        Ok(Box::new(SingleCovariateStrategy::new(
            rest.to_string(),
            true,
        )))
    } else if lower == "single" {
        let cov = similarity_covariates
            .first()
            .cloned()
            .unwrap_or_else(|| "PC1".to_string());
        Ok(Box::new(SingleCovariateStrategy::new(cov, true)))
    } else {
        Err(
            format!("Unknown ordering strategy '{name}'. Supported: hilbert, single, single:NAME")
                .into(),
        )
    }
}

trait PrimaryOwnerAssigner {
    fn assign_owners(
        &self,
        memberships: &HashMap<String, Vec<usize>>,
        overlap_counts: &[Vec<u32>],
        set_sizes: &[usize],
    ) -> HashMap<String, usize>;
}

#[derive(Debug, Default, Clone, Copy)]
struct ObjectivePrimaryOwnerAssigner;

impl PrimaryOwnerAssigner for ObjectivePrimaryOwnerAssigner {
    fn assign_owners(
        &self,
        memberships: &HashMap<String, Vec<usize>>,
        overlap_counts: &[Vec<u32>],
        set_sizes: &[usize],
    ) -> HashMap<String, usize> {
        let mut owners = HashMap::with_capacity(memberships.len());
        let mut sample_ids: Vec<&String> = memberships.keys().collect();
        sample_ids.sort_unstable();
        for sample_id in sample_ids {
            let membership = memberships
                .get(sample_id)
                .expect("sample_id came from memberships keys");
            let owner = if membership.len() == 1 {
                membership[0]
            } else {
                // Rank owners by global overlap affinity to the sample's other memberships.
                // Tie-break deterministically by larger set size then config order (lower index).
                let mut best_owner = membership[0];
                let mut best_affinity = 0_u64;
                let mut best_size = *set_sizes.get(best_owner).unwrap_or(&0);
                for &candidate in membership {
                    let affinity = membership
                        .iter()
                        .filter(|&&other| other != candidate)
                        .map(|&other| overlap_counts[candidate][other] as u64)
                        .sum::<u64>();
                    let size = *set_sizes.get(candidate).unwrap_or(&0);
                    let better = affinity > best_affinity
                        || (affinity == best_affinity && size > best_size)
                        || (affinity == best_affinity
                            && size == best_size
                            && candidate < best_owner);
                    if better {
                        best_owner = candidate;
                        best_affinity = affinity;
                        best_size = size;
                    }
                }
                best_owner
            };
            owners.insert(sample_id.clone(), owner);
        }
        owners
    }
}

fn compute_overlap_counts(
    memberships: &HashMap<String, Vec<usize>>,
    n_sets: usize,
) -> (Vec<Vec<u32>>, usize) {
    let mut overlap_counts = vec![vec![0_u32; n_sets]; n_sets];
    let mut overlap_sample_count = 0_usize;
    for sets in memberships.values() {
        if sets.len() > 1 {
            overlap_sample_count += 1;
        }
        for i in 0..sets.len() {
            for j in (i + 1)..sets.len() {
                let a = sets[i];
                let b = sets[j];
                overlap_counts[a][b] += 1;
                overlap_counts[b][a] += 1;
            }
        }
    }
    (overlap_counts, overlap_sample_count)
}

fn reorder_group_indices_by_overlap(overlap_counts: &[Vec<u32>]) -> (Vec<usize>, u64) {
    let n = overlap_counts.len();
    if n <= 1 {
        return ((0..n).collect(), 0);
    }
    let total_overlap: Vec<u64> = (0..n)
        .map(|i| overlap_counts[i].iter().map(|&x| x as u64).sum::<u64>())
        .collect();
    let mut used = vec![false; n];
    let mut order = Vec::with_capacity(n);

    let mut start = 0usize;
    for i in 1..n {
        let better = total_overlap[i] > total_overlap[start]
            || (total_overlap[i] == total_overlap[start] && i < start);
        if better {
            start = i;
        }
    }
    used[start] = true;
    order.push(start);

    let mut objective_score = 0_u64;
    while order.len() < n {
        let last = *order.last().expect("order is non-empty");
        let mut best: Option<usize> = None;
        for cand in 0..n {
            if used[cand] {
                continue;
            }
            match best {
                None => best = Some(cand),
                Some(cur) => {
                    let last_overlap_cand = overlap_counts[last][cand] as u64;
                    let last_overlap_cur = overlap_counts[last][cur] as u64;
                    let better = last_overlap_cand > last_overlap_cur
                        || (last_overlap_cand == last_overlap_cur
                            && total_overlap[cand] > total_overlap[cur])
                        || (last_overlap_cand == last_overlap_cur
                            && total_overlap[cand] == total_overlap[cur]
                            && cand < cur);
                    if better {
                        best = Some(cand);
                    }
                }
            }
        }
        let next = best.expect("there must be an unused candidate");
        objective_score += overlap_counts[last][next] as u64;
        used[next] = true;
        order.push(next);
    }

    (order, objective_score)
}

/// Partition `master_sample_ids` into `groups` based on each sample-set's
/// member file. Samples may overlap across sample sets; each sample is
/// assigned a single primary owner set by [`ObjectivePrimaryOwnerAssigner`]
/// so the resulting primary groups remain disjoint and can still form a
/// single bijection with the master list. Samples not in any sample set are
/// appended as a trailing "remainder" block. IDs in a sample-set file that
/// do not exist in the master sample list are ignored and counted in a warn
/// log entry for that sample set.
fn partition_by_groups(
    groups: &[MultiAncestrySampleSetConfig],
    master_sample_ids: &[String],
) -> Result<Vec<Vec<String>>, Box<dyn Error>> {
    let master_set: HashSet<&str> = master_sample_ids.iter().map(String::as_str).collect();
    let mut memberships: HashMap<String, Vec<usize>> = HashMap::new();
    let mut set_membership_lists: Vec<Vec<String>> = Vec::with_capacity(groups.len());
    for (set_idx, sample_set) in groups.iter().enumerate() {
        let raw_ids = read_sample_ids_from_file(&sample_set.sample_set_ids)?;
        let mut seen_in_set: HashSet<String> = HashSet::new();
        let mut group_members: Vec<String> = Vec::with_capacity(raw_ids.len());
        let mut missing_from_master = 0usize;
        for id in raw_ids {
            if !master_set.contains(id.as_str()) {
                missing_from_master += 1;
                continue;
            }
            if !seen_in_set.insert(id.clone()) {
                continue;
            }
            memberships.entry(id.clone()).or_default().push(set_idx);
            group_members.push(id);
        }
        if missing_from_master > 0 {
            warn!(
                "Layout: sample set '{}' skipped {} IDs not present in master sample index",
                sample_set.sample_set_id, missing_from_master
            );
        }
        info!(
            "Layout: sample set '{}' contributes {} samples",
            sample_set.sample_set_id,
            group_members.len()
        );
        set_membership_lists.push(group_members);
    }

    let set_sizes: Vec<usize> = set_membership_lists.iter().map(Vec::len).collect();
    let (overlap_counts, overlap_sample_count) = compute_overlap_counts(&memberships, groups.len());
    let owner_assigner = ObjectivePrimaryOwnerAssigner;
    let owners = owner_assigner.assign_owners(&memberships, &overlap_counts, &set_sizes);

    let mut group_lists: Vec<Vec<String>> = Vec::with_capacity(groups.len());
    let mut owned_counts: Vec<usize> = vec![0; groups.len()];
    let mut shared_counts: Vec<usize> = vec![0; groups.len()];
    for (set_idx, members) in set_membership_lists.iter().enumerate() {
        let mut owned = Vec::with_capacity(members.len());
        for id in members {
            let owner = owners
                .get(id)
                .expect("owner must exist for any member in set_membership_lists");
            if *owner == set_idx {
                owned.push(id.clone());
            }
            if memberships.get(id).map_or(0, Vec::len) > 1 {
                shared_counts[set_idx] += 1;
            }
        }
        owned_counts[set_idx] = owned.len();
        group_lists.push(owned);
    }

    let (group_order, objective_score) = reorder_group_indices_by_overlap(&overlap_counts);
    let ordered_group_lists: Vec<Vec<String>> = group_order
        .iter()
        .map(|&idx| group_lists[idx].clone())
        .collect();
    let ordered_group_names: Vec<&str> = group_order
        .iter()
        .map(|&idx| groups[idx].sample_set_id.as_str())
        .collect();

    if overlap_sample_count > 0 {
        info!(
            "Layout: overlap assignment processed {} shared samples across {} sets; global block order {:?} (objective score {})",
            overlap_sample_count,
            groups.len(),
            ordered_group_names,
            objective_score
        );
        for (idx, sample_set) in groups.iter().enumerate() {
            info!(
                "Layout: sample set '{}' owned {} samples ({} shared members in definition)",
                sample_set.sample_set_id, owned_counts[idx], shared_counts[idx]
            );
        }
    }

    let mut remainder: Vec<String> = Vec::new();
    for id in master_sample_ids {
        if !owners.contains_key(id) {
            remainder.push(id.clone());
        }
    }
    let mut out = ordered_group_lists;
    if !remainder.is_empty() {
        warn!(
            "Layout: {} samples are not in any --sample-set; placing them in a trailing 'remainder' block. Add them to a sample-set to control their position.",
            remainder.len()
        );
        out.push(remainder);
    }
    Ok(out)
}

fn load_covariate_view(
    covariate_path: &str,
    master_sample_ids: &[String],
    similarity_covariates: &[String],
    sample_id_column: &str,
) -> Result<CovariateView, Box<dyn Error>> {
    let repo = ParquetCovariateRepository::new_with_covariates(
        covariate_path,
        master_sample_ids.to_vec(),
        Some(sample_id_column.to_string()),
        Some(similarity_covariates.to_vec()),
    );
    let df = repo.get_aligned_covariates(master_sample_ids)?;

    let n_samples = master_sample_ids.len();
    let k = similarity_covariates.len();

    // The aligner drops master samples that don't appear in the covariate
    // file, so `df.height()` may be less than `n_samples`. Each surviving row
    // is scattered back to its position in the master list by *matching its
    // sample-ID value*, not by the aligner's `master_index` column — that
    // column is a compacted `0..df.height()` rank over surviving rows, so
    // using it as a master position silently misassigns covariates whenever
    // any master sample is absent from the covariate file. Missing samples
    // keep their all-NaN rows and are handled by the strategy (which sorts
    // NaN inputs last).
    let id_col = df.column(sample_id_column).map_err(|_| {
        format!("aligned covariate frame is missing its sample-ID column '{sample_id_column}'")
    })?;
    let aligned_sample_ids = empiroar_identity::sample_utils::extract_sample_ids(id_col)
        .map_err(|e| format!("failed to read covariate sample-ID column: {e}"))?;

    let master_pos: HashMap<&str, usize> = master_sample_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();

    let mut columns: Vec<polars::prelude::Series> = Vec::with_capacity(k);
    for name in similarity_covariates {
        let col = df
            .column(name)
            .map_err(|_| format!("covariate '{name}' missing from parquet covariate dataset"))?;
        let casted = col
            .cast(&DataType::Float64)
            .map_err(|e| format!("covariate '{name}' could not be cast to f64: {e}"))?;
        columns.push(casted.as_materialized_series().clone());
    }

    let mut data: Vec<f64> = vec![f64::NAN; n_samples * k];
    for (row, sample_id) in aligned_sample_ids.iter().enumerate() {
        let Some(&master_idx) = master_pos.get(sample_id.as_str()) else {
            continue;
        };
        let base = master_idx * k;
        for (j, series) in columns.iter().enumerate() {
            let val = series
                .f64()
                .ok()
                .and_then(|chunked| chunked.get(row))
                .unwrap_or(f64::NAN);
            data[base + j] = val;
        }
    }
    Ok(CovariateView::new(similarity_covariates.to_vec(), data))
}

fn subset_covariate_view(
    master_view: &CovariateView,
    group: &[String],
    master_pos: &HashMap<&str, usize>,
) -> CovariateView {
    let k = master_view.n_covariates();
    let mut data = Vec::with_capacity(group.len() * k);
    for id in group {
        if let Some(&pos) = master_pos.get(id.as_str()) {
            data.extend_from_slice(master_view.row(pos));
        } else {
            data.extend(std::iter::repeat_n(f64::NAN, k));
        }
    }
    CovariateView::new(master_view.covariate_names.clone(), data)
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::time::{SystemTime, UNIX_EPOCH};

    fn base_request() -> LayoutOptimizationRequest {
        LayoutOptimizationRequest {
            optimize_layout: true,
            sample_set_config: None,
            sample_set: Vec::new(),
            covariate_data: None,
            similarity_covariates: "PC1,PC2".into(),
            sample_id_column: "person_id".into(),
            ordering_strategy: "hilbert".into(),
        }
    }

    #[test]
    fn resolve_disabled_when_optimize_layout_false() {
        let mut request = base_request();
        request.optimize_layout = false;
        match LayoutOptimization::resolve(&request).unwrap() {
            LayoutOptimization::Disabled => {}
            _ => panic!("expected Disabled"),
        }
    }

    #[test]
    fn resolve_noop_with_warning_when_no_inputs() {
        let request = base_request();
        match LayoutOptimization::resolve(&request).unwrap() {
            LayoutOptimization::NoOp { reason } => {
                assert!(reason.contains("--optimize-layout=false"))
            }
            _ => panic!("expected NoOp"),
        }
    }

    #[test]
    fn resolve_active_when_covariate_only() {
        let mut request = base_request();
        request.covariate_data = Some("/path/to/covariates.parquet".into());
        match LayoutOptimization::resolve(&request).unwrap() {
            LayoutOptimization::Active(spec) => {
                assert!(spec.groups.is_empty());
                assert!(spec.covariate_data.is_some());
                assert_eq!(spec.strategy.name(), "hilbert");
            }
            _ => panic!("expected Active"),
        }
    }

    #[test]
    fn build_strategy_recognizes_hilbert() {
        let s = build_strategy("hilbert", &["PC1".to_string(), "PC2".to_string()]).unwrap();
        assert_eq!(s.name(), "hilbert");
    }

    #[test]
    fn build_strategy_recognizes_single_named() {
        let s = build_strategy("single:PC3", &["PC1".to_string()]).unwrap();
        assert_eq!(s.name(), "single-covariate");
    }

    #[test]
    fn build_strategy_rejects_unknown() {
        let err = build_strategy("kmeans:k=8", &[])
            .err()
            .expect("should error");
        assert!(err.to_string().contains("Unknown ordering strategy"));
    }

    fn write_sample_set_file(ids: &[&str]) -> String {
        // A process-unique counter beside the nanosecond stamp: two tests
        // writing a set file within the same nanosecond would collide on one
        // path and silently overwrite each other's members, which surfaced as
        // an intermittent partition assertion failure (the file read back was
        // another test's set).
        static NEXT: std::sync::atomic::AtomicU64 = std::sync::atomic::AtomicU64::new(0);
        let ts = SystemTime::now()
            .duration_since(UNIX_EPOCH)
            .expect("clock monotonic")
            .as_nanos();
        let seq = NEXT.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let path = std::env::temp_dir().join(format!("layout_resolve_test_{ts}_{seq}.txt"));
        let content = ids.join("\n");
        std::fs::write(&path, format!("{content}\n")).expect("write sample set file");
        path.to_string_lossy().to_string()
    }

    fn mk_set(sample_set_id: &str, sample_set_ids: String) -> MultiAncestrySampleSetConfig {
        MultiAncestrySampleSetConfig {
            sample_set_id: sample_set_id.to_string(),
            sample_set_ids,
            loco_offsets_root: None,
            variant_qc: None,
            parsed_sample_ids: None,
        }
    }

    #[test]
    fn partition_by_groups_disjoint_preserves_order_and_remainder() {
        let g1 = mk_set("pop1", write_sample_set_file(&["s1", "s2"]));
        let g2 = mk_set("pop2", write_sample_set_file(&["s3"]));
        let master = vec![
            "s1".to_string(),
            "s2".to_string(),
            "s3".to_string(),
            "s4".to_string(),
        ];
        let out = partition_by_groups(&[g1, g2], &master).expect("partition should succeed");
        assert_eq!(
            out,
            vec![
                vec!["s1".to_string(), "s2".to_string()],
                vec!["s3".to_string()],
                vec!["s4".to_string()]
            ]
        );
    }

    #[test]
    fn partition_by_groups_ignores_ids_missing_from_master() {
        let g1 = mk_set("pop1", write_sample_set_file(&["s1", "missing", "s2"]));
        let master = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
        let out = partition_by_groups(&[g1], &master).expect("partition should succeed");
        assert_eq!(
            out,
            vec![
                vec!["s1".to_string(), "s2".to_string()],
                vec!["s3".to_string()]
            ]
        );
    }

    #[test]
    fn partition_by_groups_overlapping_assigns_owner_without_error() {
        let g1 = mk_set("pop1", write_sample_set_file(&["s1", "s2"]));
        let g2 = mk_set("pop2", write_sample_set_file(&["s2", "s3"]));
        let master = vec![
            "s1".to_string(),
            "s2".to_string(),
            "s3".to_string(),
            "s4".to_string(),
        ];
        let out = partition_by_groups(&[g1, g2], &master).expect("partition should succeed");
        // flatten non-remainder groups and ensure a proper disjoint ownership split
        let mut primary = out[0].clone();
        primary.extend_from_slice(&out[1]);
        primary.sort();
        primary.dedup();
        assert_eq!(
            primary,
            vec!["s1".to_string(), "s2".to_string(), "s3".to_string()]
        );
        assert_eq!(out[2], vec!["s4".to_string()]);
    }

    #[test]
    fn partition_by_groups_is_deterministic_for_overlaps() {
        let g1 = mk_set("pop1", write_sample_set_file(&["s1", "s2", "s4"]));
        let g2 = mk_set("pop2", write_sample_set_file(&["s2", "s3", "s4"]));
        let g3 = mk_set("pop3", write_sample_set_file(&["s4", "s5"]));
        let master = vec![
            "s1".to_string(),
            "s2".to_string(),
            "s3".to_string(),
            "s4".to_string(),
            "s5".to_string(),
            "s6".to_string(),
        ];
        let a = partition_by_groups(&[g1.clone(), g2.clone(), g3.clone()], &master)
            .expect("first partition should succeed");
        let b =
            partition_by_groups(&[g1, g2, g3], &master).expect("second partition should succeed");
        assert_eq!(a, b);
    }

    #[test]
    fn reorder_group_indices_with_no_overlap_keeps_config_order() {
        let overlap_counts = vec![vec![0, 0, 0], vec![0, 0, 0], vec![0, 0, 0]];
        let (order, objective) = reorder_group_indices_by_overlap(&overlap_counts);
        assert_eq!(order, vec![0, 1, 2]);
        assert_eq!(objective, 0);
    }

    #[test]
    fn owner_assignment_prefers_larger_set_on_affinity_tie() {
        let assigner = ObjectivePrimaryOwnerAssigner;
        let memberships: HashMap<String, Vec<usize>> = HashMap::from([
            ("s1".to_string(), vec![0, 1]),
            ("s2".to_string(), vec![0]),
            ("s3".to_string(), vec![1]),
        ]);
        let overlap_counts = vec![vec![0, 1], vec![1, 0]];
        let set_sizes = vec![10, 20];
        let owners = assigner.assign_owners(&memberships, &overlap_counts, &set_sizes);
        assert_eq!(owners.get("s1"), Some(&1));
    }

    // --- build_strategy: single-covariate default ---

    #[test]
    fn build_strategy_single_uses_first_similarity_covariate() {
        let s = build_strategy("single", &["PC3".to_string(), "PC4".to_string()]).unwrap();
        assert_eq!(s.name(), "single-covariate");
    }

    #[test]
    fn build_strategy_single_defaults_to_pc1_when_no_covariates() {
        // `single` with an empty similarity list must fall back to PC1 rather
        // than panicking on an empty slice.
        let s = build_strategy("single", &[]).unwrap();
        assert_eq!(s.name(), "single-covariate");
    }

    // --- LayoutOptimizationSpec Debug ---

    #[test]
    fn spec_debug_reports_group_count_and_strategy_name() {
        let mut request = base_request();
        request.covariate_data = Some("/covs.parquet".into());
        request.ordering_strategy = "single:PC1".into();
        let LayoutOptimization::Active(spec) = LayoutOptimization::resolve(&request).unwrap()
        else {
            panic!("expected Active");
        };
        let dbg = format!("{spec:?}");
        assert!(dbg.contains("LayoutOptimizationSpec"), "got: {dbg}");
        assert!(
            dbg.contains("groups: 0"),
            "covariate-only spec has 0 groups: {dbg}"
        );
        assert!(
            dbg.contains("single-covariate"),
            "strategy name in debug: {dbg}"
        );
    }

    // --- covariate-parquet path: load_covariate_view + subset + build_permutation ---

    /// Write a covariate parquet keyed by `person_id` with one PC1 column.
    /// Rows are deliberately out of master order to exercise the sample-ID-based
    /// scatter in `load_covariate_view`.
    fn write_covariate_parquet(dir: &std::path::Path, rows: &[(&str, f64)]) -> String {
        use polars::prelude::*;
        let ids: Vec<&str> = rows.iter().map(|(id, _)| *id).collect();
        let pc1: Vec<f64> = rows.iter().map(|(_, v)| *v).collect();
        let mut df = df! {
            "person_id" => ids,
            "PC1" => pc1,
        }
        .expect("build covariate df");
        let path = dir.join("covariates.parquet");
        let file = std::fs::File::create(&path).expect("create covariate parquet");
        ParquetWriter::new(file)
            .finish(&mut df)
            .expect("write covariate parquet");
        path.to_string_lossy().to_string()
    }

    fn covariate_only_spec(covariate_path: String) -> LayoutOptimizationSpec {
        LayoutOptimizationSpec {
            groups: Vec::new(),
            strategy: Box::new(SingleCovariateStrategy::new("PC1", true)),
            covariate_data: Some(covariate_path),
            sample_id_column: "person_id".into(),
            similarity_covariates: vec!["PC1".to_string()],
        }
    }

    #[test]
    fn build_permutation_covariate_only_orders_whole_cohort_by_pc1_ascending() {
        let dir = tempfile::tempdir().unwrap();
        // Master order s1..s4; PC1 given out of order in the parquet.
        let cov = write_covariate_parquet(
            dir.path(),
            &[("s3", 0.3), ("s1", 0.1), ("s4", 0.4), ("s2", 0.2)],
        );
        let spec = covariate_only_spec(cov);
        let master = vec![
            "s1".to_string(),
            "s2".to_string(),
            "s3".to_string(),
            "s4".to_string(),
        ];
        let perm = spec.build_permutation(&master).expect("build permutation");
        // Ascending PC1: 0.1(s1) < 0.2(s2) < 0.3(s3) < 0.4(s4) — already sorted.
        assert_eq!(
            perm.ordered_ids(),
            &[
                "s1".to_string(),
                "s2".to_string(),
                "s3".to_string(),
                "s4".to_string()
            ]
        );
    }

    #[test]
    fn build_permutation_covariate_only_reorders_when_pc1_unsorted() {
        let dir = tempfile::tempdir().unwrap();
        // PC1 assigns the reverse order: s1 highest, s4 lowest.
        let cov = write_covariate_parquet(
            dir.path(),
            &[("s1", 9.0), ("s2", 7.0), ("s3", 5.0), ("s4", 1.0)],
        );
        let spec = covariate_only_spec(cov);
        let master = vec![
            "s1".to_string(),
            "s2".to_string(),
            "s3".to_string(),
            "s4".to_string(),
        ];
        let perm = spec.build_permutation(&master).expect("build permutation");
        // Ascending PC1 -> s4(1) < s3(5) < s2(7) < s1(9).
        assert_eq!(
            perm.ordered_ids(),
            &[
                "s4".to_string(),
                "s3".to_string(),
                "s2".to_string(),
                "s1".to_string()
            ]
        );
    }

    #[test]
    fn build_permutation_groups_then_covariate_orders_within_each_group() {
        let dir = tempfile::tempdir().unwrap();
        let cov = write_covariate_parquet(
            dir.path(),
            &[("s1", 2.0), ("s2", 1.0), ("s3", 4.0), ("s4", 3.0)],
        );
        // Two groups: {s1,s2} and {s3,s4}. Within-group PC1-ascending must
        // reorder s1,s2 -> s2,s1 and keep s3,s4 -> s4,s3.
        let g1 = mk_set("pop1", write_sample_set_file(&["s1", "s2"]));
        let g2 = mk_set("pop2", write_sample_set_file(&["s3", "s4"]));
        let spec = LayoutOptimizationSpec {
            groups: vec![g1, g2],
            strategy: Box::new(SingleCovariateStrategy::new("PC1", true)),
            covariate_data: Some(cov),
            sample_id_column: "person_id".into(),
            similarity_covariates: vec!["PC1".to_string()],
        };
        let master = vec![
            "s1".to_string(),
            "s2".to_string(),
            "s3".to_string(),
            "s4".to_string(),
        ];
        let perm = spec.build_permutation(&master).expect("build permutation");
        // Group order is preserved (no overlap): [s2,s1] then [s4,s3].
        assert_eq!(
            perm.ordered_ids(),
            &[
                "s2".to_string(),
                "s1".to_string(),
                "s4".to_string(),
                "s3".to_string()
            ]
        );
    }

    #[test]
    fn build_permutation_errors_on_missing_covariate_column() {
        let dir = tempfile::tempdir().unwrap();
        let cov = write_covariate_parquet(dir.path(), &[("s1", 1.0), ("s2", 2.0)]);
        // Ask for PC99, which the parquet does not contain.
        let spec = LayoutOptimizationSpec {
            groups: Vec::new(),
            strategy: Box::new(SingleCovariateStrategy::new("PC99", true)),
            covariate_data: Some(cov),
            sample_id_column: "person_id".into(),
            similarity_covariates: vec!["PC99".to_string()],
        };
        let master = vec!["s1".to_string(), "s2".to_string()];
        let err = spec
            .build_permutation(&master)
            .expect_err("missing covariate column must error");
        assert!(
            err.to_string().contains("PC99"),
            "error should name the missing covariate: {err}"
        );
    }

    #[test]
    fn build_permutation_missing_sample_gets_nan_row_sorted_last() {
        let dir = tempfile::tempdir().unwrap();
        // s2 absent from covariate file -> NaN row -> sorted to the end
        // (SingleCovariateStrategy pushes NaN last regardless of direction).
        let cov = write_covariate_parquet(dir.path(), &[("s1", 5.0), ("s3", 1.0)]);
        let spec = covariate_only_spec(cov);
        let master = vec!["s1".to_string(), "s2".to_string(), "s3".to_string()];
        let perm = spec.build_permutation(&master).expect("build permutation");
        // Ascending PC1: s3(1) < s1(5) < s2(NaN, last).
        assert_eq!(
            perm.ordered_ids(),
            &["s3".to_string(), "s1".to_string(), "s2".to_string()]
        );
    }
}
