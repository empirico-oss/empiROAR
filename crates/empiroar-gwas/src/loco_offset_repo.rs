//! LOCO Offset Repository for loading and managing Level 1 WGR offset data
//!
//! This module provides functionality to load and manage LOCO (Leave One Chromosome Out)
//! offset data generated from Level 1 Whole Genome Regression (WGR). The offsets are
//! used in GWAS analysis to account for polygenic contributions from other chromosomes.

mod cache;
mod partition_scan;
mod read;
mod scope;
mod source;
mod write;

pub use cache::LocoOffsetCache;
pub(crate) use scope::{resolve_loco_load_scope, LocoLoadScope};
#[cfg(test)]
pub(crate) use source::spy as read_spy;
pub(crate) use source::LocoSource;
pub(crate) use write::LocoOffsetRepository;

use log::debug;
use std::collections::HashMap;

/// Configuration for LOCO offset root paths with CLI override support
#[derive(Debug, Clone, Default)]
pub struct LocoRootConfig {
    /// Global default root path (CLI --loco-root)
    pub global_default: Option<String>,
    /// Per-sample-set overrides (CLI --loco-root-override)
    pub sample_set_overrides: HashMap<String, String>,
}

impl LocoRootConfig {
    pub fn new() -> Self {
        Self::default()
    }

    pub fn with_global_default(mut self, path: String) -> Self {
        self.global_default = Some(path);
        self
    }

    pub fn add_override(mut self, sample_set_id: String, path: String) -> Self {
        self.sample_set_overrides.insert(sample_set_id, path);
        self
    }

    /// Whether `--loco-root` or any `--loco-root-override` was given.
    pub(crate) fn is_configured(&self) -> bool {
        self.global_default.is_some() || !self.sample_set_overrides.is_empty()
    }

    /// Resolve the LOCO root path for a given sample set
    /// Priority: CLI override > JSONL config > CLI global default
    pub fn resolve_root(&self, sample_set_id: &str, jsonl_root: Option<&str>) -> Option<String> {
        let (root, source) = self.root_for(sample_set_id, jsonl_root)?;
        debug!("Using {source} for '{sample_set_id}': {root}");
        Some(root.to_string())
    }

    /// [`Self::resolve_root`]'s root and the name of its source, unlogged.
    fn root_for<'a>(
        &'a self,
        sample_set_id: &str,
        jsonl_root: Option<&'a str>,
    ) -> Option<(&'a str, &'static str)> {
        if let Some(override_path) = self.sample_set_overrides.get(sample_set_id) {
            return Some((override_path, "CLI override"));
        }
        if let Some(jsonl_path) = jsonl_root {
            return Some((jsonl_path, "JSONL config"));
        }
        self.global_default
            .as_deref()
            .map(|global_path| (global_path, "global CLI default"))
    }

    /// Refuse overrides that leave every sample set of the run, given with
    /// its JSONL root, without a root, before any output is replaced. An
    /// override for another set beside a rooted set is accepted, as a batch
    /// step of one set receives its cohort's full override map.
    pub(crate) fn refuse_overrides_rooting_no_set(
        &self,
        sample_sets: &[(&str, Option<&str>)],
    ) -> Result<(), String> {
        if self.sample_set_overrides.is_empty()
            || sample_sets.iter().any(|&(sample_set_id, jsonl_root)| {
                self.root_for(sample_set_id, jsonl_root).is_some()
            })
        {
            return Ok(());
        }
        let mut overridden: Vec<&str> = self
            .sample_set_overrides
            .keys()
            .map(String::as_str)
            .collect();
        overridden.sort_unstable();
        fn quoted<'a>(ids: impl IntoIterator<Item = &'a str>) -> String {
            ids.into_iter()
                .map(|id| format!("'{id}'"))
                .collect::<Vec<_>>()
                .join(", ")
        }
        Err(format!(
            "--loco-root-override names only sample set(s) {} that this run does not analyze, \
             so none of its sample sets ({}) has a LOCO root. Name one of the run's sample \
             sets, pass --loco-root, or drop the override.",
            quoted(overridden),
            quoted(sample_sets.iter().map(|&(sample_set_id, _)| sample_set_id)),
        ))
    }
}

#[cfg(test)]
mod root_config_tests {
    use super::LocoRootConfig;

    fn eur_and_amr() -> LocoRootConfig {
        LocoRootConfig::default()
            .add_override("EUR".into(), "/eur".into())
            .add_override("AMR".into(), "/amr".into())
    }

    #[test]
    fn a_run_with_a_rooted_set_or_no_override_is_accepted() {
        let batch_step = [("EUR", None)];
        assert!(eur_and_amr()
            .refuse_overrides_rooting_no_set(&batch_step)
            .is_ok());
        let jsonl_rooted = [("all_samples", Some("/jsonl"))];
        assert!(eur_and_amr()
            .refuse_overrides_rooting_no_set(&jsonl_rooted)
            .is_ok());
        let global = eur_and_amr().with_global_default("/loco".into());
        assert!(global
            .refuse_overrides_rooting_no_set(&[("all_samples", None)])
            .is_ok());
        assert!(LocoRootConfig::default()
            .refuse_overrides_rooting_no_set(&[("all_samples", None)])
            .is_ok());
    }

    #[test]
    fn overrides_of_only_other_sets_name_them_and_the_runs_sets() {
        let message = eur_and_amr()
            .refuse_overrides_rooting_no_set(&[("all_samples", None)])
            .expect_err("no set of the run is rooted");
        assert!(
            message.starts_with(
                "--loco-root-override names only sample set(s) 'AMR', 'EUR' that this run does \
                 not analyze, so none of its sample sets ('all_samples') has a LOCO root."
            ),
            "{message}"
        );
    }
}

/// Verdict for whether a `(sample_set_id, phenotype_id)` pair has usable LOCO
/// offset coverage for an analysis.
///
/// `Sufficient` means the pair exists, every required chromosome has a
/// per-sample offset map, and at least `min_samples` of the analysis sample
/// subset have a finite offset on every required chromosome.
///
/// `Missing` carries its cause, which the `loco_skip` record's payload
/// names, and a human-readable reason, which it carries as
/// `example_detail`.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LocoCoverage {
    Sufficient,
    Missing {
        cause: crate::entities::LocoSkipCause,
        reason: String,
    },
}

/// What a run does with a requested pair whose LOCO offsets are missing
/// ([`crate::entities::LocoSkipCause::is_missing_offset`]). A sparse
/// partition is a recorded `loco_skip` under either.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub(crate) enum MissingLocoOffsets {
    /// Fail the run, naming the pairs.
    #[default]
    Fail,
    /// Record each pair as `loco_skip` and analyze the rest
    /// (`--allow-missing-loco-offsets`).
    Skip,
}

impl MissingLocoOffsets {
    pub(crate) fn from_allow_missing(allow_missing: bool) -> Self {
        if allow_missing {
            Self::Skip
        } else {
            Self::Fail
        }
    }
}

/// Why the LOCO coverage filter refused a sample set.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LocoCoverageError {
    /// Requested pairs with missing offsets, under
    /// [`MissingLocoOffsets::Fail`]. Nothing was recorded or declined.
    Absent(AbsentLocoOffsets),
    /// Counting the set's offsets failed to read a file.
    Read(String),
}

/// One sample set's requested phenotypes with missing offsets, each
/// with the reason the coverage check gave.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct AbsentLocoOffsets {
    pub(crate) sample_set_id: String,
    pub(crate) phenotypes: Vec<(String, String)>,
}

impl AbsentLocoOffsets {
    /// Lines listed in a refusal before the remaining pairs are counted.
    const LISTED: usize = 20;
    /// Phenotype names a line that shares one reason shows.
    const NAMED: usize = 5;

    /// The missing pairs of every set in `absent`, one per line. Pairs of
    /// one set that share a reason, as every pair of a `search_path_empty`
    /// set does, are one line; at most [`Self::LISTED`] lines are listed.
    /// The caller adds the remediation its surface offers.
    pub(crate) fn refusal(absent: &[Self]) -> String {
        let groups: Vec<(&str, &str, Vec<&str>)> =
            absent.iter().flat_map(|set| set.reason_groups()).collect();
        let n_pairs: usize = absent.iter().map(|set| set.phenotypes.len()).sum();
        let mut message = format!(
            "LOCO offsets are missing for {n_pairs} requested (sample set, phenotype) pair(s):\n"
        );
        for (sample_set_id, reason, phenotypes) in groups.iter().take(Self::LISTED) {
            message.push_str(&format!(
                "  - sample set '{sample_set_id}', {}: {reason}\n",
                Self::phenotype_label(phenotypes)
            ));
        }
        let unlisted: usize = groups
            .iter()
            .skip(Self::LISTED)
            .map(|(_, _, phenotypes)| phenotypes.len())
            .sum();
        if unlisted > 0 {
            message.push_str(&format!("  ... and {unlisted} more pair(s)\n"));
        }
        message
    }

    /// `(sample set, reason, phenotypes)` per distinct reason, in first-seen
    /// order.
    fn reason_groups(&self) -> Vec<(&str, &str, Vec<&str>)> {
        let mut groups: Vec<(&str, &str, Vec<&str>)> = Vec::new();
        let mut index: HashMap<&str, usize> = HashMap::new();
        for (phenotype_id, reason) in &self.phenotypes {
            let group = *index.entry(reason).or_insert_with(|| {
                groups.push((&self.sample_set_id, reason, Vec::new()));
                groups.len() - 1
            });
            groups[group].2.push(phenotype_id);
        }
        groups
    }

    fn phenotype_label(phenotypes: &[&str]) -> String {
        match phenotypes {
            [only] => format!("phenotype '{only}'"),
            _ => {
                let named: Vec<String> = phenotypes
                    .iter()
                    .take(Self::NAMED)
                    .map(|phenotype_id| format!("'{phenotype_id}'"))
                    .collect();
                let rest = phenotypes.len().saturating_sub(Self::NAMED);
                let tail = if rest > 0 {
                    format!(", and {rest} more")
                } else {
                    String::new()
                };
                format!(
                    "{} phenotypes ({}{tail})",
                    phenotypes.len(),
                    named.join(", ")
                )
            }
        }
    }
}

/// The trait type WGR fitted a phenotype's offsets as, from the offsets
/// file's `trait_type` column. Files written before WGR recorded it have no
/// type, and nothing is checked against them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocoTraitType {
    Binary,
    Quantitative,
}

impl LocoTraitType {
    pub(crate) const COLUMN: &'static str = "trait_type";

    fn parse(value: &str) -> Option<Self> {
        match value {
            "binary" => Some(Self::Binary),
            "quantitative" => Some(Self::Quantitative),
            _ => None,
        }
    }

    /// Combine the types recorded by two files of one pair: an unknown type
    /// yields to a known one, and two known types that differ conflict.
    fn merge(
        recorded: Option<Self>,
        next: Option<Self>,
    ) -> Result<Option<Self>, TraitTypeConflict> {
        match (recorded, next) {
            (Some(a), Some(b)) if a != b => Err(TraitTypeConflict),
            (recorded, next) => Ok(recorded.or(next)),
        }
    }
}

/// Files of one pair record both trait types.
struct TraitTypeConflict;

/// The refusal of a pair whose offsets files record different trait types.
fn conflicting_trait_types(sample_set_id: &str, phenotype_id: &str) -> String {
    format!(
        "LOCO offsets for sample set '{sample_set_id}' phenotype '{phenotype_id}' record both \
         binary and quantitative trait types across their files. Rerun `empiroar wgr \
         --write-mode overwrite` for this phenotype with the --trait-type gwas uses."
    )
}

impl std::fmt::Display for LocoTraitType {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(match self {
            Self::Binary => "binary",
            Self::Quantitative => "quantitative",
        })
    }
}

/// One phenotype's offsets as sample-id maps, which tests build in memory.
/// [`LocoOffsetRepository::insert_for_test`] turns it into the vector the
/// regression reads.
#[cfg(test)]
#[derive(Debug, Clone)]
pub(crate) struct LocoOffsetData {
    /// `chromosome -> sample_id -> offset`
    pub(crate) chromosome_offsets: HashMap<String, HashMap<String, f64>>,
    pub(crate) sample_ids: Vec<String>,
}

#[cfg(test)]
mod absent_offsets_tests {
    use super::AbsentLocoOffsets;

    fn set(sample_set_id: &str, phenotypes: std::ops::Range<usize>) -> AbsentLocoOffsets {
        AbsentLocoOffsets {
            sample_set_id: sample_set_id.to_string(),
            phenotypes: phenotypes
                .map(|i| (format!("p{i}"), format!("reason {i}")))
                .collect(),
        }
    }

    #[test]
    fn a_refusal_names_every_set_and_the_flag() {
        let message = AbsentLocoOffsets::refusal(&[set("EUR", 0..1), set("AFR", 1..2)]);
        assert!(message.starts_with("LOCO offsets are missing for 2 requested"));
        assert!(message.contains("sample set 'EUR', phenotype 'p0': reason 0"));
        assert!(message.contains("sample set 'AFR', phenotype 'p1': reason 1"));
        assert!(!message.contains("more"));
    }

    #[test]
    fn a_refusal_lists_twenty_lines_and_counts_the_rest() {
        let message = AbsentLocoOffsets::refusal(&[set("EUR", 0..15), set("AFR", 15..25)]);
        assert!(message.starts_with("LOCO offsets are missing for 25 requested"));
        assert!(message.contains("phenotype 'p19'"));
        assert!(!message.contains("phenotype 'p20'"));
        assert!(message.contains("  ... and 5 more pair(s)\n"));
    }

    #[test]
    fn pairs_sharing_a_reason_are_one_line() {
        let empty = AbsentLocoOffsets {
            sample_set_id: "MID".to_string(),
            phenotypes: (0..30)
                .map(|i| (format!("p{i}"), "nothing under root".to_string()))
                .collect(),
        };
        let message = AbsentLocoOffsets::refusal(&[empty, set("EUR", 0..1)]);
        assert!(message.starts_with("LOCO offsets are missing for 31 requested"));
        assert!(message.contains(
            "  - sample set 'MID', 30 phenotypes ('p0', 'p1', 'p2', 'p3', 'p4', and 25 more): \
             nothing under root\n"
        ));
        assert!(message.contains("sample set 'EUR', phenotype 'p0': reason 0"));
        assert!(!message.contains("... and"));
    }
}
