//! `analysis_specific.scheduling`: the phenotype slice width a run chose
//! before its scan, the slices the scan ran, and the peak it sampled.

use std::num::NonZeroUsize;

use serde::{Deserialize, Serialize};

use empiroar_runtime::run_metadata::ResourceProfileSummary;

/// Written only by a run with `--phenotype-batch-size` or `--memory-budget`,
/// so a run with neither flag omits this field from the document.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SchedulingMetadata {
    /// The decision made before the scan. Present whenever the object is,
    /// including on a failed run and on a resume with nothing left to scan.
    pub(crate) estimated: SchedulingEstimate,
    /// Present only when a scan completed and planned at least one slice.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) executed: Option<SchedulingExecuted>,
    /// Present only with `executed` and `--resource-profile`: a sampled peak
    /// describes a scan, so a failed run, a resume with nothing left to scan
    /// and a run with no block to decode have none.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub(crate) observed: Option<SchedulingObserved>,
}

impl SchedulingMetadata {
    /// The `estimated` decision, what the scan ran as `executed`, and the
    /// peak `profile` sampled when the run was profiled. The one builder that
    /// keeps `observed` tied to `executed`; build the object through it.
    pub fn new(
        estimated: SchedulingEstimate,
        executed: Option<SchedulingExecuted>,
        profile: Option<&ResourceProfileSummary>,
    ) -> Self {
        Self {
            estimated,
            executed,
            observed: profile
                .filter(|_| executed.is_some())
                .map(|profile| SchedulingObserved {
                    peak_rss_bytes: profile.mem_resident_max_bytes(),
                }),
        }
    }
}

/// The width a run chose before its scan, and what chose it.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
pub struct SchedulingEstimate {
    #[serde(flatten)]
    pub source: SliceWidthSource,
    /// The width chosen: the `--phenotype-batch-size` value, or the widest
    /// slice the budget fits over every resolved phenotype. Not clamped to
    /// the phenotypes a resume has left; `executed.width` is.
    pub width: NonZeroUsize,
}

/// What chose the width. Only a budget carries an estimate: an explicit
/// width reads nothing to size one.
#[derive(Debug, Clone, Copy, PartialEq, Serialize, Deserialize)]
#[serde(tag = "source", rename_all = "snake_case")]
pub enum SliceWidthSource {
    /// `--phenotype-batch-size`.
    Explicit,
    /// `--memory-budget` with a size.
    Budget(BudgetEstimate),
    /// `--memory-budget auto`.
    Auto(BudgetEstimate),
}

/// The estimates a budget was checked against, allocator factor included.
/// The estimated scan peak at `width` phenotypes per slice is exactly
/// `baseline_bytes + width * per_phenotype_bytes`; the run's estimated peak
/// is the larger of that and `availability_pass_bytes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct BudgetEstimate {
    pub budget_bytes: u64,
    /// The scan state every slice width holds.
    pub baseline_bytes: u64,
    /// What each phenotype in a slice adds to the scan.
    pub per_phenotype_bytes: u64,
    /// The setup pass that reads phenotype availability, before any scan
    /// state exists.
    pub availability_pass_bytes: u64,
}

/// The slices a completed scan ran over the phenotypes that had partitions
/// to write.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulingExecuted {
    /// The chosen width clamped to the phenotypes with work.
    pub width: NonZeroUsize,
    /// At least 1.
    pub slice_count: u32,
    /// Slices that decoded at least one genotype block; can be 0, or fewer
    /// than `slice_count` when a slice's phenotypes load no value or have
    /// no block on a planned chromosome.
    pub genotype_passes: u32,
}

/// What `--resource-profile` sampled, from the end of setup (inputs opened,
/// phenotype availability read, existing partitions checked) through the
/// scan, compaction and inline meta replay. The availability pass is not
/// sampled.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub struct SchedulingObserved {
    /// The envelope's `resource_profile.mem_resident_max_gib` in bytes.
    pub peak_rss_bytes: u64,
}

#[cfg(test)]
mod tests {
    use super::*;

    fn width(value: usize) -> NonZeroUsize {
        NonZeroUsize::new(value).unwrap()
    }

    fn profile(max_gib: f64) -> ResourceProfileSummary {
        ResourceProfileSummary {
            mem_resident_min_gib: 0.5,
            mem_resident_max_gib: max_gib,
            mem_resident_mean_gib: 1.0,
            cpu_min_pct: 0.0,
            cpu_max_pct: 100.0,
            cpu_mean_pct: 50.0,
        }
    }

    /// Each part writes its flat shape and reads back; a profile without
    /// executed slices records no peak.
    #[test]
    fn each_part_writes_its_flat_shape_and_reads_back() {
        let estimate = BudgetEstimate {
            budget_bytes: 8 << 30,
            baseline_bytes: 1 << 30,
            per_phenotype_bytes: 1 << 20,
            availability_pass_bytes: 1 << 29,
        };
        let executed = SchedulingExecuted {
            width: width(2),
            slice_count: 3,
            genotype_passes: 2,
        };
        for (scheduling, expected) in [
            (
                SchedulingMetadata::new(
                    SchedulingEstimate {
                        source: SliceWidthSource::Explicit,
                        width: width(4),
                    },
                    None,
                    Some(&profile(1.5)),
                ),
                serde_json::json!({ "estimated": { "source": "explicit", "width": 4 } }),
            ),
            (
                SchedulingMetadata::new(
                    SchedulingEstimate {
                        source: SliceWidthSource::Auto(estimate),
                        width: width(4),
                    },
                    Some(executed),
                    Some(&profile(1.5)),
                ),
                serde_json::json!({
                    "estimated": {
                        "source": "auto", "budget_bytes": 8u64 << 30, "baseline_bytes": 1 << 30,
                        "per_phenotype_bytes": 1 << 20, "availability_pass_bytes": 1 << 29,
                        "width": 4
                    },
                    "executed": { "width": 2, "slice_count": 3, "genotype_passes": 2 },
                    "observed": { "peak_rss_bytes": 3u64 << 29 }
                }),
            ),
        ] {
            let written = serde_json::to_value(scheduling).unwrap();
            assert_eq!(written, expected);
            let read: SchedulingMetadata = serde_json::from_value(written).unwrap();
            assert_eq!(read, scheduling);
        }
    }
}
