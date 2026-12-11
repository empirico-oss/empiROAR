//! Validated request and the input directories it names.
//!
//! Validation does no listing. A local root is canonicalized when an ancestor
//! exists, so an alias is the same root as the tree it names. Listing happens
//! only when the run asks for the directories it will open. Paths are storage
//! URIs: a local path, `s3://`, or `gs://`. Listing goes through
//! [`StorageBackend`], the same backend other commands use for a Hive tree.

use std::collections::BTreeSet;
use std::sync::Arc;

use empiroar_storage::partition_columns::{CHROM, PHENOTYPE_ID, SAMPLE_SET_ID};
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::{
    create_storage_backend, normalize_root, normalized_roots_overlap, StorageBackend,
};
use serde::Serialize;

use crate::error::FilterError;
use crate::kind::{detect_kind, ResultKind};

/// Hive columns a caller may keep in the output path of a GWAS tree, in
/// input-tree order. A meta tree uses the subset that omits `sample_set_id`.
pub const INPUT_PARTITION_COLUMNS: [&str; 3] = [SAMPLE_SET_ID, PHENOTYPE_ID, CHROM];

pub const DEFAULT_MAC_MIN: u32 = 20;
pub const DEFAULT_MCC_MIN: u32 = 10;
pub const DEFAULT_HIT_THRESHOLDS: &str = "0.05,1e-3,1e-5,5e-8";

/// A requested Hive directory that was not on disk.
///
/// `chrom` is empty when the phenotype directory itself was absent, so the
/// record is one missing directory rather than one row per chromosome.
/// `phenotype_id` and `chrom` are empty when an explicit sample-set directory
/// was absent. An omitted sample-set selection never records a sample set
/// the input root does not contain.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct MissingPartition {
    pub sample_set_id: String,
    pub phenotype_id: String,
    pub chrom: String,
    pub path: String,
}

/// Directories the plan will open, and the requested ones it skipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct PartitionListing {
    pub present: Vec<InputPartition>,
    pub missing: Vec<MissingPartition>,
}

/// One input Hive directory the scan will open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct InputPartition {
    /// Storage URI of the Hive directory, local or `s3://` / `gs://`.
    pub path: String,
    /// Input root the plan listed. A remote scan opens one store for this URI
    /// and reads each file by the key relative to it.
    pub input_root: String,
    /// Which tree this directory belongs to. The scan reads that kind's
    /// headline column.
    pub kind: ResultKind,
    /// Empty on a meta tree, which has no sample-set partition.
    pub sample_set_id: String,
    pub phenotype_id: String,
    pub chrom: String,
}

/// A validated filter request. Owns every decision that does not need a file.
#[derive(Debug, Clone)]
pub struct FilterPlan {
    input: String,
    output: String,
    p_threshold: f64,
    phenotypes: Option<BTreeSet<String>>,
    sample_sets: Option<BTreeSet<String>>,
    chromosomes: Option<BTreeSet<String>>,
    where_expr: Option<String>,
    partition_by: Vec<String>,
    mac_min: u32,
    mcc_min: u32,
    /// `(token, value)` in the order the caller passed. `token` is the funnel key.
    hit_thresholds: Vec<(String, f64)>,
}

impl FilterPlan {
    /// Validate flags. Does not list the tree.
    ///
    /// `partition_by` is the caller's subset in the order it was given. An
    /// empty slice is a flat output directory. `None` means the default,
    /// `phenotype_id` only.
    pub fn validate(
        input: impl AsRef<str>,
        output: impl AsRef<str>,
        p_threshold: f64,
        phenotypes: Option<Vec<String>>,
        sample_sets: Option<Vec<String>>,
        chromosomes: Option<Vec<String>>,
        where_expr: Option<String>,
        partition_by: Option<Vec<String>>,
    ) -> Result<Self, FilterError> {
        Self::validate_bounds(
            input,
            output,
            p_threshold,
            phenotypes,
            sample_sets,
            chromosomes,
            where_expr,
            partition_by,
            DEFAULT_MAC_MIN,
            DEFAULT_MCC_MIN,
            DEFAULT_HIT_THRESHOLDS,
        )
    }

    /// [`Self::validate`] plus the MAC, MCC, and hit-count bounds.
    ///
    /// `hit_thresholds` is the raw flag text. Each token must lie in `(0, 1]`
    /// or this returns before any file is opened. The token, not a rewritten
    /// float, is the funnel key.
    #[allow(clippy::too_many_arguments)]
    pub fn validate_bounds(
        input: impl AsRef<str>,
        output: impl AsRef<str>,
        p_threshold: f64,
        phenotypes: Option<Vec<String>>,
        sample_sets: Option<Vec<String>>,
        chromosomes: Option<Vec<String>>,
        where_expr: Option<String>,
        partition_by: Option<Vec<String>>,
        mac_min: u32,
        mcc_min: u32,
        hit_thresholds: &str,
    ) -> Result<Self, FilterError> {
        if !p_threshold.is_finite() || p_threshold <= 0.0 || p_threshold > 1.0 {
            return Err(FilterError::InvalidThreshold { value: p_threshold });
        }
        let hit_thresholds = parse_hit_thresholds(hit_thresholds)?;
        let input = normalize_root(input.as_ref()).map_err(|error| FilterError::Io {
            message: error.to_string(),
        })?;
        let output = normalize_root(output.as_ref()).map_err(|error| FilterError::Io {
            message: error.to_string(),
        })?;
        if normalized_roots_overlap(&input, &output) {
            return Err(FilterError::OutputIsInput { path: output });
        }
        let partition_by = match partition_by {
            Some(columns) => validate_partition_by(&columns)?,
            None => vec![PHENOTYPE_ID.to_string()],
        };
        Ok(Self {
            input,
            output,
            p_threshold,
            phenotypes: set_of(phenotypes),
            sample_sets: set_of(sample_sets),
            chromosomes: set_of(chromosomes),
            where_expr: where_expr.filter(|expr| !expr.trim().is_empty()),
            partition_by,
            mac_min,
            mcc_min,
            hit_thresholds,
        })
    }

    pub fn input(&self) -> &str {
        &self.input
    }

    pub fn output(&self) -> &str {
        &self.output
    }

    pub fn p_threshold(&self) -> f64 {
        self.p_threshold
    }

    pub fn where_expr(&self) -> Option<&str> {
        self.where_expr.as_deref()
    }

    pub fn partition_by(&self) -> &[String] {
        &self.partition_by
    }

    pub fn phenotypes(&self) -> Option<&BTreeSet<String>> {
        self.phenotypes.as_ref()
    }

    pub fn sample_sets(&self) -> Option<&BTreeSet<String>> {
        self.sample_sets.as_ref()
    }

    pub fn chromosomes(&self) -> Option<&BTreeSet<String>> {
        self.chromosomes.as_ref()
    }

    pub fn mac_min(&self) -> u32 {
        self.mac_min
    }

    pub fn mcc_min(&self) -> u32 {
        self.mcc_min
    }

    /// Hit thresholds in caller order. The string is the sidecar key.
    pub fn hit_thresholds(&self) -> &[(String, f64)] {
        &self.hit_thresholds
    }

    /// Directories this plan will open, plus requested directories that are absent.
    ///
    /// The first Hive level of the input root decides the tree. A
    /// `sample_set_id=` child is a single-variant GWAS tree. A `phenotype_id=`
    /// child, and no sample-set child, is a meta tree. An explicit identity
    /// with no directory is skipped and recorded. An omitted selection walks
    /// only directories that exist. Zero present directories is
    /// [`FilterError::NothingSelected`]. Unselected directories are not
    /// returned, so a scan never opens them.
    pub fn list_partitions(&self) -> Result<PartitionListing, FilterError> {
        let storage = storage_for(&self.input)?;
        self.list_partitions_with(storage.as_ref())
    }

    /// List partitions through `storage`.
    ///
    /// The backend is the one [`create_storage_backend`] builds for the input
    /// root. Tests that must not open a network client pass a stand-in; a
    /// production run does not.
    pub fn list_partitions_with(
        &self,
        storage: &dyn StorageBackend,
    ) -> Result<PartitionListing, FilterError> {
        let kind = detect_kind(storage, &self.input)?;
        if kind == ResultKind::Meta && self.sample_sets.is_some() {
            return Err(FilterError::SampleSetOnMeta);
        }
        let mut missing = Vec::new();
        let mut present = Vec::new();
        match kind {
            ResultKind::Gwas => {
                let sample_sets = self.level(
                    storage,
                    &self.input,
                    SAMPLE_SET_ID,
                    self.sample_sets.as_ref(),
                    "",
                    "",
                    &mut missing,
                )?;
                for (sample_set_id, sample_dir) in sample_sets {
                    self.push_phenotype_chroms(
                        storage,
                        &sample_dir,
                        kind,
                        &sample_set_id,
                        &mut present,
                        &mut missing,
                    )?;
                }
            }
            ResultKind::Meta => {
                self.push_phenotype_chroms(
                    storage,
                    &self.input,
                    kind,
                    "",
                    &mut present,
                    &mut missing,
                )?;
            }
        }
        present.sort_by(|left, right| left.path.cmp(&right.path));
        missing.sort();
        warn_missing(&missing);
        if present.is_empty() {
            return Err(FilterError::NothingSelected {
                paths: missing.into_iter().map(|miss| miss.path).collect(),
            });
        }
        Ok(PartitionListing { present, missing })
    }

    fn push_phenotype_chroms(
        &self,
        storage: &dyn StorageBackend,
        parent: &str,
        kind: ResultKind,
        sample_set_id: &str,
        present: &mut Vec<InputPartition>,
        missing: &mut Vec<MissingPartition>,
    ) -> Result<(), FilterError> {
        let phenotypes = self.level(
            storage,
            parent,
            PHENOTYPE_ID,
            self.phenotypes.as_ref(),
            sample_set_id,
            "",
            missing,
        )?;
        for (phenotype_id, phenotype_dir) in phenotypes {
            let chromosomes = self.level(
                storage,
                &phenotype_dir,
                CHROM,
                self.chromosomes.as_ref(),
                sample_set_id,
                &phenotype_id,
                missing,
            )?;
            for (chrom, path) in chromosomes {
                present.push(InputPartition {
                    path,
                    input_root: self.input.clone(),
                    kind,
                    sample_set_id: sample_set_id.to_string(),
                    phenotype_id: phenotype_id.clone(),
                    chrom,
                });
            }
        }
        Ok(())
    }

    /// Selected values are checked; an absent one is recorded and skipped.
    /// An omitted selection lists only children that exist.
    fn level(
        &self,
        storage: &dyn StorageBackend,
        parent: &str,
        column: &str,
        selected: Option<&BTreeSet<String>>,
        sample_set_id: &str,
        phenotype_id: &str,
        missing: &mut Vec<MissingPartition>,
    ) -> Result<Vec<(String, String)>, FilterError> {
        match selected {
            Some(wanted) => {
                let mut found = Vec::with_capacity(wanted.len());
                for value in wanted {
                    let segment = partition_segment(column, value)?;
                    let path = storage.join_path(parent, &segment);
                    if !is_dir(storage, &path)? {
                        missing.push(missing_at(
                            column,
                            value,
                            &path,
                            sample_set_id,
                            phenotype_id,
                        ));
                        continue;
                    }
                    found.push((value.clone(), path));
                }
                Ok(found)
            }
            None => {
                let mut found = Vec::new();
                let entries = storage
                    .list_directory(parent)
                    .map_err(|error| FilterError::Io {
                        message: format!("list {parent}: {error}"),
                    })?;
                for name in entries {
                    let Some(value) = name.strip_prefix(&format!("{column}=")) else {
                        continue;
                    };
                    let path = storage.join_path(parent, &name);
                    if is_dir(storage, &path)? {
                        found.push((value.to_string(), path));
                    }
                }
                found.sort_by(|left, right| left.0.cmp(&right.0));
                Ok(found)
            }
        }
    }
}

fn warn_missing(missing: &[MissingPartition]) {
    for miss in missing {
        log::warn!(
            "skipping missing partition sample_set_id={} phenotype_id={} chrom={}: {}",
            miss.sample_set_id,
            miss.phenotype_id,
            miss.chrom,
            miss.path
        );
    }
}

fn missing_at(
    column: &str,
    value: &str,
    path: &str,
    sample_set_id: &str,
    phenotype_id: &str,
) -> MissingPartition {
    let mut record = MissingPartition {
        sample_set_id: sample_set_id.to_string(),
        phenotype_id: phenotype_id.to_string(),
        chrom: String::new(),
        path: path.to_string(),
    };
    match column {
        SAMPLE_SET_ID => record.sample_set_id = value.to_string(),
        PHENOTYPE_ID => record.phenotype_id = value.to_string(),
        CHROM => record.chrom = value.to_string(),
        _ => {}
    }
    record
}

fn is_dir(storage: &dyn StorageBackend, path: &str) -> Result<bool, FilterError> {
    storage.is_directory(path).map_err(|error| FilterError::Io {
        message: format!("stat {path}: {error}"),
    })
}

fn partition_segment(column: &str, value: &str) -> Result<String, FilterError> {
    build_partition_segment(column, value).map_err(|error| FilterError::InvalidPartitionBy {
        message: error.to_string(),
    })
}

/// Backend for `root`, local or remote.
pub(crate) fn storage_for(root: &str) -> Result<Arc<dyn StorageBackend>, FilterError> {
    create_storage_backend(root).map_err(|error| FilterError::Io {
        message: format!("storage backend for {root}: {error}"),
    })
}

fn set_of(values: Option<Vec<String>>) -> Option<BTreeSet<String>> {
    values.map(|values| values.into_iter().collect())
}

/// Split `raw` on commas. Each token must parse as a finite float in `(0, 1]`.
///
/// The token is kept as written, after trim, so `1e-5` and `0.00001` stay
/// distinct funnel keys. An empty list is a failure: the default is never empty.
pub fn parse_hit_thresholds(raw: &str) -> Result<Vec<(String, f64)>, FilterError> {
    let mut parsed = Vec::new();
    for token in raw.split(',') {
        let token = token.trim();
        if token.is_empty() {
            return Err(FilterError::InvalidHitThreshold {
                token: token.to_string(),
            });
        }
        let value = token
            .parse::<f64>()
            .ok()
            .filter(|value| value.is_finite() && *value > 0.0 && *value <= 1.0);
        let Some(value) = value else {
            return Err(FilterError::InvalidHitThreshold {
                token: token.to_string(),
            });
        };
        parsed.push((token.to_string(), value));
    }
    if parsed.is_empty() {
        return Err(FilterError::InvalidHitThreshold {
            token: raw.to_string(),
        });
    }
    Ok(parsed)
}

fn validate_partition_by(columns: &[String]) -> Result<Vec<String>, FilterError> {
    let mut seen = BTreeSet::new();
    for column in columns {
        if !INPUT_PARTITION_COLUMNS.contains(&column.as_str()) {
            return Err(FilterError::InvalidPartitionBy {
                message: format!(
                    "{column} is not one of {}",
                    INPUT_PARTITION_COLUMNS.join(", ")
                ),
            });
        }
        if !seen.insert(column.as_str()) {
            return Err(FilterError::InvalidPartitionBy {
                message: format!("{column} is repeated"),
            });
        }
    }
    Ok(columns.to_vec())
}

/// Partition columns this tree can place in the output path.
///
/// `sample_set_id` is legal on a GWAS tree and absent from a meta schema, so a
/// meta request that names it fails here, before a session opens.
pub fn partition_by_for_kind(
    columns: &[String],
    kind: ResultKind,
) -> Result<Vec<String>, FilterError> {
    let allowed = kind.input_levels();
    for column in columns {
        if !allowed.contains(&column.as_str()) {
            return Err(FilterError::InvalidPartitionBy {
                message: format!(
                    "{column} is not a partition column of a {} tree ({})",
                    kind_name(kind),
                    allowed.join(", ")
                ),
            });
        }
    }
    Ok(columns.to_vec())
}

fn kind_name(kind: ResultKind) -> &'static str {
    match kind {
        ResultKind::Gwas => "GWAS",
        ResultKind::Meta => "meta",
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::kind::ResultKind;

    #[test]
    fn threshold_rejects_zero_and_above_one_and_accepts_one() {
        let _logger = capturing_logger();
        let err = FilterPlan::validate("in", "out", 0.0, None, None, None, None, None).unwrap_err();
        assert!(matches!(err, FilterError::InvalidThreshold { .. }));
        let err = FilterPlan::validate(
            "in",
            "out",
            1.0 + f64::EPSILON,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, FilterError::InvalidThreshold { .. }));
        FilterPlan::validate("in", "out", 1.0, None, None, None, None, None).unwrap();
    }

    #[test]
    fn output_equal_to_input_is_refused_before_listing() {
        let err = FilterPlan::validate(
            "/data/gwas",
            "/data/gwas",
            0.05,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, FilterError::OutputIsInput { .. }));
    }

    #[test]
    fn aliased_and_nested_local_roots_are_refused() {
        for (input, output) in [
            ("in", "./in"),
            ("a/../in", "in"),
            ("in", "in/."),
            ("in", "in/nested"),
            ("in/nested", "in"),
        ] {
            let err = FilterPlan::validate(input, output, 0.05, None, None, None, None, None)
                .unwrap_err();
            assert!(
                matches!(err, FilterError::OutputIsInput { .. }),
                "{input} vs {output} must be refused, got {err}"
            );
        }
        FilterPlan::validate("in", "out", 0.05, None, None, None, None, None).unwrap();
        FilterPlan::validate(
            "gs://bucket/in/",
            "gs://bucket/out",
            0.05,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        FilterPlan::validate(
            "gs://bucket/in",
            "gs://bucket/input",
            0.05,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let err = FilterPlan::validate(
            "gs://bucket/in",
            "gs://bucket/in/nested",
            0.05,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, FilterError::OutputIsInput { .. }));
        let err = FilterPlan::validate(
            "gs://bucket/in/",
            "gs://bucket/in",
            0.05,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap_err();
        assert!(matches!(err, FilterError::OutputIsInput { .. }));
    }

    /// A remote root is a storage URI. The expected Hive prefix is built from
    /// the selection without opening a client: `is_directory` is answered by
    /// the stand-in, and `create_storage_backend` is not called.
    #[test]
    fn remote_root_builds_the_hive_prefix_without_a_client() {
        for root in ["gs://bucket/gwas", "s3://bucket/gwas/"] {
            let plan = FilterPlan::validate(
                root,
                "gs://bucket/filtered",
                1e-5,
                Some(vec!["bmi".into()]),
                Some(vec!["aou".into()]),
                Some(vec!["22".into()]),
                None,
                None,
            )
            .unwrap();
            let input = plan.input();
            let storage = PrefixBackend {
                directories: [
                    format!("{input}/sample_set_id=aou"),
                    format!("{input}/sample_set_id=aou/phenotype_id=bmi"),
                    format!("{input}/sample_set_id=aou/phenotype_id=bmi/chrom=22"),
                ]
                .into_iter()
                .collect(),
            };
            let listing = plan.list_partitions_with(&storage).unwrap();
            assert!(listing.missing.is_empty());
            assert_eq!(listing.present.len(), 1);
            assert_eq!(
                listing.present[0].path,
                format!("{input}/sample_set_id=aou/phenotype_id=bmi/chrom=22")
            );
            assert_eq!(listing.present[0].sample_set_id, "aou");
            assert_eq!(listing.present[0].phenotype_id, "bmi");
            assert_eq!(listing.present[0].chrom, "22");
            assert_eq!(listing.present[0].kind, ResultKind::Gwas);
        }
    }

    #[test]
    fn an_absent_selected_directory_is_recorded_and_not_opened() {
        let input = "gs://bucket/gwas";
        let plan = FilterPlan::validate(
            input,
            "gs://bucket/filtered",
            1e-5,
            Some(vec!["bmi".into(), "absent".into()]),
            Some(vec!["aou".into(), "missing-set".into()]),
            Some(vec!["22".into(), "9".into()]),
            None,
            None,
        )
        .unwrap();
        let storage = PrefixBackend {
            directories: [
                format!("{input}/sample_set_id=aou"),
                format!("{input}/sample_set_id=aou/phenotype_id=bmi"),
                format!("{input}/sample_set_id=aou/phenotype_id=bmi/chrom=22"),
                format!("{input}/sample_set_id=other"),
            ]
            .into_iter()
            .collect(),
        };
        let listing = plan.list_partitions_with(&storage).unwrap();
        assert_eq!(listing.present.len(), 1);
        assert_eq!(listing.present[0].chrom, "22");
        let paths: Vec<&str> = listing
            .missing
            .iter()
            .map(|miss| miss.path.as_str())
            .collect();
        assert_eq!(
            paths,
            vec![
                format!("{input}/sample_set_id=aou/phenotype_id=absent"),
                format!("{input}/sample_set_id=aou/phenotype_id=bmi/chrom=9"),
                format!("{input}/sample_set_id=missing-set"),
            ]
        );
        assert!(listing.missing.iter().any(|miss| {
            miss.sample_set_id == "aou" && miss.phenotype_id == "absent" && miss.chrom.is_empty()
        }));
        assert!(listing.missing.iter().any(|miss| {
            miss.sample_set_id == "aou" && miss.phenotype_id == "bmi" && miss.chrom == "9"
        }));
        assert!(listing.missing.iter().any(|miss| {
            miss.sample_set_id == "missing-set"
                && miss.phenotype_id.is_empty()
                && miss.chrom.is_empty()
        }));
        assert!(!listing
            .missing
            .iter()
            .any(|miss| miss.sample_set_id == "other"));
    }

    #[test]
    fn an_omitted_sample_set_is_not_invented() {
        let input = "gs://bucket/gwas";
        let plan = FilterPlan::validate(
            input,
            "gs://bucket/filtered",
            1e-5,
            Some(vec!["bmi".into(), "absent".into()]),
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let storage = ListingBackend {
            children: [
                (
                    input.to_string(),
                    vec!["sample_set_id=mid".into(), "sample_set_id=eur".into()],
                ),
                (
                    format!("{input}/sample_set_id=eur"),
                    vec!["phenotype_id=bmi".into(), "phenotype_id=absent".into()],
                ),
                (
                    format!("{input}/sample_set_id=mid"),
                    vec!["phenotype_id=bmi".into()],
                ),
                (
                    format!("{input}/sample_set_id=eur/phenotype_id=bmi"),
                    vec!["chrom=1".into()],
                ),
                (
                    format!("{input}/sample_set_id=eur/phenotype_id=absent"),
                    vec!["chrom=1".into()],
                ),
                (
                    format!("{input}/sample_set_id=mid/phenotype_id=bmi"),
                    vec!["chrom=1".into()],
                ),
            ]
            .into_iter()
            .collect(),
        };
        let listing = plan.list_partitions_with(&storage).unwrap();
        assert_eq!(listing.present.len(), 3);
        assert_eq!(listing.missing.len(), 1);
        assert_eq!(listing.missing[0].sample_set_id, "mid");
        assert_eq!(listing.missing[0].phenotype_id, "absent");
        assert!(listing.missing[0].chrom.is_empty());
        assert!(listing.missing[0]
            .path
            .ends_with("sample_set_id=mid/phenotype_id=absent"));
    }

    /// One warn per missing requested directory. A phenotype miss and a chrom
    /// miss are two records; the bodies name those paths.
    #[test]
    fn a_missing_phenotype_and_chrom_each_log_one_warn() {
        let logger = capturing_logger();
        assert!(
            std::ptr::eq(
                log::logger() as *const dyn log::Log as *const (),
                logger as *const CapturingLogger as *const ()
            ),
            "the plan tests must own the process logger"
        );
        let owner = std::thread::current().id();

        let input = "gs://bucket/gwas";
        let plan = FilterPlan::validate(
            input,
            "gs://bucket/filtered",
            1e-5,
            Some(vec!["bmi".into(), "absent".into()]),
            Some(vec!["aou".into()]),
            Some(vec!["22".into(), "9".into()]),
            None,
            None,
        )
        .unwrap();
        let storage = PrefixBackend {
            directories: [
                format!("{input}/sample_set_id=aou"),
                format!("{input}/sample_set_id=aou/phenotype_id=bmi"),
                format!("{input}/sample_set_id=aou/phenotype_id=bmi/chrom=22"),
            ]
            .into_iter()
            .collect(),
        };
        let listing = plan.list_partitions_with(&storage).unwrap();
        let phenotype_path = format!("{input}/sample_set_id=aou/phenotype_id=absent");
        let chrom_path = format!("{input}/sample_set_id=aou/phenotype_id=bmi/chrom=9");
        assert_eq!(listing.missing.len(), 2);

        let records = logger.records.lock().expect("log records");
        let warns: Vec<_> = records
            .iter()
            .filter(|record| record.level == log::Level::Warn && record.thread == owner)
            .collect();
        assert_eq!(warns.len(), 2, "one warn per missing directory: {warns:?}");
        assert!(warns
            .iter()
            .any(|record| record.body.contains(&phenotype_path)));
        assert!(warns.iter().any(|record| record.body.contains(&chrom_path)));
    }

    #[test]
    fn an_omitted_selection_with_no_sample_sets_is_unrecognized() {
        let plan = FilterPlan::validate(
            "gs://bucket/gwas",
            "gs://bucket/filtered",
            1e-5,
            None,
            None,
            None,
            None,
            None,
        )
        .unwrap();
        let storage = ListingBackend {
            children: std::collections::BTreeMap::new(),
        };
        // Detection runs before the selection scan. A root with neither
        // sample_set_id= nor phenotype_id= is not a tree.
        let err = plan.list_partitions_with(&storage).unwrap_err();
        assert!(matches!(err, FilterError::UnrecognizedTree { .. }));
    }

    #[derive(Debug)]
    struct CapturedRecord {
        level: log::Level,
        thread: std::thread::ThreadId,
        body: String,
    }

    struct CapturingLogger {
        records: std::sync::Mutex<Vec<CapturedRecord>>,
    }

    impl log::Log for CapturingLogger {
        fn enabled(&self, metadata: &log::Metadata) -> bool {
            metadata.level() <= log::Level::Warn
        }

        fn log(&self, record: &log::Record) {
            if !self.enabled(record.metadata()) {
                return;
            }
            self.records
                .lock()
                .expect("log records")
                .push(CapturedRecord {
                    level: record.level(),
                    thread: std::thread::current().id(),
                    body: record.args().to_string(),
                });
        }

        fn flush(&self) {}
    }

    fn capturing_logger() -> &'static CapturingLogger {
        use std::sync::OnceLock;
        static LOGGER: OnceLock<&'static CapturingLogger> = OnceLock::new();
        LOGGER.get_or_init(|| {
            let logger: &'static CapturingLogger = Box::leak(Box::new(CapturingLogger {
                records: std::sync::Mutex::new(Vec::new()),
            }));
            log::set_logger(logger).expect("plan tests install the process logger");
            log::set_max_level(log::LevelFilter::Warn);
            logger
        })
    }

    struct ListingBackend {
        children: std::collections::BTreeMap<String, Vec<String>>,
    }

    impl StorageBackend for ListingBackend {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(self.children.contains_key(path))
        }

        fn list_directory(
            &self,
            path: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(self.children.get(path).cloned().unwrap_or_default())
        }

        fn is_directory(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            let path = path.trim_end_matches('/');
            Ok(self.children.contains_key(path)
                || self.children.iter().any(|(parent, names)| {
                    names
                        .iter()
                        .any(|name| path == format!("{}/{}", parent.trim_end_matches('/'), name))
                }))
        }

        fn create_dir_all(
            &self,
            _path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }

        fn remove_dir_all(
            &self,
            _path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }

        fn remove_file(&self, _path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }

        fn supports_exact_file_removal(&self) -> bool {
            false
        }

        fn write_file(
            &self,
            _path: &str,
            _data: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }

        fn read_file(
            &self,
            _path: &str,
        ) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(Vec::new())
        }

        fn copy_file_to_local(
            &self,
            _source_path: &str,
            _destination_path: &std::path::Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }

        fn file_exists(
            &self,
            _path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }

        fn has_parquet_files(
            &self,
            _path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }

        fn join_path(&self, base: &str, component: &str) -> String {
            format!("{}/{}", base.trim_end_matches('/'), component)
        }

        fn list_all_objects_with_prefix(
            &self,
            _prefix: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn a_phenotype_root_lists_meta_partitions_without_a_sample_set() {
        let plan = FilterPlan::validate(
            "gs://bucket/meta",
            "gs://bucket/filtered",
            1e-5,
            Some(vec!["bmi".into()]),
            None,
            Some(vec!["22".into()]),
            None,
            None,
        )
        .unwrap();
        let input = plan.input();
        let storage = PrefixBackend {
            directories: [
                format!("{input}/phenotype_id=bmi"),
                format!("{input}/phenotype_id=bmi/chrom=22"),
                format!("{input}/phenotype_id=ldl"),
                format!("{input}/phenotype_id=ldl/chrom=1"),
            ]
            .into_iter()
            .collect(),
        };
        let listing = plan.list_partitions_with(&storage).unwrap();
        assert!(listing.missing.is_empty());
        assert_eq!(listing.present.len(), 1);
        assert_eq!(
            listing.present[0].path,
            format!("{input}/phenotype_id=bmi/chrom=22")
        );
        assert_eq!(listing.present[0].kind, ResultKind::Meta);
        assert!(listing.present[0].sample_set_id.is_empty());
        assert_eq!(listing.present[0].phenotype_id, "bmi");
    }

    #[test]
    fn sample_set_selection_on_a_meta_root_is_refused() {
        let plan = FilterPlan::validate(
            "gs://bucket/meta",
            "gs://bucket/filtered",
            1e-5,
            None,
            Some(vec!["aou".into()]),
            None,
            None,
            None,
        )
        .unwrap();
        let input = plan.input();
        let storage = PrefixBackend {
            directories: [format!("{input}/phenotype_id=bmi")].into_iter().collect(),
        };
        let err = plan.list_partitions_with(&storage).unwrap_err();
        assert!(matches!(err, FilterError::SampleSetOnMeta));
    }

    struct PrefixBackend {
        directories: BTreeSet<String>,
    }

    impl StorageBackend for PrefixBackend {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(self.directories.iter().any(|dir| dir.starts_with(path)))
        }

        fn list_directory(
            &self,
            path: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            let prefix = format!("{}/", path.trim_end_matches('/'));
            let mut names = BTreeSet::new();
            for dir in &self.directories {
                let Some(rest) = dir.strip_prefix(&prefix) else {
                    continue;
                };
                let name = rest.split('/').next().unwrap_or(rest);
                if !name.is_empty() {
                    names.insert(name.to_string());
                }
            }
            Ok(names.into_iter().collect())
        }

        fn is_directory(
            &self,
            path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(self.directories.contains(path))
        }

        fn create_dir_all(
            &self,
            _path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }

        fn remove_dir_all(
            &self,
            _path: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }

        fn remove_file(&self, _path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }

        fn supports_exact_file_removal(&self) -> bool {
            false
        }

        fn write_file(
            &self,
            _path: &str,
            _data: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }

        fn read_file(
            &self,
            _path: &str,
        ) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(Vec::new())
        }

        fn copy_file_to_local(
            &self,
            _source_path: &str,
            _destination_path: &std::path::Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }

        fn file_exists(
            &self,
            _path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }

        fn has_parquet_files(
            &self,
            _path: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }

        fn join_path(&self, base: &str, component: &str) -> String {
            format!("{}/{}", base.trim_end_matches('/'), component)
        }

        fn list_all_objects_with_prefix(
            &self,
            _prefix: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(Vec::new())
        }
    }
}
