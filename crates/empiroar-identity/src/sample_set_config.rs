//! Sample-set configuration parsing, merging, and I/O helpers.
//!
//! Shared by every subcommand that needs to resolve a sample-set CLI surface
//! (`--sample-set-config <JSONL>` + `--sample-set NAME=PATH`) into typed
//! [`MultiAncestrySampleSetConfig`] rows: GWAS, convert (layout
//! optimization), and future VCF/BGEN tooling. Lives at the
//! top-level because the module is not GWAS-specific.
//!
//! The merge helper is a **pure** data operation that returns whatever it
//! merged (possibly empty). Policy decisions like "GWAS requires at least
//! one sample set" live at the call site, not inside the merger — see
//! [`resolve_sample_set_configs`] for the canonical wiring.

use std::collections::{HashMap, HashSet};
use std::error::Error;

use log::{info, warn};
use serde::{Deserialize, Serialize};

use empiroar_storage::{file_exists, read_text_file};

use crate::sample_utils::SampleSet;
use crate::variant_qc_thresholds::VariantQcThresholds;
use crate::variant_utils::ListArgument;

/// Configuration for a single multi-ancestry sample set.
///
/// # LOCO Offsets Root Format
/// The `loco_offsets_root` field expects a path to the run root directory containing
/// the new partitioned LOCO offset structure:
/// `<root>/sample_set_id=<ID>/chrom=<CHR>/phenotype_id=<PHE>/*.parquet`
///
/// Legacy flat directory structures are rejected with an error.
///
/// # Variant QC Filters
/// `variant_qc` carries optional MAC/MAF/missingness thresholds applied per
/// sample set inside the GWAS streaming runner. Absent fields mean "no
/// constraint"; the runner short-circuits its filtering loop when no sample set
/// configures any threshold.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MultiAncestrySampleSetConfig {
    pub sample_set_id: String,
    /// Path to FAM file or sample ID file
    pub sample_set_ids: String,
    #[serde(alias = "loco_offsets_file")]
    pub loco_offsets_root: Option<String>,
    /// Optional sample-set-scoped variant QC thresholds (MAC/MAF/missingness).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub variant_qc: Option<SampleSetVariantQcConfig>,
    /// Ids already read by JSONL parse. `None` means the file has not been
    /// read (a CLI override checks existence only). Skipped by serde so JSONL
    /// neither requires nor emits the field.
    #[serde(default, skip)]
    pub parsed_sample_ids: Option<Vec<String>>,
}

/// Sample-set-scoped variant QC: shared frequency bounds plus an optional
/// variant list.
///
/// The fields stay flat so existing struct literals and field reads keep
/// compiling. [`Self::thresholds`] is the value those fields are: one copy of
/// the bounds, shared with convert and LD. Bounds are inclusive. HWE is
/// intentionally out of scope.
///
/// JSONL stays flat. Serde goes through [`VariantQcJson`].
#[derive(Debug, Clone, Default, PartialEq)]
pub struct SampleSetVariantQcConfig {
    pub min_mac: Option<u32>,
    pub max_mac: Option<u32>,
    pub min_maf: Option<f64>,
    pub max_maf: Option<f64>,
    pub max_missingness: Option<f64>,
    pub variant_list_filter: Option<String>,
}

/// Flat JSONL shape of [`SampleSetVariantQcConfig`].
///
/// Field names are the on-disk keys. `deny_unknown_fields` is why this proxy
/// exists: serde does not combine that attribute with `flatten`. An old
/// `max_missingness` or `variant_list_filter` key is accepted through the
/// alias and is not written back.
#[derive(Debug, Default, PartialEq, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
pub struct VariantQcJson {
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_mac: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_mac: Option<u32>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub min_maf: Option<f64>,
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub max_maf: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "max_missingness"
    )]
    pub max_missing: Option<f64>,
    #[serde(
        default,
        skip_serializing_if = "Option::is_none",
        alias = "variant_list_filter"
    )]
    pub variant_list: Option<String>,
}

impl From<&SampleSetVariantQcConfig> for VariantQcJson {
    fn from(config: &SampleSetVariantQcConfig) -> Self {
        Self {
            min_mac: config.min_mac,
            max_mac: config.max_mac,
            min_maf: config.min_maf,
            max_maf: config.max_maf,
            max_missing: config.max_missingness,
            variant_list: config.variant_list_filter.clone(),
        }
    }
}

impl From<VariantQcJson> for SampleSetVariantQcConfig {
    fn from(json: VariantQcJson) -> Self {
        Self {
            min_mac: json.min_mac,
            max_mac: json.max_mac,
            min_maf: json.min_maf,
            max_maf: json.max_maf,
            max_missingness: json.max_missing,
            variant_list_filter: json.variant_list,
        }
    }
}

impl Serialize for SampleSetVariantQcConfig {
    fn serialize<S: serde::Serializer>(&self, serializer: S) -> Result<S::Ok, S::Error> {
        VariantQcJson::from(self).serialize(serializer)
    }
}

impl<'de> Deserialize<'de> for SampleSetVariantQcConfig {
    fn deserialize<D: serde::Deserializer<'de>>(deserializer: D) -> Result<Self, D::Error> {
        VariantQcJson::deserialize(deserializer).map(Self::from)
    }
}

impl SampleSetVariantQcConfig {
    /// The frequency bounds, without the variant list.
    pub fn thresholds(&self) -> VariantQcThresholds {
        VariantQcThresholds {
            min_mac: self.min_mac,
            max_mac: self.max_mac,
            min_maf: self.min_maf,
            max_maf: self.max_maf,
            max_missingness: self.max_missingness,
        }
    }

    /// True when no threshold and no variant list is configured.
    pub fn is_empty(&self) -> bool {
        self.thresholds().is_empty() && self.variant_list_filter.is_none()
    }

    /// Return a copy with any `None` field filled from `defaults`. Existing
    /// `Some` values take precedence (sample-set-specific values beat
    /// global defaults, mirroring the LOCO root precedence pattern).
    pub fn with_defaults(&self, defaults: &SampleSetVariantQcConfig) -> SampleSetVariantQcConfig {
        let thresholds = self.thresholds().with_defaults(&defaults.thresholds());
        SampleSetVariantQcConfig {
            min_mac: thresholds.min_mac,
            max_mac: thresholds.max_mac,
            min_maf: thresholds.min_maf,
            max_maf: thresholds.max_maf,
            max_missingness: thresholds.max_missingness,
            variant_list_filter: self
                .variant_list_filter
                .clone()
                .or_else(|| defaults.variant_list_filter.clone()),
        }
    }

    /// Validate threshold values for self-consistency.
    ///
    /// Storage contract: a local `variant_list_filter` path is checked
    /// with no setup; a remote path is checked through the process's
    /// accepted storage policy, so an unconfigured process fails with the
    /// named missing-policy error before any store or client is
    /// constructed.
    pub fn validate(&self, sample_set_id: &str) -> Result<(), Box<dyn Error>> {
        self.thresholds()
            .validate(sample_set_id)
            .map_err(|message| -> Box<dyn Error> { message.into() })?;
        if let Some(ref path) = self.variant_list_filter {
            let trimmed = path.trim();
            if trimmed.is_empty() {
                return Err(format!(
                    "Sample set '{}': variant_list_filter cannot be empty",
                    sample_set_id
                )
                .into());
            }
            let argument = crate::variant_utils::classify_list_argument(trimmed)?;
            // A directory is an ld-prune output root or one of its partitions.
            // The resolver names a directory that is neither when the list is
            // loaded. A missing path-shaped value is still a missing file.
            if argument == ListArgument::Absent {
                if crate::variant_utils::looks_like_variant_list_path_candidate(trimmed)
                    && !trimmed.contains(',')
                {
                    return Err(format!(
                        "Sample set '{}': variant_list_filter file does not exist: {}",
                        sample_set_id, trimmed
                    )
                    .into());
                }
                let has_inline_ids = trimmed.split(',').map(str::trim).any(|id| !id.is_empty());
                if !has_inline_ids {
                    return Err(format!(
                        "Sample set '{}': variant_list_filter did not contain any inline variant IDs",
                        sample_set_id
                    )
                    .into());
                }
            }
        }
        Ok(())
    }
}

/// Collection of sample set configurations parsed from JSONL.
#[derive(Debug, Clone)]
pub struct SampleSetConfigurations {
    pub configs: Vec<MultiAncestrySampleSetConfig>,
    pub source_file: String,
}

/// Parse multi-ancestry sample set configurations from a JSONL file.
///
/// Each non-empty, non-comment line is expected to be a JSON object with at
/// least `sample_set_id` and `sample_set_ids` fields.
///
/// Local files need no setup; the JSONL file and each row's
/// `sample_set_ids` path are read through the process's accepted storage
/// policy, so an unconfigured process fails with the named missing-policy
/// error before any store or client is constructed.
pub fn parse_sample_set_configs(
    jsonl_path: &str,
) -> Result<SampleSetConfigurations, Box<dyn Error>> {
    info!(
        "Parsing multi-ancestry sample set configurations from: {}",
        jsonl_path
    );

    if !file_exists(jsonl_path)? {
        return Err(format!("Sample set config file does not exist: {}", jsonl_path).into());
    }

    let content = read_text_file(jsonl_path).map_err(|e| {
        format!(
            "Failed to read sample set config file '{}': {}",
            jsonl_path, e
        )
    })?;

    let mut configs = Vec::new();
    for (line_num, line) in content.lines().enumerate() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }

        let config: MultiAncestrySampleSetConfig = serde_json::from_str(line).map_err(|e| {
            format!(
                "Failed to parse line {} in '{}': {} | Line: '{}'",
                line_num + 1,
                jsonl_path,
                e,
                line,
            )
        })?;

        if line.contains("loco_offsets_file") && !line.contains("loco_offsets_root") {
            warn!(
                "Sample set '{}': 'loco_offsets_file' is deprecated, use 'loco_offsets_root'",
                config.sample_set_id,
            );
        }

        if !file_exists(&config.sample_set_ids)? {
            return Err(format!(
                "Sample set file '{}' for sample_set_id '{}' does not exist",
                config.sample_set_ids, config.sample_set_id,
            )
            .into());
        }

        if let Some(ref qc) = config.variant_qc {
            qc.validate(&config.sample_set_id)?;
        }

        validate_sample_set_partition_id(&config.sample_set_id)?;
        let ids = read_sample_ids_from_file(&config.sample_set_ids)?;
        info!(
            "   Sample set '{}': {} samples",
            config.sample_set_id,
            ids.len(),
        );
        configs.push(MultiAncestrySampleSetConfig {
            parsed_sample_ids: Some(ids),
            ..config
        });
    }

    if configs.is_empty() {
        return Err(format!(
            "No valid sample set configurations found in '{}'",
            jsonl_path
        )
        .into());
    }

    info!("Loaded {} sample set configurations", configs.len());

    Ok(SampleSetConfigurations {
        configs,
        source_file: jsonl_path.to_string(),
    })
}

/// Merge JSONL configurations with CLI overrides (CLI takes priority).
///
/// Preserves insertion order: JSONL configs first (in file order), then
/// any CLI overrides for new IDs appended after. CLI overrides for an
/// existing JSONL ID update in place (do not reorder). The output order
/// is the primary block order consumed by layout optimization, so this
/// guarantee is part of the public contract.
pub fn merge_sample_set_configs(
    jsonl_configs: Option<SampleSetConfigurations>,
    cli_overrides: Vec<MultiAncestrySampleSetConfig>,
) -> Result<Vec<MultiAncestrySampleSetConfig>, Box<dyn Error>> {
    let mut merged: Vec<MultiAncestrySampleSetConfig> = Vec::new();
    let mut index_by_id: HashMap<String, usize> = HashMap::new();

    if let Some(jsonl_configs) = jsonl_configs {
        info!(
            "Loading {} sample sets from JSONL config: {}",
            jsonl_configs.configs.len(),
            jsonl_configs.source_file,
        );
        for config in jsonl_configs.configs {
            info!(
                "   - '{}' from JSONL: {}",
                config.sample_set_id, config.sample_set_ids
            );
            index_by_id.insert(config.sample_set_id.clone(), merged.len());
            merged.push(config);
        }
    }

    if !cli_overrides.is_empty() {
        info!("Applying {} CLI sample set overrides", cli_overrides.len());
        for cli_set in cli_overrides {
            if let Some(&idx) = index_by_id.get(&cli_set.sample_set_id) {
                let existing = &merged[idx];
                warn!(
                    "CLI override: sample_set '{}' replaces JSONL definition",
                    cli_set.sample_set_id,
                );
                warn!("   Old: {}", existing.sample_set_ids);
                warn!("   New: {}", cli_set.sample_set_ids);
                merged[idx] = MultiAncestrySampleSetConfig {
                    sample_set_id: cli_set.sample_set_id.clone(),
                    sample_set_ids: cli_set.sample_set_ids,
                    loco_offsets_root: cli_set
                        .loco_offsets_root
                        .or_else(|| existing.loco_offsets_root.clone()),
                    variant_qc: cli_set.variant_qc.or_else(|| existing.variant_qc.clone()),
                    // The path changed. A CLI override has not read the new
                    // file, so the JSONL vec must not stay attached.
                    parsed_sample_ids: cli_set.parsed_sample_ids,
                };
            } else {
                info!(
                    "   + '{}' from CLI: {}",
                    cli_set.sample_set_id, cli_set.sample_set_ids
                );
                index_by_id.insert(cli_set.sample_set_id.clone(), merged.len());
                merged.push(cli_set);
            }
        }
    }

    if merged.is_empty() {
        log::debug!("Sample set configuration is empty (no JSONL and no CLI overrides supplied)");
    } else {
        info!(
            "Final sample set configuration: {} sample sets",
            merged.len()
        );
        for config in &merged {
            info!("   '{}': {}", config.sample_set_id, config.sample_set_ids);
        }
    }

    Ok(merged)
}

/// Parse the GWAS-/convert-style `--sample-set SAMPLE_SET=PATH` repeatable
/// CLI flag into typed [`MultiAncestrySampleSetConfig`] rows.
///
/// `values` are the raw clap `Vec<String>` of `name=path` strings (one per
/// `--sample-set` occurrence). Each value is split on the first `=`, the
/// file existence is checked, and a config row is emitted with no
/// LOCO / variant_qc fields (those only come from the JSONL).
///
/// A local sample file is checked with no setup; a remote file is checked
/// through the process's accepted storage policy, so an unconfigured
/// process fails with the named missing-policy error before any store or
/// client is constructed.
///
/// Returns an empty `Vec` when `values` is empty; that is not an error
/// here. Use [`resolve_sample_set_configs`] for the full JSONL + CLI
/// resolution choreography.
pub fn parse_cli_sample_set_overrides(
    values: &[String],
) -> Result<Vec<MultiAncestrySampleSetConfig>, Box<dyn Error>> {
    let mut overrides = Vec::with_capacity(values.len());
    for value in values {
        let Some((sample_set_id, sample_file)) = value.split_once('=') else {
            return Err(format!(
                "Invalid --sample-set format: '{}'. Expected: sample_set_id=/path/to/file.fam",
                value
            )
            .into());
        };
        if !file_exists(sample_file).map_err(|e| {
            format!(
                "Failed to validate sample file '{}' for sample_set_id '{}': {}",
                sample_file, sample_set_id, e
            )
        })? {
            return Err(format!(
                "Sample file '{}' for sample_set_id '{}' does not exist",
                sample_file, sample_set_id
            )
            .into());
        }
        validate_sample_set_partition_id(sample_set_id)?;
        overrides.push(MultiAncestrySampleSetConfig {
            sample_set_id: sample_set_id.to_string(),
            sample_set_ids: sample_file.to_string(),
            loco_offsets_root: None,
            variant_qc: None,
            parsed_sample_ids: None,
        });
    }
    Ok(overrides)
}

/// Resolve the combined sample-set CLI surface (`--sample-set-config` +
/// `--sample-set`) into the final merged config list. This is the single
/// entry point consumed by every subcommand that needs sample sets; the
/// parse+merge lives here rather than being inlined in each GWAS code path.
///
/// Every file read the resolution makes goes through the process's
/// accepted storage policy (a local file needs no setup), so an
/// unconfigured process fails with the named missing-policy error before
/// any store or client is constructed.
///
/// Returns an empty `Vec` when nothing is supplied — callers that require
/// at least one configured sample set (e.g. GWAS) must assert on
/// `result.is_empty()` themselves; the convert layout optimizer's no-op
/// fallback specifically relies on the empty case not being a hard error.
pub fn resolve_sample_set_configs(
    jsonl: Option<&str>,
    cli_overrides: &[String],
) -> Result<Vec<MultiAncestrySampleSetConfig>, Box<dyn Error>> {
    let jsonl_configs = jsonl.map(parse_sample_set_configs).transpose()?;
    let cli_configs = parse_cli_sample_set_overrides(cli_overrides)?;
    merge_sample_set_configs(jsonl_configs, cli_configs)
}

/// Convert a list of configs to [`SampleSet`] objects by reading sample IDs
/// from each config's file and intersecting with the master sample index.
///
/// Each sample-file read goes through the process's accepted storage
/// policy (a local file needs no setup), so an unconfigured process fails
/// with the named missing-policy error before any store or client is
/// constructed.
pub fn create_sample_sets_from_configs(
    configs: &[MultiAncestrySampleSetConfig],
    master_index: &crate::sample_utils::SampleIndex,
) -> Result<Vec<SampleSet>, Box<dyn Error>> {
    let mut sample_sets = Vec::new();

    for config in configs {
        let sample_ids = match &config.parsed_sample_ids {
            Some(ids) => ids.clone(),
            None => read_sample_ids_from_file(&config.sample_set_ids)?,
        };
        let sample_set =
            SampleSet::from_sample_ids(&sample_ids, master_index, config.sample_set_id.clone())?;

        info!(
            "   '{}': {} samples",
            sample_set.sample_set_id,
            sample_set.sample_count()
        );
        sample_sets.push(sample_set);
    }

    Ok(sample_sets)
}

/// Read sample IDs from a filter or sample-set file.
///
/// One whitespace split. Two or more fields: keep field 2. One field: keep
/// that token. A one-field line is a successful id here. `read_fam_file`
/// rejects it, because a FAM row needs column 2.
///
/// Empty lines and lines starting with `#` or `//` are skipped. An inline
/// `#` is not stripped: `IND1#note` stays `IND1#note`, and `S4  # note` keeps
/// `#`.
///
/// First-wins applies only to this filter reader: a repeated id is kept once,
/// at its first position. `read_fam_file` does not dedup. It keeps one entry
/// per row, because `.bed` width is the row count, and a repeated column 2
/// is `InvalidData` there.
///
/// A local file is read with no setup; a remote file is read through the
/// process's accepted storage policy, so an unconfigured process fails
/// with the named missing-policy error before any store or client is
/// constructed.
pub fn read_sample_ids_from_file(file_path: &str) -> Result<Vec<String>, Box<dyn Error>> {
    let content = read_text_file(file_path)
        .map_err(|e| format!("Failed to read sample file '{}': {}", file_path, e))?;

    let mut sample_ids = Vec::new();
    let mut seen = HashSet::new();

    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }

        // One whitespace split. Two or more fields: keep field 2. One field: keep it.
        // Do not cut at `#`.
        let mut fields = line.split_whitespace();
        let sample_id = match (fields.next(), fields.next()) {
            (Some(_fid), Some(iid)) => iid.to_string(),
            (Some(only), None) => only.to_string(),
            (None, _) => continue,
        };

        if seen.insert(sample_id.clone()) {
            sample_ids.push(sample_id);
        }
    }

    if sample_ids.is_empty() {
        return Err(format!("No sample IDs found in file: {}", file_path).into());
    }

    Ok(sample_ids)
}

/// Reject an id that cannot be a Hive `sample_set_id` segment. Callers that
/// open a genotype repo must not be the first check.
fn validate_sample_set_partition_id(sample_set_id: &str) -> Result<(), Box<dyn Error>> {
    empiroar_storage::partition_encoding::build_partition_segment(
        empiroar_storage::partition_columns::SAMPLE_SET_ID,
        sample_set_id,
    )
    .map(|_| ())
    .map_err(|e| format!("Invalid sample_set_id '{sample_set_id}': {e}").into())
}

#[cfg(test)]
mod tests {
    use super::*;

    use std::io::Write;
    use tempfile::NamedTempFile;

    // -- read_sample_ids_from_file --

    #[test]
    fn read_plain_sample_ids() {
        let mut f = NamedTempFile::new().unwrap();
        writeln!(f, "sample_1\nsample_2\nsample_3").unwrap();
        let ids = read_sample_ids_from_file(f.path().to_str().unwrap()).unwrap();
        assert_eq!(ids, vec!["sample_1", "sample_2", "sample_3"]);
    }

    #[test]
    fn read_fam_format_uses_second_column() {
        let mut f = NamedTempFile::new().unwrap();
        writeln!(f, "FAM1 IND1 0 0 1 -9").unwrap();
        writeln!(f, "FAM2 IND2 0 0 2 -9").unwrap();
        let ids = read_sample_ids_from_file(f.path().to_str().unwrap()).unwrap();
        assert_eq!(ids, vec!["IND1", "IND2"]);
    }

    #[test]
    fn read_skips_empty_and_comment_lines() {
        let mut f = NamedTempFile::new().unwrap();
        writeln!(
            f,
            "# header comment\n\nsample_1\n// another comment\nsample_2\n"
        )
        .unwrap();
        let ids = read_sample_ids_from_file(f.path().to_str().unwrap()).unwrap();
        assert_eq!(ids, vec!["sample_1", "sample_2"]);
    }

    #[test]
    fn read_empty_file_returns_error() {
        let f = NamedTempFile::new().unwrap();
        let path = f.path().to_str().unwrap();
        let result = read_sample_ids_from_file(path);
        let err = result.expect_err("empty file must error");
        assert!(
            err.to_string().contains(path),
            "error must contain the file path, got: {err}"
        );
    }

    #[test]
    fn read_fam_keeps_hash_inside_individual_id() {
        let mut f = NamedTempFile::new().unwrap();
        writeln!(f, "FAM1 IND1#note 0 0 1").unwrap();
        let ids = read_sample_ids_from_file(f.path().to_str().unwrap()).unwrap();
        assert_eq!(ids, vec!["IND1#note"]);
    }

    #[test]
    fn read_trailing_comment_is_column_two() {
        let mut f = NamedTempFile::new().unwrap();
        writeln!(f, "S4  # missing here").unwrap();
        let ids = read_sample_ids_from_file(f.path().to_str().unwrap()).unwrap();
        assert_eq!(ids, vec!["#"]);
    }

    #[test]
    fn read_sample_ids_first_wins() {
        let mut f = NamedTempFile::new().unwrap();
        writeln!(f, "FAM1 IND1 0 0 1 -9").unwrap();
        writeln!(f, "IND1").unwrap();
        writeln!(f, "FAM2 IND2 0 0 2 -9").unwrap();
        writeln!(f, "IND1").unwrap();
        let ids = read_sample_ids_from_file(f.path().to_str().unwrap()).unwrap();
        assert_eq!(ids, vec!["IND1", "IND2"]);
    }

    #[test]
    fn read_nonexistent_file_returns_error() {
        let result = read_sample_ids_from_file("/nonexistent/path/to/samples.txt");
        assert!(result.is_err());
    }

    // -- merge_sample_set_configs --

    fn make_config(id: &str, path: &str) -> MultiAncestrySampleSetConfig {
        MultiAncestrySampleSetConfig {
            sample_set_id: id.to_string(),
            sample_set_ids: path.to_string(),
            loco_offsets_root: None,
            variant_qc: None,
            parsed_sample_ids: None,
        }
    }

    #[test]
    fn merge_cli_overrides_jsonl() {
        let jsonl = SampleSetConfigurations {
            configs: vec![
                make_config("pop1", "/old/pop1.fam"),
                make_config("pop2", "/old/pop2.fam"),
            ],
            source_file: "test.jsonl".to_string(),
        };
        let cli = vec![make_config("pop1", "/new/pop1.fam")];

        let result = merge_sample_set_configs(Some(jsonl), cli).unwrap();
        let pop1 = result.iter().find(|c| c.sample_set_id == "pop1").unwrap();
        assert_eq!(pop1.sample_set_ids, "/new/pop1.fam");
        assert_eq!(result.len(), 2);
    }

    #[test]
    fn merge_empty_both_returns_empty_vec_not_error() {
        // The empty-config policy was lifted out of the merger; convert's
        // no-op fallback relies on this. GWAS asserts on emptiness at its
        // own call site instead.
        let result = merge_sample_set_configs(None, vec![]).expect("empty merge ok");
        assert!(result.is_empty());
    }

    // -- parse_cli_sample_set_overrides + resolve_sample_set_configs --

    #[test]
    fn parse_cli_overrides_well_formed_value() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\n").unwrap();
        let value = format!("pop1={}", sample_file.path().to_str().unwrap());
        let configs = parse_cli_sample_set_overrides(&[value]).unwrap();
        assert_eq!(configs.len(), 1);
        assert_eq!(configs[0].sample_set_id, "pop1");
    }

    #[test]
    fn parse_cli_overrides_missing_equals_rejects() {
        let err = parse_cli_sample_set_overrides(&["pop1".to_string()]).unwrap_err();
        assert!(err.to_string().contains("Invalid --sample-set format"));
    }

    #[test]
    fn parse_cli_overrides_missing_file_rejects() {
        let err = parse_cli_sample_set_overrides(&["pop1=/nonexistent/file.fam".to_string()])
            .unwrap_err();
        assert!(err.to_string().contains("does not exist"));
    }

    #[test]
    fn parse_cli_overrides_empty_list_is_empty() {
        let configs = parse_cli_sample_set_overrides(&[]).unwrap();
        assert!(configs.is_empty());
    }

    #[test]
    fn resolve_neither_supplied_returns_empty_not_error() {
        let result = resolve_sample_set_configs(None, &[]).unwrap();
        assert!(result.is_empty());
    }

    #[test]
    fn resolve_cli_only() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\n").unwrap();
        let value = format!("popX={}", sample_file.path().to_str().unwrap());
        let configs = resolve_sample_set_configs(None, &[value]).unwrap();
        assert_eq!(configs.len(), 1);
        assert_eq!(configs[0].sample_set_id, "popX");
    }

    #[test]
    fn resolve_jsonl_only() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\n").unwrap();
        let sample_path = sample_file.path().to_str().unwrap();

        let mut jsonl = NamedTempFile::with_suffix(".jsonl").unwrap();
        writeln!(
            jsonl,
            r#"{{"sample_set_id":"popJ","sample_set_ids":"{}"}}"#,
            sample_path,
        )
        .unwrap();

        let configs =
            resolve_sample_set_configs(Some(jsonl.path().to_str().unwrap()), &[]).unwrap();
        assert_eq!(configs.len(), 1);
        assert_eq!(configs[0].sample_set_id, "popJ");
    }

    #[test]
    fn resolve_cli_overrides_jsonl() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\n").unwrap();
        let sample_path = sample_file.path().to_str().unwrap().to_string();

        let mut jsonl = NamedTempFile::with_suffix(".jsonl").unwrap();
        writeln!(
            jsonl,
            r#"{{"sample_set_id":"pop1","sample_set_ids":"{}"}}"#,
            sample_path,
        )
        .unwrap();

        let cli_value = format!("pop1={}", sample_path);
        let configs = resolve_sample_set_configs(
            Some(jsonl.path().to_str().unwrap()),
            std::slice::from_ref(&cli_value),
        )
        .unwrap();
        assert_eq!(configs.len(), 1);
        assert_eq!(configs[0].sample_set_id, "pop1");
    }

    #[test]
    fn merge_cli_only() {
        let cli = vec![make_config("pop1", "/cli/pop1.fam")];
        let result = merge_sample_set_configs(None, cli).unwrap();
        assert_eq!(result.len(), 1);
        assert_eq!(result[0].sample_set_id, "pop1");
    }

    // -- parse_sample_set_configs --

    #[test]
    fn parse_valid_jsonl() {
        // Create sample files that the parser will validate exist
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\nsample2\n").unwrap();
        let sample_path = sample_file.path().to_str().unwrap();

        let mut jsonl = NamedTempFile::with_suffix(".jsonl").unwrap();
        writeln!(
            jsonl,
            r#"{{"sample_set_id":"pop1","sample_set_ids":"{}"}}"#,
            sample_path,
        )
        .unwrap();

        let configs = parse_sample_set_configs(jsonl.path().to_str().unwrap()).unwrap();
        assert_eq!(configs.configs.len(), 1);
        assert_eq!(configs.configs[0].sample_set_id, "pop1");
    }

    #[test]
    fn parse_nonexistent_jsonl_returns_error() {
        let result = parse_sample_set_configs("/nonexistent/config.jsonl");
        assert!(result.is_err());
    }

    #[test]
    fn parse_logs_the_fam_id_count() {
        // A FAM row is one id. `//` is skipped. A repeated IID counts once.
        // `S4  # note` is FID `S4` and IID `#`, so `#` counts and `S4` does not.
        // Six fields, a counted `//` line, or a second SAMPLE_A would be 6, 4,
        // or 4. Parse logs this count; asserting it fails that regression.
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(
            sample_file.path(),
            "FAM1 SAMPLE_A 0 0 1 -9\n// not a sample\nFAM2 SAMPLE_A 0 0 2 -9\nS4  # note\nFAM3 SAMPLE_B 0 0 1 -9\n",
        )
        .unwrap();
        let sample_path = sample_file.path().to_str().unwrap();
        let mut jsonl = NamedTempFile::with_suffix(".jsonl").unwrap();
        writeln!(
            jsonl,
            r#"{{"sample_set_id":"eur","sample_set_ids":"{}"}}"#,
            sample_path,
        )
        .unwrap();

        let configs = parse_sample_set_configs(jsonl.path().to_str().unwrap()).unwrap();
        // The number the parse log line prints, stored on the config. A field
        // count is 6, a counted `//` line is 4, and a second SAMPLE_A is 4.
        assert_eq!(
            configs.configs[0]
                .parsed_sample_ids
                .as_ref()
                .map(|ids| ids.len()),
            Some(3)
        );
    }

    #[test]
    fn parse_cli_overrides_reject_an_id_that_cannot_be_a_partition() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\n").unwrap();
        let path = sample_file.path().to_str().unwrap();
        for id in ["EUR/x", "has space", "", "__HIVE_DEFAULT_PARTITION__"] {
            let value = format!("{id}={path}");
            let err = parse_cli_sample_set_overrides(&[value]).unwrap_err();
            let message = err.to_string();
            assert!(
                message.contains(&format!("Invalid sample_set_id '{id}'")),
                "{message}"
            );
        }
        let legal = format!("eur={path}");
        let configs = parse_cli_sample_set_overrides(&[legal]).unwrap();
        assert_eq!(configs[0].sample_set_id, "eur");
        assert!(configs[0].parsed_sample_ids.is_none());
    }

    #[test]
    fn parse_jsonl_rejects_a_sample_set_id_that_cannot_be_a_partition() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\n").unwrap();
        let sample_path = sample_file.path().to_str().unwrap();
        let mut jsonl = NamedTempFile::with_suffix(".jsonl").unwrap();
        writeln!(
            jsonl,
            r#"{{"sample_set_id":"EUR/x","sample_set_ids":"{}"}}"#,
            sample_path,
        )
        .unwrap();
        let err = parse_sample_set_configs(jsonl.path().to_str().unwrap()).unwrap_err();
        let message = err.to_string();
        assert!(
            message.contains("Invalid sample_set_id 'EUR/x'"),
            "{message}"
        );
    }

    #[test]
    fn parse_empty_jsonl_returns_error() {
        let f = NamedTempFile::with_suffix(".jsonl").unwrap();
        let result = parse_sample_set_configs(f.path().to_str().unwrap());
        assert!(result.is_err());
    }

    // -- variant_qc field --

    #[test]
    fn parse_jsonl_with_variant_qc_thresholds() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\nsample2\n").unwrap();
        let sample_path = sample_file.path().to_str().unwrap();

        let mut jsonl = NamedTempFile::with_suffix(".jsonl").unwrap();
        writeln!(
            jsonl,
            r#"{{"sample_set_id":"pop1","sample_set_ids":"{}","variant_qc":{{"min_mac":5,"max_missing":0.05}}}}"#,
            sample_path,
        )
        .unwrap();

        let configs = parse_sample_set_configs(jsonl.path().to_str().unwrap()).unwrap();
        let qc = configs.configs[0]
            .variant_qc
            .as_ref()
            .expect("variant_qc must deserialize when present");
        assert_eq!(qc.min_mac, Some(5));
        assert_eq!(qc.max_missingness, Some(0.05));
        assert_eq!(qc.min_maf, None);
        assert!(qc.variant_list_filter.is_none());
        let round_trip = serde_json::to_value(qc).unwrap();
        let via_proxy: SampleSetVariantQcConfig =
            serde_json::from_value(round_trip.clone()).unwrap();
        assert_eq!(via_proxy, *qc);
        assert!(round_trip["max_missing"].is_number());
        assert!(round_trip.get("max_missingness").is_none());
        assert!(round_trip.get("variant_qc").is_none());
        assert_eq!(round_trip["min_mac"], 5);
        assert!(round_trip.get("variant_list").is_none());
    }

    #[test]
    fn parse_jsonl_accepts_the_old_variant_qc_keys() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\n").unwrap();
        let sample_path = sample_file.path().to_str().unwrap();
        let mut jsonl = NamedTempFile::with_suffix(".jsonl").unwrap();
        writeln!(
            jsonl,
            r#"{{"sample_set_id":"pop1","sample_set_ids":"{}","variant_qc":{{"max_missingness":0.05,"variant_list_filter":"chr1:1:A:T"}}}}"#,
            sample_path,
        )
        .unwrap();
        let configs = parse_sample_set_configs(jsonl.path().to_str().unwrap()).unwrap();
        let qc = configs.configs[0].variant_qc.as_ref().expect("old keys");
        assert_eq!(qc.max_missingness, Some(0.05));
        assert_eq!(qc.variant_list_filter.as_deref(), Some("chr1:1:A:T"));
    }

    #[test]
    fn parse_jsonl_rejects_an_unknown_variant_qc_key() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\n").unwrap();
        let sample_path = sample_file.path().to_str().unwrap();
        let mut jsonl = NamedTempFile::with_suffix(".jsonl").unwrap();
        writeln!(
            jsonl,
            r#"{{"sample_set_id":"pop1","sample_set_ids":"{}","variant_qc":{{"not_a_threshold":1}}}}"#,
            sample_path,
        )
        .unwrap();
        let error =
            parse_sample_set_configs(jsonl.path().to_str().unwrap()).expect_err("unknown key");
        let message = error.to_string();
        assert!(message.contains("unknown field"), "{message}");
    }

    #[test]
    fn parse_jsonl_without_variant_qc_is_backward_compatible() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "sample1\n").unwrap();
        let sample_path = sample_file.path().to_str().unwrap();

        let mut jsonl = NamedTempFile::with_suffix(".jsonl").unwrap();
        writeln!(
            jsonl,
            r#"{{"sample_set_id":"pop1","sample_set_ids":"{}"}}"#,
            sample_path,
        )
        .unwrap();

        let configs = parse_sample_set_configs(jsonl.path().to_str().unwrap()).unwrap();
        assert!(configs.configs[0].variant_qc.is_none());
    }

    #[test]
    fn merge_cli_path_only_preserves_jsonl_variant_qc() {
        let mut jsonl_entry = make_config("pop1", "/old/pop1.fam");
        jsonl_entry.variant_qc = Some(SampleSetVariantQcConfig {
            min_mac: Some(7),
            ..Default::default()
        });
        jsonl_entry.loco_offsets_root = Some("/loco/root".to_string());

        let jsonl = SampleSetConfigurations {
            configs: vec![jsonl_entry],
            source_file: "test.jsonl".to_string(),
        };
        let cli = vec![make_config("pop1", "/new/pop1.fam")];

        let result = merge_sample_set_configs(Some(jsonl), cli).unwrap();
        let pop1 = result.iter().find(|c| c.sample_set_id == "pop1").unwrap();

        assert_eq!(pop1.sample_set_ids, "/new/pop1.fam");
        assert_eq!(pop1.loco_offsets_root.as_deref(), Some("/loco/root"));
        assert_eq!(
            pop1.variant_qc
                .as_ref()
                .expect("variant_qc preserved")
                .min_mac,
            Some(7),
        );
    }

    #[test]
    fn merge_cli_variant_qc_overrides_jsonl_variant_qc() {
        let mut jsonl_entry = make_config("pop1", "/old/pop1.fam");
        jsonl_entry.variant_qc = Some(SampleSetVariantQcConfig {
            min_mac: Some(7),
            ..Default::default()
        });
        let jsonl = SampleSetConfigurations {
            configs: vec![jsonl_entry],
            source_file: "test.jsonl".to_string(),
        };

        let mut cli_entry = make_config("pop1", "/new/pop1.fam");
        cli_entry.variant_qc = Some(SampleSetVariantQcConfig {
            min_mac: Some(20),
            ..Default::default()
        });

        let result = merge_sample_set_configs(Some(jsonl), vec![cli_entry]).unwrap();
        let pop1 = result.iter().find(|c| c.sample_set_id == "pop1").unwrap();
        assert_eq!(pop1.variant_qc.as_ref().unwrap().min_mac, Some(20));
    }

    #[test]
    fn merge_cli_path_only_preserves_jsonl_variant_list_filter() {
        let sample_file = NamedTempFile::new().unwrap();
        std::fs::write(sample_file.path(), "v1\n").unwrap();
        let list_path = sample_file.path().to_str().unwrap().to_string();

        let mut jsonl_entry = make_config("pop1", "/old/pop1.fam");
        jsonl_entry.variant_qc = Some(SampleSetVariantQcConfig {
            variant_list_filter: Some(list_path.clone()),
            ..Default::default()
        });
        let jsonl = SampleSetConfigurations {
            configs: vec![jsonl_entry],
            source_file: "test.jsonl".to_string(),
        };

        let cli = vec![make_config("pop1", "/new/pop1.fam")];
        let result = merge_sample_set_configs(Some(jsonl), cli).unwrap();
        let pop1 = result.iter().find(|c| c.sample_set_id == "pop1").unwrap();
        assert_eq!(
            pop1.variant_qc
                .as_ref()
                .and_then(|qc| qc.variant_list_filter.as_ref())
                .map(String::as_str),
            Some(list_path.as_str())
        );
    }

    #[test]
    fn merge_cli_variant_qc_overrides_jsonl_variant_list_filter() {
        let list_file_1 = NamedTempFile::new().unwrap();
        let list_file_2 = NamedTempFile::new().unwrap();
        std::fs::write(list_file_1.path(), "v1\n").unwrap();
        std::fs::write(list_file_2.path(), "v2\n").unwrap();
        let list_1 = list_file_1.path().to_str().unwrap().to_string();
        let list_2 = list_file_2.path().to_str().unwrap().to_string();

        let mut jsonl_entry = make_config("pop1", "/old/pop1.fam");
        jsonl_entry.variant_qc = Some(SampleSetVariantQcConfig {
            variant_list_filter: Some(list_1),
            ..Default::default()
        });
        let jsonl = SampleSetConfigurations {
            configs: vec![jsonl_entry],
            source_file: "test.jsonl".to_string(),
        };

        let mut cli_entry = make_config("pop1", "/new/pop1.fam");
        cli_entry.variant_qc = Some(SampleSetVariantQcConfig {
            variant_list_filter: Some(list_2.clone()),
            ..Default::default()
        });

        let result = merge_sample_set_configs(Some(jsonl), vec![cli_entry]).unwrap();
        let pop1 = result.iter().find(|c| c.sample_set_id == "pop1").unwrap();
        assert_eq!(
            pop1.variant_qc
                .as_ref()
                .and_then(|qc| qc.variant_list_filter.as_ref())
                .map(String::as_str),
            Some(list_2.as_str())
        );
    }

    // -- SampleSetVariantQcConfig --

    #[test]
    fn variant_qc_with_defaults_prefers_explicit_over_default() {
        let explicit = SampleSetVariantQcConfig {
            min_mac: Some(15),
            ..Default::default()
        };
        let defaults = SampleSetVariantQcConfig {
            min_mac: Some(5),
            max_missingness: Some(0.1),
            variant_list_filter: Some("/tmp/default_variant_list.txt".to_string()),
            ..Default::default()
        };
        let merged = explicit.with_defaults(&defaults);
        assert_eq!(merged.min_mac, Some(15));
        assert_eq!(merged.max_missingness, Some(0.1));
        assert_eq!(
            merged.variant_list_filter,
            Some("/tmp/default_variant_list.txt".to_string())
        );
    }

    #[test]
    fn variant_qc_validate_rejects_min_above_max_mac() {
        let qc = SampleSetVariantQcConfig {
            min_mac: Some(100),
            max_mac: Some(50),
            ..Default::default()
        };
        assert!(qc.validate("pop1").is_err());
    }

    #[test]
    fn variant_qc_validate_rejects_out_of_range_maf() {
        let qc = SampleSetVariantQcConfig {
            min_maf: Some(0.7),
            ..Default::default()
        };
        assert!(qc.validate("pop1").is_err());
    }

    #[test]
    fn variant_qc_validate_rejects_out_of_range_missingness() {
        let qc = SampleSetVariantQcConfig {
            max_missingness: Some(1.5),
            ..Default::default()
        };
        assert!(qc.validate("pop1").is_err());
    }

    #[test]
    fn variant_qc_validate_rejects_missing_variant_list_file() {
        let qc = SampleSetVariantQcConfig {
            variant_list_filter: Some("/does/not/exist/variant_list.txt".to_string()),
            ..Default::default()
        };
        assert!(qc.validate("pop1").is_err());
    }

    #[test]
    fn variant_qc_validate_defers_a_directory_variant_list_filter_to_the_resolver() {
        let dir = tempfile::tempdir().expect("temp dir");
        let qc = SampleSetVariantQcConfig {
            variant_list_filter: Some(dir.path().to_str().expect("utf8").to_string()),
            ..Default::default()
        };
        qc.validate("pop1")
            .expect("a directory may be an ld-prune output; the resolver decides");
    }

    #[test]
    fn variant_qc_validate_accepts_an_inline_list_longer_than_a_filename() {
        let csv = (1..=40)
            .map(|pos| format!("chr1:{pos}:A:T"))
            .collect::<Vec<_>>()
            .join(",");
        assert!(csv.len() > 255);
        let qc = SampleSetVariantQcConfig {
            variant_list_filter: Some(csv),
            ..Default::default()
        };
        qc.validate("pop1")
            .expect("a long inline list is ids, not a path");
    }

    #[test]
    fn variant_qc_validate_accepts_inline_variant_list_filter() {
        let qc = SampleSetVariantQcConfig {
            variant_list_filter: Some("chr1:1:A:T,chr1:2:G:C".to_string()),
            ..Default::default()
        };
        assert!(qc.validate("pop1").is_ok());
    }

    #[test]
    fn variant_qc_is_empty_when_all_none() {
        assert!(SampleSetVariantQcConfig::default().is_empty());
    }
}
