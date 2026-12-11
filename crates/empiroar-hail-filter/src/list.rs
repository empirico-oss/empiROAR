//! Resolve `--hail-tables` to the tables one process will open.
//!
//! Tokens `{sample_set_id}`, `{callset}`, and `{phenotype_id}` expand before
//! any table is opened. Unknown `{...}`, an unclosed `{`, and `**` are
//! rejected. Empiroar opens the URI the caller wrote after substitution and
//! does not insert a path segment the template left out.
//!
//! A named `.ht` path that is absent, or present with only a stray object, is
//! recorded and skipped. A last-segment glob skips a name that is not a
//! readable table. A glob that matches nothing, and a named list that is
//! entirely absent, are empty listings: the caller writes the sidecar.
//!
//! The listing backend is opened on the directory that contains the tables,
//! not on the glob URI. `create_storage_backend` records that URI as the
//! object-store prefix, and a prefix of `.../phenotype_*.ht` makes
//! `list_directory` of the parent return nothing. After expansion, a remote
//! glob opens on the concrete parent of the first expanded URI.

use std::collections::BTreeSet;

use empiroar_storage::{create_storage_backend, error_is_not_found, is_remote, StorageBackend};
use serde::Serialize;

use crate::error::HailError;

const TOKENS: &[&str] = &["sample_set_id", "callset", "phenotype_id"];

/// One `.ht` directory the run will open.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SelectedTable {
    pub uri: String,
    /// Directory id from the expanded URI. `{phenotype_id}` wins when the
    /// template produced one; otherwise the token between `phenotype_` and
    /// `_exome_results.ht`, or the directory stem.
    pub phenotype_id: String,
    /// True when the directory name matched `phenotype_{id}_exome_results.ht`.
    pub patterned_name: bool,
    /// Template value for this URI, or the single concrete-URI label. Not a
    /// segment parsed back out of the path. Written when `sample_set_id` is a
    /// partition column.
    pub sample_set_id: String,
    /// Template value for `{callset}`, or empty when the template had none.
    pub callset: String,
}

/// A requested `.ht` path that was absent. A glob that matches no name is not
/// a missing table: nothing was requested by name.
#[derive(Debug, Clone, PartialEq, Eq, PartialOrd, Ord, Serialize)]
pub struct MissingTable {
    pub sample_set_id: String,
    /// Template value for `{callset}`, or empty when the template had none.
    pub callset: String,
    pub phenotype_id: String,
    pub path: String,
}

/// Tables the run will open, and the named paths it skipped.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct TableListing {
    pub present: Vec<SelectedTable>,
    pub missing: Vec<MissingTable>,
}

/// Values substituted into `{token}` before a table is opened.
#[derive(Debug, Clone, Copy)]
pub struct TableTemplate<'a> {
    pub sample_set_ids: &'a [String],
    pub callset: &'a str,
    pub phenotype_ids: &'a [String],
}

/// One concrete URI after token substitution, with the values that produced it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct ExpandedUri {
    uri: String,
    sample_set_id: String,
    callset: String,
    phenotype_id: String,
}

/// Classify and list. A named miss is recorded. A glob that matches nothing
/// is an empty listing, the same as every named path being absent.
pub fn resolve_tables(
    hail_tables: &str,
    template: TableTemplate<'_>,
) -> Result<TableListing, HailError> {
    let expanded = expand_template(hail_tables, template)?;
    let open_at = listing_root_of(&expanded)?;
    let storage = create_storage_backend(&open_at).map_err(|error| HailError::Io {
        message: format!("open storage for {open_at}: {error}"),
    })?;
    resolve_expanded(storage.as_ref(), &expanded)
}

/// Directory the store must be rooted at so a glob's parent is listable.
///
/// A remote URI opens the concrete parent of the first expanded URI. A local
/// path opens that URI itself, because the local backend ignores the open URI.
fn listing_root_of(expanded: &[ExpandedUri]) -> Result<String, HailError> {
    let first = expanded.first().ok_or_else(|| HailError::InvalidGlob {
        message: "--hail-tables expanded to no URI".into(),
    })?;
    listing_root(&first.uri)
}

fn listing_root(uri: &str) -> Result<String, HailError> {
    let (parent, _) = split_last(uri)?;
    let open_at = if parent.is_empty() || !is_remote(uri) {
        uri.to_string()
    } else {
        parent.to_string()
    };
    Ok(open_at)
}

#[cfg(test)]
pub(crate) fn resolve_tables_with(
    storage: &dyn StorageBackend,
    hail_tables: &str,
    template: TableTemplate<'_>,
) -> Result<TableListing, HailError> {
    let expanded = expand_template(hail_tables, template)?;
    resolve_expanded(storage, &expanded)
}

fn resolve_expanded(
    storage: &dyn StorageBackend,
    expanded: &[ExpandedUri],
) -> Result<TableListing, HailError> {
    let mut present = Vec::new();
    let mut missing = Vec::new();
    for item in expanded {
        if item.uri.contains('*') {
            let (parent, leaf) = split_last(&item.uri)?;
            let matched = list_glob(storage, parent, leaf)?;
            for table in matched {
                present.push(stamp(table, item));
            }
        } else {
            push_named(storage, item, &mut present, &mut missing)?;
        }
    }
    present.sort_by(|left, right| left.uri.cmp(&right.uri));
    present.dedup_by(|right, left| right.uri == left.uri);
    missing.sort();
    missing.dedup();
    warn_missing(&missing);
    Ok(TableListing { present, missing })
}

fn stamp(mut table: SelectedTable, item: &ExpandedUri) -> SelectedTable {
    table.sample_set_id = item.sample_set_id.clone();
    table.callset = item.callset.clone();
    if !item.phenotype_id.is_empty() {
        table.phenotype_id = item.phenotype_id.clone();
    }
    table
}

fn warn_missing(missing: &[MissingTable]) {
    for item in missing {
        log::warn!("hail table missing, skipped: {}", item.path);
    }
}

fn push_named(
    storage: &dyn StorageBackend,
    item: &ExpandedUri,
    present: &mut Vec<SelectedTable>,
    missing: &mut Vec<MissingTable>,
) -> Result<(), HailError> {
    let (_parent, leaf) = split_last(&item.uri)?;
    match one_table(storage, &item.uri, leaf)? {
        Some(table) => present.push(stamp(table, item)),
        None => {
            let table = stamp(classify(&item.uri, leaf), item);
            missing.push(MissingTable {
                sample_set_id: table.sample_set_id,
                callset: table.callset,
                phenotype_id: table.phenotype_id,
                path: table.uri,
            });
        }
    }
    Ok(())
}

/// Expand `{token}` before any table is opened. A concrete path is unchanged.
pub(crate) fn expand_template(
    hail_tables: &str,
    template: TableTemplate<'_>,
) -> Result<Vec<ExpandedUri>, HailError> {
    let entries = template_entries(hail_tables)?;
    let mut expanded = Vec::new();
    for entry in entries {
        expanded.extend(expand_entry(&entry, template)?);
    }
    if expanded.is_empty() {
        return Err(HailError::InvalidGlob {
            message: "--hail-tables expanded to no URI".into(),
        });
    }
    Ok(expanded)
}

/// Concrete URIs are split on a comma. A glob, before or after substitution,
/// is one pattern and is not split.
fn template_entries(hail_tables: &str) -> Result<Vec<String>, HailError> {
    reject_stars(hail_tables)?;
    let tokens = brace_tokens(hail_tables)?;
    if hail_tables.contains(',') && !hail_tables.contains('*') {
        let mut entries = Vec::new();
        for item in hail_tables.split(',') {
            let uri = item.trim();
            if uri.is_empty() {
                continue;
            }
            reject_stars(uri)?;
            let entry_tokens = brace_tokens(uri)?;
            if entry_tokens != tokens {
                return Err(HailError::InvalidGlob {
                    message: "every --hail-tables entry must use the same {tokens}".into(),
                });
            }
            entries.push(uri.to_string());
        }
        if entries.is_empty() {
            return Err(HailError::InvalidGlob {
                message: "--hail-tables expanded to no URI".into(),
            });
        }
        return Ok(entries);
    }
    Ok(vec![hail_tables.trim().to_string()])
}

fn expand_entry(entry: &str, template: TableTemplate<'_>) -> Result<Vec<ExpandedUri>, HailError> {
    let used = brace_tokens(entry)?;
    require_flags(entry, &used, template)?;
    let callsets = axis(
        "callset",
        used.contains(&"callset"),
        &callset_values(template.callset),
    )?;
    let sample_sets = sample_set_axis(&used, template.sample_set_ids)?;
    let phenotypes = axis(
        "phenotype-id",
        used.contains(&"phenotype_id"),
        template.phenotype_ids,
    )?;
    // Nest in path order: callset, then sample_set_id, then phenotype_id.
    let mut expanded = Vec::new();
    for callset in &callsets {
        for sample_set_id in &sample_sets {
            for phenotype_id in &phenotypes {
                let uri = substitute(entry, sample_set_id, callset, phenotype_id)?;
                split_last(&uri)?;
                expanded.push(ExpandedUri {
                    uri,
                    sample_set_id: sample_set_id.clone(),
                    callset: callset.clone(),
                    phenotype_id: phenotype_id.clone(),
                });
            }
        }
    }
    Ok(expanded)
}

fn require_flags(
    entry: &str,
    used: &BTreeSet<&str>,
    template: TableTemplate<'_>,
) -> Result<(), HailError> {
    if used.contains(&"callset") && template.callset.is_empty() {
        return Err(HailError::InvalidGlob {
            message: format!("{entry} uses {{callset}} but --callset was not set"),
        });
    }
    if !used.contains(&"callset") && !template.callset.is_empty() {
        return Err(HailError::InvalidGlob {
            message: "--callset is set but {callset} is not in --hail-tables".into(),
        });
    }
    if used.contains(&"phenotype_id") && template.phenotype_ids.is_empty() {
        return Err(HailError::InvalidGlob {
            message: format!("{entry} uses {{phenotype_id}} but --phenotype-id was not set"),
        });
    }
    if !used.contains(&"phenotype_id") && !template.phenotype_ids.is_empty() {
        return Err(HailError::InvalidGlob {
            message: "--phenotype-id is set but {phenotype_id} is not in --hail-tables".into(),
        });
    }
    if used.contains(&"sample_set_id") && template.sample_set_ids.is_empty() {
        return Err(HailError::InvalidGlob {
            message: format!("{entry} uses {{sample_set_id}} but --sample-set-id was not set"),
        });
    }
    if !used.contains(&"sample_set_id") && template.sample_set_ids.len() > 1 {
        return Err(HailError::InvalidGlob {
            message: "several --sample-set-id values require {sample_set_id} in --hail-tables"
                .into(),
        });
    }
    Ok(())
}

/// One label when the token is absent. The single concrete-URI label does not
/// rewrite the URI. Several labels without the token are already an error.
fn sample_set_axis(used: &BTreeSet<&str>, values: &[String]) -> Result<Vec<String>, HailError> {
    if used.contains(&"sample_set_id") {
        return nonempty_axis("sample_set_id", values);
    }
    Ok(match values {
        [one] => vec![one.clone()],
        _ => vec![String::new()],
    })
}

fn axis(name: &str, used: bool, values: &[String]) -> Result<Vec<String>, HailError> {
    if !used {
        return Ok(vec![String::new()]);
    }
    nonempty_axis(name, values)
}

fn callset_values(callset: &str) -> Vec<String> {
    if callset.is_empty() {
        Vec::new()
    } else {
        vec![callset.to_string()]
    }
}

fn nonempty_axis(name: &str, values: &[String]) -> Result<Vec<String>, HailError> {
    if values.is_empty() || values.iter().any(|item| item.is_empty()) {
        return Err(HailError::InvalidGlob {
            message: format!("--{name} must name at least one label"),
        });
    }
    Ok(values.to_vec())
}

/// A substituted label is one path segment. `/` would add a segment the
/// template did not name. `*`, `?`, `{`, and `}` would turn the URI into a
/// glob or a second token expansion. Hive charset checks run later, only for
/// columns named in `--partition-by`.
fn path_segment(name: &str, value: &str) -> Result<(), HailError> {
    if value.contains(['/', '\\', '*', '?', '{', '}']) {
        return Err(HailError::InvalidGlob {
            message: format!(
                "--{name} value {value:?} must be one path segment, without / \\ * ? {{ }}"
            ),
        });
    }
    Ok(())
}

fn substitute(
    entry: &str,
    sample_set_id: &str,
    callset: &str,
    phenotype_id: &str,
) -> Result<String, HailError> {
    for (name, value) in [
        ("sample_set_id", sample_set_id),
        ("callset", callset),
        ("phenotype_id", phenotype_id),
    ] {
        if !value.is_empty() {
            path_segment(name, value)?;
        }
    }
    Ok(entry
        .replace("{sample_set_id}", sample_set_id)
        .replace("{callset}", callset)
        .replace("{phenotype_id}", phenotype_id))
}

fn brace_tokens(pattern: &str) -> Result<BTreeSet<&str>, HailError> {
    let bytes = pattern.as_bytes();
    let mut tokens = BTreeSet::new();
    let mut index = 0;
    while index < bytes.len() {
        if bytes[index] != b'{' {
            index += 1;
            continue;
        }
        let start = index + 1;
        let end = pattern[start..]
            .find('}')
            .map(|offset| start + offset)
            .ok_or_else(|| HailError::InvalidGlob {
                message: "unclosed `{` in --hail-tables".into(),
            })?;
        let token = &pattern[start..end];
        if !TOKENS.contains(&token) {
            return Err(HailError::InvalidGlob {
                message: format!(
                    "unknown token {{{token}}}; allowed tokens are {{sample_set_id}}, {{callset}}, {{phenotype_id}}"
                ),
            });
        }
        tokens.insert(token);
        index = end + 1;
    }
    Ok(tokens)
}

fn reject_stars(pattern: &str) -> Result<(), HailError> {
    if pattern.contains("**") {
        return Err(HailError::InvalidGlob {
            message: "`**` is not accepted; `*` matches one path segment".into(),
        });
    }
    Ok(())
}

fn split_last(uri: &str) -> Result<(&str, &str), HailError> {
    let trimmed = uri.trim_end_matches('/');
    let (parent, leaf) = match trimmed.rfind('/') {
        Some(index) => (&trimmed[..index], &trimmed[index + 1..]),
        None => ("", trimmed),
    };
    if leaf.is_empty() {
        return Err(HailError::InvalidGlob {
            message: format!("empty last path segment in {uri}"),
        });
    }
    if parent.contains('*') || parent.contains('?') {
        return Err(HailError::InvalidGlob {
            message: "the glob may only appear in the last path segment".into(),
        });
    }
    Ok((parent, leaf))
}

pub(crate) fn list_glob(
    storage: &dyn StorageBackend,
    parent: &str,
    leaf: &str,
) -> Result<Vec<SelectedTable>, HailError> {
    let children = storage
        .list_directory(parent)
        .map_err(|error| HailError::Io {
            message: format!("list {parent}: {error}"),
        })?;
    let mut matched = Vec::new();
    for name in children {
        let child = name.trim_end_matches('/');
        if child.contains('/') || !glob_match(leaf, child) {
            continue;
        }
        let uri = storage.join_path(parent, child);
        // A matching name that is a file or an empty directory is not a table.
        // `exists` reports NotADirectory when a file sits where a directory was
        // expected; that is a skip, not a failed listing.
        match table_readable(storage, &uri) {
            Ok(true) => {}
            Ok(false) => continue,
            Err(error) => return Err(error),
        }
        matched.push(classify(&uri, child));
    }
    matched.sort_by(|left, right| left.uri.cmp(&right.uri));
    Ok(matched)
}

/// `Ok(None)` is a named path that is absent or not a readable table.
///
/// A prefix is not a table. GCS reports the `.ht` URI present when any object
/// sits under it, including a README or a partial `globals/`. The scan opens
/// the table metadata, the rows metadata, and the globals metadata plus its
/// first part; any of those missing is the same miss as an absent directory.
/// A path that exists and is not a `.ht` directory is still an error.
fn one_table(
    storage: &dyn StorageBackend,
    uri: &str,
    leaf: &str,
) -> Result<Option<SelectedTable>, HailError> {
    let table = classify(uri, leaf);
    let present = storage.exists(&table.uri).map_err(|error| HailError::Io {
        message: format!("stat {}: {error}", table.uri),
    })?;
    if !present {
        return Ok(None);
    }
    if !table_readable(storage, &table.uri)? {
        if table.uri.ends_with(".ht") {
            return Ok(None);
        }
        return Err(HailError::InvalidGlob {
            message: format!(
                "{uri} is neither a .ht directory nor a directory containing metadata.json.gz"
            ),
        });
    }
    Ok(Some(table))
}

/// Objects the scan opens before the first row part: table metadata, rows
/// metadata, and the globals metadata plus its first part. A prefix with only
/// a README, or a globals directory whose part is absent, is not readable.
fn table_readable(storage: &dyn StorageBackend, uri: &str) -> Result<bool, HailError> {
    let table_meta = storage.join_path(uri, "metadata.json.gz");
    let rows_meta = storage.join_path(uri, "rows/metadata.json.gz");
    if !object_exists(storage, &table_meta)? || !object_exists(storage, &rows_meta)? {
        return Ok(false);
    }
    let globals_meta = storage.join_path(uri, "globals/metadata.json.gz");
    if !object_exists(storage, &globals_meta)? {
        return Ok(false);
    }
    let part = first_globals_part(storage, &globals_meta)?;
    let Some(part) = part else {
        return Ok(false);
    };
    object_exists(storage, &globals_part_path(storage, uri, &part))
}

fn object_exists(storage: &dyn StorageBackend, path: &str) -> Result<bool, HailError> {
    match storage.exists(path) {
        Ok(present) => Ok(present),
        // A file where a directory was expected is not a table. The kind is
        // on the chain: the message includes the path, so a permission
        // failure for a name that contains "Not a directory" must still fail.
        Err(error) if io_kind_is(error.as_ref(), std::io::ErrorKind::NotADirectory) => Ok(false),
        Err(error) => Err(HailError::Io {
            message: format!("stat {path}: {error}"),
        }),
    }
}

fn io_kind_is(error: &(dyn std::error::Error + 'static), kind: std::io::ErrorKind) -> bool {
    let mut current = Some(error);
    while let Some(source) = current {
        if source
            .downcast_ref::<std::io::Error>()
            .is_some_and(|io_error| io_error.kind() == kind)
        {
            return true;
        }
        current = source.source();
    }
    false
}

/// First `_partFiles` entry. `Ok(None)` is metadata with no part list.
/// A gzip or JSON failure is an IO error. Absence was already classified
/// by `exists`.
fn first_globals_part(
    storage: &dyn StorageBackend,
    meta_path: &str,
) -> Result<Option<String>, HailError> {
    let bytes = match storage.read_file(meta_path) {
        Ok(bytes) => bytes,
        Err(error) if error_is_not_found(error.as_ref()) => return Ok(None),
        Err(error) => {
            return Err(HailError::Io {
                message: format!("read {meta_path}: {error}"),
            });
        }
    };
    let mut text = String::new();
    std::io::Read::read_to_string(
        &mut flate2::read::GzDecoder::new(bytes.as_slice()),
        &mut text,
    )
    .map_err(|error| HailError::Io {
        message: format!("gunzip {meta_path}: {error}"),
    })?;
    let value: serde_json::Value = serde_json::from_str(&text).map_err(|error| HailError::Io {
        message: format!("json {meta_path}: {error}"),
    })?;
    Ok(value
        .get("_partFiles")
        .and_then(serde_json::Value::as_array)
        .and_then(|files| files.first())
        .and_then(serde_json::Value::as_str)
        .map(str::to_string))
}

fn globals_part_path(storage: &dyn StorageBackend, table: &str, part: &str) -> String {
    let component = storage.join_path(table, "globals");
    let parts = storage.join_path(&component, "parts");
    storage.join_path(&parts, part)
}

fn classify(uri: &str, leaf: &str) -> SelectedTable {
    let name = leaf.trim_end_matches('/');
    if let Some(id) = phenotype_id_from_name(name) {
        return SelectedTable {
            uri: uri.trim_end_matches('/').to_string(),
            phenotype_id: id,
            patterned_name: true,
            sample_set_id: String::new(),
            callset: String::new(),
        };
    }
    let stem = name.strip_suffix(".ht").unwrap_or(name);
    SelectedTable {
        uri: uri.trim_end_matches('/').to_string(),
        phenotype_id: stem.to_string(),
        patterned_name: false,
        sample_set_id: String::new(),
        callset: String::new(),
    }
}

fn phenotype_id_from_name(name: &str) -> Option<String> {
    let rest = name.strip_prefix("phenotype_")?;
    let id = rest.strip_suffix("_exome_results.ht")?;
    if id.is_empty() || id.contains('/') {
        return None;
    }
    Some(id.to_string())
}

/// `*` matches any run of characters inside one segment. `?` matches one.
fn glob_match(pattern: &str, name: &str) -> bool {
    glob_rec(pattern.as_bytes(), name.as_bytes())
}

fn glob_rec(pattern: &[u8], name: &[u8]) -> bool {
    let mut pi = 0;
    let mut ni = 0;
    let mut star_p = None;
    let mut star_n = 0;
    while ni < name.len() {
        if pi < pattern.len() && (pattern[pi] == b'?' || pattern[pi] == name[ni]) {
            pi += 1;
            ni += 1;
        } else if pi < pattern.len() && pattern[pi] == b'*' {
            star_p = Some(pi);
            star_n = ni;
            pi += 1;
        } else if let Some(saved) = star_p {
            pi = saved + 1;
            star_n += 1;
            ni = star_n;
        } else {
            return false;
        }
    }
    while pi < pattern.len() && pattern[pi] == b'*' {
        pi += 1;
    }
    pi == pattern.len()
}

/// Comma-separated chromosomes. `1` and `chr1` are both accepted.
pub fn parse_chromosomes(raw: Option<&str>) -> Result<Option<Vec<String>>, HailError> {
    let Some(raw) = raw else {
        return Ok(None);
    };
    let chromosomes: Vec<String> = raw
        .split(',')
        .map(str::trim)
        .filter(|item| !item.is_empty())
        .map(str::to_string)
        .collect();
    if chromosomes.is_empty() {
        return Ok(None);
    }
    Ok(Some(chromosomes))
}

/// Comma-separated labels, in the order given. Empty tokens are dropped.
/// A repeated label is one label. Path-segment checks run at substitution.
pub fn parse_labels(raw: &str) -> Result<Vec<String>, HailError> {
    let mut labels = Vec::new();
    let mut seen = BTreeSet::new();
    for item in raw.split(',') {
        let label = item.trim();
        if label.is_empty() || !seen.insert(label.to_string()) {
            continue;
        }
        labels.push(label.to_string());
    }
    Ok(labels)
}

/// Hive columns the hail writer may put in the path. Empty is a flat directory.
pub fn parse_partition_by(raw: &str) -> Result<Vec<String>, HailError> {
    if raw.is_empty() {
        return Ok(Vec::new());
    }
    const ALLOWED: &[&str] = &["sample_set_id", "callset", "phenotype_id", "chrom"];
    let mut columns = Vec::new();
    for item in raw.split(',') {
        let name = item.trim();
        if name.is_empty() {
            continue;
        }
        if !ALLOWED.contains(&name) {
            return Err(HailError::InvalidPartitionBy {
                message: format!(
                    "{name} is not one of sample_set_id, callset, phenotype_id, chrom"
                ),
            });
        }
        if columns.iter().any(|seen| seen == name) {
            return Err(HailError::InvalidPartitionBy {
                message: format!("{name} is repeated"),
            });
        }
        columns.push(name.to_string());
    }
    Ok(columns)
}

/// Fail when a partition column has no template value to write, or when a
/// value that will be written is outside the Hive charset.
pub fn require_partition_values(
    columns: &[String],
    sample_set_id: &str,
    callset: &str,
    phenotype_id: &str,
) -> Result<(), HailError> {
    if columns.iter().any(|column| column == "sample_set_id") && sample_set_id.is_empty() {
        return Err(HailError::InvalidPartitionBy {
            message: "partition-by includes sample_set_id but the value is empty; pass --sample-set-id or {sample_set_id}".into(),
        });
    }
    if columns.iter().any(|column| column == "callset") && callset.is_empty() {
        return Err(HailError::InvalidPartitionBy {
            message:
                "partition-by includes callset but the value is empty; pass {callset} and --callset"
                    .into(),
        });
    }
    for (column, value) in [
        ("sample_set_id", sample_set_id),
        ("callset", callset),
        ("phenotype_id", phenotype_id),
    ] {
        if columns.iter().any(|name| name == column) && !value.is_empty() {
            // `build_partition_segment` also rejects the null sentinel. Doing
            // it here keeps that failure before `RunSession::open`.
            if value == empiroar_storage::partition_encoding::HIVE_DEFAULT_PARTITION {
                return Err(HailError::InvalidPartitionBy {
                    message: format!(
                        "partition {column}={value} is reserved for a null Hive value"
                    ),
                });
            }
            empiroar_storage::partition_encoding::validate_partition_value(value).map_err(
                |error| HailError::InvalidPartitionBy {
                    message: format!("partition {column}={value}: {error}"),
                },
            )?;
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_storage::{configure_storage_policy, ObjectStoreBackend, StorageWorkers};
    use flate2::write::GzEncoder;
    use flate2::Compression;
    use futures::executor::block_on;
    use object_store::memory::InMemory;
    use object_store::path::Path as ObjectPath;
    use object_store::{ObjectStoreExt, PutPayload};
    use std::io::Write;
    use std::sync::Arc;

    fn labels(raw: &str) -> Vec<String> {
        parse_labels(raw).expect("labels")
    }

    fn template<'a>(
        sample_set_ids: &'a [String],
        callset: &'a str,
        phenotype_ids: &'a [String],
    ) -> TableTemplate<'a> {
        TableTemplate {
            sample_set_ids,
            callset,
            phenotype_ids,
        }
    }

    fn gcs_backend(root: &str, keys: &[&str]) -> ObjectStoreBackend {
        configure_storage_policy(&StorageWorkers::from_call_site(2).expect("positive"))
            .expect("storage policy");
        let store = Arc::new(InMemory::new());
        for key in keys {
            block_on(store.put(&ObjectPath::from(*key), PutPayload::from_static(b"x")))
                .expect("seed");
            // A table seed is the table metadata. The scan also opens the rows
            // metadata and the globals metadata plus its first part.
            if let Some(table) = key.strip_suffix("/metadata.json.gz") {
                let globals = gzip_bytes(b"{\"_partFiles\":[\"part-0\"]}");
                for sibling in [
                    format!("{table}/rows/metadata.json.gz"),
                    format!("{table}/globals/metadata.json.gz"),
                ] {
                    block_on(store.put(
                        &ObjectPath::from(sibling),
                        PutPayload::from(globals.clone()),
                    ))
                    .expect("seed sibling");
                }
                block_on(store.put(
                    &ObjectPath::from(format!("{table}/globals/parts/part-0")),
                    PutPayload::from_static(b"part"),
                ))
                .expect("seed globals part");
            }
        }
        ObjectStoreBackend::over_store(store, root).expect("gs root")
    }

    /// Table metadata, rows metadata, and globals metadata, with the globals
    /// part named and not written. The prefix exists; the scan's first globals
    /// object does not.
    fn partial_table_backend(root: &str) -> ObjectStoreBackend {
        configure_storage_policy(&StorageWorkers::from_call_site(2).expect("positive"))
            .expect("storage policy");
        let store = Arc::new(InMemory::new());
        let table = "ht/EUR/phenotype_1_exome_results.ht";
        let globals = gzip_bytes(b"{\"_partFiles\":[\"part-0\"]}");
        for key in [
            format!("{table}/metadata.json.gz"),
            format!("{table}/rows/metadata.json.gz"),
            format!("{table}/globals/metadata.json.gz"),
        ] {
            let payload = if key.ends_with("globals/metadata.json.gz") {
                PutPayload::from(globals.clone())
            } else {
                PutPayload::from_static(b"x")
            };
            block_on(store.put(&ObjectPath::from(key), payload)).expect("seed");
        }
        ObjectStoreBackend::over_store(store, root).expect("gs root")
    }

    fn gzip_bytes(bytes: &[u8]) -> Vec<u8> {
        let mut encoder = GzEncoder::new(Vec::new(), Compression::default());
        encoder.write_all(bytes).expect("gzip");
        encoder.finish().expect("finish gzip")
    }

    #[test]
    fn gs_glob_lists_sibling_tables_when_the_backend_is_rooted_at_the_glob() {
        // create_storage_backend(glob) records the glob as the store prefix.
        // Listing the parent must still see the sibling `.ht` directories.
        let root = "gs://example-bucket/v8/ht/exome/EUR/phenotype_*_exome_results.ht";
        let storage = gcs_backend(
            root,
            &[
                "v8/ht/exome/EUR/phenotype_1_exome_results.ht/metadata.json.gz",
                "v8/ht/exome/EUR/phenotype_2_exome_results.ht/metadata.json.gz",
                "v8/ht/exome/EUR/notes.txt",
            ],
        );
        let sample_sets = labels("EUR");
        let listing =
            resolve_tables_with(&storage, root, template(&sample_sets, "", &[])).expect("glob");
        let tables = listing.present;
        let ids: Vec<_> = tables
            .iter()
            .map(|table| table.phenotype_id.as_str())
            .collect();
        assert_eq!(ids, ["1", "2"]);
        assert!(tables.iter().all(|table| table.uri.starts_with("gs://")));
        assert!(tables.iter().all(|table| table.sample_set_id == "EUR"));
    }

    #[test]
    fn gs_glob_lists_when_the_backend_is_rooted_at_the_parent() {
        let parent = "gs://example-bucket/v8/ht/exome/EUR";
        let storage = gcs_backend(
            parent,
            &[
                "v8/ht/exome/EUR/phenotype_9_exome_results.ht/metadata.json.gz",
                "v8/ht/exome/EUR/phenotype_10_exome_results.ht/metadata.json.gz",
            ],
        );
        let pattern = format!("{parent}/phenotype_*_exome_results.ht");
        let sample_sets = labels("EUR");
        let listing =
            resolve_tables_with(&storage, &pattern, template(&sample_sets, "", &[])).expect("glob");
        let tables = listing.present;
        let ids: Vec<_> = tables
            .iter()
            .map(|table| table.phenotype_id.as_str())
            .collect();
        assert_eq!(ids, ["10", "9"]);
    }

    #[test]
    fn glob_matches_the_full_child_name() {
        assert!(glob_match(
            "phenotype_*_exome_results.ht",
            "phenotype_1740555_exome_results.ht"
        ));
        assert!(!glob_match(
            "phenotype_*_exome_results.ht",
            "phenotype_1740555_exome_results.ht/extra"
        ));
        assert!(!glob_match("phenotype_*.ht", "other.ht"));
    }

    #[test]
    fn a_comma_separated_list_opens_each_concrete_table() {
        let root = "gs://example-bucket/v8/ht/exome/EUR";
        let storage = gcs_backend(
            root,
            &[
                "v8/ht/exome/EUR/phenotype_1_exome_results.ht/metadata.json.gz",
                "v8/ht/exome/EUR/phenotype_2_exome_results.ht/metadata.json.gz",
            ],
        );
        let listed =
            format!("{root}/phenotype_1_exome_results.ht,{root}/phenotype_2_exome_results.ht");
        let sample_sets = labels("EUR");
        let listing =
            resolve_tables_with(&storage, &listed, template(&sample_sets, "", &[])).expect("list");
        let tables = listing.present;
        let ids: Vec<_> = tables
            .iter()
            .map(|table| table.phenotype_id.as_str())
            .collect();
        assert_eq!(ids, ["1", "2"]);
        assert!(tables.iter().all(|table| table.sample_set_id == "EUR"));
    }

    #[test]
    fn a_named_absent_path_is_recorded_and_a_present_sibling_is_opened() {
        let root = "gs://example-bucket/v8/ht/exome/EUR";
        let storage = gcs_backend(
            root,
            &["v8/ht/exome/EUR/phenotype_1_exome_results.ht/metadata.json.gz"],
        );
        let listed =
            format!("{root}/phenotype_1_exome_results.ht,{root}/phenotype_9_exome_results.ht");
        let sample_sets = labels("EUR");
        let listing =
            resolve_tables_with(&storage, &listed, template(&sample_sets, "", &[])).expect("skip");
        assert_eq!(listing.present.len(), 1);
        assert_eq!(listing.present[0].phenotype_id, "1");
        assert_eq!(listing.present[0].sample_set_id, "EUR");
        assert_eq!(listing.missing.len(), 1);
        assert_eq!(listing.missing[0].sample_set_id, "EUR");
        assert_eq!(listing.missing[0].callset, "");
        assert_eq!(listing.missing[0].phenotype_id, "9");
        assert!(listing.missing[0]
            .path
            .ends_with("phenotype_9_exome_results.ht"));
    }

    #[test]
    fn every_named_path_absent_is_a_skip_not_nothing_selected() {
        let root = "gs://example-bucket/v8/ht/exome/EUR";
        let storage = gcs_backend(root, &[]);
        let listed = format!("{root}/phenotype_9_exome_results.ht");
        let sample_sets = labels("EUR");
        let listing = resolve_tables_with(&storage, &listed, template(&sample_sets, "", &[]))
            .expect("named miss is a skip");
        assert!(listing.present.is_empty());
        assert_eq!(listing.missing.len(), 1);
        assert!(listing.missing[0]
            .path
            .ends_with("phenotype_9_exome_results.ht"));
    }

    #[test]
    fn an_empty_glob_is_an_empty_listing() {
        let root = "gs://example-bucket/v8/ht/exome/EUR";
        let storage = gcs_backend(root, &[]);
        let pattern = format!("{root}/phenotype_*_missing.ht");
        let sample_sets = labels("EUR");
        let listing = resolve_tables_with(&storage, &pattern, template(&sample_sets, "", &[]))
            .expect("empty glob");
        assert!(listing.present.is_empty());
        assert!(listing.missing.is_empty(), "a glob names no path");
    }

    #[test]
    fn a_prefix_with_only_a_readme_is_a_named_miss() {
        let root = "gs://example-bucket/v8/ht/exome/EUR";
        let storage = gcs_backend(
            root,
            &[
                "v8/ht/exome/EUR/phenotype_1_exome_results.ht/metadata.json.gz",
                "v8/ht/exome/EUR/phenotype_19_exome_results.ht/README.txt",
            ],
        );
        let listed =
            format!("{root}/phenotype_1_exome_results.ht,{root}/phenotype_19_exome_results.ht");
        let sample_sets = labels("EUR");
        let listing =
            resolve_tables_with(&storage, &listed, template(&sample_sets, "", &[])).expect("skip");
        assert_eq!(listing.present.len(), 1);
        assert_eq!(listing.present[0].phenotype_id, "1");
        assert_eq!(listing.missing.len(), 1);
        assert_eq!(listing.missing[0].phenotype_id, "19");
        assert_eq!(listing.missing[0].sample_set_id, "EUR");
    }

    #[test]
    fn repeated_sample_set_id_is_one_label() {
        let sample_sets = parse_labels("EUR, AFR,EUR").expect("labels");
        assert_eq!(sample_sets, ["EUR", "AFR"]);
    }

    #[test]
    fn four_uri_template_expands_in_path_order() {
        let template_uri =
            "gs://example-bucket/v8/ht/{callset}/{sample_set_id}/phenotype_{phenotype_id}_exome_results.ht";
        let sample_sets = labels("AFR,EUR");
        let phenotypes = labels("SS_834,RE_460");
        let expanded = expand_template(template_uri, template(&sample_sets, "exome", &phenotypes))
            .expect("four uris");
        let uris: Vec<_> = expanded.iter().map(|item| item.uri.as_str()).collect();
        assert_eq!(
            uris,
            [
                "gs://example-bucket/v8/ht/exome/AFR/phenotype_SS_834_exome_results.ht",
                "gs://example-bucket/v8/ht/exome/AFR/phenotype_RE_460_exome_results.ht",
                "gs://example-bucket/v8/ht/exome/EUR/phenotype_SS_834_exome_results.ht",
                "gs://example-bucket/v8/ht/exome/EUR/phenotype_RE_460_exome_results.ht",
            ]
        );
        assert!(expanded.iter().all(|item| item.callset == "exome"));
    }

    #[test]
    fn four_uri_template_opens_each_present_table() {
        let template_uri =
            "gs://example-bucket/v8/ht/{callset}/{sample_set_id}/phenotype_{phenotype_id}_exome_results.ht";
        let storage = gcs_backend(
            "gs://example-bucket/v8/ht",
            &[
                "v8/ht/exome/AFR/phenotype_SS_834_exome_results.ht/metadata.json.gz",
                "v8/ht/exome/AFR/phenotype_RE_460_exome_results.ht/metadata.json.gz",
                "v8/ht/exome/EUR/phenotype_SS_834_exome_results.ht/metadata.json.gz",
                "v8/ht/exome/EUR/phenotype_RE_460_exome_results.ht/metadata.json.gz",
            ],
        );
        let sample_sets = labels("AFR,EUR");
        let phenotypes = labels("SS_834,RE_460");
        let listing = resolve_tables_with(
            &storage,
            template_uri,
            template(&sample_sets, "exome", &phenotypes),
        )
        .expect("four tables");
        let pairs: Vec<_> = listing
            .present
            .iter()
            .map(|table| (table.sample_set_id.as_str(), table.phenotype_id.as_str()))
            .collect();
        assert_eq!(
            pairs,
            [
                ("AFR", "RE_460"),
                ("AFR", "SS_834"),
                ("EUR", "RE_460"),
                ("EUR", "SS_834"),
            ]
        );
        assert!(listing.present.iter().all(|table| table.callset == "exome"));
        assert!(listing.missing.is_empty());
    }

    #[test]
    fn a_concrete_uri_is_opened_as_written() {
        let named = "gs://bucket/v8/ht/exome/EUR/phenotype_1_exome_results.ht";
        let storage = gcs_backend(
            named,
            &["v8/ht/exome/EUR/phenotype_1_exome_results.ht/metadata.json.gz"],
        );
        let sample_sets = labels("EUR");
        let listing = resolve_tables_with(&storage, named, template(&sample_sets, "", &[]))
            .expect("as written");
        assert_eq!(listing.present.len(), 1);
        assert_eq!(listing.present[0].uri, named);
        assert_eq!(listing.present[0].sample_set_id, "EUR");
        assert!(listing.missing.is_empty());
    }

    #[test]
    fn one_sample_set_id_without_the_token_does_not_rewrite_the_uri() {
        let named = "gs://bucket/concrete/phenotype_1_exome_results.ht";
        let storage = gcs_backend(
            named,
            &["concrete/phenotype_1_exome_results.ht/metadata.json.gz"],
        );
        let sample_sets = labels("AFR");
        let listing = resolve_tables_with(&storage, named, template(&sample_sets, "", &[]))
            .expect("label only");
        assert_eq!(listing.present[0].uri, named);
        assert_eq!(listing.present[0].sample_set_id, "AFR");
    }

    #[test]
    fn several_sample_set_ids_without_the_token_are_an_error() {
        let named = "gs://bucket/concrete/phenotype_1_exome_results.ht";
        let sample_sets = labels("AFR,EUR");
        let err = expand_template(named, template(&sample_sets, "", &[]))
            .expect_err("must not fan a concrete path");
        assert!(err.to_string().contains("{sample_set_id}"), "{err}");
    }

    #[test]
    fn a_token_without_its_flag_is_an_error() {
        let err = expand_template("gs://bucket/{callset}/table.ht", template(&[], "", &[]))
            .expect_err("no callset");
        assert!(err.to_string().contains("--callset"), "{err}");

        let err = expand_template(
            "gs://bucket/phenotype_{phenotype_id}.ht",
            template(&[], "", &[]),
        )
        .expect_err("no phenotype");
        assert!(err.to_string().contains("--phenotype-id"), "{err}");

        let err = expand_template(
            "gs://bucket/{sample_set_id}/table.ht",
            template(&[], "", &[]),
        )
        .expect_err("no sample set");
        assert!(err.to_string().contains("--sample-set-id"), "{err}");
    }

    #[test]
    fn a_flag_whose_token_is_absent_is_an_error() {
        let named = "gs://bucket/concrete/table.ht";
        let err = expand_template(named, template(&[], "exome", &[])).expect_err("unused callset");
        assert!(err.to_string().contains("{callset}"), "{err}");
        let phenotypes = labels("SS_834");
        let err =
            expand_template(named, template(&[], "", &phenotypes)).expect_err("unused phenotype");
        assert!(err.to_string().contains("{phenotype_id}"), "{err}");
    }

    #[test]
    fn ancestry_token_is_rejected() {
        let err = expand_template("gs://bucket/{ancestry}/table.ht", template(&[], "", &[]))
            .expect_err("unknown token");
        assert!(err.to_string().contains("{ancestry}"), "{err}");
        assert!(
            expand_template("gs://bucket/{callset", template(&[], "", &[])).is_err(),
            "unclosed brace"
        );
        assert!(expand_template("gs://bucket/**/table.ht", template(&[], "", &[])).is_err());
    }

    #[test]
    fn one_of_two_expanded_uris_missing_is_a_skip() {
        let template_uri = "gs://bucket/ht/{sample_set_id}/phenotype_1_exome_results.ht";
        let storage = gcs_backend(
            "gs://bucket/ht",
            &["ht/AFR/phenotype_1_exome_results.ht/metadata.json.gz"],
        );
        let sample_sets = labels("AFR,EUR");
        let listing = resolve_tables_with(&storage, template_uri, template(&sample_sets, "", &[]))
            .expect("skip the absent label");
        assert_eq!(listing.present.len(), 1);
        assert_eq!(listing.present[0].sample_set_id, "AFR");
        assert_eq!(listing.missing.len(), 1);
        assert_eq!(listing.missing[0].sample_set_id, "EUR");
        assert!(listing.missing[0]
            .path
            .ends_with("EUR/phenotype_1_exome_results.ht"));
    }

    #[test]
    fn every_expanded_named_uri_missing_is_a_success_shaped_listing() {
        let template_uri =
            "gs://bucket/ht/{callset}/{sample_set_id}/phenotype_{phenotype_id}_exome_results.ht";
        let storage = gcs_backend("gs://bucket/ht", &[]);
        let sample_sets = labels("AFR,EUR");
        let phenotypes = labels("SS_834");
        let listing = resolve_tables_with(
            &storage,
            template_uri,
            template(&sample_sets, "exome", &phenotypes),
        )
        .expect("named misses stay a listing");
        assert!(listing.present.is_empty());
        assert_eq!(listing.missing.len(), 2);
        assert_eq!(listing.missing[0].sample_set_id, "AFR");
        assert_eq!(listing.missing[0].callset, "exome");
        assert_eq!(listing.missing[1].sample_set_id, "EUR");
    }

    #[test]
    fn a_glob_that_matches_nothing_is_an_empty_listing() {
        let template_uri = "gs://bucket/ht/{sample_set_id}/phenotype_*_exome_results.ht";
        let storage = gcs_backend("gs://bucket/ht", &[]);
        let sample_sets = labels("AFR");
        let listing = resolve_tables_with(&storage, template_uri, template(&sample_sets, "", &[]))
            .expect("empty glob");
        assert!(listing.present.is_empty());
        assert!(listing.missing.is_empty(), "a glob names no path");
    }

    /// A file where a directory was expected is a skip. A permission failure
    /// whose path contains "Not a directory" is still a listing error.
    #[test]
    fn a_file_match_is_skipped_and_a_permission_error_is_not() {
        let skipped = object_exists(
            &StatError {
                kind: std::io::ErrorKind::NotADirectory,
                needle: "phenotype_999_exome_results.ht",
                detail: "stat",
            },
            "gs://bucket/ht/EUR/phenotype_999_exome_results.ht/metadata.json.gz",
        )
        .expect("file is not a table");
        assert!(!skipped);

        let err = object_exists(
            &StatError {
                kind: std::io::ErrorKind::PermissionDenied,
                needle: "Not a directory",
                detail: "stat failed: Not a directory",
            },
            "gs://bucket/ht/EUR/Not a directory/metadata.json.gz",
        )
        .expect_err("permission");
        assert!(err.to_string().contains("stat "), "{err}");
        assert!(
            err.to_string().contains("PermissionDenied")
                || err.to_string().contains("permission denied")
                || err.to_string().contains("Not a directory"),
            "{err}"
        );
    }

    struct StatError {
        kind: std::io::ErrorKind,
        needle: &'static str,
        detail: &'static str,
    }

    impl StorageBackend for StatError {
        fn exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            if path.contains(self.needle) {
                return Err(
                    std::io::Error::new(self.kind, format!("{} {path}", self.detail)).into(),
                );
            }
            Ok(true)
        }
        fn list_directory(
            &self,
            _: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(Vec::new())
        }
        fn is_directory(&self, _: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }
        fn create_dir_all(&self, _: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn remove_dir_all(&self, _: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn remove_file(&self, _: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn supports_exact_file_removal(&self) -> bool {
            true
        }
        fn write_file(
            &self,
            _: &str,
            _: Vec<u8>,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn read_file(&self, _: &str) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
            Err("unused".into())
        }
        fn copy_file_from_local(
            &self,
            _: &std::path::Path,
            _: &str,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn copy_file_to_local(
            &self,
            _: &str,
            _: &std::path::Path,
        ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
            Ok(())
        }
        fn file_exists(&self, _: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }
        fn file_size(&self, _: &str) -> Result<u64, Box<dyn std::error::Error + Send + Sync>> {
            Ok(0)
        }
        fn join_path(&self, base: &str, child: &str) -> String {
            format!("{base}/{child}")
        }
        fn has_parquet_files(
            &self,
            _: &str,
        ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
            Ok(false)
        }
        fn list_all_objects_with_prefix(
            &self,
            _: &str,
        ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
            Ok(Vec::new())
        }
    }

    #[test]
    fn a_globals_part_listed_and_absent_is_a_named_miss() {
        let root = "gs://bucket/ht";
        let partial = partial_table_backend(root);
        let listed = format!("{root}/EUR/phenotype_1_exome_results.ht");
        let sample_sets = labels("EUR");
        let listing = resolve_tables_with(&partial, &listed, template(&sample_sets, "", &[]))
            .expect("incomplete globals");
        assert!(listing.present.is_empty());
        assert_eq!(listing.missing.len(), 1);
        assert!(listing.missing[0]
            .path
            .ends_with("phenotype_1_exome_results.ht"));
    }

    #[test]
    fn a_remote_listing_root_is_the_concrete_parent_of_the_first_uri() {
        let template_uri = "gs://bucket/ht/{callset}/{sample_set_id}/phenotype_*_exome_results.ht";
        let sample_sets = labels("AFR,EUR");
        let expanded =
            expand_template(template_uri, template(&sample_sets, "exome", &[])).expect("expanded");
        let root = listing_root_of(&expanded).expect("parent");
        assert_eq!(root, "gs://bucket/ht/exome/AFR");
    }

    #[test]
    fn empty_sample_set_partition_names_the_missing_flag() {
        let err = require_partition_values(&["sample_set_id".into()], "", "exome", "1")
            .expect_err("empty sample set");
        assert!(err.to_string().contains("--sample-set-id"), "{err}");
        assert!(err.to_string().contains("{sample_set_id}"), "{err}");
    }

    #[test]
    fn a_label_must_be_one_path_segment() {
        for raw in ["EUR*", "A/B", "A\\B", "EUR?", "has{callset}"] {
            let err = expand_template(
                "gs://bucket/ht/{sample_set_id}/table.ht",
                template(&[raw.to_string()], "", &[]),
            )
            .expect_err(raw);
            assert!(err.to_string().contains("one path segment"), "{raw}: {err}");
        }
    }

    #[test]
    fn a_wildcard_outside_the_last_segment_is_rejected_before_listing() {
        for pattern in [
            "gs://bucket/*/table.ht",
            "gs://bucket/ht/?/table.ht",
            "gs://bucket/**/table.ht",
            "gs://bucket/{sample_set_id}/*/table.ht",
        ] {
            let err =
                expand_template(pattern, template(&["AFR".into()], "", &[])).expect_err(pattern);
            assert!(
                matches!(err, HailError::InvalidGlob { .. }),
                "{pattern}: {err}"
            );
        }
    }

    #[test]
    fn a_glob_is_not_split_on_a_comma() {
        let pattern = "gs://bucket/ht/phenotype_*_a,b.ht";
        let expanded = expand_template(pattern, template(&[], "", &[])).expect("one pattern");
        assert_eq!(expanded.len(), 1);
        assert_eq!(expanded[0].uri, pattern);
    }
}
