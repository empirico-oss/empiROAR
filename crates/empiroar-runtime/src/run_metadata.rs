//! Shared metadata utilities for run tracking across different tools.
//!
//! This module provides common structures and utilities for generating run metadata
//! that callers share: GWAS (including conditional and meta), WGR, LD,
//! LD prune, LD clump, PCA, PCA project, GRM, pheno-assoc, pairwise MR,
//! and variant-qc.

use chrono::Utc;
use empiroar_storage::{StorageBackend, WriteMode};
use serde::de::{self, Deserializer};
use serde::{Deserialize, Serialize};
use std::collections::BTreeMap;
use std::error::Error;
use std::fmt;
use uuid::Uuid;

use crate::parameter_report::ParameterReport;
use crate::run_errors::{ErrorKind, ErrorTotals};

mod session;

pub use session::{
    read_run_metadata, sidecar_path, RunKind, RunMetadataError, RunReport, RunSession, METADATA_DIR,
};

#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct ResourceProfileSummary {
    pub mem_resident_min_gib: f64,
    pub mem_resident_max_gib: f64,
    pub mem_resident_mean_gib: f64,
    pub cpu_min_pct: f64,
    pub cpu_max_pct: f64,
    pub cpu_mean_pct: f64,
}

/// Bytes per GiB, the unit of the resident-memory fields above.
pub(crate) const BYTES_PER_GIB: f64 = 1_073_741_824.0;

impl ResourceProfileSummary {
    /// The largest sampled resident set in bytes. Exact for any sample up to
    /// 2^53 bytes: the GiB field is that byte count divided by a power of two.
    pub fn mem_resident_max_bytes(&self) -> u64 {
        (self.mem_resident_max_gib * BYTES_PER_GIB).round() as u64
    }
}

/// Machine information for metadata
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct MachineInfo {
    /// Operating system
    pub os: String,
    /// Architecture
    pub arch: String,
    /// Number of CPUs
    pub num_cpus: usize,
    /// CPU model information
    pub cpu_info: String,
    /// BLAS backend being used
    pub blas_backend: String,
    /// Total system RAM in GiB, if detected
    #[serde(default)]
    pub total_ram_gb: Option<f64>,
}

/// Wire version written by this crate. Readers require this exact version;
/// missing `metadata_schema_version`, or any other version, is an error.
pub const METADATA_SCHEMA_VERSION: u32 = 3;

fn require_metadata_schema_version<'de, D: Deserializer<'de>>(
    deserializer: D,
) -> Result<u32, D::Error> {
    let version = u32::deserialize(deserializer)?;
    if version != METADATA_SCHEMA_VERSION {
        return Err(de::Error::custom(format!(
            "metadata_schema_version must be {METADATA_SCHEMA_VERSION}, got {version}"
        )));
    }
    Ok(version)
}

/// Filesystem-safe run identifier. Default is UUID v4; callers may override
/// with `[A-Za-z0-9._-]{1,128}` that does not start with `-` or `.`.
#[derive(Debug, Clone, PartialEq, Eq, Hash, Serialize, Deserialize)]
#[serde(transparent)]
pub struct RunId(String);

/// Why [`RunId::parse`] rejected a caller-supplied override.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum RunIdError {
    Empty,
    InvalidPathSegment,
}

impl fmt::Display for RunIdError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            RunIdError::Empty => f.write_str("run id must be a non-empty string"),
            RunIdError::InvalidPathSegment => f.write_str(
                "run id must be 1-128 bytes of [A-Za-z0-9._-] and must not start with '-' or '.'",
            ),
        }
    }
}

impl Error for RunIdError {}

impl RunId {
    /// Fresh UUID v4.
    pub fn generate() -> Self {
        Self(Uuid::new_v4().to_string())
    }

    /// Parse a caller override. Empty / whitespace-only is [`RunIdError::Empty`].
    /// Other violations of the `[A-Za-z0-9._-]{1,128}` allowlist (including a
    /// leading `-` or `.`) are [`RunIdError::InvalidPathSegment`].
    pub fn parse(raw: &str) -> Result<Self, RunIdError> {
        let s = raw.trim();
        if s.is_empty() {
            return Err(RunIdError::Empty);
        }
        let valid = s.len() <= 128
            && !s.starts_with('-')
            && !s.starts_with('.')
            && s.bytes()
                .all(|b| matches!(b, b'A'..=b'Z' | b'a'..=b'z' | b'0'..=b'9' | b'.' | b'_' | b'-'));
        if !valid {
            return Err(RunIdError::InvalidPathSegment);
        }
        Ok(Self(s.to_string()))
    }

    /// Override if `raw` is `Some` and non-empty after trim; otherwise generate.
    pub fn from_optional(raw: Option<&str>) -> Result<Self, RunIdError> {
        match raw.map(str::trim) {
            None | Some("") => Ok(Self::generate()),
            Some(s) => Self::parse(s),
        }
    }

    pub fn as_str(&self) -> &str {
        &self.0
    }
}

impl fmt::Display for RunId {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl AsRef<str> for RunId {
    fn as_ref(&self) -> &str {
        &self.0
    }
}

/// Caller-supplied identity for a run (CLI flatten / Python config).
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct RunAnnotations {
    pub run_id: Option<RunId>,
    pub description: Option<String>,
    pub tags: Vec<String>,
}

impl RunAnnotations {
    /// Parse CLI/Python optional strings. `tags` is comma-separated.
    pub fn from_cli(
        run_id: Option<&str>,
        description: Option<&str>,
        tags: Option<&str>,
    ) -> Result<Self, RunIdError> {
        let run_id = match run_id.map(str::trim) {
            None | Some("") => None,
            Some(s) => Some(RunId::parse(s)?),
        };
        Ok(Self {
            run_id,
            description: nonempty_opt(description),
            tags: parse_tags(tags),
        })
    }

    pub fn resolve_run_id(&self) -> RunId {
        self.run_id.clone().unwrap_or_else(RunId::generate)
    }
}

fn nonempty_opt(s: Option<&str>) -> Option<String> {
    s.map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
}

fn parse_tags(tags: Option<&str>) -> Vec<String> {
    tags.unwrap_or("")
        .split(',')
        .map(str::trim)
        .filter(|s| !s.is_empty())
        .map(str::to_string)
        .collect()
}

/// Terminal status stamped on the envelope.
///
/// A terminal sidecar with `status=failed` is written on runner Err paths.
/// Absence of a sidecar still means the process died before the writer.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize, Default)]
#[serde(rename_all = "snake_case")]
pub enum RunStatus {
    #[default]
    Ok,
    CompletedWithFailures,
    Failed,
}

/// Type-erased [`ErrorTotals`] for the envelope (no work-unit kind parameter).
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
pub struct EnvelopeErrorTotals {
    pub n_rows_with_exceptions: u64,
    pub work_units_planned: u64,
    pub work_units_with_results: u64,
    pub work_units_with_exceptions: u64,
    pub work_units_with_failures: u64,
    pub work_units_with_diagnostics: u64,
    #[serde(default)]
    pub exceptions_per_kind: BTreeMap<String, u64>,
    #[serde(default)]
    pub failures_per_kind: BTreeMap<String, u64>,
    #[serde(default)]
    pub diagnostics_per_kind: BTreeMap<String, u64>,
}

impl<K: ErrorKind> From<&ErrorTotals<K>> for EnvelopeErrorTotals {
    fn from(t: &ErrorTotals<K>) -> Self {
        Self {
            n_rows_with_exceptions: t.n_rows_with_exceptions,
            work_units_planned: t.work_units_planned,
            work_units_with_results: t.work_units_with_results,
            work_units_with_exceptions: t.work_units_with_exceptions,
            work_units_with_failures: t.work_units_with_failures,
            work_units_with_diagnostics: t.work_units_with_diagnostics,
            exceptions_per_kind: t
                .exceptions_per_kind
                .iter()
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
            failures_per_kind: t
                .failures_per_kind
                .iter()
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
            diagnostics_per_kind: t
                .diagnostics_per_kind
                .iter()
                .map(|(k, v)| (k.clone(), *v))
                .collect(),
        }
    }
}

/// Common envelope around any analysis-specific metadata.
///
/// Serialized as one JSON document with a stable header -- consumers can
/// switch on `analysis_type` and parse the rest from `analysis_specific`.
/// Written only by [`RunSession::run`]; public for readers.
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct RunMetadataEnvelope<E> {
    /// Wire schema version. Written as [`METADATA_SCHEMA_VERSION`]. Required
    /// on deserialize; readers reject a missing field and any version other
    /// than [`METADATA_SCHEMA_VERSION`].
    #[serde(deserialize_with = "require_metadata_schema_version")]
    pub metadata_schema_version: u32,
    /// Resolved parameters and inputs, in builder insertion order.
    pub parameter_resolution: ParameterReport,
    /// Stable identifier for the analysis kind ([`RunKind::analysis_type`]).
    pub analysis_type: String,
    /// Unique identifier for this run.
    pub run_id: String,
    /// RFC3339 creation timestamp.
    pub created_at: String,
    /// Output directory where results landed.
    pub output_root: String,
    /// Wall-clock duration of the run in seconds.
    pub duration_seconds: f64,
    /// Tool version string.
    pub tool_version: String,
    /// Git commit hash captured at build time.
    pub git_commit_hash: String,
    /// Machine information.
    pub machine_info: MachineInfo,
    /// Optional resource profile summary.
    #[serde(skip_serializing_if = "Option::is_none")]
    pub resource_profile: Option<ResourceProfileSummary>,
    /// Tags for run categorization.
    #[serde(default)]
    pub tags: Vec<String>,
    /// Optional operator/agent description.
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub description: Option<String>,
    /// Terminal run status.
    #[serde(default)]
    pub status: RunStatus,
    /// Optional type-erased error totals (full records live in the payload).
    #[serde(default, skip_serializing_if = "Option::is_none")]
    pub error_totals: Option<EnvelopeErrorTotals>,
    /// Analysis-specific payload.
    pub analysis_specific: E,
}

impl<E> RunMetadataEnvelope<E> {
    fn stamped(
        analysis_type: &str,
        run_id: &str,
        created_at: String,
        output_root: String,
        duration_seconds: f64,
        analysis_specific: E,
        parameter_resolution: ParameterReport,
    ) -> Self {
        Self {
            metadata_schema_version: METADATA_SCHEMA_VERSION,
            parameter_resolution,
            analysis_type: analysis_type.to_string(),
            run_id: run_id.to_string(),
            created_at,
            output_root,
            duration_seconds,
            tool_version: crate::package_version().to_string(),
            git_commit_hash: get_git_commit_hash().to_string(),
            machine_info: gather_machine_info(),
            resource_profile: None,
            tags: Vec::new(),
            description: None,
            status: RunStatus::Ok,
            error_totals: None,
            analysis_specific,
        }
    }

    fn with_resource_profile(mut self, profile: Option<ResourceProfileSummary>) -> Self {
        self.resource_profile = profile;
        self
    }

    fn with_annotations(mut self, annotations: &RunAnnotations) -> Self {
        self.description = annotations.description.clone();
        self.tags = annotations.tags.clone();
        self
    }

    fn with_status(mut self, status: RunStatus) -> Self {
        self.status = status;
        self
    }

    fn with_error_totals(mut self, totals: Option<EnvelopeErrorTotals>) -> Self {
        self.error_totals = totals;
        self
    }
}

/// Result of attempting to persist a run-metadata sidecar.
#[derive(Debug, Clone, PartialEq, Eq)]
enum MetadataWriteOutcome {
    /// Sidecar was written (created or replaced).
    Written(String),
    /// [`WriteMode::AppendSkipExisting`] found an existing file and left it.
    Skipped(String),
}

/// Write `{output_root}/metadata/{file_name}` (one JSON object, one line).
///
/// Collision follows `write_mode` on that exact file:
/// [`WriteMode::ErrorIfExists`] fails, [`WriteMode::Overwrite`] replaces,
/// [`WriteMode::AppendSkipExisting`] leaves the existing file.
///
/// Exception: an existing sidecar whose envelope `status` is `failed` is
/// replaced even when `write_mode` is [`WriteMode::ErrorIfExists`] or
/// [`WriteMode::AppendSkipExisting`]. A retry that produced results must not
/// be blocked by the failed document written for that same `run_id`, and must
/// not leave `status=failed` in place. A non-failed document keeps the
/// write-mode rules above. Unreadable existing bytes are not treated as failed.
///
/// Returns [`MetadataWriteOutcome::Written`] after a real write and
/// [`MetadataWriteOutcome::Skipped`] when skip-existing finds the file.
fn write_sidecar<E: Serialize>(
    storage: &dyn StorageBackend,
    output_root: &str,
    file_name: &str,
    envelope: &RunMetadataEnvelope<E>,
    write_mode: WriteMode,
) -> Result<MetadataWriteOutcome, RunMetadataError> {
    let metadata_dir = storage.join_path(output_root, METADATA_DIR);
    let metadata_path = storage.join_path(&metadata_dir, file_name);
    let metadata_path = metadata_path.as_str();
    let storage_err = |context: &str, source| {
        RunMetadataError::storage(format!("{context} '{metadata_path}'"), source)
    };
    let exists = storage
        .exists(metadata_path)
        .map_err(|e| storage_err("stat", e))?;
    let replace_failed = exists && existing_sidecar_status_is_failed(storage, metadata_path);
    if !replace_failed {
        match write_mode {
            WriteMode::ErrorIfExists if exists => {
                return Err(RunMetadataError::SidecarExists {
                    path: metadata_path.to_string(),
                });
            }
            WriteMode::AppendSkipExisting if exists => {
                return Ok(MetadataWriteOutcome::Skipped(metadata_path.to_string()));
            }
            _ => {}
        }
    }

    let mut content = serde_json::to_string(envelope).map_err(RunMetadataError::Serialize)?;
    content.push('\n');
    storage
        .create_dir_all(&metadata_dir)
        .map_err(|e| storage_err("create directory for", e))?;
    storage
        .write_file(metadata_path, content.into_bytes())
        .map_err(|e| storage_err("write", e))?;
    Ok(MetadataWriteOutcome::Written(metadata_path.to_string()))
}

/// True when the existing sidecar's envelope `status` is `failed`.
///
/// A read or parse failure is not a failed run: collision rules stay in force
/// rather than replacing a document we cannot classify.
fn existing_sidecar_status_is_failed(storage: &dyn StorageBackend, path: &str) -> bool {
    let Ok(bytes) = storage.read_file(path) else {
        return false;
    };
    let Ok(text) = std::str::from_utf8(&bytes) else {
        return false;
    };
    let Some(line) = text.lines().find(|line| !line.trim().is_empty()) else {
        return false;
    };
    serde_json::from_str::<serde_json::Value>(line)
        .ok()
        .and_then(|value| {
            value
                .get("status")
                .and_then(|status| status.as_str())
                .map(str::to_string)
        })
        .is_some_and(|status| status == "failed")
}

/// Get current timestamp in RFC3339 format
pub fn now_rfc3339() -> String {
    Utc::now().to_rfc3339()
}

/// Get git commit hash (captured at build time)
pub fn get_git_commit_hash() -> &'static str {
    env!("GIT_COMMIT_HASH")
}

/// The full 40-character commit SHA this binary was built from, or
/// `"unknown"`, for keys that must not collide across commits. A
/// `GIT_COMMIT_HASH` environment value that is not a full SHA stamps
/// `"unknown"` here, though `get_git_commit_hash` still reports it.
pub fn get_git_commit_hash_full() -> &'static str {
    env!("GIT_COMMIT_HASH_FULL")
}

/// Gather machine information
pub fn gather_machine_info() -> MachineInfo {
    MachineInfo {
        os: std::env::consts::OS.to_string(),
        arch: std::env::consts::ARCH.to_string(),
        num_cpus: num_cpus::get(),
        cpu_info: detect_cpu_info(),
        blas_backend: blas_backend().to_string(),
        total_ram_gb: detect_total_ram_gb(),
    }
}

/// Detect CPU model information
fn detect_cpu_info() -> String {
    #[cfg(target_os = "macos")]
    {
        use std::process::Command;
        if let Ok(output) = Command::new("sysctl")
            .arg("-n")
            .arg("machdep.cpu.brand_string")
            .output()
        {
            if output.status.success() {
                if let Ok(cpu_str) = String::from_utf8(output.stdout) {
                    return cpu_str.trim().to_string();
                }
            }
        }
        "Unknown".to_string()
    }

    #[cfg(target_os = "linux")]
    {
        use std::fs::File;
        use std::io::{BufRead, BufReader};

        if let Ok(file) = File::open("/proc/cpuinfo") {
            let reader = BufReader::new(file);
            for line in reader.lines().flatten() {
                if line.starts_with("model name") {
                    if let Some(model) = line.split(':').nth(1) {
                        return model.trim().to_string();
                    }
                }
            }
        }
        "Unknown".to_string()
    }

    #[cfg(target_os = "windows")]
    {
        use std::process::Command;
        if let Ok(output) = Command::new("wmic")
            .arg("cpu")
            .arg("get")
            .arg("name")
            .output()
        {
            if output.status.success() {
                if let Ok(cpu_str) = String::from_utf8(output.stdout) {
                    let lines: Vec<&str> = cpu_str.lines().collect();
                    if lines.len() > 1 {
                        return lines[1].trim().to_string();
                    }
                }
            }
        }
        "Unknown".to_string()
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux", target_os = "windows")))]
    {
        "Unknown".to_string()
    }
}

/// The BLAS backend this binary links.
///
/// Uses the `blas_backend` cfg emitted by build.rs, which mirrors the
/// target-specific ndarray-linalg features declared in Cargo.toml.
pub fn blas_backend() -> &'static str {
    #[cfg(blas_backend = "mkl_static")]
    {
        return "Intel MKL (static)";
    }

    #[cfg(blas_backend = "accelerate")]
    {
        return "Accelerate";
    }

    #[cfg(blas_backend = "openblas")]
    {
        // Neutral on purpose: the aarch64 Linux build statically links the
        // repository-provisioned OpenBLAS/LAPACK archives, so "(system)" would
        // be a false claim about where the library came from. This string is
        // part of machine_info.blas_backend and one of the envelope schema's
        // documented examples.
        return "OpenBLAS";
    }

    #[allow(unreachable_code)]
    "Unknown"
}

/// Detect total system RAM in GiB.
fn detect_total_ram_gb() -> Option<f64> {
    detect_total_ram_bytes().map(|bytes| bytes as f64 / 1_073_741_824.0)
}

/// Detect total system RAM in bytes.
///
/// Prefers `sysinfo` for cross-platform, sandbox-friendly detection and falls
/// back to platform-native probes (`sysctl hw.memsize` on macOS,
/// `/proc/meminfo` on Linux) when it reports zero. Returns `None` when no
/// source yields a usable value, so callers can substitute a conservative
/// budget rather than trusting a bogus zero.
pub fn detect_total_ram_bytes() -> Option<u64> {
    // Prefer sysinfo for cross-platform detection and sandbox-friendly behavior.
    {
        use sysinfo::System;
        let mut system = System::new();
        system.refresh_memory();
        let total_bytes = system.total_memory();
        if total_bytes > 0 {
            return Some(total_bytes);
        }
    }

    #[cfg(target_os = "macos")]
    {
        use std::process::Command;
        if let Ok(output) = Command::new("sysctl").arg("-n").arg("hw.memsize").output() {
            if output.status.success() {
                if let Ok(mem_str) = String::from_utf8(output.stdout) {
                    if let Ok(bytes) = mem_str.trim().parse::<u64>() {
                        return Some(bytes);
                    }
                }
            }
        }
        None
    }

    #[cfg(target_os = "linux")]
    {
        use std::fs::File;
        use std::io::{BufRead, BufReader};

        if let Ok(file) = File::open("/proc/meminfo") {
            let reader = BufReader::new(file);
            for line in reader.lines().flatten() {
                if let Some(rest) = line.strip_prefix("MemTotal:") {
                    let parts: Vec<&str> = rest.split_whitespace().collect();
                    if let Some(kb_str) = parts.first() {
                        if let Ok(kb) = kb_str.parse::<u64>() {
                            return Some(kb * 1024);
                        }
                    }
                }
            }
        }
        return None;
    }

    #[cfg(not(any(target_os = "macos", target_os = "linux")))]
    {
        None
    }
}

/// RAM this process should treat as its budget base: the tighter of detected
/// physical RAM and a finite cgroup memory.max / memory.limit_in_bytes
/// (Linux). Falls back to total RAM when no cgroup limit is set (macOS, bare
/// metal, unlimited cgroup). `None` if neither source yields a usable value.
pub fn detect_usable_ram_bytes() -> Option<u64> {
    match (detect_total_ram_bytes(), detect_cgroup_memory_limit_bytes()) {
        (Some(total), Some(limit)) => Some(total.min(limit)),
        (Some(total), None) => Some(total),
        (None, Some(limit)) => Some(limit),
        (None, None) => None,
    }
}

fn detect_cgroup_memory_limit_bytes() -> Option<u64> {
    #[cfg(target_os = "linux")]
    {
        cgroup_v2_memory_limit().or_else(cgroup_v1_memory_limit)
    }
    #[cfg(not(target_os = "linux"))]
    {
        None
    }
}

/// Interpret a cgroup `memory.max` (v2) or `memory.limit_in_bytes` (v1) file.
/// `"max"`, empty, zero, and the v1 unlimited sentinel are no limit.
#[cfg(any(test, target_os = "linux"))]
fn parse_cgroup_memory_limit(raw: &str) -> Option<u64> {
    let raw = raw.trim();
    if raw.is_empty() || raw.eq_ignore_ascii_case("max") {
        return None;
    }
    let bytes = raw.parse::<u64>().ok()?;
    if bytes == 0 || bytes >= (1u64 << 60) {
        return None;
    }
    Some(bytes)
}

#[cfg(any(test, target_os = "linux"))]
fn cgroup_v2_relative_path(proc_cgroup: &str) -> Option<&str> {
    proc_cgroup.lines().find_map(|line| {
        line.strip_prefix("0::")
            .map(str::trim)
            .filter(|p| !p.is_empty())
    })
}

#[cfg(any(test, target_os = "linux"))]
fn cgroup_v1_memory_relative_path(proc_cgroup: &str) -> Option<&str> {
    proc_cgroup.lines().find_map(|line| {
        let mut parts = line.splitn(3, ':');
        let _id = parts.next()?;
        let controllers = parts.next()?;
        let path = parts.next()?.trim();
        controllers
            .split(',')
            .any(|c| c == "memory")
            .then_some(path)
            .filter(|p| !p.is_empty())
    })
}

#[cfg(any(test, target_os = "linux"))]
fn tightest_limit_walking(
    start: &std::path::Path,
    root: &std::path::Path,
    file_name: &str,
) -> Option<u64> {
    let mut dir = start.to_path_buf();
    let mut tightest: Option<u64> = None;
    loop {
        if let Ok(raw) = std::fs::read_to_string(dir.join(file_name)) {
            if let Some(limit) = parse_cgroup_memory_limit(&raw) {
                tightest = Some(tightest.map_or(limit, |t| t.min(limit)));
            }
        }
        if dir == root {
            break;
        }
        if !dir.starts_with(root) || !dir.pop() {
            break;
        }
    }
    tightest
}

#[cfg(target_os = "linux")]
fn cgroup_v2_memory_limit() -> Option<u64> {
    let proc = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = cgroup_v2_relative_path(&proc).unwrap_or("/");
    let root = std::path::Path::new("/sys/fs/cgroup");
    let start = if rel == "/" {
        root.to_path_buf()
    } else {
        root.join(rel.trim_start_matches('/'))
    };
    tightest_limit_walking(&start, root, "memory.max")
}

#[cfg(target_os = "linux")]
fn cgroup_v1_memory_limit() -> Option<u64> {
    let proc = std::fs::read_to_string("/proc/self/cgroup").ok()?;
    let rel = cgroup_v1_memory_relative_path(&proc)?;
    let root = std::path::Path::new("/sys/fs/cgroup/memory");
    let start = if rel == "/" {
        root.to_path_buf()
    } else {
        root.join(rel.trim_start_matches('/'))
    };
    tightest_limit_walking(&start, root, "memory.limit_in_bytes")
}

#[cfg(test)]
mod tests {
    /// A hash stamped from git names the commit git reports now, in full
    /// for the key and as a prefix for display.
    #[test]
    fn commit_stamped_from_git_is_the_checked_out_head() {
        if env!("GIT_COMMIT_SOURCE") != "git" {
            eprintln!(
                "SKIPPED: the commit was stamped from {}, not git",
                env!("GIT_COMMIT_SOURCE")
            );
            return;
        }
        let head = std::process::Command::new("git")
            .args(["rev-parse", "HEAD"])
            .current_dir(env!("CARGO_MANIFEST_DIR"))
            .output()
            .ok()
            .filter(|output| output.status.success());
        let Some(head) = head else {
            eprintln!("SKIPPED: git rev-parse HEAD is unavailable");
            return;
        };
        let head = String::from_utf8(head.stdout).unwrap().trim().to_string();

        assert_eq!(super::get_git_commit_hash_full(), head);
        assert_eq!(head.len(), 40);
        assert!(head.starts_with(super::get_git_commit_hash()));
    }

    use super::*;
    use std::fs;
    use std::io::Write;

    #[test]
    fn parse_cgroup_memory_limit_rejects_unlimited_and_junk() {
        assert_eq!(parse_cgroup_memory_limit("max"), None);
        assert_eq!(parse_cgroup_memory_limit("MAX"), None);
        assert_eq!(parse_cgroup_memory_limit(""), None);
        assert_eq!(parse_cgroup_memory_limit("0"), None);
        assert_eq!(parse_cgroup_memory_limit("not-a-number"), None);
        // cgroup v1 unlimited sentinel
        assert_eq!(parse_cgroup_memory_limit("9223372036854771712"), None);
    }

    #[test]
    fn parse_cgroup_memory_limit_accepts_finite_byte_counts() {
        assert_eq!(parse_cgroup_memory_limit("8589934592"), Some(8 << 30));
        assert_eq!(parse_cgroup_memory_limit("  1073741824\n"), Some(1 << 30));
    }

    #[test]
    fn cgroup_v2_relative_path_reads_the_unified_hierarchy_line() {
        let proc = "12:pids:/user.slice\n0::/user.slice/user-1000.slice/session.scope\n";
        assert_eq!(
            cgroup_v2_relative_path(proc),
            Some("/user.slice/user-1000.slice/session.scope")
        );
        assert_eq!(cgroup_v2_relative_path("12:pids:/user.slice\n"), None);
    }

    #[test]
    fn cgroup_v1_memory_relative_path_finds_the_memory_controller() {
        let proc = "5:cpuacct:/user.slice\n4:memory:/user.slice/user-1000.slice\n";
        assert_eq!(
            cgroup_v1_memory_relative_path(proc),
            Some("/user.slice/user-1000.slice")
        );
        assert_eq!(
            cgroup_v1_memory_relative_path("5:cpuacct:/user.slice\n"),
            None
        );
    }

    #[test]
    fn tightest_limit_walking_takes_the_minimum_finite_ancestor() {
        let tmp = tempfile::tempdir().unwrap();
        let root = tmp.path();
        let child = root.join("pod").join("container");
        fs::create_dir_all(&child).unwrap();
        fs::write(root.join("memory.max"), "max").unwrap();
        fs::write(root.join("pod").join("memory.max"), "8589934592").unwrap();
        let mut leaf = fs::File::create(child.join("memory.max")).unwrap();
        writeln!(leaf, "1073741824").unwrap();

        assert_eq!(
            tightest_limit_walking(&child, root, "memory.max"),
            Some(1 << 30),
            "leaf 1 GiB is tighter than the 8 GiB parent"
        );
        assert_eq!(
            tightest_limit_walking(&root.join("pod"), root, "memory.max"),
            Some(8 << 30)
        );
    }

    #[test]
    fn usable_ram_never_exceeds_total_when_both_are_known() {
        match (detect_usable_ram_bytes(), detect_total_ram_bytes()) {
            (Some(usable), Some(total)) => {
                assert!(usable > 0);
                assert!(usable <= total);
            }
            (None, None) => {}
            (usable, total) => panic!("usable={usable:?} total={total:?}"),
        }
    }

    #[test]
    fn run_id_parse_rejects_empty_and_path_segments() {
        assert_eq!(RunId::parse(""), Err(RunIdError::Empty));
        assert_eq!(RunId::parse("  "), Err(RunIdError::Empty));
        assert_eq!(RunId::parse("a/b"), Err(RunIdError::InvalidPathSegment));
        assert_eq!(RunId::parse("a\\b"), Err(RunIdError::InvalidPathSegment));
        assert_eq!(RunId::parse("a b"), Err(RunIdError::InvalidPathSegment));
        // `.` is in the allowlist, so an interior `..` is accepted; a leading
        // `.` (including the whole-id `..`) is not.
        assert!(RunId::parse("foo..bar").is_ok());
        assert_eq!(RunId::parse(".."), Err(RunIdError::InvalidPathSegment));

        let rejected = ["*", "?", "<", ">", "|", "\"", "\u{0001}", "-abc", ".hidden"];
        for id in rejected {
            assert_eq!(
                RunId::parse(id),
                Err(RunIdError::InvalidPathSegment),
                "expected reject {id:?}"
            );
        }
        assert_eq!(
            RunId::parse(&"a".repeat(129)),
            Err(RunIdError::InvalidPathSegment)
        );

        assert!(RunId::parse("bmi-v3").is_ok());
        assert!(RunId::parse("550e8400-e29b-41d4-a716-446655440000").is_ok());
        assert!(RunId::parse(&"a".repeat(128)).is_ok());
        let generated = RunId::generate();
        assert_eq!(RunId::parse(generated.as_str()).unwrap(), generated);
    }

    #[derive(Debug, Clone, Serialize, Deserialize)]
    struct DummyPayload {
        n: u32,
    }

    #[derive(Clone, Copy, Debug, Eq, PartialEq, Hash)]
    struct DummyKind;

    impl ErrorKind for DummyKind {
        fn disposition(self) -> crate::run_errors::Disposition {
            crate::run_errors::Disposition::Exception
        }
        fn serde_name(self) -> &'static str {
            "dummy"
        }
        fn stable_prefix(self) -> &'static str {
            "dummy"
        }
    }

    #[test]
    fn envelope_error_totals_from_copies_each_field() {
        let mut totals = ErrorTotals::<DummyKind>::default();
        totals.n_rows_with_exceptions = 1;
        totals.work_units_planned = 2;
        totals.work_units_with_results = 3;
        totals.work_units_with_exceptions = 4;
        totals.work_units_with_failures = 5;
        totals.work_units_with_diagnostics = 6;
        totals.exceptions_per_kind.insert("exc_kind".to_string(), 7);
        totals.failures_per_kind.insert("fail_kind".to_string(), 8);
        totals
            .diagnostics_per_kind
            .insert("diag_kind".to_string(), 9);

        let envelope = EnvelopeErrorTotals::from(&totals);
        assert_eq!(envelope.n_rows_with_exceptions, 1);
        assert_eq!(envelope.work_units_planned, 2);
        assert_eq!(envelope.work_units_with_results, 3);
        assert_eq!(envelope.work_units_with_exceptions, 4);
        assert_eq!(envelope.work_units_with_failures, 5);
        assert_eq!(envelope.work_units_with_diagnostics, 6);
        assert_eq!(
            envelope.exceptions_per_kind.get("exc_kind"),
            Some(&7),
            "exceptions_per_kind must not be swapped with another map"
        );
        assert_eq!(
            envelope.failures_per_kind.get("fail_kind"),
            Some(&8),
            "failures_per_kind must not be swapped with another map"
        );
        assert_eq!(
            envelope.diagnostics_per_kind.get("diag_kind"),
            Some(&9),
            "diagnostics_per_kind must not be swapped with another map"
        );
        assert_eq!(envelope.exceptions_per_kind.len(), 1);
        assert_eq!(envelope.failures_per_kind.len(), 1);
        assert_eq!(envelope.diagnostics_per_kind.len(), 1);
    }

    fn dummy_envelope() -> RunMetadataEnvelope<DummyPayload> {
        RunMetadataEnvelope::stamped(
            "dummy",
            "r1",
            now_rfc3339(),
            "memory://out".to_string(),
            0.1,
            DummyPayload { n: 1 },
            crate::parameter_report::ParameterReportBuilder::new()
                .defaulted("n", crate::parameter_report::ParameterKind::Parameter, 1)
                .unwrap()
                .build()
                .unwrap(),
        )
    }

    #[test]
    fn with_annotations_copies_tags_even_when_empty() {
        let mut envelope = dummy_envelope();
        envelope.tags = vec!["stale".to_string()];
        let envelope = envelope.with_annotations(&RunAnnotations::default());
        assert!(
            envelope.tags.is_empty(),
            "empty annotations.tags must overwrite previously set tags"
        );

        let envelope = dummy_envelope().with_annotations(&RunAnnotations {
            tags: vec!["a".to_string(), "b".to_string()],
            ..Default::default()
        });
        assert_eq!(envelope.tags, vec!["a".to_string(), "b".to_string()]);
    }

    fn v2_document() -> serde_json::Value {
        serde_json::json!({
            "metadata_schema_version": 2,
            "analysis_type": "dummy",
            "run_id": "r1",
            "created_at": "2026-01-01T00:00:00Z",
            "output_root": "/tmp",
            "duration_seconds": 1.0,
            "tool_version": "0.0.0",
            "git_commit_hash": "abc",
            "machine_info": {
                "os": "linux",
                "arch": "x86_64",
                "num_cpus": 1,
                "cpu_info": "x",
                "blas_backend": "y",
                "total_ram_gb": null
            },
            "tags": [],
            "status": "ok",
            "analysis_specific": { "n": 1 }
        })
    }

    #[test]
    fn envelope_deserialize_rejects_v3_without_parameter_resolution() {
        let mut json = v2_document();
        json["metadata_schema_version"] = serde_json::json!(3);
        let err = serde_json::from_value::<RunMetadataEnvelope<DummyPayload>>(json).unwrap_err();
        assert!(
            err.to_string().contains("parameter_resolution"),
            "v3 without parameter_resolution must fail, got: {err}"
        );
    }

    #[test]
    fn envelope_deserialize_rejects_a_v2_document() {
        let err =
            serde_json::from_value::<RunMetadataEnvelope<DummyPayload>>(v2_document()).unwrap_err();
        assert!(
            err.to_string().contains("metadata_schema_version"),
            "v2 document must fail the v3 reader, got: {err}"
        );
    }

    #[test]
    fn envelope_deserialize_requires_metadata_schema_version() {
        let json = serde_json::json!({
            "analysis_type": "dummy",
            "run_id": "r1",
            "created_at": "2026-01-01T00:00:00Z",
            "output_root": "/tmp",
            "duration_seconds": 1.0,
            "tool_version": "0.0.0",
            "git_commit_hash": "abc",
            "machine_info": {
                "os": "linux",
                "arch": "x86_64",
                "num_cpus": 1,
                "cpu_info": "x",
                "blas_backend": "y"
            },
            "analysis_specific": { "n": 1 }
        });
        let err = serde_json::from_value::<RunMetadataEnvelope<DummyPayload>>(json).unwrap_err();
        assert!(
            err.to_string().contains("metadata_schema_version"),
            "missing metadata_schema_version must fail, got: {err}"
        );
    }
}
