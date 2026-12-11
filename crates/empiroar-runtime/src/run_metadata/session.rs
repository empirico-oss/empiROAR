//! Run lifecycle: the only path that writes a run-metadata sidecar.
//!
//! [`RunSession::start`] assigns the run id and refuses a colliding sidecar
//! before any result file is touched. [`RunSession::run`] executes the work
//! and writes exactly one terminal document: `ok` / `completed_with_failures`
//! from the [`RunReport`] the work returns, or `failed` from an infallible
//! payload builder when the work returns `Err`.

use std::error::Error;
use std::fmt;
use std::sync::{Arc, Mutex};
use std::time::Instant;

use empiroar_storage::{StorageBackend, WriteMode};
use serde::Serialize;

use crate::parameter_report::ParameterReport;

use super::{
    existing_sidecar_status_is_failed, now_rfc3339, write_sidecar, EnvelopeErrorTotals,
    MetadataWriteOutcome, ResourceProfileSummary, RunAnnotations, RunId, RunIdError,
    RunMetadataEnvelope, RunStatus,
};

/// Directory under an output root that holds run-metadata sidecars.
pub const METADATA_DIR: &str = "metadata";

/// Sidecar identity for one analysis: the envelope `analysis_type` and the
/// `{file_prefix}__{run_id}.jsonl` file name.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub struct RunKind {
    analysis_type: &'static str,
    file_prefix: &'static str,
}

impl RunKind {
    /// `file_prefix` has no trailing `__`; the writer inserts it.
    pub const fn new(analysis_type: &'static str, file_prefix: &'static str) -> Self {
        Self {
            analysis_type,
            file_prefix,
        }
    }

    pub const fn analysis_type(&self) -> &'static str {
        self.analysis_type
    }

    pub const fn file_prefix(&self) -> &'static str {
        self.file_prefix
    }

    /// `{file_prefix}__{run_id}.jsonl`.
    pub fn file_name(&self, run_id: &str) -> String {
        format!("{}__{run_id}.jsonl", self.file_prefix)
    }
}

/// `{output_root}/metadata/{prefix}__{run_id}.jsonl` on `storage`.
pub fn sidecar_path(
    storage: &dyn StorageBackend,
    output_root: &str,
    kind: RunKind,
    run_id: &str,
) -> String {
    storage.join_path(
        &storage.join_path(output_root, METADATA_DIR),
        &kind.file_name(run_id),
    )
}

/// Read the sidecar for `run_id` as untyped JSON.
pub fn read_run_metadata(
    storage: &dyn StorageBackend,
    output_root: &str,
    kind: RunKind,
    run_id: &str,
) -> Result<serde_json::Value, RunMetadataError> {
    let path = sidecar_path(storage, output_root, kind, run_id);
    let bytes = storage
        .read_file(&path)
        .map_err(|source| RunMetadataError::storage(format!("read '{path}'"), source))?;
    let text = String::from_utf8(bytes)
        .map_err(|source| RunMetadataError::storage(format!("decode '{path}'"), source.into()))?;
    let line = text
        .lines()
        .find(|line| !line.trim().is_empty())
        .ok_or_else(|| {
            RunMetadataError::storage(format!("read '{path}'"), "sidecar is empty".into())
        })?;
    serde_json::from_str(line).map_err(RunMetadataError::Serialize)
}

/// Failure to start or persist a run-metadata sidecar.
#[derive(Debug)]
pub enum RunMetadataError {
    InvalidRunId(RunIdError),
    /// A non-failed sidecar for this run id exists and the write mode refuses it.
    SidecarExists {
        path: String,
    },
    Storage {
        context: String,
        source: Box<dyn Error + Send + Sync>,
    },
    Serialize(serde_json::Error),
}

impl RunMetadataError {
    pub(super) fn storage(context: String, source: Box<dyn Error + Send + Sync>) -> Self {
        Self::Storage { context, source }
    }
}

impl fmt::Display for RunMetadataError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::InvalidRunId(e) => write!(f, "invalid run id: {e}"),
            Self::SidecarExists { path } => write!(
                f,
                "run metadata already exists at '{path}' (write-mode error-if-exists); \
                 use a different --run-id"
            ),
            Self::Storage { context, source } => write!(f, "run metadata {context}: {source}"),
            Self::Serialize(e) => write!(f, "run metadata serialization: {e}"),
        }
    }
}

impl Error for RunMetadataError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            Self::InvalidRunId(e) => Some(e),
            Self::Storage { source, .. } => Some(source.as_ref()),
            Self::Serialize(e) => Some(e),
            Self::SidecarExists { .. } => None,
        }
    }
}

impl From<RunIdError> for RunMetadataError {
    fn from(e: RunIdError) -> Self {
        Self::InvalidRunId(e)
    }
}

/// What a successful run hands back for its terminal document.
///
/// Status is derived, not set: [`RunReport::failed`] wins, otherwise any
/// work unit with failures in the error totals yields
/// `completed_with_failures`, otherwise `ok`.
#[derive(Debug, Clone)]
pub struct RunReport<P> {
    payload: P,
    failed: bool,
    resource_profile: Option<ResourceProfileSummary>,
    error_totals: Option<EnvelopeErrorTotals>,
    summary_lines: Vec<String>,
}

impl<P> RunReport<P> {
    pub fn ok(payload: P) -> Self {
        Self {
            payload,
            failed: false,
            resource_profile: None,
            error_totals: None,
            summary_lines: Vec::new(),
        }
    }

    /// The work finished and owns a rich payload, but the run as a whole failed.
    pub fn failed(payload: P) -> Self {
        Self {
            failed: true,
            ..Self::ok(payload)
        }
    }

    pub fn with_resource_profile(mut self, profile: Option<ResourceProfileSummary>) -> Self {
        self.resource_profile = profile;
        self
    }

    pub fn with_error_totals(mut self, totals: Option<EnvelopeErrorTotals>) -> Self {
        self.error_totals = totals;
        self
    }

    /// Lines the session logs as one record right before the line that names
    /// the written sidecar, so a reader of the log tail sees the run's
    /// summary and then where the full document is. Not written to the
    /// sidecar: each line must be derivable from the payload. Not logged
    /// when the write is skipped or fails.
    pub fn with_summary_lines(mut self, lines: Vec<String>) -> Self {
        self.summary_lines = lines;
        self
    }

    fn status(&self) -> RunStatus {
        if self.failed {
            return RunStatus::Failed;
        }
        match &self.error_totals {
            Some(totals) if totals.work_units_with_failures > 0 => RunStatus::CompletedWithFailures,
            _ => RunStatus::Ok,
        }
    }
}

/// One run from id assignment to its terminal sidecar.
///
/// Consumed by [`RunSession::run`]. The id, annotations, and start timestamp
/// are fixed at [`RunSession::start`].
#[must_use = "a started run must be finished with RunSession::run"]
pub struct RunSession {
    storage: Arc<dyn StorageBackend>,
    kind: RunKind,
    run_id: RunId,
    annotations: RunAnnotations,
    output_root: String,
    write_mode: WriteMode,
    started: Instant,
    created_at: String,
    /// Interior so a run can replace one resolved value after inputs open.
    /// The terminal write reads it once.
    parameter_report: Mutex<Option<ParameterReport>>,
}

impl RunSession {
    /// Assign the run id and check `{output_root}/metadata/` before any work.
    ///
    /// `write_mode` is the result write mode. Under
    /// [`WriteMode::ErrorIfExists`] an existing non-failed sidecar for this
    /// run id is an error here, so a rerun never replaces results that the
    /// surviving document still describes. Other modes proceed; the terminal
    /// write applies the same mode.
    pub fn start(
        storage: Arc<dyn StorageBackend>,
        kind: RunKind,
        annotations: RunAnnotations,
        output_root: impl Into<String>,
        write_mode: WriteMode,
    ) -> Result<Self, RunMetadataError> {
        let run_id = annotations.resolve_run_id();
        let output_root = output_root.into();
        if write_mode == WriteMode::ErrorIfExists {
            let path = sidecar_path(storage.as_ref(), &output_root, kind, run_id.as_str());
            let exists = storage
                .exists(&path)
                .map_err(|source| RunMetadataError::storage(format!("stat '{path}'"), source))?;
            // An unreadable existing sidecar is not failed, so ErrorIfExists refuses the run.
            if exists && !existing_sidecar_status_is_failed(storage.as_ref(), &path) {
                return Err(RunMetadataError::SidecarExists { path });
            }
        }
        Ok(Self {
            storage,
            kind,
            run_id,
            annotations,
            output_root,
            write_mode,
            started: Instant::now(),
            created_at: now_rfc3339(),
            parameter_report: Mutex::new(None),
        })
    }

    /// Store the resolved-parameter report. Must be called before [`Self::run`].
    ///
    /// Calling `run` without a report is a programming error: the writer does
    /// not emit a v3 sidecar that omits `parameter_resolution`.
    pub fn with_parameter_report(self, report: ParameterReport) -> Self {
        *self.parameter_report.lock().expect("parameter report lock") = Some(report);
        self
    }

    /// Replace the stored report after an input resolves a value the builder
    /// could not know. [`Self::run`] writes this report, including the
    /// `status=failed` document when later work errors.
    pub fn set_parameter_report(&self, report: ParameterReport) {
        *self.parameter_report.lock().expect("parameter report lock") = Some(report);
    }

    /// The report the terminal sidecar will store. A caller replaces one
    /// resolved value and writes it back with [`Self::set_parameter_report`].
    pub fn parameter_report(&self) -> ParameterReport {
        self.parameter_report
            .lock()
            .expect("parameter report lock")
            .clone()
            .expect(
                "RunSession::run requires with_parameter_report before run; \
                 refusing to write a sidecar without parameter_resolution",
            )
    }

    /// [`RunSession::start`] on the backend that serves `output_root`,
    /// consuming the storage policy the composition root accepted.
    ///
    /// A local output root needs no setup at all; a remote one acquires the
    /// lazily-built runtime of the accepted policy — refused with the named
    /// missing-setup diagnosis when the composition root accepted nothing,
    /// never an implicit default.
    ///
    /// # Arguments
    ///
    /// * `kind` — the sidecar identity for this analysis.
    /// * `annotations` — run id, description, and tags persisted on
    ///   the envelope.
    /// * `output_root` — the analysis output root the sidecar is written
    ///   under; the `gs://`/`s3://` prefix selects the object-store backend,
    ///   anything else the local one.
    /// * `write_mode` — the result write mode, applied to the terminal
    ///   sidecar write exactly as [`RunSession::start`] applies it.
    pub fn open(
        kind: RunKind,
        annotations: RunAnnotations,
        output_root: impl Into<String>,
        write_mode: WriteMode,
    ) -> Result<Self, RunMetadataError> {
        let output_root = output_root.into();
        let storage = empiroar_storage::create_storage_backend(&output_root)
            .map_err(|source| RunMetadataError::storage(format!("open '{output_root}'"), source))?;
        Self::start(storage, kind, annotations, output_root, write_mode)
    }

    pub fn run_id(&self) -> &RunId {
        &self.run_id
    }

    pub fn annotations(&self) -> &RunAnnotations {
        &self.annotations
    }

    pub fn output_root(&self) -> &str {
        &self.output_root
    }

    pub fn sidecar_path(&self) -> String {
        sidecar_path(
            self.storage.as_ref(),
            &self.output_root,
            self.kind,
            self.run_id.as_str(),
        )
    }

    /// Run `work` and write the terminal sidecar.
    ///
    /// `Ok((value, report))` writes the report and returns `value`; a failed
    /// write is returned as the run error. `Err(e)` writes `status=failed`
    /// with `failed_payload()` and returns `e`; a failure to write that
    /// document is logged so it never replaces `e`.
    pub fn run<T, P, E>(
        self,
        work: impl FnOnce(&Self) -> Result<(T, RunReport<P>), E>,
        failed_payload: impl FnOnce() -> P,
    ) -> Result<T, E>
    where
        P: Serialize,
        E: From<RunMetadataError>,
    {
        self.run_reporting(work, |_| failed_payload())
    }

    /// [`Self::run`], passing the work error into the failed payload.
    ///
    /// A discover or startup failure has no worker outcome. The payload
    /// closure is the only place that message can land on the sidecar.
    /// Store `Display` of the error. A `String` error's `Display` is the
    /// message the caller returned.
    pub fn run_reporting<T, P, E>(
        self,
        work: impl FnOnce(&Self) -> Result<(T, RunReport<P>), E>,
        failed_payload: impl FnOnce(&E) -> P,
    ) -> Result<T, E>
    where
        P: Serialize,
        E: From<RunMetadataError>,
    {
        if self
            .parameter_report
            .lock()
            .expect("parameter report lock")
            .is_none()
        {
            panic!(
                "RunSession::run requires with_parameter_report before run; \
                 refusing to write a sidecar without parameter_resolution"
            );
        }
        match work(&self) {
            Ok((value, report)) => {
                self.complete(report)?;
                Ok(value)
            }
            Err(error) => {
                self.fail(failed_payload(&error));
                Err(error)
            }
        }
    }

    fn complete<P: Serialize>(self, report: RunReport<P>) -> Result<(), RunMetadataError> {
        let status = report.status();
        let summary_lines = report.summary_lines;
        let mut envelope = self
            .envelope(report.payload, status)
            .with_resource_profile(report.resource_profile)
            .with_error_totals(report.error_totals);
        match self.write(&envelope) {
            Ok(outcome) => {
                // A skipped write leaves an earlier run's document at the
                // path, which these lines do not describe.
                if matches!(outcome, MetadataWriteOutcome::Written(_)) && !summary_lines.is_empty()
                {
                    log::info!("{}", summary_lines.join("\n"));
                }
                log_outcome(self.kind, status, &outcome);
                Ok(())
            }
            Err(error) => {
                envelope.status = RunStatus::Failed;
                match self.write(&envelope) {
                    Ok(outcome) => log_outcome(self.kind, RunStatus::Failed, &outcome),
                    Err(e) => log::warn!(
                        "Could not record status=failed for run '{}' after the sidecar write failed: {e}",
                        self.run_id
                    ),
                }
                Err(error)
            }
        }
    }

    fn fail<P: Serialize>(self, payload: P) {
        let envelope = self.envelope(payload, RunStatus::Failed);
        match self.write(&envelope) {
            Ok(outcome) => log_outcome(self.kind, RunStatus::Failed, &outcome),
            Err(e) => log::warn!(
                "Could not write the status=failed sidecar for run '{}': {e}",
                self.run_id
            ),
        }
    }

    fn envelope<P: Serialize>(&self, payload: P, status: RunStatus) -> RunMetadataEnvelope<P> {
        RunMetadataEnvelope::stamped(
            self.kind.analysis_type,
            self.run_id.as_str(),
            self.created_at.clone(),
            self.output_root.clone(),
            self.started.elapsed().as_secs_f64(),
            payload,
            self.parameter_report(),
        )
        .with_annotations(&self.annotations)
        .with_status(status)
    }

    fn write<P: Serialize>(
        &self,
        envelope: &RunMetadataEnvelope<P>,
    ) -> Result<MetadataWriteOutcome, RunMetadataError> {
        write_sidecar(
            self.storage.as_ref(),
            &self.output_root,
            &self.kind.file_name(self.run_id.as_str()),
            envelope,
            self.write_mode,
        )
    }
}

fn log_outcome(kind: RunKind, status: RunStatus, outcome: &MetadataWriteOutcome) {
    match outcome {
        MetadataWriteOutcome::Written(path) if status == RunStatus::Failed => {
            log::info!("Wrote failed {} run metadata to {path}", kind.analysis_type)
        }
        MetadataWriteOutcome::Written(path) => {
            log::info!("Wrote {} run metadata to {path}", kind.analysis_type)
        }
        MetadataWriteOutcome::Skipped(path) => log::warn!(
            "{} run metadata already existed at {path} and was left in place",
            kind.analysis_type
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parameter_report::{ParameterKind, ParameterReportBuilder};
    use empiroar_storage::InMemoryStorageBackend;

    fn report() -> ParameterReport {
        ParameterReportBuilder::new()
            .defaulted("n", ParameterKind::Parameter, 0)
            .unwrap()
            .build()
            .unwrap()
    }

    const DUMMY: RunKind = RunKind::new("dummy", "dummy_run");
    const ROOT: &str = "memory://out";

    #[derive(Serialize)]
    struct Payload {
        n: u32,
    }

    fn annotations(run_id: &str) -> RunAnnotations {
        RunAnnotations {
            run_id: Some(RunId::parse(run_id).unwrap()),
            description: Some("desc".into()),
            tags: vec!["a".into()],
        }
    }

    fn storage() -> Arc<dyn StorageBackend> {
        Arc::new(InMemoryStorageBackend::new())
    }

    fn start(storage: &Arc<dyn StorageBackend>, run_id: &str, mode: WriteMode) -> RunSession {
        RunSession::start(storage.clone(), DUMMY, annotations(run_id), ROOT, mode)
            .unwrap()
            .with_parameter_report(report())
    }

    fn run_ok(session: RunSession, n: u32) -> Result<(), Box<dyn Error>> {
        session.run(
            |_| Ok::<_, Box<dyn Error>>(((), RunReport::ok(Payload { n }))),
            || Payload { n: 0 },
        )
    }

    fn doc(storage: &Arc<dyn StorageBackend>, run_id: &str) -> serde_json::Value {
        read_run_metadata(storage.as_ref(), ROOT, DUMMY, run_id).unwrap()
    }

    #[test]
    fn run_writes_the_report_under_the_kind_prefix() {
        let storage = storage();
        let session = start(&storage, "r1", WriteMode::ErrorIfExists);
        assert!(session
            .sidecar_path()
            .ends_with("metadata/dummy_run__r1.jsonl"));
        run_ok(session, 7).unwrap();

        let json = doc(&storage, "r1");
        assert_eq!(json["metadata_schema_version"], 3);
        assert_eq!(json["parameter_resolution"], report().to_json());
        assert_eq!(json["analysis_type"], "dummy");
        assert_eq!(json["status"], "ok");
        assert_eq!(json["description"], "desc");
        assert_eq!(json["tags"], serde_json::json!(["a"]));
        assert_eq!(json["analysis_specific"]["n"], 7);
    }

    /// Summary lines are a log rendering of the payload, not a sidecar field.
    #[test]
    fn summary_lines_do_not_change_the_written_document() {
        let storage = storage();
        run_ok(start(&storage, "plain", WriteMode::ErrorIfExists), 7).unwrap();
        start(&storage, "summarized", WriteMode::ErrorIfExists)
            .run(
                |_| {
                    Ok::<_, Box<dyn Error>>((
                        (),
                        RunReport::ok(Payload { n: 7 })
                            .with_summary_lines(vec!["dummy run summary:".into(), "  n: 7".into()]),
                    ))
                },
                || Payload { n: 0 },
            )
            .unwrap();
        let strip = |mut json: serde_json::Value| {
            for key in ["run_id", "created_at", "duration_seconds", "machine_info"] {
                json.as_object_mut().unwrap().remove(key);
            }
            json
        };
        assert_eq!(
            strip(doc(&storage, "summarized")),
            strip(doc(&storage, "plain"))
        );
    }

    /// `--notes` was retired in favour of `--description`; a newly written
    /// envelope must not carry the key, whatever the annotations hold.
    #[test]
    fn a_newly_written_envelope_has_no_notes_key() {
        let storage = storage();
        run_ok(start(&storage, "r1", WriteMode::ErrorIfExists), 1).unwrap();
        assert!(doc(&storage, "r1").get("notes").is_none());
    }

    /// Envelopes written before the flag was retired still carry `notes`. The
    /// reader must keep returning them: the envelope has no
    /// `deny_unknown_fields`, and the raw document is passed through untouched.
    #[test]
    fn a_legacy_envelope_with_notes_still_loads() {
        let storage = storage();
        run_ok(start(&storage, "r1", WriteMode::ErrorIfExists), 1).unwrap();
        let mut legacy = doc(&storage, "r1");
        legacy["notes"] = serde_json::json!("written by an older release");
        let path = sidecar_path(storage.as_ref(), ROOT, DUMMY, "r1");
        storage
            .write_file(&path, format!("{legacy}\n").into_bytes())
            .unwrap();

        // Deserialize what the reader returned, not the value written above,
        // so the read path and the typed envelope are both exercised.
        let typed: RunMetadataEnvelope<serde_json::Value> =
            serde_json::from_value(doc(&storage, "r1"))
                .expect("legacy envelope still deserializes");
        assert_eq!(typed.run_id, "r1");
    }

    #[test]
    fn start_refuses_an_existing_sidecar_before_any_work() {
        let storage = storage();
        run_ok(start(&storage, "r1", WriteMode::ErrorIfExists), 1).unwrap();

        let err = RunSession::start(
            storage.clone(),
            DUMMY,
            annotations("r1"),
            ROOT,
            WriteMode::ErrorIfExists,
        )
        .err()
        .expect("a second error-if-exists start must fail");
        assert!(matches!(err, RunMetadataError::SidecarExists { .. }));
        assert!(err.to_string().contains("already exists"));
        assert_eq!(doc(&storage, "r1")["analysis_specific"]["n"], 1);
    }

    #[test]
    fn start_accepts_a_prior_failed_sidecar_and_the_retry_replaces_it() {
        let storage = storage();
        let failed = start(&storage, "r1", WriteMode::ErrorIfExists).run(
            |_| Err::<((), RunReport<Payload>), Box<dyn Error>>("boom".into()),
            || Payload { n: 0 },
        );
        assert_eq!(failed.unwrap_err().to_string(), "boom");
        assert_eq!(doc(&storage, "r1")["status"], "failed");

        run_ok(start(&storage, "r1", WriteMode::ErrorIfExists), 5).unwrap();
        let json = doc(&storage, "r1");
        assert_eq!(json["status"], "ok");
        assert_eq!(json["analysis_specific"]["n"], 5);
    }

    #[test]
    fn skip_existing_still_replaces_a_prior_failed_sidecar() {
        let storage = storage();
        let _ = start(&storage, "r1", WriteMode::AppendSkipExisting).run(
            |_| Err::<((), RunReport<Payload>), Box<dyn Error>>("boom".into()),
            || Payload { n: 0 },
        );
        run_ok(start(&storage, "r1", WriteMode::AppendSkipExisting), 4).unwrap();
        let json = doc(&storage, "r1");
        assert_eq!(json["status"], "ok");
        assert_eq!(json["analysis_specific"]["n"], 4);
    }

    #[test]
    fn replacing_modes_proceed_and_skip_existing_keeps_the_original() {
        let storage = storage();
        run_ok(start(&storage, "r1", WriteMode::ErrorIfExists), 1).unwrap();

        run_ok(start(&storage, "r1", WriteMode::AppendSkipExisting), 2).unwrap();
        assert_eq!(doc(&storage, "r1")["analysis_specific"]["n"], 1);

        run_ok(start(&storage, "r1", WriteMode::Overwrite), 3).unwrap();
        assert_eq!(doc(&storage, "r1")["analysis_specific"]["n"], 3);
    }

    #[test]
    fn failed_work_writes_the_failed_payload_and_returns_the_work_error() {
        let storage = storage();
        let result: Result<(), Box<dyn Error>> = start(&storage, "r1", WriteMode::ErrorIfExists)
            .run(|_| Err("input missing".into()), || Payload { n: 42 });
        assert_eq!(result.unwrap_err().to_string(), "input missing");

        let json = doc(&storage, "r1");
        assert_eq!(json["status"], "failed");
        assert_eq!(json["run_id"], "r1");
        assert_eq!(json["analysis_specific"]["n"], 42);
        assert_eq!(json["parameter_resolution"], report().to_json());
    }

    #[test]
    #[should_panic(expected = "with_parameter_report")]
    fn run_without_a_parameter_report_is_a_programming_error() {
        let storage = storage();
        let session = RunSession::start(
            storage,
            DUMMY,
            annotations("r1"),
            ROOT,
            WriteMode::ErrorIfExists,
        )
        .unwrap();
        let _ = session.run(
            |_| Ok::<_, Box<dyn Error>>(((), RunReport::ok(Payload { n: 1 }))),
            || Payload { n: 0 },
        );
    }

    #[test]
    fn report_status_follows_failed_flag_then_error_totals() {
        let storage = storage();
        let totals = EnvelopeErrorTotals {
            work_units_with_failures: 1,
            ..EnvelopeErrorTotals::default()
        };
        start(&storage, "partial", WriteMode::ErrorIfExists)
            .run(
                |_| {
                    Ok::<_, Box<dyn Error>>((
                        (),
                        RunReport::ok(Payload { n: 1 }).with_error_totals(Some(totals.clone())),
                    ))
                },
                || Payload { n: 0 },
            )
            .unwrap();
        let json = doc(&storage, "partial");
        assert_eq!(json["status"], "completed_with_failures");
        assert_eq!(json["error_totals"]["work_units_with_failures"], 1);

        start(&storage, "failed", WriteMode::ErrorIfExists)
            .run(
                |_| Ok::<_, Box<dyn Error>>(((), RunReport::failed(Payload { n: 2 }))),
                || Payload { n: 0 },
            )
            .unwrap();
        let json = doc(&storage, "failed");
        assert_eq!(json["status"], "failed");
        assert_eq!(json["analysis_specific"]["n"], 2);
    }

    /// A sidecar that appeared after `start` (a concurrent run with the same
    /// pinned id) fails the terminal write and is not replaced by status=failed.
    #[test]
    fn terminal_write_collision_returns_the_error_and_keeps_the_other_document() {
        let storage = storage();
        let late = start(&storage, "r1", WriteMode::ErrorIfExists);
        run_ok(start(&storage, "r1", WriteMode::ErrorIfExists), 1).unwrap();

        let err = run_ok(late, 2).unwrap_err();
        assert!(err.to_string().contains("already exists"), "{err}");
        let json = doc(&storage, "r1");
        assert_eq!(json["status"], "ok");
        assert_eq!(json["analysis_specific"]["n"], 1);
    }

    #[test]
    fn created_at_is_fixed_at_start() {
        let storage = storage();
        let session = start(&storage, "r1", WriteMode::ErrorIfExists);
        let created_at = session.created_at.clone();
        std::thread::sleep(std::time::Duration::from_millis(5));
        run_ok(session, 1).unwrap();
        let json = doc(&storage, "r1");
        assert_eq!(json["created_at"], created_at);
        assert!(json["duration_seconds"].as_f64().unwrap() >= 0.005);
    }

    #[test]
    fn work_sees_the_assigned_run_id() {
        let storage = storage();
        let session = RunSession::start(
            storage.clone(),
            DUMMY,
            RunAnnotations::default(),
            ROOT,
            WriteMode::ErrorIfExists,
        )
        .unwrap()
        .with_parameter_report(report());
        let seen = session
            .run(
                |s| Ok::<_, Box<dyn Error>>((s.run_id().clone(), RunReport::ok(Payload { n: 1 }))),
                || Payload { n: 0 },
            )
            .unwrap();
        assert_eq!(doc(&storage, seen.as_str())["run_id"], seen.as_str());
    }

    /// The session open needs no storage setup on a local root: `open`
    /// reaches the same `start` path and a local path never consults the
    /// storage-policy owner. The remote branches (missing-policy refusal,
    /// accepted-policy consumption) are pinned by a fresh-process contract
    /// binary that owns its process's owner state.
    #[test]
    fn open_on_a_local_root_needs_no_storage_setup() {
        let dir = tempfile::tempdir().expect("tempdir");
        let root = dir.path().join("runs").to_string_lossy().into_owned();
        let local = RunSession::open(DUMMY, annotations("r1"), &root, WriteMode::ErrorIfExists)
            .expect("a local root opens without any storage setup")
            .with_parameter_report(report());
        run_ok(local, 3).unwrap();

        // Locate the sidecar through the same public helper the run used,
        // rather than re-deriving the local join by hand.
        let path = sidecar_path(
            &empiroar_storage::LocalStorageBackend::new(),
            &root,
            DUMMY,
            "r1",
        );
        let json: serde_json::Value =
            serde_json::from_str(&std::fs::read_to_string(&path).expect("sidecar exists"))
                .expect("sidecar parses");
        assert_eq!(json["status"], "ok");
        assert_eq!(json["analysis_specific"]["n"], 3);
    }
}
