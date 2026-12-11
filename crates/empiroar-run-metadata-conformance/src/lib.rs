//! Test-only conformance checks for run-metadata sidecars.
//!
//! [`validator`] compiles an analysis schema with the shared envelope
//! registered under its `$id`, so `"$ref": "run_metadata_envelope.schema.json"`
//! resolves offline. [`Golden`] writes a sidecar through a real
//! [`RunSession`], validates it, and pins it to a checked-in fixture under
//! `python/empiroar/tests/fixtures/run_metadata/{dir}/metadata/`, the layout
//! the Python readers open. Set `EMPIROAR_UPDATE_RUN_METADATA_FIXTURES=1` to
//! rewrite the fixtures instead of comparing against them.

use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;

use empiroar_runtime::parameter_report::ParameterReport;
use empiroar_runtime::run_metadata::{
    read_run_metadata, MachineInfo, ResourceProfileSummary, RunAnnotations, RunId, RunKind,
    RunReport, RunSession,
};
use empiroar_storage::{InMemoryStorageBackend, StorageBackend, WriteMode};
use jsonschema::{Resource, Validator};
use serde::Serialize;
use serde_json::Value;

/// The shared header schema; the validator for analyses without their own.
pub const ENVELOPE_SCHEMA: &str =
    include_str!("../../empiroar/schemas/run_metadata_envelope.schema.json");

const UPDATE_FIXTURES_ENV: &str = "EMPIROAR_UPDATE_RUN_METADATA_FIXTURES";
const COMPLETED_RUN_ID: &str = "fixture-completed";
const FAILED_RUN_ID: &str = "fixture-failed";
const WORK_ERROR: &str = "fixture input is missing";

/// Compile `schema` with the envelope registered under its `$id`.
pub fn validator(schema: &str) -> Validator {
    let envelope: Value = serde_json::from_str(ENVELOPE_SCHEMA).expect("envelope schema is JSON");
    let id = envelope["$id"]
        .as_str()
        .expect("envelope schema has an $id")
        .to_string();
    let schema: Value = serde_json::from_str(schema).expect("schema is JSON");
    jsonschema::options()
        .with_resource(
            id,
            Resource::from_contents(envelope).expect("envelope schema is a resource"),
        )
        .build(&schema)
        .expect("schema compiles")
}

/// Every validation error in `doc`, one `instance_path: message` line each.
pub fn schema_errors(validator: &Validator, doc: &Value) -> Vec<String> {
    validator
        .iter_errors(doc)
        .map(|e| format!("{}: {e}", e.instance_path))
        .collect()
}

pub fn assert_conforms(validator: &Validator, label: &str, doc: &Value) {
    let errors = schema_errors(validator, doc);
    assert!(
        errors.is_empty(),
        "{label} does not conform to its schema:\n  {}",
        errors.join("\n  ")
    );
}

/// Golden sidecars for one analysis: `fixture-completed` (the work returned
/// a report; status is derived from it) and `fixture-failed` (the work
/// returned `Err`; the payload comes from the analysis's failed builder).
pub struct Golden {
    dir: &'static str,
    kind: RunKind,
    validator: Validator,
    parameter_report: Option<ParameterReport>,
}

impl Golden {
    /// `dir` is the fixture output root under `run_metadata/`. `schema` is
    /// the analysis schema, or [`ENVELOPE_SCHEMA`] when it has none.
    pub fn new(dir: &'static str, kind: RunKind, schema: &str) -> Self {
        Self {
            dir,
            kind,
            validator: validator(schema),
            parameter_report: None,
        }
    }

    /// Attach the report `RunSession::run` stores. Required once the session
    /// refuses a sidecar without `parameter_resolution`. Callers that have not
    /// moved to v3 leave this unset and keep the panic.
    pub fn with_parameter_report(mut self, report: ParameterReport) -> Self {
        self.parameter_report = Some(report);
        self
    }

    /// The pinned `fixture-completed` document.
    pub fn completed<P: Serialize>(&self, report: RunReport<P>) -> Value {
        self.check_completed(COMPLETED_RUN_ID, report)
    }

    /// A further completed document under its own `run_id`, for an analysis
    /// whose completed payload has more than one shape. `run_id` must start
    /// with `fixture-completed-`.
    pub fn completed_as<P: Serialize>(&self, run_id: &str, report: RunReport<P>) -> Value {
        assert!(
            run_id.starts_with("fixture-completed-"),
            "{run_id}: extra completed goldens are named fixture-completed-*"
        );
        self.check_completed(run_id, report)
    }

    fn check_completed<P: Serialize>(&self, run_id: &str, report: RunReport<P>) -> Value {
        self.check(run_id, |session| {
            session
                .run(
                    |_| Ok::<_, Box<dyn Error>>(((), report)),
                    || unreachable!("the work succeeds"),
                )
                .expect("the completed run writes its report");
        })
    }

    /// The pinned `fixture-failed` document.
    pub fn failed<P: Serialize>(&self, failed_payload: impl FnOnce() -> P) -> Value {
        self.check_failed(FAILED_RUN_ID, failed_payload)
    }

    /// A further failed document under its own `run_id`, for an analysis
    /// whose failure payload has more than one shape. `run_id` must start
    /// with `fixture-failed-`.
    pub fn failed_as<P: Serialize>(
        &self,
        run_id: &str,
        failed_payload: impl FnOnce() -> P,
    ) -> Value {
        assert!(
            run_id.starts_with("fixture-failed-"),
            "{run_id}: extra failed goldens are named fixture-failed-*"
        );
        self.check_failed(run_id, failed_payload)
    }

    fn check_failed<P: Serialize>(
        &self,
        run_id: &str,
        failed_payload: impl FnOnce() -> P,
    ) -> Value {
        self.check(run_id, |session| {
            let error = session
                .run(
                    |_| Err::<((), RunReport<P>), Box<dyn Error>>(WORK_ERROR.into()),
                    failed_payload,
                )
                .expect_err("the work fails");
            assert_eq!(error.to_string(), WORK_ERROR);
        })
    }

    fn check(&self, run_id: &str, run: impl FnOnce(RunSession)) -> Value {
        let storage: Arc<dyn StorageBackend> = Arc::new(InMemoryStorageBackend::new());
        let root = format!("/results/{}", self.dir);
        let mut session = RunSession::start(
            storage.clone(),
            self.kind,
            annotations(run_id),
            root.clone(),
            WriteMode::ErrorIfExists,
        )
        .expect("the session starts");
        if let Some(report) = self.parameter_report.clone() {
            session = session.with_parameter_report(report);
        }
        run(session);
        let doc = read_run_metadata(storage.as_ref(), &root, self.kind, run_id)
            .expect("the sidecar was written");
        let label = format!("{}/{run_id}", self.dir);
        assert_conforms(&self.validator, &label, &doc);
        let doc = normalized(doc);
        self.pin(run_id, &label, &doc);
        doc
    }

    fn pin(&self, run_id: &str, label: &str, doc: &Value) {
        let path = fixture_root()
            .join(self.dir)
            .join("metadata")
            .join(self.kind.file_name(run_id));
        let line = serde_json::to_string(doc).expect("sidecar serializes") + "\n";
        if std::env::var(UPDATE_FIXTURES_ENV).as_deref() == Ok("1") {
            std::fs::create_dir_all(path.parent().expect("fixture has a parent"))
                .expect("fixture directory is writable");
            std::fs::write(&path, line).expect("fixture is writable");
            return;
        }
        let pinned = std::fs::read_to_string(&path).unwrap_or_else(|e| {
            panic!(
                "{label}: missing fixture {} ({e}); regenerate with {UPDATE_FIXTURES_ENV}=1",
                path.display()
            )
        });
        let pinned: Value = serde_json::from_str(&pinned).expect("fixture is JSON");
        assert!(
            &pinned == doc,
            "{label}: sidecar differs from {}; regenerate with {UPDATE_FIXTURES_ENV}=1 \
             if the change is intended\nwritten: {line}",
            path.display()
        );
    }
}

fn annotations(run_id: &str) -> RunAnnotations {
    RunAnnotations {
        run_id: Some(RunId::parse(run_id).expect("fixture run id is valid")),
        description: Some("golden run-metadata fixture".to_string()),
        tags: vec!["fixture".to_string(), "golden".to_string()],
    }
}

fn fixture_root() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR"))
        .join("../../python/empiroar/tests/fixtures/run_metadata")
}

/// Replace clock, build, and host stamps with constants of the same shape.
fn normalized(mut doc: Value) -> Value {
    doc["created_at"] = "2026-01-01T00:00:00Z".into();
    doc["duration_seconds"] = 12.5.into();
    doc["tool_version"] = "0.0.0-fixture".into();
    doc["git_commit_hash"] = "0000000fixture".into();
    doc["machine_info"] = serde_json::to_value(MachineInfo {
        os: "linux".to_string(),
        arch: "x86_64".to_string(),
        num_cpus: 8,
        cpu_info: "fixture cpu".to_string(),
        blas_backend: "fixture blas".to_string(),
        total_ram_gb: Some(64.0),
    })
    .expect("machine info serializes");
    if doc.get("resource_profile").is_some_and(|p| !p.is_null()) {
        doc["resource_profile"] = serde_json::to_value(ResourceProfileSummary {
            mem_resident_min_gib: 1.0,
            mem_resident_max_gib: 4.0,
            mem_resident_mean_gib: 2.5,
            cpu_min_pct: 10.0,
            cpu_max_pct: 90.0,
            cpu_mean_pct: 55.0,
        })
        .expect("resource profile serializes");
    }
    doc
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_envelope_forbids_unknown_top_level_keys() {
        let validator = validator(ENVELOPE_SCHEMA);
        let mut doc = serde_json::json!({
            "metadata_schema_version": 3,
            "parameter_resolution": [],
            "analysis_type": "dummy",
            "run_id": "r1",
            "created_at": "2026-01-01T00:00:00Z",
            "output_root": "/out",
            "duration_seconds": 1.0,
            "tool_version": "0",
            "git_commit_hash": "0",
            "machine_info": {
                "os": "linux", "arch": "x86_64", "num_cpus": 1, "cpu_info": "c",
                "blas_backend": "b", "total_ram_gb": null
            },
            "tags": [],
            "status": "ok",
            "analysis_specific": {}
        });
        assert_conforms(&validator, "envelope", &doc);
        doc["unexpected"] = 1.into();
        let errors = schema_errors(&validator, &doc);
        assert_eq!(errors.len(), 1, "{errors:?}");
        assert!(errors[0].contains("unexpected"), "{errors:?}");
    }

    #[test]
    fn an_analysis_schema_resolves_the_envelope_and_keeps_its_rules() {
        let schema = r#"{
            "$schema": "https://json-schema.org/draft/2020-12/schema",
            "$id": "https://empiroar.io/schemas/dummy_run_metadata.schema.json",
            "$ref": "run_metadata_envelope.schema.json",
            "properties": {
                "analysis_type": { "const": "dummy" },
                "analysis_specific": {
                    "type": "object",
                    "additionalProperties": false,
                    "properties": { "n": { "type": "integer" } }
                }
            }
        }"#;
        let validator = validator(schema);
        let doc = |analysis_type: &str, payload: Value, extra: Option<&str>| {
            let mut doc = serde_json::json!({
                "metadata_schema_version": 3,
            "parameter_resolution": [], "analysis_type": analysis_type, "run_id": "r1",
                "created_at": "2026-01-01T00:00:00Z", "output_root": "/out",
                "duration_seconds": 1.0, "tool_version": "0", "git_commit_hash": "0",
                "machine_info": {
                    "os": "linux", "arch": "x86_64", "num_cpus": 1, "cpu_info": "c",
                    "blas_backend": "b", "total_ram_gb": null
                },
                "tags": [], "status": "failed", "analysis_specific": payload
            });
            if let Some(key) = extra {
                doc[key] = true.into();
            }
            doc
        };
        assert_conforms(
            &validator,
            "dummy",
            &doc("dummy", serde_json::json!({"n": 1}), None),
        );
        for (label, bad) in [
            (
                "analysis type",
                doc("other", serde_json::json!({"n": 1}), None),
            ),
            (
                "nested key",
                doc("dummy", serde_json::json!({"n": 1, "m": 2}), None),
            ),
            (
                "top-level key",
                doc("dummy", serde_json::json!({"n": 1}), Some("extra")),
            ),
        ] {
            assert!(
                !schema_errors(&validator, &bad).is_empty(),
                "{label} was accepted"
            );
        }
    }
}
