//! JSON-schema conformance for `VariantListSourceProvenance`, the shared
//! `variant_list_sources` entry in `run_metadata_envelope.schema.json`.
//!
//! The probe schema references the entry the way an analysis schema does,
//! by a fragment of the envelope resolved against the probe's own `$id`, so
//! these tests also pin that the cross-file reference resolves through the
//! conformance validator. Lives here because this crate already sees both
//! `empiroar-identity` and the conformance validator.

use empiroar_identity::variant_source::{VariantListSourceKind, VariantListSourceProvenance};
use empiroar_run_metadata_conformance::{
    assert_conforms, schema_errors, validator, ENVELOPE_SCHEMA,
};
use jsonschema::Validator;
use serde_json::Value;

const SOURCES_SCHEMA: &str = r#"{
    "$schema": "https://json-schema.org/draft/2020-12/schema",
    "$id": "https://empiroar.io/schemas/variant_list_sources_probe.schema.json",
    "type": "array",
    "items": { "$ref": "run_metadata_envelope.schema.json#/$defs/VariantListSourceProvenance" }
}"#;

fn sources_validator() -> Validator {
    validator(SOURCES_SCHEMA)
}

fn file_entry() -> VariantListSourceProvenance {
    VariantListSourceProvenance {
        analysis_sample_set_id: None,
        kind: VariantListSourceKind::File,
        path: "s3://bucket/lists/keep.txt".to_string(),
        partition_sample_set_id: None,
        owner_run_ids: Vec::new(),
        resolved_file_count: 1,
        id_count: 1200,
        id_digest: "3f9a0c11d27e4b85".to_string(),
    }
}

fn prune_root_entry() -> VariantListSourceProvenance {
    VariantListSourceProvenance {
        analysis_sample_set_id: None,
        kind: VariantListSourceKind::PruneRoot,
        path: "s3://bucket/prune".to_string(),
        partition_sample_set_id: Some("EUR".to_string()),
        owner_run_ids: vec!["prune-a".to_string(), "prune-b".to_string()],
        resolved_file_count: 22,
        id_count: 48_311,
        id_digest: "00c4e1f2a9b8d7e6".to_string(),
    }
}

fn inline_entry() -> VariantListSourceProvenance {
    VariantListSourceProvenance {
        analysis_sample_set_id: None,
        kind: VariantListSourceKind::Inline,
        path: "inline".to_string(),
        partition_sample_set_id: None,
        owner_run_ids: Vec::new(),
        resolved_file_count: 0,
        id_count: 3,
        id_digest: "ffffffffffffffff".to_string(),
    }
}

fn per_sample_set_entry() -> VariantListSourceProvenance {
    VariantListSourceProvenance {
        kind: VariantListSourceKind::PrunePartition,
        path: "s3://bucket/prune/sample_set_id=AFR".to_string(),
        partition_sample_set_id: Some("AFR".to_string()),
        owner_run_ids: vec!["prune-a".to_string()],
        resolved_file_count: 21,
        id_count: 51_002,
        id_digest: "0000000000000000".to_string(),
        analysis_sample_set_id: None,
    }
    .for_analysis_sample_set("AFR")
}

fn to_json(entry: &VariantListSourceProvenance) -> Value {
    serde_json::to_value(entry).expect("provenance serializes")
}

fn keys(doc: &Value) -> Vec<&str> {
    let mut keys: Vec<&str> = doc
        .as_object()
        .expect("provenance is an object")
        .keys()
        .map(String::as_str)
        .collect();
    keys.sort_unstable();
    keys
}

#[test]
fn every_serialized_provenance_shape_conforms_to_the_envelope_def() {
    let validator = sources_validator();
    let entries = [
        ("file", file_entry()),
        ("prune_root", prune_root_entry()),
        ("inline", inline_entry()),
        ("per sample set", per_sample_set_entry()),
    ];
    for (label, entry) in &entries {
        assert_conforms(&validator, label, &Value::Array(vec![to_json(entry)]));
    }
    let all: Vec<Value> = entries.iter().map(|(_, e)| to_json(e)).collect();
    assert_conforms(&validator, "every shape", &Value::Array(all));
}

/// The def's `required` names and its `properties` names, each sorted.
fn def_names() -> (Vec<String>, Vec<String>) {
    let envelope: Value = serde_json::from_str(ENVELOPE_SCHEMA).expect("envelope is JSON");
    let def = &envelope["$defs"]["VariantListSourceProvenance"];
    let mut required: Vec<String> = def["required"]
        .as_array()
        .expect("def lists required")
        .iter()
        .map(|name| name.as_str().expect("required name").to_string())
        .collect();
    required.sort_unstable();
    let mut properties: Vec<String> = def["properties"]
        .as_object()
        .expect("def lists properties")
        .keys()
        .cloned()
        .collect();
    properties.sort_unstable();
    (required, properties)
}

#[test]
fn serialization_omits_exactly_the_optional_fields_the_def_allows_absent() {
    let (required, properties) = def_names();
    assert_eq!(keys(&to_json(&file_entry())), required);
    assert_eq!(keys(&to_json(&inline_entry())), required);
    let prune_root = to_json(&prune_root_entry());
    assert_eq!(prune_root["kind"], "prune_root");
    assert_eq!(
        prune_root["owner_run_ids"],
        serde_json::json!(["prune-a", "prune-b"])
    );
    assert_eq!(prune_root["partition_sample_set_id"], "EUR");
    assert!(prune_root.get("analysis_sample_set_id").is_none());
    let per_sample_set = to_json(&per_sample_set_entry());
    assert_eq!(per_sample_set["kind"], "prune_partition");
    assert_eq!(per_sample_set["analysis_sample_set_id"], "AFR");
    assert_eq!(keys(&per_sample_set), properties);
}

#[test]
fn the_def_rejects_malformed_entries() {
    let validator = sources_validator();
    let mutated = |mutate: fn(&mut Value)| {
        let mut doc = to_json(&prune_root_entry());
        mutate(&mut doc);
        Value::Array(vec![doc])
    };
    let cases: [(&str, Value, &str); 7] = [
        (
            "uppercase digest",
            mutated(|d| d["id_digest"] = "3F9A0C11D27E4B85".into()),
            "id_digest",
        ),
        (
            "short digest",
            mutated(|d| d["id_digest"] = "3f9a0c11d27e4b8".into()),
            "id_digest",
        ),
        (
            "unknown kind",
            mutated(|d| d["kind"] = "glob".into()),
            "kind",
        ),
        (
            "extra field",
            mutated(|d| d["ids"] = serde_json::json!(["rs1"])),
            "ids",
        ),
        (
            "missing digest",
            mutated(|d| {
                d.as_object_mut().unwrap().remove("id_digest");
            }),
            "id_digest",
        ),
        (
            "negative count",
            mutated(|d| d["id_count"] = (-1).into()),
            "id_count",
        ),
        (
            "non-string owner",
            mutated(|d| d["owner_run_ids"] = serde_json::json!([7])),
            "owner_run_ids",
        ),
    ];
    for (label, doc, needle) in cases {
        let errors = schema_errors(&validator, &doc);
        assert_eq!(errors.len(), 1, "{label}: {errors:?}");
        assert!(errors[0].contains(needle), "{label}: {errors:?}");
    }
}
