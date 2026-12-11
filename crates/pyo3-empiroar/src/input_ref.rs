//! Reader-input extraction for the generated tool configs (result chaining).
//!
//! The Python side of the contract lives in `empiroar.core.inputs`: a results
//! reader stands in for one of its config's path fields by exposing
//! `__empiroar_input__`, which returns an `InputRef` dict carrying exactly the
//! keys `kind`, `path`, `tool`, `run_id`, and `workflow_run_id`. This module is
//! the extension's side of that contract: the generated constructors call
//! [`extract_input_path`] for every field the xtask tool table marks as
//! accepting a reader, and pass the collected references plus the
//! caller-supplied `input_provenance` kwarg to [`merge_supplied_provenance`].
//! [`provenance_to_py`] renders the merged map for the read-only getter,
//! `to_dict()`, and `__getnewargs_ex__`, so the persisted run-state step and
//! the pickle round trip see plain JSON-safe dicts.
//!
//! The extraction is deliberately duck-typed — `hasattr` plus `call_method0`
//! — and never imports a Python module: the extension must accept any object
//! implementing the protocol (a results reader, or a workflow run)
//! without a compile-time or import-time dependency on the Python package.
//! That is also why the wrong-kind `TypeError` names the `kind` the object
//! *reported*, not its Python type: a future `ToolRun` delegate still fails
//! with its reader kind, keeping the message actionable.

use std::collections::BTreeMap;

use pyo3::exceptions::{PyTypeError, PyValueError};
use pyo3::intern;
use pyo3::prelude::*;
use pyo3::types::{PyDict, PyMapping, PyString, PyTuple, PyType};

/// One persisted input reference: the `InputRef` dict `__empiroar_input__`
/// returns, in the exact shape `to_dict()` and the run-state `tool_config`
/// persist.
///
/// Keys are ordered as the Python `TypedDict` declares them so
/// [`provenance_to_py`] renders a stable dict.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct InputRef {
    /// Reader class name the protocol reported, e.g. `"RoarDataset"`.
    pub kind: String,
    /// Path the downstream config field stores (the reader's `output_path`).
    pub path: String,
    /// Producing tool name (`Tool.name`), or `None` for a bare-path open.
    pub tool: Option<String>,
    /// Native run id (`RunHandle.run_id` / a step's `tool_config["run_id"]`).
    pub run_id: Option<String>,
    /// `empiroar-workflows` `ToolRun.run_id`, or `None` outside workflows.
    pub workflow_run_id: Option<String>,
}

/// Field name → input reference for one config. `BTreeMap` gives the
/// deterministic `to_dict()` ordering the constructor-round-trip tests pin.
pub type InputProvenance = BTreeMap<String, InputRef>;

/// Resolves one annotated field's value to its path string.
///
/// - `value` is a `str` → returned as-is; nothing is recorded in `provenance`.
/// - `value` has `__empiroar_input__` → the method is called, the returned
///   dict parsed, `kind` checked against `accepted`, the reference recorded
///   under `field` in `provenance`, and the reference's `path` returned.
/// - anything else (or a `kind` outside `accepted`) → `TypeError`.
///
/// Arguments:
/// - `value`: the Python object the caller passed for the field;
/// - `config`: generated config class name, for error messages;
/// - `field`: the config field's canonical name, the `provenance` key;
/// - `accepted`: reader class names the field's row allows;
/// - `provenance`: the map the surrounding constructor accumulates references
///   into, keyed by field name.
pub fn extract_input_path(
    value: &Bound<'_, PyAny>,
    config: &str,
    field: &str,
    accepted: &[&str],
    provenance: &mut InputProvenance,
) -> PyResult<String> {
    let py = value.py();
    // A plain str is used as given: no protocol round trip, no
    // provenance entry. This keeps the string-only call path unchanged.
    if value.is_instance_of::<PyString>() {
        return value.extract::<String>();
    }
    // Protocol detection is duck-typed on the attribute, never on a type or
    // module import, so any implementor (reader or future workflow run)
    // resolves here.
    // A reader class exposes an unbound method, not an instance path. Reject
    // types here so its missing-self error cannot hide the config/field context.
    if !value.is_instance_of::<PyType>() && value.hasattr(intern!(py, "__empiroar_input__"))? {
        let type_name = type_name(value);
        let returned = value.call_method0(intern!(py, "__empiroar_input__"))?;
        let record = parse_input_ref(&returned).map_err(|reason| {
            PyTypeError::new_err(format!(
                "{config}.{field}: {type_name}.__empiroar_input__() returned an invalid \
                 input reference: {reason}"
            ))
        })?;
        if !accepted.contains(&record.kind.as_str()) {
            // Name the reported kind, not the Python type: a future ToolRun
            // delegate reports its reader kind and the message stays truthful.
            return Err(PyTypeError::new_err(format!(
                "{config}.{field} accepts str | {}; got {}",
                accepted.join(" | "),
                record.kind
            )));
        }
        let path = record.path.clone();
        provenance.insert(field.to_string(), record);
        return Ok(path);
    }
    // Neither a str nor a protocol implementor: the same "accepts" message,
    // with the Python type name standing in for the reported kind.
    Err(PyTypeError::new_err(format!(
        "{config}.{field} accepts str | {}; got {}",
        accepted.join(" | "),
        type_name(value)
    )))
}

/// Validates the caller-supplied `input_provenance` kwarg and merges it with
/// the references extraction collected.
///
/// Revalidating on construction is what keeps the persisted record truthful:
/// a caller (or a batcher) that rebuilds a config from `to_dict()` with a
/// changed annotated path gets a `ValueError` naming the field instead of a
/// silently stale lineage entry.
///
/// Arguments:
/// - `config`: generated config class name, for error messages;
/// - `collected`: references gathered by [`extract_input_path`] this
///   construction, keyed by field name;
/// - `supplied`: the `input_provenance` kwarg value, `None` meaning absent;
/// - `fields`: every *annotated* field of the config as
///   `(name, resolved value, accepted kinds)`. The resolved value is the
///   field's stored string (or `None` for an unset `Option` field) that the
///   record's path must equal.
///
/// Errors:
/// - `TypeError` when `supplied` is neither `None`, a dict, nor a mapping;
/// - `ValueError` for an unknown field key, a disallowed `kind`, a path that
///   does not match the field's resolved value, or a field that received both
///   a reader argument and a kwarg entry.
pub fn merge_supplied_provenance(
    config: &str,
    collected: InputProvenance,
    supplied: Option<&Bound<'_, PyAny>>,
    fields: &[(&str, Option<&str>, &[&str])],
) -> PyResult<InputProvenance> {
    let Some(supplied) = supplied else {
        return Ok(collected);
    };
    // An explicit `input_provenance=None` is the documented default spelling,
    // not a mapping to merge.
    if supplied.is_none() {
        return Ok(collected);
    }
    let mut merged = collected;
    for (key, record_value) in mapping_entries(config, supplied)? {
        let key = mapping_key_name(&key)?;
        let Some((_, resolved, accepted)) = fields.iter().find(|(name, _, _)| *name == key) else {
            return Err(PyValueError::new_err(format!(
                "{config}.input_provenance names unknown input field '{key}'"
            )));
        };
        // Same parser as the live protocol return, so a round-tripped
        // `to_dict()` entry and a reader argument are indistinguishable in
        // validity and in error text.
        let record = parse_input_ref(&record_value).map_err(|reason| {
            PyTypeError::new_err(format!(
                "{config}.input_provenance['{key}'] is not a valid input reference: {reason}"
            ))
        })?;
        if !accepted.contains(&record.kind.as_str()) {
            return Err(PyValueError::new_err(format!(
                "{config}.input_provenance['{key}'] kind '{}' is not accepted (accepts {})",
                record.kind,
                accepted.join(" | ")
            )));
        }
        // Report the conflicting sources first, even when a freshly supplied
        // reader points elsewhere: dropping the old entry is the remedy.
        if merged.contains_key(&key) {
            return Err(PyValueError::new_err(format!(
                "{config}.{key} received a reader and an input_provenance entry; pass one \
                 (drop the '{key}' entry from input_provenance to use the reader)"
            )));
        }
        match resolved {
            Some(resolved) if *resolved == record.path => {}
            resolved => {
                return Err(PyValueError::new_err(format!(
                    "{config}.input_provenance['{key}'] path {} does not match {config}.{key} \
                     = {}",
                    PyString::new(supplied.py(), &record.path).repr()?,
                    match resolved {
                        Some(value) => PyString::new(supplied.py(), value).repr()?.to_string(),
                        None => "None".to_string(),
                    }
                )));
            }
        }
        merged.insert(key, record);
    }
    Ok(merged)
}

/// Renders `{field: {"kind": …, "path": …, "tool": …, "run_id": …,
/// "workflow_run_id": …}}` as a fresh dict.
///
/// Every value is a `str` or `None`, so the result is JSON-safe as-is —
/// that is what lets `to_dict()`, the run-state `tool_config` step, and
/// `__getnewargs_ex__` share one rendering without conversion layers.
/// Arguments: `py` is the interpreter token, `provenance` the map to render.
/// A fresh dict is returned every call; mutating it never touches the config.
pub fn provenance_to_py<'py>(
    py: Python<'py>,
    provenance: &InputProvenance,
) -> PyResult<Bound<'py, PyDict>> {
    let outer = PyDict::new(py);
    for (field, record) in provenance {
        let inner = PyDict::new(py);
        inner.set_item("kind", &record.kind)?;
        inner.set_item("path", &record.path)?;
        set_optional_item(&inner, "tool", &record.tool)?;
        set_optional_item(&inner, "run_id", &record.run_id)?;
        set_optional_item(&inner, "workflow_run_id", &record.workflow_run_id)?;
        outer.set_item(field, inner)?;
    }
    Ok(outer)
}

/// Parses the five canonical `InputRef` keys out of a dict-shaped value.
///
/// Returns the human-readable failure reason rather than a `PyErr` so each
/// caller can embed it in its own error context (`__empiroar_input__` versus
/// `input_provenance[key]`). Unknown extra keys are ignored on purpose: the
/// dict shape is open for additive, forward-compatible keys.
fn parse_input_ref(returned: &Bound<'_, PyAny>) -> Result<InputRef, String> {
    let dict = returned
        .cast::<PyDict>()
        .map_err(|_| format!("expected a dict, got {}", type_name(returned)))?;
    let kind = require_str(dict, "kind")?;
    let path = require_str(dict, "path")?;
    if path.is_empty() {
        return Err("'path' must not be empty".into());
    }
    Ok(InputRef {
        kind,
        path,
        tool: require_optional_str(dict, "tool")?,
        run_id: require_optional_str(dict, "run_id")?,
        workflow_run_id: require_optional_str(dict, "workflow_run_id")?,
    })
}

/// Reads a required `str` key from an `InputRef`-shaped dict.
///
/// Arguments: `dict` is the record and `key` the key to read. The `Err` string
/// is the reason [`parse_input_ref`] embeds, phrased for the dict contract.
fn require_str(dict: &Bound<'_, PyDict>, key: &str) -> Result<String, String> {
    let value = dict
        .get_item(key)
        .map_err(|_| format!("'{key}' could not be read"))?
        .ok_or_else(|| format!("missing key '{key}'"))?;
    if !value.is_instance_of::<PyString>() {
        return Err(format!("'{key}' must be a str"));
    }
    value
        .extract::<String>()
        .map_err(|_| format!("'{key}' must be a str"))
}

/// Reads a required `str | None` key from an `InputRef`-shaped dict. The key
/// must be *present*: an absent `tool` is a malformed reference, not a `None`,
/// so newer readers and older extensions cannot silently disagree.
fn require_optional_str(dict: &Bound<'_, PyDict>, key: &str) -> Result<Option<String>, String> {
    let value = dict
        .get_item(key)
        .map_err(|_| format!("'{key}' could not be read"))?
        .ok_or_else(|| format!("missing key '{key}'"))?;
    if value.is_none() {
        return Ok(None);
    }
    if !value.is_instance_of::<PyString>() {
        return Err(format!("'{key}' must be a str or None"));
    }
    value
        .extract::<String>()
        .map(Some)
        .map_err(|_| format!("'{key}' must be a str or None"))
}

/// `(key, value)` entries of a dict or any `Mapping`. Plain dicts are the fast
/// path every `to_dict()` round trip takes; anything registered with
/// `collections.abc.Mapping` goes through the protocol instead. Anything else
/// is a `TypeError` naming `config`.
fn mapping_entries<'py>(
    config: &str,
    supplied: &Bound<'py, PyAny>,
) -> PyResult<Vec<(Bound<'py, PyAny>, Bound<'py, PyAny>)>> {
    if let Ok(dict) = supplied.cast::<PyDict>() {
        return Ok(dict.iter().collect());
    }
    if supplied.is_instance_of::<PyMapping>() {
        // `is_instance_of` above verified the mapping protocol, so the cast
        // cannot fail.
        let mapping = supplied
            .cast::<PyMapping>()
            .expect("is_instance_of verified the mapping protocol");
        return mapping
            .items()?
            .iter()
            .map(|item| {
                let pair = item.cast::<PyTuple>().map_err(|_| {
                    PyTypeError::new_err(format!(
                        "{config}.input_provenance mapping items() did not yield key/value pairs"
                    ))
                })?;
                let key = pair.get_item(0)?;
                let value = pair.get_item(1)?;
                Ok((key, value))
            })
            .collect::<PyResult<Vec<_>>>();
    }
    Err(PyTypeError::new_err(format!(
        "{config}.input_provenance must be a mapping of field name to input reference; got {}",
        type_name(supplied)
    )))
}

/// The mapping key as a field-name string. A non-`str` key can never name an
/// annotated field, but the "unknown input field" message should still
/// identify the offender, so fall back to its Python `repr`.
fn mapping_key_name(key: &Bound<'_, PyAny>) -> PyResult<String> {
    if let Ok(text) = key.extract::<String>() {
        return Ok(text);
    }
    key.repr()?.extract::<String>()
}

/// `type(value).__name__`, used verbatim in `TypeError` messages.
fn type_name(value: &Bound<'_, PyAny>) -> String {
    value
        .get_type()
        .name()
        .and_then(|name| name.extract::<String>())
        .unwrap_or_else(|_| "unknown".to_string())
}

/// Sets one `str | None` record key: `None` maps to the Python `None` the
/// persisted shape carries.
fn set_optional_item(dict: &Bound<'_, PyDict>, key: &str, value: &Option<String>) -> PyResult<()> {
    match value {
        Some(text) => dict.set_item(key, text.as_str()),
        None => dict.set_item(key, dict.py().None()),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::types::PyModule;

    /// A fresh instance of a fixture class whose `__empiroar_input__` returns
    /// `returned` (a Python expression). Defined through `PyModule::from_code`
    /// because `Python::run` is not available in pyo3 0.29.
    fn protocol_instance<'py>(py: Python<'py>, returned: &str) -> Bound<'py, PyAny> {
        let source = format!(
            "class Reader:\n    def __empiroar_input__(self):\n        return {returned}\n"
        );
        let module = PyModule::from_code(
            py,
            std::ffi::CString::new(source)
                .expect("fixture source encodes")
                .as_c_str(),
            c"reader_fixture.py",
            c"reader_fixture",
        )
        .expect("fixture module must compile");
        module
            .getattr("Reader")
            .expect("fixture defines Reader")
            .call0()
            .expect("Reader() constructs")
    }

    /// The exception message (`str(err)`), without the "TypeError: " prefix,
    /// for exact-message assertions. `py` is the attached interpreter token.
    fn message(py: Python<'_>, error: &PyErr) -> String {
        error.value(py).to_string()
    }

    const VARIANT_FILTER: &str = "VariantFilterConfig";
    const ROAR: &[&str] = &["RoarDataset"];

    #[test]
    fn a_non_dict_return_is_rejected() {
        Python::initialize();
        Python::attach(|py| {
            let reader = protocol_instance(py, r#"["RoarDataset"]"#);
            let mut provenance = InputProvenance::new();
            let error = extract_input_path(&reader, VARIANT_FILTER, "input", ROAR, &mut provenance)
                .expect_err("a non-dict return is malformed");
            assert!(
                message(py, &error).contains(
                    "VariantFilterConfig.input: Reader.__empiroar_input__() returned an invalid \
                     input reference: expected a dict, got list"
                ),
                "unexpected message: {}",
                message(py, &error)
            );
        });
    }

    #[test]
    fn a_non_str_path_is_rejected() {
        Python::initialize();
        Python::attach(|py| {
            let reader = protocol_instance(
                py,
                r#"{"kind": "RoarDataset", "path": 42, "tool": None, "run_id": None, "workflow_run_id": None}"#,
            );
            let mut provenance = InputProvenance::new();
            let error = extract_input_path(&reader, VARIANT_FILTER, "input", ROAR, &mut provenance)
                .expect_err("a non-str path is malformed");
            assert!(
                message(py, &error)
                    .contains("returned an invalid input reference: 'path' must be a str"),
                "unexpected message: {}",
                message(py, &error)
            );
        });
    }

    #[test]
    fn an_empty_path_is_rejected() {
        Python::initialize();
        Python::attach(|py| {
            let reader = protocol_instance(
                py,
                r#"{"kind": "RoarDataset", "path": "", "tool": None, "run_id": None, "workflow_run_id": None}"#,
            );
            let mut provenance = InputProvenance::new();
            let error = extract_input_path(&reader, VARIANT_FILTER, "input", ROAR, &mut provenance)
                .expect_err("an empty path cannot stand in for a field");
            assert!(
                message(py, &error)
                    .contains("returned an invalid input reference: 'path' must not be empty"),
                "unexpected message: {}",
                message(py, &error)
            );
        });
    }

    #[test]
    fn a_non_str_optional_field_is_rejected() {
        Python::initialize();
        Python::attach(|py| {
            let reader = protocol_instance(
                py,
                r#"{"kind": "RoarDataset", "path": "raw.roar", "tool": 3, "run_id": None, "workflow_run_id": None}"#,
            );
            let mut provenance = InputProvenance::new();
            let error = extract_input_path(&reader, VARIANT_FILTER, "input", ROAR, &mut provenance)
                .expect_err("a non-str tool identity is malformed");
            assert!(
                message(py, &error)
                    .contains("returned an invalid input reference: 'tool' must be a str or None"),
                "unexpected message: {}",
                message(py, &error)
            );
        });
    }

    #[test]
    fn a_missing_optional_key_is_rejected() {
        Python::initialize();
        Python::attach(|py| {
            let reader = protocol_instance(
                py,
                r#"{"kind": "RoarDataset", "path": "raw.roar", "run_id": None, "workflow_run_id": None}"#,
            );
            let mut provenance = InputProvenance::new();
            let error = extract_input_path(&reader, VARIANT_FILTER, "input", ROAR, &mut provenance)
                .expect_err("an absent optional key is malformed, not None");
            assert!(
                message(py, &error)
                    .contains("returned an invalid input reference: missing key 'tool'"),
                "unexpected message: {}",
                message(py, &error)
            );
        });
    }

    /// The `fields` slice for a two-annotated-field config fixture.
    fn variant_filter_fields<'a>() -> [(&'a str, Option<&'a str>, &'a [&'a str]); 2] {
        [
            ("input", Some("/raw"), ROAR),
            ("include_samples", Some("/list"), ROAR),
        ]
    }

    fn collected_input_provenance() -> InputProvenance {
        let mut provenance = InputProvenance::new();
        provenance.insert(
            "input".to_string(),
            InputRef {
                kind: "RoarDataset".to_string(),
                path: "/raw".to_string(),
                tool: Some("convert".to_string()),
                run_id: Some("run-1".to_string()),
                workflow_run_id: None,
            },
        );
        provenance
    }

    #[test]
    fn merge_accepts_an_absent_and_an_explicit_none_kwarg() {
        Python::initialize();
        Python::attach(|py| {
            let fields = variant_filter_fields();
            // Absent kwarg.
            let merged = merge_supplied_provenance(
                VARIANT_FILTER,
                collected_input_provenance(),
                None,
                &fields,
            )
            .expect("an absent kwarg merges as the collected map");
            assert_eq!(merged, collected_input_provenance());
            // Explicit None.
            let none = py.None().into_bound(py);
            let merged = merge_supplied_provenance(
                VARIANT_FILTER,
                collected_input_provenance(),
                Some(&none),
                &fields,
            )
            .expect("input_provenance=None is the documented default");
            assert_eq!(merged, collected_input_provenance());
        });
    }

    #[test]
    fn merge_rejects_a_non_mapping() {
        Python::initialize();
        Python::attach(|py| {
            let supplied = py.eval(c"[('input', {})]", None, None).unwrap();
            let error = merge_supplied_provenance(
                VARIANT_FILTER,
                InputProvenance::new(),
                Some(&supplied),
                &variant_filter_fields(),
            )
            .expect_err("a list is not a provenance mapping");
            assert!(
                message(py, &error).contains(
                    "VariantFilterConfig.input_provenance must be a mapping of field name to \
                     input reference; got list"
                ),
                "unexpected message: {}",
                message(py, &error)
            );
        });
    }

    #[test]
    fn merge_rejects_a_disallowed_kind() {
        Python::initialize();
        Python::attach(|py| {
            let record = PyDict::new(py);
            record.set_item("kind", "GwasResults").unwrap();
            record.set_item("path", "/raw").unwrap();
            record.set_item("tool", py.None()).unwrap();
            record.set_item("run_id", py.None()).unwrap();
            record.set_item("workflow_run_id", py.None()).unwrap();
            let supplied = PyDict::new(py);
            supplied.set_item("input", &record).unwrap();
            let error = merge_supplied_provenance(
                VARIANT_FILTER,
                InputProvenance::new(),
                Some(&supplied),
                &variant_filter_fields(),
            )
            .expect_err("a kind outside the field's accepted set is stale lineage");
            assert!(
                message(py, &error).contains(
                    "VariantFilterConfig.input_provenance['input'] kind 'GwasResults' is not \
                     accepted (accepts RoarDataset)"
                ),
                "unexpected message: {}",
                message(py, &error)
            );
        });
    }

    #[test]
    fn merge_rejects_provenance_for_an_unset_field() {
        Python::initialize();
        Python::attach(|py| {
            let record = PyDict::new(py);
            record.set_item("kind", "WgrResults").unwrap();
            record.set_item("path", "/loco").unwrap();
            record.set_item("tool", py.None()).unwrap();
            record.set_item("run_id", py.None()).unwrap();
            record.set_item("workflow_run_id", py.None()).unwrap();
            let supplied = PyDict::new(py);
            supplied.set_item("loco_root", &record).unwrap();
            let error = merge_supplied_provenance(
                "GwasConfig",
                InputProvenance::new(),
                Some(&supplied),
                &[("loco_root", None, &["WgrResults"])],
            )
            .expect_err("an unset field cannot carry a non-None reference path");
            assert!(
                message(py, &error)
                    .contains("path '/loco' does not match GwasConfig.loco_root = None"),
                "unexpected message: {}",
                message(py, &error)
            );
        });
    }

    #[test]
    fn merge_merges_supplied_entries_with_collected_references() {
        Python::initialize();
        Python::attach(|py| {
            let record = PyDict::new(py);
            record.set_item("kind", "RoarDataset").unwrap();
            record.set_item("path", "/list").unwrap();
            record.set_item("tool", py.None()).unwrap();
            record.set_item("run_id", py.None()).unwrap();
            record.set_item("workflow_run_id", py.None()).unwrap();
            let supplied = PyDict::new(py);
            supplied.set_item("include_samples", &record).unwrap();
            let merged = merge_supplied_provenance(
                VARIANT_FILTER,
                collected_input_provenance(),
                Some(&supplied),
                &variant_filter_fields(),
            )
            .expect("a valid supplied entry for a distinct field merges");
            assert_eq!(merged.len(), 2);
            assert_eq!(merged["input"].path, "/raw");
            assert_eq!(merged["include_samples"].kind, "RoarDataset");
        });
    }

    #[test]
    fn merge_accepts_a_non_dict_mapping() {
        Python::initialize();
        Python::attach(|py| {
            // A MappingProxyType is a mapping but not a dict: the protocol
            // path must accept what a to_dict()-style round trip could send.
            let module = PyModule::from_code(
                py,
                std::ffi::CString::new(
                    "import types\n\ndef make():\n    record = {'kind': 'RoarDataset', \
                     'path': '/raw', 'tool': None, 'run_id': 'run-1', 'workflow_run_id': None}\n    \
                     return types.MappingProxyType({'input': record})\n"
                        .to_owned(),
                )
                .unwrap()
                .as_c_str(),
                c"mapping_proxy_fixture.py",
                c"mapping_proxy_fixture",
            )
            .unwrap();
            let supplied = module.getattr("make").unwrap().call0().unwrap();
            let merged = merge_supplied_provenance(
                VARIANT_FILTER,
                InputProvenance::new(),
                Some(&supplied),
                &variant_filter_fields(),
            )
            .expect("a mapping proxy is a valid provenance mapping");
            assert_eq!(
                merged.get("input").map(|record| record.path.as_str()),
                Some("/raw")
            );
        });
    }

    #[test]
    fn provenance_to_py_round_trips_through_the_parser() {
        Python::initialize();
        Python::attach(|py| {
            let mut provenance = InputProvenance::new();
            provenance.insert(
                "genetic_data".to_string(),
                InputRef {
                    kind: "RoarDataset".to_string(),
                    path: "/raw".to_string(),
                    tool: Some("convert".to_string()),
                    run_id: Some("run-1".to_string()),
                    workflow_run_id: None,
                },
            );
            provenance.insert(
                "loco_root".to_string(),
                InputRef {
                    kind: "WgrResults".to_string(),
                    path: "/loco".to_string(),
                    tool: None,
                    run_id: None,
                    workflow_run_id: Some("wf-1".to_string()),
                },
            );
            let rendered = provenance_to_py(py, &provenance).expect("rendering succeeds");
            // Field order follows the BTreeMap, and each record carries the
            // five canonical keys in declaration order.
            let fields: Vec<String> = rendered
                .iter()
                .map(|(field, _)| field.extract::<String>().unwrap())
                .collect();
            assert_eq!(fields, vec!["genetic_data", "loco_root"]);
            let mut parsed = InputProvenance::new();
            for (field, record) in rendered.iter() {
                let keys: Vec<String> = record
                    .cast::<PyDict>()
                    .unwrap()
                    .iter()
                    .map(|(key, _)| key.extract::<String>().unwrap())
                    .collect();
                assert_eq!(
                    keys,
                    vec!["kind", "path", "tool", "run_id", "workflow_run_id"]
                );
                parsed.insert(
                    field.extract::<String>().unwrap(),
                    parse_input_ref(&record).unwrap(),
                );
            }
            assert_eq!(parsed, provenance);
        });
    }

    #[test]
    fn parse_input_ref_ignores_extra_keys() {
        Python::initialize();
        Python::attach(|py| {
            // Forward compatibility: a newer reader may add keys; the older
            // extension ignores them rather than rejecting the reference.
            let reader = protocol_instance(
                py,
                r#"{"kind": "RoarDataset", "path": "raw.roar", "tool": None, "run_id": None, "workflow_run_id": None, "future_key": {"nested": 1}}"#,
            );
            let mut provenance = InputProvenance::new();
            let path = extract_input_path(&reader, VARIANT_FILTER, "input", ROAR, &mut provenance)
                .expect("extra keys are ignored");
            assert_eq!(path, "raw.roar");
        });
    }

    #[test]
    fn mapping_key_name_renders_a_non_str_key_via_repr() {
        Python::initialize();
        Python::attach(|py| {
            let key = py.eval(c"42", None, None).unwrap();
            assert_eq!(mapping_key_name(&key).unwrap(), "42");
        });
    }

    #[test]
    fn type_name_reports_the_python_type() {
        Python::initialize();
        Python::attach(|py| {
            let value = py.eval(c"42", None, None).unwrap();
            assert_eq!(type_name(&value), "int");
            let value = py.eval(c"'text'", None, None).unwrap();
            assert_eq!(type_name(&value), "str");
        });
    }

    #[test]
    fn a_registered_mapping_whose_items_are_not_pairs_is_refused() {
        Python::initialize();
        Python::attach(|py| {
            // A registered Mapping whose items() yields non-pairs is
            // pathological; the entries extraction must fail with a TypeError
            // rather than panic on the tuple cast.
            let module = PyModule::from_code(
                py,
                std::ffi::CString::new(
                    "import collections.abc\n\nclass BrokenMapping(collections.abc.Mapping):\n    \
                     def __iter__(self):\n        return iter(())\n    def __len__(self):\n        \
                     return 0\n    def __getitem__(self, key):\n        raise KeyError(key)\n    def \
                     items(self):\n        return [1]\n"
                        .to_owned(),
                )
                .unwrap()
                .as_c_str(),
                c"broken_mapping.py",
                c"broken_mapping",
            )
            .unwrap();
            let broken = module.getattr("BrokenMapping").unwrap().call0().unwrap();
            let error = mapping_entries("Config", &broken)
                .expect_err("non-pair items must be refused with a TypeError");
            assert!(
                message(py, &error).contains(
                    "Config.input_provenance mapping items() did not yield key/value pairs"
                ),
                "unexpected message: {}",
                message(py, &error)
            );
        });
    }
}
