//! The `Tool` descriptor and the typed handle a dispatched run returns: a
//! thin, domain-agnostic Python surface.
//!
//! A `Tool` ties the tool's unique name (the clap token of its subcommand,
//! e.g. `"gwas"` or `"mr"` for the nested `experimental mr` command) to the
//! generated PyO3 config class that drives it. The descriptor's whole state
//! is the generated [`ToolKind`]: `name` and `config_type` derive from it, so
//! the codegen table stays the single source of identity.
//!
//! This module deliberately imports no per-tool config classes, engine
//! summaries, or run entry points. Config-path extraction and the run
//! dispatch — including the exhaustive `ToolKind` matches those require —
//! live in [`crate::tool_dispatch`], the PyO3 adapter for the native
//! execution contract (`empiroar::cli::tool_execution`). `Tool.run` here only
//! validates the config, delegates to the adapter, and assembles the same
//! frozen [`RunHandle`]; the workflow executor treats tool identity — `Tool`
//! equality — as the key that selects the typed results reader.
//!
//! ```python
//! tool = GwasConfig.tool()
//! tool.name                 # "gwas"
//! tool.config_type is GwasConfig
//! tool.output_path(config)  # config.output, after checking the config type
//! handle = tool.run(config) # the frozen RunHandle
//! ```

use pyo3::prelude::*;
use pyo3::types::{PyAny, PyBool, PyString, PyType};

use crate::config::ToolKind;

/// Descriptor for one empiroar tool: its unique name, the generated config
/// class that drives it, and the config's output path.
///
/// The class is frozen and runtime-subscriptable (`#[pyclass(generic)]`), so
/// annotations like `Tool[GwasConfig]` evaluate at runtime on Python 3.9+ the
/// same way they type-check through the generated stubs. Identity is the tool
/// name: two descriptors of the same tool are equal, hash alike, and key one
/// dict slot; `Tool.run` likewise accepts only its own config class.
///
/// Not constructible from Python on purpose. Users reach a `Tool` through the
/// generated config classes — `GwasConfig.tool()` and `tool_by_name("gwas")`
/// — so a descriptor's identity claim can only ever name a real tool, and the
/// results layer can bind each identity to its reader without a runtime
/// registration check.
#[pyclass(frozen, generic, module = "empiroar.core._empiroar")]
pub struct Tool {
    /// The generated tool identity this descriptor wraps: its name and
    /// config class key off this enum, and the adapter's dispatch keys off
    /// it too, so the descriptor cannot disagree with the generated surface.
    pub(crate) kind: ToolKind,
}

impl Tool {
    /// Builds the descriptor for a generated tool identity.
    ///
    /// Rust-internal on purpose: the generated constructors (`Config.tool()`
    /// classmethods and `tool_by_name`) are the sanctioned ways to obtain a
    /// `Tool` from Python, which is what keeps every descriptor's identity a
    /// real tool's identity.
    pub(crate) fn from_kind(kind: ToolKind) -> Self {
        Self { kind }
    }
}

#[pymethods]
impl Tool {
    /// The tool's unique name: the clap token of its subcommand, e.g.
    /// `"gwas"`, `"pca-project"`, or `"mr"` for the nested
    /// `empiroar experimental mr` command.
    #[getter]
    fn name(&self) -> &str {
        self.kind.name()
    }

    /// The generated config class this tool runs. Instances of exactly this
    /// class — the check `output_path` makes — are the configs `Tool.run`
    /// will accept.
    #[getter]
    fn config_type<'py>(&self, py: Python<'py>) -> Bound<'py, PyType> {
        self.kind.config_type(py)
    }

    /// The output path `config` will write.
    ///
    /// `config` must be an instance of exactly this tool's `config_type`
    /// (subclassing is not accepted, matching the executor's exact-type
    /// preflight); anything else is a `TypeError` naming the tool and both
    /// classes. The path is the config's own `output` field, returned
    /// unmodified.
    fn output_path<'py>(&self, py: Python<'py>, config: &Bound<'py, PyAny>) -> PyResult<String> {
        crate::tool_dispatch::output_path(self.kind, py, config)
    }

    /// Runs `config` through this tool's engine, in process, and returns the
    /// typed handle to the run.
    ///
    /// The dispatch lives in the PyO3 adapter ([`crate::tool_dispatch`]):
    /// an exhaustive match over the generated [`ToolKind`] that drives the
    /// tool's native marker through the shared machinery — one analysis at
    /// a time (a concurrent run raises), the GIL released while the engine
    /// runs, and a pending `KeyboardInterrupt` observed mid-run. The handle
    /// carries identity: the run id the dispatch bound beside the output
    /// path. The run's tool-specific information is the persisted v2
    /// metadata envelope the results layer reads.
    ///
    /// Args:
    ///     config: a config of exactly this tool's `config_type`; anything
    ///         else raises `TypeError` naming the tool and both classes,
    ///         before any engine work starts.
    ///
    /// Returns:
    ///     The frozen [`RunHandle`] for the run.
    ///
    /// Raises:
    ///     EmpiroarError: If the engine run fails (including when another
    ///         analysis is already running).
    ///     KeyboardInterrupt: If the run is cancelled or interrupted.
    pub(crate) fn run<'py>(
        &self,
        py: Python<'py>,
        config: &Bound<'py, PyAny>,
    ) -> PyResult<RunHandle> {
        // The same exact-type validation and raw output path
        // `output_path` performs: wrong configs fail here, before any
        // engine work or run-id generation.
        let output_path = crate::tool_dispatch::output_path(self.kind, py, config)?;
        // The exhaustive ToolKind dispatch to the tool's native marker.
        let run_id = crate::tool_dispatch::run(self.kind, py, config)?;
        Ok(RunHandle {
            tool: Py::new(py, Tool::from_kind(self.kind))?,
            config: config.clone().unbind(),
            run_id,
            output_path,
        })
    }

    /// Equality is tool identity: two descriptors are equal when they name
    /// the same tool. Anything that is not a `Tool` — including the name
    /// string itself — compares unequal via `NotImplemented` rather than
    /// raising, so `tool == "gwas"` is `False`.
    fn __eq__<'py>(&self, py: Python<'py>, other: &Bound<'py, PyAny>) -> Py<PyAny> {
        match other.cast_exact::<Self>() {
            Ok(other) => {
                // `Bound::get` is the lock-free access path for a frozen,
                // `Sync` pyclass; the tool's identity is its generated kind.
                PyBool::new(py, self.kind == other.get().kind)
                    .to_owned()
                    .into_any()
                    .unbind()
            }
            Err(_) => py.NotImplemented(),
        }
    }

    /// Hash follows the name — it delegates to Python's own string hash, so
    /// `hash(tool) == hash(tool.name)` and two descriptors of the same tool
    /// key one dict slot. Defining `__eq__` without this would set
    /// `__hash__` to `None` and make tools unusable as dict keys.
    fn __hash__(&self, py: Python<'_>) -> PyResult<isize> {
        PyString::new(py, self.kind.name()).hash()
    }

    /// Informs which tool and config class the descriptor describes.
    fn __repr__(&self, py: Python<'_>) -> PyResult<String> {
        Ok(format!(
            "Tool(name={:?}, config_type={})",
            self.kind.name(),
            self.kind.config_type(py).name()?.to_string_lossy()
        ))
    }
}

/// The typed result of one [`Tool::run`] call: the handle back to a
/// completed run.
///
/// Carries the tool that ran (equal to the config class's own `tool()`),
/// the exact config object the run consumed (identity, not a copy), the
/// run id bound before dispatch — it names the run log and, where the tool
/// writes one, the run record — and the output path the run wrote.
/// Identity is the whole payload: the run's tool-specific information is the
/// persisted v2 metadata envelope, which the results layer's readers load.
///
/// Frozen like the descriptor it rides on, and runtime-subscriptable
/// (`#[pyclass(generic)]`) so `RunHandle[GwasConfig, GwasResults]`
/// evaluates at runtime exactly as it type-checks through the generated
/// stub. Not constructible from Python: runs are the only source of
/// handles, so a handle's claims about a run are always the engine's own.
///
/// ```python
/// handle = config.run()
/// handle.tool            # Tool(name="gwas", ...) == GwasConfig.tool()
/// handle.config is config
/// handle.run_id          # the bound run id
/// handle.output_path     # config.output
/// ```
#[pyclass(frozen, generic, module = "empiroar.core._empiroar")]
pub struct RunHandle {
    /// The descriptor of the tool that ran — the handle's tool identity,
    /// held as the same object the run was dispatched through so repeated
    /// accesses return the identical descriptor.
    tool: Py<Tool>,
    /// The exact config object passed to `run`, held by reference.
    config: Py<PyAny>,
    run_id: String,
    output_path: String,
}

#[pymethods]
impl RunHandle {
    /// The tool descriptor that ran the config: equal to the config class's
    /// own `tool()`, and identical to the descriptor `run` was called on.
    #[getter]
    fn tool(&self, py: Python<'_>) -> Py<Tool> {
        self.tool.clone_ref(py)
    }

    /// The exact config object the run consumed.
    #[getter]
    fn config(&self, py: Python<'_>) -> Py<PyAny> {
        self.config.clone_ref(py)
    }

    /// The run's id, bound before dispatch: the config's `run_id`, or a
    /// generated one.
    #[getter]
    fn run_id(&self) -> &str {
        &self.run_id
    }

    /// The output path the run wrote (the config's `output`).
    #[getter]
    fn output_path(&self) -> &str {
        &self.output_path
    }

    /// Names the tool, the run id, and the output path.
    fn __repr__(&self, py: Python<'_>) -> String {
        // The tool's name is the descriptor's own identity — ask the stored
        // descriptor rather than caching a second copy of the name.
        let name = self.tool.bind(py).get().kind.name();
        format!(
            "RunHandle(tool={:?}, run_id={:?}, output_path={:?})",
            name, self.run_id, self.output_path
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use pyo3::exceptions::{PyTypeError, PyValueError};
    use pyo3::types::{PyDict, PyModule};

    // The generated config classes, for the identity checks only: the tests
    // assert each descriptor's `config_type` is the class itself, which the
    // production module never needs to name (the adapter owns that match).
    #[cfg(feature = "experimental")]
    use crate::config::{
        BurdenConfig, FinemapSusiexConfig, GwasFilterConfig, HailFilterConfig, MrConfig,
        MulticomboConfig, SampleConfig,
    };
    use crate::config::{
        ConvertConfig, GrmConfig, GwasConfig, KingConfig, LdClumpConfig, LdConfig, LdPruneConfig,
        MetaConfig, PcaConfig, PhenoAssocConfig, ProjectionConfig, SampleQcConfig,
        VariantFilterConfig, VariantQcConfig, WgrConfig,
    };

    /// Registers the real extension surface into a temporary module, matching
    /// the `config_module` helper in `config_alignment_tests`: the classes
    /// these tests need (`Tool` itself, the generated configs, and the
    /// generated `tool()`/`tool_by_name` constructors) come from the real
    /// `#[pymodule]` initializer, so module registration is exercised rather
    /// than bypassed with `py.get_type`.
    fn extension(py: Python<'_>) -> Bound<'_, PyModule> {
        let module = PyModule::new(py, "tool_tests").expect("module creation must succeed");
        crate::_empiroar(&module).expect("extension classes must register");
        module
    }

    /// Obtains a descriptor the way users do: the generated `tool()`
    /// classmethod on the config class named `class`.
    fn class_tool<'py>(module: &Bound<'py, PyModule>, class: &str) -> Bound<'py, Tool> {
        module
            .getattr(class)
            .unwrap_or_else(|error| panic!("{class} must be registered: {error}"))
            .getattr("tool")
            .unwrap_or_else(|error| panic!("{class}.tool must be generated: {error}"))
            .call0()
            .unwrap_or_else(|error| panic!("{class}.tool() must succeed: {error}"))
            .cast_into()
            .unwrap_or_else(|error| panic!("{class}.tool() must return a Tool: {error}"))
    }

    /// Obtains a descriptor through the generated name lookup — the path
    /// persisted run state reopens by.
    fn looked_up_tool<'py>(module: &Bound<'py, PyModule>, name: &str) -> Bound<'py, Tool> {
        module
            .getattr("tool_by_name")
            .expect("tool_by_name must be registered")
            .call1((name,))
            .unwrap_or_else(|error| panic!("tool_by_name({name:?}) must succeed: {error}"))
            .cast_into()
            .unwrap_or_else(|error| panic!("tool_by_name({name:?}) must return a Tool: {error}"))
    }

    /// One eval per boolean check: `Tool[...]` must produce real
    /// `types.GenericAlias` objects (the same type `list[int]` produces) with
    /// the origin and arguments intact. The generated stubs subscript with
    /// two parameters — `Tool[C, R]` — so that arity is the checked
    /// contract. `types.GenericAlias` is arity-permissive by design, so the
    /// three-argument subscript stays as a retained assertion documenting
    /// that permissiveness (the runtime class validates nothing; the
    /// two-arity contract lives in the stub). R is a stub-only type that
    /// lives in the Python layer, not the extension, so the checks use
    /// `None` placeholders.
    #[test]
    fn tool_is_runtime_subscriptable() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let globals = PyDict::new(py);
            globals
                .set_item("Tool", module.getattr("Tool").unwrap())
                .unwrap();
            globals
                .set_item("GwasConfig", module.getattr("GwasConfig").unwrap())
                .unwrap();
            globals
                .set_item("LdPruneConfig", module.getattr("LdPruneConfig").unwrap())
                .unwrap();

            for expression in [
                "type(Tool[GwasConfig, None]) is type(list[int])".to_string(),
                "Tool[GwasConfig, None].__origin__ is Tool".to_string(),
                "Tool[GwasConfig, None].__args__ == (GwasConfig, None)".to_string(),
                "Tool[LdPruneConfig, None].__args__ == (LdPruneConfig, None)".to_string(),
                // Arity permissiveness: a third argument still constructs an
                // alias; nothing at runtime enforces the two-arity contract.
                "Tool[LdPruneConfig, None, None].__args__ == (LdPruneConfig, None, None)"
                    .to_string(),
            ] {
                let code = std::ffi::CString::new(expression.as_str()).unwrap();
                let checked = py
                    .eval(code.as_c_str(), Some(&globals), None)
                    .unwrap_or_else(|error| panic!("failed to evaluate {expression}: {error}"));
                assert!(
                    checked.extract::<bool>().unwrap(),
                    "subscript check failed: {expression}"
                );
            }
        });
    }

    /// Every generated tool's identity wiring, through the constructors users
    /// actually reach: the classmethod names the tool and returns its own
    /// config class, and `tool_by_name` round-trips the name to the same
    /// identity. The macro list mirrors the codegen table; the MR arm compiles
    /// out with the feature, matching the generated surface.
    #[test]
    fn every_generated_tool_identity_round_trips_through_both_constructors() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            macro_rules! assert_tool_identity {
                ($config:ident, $name:literal) => {{
                    let tool = class_tool(&module, stringify!($config));
                    let py = module.py();
                    assert_eq!(
                        tool.getattr("name").unwrap().extract::<String>().unwrap(),
                        $name,
                        "{}.tool().name",
                        stringify!($config)
                    );
                    assert!(
                        tool.getattr("config_type")
                            .unwrap()
                            .is(&py.get_type::<$config>()),
                        "{}.tool().config_type must be {} itself",
                        stringify!($config),
                        stringify!($config)
                    );
                    let by_name = looked_up_tool(&module, $name);
                    // Same generated identity, fresh descriptor object.
                    assert_eq!(by_name.get().kind, tool.get().kind);
                }};
            }
            assert_tool_identity!(GwasConfig, "gwas");
            assert_tool_identity!(WgrConfig, "wgr");
            assert_tool_identity!(MetaConfig, "meta");
            assert_tool_identity!(PcaConfig, "pca");
            assert_tool_identity!(ProjectionConfig, "pca-project");
            assert_tool_identity!(GrmConfig, "grm");
            assert_tool_identity!(KingConfig, "king");
            assert_tool_identity!(ConvertConfig, "convert");
            assert_tool_identity!(VariantQcConfig, "variant-qc");
            assert_tool_identity!(VariantFilterConfig, "variant-filter");
            #[cfg(feature = "experimental")]
            assert_tool_identity!(SampleConfig, "sample");
            #[cfg(feature = "experimental")]
            assert_tool_identity!(BurdenConfig, "burden");
            assert_tool_identity!(SampleQcConfig, "sample-qc");
            assert_tool_identity!(LdConfig, "ld");
            assert_tool_identity!(LdPruneConfig, "ld-prune");
            assert_tool_identity!(LdClumpConfig, "ld-clump");
            assert_tool_identity!(PhenoAssocConfig, "pheno-assoc");
            #[cfg(feature = "experimental")]
            assert_tool_identity!(MrConfig, "mr");
            #[cfg(feature = "experimental")]
            assert_tool_identity!(GwasFilterConfig, "gwas-filter");
            #[cfg(feature = "experimental")]
            assert_tool_identity!(HailFilterConfig, "hail-filter");
            #[cfg(feature = "experimental")]
            assert_tool_identity!(FinemapSusiexConfig, "finemap-susiex");
            #[cfg(feature = "experimental")]
            assert_tool_identity!(MulticomboConfig, "multicombo");
        });
    }

    /// The lookup fails closed on an unknown name with a `ValueError` that
    /// lists the known tools — the error a reloaded run with a stale tool
    /// name surfaces.
    #[test]
    fn tool_by_name_rejects_unknown_names_with_the_known_set() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let error = module
                .getattr("tool_by_name")
                .unwrap()
                .call1(("not-a-tool",))
                .unwrap_err();
            assert!(
                error.is_instance_of::<PyValueError>(py),
                "unknown tool name must raise ValueError, got {error:?}"
            );
            let message = error.value(py).to_string();
            assert!(
                message.contains("unknown empiroar tool name"),
                "error message {message:?} must name the problem"
            );
            let (_, listed) = message.split_once("; expected one of ").unwrap();
            let names: Vec<_> = listed.split(", ").collect();
            for name in ["gwas", "pca-project", "variant-filter", "pheno-assoc"] {
                assert!(
                    names.contains(&name),
                    "error message {message:?} must list {name}"
                );
            }
            for name in ["mr", "gwas-filter", "hail-filter", "sample", "burden"] {
                assert_eq!(
                    names.contains(&name),
                    cfg!(feature = "experimental"),
                    "{message}"
                );
            }
        });
    }

    #[test]
    fn output_path_returns_the_config_output() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);

            let gwas = class_tool(&module, "GwasConfig");
            let config = module
                .getattr("GwasConfig")
                .unwrap()
                .call1((
                    "genotypes.roar",
                    "phenotypes.parquet",
                    "gs://bucket/gwas-out",
                ))
                .unwrap();
            let path: String = gwas
                .call_method1("output_path", (config,))
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(path, "gs://bucket/gwas-out");

            #[cfg(feature = "experimental")]
            {
                let sample = class_tool(&module, "SampleConfig");
                let config = module
                    .getattr("SampleConfig")
                    .unwrap()
                    .call1(("genotypes.roar", "gs://bucket/sampled"))
                    .unwrap();
                let path: String = sample
                    .call_method1("output_path", (config,))
                    .unwrap()
                    .extract()
                    .unwrap();
                assert_eq!(path, "gs://bucket/sampled");
            }
        });
    }

    #[test]
    fn output_path_rejects_wrong_config_types() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let gwas = class_tool(&module, "GwasConfig");

            // A different generated config class: rejected as a TypeError
            // naming the tool and both classes.
            let wrong = module
                .getattr("PcaConfig")
                .unwrap()
                .call1(("genotypes.roar", "gs://bucket/pca"))
                .unwrap();
            let error = gwas.call_method1("output_path", (wrong,)).unwrap_err();
            assert!(
                error.is_instance_of::<PyTypeError>(py),
                "wrong config class must raise TypeError, got {error:?}"
            );
            let message = error.value(py).to_string();
            for expected in ["gwas", "GwasConfig", "PcaConfig"] {
                assert!(
                    message.contains(expected),
                    "error message {message:?} must name {expected}"
                );
            }

            // A non-config object is the same failure.
            let error = gwas
                .call_method1("output_path", ("not a config",))
                .unwrap_err();
            assert!(
                error.is_instance_of::<PyTypeError>(py),
                "non-config argument must raise TypeError, got {error:?}"
            );
        });
    }

    /// Equality and hash follow the tool name alone — two descriptors of the
    /// same tool built independently compare equal, hash like the name string
    /// itself, and key one dict slot — while a different tool, and any
    /// non-`Tool` object (including the name string), compares unequal
    /// without raising.
    #[test]
    fn equality_and_hash_follow_the_tool_name() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let gwas = class_tool(&module, "GwasConfig");
            // A second, independently constructed descriptor of the same tool
            // (the lookup path, not the classmethod) proves identity is not
            // object identity.
            let gwas_again = looked_up_tool(&module, "gwas");
            let ld = class_tool(&module, "LdConfig");

            let globals = PyDict::new(py);
            globals.set_item("a", &gwas).unwrap();
            globals.set_item("b", &gwas_again).unwrap();
            globals.set_item("c", &ld).unwrap();

            for expression in [
                "a == b".to_string(),
                "not (a == c)".to_string(),
                "a != c".to_string(),
                "not (a == 'gwas')".to_string(),
                "hash(a) == hash(b) == hash('gwas')".to_string(),
                "{a: 'value'}[b] == 'value'".to_string(),
            ] {
                let code = std::ffi::CString::new(expression.as_str()).unwrap();
                let checked = py
                    .eval(code.as_c_str(), Some(&globals), None)
                    .unwrap_or_else(|error| panic!("failed to evaluate {expression}: {error}"));
                assert!(
                    checked.extract::<bool>().unwrap(),
                    "equality/hash check failed: {expression}"
                );
            }
        });
    }

    #[test]
    fn repr_names_the_tool_and_config_class() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let gwas = class_tool(&module, "GwasConfig");
            let repr = gwas
                .call_method0("__repr__")
                .unwrap()
                .extract::<String>()
                .unwrap();
            for expected in ["Tool", "gwas", "GwasConfig"] {
                assert!(
                    repr.contains(expected),
                    "repr {repr:?} must contain {expected}"
                );
            }
        });
    }

    /// No Python constructor exists: a descriptor's identity claim may only
    /// come from the generated constructors (`Config.tool()` classmethods and
    /// `tool_by_name`). This keeps the name-to-config-class
    /// pairing closed, which is what the results layer's identity-keyed
    /// binding relies on.
    #[test]
    fn python_cannot_construct_tool_directly() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let error = module.getattr("Tool").unwrap().call0().unwrap_err();
            assert!(
                error.is_instance_of::<PyTypeError>(py),
                "constructing Tool from Python must fail, got {error:?}"
            );
        });
    }

    /// The nested `experimental mr` subcommand's descriptor — the one tool
    /// whose generated identity is feature-gated, so its adapter arm and
    /// this test both compile out under `--no-default-features`.
    #[cfg(feature = "experimental")]
    #[test]
    fn mr_tool_extracts_its_config_output() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let mr = class_tool(&module, "MrConfig");
            let config = module
                .getattr("MrConfig")
                .unwrap()
                .call1(("gs://bucket/gwas", "gs://bucket/mr"))
                .unwrap();
            let path: String = mr
                .call_method1("output_path", (config,))
                .unwrap()
                .extract()
                .unwrap();
            assert_eq!(path, "gs://bucket/mr");
        });
    }

    /// The wrong-type rejection also holds for the reader-less PCA tool's
    /// own descriptor: every identity validates its config, not just the
    /// ones with a results reader.
    #[test]
    fn pca_tool_rejects_other_config_classes() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let pca = class_tool(&module, "PcaConfig");
            let wrong = module
                .getattr("VariantFilterConfig")
                .unwrap()
                .call1(("genotypes.roar", "gs://bucket/sampled"))
                .unwrap();
            let error = pca.call_method1("output_path", (wrong,)).unwrap_err();
            assert!(
                error.is_instance_of::<PyTypeError>(py),
                "wrong config class must raise TypeError, got {error:?}"
            );
        });
    }

    // --- Tool.run / RunHandle ---------------------------------------------------
    //
    // The public-behavior pins for the run surface: validation before any
    // engine work, and the handle class's runtime contract. The bound run
    // id is pinned end-to-end with real engines in
    // `python/.../test_runs.py` and `test_tool_run_ids.py`.

    /// `run` validates the config exactly like `output_path`, and rejects
    /// before any engine work: a wrong-class config would otherwise be a
    /// valid input to its own tool, so reaching an engine here would be a
    /// dispatch bug, not just a type error.
    #[test]
    fn run_rejects_wrong_config_types() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let gwas = class_tool(&module, "GwasConfig");
            let wrong = module
                .getattr("PcaConfig")
                .unwrap()
                .call1(("genotypes.roar", "gs://bucket/pca"))
                .unwrap();
            let error = gwas.call_method1("run", (wrong,)).unwrap_err();
            assert!(
                error.is_instance_of::<PyTypeError>(py),
                "wrong config class must raise TypeError, got {error:?}"
            );
            let message = error.value(py).to_string();
            for expected in ["gwas", "GwasConfig", "PcaConfig"] {
                assert!(
                    message.contains(expected),
                    "error message {message:?} must name {expected}"
                );
            }
            let error = gwas.call_method1("run", ("not a config",)).unwrap_err();
            assert!(
                error.is_instance_of::<PyTypeError>(py),
                "non-config argument must raise TypeError, got {error:?}"
            );
        });
    }

    /// The handle class is runtime-subscriptable like the descriptor: the
    /// stub's `RunHandle[C, R]` must evaluate at runtime, with the origin
    /// and arguments intact. The three-argument subscript stays as a
    /// retained permissiveness assertion, as on `Tool` above.
    #[test]
    fn run_handle_is_runtime_subscriptable() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let globals = PyDict::new(py);
            globals
                .set_item("RunHandle", module.getattr("RunHandle").unwrap())
                .unwrap();
            globals
                .set_item("GwasConfig", module.getattr("GwasConfig").unwrap())
                .unwrap();
            for expression in [
                "type(RunHandle[GwasConfig, None]) is type(list[int])".to_string(),
                "RunHandle[GwasConfig, None].__origin__ is RunHandle".to_string(),
                "RunHandle[GwasConfig, None].__args__ == (GwasConfig, None)".to_string(),
                // Arity permissiveness: a third argument still constructs an
                // alias; nothing at runtime enforces the two-arity contract.
                "RunHandle[GwasConfig, None, None].__args__ == (GwasConfig, None, None)"
                    .to_string(),
            ] {
                let code = std::ffi::CString::new(expression.as_str()).unwrap();
                let checked = py
                    .eval(code.as_c_str(), Some(&globals), None)
                    .unwrap_or_else(|error| panic!("failed to evaluate {expression}: {error}"));
                assert!(
                    checked.extract::<bool>().unwrap(),
                    "subscript check failed: {expression}"
                );
            }
        });
    }

    /// Check the compiled method surface, including the optional MR config.
    #[test]
    fn every_generated_config_class_exposes_the_run_shorthand() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            macro_rules! assert_run_shorthand {
                ($config:ident) => {{
                    let run = module
                        .getattr(stringify!($config))
                        .unwrap_or_else(|error| {
                            panic!("{} must be registered: {error}", stringify!($config))
                        })
                        .getattr("run")
                        .unwrap_or_else(|error| {
                            panic!("{}.run must be generated: {error}", stringify!($config))
                        });
                    assert!(
                        run.is_callable(),
                        "{}.run must be callable",
                        stringify!($config)
                    );
                }};
            }
            assert_run_shorthand!(GwasConfig);
            assert_run_shorthand!(WgrConfig);
            assert_run_shorthand!(MetaConfig);
            assert_run_shorthand!(PcaConfig);
            assert_run_shorthand!(ProjectionConfig);
            assert_run_shorthand!(GrmConfig);
            assert_run_shorthand!(KingConfig);
            assert_run_shorthand!(ConvertConfig);
            assert_run_shorthand!(VariantQcConfig);
            assert_run_shorthand!(VariantFilterConfig);
            #[cfg(feature = "experimental")]
            assert_run_shorthand!(SampleConfig);
            #[cfg(feature = "experimental")]
            assert_run_shorthand!(BurdenConfig);
            assert_run_shorthand!(SampleQcConfig);
            assert_run_shorthand!(LdConfig);
            assert_run_shorthand!(LdPruneConfig);
            assert_run_shorthand!(LdClumpConfig);
            assert_run_shorthand!(PhenoAssocConfig);
            #[cfg(feature = "experimental")]
            assert_run_shorthand!(MrConfig);
            #[cfg(feature = "experimental")]
            assert_run_shorthand!(GwasFilterConfig);
            #[cfg(feature = "experimental")]
            assert_run_shorthand!(HailFilterConfig);
            #[cfg(feature = "experimental")]
            assert_run_shorthand!(FinemapSusiexConfig);
            #[cfg(feature = "experimental")]
            assert_run_shorthand!(MulticomboConfig);
        });
    }
}
