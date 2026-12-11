//! Run-metadata sidecar identities for the Python readers.
//!
//! Each analysis's `RunKind` fixes its `analysis_type` and the
//! `metadata/{file_prefix}__{run_id}.jsonl` name the Rust writer uses. The
//! Python `*Results` readers are checked against these, and the LD report
//! reader resolves its metadata root here rather than re-deriving it.

use std::collections::BTreeMap;

use empiroar::cli::{run_log_target, Commands};
#[cfg(feature = "experimental")]
use empiroar::cli::{ExperimentalArgs, ExperimentalCommands};
use empiroar::gwas::meta::all_meta_method_descriptors;
use empiroar::gwas::metadata::GWAS_RUN;
use empiroar::gwas::{CONDITIONAL_LOCI_RUN, GWAS_CONDITIONAL_RUN};
use empiroar::ld::run_metadata::{LD_CLUMP_RUN, LD_PRUNE_RUN, LD_RUN};
use empiroar::pca::{GRM_RUN, PCA_PROJECT_RUN, PCA_RUN};
use empiroar::pheno_analysis::PHENO_ASSOC_RUN;
use empiroar::wgr::metadata::WGR_RUN;
use empiroar_variant_ops::{SAMPLE_QC_RUN, VARIANT_QC_RUN};
use pyo3::exceptions::PyValueError;
use pyo3::prelude::*;
use pyo3::types::PyDict;

#[cfg(feature = "experimental")]
use crate::config::{
    BurdenConfig, FinemapSusiexConfig, GwasFilterConfig, HailFilterConfig, MrConfig,
    MulticomboConfig, SampleConfig,
};
use crate::config::{
    ConvertConfig, GrmConfig, GwasConfig, KingConfig, LdClumpConfig, LdConfig, LdPruneConfig,
    MetaConfig, PcaConfig, PhenoAssocConfig, ProjectionConfig, SampleQcConfig, ToolKind,
    VariantFilterConfig, VariantQcConfig, WgrConfig,
};

/// Sidecar file name for `run_id`, keyed by `analysis_type`, for every
/// analysis that writes one.
#[pyfunction]
pub fn run_metadata_file_names(run_id: &str) -> BTreeMap<&'static str, String> {
    let mut kinds = vec![
        GWAS_RUN,
        GWAS_CONDITIONAL_RUN,
        CONDITIONAL_LOCI_RUN,
        WGR_RUN,
        PHENO_ASSOC_RUN,
        LD_RUN,
        LD_PRUNE_RUN,
        LD_CLUMP_RUN,
        PCA_RUN,
        PCA_PROJECT_RUN,
        GRM_RUN,
        VARIANT_QC_RUN,
        SAMPLE_QC_RUN,
    ];
    kinds.extend(all_meta_method_descriptors().iter().map(|m| m.run_kind()));
    #[cfg(feature = "experimental")]
    kinds.extend_from_slice(empiroar::experimental::causal_inference::ALL_STAGES);
    #[cfg(feature = "experimental")]
    kinds.push(empiroar::experimental::gwas_filter::GWAS_FILTER_RUN);
    #[cfg(feature = "experimental")]
    kinds.push(empiroar::experimental::finemap::susiex::FINEMAP_SUSIEX_RUN);
    #[cfg(feature = "experimental")]
    kinds.push(empiroar::experimental::multicombo::MULTICOMBO_RUN);
    kinds
        .into_iter()
        .map(|kind| (kind.analysis_type(), kind.file_name(run_id)))
        .collect()
}

/// Directory that owns `metadata/` for an `ld` report written to `output`:
/// the parent of a single file, or the directory itself when partitioned.
#[pyfunction]
pub fn ld_report_output_root(output: &str, partitioned: bool) -> String {
    empiroar::ld::run_metadata::ld_report_output_root(output, partitioned)
}

/// Run-log location of a generated config, resolved entirely by the Rust
/// writer rules.
///
/// The one public facade ([`empiroar::cli::run_log_target`]) names the root
/// and the object command; the object name comes from the writer's
/// [`empiroar::run_log::run_log_object_name`], and the URI join mirrors the
/// writer's storage join. Python never builds these paths itself.
///
/// Returns a dict with the keys `run_id`, `disabled`, `output_root`,
/// `final_uri`, `parts_prefix` and `is_cloud`. The URI keys are `None` when
/// `run_id` is `None`.
///
/// Raises:
///     ValueError: If the config's explicit `run_id` fails `RunId::parse`.
#[pyfunction]
pub fn resolve_run_log_location(config: &Bound<'_, PyAny>) -> PyResult<Py<PyDict>> {
    let py = config.py();

    // The config's `tool()` classmethod is the generated identity source; the
    // typed descriptor carries the `ToolKind` the exhaustive match below keys
    // on (the same compile guard as the dispatch adapter's).
    let kind = config
        .getattr("tool")?
        .call0()?
        .cast_into::<crate::tool::Tool>()?
        .get()
        .kind;

    // Trim and empty-as-unset, the rule `RunId::from_optional` applies, except
    // that an unset id resolves to no location instead of a generated one.
    // An invalid explicit id fails before any path is joined.
    let raw_id = config.getattr("run_id")?.extract::<Option<String>>()?;
    let run_id = match raw_id.and_then(|id| {
        let trimmed = id.trim();
        (!trimmed.is_empty()).then(|| trimmed.to_string())
    }) {
        Some(raw) => Some(
            empiroar::RunId::parse(&raw)
                .map_err(|error| PyValueError::new_err(error.to_string()))?
                .to_string(),
        ),
        None => None,
    };
    let disabled = config.getattr("no_log")?.extract::<bool>()?;

    // One exhaustive arm per generated tool identity: `cast_exact` pins the
    // config to the arm's class (a mismatch is a TypeError), `into_args`
    // projects the typed clap args, and the result feeds the dispatch facade.
    // A new generated identity without an arm here is a compile error.
    let cmd = match kind {
        ToolKind::Gwas => Commands::Gwas(config.cast_exact::<GwasConfig>()?.borrow().into_args()?),
        ToolKind::Wgr => Commands::Wgr(config.cast_exact::<WgrConfig>()?.borrow().into_args()?),
        ToolKind::Meta => Commands::Meta(config.cast_exact::<MetaConfig>()?.borrow().into_args()?),
        ToolKind::Pca => Commands::Pca(config.cast_exact::<PcaConfig>()?.borrow().into_args()?),
        ToolKind::PcaProject => Commands::Project(
            config
                .cast_exact::<ProjectionConfig>()?
                .borrow()
                .into_args()?,
        ),
        ToolKind::Grm => Commands::Grm(config.cast_exact::<GrmConfig>()?.borrow().into_args()?),
        ToolKind::King => Commands::King(config.cast_exact::<KingConfig>()?.borrow().into_args()?),
        ToolKind::Convert => {
            Commands::Convert(config.cast_exact::<ConvertConfig>()?.borrow().into_args()?)
        }
        ToolKind::VariantQc => Commands::VariantQc(
            config
                .cast_exact::<VariantQcConfig>()?
                .borrow()
                .into_args()?,
        ),
        ToolKind::VariantFilter => Commands::VariantFilter(
            config
                .cast_exact::<VariantFilterConfig>()?
                .borrow()
                .into_args()?,
        ),
        #[cfg(feature = "experimental")]
        ToolKind::Sample => Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::Sample(
                config.cast_exact::<SampleConfig>()?.borrow().into_args()?,
            ),
        }),
        ToolKind::SampleQc => Commands::SampleQc(
            config
                .cast_exact::<SampleQcConfig>()?
                .borrow()
                .into_args()?,
        ),
        #[cfg(feature = "experimental")]
        ToolKind::Burden => Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::Burden(
                config.cast_exact::<BurdenConfig>()?.borrow().into_args()?,
            ),
        }),
        ToolKind::Ld => Commands::Ld(config.cast_exact::<LdConfig>()?.borrow().into_args()?),
        ToolKind::LdPrune => {
            Commands::LdPrune(config.cast_exact::<LdPruneConfig>()?.borrow().into_args()?)
        }
        ToolKind::LdClump => {
            Commands::LdClump(config.cast_exact::<LdClumpConfig>()?.borrow().into_args()?)
        }
        ToolKind::PhenoAssoc => Commands::PhenoAssoc(
            config
                .cast_exact::<PhenoAssocConfig>()?
                .borrow()
                .into_args()?,
        ),
        // The nested `experimental mr` identity is the one feature-gated
        // tool; its arm compiles out without the feature and the match stays
        // exhaustive in that build too.
        #[cfg(feature = "experimental")]
        ToolKind::Mr => Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::Mr(
                config.cast_exact::<MrConfig>()?.borrow().into_args()?,
            ),
        }),
        #[cfg(feature = "experimental")]
        ToolKind::GwasFilter => Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::GwasFilter(
                config
                    .cast_exact::<GwasFilterConfig>()?
                    .borrow()
                    .into_args()?,
            ),
        }),
        #[cfg(feature = "experimental")]
        ToolKind::HailFilter => Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::HailFilter(
                config
                    .cast_exact::<HailFilterConfig>()?
                    .borrow()
                    .into_args()?,
            ),
        }),
        #[cfg(feature = "experimental")]
        ToolKind::FinemapSusiex => Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::FinemapSusiex(
                config
                    .cast_exact::<FinemapSusiexConfig>()?
                    .borrow()
                    .into_args()?,
            ),
        }),
        #[cfg(feature = "experimental")]
        ToolKind::Multicombo => Commands::Experimental(ExperimentalArgs {
            command: ExperimentalCommands::Multicombo(
                config
                    .cast_exact::<MulticomboConfig>()?
                    .borrow()
                    .into_args()?,
            ),
        }),
    };
    let target = run_log_target(&cmd);
    let is_cloud = target
        .as_ref()
        .map(|target| empiroar::storage::is_remote(target.output_root.trim()))
        .unwrap_or(false);
    let missing_root = target.as_ref().map(|target| target.output_root.clone());

    let dict = PyDict::new(py);
    match (target, run_id) {
        (Some(target), Some(id)) => {
            let object = empiroar::run_log::run_log_object_name(&target.command, &id);
            let final_uri = if is_cloud {
                // The writer's storage join: trailing slashes collapse.
                format!("{}/logs/{object}", target.output_root.trim_end_matches('/'))
            } else {
                std::path::PathBuf::from(&target.output_root)
                    .join("logs")
                    .join(&object)
                    .to_string_lossy()
                    .into_owned()
            };
            let parts_prefix = format!("{final_uri}.d/");
            dict.set_item("run_id", id)?;
            dict.set_item("disabled", disabled)?;
            dict.set_item("output_root", target.output_root)?;
            dict.set_item("final_uri", final_uri)?;
            dict.set_item("parts_prefix", parts_prefix)?;
            dict.set_item("is_cloud", is_cloud)?;
        }
        _ => {
            dict.set_item("run_id", None::<String>)?;
            dict.set_item("disabled", disabled)?;
            dict.set_item("output_root", missing_root)?;
            dict.set_item("final_uri", None::<String>)?;
            dict.set_item("parts_prefix", None::<String>)?;
            dict.set_item("is_cloud", is_cloud)?;
        }
    }
    Ok(dict.unbind())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::config::{ConvertConfig, GwasConfig};
    use pyo3::types::{PyDict, PyModule, PyTuple};

    /// Registers the real extension surface into a temporary module, the same
    /// pattern as `tool.rs` tests: module registration is exercised rather
    /// than bypassed with `py.get_type`.
    fn extension(py: Python<'_>) -> Bound<'_, PyModule> {
        let module = PyModule::new(py, "run_metadata_tests").expect("module creation must succeed");
        crate::_empiroar(&module).expect("extension surface must register");
        module
    }

    #[test]
    fn every_analysis_type_names_one_sidecar() {
        let names = run_metadata_file_names("r1");
        assert_eq!(names["gwas"], "gwas_run__r1.jsonl");
        assert_eq!(names["meta_ivw_fe"], "meta_ivw_fe__r1.jsonl");
        assert_eq!(names["meta_ivw_re_dl"], "meta_ivw_re_dl__r1.jsonl");
        assert_eq!(names["variant-qc"], "variant_qc_run__r1.jsonl");
        assert_eq!(names["sample-qc"], "sample_qc_run__r1.jsonl");
        let mut file_names: Vec<&String> = names.values().collect();
        file_names.sort();
        file_names.dedup();
        assert_eq!(file_names.len(), names.len(), "two kinds share a file name");
    }

    /// Builds a generated config through its real Python constructor.
    fn config_of<'py>(
        module: &Bound<'py, PyModule>,
        class: &str,
        positional: &[&str],
        kwargs: &[(&str, &str)],
    ) -> Bound<'py, PyAny> {
        let py = module.py();
        let cls = module
            .getattr(class)
            .unwrap_or_else(|error| panic!("{class} must be registered: {error}"));
        // `call1` unpacks a `Py<PyTuple>` argument as the args list, so pass
        // the freshly built tuple directly rather than nesting it.
        let args = PyTuple::new(py, positional).expect("positional args");
        if kwargs.is_empty() {
            return cls.call1(args).expect("constructor call");
        }
        let pykwargs = PyDict::new(py);
        for (key, value) in kwargs {
            pykwargs
                .set_item(*key, *value)
                .expect("keyword set must succeed");
        }
        cls.call(args, Some(&pykwargs)).expect("constructor call")
    }

    /// Resolves the config through the extension function and returns the
    /// located dict.
    fn location_of<'py>(
        module: &Bound<'py, PyModule>,
        config: &Bound<'py, PyAny>,
    ) -> Bound<'py, PyDict> {
        module
            .getattr("resolve_run_log_location")
            .expect("resolve_run_log_location must be registered")
            .call1((config,))
            .unwrap_or_else(|error| panic!("resolve_run_log_location must succeed: {error}"))
            .cast_into()
            .expect("the result must be a dict")
    }

    /// Reads a string key from the located dict.
    fn item_str(dict: &Bound<'_, PyDict>, key: &str) -> String {
        dict.get_item(key)
            .unwrap_or_else(|error| panic!("dict must carry {key}: {error}"))
            .unwrap_or_else(|| panic!("dict must carry {key}"))
            .extract()
            .expect("dict value must be a string")
    }

    /// Reads a bool key from the located dict.
    fn item_bool(dict: &Bound<'_, PyDict>, key: &str) -> bool {
        dict.get_item(key)
            .unwrap_or_else(|error| panic!("dict must carry {key}: {error}"))
            .unwrap_or_else(|| panic!("dict must carry {key}"))
            .extract()
            .expect("dict value must be a bool")
    }

    /// The resolver and the writer facade must agree field for field on a
    /// sample of configs: the final location is the facade's target joined
    /// with the writer's object name, for the exact args the typed config
    /// projects onto.
    #[test]
    fn run_log_location_matches_the_writer_for_a_sample_of_configs() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);

            // gwas: plain output root.
            let cfg = config_of(
                &module,
                "GwasConfig",
                &["g.roar", "p.parquet", "out"],
                &[("run_id", "wf-2")],
            );
            let located = location_of(&module, &cfg);
            assert_eq!(item_str(&located, "run_id"), "wf-2");
            assert!(!item_bool(&located, "disabled"));
            assert!(!item_bool(&located, "is_cloud"));
            assert_eq!(item_str(&located, "output_root"), "out");
            let args = cfg
                .cast_exact::<GwasConfig>()
                .unwrap()
                .borrow()
                .into_args()
                .unwrap();
            let target = run_log_target(&Commands::Gwas(args)).expect("gwas has a log");
            let expected = std::path::PathBuf::from(&target.output_root)
                .join("logs")
                .join(empiroar::run_log::run_log_object_name(
                    &target.command,
                    "wf-2",
                ));
            assert_eq!(item_str(&located, "final_uri"), expected.to_string_lossy());
            assert_eq!(
                item_str(&located, "parts_prefix"),
                format!("{}.d/", expected.to_string_lossy())
            );

            // meta: method id resolves the metadata prefix.
            let cfg = config_of(
                &module,
                "MetaConfig",
                &["gwas-out", "mout"],
                &[("run_id", "m1")],
            );
            let located = location_of(&module, &cfg);
            assert_eq!(
                item_str(&located, "final_uri"),
                "mout/logs/meta_ivw_fe_run__m1.log"
            );
            assert_eq!(
                item_str(&located, "parts_prefix"),
                "mout/logs/meta_ivw_fe_run__m1.log.d/"
            );

            // convert export: the log lives beside the exported file, in
            // the parent directory. `ConvertConfig` takes only `output`
            // positionally; the rest is keywords.
            let cfg = config_of(
                &module,
                "ConvertConfig",
                &["out/b.vcf"],
                &[
                    ("input", "in.roar"),
                    ("from", "roar"),
                    ("to", "vcf"),
                    ("run_id", "wf-3"),
                ],
            );
            let located = location_of(&module, &cfg);
            assert_eq!(
                item_str(&located, "final_uri"),
                "out/logs/convert_run__wf-3.log"
            );
            let args = cfg
                .cast_exact::<ConvertConfig>()
                .unwrap()
                .borrow()
                .into_args()
                .unwrap();
            let target = run_log_target(&Commands::Convert(args)).expect("convert has a log");
            assert_eq!(target.output_root, "out", "the export log is parented");
            assert_eq!(target.command, "convert");

            // king: a direct-slot tool resolves like every analysis tool.
            let cfg = config_of(&module, "KingConfig", &["g", "kou"], &[("run_id", "k1")]);
            let located = location_of(&module, &cfg);
            assert_eq!(item_str(&located, "final_uri"), "kou/logs/king_run__k1.log");

            // ld single-file report: rooted at the parent directory. The
            // config constructor validates an emit gate, which is a float,
            // so this one is built by hand rather than through the
            // string-only `config_of` helper.
            let cfg = {
                let cls = module.getattr("LdConfig").expect("LdConfig registered");
                let kwargs = PyDict::new(py);
                kwargs.set_item("r2", 0.2).unwrap();
                kwargs.set_item("run_id", "l1").unwrap();
                cls.call(
                    PyTuple::new(py, ["g", "ldout/pairs.parquet"]).unwrap(),
                    Some(&kwargs),
                )
                .expect("LdConfig constructor call")
            };
            let located = location_of(&module, &cfg);
            assert_eq!(item_str(&located, "final_uri"), "ldout/logs/ld_run__l1.log");
        });
    }

    /// A cloud root resolves through the storage join: no trailing-slash
    /// doubling, `.d/` parts prefix beside the final object.
    #[test]
    fn run_log_location_joins_cloud_uris_like_the_writer() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);
            let cfg = config_of(
                &module,
                "GwasConfig",
                &["g.roar", "p.parquet", "gs://b/root/"],
                &[("run_id", "wf-4")],
            );
            let located = location_of(&module, &cfg);
            assert!(item_bool(&located, "is_cloud"));
            assert_eq!(item_str(&located, "output_root"), "gs://b/root/");
            assert_eq!(
                item_str(&located, "final_uri"),
                "gs://b/root/logs/gwas_run__wf-4.log"
            );
            assert_eq!(
                item_str(&located, "parts_prefix"),
                "gs://b/root/logs/gwas_run__wf-4.log.d/"
            );
        });
    }

    /// An unset id leaves the URI fields unset; `no_log` still reports the
    /// disabled flag; an invalid explicit id is a `ValueError` before any
    /// path is joined.
    #[test]
    fn run_log_location_flags_disabled_and_rejects_invalid_ids() {
        Python::initialize();
        Python::attach(|py| {
            let module = extension(py);

            let cfg = config_of(
                &module,
                "GwasConfig",
                &["g.roar", "p.parquet", "out"],
                &[("run_id", "  ")],
            );
            let located = location_of(&module, &cfg);
            assert!(
                located
                    .get_item("run_id")
                    .expect("dict has run_id")
                    .expect("run_id key present")
                    .is_none(),
                "a blank run_id resolves to None"
            );
            assert!(located
                .get_item("final_uri")
                .expect("dict has final_uri")
                .expect("final_uri key present")
                .is_none());
            assert!(located
                .get_item("parts_prefix")
                .expect("dict has parts_prefix")
                .expect("parts_prefix key present")
                .is_none());
            assert_eq!(
                item_str(&located, "output_root"),
                "out",
                "the root is reported even without an id"
            );

            let cfg = {
                let cls = module.getattr("GwasConfig").expect("GwasConfig registered");
                let kwargs = PyDict::new(py);
                kwargs.set_item("no_log", true).unwrap();
                kwargs.set_item("run_id", "wf-5").unwrap();
                cls.call(
                    PyTuple::new(py, ["g.roar", "p.parquet", "out"]).unwrap(),
                    Some(&kwargs),
                )
                .expect("GwasConfig constructor call")
            };
            let located = location_of(&module, &cfg);
            assert!(item_bool(&located, "disabled"));

            let error = module
                .getattr("resolve_run_log_location")
                .unwrap()
                .call1((config_of(
                    &module,
                    "GwasConfig",
                    &["g.roar", "p.parquet", "out"],
                    &[("run_id", "../x")],
                ),))
                .expect_err("an invalid id must raise");
            assert!(
                error.is_instance_of::<PyValueError>(py),
                "invalid run id must raise ValueError, got {error:?}"
            );
        });
    }
}
