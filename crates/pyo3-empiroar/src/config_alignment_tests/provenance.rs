#[test]
fn input_provenance_never_reaches_args_or_argv() {
    Python::initialize();
    Python::attach(|py| {
        let fixture = pyo3::types::PyModule::from_code(
            py,
            c"class Reader:\n    def __empiroar_input__(self):\n        return dict(kind='RoarDataset', path='in.roar', tool='convert', run_id='upstream', workflow_run_id=None)\n",
            c"reader_fixture.py",
            c"reader_fixture",
        )
        .unwrap();
        let reader = fixture.getattr("Reader").unwrap().call0().unwrap();
        let cls = py.get_type::<VariantFilterConfig>();
        let chained = cls.call1((reader, "out.roar")).unwrap();
        let plain = cls.call1(("in.roar", "out.roar")).unwrap();
        let chained_config = chained.extract::<Py<VariantFilterConfig>>().unwrap();
        let plain_config = plain.extract::<Py<VariantFilterConfig>>().unwrap();
        let chained_args = variant_filter_args_from_config(&chained_config.borrow(py)).unwrap();
        let plain_args = variant_filter_args_from_config(&plain_config.borrow(py)).unwrap();
        // Debug covers every args member, including occurrence and annotation state;
        // the command token comparison independently pins the public CLI surface.
        assert_eq!(format!("{chained_args:?}"), format!("{plain_args:?}"));
        assert_eq!(
            chained
                .call_method0("to_cli_tokens")
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap(),
            plain
                .call_method0("to_cli_tokens")
                .unwrap()
                .extract::<Vec<String>>()
                .unwrap()
        );
        assert!(chained.getattr("input_provenance").unwrap().len().unwrap() > 0);
        assert_eq!(plain.getattr("input_provenance").unwrap().len().unwrap(), 0);
    });
}
#[test]
fn wgr_config_rejects_low_mem_remote_output() {
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);
        let kwargs = PyDict::new(py);
        kwargs.set_item("phenotypes", vec!["trait"]).unwrap();
        kwargs.set_item("low_mem", true).unwrap();
        let err = module
            .getattr("WgrConfig")
            .unwrap()
            .call(
                (
                    "genotypes.roar",
                    "phenotypes.parquet",
                    "covariates.parquet",
                    "gs://bucket/wgr",
                ),
                Some(&kwargs),
            )
            .expect_err("remote low-mem output");
        let message = err.to_string();
        assert!(
            message.contains("--low-mem spill requires a local output directory"),
            "unexpected error: {message}"
        );
    });
}

#[test]
fn gwas_config_reports_unexpected_keywords() {
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);
        let kwargs = PyDict::new(py);
        kwargs.set_item("fisher_exact_when_mcc", true).unwrap();
        kwargs.set_item("not_a_keyword", 1).unwrap();
        let err = module
            .getattr("GwasConfig")
            .unwrap()
            .call(("g.roar", "p.parquet", "out"), Some(&kwargs))
            .expect_err("unexpected keywords");
        assert!(err.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
        let message = err.to_string();
        assert_eq!(
            message,
            "TypeError: unexpected keyword argument(s): fisher_exact_when_mcc, not_a_keyword"
        );
    });
}

#[test]
fn configs_reject_unsupported_keywords_with_a_type_error() {
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);
        let rejected = |class: &str, args: Bound<'_, pyo3::types::PyTuple>, keyword: &str| {
            let kwargs = PyDict::new(py);
            kwargs.set_item(keyword, 5).unwrap();
            let error = module
                .getattr(class)
                .unwrap()
                .call(args, Some(&kwargs))
                .expect_err(keyword);
            assert!(error.is_instance_of::<pyo3::exceptions::PyTypeError>(py));
            assert_eq!(
                error.to_string(),
                format!("TypeError: unexpected keyword argument(s): {keyword}"),
                "{class}"
            );
        };
        let wgr_args = || {
            pyo3::types::PyTuple::new(py, ["g.roar", "p.parquet", "c.parquet", "out"]).unwrap()
        };
        rejected("WgrConfig", wgr_args(), "min_mac_filter");
        rejected("WgrConfig", wgr_args(), "chromosomes");
        rejected(
            "GwasConfig",
            pyo3::types::PyTuple::new(py, ["g.roar", "p.parquet", "out"]).unwrap(),
            "min_cell_count",
        );
        for (class, keyword) in [("LdConfig", "window_r2"), ("LdClumpConfig", "clump_r2")] {
            let args = pyo3::types::PyTuple::new(py, ["g.roar", "out"]).unwrap();
            rejected(class, args, keyword);
        }

        let base = module
            .getattr("GwasConfig")
            .unwrap()
            .call1(("g.roar", "p.parquet", "out"))
            .unwrap();
        for class in ["GwasConditionalConfig", "GwasConditionalLociConfig"] {
            let args = if class == "GwasConditionalConfig" {
                pyo3::types::PyTuple::new(py, [base.clone()]).unwrap()
            } else {
                pyo3::types::PyTuple::new(py, [base.clone(), "gwas_out".into_pyobject(py).unwrap().into_any()])
                    .unwrap()
            };
            rejected(class, args, "fisher_exact_when_mcc");
        }
    });
}
