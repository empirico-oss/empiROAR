#[test]
fn gwas_config_records_a_default_keyword_and_omits_an_absent_one() {
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);
        let omitted: Py<GwasConfig> = module
            .getattr("GwasConfig")
            .unwrap()
            .call1(("genotypes", "phenotypes", "out"))
            .unwrap()
            .extract()
            .unwrap();
        let omitted = omitted.borrow(py).explicit_parameters();
        assert!(omitted.contains("genetic_data"));
        assert!(omitted.contains("output"));
        assert!(!omitted.contains("block_size"));
        assert!(!omitted.contains("threads"));
        assert!(!omitted.contains("run_id"));

        let kwargs = PyDict::new(py);
        kwargs.set_item("block_size", 20_000usize).unwrap();
        kwargs.set_item("threads", 4usize).unwrap();
        kwargs.set_item("run_id", "caller").unwrap();
        let explicit: Py<GwasConfig> = module
            .getattr("GwasConfig")
            .unwrap()
            .call(("genotypes", "phenotypes", "out"), Some(&kwargs))
            .unwrap()
            .extract()
            .unwrap();
        let names = explicit.borrow(py).explicit_parameters();
        assert!(
            names.contains("block_size"),
            "a default keyword is explicit"
        );
        assert!(!names.contains("threads"));
        assert!(!names.contains("run_id"));
        assert_eq!(explicit.borrow(py).block_size, 20_000);

        let alias = PyDict::new(py);
        alias.set_item("genetic_data_path", "genotypes").unwrap();
        alias.set_item("phenotype_data_path", "phenotypes").unwrap();
        alias.set_item("output_path", "out").unwrap();
        let aliased: Py<GwasConfig> = module
            .getattr("GwasConfig")
            .unwrap()
            .call((), Some(&alias))
            .unwrap()
            .extract()
            .unwrap();
        let aliased = aliased.borrow(py).explicit_parameters();
        assert!(aliased.contains("genetic_data"));
        assert!(!aliased.contains("genetic_data_path"));
    });
}
#[test]
fn gwas_parameter_report_records_python_origin_and_ignores_logging_flags() {
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);
        let omitted: Py<GwasConfig> = module
            .getattr("GwasConfig")
            .unwrap()
            .call1(("genotypes", "phenotypes", "out"))
            .unwrap()
            .extract()
            .unwrap();
        let omitted_report = omitted.call_method0(py, "parameter_report").unwrap();
        let block_size = report_entry(&omitted_report.bind(py), "block_size");
        assert_eq!(entry_string(&block_size, "origin"), "default");
        assert!(block_size.get_item("source").unwrap().is_none());

        let kwargs = PyDict::new(py);
        kwargs.set_item("block_size", 20_000usize).unwrap();
        kwargs.set_item("no_log", true).unwrap();
        kwargs.set_item("quiet", true).unwrap();
        let explicit: Py<GwasConfig> = module
            .getattr("GwasConfig")
            .unwrap()
            .call(("genotypes", "phenotypes", "out"), Some(&kwargs))
            .unwrap()
            .extract()
            .unwrap();
        let report = explicit.call_method0(py, "parameter_report").unwrap();
        let report = report.bind(py);
        let block_size = report_entry(&report, "block_size");
        assert_eq!(
            block_size
                .get_item("value")
                .unwrap()
                .expect("value")
                .extract::<u64>()
                .unwrap(),
            20_000
        );
        assert_eq!(entry_string(&block_size, "origin"), "explicit");
        assert_eq!(entry_string(&block_size, "source"), "python");
        assert_eq!(entry_string(&block_size, "kind"), "parameter");
        let genetic = report_entry(&report, "genetic_data_path");
        assert_eq!(entry_string(&genetic, "origin"), "explicit");
        assert_eq!(entry_string(&genetic, "source"), "python");
    });
}

#[test]
fn conditional_config_records_its_own_keywords_not_the_nested_base() {
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);
        let base: Py<GwasConfig> = module
            .getattr("GwasConfig")
            .unwrap()
            .call1(("genotypes", "phenotypes", "out"))
            .unwrap()
            .extract()
            .unwrap();
        let omitted: Py<GwasConditionalConfig> = module
            .getattr("GwasConditionalConfig")
            .unwrap()
            .call1((base.clone_ref(py),))
            .unwrap()
            .extract()
            .unwrap();
        let names = omitted.borrow(py).explicit_parameters();
        assert!(names.contains("base"));
        assert!(!names.contains("flank_bp"));
        assert!(!names.contains("threads"));
        assert_eq!(omitted.borrow(py).flank_bp, 250_000);

        let kwargs = PyDict::new(py);
        kwargs.set_item("flank_bp", 250_000u32).unwrap();
        kwargs.set_item("quiet", true).unwrap();
        let passed: Py<GwasConditionalConfig> = module
            .getattr("GwasConditionalConfig")
            .unwrap()
            .call((base,), Some(&kwargs))
            .unwrap()
            .extract()
            .unwrap();
        let names = passed.borrow(py).explicit_parameters();
        assert!(names.contains("flank_bp"));
        assert!(!names.contains("quiet"));

        let loci: Py<GwasConditionalLociConfig> = module
            .getattr("GwasConditionalLociConfig")
            .unwrap()
            .call1((
                module
                    .getattr("GwasConfig")
                    .unwrap()
                    .call1(("genotypes", "phenotypes", "out"))
                    .unwrap(),
                "gwas-out",
            ))
            .unwrap()
            .extract()
            .unwrap();
        let names = loci.borrow(py).explicit_parameters();
        assert!(names.contains("base"));
        assert!(names.contains("gwas_output"));
        assert!(!names.contains("buffer_bp"));
    });
}

#[test]
fn pickle_restores_explicitness_instead_of_marking_every_keyword() {
    // `pickle.dumps` cannot import `empiroar.core._empiroar` from the embedded
    // interpreter. `__reduce_ex__` is the tuple pickle writes; its third element
    // is the occurrence set `__setstate__` restores after `__getnewargs_ex__`
    // has rebuilt every field.
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);
        let kwargs = PyDict::new(py);
        kwargs.set_item("block_size", 20_000usize).unwrap();
        let built = module
            .getattr("GwasConfig")
            .unwrap()
            .call(("genotypes", "phenotypes", "out"), Some(&kwargs))
            .unwrap();
        assert!(built.call_method0("__getstate__").unwrap().is_none());
        let reduced = built.call_method1("__reduce_ex__", (4,)).unwrap();
        let reduced = reduced.cast::<pyo3::types::PyTuple>().unwrap();
        let state = reduced.get_item(2).unwrap();
        let rebuilt = module
            .getattr("GwasConfig")
            .unwrap()
            .call1(("genotypes", "phenotypes", "out"))
            .unwrap();
        rebuilt.call_method1("__setstate__", (state,)).unwrap();
        let restored: Py<GwasConfig> = rebuilt.extract().unwrap();
        let names = restored.borrow(py).explicit_parameters();
        assert!(names.contains("block_size"));
        assert!(!names.contains("binary_correction"));
        assert!(!names.contains("threads"));
        assert_eq!(restored.borrow(py).block_size, 20_000);

        let omitted = module
            .getattr("GwasConfig")
            .unwrap()
            .call1(("genotypes", "phenotypes", "out"))
            .unwrap();
        let reduced = omitted.call_method1("__reduce_ex__", (4,)).unwrap();
        let state = reduced
            .cast::<pyo3::types::PyTuple>()
            .unwrap()
            .get_item(2)
            .unwrap();
        let rebuilt = module
            .getattr("GwasConfig")
            .unwrap()
            .call(
                ("genotypes", "phenotypes", "out"),
                Some(&{
                    let all = PyDict::new(py);
                    all.set_item("block_size", 20_000usize).unwrap();
                    all.set_item("binary_correction", "spa").unwrap();
                    all
                }),
            )
            .unwrap();
        rebuilt.call_method1("__setstate__", (state,)).unwrap();
        let restored: Py<GwasConfig> = rebuilt.extract().unwrap();
        assert!(!restored
            .borrow(py)
            .explicit_parameters()
            .contains("block_size"));
        assert!(!restored
            .borrow(py)
            .explicit_parameters()
            .contains("binary_correction"));
    });
}

#[test]
fn resolved_run_id_projects_through_into_args_without_post_hoc_mutation() {
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);

        let gwas: Py<GwasConfig> = module
            .getattr("GwasConfig")
            .unwrap()
            .call1(("genotypes.roar", "phenotypes.parquet", "out"))
            .unwrap()
            .extract()
            .unwrap();
        {
            let mut config = gwas.borrow_mut(py);
            assert!(config.run_id.is_none());
            let run_id = resolve_run_id_on_config(&mut config.run_id).unwrap();
            let args = config.into_args().unwrap();
            assert_eq!(args.annotations.run_id.as_deref(), Some(run_id.as_str()));
            assert_eq!(config.run_id.as_deref(), Some(run_id.as_str()));
        }

        let wgr_kwargs = PyDict::new(py);
        wgr_kwargs.set_item("phenotypes", vec!["trait"]).unwrap();
        let wgr: Py<WgrConfig> = module
            .getattr("WgrConfig")
            .unwrap()
            .call(
                (
                    "genotypes.roar",
                    "phenotypes.parquet",
                    "covariates.parquet",
                    "out",
                ),
                Some(&wgr_kwargs),
            )
            .unwrap()
            .extract()
            .unwrap();
        {
            let mut config = wgr.borrow_mut(py);
            assert!(config.run_id.is_none());
            let run_id = resolve_run_id_on_config(&mut config.run_id).unwrap();
            let args = config.into_args().unwrap();
            assert_eq!(args.annotations.run_id.as_deref(), Some(run_id.as_str()));
            assert_eq!(config.run_id.as_deref(), Some(run_id.as_str()));
        }

        let gwas_kwargs = PyDict::new(py);
        gwas_kwargs.set_item("run_id", "bmi-v3").unwrap();
        let gwas: Py<GwasConfig> = module
            .getattr("GwasConfig")
            .unwrap()
            .call(
                ("genotypes.roar", "phenotypes.parquet", "out"),
                Some(&gwas_kwargs),
            )
            .unwrap()
            .extract()
            .unwrap();
        {
            let mut config = gwas.borrow_mut(py);
            let run_id = resolve_run_id_on_config(&mut config.run_id).unwrap();
            assert_eq!(run_id, "bmi-v3");
            let args = config.into_args().unwrap();
            assert_eq!(args.annotations.run_id.as_deref(), Some("bmi-v3"));
        }

        let wgr_kwargs = PyDict::new(py);
        wgr_kwargs.set_item("phenotypes", vec!["trait"]).unwrap();
        wgr_kwargs.set_item("run_id", "bmi-v3").unwrap();
        let wgr: Py<WgrConfig> = module
            .getattr("WgrConfig")
            .unwrap()
            .call(
                (
                    "genotypes.roar",
                    "phenotypes.parquet",
                    "covariates.parquet",
                    "out",
                ),
                Some(&wgr_kwargs),
            )
            .unwrap()
            .extract()
            .unwrap();
        {
            let mut config = wgr.borrow_mut(py);
            let run_id = resolve_run_id_on_config(&mut config.run_id).unwrap();
            assert_eq!(run_id, "bmi-v3");
            let args = config.into_args().unwrap();
            assert_eq!(args.annotations.run_id.as_deref(), Some("bmi-v3"));
        }

        let pca: Py<PcaConfig> = module
            .getattr("PcaConfig")
            .unwrap()
            .call1(("genotypes.roar", "out"))
            .unwrap()
            .extract()
            .unwrap();
        {
            let mut config = pca.borrow_mut(py);
            assert!(config.run_id.is_none());
            let run_id = resolve_run_id_on_config(&mut config.run_id).unwrap();
            let args = config.into_args().unwrap();
            assert_eq!(args.annotations.run_id.as_deref(), Some(run_id.as_str()));
            assert_eq!(config.run_id.as_deref(), Some(run_id.as_str()));
        }

        let project: Py<ProjectionConfig> = module
            .getattr("ProjectionConfig")
            .unwrap()
            .call1(("genotypes.roar", "loadings", "out"))
            .unwrap()
            .extract()
            .unwrap();
        {
            let mut config = project.borrow_mut(py);
            assert!(config.run_id.is_none());
            let run_id = resolve_run_id_on_config(&mut config.run_id).unwrap();
            let args = config.into_args().unwrap();
            assert_eq!(args.annotations.run_id.as_deref(), Some(run_id.as_str()));
        }

        let grm: Py<GrmConfig> = module
            .getattr("GrmConfig")
            .unwrap()
            .call1(("genotypes.roar", "out"))
            .unwrap()
            .extract()
            .unwrap();
        {
            let mut config = grm.borrow_mut(py);
            assert!(config.run_id.is_none());
            let run_id = resolve_run_id_on_config(&mut config.run_id).unwrap();
            let args = config.into_args().unwrap();
            assert_eq!(args.annotations.run_id.as_deref(), Some(run_id.as_str()));
        }
    });
}
