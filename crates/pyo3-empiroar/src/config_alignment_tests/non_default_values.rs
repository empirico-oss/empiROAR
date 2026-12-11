#[test]
fn non_default_generated_values_survive_into_args_conversions() {
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);

        let gwas_kwargs = PyDict::new(py);
        gwas_kwargs.set_item("block_size", 321usize).unwrap();
        gwas_kwargs
            .set_item("covariate_data", "/covariates")
            .unwrap();
        gwas_kwargs
            .set_item("sample_set", BTreeMap::from([("EUR", "/eur.ids")]))
            .unwrap();
        gwas_kwargs
            .set_item("target_chromosomes", vec!["chr1", "chr2"])
            .unwrap();
        let gwas: Py<GwasConfig> = module
            .getattr("GwasConfig")
            .unwrap()
            .call(("genotypes", "phenotypes", "out"), Some(&gwas_kwargs))
            .unwrap()
            .extract()
            .unwrap();
        let gwas_args = gwas_args_from_config(&gwas.borrow(py)).unwrap();
        assert_eq!(gwas_args.block_size, 321);
        assert_eq!(gwas_args.covariate_data.as_deref(), Some("/covariates"));
        assert_eq!(gwas_args.sample_set, vec!["EUR=/eur.ids"]);
        assert_eq!(gwas_args.target_chromosomes.as_deref(), Some("chr1,chr2"));

        let qc_kwargs = PyDict::new(py);
        qc_kwargs
            .set_item(
                "sample_set",
                BTreeMap::from([("EUR", "/eur.ids"), ("AFR", "/afr.ids")]),
            )
            .unwrap();
        qc_kwargs.set_item("chromosomes", vec!["chr21"]).unwrap();
        qc_kwargs
            .set_item("write_mode", "append-skip-existing")
            .unwrap();
        let qc: Py<VariantQcConfig> = module
            .getattr("VariantQcConfig")
            .unwrap()
            .call(("genotypes", "qc-out"), Some(&qc_kwargs))
            .unwrap()
            .extract()
            .unwrap();
        let qc_args = variant_qc_args_from_config(&qc.borrow(py)).unwrap();
        assert_eq!(qc_args.sample_set, vec!["AFR=/afr.ids", "EUR=/eur.ids"]);
        assert_eq!(qc_args.chromosomes.as_deref(), Some("chr21"));
        assert_eq!(
            qc_args.write_mode,
            empiroar::storage::WriteMode::AppendSkipExisting
        );

        let convert_kwargs = PyDict::new(py);
        convert_kwargs.set_item("from", "roar").unwrap();
        convert_kwargs
            .set_item("concat_samples", vec!["/cohort/b.roar", "/cohort/c.roar"])
            .unwrap();
        let convert: Py<ConvertConfig> = module
            .getattr("ConvertConfig")
            .unwrap()
            .call(("out",), Some(&convert_kwargs))
            .unwrap()
            .extract()
            .unwrap();
        let convert_args = convert_args_from_config(&convert.borrow(py)).unwrap();
        assert_eq!(format!("{:?}", convert_args.from), "Roar");
        assert_eq!(
            convert_args.concat_samples,
            vec!["/cohort/b.roar".to_string(), "/cohort/c.roar".to_string()]
        );
    });
}

#[test]
fn generated_enum_validation_matches_clap_case_sensitivity() {
    Python::initialize();
    Python::attach(|py| {
        let class = config_module(py).getattr("LdPruneConfig").unwrap();
        let kwargs = PyDict::new(py);
        for (mode, accepted) in [("parallel", true), ("Parallel", false), ("PARALLEL", false)] {
            let parsed = LdPruneParser::try_parse_from([
                "ld-prune",
                "--genetic-data",
                "in.roar",
                "--output",
                "out",
                "--prune-mode",
                mode,
            ]);
            assert_eq!(parsed.is_ok(), accepted, "Clap: {mode}");

            kwargs.set_item("prune_mode", mode).unwrap();
            let config = class.call(("in.roar", "out"), Some(&kwargs));
            assert_eq!(config.is_ok(), accepted, "Python: {mode}");
            if accepted {
                let tokens: Vec<String> = config
                    .unwrap()
                    .call_method0("to_cli_tokens")
                    .unwrap()
                    .extract()
                    .unwrap();
                assert!(tokens
                    .windows(2)
                    .any(|pair| pair == ["--prune-mode", "parallel"]));
            } else {
                let error = config.unwrap_err();
                assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
                assert!(error.to_string().contains("prune_mode"));
            }
        }
    });
}

#[test]
fn sample_qc_named_sample_sets_round_trip_through_clap() {
    Python::initialize();
    Python::attach(|py| {
        let kwargs = PyDict::new(py);
        kwargs
            .set_item(
                "sample_set",
                BTreeMap::from([("EUR", "/eur=cohort.ids"), ("AFR", "/afr.ids")]),
            )
            .unwrap();
        let config: Py<SampleQcConfig> = config_module(py)
            .getattr("SampleQcConfig")
            .unwrap()
            .call(("in.roar", "out"), Some(&kwargs))
            .unwrap()
            .extract()
            .unwrap();
        let args = sample_qc_args_from_config(&config.borrow(py)).unwrap();
        let tokens = args.to_argv_tokens(None, Default::default()).unwrap();
        let parsed = SampleQcParser::try_parse_from(tokens).unwrap().args;
        let expected = ["AFR=/afr.ids", "EUR=/eur=cohort.ids"];
        assert_eq!(args.sample_set, expected);
        assert_eq!(parsed.sample_set, expected);
    });
}

#[test]
fn sample_qc_rejects_the_key_value_separator_in_sample_set_ids() {
    Python::initialize();
    Python::attach(|py| {
        let kwargs = PyDict::new(py);
        kwargs
            .set_item("sample_set", BTreeMap::from([("EUR=cohort", "/eur.ids")]))
            .unwrap();
        let error = config_module(py)
            .getattr("SampleQcConfig")
            .unwrap()
            .call(("in.roar", "out"), Some(&kwargs))
            .unwrap_err();
        assert!(error.is_instance_of::<pyo3::exceptions::PyValueError>(py));
        assert!(error.to_string().contains("sample_set"));
    });
}

#[test]
#[cfg(feature = "experimental")]
fn sample_non_default_values_match_clap_in_both_selection_modes() {
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);
        for mode in ["count", "fraction"] {
            let kwargs = PyDict::new(py);
            if mode == "count" {
                kwargs.set_item("count", 37usize).unwrap();
            } else {
                kwargs.set_item("fraction", 0.25).unwrap();
            }
            kwargs.set_item("seed", 42u64).unwrap();
            kwargs.set_item("description", "alignment sample").unwrap();
            kwargs.set_item("rows_per_batch", 123usize).unwrap();
            kwargs.set_item("batches_per_file", 3usize).unwrap();
            kwargs.set_item("genotype_compression", "snappy").unwrap();
            kwargs.set_item("write_mode", "overwrite").unwrap();
            kwargs.set_item("resource_profile", true).unwrap();
            kwargs.set_item("resource_profile_interval", 2.5).unwrap();
            kwargs
                .set_item("resource_profile_output_timeseries", "profile.parquet")
                .unwrap();
            kwargs.set_item("run_id", "sample-alignment").unwrap();
            let config: Py<SampleConfig> = module
                .getattr("SampleConfig")
                .unwrap()
                .call(("in.roar", "out.roar"), Some(&kwargs))
                .unwrap()
                .extract()
                .unwrap();
            let (selection_flag, selection_value) = if mode == "count" {
                ("--count", "37")
            } else {
                ("--fraction", "0.25")
            };
            let clap = SampleParser::try_parse_from([
                "sample",
                "--input",
                "in.roar",
                "--output",
                "out.roar",
                selection_flag,
                selection_value,
                "--seed",
                "42",
                "--description",
                "alignment sample",
                "--rows-per-batch",
                "123",
                "--batches-per-file",
                "3",
                "--genotype-compression",
                "snappy",
                "--write-mode",
                "overwrite",
                "--resource-profile",
                "--resource-profile-interval",
                "2.5",
                "--resource-profile-output-timeseries",
                "profile.parquet",
                "--run-id",
                "sample-alignment",
            ])
            .unwrap()
            .args;
            assert_eq!(
                sample_args_from_config(&config.borrow(py)).unwrap(),
                clap,
                "sample {mode} mode differs between Python config and clap"
            );
        }
    });
}
