#[test]
fn debug_fields_keeps_comma_containing_values_in_one_field() {
    #[derive(Debug)]
    #[allow(dead_code)]
    struct Example {
        names: Vec<&'static str>,
        enabled: bool,
    }

    assert_eq!(
        debug_fields(&Example {
            names: vec!["one", "two"],
            enabled: true,
        }),
        BTreeMap::from([
            ("names".to_string(), "[\"one\", \"two\"]".to_string()),
            ("enabled".to_string(), "true".to_string()),
        ]),
    );
}
#[test]
fn constructor_defaults_match_clap_defaults_for_every_config_args_pair() {
    Python::initialize();
    Python::attach(|py| {
        let module = config_module(py);
        macro_rules! config {
            ($class:literal, $ty:ty, [$($arg:expr),* $(,)?]) => {
                module.getattr($class).unwrap().call1(($($arg,)* )).unwrap().extract::<Py<$ty>>().unwrap()
            };
        }

        let gwas = config!(
            "GwasConfig",
            GwasConfig,
            ["genotypes.roar", "phenotypes.parquet", "out"]
        );
        assert_default_parity(
            "gwas",
            &gwas_args_from_config(&gwas.borrow(py)).unwrap(),
            &GwasParser::try_parse_from([
                "gwas",
                "--genetic-data",
                "genotypes.roar",
                "--phenotype-data",
                "phenotypes.parquet",
                "--output",
                "out",
            ])
            .unwrap()
            .args,
        );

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
        assert_default_parity(
            "wgr",
            &wgr_args_from_config(&wgr.borrow(py)).unwrap(),
            &WgrParser::try_parse_from([
                "wgr",
                "--genetic-data",
                "genotypes.roar",
                "--phenotype-data",
                "phenotypes.parquet",
                "--covariate-data",
                "covariates.parquet",
                "--output",
                "out",
                "--phenotypes",
                "trait",
            ])
            .unwrap()
            .args,
        );

        let meta = config!("MetaConfig", MetaConfig, ["gwas", "out"]);
        assert_default_parity(
            "meta",
            &meta_args_from_config(&meta.borrow(py)).unwrap(),
            &MetaParser::try_parse_from(["meta", "--gwas-output", "gwas", "--output", "out"])
                .unwrap()
                .args,
        );

        let pca = config!("PcaConfig", PcaConfig, ["genotypes.roar", "out"]);
        assert_default_parity(
            "pca",
            &pca_args_from_config(&pca.borrow(py)).unwrap(),
            &PcaParser::try_parse_from([
                "pca",
                "--genetic-data",
                "genotypes.roar",
                "--output",
                "out",
            ])
            .unwrap()
            .args,
        );

        let project = config!(
            "ProjectionConfig",
            ProjectionConfig,
            ["genotypes.roar", "loadings", "out"]
        );
        assert_default_parity(
            "project",
            &project_args_from_config(&project.borrow(py)).unwrap(),
            &ProjectParser::try_parse_from([
                "project",
                "--genetic-data",
                "genotypes.roar",
                "--loadings",
                "loadings",
                "--output",
                "out",
            ])
            .unwrap()
            .args,
        );

        let grm = config!("GrmConfig", GrmConfig, ["genotypes.roar", "out"]);
        assert_default_parity(
            "grm",
            &grm_args_from_config(&grm.borrow(py)).unwrap(),
            &GrmParser::try_parse_from([
                "grm",
                "--genetic-data",
                "genotypes.roar",
                "--output",
                "out",
            ])
            .unwrap()
            .args,
        );

        let king = config!("KingConfig", KingConfig, ["genotypes.roar", "out"]);
        assert_default_parity(
            "king",
            &king_args_from_config(&king.borrow(py)).unwrap(),
            &KingParser::try_parse_from([
                "king",
                "--genetic-data",
                "genotypes.roar",
                "--output",
                "out",
            ])
            .unwrap()
            .args,
        );

        let convert = config!("ConvertConfig", ConvertConfig, ["out.roar"]);
        assert_default_parity(
            "convert",
            &convert_args_from_config(&convert.borrow(py)).unwrap(),
            &ConvertParser::try_parse_from(["convert", "--output", "out.roar"])
                .unwrap()
                .args,
        );

        let variant_filter = config!(
            "VariantFilterConfig",
            VariantFilterConfig,
            ["in.roar", "out.roar"]
        );
        assert_default_parity(
            "variant-filter",
            &variant_filter_args_from_config(&variant_filter.borrow(py)).unwrap(),
            &VariantFilterParser::try_parse_from([
                "variant-filter",
                "--input",
                "in.roar",
                "--output",
                "out.roar",
            ])
            .unwrap()
            .args,
        );

        let variant_qc = config!("VariantQcConfig", VariantQcConfig, ["in.roar", "qc-out"]);
        assert_default_parity(
            "variant-qc",
            &variant_qc_args_from_config(&variant_qc.borrow(py)).unwrap(),
            &VariantQcParser::try_parse_from([
                "variant-qc",
                "--genetic-data",
                "in.roar",
                "--output",
                "qc-out",
            ])
            .unwrap()
            .args,
        );

        #[cfg(feature = "experimental")]
        let sample = config!("SampleConfig", SampleConfig, ["in.roar", "out.roar"]);
        #[cfg(feature = "experimental")]
        assert_default_parity(
            "sample",
            &sample_args_from_config(&sample.borrow(py)).unwrap(),
            &SampleParser::try_parse_from(["sample", "--input", "in.roar", "--output", "out.roar"])
                .unwrap()
                .args,
        );

        #[cfg(feature = "experimental")]
        let burden = config!(
            "BurdenConfig",
            BurdenConfig,
            ["in.roar", "burden", "out.roar"]
        );
        #[cfg(feature = "experimental")]
        assert_default_parity(
            "burden",
            &burden_args_from_config(&burden.borrow(py)).unwrap(),
            &BurdenParser::try_parse_from([
                "burden",
                "--input",
                "in.roar",
                "--burdens",
                "burden",
                "--output",
                "out.roar",
            ])
            .unwrap()
            .args,
        );

        let sample_qc = config!("SampleQcConfig", SampleQcConfig, ["in.roar", "out"]);
        assert!(
            sample_qc
                .bind(py)
                .getattr("sample_set")
                .unwrap()
                .is_none()
        );
        assert_default_parity(
            "sample-qc",
            &sample_qc_args_from_config(&sample_qc.borrow(py)).unwrap(),
            &SampleQcParser::try_parse_from([
                "sample-qc",
                "--genetic-data",
                "in.roar",
                "--output",
                "out",
            ])
            .unwrap()
            .args,
        );

        let ld_kwargs = PyDict::new(py);
        ld_kwargs.set_item("r2", 0.1).unwrap();
        let ld: Py<LdConfig> = module
            .getattr("LdConfig")
            .unwrap()
            .call(("genotypes.roar", "out"), Some(&ld_kwargs))
            .unwrap()
            .extract()
            .unwrap();
        assert_default_parity(
            "ld",
            &ld_args_from_config(&ld.borrow(py)).unwrap(),
            &LdParser::try_parse_from([
                "ld",
                "--genetic-data",
                "genotypes.roar",
                "--output",
                "out",
                "--r2",
                "0.1",
            ])
            .unwrap()
            .args,
        );

        let ld_prune = config!("LdPruneConfig", LdPruneConfig, ["genotypes.roar", "out"]);
        assert_default_parity(
            "ld-prune",
            &ld_prune_args_from_config(&ld_prune.borrow(py)).unwrap(),
            &LdPruneParser::try_parse_from([
                "ld-prune",
                "--genetic-data",
                "genotypes.roar",
                "--output",
                "out",
            ])
            .unwrap()
            .args,
        );

        let ld_clump_kwargs = PyDict::new(py);
        ld_clump_kwargs.set_item("gwas_results", "gwas").unwrap();
        let ld_clump: Py<LdClumpConfig> = module
            .getattr("LdClumpConfig")
            .unwrap()
            .call(("genotypes.roar", "out"), Some(&ld_clump_kwargs))
            .unwrap()
            .extract()
            .unwrap();
        assert_default_parity(
            "ld-clump",
            &ld_clump_args_from_config(&ld_clump.borrow(py)).unwrap(),
            &LdClumpParser::try_parse_from([
                "ld-clump",
                "--genetic-data",
                "genotypes.roar",
                "--output",
                "out",
                "--gwas-results",
                "gwas",
            ])
            .unwrap()
            .args,
        );

        let pheno = config!(
            "PhenoAssocConfig",
            PhenoAssocConfig,
            ["predictors.parquet", "responses.parquet", "out"]
        );
        assert_default_parity(
            "pheno-assoc",
            &pheno_assoc_args_from_config(&pheno.borrow(py)).unwrap(),
            &PhenoAssocParser::try_parse_from([
                "pheno-assoc",
                "--predictor-data",
                "predictors.parquet",
                "--response-data",
                "responses.parquet",
                "--output",
                "out",
            ])
            .unwrap()
            .args,
        );

        #[cfg(feature = "experimental")]
        {
            let mr = config!("MrConfig", MrConfig, ["gwas", "out"]);
            assert_default_parity(
                "mr",
                &mr_args_from_config(&mr.borrow(py)).unwrap(),
                &MrParser::try_parse_from(["mr", "--gwas-results", "gwas", "--output", "out"])
                    .unwrap()
                    .args,
            );
            let gwas_filter = config!(
                "GwasFilterConfig",
                GwasFilterConfig,
                ["gwas", "out", 1e-5_f64]
            );
            assert_default_parity(
                "gwas-filter",
                &gwas_filter_args_from_config(&gwas_filter.borrow(py)).unwrap(),
                &GwasFilterParser::try_parse_from([
                    "gwas-filter",
                    "--gwas-results",
                    "gwas",
                    "--output",
                    "out",
                    "--p-threshold",
                    "1e-5",
                ])
                .unwrap()
                .args,
            );
            let hail_filter: Py<HailFilterConfig> = module
                .getattr("HailFilterConfig")
                .unwrap()
                .call1(("tables", "out", 1e-5_f64))
                .unwrap()
                .extract()
                .unwrap();
            assert_default_parity(
                "hail-filter",
                &hail_filter_args_from_config(&hail_filter.borrow(py)).unwrap(),
                &HailFilterParser::try_parse_from([
                    "hail-filter",
                    "--hail-tables",
                    "tables",
                    "--output",
                    "out",
                    "--p-threshold",
                    "1e-5",
                ])
                .unwrap()
                .args,
            );
            let finemap = config!(
                "FinemapSusiexConfig",
                FinemapSusiexConfig,
                ["gwas", "ldl", "cohort.roar", "out"]
            );
            assert_default_parity(
                "finemap-susiex",
                &finemap_susiex_args_from_config(&finemap.borrow(py)).unwrap(),
                &FinemapSusiexParser::try_parse_from([
                    "finemap-susiex",
                    "--gwas-output",
                    "gwas",
                    "--phenotype",
                    "ldl",
                    "--genetic-data",
                    "cohort.roar",
                    "--output",
                    "out",
                ])
                .unwrap()
                .args,
            );
            let multicombo = config!(
                "MulticomboConfig",
                MulticomboConfig,
                ["in.roar", "combos.jsonl", "out.roar"]
            );
            assert_default_parity(
                "multicombo",
                &multicombo_args_from_config(&multicombo.borrow(py)).unwrap(),
                &MulticomboParser::try_parse_from([
                    "multicombo",
                    "--input",
                    "in.roar",
                    "--combos",
                    "combos.jsonl",
                    "--output",
                    "out.roar",
                ])
                .unwrap()
                .args,
            );
        }
    });
}
