/// Replace the fixture's phenotype table with one binary column `bt`.
/// `pop1` is `S0..S29` and `pop2` is `S30..S59`.
fn write_binary_phenotype(config: &GwasConfig, is_case: impl Fn(u32) -> bool) {
    use polars::prelude::*;
    let ids: Vec<String> = (0..60).map(|i| format!("S{i}")).collect();
    let bt: Vec<f64> = (0..60).map(|i| f64::from(u8::from(is_case(i)))).collect();
    let mut frame = df!(
        super::defaults::GWAS_SAMPLE_ID_COLUMN => ids,
        "bt" => bt,
    )
    .unwrap();
    let path = Path::new(&config.phenotype_data_path).join("phenotypes.parquet");
    let mut file = std::fs::File::create(path).unwrap();
    ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
}

/// `(sample_set_id, kind, example_detail)` of every failure record.
fn failures(json: &serde_json::Value) -> Vec<(String, String, Option<String>)> {
    json["analysis_specific"]["error_summary"]["failures"]
        .as_array()
        .unwrap()
        .iter()
        .map(|record| {
            (
                record["work_unit"]["sample_set_id"]
                    .as_str()
                    .unwrap()
                    .to_string(),
                record["kind"].as_str().unwrap().to_string(),
                record["example_detail"].as_str().map(str::to_string),
            )
        })
        .collect()
}

fn written_sample_sets(config: &GwasConfig) -> Vec<String> {
    partition_row_counts(Path::new(&config.output_path))
        .keys()
        .map(|path| {
            path.components()
                .next()
                .unwrap()
                .as_os_str()
                .to_string_lossy()
                .into_owned()
        })
        .collect()
}

/// Under `Always`, a pair with no cases must not reach the null fit, any
/// block, or a Fisher-only partition.
#[test]
fn a_sample_set_without_cases_is_declined_before_any_fit_or_block() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    config.fe_score_row_mode = crate::FeScoreRowMode::Always;
    write_binary_phenotype(&config, |i| i < 30 && i % 3 == 0);
    pin(&mut config, "gwas-no-cases");
    execute_gwas_analysis(config.clone()).expect("run succeeds");

    assert_eq!(written_sample_sets(&config), ["sample_set_id=pop1"]);
    let json = read_json(&gwas_sidecar(&config, "gwas-no-cases"));
    assert_eq!(json["status"], "completed_with_failures");
    assert_eq!(
        failures(&json),
        [
            (
                "pop2".to_string(),
                "degenerate_null_model".to_string(),
                Some(
                    "Degenerate null model: no cases among 30 analyzed samples \
                     (n_cases=0, n_controls=30)"
                        .to_string()
                ),
            ),
            ("pop2".to_string(), "no_results_emitted".to_string(), None),
        ]
    );
    assert!(
        json["analysis_specific"]["error_summary"]
            .get("exceptions")
            .is_none(),
        "no Fisher-only rows for the declined pair"
    );
}

#[test]
fn a_sample_set_without_controls_is_declined() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    write_binary_phenotype(&config, |i| i >= 30 || i % 3 == 0);
    pin(&mut config, "gwas-no-controls");
    execute_gwas_analysis(config.clone()).expect("run succeeds");

    assert_eq!(written_sample_sets(&config), ["sample_set_id=pop1"]);
    let json = read_json(&gwas_sidecar(&config, "gwas-no-controls"));
    let degenerate: Vec<_> = failures(&json)
        .into_iter()
        .filter(|(_, kind, _)| kind == "degenerate_null_model")
        .collect();
    assert_eq!(
        degenerate,
        [(
            "pop2".to_string(),
            "degenerate_null_model".to_string(),
            Some(
                "Degenerate null model: no controls among 30 analyzed samples \
                 (n_cases=30, n_controls=0)"
                    .to_string()
            ),
        )]
    );
}

/// One phenotype per pass. `bt_none_in_pop2` has no pop2 cases and is
/// declined for pop2 in its own pass; `bt_both` has cases in both sample
/// sets. A decline must not outlive its pass: every other pair writes its
/// partition, and the decline is recorded once.
#[test]
fn a_decline_in_one_phenotype_pass_does_not_leak_into_another() {
    use polars::prelude::*;
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    let ids: Vec<String> = (0..60).map(|i| format!("S{i}")).collect();
    let column = |is_case: &dyn Fn(u32) -> bool| -> Vec<f64> {
        (0..60).map(|i| f64::from(u8::from(is_case(i)))).collect()
    };
    let mut frame = df!(
        super::defaults::GWAS_SAMPLE_ID_COLUMN => ids,
        "bt_none_in_pop2" => column(&|i| i < 30 && i % 3 == 0),
        "bt_both" => column(&|i| i % 3 == 0),
    )
    .unwrap();
    let path = Path::new(&config.phenotype_data_path).join("phenotypes.parquet");
    ParquetWriter::new(&mut std::fs::File::create(path).unwrap())
        .finish(&mut frame)
        .unwrap();
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
    pin(&mut config, "gwas-decline-per-pass");
    execute_gwas_analysis(config.clone()).expect("run succeeds");

    let partitions: Vec<String> = partition_row_counts(Path::new(&config.output_path))
        .keys()
        .map(|path| {
            path.components()
                .take(2)
                .map(|c| c.as_os_str().to_string_lossy().into_owned())
                .collect::<Vec<_>>()
                .join("/")
        })
        .collect();
    assert_eq!(
        partitions,
        [
            "sample_set_id=pop1/phenotype_id=bt_both",
            "sample_set_id=pop1/phenotype_id=bt_none_in_pop2",
            "sample_set_id=pop2/phenotype_id=bt_both",
        ]
    );
    let json = read_json(&gwas_sidecar(&config, "gwas-decline-per-pass"));
    let degenerate: Vec<String> = json["analysis_specific"]["error_summary"]["failures"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|record| record["kind"] == "degenerate_null_model")
        .map(|record| {
            format!(
                "{}/{}",
                record["work_unit"]["sample_set_id"].as_str().unwrap(),
                record["work_unit"]["phenotype_id"].as_str().unwrap()
            )
        })
        .collect();
    assert_eq!(degenerate, ["pop2/bt_none_in_pop2"]);
}

/// A binary run whose pop2 covariate sits near 8 for its cases and one
/// control and near 0 for every other control, so pop2's null fit
/// converges with almost every weight collapsed.
fn degenerate_pop2_config(dir: &Path, run_id: &str) -> GwasConfig {
    use polars::prelude::*;
    let mut config = runnable_gwas_config(dir);
    let pop2_case = |i: u32| i >= 30 && i % 6 == 0;
    write_binary_phenotype(&config, |i| (i < 30 && i % 3 == 0) || pop2_case(i));
    let ids: Vec<String> = (0..60).map(|i| format!("S{i}")).collect();
    let x: Vec<f64> = (0..60u32)
        .map(|i| {
            let noise = f64::from((i * 7) % 5) * 0.05;
            match i {
                0..30 => f64::from(i % 4),
                _ if pop2_case(i) || i == 31 => 8.0 + noise,
                _ => noise,
            }
        })
        .collect();
    let mut frame = df!(
        super::defaults::GWAS_SAMPLE_ID_COLUMN => ids,
        "x" => x,
    )
    .unwrap();
    let covariates = dir.join("covariates.parquet");
    ParquetWriter::new(&mut std::fs::File::create(&covariates).unwrap())
        .finish(&mut frame)
        .unwrap();
    config.covariate_data_path = Some(covariates.to_string_lossy().into_owned());
    config.covariate_list = Some(vec!["x".to_string()]);
    pin(&mut config, run_id);
    config
}

/// pop2's failure records: `(kind, example_detail)`.
fn pop2_failures(config: &GwasConfig, run_id: &str) -> Vec<(String, Option<String>)> {
    failures(&read_json(&gwas_sidecar(config, run_id)))
        .into_iter()
        .filter(|(sample_set, _, _)| sample_set == "pop2")
        .map(|(_, kind, detail)| (kind, detail))
        .collect()
}

fn assert_degenerate_detail(detail: Option<&str>) {
    assert!(
        detail.is_some_and(|d| d.starts_with("Degenerate null model: information_ratio=")),
        "{detail:?}"
    );
}

/// Without Fisher rows requested, a degenerate fit has nothing usable to
/// write: the pair is recorded and skipped.
#[test]
fn a_degenerate_null_fit_writes_no_rows_without_fisher() {
    let temp = tempfile::tempdir().unwrap();
    let config = degenerate_pop2_config(temp.path(), "gwas-degenerate-fit");
    execute_gwas_analysis(config.clone()).expect("run succeeds");

    assert_eq!(written_sample_sets(&config), ["sample_set_id=pop1"]);
    let pop2 = pop2_failures(&config, "gwas-degenerate-fit");
    assert_eq!(pop2.len(), 2, "{pop2:?}");
    assert_eq!(pop2[0].0, "degenerate_null_model");
    assert_degenerate_detail(pop2[0].1.as_deref());
    assert_eq!(pop2[1].0, "no_results_emitted");
}

/// Consistent test type with a degenerate pop2: pop2 has no Firth-ready
/// null model, so it neither triggers nor is targeted, and no row of either
/// sample set is replaced by a Firth reprocess failure.
#[test]
fn consistent_test_type_leaves_a_degenerate_sample_set_alone() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = degenerate_pop2_config(temp.path(), "gwas-degenerate-consistent");
    config.consistent_test_type_across_sample_sets = true;
    execute_gwas_analysis(config.clone()).expect("run succeeds");

    assert_eq!(written_sample_sets(&config), ["sample_set_id=pop1"]);
    let json = read_json(&gwas_sidecar(&config, "gwas-degenerate-consistent"));
    let exceptions = &json["analysis_specific"]["error_summary"]["totals"]["exceptions_per_kind"];
    assert!(exceptions.get("firth_reprocess").is_none(), "{exceptions}");
    let pop2 = pop2_failures(&config, "gwas-degenerate-consistent");
    assert_eq!(pop2[0].0, "degenerate_null_model", "{pop2:?}");
}

/// With Fisher rows requested, pop2 keeps its Fisher p-values, tagged so
/// nothing ranks them as associations: a null headline, `fe_p_value` set,
/// and no score test.
#[test]
fn a_degenerate_null_fit_keeps_tagged_fisher_rows_under_always() {
    use arrow::array::{Array, Float64Array, StringArray};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
    let temp = tempfile::tempdir().unwrap();
    let mut config = degenerate_pop2_config(temp.path(), "gwas-degenerate-fisher");
    config.fe_score_row_mode = crate::FeScoreRowMode::Always;
    execute_gwas_analysis(config.clone()).expect("run succeeds");

    assert_eq!(
        written_sample_sets(&config),
        ["sample_set_id=pop1", "sample_set_id=pop2"]
    );
    let pop2_rows: Vec<_> = parquet_files(Path::new(&config.output_path))
        .into_iter()
        .filter(|(path, _)| path.to_string_lossy().contains("sample_set_id=pop2"))
        .flat_map(|(_, bytes)| {
            ParquetRecordBatchReaderBuilder::try_new(bytes::Bytes::from(bytes))
                .unwrap()
                .build()
                .unwrap()
                .map(Result::unwrap)
                .collect::<Vec<_>>()
        })
        .collect();
    let n_pop2_rows: usize = pop2_rows.iter().map(|batch| batch.num_rows()).sum();
    assert!(n_pop2_rows > 0);
    for batch in &pop2_rows {
        let column = |name: &str| batch.column_by_name(name).unwrap().clone();
        let p_value = column("p_value");
        let fe_p_value = column("fe_p_value");
        let fe_p_value = fe_p_value.as_any().downcast_ref::<Float64Array>().unwrap();
        let error_kind = column("error_kind");
        let error_kind = error_kind.as_any().downcast_ref::<StringArray>().unwrap();
        let regression_type = column("regression_type");
        let regression_type = regression_type
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        for row in 0..batch.num_rows() {
            assert!(p_value.is_null(row));
            assert!(fe_p_value.value(row).is_finite());
            assert_eq!(
                error_kind.value(row),
                "fisher_fallback_degenerate_null_model"
            );
            assert_eq!(regression_type.value(row), "FisherExact");
        }
    }
    let pop2 = pop2_failures(&config, "gwas-degenerate-fisher");
    assert_eq!(pop2.len(), 1, "{pop2:?}");
    assert_eq!(pop2[0].0, "degenerate_null_model");
    assert_degenerate_detail(pop2[0].1.as_deref());

    let json = read_json(&gwas_sidecar(&config, "gwas-degenerate-fisher"));
    let exception_rows: u64 = json["analysis_specific"]["error_summary"]["exceptions"]
        .as_array()
        .unwrap()
        .iter()
        .filter(|record| {
            record["work_unit"]["sample_set_id"] == "pop2"
                && record["kind"] == "fisher_fallback_degenerate_null_model"
        })
        .map(|record| record["n_rows"].as_u64().unwrap())
        .sum();
    assert_eq!(exception_rows, n_pop2_rows as u64);
}

#[test]
fn created_at_is_the_start_time_and_duration_is_the_sessions() {
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    pin(&mut config, "gwas-timing");
    let before = chrono::Utc::now();
    execute_gwas_analysis(config.clone()).expect("run succeeds");
    let after = chrono::Utc::now();

    let json = read_json(&gwas_sidecar(&config, "gwas-timing"));
    assert_eq!(json["status"], "ok");
    let created_at = chrono::DateTime::parse_from_rfc3339(json["created_at"].as_str().unwrap())
        .unwrap()
        .with_timezone(&chrono::Utc);
    let duration = json["duration_seconds"].as_f64().unwrap();
    let elapsed = (after - before).as_seconds_f64();
    assert!(
        created_at >= before,
        "{created_at} precedes the call at {before}"
    );
    assert!(
        duration > 0.0 && duration <= elapsed,
        "{duration} vs {elapsed}"
    );
    let finished = created_at + chrono::Duration::microseconds((duration * 1e6) as i64);
    assert!(
        finished <= after + chrono::Duration::milliseconds(1),
        "created_at + duration ({finished}) must not pass the end of the call ({after})"
    );
}

/// An omitted covariate list uses every non-id column, and the sidecar
/// records that resolved list rather than the requested flag.
#[test]
fn omitted_covariates_are_recorded_as_every_non_id_column() {
    use polars::prelude::*;
    let temp = tempfile::tempdir().unwrap();
    let mut config = runnable_gwas_config(temp.path());
    let ids: Vec<String> = (0..60).map(|i| format!("S{i}")).collect();
    let mut frame = df!(
        super::defaults::GWAS_SAMPLE_ID_COLUMN => ids,
        "PC1" => (0..60).map(|i| f64::from(i % 3) * 0.1).collect::<Vec<_>>(),
        "BMI" => (0..60).map(|i| 20.0 + f64::from(i % 5)).collect::<Vec<_>>(),
    )
    .unwrap();
    let covariates = temp.path().join("wide_covariates.parquet");
    ParquetWriter::new(&mut std::fs::File::create(&covariates).unwrap())
        .finish(&mut frame)
        .unwrap();
    config.covariate_data_path = Some(covariates.to_string_lossy().into_owned());
    config.covariate_list = None;
    pin(&mut config, "gwas-all-covariates");

    execute_gwas_analysis(config.clone()).expect("run succeeds");

    let json = read_json(&gwas_sidecar(&config, "gwas-all-covariates"));
    assert_eq!(
        json["analysis_specific"]["parameters"]["covariate_list"],
        serde_json::json!(["PC1", "BMI"])
    );
    let resolved = json["parameter_resolution"]
        .as_array()
        .unwrap()
        .iter()
        .find(|entry| entry["name"] == "covariate_list")
        .expect("covariate_list entry");
    assert_eq!(resolved["value"], serde_json::json!(["PC1", "BMI"]));
    assert_eq!(resolved["origin"], "default");
}
