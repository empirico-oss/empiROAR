//! An imputed BGEN hard-called by `--hard-calls dosage`, against plink2's own
//! hard-call GWAS of the same file.
//!
//! Reads the checked-in fixtures under
//! `tests/fixtures/imputed_hard_call_oracle/` (see
//! `tests/gwas_field_oracle/README.md`, "Imputed BGEN"). plink2 imported
//! `cohort.bgen` with `--hard-call-threshold 0.1` and `erase-dosage`, so each
//! of its calls is the whole genotype nearest the dosage when it is within 0.1,
//! which is `--hard-calls dosage` at its default distance. Does not invoke
//! plink2.
//!
//! Three things are compared per site and phenotype:
//!
//! * the called sample count (`OBS_CT`) and the called ALT total
//!   (`A1_FREQ * 2 * OBS_CT`), exactly, in the stored calls and in the GWAS
//!   rows empiroar writes, with the tested allele;
//! * plink2's `BETA` and `SE`, refitted from the dataset's stored calls with
//!   plink2's drop-missing least squares. empiroar's GWAS mean-imputes a missing
//!   genotype instead, so its own beta is a different estimator and is not
//!   compared. A refit that matches to print precision needs every called sample
//!   to carry plink2's call, not just the same counts;
//! * `metadata.json` records the rule.

use std::collections::HashMap;
use std::path::{Path, PathBuf};

use arrow::array::{Array, Float32Array, StringArray, UInt32Array};
use arrow::record_batch::RecordBatch;
use empiroar_convert::run::{ConvertConfig, ConvertInputFormat, ConvertOutputFormat};
use empiroar_convert::{run_convert, BgenIngestSettings};
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_core::hard_call_rule::{HardCallChoice, HardCallRuleName};
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_gwas::results_repo::{gwas_results_schema, ArrowResultRecord};
use empiroar_gwas::run::{execute_gwas_analysis, GwasConfig};
use empiroar_gwas::vectorized_batch_processor::FeScoreRowMode;
use empiroar_gwas::{AssociationResult, GwasOutputSchema, PhenotypePlan};
use empiroar_runtime::run_metadata::RunAnnotations;
use empiroar_storage::WriteMode;
use polars::prelude::{df, ParquetWriter};
use serde_json::{json, Value};
use tempfile::TempDir;

const PHENOTYPES: [&str; 5] = ["q1", "q2", "q3", "q4", "q5"];
/// Both are printed to six significant digits.
const PRINT_REL: f64 = 1e-4;

fn fixture_dir() -> PathBuf {
    PathBuf::from(env!("CARGO_MANIFEST_DIR")).join("tests/fixtures/imputed_hard_call_oracle")
}

fn expected() -> Value {
    let path = fixture_dir().join("expected_hard_call_glm.json");
    let text = std::fs::read_to_string(&path)
        .unwrap_or_else(|err| panic!("checked-in oracle missing at {}: {err}", path.display()));
    serde_json::from_str(&text).expect("expected_hard_call_glm.json parses")
}

/// `--from bgen --hard-calls dosage`, the threshold left to its default.
fn dosage_rule() -> HardCallChoice {
    HardCallChoice::from_parts(HardCallRuleName::Dosage, None, None).unwrap()
}

/// `--from bgen` of `input` under `hard_calls`.
fn convert(input: &Path, hard_calls: HardCallChoice, output: &Path, working: &Path) {
    run_convert(ConvertConfig {
        input_path: None,
        concat_samples: Vec::new(),
        concat_outer: false,
        bed_path: None,
        bim_path: None,
        fam_path: None,
        bed_glob: None,
        from: ConvertInputFormat::Bgen,
        to: ConvertOutputFormat::Roar,
        output_path: output.to_string_lossy().into_owned(),
        chromosomes: None,
        num_threads: 2,
        rows_per_batch: 1000,
        batches_per_file: 10,
        genotype_compression: GenotypeColumnCompression::default(),
        description: String::new(),
        write_mode: WriteMode::ErrorIfExists,
        backup_metadata: false,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        exclude_sample_set_file: None,
        working_dir: working.to_string_lossy().into_owned(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        layout_optimization: empiroar_convert::optimize_layout::LayoutOptimization::Disabled,
        reference_path: None,
        reference_unaligned_variants: Default::default(),
        bim_ref_allele: Default::default(),
        ref_from_id: false,
        embed_variant_qc: false,
        embed_variant_qc_hwe: false,
        hard_calls: Some(hard_calls),
        vcf: Default::default(),
        bgen: BgenIngestSettings {
            input: Some(input.to_string_lossy().into_owned()),
            sidecar: empiroar_genotype_io::sidecar::SidecarPolicy::Off,
            ..Default::default()
        },
        bgen_export: Default::default(),
        pgen: Default::default(),
        trees: Default::default(),
    })
    .unwrap_or_else(|err| panic!("convert --from bgen under {hard_calls:?}: {err}"));
}

/// Each variant's ALT count per sample, `None` where the call is missing.
fn stored_calls(roar: &Path) -> (Vec<String>, HashMap<String, Vec<Option<u8>>>) {
    let repo = ParquetGenotypeRepository::new(roar.to_str().unwrap()).expect("open the dataset");
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    let n = repo.metadata.total_sample_count;
    let mut calls = HashMap::new();
    for chunk in repo.stream_variants(64, None).expect("stream") {
        for genotype in chunk.expect("decode") {
            let decoded = coding
                .into_alt_coded_for_analysis(genotype, n as u32)
                .expect("ALT-coded")
                .genotype()
                .clone();
            let mut row = vec![Some(0u8); n];
            for sample in decoded.hets.iter() {
                row[sample as usize] = Some(1);
            }
            for sample in decoded.encoded_homs.iter() {
                row[sample as usize] = Some(2);
            }
            for sample in decoded.missings.iter() {
                row[sample as usize] = None;
            }
            calls.insert(decoded.variant_id.clone(), row);
        }
    }
    (repo.metadata.sample_ids.clone(), calls)
}

/// `y ~ 1 + g` over the called samples: plink2's `--glm` with no covariates.
/// `None` when every called sample carries the same genotype.
fn drop_missing_fit(calls: &[Option<u8>], phenotype: &[f64]) -> Option<(f64, f64)> {
    let pairs: Vec<(f64, f64)> = calls
        .iter()
        .zip(phenotype)
        .filter_map(|(call, y)| call.map(|g| (f64::from(g), *y)))
        .collect();
    let n = pairs.len() as f64;
    let g_mean = pairs.iter().map(|(g, _)| g).sum::<f64>() / n;
    let y_mean = pairs.iter().map(|(_, y)| y).sum::<f64>() / n;
    let sxx: f64 = pairs.iter().map(|(g, _)| (g - g_mean).powi(2)).sum();
    if sxx == 0.0 {
        return None;
    }
    let sxy: f64 = pairs.iter().map(|(g, y)| (g - g_mean) * (y - y_mean)).sum();
    let beta = sxy / sxx;
    let rss: f64 = pairs
        .iter()
        .map(|(g, y)| (y - y_mean - beta * (g - g_mean)).powi(2))
        .sum();
    Some((beta, (rss / (n - 2.0) / sxx).sqrt()))
}

fn write_phenotypes(path: &Path, expected: &Value) {
    let ids: Vec<String> =
        serde_json::from_value(expected["phenotypes"]["sample_ids"].clone()).expect("sample ids");
    let column = |name: &str| -> Vec<f64> {
        serde_json::from_value(expected["phenotypes"]["quantitative"][name].clone())
            .expect("phenotype values")
    };
    let mut frame = df! {
        "person_id" => ids,
        "q1" => column("q1"),
        "q2" => column("q2"),
        "q3" => column("q3"),
        "q4" => column("q4"),
        "q5" => column("q5"),
    }
    .expect("phenotype frame");
    ParquetWriter::new(std::fs::File::create(path).expect("phenotype file"))
        .finish(&mut frame)
        .expect("phenotype parquet");
}

fn gwas_config(roar: &Path, pheno: &Path, work: &Path) -> GwasConfig {
    GwasConfig {
        genetic_data_path: roar.to_str().unwrap().to_string(),
        phenotype_data_path: pheno.to_str().unwrap().to_string(),
        covariate_data_path: None,
        output_path: work.join("gwas").to_str().unwrap().to_string(),
        num_threads: 1,
        phenotype_plan: PhenotypePlan::from_requested(Some(
            PHENOTYPES.iter().map(|name| name.to_string()).collect(),
        )),
        block_size: 64,
        phenotype_slicing: empiroar_gwas::run::PhenotypeSlicing::OnePass,
        variant_list: None,
        variant_list_sources: Vec::new(),
        loco_root_config: empiroar_gwas::loco_offset_repo::LocoRootConfig::default(),
        firth_threshold: 0.0,
        firth_sparse_mac_threshold: 50,
        sample_set_config_file: None,
        cli_sample_sets: Vec::new(),
        min_cell_count_threshold: 25,
        chromosomes: vec!["chr1".to_string()],
        regional_analyses: Vec::new(),
        covariate_list: None,
        trait_type: Some("quantitative".to_string()),
        write_mode: WriteMode::Overwrite,
        annotations: RunAnnotations::default(),
        working_dir: work.join("staging").to_str().unwrap().to_string(),
        consistent_test_type_across_sample_sets: false,
        consistent_test_type_mcc_threshold: 5,
        consistent_test_type_mac_threshold: 100,
        consistent_test_type_p_threshold: 0.0,
        consistent_test_type_trigger_mcc: 25,
        fe_score_row_mode: FeScoreRowMode::Off,
        binary_correction: empiroar_gwas::binary_correction::BinaryCorrection::None,
        covariate_preflight_auto_remediate: false,
        allow_missing_covariates: false,
        allow_missing_loco_offsets: false,
        spa_pthresh: 0.0,
        spa_z_threshold: 0.0,
        fet_max_mac: 100,
        fet_max_emcc: 3.0,
        min_effective_mac_filter: None,
        max_effective_mac_filter: None,
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        sample_id_column: "person_id".to_string(),
        variant_qc_cli_policy: empiroar_gwas::run::VariantQcCliPolicy::default(),
        num_compaction_workers: None,
        meta_output_dir: None,
        meta_method: String::new(),
        meta_min_cohorts: 0,
        meta_min_cohort_mcc: 5,
        meta_cohort_admission: empiroar_gwas::meta::CohortAdmission::new(0, 100),
        meta_regression_types: empiroar_gwas::meta::RegressionAllowlist::DEFAULT,
        meta_require_all_cohorts: false,
        meta_compaction_workers: 1,
        conditioning_covariates: Vec::new(),
        return_results_in_memory: true,
        output_schema: GwasOutputSchema::all(),
        prefetch_depth: 0,
        prefetch_read_concurrency: 0,
        case_count_gate: empiroar_core::phenotype::CaseCountGate::off(),
        quantitative_sample_floor: empiroar_core::phenotype::QuantitativeSampleFloor::default_floor(
        ),
        common_carrier_threshold: 1000,
    }
}

/// One written GWAS row: `(effect allele, n_samples, n_gt_missing, aaf)`.
type Written = (Option<String>, u32, u32, Option<f32>);

fn written_rows(rows: &[AssociationResult]) -> HashMap<(String, String), Written> {
    let batch: RecordBatch = AssociationResult::populate_record_batch(rows, &gwas_results_schema())
        .expect("materialize the written columns");
    let column = |name: &str| {
        batch
            .column_by_name(name)
            .unwrap_or_else(|| panic!("missing column {name}"))
            .clone()
    };
    let strings = |name: &str| {
        let array = column(name);
        let array = array.as_any().downcast_ref::<StringArray>().unwrap();
        (0..array.len())
            .map(|i| (!array.is_null(i)).then(|| array.value(i).to_string()))
            .collect::<Vec<_>>()
    };
    let counts = |name: &str| {
        let array = column(name);
        array
            .as_any()
            .downcast_ref::<UInt32Array>()
            .unwrap()
            .values()
            .to_vec()
    };
    let aaf = column("aaf");
    let aaf = aaf.as_any().downcast_ref::<Float32Array>().unwrap();
    let ids = strings("genetic_entity_id");
    let phenotypes = strings("phenotype_id");
    let effect = strings("effect_allele");
    let n = counts("n_samples");
    let missing = counts("n_gt_missing");
    (0..batch.num_rows())
        .map(|i| {
            (
                (ids[i].clone().unwrap(), phenotypes[i].clone().unwrap()),
                (
                    effect[i].clone(),
                    n[i],
                    missing[i],
                    (!aaf.is_null(i)).then(|| aaf.value(i)),
                ),
            )
        })
        .collect()
}

fn rel(left: f64, right: f64) -> f64 {
    (left - right).abs() / left.abs().max(right.abs()).max(1e-12)
}

#[test]
fn dosage_hard_calls_reproduce_the_hard_call_gwas_of_the_same_bgen() {
    let expected = expected();
    let contract = &expected["contract"];
    assert_eq!(contract["hard_call_max_dosage_distance"], json!(0.1));
    assert_eq!(contract["tested_allele"], "ALT");
    let n_samples = contract["n_samples"].as_u64().unwrap() as u32;

    let dir = TempDir::new().unwrap();
    let roar = dir.path().join("cohort.roar");
    convert(
        &fixture_dir().join("cohort.bgen"),
        dosage_rule(),
        &roar,
        &dir.path().join("work"),
    );

    let metadata: Value =
        serde_json::from_slice(&std::fs::read(roar.join("metadata.json")).unwrap()).unwrap();
    assert_eq!(
        metadata["hard_calls"],
        json!({"rule": "dosage", "max_dosage_distance": 0.1, "field": "probabilities"})
    );

    let (sample_ids, calls) = stored_calls(&roar);
    assert_eq!(json!(sample_ids), expected["phenotypes"]["sample_ids"]);

    let pheno = dir.path().join("phenotypes.parquet");
    write_phenotypes(&pheno, &expected);
    let rows = execute_gwas_analysis(gwas_config(&roar, &pheno, dir.path()))
        .expect("gwas")
        .expect("in-memory rows");
    let written = written_rows(&rows);

    let sites = expected["sites"].as_array().unwrap();
    assert_eq!(sites.len(), 100);
    let mut refitted = 0usize;
    let mut constant = 0usize;
    for site in sites {
        let id = site["variant_id"].as_str().unwrap();
        let site_calls = &calls[id];
        for phenotype in PHENOTYPES {
            let plink = &site["plink"][phenotype];
            let label = format!("{id} {phenotype}");
            let obs_ct = plink["obs_ct"].as_u64().unwrap() as u32;
            let alt_total = (plink["a1_freq"].as_f64().unwrap() * 2.0 * f64::from(obs_ct)).round();

            let stored_n = site_calls.iter().flatten().count() as u32;
            let stored_alt: u32 = site_calls.iter().flatten().map(|&g| u32::from(g)).sum();
            assert_eq!(stored_n, obs_ct, "{label}: stored calls");
            assert_eq!(
                f64::from(stored_alt),
                alt_total,
                "{label}: stored ALT copies"
            );

            // A site with no ALT among its calls is not tested by either tool.
            match written.get(&(id.to_string(), phenotype.to_string())) {
                Some((effect, n, n_missing, aaf)) => {
                    assert_eq!(effect.as_deref(), plink["a1"].as_str(), "{label}");
                    assert_eq!(*n, obs_ct, "{label}: called samples");
                    assert_eq!(n + n_missing, n_samples, "{label}");
                    let written_alt = (f64::from(aaf.expect("aaf")) * 2.0 * f64::from(*n)).round();
                    assert_eq!(written_alt, alt_total, "{label}: called ALT copies");
                }
                None => assert_eq!(stored_alt, 0, "{label}: no GWAS row"),
            }

            let values: Vec<f64> =
                serde_json::from_value(expected["phenotypes"]["quantitative"][phenotype].clone())
                    .unwrap();
            let fit = drop_missing_fit(site_calls, &values);
            match (fit, plink["quantitative_glm"]["beta"].as_f64()) {
                (Some((beta, se)), Some(plink_beta)) => {
                    let plink_se = plink["quantitative_glm"]["se"].as_f64().unwrap();
                    assert!(
                        rel(beta, plink_beta) < PRINT_REL && rel(se, plink_se) < PRINT_REL,
                        "{label}: refit beta {beta} se {se} vs plink2 {plink_beta} {plink_se}"
                    );
                    refitted += 1;
                }
                (None, None) => {
                    assert_eq!(plink["err"], "CONST_OMITTED_ALLELE", "{label}");
                    constant += 1;
                }
                (fit, beta) => panic!("{label}: refit {fit:?} but plink2 beta {beta:?}"),
            }
        }
    }
    assert_eq!((refitted, constant), (495, 5));
}

/// One biallelic variant, layout 2, uncompressed, 16-bit, embedded sample
/// identifiers, from hundredths of `(hom-ref, het, hom-alt)` per sample.
fn write_bgen(path: &Path, hundredths: &[(u32, u32, u32)]) {
    let n = hundredths.len() as u32;
    let ids: Vec<String> = (0..n).map(|i| format!("D{i}")).collect();
    let mut body = n.to_le_bytes().to_vec();
    for id in &ids {
        body.extend((id.len() as u16).to_le_bytes());
        body.extend(id.as_bytes());
    }
    let mut sample_block = (4 + body.len() as u32).to_le_bytes().to_vec();
    sample_block.extend(body);

    let mut out = Vec::new();
    for word in [20 + sample_block.len() as u32, 20, 1, n] {
        out.extend(word.to_le_bytes());
    }
    out.extend(b"bgen");
    out.extend((2u32 << 2 | 1 << 31).to_le_bytes());
    out.extend(sample_block);

    for text in ["1:100:A:G", "rs100", "1"] {
        out.extend((text.len() as u16).to_le_bytes());
        out.extend(text.as_bytes());
    }
    out.extend(100u32.to_le_bytes());
    out.extend(2u16.to_le_bytes());
    for allele in ["A", "G"] {
        out.extend((allele.len() as u32).to_le_bytes());
        out.extend(allele.as_bytes());
    }
    let mut payload = n.to_le_bytes().to_vec();
    payload.extend(2u16.to_le_bytes());
    payload.extend([2u8, 2]);
    payload.extend(std::iter::repeat_n(2u8, n as usize));
    payload.extend([0u8, 16]);
    for &(hom_ref, het, hom_alt) in hundredths {
        assert_eq!(hom_ref + het + hom_alt, 100);
        for value in [hom_ref, het] {
            payload.extend(((value * 65535 + 50) / 100).to_le_bytes()[..2].iter());
        }
    }
    out.extend((payload.len() as u32).to_le_bytes());
    out.extend(payload);
    std::fs::write(path, out).unwrap();
}

/// The `cohort.bgen` fixture has no sample on which the two rules call different genotypes,
/// only samples one rule calls and the other leaves missing. These do: the
/// dosage is within 0.1 of 1 while the most probable genotype is a homozygote
/// at a floor of 0.5. An implementation that gated on the dosage window and
/// then took the most probable genotype, or that called the nearest whole
/// dosage under `probability`, fails here.
///
/// The opposite split, het most probable and the dosage nearest a homozygote,
/// cannot be stored: het most probable keeps the dosage within `[1/2, 3/2]`.
#[test]
fn the_two_rules_call_different_genotypes_where_they_should() {
    // (hundredths, call under dosage 0.1, call under probability 0.5)
    let samples: [((u32, u32, u32), u8, u8); 7] = [
        ((52, 0, 48), 1, 0),
        ((48, 0, 52), 1, 2),
        ((51, 5, 44), 1, 0),
        ((44, 5, 51), 1, 2),
        ((100, 0, 0), 0, 0),
        ((0, 100, 0), 1, 1),
        ((0, 0, 100), 2, 2),
    ];
    let dir = TempDir::new().unwrap();
    let bgen = dir.path().join("split.bgen");
    write_bgen(&bgen, &samples.map(|(stored, _, _)| stored));

    let probability =
        HardCallChoice::from_parts(HardCallRuleName::Probability, Some(0.5), None).unwrap();
    for (name, rule, expected) in [
        (
            "dosage",
            dosage_rule(),
            samples.map(|(_, call, _)| Some(call)),
        ),
        (
            "probability",
            probability,
            samples.map(|(_, _, call)| Some(call)),
        ),
    ] {
        let roar = dir.path().join(format!("{name}.roar"));
        convert(&bgen, rule, &roar, &dir.path().join(format!("{name}.work")));
        let (_, calls) = stored_calls(&roar);
        assert_eq!(calls["chr1:100:A:G"], expected, "--hard-calls {name}");
    }
}
