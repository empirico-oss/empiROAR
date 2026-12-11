use super::{
    analysis_cohort, execute_gwas_analysis, resolve_complete_covariate_cohort, GwasConfig,
};
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::{
    make_genotypes_schema, write_all_partitions, DatasetCodingMetadata, ParquetSerializingSource,
    SliceGenotypeSource,
};
use empiroar_identity::sample_utils::SampleSet;
use empiroar_repos::covariate_repo::{
    CovariateRepository, MissingCovariatePolicy, ParquetCovariateRepository,
};
use polars::prelude::*;
use std::error::Error;
use std::path::{Path, PathBuf};

const N_SAMPLES: usize = 12;
const INCOMPLETE_ID: &str = "s12";

fn ids(labels: &[&str]) -> Vec<String> {
    labels.iter().map(|s| (*s).to_string()).collect()
}

fn sample_ids() -> Vec<String> {
    (1..=N_SAMPLES).map(|i| format!("s{i}")).collect()
}

fn write_parquet(path: &Path, mut df: DataFrame) -> Result<(), Box<dyn Error>> {
    let file = std::fs::File::create(path)?;
    ParquetWriter::new(file).finish(&mut df)?;
    Ok(())
}

fn cov_repo(
    dir: &Path,
    df: DataFrame,
    master: Vec<String>,
    used: &[&str],
) -> Result<ParquetCovariateRepository, Box<dyn Error>> {
    let path = dir.join("cov.parquet");
    write_parquet(&path, df)?;
    Ok(ParquetCovariateRepository::new_with_covariates(
        &path,
        master,
        Some("person_id".to_string()),
        Some(used.iter().map(|s| (*s).to_string()).collect()),
    ))
}

/// The default policy drops nothing, so the error counts incomplete
/// samples and names the sample sets holding them.
fn assert_incomplete_error(err: &dyn Error, sample_set_scope: &str) {
    let msg = err.to_string();
    assert!(
        msg.contains("--allow-missing-covariates"),
        "error should name --allow-missing-covariates, got: {msg}"
    );
    assert!(
        msg.contains("incomplete samples") && !msg.contains("dropped"),
        "error should count incomplete samples, got: {msg}"
    );
    assert!(
        msg.contains(&format!("Incomplete covariates for {sample_set_scope}:")),
        "error should name {sample_set_scope}, got: {msg}"
    );
}

/// Resolve under `policy` with `age` as the only used covariate.
fn resolve_age(
    repo: &ParquetCovariateRepository,
    genotype_sample_ids: &[String],
    universe: &[String],
    policy: MissingCovariatePolicy,
    sample_sets: &[SampleSet],
) -> Result<super::ResolvedCovariateCohort, Box<dyn Error>> {
    resolve_complete_covariate_cohort(
        repo.sample_completeness(universe, &ids(&["age"]))?,
        policy,
        genotype_sample_ids,
        sample_sets,
    )
}

/// Sets A = {s1, s2} and B = {s3, s4} over a four-sample genotype cohort.
fn two_sample_sets() -> [SampleSet; 2] {
    [
        SampleSet::from_indices(&[0, 1], "A".to_string()),
        SampleSet::from_indices(&[2, 3], "B".to_string()),
    ]
}

#[test]
fn analysis_cohort_without_sample_sets_is_genotype_intersect_phenotype() {
    let geno = ids(&["s1", "s2", "s3"]);
    assert_eq!(
        analysis_cohort(&geno, &Bitmap::from_range(0..3), None).as_slice(),
        geno.as_slice()
    );
    assert_eq!(
        analysis_cohort(&geno, &Bitmap::of(&[0, 2]), None).as_slice(),
        ids(&["s1", "s3"]).as_slice()
    );
}

#[test]
fn analysis_cohort_intersects_sample_set_members_and_phenotype() {
    let geno = ids(&["s1", "s2", "s3", "s4"]);
    let members = Bitmap::of(&[1, 3]);
    assert_eq!(
        analysis_cohort(&geno, &Bitmap::from_range(0..4), Some(&members)).as_slice(),
        ids(&["s2", "s4"]).as_slice()
    );
    assert_eq!(
        analysis_cohort(&geno, &Bitmap::of(&[0, 1]), Some(&members)).as_slice(),
        ids(&["s2"]).as_slice()
    );
}

#[test]
fn default_errors_on_null_covariate_cell() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2", "s3"],
        "age" => [Some(30.0), None, Some(50.0)],
    }?;
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = cov_repo(temp.path(), df, universe.clone(), &["age"])?;
    let err = resolve_age(
        &repo,
        &universe,
        &universe,
        MissingCovariatePolicy::ErrorOnIncomplete,
        &[],
    )
    .err()
    .expect("null covariate cell must error on default");
    assert_incomplete_error(err.as_ref(), "sample set 'all_samples'");
    Ok(())
}

#[test]
fn default_errors_on_missing_covariate_row() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2"],
        "age" => [30.0, 40.0],
    }?;
    let universe = ids(&["s1", "s2", "s3"]);
    let repo = cov_repo(temp.path(), df, universe.clone(), &["age"])?;
    let err = resolve_age(
        &repo,
        &universe,
        &universe,
        MissingCovariatePolicy::ErrorOnIncomplete,
        &[],
    )
    .err()
    .expect("missing covariate row must error on default");
    assert_incomplete_error(err.as_ref(), "sample set 'all_samples'");
    Ok(())
}

#[test]
fn incomplete_sample_outside_every_sample_set_does_not_error() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2", "s3"],
        "age" => [Some(30.0), None, Some(50.0)],
    }?;
    let geno = ids(&["s1", "s2", "s3"]);
    let set_a = SampleSet::from_indices(&[0, 2], "set_a".to_string());
    let universe = analysis_cohort(&geno, &Bitmap::from_range(0..3), Some(&set_a.samples));
    let repo = cov_repo(temp.path(), df, geno.clone(), &["age"])?;
    let resolved = resolve_age(
        &repo,
        &geno,
        universe.as_slice(),
        MissingCovariatePolicy::ErrorOnIncomplete,
        &[set_a],
    )?;
    assert_eq!(resolved.cohort.sample_ids(), ids(&["s1", "s3"]));
    assert_eq!(resolved.missingness.len(), 1);
    assert_eq!(
        resolved.missingness[0].n_samples_dropped_missing_covariates,
        0
    );
    Ok(())
}

#[test]
fn default_error_names_only_the_sample_set_holding_the_incomplete_sample(
) -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2", "s3", "s4"],
        "age" => [Some(30.0), Some(40.0), Some(50.0), None],
    }?;
    let geno = ids(&["s1", "s2", "s3", "s4"]);
    let repo = cov_repo(temp.path(), df, geno.clone(), &["age"])?;
    let err = resolve_age(
        &repo,
        &geno,
        &geno,
        MissingCovariatePolicy::ErrorOnIncomplete,
        &two_sample_sets(),
    )
    .err()
    .expect("set B holds an incomplete sample");
    assert_incomplete_error(err.as_ref(), "sample set 'B'");
    assert!(
        !err.to_string().contains("'A'"),
        "set A is complete and must not be named: {err}"
    );
    Ok(())
}

#[test]
fn default_error_names_every_sample_set_holding_an_incomplete_sample() -> Result<(), Box<dyn Error>>
{
    let temp = tempfile::tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2", "s3"],
        "age" => [Some(30.0), None, Some(50.0)],
    }?;
    let geno = ids(&["s1", "s2", "s3", "s4"]);
    let repo = cov_repo(temp.path(), df, geno.clone(), &["age"])?;
    let err = resolve_age(
        &repo,
        &geno,
        &geno,
        MissingCovariatePolicy::ErrorOnIncomplete,
        &two_sample_sets(),
    )
    .err()
    .expect("both sets hold an incomplete sample");
    assert_incomplete_error(err.as_ref(), "sample sets 'A', 'B'");
    assert!(
        err.to_string().contains(
            ": 2 incomplete samples (1 missing covariate row, 1 non-finite covariate values)"
        ),
        "counts cover the scanned cohort once: {err}"
    );
    Ok(())
}

#[test]
fn allow_missing_records_drop_counts_per_sample_set() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let df = df! {
        "person_id" => ["s1", "s2", "s3", "s4"],
        "age" => [Some(30.0), Some(40.0), Some(50.0), None],
    }?;
    let geno = ids(&["s1", "s2", "s3", "s4"]);
    let repo = cov_repo(temp.path(), df, geno.clone(), &["age"])?;
    let resolved = resolve_age(
        &repo,
        &geno,
        &geno,
        MissingCovariatePolicy::DropIncomplete,
        &two_sample_sets(),
    )?;
    assert_eq!(resolved.cohort.sample_ids(), ids(&["s1", "s2", "s3"]));
    let dropped: Vec<usize> = resolved
        .missingness
        .iter()
        .map(|m| m.n_samples_dropped_missing_covariates)
        .collect();
    assert_eq!(dropped, vec![0, 1], "set A drops nothing, set B drops s4");
    Ok(())
}

fn write_tiny_genotype(dir: &Path, samples: &[String]) -> Result<PathBuf, Box<dyn Error>> {
    let genetic = dir.join("geno");
    std::fs::create_dir_all(&genetic)?;
    let n = samples.len() as u32;
    let mut hets = Bitmap::new();
    let mut alt_homs = Bitmap::new();
    let missings = Bitmap::new();
    for j in 0..n {
        match j % 3 {
            1 => hets.add(j),
            2 => alt_homs.add(j),
            _ => {}
        }
    }
    let genotype = ETXRoaringGenotype::from_bitmaps(
        "chr1:100001:A:T".to_string(),
        hets,
        alt_homs,
        missings,
        VariantOrientation::PROVISIONAL_PLINK,
    );
    let source =
        ParquetSerializingSource::new(SliceGenotypeSource::new(&[genotype], samples.to_vec()));
    let options = GenotypeShardWriteOptions {
        rows_per_batch: 10,
        batches_per_file: 1,
        ..GenotypeShardWriteOptions::default()
    };
    write_all_partitions(
        genetic.to_str().expect("utf8"),
        make_genotypes_schema(),
        &source,
        &options,
        1,
        "covariate completeness fixture",
        DatasetCodingMetadata::TIER_C,
    )?;
    Ok(genetic)
}

fn write_pheno(path: &Path, samples: &[String]) -> Result<(), Box<dyn Error>> {
    let values: Vec<f64> = (0..samples.len()).map(|i| i as f64 * 0.5).collect();
    let df = df! {
        "person_id" => samples.to_vec(),
        "qt" => values,
    }?;
    write_parquet(path, df)
}

fn write_cov_with_incomplete(
    path: &Path,
    samples: &[String],
    incomplete: &str,
    missing_row: bool,
) -> Result<(), Box<dyn Error>> {
    let mut ids = Vec::new();
    let mut ages: Vec<Option<f64>> = Vec::new();
    for (i, id) in samples.iter().enumerate() {
        if id == incomplete && missing_row {
            continue;
        }
        ids.push(id.clone());
        if id == incomplete {
            ages.push(None);
        } else {
            ages.push(Some(30.0 + i as f64));
        }
    }
    let df = df! {
        "person_id" => ids,
        "age" => ages,
    }?;
    write_parquet(path, df)
}

fn write_id_list(path: &Path, samples: &[String]) -> Result<(), Box<dyn Error>> {
    std::fs::write(path, samples.join("\n") + "\n")?;
    Ok(())
}

fn gwas_config(
    genetic: &Path,
    pheno: &Path,
    cov: Option<&Path>,
    output: &Path,
    work: &Path,
) -> GwasConfig {
    let mut config = crate::test_support::minimal_gwas_config(output.to_str().expect("utf8"));
    config.genetic_data_path = genetic.to_str().expect("utf8").to_string();
    config.phenotype_data_path = pheno.to_str().expect("utf8").to_string();
    config.covariate_data_path = cov.map(|p| p.to_str().expect("utf8").to_string());
    config.working_dir = work.to_str().expect("utf8").to_string();
    config.phenotype_plan =
        empiroar_core::PhenotypePlan::from_requested(Some(vec!["qt".to_string()]));
    config.trait_type = Some("quantitative".to_string());
    config.return_results_in_memory = true;
    config.chromosomes = vec!["chr1".to_string()];
    config.block_size = 10;
    config.min_cell_count_threshold = 0;
    config.min_effective_mac_filter = None;
    config.covariate_list = Some(vec!["age".to_string()]);
    config.sample_id_column = "person_id".to_string();
    config
}

#[test]
fn default_gwas_errors_on_incomplete_sample_in_implicit_set() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let samples = sample_ids();
    let genetic = write_tiny_genotype(temp.path(), &samples)?;
    let pheno = temp.path().join("pheno.parquet");
    write_pheno(&pheno, &samples)?;
    let cov = temp.path().join("cov.parquet");
    write_cov_with_incomplete(&cov, &samples, INCOMPLETE_ID, false)?;
    let config = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &temp.path().join("out"),
        &temp.path().join("work"),
    );
    let err = execute_gwas_analysis(config)
        .expect_err("incomplete in-scope sample must error on default");
    assert_incomplete_error(err.as_ref(), "sample set 'all_samples'");
    Ok(())
}

/// Overlapping sets A = s1..s11 and B = s2..s12, so only B holds
/// `INCOMPLETE_ID` and each set keeps at least ten complete samples.
fn two_sample_set_gwas_config(
    dir: &Path,
    allow_missing_covariates: bool,
) -> Result<GwasConfig, Box<dyn Error>> {
    let samples = sample_ids();
    let genetic = write_tiny_genotype(dir, &samples)?;
    let pheno = dir.join("pheno.parquet");
    write_pheno(&pheno, &samples)?;
    let cov = dir.join("cov.parquet");
    write_cov_with_incomplete(&cov, &samples, INCOMPLETE_ID, false)?;
    let set_a = dir.join("a.txt");
    let set_b = dir.join("b.txt");
    write_id_list(&set_a, &samples[..N_SAMPLES - 1])?;
    write_id_list(&set_b, &samples[1..])?;
    let mut config = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &dir.join("out"),
        &dir.join("work"),
    );
    config.allow_missing_covariates = allow_missing_covariates;
    config.cli_sample_sets = vec![
        format!("A={}", set_a.to_str().expect("utf8")),
        format!("B={}", set_b.to_str().expect("utf8")),
    ];
    Ok(config)
}

#[test]
fn default_gwas_error_names_the_incomplete_sample_set() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let config = two_sample_set_gwas_config(temp.path(), false)?;
    let err = execute_gwas_analysis(config).expect_err("set B holds an incomplete sample");
    assert_incomplete_error(err.as_ref(), "sample set 'B'");
    assert!(
        !err.to_string().contains("'A'"),
        "set A is complete and must not be named: {err}"
    );
    Ok(())
}

#[test]
fn allow_missing_gwas_records_drop_counts_per_sample_set() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = two_sample_set_gwas_config(temp.path(), true)?;
    config.return_results_in_memory = false;
    execute_gwas_analysis(config)?;

    let metadata = read_run_metadata(&temp.path().join("out"))?;
    let sample_sets = &metadata["analysis_specific"]["sample_sets"];
    let dropped = |sample_set_id: &str| {
        sample_sets
            .as_array()
            .expect("sample_sets array")
            .iter()
            .find(|s| s["sample_set_id"] == sample_set_id)
            .unwrap_or_else(|| panic!("sample set {sample_set_id} in metadata"))
            ["covariate_missingness"]["n_samples_dropped_missing_covariates"]
            .clone()
    };
    assert_eq!(dropped("A"), 0);
    assert_eq!(dropped("B"), 1);
    Ok(())
}

#[test]
fn duplicate_covariate_sample_id_errors() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let samples = sample_ids();
    let genetic = write_tiny_genotype(temp.path(), &samples)?;
    let pheno = temp.path().join("pheno.parquet");
    write_pheno(&pheno, &samples)?;
    let mut cov_ids = samples.clone();
    cov_ids.push("s3".to_string());
    let ages: Vec<f64> = (0..cov_ids.len()).map(|i| 30.0 + i as f64).collect();
    let cov = temp.path().join("cov.parquet");
    write_parquet(&cov, df! { "person_id" => cov_ids, "age" => ages }?)?;
    let config = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &temp.path().join("out"),
        &temp.path().join("work"),
    );
    let err = execute_gwas_analysis(config)
        .expect_err("a sample on two covariate rows must error rather than pick one");
    let msg = err.to_string();
    assert!(
        msg.contains("1 duplicated sample ID(s)") && msg.contains("\"s3\""),
        "error should name the duplicated sample, got: {msg}"
    );
    Ok(())
}

#[test]
fn incomplete_outside_sample_set_does_not_error_gwas() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let samples = sample_ids();
    let genetic = write_tiny_genotype(temp.path(), &samples)?;
    let pheno = temp.path().join("pheno.parquet");
    write_pheno(&pheno, &samples)?;
    let cov = temp.path().join("cov.parquet");
    write_cov_with_incomplete(&cov, &samples, INCOMPLETE_ID, true)?;
    let complete: Vec<String> = samples
        .iter()
        .filter(|id| id.as_str() != INCOMPLETE_ID)
        .cloned()
        .collect();
    let list = temp.path().join("complete.txt");
    write_id_list(&list, &complete)?;
    let mut config = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &temp.path().join("out"),
        &temp.path().join("work"),
    );
    config.cli_sample_sets = vec![format!("complete={}", list.to_str().expect("utf8"))];
    let results = execute_gwas_analysis(config)?.expect("in-memory capture must return rows");
    assert!(
        !results.is_empty(),
        "GWAS with incomplete sample outside the sample set must still emit rows"
    );
    Ok(())
}

fn association_key(result: &crate::AssociationResult) -> (String, String, String, String) {
    (
        result.sample_set_id.to_string(),
        result.variant_phenotype_pair.phenotype_id.to_string(),
        result.variant_phenotype_pair.variant_id.clone(),
        format!(
            "{:?}|{:.12}|{:.12}",
            result.beta,
            result.p_value,
            result.score_p_value.unwrap_or(f64::NAN)
        ),
    )
}

/// Explicit phenotype batches rescan genotypes but must not change the
/// association rows. The omitted size stays one block plan and one pass.
#[test]
fn phenotype_batch_size_preserves_rows_and_single_pass_by_default() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let samples = sample_ids();
    let genetic = write_tiny_genotype(temp.path(), &samples)?;
    let pheno = temp.path().join("pheno.parquet");
    let qt_a: Vec<f64> = (0..samples.len()).map(|i| i as f64 * 0.5).collect();
    let qt_b: Vec<f64> = (0..samples.len())
        .map(|i| (samples.len() - i) as f64)
        .collect();
    let qt_c: Vec<f64> = (0..samples.len())
        .map(|i| ((i * 7) % 5) as f64 + 0.25 * i as f64)
        .collect();
    write_parquet(
        &pheno,
        df! {
            "person_id" => samples.clone(),
            "qt_a" => qt_a,
            "qt_b" => qt_b,
            "qt_c" => qt_c,
        }?,
    )?;
    let cov = temp.path().join("cov.parquet");
    let ages: Vec<f64> = samples
        .iter()
        .enumerate()
        .map(|(i, _)| 30.0 + i as f64)
        .collect();
    write_parquet(&cov, df! { "person_id" => samples.clone(), "age" => ages }?)?;

    let mut unbatched = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &temp.path().join("out-all"),
        &temp.path().join("work-all"),
    );
    unbatched.phenotype_plan = empiroar_core::PhenotypePlan::from_requested(Some(vec![
        "qt_a".to_string(),
        "qt_b".to_string(),
        "qt_c".to_string(),
    ]));
    unbatched.phenotype_slicing = crate::run::PhenotypeSlicing::width(None);
    let all_rows = execute_gwas_analysis(unbatched.clone())?.expect("unbatched rows");
    let counts = crate::streaming_runner::last_gwas_scan_counts();
    assert_eq!((counts.block_plans, counts.genotype_passes), (1, 1));
    let mut all_keys: Vec<_> = all_rows.iter().map(association_key).collect();
    all_keys.sort();
    let phenotypes: std::collections::HashSet<&str> =
        all_keys.iter().map(|key| key.1.as_str()).collect();
    assert_eq!(phenotypes.len(), 3, "every phenotype must emit rows");

    // Width 1 is one pass per phenotype; width 2 leaves an uneven last slice.
    for (width, expected_passes) in [(1usize, 3u32), (2, 2)] {
        let mut batched = unbatched.clone();
        batched.output_path = temp
            .path()
            .join(format!("out-{width}"))
            .to_string_lossy()
            .into_owned();
        batched.working_dir = temp
            .path()
            .join(format!("work-{width}"))
            .to_string_lossy()
            .into_owned();
        batched.phenotype_slicing =
            crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(width));
        let rows = execute_gwas_analysis(batched)?.expect("batched rows");
        let counts = crate::streaming_runner::last_gwas_scan_counts();
        assert_eq!(
            (counts.block_plans, counts.genotype_passes),
            (1, expected_passes),
            "width {width} must plan blocks once"
        );
        let mut keys: Vec<_> = rows.iter().map(association_key).collect();
        keys.sort();
        assert_eq!(all_keys, keys, "width {width} changed association rows");
    }

    // A repeated id must not become a second slice that scores it again.
    let mut repeated = unbatched.clone();
    repeated.output_path = temp.path().join("out-dup").to_string_lossy().into_owned();
    repeated.working_dir = temp.path().join("work-dup").to_string_lossy().into_owned();
    repeated.phenotype_plan = empiroar_core::PhenotypePlan::from_requested(Some(vec![
        "qt_a".to_string(),
        "qt_a".to_string(),
        "qt_b".to_string(),
        "qt_c".to_string(),
    ]));
    repeated.phenotype_slicing =
        crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
    let rows = execute_gwas_analysis(repeated)?.expect("repeated-id rows");
    let counts = crate::streaming_runner::last_gwas_scan_counts();
    assert_eq!((counts.block_plans, counts.genotype_passes), (1, 3));
    let mut keys: Vec<_> = rows.iter().map(association_key).collect();
    keys.sort();
    assert_eq!(all_keys, keys, "a repeated id duplicated association rows");
    Ok(())
}

#[test]
fn explicit_phenotype_batch_is_accepted_with_inline_meta() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let mut config = crate::test_support::runnable_gwas_config(temp.path());
    config.phenotype_slicing = crate::run::PhenotypeSlicing::width(std::num::NonZeroUsize::new(1));
    let meta_dir = temp.path().join("meta");
    config.meta_output_dir = Some(meta_dir.display().to_string());
    execute_gwas_analysis(config)?;
    assert!(
        meta_dir.join("phenotype_id=qt").join("chrom=chr1").is_dir(),
        "the batched run writes its meta partition"
    );
    Ok(())
}

fn read_run_metadata(output: &Path) -> Result<serde_json::Value, Box<dyn Error>> {
    let metadata_dir = output.join("metadata");
    let path = std::fs::read_dir(&metadata_dir)?
        .filter_map(Result::ok)
        .map(|entry| entry.path())
        .find(|p| {
            p.file_name()
                .and_then(|n| n.to_str())
                .is_some_and(|n| n.starts_with("gwas_run__"))
        })
        .ok_or("run metadata sidecar was not written")?;
    let line = std::fs::read_to_string(path)?;
    Ok(serde_json::from_str(line.trim())?)
}

/// `before_intersection.covariate` counts distinct covariate-file rows, so
/// it includes a row outside the genotype cohort and the dropped sample;
/// the intersected counts reflect the complete cohort.
#[test]
fn metadata_covariate_count_is_raw_rows_and_intersection_is_complete_cohort(
) -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let samples = sample_ids();
    let genetic = write_tiny_genotype(temp.path(), &samples)?;
    let pheno = temp.path().join("pheno.parquet");
    write_pheno(&pheno, &samples)?;
    let mut cov_ids = samples.clone();
    cov_ids.push("not_genotyped".to_string());
    let ages: Vec<Option<f64>> = cov_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id != INCOMPLETE_ID).then_some(30.0 + i as f64))
        .collect();
    let cov = temp.path().join("cov.parquet");
    write_parquet(&cov, df! { "person_id" => cov_ids.clone(), "age" => ages }?)?;
    let list = temp.path().join("all.txt");
    write_id_list(&list, &samples)?;
    let output = temp.path().join("out");
    let mut config = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &output,
        &temp.path().join("work"),
    );
    config.allow_missing_covariates = true;
    config.return_results_in_memory = false;
    config.cli_sample_sets = vec![format!("all={}", list.to_str().expect("utf8"))];
    execute_gwas_analysis(config)?;

    let metadata = read_run_metadata(&output)?;
    let specific = &metadata["analysis_specific"];
    let global = &specific["global_sample_intersection"];
    assert_eq!(
        global["before_intersection"]["covariate"],
        cov_ids.len(),
        "raw covariate row count"
    );
    assert_eq!(global["before_intersection"]["genotype"], N_SAMPLES);
    assert_eq!(global["intersected_count"], N_SAMPLES - 1);
    let sample_set = &specific["sample_sets"][0];
    assert_eq!(sample_set["sample_count"], N_SAMPLES);
    assert_eq!(sample_set["intersected_sample_count"], N_SAMPLES - 1);
    assert_eq!(
        sample_set["phenotype_sample_counts"][0]["non_null_count"],
        N_SAMPLES - 1
    );
    assert_eq!(
        sample_set["covariate_missingness"]["n_samples_dropped_missing_covariates"],
        1
    );
    Ok(())
}

#[test]
fn sample_missing_phenotype_and_covariates_does_not_error() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let samples = sample_ids();
    let genetic = write_tiny_genotype(temp.path(), &samples)?;
    let with_pheno: Vec<String> = samples
        .iter()
        .filter(|id| id.as_str() != INCOMPLETE_ID)
        .cloned()
        .collect();
    let pheno = temp.path().join("pheno.parquet");
    write_pheno(&pheno, &with_pheno)?;
    let cov = temp.path().join("cov.parquet");
    write_cov_with_incomplete(&cov, &samples, INCOMPLETE_ID, true)?;
    let config = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &temp.path().join("out"),
        &temp.path().join("work"),
    );
    let results = execute_gwas_analysis(config)?
        .expect("a sample missing both phenotype and covariates is outside the analysis cohort");
    assert!(!results.is_empty());
    Ok(())
}

#[test]
fn allow_missing_covariates_matches_complete_sample_set() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let samples = sample_ids();
    let genetic = write_tiny_genotype(temp.path(), &samples)?;
    let pheno = temp.path().join("pheno.parquet");
    write_pheno(&pheno, &samples)?;
    let cov = temp.path().join("cov.parquet");
    write_cov_with_incomplete(&cov, &samples, INCOMPLETE_ID, false)?;
    let complete: Vec<String> = samples
        .iter()
        .filter(|id| id.as_str() != INCOMPLETE_ID)
        .cloned()
        .collect();
    let all_list = temp.path().join("all.txt");
    let complete_list = temp.path().join("complete.txt");
    write_id_list(&all_list, &samples)?;
    write_id_list(&complete_list, &complete)?;

    let mut config_a = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &temp.path().join("out_a"),
        &temp.path().join("work_a"),
    );
    config_a.allow_missing_covariates = true;
    config_a.cli_sample_sets = vec![format!("all={}", all_list.to_str().expect("utf8"))];
    let results_a = execute_gwas_analysis(config_a)?.expect("drop-incomplete run must return rows");

    let mut config_b = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &temp.path().join("out_b"),
        &temp.path().join("work_b"),
    );
    config_b.allow_missing_covariates = false;
    config_b.cli_sample_sets = vec![format!(
        "complete={}",
        complete_list.to_str().expect("utf8")
    )];
    let results_b = execute_gwas_analysis(config_b)?.expect("complete-set run must return rows");

    assert_eq!(results_a.len(), results_b.len());
    for (a, b) in results_a.iter().zip(results_b.iter()) {
        assert_eq!(
            a.variant_phenotype_pair.variant_id,
            b.variant_phenotype_pair.variant_id
        );
        assert_eq!(a.table.n, b.table.n, "n_samples must match");
        match (a.beta, b.beta) {
            (Some(ba), Some(bb)) => {
                assert!((ba - bb).abs() < 1e-5, "beta mismatch: {ba} vs {bb}");
            }
            (None, None) => {}
            other => panic!("beta presence mismatch: {other:?}"),
        }
        assert!(
            (a.p_value - b.p_value).abs() < 1e-8 || (a.p_value.is_nan() && b.p_value.is_nan()),
            "p_value mismatch: {} vs {}",
            a.p_value,
            b.p_value
        );
    }
    Ok(())
}

/// Planted-signal companion to [`allow_missing_covariates_matches_complete_sample_set`].
///
/// 200 samples and one causal variant with dosage effect 2.0. The phenotype
/// also depends on age, which is the covariate, so the residual the score
/// test sees is the dosage. Sample s200 has a null age cell. Flag-on over
/// the full list must match a sample set that never included s200, and the
/// recovered beta must be near the planted effect.
const SIGNAL_N_SAMPLES: usize = 200;
const SIGNAL_CAUSAL_BETA: f64 = 2.0;
const SIGNAL_VARIANT_ID: &str = "chr1:100001:A:T";

fn signal_sample_ids() -> Vec<String> {
    (1..=SIGNAL_N_SAMPLES).map(|i| format!("s{i}")).collect()
}

fn signal_dosage(sample_index: usize) -> u32 {
    // Stride 7 keeps dosage off the sample index, so it is not collinear
    // with age (age = 30 + index).
    ((sample_index as u32) * 7) % 3
}

fn write_signal_genotype(dir: &Path, samples: &[String]) -> Result<PathBuf, Box<dyn Error>> {
    let genetic = dir.join("geno");
    std::fs::create_dir_all(&genetic)?;
    let mut hets = Bitmap::new();
    let mut alt_homs = Bitmap::new();
    let mut noise_hets = Bitmap::new();
    for (j, _) in samples.iter().enumerate() {
        match signal_dosage(j) {
            1 => {
                hets.add(j as u32);
            }
            2 => {
                alt_homs.add(j as u32);
            }
            _ => {}
        }
        // Alternating dosage is balanced inside each causal-dosage class,
        // so this row is unassociated. A stride of the form (a*j) % 3 is a
        // recoding of the causal dosage and would look like a second hit.
        if j % 2 == 1 {
            noise_hets.add(j as u32);
        }
    }
    let genotypes = [
        ETXRoaringGenotype::from_bitmaps(
            SIGNAL_VARIANT_ID.to_string(),
            hets,
            alt_homs,
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        ),
        ETXRoaringGenotype::from_bitmaps(
            "chr1:100101:G:C".to_string(),
            noise_hets,
            Bitmap::new(),
            Bitmap::new(),
            VariantOrientation::PROVISIONAL_PLINK,
        ),
    ];
    let source =
        ParquetSerializingSource::new(SliceGenotypeSource::new(&genotypes, samples.to_vec()));
    let options = GenotypeShardWriteOptions {
        rows_per_batch: 10,
        batches_per_file: 1,
        ..GenotypeShardWriteOptions::default()
    };
    write_all_partitions(
        genetic.to_str().expect("utf8"),
        make_genotypes_schema(),
        &source,
        &options,
        1,
        "planted-signal covariate completeness fixture",
        DatasetCodingMetadata::TIER_C,
    )?;
    Ok(genetic)
}

fn write_signal_pheno(path: &Path, samples: &[String]) -> Result<(), Box<dyn Error>> {
    // y = 10 + 2.0 * dosage + 0.3 * age + bounded noise. Age is adjusted
    // out, so the score beta is the planted dosage effect.
    let values: Vec<f64> = samples
        .iter()
        .enumerate()
        .map(|(i, _)| {
            let dosage = signal_dosage(i) as f64;
            let age = 30.0 + i as f64;
            let noise = 0.05 * (((i * 13 + 5) % 11) as f64 - 5.0);
            10.0 + SIGNAL_CAUSAL_BETA * dosage + 0.3 * age + noise
        })
        .collect();
    let df = df! {
        "person_id" => samples.to_vec(),
        "qt" => values,
    }?;
    write_parquet(path, df)
}

#[test]
fn allow_missing_covariates_matches_planted_signal_complete_sample_set(
) -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let samples = signal_sample_ids();
    let incomplete = samples.last().expect("cohort is non-empty").clone();
    let genetic = write_signal_genotype(temp.path(), &samples)?;
    let pheno = temp.path().join("pheno.parquet");
    write_signal_pheno(&pheno, &samples)?;
    let cov = temp.path().join("cov.parquet");
    write_cov_with_incomplete(&cov, &samples, &incomplete, false)?;
    let complete: Vec<String> = samples
        .iter()
        .filter(|id| *id != &incomplete)
        .cloned()
        .collect();
    let all_list = temp.path().join("all.txt");
    let complete_list = temp.path().join("complete.txt");
    write_id_list(&all_list, &samples)?;
    write_id_list(&complete_list, &complete)?;

    let mut config_a = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &temp.path().join("out_a"),
        &temp.path().join("work_a"),
    );
    config_a.allow_missing_covariates = true;
    config_a.cli_sample_sets = vec![format!("all={}", all_list.to_str().expect("utf8"))];
    let results_a = execute_gwas_analysis(config_a)?.expect("drop-incomplete run must return rows");

    let mut config_b = gwas_config(
        &genetic,
        &pheno,
        Some(&cov),
        &temp.path().join("out_b"),
        &temp.path().join("work_b"),
    );
    config_b.allow_missing_covariates = false;
    config_b.cli_sample_sets = vec![format!(
        "complete={}",
        complete_list.to_str().expect("utf8")
    )];
    let results_b = execute_gwas_analysis(config_b)?.expect("complete-set run must return rows");

    assert_eq!(results_a.len(), results_b.len());
    assert!(
        results_a.len() >= 2,
        "the fixture emits a causal row and an unassociated row"
    );
    let mut saw_causal = false;
    for (a, b) in results_a.iter().zip(results_b.iter()) {
        assert_eq!(
            a.variant_phenotype_pair.variant_id,
            b.variant_phenotype_pair.variant_id
        );
        let (Some(ba), Some(bb)) = (a.beta, b.beta) else {
            panic!(
                "planted-signal rows must carry a finite beta, got {:?} vs {:?}",
                a.beta, b.beta
            );
        };
        assert!(
            (ba - bb).abs() < 1e-4,
            "beta mismatch for {}: {ba} vs {bb}",
            a.variant_phenotype_pair.variant_id
        );
        assert!(
            (a.p_value - b.p_value).abs() < 1e-8,
            "p_value mismatch for {}: {} vs {}",
            a.variant_phenotype_pair.variant_id,
            a.p_value,
            b.p_value
        );
        if a.variant_phenotype_pair.variant_id == "chr1:100101:G:C" {
            assert!(
                ba.abs() < 0.2,
                "unassociated variant beta {ba} must stay near 0; a large \
                 value means the row is a recoding of the causal dosage \
                 or the covariate leaked into the genotype coefficient"
            );
        }
        if a.variant_phenotype_pair.variant_id == SIGNAL_VARIANT_ID {
            saw_causal = true;
            let recovered = ba as f64;
            assert!(
                (recovered - SIGNAL_CAUSAL_BETA).abs() < 0.25,
                "recovered beta {recovered} must be near planted {SIGNAL_CAUSAL_BETA} \
                 on {} complete samples",
                complete.len()
            );
            assert!(
                a.p_value < 1e-6,
                "planted effect must be detectable, got p={}",
                a.p_value
            );
        }
    }
    assert!(saw_causal, "causal variant row was not emitted");
    Ok(())
}

#[test]
fn intercept_only_gwas_skips_completeness() -> Result<(), Box<dyn Error>> {
    let temp = tempfile::tempdir()?;
    let samples = sample_ids();
    let genetic = write_tiny_genotype(temp.path(), &samples)?;
    let pheno = temp.path().join("pheno.parquet");
    write_pheno(&pheno, &samples)?;
    let config = gwas_config(
        &genetic,
        &pheno,
        None,
        &temp.path().join("out"),
        &temp.path().join("work"),
    );
    let results =
        execute_gwas_analysis(config)?.expect("intercept-only in-memory capture must return rows");
    assert!(!results.is_empty());
    Ok(())
}
