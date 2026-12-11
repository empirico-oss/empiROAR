//! Map `PcaArgs` (clap) to `empiroar_genetic_utils::PcaConfig`.

use std::error::Error;
use std::str::FromStr;

use empiroar_genetic_utils::{
    IdListProvenance, MissingnessMode, PcaConfig, PcaSolverKind, ScoreScaling,
};
use empiroar_identity::sample_set_config::read_sample_ids_from_file;
use empiroar_identity::variant_source::{InlineIds, SampleSetBinding, VariantSourceResolver};
use empiroar_runtime::run_metadata::RunAnnotations;

use crate::cli::args::PcaArgs;
use crate::cli::common::parse_chromosomes_from_opt;

pub(crate) fn pca_config_from_args(
    a: PcaArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<PcaConfig, Box<dyn Error>> {
    crate::cli::validate::validate_pca_k(a.k).map_err(|error| format!("--{error}"))?;

    let solver = PcaSolverKind::from_str(&a.solver)?;
    let missingness_mode = MissingnessMode::from_str(&a.missingness)?;
    let score_scaling = ScoreScaling::from_str(&a.score_scaling)?;

    let chromosomes = parse_chromosomes_from_opt(a.target_chromosomes.clone())?;

    // Remote list paths consume the storage policy the entry funnel
    // accepted; local paths stay setup-free.
    let (sample_ids, sample_list) = match a.sample_list.as_deref() {
        Some(path) => {
            let ids = read_sample_ids_from_file(path)?;
            let provenance = IdListProvenance::new(path, ids.len());
            (Some(ids), Some(provenance))
        }
        None => (None, None),
    };

    // Resolved before any genotype decode, so a missing file or an ambiguous
    // ld-prune root fails the run up front.
    let variant_list = match a.variants.as_deref() {
        Some(value) => Some(
            VariantSourceResolver::for_value(value, "--variants")?.resolve(
                value,
                &SampleSetBinding::Cohort,
                InlineIds::Rejected,
                "--variants",
            )?,
        ),
        None => None,
    };

    // Config-boundary validation: reject a `sample_set_id` that would corrupt
    // the Hive partition layout before any compute starts. Mirrors the WGR
    // boundary check.
    empiroar_storage::partition_encoding::build_partition_segment(
        empiroar_storage::partition_columns::SAMPLE_SET_ID,
        &a.sample_set_id,
    )
    .map_err(|e| format!("Invalid sample_set_id '{}': {e}", a.sample_set_id))?;

    let mut config = PcaConfig::with_required_paths(a.genetic_data.clone(), a.output.clone());
    config.k = a.k;
    // Materialize the resolved budget instead of passing a raw Option
    // through: the domain's own `num_cpus` default must not silently
    // disagree with the budget that sized the global pool.
    config.num_threads = Some(crate::cli::common::effective_thread_count(threads));
    config.sample_set_id = a.sample_set_id.clone();
    config.sample_ids = sample_ids;
    config.sample_list = sample_list;
    config.chromosomes = chromosomes;
    config.variant_list = variant_list;
    config.block_size = a.block_size;
    config.solver = solver;
    config.oversampling = a.oversampling;
    config.q_iterations = a.power_iterations;
    config.missingness_mode = missingness_mode;
    config.score_scaling = score_scaling;
    config.compute_loadings = a.loadings;
    config.random_seed = a.seed;
    // None = auto (stream when the n×n Gram exceeds --max-gram-gb);
    // Some(true) = always stream; Some(false) = force the dense Gram.
    config.gram_free = match (a.gram_free, a.no_gram_free) {
        (true, _) => Some(true),
        (false, true) => Some(false),
        (false, false) => None,
    };
    config.max_gram_gb = a.max_gram_gb;
    config.write_mode = a.write_mode;
    config.annotations = RunAnnotations::try_from(&a.annotations)?;

    Ok(config)
}

#[cfg(test)]
mod tests {
    use empiroar_identity::variant_source::VariantListSourceKind;

    use super::pca_config_from_args;
    use crate::cli::args::PcaArgs;

    /// An explicit-tier resolved thread budget — the mapping's parameter
    /// shape.
    fn budget(count: u32) -> empiroar_settings::Sourced<u32> {
        empiroar_settings::Sourced::new(count, empiroar_settings::Source::Explicit)
    }

    #[test]
    fn rejects_sample_set_id_with_disallowed_char() {
        let mut a = PcaArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.sample_set_id = "a=b".to_string();
        let err = pca_config_from_args(a, &budget(1))
            .expect_err("sample_set_id with '=' must be rejected at the config boundary");
        assert!(
            err.to_string().contains("a=b"),
            "error should name the offending value, got: {err}"
        );
    }

    #[test]
    fn accepts_valid_sample_set_id() {
        let mut a = PcaArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.sample_set_id = "EUR".to_string();
        let cfg = pca_config_from_args(a, &budget(1)).expect("valid sample_set_id");
        assert_eq!(cfg.sample_set_id, "EUR");
    }

    #[test]
    fn sample_and_variant_lists_keep_path_and_count() {
        let dir = tempfile::tempdir().unwrap();
        let samples = dir.path().join("samples.txt");
        let variants = dir.path().join("variants.txt");
        std::fs::write(
            &samples,
            "FAM1 s2 0 0 1 -9\n# comment\n// skipped\nFAM1 s2 0 0 1 -9\nFAM2 IND1#note 0 0 2 -9\ns1\n",
        )
        .unwrap();
        std::fs::write(&variants, "rs1\n\nrs2\n").unwrap();

        let mut a = PcaArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.sample_list = Some(samples.to_string_lossy().into_owned());
        a.variants = Some(variants.to_string_lossy().into_owned());
        a.target_chromosomes = Some("chr1, chr2".to_string());
        a.write_mode = empiroar_storage::WriteMode::Overwrite;
        let cfg = pca_config_from_args(a, &budget(1)).expect("lists parse");

        let sample_list = cfg.sample_list.expect("sample list provenance");
        assert!(sample_list.path.ends_with("samples.txt"));
        assert_eq!(
            cfg.sample_ids.as_deref(),
            Some(["s2".to_owned(), "IND1#note".to_owned(), "s1".to_owned()].as_slice())
        );
        assert_eq!(
            sample_list.count, 3,
            "first-wins drops the repeated SAMPLE_B"
        );
        let variant_list = cfg.variant_list.expect("variant list provenance");
        assert_eq!(variant_list.id_strs().collect::<Vec<_>>(), ["rs1", "rs2"]);
        let provenance = variant_list.provenance();
        assert_eq!(provenance.kind, VariantListSourceKind::File);
        assert_eq!(provenance.path, variants.to_string_lossy());
        assert_eq!(provenance.id_count, 2);
        assert_eq!(provenance.resolved_file_count, 1);
        assert!(provenance.owner_run_ids.is_empty());
        assert_eq!(
            cfg.chromosomes,
            vec!["chr1".to_string(), "chr2".to_string()]
        );
        assert_eq!(cfg.write_mode, empiroar_storage::WriteMode::Overwrite);
    }

    #[test]
    fn a_missing_variants_path_fails_before_any_decode() {
        let dir = tempfile::tempdir().unwrap();
        let missing = dir.path().join("pruned.txt").to_string_lossy().into_owned();
        let mut a = PcaArgs::with_required_paths("/nonexistent/g.roar", "/tmp/out");
        a.variants = Some(missing.clone());
        let err = pca_config_from_args(a, &budget(1)).expect_err("a missing list must fail");
        assert_eq!(
            err.to_string(),
            format!(
                "--variants '{missing}' does not exist. Pass an existing variant list file or an \
                 ld-prune output directory"
            )
        );
    }

    #[test]
    fn inline_ids_are_not_a_variants_value() {
        let mut a = PcaArgs::with_required_paths("/nonexistent/g.roar", "/tmp/out");
        a.variants = Some("chr1:1:A:G,chr1:2:C:T".to_string());
        let err = pca_config_from_args(a, &budget(1)).expect_err("inline ids are rejected");
        assert!(err.to_string().contains("does not exist"), "got: {err}");
    }
}
