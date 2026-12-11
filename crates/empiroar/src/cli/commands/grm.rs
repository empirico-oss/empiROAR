//! Map `GrmArgs` (clap) to `empiroar_genetic_utils::GrmConfig`.

use std::collections::BTreeSet;
use std::error::Error;
use std::str::FromStr;

use empiroar_genetic_utils::{GrmComputeMode, GrmConfig, GrmOutputFormat, IdListProvenance};
use empiroar_identity::sample_set_config::read_sample_ids_from_file;
use empiroar_identity::variant_source::{InlineIds, SampleSetBinding, VariantSourceResolver};
use empiroar_runtime::run_metadata::RunAnnotations;

use crate::cli::args::GrmArgs;
use crate::cli::common::parse_chromosomes_from_opt;
use crate::cli::validate::{grm_output_formats, GRM_OUTPUT_FORMATS};

/// Parse a `--grm-part P/K` string into a validated 1-based `(P, K)` tuple.
fn parse_grm_part(raw: &str) -> Result<(usize, usize), Box<dyn Error>> {
    let (p_str, k_str) = raw
        .split_once('/')
        .ok_or_else(|| format!("--grm-part must be in the form P/K (e.g. 2/4), got '{raw}'"))?;
    let p: usize = p_str
        .trim()
        .parse()
        .map_err(|_| format!("--grm-part P must be a positive integer, got '{p_str}'"))?;
    let k: usize = k_str
        .trim()
        .parse()
        .map_err(|_| format!("--grm-part K must be a positive integer, got '{k_str}'"))?;
    if k == 0 {
        return Err("--grm-part K (number of parts) must be >= 1".into());
    }
    if p == 0 || p > k {
        return Err(format!("--grm-part must satisfy 1 <= P <= K (got {p}/{k})").into());
    }
    Ok((p, k))
}

pub(crate) fn grm_config_from_args(
    a: GrmArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<GrmConfig, Box<dyn Error>> {
    let compute_mode = GrmComputeMode::from_str(&a.compute_mode)?;
    let output_formats: BTreeSet<_> = grm_output_formats(&a.output_formats, GRM_OUTPUT_FORMATS)?
        .into_iter()
        .collect();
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

    // `--no-cutoff` emits the full dense matrix (dense mode only); otherwise the
    // supplied cutoff thresholds the off-diagonals.
    let relatedness_cutoff = if a.no_cutoff {
        None
    } else {
        Some(a.relatedness_cutoff)
    };

    let grm_part = match a.grm_part.as_deref() {
        Some(raw) => Some(parse_grm_part(raw)?),
        None => None,
    };

    // Tiled scatter/gather (K>1) supports three cat-mergeable / union-able
    // layouts: native parquet (Hive grm_part=<P>/), GCTA dense binary
    // (gcta-bin, --no-cutoff, full triangle), and GCTA sparse text (gcta-sp,
    // thresholded). SAIGE MatrixMarket has a global header and cannot be tiled.
    // Parquet and GCTA-flat use different directory conventions and must not be
    // mixed. Reject up front rather than failing at write time. (These mirror
    // `validate_config` so the error surfaces at config-build time.)
    if let Some((_, k)) = grm_part {
        if k > 1 {
            if output_formats.contains(&GrmOutputFormat::SaigeMtx) {
                return Err(
                    "--grm-part with K>1 does not support saige-mtx (its global header is not \
                     cat-mergeable); use parquet or gcta-sp, or gather the parquet parts"
                        .into(),
                );
            }
            let has_parquet = output_formats.contains(&GrmOutputFormat::Parquet);
            let has_gcta_bin = output_formats.contains(&GrmOutputFormat::GctaBin);
            let has_gcta_sp = output_formats.contains(&GrmOutputFormat::GctaSp);
            if (has_gcta_bin || has_gcta_sp) && has_parquet {
                return Err(
                    "--grm-part with K>1 cannot mix parquet with gcta-bin/gcta-sp (different \
                     layouts); request either parquet, or gcta-bin/gcta-sp, per run"
                        .into(),
                );
            }
            if has_gcta_bin && !a.no_cutoff {
                return Err(
                    "--grm-part with K>1 and gcta-bin emits the full dense matrix; add --no-cutoff \
                     (or use gcta-sp for a thresholded GRM)"
                        .into(),
                );
            }
            // Parquet and gcta-sp both need a cutoff (thresholded triplet).
            if !has_gcta_bin && a.no_cutoff {
                return Err(
                    "--grm-part with K>1 and --no-cutoff requires gcta-bin (only it can hold the \
                     full dense matrix); drop --no-cutoff for thresholded parquet/gcta-sp parts"
                        .into(),
                );
            }
        }
    }

    // Config-boundary validation: reject a `sample_set_id` that would corrupt
    // the Hive partition layout before any compute starts. This also protects
    // the SAIGE/GCTA flat-filename writers, which embed `sample_set_id` in
    // output filenames. Mirrors the WGR boundary check.
    empiroar_storage::partition_encoding::build_partition_segment(
        empiroar_storage::partition_columns::SAMPLE_SET_ID,
        &a.sample_set_id,
    )
    .map_err(|e| format!("Invalid sample_set_id '{}': {e}", a.sample_set_id))?;

    let mut config = GrmConfig::with_required_paths(a.genetic_data.clone(), a.output.clone());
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
    config.relatedness_cutoff = relatedness_cutoff;
    config.min_maf = a.min_maf;
    config.max_missing_rate = a.max_missing;
    config.num_screen_markers = a.screen_markers;
    config.screen_seed = a.screen_seed;
    config.band_size = a.band_size;
    config.grm_band_rows = a.grm_band_rows;
    config.grm_part = grm_part;
    config.set_diagonal_one = a.diagonal_one;
    config.compute_mode = compute_mode;
    config.output_formats = output_formats;
    config.write_mode = a.write_mode;
    config.annotations = RunAnnotations::try_from(&a.annotations)?;

    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::grm_config_from_args;
    use crate::cli::args::GrmArgs;
    use empiroar_identity::variant_source::VariantListSourceKind;
    use empiroar_settings::{Source, Sourced};

    /// An explicit-tier resolved thread budget — the mapping's parameter
    /// shape.
    fn budget(count: u32) -> empiroar_settings::Sourced<u32> {
        empiroar_settings::Sourced::new(count, empiroar_settings::Source::Explicit)
    }

    #[test]
    fn rejects_sample_set_id_with_disallowed_char() {
        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.sample_set_id = "EUR/x".to_string();
        let err = grm_config_from_args(a, &budget(1))
            .expect_err("sample_set_id with '/' must be rejected at the config boundary");
        assert!(
            err.to_string().contains("EUR/x"),
            "error should name the offending value, got: {err}"
        );
    }

    #[test]
    fn accepts_valid_sample_set_id() {
        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.sample_set_id = "EUR".to_string();
        let cfg = grm_config_from_args(a, &budget(1)).expect("valid sample_set_id");
        assert_eq!(cfg.sample_set_id, "EUR");
    }

    #[test]
    fn a_fam_sample_list_keeps_column_two_in_file_order() {
        let dir = tempfile::tempdir().unwrap();
        let samples = dir.path().join("keep.fam");
        std::fs::write(
            &samples,
            "FAM1 SAMPLE_B 0 0 1 -9\n# comment\n// skipped\nFAM1 SAMPLE_B 0 0 1 -9\nFAM2 IND1#note 0 0 2 -9\nFAM3 SAMPLE_A 0 0 1 -9\n",
        )
        .unwrap();
        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.sample_list = Some(samples.to_string_lossy().into_owned());
        let cfg = grm_config_from_args(a, &budget(1)).expect("fam list parses");
        assert_eq!(
            cfg.sample_ids.as_deref(),
            Some(
                [
                    "SAMPLE_B".to_owned(),
                    "IND1#note".to_owned(),
                    "SAMPLE_A".to_owned()
                ]
                .as_slice()
            )
        );
    }

    #[test]
    fn sample_and_variant_lists_keep_path_and_count() {
        let dir = tempfile::tempdir().unwrap();
        let samples = dir.path().join("samples.txt");
        let variants = dir.path().join("variants.txt");
        std::fs::write(&samples, "s1\ns2\ns3\n").unwrap();
        std::fs::write(&variants, "v1\n").unwrap();

        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.sample_list = Some(samples.to_string_lossy().into_owned());
        a.variants = Some(variants.to_string_lossy().into_owned());
        a.target_chromosomes = Some("chr21".to_string());
        let cfg = grm_config_from_args(a, &Sourced::new(1, Source::Explicit)).expect("lists parse");

        assert_eq!(cfg.sample_list.expect("sample provenance").count, 3);
        let variant_list = cfg.variant_list.expect("variant provenance");
        assert_eq!(variant_list.id_strs().collect::<Vec<_>>(), ["v1"]);
        assert_eq!(variant_list.provenance().kind, VariantListSourceKind::File);
        assert_eq!(variant_list.provenance().path, variants.to_string_lossy());
        assert_eq!(variant_list.provenance().resolved_file_count, 1);
        assert_eq!(cfg.chromosomes, vec!["chr21".to_string()]);
    }

    #[test]
    fn a_directory_that_is_not_a_prune_root_is_refused() {
        let dir = tempfile::tempdir().unwrap();
        let plain = dir.path().to_string_lossy().into_owned();
        let mut a = GrmArgs::with_required_paths("/nonexistent/g.roar", "/tmp/out");
        a.variants = Some(plain.clone());
        let err = grm_config_from_args(a, &budget(1)).expect_err("a plain directory must fail");
        assert!(
            err.to_string().starts_with(&format!(
                "--variants '{plain}' is a directory but not an ld-prune"
            )),
            "got: {err}"
        );
    }

    #[test]
    fn parses_valid_grm_part() {
        assert_eq!(super::parse_grm_part("2/4").unwrap(), (2, 4));
        assert_eq!(super::parse_grm_part("1/1").unwrap(), (1, 1));
        assert_eq!(super::parse_grm_part(" 3 / 5 ").unwrap(), (3, 5));
    }

    #[test]
    fn rejects_malformed_grm_part() {
        assert!(super::parse_grm_part("2").is_err()); // missing /K
        assert!(super::parse_grm_part("0/4").is_err()); // P == 0
        assert!(super::parse_grm_part("5/4").is_err()); // P > K
        assert!(super::parse_grm_part("2/0").is_err()); // K == 0
        assert!(super::parse_grm_part("a/b").is_err()); // non-numeric
    }

    #[test]
    fn grm_part_flows_into_config() {
        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.compute_mode = "dense".to_string();
        a.grm_part = Some("2/3".to_string());
        a.grm_band_rows = 4096;
        let cfg = grm_config_from_args(a, &budget(1)).expect("valid grm-part");
        assert_eq!(cfg.grm_part, Some((2, 3)));
        assert_eq!(cfg.grm_band_rows, 4096);
    }

    #[test]
    fn rejects_grm_part_k_gt_1_mixing_parquet_and_gcta_bin() {
        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.compute_mode = "dense".to_string();
        a.grm_part = Some("1/2".to_string());
        a.no_cutoff = true;
        a.output_formats = "parquet,gcta-bin".to_string();
        let err = grm_config_from_args(a, &budget(1))
            .expect_err("mixing parquet with gcta-bin under tiling must be rejected");
        assert!(err.to_string().contains("cannot mix"), "got: {err}");
    }

    #[test]
    fn accepts_grm_part_k_gt_1_gcta_bin_with_no_cutoff() {
        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.compute_mode = "dense".to_string();
        a.grm_part = Some("1/2".to_string());
        a.no_cutoff = true;
        a.output_formats = "gcta-bin".to_string();
        let cfg = grm_config_from_args(a, &budget(1))
            .expect("gcta-bin tiling with --no-cutoff must be accepted");
        assert_eq!(cfg.grm_part, Some((1, 2)));
        assert!(cfg.relatedness_cutoff.is_none());
    }

    #[test]
    fn rejects_grm_part_k_gt_1_gcta_bin_without_no_cutoff() {
        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.compute_mode = "dense".to_string();
        a.grm_part = Some("1/2".to_string());
        a.no_cutoff = false;
        a.output_formats = "gcta-bin".to_string();
        let err =
            grm_config_from_args(a, &budget(1)).expect_err("gcta-bin tiling requires --no-cutoff");
        assert!(err.to_string().contains("no-cutoff"), "got: {err}");
    }

    #[test]
    fn accepts_grm_part_k_gt_1_gcta_sp_with_cutoff() {
        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.compute_mode = "dense".to_string();
        a.grm_part = Some("2/4".to_string());
        a.output_formats = "gcta-sp".to_string();
        let cfg = grm_config_from_args(a, &budget(1))
            .expect("gcta-sp tiling with a cutoff must be accepted");
        assert_eq!(cfg.grm_part, Some((2, 4)));
        assert!(cfg.relatedness_cutoff.is_some());
    }

    #[test]
    fn rejects_grm_part_k_gt_1_with_saige_mtx() {
        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.compute_mode = "dense".to_string();
        a.grm_part = Some("1/2".to_string());
        a.output_formats = "saige-mtx".to_string();
        let err = grm_config_from_args(a, &budget(1))
            .expect_err("saige-mtx with tiled parts must be rejected");
        assert!(err.to_string().contains("saige-mtx"), "got: {err}");
    }

    #[test]
    fn rejects_grm_part_k_gt_1_parquet_with_no_cutoff() {
        let mut a = GrmArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.compute_mode = "dense".to_string();
        a.grm_part = Some("1/2".to_string());
        a.no_cutoff = true;
        a.output_formats = "parquet".to_string();
        let err = grm_config_from_args(a, &budget(1))
            .expect_err("parquet tiling with --no-cutoff must be rejected");
        assert!(err.to_string().contains("no-cutoff"), "got: {err}");
    }
}
