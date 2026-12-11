//! Map `KingArgs` (clap) to `empiroar_genetic_utils::KingConfig`.

use std::error::Error;

use empiroar_genetic_utils::{KingConfig, PairRestriction};
use empiroar_identity::sample_set_config::read_sample_ids_from_file;
use empiroar_storage::read_text_file;

use crate::cli::args::KingArgs;
use crate::cli::common::parse_chromosomes_from_opt;

fn read_variant_list_file(path: &str) -> Result<Vec<String>, Box<dyn Error>> {
    let content = read_text_file(path)
        .map_err(|e| format!("Failed to read --variants file '{}': {}", path, e))?;
    let mut ids = Vec::new();
    for line in content.lines() {
        let line = line.trim();
        if line.is_empty() || line.starts_with('#') || line.starts_with("//") {
            continue;
        }
        ids.push(line.to_string());
    }
    if ids.is_empty() {
        return Err(format!("--variants file '{}' contained no variant IDs", path).into());
    }
    Ok(ids)
}

pub(crate) fn king_config_from_args(
    a: KingArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<KingConfig, Box<dyn Error>> {
    if !a.make_king_table && !a.make_king && a.king_cutoff.is_none() {
        return Err(
            "nothing to write: enable --make-king-table, --make-king, and/or --king-cutoff".into(),
        );
    }
    if a.king_memory_mib == Some(0) {
        return Err("--king-memory-mib must be > 0".into());
    }

    let chromosomes = parse_chromosomes_from_opt(a.target_chromosomes.clone())?;

    // Remote list paths consume the storage policy the entry funnel
    // accepted; local paths stay setup-free.
    let sample_ids = match a.sample_list.as_deref() {
        Some(path) => Some(read_sample_ids_from_file(path)?),
        None => None,
    };

    let variants = match a.variants.as_deref() {
        Some(path) => Some(read_variant_list_file(path)?),
        None => None,
    };

    let pair_restriction = if a.concordance_check {
        PairRestriction::SameSample
    } else if a.rel_check {
        PairRestriction::SameFamily
    } else {
        PairRestriction::All
    };

    empiroar_storage::partition_encoding::build_partition_segment(
        empiroar_storage::partition_columns::SAMPLE_SET_ID,
        &a.sample_set_id,
    )
    .map_err(|e| format!("Invalid sample_set_id '{}': {e}", a.sample_set_id))?;

    let mut config = KingConfig::with_required_paths(a.genetic_data.clone(), a.output.clone());
    // Materialize the resolved budget instead of passing a raw Option
    // through: the domain's own `num_cpus` default must not silently
    // disagree with the budget that sized the global pool.
    config.num_threads = Some(crate::cli::common::effective_thread_count(threads));
    config.sample_set_id = a.sample_set_id.clone();
    config.sample_ids = sample_ids;
    config.chromosomes = chromosomes;
    config.variants = variants;
    config.block_size = a.block_size;
    config.make_table = a.make_king_table;
    config.make_matrix = a.make_king;
    config.king_cutoff = a.king_cutoff;
    config.table_filter = a.king_table_filter;
    config.pair_budget_mib = a.king_memory_mib;
    config.report_counts = a.counts;
    config.pair_restriction = pair_restriction;
    config.write_mode = a.write_mode;

    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::king_config_from_args;
    use crate::cli::args::KingArgs;

    /// An explicit-tier resolved thread budget — the mapping's parameter
    /// shape.
    fn budget(count: u32) -> empiroar_settings::Sourced<u32> {
        empiroar_settings::Sourced::new(count, empiroar_settings::Source::Explicit)
    }

    #[test]
    fn rejects_sample_set_id_with_disallowed_char() {
        let mut a = KingArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.sample_set_id = "EUR/x".to_string();
        let err = king_config_from_args(a, &budget(1))
            .expect_err("sample_set_id with '/' must be rejected at the config boundary");
        assert!(
            err.to_string().contains("EUR/x"),
            "error should name the offending value, got: {err}"
        );
    }

    #[test]
    fn rejects_zero_pair_budget() {
        let mut a = KingArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.king_memory_mib = Some(0);
        a.king_table_filter = Some(0.0442);
        let err = king_config_from_args(a, &budget(1)).expect_err("zero budget");
        assert!(err.to_string().contains("--king-memory-mib"), "{err}");
    }

    #[test]
    fn accepts_valid_sample_set_id() {
        let mut a = KingArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.sample_set_id = "EUR".to_string();
        let cfg = king_config_from_args(a, &budget(1)).expect("valid sample_set_id");
        assert_eq!(cfg.sample_set_id, "EUR");
        assert!(cfg.make_table);
        assert!(!cfg.make_matrix);
        assert!(!cfg.report_counts);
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
        let mut a = KingArgs::with_required_paths("/tmp/g", "/tmp/out");
        a.sample_list = Some(samples.to_string_lossy().into_owned());
        let cfg = king_config_from_args(a, &budget(1)).expect("fam list parses");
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
}
