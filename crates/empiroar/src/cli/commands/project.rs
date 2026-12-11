//! Map `ProjectArgs` (clap) to `empiroar_genetic_utils::ProjectionConfig`.

use std::error::Error;

use empiroar_genetic_utils::{IdListProvenance, ProjectionConfig};
use empiroar_identity::sample_set_config::read_sample_ids_from_file;
use empiroar_runtime::run_metadata::RunAnnotations;

use crate::cli::args::ProjectArgs;

pub(crate) fn projection_config_from_args(
    a: ProjectArgs,
    threads: &empiroar_settings::Sourced<u32>,
) -> Result<ProjectionConfig, Box<dyn Error>> {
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

    let (reference_sample_ids, reference_sample_list) = match a.reference_sample_list.as_deref() {
        Some(path) => {
            let ids = read_sample_ids_from_file(path)?;
            let provenance = IdListProvenance::new(path, ids.len());
            (Some(ids), Some(provenance))
        }
        None => (None, None),
    };

    // Config-boundary validation: reject a `sample_set_id` that would corrupt
    // the Hive partition layout before any compute starts. Mirrors the WGR
    // boundary check.
    empiroar_storage::partition_encoding::build_partition_segment(
        empiroar_storage::partition_columns::SAMPLE_SET_ID,
        &a.sample_set_id,
    )
    .map_err(|e| format!("Invalid sample_set_id '{}': {e}", a.sample_set_id))?;

    let mut config = ProjectionConfig::with_required_paths(
        a.genetic_data.clone(),
        a.loadings.clone(),
        a.output.clone(),
    );
    // Materialize the resolved budget instead of passing a raw Option
    // through: the domain's own `num_cpus` default must not silently
    // disagree with the budget that sized the global pool.
    config.num_threads = Some(crate::cli::common::effective_thread_count(threads));
    config.sample_set_id = a.sample_set_id.clone();
    config.sample_ids = sample_ids;
    config.sample_list = sample_list;
    config.block_size = a.block_size;
    config.reference_genetic_data_path = a.reference_genetic_data.clone();
    config.reference_sample_ids = reference_sample_ids;
    config.reference_sample_list = reference_sample_list;
    config.write_mode = a.write_mode;
    config.annotations = RunAnnotations::try_from(&a.annotations)?;

    Ok(config)
}

#[cfg(test)]
mod tests {
    use super::projection_config_from_args;
    use crate::cli::args::ProjectArgs;
    use empiroar_settings::{Source, Sourced};

    /// An explicit-tier resolved thread budget — the mapping's parameter
    /// shape.
    fn budget(count: u32) -> empiroar_settings::Sourced<u32> {
        empiroar_settings::Sourced::new(count, empiroar_settings::Source::Explicit)
    }

    #[test]
    fn rejects_sample_set_id_with_disallowed_char() {
        let mut a = ProjectArgs::with_required_paths("/tmp/g", "/tmp/loadings", "/tmp/out");
        a.sample_set_id = "EUR/x".to_string();
        let err = projection_config_from_args(a, &budget(1))
            .expect_err("sample_set_id with '/' must be rejected at the config boundary");
        assert!(
            err.to_string().contains("EUR/x"),
            "error should name the offending value, got: {err}"
        );
    }

    #[test]
    fn accepts_valid_sample_set_id() {
        let mut a = ProjectArgs::with_required_paths("/tmp/g", "/tmp/loadings", "/tmp/out");
        a.sample_set_id = "EUR".to_string();
        let cfg = projection_config_from_args(a, &budget(1)).expect("valid sample_set_id");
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
        let mut a = ProjectArgs::with_required_paths("/tmp/g", "/tmp/loadings", "/tmp/out");
        a.reference_sample_list = Some(samples.to_string_lossy().into_owned());
        let cfg = projection_config_from_args(a, &budget(1)).expect("fam list parses");
        assert_eq!(
            cfg.reference_sample_ids.as_deref(),
            Some(
                [
                    "SAMPLE_B".to_owned(),
                    "IND1#note".to_owned(),
                    "SAMPLE_A".to_owned(),
                ]
                .as_slice()
            )
        );
    }

    #[test]
    fn a_reference_list_keeps_a_trailing_comment_as_column_two() {
        let dir = tempfile::tempdir().unwrap();
        let samples = dir.path().join("reference.fam");
        std::fs::write(&samples, "S4  # missing here\nFAM1 SAMPLE_B 0 0 1 -9\n").unwrap();
        let mut a = ProjectArgs::with_required_paths("/tmp/g", "/tmp/loadings", "/tmp/out");
        a.reference_sample_list = Some(samples.to_string_lossy().into_owned());
        let cfg = projection_config_from_args(a, &budget(1)).expect("reference list parses");
        assert_eq!(
            cfg.reference_sample_ids.as_deref(),
            Some(["#".to_owned(), "SAMPLE_B".to_owned()].as_slice())
        );
    }

    #[test]
    fn query_and_reference_lists_keep_path_and_count() {
        let dir = tempfile::tempdir().unwrap();
        let query = dir.path().join("query.txt");
        let reference = dir.path().join("reference.txt");
        std::fs::write(&query, "q1\n").unwrap();
        std::fs::write(&reference, "r1\nr2\nr3\n").unwrap();

        let mut a = ProjectArgs::with_required_paths("/tmp/g", "/tmp/loadings", "/tmp/out");
        a.sample_list = Some(query.to_string_lossy().into_owned());
        a.reference_sample_list = Some(reference.to_string_lossy().into_owned());
        let cfg = projection_config_from_args(a, &Sourced::new(1, Source::Explicit))
            .expect("lists parse");

        assert_eq!(cfg.sample_list.expect("query provenance").count, 1);
        assert_eq!(
            cfg.reference_sample_list
                .expect("reference provenance")
                .count,
            3
        );
        assert_eq!(cfg.reference_sample_ids.as_ref().map(Vec::len), Some(3));
    }
}
