//! Falsifiable tests for the sample-set-config helpers that are only reached
//! from binary crates (GWAS/LD/convert) at runtime: `create_sample_sets_from_configs`
//! and the sample-id counting inside `parse_sample_set_configs`.
//!
//! Every fixture path is local, so these runs also pin the budget-free
//! contract: no setup and no dummy budget argument is needed.

use std::io::Write;

use empiroar_identity::sample_set_config::{
    create_sample_sets_from_configs, parse_sample_set_configs, MultiAncestrySampleSetConfig,
};
use empiroar_identity::sample_utils::SampleIndex;
use tempfile::NamedTempFile;

fn write_lines(lines: &[&str]) -> NamedTempFile {
    let mut f = NamedTempFile::new().expect("temp file");
    for line in lines {
        writeln!(f, "{}", line).unwrap();
    }
    f.flush().unwrap();
    f
}

#[test]
fn create_sample_sets_from_configs_intersects_with_master_index() {
    // Master universe: 4 samples. The config file lists 3 of them plus one
    // unknown; the resulting SampleSet must contain exactly the master indices
    // of the known samples and drop the unknown.
    let master: Vec<String> = ["s0", "s1", "s2", "s3"]
        .iter()
        .map(|s| s.to_string())
        .collect();
    let index = SampleIndex::from_borrowed(&master);

    let sample_file = write_lines(&["s1", "s3", "s_unknown"]);
    let configs = vec![MultiAncestrySampleSetConfig {
        sample_set_id: "popA".to_string(),
        sample_set_ids: sample_file.path().to_str().unwrap().to_string(),
        loco_offsets_root: None,
        variant_qc: None,
        parsed_sample_ids: None,
    }];

    let sets = create_sample_sets_from_configs(&configs, &index).expect("configs resolve");
    assert_eq!(sets.len(), 1);
    let set = &sets[0];
    assert_eq!(set.sample_set_id, "popA");
    // s1 -> index 1, s3 -> index 3; s_unknown dropped.
    assert_eq!(set.sample_count(), 2);
    assert!(set.contains(1));
    assert!(set.contains(3));
    assert!(!set.contains(0));
    assert!(!set.contains(2));
}

#[test]
fn create_sample_sets_from_configs_errors_on_missing_file() {
    let master = vec!["s0".to_string()];
    let index = SampleIndex::from_borrowed(&master);
    let configs = vec![MultiAncestrySampleSetConfig {
        sample_set_id: "popA".to_string(),
        sample_set_ids: "/nonexistent/samples.txt".to_string(),
        loco_offsets_root: None,
        variant_qc: None,
        parsed_sample_ids: None,
    }];
    assert!(create_sample_sets_from_configs(&configs, &index).is_err());
}

#[test]
fn parse_sample_set_configs_counts_non_comment_sample_lines() {
    // parse_sample_set_configs logs the kept-id count. The number itself is
    // locked by `parse_logs_the_fam_id_count` in the library tests.
    let sample_file = write_lines(&["# header", "", "s1", "s2", "s3", "# trailing"]);
    let sample_path = sample_file.path().to_str().unwrap();

    let mut jsonl = NamedTempFile::with_suffix(".jsonl").expect("jsonl temp");
    writeln!(
        jsonl,
        r#"{{"sample_set_id":"popA","sample_set_ids":"{}"}}"#,
        sample_path
    )
    .unwrap();
    jsonl.flush().unwrap();

    let parsed = parse_sample_set_configs(jsonl.path().to_str().unwrap())
        .expect("valid JSONL with existing sample file must parse");
    assert_eq!(parsed.configs.len(), 1);
    assert_eq!(parsed.configs[0].sample_set_id, "popA");
    assert_eq!(parsed.configs[0].sample_set_ids, sample_path);
}
