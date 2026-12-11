use std::collections::HashMap;

use crate::entities::WgrError;
use empiroar_storage::backend::read_text_file;
use empiroar_storage::StorageBackend;

/// Header written at the top of every fold assignments TSV.
pub const FOLD_ASSIGNMENTS_HEADER: &str = "phenotype_id\tfold_k\tn_samples\tsample_ids";

/// Subdirectory under the run output root where fold assignment TSVs are written.
pub const FOLD_ASSIGNMENTS_DIR: &str = "fold_assignments";

/// Per-phenotype fold data loaded from a prior run's TSV.
#[derive(Debug, Clone)]
pub struct LoadedPhenotypeFoldData {
    /// Number of valid samples per fold.
    pub cv_sizes: Vec<usize>,
    /// Valid sample indices (union-space) per fold.
    pub valid_indices_per_fold: Vec<Vec<usize>>,
}

/// Result of loading per-phenotype fold assignments from a prior run's TSV.
#[derive(Debug)]
pub struct LoadedPerPhenotypeFolds {
    /// Per-phenotype fold data keyed by phenotype ID.
    pub phenotype_folds: HashMap<String, LoadedPhenotypeFoldData>,
}

/// One row of the per-(phenotype, fold) drop report assembled by the loader
/// when the TSV references sample IDs that are absent from the current
/// intersection. Used purely to build a single descriptive error message; not
/// part of any happy-path return.
#[derive(Debug)]
struct DropReport {
    phenotype_id: String,
    fold_k: u16,
    declared_n: usize,
    dropped_count: usize,
    example_dropped: Vec<String>,
}

/// Render the drop report into a single error message. Caps the per-row
/// example list and the total number of rows shown so the error stays
/// readable even when many phenotypes drift.
fn format_drop_report(drops: &[DropReport]) -> String {
    const MAX_ROWS: usize = 20;
    let total_dropped: usize = drops.iter().map(|d| d.dropped_count).sum();
    let total_rows = drops.len();

    let mut msg = format!(
        "Loaded fold assignments contain {} sample IDs across {} (phenotype, fold) row(s) that are absent from the current sample intersection. \
         This indicates the sample set drifted between the emit run and the load run; loading would silently skew per-phenotype validity masks and corrupt LOCO offsets. \
         Re-emit folds against the current intersection (or align the inputs) and retry.",
        total_dropped, total_rows
    );

    msg.push_str("\nPer-row drop summary:");
    for d in drops.iter().take(MAX_ROWS) {
        msg.push_str(&format!(
            "\n  pheno='{}' fold={} declared_n={} dropped={} examples=[{}]",
            d.phenotype_id,
            d.fold_k,
            d.declared_n,
            d.dropped_count,
            d.example_dropped.join(", ")
        ));
    }
    if total_rows > MAX_ROWS {
        msg.push_str(&format!(
            "\n  ... ({} additional row(s) suppressed)",
            total_rows - MAX_ROWS
        ));
    }
    msg
}

/// Relative path emitted for one cohort's fold assignments TSV.
///
/// The sample-set id is part of the filename. A multi-cohort run shares one
/// `run_id`, and a later cohort must not truncate an earlier cohort's file.
pub fn fold_assignments_rel_path(run_id: &str, sample_set_id: &str) -> String {
    format!(
        "{}/fold_assignments__{}__{}.tsv",
        FOLD_ASSIGNMENTS_DIR, run_id, sample_set_id
    )
}

/// Render per-phenotype fold sample IDs to the fold assignments TSV text.
///
/// Pure function: no I/O. Phenotypes are emitted in lexicographic order and
/// folds in `0..k` order. Sample IDs within a fold are preserved in their
/// given order so round-trip parsing returns identical union-space indices.
pub fn render_fold_assignments_tsv(
    per_phenotype_fold_sample_ids: &HashMap<String, Vec<Vec<String>>>,
) -> String {
    let mut phenotype_ids: Vec<&String> = per_phenotype_fold_sample_ids.keys().collect();
    phenotype_ids.sort();

    let mut lines = Vec::with_capacity(1 + phenotype_ids.len() * 5);
    lines.push(FOLD_ASSIGNMENTS_HEADER.to_string());
    for phenotype_id in phenotype_ids {
        let folds = &per_phenotype_fold_sample_ids[phenotype_id];
        for (k, sample_ids) in folds.iter().enumerate() {
            lines.push(format!(
                "{}\t{}\t{}\t{}",
                phenotype_id,
                k,
                sample_ids.len(),
                sample_ids.join(",")
            ));
        }
    }

    let mut content = lines.join("\n");
    content.push('\n');
    content
}

/// Write the fold assignments TSV for a WGR run to storage.
///
/// Returns `Ok(Some(rel_path))` with the stable relative path when any fold
/// data was provided, or `Ok(None)` when the input map is empty (matches the
/// runner's "skip emission" semantics when no phenotype captured folds).
pub fn write_fold_assignments_tsv(
    storage: &dyn StorageBackend,
    root_dir: &str,
    run_id: &str,
    sample_set_id: &str,
    per_phenotype_fold_sample_ids: &HashMap<String, Vec<Vec<String>>>,
) -> Result<Option<String>, WgrError> {
    if per_phenotype_fold_sample_ids.is_empty() {
        return Ok(None);
    }

    let fold_dir = storage.join_path(root_dir, FOLD_ASSIGNMENTS_DIR);
    storage.create_dir_all(&fold_dir).map_err(|e| {
        WgrError::IoError(format!(
            "Failed to create fold_assignments directory: {}",
            e
        ))
    })?;

    let rel_path = fold_assignments_rel_path(run_id, sample_set_id);
    let filename = rel_path
        .rsplit_once('/')
        .map(|(_, name)| name)
        .unwrap_or(rel_path.as_str());
    let full_path = storage.join_path(&fold_dir, filename);

    let content = render_fold_assignments_tsv(per_phenotype_fold_sample_ids);
    storage
        .write_file(&full_path, content.into_bytes())
        .map_err(|e| WgrError::IoError(format!("Failed to write fold assignments TSV: {}", e)))?;

    Ok(Some(rel_path))
}

/// Parse the fold assignments TSV emitted by `--emit-fold-assignments` and
/// return per-phenotype fold data with union-space indices.
///
/// Each phenotype retains its own fold assignment (different phenotypes may
/// have different valid sample sets and therefore different fold sizes).
/// Sample IDs from the TSV are mapped to union-space indices via
/// `current_sample_ids`.
///
/// Strict membership: every sample ID in the TSV must exist in
/// `current_sample_ids`. If any ID is missing, this function returns
/// `Err(WgrError::InvalidInput)` listing per-phenotype/per-fold drop counts
/// and a sample of the missing IDs. Silent drops are not allowed because they
/// indicate sample-set drift between the emit run and the load run, which
/// would corrupt downstream LOCO offsets without any signal to the operator.
///
/// # Arguments
///
/// * `path` — the TSV to read; a `gs://`/`s3://` prefix selects the
///   object-store reader, anything else the local one.
/// * `current_sample_ids` — the cohort the fold indices must resolve against.
///
/// A remote `path` consumes the process's accepted storage policy (the
/// shared owner's remote reader); a local path never consults the owner.
pub fn load_per_phenotype_fold_assignments(
    path: &str,
    current_sample_ids: &[String],
) -> Result<LoadedPerPhenotypeFolds, WgrError> {
    let content = read_text_file(path).map_err(|e| {
        WgrError::IoError(format!(
            "Failed to read fold assignments from {}: {}",
            path, e
        ))
    })?;

    let id_to_index: HashMap<&str, usize> = current_sample_ids
        .iter()
        .enumerate()
        .map(|(i, id)| (id.as_str(), i))
        .collect();

    // phenotype_id -> fold_k -> list of union-space indices (in TSV order,
    // filtered to current sample set).
    let mut pheno_fold_indices: HashMap<String, Vec<(u16, Vec<usize>)>> = HashMap::new();
    // Per-(pheno, fold) report of samples present in the TSV but absent from
    // `current_sample_ids`. Hard-fail if any drops occurred.
    let mut drops: Vec<DropReport> = Vec::new();
    const MAX_EXAMPLE_IDS: usize = 5;

    let mut lines = content.lines();
    let header = lines
        .next()
        .ok_or_else(|| WgrError::InvalidInput("Fold assignments file is empty".to_string()))?;
    if !header.starts_with("phenotype_id\tfold_k") {
        return Err(WgrError::InvalidInput(format!(
            "Unexpected header in fold assignments file: {}",
            header
        )));
    }

    for line in lines {
        if line.is_empty() {
            continue;
        }
        let cols: Vec<&str> = line.split('\t').collect();
        if cols.len() < 4 {
            return Err(WgrError::InvalidInput(format!(
                "Malformed fold assignments line (expected 4 tab-separated columns): {}",
                line
            )));
        }
        let phenotype_id = cols[0].to_string();
        let fold_k: u16 = cols[1]
            .parse()
            .map_err(|_| WgrError::InvalidInput(format!("Invalid fold_k value: {}", cols[1])))?;
        let declared_n: usize = cols[2].parse().map_err(|_| {
            WgrError::InvalidInput(format!(
                "Invalid n_samples value '{}' for phenotype '{}' fold {}",
                cols[2], phenotype_id, fold_k
            ))
        })?;

        let mut fold_indices = Vec::new();
        let mut example_dropped: Vec<String> = Vec::new();
        let mut dropped_count = 0usize;
        let mut parsed_count = 0usize;
        for sample_id in cols[3].split(',') {
            let sample_id = sample_id.trim();
            if sample_id.is_empty() {
                continue;
            }
            parsed_count += 1;
            match id_to_index.get(sample_id) {
                Some(&idx) => fold_indices.push(idx),
                None => {
                    dropped_count += 1;
                    if example_dropped.len() < MAX_EXAMPLE_IDS {
                        example_dropped.push(sample_id.to_string());
                    }
                }
            }
        }

        if parsed_count != declared_n {
            return Err(WgrError::InvalidInput(format!(
                "Malformed fold assignments line for phenotype '{}' fold {}: declared n_samples={} but parsed {} sample IDs",
                phenotype_id, fold_k, declared_n, parsed_count
            )));
        }
        if dropped_count > 0 {
            drops.push(DropReport {
                phenotype_id: phenotype_id.clone(),
                fold_k,
                declared_n,
                dropped_count,
                example_dropped,
            });
        }

        pheno_fold_indices
            .entry(phenotype_id)
            .or_default()
            .push((fold_k, fold_indices));
    }

    if !drops.is_empty() {
        return Err(WgrError::InvalidInput(format_drop_report(&drops)));
    }

    if pheno_fold_indices.is_empty() {
        return Err(WgrError::InvalidInput(
            "Fold assignments file contains no sample assignments".to_string(),
        ));
    }

    let mut phenotype_folds = HashMap::new();
    for (pheno_id, mut fold_entries) in pheno_fold_indices {
        fold_entries.sort_by_key(|(k, _)| *k);
        let n_folds = fold_entries
            .last()
            .map(|(k, _)| *k as usize + 1)
            .unwrap_or(0);

        let mut valid_indices_per_fold = vec![Vec::new(); n_folds];
        for (k, indices) in fold_entries {
            valid_indices_per_fold[k as usize] = indices;
        }

        let cv_sizes: Vec<usize> = valid_indices_per_fold.iter().map(|v| v.len()).collect();
        let total: usize = cv_sizes.iter().sum();
        if total == 0 {
            continue;
        }

        phenotype_folds.insert(
            pheno_id,
            LoadedPhenotypeFoldData {
                cv_sizes,
                valid_indices_per_fold,
            },
        );
    }

    if phenotype_folds.is_empty() {
        return Err(WgrError::InvalidInput(
            "No samples from the loaded fold assignments exist in the current sample intersection"
                .to_string(),
        ));
    }

    Ok(LoadedPerPhenotypeFolds { phenotype_folds })
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;
    use tempfile::NamedTempFile;

    fn write_tsv(content: &str) -> NamedTempFile {
        let mut f = NamedTempFile::new().unwrap();
        f.write_all(content.as_bytes()).unwrap();
        f.flush().unwrap();
        f
    }

    #[test]
    fn test_basic_per_phenotype_load() {
        let tsv = write_tsv(
            "phenotype_id\tfold_k\tn_samples\tsample_ids\n\
             P1\t0\t2\tA,B\n\
             P1\t1\t2\tC,D\n\
             P1\t2\t1\tE\n",
        );
        let current = vec!["A".into(), "B".into(), "C".into(), "D".into(), "E".into()];
        let result =
            load_per_phenotype_fold_assignments(tsv.path().to_str().unwrap(), &current).unwrap();

        let p1 = &result.phenotype_folds["P1"];
        assert_eq!(p1.cv_sizes, vec![2, 2, 1]);
        assert_eq!(p1.valid_indices_per_fold[0], vec![0, 1]); // A=0, B=1
        assert_eq!(p1.valid_indices_per_fold[1], vec![2, 3]); // C=2, D=3
        assert_eq!(p1.valid_indices_per_fold[2], vec![4]); // E=4
    }

    #[test]
    fn test_multi_phenotype_different_folds() {
        let tsv = write_tsv(
            "phenotype_id\tfold_k\tn_samples\tsample_ids\n\
             P1\t0\t2\tA,B\n\
             P1\t1\t1\tC\n\
             P2\t0\t1\tB\n\
             P2\t1\t2\tC,D\n",
        );
        let current = vec!["A".into(), "B".into(), "C".into(), "D".into()];
        let result =
            load_per_phenotype_fold_assignments(tsv.path().to_str().unwrap(), &current).unwrap();

        assert_eq!(result.phenotype_folds.len(), 2);

        let p1 = &result.phenotype_folds["P1"];
        assert_eq!(p1.cv_sizes, vec![2, 1]);

        let p2 = &result.phenotype_folds["P2"];
        assert_eq!(p2.cv_sizes, vec![1, 2]);
        assert_eq!(p2.valid_indices_per_fold[0], vec![1]); // B=1
        assert_eq!(p2.valid_indices_per_fold[1], vec![2, 3]); // C=2, D=3
    }

    #[test]
    fn test_hard_fails_when_loaded_samples_not_in_current() {
        let tsv = write_tsv(
            "phenotype_id\tfold_k\tn_samples\tsample_ids\n\
             P1\t0\t3\tA,B,GONE\n\
             P1\t1\t1\tC\n",
        );
        let current = vec!["A".into(), "C".into(), "B".into()];
        let err = load_per_phenotype_fold_assignments(tsv.path().to_str().unwrap(), &current)
            .unwrap_err();
        let msg = format!("{}", err);
        assert!(
            msg.contains("sample set drifted"),
            "expected drift error, got: {}",
            msg
        );
        assert!(
            msg.contains("pheno='P1'"),
            "expected per-row summary, got: {}",
            msg
        );
        assert!(
            msg.contains("GONE"),
            "expected dropped id example, got: {}",
            msg
        );
    }

    #[test]
    fn test_hard_fails_when_declared_n_disagrees_with_parsed() {
        let tsv = write_tsv(
            "phenotype_id\tfold_k\tn_samples\tsample_ids\n\
             P1\t0\t5\tA,B\n",
        );
        let current = vec!["A".into(), "B".into()];
        let err = load_per_phenotype_fold_assignments(tsv.path().to_str().unwrap(), &current)
            .unwrap_err();
        let msg = format!("{}", err);
        assert!(
            msg.contains("declared n_samples=5") && msg.contains("parsed 2"),
            "expected n_samples mismatch error, got: {}",
            msg
        );
    }

    #[test]
    fn test_empty_file_errors() {
        let tsv = write_tsv("");
        let current = vec!["A".into()];
        assert!(
            load_per_phenotype_fold_assignments(tsv.path().to_str().unwrap(), &current).is_err()
        );
    }

    #[test]
    fn test_no_overlapping_samples_errors() {
        let tsv = write_tsv(
            "phenotype_id\tfold_k\tn_samples\tsample_ids\n\
             P1\t0\t1\tX\n",
        );
        let current = vec!["A".into(), "B".into()];
        let err = load_per_phenotype_fold_assignments(tsv.path().to_str().unwrap(), &current)
            .unwrap_err();
        let msg = format!("{}", err);
        // Strict loader now hard-fails on the first drop, so we hit the drift
        // path before the "no samples after filtering" fallback. Keep this
        // case as evidence that no-overlap remains an error.
        assert!(
            msg.contains("sample set drifted"),
            "expected drift error, got: {}",
            msg
        );
    }

    // -----------------------------------------------------------------------
    // Render / write / round-trip tests
    // -----------------------------------------------------------------------

    fn folds(pairs: &[(&str, &[&[&str]])]) -> HashMap<String, Vec<Vec<String>>> {
        pairs
            .iter()
            .map(|(id, groups)| {
                let v: Vec<Vec<String>> = groups
                    .iter()
                    .map(|g| g.iter().map(|s| (*s).to_string()).collect())
                    .collect();
                ((*id).to_string(), v)
            })
            .collect()
    }

    #[test]
    fn test_render_header_and_ordering() {
        let input = folds(&[
            ("P2", &[&["X"], &["Y", "Z"]]),
            ("P1", &[&["A", "B"], &["C"]]),
        ]);
        let expected = "phenotype_id\tfold_k\tn_samples\tsample_ids\n\
                        P1\t0\t2\tA,B\n\
                        P1\t1\t1\tC\n\
                        P2\t0\t1\tX\n\
                        P2\t1\t2\tY,Z\n";
        assert_eq!(render_fold_assignments_tsv(&input), expected);
    }

    #[test]
    fn test_render_empty_fold() {
        let input = folds(&[("P1", &[&["A"], &[]])]);
        let expected = "phenotype_id\tfold_k\tn_samples\tsample_ids\n\
                        P1\t0\t1\tA\n\
                        P1\t1\t0\t\n";
        assert_eq!(render_fold_assignments_tsv(&input), expected);
    }

    #[test]
    fn test_render_parse_round_trip() {
        let input = folds(&[
            ("PheA", &[&["s1", "s2"], &["s3"], &["s4", "s5"]]),
            ("PheB", &[&["s2", "s5"], &["s1", "s3", "s4"]]),
        ]);
        let rendered = render_fold_assignments_tsv(&input);

        let tsv = write_tsv(&rendered);
        let current: Vec<String> = (1..=5).map(|i| format!("s{}", i)).collect();
        let result =
            load_per_phenotype_fold_assignments(tsv.path().to_str().unwrap(), &current).unwrap();

        let a = &result.phenotype_folds["PheA"];
        assert_eq!(a.cv_sizes, vec![2, 1, 2]);
        assert_eq!(a.valid_indices_per_fold[0], vec![0, 1]); // s1, s2
        assert_eq!(a.valid_indices_per_fold[1], vec![2]); // s3
        assert_eq!(a.valid_indices_per_fold[2], vec![3, 4]); // s4, s5

        let b = &result.phenotype_folds["PheB"];
        assert_eq!(b.cv_sizes, vec![2, 3]);
        assert_eq!(b.valid_indices_per_fold[0], vec![1, 4]); // s2, s5
        assert_eq!(b.valid_indices_per_fold[1], vec![0, 2, 3]); // s1, s3, s4
    }

    #[test]
    fn test_write_creates_expected_relpath() {
        use empiroar_storage::LocalStorageBackend;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let root = dir.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let run_id = "rid_abc";
        let input = folds(&[("P1", &[&["A", "B"], &["C"]])]);

        let rel = write_fold_assignments_tsv(&storage, root, run_id, "all_samples", &input)
            .unwrap()
            .expect("non-empty map should produce rel_path");
        assert_eq!(rel, fold_assignments_rel_path(run_id, "all_samples"));

        let full = dir.path().join(&rel);
        let written = std::fs::read_to_string(&full).unwrap();
        assert_eq!(written, render_fold_assignments_tsv(&input));
    }

    #[test]
    fn two_sample_sets_write_distinct_fold_files() {
        use empiroar_storage::LocalStorageBackend;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let root = dir.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let left = folds(&[("P1", &[&["A"], &["B"]])]);
        let right = folds(&[("P1", &[&["C"], &["D"]])]);

        let left_rel = write_fold_assignments_tsv(&storage, root, "rid", "LEFT", &left).unwrap();
        let right_rel = write_fold_assignments_tsv(&storage, root, "rid", "RIGHT", &right).unwrap();
        assert_ne!(left_rel, right_rel);

        let left_body = std::fs::read_to_string(dir.path().join(left_rel.unwrap())).unwrap();
        let right_body = std::fs::read_to_string(dir.path().join(right_rel.unwrap())).unwrap();
        assert_eq!(left_body, render_fold_assignments_tsv(&left));
        assert_eq!(right_body, render_fold_assignments_tsv(&right));
        assert!(left_body.contains("A"));
        assert!(!left_body.contains("C"));
    }

    #[test]
    fn test_write_noop_on_empty_map() {
        use empiroar_storage::LocalStorageBackend;
        use tempfile::TempDir;

        let dir = TempDir::new().unwrap();
        let root = dir.path().to_str().unwrap();
        let storage = LocalStorageBackend::new();
        let empty: HashMap<String, Vec<Vec<String>>> = HashMap::new();

        let rel = write_fold_assignments_tsv(&storage, root, "rid", "all_samples", &empty).unwrap();
        assert!(rel.is_none());
        assert!(!dir.path().join(FOLD_ASSIGNMENTS_DIR).exists());
    }

    #[test]
    fn test_from_cv_sizes_matches_new() {
        use crate::loco_generator::SharedCVFoldAssignment;

        let from_new = SharedCVFoldAssignment::new(100, 5).unwrap();
        let from_sizes = SharedCVFoldAssignment::from_cv_sizes(from_new.cv_sizes.clone());

        assert_eq!(from_sizes.cv_sizes, from_new.cv_sizes);
        assert_eq!(from_sizes.fold_starts, from_new.fold_starts);
        assert_eq!(from_sizes.sample_fold, from_new.sample_fold);
        assert_eq!(from_sizes.n_folds, from_new.n_folds);
        assert_eq!(from_sizes.n_samples, from_new.n_samples);
    }
}
