//! Chromosome scope a LOCO offset load is allowed to read.

/// Where a resolved [`LocoLoadScope`] came from.
///
/// The origin is logged at the LOCO load boundary so the *effective* scope's
/// provenance is observable separately from the requested
/// `--target-chromosomes` configuration that the run's parameter report
/// records.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum LocoScopeOrigin {
    /// The explicit `--target-chromosomes` request, already resolved against
    /// the dataset's chromosomes.
    ExplicitFilter,
    /// The genotype dataset's chromosome metadata; no explicit request was
    /// configured.
    DatasetMetadata,
}

impl LocoScopeOrigin {
    /// Human-readable provenance label for the effective-scope log line.
    fn log_label(self) -> &'static str {
        match self {
            LocoScopeOrigin::ExplicitFilter => "explicit --target-chromosomes",
            LocoScopeOrigin::DatasetMetadata => "genotype dataset metadata",
        }
    }
}

/// The chromosome scope a LOCO offset load is restricted to, resolved at the
/// shared GWAS preparation boundary before any LOCO partition is read.
///
/// - [`Restricted`](LocoLoadScope::Restricted) — load exactly these
///   chromosomes.
/// - [`KnownEmpty`](LocoLoadScope::KnownEmpty) — the analysis can see no
///   chromosome, so no LOCO file may be read at all.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) enum LocoLoadScope {
    Restricted {
        chromosomes: Vec<String>,
        origin: LocoScopeOrigin,
    },
    KnownEmpty {
        origin: LocoScopeOrigin,
    },
}

impl LocoLoadScope {
    /// The chromosomes to hand [`super::LocoOffsetCache::open_source`], or
    /// `None` when no LOCO file may be read at all. Never empty.
    pub(crate) fn loader_chromosomes(&self) -> Option<&[String]> {
        match self {
            LocoLoadScope::Restricted { chromosomes, .. } => Some(chromosomes),
            LocoLoadScope::KnownEmpty { .. } => None,
        }
    }

    /// The single provenance line logged at the LOCO load boundary: the
    /// effective chromosome scope and where it came from, separate from the
    /// requested configuration that the run's parameter report records.
    pub(crate) fn provenance_log_line(&self) -> String {
        match self {
            LocoLoadScope::Restricted {
                chromosomes,
                origin,
            } => format!(
                "Effective LOCO chromosome scope: {} chromosome(s) {:?} (origin: {})",
                chromosomes.len(),
                chromosomes,
                origin.log_label(),
            ),
            LocoLoadScope::KnownEmpty { origin } => format!(
                "Effective LOCO chromosome scope: known-empty (origin: {}); skipping the LOCO \
                 offset load - no LOCO partition will be read",
                origin.log_label(),
            ),
        }
    }
}

/// Resolve the chromosome scope a LOCO offset load is allowed to read.
///
/// # Arguments
/// * `requested` — the `--target-chromosomes` request after it was resolved
///   against the dataset (empty = no explicit request), so every name is
///   canonical and present in the dataset.
/// * `dataset_chromosomes` — the genotype dataset's chromosomes, derived from
///   `metadata.json`'s file map alone; no genotype row is decoded to learn
///   the scope.
///
/// Rules:
/// * Request → the request itself, in requested order (a deterministic order
///   keeps the LOCO cache key byte-identical across conditioning rounds).
/// * No request → the dataset's chromosomes, or
///   [`KnownEmpty`](LocoLoadScope::KnownEmpty) when it has none.
pub(crate) fn resolve_loco_load_scope(
    requested: &[String],
    dataset_chromosomes: &[String],
) -> LocoLoadScope {
    if !requested.is_empty() {
        return LocoLoadScope::Restricted {
            chromosomes: requested.to_vec(),
            origin: LocoScopeOrigin::ExplicitFilter,
        };
    }
    match dataset_chromosomes {
        [] => LocoLoadScope::KnownEmpty {
            origin: LocoScopeOrigin::DatasetMetadata,
        },
        dataset => LocoLoadScope::Restricted {
            chromosomes: dataset.to_vec(),
            origin: LocoScopeOrigin::DatasetMetadata,
        },
    }
}

#[cfg(test)]
mod loco_scope_tests {
    use super::*;
    use crate::loco_offset_repo::{LocoCoverage, LocoOffsetCache, LocoSource};
    use polars::prelude::*;
    use std::fs;
    use std::sync::Arc;

    /// Invalid parquet bytes: opening a decoy partition fails the load, so a
    /// successful scoped load is direct proof the decoy was never opened.
    const DECOY_BYTES: &[u8] = b"decoy partition: not a parquet file";

    fn strings(values: &[&str]) -> Vec<String> {
        values.iter().map(|v| v.to_string()).collect()
    }

    // ---- resolve_loco_load_scope classification ----

    #[test]
    fn no_explicit_filter_restricts_to_the_dataset_chromosomes() {
        let scope = resolve_loco_load_scope(&[], &strings(&["chr1", "chr21"]));
        assert_eq!(
            scope,
            LocoLoadScope::Restricted {
                chromosomes: strings(&["chr1", "chr21"]),
                origin: LocoScopeOrigin::DatasetMetadata,
            }
        );
    }

    #[test]
    fn explicit_request_is_the_scope_in_requested_order() {
        let scope = resolve_loco_load_scope(
            &strings(&["chr21", "chr1"]),
            &strings(&["chr1", "chr21", "chr2"]),
        );
        assert_eq!(
            scope,
            LocoLoadScope::Restricted {
                chromosomes: strings(&["chr21", "chr1"]),
                origin: LocoScopeOrigin::ExplicitFilter,
            }
        );
    }

    #[test]
    fn dataset_with_no_chromosomes_is_known_empty() {
        let scope = resolve_loco_load_scope(&[], &[]);
        assert_eq!(
            scope,
            LocoLoadScope::KnownEmpty {
                origin: LocoScopeOrigin::DatasetMetadata,
            }
        );
    }

    // ---- provenance logging and the loader contract ----

    #[test]
    fn provenance_log_line_names_the_scope_and_its_origin() {
        let restricted = resolve_loco_load_scope(&[], &strings(&["chr1"]));
        let line = restricted.provenance_log_line();
        assert!(
            line.contains("chr1"),
            "line must name the chromosomes: {line}"
        );
        assert!(
            line.contains("genotype dataset metadata"),
            "line must name the origin: {line}"
        );

        let explicit = resolve_loco_load_scope(&strings(&["chr1"]), &strings(&["chr1"]));
        let line = explicit.provenance_log_line();
        assert!(
            line.contains("explicit --target-chromosomes"),
            "line must name the origin: {line}"
        );

        let empty = resolve_loco_load_scope(&[], &[]);
        let line = empty.provenance_log_line();
        assert!(
            line.contains("known-empty") && line.contains("skipping"),
            "a known-empty line must state the skip: {line}"
        );
    }

    #[test]
    fn loader_chromosomes_never_hand_a_known_empty_scope_to_the_loader() {
        let known_empty = resolve_loco_load_scope(&[], &[]);
        assert_eq!(known_empty.loader_chromosomes(), None);

        let restricted = resolve_loco_load_scope(&[], &strings(&["chr1", "chr2"]));
        assert_eq!(
            restricted.loader_chromosomes(),
            Some(strings(&["chr1", "chr2"]).as_slice())
        );
    }

    // ---- scoped loading against poisoned decoy partitions ----

    /// `<root>/sample_set_id=pop1/chrom=<c>/phenotype_id=pheno1/offsets.parquet`
    /// with real offsets for `valid` chromosomes and [`DECOY_BYTES`] for
    /// `poisoned` ones: any open of a decoy fails the load.
    fn write_root_with_decoys(valid: &[&str], poisoned: &[&str]) -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        for chromosome in valid.iter().chain(poisoned) {
            let leaf = root
                .path()
                .join("sample_set_id=pop1")
                .join(format!("chrom={chromosome}"))
                .join("phenotype_id=pheno1");
            fs::create_dir_all(&leaf).unwrap();
            let path = leaf.join("offsets.parquet");
            if poisoned.contains(chromosome) {
                fs::write(&path, DECOY_BYTES).unwrap();
            } else {
                let mut frame = df!(
                    "sample_id" => ["s1", "s2", "s3"],
                    "loco_offset" => [0.1_f64, 0.2, 0.3],
                )
                .unwrap();
                let mut file = fs::File::create(&path).unwrap();
                ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
            }
        }
        root
    }

    /// Opens `root` for `pop1`'s `pheno1` on `chromosomes` through `cache`,
    /// counting coverage, which reads every listed partition.
    fn open(
        cache: &LocoOffsetCache,
        root: &tempfile::TempDir,
        chromosomes: &[&str],
    ) -> Result<Arc<LocoSource>, Box<dyn std::error::Error>> {
        let searches = vec![(
            "pop1".to_string(),
            Some(root.path().to_string_lossy().into_owned()),
            vec!["pheno1".to_string()],
        )];
        let chromosomes: Vec<String> = strings(chromosomes);
        let pop1 = croaring::Bitmap::from_range(0..3);
        cache.open_source(
            &searches,
            &chromosomes,
            &strings(&["s1", "s2", "s3"]),
            &[("pop1", &pop1)],
        )
    }

    #[test]
    fn a_scoped_load_succeeds_where_decoy_partitions_would_fail_it() {
        let root = write_root_with_decoys(&["chr1"], &["chr2", "chr21"]);

        let source = open(&LocoOffsetCache::new(), &root, &["chr1"])
            .expect("a chr1-scoped load must not open the chr2/chr21 decoys");
        let coverage = source
            .coverage("pop1", &croaring::Bitmap::from_range(0..3))
            .unwrap();
        assert_eq!(
            coverage.classify("pheno1", &strings(&["chr1"]), 3),
            LocoCoverage::Sufficient
        );
        assert!(matches!(
            coverage.classify("pheno1", &strings(&["chr2"]), 1),
            LocoCoverage::Missing { .. }
        ));
    }

    #[test]
    fn a_load_scoped_to_the_decoys_proves_they_are_detectable() {
        // Control for the trap above: scoped to every chromosome the same
        // root must fail on the first decoy it opens, so the scoped test's
        // success is evidence of non-read, not of an inert poison.
        let root = write_root_with_decoys(&["chr1"], &["chr2", "chr21"]);

        let error = open(&LocoOffsetCache::new(), &root, &["chr1", "chr2", "chr21"])
            .err()
            .expect("the unfiltered control must open a decoy");
        assert!(
            error.to_string().contains("chrom=chr2/") || error.to_string().contains("chrom=chr21/"),
            "the failure must come from opening the decoy, got: {error}"
        );
    }

    #[test]
    fn the_scanner_returns_only_the_filtered_chromosomes() {
        let root = write_root_with_decoys(&["chr1", "chr2"], &["chr21"]);
        let sample_set_dir = root.path().join("sample_set_id=pop1");

        let phenotypes = strings(&["pheno1"]);
        let scoped = crate::loco_offset_repo::partition_scan::scan_partitioned_structure(
            &sample_set_dir,
            &phenotypes,
            &strings(&["chr1"]),
        )
        .unwrap();
        assert_eq!(scoped.len(), 1);
        assert_eq!(scoped[0].1, "chr1");

        let unscoped = crate::loco_offset_repo::partition_scan::scan_partitioned_structure(
            &sample_set_dir,
            &phenotypes,
            &strings(&["chr1", "chr2", "chr21"]),
        )
        .unwrap();
        // Listing names the decoy without opening it: only a read does.
        assert_eq!(unscoped.len(), 3);
    }

    #[test]
    fn a_changed_resolved_scope_opens_only_the_new_chromosomes() {
        // The cache key includes the resolved scope, so a changed scope must
        // reload and genuinely read the newly scoped partitions: chr2 is a
        // decoy, so the widened load fails where a stale reuse of the chr1
        // entry would have succeeded. A failed reload leaves the previous
        // entry intact, so the original scope still reuses.
        let root = write_root_with_decoys(&["chr1"], &["chr2"]);
        let cache = LocoOffsetCache::new();

        let first = open(&cache, &root, &["chr1"]).expect("the chr1-scoped load must succeed");

        let widened = open(&cache, &root, &["chr1", "chr2"]);
        let error = widened
            .err()
            .expect("the widened scope must reload and open the chr2 decoy");
        assert!(
            error.to_string().contains("chrom=chr2/"),
            "wrong reload failure: {error}"
        );

        let again = open(&cache, &root, &["chr1"])
            .expect("the failed reload must not evict the chr1 entry");
        assert!(
            Arc::ptr_eq(&first, &again),
            "the original scope must still be served from the cache"
        );
    }
}
