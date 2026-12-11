//! Destination resolution for every conditional-analysis output artifact.
//!
//! This is the single place that knows what a conditional run's output tree
//! looks like. Writers are handed a finished URI and never build one.
//!
//! # Why a `String` URI rather than a `PathBuf`
//!
//! Building destinations with [`std::path::PathBuf`] cannot target object storage:
//! `PathBuf::from("s3://bucket/prefix").join("x")` does not fail, it yields the
//! *relative local* path `s3:/bucket/prefix/x`. A run would then write its
//! parquet under the process CWD while its metadata envelope — which already
//! went through [`StorageBackend`] — addressed the real bucket, and
//! `--write-mode overwrite` would clear the remote prefix rather than the local
//! junk it actually produced. A guard rejecting remote `--output` existed purely
//! to make that unreachable.
//!
//! Resolving through [`StorageBackend::join_path`] instead makes the scheme
//! survive every join, so the guard is not needed: the same layout code serves a
//! local directory, `s3://`, and `gs://`.
//!
//! Hive segments go through
//! [`build_partition_segment`](empiroar_storage::partition_encoding::build_partition_segment)
//! so partition values are charset-validated and the reserved
//! `__HIVE_DEFAULT_PARTITION__` sentinel is rejected. The conditional datasets
//! cannot use `empiroar_parquet::write_parquet_table` — they carry
//! `sample_set_id` and `condition_num` as both path segments *and* in-file
//! columns, which `PartitionedSchema` forbids — so applying the shared segment
//! builder here is what gives them the same encoding guarantee.

use std::error::Error;
use std::sync::Arc;

use empiroar_storage::partition_columns;
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::StorageBackend;

/// Identity of one analyzed region, used to name the single-region
/// `gwas-conditional` command's per-region output directory and files.
///
/// Owned rather than borrowed so a per-round sink can hold one for the lifetime
/// of the region loop without threading a lifetime through the sink trait.
#[derive(Debug, Clone)]
pub struct RegionNaming {
    pub label: String,
    pub phenotype_name: String,
    pub chromosome: String,
    pub start_pos: u32,
    pub end_pos: u32,
    pub run_id: String,
}

/// Resolves conditional-analysis artifact URIs against one storage backend.
///
/// Cheap to clone (an `Arc` plus the root string), so a writer or sink that
/// outlives the call site can hold its own copy.
#[derive(Clone)]
pub struct ConditionalOutputLayout {
    storage: Arc<dyn StorageBackend>,
    root: String,
}

impl ConditionalOutputLayout {
    /// Build a layout rooted at `root`, which may be a local directory or an
    /// object-store URI. A trailing slash is trimmed so every join produces one
    /// separator.
    pub fn new(root: &str, storage: Arc<dyn StorageBackend>) -> Self {
        Self {
            storage,
            root: root.trim_end_matches('/').to_string(),
        }
    }

    /// The backend every resolved URI is written through. Writers take this
    /// rather than reaching for `std::fs`.
    pub fn storage(&self) -> Arc<dyn StorageBackend> {
        Arc::clone(&self.storage)
    }

    /// The output root, as passed to `--output`.
    pub fn root(&self) -> &str {
        &self.root
    }

    fn join(&self, base: &str, component: &str) -> String {
        self.storage.join_path(base, component)
    }

    // ---- gwas-conditional (single region) ----

    /// Per-region directory holding the summary and the optional per-round
    /// parquet: `<root>/conditional_<label>_<pheno>_<chrom>_<start>_<end>_<run_id>`.
    fn region_dir(&self, naming: &RegionNaming) -> String {
        self.join(
            &self.root,
            &format!(
                "conditional_{}_{}_{}_{}_{}_{}",
                naming.label,
                naming.phenotype_name,
                naming.chromosome,
                naming.start_pos,
                naming.end_pos,
                naming.run_id
            ),
        )
    }

    /// The region summary TSV, inside the region directory.
    pub fn summary_tsv(&self, naming: &RegionNaming) -> String {
        self.join(
            &self.region_dir(naming),
            &format!(
                "summary_{}_{}_{}_{}_{}_{}.tsv",
                naming.phenotype_name,
                naming.label,
                naming.chromosome,
                naming.start_pos,
                naming.end_pos,
                naming.run_id
            ),
        )
    }

    /// The single flat per-round parquet file, inside the region directory. All
    /// rounds share it, keyed by the `condition_num` column.
    pub fn per_round_parquet(&self, naming: &RegionNaming) -> String {
        self.join(
            &self.region_dir(naming),
            &format!(
                "per_round_{}_{}_{}_{}.parquet",
                naming.phenotype_name, naming.chromosome, naming.start_pos, naming.run_id
            ),
        )
    }

    /// One per-round TSV, written directly under the output root rather than the
    /// region directory, where consumers already look for it. The run id keeps
    /// two runs of the same region into one root from replacing each other's
    /// TSVs, as it does for every other region artifact.
    pub fn per_round_tsv(&self, naming: &RegionNaming, round: usize) -> String {
        self.join(
            &self.root,
            &format!(
                "per_round_{}_{}_{}_{}_round{}.tsv",
                naming.phenotype_name, naming.chromosome, naming.start_pos, naming.run_id, round
            ),
        )
    }

    // ---- gwas-conditional-loci (genome-wide) ----

    /// Root of one loci run's artifacts:
    /// `<root>/conditional_loci/<label>_<pheno>_<sample_set>_<run_id>`.
    pub fn loci_run_root(
        &self,
        label: &str,
        phenotype_id: &str,
        sample_set_id: &str,
        run_id: &str,
    ) -> String {
        let group = self.join(&self.root, "conditional_loci");
        self.join(
            &group,
            &format!("{label}_{phenotype_id}_{sample_set_id}_{run_id}"),
        )
    }

    /// Root of the hive-partitioned per-round dataset under a loci run root.
    pub fn loci_per_round_root(&self, run_root: &str) -> String {
        self.join(run_root, "per_round")
    }

    /// Root of the hive-partitioned summary dataset under a loci run root.
    pub fn loci_summary_root(&self, run_root: &str) -> String {
        self.join(run_root, "summary")
    }

    /// The `sample_set_id=<id>` partition prefix under `root`. Both loci
    /// datasets are keyed on it, so the write-mode preflight scopes its check
    /// and its clear to exactly this prefix.
    pub fn sample_set_partition(
        &self,
        root: &str,
        sample_set_id: &str,
    ) -> Result<String, Box<dyn Error>> {
        let segment = build_partition_segment(partition_columns::SAMPLE_SET_ID, sample_set_id)
            .map_err(|e| -> Box<dyn Error> {
                format!("invalid sample_set_id '{sample_set_id}': {e}").into()
            })?;
        Ok(self.join(root, &segment))
    }

    /// One (locus, round) part file:
    /// `<per_round_root>/sample_set_id=<id>/condition_num=<round>/part-<locus_idx>.parquet`.
    pub fn per_round_part(
        &self,
        per_round_root: &str,
        sample_set_id: &str,
        round: usize,
        locus_idx: usize,
    ) -> Result<String, Box<dyn Error>> {
        let sample_set_dir = self.sample_set_partition(per_round_root, sample_set_id)?;
        // A decimal round index is always charset-valid, so this cannot fail in
        // practice; it goes through the builder anyway so there is one way to
        // build a segment here and no `expect` to outlive the assumption.
        let round_segment =
            build_partition_segment(partition_columns::CONDITION_NUM, &round.to_string()).map_err(
                |e| -> Box<dyn Error> { format!("invalid condition_num '{round}': {e}").into() },
            )?;
        let round_dir = self.join(&sample_set_dir, &round_segment);
        Ok(self.join(&round_dir, &format!("part-{locus_idx:08}.parquet")))
    }

    /// The single summary part file:
    /// `<summary_root>/sample_set_id=<id>/part-00000000.parquet`. The whole
    /// run's summary is small enough for one file, so `locus_id` stays a column.
    pub fn summary_part(
        &self,
        summary_root: &str,
        sample_set_id: &str,
    ) -> Result<String, Box<dyn Error>> {
        let sample_set_dir = self.sample_set_partition(summary_root, sample_set_id)?;
        Ok(self.join(&sample_set_dir, "part-00000000.parquet"))
    }

    /// The loci run-metadata JSONL envelope, inside the resolved run root
    /// (`handle.output_path`): `{run_root}/metadata/conditional_loci_run__{run_id}.jsonl`.
    pub fn loci_metadata_jsonl(&self, run_root: &str, run_id: &str) -> String {
        let dir = self.join(run_root, "metadata");
        self.join(&dir, &format!("conditional_loci_run__{run_id}.jsonl"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_storage::{InMemoryStorageBackend, LocalStorageBackend};

    fn naming() -> RegionNaming {
        RegionNaming {
            label: "URAT1".to_string(),
            phenotype_name: "Urate".to_string(),
            chromosome: "chr11".to_string(),
            start_pos: 64_000_000,
            end_pos: 64_500_000,
            run_id: "run123".to_string(),
        }
    }

    fn remote(root: &str) -> ConditionalOutputLayout {
        ConditionalOutputLayout::new(root, Arc::new(InMemoryStorageBackend::new()))
    }

    fn local(root: &str) -> ConditionalOutputLayout {
        ConditionalOutputLayout::new(root, Arc::new(LocalStorageBackend::new()))
    }

    /// The regression this module exists to prevent: a `PathBuf::join` would
    /// turn `s3://bucket/out` into the relative local path `s3:/bucket/out`.
    /// Asserting the exact key is the only way to catch it.
    #[test]
    fn remote_roots_keep_their_scheme_through_every_join() {
        for root in ["s3://bucket/out", "gs://bucket/out"] {
            let layout = remote(root);
            let n = naming();

            let summary = layout.summary_tsv(&n);
            assert_eq!(
                summary,
                format!(
                    "{root}/conditional_URAT1_Urate_chr11_64000000_64500000_run123/\
                     summary_Urate_URAT1_chr11_64000000_64500000_run123.tsv"
                )
            );
            assert!(
                !summary.contains("s3:/bucket") || summary.starts_with("s3://"),
                "scheme must survive the join: {summary}"
            );

            assert_eq!(
                layout.per_round_parquet(&n),
                format!(
                    "{root}/conditional_URAT1_Urate_chr11_64000000_64500000_run123/\
                     per_round_Urate_chr11_64000000_run123.parquet"
                )
            );
            assert_eq!(
                layout.per_round_tsv(&n, 2),
                format!("{root}/per_round_Urate_chr11_64000000_run123_round2.tsv")
            );
        }
    }

    #[test]
    fn local_roots_resolve_to_filesystem_paths() {
        let layout = local("/tmp/out");
        let n = naming();
        assert_eq!(
            layout.summary_tsv(&n),
            "/tmp/out/conditional_URAT1_Urate_chr11_64000000_64500000_run123/\
             summary_Urate_URAT1_chr11_64000000_64500000_run123.tsv"
        );
        assert_eq!(
            layout.per_round_tsv(&n, 0),
            "/tmp/out/per_round_Urate_chr11_64000000_run123_round0.tsv"
        );
    }

    #[test]
    fn trailing_slash_on_the_root_does_not_double_the_separator() {
        let layout = remote("gs://bucket/out/");
        let run_root = layout.loci_run_root("loci", "Urate", "cohortA", "r1");
        assert_eq!(
            run_root,
            "gs://bucket/out/conditional_loci/loci_Urate_cohortA_r1"
        );
        assert_eq!(
            layout.loci_metadata_jsonl(&run_root, "r1"),
            "gs://bucket/out/conditional_loci/loci_Urate_cohortA_r1/metadata/conditional_loci_run__r1.jsonl"
        );
    }

    #[test]
    fn loci_dataset_paths_carry_validated_hive_segments() {
        let layout = remote("gs://bucket/out");
        let run_root = layout.loci_run_root("loci", "Urate", "cohortA", "r1");
        assert_eq!(
            run_root,
            "gs://bucket/out/conditional_loci/loci_Urate_cohortA_r1"
        );

        let per_round_root = layout.loci_per_round_root(&run_root);
        let summary_root = layout.loci_summary_root(&run_root);
        assert_eq!(per_round_root, format!("{run_root}/per_round"));
        assert_eq!(summary_root, format!("{run_root}/summary"));

        assert_eq!(
            layout
                .per_round_part(&per_round_root, "cohortA", 3, 7)
                .expect("valid partition values"),
            format!("{per_round_root}/sample_set_id=cohortA/condition_num=3/part-00000007.parquet")
        );
        assert_eq!(
            layout
                .summary_part(&summary_root, "cohortA")
                .expect("valid partition values"),
            format!("{summary_root}/sample_set_id=cohortA/part-00000000.parquet")
        );
        assert_eq!(
            layout
                .sample_set_partition(&per_round_root, "cohortA")
                .expect("valid partition values"),
            format!("{per_round_root}/sample_set_id=cohortA")
        );
        assert_eq!(
            layout.loci_metadata_jsonl(&run_root, "r1"),
            format!("{run_root}/metadata/conditional_loci_run__r1.jsonl")
        );
    }

    /// A `sample_set_id` outside the Hive charset must be refused before any
    /// GWAS runs, not silently escaped into an unparseable directory name.
    #[test]
    fn invalid_sample_set_id_is_rejected() {
        let layout = remote("gs://bucket/out");
        for bad in ["cohort/A", "cohort A", "", "__HIVE_DEFAULT_PARTITION__"] {
            let err = layout
                .sample_set_partition("gs://bucket/out/per_round", bad)
                .expect_err("invalid partition value must be rejected");
            assert!(
                err.to_string().contains("invalid sample_set_id"),
                "unexpected error for {bad:?}: {err}"
            );
        }
    }
}
