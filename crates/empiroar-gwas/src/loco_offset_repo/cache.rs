//! Load-once cache in front of [`LocoSource::open`].

use super::source::{LocoSource, RetainedRead};
use croaring::Bitmap;
use log::debug;
use std::error::Error;
use std::sync::{Arc, Mutex};

/// Everything [`LocoSource::open`] lists and counts, so that two calls with an
/// equal key are guaranteed to read equal offsets.
#[derive(Debug, PartialEq, Eq)]
struct LocoLoadKey {
    sample_set_roots: Vec<(String, Option<String>)>,
    /// Phenotype list per ancestry.
    per_ancestry_phenotypes: Vec<Vec<String>>,
    chromosomes: Vec<String>,
    master_sample_ids: Vec<String>,
}

/// One opened source, plus the key it was opened for.
struct LocoCacheEntry {
    key: LocoLoadKey,
    source: Arc<LocoSource>,
    /// The source's last `(phenotypes, chromosome)` read, kept for the next
    /// run that shares this cache.
    _retained: Arc<RetainedRead>,
}

/// A load-once front end to [`LocoSource::open`].
///
/// A conditional GWAS run calls the pipeline once per conditioning round with
/// identical arguments. Each open lists every configured root and reads every
/// partition once to count coverage. Callers that loop share one cache, so the
/// listing and the counts are paid once per run, and a round that scans the
/// chromosome the previous round scanned last reuses its offsets. A single run
/// gets a fresh cache, drops it after prepare, and keeps no offsets once a
/// chromosome's scope closes.
///
/// The cache is keyed rather than unconditional: nothing in the type system
/// stops a future caller from varying the phenotype or chromosome set between
/// calls, and returning offsets loaded for a different key would silently
/// change results. A key mismatch reopens and replaces the entry, so the
/// cache only ever holds the most recent open.
#[derive(Default)]
pub struct LocoOffsetCache {
    entry: Mutex<Option<LocoCacheEntry>>,
}

impl std::fmt::Debug for LocoOffsetCache {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("LocoOffsetCache").finish_non_exhaustive()
    }
}

impl LocoOffsetCache {
    pub fn new() -> Self {
        Self::default()
    }

    /// [`LocoSource::open`], at most once per distinct set of arguments.
    /// A failed open leaves the previous entry in place.
    pub(crate) fn open_source(
        &self,
        sample_set_searches: &[(String, Option<String>, Vec<String>)],
        chromosomes: &[String],
        master_sample_ids: &[String],
        ancestries: &[(&str, &Bitmap)],
    ) -> Result<Arc<LocoSource>, Box<dyn Error>> {
        let key = LocoLoadKey {
            sample_set_roots: sample_set_searches
                .iter()
                .map(|(sample_set_id, root, _)| (sample_set_id.clone(), root.clone()))
                .collect(),
            per_ancestry_phenotypes: sample_set_searches
                .iter()
                .map(|(_, _, phenotypes)| phenotypes.clone())
                .collect(),
            chromosomes: chromosomes.to_vec(),
            master_sample_ids: master_sample_ids.to_vec(),
        };

        // The open happens under the lock, so concurrent callers with the same
        // key read the roots once between them rather than once each.
        let mut entry = self
            .entry
            .lock()
            .map_err(|_| "LOCO offset cache was poisoned by a panic during an earlier load")?;
        if let Some(cached) = entry.as_ref() {
            if cached.key == key {
                debug!("Reusing already-opened LOCO offsets");
                for (sample_set_id, ancestry) in ancestries {
                    cached.source.coverage(sample_set_id, ancestry)?;
                }
                cached.source.carry_retained_read();
                return Ok(Arc::clone(&cached.source));
            }
        }

        let retained = Arc::new(RetainedRead::default());
        let source = Arc::new(LocoSource::open(
            sample_set_searches,
            chromosomes,
            master_sample_ids,
            ancestries,
            Arc::downgrade(&retained),
        )?);
        *entry = Some(LocoCacheEntry {
            key,
            source: Arc::clone(&source),
            _retained: retained,
        });
        Ok(source)
    }
}

#[cfg(test)]
mod loco_offset_cache_tests {
    use super::*;
    use crate::loco_offset_repo::{LocoCoverage, LocoOffsetRepository};
    use polars::prelude::*;
    use std::fs;
    use std::sync::Arc;

    /// A minimal partitioned LOCO root: `<root>/sample_set_id=pop1/chrom=<c>/
    /// phenotype_id=<p>/offsets.parquet`, one row per sample.
    fn write_partitioned_root(chromosomes: &[&str], phenotype_id: &str) -> tempfile::TempDir {
        let root = tempfile::tempdir().unwrap();
        for chromosome in chromosomes {
            let leaf = root
                .path()
                .join("sample_set_id=pop1")
                .join(format!("chrom={chromosome}"))
                .join(format!("phenotype_id={phenotype_id}"));
            fs::create_dir_all(&leaf).unwrap();
            let mut frame = df!(
                "sample_id" => ["s1", "s2", "s3"],
                "loco_offset" => [0.1_f64, 0.2, 0.3],
            )
            .unwrap();
            let mut file = fs::File::create(leaf.join("offsets.parquet")).unwrap();
            ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
        }
        root
    }

    fn searches(
        root: &tempfile::TempDir,
        phenotype_id: &str,
    ) -> Vec<(String, Option<String>, Vec<String>)> {
        vec![(
            "pop1".to_string(),
            Some(root.path().to_string_lossy().into_owned()),
            vec![phenotype_id.to_string()],
        )]
    }

    fn master() -> Vec<String> {
        ["s1", "s2", "s3"].map(String::from).to_vec()
    }

    /// A read of `phenotype_id` for `pop1`.
    fn pop1_reads(phenotype_id: &str) -> Vec<(String, Vec<String>)> {
        vec![("pop1".to_string(), vec![phenotype_id.to_string()])]
    }

    /// Opens `root` for `pop1`'s `phenotype_id` on `chromosomes`, counting
    /// coverage over every master sample.
    fn open(
        cache: &LocoOffsetCache,
        root: &tempfile::TempDir,
        phenotype_id: &str,
        chromosomes: &[&str],
    ) -> Arc<LocoSource> {
        let chromosomes: Vec<String> = chromosomes.iter().map(|c| c.to_string()).collect();
        let pop1 = Bitmap::from_range(0..3);
        cache
            .open_source(
                &searches(root, phenotype_id),
                &chromosomes,
                &master(),
                &[("pop1", &pop1)],
            )
            .expect("a configured root opens")
    }

    fn coverage(source: &LocoSource, phenotype_id: &str, chromosomes: &[&str]) -> LocoCoverage {
        let chromosomes: Vec<String> = chromosomes.iter().map(|c| c.to_string()).collect();
        source
            .coverage("pop1", &Bitmap::from_range(0..3))
            .unwrap()
            .classify(phenotype_id, &chromosomes, 1)
    }

    #[test]
    fn a_repeated_open_returns_the_same_source_without_reloading() {
        let root = write_partitioned_root(&["chr1"], "pheno1");
        let cache = LocoOffsetCache::new();

        let first = open(&cache, &root, "pheno1", &["chr1"]);
        let second = open(&cache, &root, "pheno1", &["chr1"]);

        // Same allocation, so the second call listed and counted nothing:
        // this is the point of the cache for a conditional run's later rounds.
        assert!(Arc::ptr_eq(&first, &second));
    }

    #[test]
    fn a_different_chromosome_set_reloads_rather_than_reusing() {
        let root = write_partitioned_root(&["chr1", "chr2"], "pheno1");
        let cache = LocoOffsetCache::new();

        let chr1_only = open(&cache, &root, "pheno1", &["chr1"]);
        let both = open(&cache, &root, "pheno1", &["chr1", "chr2"]);

        assert!(!Arc::ptr_eq(&chr1_only, &both));
        assert!(matches!(
            coverage(&chr1_only, "pheno1", &["chr1", "chr2"]),
            LocoCoverage::Missing { .. }
        ));
        assert_eq!(
            coverage(&both, "pheno1", &["chr1", "chr2"]),
            LocoCoverage::Sufficient
        );
    }

    #[test]
    fn numeric_phenotype_partition_is_loaded_as_a_string() {
        let root = write_partitioned_root(&["chr21"], "008");
        let source = open(&LocoOffsetCache::new(), &root, "008", &["chr21"]);
        assert_eq!(
            coverage(&source, "008", &["chr21"]),
            LocoCoverage::Sufficient
        );
    }

    /// A conditional round that scans the chromosome the previous round read
    /// last reuses its offsets. Reading another chromosome releases them.
    #[test]
    fn a_shared_cache_keeps_the_last_read_for_the_next_round() {
        let root = write_partitioned_root(&["chr1", "chr2"], "pheno1");
        let cache = LocoOffsetCache::new();
        let phenotypes = pop1_reads("pheno1");

        let round_one = open(&cache, &root, "pheno1", &["chr1", "chr2"]);
        let chr1 = Arc::downgrade(&round_one.read(&phenotypes, "chr1").unwrap());
        drop(round_one);

        let round_two = open(&cache, &root, "pheno1", &["chr1", "chr2"]);
        let again = round_two.read(&phenotypes, "chr1").unwrap();
        assert!(Arc::ptr_eq(&chr1.upgrade().expect("retained"), &again));
        drop(again);

        let chr2 = round_two.read(&phenotypes, "chr2").unwrap();
        assert!(
            chr1.upgrade().is_none(),
            "chr1's read is released before chr2's"
        );
        drop(chr2);
    }

    /// A plain run drops its cache after prepare, so a read lives only as long
    /// as the scope that holds it.
    #[test]
    fn without_the_cache_a_read_is_released_with_its_holder() {
        let root = write_partitioned_root(&["chr1"], "pheno1");
        let cache = LocoOffsetCache::new();
        let source = open(&cache, &root, "pheno1", &["chr1"]);
        drop(cache);

        let read = Arc::downgrade(&source.read(&pop1_reads("pheno1"), "chr1").unwrap());
        assert!(read.upgrade().is_none());
    }

    #[test]
    fn a_file_that_mixes_chromosomes_splits_before_scatter() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("mixed.parquet");
        let mut frame = df!(
            "sample_id" => ["s1", "s2", "s1"],
            "chrom" => ["chr1", "chr1", "chr2"],
            "phenotype_id" => ["pheno1", "pheno1", "pheno1"],
            "loco_offset" => [0.1_f64, 0.2, 0.9],
        )
        .unwrap();
        let mut file = fs::File::create(&path).unwrap();
        ParquetWriter::new(&mut file).finish(&mut frame).unwrap();

        let master = vec!["s1".to_string(), "s2".to_string()];
        let mut repo = LocoOffsetRepository::aligned(&master);
        repo.load_from_parquet(&path, "pop1".to_string(), None, None)
            .unwrap();

        let chr1 = repo
            .get_offsets_for_chromosome("pop1", "pheno1", "chr1", &master)
            .unwrap();
        let chr2 = repo
            .get_offsets_for_chromosome("pop1", "pheno1", "chr2", &master)
            .unwrap();
        assert_eq!(chr1.to_vec(), vec![0.1, 0.2]);
        assert_eq!(chr2.to_vec(), vec![0.9, 0.0]);
    }

    #[test]
    fn a_read_gathers_the_file_offsets_in_master_order() {
        let root = write_partitioned_root(&["chr1"], "pheno1");
        let master = vec!["s3".to_string(), "absent".to_string(), "s1".to_string()];
        let source = LocoOffsetCache::new()
            .open_source(
                &searches(&root, "pheno1"),
                &["chr1".to_string()],
                &master,
                &[],
            )
            .unwrap();
        let repo = source.read(&pop1_reads("pheno1"), "chr1").unwrap();

        let (values, indices) = repo
            .get_offsets_for_chromosome_filtered("pop1", "pheno1", "chr1", &master)
            .unwrap();
        assert_eq!(values.to_vec(), vec![0.3, 0.1]);
        assert_eq!(indices, vec![0, 2]);

        let imputed = repo
            .get_offsets_for_chromosome("pop1", "pheno1", "chr1", &master)
            .unwrap();
        assert_eq!(imputed.to_vec(), vec![0.3, 0.0, 0.1]);

        let (dense, has_offset) = repo
            .dense_offsets("pop1", "pheno1", "chr1", source.master().token())
            .unwrap();
        assert_eq!(dense[0], 0.3);
        assert!(dense[1].is_nan());
        assert_eq!(dense[2], 0.1);
        assert!(has_offset.contains(0));
        assert!(!has_offset.contains(1));
        assert!(has_offset.contains(2));
    }

    /// A repository scatters into its own master order and refuses the
    /// token of another master list.
    #[test]
    fn dense_offsets_refuse_another_master_lists_token() {
        let root = write_partitioned_root(&["chr1"], "pheno1");
        let master = vec!["s3".to_string(), "s1".to_string()];
        let mut repo = LocoOffsetRepository::aligned(&master);
        repo.load_from_partitioned_root(
            root.path(),
            "pop1".to_string(),
            &["pheno1".to_string()],
            &["chr1".to_string()],
        )
        .unwrap();
        let values = repo
            .get_offsets_for_chromosome("pop1", "pheno1", "chr1", &master)
            .unwrap();
        assert_eq!(values.to_vec(), vec![0.3, 0.1]);

        let other = LocoOffsetRepository::aligned(&master).master().token();
        assert!(repo.dense_offsets("pop1", "pheno1", "chr1", other).is_err());
        assert!(repo
            .dense_offsets("pop1", "pheno1", "chr1", repo.master().token())
            .is_ok());
    }

    #[test]
    fn a_later_row_for_the_same_sample_overwrites() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("dup.parquet");
        let mut frame = df!(
            "sample_id" => ["s1", "s1"],
            "chrom" => ["chr1", "chr1"],
            "phenotype_id" => ["pheno1", "pheno1"],
            "loco_offset" => [0.1_f64, 0.9],
        )
        .unwrap();
        let mut file = fs::File::create(&path).unwrap();
        ParquetWriter::new(&mut file).finish(&mut frame).unwrap();

        let master = vec!["s1".to_string()];
        let mut repo = LocoOffsetRepository::aligned(&master);
        repo.load_from_parquet(&path, "pop1".to_string(), None, None)
            .unwrap();
        let values = repo
            .get_offsets_for_chromosome("pop1", "pheno1", "chr1", &master)
            .unwrap();
        assert_eq!(values.to_vec(), vec![0.9]);
    }

    #[test]
    fn a_non_finite_offset_is_present_and_dropped_by_gather() {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("nan.parquet");
        let mut frame = df!(
            "sample_id" => ["s1", "s2"],
            "chrom" => ["chr1", "chr1"],
            "phenotype_id" => ["pheno1", "pheno1"],
            "loco_offset" => [f64::NAN, 0.4],
        )
        .unwrap();
        let mut file = fs::File::create(&path).unwrap();
        ParquetWriter::new(&mut file).finish(&mut frame).unwrap();

        let master = vec!["s1".to_string(), "s2".to_string()];
        let mut repo = LocoOffsetRepository::aligned(&master);
        repo.load_from_parquet(&path, "pop1".to_string(), None, None)
            .unwrap();
        let (values, indices) = repo
            .get_offsets_for_chromosome_filtered("pop1", "pheno1", "chr1", &master)
            .unwrap();
        assert_eq!(values.to_vec(), vec![0.4]);
        assert_eq!(indices, vec![1]);
        let (_, has_offset) = repo
            .dense_offsets("pop1", "pheno1", "chr1", repo.master().token())
            .unwrap();
        assert!(has_offset.contains(0));
        assert!(has_offset.contains(1));
    }

    /// Offsets align to the genotype sample order, so a dataset that lists
    /// no sample is refused before any root is listed.
    #[test]
    fn an_empty_master_sample_list_is_refused() {
        let root = write_partitioned_root(&["chr1"], "pheno1");
        let error = LocoOffsetCache::new()
            .open_source(&searches(&root, "pheno1"), &["chr1".to_string()], &[], &[])
            .err()
            .expect("no master samples");
        assert!(error.to_string().contains("lists none"), "{error}");
    }
}
