//! Load LOCO offset parquet into decoded partitions.
//!
//! The resident maps live in `write`. This module scans partitioned roots,
//! decodes parquet, and stores the rows through the repository.

use super::write::{ambiguous_leaf, DecodedPartition, LocoOffsetRepository};
use super::{conflicting_trait_types, LocoTraitType};
use crate::loco_offset_store::{MasterIndex, OffsetRows, RowMap, SharedLeafCoverage};
use croaring::Bitmap;
use empiroar_storage::partition_columns;
use empiroar_storage::partition_encoding::build_partition_segment;
use log::info;
use polars::io::HiveOptions;
use polars::polars_utils::pl_path::PlRefPath;
use polars::prelude::*;
use rayon::prelude::*;
use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::{Path, PathBuf};

impl LocoOffsetRepository {
    /// Load LOCO offset data from a parquet file for a specific ancestry
    ///
    /// Expected schema:
    /// - sample_id: varchar
    /// - chrom: varchar
    /// - loco_offset: double
    ///
    /// Optional columns:
    /// - phenotype_id: varchar (if multiple phenotypes in one file)
    /// - trait_type: varchar (the type WGR fitted; not read here, the
    ///   coverage count at open checks it)
    ///
    /// # Arguments
    /// * `file_path` - Path to the parquet file containing LOCO offset data
    /// * `sample_set_id` - Ancestry/sample set identifier this LOCO data belongs to
    /// * `phenotype_id` - Optional phenotype ID override (if not in file)
    ///
    /// The rows scatter into this repository's master order.
    #[cfg(test)]
    pub(crate) fn load_from_parquet<P: AsRef<Path>>(
        &mut self,
        file_path: P,
        sample_set_id: String,
        phenotype_id: Option<String>,
        chrom: Option<String>,
    ) -> Result<(), Box<dyn Error>> {
        let decoded = decode_loco_parquet(
            file_path.as_ref(),
            phenotype_id,
            chrom,
            TraitTypeColumn::Skip,
        )?;
        let mapped = map_leaf(&sample_set_id, self.master(), decoded)?;
        self.scatter(&sample_set_id, mapped);
        Ok(())
    }

    /// Load every listed partition of `root_path` for `sample_set_id`.
    #[cfg(test)]
    pub(crate) fn load_from_partitioned_root<P: AsRef<Path>>(
        &mut self,
        root_path: P,
        sample_set_id: String,
        phenotype_ids: &[String],
        chromosomes: &[String],
    ) -> Result<(), Box<dyn Error>> {
        validate_root(root_path.as_ref(), &sample_set_id)?;
        let (_, parquet_files) = list_partitioned_root(
            root_path.as_ref(),
            &sample_set_id,
            phenotype_ids,
            chromosomes,
        )?;
        let mut by_chromosome: HashMap<String, Vec<(PathBuf, String)>> = HashMap::new();
        for (path, chromosome, phenotype) in parquet_files {
            by_chromosome
                .entry(chromosome)
                .or_default()
                .push((path, phenotype));
        }
        for (chromosome, files) in by_chromosome {
            self.load_chromosome(&sample_set_id, &chromosome, &files)?;
        }
        Ok(())
    }

    /// Decode one chromosome's `(file, phenotype)` listing a batch of leaves
    /// at a time and scatter each batch before decoding the next. Each leaf's
    /// task maps and checks its own files, so the scatter only writes.
    /// Returns how many files of shared leaves were checked for overlap.
    pub(crate) fn load_chromosome(
        &mut self,
        sample_set_id: &str,
        chromosome: &str,
        files: &[(PathBuf, String)],
    ) -> Result<usize, String> {
        let master = Arc::clone(self.master());
        let map = |decoded| map_leaf(sample_set_id, &master, decoded);
        let mut checked = 0;
        let skip = TraitTypeColumn::Skip;
        decode_in_batches(sample_set_id, chromosome, files, skip, map, |batch| {
            for mapped in batch {
                checked += mapped
                    .iter()
                    .filter(|(partition, _)| partition.shared_leaf_file.is_some())
                    .count();
                self.scatter(sample_set_id, mapped);
            }
            Ok(())
        })?;
        Ok(checked)
    }
}

/// Whether a decode reads the file's `trait_type` column. Only the coverage
/// count at open needs it; a scope's read drops the column from the scan.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum TraitTypeColumn {
    Read,
    Skip,
}

/// Leaves decoded at once, each with all of its files. Each batch of leaves
/// is scattered or counted and dropped before the next is decoded, so the
/// decoded leaves alive are bounded by the pool, not by the phenotype count.
fn leaves_in_flight() -> usize {
    2 * rayon::current_num_threads()
}

/// Decode one chromosome's `(file, phenotype)` listing in batches of
/// [`leaves_in_flight`] leaves. Each leaf is decoded and handed to
/// `per_leaf` in its own parallel task; each batch's results go to `consume`
/// before the next batch is decoded.
///
/// Every file of one leaf reaches `per_leaf` together, in listing order. A
/// file whose leaf holds another file is tagged, so its samples are checked
/// against that leaf's earlier files; a one-file leaf adds no work. A path
/// listed more than once, as a remote listing does for a repeated chromosome
/// filter, is read once.
fn decode_in_batches<T: Send>(
    sample_set_id: &str,
    chromosome: &str,
    files: &[(PathBuf, String)],
    trait_type: TraitTypeColumn,
    per_leaf: impl Fn(Vec<DecodedPartition>) -> Result<T, String> + Sync,
    mut consume: impl FnMut(Vec<T>) -> Result<(), String>,
) -> Result<(), String> {
    let mut listed = HashSet::with_capacity(files.len());
    let mut leaf_of: HashMap<&str, usize> = HashMap::new();
    let mut leaves: Vec<(&str, Vec<&PathBuf>)> = Vec::new();
    for (path, phenotype) in files {
        if !listed.insert(path) {
            continue;
        }
        let leaf = *leaf_of.entry(phenotype.as_str()).or_insert_with(|| {
            leaves.push((phenotype.as_str(), Vec::new()));
            leaves.len() - 1
        });
        leaves[leaf].1.push(path);
    }
    for batch in leaves.chunks(leaves_in_flight()) {
        let results = batch
            .par_iter()
            .map(|(phenotype, paths)| {
                per_leaf(decode_leaf(
                    sample_set_id,
                    chromosome,
                    phenotype,
                    paths,
                    trait_type,
                )?)
            })
            .collect::<Result<Vec<T>, String>>()?;
        consume(results)?;
    }
    Ok(())
}

/// Every file of one leaf, in listing order, tagged when the leaf holds more
/// than one.
fn decode_leaf(
    sample_set_id: &str,
    chromosome: &str,
    phenotype: &str,
    paths: &[&PathBuf],
    trait_type: TraitTypeColumn,
) -> Result<Vec<DecodedPartition>, String> {
    let mut decoded = Vec::new();
    for path in paths {
        let partitions = decode_loco_parquet(
            path,
            Some(phenotype.to_string()),
            Some(chromosome.to_string()),
            trait_type,
        )
        .map_err(|error| {
            format!(
                "Failed to load LOCO offset file '{}' for ancestry '{sample_set_id}': {error}",
                path.display()
            )
        })?;
        if paths.len() == 1 {
            decoded.extend(partitions);
        } else {
            let file = path.display().to_string();
            decoded.extend(
                partitions
                    .into_iter()
                    .map(|partition| partition.in_shared_leaf(file.clone())),
            );
        }
    }
    Ok(decoded)
}

/// Map each of one leaf's partitions to master indices, and check that the
/// files of a shared leaf cover disjoint samples. Runs in the leaf's own
/// task and takes no lock.
fn map_leaf(
    sample_set_id: &str,
    master: &MasterIndex,
    decoded: Vec<DecodedPartition>,
) -> Result<Vec<(DecodedPartition, RowMap)>, String> {
    let mut shared_leaves: HashMap<(String, String), SharedLeafCoverage> = HashMap::new();
    decoded
        .into_iter()
        .map(|partition| {
            let row_to_master = RowMap::new(master, &partition.offsets);
            if let Some(file) = &partition.shared_leaf_file {
                shared_leaves
                    .entry((partition.phenotype_id.clone(), partition.chromosome.clone()))
                    .or_default()
                    .admit(file, &partition.offsets, row_to_master.rows())
                    .map_err(|overlap| ambiguous_leaf(sample_set_id, &partition, &overlap))?;
            }
            Ok((partition, row_to_master))
        })
        .collect()
}

/// One `(phenotype, chromosome)` of a chromosome's listing: how many of the
/// counted samples have a finite offset, and the trait type its files record.
#[derive(Debug)]
pub(crate) struct PartitionCount {
    pub(crate) phenotype_id: String,
    pub(crate) chromosome: String,
    pub(crate) counts: crate::loco_offset_store::SampleCounts,
    pub(crate) trait_type: Option<LocoTraitType>,
}

/// A [`PartitionCount`] for each partition of one chromosome's listing,
/// counting the `samples` (master indices) that have a finite offset.
///
/// Each leaf's task maps and checks its files, counts their rows and drops
/// them; no master-length vector is built.
pub(crate) fn count_finite_offsets(
    sample_set_id: &str,
    chromosome: &str,
    files: &[(PathBuf, String)],
    master: &MasterIndex,
    samples: &Bitmap,
) -> Result<Vec<PartitionCount>, String> {
    let count_leaf = |decoded: Vec<DecodedPartition>| {
        let mut counts: Vec<PartitionCount> = Vec::new();
        for (partition, row_to_master) in map_leaf(sample_set_id, master, decoded)? {
            let n = partition.offsets.sample_counts(&row_to_master, samples);
            match counts.iter_mut().find(|count| {
                count.phenotype_id == partition.phenotype_id
                    && count.chromosome == partition.chromosome
            }) {
                Some(count) => {
                    count.counts.matched += n.matched;
                    count.counts.finite += n.finite;
                    count.trait_type = LocoTraitType::merge(count.trait_type, partition.trait_type)
                        .map_err(|_| {
                            conflicting_trait_types(sample_set_id, &partition.phenotype_id)
                        })?;
                }
                None => counts.push(PartitionCount {
                    phenotype_id: partition.phenotype_id,
                    chromosome: partition.chromosome,
                    counts: n,
                    trait_type: partition.trait_type,
                }),
            }
        }
        Ok(counts)
    };
    let mut counts = Vec::new();
    let read = TraitTypeColumn::Read;
    decode_in_batches(
        sample_set_id,
        chromosome,
        files,
        read,
        count_leaf,
        |batch| {
            counts.extend(batch.into_iter().flatten());
            Ok(())
        },
    )?;
    Ok(counts)
}

/// Refuse a root that cannot serve `sample_set_id`: a local root that is
/// missing or not a directory, or a `sample_set_id=<X>/` directory for
/// another set, which would give the set another cohort's offsets. Checked
/// for every rooted set, including one the case gate left nothing to list.
pub(crate) fn validate_root(root_path: &Path, sample_set_id: &str) -> Result<(), Box<dyn Error>> {
    if !empiroar_storage::is_remote(&root_path.to_string_lossy()) {
        if !root_path.exists() {
            return Err(format!(
                "LOCO offset root path does not exist: {}\n\
                 Expected partitioned structure: <root>/sample_set_id=<ID>/chrom=<CHR>/phenotype_id=<PHE>/*.parquet",
                root_path.display()
            )
            .into());
        }
        if !root_path.is_dir() {
            return Err(format!(
                "LOCO offset root path is not a directory: {}\n\
                 Expected partitioned structure: <root>/sample_set_id=<ID>/chrom=<CHR>/phenotype_id=<PHE>/*.parquet",
                root_path.display()
            )
            .into());
        }
    }
    let Some(name) = root_path
        .file_name()
        .and_then(|name| name.to_str())
        .filter(|name| name.starts_with("sample_set_id="))
    else {
        return Ok(());
    };
    let expected = build_partition_segment(partition_columns::SAMPLE_SET_ID, sample_set_id)?;
    if name != expected {
        return Err(format!(
            "LOCO root {} is the '{name}' directory, but it was given for sample set \
             '{sample_set_id}' (expected {expected}, or the run root above it)",
            root_path.display()
        )
        .into());
    }
    Ok(())
}

/// List `(file, chromosome, phenotype)` under a partitioned LOCO root for
/// `sample_set_id`:
/// `<root>/sample_set_id=<ID>/chrom=<CHR>/phenotype_id=<PHE>/*.parquet`,
/// restricted to `phenotype_ids` x `chromosomes`.
///
/// `root_path` is a run root (containing `sample_set_id=*/`) or the
/// `sample_set_id=<ID>/` directory itself, local or remote, that
/// [`validate_root`] accepted for `sample_set_id`; the caller validates. A
/// remote store lists a missing prefix as empty, so a missing remote root
/// lists nothing. A set with no directory under the
/// root, or with nothing
/// matching, lists nothing: the coverage filter decides whether that gap
/// fails the run. Returns the resolved `sample_set_id=<ID>/` directory with
/// the files.
pub(crate) fn list_partitioned_root(
    root_path: &Path,
    sample_set_id: &str,
    phenotype_ids: &[String],
    chromosomes: &[String],
) -> Result<(PathBuf, Vec<(PathBuf, String, String)>), Box<dyn Error>> {
    let path_str = root_path.to_string_lossy();
    // Remote object store (GCS, S3) vs local filesystem. Routed through the
    // shared scheme classifier so a new scheme is a one-line change upstream.
    let is_remote = empiroar_storage::is_remote(&path_str);

    let filter_info =
        format!(" (filtering: phenotypes={phenotype_ids:?}, chromosomes={chromosomes:?})");

    info!(
        "Listing LOCO offsets under partitioned root: {} for ancestry '{}'{}{}",
        root_path.display(),
        sample_set_id,
        if is_remote { " (remote)" } else { "" },
        filter_info
    );

    // Determine if this is a run root or a sample_set_id subdirectory
    let root_name = root_path.file_name().and_then(|name| name.to_str());
    let sample_set_dir = if root_name.is_some_and(|name| name.starts_with("sample_set_id=")) {
        info!("   Detected direct sample_set_id directory");
        root_path.to_path_buf()
    } else {
        // Run root - look for sample_set_id subdirectory. Build the segment
        // via the shared builder (decision-record G1/G3: no raw `format!`)
        // so the scan key stays byte-identical with the WGR writer's
        // conflict/skip keys.
        let sample_set_segment = build_partition_segment(
            empiroar_storage::partition_columns::SAMPLE_SET_ID,
            sample_set_id,
        )?;
        let sample_set_subdir = if is_remote {
            // For remote object stores, construct the path directly
            PathBuf::from(format!(
                "{}/{}",
                path_str.trim_end_matches('/'),
                sample_set_segment
            ))
        } else {
            root_path.join(&sample_set_segment)
        };

        if !is_remote && !sample_set_subdir.exists() {
            info!(
                "   No sample set directory at {}; nothing listed for '{sample_set_id}'",
                sample_set_subdir.display()
            );
            return Ok((sample_set_subdir, Vec::new()));
        }
        info!(
            "   Using sample_set_id subdirectory: {}",
            sample_set_subdir.display()
        );
        sample_set_subdir
    };

    // Scan for parquet files - handles both remote object stores and local paths
    let parquet_files = if is_remote {
        crate::loco_offset_repo::partition_scan::scan_partitioned_structure_remote(
            &sample_set_dir,
            phenotype_ids,
            chromosomes,
        )?
    } else {
        crate::loco_offset_repo::partition_scan::scan_partitioned_structure(
            &sample_set_dir,
            phenotype_ids,
            chromosomes,
        )?
    };

    info!(
        "Found {} parquet files in partitioned structure",
        parquet_files.len()
    );
    Ok((sample_set_dir, parquet_files))
}

/// Read one LOCO parquet file into per-`(phenotype, chromosome)` partitions.
///
/// A partitioned WGR file is one pair, so the common path does not group.
/// A file whose body mixes pairs is split, matching the previous loader.
fn decode_loco_parquet(
    file_path: &Path,
    phenotype_id: Option<String>,
    chrom: Option<String>,
    trait_type: TraitTypeColumn,
) -> Result<Vec<DecodedPartition>, String> {
    let hive_schema = Schema::from_iter([
        (partition_columns::SAMPLE_SET_ID.into(), DataType::String),
        (partition_columns::CHROM.into(), DataType::String),
        (partition_columns::PHENOTYPE_ID.into(), DataType::String),
    ]);
    // Hive inference is on only when the path is a partition. A flat legacy
    // file keeps the chrom and phenotype columns that are in its body.
    // Requesting Hive on a flat path fails the scan.
    let hive_partitioned = file_path.components().any(|component| {
        component
            .as_os_str()
            .to_str()
            .is_some_and(|name| name.contains('='))
    });
    let mut scan_args = ScanArgsParquet::default();
    if hive_partitioned {
        scan_args.hive_options = HiveOptions {
            schema: Some(Arc::new(hive_schema)),
            ..Default::default()
        };
    }
    let pl_path = PlRefPath::try_from_path(file_path)
        .map_err(|error| format!("invalid LOCO offset path {}: {error}", file_path.display()))?;
    let mut scan = LazyFrame::scan_parquet(pl_path, scan_args)
        .map_err(|error| format!("failed to scan {}: {error}", file_path.display()))?;
    if trait_type == TraitTypeColumn::Skip {
        scan = scan.drop(Selector::ByName {
            names: Arc::from([PlSmallStr::from_static(LocoTraitType::COLUMN)]),
            strict: false,
        });
    }
    let df = scan
        .collect()
        .map_err(|error| format!("failed to read {}: {error}", file_path.display()))?;

    if df.height() == 0 {
        return Ok(Vec::new());
    }

    let column_names = df.get_column_names();
    for required in ["sample_id", "loco_offset"] {
        if !column_names.iter().any(|name| name.as_str() == required) {
            return Err(format!(
                "Missing required column '{required}' in LOCO offset file {}",
                file_path.display()
            )
            .into());
        }
    }

    let sample_ids = df
        .column("sample_id")
        .map_err(|error| error.to_string())?
        .str()
        .map_err(|error| error.to_string())?
        .iter()
        .map(|value| value.unwrap_or("unknown").to_string())
        .collect::<Vec<_>>();
    let offsets = df
        .column("loco_offset")
        .map_err(|error| error.to_string())?
        .f64()
        .map_err(|error| error.to_string())?
        .iter()
        .map(|value| value.unwrap_or(0.0))
        .collect::<Vec<_>>();

    let chromosomes = if column_names.iter().any(|name| name.as_str() == "chrom") {
        df.column("chrom")
            .map_err(|error| error.to_string())?
            .str()
            .map_err(|error| error.to_string())?
            .iter()
            .map(|value| value.unwrap_or("unknown").to_string())
            .collect::<Vec<_>>()
    } else {
        let chrom_value = chrom.ok_or_else(|| {
            format!(
                "Missing required column 'chrom' in LOCO offset file '{}' and no path-derived chrom value was provided",
                file_path.display()
            )
        })?;
        vec![chrom_value; df.height()]
    };
    let phenotype_ids = if column_names
        .iter()
        .any(|name| name.as_str() == "phenotype_id")
    {
        df.column("phenotype_id")
            .map_err(|error| error.to_string())?
            .str()
            .map_err(|error| error.to_string())?
            .iter()
            .map(|value| value.unwrap_or("unknown").to_string())
            .collect::<Vec<_>>()
    } else {
        let default_phenotype = phenotype_id.unwrap_or_else(|| "default".to_string());
        vec![default_phenotype; df.height()]
    };
    let trait_type = match trait_type {
        TraitTypeColumn::Read => decode_trait_type(&df, file_path)?,
        TraitTypeColumn::Skip => None,
    };

    let one_pair = phenotype_ids.iter().all(|id| id == &phenotype_ids[0])
        && chromosomes
            .iter()
            .all(|chromosome| chromosome == &chromosomes[0]);
    if one_pair {
        #[cfg_attr(not(test), allow(unused_mut))]
        let mut partition = DecodedPartition::new(
            phenotype_ids[0].clone(),
            chromosomes[0].clone(),
            OffsetRows::new(sample_ids, offsets),
            trait_type,
        );
        #[cfg(test)]
        {
            partition.alive = decode_spy::Alive::for_file(file_path);
        }
        return Ok(vec![partition]);
    }

    let mut grouped: HashMap<(String, String), (Vec<String>, Vec<f64>)> = HashMap::new();
    for ((sample_id, offset), (chromosome, phenotype)) in sample_ids
        .into_iter()
        .zip(offsets)
        .zip(chromosomes.into_iter().zip(phenotype_ids))
    {
        let entry = grouped.entry((phenotype, chromosome)).or_default();
        entry.0.push(sample_id);
        entry.1.push(offset);
    }
    Ok(grouped
        .into_iter()
        .map(|((phenotype_id, chromosome), (sample_ids, offsets))| {
            DecodedPartition::new(
                phenotype_id,
                chromosome,
                OffsetRows::new(sample_ids, offsets),
                trait_type,
            )
        })
        .collect())
}

/// The one trait type a LOCO file's rows record, or none when the file has
/// no `trait_type` column or every row is null.
fn decode_trait_type(df: &DataFrame, file_path: &Path) -> Result<Option<LocoTraitType>, String> {
    let Ok(column) = df.column(LocoTraitType::COLUMN) else {
        return Ok(None);
    };
    if column.dtype() == &DataType::Null || column.null_count() == column.len() {
        return Ok(None);
    }
    let column_error = |detail: String| {
        format!(
            "LOCO offset file {} has an unusable '{}' column: {detail}",
            file_path.display(),
            LocoTraitType::COLUMN
        )
    };
    let values = column
        .str()
        .map_err(|error| column_error(error.to_string()))?;
    let distinct = values
        .n_unique()
        .map_err(|error| column_error(error.to_string()))?;
    if values.null_count() > 0 || distinct > 1 {
        let unique = values
            .unique()
            .map_err(|error| column_error(error.to_string()))?;
        let mut recorded: Vec<&str> = unique.iter().map(|value| value.unwrap_or("null")).collect();
        if values.null_count() > 0 {
            recorded.push("null");
        }
        recorded.sort_unstable();
        recorded.dedup();
        return Err(column_error(format!(
            "its rows record {}, and one file holds offsets fitted as one type",
            recorded
                .iter()
                .map(|value| format!("'{value}'"))
                .collect::<Vec<_>>()
                .join(" and ")
        )));
    }
    let value = values
        .get(0)
        .expect("a column with a non-null row and one distinct value");
    LocoTraitType::parse(value).map(Some).ok_or_else(|| {
        column_error(format!(
            "'{value}' is not a trait type; expected '{}' or '{}'",
            LocoTraitType::Binary,
            LocoTraitType::Quantitative
        ))
    })
}

/// How many decoded files under a watched root are alive at once.
#[cfg(test)]
pub(crate) mod decode_spy {
    use std::path::{Path, PathBuf};
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::{Arc, LazyLock};

    #[derive(Debug, Default)]
    pub(crate) struct Counts {
        live: AtomicUsize,
        max: AtomicUsize,
    }

    impl Counts {
        pub(crate) fn max(&self) -> usize {
            self.max.load(Ordering::SeqCst)
        }
    }

    static WATCHED: LazyLock<dashmap::DashMap<PathBuf, Arc<Counts>>> =
        LazyLock::new(dashmap::DashMap::new);

    /// Count the decoded files under `root` until [`unwatch`].
    pub(crate) fn watch(root: &Path) -> Arc<Counts> {
        Arc::clone(WATCHED.entry(root.to_path_buf()).or_default().value())
    }

    pub(crate) fn unwatch(root: &Path) {
        WATCHED.remove(root);
    }

    /// One decoded file of a watched root, alive until dropped.
    #[derive(Debug, Default)]
    pub(crate) struct Alive(Option<Arc<Counts>>);

    impl Alive {
        pub(crate) fn for_file(path: &Path) -> Self {
            let counts = WATCHED
                .iter()
                .find(|entry| path.starts_with(entry.key()))
                .map(|entry| Arc::clone(entry.value()));
            Self::count(counts)
        }

        fn count(counts: Option<Arc<Counts>>) -> Self {
            if let Some(counts) = &counts {
                let live = counts.live.fetch_add(1, Ordering::SeqCst) + 1;
                counts.max.fetch_max(live, Ordering::SeqCst);
            }
            Self(counts)
        }
    }

    impl Clone for Alive {
        fn clone(&self) -> Self {
            Self::count(self.0.clone())
        }
    }

    impl Drop for Alive {
        fn drop(&mut self) {
            if let Some(counts) = &self.0 {
                counts.live.fetch_sub(1, Ordering::SeqCst);
            }
        }
    }
}

#[cfg(test)]
mod listing_tests {
    use super::{list_partitioned_root, validate_root};

    fn search(root: &std::path::Path) -> Result<Vec<(std::path::PathBuf, String, String)>, String> {
        validate_root(root, "pop1").map_err(|error| error.to_string())?;
        list_partitioned_root(root, "pop1", &["qt".to_string()], &["chr1".to_string()])
            .map(|(_, files)| files)
            .map_err(|error| error.to_string())
    }

    #[test]
    fn a_root_that_is_a_file_is_refused() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("offsets.parquet");
        std::fs::write(&file, b"").unwrap();
        let error = validate_root(&file, "pop1").expect_err("a file is not a root");
        assert!(error.to_string().contains("not a directory"), "{error}");
    }

    /// A remote root is not stat-checked, but its set segment is.
    #[test]
    fn a_remote_set_directory_serves_only_its_own_set() {
        let other = std::path::Path::new("s3://bucket/loco/sample_set_id=EUR/");
        let error = validate_root(other, "pop1").expect_err("EUR's prefix cannot serve pop1");
        assert!(error.to_string().contains("'sample_set_id=EUR'"), "{error}");
        validate_root(
            std::path::Path::new("s3://bucket/loco/sample_set_id=pop1"),
            "pop1",
        )
        .expect("its own set directory");
        validate_root(std::path::Path::new("gs://bucket/loco/"), "pop1").expect("a run root");
    }

    #[test]
    fn a_root_that_does_not_exist_fails_the_listing() {
        let temp = tempfile::tempdir().unwrap();
        let error = search(&temp.path().join("absent")).expect_err("a missing root is an error");
        assert!(error.contains("does not exist"), "{error}");
    }

    #[test]
    fn a_set_directory_given_for_another_set_fails_the_listing() {
        let temp = tempfile::tempdir().unwrap();
        let other = temp.path().join("sample_set_id=EUR");
        std::fs::create_dir_all(&other).unwrap();
        let error = search(&other).expect_err("EUR's directory cannot serve pop1");
        assert!(
            error.contains("'sample_set_id=EUR'") && error.contains("'pop1'"),
            "{error}"
        );
    }

    #[test]
    fn a_run_root_and_a_set_directory_resolve_to_the_same_search_directory() {
        let temp = tempfile::tempdir().unwrap();
        let set_dir = temp.path().join("sample_set_id=pop1");
        std::fs::create_dir_all(&set_dir).unwrap();
        for root in [temp.path(), set_dir.as_path()] {
            let (searched, files) =
                list_partitioned_root(root, "pop1", &["qt".to_string()], &["chr1".to_string()])
                    .unwrap();
            assert_eq!(searched, set_dir, "root {}", root.display());
            assert!(files.is_empty());
        }
    }

    #[test]
    fn a_missing_set_directory_or_an_empty_match_lists_nothing() {
        let temp = tempfile::tempdir().unwrap();
        assert_eq!(search(temp.path()), Ok(Vec::new()));
        std::fs::create_dir_all(
            temp.path()
                .join("sample_set_id=pop1/chrom=chr2/phenotype_id=qt"),
        )
        .unwrap();
        assert_eq!(search(temp.path()), Ok(Vec::new()));
    }
}

#[cfg(test)]
mod scan_tests {
    use std::fs;

    /// `scan_partitioned_structure` must route chrom/phenotype dir parsing through
    /// the shared parser: real `chrom=`/`phenotype_id=` dirs are discovered, while
    /// the null sentinel and non-partition dirs are skipped (not aborted).
    #[test]
    fn test_scan_partitioned_structure_skips_sentinel_and_non_partition_dirs() {
        let root = tempfile::tempdir().unwrap();
        let sample_set_dir = root.path();

        // A real chrom=chr1/phenotype_id=pheno1/data.parquet leaf.
        let good = sample_set_dir
            .join("chrom=chr1")
            .join("phenotype_id=pheno1");
        fs::create_dir_all(&good).unwrap();
        fs::write(good.join("data.parquet"), b"x").unwrap();

        // A chrom dir with the null sentinel value: must be skipped.
        let sentinel = sample_set_dir
            .join("chrom=__HIVE_DEFAULT_PARTITION__")
            .join("phenotype_id=pheno1");
        fs::create_dir_all(&sentinel).unwrap();
        fs::write(sentinel.join("data.parquet"), b"x").unwrap();

        // A non-partition directory (no '='): must be skipped, not abort the scan.
        fs::create_dir_all(sample_set_dir.join("_metadata")).unwrap();

        // A real chrom dir containing a non-partition phenotype subdir: subdir skipped.
        let bogus_pheno = sample_set_dir.join("chrom=chr2").join("_tmp");
        fs::create_dir_all(&bogus_pheno).unwrap();
        fs::write(bogus_pheno.join("data.parquet"), b"x").unwrap();

        let files = crate::loco_offset_repo::partition_scan::scan_partitioned_structure(
            sample_set_dir,
            &["pheno1".to_string()],
            &["chr1".to_string(), "chr2".to_string()],
        )
        .expect("scan must succeed despite sentinel/non-partition dirs");

        // Only the single valid chrom=chr1/phenotype_id=pheno1 leaf is returned.
        assert_eq!(files.len(), 1);
        let (_, chromosome, phenotype_id) = &files[0];
        assert_eq!(chromosome, "chr1");
        assert_eq!(phenotype_id, "pheno1");
    }
}

/// A leaf written by several legacy runs: the files must cover disjoint
/// samples, because no file order decides which offset a sample gets.
#[cfg(test)]
mod loco_leaf_overlap_tests {
    use super::*;
    use std::fs;

    const PHENOTYPE: &str = "pheno1";
    const CHROMOSOME: &str = "chr1";

    /// One `chrom=chr1/phenotype_id=<phenotype>/<name>` file per
    /// `(name, rows)` under `<root>/sample_set_id=pop1`.
    fn write_leaf(root: &Path, phenotype: &str, files: &[(&str, &[(&str, f64)])]) {
        let leaf = root
            .join("sample_set_id=pop1")
            .join(format!("chrom={CHROMOSOME}"))
            .join(format!("phenotype_id={phenotype}"));
        fs::create_dir_all(&leaf).unwrap();
        for (name, rows) in files {
            let ids: Vec<&str> = rows.iter().map(|(id, _)| *id).collect();
            let offsets: Vec<f64> = rows.iter().map(|(_, offset)| *offset).collect();
            let mut frame = df!("sample_id" => ids, "loco_offset" => offsets).unwrap();
            let mut file = fs::File::create(leaf.join(name)).unwrap();
            ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
        }
    }

    fn master() -> Vec<String> {
        ["s1", "s2", "s3"].map(String::from).to_vec()
    }

    /// Opens `root` as a run does, counting `pop1`'s coverage over every
    /// master sample. Nothing is read for a scope.
    fn open(
        root: &tempfile::TempDir,
        master: &[String],
    ) -> Result<std::sync::Arc<crate::loco_offset_repo::LocoSource>, String> {
        let searches = vec![(
            "pop1".to_string(),
            Some(root.path().to_string_lossy().into_owned()),
            vec![PHENOTYPE.to_string()],
        )];
        let pop1: croaring::Bitmap = (0..master.len() as u32).collect();
        Ok(crate::loco_offset_repo::LocoOffsetCache::new()
            .open_source(
                &searches,
                &[CHROMOSOME.to_string()],
                master,
                &[("pop1", &pop1)],
            )
            .map_err(|error| error.to_string())?)
    }

    fn pop1_reads(phenotypes: &[String]) -> Vec<(String, Vec<String>)> {
        vec![("pop1".to_string(), phenotypes.to_vec())]
    }

    fn assert_names_both_files_and_the_sample(error: &str) {
        for expected in ["a.parquet", "b.parquet", "'s2'"] {
            assert!(error.contains(expected), "missing {expected} in: {error}");
        }
    }

    #[test]
    fn two_files_covering_one_sample_fail_naming_both_files() {
        let root = tempfile::tempdir().unwrap();
        write_leaf(
            root.path(),
            PHENOTYPE,
            &[
                ("a.parquet", &[("s1", 0.1), ("s2", 0.2)]),
                ("b.parquet", &[("s2", 0.9), ("s3", 0.3)]),
            ],
        );
        let error = open(&root, &master())
            .err()
            .expect("counting coverage at open refuses an overlapping leaf");
        assert_names_both_files_and_the_sample(&error);
    }

    #[test]
    fn disjoint_files_in_one_leaf_both_load() {
        let root = tempfile::tempdir().unwrap();
        write_leaf(
            root.path(),
            PHENOTYPE,
            &[
                ("a.parquet", &[("s1", 0.1)]),
                ("b.parquet", &[("s2", 0.2), ("s3", 0.3)]),
            ],
        );
        let master = master();
        let source = open(&root, &master).expect("disjoint legacy files must open");
        let all: croaring::Bitmap = (0..3).collect();
        let coverage = source.coverage("pop1", &all).unwrap();
        assert_eq!(
            coverage.finite(PHENOTYPE, CHROMOSOME),
            Some(3),
            "1 + 2 samples"
        );
        let repo = source
            .read(&pop1_reads(&[PHENOTYPE.to_string()]), CHROMOSOME)
            .unwrap();
        let offsets = repo
            .get_offsets_for_chromosome("pop1", PHENOTYPE, CHROMOSOME, &master)
            .unwrap();
        assert_eq!(offsets.to_vec(), vec![0.1, 0.2, 0.3]);
    }

    /// Files the overlap check examined while loading chr1 of `root`, with
    /// the master index installed as a production GWAS load does.
    fn files_checked_for_overlap(root: &tempfile::TempDir) -> usize {
        let sample_set_dir = root.path().join("sample_set_id=pop1");
        let phenotypes = ["pheno1", "pheno2", "pheno3"].map(String::from);
        let files: Vec<(PathBuf, String)> =
            crate::loco_offset_repo::partition_scan::scan_partitioned_structure(
                &sample_set_dir,
                &phenotypes,
                &[CHROMOSOME.to_string()],
            )
            .unwrap()
            .into_iter()
            .map(|(path, _, phenotype)| (path, phenotype))
            .collect();
        let mut repo = LocoOffsetRepository::aligned(&master());
        repo.load_chromosome("pop1", CHROMOSOME, &files).unwrap()
    }

    #[test]
    fn a_leaf_with_one_file_is_never_checked_for_overlap() {
        let single = tempfile::tempdir().unwrap();
        for phenotype in ["pheno1", "pheno2", "pheno3"] {
            write_leaf(
                single.path(),
                phenotype,
                &[("part-0.parquet", &[("s1", 0.1), ("s2", 0.2), ("s3", 0.3)])],
            );
        }
        assert_eq!(files_checked_for_overlap(&single), 0);

        let mixed = tempfile::tempdir().unwrap();
        write_leaf(
            mixed.path(),
            "pheno1",
            &[("part-0.parquet", &[("s1", 0.1), ("s2", 0.2), ("s3", 0.3)])],
        );
        write_leaf(
            mixed.path(),
            "pheno2",
            &[
                ("a.parquet", &[("s1", 0.1)]),
                ("b.parquet", &[("s2", 0.2), ("s3", 0.3)]),
            ],
        );
        assert_eq!(
            files_checked_for_overlap(&mixed),
            2,
            "only the two files that share pheno2's leaf are checked"
        );
    }

    /// The coverage count at open and a scope's read keep at most a batch of
    /// decoded leaves alive, two per pool thread, whatever the number of
    /// phenotypes the chromosome lists. Each leaf here is one file, so the
    /// spy's count of decoded files is the count of leaves.
    #[test]
    fn decoded_leaves_alive_are_bounded_by_the_pool_not_the_phenotype_count() {
        let threads = 2;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        for n_phenotypes in [8, 48] {
            let root = tempfile::tempdir().unwrap();
            let phenotypes: Vec<String> = (0..n_phenotypes).map(|k| format!("p{k}")).collect();
            for phenotype in &phenotypes {
                write_leaf(
                    root.path(),
                    phenotype,
                    &[("part-0.parquet", &[("s1", 0.1), ("s2", 0.2), ("s3", 0.3)])],
                );
            }
            let searches = vec![(
                "pop1".to_string(),
                Some(root.path().to_string_lossy().into_owned()),
                phenotypes.clone(),
            )];
            let pop1 = croaring::Bitmap::from_range(0..3);
            let alive_at_most = |action: &(dyn Fn() + Sync)| {
                let counts = decode_spy::watch(root.path());
                pool.install(action);
                decode_spy::unwatch(root.path());
                counts.max()
            };
            let source = std::sync::OnceLock::new();
            let counted = alive_at_most(&|| {
                let opened = crate::loco_offset_repo::LocoOffsetCache::new()
                    .open_source(
                        &searches,
                        &[CHROMOSOME.to_string()],
                        &master(),
                        &[("pop1", &pop1)],
                    )
                    .expect("listed");
                let _ = source.set(opened);
            });
            let source = source.get().expect("opened");
            let reads = pop1_reads(&phenotypes);
            let read = alive_at_most(&|| drop(source.read(&reads, CHROMOSOME).unwrap()));

            let bound = 2 * threads;
            assert!(
                (1..=bound).contains(&counted),
                "P={n_phenotypes}: {counted} alive counting"
            );
            assert!(
                (1..=bound).contains(&read),
                "P={n_phenotypes}: {read} alive reading"
            );
            let coverage = source.coverage("pop1", &pop1).unwrap();
            for phenotype in &phenotypes {
                assert_eq!(
                    coverage.classify(phenotype, &[CHROMOSOME.to_string()], 3),
                    crate::loco_offset_repo::LocoCoverage::Sufficient
                );
            }
        }
    }

    /// A remote listing repeats a file when the chromosome filter repeats a
    /// chromosome. The file is one file, not an overlap with itself.
    #[test]
    fn a_file_listed_twice_is_read_once() {
        let root = tempfile::tempdir().unwrap();
        write_leaf(
            root.path(),
            PHENOTYPE,
            &[("part-0.parquet", &[("s1", 0.1), ("s2", 0.2), ("s3", 0.3)])],
        );
        let leaf = root
            .path()
            .join("sample_set_id=pop1")
            .join(format!("chrom={CHROMOSOME}"))
            .join(format!("phenotype_id={PHENOTYPE}"))
            .join("part-0.parquet");
        let listed = (leaf, PHENOTYPE.to_string());
        let master = master();
        let mut repo = LocoOffsetRepository::aligned(&master);

        let checked = repo
            .load_chromosome("pop1", CHROMOSOME, &[listed.clone(), listed])
            .expect("a repeated listing is not an overlap");

        assert_eq!(checked, 0);
        let offsets = repo
            .get_offsets_for_chromosome("pop1", PHENOTYPE, CHROMOSOME, &master)
            .unwrap();
        assert_eq!(offsets.to_vec(), vec![0.1, 0.2, 0.3]);
    }
}

/// WGR records the trait type it fitted each phenotype as in a `trait_type`
/// column. Opening a source reads it with the coverage count, and a run
/// tests each pair against it.
#[cfg(test)]
mod loco_trait_type_tests {
    use super::*;
    use std::fs;

    const SAMPLES: [&str; 3] = ["s1", "s2", "s3"];

    /// One `chrom=<chromosome>/phenotype_id=<phenotype>/part-0.parquet`
    /// under `<root>/sample_set_id=pop1` over every sample, with
    /// `trait_type` per row when `trait_types` is given. Returns the file.
    fn write_leaf(
        root: &Path,
        chromosome: &str,
        phenotype: &str,
        trait_types: Option<[Option<&str>; 3]>,
    ) -> PathBuf {
        write_leaf_file(
            root,
            chromosome,
            phenotype,
            "part-0.parquet",
            &SAMPLES,
            trait_types.map(Vec::from),
        )
    }

    /// The file `name` of one leaf, over `samples`.
    fn write_leaf_file(
        root: &Path,
        chromosome: &str,
        phenotype: &str,
        name: &str,
        samples: &[&str],
        trait_types: Option<Vec<Option<&str>>>,
    ) -> PathBuf {
        let leaf = root
            .join("sample_set_id=pop1")
            .join(format!("chrom={chromosome}"))
            .join(format!("phenotype_id={phenotype}"));
        fs::create_dir_all(&leaf).unwrap();
        let offsets: Vec<f64> = (1..=samples.len()).map(|i| 0.1 * i as f64).collect();
        let mut frame = df!("sample_id" => samples, "loco_offset" => offsets).unwrap();
        if let Some(values) = trait_types {
            frame
                .with_column(Column::new(LocoTraitType::COLUMN.into(), values))
                .unwrap();
        }
        let path = leaf.join(name);
        ParquetWriter::new(fs::File::create(&path).unwrap())
            .finish(&mut frame)
            .unwrap();
        path
    }

    fn recorded(value: &str) -> Option<[Option<&str>; 3]> {
        Some([Some(value); 3])
    }

    /// `pop1`'s coverage over every sample, counted as a run opens LOCO.
    fn open_coverage(
        root: &tempfile::TempDir,
        phenotypes: &[&str],
        chromosomes: &[&str],
    ) -> Result<std::sync::Arc<super::super::source::SetCoverage>, String> {
        let master: Vec<String> = SAMPLES.map(String::from).to_vec();
        let pop1 = Bitmap::from_range(0..3);
        let searches = vec![(
            "pop1".to_string(),
            Some(root.path().to_string_lossy().into_owned()),
            phenotypes.iter().map(|id| id.to_string()).collect(),
        )];
        let chromosomes: Vec<String> = chromosomes.iter().map(|c| c.to_string()).collect();
        let source = crate::loco_offset_repo::LocoOffsetCache::new()
            .open_source(&searches, &chromosomes, &master, &[("pop1", &pop1)])
            .map_err(|error| error.to_string())?;
        source.coverage("pop1", &pop1)
    }

    #[test]
    fn a_recorded_type_admits_its_own_type_and_refuses_the_other() {
        let root = tempfile::tempdir().unwrap();
        write_leaf(root.path(), "chr1", "bt", recorded("binary"));
        write_leaf(root.path(), "chr1", "qt", recorded("quantitative"));
        let coverage = open_coverage(&root, &["bt", "qt"], &["chr1"]).unwrap();

        coverage
            .check_trait_type("bt", LocoTraitType::Binary, "wgr-out")
            .expect("binary offsets test a binary phenotype");
        coverage
            .check_trait_type("qt", LocoTraitType::Quantitative, "wgr-out")
            .expect("quantitative offsets test a quantitative phenotype");

        let error = coverage
            .check_trait_type("qt", LocoTraitType::Binary, "wgr-out")
            .expect_err("quantitative offsets cannot test a binary phenotype");
        for expected in [
            "'qt'",
            "'pop1'",
            "as binary",
            "under 'wgr-out' as quantitative",
            "the same trait type (--trait-type, or trait_type= from Python)",
        ] {
            assert!(error.contains(expected), "missing {expected} in: {error}");
        }
        let error = coverage
            .check_trait_type("bt", LocoTraitType::Quantitative, "wgr-out")
            .expect_err("binary offsets cannot test a quantitative phenotype");
        assert!(
            error.contains("loaded phenotype 'bt' for sample set 'pop1' as quantitative"),
            "{error}"
        );
        assert!(
            error.contains("fitted its LOCO offsets under 'wgr-out' as binary"),
            "{error}"
        );
    }

    /// Files written before WGR recorded a type have no column, or a null
    /// one. Nothing is checked against them.
    #[test]
    fn offsets_with_no_recorded_type_are_not_checked() {
        let root = tempfile::tempdir().unwrap();
        write_leaf(root.path(), "chr1", "absent", None);
        write_leaf(root.path(), "chr1", "null", Some([None; 3]));
        let coverage = open_coverage(&root, &["absent", "null"], &["chr1"]).unwrap();
        for phenotype in ["absent", "null"] {
            for tested in [LocoTraitType::Binary, LocoTraitType::Quantitative] {
                coverage
                    .check_trait_type(phenotype, tested, "wgr-out")
                    .unwrap_or_else(|error| panic!("{phenotype} as {tested}: {error}"));
            }
        }
    }

    #[test]
    fn an_unknown_recorded_type_fails_the_open_naming_the_file() {
        let root = tempfile::tempdir().unwrap();
        let file = write_leaf(root.path(), "chr1", "qt", recorded("continuous"));
        let error = open_coverage(&root, &["qt"], &["chr1"])
            .expect_err("a type WGR never writes is refused");
        assert!(error.contains(&file.display().to_string()), "{error}");
        assert!(
            error.contains("'continuous' is not a trait type"),
            "{error}"
        );
    }

    #[test]
    fn a_file_recording_two_types_fails_the_open_naming_the_file() {
        for (rows, recorded) in [
            (
                [Some("binary"), Some("quantitative"), Some("binary")],
                "record 'binary' and 'quantitative'",
            ),
            (
                [Some("binary"), None, Some("binary")],
                "record 'binary' and 'null'",
            ),
        ] {
            let root = tempfile::tempdir().unwrap();
            let file = write_leaf(root.path(), "chr1", "qt", Some(rows));
            let error = open_coverage(&root, &["qt"], &["chr1"])
                .expect_err("one file holds offsets fitted as one type");
            assert!(
                error.contains(&file.display().to_string()),
                "{rows:?}: {error}"
            );
            assert!(error.contains(recorded), "{rows:?}: {error}");
        }
    }

    /// WGR fits a phenotype once for every chromosome. Files of one pair that
    /// record different types are offsets from two runs, and are refused; a
    /// legacy file beside a recorded one takes the recorded type.
    #[test]
    fn a_pair_recording_two_types_across_chromosomes_fails_the_open() {
        let root = tempfile::tempdir().unwrap();
        write_leaf(root.path(), "chr1", "qt", recorded("binary"));
        write_leaf(root.path(), "chr2", "qt", recorded("quantitative"));
        let error = open_coverage(&root, &["qt"], &["chr1", "chr2"])
            .expect_err("two fitted types for one pair");
        for expected in [
            "'pop1'",
            "'qt'",
            "binary",
            "quantitative",
            "--write-mode overwrite",
        ] {
            assert!(error.contains(expected), "missing {expected} in: {error}");
        }

        let root = tempfile::tempdir().unwrap();
        write_leaf(root.path(), "chr1", "qt", None);
        write_leaf(root.path(), "chr2", "qt", recorded("binary"));
        let coverage = open_coverage(&root, &["qt"], &["chr1", "chr2"]).unwrap();
        assert!(coverage
            .check_trait_type("qt", LocoTraitType::Quantitative, "wgr-out")
            .is_err());
    }

    /// The files of one leaf merge like chromosomes do: two recorded types
    /// fail the open naming the pair, and a legacy file takes the type its
    /// sibling records.
    #[test]
    fn the_files_of_one_leaf_merge_their_recorded_types() {
        let root = tempfile::tempdir().unwrap();
        write_leaf_file(
            root.path(),
            "chr1",
            "qt",
            "a.parquet",
            &["s1"],
            Some(vec![Some("binary")]),
        );
        write_leaf_file(
            root.path(),
            "chr1",
            "qt",
            "b.parquet",
            &["s2", "s3"],
            Some(vec![Some("quantitative"); 2]),
        );
        let error = open_coverage(&root, &["qt"], &["chr1"])
            .expect_err("two files of one leaf record two types");
        for expected in [
            "sample set 'pop1' phenotype 'qt'",
            "both binary and quantitative",
        ] {
            assert!(error.contains(expected), "missing {expected} in: {error}");
        }

        for legacy in [None, Some(vec![None])] {
            let root = tempfile::tempdir().unwrap();
            write_leaf_file(
                root.path(),
                "chr1",
                "qt",
                "a.parquet",
                &["s1"],
                legacy.clone(),
            );
            write_leaf_file(
                root.path(),
                "chr1",
                "qt",
                "b.parquet",
                &["s2", "s3"],
                Some(vec![Some("binary"); 2]),
            );
            let coverage = open_coverage(&root, &["qt"], &["chr1"]).unwrap();
            assert_eq!(coverage.finite("qt", "chr1"), Some(3), "{legacy:?}");
            coverage
                .check_trait_type("qt", LocoTraitType::Binary, "wgr-out")
                .unwrap_or_else(|error| panic!("{legacy:?}: {error}"));
            assert!(
                coverage
                    .check_trait_type("qt", LocoTraitType::Quantitative, "wgr-out")
                    .is_err(),
                "{legacy:?}: the leaf records binary"
            );
        }
    }

    /// A scope's read drops the column before the scan, so even a value the
    /// count would refuse is never decoded there.
    #[test]
    fn a_scope_read_does_not_decode_the_recorded_type() {
        let root = tempfile::tempdir().unwrap();
        let file = write_leaf(root.path(), "chr1", "qt", recorded("continuous"));
        let master: Vec<String> = SAMPLES.map(String::from).to_vec();
        let mut repo = LocoOffsetRepository::aligned(&master);
        repo.load_chromosome("pop1", "chr1", &[(file, "qt".to_string())])
            .expect("the read path skips trait_type");
        let offsets = repo
            .get_offsets_for_chromosome("pop1", "qt", "chr1", &master)
            .unwrap();
        let written: Vec<f64> = (1..=3).map(|i| 0.1 * i as f64).collect();
        assert_eq!(offsets.to_vec(), written);
    }
}
