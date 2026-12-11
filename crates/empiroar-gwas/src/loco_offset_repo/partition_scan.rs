//! Discover LOCO parquet files under a partitioned sample-set root.
//!
//! Local scans walk `chrom=/phenotype_id=` directories. Remote scans list or
//! probe object-store prefixes. Neither path changes the partition keys.

use empiroar_storage::partition_columns;
use empiroar_storage::partition_encoding::{
    build_partition_segment, parse_partition_segment, PartitionValue,
};
use log::{debug, info};
use rayon::prelude::*;
use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};

/// Scan partitioned directory structure for parquet files (local filesystem)
///
/// Returns: Vec<(file_path, chromosome, phenotype_id)>
pub(crate) fn scan_partitioned_structure(
    sample_set_dir: &Path,
    phenotype_ids: &[String],
    chromosomes: &[String],
) -> Result<Vec<(PathBuf, String, String)>, Box<dyn Error>> {
    let mut parquet_files = Vec::new();

    // Look for chrom=* subdirectories
    for chrom_entry in fs::read_dir(sample_set_dir)? {
        let chrom_entry = chrom_entry?;
        let chrom_path = chrom_entry.path();

        if !chrom_path.is_dir() {
            continue;
        }

        // Extract chromosome from directory name (chrom=chr1 -> chr1) via the
        // shared parser. A parse error, a non-chrom column, or the null
        // sentinel (PartitionValue::Null) all map to the existing skip path.
        let chromosome = match chrom_path
            .file_name()
            .and_then(|name| name.to_str())
            .map(parse_partition_segment)
        {
            Some(Ok((col, PartitionValue::Value(v))))
                if col == empiroar_storage::partition_columns::CHROM =>
            {
                v.to_string()
            }
            _ => {
                debug!("   Skipping non-chrom directory: {}", chrom_path.display());
                continue;
            }
        };

        if !chromosomes.contains(&chromosome) {
            debug!("   Skipping chromosome {} (not in filter)", chromosome);
            continue;
        }

        // Look for phenotype_id=* subdirectories within chrom
        for pheno_entry in fs::read_dir(&chrom_path)? {
            let pheno_entry = pheno_entry?;
            let pheno_path = pheno_entry.path();

            if !pheno_path.is_dir() {
                continue;
            }

            // Extract phenotype_id from directory name via the shared parser.
            // A parse error, a non-phenotype_id column, or the null sentinel
            // (PartitionValue::Null) all map to the existing skip path.
            let phenotype_id = match pheno_path
                .file_name()
                .and_then(|name| name.to_str())
                .map(parse_partition_segment)
            {
                Some(Ok((col, PartitionValue::Value(v))))
                    if col == empiroar_storage::partition_columns::PHENOTYPE_ID =>
                {
                    v.to_string()
                }
                _ => {
                    debug!(
                        "   Skipping non-phenotype_id directory: {}",
                        pheno_path.display()
                    );
                    continue;
                }
            };

            if !phenotype_ids.contains(&phenotype_id) {
                debug!("   Skipping phenotype {} (not in filter)", phenotype_id);
                continue;
            }

            // Look for .parquet files within phenotype_id directory
            for file_entry in fs::read_dir(&pheno_path)? {
                let file_entry = file_entry?;
                let file_path = file_entry.path();

                if file_path.is_file()
                    && file_path
                        .extension()
                        .and_then(|ext| ext.to_str())
                        .map(|ext| ext.eq_ignore_ascii_case("parquet"))
                        .unwrap_or(false)
                {
                    debug!(
                        "      Found parquet: {} (chrom={}, phenotype={})",
                        file_path.display(),
                        chromosome,
                        phenotype_id
                    );
                    parquet_files.push((file_path, chromosome.clone(), phenotype_id.clone()));
                }
            }
        }
    }

    Ok(parquet_files)
}

/// List a remote (GCS, S3) sample-set prefix for `chromosomes` x
/// `phenotype_ids`: `(file_path, chromosome, phenotype_id)`.
pub(crate) fn scan_partitioned_structure_remote(
    sample_set_dir: &Path,
    phenotype_ids: &[String],
    chromosomes: &[String],
) -> Result<Vec<(PathBuf, String, String)>, Box<dyn Error>> {
    list_remote_partitions(sample_set_dir, chromosomes, phenotype_ids)
}

/// List `chrom=*/phenotype_id=*/*.parquet` under a remote sample-set prefix.
///
/// One `list` per `(chromosome, phenotype)` directory, in parallel. A
/// `list_directory` error fails the sample-set load. A prefix that lists
/// nothing, including one that does not exist, adds no file; when none
/// lists a file the result is empty and the coverage filter classifies the
/// set's pairs as `search_path_empty`. The previous
/// discovery opened each glob with `scan_parquet(...).limit(0).collect()`,
/// which downloads column bytes and then `load_from_parquet` downloads
/// them again.
fn list_remote_partitions(
    sample_set_dir: &Path,
    chromosomes: &[String],
    phenotype_ids: &[String],
) -> Result<Vec<(PathBuf, String, String)>, Box<dyn Error>> {
    let base = sample_set_dir.to_string_lossy();
    let base = base.trim_end_matches('/');
    let backend = empiroar_storage::create_storage_backend(base)
        .map_err(|error| -> Box<dyn Error> { error.to_string().into() })?;
    let pairs: Vec<(String, String)> = chromosomes
        .iter()
        .flat_map(|chromosome| {
            phenotype_ids
                .iter()
                .map(move |phenotype| (chromosome.clone(), phenotype.clone()))
        })
        .collect();
    let listed = pairs
        .par_iter()
        .map(|(chromosome, phenotype)| {
            let chrom_segment = build_partition_segment(partition_columns::CHROM, chromosome)
                .map_err(|error| error.to_string())?;
            let pheno_segment = build_partition_segment(partition_columns::PHENOTYPE_ID, phenotype)
                .map_err(|error| error.to_string())?;
            let directory = format!("{base}/{chrom_segment}/{pheno_segment}");
            // A remote list error fails this sample set. Local listing
            // returns an empty vec for a path that does not exist; a
            // remote error is a failed list, not a missing partition.
            let names = backend.list_directory(&directory).map_err(|error| {
                format!("failed to list LOCO offsets at '{directory}': {error}")
            })?;
            let files = names
                .into_iter()
                .filter(|name| name.to_ascii_lowercase().ends_with(".parquet"))
                .map(|name| {
                    (
                        PathBuf::from(format!("{directory}/{name}")),
                        chromosome.clone(),
                        phenotype.clone(),
                    )
                })
                .collect::<Vec<_>>();
            Ok::<_, String>(files)
        })
        .collect::<Result<Vec<_>, String>>()
        .map_err(|error| -> Box<dyn Error> { error.into() })?;
    let files = listed.into_iter().flatten().collect::<Vec<_>>();
    info!(
        "   Listed {} LOCO parquet file(s) under {}",
        files.len(),
        sample_set_dir.display()
    );
    Ok(files)
}
