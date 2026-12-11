//! Phenotype-scoped variant keys from a filtered empiroar GWAS or meta tree.
//!
//! The load opens one `phenotype_id=` directory per Hail table this task will
//! scan. Sibling phenotype directories are not listed. Inside the selected
//! directory, `chrom=` children named by `--chromosomes` are opened when they
//! exist. A tree that left `chrom` in the file stores parquet directly under
//! `phenotype_id=`; those files are read, and `--chromosomes` keeps an id
//! only when its chromosome field is requested. Only `genetic_entity_id` is
//! decoded.

use std::collections::{HashMap, HashSet};
use std::sync::Arc;

use arrow::array::{Array, AsArray};
use empiroar_storage::{create_storage_backend, StorageBackend};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use parquet::arrow::ProjectionMask;
use parquet::file::reader::ChunkReader;

use crate::error::HailError;
use crate::spec::contig_requested;

const ID_COLUMN: &str = "genetic_entity_id";

/// Keys loaded for one phenotype. Workers share this through `Arc` and do not
/// grow it. `keys_loaded` is the source-id count, not the set size.
#[derive(Debug, Clone)]
pub(crate) struct PhenotypeKeys {
    /// Directory opened, or empty when the phenotype has no GWAS partition.
    pub gwas_partition: String,
    /// Written id and its allele swap. A lookup is a borrow of the Hail row's
    /// written id, so the scan does not allocate a swapped string per row.
    pub(crate) ids: HashSet<String>,
    /// Source ids inserted. One GWAS id counts once.
    pub(crate) source_ids: u64,
    pub(crate) ids_skipped: u64,
}

impl PhenotypeKeys {
    pub(crate) fn keys_loaded(&self) -> u64 {
        self.source_ids
    }
}

/// One phenotype's keys, or `None` when its GWAS directory is absent.
pub(crate) type KeySet = Option<Arc<PhenotypeKeys>>;

/// What the key load opened. Tests assert sibling parquet was not read.
#[derive(Debug, Clone, Default)]
pub(crate) struct KeyLoadTrace {
    /// `phenotype_id=` directories that were listed.
    pub phenotype_dirs_listed: Vec<String>,
    /// Parquet files whose bytes were read.
    pub parquet_read: Vec<String>,
    /// `chrom=` directories that were listed.
    pub chrom_dirs_listed: Vec<String>,
}

/// Load keys for `phenotype_ids` before the Hail session opens.
///
/// A phenotype whose directory is absent is `None`. An empty key set for a
/// present directory is still `Some`. A root that cannot be opened, or a
/// sample-set selection that is missing or ambiguous, fails here.
pub(crate) fn load_phenotype_keys(
    gwas_results: &str,
    gwas_sample_set: Option<&str>,
    phenotype_ids: &[String],
    chromosomes: Option<&[String]>,
) -> Result<(HashMap<String, KeySet>, KeyLoadTrace), HailError> {
    let storage = create_storage_backend(gwas_results).map_err(|error| HailError::Io {
        message: format!("open --gwas-results {gwas_results}: {error}"),
    })?;
    let mut trace = KeyLoadTrace::default();
    let sample_dir = resolve_sample_dir(storage.as_ref(), gwas_results, gwas_sample_set)?;
    let mut loaded = HashMap::with_capacity(phenotype_ids.len());
    let mut seen = HashSet::new();
    for phenotype_id in phenotype_ids {
        if !seen.insert(phenotype_id.clone()) {
            continue;
        }
        let keys = load_one(
            storage.as_ref(),
            &sample_dir,
            phenotype_id,
            chromosomes,
            &mut trace,
        )?;
        loaded.insert(phenotype_id.clone(), keys);
    }
    Ok((loaded, trace))
}

fn resolve_sample_dir(
    storage: &dyn StorageBackend,
    root: &str,
    gwas_sample_set: Option<&str>,
) -> Result<String, HailError> {
    let entries = storage
        .list_directory(root)
        .map_err(|error| HailError::GwasKeys {
            message: format!("list {root}: {error}"),
        })?;
    let sample_sets: Vec<&str> = entries
        .iter()
        .filter_map(|name| name.strip_prefix("sample_set_id="))
        .collect();
    let phenotypes: Vec<&str> = entries
        .iter()
        .filter_map(|name| name.strip_prefix("phenotype_id="))
        .collect();
    if !sample_sets.is_empty() && !phenotypes.is_empty() {
        return Err(HailError::GwasKeys {
            message: format!("{root} has both sample_set_id= and phenotype_id= directories"),
        });
    }
    if sample_sets.is_empty() && phenotypes.is_empty() {
        return Err(HailError::GwasKeys {
            message: format!(
                "{root} is neither a GWAS tree (sample_set_id=) nor a meta tree (phenotype_id=)"
            ),
        });
    }
    if phenotypes.is_empty() {
        let selected = match gwas_sample_set {
            Some(value) => match_sample_set(value, &sample_sets, root)?,
            None if sample_sets.len() == 1 => sample_sets[0].to_string(),
            None => {
                return Err(HailError::GwasKeys {
                    message: format!(
                        "{root} has {} sample_set_id= directories; pass --gwas-sample-set",
                        sample_sets.len()
                    ),
                });
            }
        };
        return Ok(storage.join_path(root, &format!("sample_set_id={selected}")));
    }
    if gwas_sample_set.is_some() {
        return Err(HailError::GwasKeys {
            message:
                "--gwas-sample-set selects a GWAS partition; a meta tree has no sample_set_id level"
                    .into(),
        });
    }
    Ok(root.to_string())
}

fn load_one(
    storage: &dyn StorageBackend,
    sample_dir: &str,
    phenotype_id: &str,
    chromosomes: Option<&[String]>,
    trace: &mut KeyLoadTrace,
) -> Result<KeySet, HailError> {
    let segment = format!("phenotype_id={phenotype_id}");
    let pheno_dir = storage.join_path(sample_dir, &segment);
    trace.phenotype_dirs_listed.push(pheno_dir.clone());
    let exists = storage
        .is_directory(&pheno_dir)
        .map_err(|error| HailError::GwasKeys {
            message: format!("stat {pheno_dir}: {error}"),
        })?;
    if !exists {
        log::warn!("gwas phenotype directory missing, key set empty: {pheno_dir}");
        return Ok(None);
    }
    let entries = storage
        .list_directory(&pheno_dir)
        .map_err(|error| HailError::GwasKeys {
            message: format!("list {pheno_dir}: {error}"),
        })?;
    let mut chroms: Vec<(String, String)> = Vec::new();
    let mut saw_chrom_dir = false;
    for name in entries {
        let Some(chrom) = name.strip_prefix("chrom=") else {
            continue;
        };
        saw_chrom_dir = true;
        if let Some(wanted) = chromosomes {
            if !contig_requested(chrom, wanted) {
                continue;
            }
        }
        let path = storage.join_path(&pheno_dir, &name);
        trace.chrom_dirs_listed.push(path.clone());
        chroms.push((chrom.to_string(), path));
    }
    chroms.sort_by(|left, right| left.0.cmp(&right.0));
    let mut ids = HashSet::new();
    let mut source_ids = 0u64;
    let mut ids_skipped = 0u64;
    for (_chrom, path) in chroms {
        ingest_dir(
            storage,
            &path,
            chromosomes,
            trace,
            &mut ids,
            &mut source_ids,
            &mut ids_skipped,
        )?;
    }
    // A tree that left `chrom` in the file stores parquet directly under the
    // phenotype directory. A `chrom=` layout whose selection matched nothing
    // is not that tree: the key set stays empty.
    if !saw_chrom_dir {
        ingest_dir(
            storage,
            &pheno_dir,
            chromosomes,
            trace,
            &mut ids,
            &mut source_ids,
            &mut ids_skipped,
        )?;
    }
    Ok(Some(Arc::new(PhenotypeKeys {
        gwas_partition: pheno_dir,
        ids,
        source_ids,
        ids_skipped,
    })))
}

fn ingest_dir(
    storage: &dyn StorageBackend,
    dir: &str,
    chromosomes: Option<&[String]>,
    trace: &mut KeyLoadTrace,
    ids: &mut HashSet<String>,
    source_ids: &mut u64,
    ids_skipped: &mut u64,
) -> Result<(), HailError> {
    for file in parquet_children(storage, dir)? {
        trace.parquet_read.push(file.clone());
        let (parsed, skipped) = read_ids(storage, &file, chromosomes)?;
        *ids_skipped += skipped;
        for id in parsed {
            let stripped = strip_chrom_prefix(&id);
            let Some(swapped) = swap_alleles(&stripped) else {
                *ids_skipped += 1;
                continue;
            };
            if let Some(wanted) = chromosomes {
                let chrom = stripped.split(':').next().unwrap_or("");
                if !contig_requested(chrom, wanted) {
                    continue;
                }
            }
            let fresh = !ids.contains(&stripped);
            ids.insert(stripped);
            ids.insert(swapped);
            if fresh {
                *source_ids += 1;
            }
        }
    }
    Ok(())
}

fn parquet_children(storage: &dyn StorageBackend, dir: &str) -> Result<Vec<String>, HailError> {
    let entries = storage
        .list_directory(dir)
        .map_err(|error| HailError::GwasKeys {
            message: format!("list {dir}: {error}"),
        })?;
    let mut files = Vec::new();
    for name in entries {
        if name.ends_with(".parquet") {
            files.push(storage.join_path(dir, &name));
        }
    }
    files.sort();
    Ok(files)
}

fn read_ids(
    storage: &dyn StorageBackend,
    path: &str,
    chromosomes: Option<&[String]>,
) -> Result<(Vec<String>, u64), HailError> {
    if empiroar_storage::is_remote(path) {
        // No object-store range reader yet; remote still loads the full object.
        let bytes = storage
            .read_file(path)
            .map_err(|error| HailError::GwasKeys {
                message: format!("read {path}: {error}"),
            })?;
        return project_ids(path, bytes::Bytes::from(bytes), chromosomes);
    }
    let file = std::fs::File::open(path).map_err(|error| HailError::GwasKeys {
        message: format!("open {path}: {error}"),
    })?;
    project_ids(path, file, chromosomes)
}

fn project_ids<R: ChunkReader + 'static>(
    path: &str,
    reader: R,
    chromosomes: Option<&[String]>,
) -> Result<(Vec<String>, u64), HailError> {
    let builder =
        ParquetRecordBatchReaderBuilder::try_new(reader).map_err(|error| HailError::GwasKeys {
            message: format!("open parquet {path}: {error}"),
        })?;
    let metadata = builder.metadata().clone();
    let index = metadata
        .file_metadata()
        .schema_descr()
        .columns()
        .iter()
        .position(|column| column.name() == ID_COLUMN)
        .ok_or_else(|| HailError::GwasKeys {
            message: format!("{path} has no {ID_COLUMN} column"),
        })?;
    let chrom_index = chromosomes.and_then(|_| {
        metadata
            .file_metadata()
            .schema_descr()
            .columns()
            .iter()
            .position(|column| column.name() == "chrom")
    });
    let keep = row_groups_for_chromosomes(&metadata, chrom_index, chromosomes);
    let mask = ProjectionMask::leaves(metadata.file_metadata().schema_descr(), [index]);
    let reader = builder
        .with_row_groups(keep)
        .with_projection(mask)
        .build()
        .map_err(|error| HailError::GwasKeys {
            message: format!("project {path}: {error}"),
        })?;
    let mut ids = Vec::new();
    let mut skipped = 0u64;
    for batch in reader {
        let batch = batch.map_err(|error| HailError::GwasKeys {
            message: format!("decode {path}: {error}"),
        })?;
        let column = batch
            .column_by_name(ID_COLUMN)
            .ok_or_else(|| HailError::GwasKeys {
                message: format!("{path} projection dropped {ID_COLUMN}"),
            })?;
        append_ids(column, &mut ids, &mut skipped).map_err(|message| HailError::GwasKeys {
            message: format!("{path} {message}"),
        })?;
    }
    Ok((ids, skipped))
}

fn append_ids(
    column: &arrow::array::ArrayRef,
    ids: &mut Vec<String>,
    skipped: &mut u64,
) -> Result<(), String> {
    if let Some(values) = column.as_string_opt::<i32>() {
        push_string(values, ids, skipped);
        return Ok(());
    }
    if let Some(values) = column.as_string_opt::<i64>() {
        push_string(values, ids, skipped);
        return Ok(());
    }
    if let Some(values) = column.as_string_view_opt() {
        for index in 0..values.len() {
            if values.is_null(index) {
                *skipped += 1;
                continue;
            }
            ids.push(values.value(index).to_string());
        }
        return Ok(());
    }
    Err(format!(
        "{ID_COLUMN} is {:?}, expected a string column",
        column.data_type()
    ))
}

fn push_string<O: arrow::array::OffsetSizeTrait>(
    values: &arrow::array::GenericByteArray<arrow::datatypes::GenericStringType<O>>,
    ids: &mut Vec<String>,
    skipped: &mut u64,
) {
    for index in 0..values.len() {
        if values.is_null(index) {
            *skipped += 1;
            continue;
        }
        ids.push(values.value(index).to_string());
    }
}

/// Row groups whose `chrom` statistics are entirely outside the request.
///
/// A group is skipped only when min and max are both present, equal, and not
/// requested. Missing statistics are read so the id filter can drop them.
fn row_groups_for_chromosomes(
    metadata: &parquet::file::metadata::ParquetMetaData,
    chrom_index: Option<usize>,
    chromosomes: Option<&[String]>,
) -> Vec<usize> {
    let Some(chromosomes) = chromosomes else {
        return (0..metadata.num_row_groups()).collect();
    };
    let Some(column) = chrom_index else {
        return (0..metadata.num_row_groups()).collect();
    };
    (0..metadata.num_row_groups())
        .filter(|group| {
            let Some(stats) = metadata.row_group(*group).column(column).statistics() else {
                return true;
            };
            match (stats.min_bytes_opt(), stats.max_bytes_opt()) {
                (Some(min), Some(max)) if min == max => {
                    let text = String::from_utf8_lossy(min);
                    contig_requested(text.as_ref(), chromosomes)
                }
                _ => true,
            }
        })
        .collect()
}

/// Strip one leading `chr` from the chromosome field of a four-field id.
pub(crate) fn strip_chrom_prefix(id: &str) -> String {
    let Some((chrom, rest)) = id.split_once(':') else {
        return id.to_string();
    };
    let chrom = chrom.strip_prefix("chr").unwrap_or(chrom);
    format!("{chrom}:{rest}")
}

/// `{chrom}:{pos}:{alleles[1]}:{alleles[0]}` when the id is four colon fields.
pub(crate) fn swap_alleles(id: &str) -> Option<String> {
    let mut parts = id.split(':');
    let chrom = parts.next()?;
    let pos = parts.next()?;
    let other = parts.next()?;
    let effect = parts.next()?;
    if parts.next().is_some() || chrom.is_empty() || pos.is_empty() {
        return None;
    }
    Some(format!("{chrom}:{pos}:{effect}:{other}"))
}

/// True when `written` or its allele swap is in `keys`.
pub(crate) fn key_hit(keys: Option<&PhenotypeKeys>, written: &str) -> bool {
    keys.is_some_and(|keys| keys.ids.contains(written))
}

/// Exact match, or the one child whose name differs only by case.
///
/// Hail tasks pass `EUR`. The filtered GWAS tree stores `eur`. Two children
/// that differ only by case is an error, so the fold cannot pick one.
fn match_sample_set(value: &str, sample_sets: &[&str], root: &str) -> Result<String, HailError> {
    if sample_sets.contains(&value) {
        return Ok(value.to_string());
    }
    let folded: Vec<&str> = sample_sets
        .iter()
        .copied()
        .filter(|name| name.eq_ignore_ascii_case(value))
        .collect();
    match folded.as_slice() {
        [one] => Ok((*one).to_string()),
        [] => {
            let mut available: Vec<String> = sample_sets
                .iter()
                .map(|name| format!("sample_set_id={name}"))
                .collect();
            available.sort_unstable();
            Err(HailError::GwasKeys {
                message: format!(
                    "--gwas-sample-set {value} is not a sample_set_id= directory under {root}; available: {}",
                    available.join(", ")
                ),
            })
        }
        _ => Err(HailError::GwasKeys {
            message: format!(
                "--gwas-sample-set {value} matches {} sample_set_id= directories that differ only by case under {root}",
                folded.len()
            ),
        }),
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn utf8_view_ids_are_loaded() {
        let view = arrow::array::StringViewArray::from(vec!["1:100:A:T", "chr1:200:C:G"]);
        let mut ids = Vec::new();
        let mut skipped = 0;
        let column: arrow::array::ArrayRef = std::sync::Arc::new(view);
        append_ids(&column, &mut ids, &mut skipped).unwrap();
        assert_eq!(
            ids,
            vec!["1:100:A:T".to_string(), "chr1:200:C:G".to_string()]
        );
        assert_eq!(skipped, 0);
    }

    #[test]
    fn strip_and_swap_round_trip_the_written_id() {
        assert_eq!(strip_chrom_prefix("chr1:100:A:T"), "1:100:A:T");
        assert_eq!(strip_chrom_prefix("1:100:A:T"), "1:100:A:T");
        assert_eq!(swap_alleles("1:100:A:T").as_deref(), Some("1:100:T:A"));
        assert!(swap_alleles("not-an-id").is_none());
        assert!(swap_alleles("1:100:A").is_none());
    }
}
