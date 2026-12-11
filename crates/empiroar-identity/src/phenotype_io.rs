use std::collections::{HashMap, HashSet};
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

use polars::polars_utils::pl_path::PlRefPath;
use polars::prelude::*;
use rayon::prelude::*;

use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_storage::read_text_file;

use crate::phenotype_classification::detect_binary_encoding;
use crate::sample_utils::extract_sample_ids;
use croaring::Bitmap;

/// Read phenotype IDs from a line-delimited file
///
/// Supports:
/// - One phenotype ID per line
/// - Empty lines are ignored
/// - Lines starting with '#' are treated as comments
/// - Inline comments (text after '#') are stripped
/// - Leading/trailing whitespace is trimmed
///
/// A local file needs no setup; a remote (`gs://`/`s3://`) file is read
/// through the process's accepted storage policy (see
/// `empiroar_storage::configure_storage_policy`), so an unconfigured
/// process fails with the named missing-policy error before any store or
/// client is constructed.
pub fn read_phenotype_ids_from_file(file_path: &str) -> io::Result<Vec<String>> {
    let contents = read_text_file(file_path)?;
    let phenotype_ids: Vec<String> = contents
        .lines()
        // Strip inline comments (everything after first #)
        .map(|s| s.split('#').next().unwrap_or(""))
        .map(|s| s.trim())
        .filter(|s| !s.is_empty())
        .map(|s| s.to_string())
        .collect();
    Ok(phenotype_ids)
}

/// Resolve parquet inputs from local filesystem or a remote object store.
///
/// Supports:
/// - Remote paths (`gs://` or `s3://`, either a `bucket/path/` prefix or a
///   `bucket/path/file.parquet` object)
/// - Local single parquet file
/// - Local directory containing parquet files
pub fn list_parquet_files(path: &Path) -> io::Result<Vec<PathBuf>> {
    let path_str = path.to_string_lossy();

    // Remote prefixes are handed to polars `scan_parquet` as a glob. Both gs:// and
    // s3:// are supported: the polars `gcp`/`aws` features are enabled, and polars
    // builds its object_store client from the ambient environment
    // (`AmazonS3Builder::from_env`), which resolves credentials via the standard AWS
    // chain (static env, web-identity/IRSA, ECS task role, EC2 instance-profile IMDS).
    // A region must be set (`AWS_REGION`/`AWS_DEFAULT_REGION` or `~/.aws/config`);
    // otherwise polars falls back to a bucket-region probe. No explicit
    // `cloud_options`/`storage_options` are passed here.
    if empiroar_storage::is_remote(&path_str) {
        let pattern = if path_str.ends_with('/') {
            format!("{}*.parquet", path_str)
        } else {
            path_str.to_string()
        };
        return Ok(vec![PathBuf::from(pattern)]);
    }

    if path.is_file() {
        if path.extension().is_some_and(|ext| ext == "parquet") {
            return Ok(vec![path.to_path_buf()]);
        }

        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "Path is a file but does not have .parquet extension: {}",
                path.display()
            ),
        ));
    }

    if path.is_dir() {
        let mut files = Vec::new();
        for entry in fs::read_dir(path)? {
            let entry = entry?;
            let entry_path = entry.path();
            if entry_path.is_file() && entry_path.extension().is_some_and(|ext| ext == "parquet") {
                files.push(entry_path);
            }
        }
        return Ok(files);
    }

    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("Path is neither a file nor a directory: {}", path.display()),
    ))
}

/// Converts a polars DataFrame (long format) to bitmap representation with optional phenotype filtering.
///
/// Binary Traits only. Supported encodings:
/// - 0/1: null=missing, 0=control, 1=case
/// - 1/2: null=missing, 1=control, 2=case
/// - 0/1/2: 0=missing, 1=control, 2=case (no nulls)
pub fn convert_long_phe_df_to_bitmaps(
    df: &DataFrame,
    ordered_sample_ids: &[String],
    phenotype_ids: Option<&[String]>,
    sample_id_column: &str,
) -> io::Result<Vec<PhenotypeBitmap>> {
    let eid_to_index: HashMap<String, u32> = ordered_sample_ids
        .iter()
        .enumerate()
        .map(|(idx, eid)| (eid.clone(), idx as u32))
        .collect();

    let eids = extract_sample_ids(df.column(sample_id_column).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Error accessing '{}' column: {}", sample_id_column, e),
        )
    })?)
    .map_err(|e| io::Error::new(io::ErrorKind::InvalidData, e.to_string()))?;

    let field_names = df
        .column("FieldName")
        .and_then(|col| col.str())
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Error with 'FieldName' column: {}", e),
            )
        })?;

    let cc_series = df.column("CASE_CONTROL").map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Error with 'CASE_CONTROL' column: {}", e),
        )
    })?;

    let encoding = detect_binary_encoding(cc_series)?;
    let case_value = encoding.case_value();

    let case_controls = cc_series.i32().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Error casting 'CASE_CONTROL' to i32: {}", e),
        )
    })?;

    let unique_field_names_series = field_names.unique().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Error getting unique field names: {}", e),
        )
    })?;

    let unique_field_names: Vec<String> = (0..unique_field_names_series.len())
        .filter_map(|i| unique_field_names_series.get(i).map(|v| v.to_string()))
        .collect();

    let filter_set = phenotype_ids.map(|ids| ids.iter().cloned().collect::<HashSet<String>>());

    let result: Vec<PhenotypeBitmap> = unique_field_names
        .par_iter()
        .filter(|field_name| {
            filter_set
                .as_ref()
                .is_none_or(|f| f.contains(field_name.as_str()))
        })
        .map(|field_name| {
            let mut cases = Bitmap::new();
            let mut found_samples = Bitmap::new();

            for row_idx in 0..df.height() {
                if field_names.get(row_idx).unwrap_or("") != field_name.as_str() {
                    continue;
                }
                let eid = match eids.get(row_idx) {
                    Some(eid) => eid,
                    None => continue,
                };
                if let Some(&index) = eid_to_index.get(eid) {
                    if let Some(val) = case_controls.get(row_idx) {
                        if encoding.is_value_missing(val) {
                            continue; // 0 in ZeroOneTwo → missing
                        }
                        found_samples.add(index);
                        if val == case_value {
                            cases.add(index);
                        }
                    }
                }
            }

            let mut missing = Bitmap::new();
            for i in 0..ordered_sample_ids.len() as u32 {
                missing.add(i);
            }
            missing -= &found_samples;

            PhenotypeBitmap {
                id: field_name.clone(),
                cases,
                missing,
            }
        })
        .collect();

    Ok(result)
}

/// Reads long-format phenotype parquet files and converts to bitmaps.
///
/// Binary Traits only. Supported encodings:
/// - 0/1: null=missing, 0=control, 1=case
/// - 1/2: null=missing, 1=control, 2=case
/// - 0/1/2: 0=missing, 1=control, 2=case (no nulls)
pub fn phenotype_parquet_to_bitmaps_filtered<P: AsRef<Path>>(
    parquet_path: P,
    ordered_sample_ids: &[String],
    phenotype_ids: Option<&[String]>,
    sample_id_column: &str,
) -> io::Result<Vec<PhenotypeBitmap>> {
    let path = parquet_path.as_ref();

    let eid_to_index: HashMap<String, u32> = ordered_sample_ids
        .iter()
        .enumerate()
        .map(|(idx, eid)| (eid.clone(), idx as u32))
        .collect();

    let filter_set = phenotype_ids.map(|ids| ids.iter().cloned().collect::<HashSet<String>>());

    let parquet_files = list_parquet_files(path)?;
    if parquet_files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("No parquet files found in directory: {}", path.display()),
        ));
    }

    let mut phenotype_bitmaps: HashMap<String, (Bitmap, Bitmap)> = HashMap::new();

    for file_path in &parquet_files {
        let pl_path =
            PlRefPath::new(file_path.to_str().ok_or_else(|| {
                io::Error::new(io::ErrorKind::InvalidInput, "Invalid path string")
            })?);
        let lf = LazyFrame::scan_parquet(pl_path, ScanArgsParquet::default()).map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Failed to read parquet file {}: {}", file_path.display(), e),
            )
        })?;

        let lf = if let Some(ref filter) = filter_set {
            let filter_expr = filter
                .iter()
                .map(|phe| col("FieldName").eq(lit(phe.clone())))
                .reduce(|acc, expr| acc.or(expr))
                .unwrap_or_else(|| col("FieldName").eq(lit("")));
            lf.filter(filter_expr)
        } else {
            lf
        };

        let lf = lf
            .with_column(col(sample_id_column).cast(DataType::String))
            .with_column(col("CASE_CONTROL").cast(DataType::Int32));

        let df_unique_phenotypes = lf
            .clone()
            .select([col("FieldName")])
            .unique(None, UniqueKeepStrategy::First)
            .collect()
            .map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Failed to collect unique phenotypes: {}", e),
                )
            })?;

        let phenotypes = df_unique_phenotypes
            .column("FieldName")
            .map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Failed to get FieldName column: {}", e),
                )
            })?
            .str()
            .map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Failed to convert FieldName to string: {}", e),
                )
            })?;

        let valid_phenotypes: Vec<String> = (0..phenotypes.len())
            .filter_map(|i| {
                let phenotype = phenotypes.get(i).map(|s| s.to_string());
                if let Some(pheno) = phenotype {
                    if filter_set.as_ref().is_none_or(|f| f.contains(&pheno)) {
                        return Some(pheno);
                    }
                }
                None
            })
            .collect();

        for phenotype in valid_phenotypes {
            let phenotype_df = lf
                .clone()
                .filter(col("FieldName").eq(lit(phenotype.clone())))
                .collect()
                .map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Failed to collect data for phenotype {}: {}", phenotype, e),
                    )
                })?;

            let eids = phenotype_df
                .column(sample_id_column)
                .map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Failed to get {} column: {}", sample_id_column, e),
                    )
                })?
                .str()
                .map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Failed to convert {} to string: {}", sample_id_column, e),
                    )
                })?;

            let cc_series = phenotype_df.column("CASE_CONTROL").map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Failed to get CASE_CONTROL column: {}", e),
                )
            })?;

            let encoding = detect_binary_encoding(cc_series)?;
            let case_value = encoding.case_value();

            let case_controls = cc_series.i32().map_err(|e| {
                io::Error::new(
                    io::ErrorKind::InvalidData,
                    format!("Failed to convert CASE_CONTROL to i32: {}", e),
                )
            })?;

            let (cases, found_samples) = phenotype_bitmaps
                .entry(phenotype.clone())
                .or_insert_with(|| (Bitmap::new(), Bitmap::new()));

            for i in 0..eids.len() {
                if let Some(eid) = eids.get(i) {
                    if let Some(&index) = eid_to_index.get(eid) {
                        if let Some(val) = case_controls.get(i) {
                            if encoding.is_value_missing(val) {
                                continue;
                            }
                            found_samples.add(index);
                            if val == case_value {
                                cases.add(index);
                            }
                        }
                    }
                }
            }
        }
    }

    let result: Vec<PhenotypeBitmap> = phenotype_bitmaps
        .into_par_iter()
        .map(|(id, (cases, found_samples))| {
            let mut missing = Bitmap::new();
            for i in 0..ordered_sample_ids.len() as u32 {
                missing.add(i);
            }
            missing -= &found_samples;

            PhenotypeBitmap { id, cases, missing }
        })
        .collect();

    Ok(result)
}
