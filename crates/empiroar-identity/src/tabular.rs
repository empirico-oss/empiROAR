//! Resolve a phenotype or covariate path to a parquet scan or a local delimited scan.
//!
//! Analysis callers keep using the repository traits. This module is the only
//! place that knows a path might be CSV, TSV, or a headered text file.

use std::fs::File;
use std::io::{self, BufRead, BufReader, Read};
use std::path::{Path, PathBuf};

use polars::polars_utils::pl_path::PlRefPath;
use polars::prelude::*;

/// How a resolved path is scanned.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum TableContainer {
    /// One parquet file, a directory of parquet files, or a remote parquet URI.
    Parquet,
    /// One local delimited file. `separator` is `b','` or `b'\t'`.
    Delimited { separator: u8 },
}

/// A phenotype or covariate path opened as one scanner.
///
/// Parquet directories keep their shard list. A delimited cohort is one file.
#[derive(Debug, Clone)]
pub struct TabularSource {
    path: PathBuf,
    container: TableContainer,
    files: Vec<PathBuf>,
}

/// Field values treated as null in a delimited phenotype or covariate file.
///
/// Empty fields are null via `missing_is_null`, not via this list.
pub const DELIMITED_NULL_TOKENS: &[&str] = &[
    "NA", "NaN", "nan", "N/A", "n/a", "NULL", "null", "None", "none", ".",
];

const LONG_FORMAT_COLUMNS: &[&str] = &["FieldName", "CASE_CONTROL"];
/// Files of a remote source read at once. Each caller holds up to this
/// many files' decoded columns.
const REMOTE_CONCURRENT_READS: usize = 8;
const SNIFF_BYTE_CAP: usize = 8192;

impl TabularSource {
    /// Resolve `path` to a container and a file list.
    ///
    /// Does not parse the table body. A `.txt` or extensionless path reads only
    /// the first non-empty line to choose a separator.
    pub fn open(path: &Path) -> io::Result<Self> {
        let path_str = path.to_string_lossy();
        if empiroar_storage::is_remote(&path_str) {
            return open_remote(path, &path_str);
        }
        if path.is_dir() {
            return open_directory(path);
        }
        if path.is_file() {
            return open_file(path);
        }
        Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("Path does not exist: {}", path.display()),
        ))
    }

    pub fn path(&self) -> &Path {
        &self.path
    }

    pub fn container(&self) -> &TableContainer {
        &self.container
    }

    /// Parquet shards, or the single delimited file.
    pub fn files(&self) -> &[PathBuf] {
        &self.files
    }

    /// Files a caller reads at once: eight for a remote source, whose reads
    /// wait on the object store, and one for a local source.
    pub(crate) fn concurrent_reads(&self) -> usize {
        if empiroar_storage::is_remote(&self.path.to_string_lossy()) {
            REMOTE_CONCURRENT_READS
        } else {
            1
        }
    }

    /// `read` every file, eight at once for a remote source and one at a
    /// time for a local one, and hand each result to `visit` in file order.
    /// A batch's results are visited before the next batch is read, so at
    /// most one batch is held; the first error in file order is returned.
    pub fn read_in_order<T: Send>(
        &self,
        read: impl Fn(&Path) -> io::Result<T> + Sync,
        mut visit: impl FnMut(&Path, T) -> io::Result<()>,
    ) -> io::Result<()> {
        read_batches_in_order(
            &self.files,
            self.concurrent_reads(),
            |file| read(file),
            |file, value| visit(file, value),
        )
    }

    /// Lazy scan of one resolved file.
    ///
    /// `file` must be one of [`Self::files`]. Delimited sources ignore `file`
    /// and scan their only path, so a caller can use the same loop for both
    /// containers. `sample_id_column` is read as `String` in a delimited file,
    /// before dtype inference, so a zero-padded id such as `0001` stays `0001`.
    /// Parquet scans ignore it and keep the file dtype.
    pub fn scan(&self, file: &Path, sample_id_column: &str) -> io::Result<LazyFrame> {
        match self.container {
            TableContainer::Parquet => {
                let pl_path = PlRefPath::try_from_path(file).map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidInput,
                        format!("Invalid parquet path {}: {}", file.display(), e),
                    )
                })?;
                LazyFrame::scan_parquet(pl_path, ScanArgsParquet::default()).map_err(|e| {
                    io::Error::new(
                        io::ErrorKind::InvalidData,
                        format!("Failed to scan parquet file {}: {}", file.display(), e),
                    )
                })
            }
            TableContainer::Delimited { separator } => {
                scan_delimited(&self.path, separator, sample_id_column)
            }
        }
    }

    /// Column names from the first file's schema. Does not collect rows.
    pub fn schema_names(&self) -> io::Result<Vec<String>> {
        let file = self.files.first().ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::NotFound,
                format!("No files resolved for {}", self.path.display()),
            )
        })?;
        // Names only. The sample-id pin is unused; long-format rejection does
        // not depend on which column is the id.
        let mut lf = self.scan(file, "")?;
        let schema = lf.collect_schema().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Failed to read schema from {}: {}", self.path.display(), e),
            )
        })?;
        let names: Vec<String> = schema.iter_names().map(|name| name.to_string()).collect();
        if matches!(self.container, TableContainer::Delimited { .. }) {
            reject_delimited_long_format(&self.path, &names)?;
        }
        Ok(names)
    }
}

/// `read` every item, `batch` at once, and hand each result to `visit` in
/// item order; the first error in item order is returned.
///
/// A batch of several items reads each on its own scoped thread, not on the
/// rayon pool: the reads block on the object store, and on the pool they
/// would wait behind, then stall, the compute a caller runs beside them.
pub(crate) fn read_batches_in_order<I: Sync, T: Send>(
    items: &[I],
    batch: usize,
    read: impl Fn(&I) -> io::Result<T> + Sync,
    mut visit: impl FnMut(&I, T) -> io::Result<()>,
) -> io::Result<()> {
    for items in items.chunks(batch.max(1)) {
        let results: Vec<io::Result<T>> = match items {
            [item] => vec![read(item)],
            _ => std::thread::scope(|scope| {
                let reads: Vec<_> = items
                    .iter()
                    .map(|item| scope.spawn(|| read(item)))
                    .collect();
                reads
                    .into_iter()
                    .map(|read| {
                        read.join()
                            .unwrap_or_else(|panic| std::panic::resume_unwind(panic))
                    })
                    .collect()
            }),
        };
        for (item, result) in items.iter().zip(results) {
            visit(item, result?)?;
        }
    }
    Ok(())
}

/// Cast selected non-id columns that delimited inference left non-numeric to `Float64`.
///
/// Used by wide phenotype loads and, after the numeric gate, by the covariate
/// loader. An all-null `String` covariate is missing data and is pinned here.
/// A `String` covariate with text is rejected by the gate before this cast.
///
/// An all-null delimited column is inferred as `String`. That dtype is not a
/// numeric parquet null column, so classification would not match parquet.
/// Pinning it to `Float64` first keeps the nulls (`strict_cast` does not fill
/// them with `0.0`) and matches a parquet `Float64` null column. Already-numeric
/// columns are left alone so a 0/1 integer column classifies the same way a
/// parquet integer does.
///
/// A selected text column (`"red"`) fails the cast. The error names `path` and
/// the column. Columns that were not selected are not touched.
pub fn cast_non_numeric_trait_columns(
    mut lf: LazyFrame,
    sample_id_column: &str,
    path: &Path,
) -> io::Result<LazyFrame> {
    let schema = lf.collect_schema().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Failed to read schema from {}: {}", path.display(), e),
        )
    })?;
    // `path` is part of the schema-error text above. The cast itself stays lazy
    // and fails at the caller's collect; wrap that with `delimited_collect_error`.
    let mut casts: Vec<Expr> = Vec::new();
    for name in schema.iter_names() {
        if name.as_str() == sample_id_column {
            continue;
        }
        let dtype = schema.get(name).expect("name came from this schema");
        if !is_numeric_dtype(dtype) {
            casts.push(col(name.as_str()).strict_cast(DataType::Float64));
        }
    }
    if casts.is_empty() {
        return Ok(lf);
    }
    Ok(lf.with_columns(casts))
}

/// Schema after all-null `String` columns are pinned to `Float64`.
///
/// Delimited inference types a column of only null tokens as `String`. A
/// covariate column in that state is missing data. This reads null counts
/// only: a column whose every cell is null becomes `Float64` in the returned
/// schema, and a `String` column with any text cell stays `String` so the
/// numeric gate rejects it. Does not cast the caller's frame.
pub fn schema_with_all_null_strings_as_float(
    mut lf: LazyFrame,
    sample_id_column: &str,
    path: &Path,
) -> io::Result<Schema> {
    let schema = lf.collect_schema().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Failed to read schema from {}: {}", path.display(), e),
        )
    })?;
    let string_columns: Vec<String> = schema
        .iter_names()
        .filter(|name| name.as_str() != sample_id_column)
        .filter(|name| schema.get(name) == Some(&DataType::String))
        .map(|name| name.to_string())
        .collect();
    if string_columns.is_empty() {
        return Ok((*schema).clone());
    }
    let mut probes: Vec<Expr> = string_columns
        .iter()
        .map(|name| col(name.as_str()).null_count().alias(name.as_str()))
        .collect();
    probes.push(len().alias("__n_rows"));
    let counts = lf
        .select(probes)
        .collect()
        .map_err(|e| delimited_collect_error(path, e))?;
    let mut adjusted = (*schema).clone();
    let n_rows = scalar_u32(&counts, "__n_rows", path)?;
    for name in &string_columns {
        let nulls = scalar_u32(&counts, name, path)?;
        if nulls == n_rows {
            adjusted.with_column(PlSmallStr::from_str(name), DataType::Float64);
        }
    }
    Ok(adjusted)
}

fn scalar_u32(df: &DataFrame, column: &str, path: &Path) -> io::Result<u32> {
    df.column(column)
        .and_then(|values| values.cast(&DataType::UInt32))
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Failed to read '{column}' from {}: {e}", path.display()),
            )
        })?
        .u32()
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Failed to read '{column}' from {}: {e}", path.display()),
            )
        })?
        .get(0)
        .ok_or_else(|| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Failed to read '{column}' from {}", path.display()),
            )
        })
}

/// Wrap a collect error from a delimited cast so the path and column are named
/// when polars reports a parse failure.
pub fn delimited_collect_error(path: &Path, error: PolarsError) -> io::Error {
    io::Error::new(
        io::ErrorKind::InvalidData,
        format!(
            "Failed to read delimited table {}: {}",
            path.display(),
            error
        ),
    )
}

fn is_numeric_dtype(dtype: &DataType) -> bool {
    matches!(
        dtype,
        DataType::Int32
            | DataType::Int64
            | DataType::UInt32
            | DataType::UInt64
            | DataType::Float32
            | DataType::Float64
    )
}

/// Remote objects matching a glob and ending in one of the extensions (any
/// suffix when none is given), as full URIs.
type ListObjects<'a> =
    &'a dyn Fn(&str, &[&str]) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>>;

fn open_remote(path: &Path, path_str: &str) -> io::Result<TabularSource> {
    open_remote_with(path, path_str, &|pattern, extensions| {
        empiroar_storage::expand_shard_glob(pattern, extensions)
    })
}

/// A prefix ending in `/` lists its `.parquet` objects and a glob lists
/// every match, one shard per object in byte-wise URI order, as a local
/// directory lists its files. As in a polars glob, `*` does not cross `/`,
/// so nested keys are skipped unless the pattern has `**`. Any other URI is
/// one object.
fn open_remote_with(
    path: &Path,
    path_str: &str,
    list: ListObjects<'_>,
) -> io::Result<TabularSource> {
    let final_segment = path_str
        .rsplit('/')
        .find(|segment| !segment.is_empty())
        .unwrap_or(path_str);
    let extension = Path::new(final_segment)
        .extension()
        .and_then(|ext| ext.to_str());
    if matches!(extension, Some("csv" | "tsv" | "txt")) {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "delimited inputs are local in this version: {}",
                path.display()
            ),
        ));
    }
    let (pattern, extensions): (String, &[&str]) = if path_str.ends_with('/') {
        (format!("{path_str}*.parquet"), &["parquet"])
    } else if path_str.contains(['*', '?', '[']) {
        (path_str.to_string(), &[])
    } else {
        return Ok(TabularSource {
            path: path.to_path_buf(),
            container: TableContainer::Parquet,
            files: vec![path.to_path_buf()],
        });
    };
    let depth = pattern.matches('/').count();
    let recursive = pattern.contains("**");
    let mut objects: Vec<String> = list(&pattern, extensions)
        .map_err(|e| io::Error::other(format!("Failed to list {pattern}: {e}")))?
        .into_iter()
        .filter(|uri| recursive || uri.matches('/').count() == depth)
        .collect();
    objects.sort();
    objects.dedup();
    if objects.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::NotFound,
            format!("No objects match {pattern}"),
        ));
    }
    Ok(TabularSource {
        path: path.to_path_buf(),
        container: TableContainer::Parquet,
        files: objects.into_iter().map(PathBuf::from).collect(),
    })
}

fn open_directory(path: &Path) -> io::Result<TabularSource> {
    let mut files = Vec::new();
    for entry in std::fs::read_dir(path)? {
        let entry = entry?;
        let entry_path = entry.path();
        if entry_path.is_file() && entry_path.extension().is_some_and(|ext| ext == "parquet") {
            files.push(entry_path);
        }
    }
    if files.is_empty() {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!(
                "a directory is a parquet input; delimited cohorts are a single file: {}",
                path.display()
            ),
        ));
    }
    // `read_dir` order is filesystem-dependent. Schema discovery reads file 0,
    // so an unsorted list would change which shard's columns are visible.
    files.sort();
    Ok(TabularSource {
        path: path.to_path_buf(),
        container: TableContainer::Parquet,
        files,
    })
}

fn open_file(path: &Path) -> io::Result<TabularSource> {
    let extension = path.extension().and_then(|ext| ext.to_str());
    let separator = match extension {
        Some("parquet") => {
            return Ok(TabularSource {
                path: path.to_path_buf(),
                container: TableContainer::Parquet,
                files: vec![path.to_path_buf()],
            });
        }
        Some("csv") => b',',
        Some("tsv") => b'\t',
        Some("txt") => sniff_separator(path, false)?,
        None => sniff_separator(path, true)?,
        Some(other) => {
            return Err(io::Error::new(
                io::ErrorKind::InvalidInput,
                format!(
                    "Path is a file but extension '.{other}' is not parquet, csv, tsv, or txt: {}",
                    path.display()
                ),
            ));
        }
    };
    Ok(TabularSource {
        path: path.to_path_buf(),
        container: TableContainer::Delimited { separator },
        files: vec![path.to_path_buf()],
    })
}

/// `ambiguous_on_both` is true for an extensionless path: a line with both a
/// tab and a comma is refused. A `.txt` path with a tab uses tab and does not
/// consult commas.
fn sniff_separator(path: &Path, ambiguous_on_both: bool) -> io::Result<u8> {
    let line = first_non_empty_line(path)?;
    let has_tab = line.contains('\t');
    let has_comma = line.contains(',');
    if ambiguous_on_both && has_tab && has_comma {
        return Err(io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("ambiguous separator: {}", path.display()),
        ));
    }
    if has_tab {
        return Ok(b'\t');
    }
    if has_comma {
        return Ok(b',');
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!(
            "header is not delimited (no tab or comma in the first non-empty line): {}",
            path.display()
        ),
    ))
}

fn first_non_empty_line(path: &Path) -> io::Result<String> {
    let file = File::open(path)?;
    let mut reader = BufReader::new(file.take(SNIFF_BYTE_CAP as u64));
    let mut line = String::new();
    loop {
        line.clear();
        let read = reader.read_line(&mut line)?;
        if read == 0 {
            break;
        }
        if line.len() > SNIFF_BYTE_CAP {
            line.truncate(SNIFF_BYTE_CAP);
        }
        if !line.trim().is_empty() {
            return Ok(line);
        }
    }
    Err(io::Error::new(
        io::ErrorKind::InvalidInput,
        format!("header is missing: {}", path.display()),
    ))
}

fn scan_delimited(path: &Path, separator: u8, sample_id_column: &str) -> io::Result<LazyFrame> {
    let tokens: Vec<PlSmallStr> = DELIMITED_NULL_TOKENS
        .iter()
        .map(|token| PlSmallStr::from_str(token))
        .collect();
    let mut overwrite = Schema::with_capacity(1);
    if !sample_id_column.is_empty() {
        overwrite.with_column(PlSmallStr::from_str(sample_id_column), DataType::String);
    }
    let pl_path = PlRefPath::try_from_path(path).map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidInput,
            format!("Invalid delimited path {}: {}", path.display(), e),
        )
    })?;
    let mut lf = LazyCsvReader::new(pl_path)
        .with_has_header(true)
        .with_separator(separator)
        .with_null_values(Some(NullValues::AllColumns(tokens)))
        .with_missing_is_null(true)
        .with_infer_schema_length(None)
        .with_ignore_errors(false)
        .with_dtype_overwrite(Some(Arc::new(overwrite)))
        .finish()
        .map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Failed to scan delimited file {}: {}", path.display(), e),
            )
        })?;
    // Reject the long-format shape on every scan, not only schema discovery.
    // GWAS discovers first, but a direct typed load must fail the same way.
    let schema = lf.collect_schema().map_err(|e| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("Failed to read schema from {}: {}", path.display(), e),
        )
    })?;
    let names: Vec<String> = schema.iter_names().map(|name| name.to_string()).collect();
    reject_delimited_long_format(path, &names)?;
    Ok(lf)
}

pub(crate) fn reject_delimited_long_format(path: &Path, names: &[String]) -> io::Result<()> {
    if names.len() != LONG_FORMAT_COLUMNS.len() {
        return Ok(());
    }
    let mut sorted: Vec<&str> = names.iter().map(String::as_str).collect();
    sorted.sort_unstable();
    let mut expected: Vec<&str> = LONG_FORMAT_COLUMNS.to_vec();
    expected.sort_unstable();
    if sorted == expected {
        return Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!(
                "delimited long format is not supported for {}; the wide layout is one sample-id column plus one column per trait",
                path.display()
            ),
        ));
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::io::Write;

    fn write_file(dir: &Path, name: &str, body: &str) -> PathBuf {
        let path = dir.join(name);
        let mut file = File::create(&path).unwrap();
        file.write_all(body.as_bytes()).unwrap();
        path
    }

    fn temp() -> tempfile::TempDir {
        tempfile::tempdir().unwrap()
    }

    #[test]
    fn parquet_file_is_parquet() {
        let dir = temp();
        let path = write_file(dir.path(), "pheno.parquet", "not really parquet");
        let source = TabularSource::open(&path).unwrap();
        assert_eq!(source.container(), &TableContainer::Parquet);
        assert_eq!(source.files(), &[path]);
    }

    #[test]
    fn parquet_directory_lists_parquet_children() {
        let dir = temp();
        write_file(dir.path(), "a.parquet", "");
        write_file(dir.path(), "b.parquet", "");
        write_file(dir.path(), "ignore.csv", "eid,x\n1,1\n");
        let source = TabularSource::open(dir.path()).unwrap();
        assert_eq!(source.container(), &TableContainer::Parquet);
        assert_eq!(source.files().len(), 2);
        assert!(source
            .files()
            .iter()
            .all(|p| { p.extension().is_some_and(|ext| ext == "parquet") }));
    }

    #[test]
    fn csv_and_tsv_use_fixed_separators() {
        let dir = temp();
        let csv = write_file(dir.path(), "pheno.csv", "eid,x\n1,1\n");
        let tsv = write_file(dir.path(), "pheno.tsv", "eid\tx\n1\t1\n");
        let csv_source = TabularSource::open(&csv).unwrap();
        let tsv_source = TabularSource::open(&tsv).unwrap();
        assert_eq!(
            csv_source.container(),
            &TableContainer::Delimited { separator: b',' }
        );
        assert_eq!(
            tsv_source.container(),
            &TableContainer::Delimited { separator: b'\t' }
        );
    }

    #[test]
    fn txt_with_tab_wins_over_comma() {
        let dir = temp();
        let path = write_file(dir.path(), "pheno.txt", "eid\tx,y\n1\t2,3\n");
        let source = TabularSource::open(&path).unwrap();
        assert_eq!(
            source.container(),
            &TableContainer::Delimited { separator: b'\t' }
        );
    }

    #[test]
    fn txt_with_comma_and_no_tab_uses_comma() {
        let dir = temp();
        let path = write_file(dir.path(), "pheno.txt", "eid,x\n1,2\n");
        let source = TabularSource::open(&path).unwrap();
        assert_eq!(
            source.container(),
            &TableContainer::Delimited { separator: b',' }
        );
    }

    #[test]
    fn extensionless_sniff_and_ambiguous_separator() {
        let dir = temp();
        let tab = write_file(dir.path(), "pheno", "eid\tx\n1\t2\n");
        let comma = write_file(dir.path(), "cov", "eid,x\n1,2\n");
        let both = write_file(dir.path(), "mixed", "eid\tx,y\n1\t2,3\n");
        assert_eq!(
            TabularSource::open(&tab).unwrap().container(),
            &TableContainer::Delimited { separator: b'\t' }
        );
        assert_eq!(
            TabularSource::open(&comma).unwrap().container(),
            &TableContainer::Delimited { separator: b',' }
        );
        let err = TabularSource::open(&both).unwrap_err();
        assert_eq!(err.kind(), io::ErrorKind::InvalidInput);
        assert!(err.to_string().contains("ambiguous separator"));
        assert!(err.to_string().contains("mixed"));
    }

    #[test]
    fn remote_delimited_is_rejected_and_remote_parquet_is_kept() {
        let tsv = TabularSource::open(Path::new("s3://bucket/pheno.tsv")).unwrap_err();
        assert!(tsv
            .to_string()
            .contains("delimited inputs are local in this version"));
        assert!(tsv.to_string().contains("s3://bucket/pheno.tsv"));
        let csv = TabularSource::open(Path::new("gs://bucket/cov.csv")).unwrap_err();
        assert!(csv
            .to_string()
            .contains("delimited inputs are local in this version"));

        let parquet = TabularSource::open(Path::new("s3://bucket/pheno.parquet")).unwrap();
        assert_eq!(parquet.container(), &TableContainer::Parquet);
        assert_eq!(
            parquet.files(),
            &[PathBuf::from("s3://bucket/pheno.parquet")]
        );
    }

    /// A remote source reads its files several at once and a local one
    /// file by file; both visit every file once, in file order, and stop at
    /// the first error.
    #[test]
    fn read_in_order_visits_files_in_order_at_any_concurrency() {
        let files: Vec<PathBuf> = (0..19).map(|i| PathBuf::from(format!("f{i:02}"))).collect();
        for (path, reads) in [("s3://bucket/pheno/", 8), ("/data/pheno", 1)] {
            let source = TabularSource {
                path: PathBuf::from(path),
                container: TableContainer::Parquet,
                files: files.clone(),
            };
            assert_eq!(source.concurrent_reads(), reads);
            let mut visited = Vec::new();
            source
                .read_in_order(
                    |file| Ok(file.to_path_buf()),
                    |file, read| {
                        assert_eq!(file, read);
                        visited.push(read);
                        Ok(())
                    },
                )
                .unwrap();
            assert_eq!(visited, files, "{path}");

            let unreadable = |file: &Path| match file.to_str() {
                Some(name @ ("f09" | "f10")) => Err(io::Error::other(format!("unreadable {name}"))),
                _ => Ok(()),
            };
            let mut visited = 0;
            let error = source
                .read_in_order(unreadable, |_, ()| {
                    visited += 1;
                    Ok(())
                })
                .unwrap_err();
            assert!(error.to_string().contains("f09"), "{path}: {error}");
            assert_eq!(visited, 9, "{path}: files before f09 are visited");

            let error = source
                .read_in_order(unreadable, |file, ()| match file == Path::new("f03") {
                    true => Err(io::Error::other("rejected f03")),
                    false => Ok(()),
                })
                .unwrap_err();
            assert!(error.to_string().contains("f03"), "{path}: {error}");
        }
    }

    /// A batch of several items reads them at the same time, each on a
    /// thread outside the rayon pool; a batch of one reads on the caller's
    /// thread; a panicking read panics the caller once the batch is joined.
    #[test]
    fn a_batch_reads_its_items_together_off_the_rayon_pool() {
        use std::sync::{Arc, Barrier};
        use std::time::Duration;

        let items: Vec<usize> = (0..8).collect();
        let barrier = Arc::new(Barrier::new(items.len()));
        let (done, finished) = std::sync::mpsc::channel();
        let reader = {
            let items = items.clone();
            std::thread::spawn(move || {
                let mut on_pool = Vec::new();
                read_batches_in_order(
                    &items,
                    8,
                    |_| {
                        barrier.wait();
                        Ok(rayon::current_thread_index().is_some())
                    },
                    |_, pooled| {
                        on_pool.push(pooled);
                        Ok(())
                    },
                )
                .unwrap();
                done.send(on_pool).unwrap();
            })
        };
        let on_pool = finished
            .recv_timeout(Duration::from_secs(30))
            .expect("all eight reads of a batch run at once");
        reader.join().unwrap();
        assert_eq!(on_pool, [false; 8]);

        let caller = std::thread::current().id();
        read_batches_in_order(
            &[0],
            8,
            |_| Ok(std::thread::current().id()),
            |_, reader| {
                assert_eq!(reader, caller);
                Ok(())
            },
        )
        .unwrap();

        let panicked = std::panic::catch_unwind(|| {
            read_batches_in_order(
                &items,
                8,
                |&item| match item {
                    3 => panic!("read 3 failed"),
                    _ => Ok(()),
                },
                |_, ()| Ok(()),
            )
        })
        .expect_err("a panicking read panics the caller");
        assert_eq!(panicked.downcast_ref::<&str>(), Some(&"read 3 failed"));
    }

    /// Open `path` over a lister that returns `objects` with one of the
    /// requested extensions, as `expand_shard_glob` does, and counts calls.
    fn open_listed(path: &str, objects: &[&str]) -> io::Result<TabularSource> {
        open_counting(path, objects, &std::cell::Cell::new(0))
    }

    fn open_counting(
        path: &str,
        objects: &[&str],
        calls: &std::cell::Cell<usize>,
    ) -> io::Result<TabularSource> {
        open_remote_with(Path::new(path), path, &|_, extensions| {
            calls.set(calls.get() + 1);
            Ok(objects
                .iter()
                .filter(|object| {
                    extensions.is_empty()
                        || extensions
                            .iter()
                            .any(|extension| object.ends_with(&format!(".{extension}")))
                })
                .map(|object| object.to_string())
                .collect())
        })
    }

    /// An explicit glob keeps every match whatever its suffix, as the polars
    /// glob it replaced did; `*`, `?` and `[` each make a path a glob, `*`
    /// does not cross `/`, and a path with none of them is one object that
    /// is not listed.
    #[test]
    fn a_remote_glob_keeps_every_match_at_its_depth() {
        let listed = [
            "gs://b/pheno/000000000000",
            "gs://b/pheno/part-1.parquet",
            "gs://b/pheno/part-1/nested.parquet",
        ];
        for glob in ["gs://b/pheno/*", "gs://b/pheno/?*", "gs://b/pheno/[0p]*"] {
            let source = open_listed(glob, &listed).unwrap();
            assert_eq!(
                source.files(),
                &[
                    PathBuf::from("gs://b/pheno/000000000000"),
                    PathBuf::from("gs://b/pheno/part-1.parquet"),
                ],
                "{glob}"
            );
        }
        let prefix = open_listed("gs://b/pheno/", &listed).unwrap();
        assert_eq!(
            prefix.files(),
            &[PathBuf::from("gs://b/pheno/part-1.parquet")]
        );
        let calls = std::cell::Cell::new(0);
        let object = open_counting("gs://b/pheno/part-1.parquet", &listed, &calls).unwrap();
        assert_eq!(
            object.files(),
            &[PathBuf::from("gs://b/pheno/part-1.parquet")]
        );
        assert_eq!(calls.get(), 0, "a single object is not listed");
    }

    /// A remote prefix is one shard per object, sorted as a local
    /// directory is, and skips nested keys as a polars glob does.
    #[test]
    fn remote_prefix_is_one_shard_per_object_in_uri_order() {
        let listed = [
            "gs://bucket/pheno/part-2.parquet",
            "gs://bucket/pheno/nested/part-0.parquet",
            "gs://bucket/pheno/part-10.parquet",
            "gs://bucket/pheno/part-2.parquet",
        ];
        let prefix = open_listed("gs://bucket/pheno/", &listed).unwrap();
        assert_eq!(prefix.container(), &TableContainer::Parquet);
        assert_eq!(
            prefix.files(),
            &[
                PathBuf::from("gs://bucket/pheno/part-10.parquet"),
                PathBuf::from("gs://bucket/pheno/part-2.parquet"),
            ]
        );
        let recursive = open_listed("gs://bucket/pheno/**/*.parquet", &listed).unwrap();
        assert_eq!(recursive.files().len(), 3);

        let empty = open_listed("s3://bucket/none/", &[]).unwrap_err();
        assert_eq!(empty.kind(), io::ErrorKind::NotFound);
        assert!(empty.to_string().contains("s3://bucket/none/*.parquet"));
    }

    #[test]
    fn missing_path_and_other_extension_and_empty_directory() {
        let missing =
            TabularSource::open(Path::new("/tmp/empiroar-issue44-missing-pheno.csv")).unwrap_err();
        assert_eq!(missing.kind(), io::ErrorKind::NotFound);
        assert!(missing.to_string().contains("does not exist"));

        let dir = temp();
        let xlsx = write_file(dir.path(), "pheno.xlsx", "not a table");
        let err = TabularSource::open(&xlsx).unwrap_err();
        assert!(err.to_string().contains("pheno.xlsx"));
        assert!(err.to_string().contains(".xlsx"));

        let empty = temp();
        write_file(empty.path(), "notes.txt", "eid\tx\n");
        let dir_err = TabularSource::open(empty.path()).unwrap_err();
        assert!(dir_err
            .to_string()
            .contains("a directory is a parquet input; delimited cohorts are a single file"));
        assert!(dir_err.to_string().contains(empty.path().to_str().unwrap()));
    }

    #[test]
    fn exact_fieldname_case_control_schema_is_rejected() {
        let dir = temp();
        let path = write_file(dir.path(), "long.csv", "FieldName,CASE_CONTROL\nheight,1\n");
        let source = TabularSource::open(&path).unwrap();
        let err = source.schema_names().unwrap_err();
        let message = err.to_string();
        assert_eq!(err.kind(), io::ErrorKind::InvalidData);
        assert!(message.contains("delimited long format is not supported"));
        assert!(message.contains("wide layout"));
        assert!(message.contains("long.csv"));
    }

    #[test]
    fn wide_header_containing_fieldname_is_not_rejected() {
        let dir = temp();
        let path = write_file(
            dir.path(),
            "wide.csv",
            "eid,FieldName,height\n1,label,1.5\n",
        );
        let source = TabularSource::open(&path).unwrap();
        let names = source.schema_names().unwrap();
        assert_eq!(names, vec!["eid", "FieldName", "height"]);
    }

    #[test]
    fn null_tokens_and_numeric_inference() {
        let dir = temp();
        let path = write_file(
            dir.path(),
            "pheno.csv",
            "eid,qt\n1,1.5\n2,\n3,NA\n4,NaN\n5,\"NA\"\n",
        );
        let source = TabularSource::open(&path).unwrap();
        let df = source.scan(&path, "eid").unwrap().collect().unwrap();
        let qt = df.column("qt").unwrap();
        assert!(
            matches!(qt.dtype(), DataType::Float64 | DataType::Int64),
            "numeric column inferred as {:?}",
            qt.dtype()
        );
        let values: Vec<Option<f64>> = qt
            .cast(&DataType::Float64)
            .unwrap()
            .f64()
            .unwrap()
            .iter()
            .collect();
        assert_eq!(values[0], Some(1.5));
        assert!(values[1].is_none());
        assert!(values[2].is_none());
        assert!(values[3].is_none());
        assert!(values[4].is_none());
    }

    #[test]
    fn all_null_column_casts_to_float64_nulls() {
        let dir = temp();
        let path = write_file(dir.path(), "pheno.csv", "eid,qt\n1,NA\n2,\n3,null\n");
        let source = TabularSource::open(&path).unwrap();
        let lf = cast_non_numeric_trait_columns(source.scan(&path, "eid").unwrap(), "eid", &path)
            .unwrap();
        let df = lf.collect().unwrap();
        let qt = df.column("qt").unwrap();
        assert_eq!(qt.dtype(), &DataType::Float64);
        assert_eq!(qt.null_count(), 3);
    }

    #[test]
    fn selected_text_column_fails_strict_cast() {
        let dir = temp();
        let path = write_file(dir.path(), "pheno.csv", "eid,height\n1,1.5\n2,red\n");
        let source = TabularSource::open(&path).unwrap();
        let lf = cast_non_numeric_trait_columns(source.scan(&path, "eid").unwrap(), "eid", &path)
            .unwrap();
        let err = lf.collect().unwrap_err();
        let message = delimited_collect_error(&path, err).to_string();
        assert!(message.contains("pheno.csv"), "{message}");
        assert!(message.contains("height"), "{message}");
    }

    #[test]
    fn all_null_string_schema_is_reported_as_float() {
        let dir = temp();
        let path = write_file(dir.path(), "cov.csv", "eid,Sex,PC1\n0001,0,NA\n0002,1,\n");
        let source = TabularSource::open(&path).unwrap();
        let lf = source.scan(&path, "eid").unwrap();
        let schema = schema_with_all_null_strings_as_float(lf, "eid", &path).unwrap();
        assert_eq!(schema.get("PC1"), Some(&DataType::Float64), "{schema:?}");
        assert_ne!(schema.get("Sex"), Some(&DataType::String), "{schema:?}");
    }

    #[test]
    fn zero_padded_sample_ids_stay_strings() {
        let dir = temp();
        let path = write_file(dir.path(), "pheno.csv", "eid,qt\n0001,1.5\n0002,2.5\n");
        let source = TabularSource::open(&path).unwrap();
        let df = source.scan(&path, "eid").unwrap().collect().unwrap();
        let ids = df.column("eid").unwrap();
        assert_eq!(ids.dtype(), &DataType::String);
        let values: Vec<&str> = ids.str().unwrap().no_null_iter().collect();
        assert_eq!(values, vec!["0001", "0002"]);
    }

    #[test]
    fn txt_without_separator_is_rejected() {
        let dir = temp();
        let path = write_file(dir.path(), "notes.txt", "just a sentence\n");
        let err = TabularSource::open(&path).unwrap_err();
        assert!(err.to_string().contains("header is not delimited"));
        assert!(err.to_string().contains("notes.txt"));
    }
}
