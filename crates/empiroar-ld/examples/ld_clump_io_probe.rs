//! I/O amplification probe for the sparse LD-clump genotype decode.
//!
//! The clump path reads a genotype panel through a `ProjectionMask` plus an
//! id-allowlist `RowFilter`. The allowlist is small (only variants with
//! `p <= clump_p2` participate), so the *useful* payload is a tiny fraction of
//! the panel. This probe measures how many bytes parquet actually has to pull
//! off storage to deliver that payload, by wrapping the file in a counting
//! `ChunkReader`. Counting at the `ChunkReader` boundary is deliberately
//! cache-independent: it is exactly the traffic an object store would see,
//! regardless of whether the local page cache served it.
//!
//! Subcommands:
//!
//! ```text
//! layout  <file>                       page/row-group layout facts
//! read    <file> [opts]                byte-counted sparse decode
//! rewrite <src> <dst> [opts]           re-encode with a smaller page granularity
//! ```
//!
//! `read` options: `--density <f64>` (fraction of rows in the allowlist),
//! `--cluster <n>` (allowlist variants come in runs of `n` consecutive rows,
//! mimicking LD blocks), `--page-index` (load the offset index so page skips
//! avoid per-page header reads), `--row-groups <n>` (cap work for quick runs).
//!
//! `rewrite` options: `--page-rows <n>` (both `write_batch_size` and
//! `data_page_row_count_limit`), `--compression <zstd|uncompressed|snappy>`,
//! `--row-group-rows <n>`, `--row-groups <n>` (limit input).

use std::fs::File;
use std::io::{self, Read, Seek, SeekFrom};
use std::os::unix::fs::FileExt;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::Arc;
use std::time::Instant;

use ahash::AHashSet;
use arrow::array::{Array, BinaryArray, BooleanBuilder, StringArray};
use bytes::Bytes;
use parquet::arrow::arrow_reader::{
    ArrowPredicateFn, ArrowReaderMetadata, ArrowReaderOptions, ParquetRecordBatchReaderBuilder,
    RowFilter,
};
use parquet::arrow::ProjectionMask;
use parquet::basic::{Compression, Encoding, ZstdLevel};
use parquet::file::properties::{EnabledStatistics, WriterProperties};
use parquet::file::reader::{ChunkReader, Length};
use parquet::schema::types::{ColumnPath, SchemaDescriptor};

/// Mirrors `BLOCK_DECODE_COLUMNS` in `empiroar-genotype-io` (private there).
const BLOCK_DECODE_COLUMNS: &[&str] = &[
    "genetic_entity_id",
    "genotypes",
    "encoded_allele_is_alt",
    "encoded_allele_flip",
];

// ---------------------------------------------------------------------------
// Byte-counting ChunkReader
// ---------------------------------------------------------------------------

#[derive(Clone, Default)]
struct IoCounters {
    bytes: Arc<AtomicU64>,
    calls: Arc<AtomicU64>,
}

impl IoCounters {
    fn add(&self, n: u64) {
        self.bytes.fetch_add(n, Ordering::Relaxed);
        self.calls.fetch_add(1, Ordering::Relaxed);
    }
    fn bytes(&self) -> u64 {
        self.bytes.load(Ordering::Relaxed)
    }
    fn calls(&self) -> u64 {
        self.calls.load(Ordering::Relaxed)
    }
    fn reset(&self) {
        self.bytes.store(0, Ordering::Relaxed);
        self.calls.store(0, Ordering::Relaxed);
    }
}

struct CountingFile {
    file: File,
    len: u64,
    counters: IoCounters,
}

impl CountingFile {
    fn open(path: &Path, counters: IoCounters) -> io::Result<Self> {
        let file = File::open(path)?;
        let len = file.metadata()?.len();
        Ok(Self {
            file,
            len,
            counters,
        })
    }
}

impl Length for CountingFile {
    fn len(&self) -> u64 {
        self.len
    }
}

struct CountingRead {
    inner: File,
    counters: IoCounters,
}

impl Read for CountingRead {
    fn read(&mut self, buf: &mut [u8]) -> io::Result<usize> {
        let n = self.inner.read(buf)?;
        if n > 0 {
            self.counters.add(n as u64);
        }
        Ok(n)
    }
}

impl ChunkReader for CountingFile {
    type T = CountingRead;

    fn get_read(&self, start: u64) -> parquet::errors::Result<Self::T> {
        let mut inner = self.file.try_clone()?;
        inner.seek(SeekFrom::Start(start))?;
        Ok(CountingRead {
            inner,
            counters: self.counters.clone(),
        })
    }

    fn get_bytes(&self, start: u64, length: usize) -> parquet::errors::Result<Bytes> {
        let mut buf = vec![0u8; length];
        self.file.read_exact_at(&mut buf, start)?;
        self.counters.add(length as u64);
        Ok(buf.into())
    }
}

// ---------------------------------------------------------------------------
// Production pushdown config (mirrors genetic_entity_repo.rs)
// ---------------------------------------------------------------------------

fn resolve_id_column_name(schema: &SchemaDescriptor) -> &'static str {
    if schema
        .columns()
        .iter()
        .any(|c| c.name() == "genetic_entity_id")
    {
        "genetic_entity_id"
    } else {
        "id"
    }
}

fn resolve_projection_columns<'a>(
    schema: &SchemaDescriptor,
    columns: &'a [&'a str],
) -> Vec<&'a str> {
    let id_column = resolve_id_column_name(schema);
    columns
        .iter()
        .copied()
        .map(|n| {
            if n == "genetic_entity_id" {
                id_column
            } else {
                n
            }
        })
        .collect()
}

fn block_decode_pushdown_config(
    schema: &SchemaDescriptor,
    allowlist: Option<&Arc<AHashSet<String>>>,
) -> (ProjectionMask, Option<RowFilter>) {
    let names: Vec<&str> = resolve_projection_columns(schema, BLOCK_DECODE_COLUMNS)
        .into_iter()
        .filter(|name| schema.columns().iter().any(|c| c.name() == *name))
        .collect();
    let projection = ProjectionMask::columns(schema, names.iter().copied());
    let row_filter = allowlist.map(|ids| {
        let id_mask = ProjectionMask::columns(schema, [resolve_id_column_name(schema)]);
        let ids = Arc::clone(ids);
        let predicate = ArrowPredicateFn::new(id_mask, move |batch| {
            let col = batch
                .column(0)
                .as_any()
                .downcast_ref::<StringArray>()
                .ok_or_else(|| {
                    arrow::error::ArrowError::SchemaError("id column not StringArray".into())
                })?;
            let mut builder = BooleanBuilder::with_capacity(col.len());
            for i in 0..col.len() {
                builder.append_value(col.is_valid(i) && ids.contains(col.value(i)));
            }
            Ok(builder.finish())
        });
        RowFilter::new(vec![Box::new(predicate)])
    });
    (projection, row_filter)
}

// ---------------------------------------------------------------------------
// Helpers
// ---------------------------------------------------------------------------

fn fmt_bytes(n: u64) -> String {
    const UNITS: &[&str] = &["B", "KiB", "MiB", "GiB", "TiB"];
    let mut v = n as f64;
    let mut u = 0;
    while v >= 1024.0 && u + 1 < UNITS.len() {
        v /= 1024.0;
        u += 1;
    }
    format!("{v:.2} {}", UNITS[u])
}

fn arg_val<T: std::str::FromStr>(args: &[String], flag: &str, default: T) -> T {
    args.iter()
        .position(|a| a == flag)
        .and_then(|i| args.get(i + 1))
        .and_then(|v| v.parse().ok())
        .unwrap_or(default)
}

fn has_flag(args: &[String], flag: &str) -> bool {
    args.iter().any(|a| a == flag)
}

/// Read every identity value in the first `row_group_limit` row groups.
/// Only the id column is projected, so this is cheap relative to genotypes.
fn read_all_ids(path: &Path, row_group_limit: usize) -> Vec<String> {
    let file = File::open(path).expect("open");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("builder");
    let schema = builder.parquet_schema();
    let id_name = resolve_id_column_name(schema);
    let mask = ProjectionMask::columns(schema, [id_name]);
    let n_rg = builder.metadata().num_row_groups().min(row_group_limit);
    let reader = builder
        .with_projection(mask)
        .with_row_groups((0..n_rg).collect())
        .build()
        .expect("build id reader");
    let mut out = Vec::new();
    for batch in reader {
        let batch = batch.expect("batch");
        let col = batch
            .column(0)
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("id StringArray");
        for i in 0..col.len() {
            out.push(col.value(i).to_string());
        }
    }
    out
}

/// Build an allowlist that mimics a real clump working set: variants arrive in
/// short runs (LD blocks), and the runs are spread evenly across the file.
fn sample_allowlist(ids: &[String], density: f64, cluster: usize) -> AHashSet<String> {
    if density >= 1.0 {
        return ids.iter().cloned().collect();
    }
    let cluster = cluster.max(1);
    let target = ((ids.len() as f64) * density).round() as usize;
    if target == 0 {
        return AHashSet::new();
    }
    let n_clusters = target.div_ceil(cluster).max(1);
    let stride = (ids.len() as f64) / (n_clusters as f64);
    let mut out = AHashSet::with_capacity(target);
    for c in 0..n_clusters {
        let start = (c as f64 * stride).round() as usize;
        for k in 0..cluster {
            if let Some(id) = ids.get(start + k) {
                out.insert(id.clone());
            }
        }
    }
    out
}

// ---------------------------------------------------------------------------
// layout
// ---------------------------------------------------------------------------

fn cmd_layout(path: &PathBuf) {
    let file = File::open(path).expect("open");
    let md = ArrowReaderMetadata::load(
        &file,
        ArrowReaderOptions::new()
            .with_page_index_policy(parquet::file::metadata::PageIndexPolicy::from(true)),
    )
    .expect("metadata");
    let meta = md.metadata();
    let schema = meta.file_metadata().schema_descr();

    println!("file:        {}", path.display());
    println!(
        "size:        {}",
        fmt_bytes(file.metadata().expect("stat").len())
    );
    println!("rows:        {}", meta.file_metadata().num_rows());
    println!("row groups:  {}", meta.num_row_groups());
    println!("columns:");
    for c in schema.columns() {
        println!("  {} ({:?})", c.name(), c.physical_type());
    }

    let offset_index = meta.offset_index();
    println!("\nper-row-group, per-column:");
    println!(
        "  {:<4} {:<22} {:>8} {:>12} {:>12} {:>7} {:>12} {:>10}",
        "rg", "column", "rows", "compressed", "uncompressed", "pages", "avg page", "rows/page"
    );
    let show = meta.num_row_groups().min(3);
    for rg in 0..show {
        let rgm = meta.row_group(rg);
        for (ci, c) in schema.columns().iter().enumerate() {
            let cm = rgm.column(ci);
            let pages = offset_index
                .map(|oi| oi[rg][ci].page_locations().len())
                .unwrap_or(0);
            let rows = rgm.num_rows();
            let avg = if pages > 0 {
                cm.compressed_size() as u64 / pages as u64
            } else {
                0
            };
            let rows_per_page = if pages > 0 {
                rows as f64 / pages as f64
            } else {
                0.0
            };
            println!(
                "  {:<4} {:<22} {:>8} {:>12} {:>12} {:>7} {:>12} {:>10.1}",
                rg,
                c.name(),
                rows,
                fmt_bytes(cm.compressed_size() as u64),
                fmt_bytes(cm.uncompressed_size() as u64),
                pages,
                fmt_bytes(avg),
                rows_per_page
            );
        }
    }
    if meta.num_row_groups() > show {
        println!("  ... ({} more row groups)", meta.num_row_groups() - show);
    }

    // Total genotypes-column footprint across the whole file.
    let geno_idx = schema
        .columns()
        .iter()
        .position(|c| c.name() == "genotypes")
        .expect("genotypes column");
    let mut geno_compressed = 0u64;
    let mut geno_pages = 0usize;
    for rg in 0..meta.num_row_groups() {
        geno_compressed += meta.row_group(rg).column(geno_idx).compressed_size() as u64;
        if let Some(oi) = offset_index {
            geno_pages += oi[rg][geno_idx].page_locations().len();
        }
    }
    let rows = meta.file_metadata().num_rows().max(1) as f64;
    println!(
        "\ngenotypes column: {} compressed, {} pages, {:.1} rows/page, {} per variant",
        fmt_bytes(geno_compressed),
        geno_pages,
        if geno_pages > 0 {
            rows / geno_pages as f64
        } else {
            0.0
        },
        fmt_bytes((geno_compressed as f64 / rows) as u64)
    );
}

// ---------------------------------------------------------------------------
// read
// ---------------------------------------------------------------------------

struct ReadResult {
    rows: usize,
    geno_bytes: u64,
    io_bytes: u64,
    io_calls: u64,
    secs: f64,
}

fn run_read(
    path: &Path,
    allowlist: Option<&Arc<AHashSet<String>>>,
    page_index: bool,
    row_groups: usize,
    counters: &IoCounters,
) -> ReadResult {
    counters.reset();
    let reader_file = CountingFile::open(path, counters.clone()).expect("open");
    let options = ArrowReaderOptions::new()
        .with_page_index_policy(parquet::file::metadata::PageIndexPolicy::from(page_index));
    let start = Instant::now();
    let builder = ParquetRecordBatchReaderBuilder::try_new_with_options(reader_file, options)
        .expect("builder");
    let n_rg = builder.metadata().num_row_groups().min(row_groups);
    let (projection, row_filter) =
        block_decode_pushdown_config(builder.parquet_schema(), allowlist);
    let mut builder = builder
        .with_projection(projection)
        .with_row_groups((0..n_rg).collect());
    if let Some(filter) = row_filter {
        builder = builder.with_row_filter(filter);
    }
    let reader = builder.build().expect("build");

    let mut rows = 0usize;
    let mut geno_bytes = 0u64;
    for batch in reader {
        let batch = batch.expect("batch");
        rows += batch.num_rows();
        if let Some(col) = batch
            .column_by_name("genotypes")
            .and_then(|c| c.as_any().downcast_ref::<BinaryArray>())
        {
            geno_bytes += col.value_data().len() as u64;
        }
    }
    ReadResult {
        rows,
        geno_bytes,
        io_bytes: counters.bytes(),
        io_calls: counters.calls(),
        secs: start.elapsed().as_secs_f64(),
    }
}

fn cmd_read(path: &PathBuf, args: &[String]) {
    let row_groups = arg_val(args, "--row-groups", usize::MAX);
    let cluster = arg_val(args, "--cluster", 8usize);
    let page_index = has_flag(args, "--page-index");
    let densities: Vec<f64> = {
        let raw: String = arg_val(args, "--density", String::new());
        if raw.is_empty() {
            vec![1.0, 0.10, 0.018, 0.0066, 0.001]
        } else {
            raw.split(',')
                .filter_map(|s| s.trim().parse().ok())
                .collect()
        }
    };

    let ids = read_all_ids(path, row_groups);
    println!("file:            {}", path.display());
    println!("ids sampled:     {}", ids.len());
    println!("cluster runs:    {cluster} consecutive rows");
    println!("page index:      {page_index}");
    println!();
    println!(
        "{:>9} {:>10} {:>12} {:>12} {:>8} {:>10} {:>8}",
        "density", "rows", "useful", "io read", "amp", "io calls", "secs"
    );

    let counters = IoCounters::default();
    for d in densities {
        let allowlist = if d >= 1.0 {
            None
        } else {
            Some(Arc::new(sample_allowlist(&ids, d, cluster)))
        };
        let r = run_read(path, allowlist.as_ref(), page_index, row_groups, &counters);
        let amp = if r.geno_bytes > 0 {
            r.io_bytes as f64 / r.geno_bytes as f64
        } else {
            f64::NAN
        };
        println!(
            "{:>9.4} {:>10} {:>12} {:>12} {:>7.1}x {:>10} {:>8.2}",
            d,
            r.rows,
            fmt_bytes(r.geno_bytes),
            fmt_bytes(r.io_bytes),
            amp,
            r.io_calls,
            r.secs
        );
    }
}

// ---------------------------------------------------------------------------
// rewrite
// ---------------------------------------------------------------------------

fn cmd_rewrite(src: &PathBuf, dst: &PathBuf, args: &[String]) {
    let page_rows: usize = arg_val(args, "--page-rows", 8);
    let row_group_rows: usize = arg_val(args, "--row-group-rows", 1000);
    let row_groups: usize = arg_val(args, "--row-groups", usize::MAX);
    let compression: String = arg_val(args, "--compression", "zstd".to_string());

    let codec = match compression.as_str() {
        "uncompressed" | "none" => Compression::UNCOMPRESSED,
        "snappy" => Compression::SNAPPY,
        _ => Compression::ZSTD(ZstdLevel::try_new(3).expect("zstd level")),
    };

    let file = File::open(src).expect("open src");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("builder");
    let n_rg = builder.metadata().num_row_groups().min(row_groups);
    let arrow_schema = builder.schema().clone();
    let reader = builder
        .with_batch_size(row_group_rows)
        .with_row_groups((0..n_rg).collect())
        .build()
        .expect("build reader");

    // Same knobs as GenotypeShardWriteOptions::writer_properties, plus the
    // page-granularity overrides under test. Page statistics are disabled on
    // `genotypes` because min/max of a 20 KB blob per page would dwarf the
    // page headers themselves once pages hold only a handful of variants.
    let props = WriterProperties::builder()
        .set_compression(Compression::ZSTD(ZstdLevel::try_new(3).expect("level")))
        .set_dictionary_enabled(false)
        .set_max_row_group_row_count(Some(row_group_rows))
        .set_write_batch_size(page_rows)
        .set_data_page_row_count_limit(page_rows)
        .set_column_compression(ColumnPath::new(vec!["genotypes".to_string()]), codec)
        .set_column_statistics_enabled(
            ColumnPath::new(vec!["genotypes".to_string()]),
            EnabledStatistics::None,
        )
        .set_column_encoding(
            ColumnPath::new(vec!["pos".to_string()]),
            Encoding::DELTA_BINARY_PACKED,
        )
        .set_column_dictionary_enabled(ColumnPath::new(vec!["chrom".to_string()]), true)
        .set_column_dictionary_enabled(ColumnPath::new(vec!["ref".to_string()]), true)
        .set_column_dictionary_enabled(ColumnPath::new(vec!["alt".to_string()]), true)
        .build();

    if let Some(parent) = dst.parent() {
        std::fs::create_dir_all(parent).expect("mkdir dst");
    }
    let out = File::create(dst).expect("create dst");
    let mut writer =
        parquet::arrow::ArrowWriter::try_new(out, arrow_schema, Some(props)).expect("writer");
    let start = Instant::now();
    let mut rows = 0usize;
    for batch in reader {
        let batch = batch.expect("batch");
        rows += batch.num_rows();
        writer.write(&batch).expect("write");
    }
    writer.close().expect("close");
    println!(
        "rewrote {rows} rows -> {} ({}, page_rows={page_rows}, rg_rows={row_group_rows}, {compression}) in {:.1}s",
        dst.display(),
        fmt_bytes(std::fs::metadata(dst).expect("stat").len()),
        start.elapsed().as_secs_f64()
    );
}

// ---------------------------------------------------------------------------

fn main() {
    let args: Vec<String> = std::env::args().skip(1).collect();
    let usage = "usage:\n  ld_clump_io_probe layout <file>\n  ld_clump_io_probe read <file> [--density a,b,c] [--cluster N] [--page-index] [--row-groups N]\n  ld_clump_io_probe rewrite <src> <dst> [--page-rows N] [--row-group-rows N] [--compression zstd|uncompressed|snappy] [--row-groups N]";
    match args.first().map(String::as_str) {
        Some("layout") => cmd_layout(&PathBuf::from(args.get(1).expect(usage))),
        Some("read") => cmd_read(&PathBuf::from(args.get(1).expect(usage)), &args[2..]),
        Some("rewrite") => cmd_rewrite(
            &PathBuf::from(args.get(1).expect(usage)),
            &PathBuf::from(args.get(2).expect(usage)),
            &args[3..],
        ),
        _ => {
            eprintln!("{usage}");
            std::process::exit(2);
        }
    }
}
