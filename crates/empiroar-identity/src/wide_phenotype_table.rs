//! A wide phenotype table: one row per sample and one column per phenotype,
//! as parquet shards or one local delimited file.
//!
//! The table is opened once. The first load reads every shard's schema from
//! its footer and its row count from one decoded column. A shard's sample-id column is decoded the
//! first time a load selects one of its columns, into a row-to-sample-index
//! map, so later loads read only the requested phenotype columns.
//!
//! Each shard owns its scan, which holds its parsed footer. Shards are kept
//! across loads, in file order, while the running estimate of their kept
//! footer memory fits the budget ([`DEFAULT_KEPT_SCAN_BUDGET`] unless the
//! caller sets one); every later shard is opened once per load that reads it
//! and dropped before the next shard.
//!
//! A delimited file has no footer or column chunks: every load tokenizes the
//! whole file again. Use parquet for tables loaded in many slices.
//!
//! A local directory and a remote prefix both resolve to one shard per file,
//! so the same files load the same wherever they live.

mod column;

use std::collections::{HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex, OnceLock};

use ndarray::Array1;
use polars::prelude::*;
use rayon::prelude::*;

use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_storage::backend::StorageBackend;

use crate::tabular::{
    cast_non_numeric_trait_columns, delimited_collect_error, read_batches_in_order,
    reject_delimited_long_format, TableContainer, TabularSource,
};
pub use column::TraitRule;
use column::{ColumnAccumulator, LoadedColumn, SampleFiles};

/// Per-phenotype quantitative values and their missingness mask, keyed by phenotype ID.
/// `missing[i] = true` if sample i has missing phenotype data.
type QuantitativePhenotypeMap = HashMap<String, (Array1<f64>, Vec<bool>)>;

/// Bytes one decoded phenotype column holds per table row while a load
/// runs: the value, its validity bit, and the Float64 cast. Measured on
/// nullable Float64 and Int64 parquet columns, with margin.
const DECODED_BYTES_PER_ROW: usize = 24;
/// Bytes a loaded phenotype holds per sample: a dense value and its flag.
const LOADED_BYTES_PER_SAMPLE: usize = 9;
/// Bytes a kept scan holds per byte of its file's on-disk footer: polars
/// keeps every row group's column metadata and a column lookup. Measured at
/// 9.2, 11.0, 12.3 and 12.5 for 1, 4, 20 and 50 row groups, with margin.
const KEPT_BYTES_PER_FOOTER_BYTE: usize = 16;
/// Default upper bound on the estimated footer memory of scans kept across
/// loads.
pub const DEFAULT_KEPT_SCAN_BUDGET: usize = 256 << 20;
/// Default upper bound on the estimated footer memory of scans held for one
/// pass over many chunks ([`WidePhenotypeTable::hold_scans_during`]). A pass
/// is the availability union, which runs in setup before LOCO offsets or
/// genotype blocks are loaded; holding is what keeps a many-chunk pass at
/// one footer parse per shard instead of one per shard per chunk.
pub const DEFAULT_PASS_SCAN_BUDGET: usize = 4 << 30;
/// Charge for a scan whose footer length is unknown (a footer that cannot
/// be read, local or remote). Holding it still keeps the pass
/// at one open per shard. The charge is what a local wide footer measures
/// near, so a pass of mixed known and unknown shards cannot hold an
/// unbounded number of the unknown ones.
const UNKNOWN_SCAN_BYTES: usize = 64 << 20;

/// What a shard's scan holds once its footer is parsed.
#[derive(Clone, Copy)]
enum ScanFootprint {
    /// A delimited file: no footer, and its scan re-reads the file on every
    /// collect, so holding it saves nothing. Never kept or held.
    NoFooter,
    /// A parquet footer of unknown length; charged [`UNKNOWN_SCAN_BYTES`]
    /// and never kept across loads.
    Unknown,
    /// Estimated bytes from the on-disk footer length.
    Measured(usize),
}

impl ScanFootprint {
    /// Bytes a load parses for this scan, and a pass charges for holding
    /// it; `None` when there is no footer to parse.
    fn footer_bytes(self) -> Option<usize> {
        match self {
            Self::NoFooter => None,
            Self::Unknown => Some(UNKNOWN_SCAN_BYTES),
            Self::Measured(bytes) => Some(bytes),
        }
    }
}

/// Row index of a sample outside the caller's sample list.
const ABSENT: u32 = u32::MAX;

/// A shard's phenotype columns, shared by consecutive shards with the same
/// schema. The sample-id column is excluded.
struct ShardSchema {
    columns: Vec<Arc<str>>,
    index: HashSet<Arc<str>>,
}

impl ShardSchema {
    fn new(columns: Vec<Arc<str>>) -> Self {
        let index = columns.iter().cloned().collect();
        Self { columns, index }
    }
}

/// One file of the table.
struct Shard {
    file: PathBuf,
    schema: Arc<ShardSchema>,
    rows: usize,
    /// The scan, when kept across loads, and its estimated kept bytes.
    kept_scan: Option<(LazyFrame, usize)>,
    footprint: ScanFootprint,
    /// Sample index per row, or [`ABSENT`]; read on first selection.
    sample_index: OnceLock<Arc<[u32]>>,
}

impl Shard {
    /// Requested columns this shard holds, once each, in request order;
    /// every column in schema order when `phenotype_ids` is `None`.
    fn select<'a>(&'a self, phenotype_ids: Option<&'a [String]>) -> Vec<&'a str> {
        match phenotype_ids {
            None => self.schema.columns.iter().map(|c| c.as_ref()).collect(),
            Some(ids) => {
                let mut seen = HashSet::new();
                ids.iter()
                    .map(String::as_str)
                    .filter(|id| self.schema.index.contains(*id) && seen.insert(*id))
                    .collect()
            }
        }
    }
}

/// One shard's selected columns, row-aligned with its sample index. The
/// frame holds no sample-id column.
struct ShardFrame<'a> {
    file: &'a Path,
    frame: DataFrame,
    sample_index: Arc<[u32]>,
}

impl ShardFrame<'_> {
    /// Each selected column with its name. A frame's names are unique.
    fn columns(&self) -> impl Iterator<Item = (&str, &Column)> {
        self.frame
            .columns()
            .iter()
            .map(|column| (column.name().as_str(), column))
    }
}

/// A wide phenotype table opened against one ordered sample list.
pub struct WidePhenotypeTable {
    source: TabularSource,
    ordered_sample_ids: Arc<[String]>,
    sample_id_column: String,
    kept_scan_budget: usize,
    /// Shards opened and read at once, from
    /// [`TabularSource::concurrent_reads`]; a load holds up to this many
    /// shards' decoded columns, which [`Self::load_bytes_per_phenotype`]
    /// charges for.
    shard_reads: usize,
    shards: OnceLock<Box<[Shard]>>,
    distinct_sample_indexes: Mutex<Vec<Arc<[u32]>>>,
    scans_opened: AtomicUsize,
    /// Scans held for the current pass, by shard; `None` outside a pass.
    pass_scans: Mutex<Option<PassScans>>,
}

/// Scans held during one pass, within its budget.
struct PassScans {
    scans: HashMap<usize, LazyFrame>,
    bytes: usize,
    budget: usize,
}

/// Ends a pass when dropped, releasing its held scans.
struct PassGuard<'a>(&'a Mutex<Option<PassScans>>);

impl Drop for PassGuard<'_> {
    fn drop(&mut self) {
        *self
            .0
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner()) = None;
    }
}

impl WidePhenotypeTable {
    /// Resolve `path` with [`DEFAULT_KEPT_SCAN_BUDGET`]. A remote prefix or
    /// glob is listed here; no footer or row is read until the first load.
    pub fn open(
        path: &Path,
        ordered_sample_ids: Arc<[String]>,
        sample_id_column: &str,
    ) -> io::Result<Self> {
        Self::open_with_kept_scan_budget(
            path,
            ordered_sample_ids,
            sample_id_column,
            DEFAULT_KEPT_SCAN_BUDGET,
        )
    }

    /// Resolve `path`, keeping scans across loads up to `kept_scan_budget`
    /// estimated bytes. Zero keeps none.
    pub fn open_with_kept_scan_budget(
        path: &Path,
        ordered_sample_ids: Arc<[String]>,
        sample_id_column: &str,
        kept_scan_budget: usize,
    ) -> io::Result<Self> {
        let source = TabularSource::open(path)?;
        Ok(Self {
            shard_reads: source.concurrent_reads(),
            source,
            ordered_sample_ids,
            sample_id_column: sample_id_column.to_string(),
            kept_scan_budget,
            shards: OnceLock::new(),
            distinct_sample_indexes: Mutex::new(Vec::new()),
            scans_opened: AtomicUsize::new(0),
            pass_scans: Mutex::new(None),
        })
    }

    /// Phenotype columns of every shard, once each, in the order the shards
    /// first hold them: a table split by columns lists every file's columns.
    pub fn phenotype_ids(&self) -> io::Result<Vec<String>> {
        let mut seen: HashSet<&str> = HashSet::new();
        let mut ids = Vec::new();
        for run in self
            .shards()?
            .chunk_by(|a, b| Arc::ptr_eq(&a.schema, &b.schema))
        {
            for column in &run[0].schema.columns {
                if seen.insert(column) {
                    ids.push(column.to_string());
                }
            }
        }
        Ok(ids)
    }

    /// Scans this table has opened. A parquet scan parses its file's footer
    /// once; a delimited scan reads the file on every collect.
    pub fn scans_opened(&self) -> usize {
        self.scans_opened.load(Ordering::Relaxed)
    }

    /// Run `work` as one pass: a scan the pass opens for a shard that does
    /// not keep its scan is held, while the pass's estimate fits `budget`
    /// bytes, and reused by the pass's later loads. A shard whose footer
    /// length is unknown is held under [`UNKNOWN_SCAN_BYTES`], so it is
    /// still opened once for the pass; a delimited shard has no
    /// footer and is not held. A shard that does not fit is opened once per
    /// load that reads it, as outside a pass. Held scans are dropped when
    /// `work` returns.
    ///
    /// One pass at a time. A nested call replaces the outer pass's held
    /// scans, and the inner guard drops every held scan when it returns.
    /// The only caller is the availability union.
    pub fn hold_scans_during<T>(&self, budget: usize, work: impl FnOnce() -> T) -> T {
        *self.lock_pass_scans() = Some(PassScans {
            scans: HashMap::new(),
            bytes: 0,
            budget,
        });
        let _end = PassGuard(&self.pass_scans);
        work()
    }

    /// Estimated footer bytes of each shard a pass holds when its budget
    /// fits every shard, in shard order: the shards that do not keep their
    /// scans. Empty when every shard keeps its scan or the table is
    /// delimited.
    pub fn pass_scan_footers(&self) -> io::Result<Vec<usize>> {
        Ok(self
            .shards()?
            .iter()
            .filter(|shard| shard.kept_scan.is_none())
            .filter_map(|shard| shard.footprint.footer_bytes())
            .collect())
    }

    /// Estimated bytes of the footers a load parses at once because their
    /// shards keep no scan: the largest such footers, as many as a load
    /// reads shards at once. A shard whose footer length is unknown counts
    /// as [`UNKNOWN_SCAN_BYTES`]. Zero when every shard keeps its scan or
    /// the table is delimited.
    pub fn transient_scan_bytes(&self) -> io::Result<usize> {
        let mut footers: Vec<usize> = self
            .shards()?
            .iter()
            .filter(|shard| shard.kept_scan.is_none())
            .filter_map(|shard| shard.footprint.footer_bytes())
            .collect();
        footers.sort_unstable_by(|a, b| b.cmp(a));
        Ok(footers.iter().take(self.shard_reads).sum())
    }

    fn lock_pass_scans(&self) -> std::sync::MutexGuard<'_, Option<PassScans>> {
        self.pass_scans
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner())
    }

    /// The scan of shard `index`: kept, held by the current pass, or newly
    /// opened (and held when a pass has room for it).
    fn shard_scan(&self, index: usize, shard: &Shard) -> io::Result<LazyFrame> {
        if let Some((scan, _)) = &shard.kept_scan {
            return Ok(scan.clone());
        }
        if let Some(held) = self
            .lock_pass_scans()
            .as_ref()
            .and_then(|pass| pass.scans.get(&index))
        {
            return Ok(held.clone());
        }
        let scan = self.open_scan(&shard.file)?;
        let mut pass = self.lock_pass_scans();
        if let (Some(pass), Some(bytes)) = (pass.as_mut(), shard.footprint.footer_bytes()) {
            if pass.bytes.saturating_add(bytes) <= pass.budget {
                pass.bytes += bytes;
                pass.scans.insert(index, scan.clone());
            }
        }
        Ok(scan)
    }

    /// Estimated bytes the scans kept across loads hold.
    pub fn kept_scan_bytes(&self) -> usize {
        self.shards.get().map_or(0, |shards| {
            shards
                .iter()
                .filter_map(|shard| shard.kept_scan.as_ref().map(|(_, bytes)| *bytes))
                .sum()
        })
    }

    /// Upper bound on the bytes one phenotype adds to a load: its decoded
    /// column in the largest shard, times the shards of it a load reads at
    /// once, and its loaded per-sample payload. Not charged: the sample-id
    /// column each shard decodes once, on the first load that reads it.
    pub fn load_bytes_per_phenotype(&self) -> io::Result<usize> {
        let shards = self.shards()?;
        let max_rows = shards.iter().map(|shard| shard.rows).max().unwrap_or(0);
        let read_at_once = match self.shard_reads {
            1 => 1,
            reads => reads.min(widest_column_spread(shards)),
        };
        Ok(DECODED_BYTES_PER_ROW
            .saturating_mul(max_rows)
            .saturating_mul(read_at_once)
            .saturating_add(LOADED_BYTES_PER_SAMPLE.saturating_mul(self.ordered_sample_ids.len())))
    }

    /// Load the requested columns under `rule`, as binary bitmaps and
    /// quantitative values. Every column a shard holds is returned, even
    /// when no listed sample has a value; a column no shard holds is not.
    ///
    /// The rules are the same for every layout: the result equals that of
    /// one file holding the same rows, whether the rows sit in one file,
    /// several local files, or several objects under a remote prefix.
    ///
    /// - A null, NaN or +-inf cell is missing. Integer and float dtypes
    ///   read as numbers; any other dtype is an error naming its file.
    /// - [`TraitRule::Detect`] classifies a column from the values of every
    ///   row of every shard holding it, as one file would be classified. A
    ///   value other than 0, 1 and 2 makes it quantitative; otherwise its
    ///   coding is 0/1, 1/2, or 0/1/2 with 0 missing, and 0, 2 and missing
    ///   cells together make it quantitative.
    /// - [`TraitRule::Binary`] applies the same coding; a value other than
    ///   0, 1 and 2, or 0, 2 and missing cells together, is an error.
    /// - Rows of one sample in a binary column combine: present if any row
    ///   is, a case if any row is. In a quantitative column they must agree:
    ///   two different values for one sample is an error.
    /// - When several columns fail, the error is the first in request order
    ///   within a shard, and the first in column-id order once every shard
    ///   is read.
    pub fn load(
        &self,
        phenotype_ids: Option<&[String]>,
        rule: TraitRule,
    ) -> io::Result<(Vec<PhenotypeBitmap>, QuantitativePhenotypeMap)> {
        let mut columns: HashMap<String, ColumnAccumulator> = HashMap::new();
        self.for_each_shard_frame(phenotype_ids, |shard| {
            let mut absorbing: Vec<(&Column, String, ColumnAccumulator)> = shard
                .columns()
                .map(|(id, column)| {
                    let (id, accumulator) = columns.remove_entry(id).unwrap_or_else(|| {
                        let sample_ids = Arc::clone(&self.ordered_sample_ids);
                        (id.to_string(), ColumnAccumulator::new(rule, sample_ids))
                    });
                    (column, id, accumulator)
                })
                .collect();
            let absorbed: Vec<io::Result<()>> = absorbing
                .par_iter_mut()
                .map(|(column, id, accumulator)| {
                    accumulator.absorb(id, column, &shard.sample_index, shard.file, self)
                })
                .collect();
            columns.extend(
                absorbing
                    .into_iter()
                    .map(|(_, id, accumulator)| (id, accumulator)),
            );
            absorbed.into_iter().collect()
        })?;

        let mut columns: Vec<(String, ColumnAccumulator)> = columns.into_iter().collect();
        columns.sort_unstable_by(|(a, _), (b, _)| a.cmp(b));
        let loaded = columns
            .into_par_iter()
            .map(|(id, accumulator)| accumulator.finish(id, self))
            .collect::<Vec<io::Result<LoadedColumn>>>()
            .into_iter()
            .collect::<io::Result<Vec<_>>>()?;
        let mut binary = Vec::new();
        let mut quantitative = HashMap::new();
        for column in loaded {
            match column {
                LoadedColumn::Binary(bitmap) => binary.push(bitmap),
                LoadedColumn::Quantitative(id, values, missing) => {
                    quantitative.insert(id, (values, missing));
                }
            }
        }
        Ok((binary, quantitative))
    }

    /// Read each shard holding a selected column and hand its frame to
    /// `visit`, in file order. Shards are read in batches of `shard_reads`
    /// at once. A shard's scan is opened at most once per load and, unless
    /// kept, dropped with its batch.
    fn for_each_shard_frame(
        &self,
        phenotype_ids: Option<&[String]>,
        mut visit: impl FnMut(&ShardFrame<'_>) -> io::Result<()>,
    ) -> io::Result<()> {
        let selected: Vec<(usize, &Shard, Vec<&str>)> = self
            .shards()?
            .iter()
            .enumerate()
            .filter_map(|(index, shard)| {
                let columns = shard.select(phenotype_ids);
                (!columns.is_empty()).then_some((index, shard, columns))
            })
            .collect();
        let index_of = OnceLock::new();
        read_batches_in_order(
            &selected,
            self.shard_reads,
            |(index, shard, columns)| self.read_shard_frame(*index, shard, columns, &index_of),
            |_, frame| visit(&frame),
        )
    }

    /// `columns` of shard `index` with its sample index, read on first use.
    fn read_shard_frame<'a>(
        &'a self,
        index: usize,
        shard: &'a Shard,
        columns: &[&str],
        index_of: &OnceLock<HashMap<&'a str, u32>>,
    ) -> io::Result<ShardFrame<'a>> {
        let scan = self.shard_scan(index, shard)?;
        let sample_index = match shard.sample_index.get() {
            Some(sample_index) => Arc::clone(sample_index),
            None => {
                let index_of = index_of.get_or_init(|| self.index_of_sample());
                let read = self.read_sample_index(&shard.file, scan.clone(), index_of)?;
                Arc::clone(shard.sample_index.get_or_init(|| read))
            }
        };
        let frame = self.read_columns(shard, scan, columns, sample_index.len())?;
        Ok(ShardFrame {
            file: &shard.file,
            frame,
            sample_index,
        })
    }

    fn index_of_sample(&self) -> HashMap<&str, u32> {
        self.ordered_sample_ids
            .iter()
            .enumerate()
            .map(|(index, id)| (id.as_str(), index as u32))
            .collect()
    }

    fn delimited(&self) -> bool {
        matches!(self.source.container(), TableContainer::Delimited { .. })
    }

    fn open_scan(&self, file: &Path) -> io::Result<LazyFrame> {
        let scan = self.source.scan(file, &self.sample_id_column)?;
        self.scans_opened.fetch_add(1, Ordering::Relaxed);
        Ok(scan)
    }

    fn shards(&self) -> io::Result<&[Shard]> {
        if let Some(shards) = self.shards.get() {
            return Ok(shards);
        }
        let shards = self.read_shards()?;
        Ok(self.shards.get_or_init(|| shards))
    }

    /// Each file's schema and row count, opened `shard_reads` files at once.
    /// Shards keep their scans, in file order, while the running estimate
    /// fits the budget; the first shard that does not fit, or whose footer
    /// size is unknown, stops keeping.
    fn read_shards(&self) -> io::Result<Box<[Shard]>> {
        let mut shards: Vec<Shard> = Vec::with_capacity(self.source.files().len());
        let mut kept_bytes = 0usize;
        let mut keeping = true;
        let mut footprints = self.scan_footprints().into_iter();
        self.source.read_in_order(
            |file| self.open_shard(file),
            |file, (scan, columns, rows)| {
                let footprint = footprints.next().unwrap_or(ScanFootprint::Unknown);
                let schema = match shards.last() {
                    Some(previous) if previous.schema.columns == columns => {
                        Arc::clone(&previous.schema)
                    }
                    _ => Arc::new(ShardSchema::new(columns)),
                };
                let kept_scan = match footprint {
                    ScanFootprint::Measured(bytes)
                        if keeping && kept_bytes.saturating_add(bytes) <= self.kept_scan_budget =>
                    {
                        kept_bytes += bytes;
                        Some((scan, bytes))
                    }
                    _ => {
                        keeping = false;
                        None
                    }
                };
                shards.push(Shard {
                    file: file.to_path_buf(),
                    schema,
                    rows,
                    kept_scan,
                    footprint,
                    sample_index: OnceLock::new(),
                });
                Ok(())
            },
        )?;
        Ok(shards.into_boxed_slice())
    }

    /// `file`'s scan, phenotype columns and row count.
    fn open_shard(&self, file: &Path) -> io::Result<(LazyFrame, Vec<Arc<str>>, usize)> {
        let mut scan = self.open_scan(file)?;
        let schema = scan.collect_schema().map_err(|e| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Failed to get schema from {}: {}", file.display(), e),
            )
        })?;
        if self.delimited() {
            let names: Vec<String> = schema.iter_names().map(|n| n.to_string()).collect();
            reject_delimited_long_format(self.source.path(), &names)?;
        }
        let rows = row_count(&scan, &schema).map_err(|e| self.collect_error(file, e))?;
        let columns = schema
            .iter_names()
            .filter(|name| name.as_str() != self.sample_id_column)
            .map(|name| Arc::from(name.as_str()))
            .collect();
        Ok((scan, columns, rows))
    }

    /// Each file's footprint, estimated from its footer length when that can
    /// be read: from the file's tail locally, or with a size request and an
    /// eight-byte ranged read per remote object, `shard_reads` at once.
    fn scan_footprints(&self) -> Vec<ScanFootprint> {
        let files = self.source.files();
        if self.delimited() {
            return vec![ScanFootprint::NoFooter; files.len()];
        }
        let path = self.source.path().to_string_lossy();
        let backend = match empiroar_storage::is_remote(&path) {
            false => None,
            true => match empiroar_storage::backend::create_storage_backend(&path) {
                Ok(backend) => Some(backend),
                Err(_) => return vec![ScanFootprint::Unknown; files.len()],
            },
        };
        let mut footprints = Vec::with_capacity(files.len());
        let measure = |file: &PathBuf| {
            Ok(measured(match &backend {
                Some(backend) => remote_footer_length(backend.as_ref(), &file.to_string_lossy()),
                None => footer_length(file),
            }))
        };
        read_batches_in_order(files, self.shard_reads, measure, |_, footprint| {
            footprints.push(footprint);
            Ok(())
        })
        .expect("a footer measurement does not fail; an unreadable footer is Unknown");
        footprints
    }

    /// The sample index of each row of `file`. Identical maps are shared.
    fn read_sample_index(
        &self,
        file: &Path,
        scan: LazyFrame,
        index_of: &HashMap<&str, u32>,
    ) -> io::Result<Arc<[u32]>> {
        let sample_id_column = self.sample_id_column.as_str();
        let frame = scan
            .select([col(sample_id_column)])
            .collect()
            .map_err(|e| self.collect_error(file, e))?;
        let invalid = |e: PolarsError| {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!("Failed to read the {sample_id_column} column: {e}"),
            )
        };
        let ids = frame
            .column(sample_id_column)
            .and_then(|column| column.cast(&DataType::String))
            .map_err(invalid)?;
        let sample_index: Vec<u32> = ids
            .str()
            .map_err(invalid)?
            .iter()
            .map(|id| {
                index_of
                    .get(id.unwrap_or_default())
                    .copied()
                    .unwrap_or(ABSENT)
            })
            .collect();
        if self.delimited() {
            reject_duplicate_delimited_ids(
                self.source.path(),
                &sample_index,
                &self.ordered_sample_ids,
            )?;
        }
        let mut distinct = self
            .distinct_sample_indexes
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        if let Some(shared) = distinct
            .iter()
            .find(|known| known.as_ref() == sample_index.as_slice())
        {
            return Ok(Arc::clone(shared));
        }
        let sample_index: Arc<[u32]> = sample_index.into();
        distinct.push(Arc::clone(&sample_index));
        Ok(sample_index)
    }

    /// A delimited Boolean column is an error, as a parquet one is; the
    /// delimited cast to Float64 would otherwise read it as 0/1.
    fn reject_boolean_columns(&self, selected: &mut LazyFrame) -> io::Result<()> {
        let schema = selected
            .collect_schema()
            .map_err(|e| delimited_collect_error(self.source.path(), e))?;
        let boolean = schema
            .iter()
            .find(|(_, dtype)| **dtype == DataType::Boolean)
            .map(|(name, dtype)| column::not_numeric(name, self.source.path(), dtype));
        match boolean {
            Some(error) => Err(error),
            None => Ok(()),
        }
    }

    /// `columns` of `shard`, row-aligned with its sample index.
    fn read_columns(
        &self,
        shard: &Shard,
        scan: LazyFrame,
        columns: &[&str],
        expected_rows: usize,
    ) -> io::Result<DataFrame> {
        let mut selected = scan.select(columns.iter().map(|name| col(*name)).collect::<Vec<_>>());
        let selected = if self.delimited() {
            self.reject_boolean_columns(&mut selected)?;
            cast_non_numeric_trait_columns(selected, &self.sample_id_column, self.source.path())?
        } else {
            selected
        };
        let frame = selected
            .collect()
            .map_err(|e| self.collect_error(&shard.file, e))?;
        if frame.height() != expected_rows {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "{} changed while open: {} rows, {} when its sample ids were read",
                    shard.file.display(),
                    frame.height(),
                    expected_rows
                ),
            ));
        }
        Ok(frame)
    }

    fn collect_error(&self, file: &Path, error: PolarsError) -> io::Error {
        if self.delimited() {
            delimited_collect_error(self.source.path(), error)
        } else {
            io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "Failed to collect DataFrame from {}: {}",
                    file.display(),
                    error
                ),
            )
        }
    }
}

fn measured(footer_length: io::Result<usize>) -> ScanFootprint {
    footer_length.map_or(ScanFootprint::Unknown, |length| {
        ScanFootprint::Measured(length.saturating_mul(KEPT_BYTES_PER_FOOTER_BYTE))
    })
}

/// The most shards any one phenotype column is held by: every shard of a
/// table split by rows, one of a table split by columns.
fn widest_column_spread(shards: &[Shard]) -> usize {
    let mut spread: HashMap<&str, usize> = HashMap::new();
    for run in shards.chunk_by(|a, b| Arc::ptr_eq(&a.schema, &b.schema)) {
        for column in &run[0].schema.columns {
            *spread.entry(column.as_ref()).or_default() += run.len();
        }
    }
    spread.into_values().max().unwrap_or(0)
}

impl SampleFiles for WidePhenotypeTable {
    fn holding(&self, id: &str, sample: u32) -> Vec<String> {
        self.shards
            .get()
            .into_iter()
            .flatten()
            .filter(|shard| {
                shard.schema.index.contains(id)
                    && shard
                        .sample_index
                        .get()
                        .is_some_and(|rows| rows.contains(&sample))
            })
            .map(|shard| shard.file.display().to_string())
            .collect()
    }
}

/// On-disk length of a local parquet file's footer.
fn footer_length(file: &Path) -> io::Result<usize> {
    use std::io::{Read, Seek, SeekFrom};
    let mut tail = [0u8; 8];
    let mut handle = std::fs::File::open(file)?;
    handle.seek(SeekFrom::End(-8))?;
    handle.read_exact(&mut tail)?;
    footer_length_from_tail(&tail, &file.display().to_string())
}

/// Stored length of a remote parquet object's footer.
fn remote_footer_length(backend: &dyn StorageBackend, uri: &str) -> io::Result<usize> {
    let size = backend.file_size(uri).map_err(io::Error::other)?;
    let offset = size.checked_sub(8).ok_or_else(|| {
        io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{uri} is shorter than a parquet tail"),
        )
    })?;
    let tail = backend
        .read_range(uri, offset, 8)
        .map_err(io::Error::other)?;
    footer_length_from_tail(&tail, uri)
}

/// The metadata length in a parquet file's last eight bytes, before the
/// trailing `PAR1`.
fn footer_length_from_tail(tail: &[u8], name: &str) -> io::Result<usize> {
    match tail {
        [a, b, c, d, b'P', b'A', b'R', b'1'] => Ok(u32::from_le_bytes([*a, *b, *c, *d]) as usize),
        _ => Err(io::Error::new(
            io::ErrorKind::InvalidData,
            format!("{name} does not end with PAR1"),
        )),
    }
}

/// Rows in the file behind `scan`: the height of its first column.
///
/// Decoding one column reuses the scan's parsed footer. Polars' footer-only
/// row count parses the footer again, which for a wide table holds more
/// memory than one decoded column.
fn row_count(scan: &LazyFrame, schema: &Schema) -> PolarsResult<usize> {
    let Some(first) = schema.iter_names().next() else {
        return Ok(0);
    };
    Ok(scan
        .clone()
        .select([col(first.as_str())])
        .collect()?
        .height())
}

/// Duplicate ids that also appear in the caller's sample list are an error.
///
/// Rows of unlisted samples ([`ABSENT`]) are skipped, matching the parquet
/// loaders, which drop unknown samples instead of failing. Only a delimited
/// file is checked; parquet rows for one sample follow the loaders'
/// duplicate rules.
fn reject_duplicate_delimited_ids(
    path: &Path,
    sample_index: &[u32],
    sample_ids: &[String],
) -> io::Result<()> {
    let mut seen = croaring::Bitmap::new();
    for &index in sample_index.iter().filter(|&&index| index != ABSENT) {
        if !seen.add_checked(index) {
            return Err(io::Error::new(
                io::ErrorKind::InvalidData,
                format!(
                    "duplicate sample id '{}' in delimited table {}",
                    sample_ids[index as usize],
                    path.display()
                ),
            ));
        }
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;

    const N_SAMPLES: usize = 6;

    fn sample_ids() -> Arc<[String]> {
        (0..N_SAMPLES).map(|i| format!("S{i}")).collect()
    }

    fn write(dir: &Path, name: &str, mut frame: DataFrame) {
        ParquetWriter::new(std::fs::File::create(dir.join(name)).unwrap())
            .finish(&mut frame)
            .unwrap();
    }

    /// One shard: S0..S5 and an unlisted X9. Non-finite floats, NaN under a
    /// 0/1 and a 0/1/2 column, Int64, Float32, Boolean and Int8 columns.
    fn write_values(dir: &Path) {
        let eid = ["S0", "S1", "S2", "S3", "S4", "S5", "X9"];
        let inf = f64::INFINITY;
        write(
            dir,
            "a.parquet",
            df!(
                "eid" => eid,
                "bt_nonfinite" => [Some(0.0), Some(1.0), Some(f64::NAN), Some(inf), Some(-inf), Some(1.0), Some(1.0)],
                "qt_nonfinite" => [Some(0.5), Some(f64::NAN), Some(inf), Some(-inf), Some(2.5), None, Some(9.0)],
                "zo_nan" => [Some(0.0), Some(1.0), Some(f64::NAN), Some(1.0), Some(0.0), None, Some(0.0)],
                "zot_nan" => [0.0, 1.0, 2.0, f64::NAN, 1.0, 2.0, 1.0],
                "i64_bt" => [Some(0i64), Some(1), Some(1), Some(0), None, Some(1), Some(0)],
                "f32_qt" => [Some(0.25f32), Some(1.5), None, Some(3.75), Some(-2.0), Some(8.5), Some(1.0)],
                "i64_qt" => [Some(5i64), Some(7), Some(11), None, Some(13), Some(17), Some(19)],
                "bool_col" => [Some(true), Some(false), Some(true), None, Some(false), Some(true), Some(true)],
                "i8_col" => [Some(0i8), Some(1), Some(2), Some(1), None, Some(0), Some(1)],
            )
            .unwrap(),
        );
    }

    /// Shard a repeats S1 and shard b repeats S1 and S2 from shard a.
    /// `qt_dup` repeats agree; `qt_conflict` gives S1 1.5 and 2.5 in shard a.
    fn write_duplicates(dir: &Path) {
        write(
            dir,
            "a.parquet",
            df!(
                "eid" => ["S0", "S1", "S1", "S2"],
                "bt_dup" => [0.0, 1.0, 0.0, 0.0],
                "qt_dup" => [0.5, 1.5, 1.5, 3.5],
                "qt_conflict" => [0.5, 1.5, 2.5, 3.5],
            )
            .unwrap(),
        );
        write(
            dir,
            "b.parquet",
            df!(
                "eid" => ["S2", "S3", "S1"],
                "bt_dup" => [1.0, 0.0, 0.0],
                "qt_dup" => [3.5, 5.5, 1.5],
                "qt_conflict" => [4.5, 5.5, 6.5],
            )
            .unwrap(),
        );
    }

    /// `lock` is 0/1/2 in shard a; shard b holds a 0 and a 1. `only_a` and
    /// `only_b` are each held by one shard.
    fn write_lock(dir: &Path) {
        write(
            dir,
            "a.parquet",
            df!(
                "eid" => ["S0", "S1", "S2"],
                "lock" => [0.0, 1.0, 2.0],
                "only_a" => [1.0, 2.0, 1.0],
            )
            .unwrap(),
        );
        write(
            dir,
            "b.parquet",
            df!(
                "eid" => ["S3", "S4"],
                "lock" => [0.0, 1.0],
                "only_b" => [0.5, 0.25],
            )
            .unwrap(),
        );
    }

    /// S1 is in every shard. Shard a repeats S3 with a value, then a null,
    /// and holds S4's value that shard c repeats. Shard b holds only `q2`.
    /// Shard c holds a NaN for S0, a null for S1 and -inf for S2.
    fn write_row_shards(dir: &Path) {
        write(
            dir,
            "a.parquet",
            df!(
                "eid" => ["S0", "S1", "S2", "S3", "S3", "S4"],
                "q1" => [Some(0.5), Some(1.5), Some(2.5), Some(3.0), None, Some(4.5)],
            )
            .unwrap(),
        );
        write(
            dir,
            "b.parquet",
            df!("eid" => ["S1", "S3"], "q2" => [7.25, 8.75]).unwrap(),
        );
        write(
            dir,
            "c.parquet",
            df!(
                "eid" => ["S0", "S1", "S2", "S4"],
                "q1" => [Some(f64::NAN), None, Some(f64::NEG_INFINITY), Some(4.5)],
            )
            .unwrap(),
        );
    }

    type BinaryRow = (String, Vec<u32>, Vec<u32>);

    fn binary_rows(phenotypes: &[PhenotypeBitmap]) -> Vec<BinaryRow> {
        let mut rows: Vec<BinaryRow> = phenotypes
            .iter()
            .map(|p| (p.id.clone(), p.cases.to_vec(), p.missing.to_vec()))
            .collect();
        rows.sort();
        rows
    }

    /// Each sample's value, `-` when missing; NaN prints as `NaN`.
    fn quantitative_rows(phenotypes: &QuantitativePhenotypeMap) -> Vec<(String, String)> {
        let mut rows: Vec<(String, String)> = phenotypes
            .iter()
            .map(|(id, (values, missing))| {
                let cells: Vec<String> = values
                    .iter()
                    .zip(missing)
                    .map(|(v, m)| {
                        if *m {
                            "-".to_string()
                        } else {
                            format!("{v:?}")
                        }
                    })
                    .collect();
                (id.clone(), cells.join(" "))
            })
            .collect();
        rows.sort();
        rows
    }

    fn ids(names: &[&str]) -> Vec<String> {
        names.iter().map(|n| n.to_string()).collect()
    }

    fn table(dir: &Path) -> WidePhenotypeTable {
        WidePhenotypeTable::open(dir, sample_ids(), "eid").unwrap()
    }

    fn binary(rows: &[(&str, &[u32], &[u32])]) -> Vec<BinaryRow> {
        rows.iter()
            .map(|(id, cases, missing)| (id.to_string(), cases.to_vec(), missing.to_vec()))
            .collect()
    }

    fn quantitative(rows: &[(&str, &str)]) -> Vec<(String, String)> {
        rows.iter()
            .map(|(id, cells)| (id.to_string(), cells.to_string()))
            .collect()
    }

    const VALUE_COLUMNS: [&str; 8] = [
        "bt_nonfinite",
        "qt_nonfinite",
        "zo_nan",
        "zot_nan",
        "i64_bt",
        "f32_qt",
        "i64_qt",
        "i8_col",
    ];

    fn detect(table: &WidePhenotypeTable, columns: &[&str]) -> io::Result<Loaded> {
        let (b, q) = table.load(Some(&ids(columns)), TraitRule::Detect)?;
        Ok((binary_rows(&b), quantitative_rows(&q)))
    }

    fn load_binary(table: &WidePhenotypeTable, columns: &[&str]) -> io::Result<Vec<BinaryRow>> {
        let (b, q) = table.load(Some(&ids(columns)), TraitRule::Binary)?;
        assert!(q.is_empty());
        Ok(binary_rows(&b))
    }

    fn load_quantitative(
        table: &WidePhenotypeTable,
        columns: &[&str],
    ) -> io::Result<Vec<(String, String)>> {
        let (b, q) = table.load(Some(&ids(columns)), TraitRule::Quantitative)?;
        assert!(b.is_empty());
        Ok(quantitative_rows(&q))
    }

    type Loaded = (Vec<BinaryRow>, Vec<(String, String)>);

    fn error_text<T: std::fmt::Debug>(loaded: io::Result<T>) -> String {
        loaded.unwrap_err().to_string()
    }

    /// Auto-detection: stored NaN and +-inf are missing; Int8, Int64 and
    /// Float32 read as numbers. Int8 0, 2 and a null read as quantitative.
    #[test]
    fn auto_detect_value_rules() {
        let temp = tempfile::tempdir().unwrap();
        write_values(temp.path());
        let (b, q) = detect(&table(temp.path()), &VALUE_COLUMNS).unwrap();
        assert_eq!(
            b,
            binary(&[
                ("bt_nonfinite", &[1, 5], &[2, 3, 4]),
                ("i64_bt", &[1, 2, 5], &[4]),
                ("zo_nan", &[1, 3], &[2, 5]),
            ])
        );
        assert_eq!(
            q,
            quantitative(&[
                ("f32_qt", "0.25 1.5 - 3.75 -2.0 8.5"),
                ("i64_qt", "5.0 7.0 11.0 - 13.0 17.0"),
                ("i8_col", "0.0 1.0 2.0 1.0 - 0.0"),
                ("qt_nonfinite", "0.5 - - - 2.5 -"),
                ("zot_nan", "0.0 1.0 2.0 - 1.0 2.0"),
            ])
        );
    }

    /// Explicit binary reads the same cells as auto-detection: NaN and
    /// +-inf are missing. A value other than 0, 1 and 2 is an error naming
    /// the column, the file and how many such values it holds; so are 0, 2
    /// and a missing cell together.
    #[test]
    fn explicit_binary_value_rules() {
        let temp = tempfile::tempdir().unwrap();
        write_values(temp.path());
        let table = table(temp.path());
        assert_eq!(
            load_binary(&table, &["bt_nonfinite", "i64_bt", "zo_nan"]).unwrap(),
            binary(&[
                ("bt_nonfinite", &[1, 5], &[2, 3, 4]),
                ("i64_bt", &[1, 2, 5], &[4]),
                ("zo_nan", &[1, 3], &[2, 5]),
            ])
        );
        for (id, count, example) in [
            ("f32_qt", 5, "0.25"),
            ("i64_qt", 6, "5"),
            ("qt_nonfinite", 3, "0.5"),
        ] {
            let message = error_text(load_binary(&table, &[id]));
            let count = format!("{count} value(s)");
            for part in [id, "a.parquet", count.as_str(), example] {
                assert!(message.contains(part), "{id}: {message}");
            }
        }
        for id in ["i8_col", "zot_nan"] {
            let message = error_text(load_binary(&table, &[id]));
            assert!(
                message.contains("no binary coding reads"),
                "{id}: {message}"
            );
        }
    }

    /// Explicit quantitative reads the same cells: NaN and +-inf are
    /// missing, not values.
    #[test]
    fn explicit_quantitative_value_rules() {
        let temp = tempfile::tempdir().unwrap();
        write_values(temp.path());
        assert_eq!(
            load_quantitative(&table(temp.path()), &VALUE_COLUMNS).unwrap(),
            quantitative(&[
                ("bt_nonfinite", "0.0 1.0 - - - 1.0"),
                ("f32_qt", "0.25 1.5 - 3.75 -2.0 8.5"),
                ("i64_bt", "0.0 1.0 1.0 0.0 - 1.0"),
                ("i64_qt", "5.0 7.0 11.0 - 13.0 17.0"),
                ("i8_col", "0.0 1.0 2.0 1.0 - 0.0"),
                ("qt_nonfinite", "0.5 - - - 2.5 -"),
                ("zo_nan", "0.0 1.0 - 1.0 0.0 -"),
                ("zot_nan", "0.0 1.0 2.0 - 1.0 2.0"),
            ])
        );
    }

    /// A column stored as anything but integers or floats is an error under
    /// every rule, naming the column, its file and its dtype, in parquet and
    /// in a delimited file alike.
    #[test]
    fn a_non_numeric_column_is_an_error_naming_its_file() {
        let temp = tempfile::tempdir().unwrap();
        write_values(temp.path());
        write(
            temp.path(),
            "b.parquet",
            df!("eid" => ["S0", "S1"], "grp" => ["red", "blue"]).unwrap(),
        );
        let table = table(temp.path());
        let csv = temp.path().join("pheno.csv");
        std::fs::write(&csv, "eid,flag,grp\nS0,true,red\nS1,false,blue\n").unwrap();
        let delimited = WidePhenotypeTable::open(&csv, sample_ids(), "eid").unwrap();
        for rule in [
            TraitRule::Detect,
            TraitRule::Binary,
            TraitRule::Quantitative,
        ] {
            for (column, file, dtype) in [
                ("bool_col", "a.parquet", "bool"),
                ("grp", "b.parquet", "str"),
            ] {
                let message = error_text(table.load(Some(&ids(&[column])), rule));
                for part in [column, file, dtype, "integers or floats"] {
                    assert!(message.contains(part), "{rule:?}: {message}");
                }
            }
            let message = error_text(delimited.load(Some(&ids(&["flag"])), rule));
            for part in ["'flag'", "pheno.csv", "bool", "integers or floats"] {
                assert!(message.contains(part), "{rule:?}: {message}");
            }
            let message = error_text(delimited.load(Some(&ids(&["grp"])), rule));
            for part in ["pheno.csv", "grp"] {
                assert!(message.contains(part), "{rule:?}: {message}");
            }
        }
    }

    /// When several columns fail, a load names the same one every time: the
    /// first requested within a shard, and the lowest id at finish.
    #[test]
    fn several_failing_columns_name_the_same_one_every_time() {
        let temp = tempfile::tempdir().unwrap();
        write(
            temp.path(),
            "a.parquet",
            df!(
                "eid" => ["S0", "S1", "S2"],
                "zz_flag" => [true, false, true],
                "aa_flag" => [false, true, true],
                "b_amb" => [Some(0.0), Some(2.0), None],
                "a_amb" => [Some(0.0), Some(2.0), None],
            )
            .unwrap(),
        );
        let table = table(temp.path());
        for _ in 0..8 {
            let message = error_text(detect(&table, &["zz_flag", "aa_flag"]));
            assert!(message.contains("'zz_flag'"), "{message}");
            let message = error_text(load_binary(&table, &["b_amb", "a_amb"]));
            assert!(message.contains("'a_amb'"), "{message}");
        }
    }

    /// Repeated sample rows: binary rows combine within and across shards.
    /// Quantitative repeats that agree load once; two different values for
    /// one sample are an error naming the sample, both values and the file.
    #[test]
    fn duplicate_sample_rules() {
        let temp = tempfile::tempdir().unwrap();
        write_duplicates(temp.path());
        let table = table(temp.path());
        let bt = binary(&[("bt_dup", &[1, 2], &[4, 5])]);
        let qt = quantitative(&[("qt_dup", "0.5 1.5 3.5 5.5 - -")]);
        assert_eq!(
            detect(&table, &["bt_dup", "qt_dup"]).unwrap(),
            (bt.clone(), qt.clone())
        );
        assert_eq!(load_binary(&table, &["bt_dup"]).unwrap(), bt);
        assert_eq!(load_quantitative(&table, &["qt_dup"]).unwrap(), qt);
        for rule in [TraitRule::Detect, TraitRule::Quantitative] {
            let message = error_text(table.load(Some(&ids(&["qt_conflict"])), rule));
            for part in ["qt_conflict", "'S1'", "1.5 and 2.5", "a.parquet"] {
                assert!(message.contains(part), "{rule:?}: {message}");
            }
        }
        let message = error_text(load_quantitative(&table, &["bt_dup"]));
        assert!(
            message.contains("'S1'") && message.contains("1 and 0"),
            "{message}"
        );

        let later = tempfile::tempdir().unwrap();
        for (name, frame) in [
            ("a.parquet", df!("eid" => ["S0"], "p" => [1.0]).unwrap()),
            ("b.parquet", df!("eid" => ["S1"], "p" => [1.0]).unwrap()),
            ("c.parquet", df!("eid" => ["S1"], "p" => [0.0]).unwrap()),
            ("d.parquet", df!("eid" => ["S2"], "p" => [3.7]).unwrap()),
        ] {
            write(later.path(), name, frame);
        }
        let later = WidePhenotypeTable::open(later.path(), sample_ids(), "eid").unwrap();
        let message = error_text(detect(&later, &["p"]));
        for part in ["'S1'", "0 and 1", "b.parquet", "c.parquet"] {
            assert!(message.contains(part), "{message}");
        }
        assert!(!message.contains("a.parquet"), "{message}");
    }

    /// A table sharded by rows: every shard's samples keep their value. A
    /// later NaN, -inf or null leaves an earlier value, and an equal repeat
    /// is one value, under both quantitative rules. Shard b lacks `q1`.
    #[test]
    fn quantitative_rows_merge_across_row_shards() {
        let temp = tempfile::tempdir().unwrap();
        write_row_shards(temp.path());
        let table = table(temp.path());
        let expected =
            quantitative(&[("q1", "0.5 1.5 2.5 3.0 4.5 -"), ("q2", "- 7.25 - 8.75 - -")]);
        assert_eq!(load_quantitative(&table, &["q1", "q2"]).unwrap(), expected);
        assert_eq!(
            detect(&table, &["q1", "q2"]).unwrap(),
            (Vec::new(), expected)
        );
    }

    /// Every shard holding a column decides its coding: `lock` holds 0, 1
    /// and 2 across shards a and b, so 0 is missing in both under either
    /// binary rule. A column held by one shard reads from that shard alone.
    #[test]
    fn classification_spans_every_shard_holding_a_column() {
        let temp = tempfile::tempdir().unwrap();
        write_lock(temp.path());
        let table = table(temp.path());
        let all = ["lock", "only_a", "only_b"];
        let bt = binary(&[("lock", &[2], &[0, 3, 5]), ("only_a", &[1], &[3, 4, 5])]);
        assert_eq!(
            detect(&table, &all).unwrap(),
            (bt.clone(), quantitative(&[("only_b", "- - - 0.5 0.25 -")]))
        );
        assert_eq!(load_binary(&table, &["lock", "only_a"]).unwrap(), bt);
        assert!(error_text(load_binary(&table, &["only_b"])).contains("b.parquet"));
        assert_eq!(
            load_quantitative(&table, &all).unwrap(),
            quantitative(&[
                ("lock", "0.0 1.0 2.0 0.0 1.0 -"),
                ("only_a", "1.0 2.0 1.0 - - -"),
                ("only_b", "- - - 0.5 0.25 -"),
            ])
        );
    }

    /// One logical table: `bmi` continuous with a NaN, `p` 0/1 in its first
    /// rows and continuous later, `d` 0/1-coded then 1/2-coded rows, `b` 0/1
    /// with a null, `z` 0/1/2. X9 is not listed.
    fn logical_table() -> DataFrame {
        df!(
            "eid" => ["S0", "S1", "S2", "S3", "S4", "S5", "X9"],
            "bmi" => [Some(22.5), Some(f64::NAN), Some(31.0), Some(27.0), None, Some(19.5), Some(40.0)],
            "p" => [0.0, 1.0, 0.0, 23.4, 1.7, 0.4, 0.0],
            "d" => [0.0, 1.0, 1.0, 1.0, 2.0, 2.0, 1.0],
            "b" => [Some(0i64), Some(1), None, Some(1), Some(0), Some(1), Some(0)],
            "z" => [0i64, 1, 2, 1, 2, 1, 1],
        )
        .unwrap()
    }

    /// One file of a layout: its first row, row count and columns.
    type LayoutFile = (i64, usize, &'static [&'static str]);

    /// Write `table` as files of row ranges and column subsets. `int8`
    /// stores `b` as Int8 in the files whose index is odd.
    fn write_layout(dir: &Path, table: &DataFrame, files: &[LayoutFile], int8: bool) {
        for (i, (offset, rows, columns)) in files.iter().enumerate() {
            let names: Vec<&str> = std::iter::once("eid")
                .chain(columns.iter().copied())
                .collect();
            let mut frame = table.slice(*offset, *rows).select(names).unwrap();
            if int8 && i % 2 == 1 && frame.column("b").is_ok() {
                let b = frame.column("b").unwrap().cast(&DataType::Int8).unwrap();
                frame.with_column(b).unwrap();
            }
            write(dir, &format!("part-{i}.parquet"), frame);
        }
    }

    /// Splitting a table into files by rows, by columns, or with drifted
    /// integer dtypes loads the same as one file, under every rule.
    #[test]
    fn every_layout_loads_like_one_file() {
        const ALL: [&str; 5] = ["bmi", "p", "d", "b", "z"];
        const BINARY: [&str; 3] = ["d", "b", "z"];
        let logical = logical_table();
        let layouts: Vec<(Vec<LayoutFile>, bool)> = vec![
            (vec![(0, 7, &ALL)], false),
            (vec![(0, 3, &ALL), (3, 4, &ALL)], false),
            (vec![(0, 1, &ALL), (1, 3, &ALL), (4, 3, &ALL)], true),
            (vec![(0, 7, &["bmi", "p"]), (0, 7, &BINARY)], false),
            (
                vec![
                    (0, 4, &["bmi", "d"]),
                    (4, 3, &ALL),
                    (0, 4, &["p", "b", "z"]),
                ],
                true,
            ),
        ];
        let load = |dir: &Path| {
            let table = table(dir);
            (
                detect(&table, &ALL).unwrap(),
                load_binary(&table, &BINARY).unwrap(),
                load_quantitative(&table, &ALL).unwrap(),
            )
        };
        let one_file = tempfile::tempdir().unwrap();
        write_layout(one_file.path(), &logical, &layouts[0].0, false);
        let expected = load(one_file.path());
        assert_eq!(
            expected.0,
            (
                binary(&[
                    ("b", &[1, 3, 5], &[2]),
                    ("d", &[4, 5], &[0]),
                    ("z", &[2, 4], &[0]),
                ]),
                quantitative(&[
                    ("bmi", "22.5 - 31.0 27.0 - 19.5"),
                    ("p", "0.0 1.0 0.0 23.4 1.7 0.4"),
                ])
            )
        );
        for (files, int8) in &layouts[1..] {
            let dir = tempfile::tempdir().unwrap();
            write_layout(dir.path(), &logical, files, *int8);
            assert_eq!(load(dir.path()), expected, "{files:?}");
        }
    }

    /// Discovery lists every shard's columns once, in the order the shards
    /// first hold them, whether the table is split by rows or by columns.
    #[test]
    fn discovery_lists_every_shards_columns_in_first_seen_order() {
        const ALL: [&str; 5] = ["bmi", "p", "d", "b", "z"];
        let layouts: [(&[LayoutFile], &[&str]); 3] = [
            (&[(0, 3, &ALL), (3, 4, &ALL)], &ALL),
            (
                &[(0, 7, &["d", "b"]), (0, 7, &["z", "bmi", "p"])],
                &["d", "b", "z", "bmi", "p"],
            ),
            (
                &[
                    (0, 4, &["bmi", "d"]),
                    (4, 3, &ALL),
                    (0, 4, &["p", "b", "z"]),
                ],
                &["bmi", "d", "p", "b", "z"],
            ),
        ];
        for (files, expected) in layouts {
            let temp = tempfile::tempdir().unwrap();
            write_layout(temp.path(), &logical_table(), files, false);
            assert_eq!(
                table(temp.path()).phenotype_ids().unwrap(),
                expected,
                "{files:?}"
            );
        }
        let ids_only = tempfile::tempdir().unwrap();
        write_layout(ids_only.path(), &logical_table(), &[(0, 7, &[])], false);
        assert!(table(ids_only.path()).phenotype_ids().unwrap().is_empty());
    }

    /// Reading shards in concurrent batches, as a remote table does, loads
    /// what one-at-a-time reads load, opens each shard once per load, and
    /// charges each phenotype for the shards a batch decodes at once.
    #[test]
    fn concurrent_shard_reads_load_like_sequential_reads() {
        const ALL: [&str; 5] = ["bmi", "p", "d", "b", "z"];
        let temp = tempfile::tempdir().unwrap();
        let files: [LayoutFile; 3] = [(0, 1, &ALL), (1, 3, &ALL), (4, 3, &ALL)];
        write_layout(temp.path(), &logical_table(), &files, true);
        let opened = |shard_reads: usize| {
            let mut table =
                WidePhenotypeTable::open_with_kept_scan_budget(temp.path(), sample_ids(), "eid", 0)
                    .unwrap();
            table.shard_reads = shard_reads;
            let per_phenotype = table.load_bytes_per_phenotype().unwrap();
            let before = table.scans_opened();
            let loaded = (
                detect(&table, &ALL).unwrap(),
                load_binary(&table, &["d", "b", "z"]).unwrap(),
                load_quantitative(&table, &ALL).unwrap(),
            );
            (loaded, table.scans_opened() - before, per_phenotype)
        };
        let (sequential, opens, one_at_a_time) = opened(1);
        assert_eq!(opens, 3 * 3, "each of three loads opens each shard once");
        let mut charges = vec![one_at_a_time];
        for shard_reads in [2, 3, 8] {
            let (loaded, opens, per_phenotype) = opened(shard_reads);
            assert_eq!(loaded, sequential, "{shard_reads}");
            assert_eq!(opens, 3 * 3, "{shard_reads}");
            charges.push(per_phenotype);
        }
        assert!(
            charges[0] < charges[1] && charges[1] < charges[2],
            "{charges:?}"
        );
        assert_eq!(charges[3], charges[2], "a load reads at most the 3 shards");
    }

    /// A table split by columns holds each phenotype in one shard, so
    /// concurrent reads do not raise what one phenotype costs a load.
    #[test]
    fn concurrent_reads_of_a_column_split_table_charge_one_shard() {
        const BINARY: [&str; 3] = ["d", "b", "z"];
        let temp = tempfile::tempdir().unwrap();
        let files: [LayoutFile; 2] = [(0, 7, &["bmi", "p"]), (0, 7, &BINARY)];
        write_layout(temp.path(), &logical_table(), &files, false);
        let charge = |shard_reads: usize| {
            let mut table = table(temp.path());
            table.shard_reads = shard_reads;
            table.load_bytes_per_phenotype().unwrap()
        };
        assert_eq!(charge(8), charge(1));
    }

    /// Files that read as 0/1 and as 1/2 alone are one column together: a
    /// binary load that no coding reads names both files.
    #[test]
    fn mixed_codings_name_their_files() {
        let temp = tempfile::tempdir().unwrap();
        write(
            temp.path(),
            "a.parquet",
            df!("eid" => ["S0", "S1", "S2"], "d" => [Some(0.0), Some(1.0), None]).unwrap(),
        );
        write(
            temp.path(),
            "b.parquet",
            df!("eid" => ["S3", "S4", "S5"], "d" => [1.0, 2.0, 2.0]).unwrap(),
        );
        let table = table(temp.path());
        let message = error_text(load_binary(&table, &["d"]));
        for part in [
            "no binary coding reads",
            "0/1 in",
            "a.parquet",
            "1/2 in",
            "b.parquet",
        ] {
            assert!(message.contains(part), "{message}");
        }
        assert_eq!(
            detect(&table, &["d"]).unwrap(),
            (Vec::new(), quantitative(&[("d", "0.0 1.0 - 1.0 2.0 2.0")]))
        );
    }

    /// A column a shard holds is returned under every rule even when no
    /// listed sample has a value; a column no shard holds is not.
    #[test]
    fn a_column_without_cohort_values_is_returned_all_missing() {
        let temp = tempfile::tempdir().unwrap();
        write(
            temp.path(),
            "a.parquet",
            df!(
                "eid" => ["S0", "X9"],
                "qn" => [None, Some(2.5)],
                "bn" => [None, Some(1.0)],
            )
            .unwrap(),
        );
        let table = table(temp.path());
        let requested = ["qn", "bn", "absent"];
        let none: &[u32] = &[];
        let all_missing: &[u32] = &[0, 1, 2, 3, 4, 5];
        assert_eq!(
            detect(&table, &requested).unwrap(),
            (
                binary(&[("bn", none, all_missing)]),
                quantitative(&[("qn", "- - - - - -")])
            )
        );
        assert_eq!(
            load_quantitative(&table, &requested).unwrap(),
            quantitative(&[("bn", "- - - - - -"), ("qn", "- - - - - -")])
        );
        assert_eq!(
            load_binary(&table, &["bn"]).unwrap(),
            binary(&[("bn", none, all_missing)])
        );
    }

    /// A remote object's footer length is read with a size request and a
    /// ranged read, and equals the local file's.
    #[test]
    fn a_remote_footer_is_measured_like_a_local_one() {
        let temp = tempfile::tempdir().unwrap();
        write_duplicates(temp.path());
        let local = temp.path().join("a.parquet");
        let backend = empiroar_storage::InMemoryStorageBackend::new();
        let uri = "gs://bucket/pheno/a.parquet";
        backend
            .write_file(uri, std::fs::read(&local).unwrap())
            .unwrap();
        assert_eq!(
            remote_footer_length(&backend, uri).unwrap(),
            footer_length(&local).unwrap()
        );
        backend
            .write_file("gs://bucket/pheno/short", vec![1, 2])
            .unwrap();
        assert!(remote_footer_length(&backend, "gs://bucket/pheno/short").is_err());
    }

    /// A parquet file without the sample-id column beside the shards is
    /// harmless until a load selects one of its columns.
    #[test]
    fn a_stray_file_without_sample_ids_fails_only_the_loads_that_select_it() {
        let temp = tempfile::tempdir().unwrap();
        write_lock(temp.path());
        write(
            temp.path(),
            "stray.parquet",
            df!("note" => [1.0, 2.0]).unwrap(),
        );
        let table = table(temp.path());
        assert!(table.load_bytes_per_phenotype().unwrap() > 0);
        assert_eq!(detect(&table, &["lock", "only_b"]).unwrap().0.len(), 1);
        assert_eq!(load_binary(&table, &["only_a"]).unwrap().len(), 1);
        assert!(detect(&table, &["note"]).is_err());
    }

    /// Without kept scans, a load opens each shard it reads once; with them,
    /// loads after the first open none.
    #[test]
    fn a_load_opens_each_shard_it_reads_once() {
        let temp = tempfile::tempdir().unwrap();
        write_duplicates(temp.path());
        let per_load =
            WidePhenotypeTable::open_with_kept_scan_budget(temp.path(), sample_ids(), "eid", 0)
                .unwrap();
        let both = ["bt_dup", "qt_dup"];
        detect(&per_load, &both).unwrap();
        assert_eq!(
            per_load.scans_opened(),
            4,
            "two footers read, then two per load"
        );
        load_quantitative(&per_load, &["qt_dup"]).unwrap();
        assert_eq!(per_load.scans_opened(), 6);

        let kept = table(temp.path());
        detect(&kept, &both).unwrap();
        load_binary(&kept, &["bt_dup"]).unwrap();
        assert_eq!(kept.scans_opened(), 2);
    }

    type Outputs = (Loaded, Vec<BinaryRow>, Vec<(String, String)>);

    /// Every rule's load: auto-detect over `all`, binary over `binary_ids`,
    /// quantitative over `quantitative_ids`.
    fn outputs(
        table: &WidePhenotypeTable,
        all: &[&str],
        binary_ids: &[&str],
        quantitative_ids: &[&str],
    ) -> Outputs {
        (
            detect(table, all).unwrap(),
            load_binary(table, binary_ids).unwrap(),
            load_quantitative(table, quantitative_ids).unwrap(),
        )
    }

    /// Loads return the same values whether no shard, only the first, or
    /// every shard keeps its scan. With a budget between one and two shards'
    /// estimates, shard a stays kept and only shard b is reopened per load.
    #[test]
    fn outputs_do_not_depend_on_which_scans_are_kept() {
        type Fixture = (
            fn(&Path),
            &'static [&'static str],
            &'static [&'static str],
            &'static [&'static str],
        );
        let fixtures: [Fixture; 2] = [
            (
                write_duplicates,
                &["bt_dup", "qt_dup"],
                &["bt_dup"],
                &["qt_dup"],
            ),
            (
                write_lock,
                &["lock", "only_a", "only_b"],
                &["lock"],
                &["lock", "only_a", "only_b"],
            ),
        ];
        for (write_fixture, all, binary_ids, quantitative_ids) in fixtures {
            let temp = tempfile::tempdir().unwrap();
            write_fixture(temp.path());
            let estimate = |name: &str| {
                footer_length(&temp.path().join(name)).unwrap() * KEPT_BYTES_PER_FOOTER_BYTE
            };
            let (shard_a, shard_b) = (estimate("a.parquet"), estimate("b.parquet"));

            let every = table(temp.path());
            let expected = outputs(&every, all, binary_ids, quantitative_ids);
            assert_eq!(every.kept_scan_bytes(), shard_a + shard_b);

            for (budget, kept, reopened_per_load) in
                [(0, 0, 2), (shard_a + shard_b / 2, shard_a, 1)]
            {
                let table = WidePhenotypeTable::open_with_kept_scan_budget(
                    temp.path(),
                    sample_ids(),
                    "eid",
                    budget,
                )
                .unwrap();
                assert_eq!(
                    outputs(&table, all, binary_ids, quantitative_ids),
                    expected,
                    "budget {budget}"
                );
                assert_eq!(table.kept_scan_bytes(), kept, "budget {budget}");
                let before = table.scans_opened();
                detect(&table, all).unwrap();
                assert_eq!(
                    table.scans_opened() - before,
                    reopened_per_load,
                    "budget {budget}"
                );
            }
        }
    }

    /// A pass holds a shard whose footer length is unknown, so two loads
    /// inside the pass open it once. Outside a pass each load opens it.
    #[test]
    fn a_pass_holds_a_shard_whose_footer_length_is_unknown() {
        for (shard_reads, footers_at_once) in [(1, 1), (8, 2)] {
            let temp = tempfile::tempdir().unwrap();
            write_duplicates(temp.path());
            let mut table =
                WidePhenotypeTable::open_with_kept_scan_budget(temp.path(), sample_ids(), "eid", 0)
                    .unwrap();
            table.shard_reads = shard_reads;
            assert!(
                table
                    .shards()
                    .unwrap()
                    .iter()
                    .all(|shard| matches!(shard.footprint, ScanFootprint::Measured(_))),
                "the fixture's local footers are measurable"
            );
            // A footer that cannot be read has no length. The budget of
            // zero already keeps no scan.
            forget_footer_lengths(&mut table);
            assert_eq!(
                table.transient_scan_bytes().unwrap(),
                UNKNOWN_SCAN_BYTES * footers_at_once,
                "a load parses {footers_at_once} footer(s) at once"
            );

            let both = ["bt_dup", "qt_dup"];
            let before = table.scans_opened();
            table.hold_scans_during(DEFAULT_PASS_SCAN_BUDGET, || {
                detect(&table, &both).unwrap();
                load_quantitative(&table, &["qt_dup"]).unwrap();
            });
            assert_eq!(
                table.scans_opened() - before,
                2,
                "{shard_reads}: one open per shard for the whole pass"
            );
            detect(&table, &both).unwrap();
            assert_eq!(
                table.scans_opened() - before,
                4,
                "{shard_reads}: a load outside the pass opens both shards again"
            );
        }
    }

    fn forget_footer_lengths(table: &mut WidePhenotypeTable) {
        table.shards().unwrap();
        for shard in table.shards.get_mut().unwrap().iter_mut() {
            shard.footprint = ScanFootprint::Unknown;
        }
    }

    /// A delimited table has no footer: it adds no chunk overhead, and a
    /// pass does not hold its scan because each collect re-reads the file.
    #[test]
    fn a_delimited_table_charges_no_footer_and_is_not_held() {
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("pheno.tsv");
        std::fs::write(&file, "eid\tqt\nS0\t0.5\nS1\t1.5\nS2\t2.5\n").unwrap();
        let table = WidePhenotypeTable::open(&file, sample_ids(), "eid").unwrap();
        assert_eq!(table.transient_scan_bytes().unwrap(), 0);

        let before = table.scans_opened();
        table.hold_scans_during(DEFAULT_PASS_SCAN_BUDGET, || {
            load_quantitative(&table, &["qt"]).unwrap();
            load_quantitative(&table, &["qt"]).unwrap();
        });
        assert_eq!(table.scans_opened() - before, 2, "one open per load");
        assert!(table.pass_scan_footers().unwrap().is_empty());
    }

    /// A pass budget below the footers of the shards that keep no scan
    /// holds only the shards that fit, in file order; the rest reopen per
    /// load. The loads return the same values under every budget.
    #[test]
    fn a_pass_budget_below_the_demand_holds_fewer_scans() {
        let temp = tempfile::tempdir().unwrap();
        write_duplicates(temp.path());
        let both = ["bt_dup", "qt_dup"];
        let shard_a =
            footer_length(&temp.path().join("a.parquet")).unwrap() * KEPT_BYTES_PER_FOOTER_BYTE;
        let pass = |budget: usize| {
            let table =
                WidePhenotypeTable::open_with_kept_scan_budget(temp.path(), sample_ids(), "eid", 0)
                    .unwrap();
            let demand: usize = table.pass_scan_footers().unwrap().iter().sum();
            let before = table.scans_opened();
            let loads = table.hold_scans_during(budget, || {
                (0..3)
                    .map(|_| outputs(&table, &both, &["bt_dup"], &["qt_dup"]))
                    .collect::<Vec<_>>()
            });
            (demand, table.scans_opened() - before, loads)
        };
        let (demand, every_held, expected) = pass(DEFAULT_PASS_SCAN_BUDGET);
        assert!(demand > shard_a, "two shards keep no scan");
        assert_eq!(every_held, 2, "each shard opened once for the pass");
        let (_, one_held, loads) = pass(shard_a);
        assert_eq!(loads, expected);
        assert_eq!(one_held, 1 + 9, "shard b reopens on each of nine loads");
        let (_, none_held, loads) = pass(0);
        assert_eq!(loads, expected);
        assert_eq!(none_held, 2 * 9);
    }

    /// A shard whose row count changes after its sample ids were read is
    /// refused rather than misaligned.
    #[test]
    fn a_shard_that_changes_while_open_is_an_error() {
        let temp = tempfile::tempdir().unwrap();
        write_duplicates(temp.path());
        let table =
            WidePhenotypeTable::open_with_kept_scan_budget(temp.path(), sample_ids(), "eid", 0)
                .unwrap();
        detect(&table, &["qt_dup"]).unwrap();
        write(
            temp.path(),
            "b.parquet",
            df!(
                "eid" => ["S2", "S3", "S1", "S4"],
                "bt_dup" => [1.0, 0.0, 0.0, 1.0],
                "qt_dup" => [4.5, 5.5, 6.5, 7.5],
            )
            .unwrap(),
        );
        let error = detect(&table, &["qt_dup"]).unwrap_err();
        assert!(error.to_string().contains("changed while open"), "{error}");
    }
}
