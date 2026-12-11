//! Column-block streaming for the pheno-assoc engine.
//!
//! The engine never holds all predictor or all response columns in memory at
//! once. Instead it pulls typed, normalized column blocks from a
//! [`ColumnBlockStream`], bounded by `block_size`. This module owns the
//! streaming policy (name resolution, chunking, per-block projection load,
//! typing/normalization, and the append-skip-existing prune) so the runner
//! stays orchestration only.
//!
//! Two concerns are separated behind traits so the runner depends on
//! abstractions, not the concrete parquet repositories:
//!
//! - [`ColumnBlockStream`] yields blocks of a single column axis.
//! - [`ColumnBlockSource`] is the underlying per-block loader (parquet in
//!   production, an in-memory fake in tests).

use std::collections::HashSet;
use std::error::Error;
use std::sync::mpsc::{sync_channel, RecvTimeoutError};
use std::time::Duration;

use empiroar_core::phenotype::PhenotypeBitmap;
use empiroar_repos::phenotype_repo::{
    ParquetWidePhenotypeRepo, PhenotypeLoadResult, PhenotypeRepository,
};
use empiroar_storage::partition_columns;
use ndarray::Array1;

use crate::pheno_assoc::profiling::{PhenoAssocProfiler, ProfileAxis};
use crate::pheno_common::{AlignedColumn, ColumnKind};

/// One loaded column on either axis: its id, detected type, and the values
/// aligned (and conditionally z-scored) to master sample order.
///
/// Both axes are auto-typed and loaded identically, so predictors and responses
/// share this type rather than each carrying a near-duplicate struct. The
/// response axis projects [`ColumnKind`] to a regression model via
/// [`crate::pheno_assoc::model::ModelKind::for_response`]; the predictor axis
/// uses the kind only to decide case/control counting.
pub(crate) struct TypedColumn {
    pub id: String,
    pub kind: ColumnKind,
    pub column: AlignedColumn,
}

/// Loads a block of columns (by name) into typed, normalized columns.
///
/// This is the single seam that touches parquet. Production uses the wide
/// phenotype repository; tests inject an in-memory source. Loaders read only
/// the requested columns off disk (projection pushdown), so a per-block call
/// costs one projected scan, not a full-file read.
pub(crate) trait ColumnBlockSource<T> {
    fn load(&self, names: &[String]) -> Result<Vec<T>, Box<dyn Error>>;
}

/// Yields typed column blocks of a single axis, bounded by `block_size`.
///
/// Holds only the column names plus one block's worth of loaded data at a time.
/// [`ColumnBlockStream::for_each_block_prefetched`] is the sole driver; it can
/// be replayed (the inner axis is re-read once per outer block), so the stream
/// carries no mutable cursor state.
pub(crate) struct ColumnBlockStream<'p, T, S: ColumnBlockSource<T>> {
    names: Vec<String>,
    block_size: usize,
    source: S,
    /// Which axis this stream feeds, and where to credit its IO cost. Carried
    /// here rather than passed per call so the prefetch closure can reach it.
    axis: ProfileAxis,
    profiler: &'p PhenoAssocProfiler,
    _marker: std::marker::PhantomData<T>,
}

impl<'p, T, S: ColumnBlockSource<T>> ColumnBlockStream<'p, T, S> {
    /// Build a stream over `names`, loading `block_size` columns per block.
    pub fn new(
        names: Vec<String>,
        block_size: usize,
        source: S,
        axis: ProfileAxis,
        profiler: &'p PhenoAssocProfiler,
    ) -> Self {
        Self {
            names,
            block_size: block_size.max(1),
            source,
            axis,
            profiler,
            _marker: std::marker::PhantomData,
        }
    }

    /// Drive the stream to completion, invoking `f` with each loaded block while
    /// the next block loads on a dedicated OS helper thread. This overlaps block
    /// IO with the caller's (rayon-parallel) fit work so the compute pool does
    /// not idle at block-load barriers. The IO runs on a plain `std::thread`
    /// rather than a rayon worker, leaving the whole pool free for `f`.
    ///
    /// Replayable: each call restarts from the first block. `f` short-circuits
    /// on the first error.
    pub fn for_each_block_prefetched<F>(&self, f: F) -> Result<(), Box<dyn Error>>
    where
        T: Send,
        S: Sync,
        F: FnMut(Vec<T>) -> Result<(), Box<dyn Error>>,
    {
        self.for_each_block_prefetched_until(f, empiroar_core::cancel::is_cancelled)
    }

    fn for_each_block_prefetched_until<F, C>(
        &self,
        mut f: F,
        is_cancelled: C,
    ) -> Result<(), Box<dyn Error>>
    where
        T: Send,
        S: Sync,
        F: FnMut(Vec<T>) -> Result<(), Box<dyn Error>>,
        C: Fn() -> bool + Sync,
    {
        // Map the underlying source error into a Send-safe string so it can
        // cross the helper-thread boundary; the runner only needs the message.
        //
        // Load time is credited here, on whichever thread does the work: the
        // first block loads on the caller, every later block on the prefetch
        // helper. Helper-thread load therefore *overlaps* the fit and is not
        // subtractable from `fit_seconds`; the separately-recorded stall below is
        // the part that actually cost wall clock.
        fn load_send<T, S: ColumnBlockSource<T>>(
            source: &S,
            names: &[String],
            axis: ProfileAxis,
            profiler: &PhenoAssocProfiler,
        ) -> Result<Vec<T>, String> {
            let guard = PhenoAssocProfiler::start();
            let loaded = source.load(names).map_err(|e| e.to_string());
            profiler.record_block_load(axis, guard, names.len());
            loaded
        }

        let names = &self.names;
        let block_size = self.block_size;
        let source = &self.source;
        let axis = self.axis;
        let profiler = self.profiler;

        let take_bounds = |cursor: usize| -> Option<(usize, usize)> {
            if cursor >= names.len() {
                None
            } else {
                Some((cursor, (cursor + block_size).min(names.len())))
            }
        };

        let Some((lo, hi)) = take_bounds(0) else {
            return Ok(());
        };
        empiroar_core::cancel::check_cancelled()?;
        let mut current = load_send(source, &names[lo..hi], axis, profiler).map_err(to_boxed)?;
        empiroar_core::cancel::check_cancelled()?;
        let mut cursor = hi;

        std::thread::scope(|scope| -> Result<(), Box<dyn Error>> {
            loop {
                empiroar_core::cancel::check_cancelled()?;
                // Prefetch the next block on a helper thread while `f` runs.
                let prefetched = take_bounds(cursor).map(|(nlo, nhi)| {
                    cursor = nhi;
                    let (tx, rx) = sync_channel(1);
                    let is_cancelled = &is_cancelled;
                    let handle = scope.spawn(move || {
                        if is_cancelled() {
                            return;
                        }
                        let loaded = load_send(source, &names[nlo..nhi], axis, profiler);
                        if !is_cancelled() {
                            let _ = tx.send(loaded);
                        }
                    });
                    (rx, handle)
                });

                if let Err(error) = f(current) {
                    if let Some((rx, handle)) = prefetched {
                        drop(rx);
                        handle
                            .join()
                            .map_err(|_| to_boxed("prefetch thread panicked".to_string()))?;
                    }
                    return Err(error);
                }
                if is_cancelled() {
                    if let Some((rx, handle)) = prefetched {
                        drop(rx);
                        handle
                            .join()
                            .map_err(|_| to_boxed("prefetch thread panicked".to_string()))?;
                    }
                    return Err(Box::new(empiroar_core::cancel::Cancelled));
                }

                match prefetched {
                    Some((rx, handle)) => {
                        // The one place block IO can cost wall clock: the fit is
                        // done and the next block is not ready, so the whole
                        // rayon pool is idle. Nonzero stall means IO, not fitting,
                        // is the constraint on this axis.
                        let stall = PhenoAssocProfiler::start();
                        let loaded = loop {
                            if is_cancelled() {
                                drop(rx);
                                handle.join().map_err(|_| {
                                    to_boxed("prefetch thread panicked".to_string())
                                })?;
                                return Err(Box::new(empiroar_core::cancel::Cancelled));
                            }
                            match rx.recv_timeout(Duration::from_millis(10)) {
                                Ok(loaded) => break loaded,
                                Err(RecvTimeoutError::Timeout) => {}
                                Err(RecvTimeoutError::Disconnected) => {
                                    handle.join().map_err(|_| {
                                        to_boxed("prefetch thread panicked".to_string())
                                    })?;
                                    empiroar_core::cancel::check_cancelled()?;
                                    return Err(to_boxed(
                                        "prefetch thread disconnected".to_string(),
                                    ));
                                }
                            }
                        };
                        handle
                            .join()
                            .map_err(|_| to_boxed("prefetch thread panicked".to_string()))?;
                        profiler.record_block_stall(axis, stall);
                        current = loaded.map_err(to_boxed)?;
                    }
                    None => return Ok(()),
                }
            }
        })
    }
}

/// Box a message as a `Send + Sync` error for the runner.
fn to_boxed(msg: String) -> Box<dyn Error> {
    msg.into()
}

/// Which column axis a [`TypedColumnSource`] loads. Used only for error
/// messages, so a missing column names the axis it was requested on.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Axis {
    Predictor,
    Response,
}

impl Axis {
    const fn label(self) -> &'static str {
        match self {
            Axis::Predictor => "predictor",
            Axis::Response => "response",
        }
    }
}

/// Parquet-backed typed column source shared by both axes: a single-pass
/// binary/quantitative detection load, z-scoring only the quantitative columns
/// when configured.
///
/// Both axes go through the same auto-typing load so a binary predictor is
/// recognized as binary rather than silently treated as continuous (the two
/// axes could diverge here, with the predictor axis forcing a
/// quantitative load).
pub(crate) struct TypedColumnSource<'a> {
    repo: &'a ParquetWidePhenotypeRepo,
    axis: Axis,
    n_master: usize,
    normalize: bool,
}

impl<'a> TypedColumnSource<'a> {
    pub fn new(
        repo: &'a ParquetWidePhenotypeRepo,
        axis: Axis,
        n_master: usize,
        normalize: bool,
    ) -> Self {
        Self {
            repo,
            axis,
            n_master,
            normalize,
        }
    }
}

impl ColumnBlockSource<TypedColumn> for TypedColumnSource<'_> {
    fn load(&self, names: &[String]) -> Result<Vec<TypedColumn>, Box<dyn Error>> {
        let mut load = self.repo.detect_and_load_phenotypes(names)?;
        let unobserved = load.take_unobserved(self.repo.get_original_sample_ids().len());
        if !unobserved.is_empty() {
            return Err(format!(
                "{} columns have no value for any sample: {}",
                self.axis.label(),
                unobserved.join(", ")
            )
            .into());
        }
        let out = build_typed_columns(&load, self.n_master, self.normalize);
        // Fail loudly rather than silently dropping requested columns: a missing
        // column would otherwise leave `n_predictors`/`n_responses` and
        // `rows_written` disagreeing with the requested selection with no error.
        ensure_all_loaded(self.axis, names, out.iter().map(|c| c.id.as_str()))?;
        Ok(out)
    }
}

/// Error if any requested column name is absent from the loaded set.
fn ensure_all_loaded<'a>(
    axis: Axis,
    requested: &[String],
    loaded: impl Iterator<Item = &'a str>,
) -> Result<(), Box<dyn Error>> {
    let present: HashSet<&str> = loaded.collect();
    let missing: Vec<&str> = requested
        .iter()
        .map(String::as_str)
        .filter(|name| !present.contains(name))
        .collect();
    if missing.is_empty() {
        Ok(())
    } else {
        Err(format!(
            "{} columns not found in input: {}",
            axis.label(),
            missing.join(", ")
        )
        .into())
    }
}

/// Build typed columns from a single-pass load. Binary columns are never
/// normalized (z-scoring a 0/1 indicator would destroy the case/control reading
/// and rescale its coefficient off the interpretable per-case units); QT
/// columns are z-scored when configured. Ordering is stabilized by id so output
/// is deterministic within a block.
fn build_typed_columns(
    load: &PhenotypeLoadResult,
    n_master: usize,
    normalize: bool,
) -> Vec<TypedColumn> {
    let mut columns =
        Vec::with_capacity(load.binary_phenotypes.len() + load.quantitative_phenotypes.len());

    for bitmap in &load.binary_phenotypes {
        columns.push(TypedColumn {
            id: bitmap.id.clone(),
            kind: ColumnKind::Binary,
            column: bitmap_to_aligned_column(bitmap, n_master),
        });
    }

    for (id, (values, missing)) in &load.quantitative_phenotypes {
        columns.push(TypedColumn {
            id: id.clone(),
            kind: ColumnKind::Quantitative,
            column: AlignedColumn::from_raw(values.clone(), missing.clone(), normalize),
        });
    }

    columns.sort_by(|a, b| a.id.cmp(&b.id));
    columns
}

/// Densify a case/missing bitmap pair into a 0/1 [`AlignedColumn`] over master
/// sample order. Never normalized (see [`build_typed_columns`]).
fn bitmap_to_aligned_column(bitmap: &PhenotypeBitmap, n_master: usize) -> AlignedColumn {
    let mut values = Array1::<f64>::zeros(n_master);
    let mut missing = vec![false; n_master];
    for i in 0..n_master {
        let idx = i as u32;
        if bitmap.missing.contains(idx) {
            missing[i] = true;
        } else if bitmap.cases.contains(idx) {
            values[i] = 1.0;
        }
    }
    AlignedColumn::from_raw(values, missing, false)
}

/// Append-skip-existing prune over response names.
///
/// The pheno-assoc partition key is exactly `(sample_set_id, response_id)` and
/// `sample_set_id` is fixed for a run, so a response whose partition already
/// exists can be dropped from the name list before any data is read or fit.
/// This owns that decision (Tell-Don't-Ask): the runner tells it which response
/// names it intends to fit and gets back only the not-yet-written ones.
pub(crate) struct SkipExistingFilter {
    existing_partition_keys: HashSet<String>,
}

impl SkipExistingFilter {
    pub fn new(existing_partition_keys: HashSet<String>) -> Self {
        Self {
            existing_partition_keys,
        }
    }

    /// Report whether the `(sample_set_id, response_id)` partition is already on
    /// disk. The key format must byte-for-byte match the relative Hive path the
    /// on-disk scanner emits, or the filter silently stops matching and a resume
    /// run duplicates every partition.
    pub fn partition_exists(&self, sample_set_id: &str, response_id: &str) -> bool {
        let key = format!(
            "{}={}/{}={}",
            partition_columns::SAMPLE_SET_ID,
            sample_set_id,
            partition_columns::RESPONSE_ID,
            response_id
        );
        self.existing_partition_keys.contains(&key)
    }

    /// Retain only response names whose partition is not already present.
    pub fn retain_unwritten(&self, sample_set_id: &str, names: Vec<String>) -> Vec<String> {
        names
            .into_iter()
            .filter(|name| !self.partition_exists(sample_set_id, name))
            .collect()
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    use croaring::Bitmap;
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Barrier};
    use std::time::{Duration, Instant};

    /// In-memory source that returns pre-built columns keyed by name, letting us
    /// exercise chunking/ordering without parquet.
    struct FakeColumnSource {
        columns: std::collections::HashMap<String, AlignedColumn>,
    }

    impl ColumnBlockSource<TypedColumn> for FakeColumnSource {
        fn load(&self, names: &[String]) -> Result<Vec<TypedColumn>, Box<dyn Error>> {
            Ok(names
                .iter()
                .filter_map(|name| {
                    self.columns.get(name).map(|c| TypedColumn {
                        id: name.clone(),
                        kind: ColumnKind::Quantitative,
                        column: c.clone(),
                    })
                })
                .collect())
        }
    }

    fn col(vals: &[f64]) -> AlignedColumn {
        AlignedColumn::from_raw(Array1::from(vals.to_vec()), vec![false; vals.len()], false)
    }

    fn source_of(names: &[&str]) -> FakeColumnSource {
        FakeColumnSource {
            columns: names
                .iter()
                .map(|n| (n.to_string(), col(&[1.0, 2.0, 3.0])))
                .collect(),
        }
    }

    /// Drain a stream, collecting per-block sizes and the flattened id order.
    fn drain<S: ColumnBlockSource<TypedColumn> + Sync>(
        stream: &ColumnBlockStream<TypedColumn, S>,
    ) -> (Vec<usize>, Vec<String>) {
        let mut block_sizes = Vec::new();
        let mut ids = Vec::new();
        stream
            .for_each_block_prefetched(|block| {
                block_sizes.push(block.len());
                ids.extend(block.into_iter().map(|c| c.id));
                Ok(())
            })
            .expect("stream drains");
        (block_sizes, ids)
    }

    #[test]
    fn stream_chunks_by_block_size_and_preserves_order() {
        let names: Vec<String> = ["a", "b", "c", "d", "e"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let profiler = PhenoAssocProfiler::new();
        let stream = ColumnBlockStream::new(
            names,
            2,
            source_of(&["a", "b", "c", "d", "e"]),
            ProfileAxis::Predictor,
            &profiler,
        );

        let (block_sizes, ids) = drain(&stream);
        assert_eq!(
            block_sizes,
            vec![2, 2, 1],
            "5 names at block_size 2 -> 2+2+1"
        );
        assert_eq!(ids, vec!["a", "b", "c", "d", "e"], "order preserved");
    }

    #[test]
    fn stream_is_replayable() {
        let names: Vec<String> = ["a", "b", "c"].iter().map(|s| s.to_string()).collect();
        let profiler = PhenoAssocProfiler::new();
        let stream = ColumnBlockStream::new(
            names,
            2,
            source_of(&["a", "b", "c"]),
            ProfileAxis::Predictor,
            &profiler,
        );

        let (_, first) = drain(&stream);
        let (_, second) = drain(&stream);
        assert_eq!(first, second, "replay yields identical blocks");
        assert_eq!(first, vec!["a", "b", "c"]);
    }

    #[test]
    fn stream_block_size_one_yields_singletons() {
        let names: Vec<String> = ["a", "b"].iter().map(|s| s.to_string()).collect();
        let profiler = PhenoAssocProfiler::new();
        let stream = ColumnBlockStream::new(
            names,
            1,
            source_of(&["a", "b"]),
            ProfileAxis::Response,
            &profiler,
        );
        let (block_sizes, ids) = drain(&stream);
        assert_eq!(block_sizes, vec![1, 1]);
        assert_eq!(ids, vec!["a", "b"]);
    }

    #[test]
    fn stream_empty_names_yields_nothing() {
        let profiler = PhenoAssocProfiler::new();
        let stream = ColumnBlockStream::new(
            Vec::new(),
            4,
            source_of(&[]),
            ProfileAxis::Predictor,
            &profiler,
        );
        let (block_sizes, ids) = drain(&stream);
        assert!(block_sizes.is_empty());
        assert!(ids.is_empty());
    }

    #[test]
    fn skip_filter_retains_only_unwritten_responses() {
        let filter = SkipExistingFilter::new(
            [
                "sample_set_id=EUR/response_id=qt",
                "sample_set_id=EUR/response_id=bt",
            ]
            .iter()
            .map(|s| s.to_string())
            .collect(),
        );
        let names = ["qt", "bt", "new1", "new2"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let kept = filter.retain_unwritten("EUR", names);
        assert_eq!(
            kept,
            vec!["new1", "new2"],
            "written responses pruned pre-read"
        );
    }

    #[test]
    fn skip_filter_does_not_prefix_match_or_cross_sample_set() {
        let filter = SkipExistingFilter::new(
            ["sample_set_id=EUR/response_id=qt"]
                .iter()
                .map(|s| s.to_string())
                .collect(),
        );
        assert!(filter.partition_exists("EUR", "qt"));
        assert!(!filter.partition_exists("EUR", "qt2"), "no prefix match");
        assert!(!filter.partition_exists("AFR", "qt"), "sample set scoped");
    }

    #[test]
    fn ensure_all_loaded_passes_when_every_name_present() {
        let requested = vec!["a".to_string(), "b".to_string()];
        ensure_all_loaded(Axis::Predictor, &requested, ["a", "b"].into_iter())
            .expect("all names present");
    }

    /// A requested column that the input holds but no sample has a value
    /// for is refused by name, under either axis; the observed columns load.
    #[test]
    fn a_column_with_no_value_for_any_sample_is_refused_by_name() {
        use polars::prelude::*;
        let temp = tempfile::tempdir().unwrap();
        let path = temp.path().join("pheno.parquet");
        let mut frame = df!(
            "eid" => ["s1", "s2", "s3"],
            "qt" => [Some(1.5), None, Some(2.5)],
            "empty" => [None::<f64>, None, None],
        )
        .unwrap();
        ParquetWriter::new(std::fs::File::create(&path).unwrap())
            .finish(&mut frame)
            .unwrap();
        let ids: Vec<String> = ["s1", "s2", "s3"].map(String::from).to_vec();
        let repo = ParquetWidePhenotypeRepo::new(&path, ids, Some("eid".to_string()));
        for axis in [Axis::Predictor, Axis::Response] {
            let source = TypedColumnSource::new(&repo, axis, 3, false);
            assert_eq!(source.load(&["qt".to_string()]).unwrap().len(), 1);
            let Err(error) = source.load(&["qt".to_string(), "empty".to_string()]) else {
                panic!("an empty {} column is refused", axis.label());
            };
            let message = error.to_string();
            assert!(message.contains(axis.label()), "{message}");
            assert!(
                message.contains("no value for any sample: empty"),
                "{message}"
            );
        }
    }

    #[test]
    fn ensure_all_loaded_errors_and_lists_missing_names() {
        let requested = vec!["a".to_string(), "b".to_string(), "c".to_string()];
        let err = ensure_all_loaded(Axis::Response, &requested, ["a"].into_iter())
            .expect_err("missing names must error");
        let msg = err.to_string();
        assert!(msg.contains("response"), "names the axis: {msg}");
        assert!(
            msg.contains('b') && msg.contains('c'),
            "lists missing: {msg}"
        );
    }

    /// A binary column arrives as a case/missing bitmap pair; densifying it must
    /// yield 0/1 values with the missing mask carried over and, critically, no
    /// z-scoring (a normalized 0/1 indicator would lose its case/control
    /// reading). This is the shared helper both axes now use.
    #[test]
    fn bitmap_densifies_to_unnormalized_zero_one_with_missing_mask() {
        let mut cases = Bitmap::new();
        cases.add(0);
        cases.add(3);
        let mut missing = Bitmap::new();
        missing.add(2);
        let bitmap = PhenotypeBitmap {
            id: "bt".to_string(),
            cases,
            missing,
        };

        let col = bitmap_to_aligned_column(&bitmap, 4);
        assert!(!col.normalized, "binary columns are never z-scored");
        assert_eq!(col.values.to_vec(), vec![1.0, 0.0, 0.0, 1.0]);
        assert_eq!(col.missing, vec![false, false, true, false]);
    }

    /// Both axes share one typed load, so a mixed block must come back with
    /// per-column kinds: binary columns unnormalized even under `normalize`,
    /// quantitative columns z-scored.
    #[test]
    fn typed_columns_normalize_quantitative_only() {
        let mut cases = Bitmap::new();
        cases.add(1);
        let load = PhenotypeLoadResult {
            trait_types: std::collections::HashMap::new(),
            binary_phenotypes: vec![PhenotypeBitmap {
                id: "bt".to_string(),
                cases,
                missing: Bitmap::new(),
            }],
            quantitative_phenotypes: [(
                "qt".to_string(),
                (Array1::from(vec![1.0, 2.0, 3.0]), vec![false; 3]),
            )]
            .into_iter()
            .collect(),
        };

        let columns = build_typed_columns(&load, 3, true);
        assert_eq!(
            columns.iter().map(|c| c.id.as_str()).collect::<Vec<_>>(),
            vec!["bt", "qt"],
            "ordering is stabilized by id"
        );
        let bt = &columns[0];
        assert_eq!(bt.kind, ColumnKind::Binary);
        assert!(!bt.column.normalized);
        let qt = &columns[1];
        assert_eq!(qt.kind, ColumnKind::Quantitative);
        assert!(qt.column.normalized, "QT is z-scored when configured");
    }

    struct SlowSecondLoadSource {
        calls: Arc<AtomicUsize>,
    }

    impl ColumnBlockSource<TypedColumn> for SlowSecondLoadSource {
        fn load(&self, names: &[String]) -> Result<Vec<TypedColumn>, Box<dyn Error>> {
            let call = self.calls.fetch_add(1, Ordering::Relaxed);
            if call == 1 {
                std::thread::sleep(Duration::from_millis(100));
            }
            Ok(names
                .iter()
                .map(|name| TypedColumn {
                    id: name.clone(),
                    kind: ColumnKind::Quantitative,
                    column: col(&[1.0, 2.0, 3.0]),
                })
                .collect())
        }
    }

    #[test]
    fn cancellation_joins_only_the_current_prefetch_load() {
        let profiler = PhenoAssocProfiler::new();
        let calls = Arc::new(AtomicUsize::new(0));
        let cancelled = Arc::new(AtomicBool::new(false));
        let stream = ColumnBlockStream::new(
            ["a", "b", "c"].into_iter().map(str::to_string).collect(),
            1,
            SlowSecondLoadSource {
                calls: Arc::clone(&calls),
            },
            ProfileAxis::Predictor,
            &profiler,
        );
        let cancellation = Arc::clone(&cancelled);
        let started = Instant::now();

        let error = stream
            .for_each_block_prefetched_until(
                |_| {
                    while calls.load(Ordering::Relaxed) < 2 {
                        std::thread::yield_now();
                    }
                    cancelled.store(true, Ordering::Relaxed);
                    Ok(())
                },
                || cancellation.load(Ordering::Relaxed),
            )
            .expect_err("cancelled stream must fail");

        assert!(empiroar_core::cancel::is_cancelled_message(
            &error.to_string()
        ));
        assert!(
            started.elapsed() >= Duration::from_millis(75),
            "shutdown must join the current uninterruptible load"
        );
        assert_eq!(calls.load(Ordering::Relaxed), 2, "no third load starts");
    }

    struct ErrorOnSecondLoadSource;

    impl ColumnBlockSource<TypedColumn> for ErrorOnSecondLoadSource {
        fn load(&self, names: &[String]) -> Result<Vec<TypedColumn>, Box<dyn Error>> {
            if names == ["b"] {
                Err("ordinary producer failure".into())
            } else {
                Ok(names
                    .iter()
                    .map(|name| TypedColumn {
                        id: name.clone(),
                        kind: ColumnKind::Quantitative,
                        column: col(&[1.0, 2.0, 3.0]),
                    })
                    .collect())
            }
        }
    }

    #[test]
    fn prefetched_producer_error_is_preserved() {
        let profiler = PhenoAssocProfiler::new();
        let stream = ColumnBlockStream::new(
            ["a", "b"].into_iter().map(str::to_string).collect(),
            1,
            ErrorOnSecondLoadSource,
            ProfileAxis::Response,
            &profiler,
        );

        let error = stream
            .for_each_block_prefetched(|_| Ok(()))
            .expect_err("second load must fail");

        assert_eq!(error.to_string(), "ordinary producer failure");
    }

    #[test]
    fn cancellation_during_final_callback_cannot_report_success() {
        let profiler = PhenoAssocProfiler::new();
        let stream = ColumnBlockStream::new(
            vec!["a".to_string()],
            1,
            source_of(&["a"]),
            ProfileAxis::Predictor,
            &profiler,
        );
        let cancelled = Arc::new(AtomicBool::new(false));
        let callback_entered = Arc::new(Barrier::new(2));
        let release_callback = Arc::new(Barrier::new(2));
        let requester = {
            let cancelled = Arc::clone(&cancelled);
            let entered = Arc::clone(&callback_entered);
            let release = Arc::clone(&release_callback);
            std::thread::spawn(move || {
                entered.wait();
                cancelled.store(true, Ordering::Relaxed);
                release.wait();
            })
        };
        let cancellation = Arc::clone(&cancelled);

        let error = stream
            .for_each_block_prefetched_until(
                |_| {
                    callback_entered.wait();
                    release_callback.wait();
                    Ok(())
                },
                || cancellation.load(Ordering::Relaxed),
            )
            .expect_err("final callback cancellation must fail the stream");

        requester.join().unwrap();
        assert!(empiroar_core::cancel::is_cancelled_message(
            &error.to_string()
        ));
    }
}
