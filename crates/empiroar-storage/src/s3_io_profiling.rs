//! Request-level accounting for object-store reads.
//!
//! Bytes transferred and request counts were not measured anywhere in this
//! workspace, so "this change downloads less" was unfalsifiable. This module
//! makes it a number, and it lives here because this crate is the single owner of
//! object-store construction: every `Arc<dyn ObjectStore>` in the workspace comes
//! from [`build_object_store`](crate::build_object_store), and every LIST and HEAD
//! the read path issues comes from [`ObjectStoreBackend`](crate::ObjectStoreBackend).
//! Instrumenting a crate above this one could see GETs but never a LIST.
//!
//! # What is recorded
//!
//! Per named phase (see [`phases`]):
//!
//! - **bytes fetched**, split by request shape;
//! - **GET count**, split into **range** GETs and **whole-object** GETs. This
//!   split is the load-bearing metric: it distinguishes a row-group-pruned read
//!   from a download-the-file read, and a phase whose whole-object count is
//!   non-zero is fetching bytes it will not decode;
//! - **LIST count** and the **number of objects those LISTs returned**. The call
//!   count alone cannot see a prefix being narrowed -- a root scan and a
//!   partition-scoped scan are both one call -- while the object count is
//!   proportional to the pages the store actually served;
//! - **HEAD count**, which transfers no object bytes and so is kept out of the
//!   byte totals.
//!
//! # Feature gating
//!
//! When `s3-io-profiling` is **disabled** (the default) [`S3IoProfiler`] is a
//! zero-sized type whose methods are `#[inline(always)]` no-ops and whose
//! [`S3IoProfiler::observe`] returns the store it was handed, unchanged. Call
//! sites therefore need no `cfg` gates and optimised builds carry neither runtime
//! cost nor extra symbols. Mirrors the established shape of
//! `empiroar_variant_ops::variant_qc_timing` and
//! `empiroar_pheno_analysis::pheno_assoc::profiling`.
//!
//! When **enabled**, counters accumulate into a process-wide table and
//! [`S3IoProfiler::report`] emits a per-phase summary via `log::info!`.
//!
//! # Why the counters are process-wide
//!
//! The instrumented functions are associated functions reached from rayon workers
//! and from the shared object-store runtimes, with no analysis-scoped object to
//! hang state off. Threading a profiler handle through them would change several
//! internal signatures for a temporary diagnostic. Object-store I/O is a
//! process-level resource anyway, so [`S3IoProfiler::global`] is the natural
//! owner; [`S3IoProfiler::new`] still yields an isolated instance, which is what
//! the tests use.
//!
//! Unlike the pheno-assoc per-pair profiler, contention is not a design
//! constraint here: every recorded request is a network round trip costing
//! milliseconds, so a `Mutex<BTreeMap>` behind it is unmeasurable. The one
//! exception is per-object LIST accounting, which locks once per returned key; a
//! root scan returning 100k keys therefore pays ~100k uncontended lock pairs,
//! which is still far below the cost of the LIST pages themselves and is only
//! ever paid in a profiling build.
//!
//! # What these counters do not see
//!
//! Failed requests are not counted, and neither are the retries `object_store`
//! performs inside its own HTTP client, which sit below the decorator. Writes
//! (PUT, multipart, delete, copy) are not counted at all: this instrument exists
//! for the read path. What is measured is the requests this workspace asks for and
//! the bytes they are served -- which is the quantity the read path controls.
//!
//! # Usage at call sites
//!
//! ```ignore
//! // Attribute every request an object store serves to one phase.
//! let store = S3IoProfiler::global().observe(Arc::clone(store), phases::PLAN_BLOCKS_FOOTER);
//! let reader = ParquetObjectReader::new(store, path);
//! // ... or record a request whose byte count is already known.
//! S3IoProfiler::global().record_whole_object_get(phases::GENOTYPE_WHOLE_FILE, bytes.len() as u64);
//! ```
//!
//! This module is intended to be deleted once the read-path work it measures has
//! landed and the numbers are settled.

/// Registry of every phase name recorded in this workspace.
///
/// Kept in one place -- even for phases recorded by crates above this one -- so a
/// report's rows and the call sites cannot drift apart, and so a later change
/// adding a read path has one obvious home for its name.
pub mod phases {
    /// Whole-object downloads by the genotype repository's own
    /// `ParquetFileLoader` (`ParquetFileLoader::new_remote`), which back every
    /// `open_builder` call made against a genotype dataset. This is the counter
    /// the read-path rewiring is meant to drive toward zero.
    pub const GENOTYPE_WHOLE_FILE: &str = "download_remote.genotype_repo";
    /// Whole-object downloads by loaders built from a root path
    /// (`ParquetFileLoader::from_root_path`). Every current caller reads GWAS
    /// **results** or sumstats parquet rather than genotypes -- conditional-loci
    /// discovery, meta, sumstats, causal-inference -- so keeping it apart from
    /// [`GENOTYPE_WHOLE_FILE`] is what lets a discovery-side change and a
    /// genotype-side change be measured independently in one report.
    pub const ROOT_LOADER_WHOLE_FILE: &str = "download_remote.root_loader";
    /// The `metadata.json` GET performed by every remote repository open. Its own
    /// phase because it is paid once per open rather than once per read, which is
    /// what makes a caller that re-opens the repository per round visible here.
    pub const DATASET_METADATA: &str = "repo_open.metadata_json";
    /// Parquet footer/metadata reads issued by `plan_blocks` (its footer phase).
    pub const PLAN_BLOCKS_FOOTER: &str = "plan_blocks.footer";
    /// Column-chunk reads for the oriented-genotype block decoder.
    pub const ROW_GROUP_ORIENTED: &str = "row_group.oriented";
    /// Column-chunk reads for the identity-only block decoder.
    pub const ROW_GROUP_IDENTITIES: &str = "row_group.identities";
    /// Column-chunk reads for the genotype-batch block decoder.
    pub const ROW_GROUP_GENOTYPE_BATCH: &str = "row_group.genotype_batch";
    /// Footer and column-chunk reads issued by conditional locus discovery
    /// (`empiroar_gwas::conditional_loci::discovery`).
    ///
    /// One row rather than two: the footer suffix and the column chunks are
    /// separate requests, but they are served by the same store handle -- the
    /// builder that read the footer is the builder the row-group read is built
    /// from, deliberately, so that the footer is fetched once -- and a phase is
    /// chosen per store, not per request. `range_gets` is therefore
    /// `2 * files + coalesced chunk requests`; a non-zero `whole_object_gets`
    /// here means the read regressed to downloading result files.
    pub const DISCOVERY_ROW_GROUP: &str = "row_group.conditional_discovery";
    /// Everything [`ObjectStoreBackend`](crate::ObjectStoreBackend) issues:
    /// existence probes (HEAD), directory and recursive prefix scans (LIST), and
    /// whole-object `read_file` GETs. One row rather than one per caller because
    /// the backend is constructed per call site in crates above this one, and a
    /// per-caller phase would mean editing each of them; the row's `lists` and
    /// `objects` columns are what a removed or narrowed scan moves.
    pub const STORAGE_BACKEND: &str = "storage_backend";
}

/// One phase's request and byte counts.
///
/// A plain `Copy` value shared by both arms so that [`S3IoProfiler::snapshot`]
/// has the same signature whether or not the feature is enabled; the disabled arm
/// simply never produces one.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct PhaseIo {
    /// GETs that fetched an entire object.
    pub whole_object_gets: u64,
    /// Bytes fetched by whole-object GETs.
    pub whole_object_bytes: u64,
    /// GETs that fetched a byte range (footers, column chunks).
    pub range_gets: u64,
    /// Bytes fetched by range GETs.
    pub range_bytes: u64,
    /// LIST calls (one per call, not per underlying page).
    pub lists: u64,
    /// Objects and common prefixes returned by those LIST calls. Proportional to
    /// the pages the store served, so this is the column a narrowed prefix moves.
    pub listed_objects: u64,
    /// HEAD / metadata-only requests, which transfer no object bytes.
    pub heads: u64,
}

impl PhaseIo {
    /// Total GETs, both shapes.
    pub fn gets(&self) -> u64 {
        self.whole_object_gets + self.range_gets
    }

    /// Total object bytes fetched.
    pub fn bytes(&self) -> u64 {
        self.whole_object_bytes + self.range_bytes
    }
}

#[cfg(not(feature = "s3-io-profiling"))]
pub use disabled::S3IoProfiler;

#[cfg(feature = "s3-io-profiling")]
pub use enabled::S3IoProfiler;

#[cfg(not(feature = "s3-io-profiling"))]
mod disabled {
    use std::sync::Arc;

    use object_store::ObjectStore;

    use super::PhaseIo;

    /// No-op profiler used when `s3-io-profiling` is disabled.
    ///
    /// Deliberately not `Copy`, although a ZST could be: the enabled arm's handle
    /// is not, and a surface that is wider when the feature is off is a surface
    /// that lets a call site compile in the default build and break in the
    /// profiling one.
    #[derive(Debug, Default, Clone)]
    pub struct S3IoProfiler;

    impl S3IoProfiler {
        #[inline(always)]
        pub fn new() -> Self {
            Self
        }

        #[inline(always)]
        pub fn global() -> Self {
            Self
        }

        /// Returns `store` unchanged: no decorator is inserted, so the read path
        /// keeps whatever `get_ranges` implementation the inner store provides.
        #[inline(always)]
        pub fn observe(
            &self,
            store: Arc<dyn ObjectStore>,
            _phase: &'static str,
        ) -> Arc<dyn ObjectStore> {
            store
        }

        #[inline(always)]
        pub fn record_whole_object_get(&self, _phase: &'static str, _bytes: u64) {}

        #[inline(always)]
        pub fn record_range_get(&self, _phase: &'static str, _bytes: u64) {}

        #[inline(always)]
        pub fn record_list(&self, _phase: &'static str, _objects: u64) {}

        #[inline(always)]
        pub fn record_head(&self, _phase: &'static str) {}

        #[inline(always)]
        pub fn snapshot(&self) -> Vec<(&'static str, PhaseIo)> {
            Vec::new()
        }

        #[inline(always)]
        pub fn reset(&self) {}

        #[inline(always)]
        pub fn report(&self, _label: &str) {}
    }

    #[cfg(test)]
    mod tests {
        use super::S3IoProfiler;
        use crate::s3_io_profiling::phases;
        use object_store::memory::InMemory;
        use object_store::ObjectStore;
        use std::sync::Arc;

        #[test]
        fn disabled_profiler_is_zero_sized() {
            // The contract that lets call sites omit `cfg` gates: the handle
            // occupies no space, so holding or cloning one costs nothing.
            assert_eq!(std::mem::size_of::<S3IoProfiler>(), 0);
        }

        #[test]
        fn disabled_methods_are_noops_and_record_nothing() {
            let profiler = S3IoProfiler::new();
            profiler.record_whole_object_get(phases::GENOTYPE_WHOLE_FILE, 4096);
            profiler.record_range_get(phases::PLAN_BLOCKS_FOOTER, 512);
            profiler.record_list(phases::STORAGE_BACKEND, 12);
            profiler.record_head(phases::STORAGE_BACKEND);
            profiler.report("disabled");
            profiler.reset();
            assert!(
                profiler.snapshot().is_empty(),
                "the disabled arm must accumulate nothing"
            );
            assert_eq!(std::mem::size_of_val(&profiler), 0);
        }

        #[test]
        fn disabled_observe_returns_the_same_store() {
            let profiler = S3IoProfiler::global();
            let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            let observed = profiler.observe(Arc::clone(&store), phases::ROW_GROUP_ORIENTED);
            assert!(
                Arc::ptr_eq(&store, &observed),
                "the disabled arm must not wrap the store: an extra layer would \
                 change dispatch on the production read path"
            );
        }
    }
}

#[cfg(feature = "s3-io-profiling")]
mod enabled {
    use std::collections::BTreeMap;
    use std::fmt::{Display, Formatter};
    use std::sync::{Arc, Mutex, OnceLock};

    use futures::stream::{BoxStream, StreamExt};
    use object_store::path::Path as ObjectPath;
    use object_store::{
        CopyOptions, GetOptions, GetResult, ListResult, MultipartUpload, ObjectMeta, ObjectStore,
        PutMultipartOptions, PutOptions, PutPayload, PutResult, Result as ObjectStoreResult,
    };

    use super::PhaseIo;

    /// Handle onto a table of per-phase counters.
    ///
    /// Cloning shares the table, which is what lets [`Self::global`] hand the same
    /// counters to every instrumented call site.
    #[derive(Debug, Clone)]
    pub struct S3IoProfiler {
        phases: Arc<Mutex<BTreeMap<&'static str, PhaseIo>>>,
    }

    impl Default for S3IoProfiler {
        fn default() -> Self {
            Self::new()
        }
    }

    impl S3IoProfiler {
        /// Create an isolated counter table. Used by tests; production call sites
        /// use [`Self::global`].
        pub fn new() -> Self {
            Self {
                phases: Arc::new(Mutex::new(BTreeMap::new())),
            }
        }

        /// The process-wide counter table.
        pub fn global() -> Self {
            static GLOBAL: OnceLock<S3IoProfiler> = OnceLock::new();
            GLOBAL.get_or_init(S3IoProfiler::new).clone()
        }

        /// Wrap `store` so every request it serves is credited to `phase`.
        pub fn observe(
            &self,
            store: Arc<dyn ObjectStore>,
            phase: &'static str,
        ) -> Arc<dyn ObjectStore> {
            Arc::new(CountingObjectStore {
                inner: store,
                profiler: self.clone(),
                phase,
            })
        }

        /// Record a GET that fetched an entire object.
        pub fn record_whole_object_get(&self, phase: &'static str, bytes: u64) {
            self.update(phase, |io| {
                io.whole_object_gets += 1;
                io.whole_object_bytes += bytes;
            });
        }

        /// Record a GET that fetched a byte range.
        pub fn record_range_get(&self, phase: &'static str, bytes: u64) {
            self.update(phase, |io| {
                io.range_gets += 1;
                io.range_bytes += bytes;
            });
        }

        /// Record a LIST call and the number of keys it returned.
        ///
        /// A streaming LIST reports its keys as they arrive, so `objects` is `1`
        /// per key there and the call itself is recorded once with `0`.
        pub fn record_list(&self, phase: &'static str, objects: u64) {
            self.update(phase, |io| {
                io.lists += 1;
                io.listed_objects += objects;
            });
        }

        /// Record a metadata-only request, which transfers no object bytes.
        pub fn record_head(&self, phase: &'static str) {
            self.update(phase, |io| io.heads += 1);
        }

        /// Counters per phase, in phase-name order.
        pub fn snapshot(&self) -> Vec<(&'static str, PhaseIo)> {
            let phases = self.lock();
            phases.iter().map(|(name, io)| (*name, *io)).collect()
        }

        /// Clear every counter. Exists for test isolation, not for production use.
        pub fn reset(&self) {
            self.lock().clear();
        }

        /// Emit a per-phase summary via `log::info!`, ordered by bytes fetched
        /// descending so the dominant phase is the first row.
        pub fn report(&self, label: &str) {
            let rows = {
                let mut rows = self.snapshot();
                rows.sort_by(|a, b| b.1.bytes().cmp(&a.1.bytes()));
                rows
            };
            if rows.is_empty() {
                return;
            }

            let mut total = PhaseIo::default();
            log::info!("=== s3-io-profiling: {} ===", label);
            log::info!(
                "  {:<34} {:>12}  {:>8}  {:>8}  {:>8}  {:>6}  {:>9}  {:>6}",
                "phase",
                "bytes_mb",
                "gets",
                "range",
                "whole",
                "lists",
                "objects",
                "heads"
            );
            for (name, io) in &rows {
                log::info!(
                    "  {:<34} {:>12.1}  {:>8}  {:>8}  {:>8}  {:>6}  {:>9}  {:>6}",
                    name,
                    mib(io.bytes()),
                    io.gets(),
                    io.range_gets,
                    io.whole_object_gets,
                    io.lists,
                    io.listed_objects,
                    io.heads
                );
                total.whole_object_gets += io.whole_object_gets;
                total.whole_object_bytes += io.whole_object_bytes;
                total.range_gets += io.range_gets;
                total.range_bytes += io.range_bytes;
                total.lists += io.lists;
                total.listed_objects += io.listed_objects;
                total.heads += io.heads;
            }
            log::info!(
                "  {:<34} {:>12.1}  {:>8}  {:>8}  {:>8}  {:>6}  {:>9}  {:>6}",
                "TOTAL",
                mib(total.bytes()),
                total.gets(),
                total.range_gets,
                total.whole_object_gets,
                total.lists,
                total.listed_objects,
                total.heads
            );
            log::info!(
                "  whole-object bytes: {:.1} MiB of {:.1} MiB ({:.1}%)",
                mib(total.whole_object_bytes),
                mib(total.bytes()),
                percent(total.whole_object_bytes, total.bytes())
            );
        }

        fn update(&self, phase: &'static str, apply: impl FnOnce(&mut PhaseIo)) {
            let mut phases = self.lock();
            apply(phases.entry(phase).or_default());
        }

        fn lock(&self) -> std::sync::MutexGuard<'_, BTreeMap<&'static str, PhaseIo>> {
            self.phases.lock().expect("S3IoProfiler mutex poisoned")
        }
    }

    fn mib(bytes: u64) -> f64 {
        bytes as f64 / (1024.0 * 1024.0)
    }

    fn percent(part: u64, whole: u64) -> f64 {
        if whole == 0 {
            0.0
        } else {
            100.0 * part as f64 / whole as f64
        }
    }

    /// Object-store decorator that credits every request to one phase.
    ///
    /// Only `get_opts` and the two LIST entry points are intercepted. `get_range`
    /// and `get_ranges` are deliberately **not** overridden: the trait defaults
    /// funnel them through `get_opts`, so every physical request is counted
    /// exactly once and each coalesced range is visible individually. The store
    /// this wraps in production is a `PrefixStore` over `AmazonS3`/`GoogleCloud`,
    /// neither of which overrides `get_ranges`, so the coalescing performed by the
    /// trait default at this layer is the same coalescing the inner store would
    /// have performed -- the request pattern is unchanged by observing it.
    #[derive(Debug)]
    struct CountingObjectStore {
        inner: Arc<dyn ObjectStore>,
        profiler: S3IoProfiler,
        phase: &'static str,
    }

    impl Display for CountingObjectStore {
        fn fmt(&self, f: &mut Formatter<'_>) -> std::fmt::Result {
            write!(f, "CountingObjectStore({}, {})", self.phase, self.inner)
        }
    }

    #[async_trait::async_trait]
    impl ObjectStore for CountingObjectStore {
        async fn put_opts(
            &self,
            location: &ObjectPath,
            payload: PutPayload,
            opts: PutOptions,
        ) -> ObjectStoreResult<PutResult> {
            self.inner.put_opts(location, payload, opts).await
        }

        async fn put_multipart_opts(
            &self,
            location: &ObjectPath,
            opts: PutMultipartOptions,
        ) -> ObjectStoreResult<Box<dyn MultipartUpload>> {
            self.inner.put_multipart_opts(location, opts).await
        }

        async fn get_opts(
            &self,
            location: &ObjectPath,
            options: GetOptions,
        ) -> ObjectStoreResult<GetResult> {
            // `head` is checked first and counted separately: the trait's default
            // `head` arrives here as a rangeless `get_opts` whose result reports
            // the object's full size, which would otherwise be miscounted as a
            // whole-object GET of bytes that never crossed the network.
            let is_head = options.head;
            let is_range = options.range.is_some();
            let result = self.inner.get_opts(location, options).await?;
            if is_head {
                self.profiler.record_head(self.phase);
            } else {
                // `result.range` is the range the store will serve, so it is the
                // byte count of this request whether or not the caller asked for
                // one. Bytes are credited when the request is issued rather than
                // when the body is consumed; for a single HTTP GET those are the
                // same transfer.
                let bytes = result.range.end.saturating_sub(result.range.start);
                if is_range {
                    self.profiler.record_range_get(self.phase, bytes);
                } else {
                    self.profiler.record_whole_object_get(self.phase, bytes);
                }
            }
            Ok(result)
        }

        fn delete_stream(
            &self,
            locations: BoxStream<'static, ObjectStoreResult<ObjectPath>>,
        ) -> BoxStream<'static, ObjectStoreResult<ObjectPath>> {
            self.inner.delete_stream(locations)
        }

        fn list(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> BoxStream<'static, ObjectStoreResult<ObjectMeta>> {
            // The call is recorded eagerly (one call, not one page: pagination
            // happens inside the inner store's stream and is not observable from
            // here) and each key is counted as it is yielded, because a narrowed
            // prefix shows up in the key count rather than in the call count.
            self.profiler.record_list(self.phase, 0);
            let profiler = self.profiler.clone();
            let phase = self.phase;
            self.inner
                .list(prefix)
                .inspect(move |item| {
                    if item.is_ok() {
                        profiler.update(phase, |io| io.listed_objects += 1);
                    }
                })
                .boxed()
        }

        async fn list_with_delimiter(
            &self,
            prefix: Option<&ObjectPath>,
        ) -> ObjectStoreResult<ListResult> {
            let result = self.inner.list_with_delimiter(prefix).await?;
            // Common prefixes cost the same to return as keys do, so both count.
            let returned = (result.objects.len() + result.common_prefixes.len()) as u64;
            self.profiler.record_list(self.phase, returned);
            Ok(result)
        }

        async fn copy_opts(
            &self,
            from: &ObjectPath,
            to: &ObjectPath,
            options: CopyOptions,
        ) -> ObjectStoreResult<()> {
            self.inner.copy_opts(from, to, options).await
        }
    }

    #[cfg(test)]
    mod tests {
        use super::S3IoProfiler;
        use crate::backend::ensure_test_storage_runtime;
        use crate::s3_io_profiling::phases;
        use bytes::Bytes;
        use object_store::memory::InMemory;
        use object_store::path::Path as ObjectPath;
        use object_store::ObjectStore;
        use object_store::ObjectStoreExt;
        use std::sync::Arc;

        const OBJECT_LEN: usize = 4096;

        fn phase_io(profiler: &S3IoProfiler, phase: &str) -> super::PhaseIo {
            profiler
                .snapshot()
                .into_iter()
                .find(|(name, _)| *name == phase)
                .map(|(_, io)| io)
                .unwrap_or_else(|| panic!("phase '{phase}' was not recorded"))
        }

        /// Populate an in-memory store with one object and wrap it for `phase`.
        fn observed_store(
            profiler: &S3IoProfiler,
            phase: &'static str,
        ) -> (Arc<dyn ObjectStore>, ObjectPath) {
            let inner: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            let path = ObjectPath::from("chr1/part-0.parquet");
            ensure_test_storage_runtime()
                .block_on(inner.put(&path, Bytes::from(vec![7u8; OBJECT_LEN]).into()))
                .expect("populate in-memory object store");
            (profiler.observe(inner, phase), path)
        }

        #[test]
        fn record_calls_accumulate_per_phase() {
            let profiler = S3IoProfiler::new();
            profiler.record_whole_object_get(phases::GENOTYPE_WHOLE_FILE, 1_000);
            profiler.record_whole_object_get(phases::GENOTYPE_WHOLE_FILE, 2_400);
            profiler.record_range_get(phases::PLAN_BLOCKS_FOOTER, 64);
            profiler.record_range_get(phases::PLAN_BLOCKS_FOOTER, 128);
            profiler.record_list(phases::PLAN_BLOCKS_FOOTER, 7);
            profiler.record_head(phases::PLAN_BLOCKS_FOOTER);

            let download = phase_io(&profiler, phases::GENOTYPE_WHOLE_FILE);
            assert_eq!(download.whole_object_gets, 2);
            assert_eq!(download.whole_object_bytes, 3_400);
            assert_eq!(download.range_gets, 0);
            assert_eq!(download.gets(), 2);
            assert_eq!(download.bytes(), 3_400);

            let footer = phase_io(&profiler, phases::PLAN_BLOCKS_FOOTER);
            assert_eq!(footer.range_gets, 2);
            assert_eq!(footer.range_bytes, 192);
            assert_eq!(footer.whole_object_gets, 0);
            assert_eq!(footer.lists, 1);
            assert_eq!(footer.listed_objects, 7);
            assert_eq!(footer.heads, 1);

            assert_eq!(profiler.snapshot().len(), 2, "phases stay separate");
            profiler.report("record_calls_accumulate_per_phase");
        }

        #[test]
        fn reset_clears_counters() {
            let profiler = S3IoProfiler::new();
            profiler.record_range_get(phases::ROW_GROUP_ORIENTED, 10);
            assert!(!profiler.snapshot().is_empty());
            profiler.reset();
            assert!(profiler.snapshot().is_empty());
            // An empty table emits nothing rather than an all-zero header.
            profiler.report("reset_clears_counters");
        }

        #[test]
        fn clones_and_the_global_handle_share_one_table() {
            let profiler = S3IoProfiler::new();
            let clone = profiler.clone();
            clone.record_range_get(phases::ROW_GROUP_IDENTITIES, 32);
            assert_eq!(
                phase_io(&profiler, phases::ROW_GROUP_IDENTITIES).range_bytes,
                32,
                "cloning a handle must not fork the counters"
            );
            // Asserted by identity rather than by counting: the global table is
            // also written by any other test that exercises the instrumented read
            // path, so its absolute counts are not this test's to predict.
            let first = S3IoProfiler::global();
            let second = S3IoProfiler::global();
            assert!(
                Arc::ptr_eq(&first.phases, &second.phases),
                "global() must hand out the same table every time"
            );
        }

        #[test]
        fn observed_store_counts_whole_object_and_range_gets_apart() {
            let profiler = S3IoProfiler::new();
            let (store, path) = observed_store(&profiler, phases::ROW_GROUP_ORIENTED);

            ensure_test_storage_runtime().block_on(async {
                store.get(&path).await.expect("whole-object get");
                store
                    .get_range(&path, 0..100)
                    .await
                    .expect("bounded range get");
                // Two ranges separated by less than `OBJECT_STORE_COALESCE_DEFAULT`
                // (1 MiB), which the trait default merges into a single request
                // spanning the gap.
                store
                    .get_ranges(&path, &[0..16, 3_000..3_064])
                    .await
                    .expect("multi-range get");
                store.head(&path).await.expect("head");
            });

            let io = phase_io(&profiler, phases::ROW_GROUP_ORIENTED);
            assert_eq!(io.whole_object_gets, 1, "one full-object fetch");
            assert_eq!(
                io.whole_object_bytes, OBJECT_LEN as u64,
                "a whole-object GET is charged the object's full size"
            );
            assert_eq!(
                io.range_gets, 2,
                "one bounded range, plus one request for the coalesced pair"
            );
            // The coalesced request transfers the gap between the two ranges, and
            // the profiler charges it: those bytes really do cross the network.
            // Counting requested rather than transferred ranges would understate
            // the cost of a scattered read pattern, which is the pattern the
            // read-path work has to be judged on.
            assert_eq!(io.range_bytes, 100 + 3_064);
            assert_eq!(io.heads, 1, "HEAD is counted apart from GETs");
            assert_eq!(
                io.bytes(),
                OBJECT_LEN as u64 + 100 + 3_064,
                "HEAD must contribute no bytes"
            );
            profiler.report("observed_store_counts_whole_object_and_range_gets_apart");
        }

        #[test]
        fn observed_store_counts_lists_and_the_keys_they_return() {
            let profiler = S3IoProfiler::new();
            let (store, _path) = observed_store(&profiler, phases::STORAGE_BACKEND);
            // A second key under a distinct prefix, so a narrow LIST and a root
            // LIST differ in returned keys while both being one call -- the whole
            // reason `listed_objects` exists.
            ensure_test_storage_runtime()
                .block_on(store.put(
                    &ObjectPath::from("chr2/part-0.parquet"),
                    Bytes::from_static(b"xx").into(),
                ))
                .expect("populate second key");

            ensure_test_storage_runtime().block_on(async {
                use futures::StreamExt;
                let root = store.list(None).collect::<Vec<_>>().await;
                assert_eq!(root.len(), 2, "the root LIST returns both fixture objects");
                let narrow = store
                    .list(Some(&ObjectPath::from("chr1")))
                    .collect::<Vec<_>>()
                    .await;
                assert_eq!(narrow.len(), 1, "the narrow LIST returns one object");
                store
                    .list_with_delimiter(None)
                    .await
                    .expect("list with delimiter");
            });

            let io = phase_io(&profiler, phases::STORAGE_BACKEND);
            assert_eq!(io.lists, 3, "three LIST calls");
            // 2 (root) + 1 (narrow) + 2 common prefixes from the delimited list.
            assert_eq!(
                io.listed_objects, 5,
                "narrowing a prefix is visible in returned keys, not in call count"
            );
            assert_eq!(
                io.gets(),
                0,
                "listing transfers no object bytes: the PUTs above are not counted"
            );
        }

        #[test]
        fn enabled_observe_wraps_the_store() {
            let profiler = S3IoProfiler::new();
            let store: Arc<dyn ObjectStore> = Arc::new(InMemory::new());
            let observed = profiler.observe(Arc::clone(&store), phases::ROW_GROUP_GENOTYPE_BATCH);
            assert!(
                !Arc::ptr_eq(&store, &observed),
                "the enabled arm must insert the counting decorator"
            );
        }
    }
}
