//! Test object store that records data GETs and their concurrency.

use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;
use std::time::Duration;

use object_store::ObjectStore;

#[derive(Debug, Clone)]
pub(super) struct ObservedGet {
    requested: Option<object_store::GetRange>,
    served: std::ops::Range<u64>,
}

impl ObservedGet {
    pub(super) fn is_whole_object(&self) -> bool {
        self.requested.is_none()
    }

    pub(super) fn bytes(&self) -> u64 {
        self.served.end - self.served.start
    }

    fn is_footer(requested: &Option<object_store::GetRange>) -> bool {
        matches!(requested, Some(object_store::GetRange::Suffix(_)))
    }
}

/// In-memory store that records every non-HEAD GET.
///
/// Data GETs (not footer suffix reads) wait `hold` before answering, so
/// concurrent callers overlap, and `peak_data_gets` is their high-water.
#[derive(Debug)]
pub(super) struct RecordingObjectStore {
    pub(super) inner: Arc<object_store::memory::InMemory>,
    gets: std::sync::Mutex<Vec<ObservedGet>>,
    pub(super) object_len: AtomicUsize,
    hold: Duration,
    data_in_flight: AtomicUsize,
    peak_data_gets: AtomicUsize,
    panic_on: std::sync::Mutex<Option<object_store::path::Path>>,
}

impl RecordingObjectStore {
    pub(super) fn new() -> Arc<Self> {
        Self::holding(Duration::ZERO)
    }

    pub(super) fn holding(hold: Duration) -> Arc<Self> {
        Arc::new(Self {
            inner: Arc::new(object_store::memory::InMemory::new()),
            gets: std::sync::Mutex::new(Vec::new()),
            object_len: AtomicUsize::new(0),
            hold,
            data_in_flight: AtomicUsize::new(0),
            peak_data_gets: AtomicUsize::new(0),
            panic_on: std::sync::Mutex::new(None),
        })
    }

    /// Every later non-HEAD GET of `location` panics.
    pub(super) fn panic_on_reads_of(&self, location: &str) {
        *self.panic_on.lock().expect("panic lock") = Some(location.into());
    }

    pub(super) fn clone_store(self: &Arc<Self>) -> Arc<dyn object_store::ObjectStore> {
        Arc::clone(self) as Arc<dyn object_store::ObjectStore>
    }

    pub(super) fn observed_gets(&self) -> Vec<ObservedGet> {
        self.gets.lock().expect("recording lock").clone()
    }

    pub(super) fn reset(&self) {
        self.gets.lock().expect("recording lock").clear();
    }

    pub(super) fn object_len(&self) -> u64 {
        self.object_len.load(Ordering::SeqCst) as u64
    }

    pub(super) fn peak_data_gets(&self) -> usize {
        self.peak_data_gets.load(Ordering::SeqCst)
    }

    async fn data_get(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        let now = self.data_in_flight.fetch_add(1, Ordering::SeqCst) + 1;
        self.peak_data_gets.fetch_max(now, Ordering::SeqCst);
        if !self.hold.is_zero() {
            // A thread timer, not a sleep on the runtime: the test runtime has
            // two workers, and blocking one would cap the overlap it measures.
            let (wake, woken) = futures::channel::oneshot::channel();
            let hold = self.hold;
            std::thread::spawn(move || {
                std::thread::sleep(hold);
                let _ = wake.send(());
            });
            let _ = woken.await;
        }
        let result = self.inner.get_opts(location, options).await;
        self.data_in_flight.fetch_sub(1, Ordering::SeqCst);
        result
    }
}

impl std::fmt::Display for RecordingObjectStore {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "RecordingObjectStore")
    }
}

#[async_trait::async_trait]
impl object_store::ObjectStore for RecordingObjectStore {
    async fn put_opts(
        &self,
        location: &object_store::path::Path,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &object_store::path::Path,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &object_store::path::Path,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        if options.head {
            return self.inner.get_opts(location, options).await;
        }
        if self.panic_on.lock().expect("panic lock").as_ref() == Some(location) {
            panic!("injected read panic for {location}");
        }
        let requested = options.range.clone();
        let result = if ObservedGet::is_footer(&requested) {
            self.inner.get_opts(location, options).await?
        } else {
            self.data_get(location, options).await?
        };
        self.gets.lock().expect("recording lock").push(ObservedGet {
            requested,
            served: result.range.clone(),
        });
        Ok(result)
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<
            'static,
            object_store::Result<object_store::path::Path>,
        >,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::path::Path>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&object_store::path::Path>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &object_store::path::Path,
        to: &object_store::path::Path,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }
}
