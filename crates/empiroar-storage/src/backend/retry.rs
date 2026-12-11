//! Retry budgets and backoff for object-store copies and probes.
//!
//! Copy retries transport failures only. Direct object-store requests also
//! tolerate a spurious auth rejection. Budgets and backoff are unchanged.

use super::storage_runtime;
use futures::StreamExt;
use log::warn;
use object_store::path::Path as ObjectPath;
use object_store::ObjectStore;
use std::error::Error;
use std::fmt;
use std::future::Future;
use std::io;
use std::ops::Range;
use std::sync::Arc;
use std::time::Duration;

/// Attempt budget, backoff, and the predicate that decides which failures are
/// worth repeating.
///
/// The predicate belongs to the policy because call sites disagree about what
/// counts as transient: a staged copy retries transport-level failures only,
/// while a single direct request must also tolerate a spurious auth rejection
/// (see [`is_retriable_object_store_error`]).
#[derive(Debug, Clone, Copy)]
pub(super) struct RetryPolicy {
    pub(super) max_attempts: usize,
    pub(super) initial_backoff: Duration,
    pub(super) is_retriable: fn(&(dyn Error + 'static)) -> bool,
}

impl RetryPolicy {
    /// Staged range/stream copies: transport failures only.
    ///
    /// A copy that fails on auth has already written a partial file, so it is
    /// unwound by the caller rather than repeated here.
    pub(super) fn copy() -> Self {
        Self {
            max_attempts: 3,
            initial_backoff: Duration::from_millis(500),
            is_retriable: is_transient_copy_error,
        }
    }

    /// Single object-store requests — writes and idempotent metadata probes:
    /// transport failures plus spurious auth rejections.
    pub(super) fn object_store() -> Self {
        Self {
            max_attempts: 4,
            initial_backoff: Duration::from_millis(250),
            is_retriable: is_retriable_object_store_error,
        }
    }
}

/// Part size, in-flight budget, and the size below which multipart is not worth
/// its round trips.
///
/// Peak upload memory is `part_bytes * (max_in_flight + 1)` — the parts still in
/// flight plus the one being filled — and is deliberately a function of this
/// budget rather than of the object being uploaded. That is the whole point:
/// a whole-genome PGEN or BGEN export must not have to fit in RAM to be written
/// to S3.
#[derive(Debug, Clone, Copy)]
pub(super) struct MultipartConfig {
    /// S3 requires every part but the last to be at least 5 MiB, and charges per
    /// request, so parts materially smaller than this cost throughput for no
    /// memory saving worth having.
    pub(super) part_bytes: usize,
    /// Parts uploading concurrently. Enough to keep a link busy while the next
    /// part is read off local disk; more would buy little and cost linearly.
    pub(super) max_in_flight: usize,
    /// Below this, one `put` beats an initiate/upload/complete round trip — and
    /// works on stores that implement no multipart at all.
    pub(super) threshold_bytes: u64,
}

impl Default for MultipartConfig {
    fn default() -> Self {
        Self {
            part_bytes: 16 * 1024 * 1024,
            max_in_flight: 4,
            threshold_bytes: 16 * 1024 * 1024,
        }
    }
}

/// A missing object, from [`std::io::ErrorKind::NotFound`] or
/// [`object_store::Error::NotFound`] on the error or a source.
///
/// GCS and the in-memory store return `object_store::Error` from
/// [`ObjectStoreBackend::read_file`] and [`ObjectStoreBackend::remove_file`].
/// That error is not an `io::Error`, so a chain walk that only downcasts
/// `io::Error` misses a real 404. Object-store `Display` also includes the
/// object path, so a substring match on `404` would treat a permission
/// failure for `phenotype_404` as absence.
pub fn error_is_not_found(error: &(dyn Error + 'static)) -> bool {
    let mut current = Some(error);
    while let Some(source) = current {
        if source
            .downcast_ref::<io::Error>()
            .is_some_and(|io_error| io_error.kind() == io::ErrorKind::NotFound)
        {
            return true;
        }
        if source
            .downcast_ref::<object_store::Error>()
            .is_some_and(|store_error| matches!(store_error, object_store::Error::NotFound { .. }))
        {
            return true;
        }
        current = source.source();
    }
    false
}

pub(super) fn wrap_put_multipart_error(
    err: object_store::Error,
    object_key: &str,
) -> Box<dyn Error + Send + Sync> {
    match err {
        object_store::Error::PermissionDenied { path, source } => format!(
            "object_store::put_multipart (XML POST ?uploads=) was denied for object '{object_key}' \
             (store path '{path}'): the principal lacks storage.multipartUploads.create. {source}"
        )
        .into(),
        other => other.into(),
    }
}

#[derive(Debug, Clone, Copy)]
pub(super) struct RangeCopyConfig {
    pub(super) threshold_bytes: usize,
    pub(super) chunk_bytes: usize,
}

impl Default for RangeCopyConfig {
    fn default() -> Self {
        Self {
            threshold_bytes: 64 * 1024 * 1024,
            chunk_bytes: 8 * 1024 * 1024,
        }
    }
}

fn is_transient_copy_error(err: &(dyn Error + 'static)) -> bool {
    if let Some(io_err) = err.downcast_ref::<io::Error>() {
        use io::ErrorKind;
        return matches!(
            io_err.kind(),
            ErrorKind::TimedOut
                | ErrorKind::Interrupted
                | ErrorKind::WouldBlock
                | ErrorKind::ConnectionReset
                | ErrorKind::ConnectionAborted
                | ErrorKind::ConnectionRefused
                | ErrorKind::BrokenPipe
                | ErrorKind::UnexpectedEof
        );
    }

    let msg = err.to_string().to_lowercase();
    if msg.contains("timedout")
        || msg.contains("timeout")
        || msg.contains("connection reset")
        || msg.contains("broken pipe")
        || msg.contains("unexpected eof")
        || msg.contains("http2")
        || msg.contains("transport")
        || msg.contains("503")
        || msg.contains("504")
        || msg.contains("502")
        || msg.contains("500")
    {
        return true;
    }

    if let Some(source) = err.source() {
        return is_transient_copy_error(source);
    }
    false
}

/// Transient transport failures plus auth rejections.
///
/// GCS intermittently answers an otherwise-valid bearer token with
/// `401 AuthenticationRequired`, and `object_store` classifies 401/403 as
/// non-retriable client errors, so one blip would otherwise be fatal. Observed
/// in CI: a single 401 on a partition-existence probe failed a 17-minute E2E
/// permutation while the same token succeeded seconds earlier and later.
fn is_retriable_object_store_error(err: &(dyn Error + 'static)) -> bool {
    if is_transient_copy_error(err) {
        return true;
    }
    let msg = err.to_string().to_lowercase();
    msg.contains("401")
        || msg.contains("403")
        || msg.contains("unauthorized")
        || msg.contains("authentication required")
        || msg.contains("authentication")
}

pub(super) fn next_backoff(initial: Duration, attempt_index: usize) -> Duration {
    let multiplier = 1u32.checked_shl(attempt_index as u32).unwrap_or(u32::MAX);
    initial.saturating_mul(multiplier)
}

/// `get_opts`, `get_range`, and `get_ranges` go through the object-store retry
/// policy. GCS classifies a 401/403 as a client error and does not retry it,
/// so a parquet reader that calls the store directly otherwise dies on one
/// auth blip. Listing stays on the backend. Other methods pass through: a
/// write is not a ranged parquet read, and repeating one here would hide a
/// non-idempotent failure.
struct RetryingObjectStore {
    inner: Arc<dyn ObjectStore>,
}

impl fmt::Display for RetryingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "RetryingObjectStore({})", self.inner)
    }
}

impl fmt::Debug for RetryingObjectStore {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("RetryingObjectStore")
            .field("inner", &self.inner)
            .finish()
    }
}

fn store_error(error: Box<dyn Error + Send + Sync>) -> object_store::Error {
    match error.downcast::<object_store::Error>() {
        Ok(store_error) => *store_error,
        Err(other) => object_store::Error::Generic {
            store: "retrying",
            source: other,
        },
    }
}

fn boxed_store_error(error: object_store::Error) -> Box<dyn Error + Send + Sync> {
    Box::new(error)
}

#[async_trait::async_trait]
impl ObjectStore for RetryingObjectStore {
    async fn put_opts(
        &self,
        location: &ObjectPath,
        payload: object_store::PutPayload,
        opts: object_store::PutOptions,
    ) -> object_store::Result<object_store::PutResult> {
        self.inner.put_opts(location, payload, opts).await
    }

    async fn put_multipart_opts(
        &self,
        location: &ObjectPath,
        opts: object_store::PutMultipartOptions,
    ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
        self.inner.put_multipart_opts(location, opts).await
    }

    async fn get_opts(
        &self,
        location: &ObjectPath,
        options: object_store::GetOptions,
    ) -> object_store::Result<object_store::GetResult> {
        // `get_range` and `head` arrive here. The body is collected inside the
        // attempt: a suffix GET that fails while streaming is the same blip
        // as a status rejection, and a stream cannot be rewound.
        let location = location.clone();
        let options = options.clone();
        let inner = Arc::clone(&self.inner);
        run_with_retry(RetryPolicy::object_store(), || {
            let location = location.clone();
            let options = options.clone();
            let inner = Arc::clone(&inner);
            async move {
                let result = inner
                    .get_opts(&location, options)
                    .await
                    .map_err(boxed_store_error)?;
                let range = result.range.clone();
                let meta = result.meta.clone();
                let attributes = result.attributes.clone();
                let bytes = result.bytes().await.map_err(boxed_store_error)?;
                Ok(object_store::GetResult {
                    payload: object_store::GetResultPayload::Stream(
                        futures::stream::once(async move { Ok(bytes) }).boxed(),
                    ),
                    meta,
                    range,
                    attributes,
                })
            }
        })
        .await
        .map_err(store_error)
    }

    async fn get_ranges(
        &self,
        location: &ObjectPath,
        ranges: &[Range<u64>],
    ) -> object_store::Result<Vec<bytes::Bytes>> {
        // `PrefixStore` and `InMemory` override this and do not call
        // `get_opts`, so a wrapper that only retries `get_opts` would miss
        // the column-chunk reads a parquet reader issues.
        let ranges = ranges.to_vec();
        let location = location.clone();
        let inner = Arc::clone(&self.inner);
        run_with_retry(RetryPolicy::object_store(), || {
            let ranges = ranges.clone();
            let location = location.clone();
            let inner = Arc::clone(&inner);
            async move {
                inner
                    .get_ranges(&location, &ranges)
                    .await
                    .map_err(boxed_store_error)
            }
        })
        .await
        .map_err(store_error)
    }

    fn delete_stream(
        &self,
        locations: futures::stream::BoxStream<'static, object_store::Result<ObjectPath>>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectPath>> {
        self.inner.delete_stream(locations)
    }

    fn list(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list(prefix)
    }

    fn list_with_offset(
        &self,
        prefix: Option<&ObjectPath>,
        offset: &ObjectPath,
    ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>> {
        self.inner.list_with_offset(prefix, offset)
    }

    async fn list_with_delimiter(
        &self,
        prefix: Option<&ObjectPath>,
    ) -> object_store::Result<object_store::ListResult> {
        self.inner.list_with_delimiter(prefix).await
    }

    async fn copy_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: object_store::CopyOptions,
    ) -> object_store::Result<()> {
        self.inner.copy_opts(from, to, options).await
    }

    async fn rename_opts(
        &self,
        from: &ObjectPath,
        to: &ObjectPath,
        options: object_store::RenameOptions,
    ) -> object_store::Result<()> {
        self.inner.rename_opts(from, to, options).await
    }
}

/// Wrap `store` so `get`, `get_range`, and `get_ranges` use the same retry
/// policy as [`ObjectStoreBackend`]'s ranged reads.
///
/// The policy stays private. Callers that already prefix a store wrap the
/// prefixed store: the prefix strip and the retry then both apply, and a
/// retried key is the same key the inner store saw.
///
/// [`ObjectStoreBackend`]: super::ObjectStoreBackend
pub fn retrying_store(store: Arc<dyn ObjectStore>) -> Arc<dyn ObjectStore> {
    Arc::new(RetryingObjectStore { inner: store })
}

pub(super) async fn run_with_retry<T, F, Fut>(
    policy: RetryPolicy,
    mut operation: F,
) -> Result<T, Box<dyn Error + Send + Sync>>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, Box<dyn Error + Send + Sync>>>,
{
    let mut attempt = 0usize;
    loop {
        match operation().await {
            Ok(result) => return Ok(result),
            Err(err) => {
                if attempt + 1 >= policy.max_attempts || !(policy.is_retriable)(err.as_ref()) {
                    return Err(err);
                }
                let backoff = next_backoff(policy.initial_backoff, attempt);
                warn!(
                    "Retrying object-store operation after transient failure \
                     (attempt {}/{}, backoff {:?}): {}",
                    attempt + 1,
                    policy.max_attempts,
                    backoff,
                    err
                );
                tokio::time::sleep(backoff).await;
                attempt += 1;
            }
        }
    }
}

/// Run an idempotent object-store probe on the shared runtime, retrying
/// transient transport and auth failures.
///
/// `head` / `list` / `list_with_delimiter` are pure reads, so repeating one is
/// always safe. Without retry, a single spurious GCS 401 on one of these probes
/// would be fatal.
pub(super) fn block_on_probe<T, F, Fut>(operation: F) -> Result<T, Box<dyn Error + Send + Sync>>
where
    F: FnMut() -> Fut,
    Fut: Future<Output = Result<T, Box<dyn Error + Send + Sync>>>,
{
    storage_runtime()?.block_on(run_with_retry(RetryPolicy::object_store(), operation))
}

#[cfg(test)]
mod tests {
    use super::super::ensure_test_storage_runtime;
    use super::*;
    use std::error::Error;
    use std::io;
    use std::sync::atomic::{AtomicUsize, Ordering};
    use std::sync::Arc;
    use std::time::Duration;
    /// Non-`io::Error` type with a caller-controlled `Display` and optional
    /// `source`, used to exercise the string-matching and `source()`-recursion
    /// arms of the transient/retriable classifiers (those arms are unreachable
    /// with a plain `io::Error`, whose `ErrorKind` short-circuits first).
    #[derive(Debug)]
    struct StringError {
        message: String,
        source: Option<Box<StringError>>,
    }

    impl StringError {
        fn new(message: &str) -> Self {
            Self {
                message: message.to_string(),
                source: None,
            }
        }

        fn with_source(message: &str, source: StringError) -> Self {
            Self {
                message: message.to_string(),
                source: Some(Box::new(source)),
            }
        }
    }

    impl std::fmt::Display for StringError {
        fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
            f.write_str(&self.message)
        }
    }

    impl Error for StringError {
        fn source(&self) -> Option<&(dyn Error + 'static)> {
            self.source
                .as_ref()
                .map(|s| s.as_ref() as &(dyn Error + 'static))
        }
    }

    #[test]
    fn transient_classifier_flags_every_transient_io_kind() {
        use io::ErrorKind::*;
        for kind in [
            TimedOut,
            Interrupted,
            WouldBlock,
            ConnectionReset,
            ConnectionAborted,
            ConnectionRefused,
            BrokenPipe,
            UnexpectedEof,
        ] {
            let err = io::Error::new(kind, "boom");
            assert!(
                is_transient_copy_error(&err),
                "{kind:?} must be classified transient"
            );
        }
    }

    #[test]
    fn transient_classifier_rejects_non_transient_io_kind() {
        // NotFound is a hard failure, not a transient network condition.
        let err = io::Error::new(io::ErrorKind::NotFound, "missing");
        assert!(!is_transient_copy_error(&err));
    }

    #[test]
    fn transient_classifier_matches_status_and_transport_substrings() {
        // Non-io error (so the ErrorKind fast path does not apply): every listed
        // substring must classify transient, case-insensitively.
        for msg in [
            "operation TimedOut",
            "gateway timeout",
            "connection reset by peer",
            "broken pipe",
            "unexpected eof while reading",
            "HTTP2 stream closed",
            "transport error",
            "server returned 503",
            "received 504",
            "bad gateway 502",
            "internal error 500",
        ] {
            let err = StringError::new(msg);
            assert!(
                is_transient_copy_error(&err),
                "message {msg:?} must be classified transient"
            );
        }
    }

    #[test]
    fn transient_classifier_rejects_unrelated_non_io_error() {
        let err = StringError::new("malformed parquet footer");
        assert!(!is_transient_copy_error(&err));
    }

    #[test]
    fn transient_classifier_recurses_into_source_chain() {
        // Outer message is benign; the transient signal is only on the source.
        let inner = StringError::new("upstream returned 503 service unavailable");
        let outer = StringError::with_source("write failed", inner);
        assert!(
            is_transient_copy_error(&outer),
            "a transient source must make the whole chain transient"
        );

        // A benign source chain stays non-transient.
        let benign_inner = StringError::new("column type mismatch");
        let benign_outer = StringError::with_source("write failed", benign_inner);
        assert!(!is_transient_copy_error(&benign_outer));
    }

    #[test]
    fn retriable_object_store_classifier_flags_each_auth_substring() {
        for msg in [
            "403 Forbidden",
            "request was unauthorized",
            "authentication required by server",
            "authentication failed",
        ] {
            let err = StringError::new(msg);
            assert!(
                is_retriable_object_store_error(&err),
                "auth message {msg:?} must be retriable"
            );
        }
    }

    #[test]
    fn retriable_object_store_classifier_delegates_to_transient() {
        // A transient (non-auth) error is retriable for writes too.
        let err = io::Error::new(io::ErrorKind::ConnectionReset, "reset");
        assert!(is_retriable_object_store_error(&err));
    }

    #[test]
    fn retriable_object_store_classifier_rejects_non_auth_non_transient() {
        let err = StringError::new("404 not found");
        assert!(!is_retriable_object_store_error(&err));
    }

    #[test]
    fn next_backoff_doubles_per_attempt() {
        let initial = Duration::from_millis(500);
        assert_eq!(next_backoff(initial, 0), Duration::from_millis(500));
        assert_eq!(next_backoff(initial, 1), Duration::from_secs(1));
        assert_eq!(next_backoff(initial, 2), Duration::from_secs(2));
        assert_eq!(next_backoff(initial, 3), Duration::from_secs(4));
    }

    #[test]
    fn next_backoff_saturates_instead_of_overflowing() {
        // attempt_index >= 32 overflows the 1u32 shift; the guard must clamp the
        // multiplier to u32::MAX and saturating_mul must cap the Duration rather
        // than panic or wrap to zero.
        let big = next_backoff(Duration::from_secs(1), 64);
        assert_eq!(big, Duration::from_secs(1).saturating_mul(u32::MAX));
        assert!(big > next_backoff(Duration::from_secs(1), 3));
    }

    #[test]
    fn transient_error_classifier_handles_timeout() {
        let err = io::Error::new(io::ErrorKind::TimedOut, "network timeout");
        assert!(is_transient_copy_error(&err));
    }

    #[test]
    fn transient_error_classifier_rejects_permission_denied() {
        let err = io::Error::new(io::ErrorKind::PermissionDenied, "forbidden");
        assert!(!is_transient_copy_error(&err));
    }

    /// Fast-backoff variant of a real policy, so retry tests do not sleep.
    fn test_policy(base: RetryPolicy) -> RetryPolicy {
        RetryPolicy {
            initial_backoff: Duration::from_millis(1),
            ..base
        }
    }

    #[test]
    fn retry_helper_retries_transient_then_succeeds() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_clone = Arc::clone(&attempts);
        let cfg = RetryPolicy {
            max_attempts: 3,
            ..test_policy(RetryPolicy::copy())
        };

        let result = ensure_test_storage_runtime().block_on(async move {
            run_with_retry(cfg, move || {
                let attempts_inner = Arc::clone(&attempts_clone);
                async move {
                    let current = attempts_inner.fetch_add(1, Ordering::SeqCst);
                    if current < 2 {
                        Err(Box::new(io::Error::new(io::ErrorKind::TimedOut, "timeout"))
                            as Box<dyn Error + Send + Sync>)
                    } else {
                        Ok("ok")
                    }
                }
            })
            .await
        });

        assert_eq!(result.unwrap(), "ok");
        assert_eq!(attempts.load(Ordering::SeqCst), 3);
    }

    #[test]
    fn retriable_object_store_error_includes_gcs_auth_failures() {
        let err: Box<dyn Error + Send + Sync> = Box::new(io::Error::new(
            io::ErrorKind::PermissionDenied,
            "401 Unauthorized: Authentication required",
        ));
        assert!(is_retriable_object_store_error(err.as_ref()));
    }

    /// Regression: the verbatim GCS rejection that failed a CI E2E permutation
    /// on a partition-existence probe. `object_store` calls 401 a client error
    /// and does not retry it, so the policy predicate must recognize it.
    #[test]
    fn retriable_object_store_error_matches_verbatim_gcs_list_rejection() {
        let err: Box<dyn Error + Send + Sync> = Box::new(io::Error::other(
            "Generic GCS error: Error performing list request: Error performing GET \
             https://storage.googleapis.com/example%2Dbucket?list-type=2 \
             in 65.797061ms - Server returned non-2xx status code: 401 Unauthorized: \
             <?xml version='1.0' encoding='UTF-8'?><Error><Code>AuthenticationRequired</Code>\
             <Message>Authentication required.</Message></Error>",
        ));
        assert!(is_retriable_object_store_error(err.as_ref()));
        // The copy policy is deliberately narrower and must not claim this one.
        assert!(!is_transient_copy_error(err.as_ref()));
    }

    /// The metadata-probe policy must retry an auth blip that the copy policy
    /// would reject, and must converge once the store answers normally.
    #[test]
    fn object_store_policy_retries_auth_blip_then_succeeds() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_clone = Arc::clone(&attempts);
        let cfg = test_policy(RetryPolicy::object_store());

        let result = ensure_test_storage_runtime().block_on(async move {
            run_with_retry(cfg, move || {
                let attempts_inner = Arc::clone(&attempts_clone);
                async move {
                    let current = attempts_inner.fetch_add(1, Ordering::SeqCst);
                    if current == 0 {
                        Err(Box::new(io::Error::other(
                            "Server returned non-2xx status code: 401 Unauthorized: \
                             AuthenticationRequired",
                        )) as Box<dyn Error + Send + Sync>)
                    } else {
                        Ok(true)
                    }
                }
            })
            .await
        });

        assert!(result.unwrap());
        assert_eq!(attempts.load(Ordering::SeqCst), 2);
    }

    /// A direct `get_range` does not go through [`ObjectStoreBackend`]. The
    /// public wrapper must still repeat one auth blip and then return the
    /// bytes, using the same policy as the probe above.
    ///
    /// [`ObjectStoreBackend`]: super::ObjectStoreBackend
    #[test]
    fn object_store_policy_retries_range_auth_blip_then_succeeds() {
        use object_store::ObjectStoreExt;

        #[derive(Debug)]
        struct FailRangeOnce {
            inner: object_store::memory::InMemory,
            attempts: AtomicUsize,
        }

        impl fmt::Display for FailRangeOnce {
            fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
                f.write_str("FailRangeOnce")
            }
        }

        #[async_trait::async_trait]
        impl ObjectStore for FailRangeOnce {
            async fn put_opts(
                &self,
                location: &ObjectPath,
                payload: object_store::PutPayload,
                opts: object_store::PutOptions,
            ) -> object_store::Result<object_store::PutResult> {
                self.inner.put_opts(location, payload, opts).await
            }

            async fn put_multipart_opts(
                &self,
                location: &ObjectPath,
                opts: object_store::PutMultipartOptions,
            ) -> object_store::Result<Box<dyn object_store::MultipartUpload>> {
                self.inner.put_multipart_opts(location, opts).await
            }

            async fn get_opts(
                &self,
                location: &ObjectPath,
                options: object_store::GetOptions,
            ) -> object_store::Result<object_store::GetResult> {
                self.inner.get_opts(location, options).await
            }

            async fn get_ranges(
                &self,
                location: &ObjectPath,
                ranges: &[Range<u64>],
            ) -> object_store::Result<Vec<bytes::Bytes>> {
                let attempt = self.attempts.fetch_add(1, Ordering::SeqCst);
                if attempt == 0 {
                    return Err(object_store::Error::Generic {
                        store: "test",
                        source: "Server returned non-2xx status code: 401 Unauthorized: \
                                 AuthenticationRequired"
                            .into(),
                    });
                }
                self.inner.get_ranges(location, ranges).await
            }

            fn delete_stream(
                &self,
                locations: futures::stream::BoxStream<'static, object_store::Result<ObjectPath>>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<ObjectPath>> {
                self.inner.delete_stream(locations)
            }

            fn list(
                &self,
                prefix: Option<&ObjectPath>,
            ) -> futures::stream::BoxStream<'static, object_store::Result<object_store::ObjectMeta>>
            {
                self.inner.list(prefix)
            }

            async fn list_with_delimiter(
                &self,
                prefix: Option<&ObjectPath>,
            ) -> object_store::Result<object_store::ListResult> {
                self.inner.list_with_delimiter(prefix).await
            }

            async fn copy_opts(
                &self,
                from: &ObjectPath,
                to: &ObjectPath,
                options: object_store::CopyOptions,
            ) -> object_store::Result<()> {
                self.inner.copy_opts(from, to, options).await
            }
        }

        let inner = Arc::new(FailRangeOnce {
            inner: object_store::memory::InMemory::new(),
            attempts: AtomicUsize::new(0),
        });
        let path = ObjectPath::from("part.parquet");
        ensure_test_storage_runtime()
            .block_on(inner.put(&path, bytes::Bytes::from_static(b"abcdef").into()))
            .expect("seed object");
        let store = retrying_store(inner.clone());
        let bytes = ensure_test_storage_runtime()
            .block_on(store.get_ranges(&path, &[1..4]))
            .expect("retried range");
        assert_eq!(bytes, vec![bytes::Bytes::from_static(b"bcd")]);
        assert_eq!(inner.attempts.load(Ordering::SeqCst), 2);
    }

    /// The copy policy must keep failing fast on auth errors: a partially
    /// written staged file is unwound by the caller, not retried here.
    #[test]
    fn copy_policy_does_not_retry_auth_failures() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_clone = Arc::clone(&attempts);
        let cfg = test_policy(RetryPolicy::copy());

        let result: Result<(), Box<dyn Error + Send + Sync>> = ensure_test_storage_runtime()
            .block_on(async move {
                run_with_retry(cfg, move || {
                    let attempts_inner = Arc::clone(&attempts_clone);
                    async move {
                        attempts_inner.fetch_add(1, Ordering::SeqCst);
                        Err(Box::new(io::Error::other("401 Unauthorized"))
                            as Box<dyn Error + Send + Sync>)
                    }
                })
                .await
            });

        assert!(result.is_err());
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }

    /// Attempts are bounded: a persistent auth failure must surface rather than
    /// spin, and must consume exactly the policy's budget.
    #[test]
    fn object_store_policy_gives_up_after_max_attempts() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_clone = Arc::clone(&attempts);
        let cfg = test_policy(RetryPolicy::object_store());
        let budget = cfg.max_attempts;

        let result: Result<(), Box<dyn Error + Send + Sync>> = ensure_test_storage_runtime()
            .block_on(async move {
                run_with_retry(cfg, move || {
                    let attempts_inner = Arc::clone(&attempts_clone);
                    async move {
                        attempts_inner.fetch_add(1, Ordering::SeqCst);
                        Err(Box::new(io::Error::other("401 Unauthorized"))
                            as Box<dyn Error + Send + Sync>)
                    }
                })
                .await
            });

        assert!(result.is_err());
        assert_eq!(attempts.load(Ordering::SeqCst), budget);
    }

    #[test]
    fn retry_helper_fails_fast_for_non_retriable_error() {
        let attempts = Arc::new(AtomicUsize::new(0));
        let attempts_clone = Arc::clone(&attempts);
        let cfg = RetryPolicy {
            max_attempts: 3,
            ..test_policy(RetryPolicy::copy())
        };

        let result: Result<(), Box<dyn Error + Send + Sync>> = ensure_test_storage_runtime()
            .block_on(async move {
                run_with_retry(cfg, move || {
                    let attempts_inner = Arc::clone(&attempts_clone);
                    async move {
                        attempts_inner.fetch_add(1, Ordering::SeqCst);
                        Err(
                            Box::new(io::Error::new(io::ErrorKind::PermissionDenied, "forbidden"))
                                as Box<dyn Error + Send + Sync>,
                        )
                    }
                })
                .await
            });

        assert!(result.is_err());
        assert_eq!(attempts.load(Ordering::SeqCst), 1);
    }
}
