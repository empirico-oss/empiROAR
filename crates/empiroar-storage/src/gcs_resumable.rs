//! GCS XML resumable upload (`x-goog-resumable: start`).
//!
//! `object_store` 0.13.2 implements `put_multipart` as XML `POST ?uploads=`,
//! which requires `storage.multipartUploads.create`. Production `gs://`
//! publish uses this path instead so a principal with only
//! `storage.objects.create` can land a local spool.

use crate::store_factory::REMOTE_CONNECT_TIMEOUT;
use bytes::BytesMut;
use log::info;
use object_store::gcp::GcpCredentialProvider;
use percent_encoding::{utf8_percent_encode, NON_ALPHANUMERIC};
use reqwest::header::{AUTHORIZATION, LOCATION};
use reqwest::redirect::Policy;
use reqwest::{Client, StatusCode};
use std::error::Error;
use std::fmt;
use std::path::Path;
use std::time::Duration;
use tokio::io::{AsyncReadExt, AsyncSeekExt};

/// XML API host. `object_store` 0.13.2 does not expose the client's base URL.
pub(crate) const XML_HOST: &str = "https://storage.googleapis.com";

/// Same size as [`crate::backend::ObjectStoreBackend`]'s multipart part budget.
/// A multiple of 256 KiB, which GCS requires of every non-final resumable chunk.
pub(crate) const CHUNK_BYTES: usize = 16 * 1024 * 1024;

const CHUNK_ALIGNMENT: usize = 256 * 1024;
const MAX_ATTEMPTS: usize = 4;
const INITIAL_BACKOFF: Duration = Duration::from_millis(250);
const ERROR_BODY_LIMIT: usize = 2048;

pub(crate) struct GcsResumableClient {
    credentials: GcpCredentialProvider,
    xml_host: String,
    http: Client,
}

impl GcsResumableClient {
    pub(crate) fn new(
        credentials: GcpCredentialProvider,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Self::with_host(credentials, XML_HOST.to_string())
    }

    fn with_host(
        credentials: GcpCredentialProvider,
        xml_host: String,
    ) -> Result<Self, Box<dyn Error + Send + Sync>> {
        // 308 Resume Incomplete is success for a non-final chunk; the default
        // policy would follow it as a redirect and drop Content-Range.
        let http = Client::builder()
            .redirect(Policy::none())
            .connect_timeout(REMOTE_CONNECT_TIMEOUT)
            .http1_only()
            .build()
            .map_err(|e| format!("failed to build GCS resumable HTTP client: {e}"))?;
        Ok(Self {
            credentials,
            xml_host,
            http,
        })
    }

    #[cfg(test)]
    pub(crate) fn for_test(xml_host: impl Into<String>, bearer: impl Into<String>) -> Self {
        use object_store::gcp::GcpCredential;
        use object_store::StaticCredentialProvider;
        let credentials: GcpCredentialProvider =
            std::sync::Arc::new(StaticCredentialProvider::new(GcpCredential {
                bearer: bearer.into(),
            }));
        Self::with_host(credentials, xml_host.into()).expect("test HTTP client")
    }

    #[cfg(test)]
    pub(crate) fn xml_host(&self) -> &str {
        &self.xml_host
    }

    pub(crate) async fn upload(
        &self,
        bucket: &str,
        object_key: &str,
        source_path: &Path,
        total: u64,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        debug_assert_eq!(CHUNK_BYTES % CHUNK_ALIGNMENT, 0);
        info!(
            "Starting GCS resumable upload: '{}' ({} bytes) -> gs://{}/{}",
            source_path.display(),
            total,
            bucket,
            object_key
        );
        let session = self.initiate(bucket, object_key).await?;
        let result = self
            .upload_to_session(&session, object_key, source_path, total)
            .await;
        if result.is_err() {
            self.delete_session(&session).await;
        }
        result?;
        info!(
            "Completed GCS resumable upload: '{}' -> gs://{}/{}",
            source_path.display(),
            bucket,
            object_key
        );
        Ok(())
    }

    async fn initiate(&self, bucket: &str, object_key: &str) -> Result<String, ResumableError> {
        let url = initiate_url(&self.xml_host, bucket, object_key);
        let mut attempt = 0usize;
        loop {
            match self.initiate_once(&url, object_key).await {
                Ok(location) => return Ok(location),
                Err(err) if err.kind == ResumableErrorKind::AccessDenied => return Err(err),
                Err(err)
                    if attempt + 1 >= MAX_ATTEMPTS || err.kind != ResumableErrorKind::Retriable =>
                {
                    return Err(err);
                }
                Err(_) => {
                    tokio::time::sleep(backoff(attempt)).await;
                    attempt += 1;
                }
            }
        }
    }

    async fn initiate_once(&self, url: &str, object_key: &str) -> Result<String, ResumableError> {
        let token = self.bearer().await?;
        let response = self
            .http
            .post(url)
            .header("x-goog-resumable", "start")
            .header(AUTHORIZATION, bearer_header(&token))
            .header(reqwest::header::CONTENT_LENGTH, "0")
            .body(Vec::<u8>::new())
            .send()
            .await
            .map_err(|e| transport_error(object_key, e))?;
        let status = response.status();
        let location = response
            .headers()
            .get(LOCATION)
            .and_then(|v| v.to_str().ok())
            .map(str::to_owned);
        let body = read_error_body(response).await;
        if !status.is_success() {
            return Err(classify_http(object_key, status, &body));
        }
        location.ok_or_else(|| ResumableError::fatal(format!(
            "GCS resumable initiate for object '{object_key}' returned {status} without a Location header"
        )))
    }

    async fn upload_to_session(
        &self,
        session: &str,
        object_key: &str,
        source_path: &Path,
        total: u64,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let mut file = tokio::fs::File::open(source_path)
            .await
            .map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?;
        let mut buf = BytesMut::with_capacity(CHUNK_BYTES);
        let mut offset = 0u64;
        let mut attempt = 0usize;

        loop {
            let result = if total == 0 {
                self.put_chunk(session, object_key, bytes::Bytes::new(), 0, 0)
                    .await
            } else if offset >= total {
                // 308 never completes the object, even when Range covers every byte.
                self.query_offset(session, object_key, total).await
            } else {
                let remaining = total - offset;
                let want = (CHUNK_BYTES as u64).min(remaining) as usize;
                let payload = match read_at(&mut file, &mut buf, offset, want).await {
                    Ok(bytes) => bytes,
                    Err(err) => return Err(err.into()),
                };
                self.put_chunk(session, object_key, payload, offset, total)
                    .await
            };
            match result {
                Ok(PutOutcome::Completed) => return Ok(()),
                Ok(PutOutcome::ResumeAt(next)) => {
                    let progressed = next > offset;
                    offset = next;
                    if progressed && total > 0 {
                        attempt = 0;
                        continue;
                    }
                    attempt += 1;
                    if attempt >= MAX_ATTEMPTS {
                        return Err(ResumableError::fatal(format!(
                            "GCS resumable upload for object '{object_key}' did not complete after {MAX_ATTEMPTS} attempts"
                        ))
                        .into());
                    }
                    tokio::time::sleep(backoff(attempt - 1)).await;
                }
                Err(err) if err.kind == ResumableErrorKind::AccessDenied => {
                    return Err(err.into());
                }
                Err(err)
                    if attempt + 1 >= MAX_ATTEMPTS || err.kind != ResumableErrorKind::Retriable =>
                {
                    return Err(err.into());
                }
                Err(_) => {
                    tokio::time::sleep(backoff(attempt)).await;
                    attempt += 1;
                    if total > 0 {
                        match self.query_offset(session, object_key, total).await {
                            Ok(PutOutcome::Completed) => return Ok(()),
                            Ok(PutOutcome::ResumeAt(next)) => offset = next,
                            Err(_) => {}
                        }
                    }
                }
            }
        }
    }

    async fn put_chunk(
        &self,
        session: &str,
        object_key: &str,
        payload: bytes::Bytes,
        offset: u64,
        total: u64,
    ) -> Result<PutOutcome, ResumableError> {
        let len = payload.len() as u64;
        let token = self.bearer().await?;
        let response = self
            .http
            .put(session)
            .header(AUTHORIZATION, bearer_header(&token))
            .header("Content-Range", content_range(offset, len, total))
            .header(reqwest::header::CONTENT_LENGTH, len.to_string())
            .body(payload)
            .send()
            .await
            .map_err(|e| transport_error(object_key, e))?;
        let status = response.status();
        let range = range_header(&response);
        let body = read_error_body(response).await;
        if status.as_u16() == 308 {
            if let Some(next) = range.as_deref().and_then(parse_range_next_offset) {
                return Ok(PutOutcome::ResumeAt(next));
            }
            // Missing Range: do not assume this PUT committed `len` bytes.
            if total == 0 {
                return Ok(PutOutcome::ResumeAt(0));
            }
            return self.query_offset(session, object_key, total).await;
        }
        if status.as_u16() == 200 || status.as_u16() == 201 {
            return Ok(PutOutcome::Completed);
        }
        Err(classify_http(object_key, status, &body))
    }

    async fn query_offset(
        &self,
        session: &str,
        object_key: &str,
        total: u64,
    ) -> Result<PutOutcome, ResumableError> {
        let token = self.bearer().await?;
        let response = self
            .http
            .put(session)
            .header(AUTHORIZATION, bearer_header(&token))
            .header("Content-Range", format!("bytes */{total}"))
            .header(reqwest::header::CONTENT_LENGTH, "0")
            .body(Vec::<u8>::new())
            .send()
            .await
            .map_err(|e| transport_error(object_key, e))?;
        let status = response.status();
        let range = range_header(&response);
        let body = read_error_body(response).await;
        if status.as_u16() == 200 || status.as_u16() == 201 {
            return Ok(PutOutcome::Completed);
        }
        if status.as_u16() == 308 {
            // A status-query 308 with no Range means nothing is persisted.
            return Ok(PutOutcome::ResumeAt(
                range
                    .as_deref()
                    .and_then(parse_range_next_offset)
                    .unwrap_or(0),
            ));
        }
        Err(classify_http(object_key, status, &body))
    }

    async fn delete_session(&self, session: &str) {
        let Ok(token) = self.bearer().await else {
            return;
        };
        let _ = self
            .http
            .delete(session)
            .header(AUTHORIZATION, bearer_header(&token))
            .header(reqwest::header::CONTENT_LENGTH, "0")
            .send()
            .await;
    }

    async fn bearer(&self) -> Result<String, ResumableError> {
        let cred = object_store::CredentialProvider::get_credential(&*self.credentials)
            .await
            .map_err(|e| ResumableError {
                kind: ResumableErrorKind::Retriable,
                message: format!("GCS credential fetch failed: {e}"),
            })?;
        Ok(cred.bearer.clone())
    }
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum PutOutcome {
    Completed,
    /// Exclusive end of the persisted prefix. Never success by itself.
    ResumeAt(u64),
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ResumableErrorKind {
    AccessDenied,
    Retriable,
    Fatal,
}

#[derive(Debug)]
struct ResumableError {
    kind: ResumableErrorKind,
    message: String,
}

impl ResumableError {
    fn fatal(message: String) -> Self {
        Self {
            kind: ResumableErrorKind::Fatal,
            message,
        }
    }
}

impl fmt::Display for ResumableError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.message)
    }
}

impl Error for ResumableError {}

fn bearer_header(token: &str) -> String {
    format!("Bearer {token}")
}

fn initiate_url(host: &str, bucket: &str, object_key: &str) -> String {
    format!(
        "{}/{}/{}",
        host.trim_end_matches('/'),
        utf8_percent_encode(bucket, NON_ALPHANUMERIC),
        utf8_percent_encode(object_key, NON_ALPHANUMERIC)
    )
}

/// Inclusive `end`. `total == 0` is the XML-API zero-byte finalization form.
fn content_range(start: u64, len: u64, total: u64) -> String {
    if total == 0 {
        "bytes */0".to_string()
    } else if len == 0 {
        format!("bytes */{total}")
    } else {
        let end = start + len - 1;
        format!("bytes {start}-{end}/{total}")
    }
}

fn parse_range_next_offset(header: &str) -> Option<u64> {
    let spec = header.strip_prefix("bytes=")?;
    let last = spec.split(',').next_back()?;
    let end = last.split('-').nth(1)?;
    end.parse::<u64>().ok().map(|end| end.saturating_add(1))
}

fn range_header(response: &reqwest::Response) -> Option<String> {
    response
        .headers()
        .get(reqwest::header::RANGE)
        .and_then(|v| v.to_str().ok())
        .map(str::to_owned)
}

fn backoff(attempt_index: usize) -> Duration {
    let multiplier = 1u32.checked_shl(attempt_index as u32).unwrap_or(u32::MAX);
    INITIAL_BACKOFF.saturating_mul(multiplier)
}

fn transport_error(object_key: &str, err: reqwest::Error) -> ResumableError {
    ResumableError {
        kind: ResumableErrorKind::Retriable,
        message: format!("GCS resumable upload transport error for object '{object_key}': {err}"),
    }
}

fn classify_http(object_key: &str, status: StatusCode, body: &str) -> ResumableError {
    if status.as_u16() == 403 {
        return ResumableError {
            kind: ResumableErrorKind::AccessDenied,
            message: format!(
                "GCS XML resumable upload denied for object '{object_key}' (HTTP {status}): \
                 the principal lacks storage.objects.create. {body}"
            ),
        };
    }
    // 401 AuthenticationRequired is a documented GCS bearer blip (the same
    // token succeeds on retry). 403 AccessDenied is a missing permission and
    // is not retried.
    let kind = if status.as_u16() == 401
        || status.is_server_error()
        || status.as_u16() == 429
        || status.as_u16() == 408
    {
        ResumableErrorKind::Retriable
    } else {
        ResumableErrorKind::Fatal
    };
    ResumableError {
        kind,
        message: format!("GCS resumable upload HTTP {status} for object '{object_key}': {body}"),
    }
}

async fn read_error_body(response: reqwest::Response) -> String {
    match response.bytes().await {
        Ok(bytes) => {
            let slice = &bytes[..bytes.len().min(ERROR_BODY_LIMIT)];
            String::from_utf8_lossy(slice).into_owned()
        }
        Err(_) => String::new(),
    }
}

async fn read_at(
    file: &mut tokio::fs::File,
    buf: &mut BytesMut,
    offset: u64,
    want: usize,
) -> std::io::Result<bytes::Bytes> {
    file.seek(std::io::SeekFrom::Start(offset)).await?;
    buf.clear();
    buf.resize(want, 0);
    file.read_exact(&mut buf[..]).await?;
    Ok(buf.split().freeze())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::backend::{ensure_test_storage_runtime, ObjectStoreBackend, StorageBackend};
    use object_store::memory::InMemory;
    use std::io::{Read, Write};
    use std::net::{TcpListener, TcpStream};
    use std::sync::atomic::{AtomicBool, AtomicUsize, Ordering};
    use std::sync::{Arc, Mutex};
    use std::thread::{self, JoinHandle};
    use std::time::Duration as StdDuration;

    #[test]
    fn content_range_is_inclusive_and_zero_byte_uses_star() {
        assert_eq!(content_range(0, 0, 0), "bytes */0");
        assert_eq!(content_range(0, 1, 1), "bytes 0-0/1");
        assert_eq!(content_range(0, 16, 16), "bytes 0-15/16");
        assert_eq!(
            content_range(0, CHUNK_BYTES as u64, CHUNK_BYTES as u64 + 1),
            format!("bytes 0-{}/{}", CHUNK_BYTES - 1, CHUNK_BYTES as u64 + 1)
        );
        assert_eq!(
            content_range(CHUNK_BYTES as u64, 1, CHUNK_BYTES as u64 + 1),
            format!(
                "bytes {}-{}/{}",
                CHUNK_BYTES,
                CHUNK_BYTES,
                CHUNK_BYTES as u64 + 1
            )
        );
    }

    #[test]
    fn parse_range_next_offset_is_exclusive_end_plus_one() {
        assert_eq!(parse_range_next_offset("bytes=0-15"), Some(16));
        assert_eq!(parse_range_next_offset("bytes=0-0"), Some(1));
        assert_eq!(parse_range_next_offset("bytes="), None);
    }

    #[test]
    fn initiate_url_percent_encodes_slash_in_the_object_key() {
        let url = initiate_url(XML_HOST, "bucket", "nested/dir/file.bin");
        assert!(
            url.starts_with("https://storage.googleapis.com/bucket/"),
            "{url}"
        );
        assert!(url.contains("nested%2Fdir%2Ffile%2Ebin"), "{url}");
        assert!(!url.contains("uploads="), "{url}");
        assert!(!url.contains("/nested/dir/"), "{url}");
    }

    #[test]
    fn access_denied_message_names_objects_create_not_put_multipart() {
        let err = classify_http(
            "logs/run.log",
            StatusCode::FORBIDDEN,
            "<Error><Code>AccessDenied</Code></Error>",
        );
        let msg = err.to_string();
        assert!(msg.contains("storage.objects.create"), "{msg}");
        assert!(msg.contains("logs/run.log"), "{msg}");
        assert!(!msg.contains("put_multipart"), "{msg}");
        assert_eq!(err.kind, ResumableErrorKind::AccessDenied);
    }

    #[test]
    fn authentication_required_401_is_retriable() {
        let err = classify_http(
            "logs/run.log",
            StatusCode::UNAUTHORIZED,
            "<Error><Code>AuthenticationRequired</Code></Error>",
        );
        assert_eq!(err.kind, ResumableErrorKind::Retriable);
        let msg = err.to_string();
        assert!(msg.contains("logs/run.log"), "{msg}");
        assert!(!msg.contains("put_multipart"), "{msg}");
    }

    struct RecordedRequest {
        method: String,
        path: String,
        query: String,
        x_goog_resumable: Option<String>,
        content_range: Option<String>,
        body_len: usize,
    }

    enum ScriptedAction {
        Respond {
            status: u16,
            headers: Vec<(String, String)>,
            body: Vec<u8>,
        },
        Drop,
    }

    struct Recorder {
        addr: std::net::SocketAddr,
        requests: Arc<Mutex<Vec<RecordedRequest>>>,
        stop: Arc<AtomicBool>,
        join: Option<JoinHandle<()>>,
    }

    impl Recorder {
        fn spawn(handler: impl Fn(&RecordedRequest) -> ScriptedAction + Send + 'static) -> Self {
            let listener = TcpListener::bind("127.0.0.1:0").expect("bind recorder");
            listener.set_nonblocking(true).expect("nonblocking accept");
            let addr = listener.local_addr().expect("local addr");
            let requests = Arc::new(Mutex::new(Vec::new()));
            let stop = Arc::new(AtomicBool::new(false));
            let requests_thread = Arc::clone(&requests);
            let stop_thread = Arc::clone(&stop);
            let join = thread::spawn(move || {
                while !stop_thread.load(Ordering::SeqCst) {
                    match listener.accept() {
                        Ok((stream, _)) => {
                            if let Err(err) = handle_connection(stream, &handler, &requests_thread)
                            {
                                if stop_thread.load(Ordering::SeqCst) {
                                    break;
                                }
                                let _ = err;
                            }
                        }
                        Err(err) if err.kind() == std::io::ErrorKind::WouldBlock => {
                            thread::sleep(StdDuration::from_millis(5));
                        }
                        Err(_) => break,
                    }
                }
            });
            Self {
                addr,
                requests,
                stop,
                join: Some(join),
            }
        }

        fn url(&self) -> String {
            format!("http://{}", self.addr)
        }

        fn requests(&self) -> Vec<RecordedRequestSnapshot> {
            self.requests
                .lock()
                .expect("requests lock")
                .iter()
                .map(|r| RecordedRequestSnapshot {
                    method: r.method.clone(),
                    path: r.path.clone(),
                    query: r.query.clone(),
                    x_goog_resumable: r.x_goog_resumable.clone(),
                    content_range: r.content_range.clone(),
                    body_len: r.body_len,
                })
                .collect()
        }
    }

    impl Drop for Recorder {
        fn drop(&mut self) {
            self.stop.store(true, Ordering::SeqCst);
            let _ = TcpStream::connect_timeout(&self.addr, StdDuration::from_millis(50));
            if let Some(join) = self.join.take() {
                let _ = join.join();
            }
        }
    }

    #[derive(Debug, Clone)]
    struct RecordedRequestSnapshot {
        method: String,
        path: String,
        query: String,
        x_goog_resumable: Option<String>,
        content_range: Option<String>,
        body_len: usize,
    }

    fn handle_connection(
        mut stream: TcpStream,
        handler: &impl Fn(&RecordedRequest) -> ScriptedAction,
        requests: &Mutex<Vec<RecordedRequest>>,
    ) -> std::io::Result<()> {
        stream.set_nonblocking(false)?;
        stream.set_nodelay(true)?;
        stream.set_read_timeout(Some(StdDuration::from_secs(30)))?;
        stream.set_write_timeout(Some(StdDuration::from_secs(30)))?;
        let req = read_http_request(&mut stream)?;
        let action = handler(&req);
        requests.lock().expect("requests lock").push(req);
        match action {
            ScriptedAction::Respond {
                status,
                headers,
                body,
            } => write_http_response(&mut stream, status, &headers, &body),
            ScriptedAction::Drop => Ok(()),
        }
    }

    fn read_http_request(stream: &mut TcpStream) -> std::io::Result<RecordedRequest> {
        let mut buf = Vec::new();
        let mut tmp = [0u8; 4096];
        let header_end;
        loop {
            let n = stream.read(&mut tmp)?;
            if n == 0 {
                return Err(std::io::Error::new(
                    std::io::ErrorKind::UnexpectedEof,
                    "eof before headers",
                ));
            }
            buf.extend_from_slice(&tmp[..n]);
            if let Some(pos) = find_double_crlf(&buf) {
                header_end = pos;
                break;
            }
            if buf.len() > 64 * 1024 {
                return Err(std::io::Error::other("headers too large"));
            }
        }
        let header_text = String::from_utf8_lossy(&buf[..header_end]).into_owned();
        let mut lines = header_text.split("\r\n");
        let request_line = lines.next().unwrap_or("");
        let mut parts = request_line.split_whitespace();
        let method = parts.next().unwrap_or("").to_string();
        let target = parts.next().unwrap_or("");
        let (path, query) = match target.split_once('?') {
            Some((path, query)) => (path.to_string(), query.to_string()),
            None => (target.to_string(), String::new()),
        };
        let mut content_length = 0usize;
        let mut expect_continue = false;
        let mut x_goog_resumable = None;
        let mut content_range = None;
        for line in lines {
            let Some((name, value)) = line.split_once(':') else {
                continue;
            };
            let name = name.trim().to_ascii_lowercase();
            let value = value.trim().to_string();
            match name.as_str() {
                "content-length" => content_length = value.parse().unwrap_or(0),
                "expect" => expect_continue = value.to_ascii_lowercase().contains("100-continue"),
                "x-goog-resumable" => x_goog_resumable = Some(value),
                "content-range" => content_range = Some(value),
                _ => {}
            }
        }
        if expect_continue {
            stream.write_all(b"HTTP/1.1 100 Continue\r\n\r\n")?;
            stream.flush()?;
        }
        let mut body_len = buf.len().saturating_sub(header_end + 4);
        if body_len > content_length {
            body_len = content_length;
        }
        let mut remaining = content_length.saturating_sub(body_len);
        let mut discard = [0u8; 64 * 1024];
        while remaining > 0 {
            let nread = remaining.min(discard.len());
            let n = stream.read(&mut discard[..nread])?;
            if n == 0 {
                break;
            }
            remaining -= n;
            body_len += n;
        }
        Ok(RecordedRequest {
            method,
            path,
            query,
            x_goog_resumable,
            content_range,
            body_len,
        })
    }

    fn find_double_crlf(buf: &[u8]) -> Option<usize> {
        buf.windows(4).position(|w| w == b"\r\n\r\n")
    }

    fn write_http_response(
        stream: &mut TcpStream,
        status: u16,
        headers: &[(String, String)],
        body: &[u8],
    ) -> std::io::Result<()> {
        let reason = match status {
            200 => "OK",
            201 => "Created",
            204 => "No Content",
            308 => "Resume Incomplete",
            403 => "Forbidden",
            500 => "Internal Server Error",
            _ => "OK",
        };
        let mut out = format!("HTTP/1.1 {status} {reason}\r\nConnection: close\r\n");
        let mut has_len = false;
        for (name, value) in headers {
            if name.eq_ignore_ascii_case("content-length") {
                has_len = true;
            }
            out.push_str(&format!("{name}: {value}\r\n"));
        }
        if !has_len {
            out.push_str(&format!("Content-Length: {}\r\n", body.len()));
        }
        out.push_str("\r\n");
        stream.write_all(out.as_bytes())?;
        if !body.is_empty() {
            stream.write_all(body)?;
        }
        stream.flush()
    }

    fn session_location(host: &str) -> String {
        format!("{host}/upload-session")
    }

    fn happy_handler(host: String) -> impl Fn(&RecordedRequest) -> ScriptedAction {
        move |req: &RecordedRequest| {
            if req.method == "POST" {
                return ScriptedAction::Respond {
                    status: 201,
                    headers: vec![("Location".into(), session_location(&host))],
                    body: Vec::new(),
                };
            }
            if req.method == "DELETE" {
                return ScriptedAction::Respond {
                    status: 204,
                    headers: Vec::new(),
                    body: Vec::new(),
                };
            }
            let range = req.content_range.as_deref().unwrap_or("");
            let total = range.rsplit('/').next().and_then(|s| s.parse::<u64>().ok());
            // `bytes */0` is zero-byte finalization, not a status query.
            if range.contains("*/") && !range.ends_with("*/0") {
                return ScriptedAction::Respond {
                    status: 308,
                    headers: vec![("Range".into(), "bytes=0-0".into())],
                    body: Vec::new(),
                };
            }
            if range.ends_with("*/0") {
                return ScriptedAction::Respond {
                    status: 200,
                    headers: Vec::new(),
                    body: Vec::new(),
                };
            }
            let end_inclusive = range
                .split('-')
                .nth(1)
                .and_then(|s| s.split('/').next())
                .and_then(|s| s.parse::<u64>().ok());
            let complete = match (end_inclusive, total) {
                (Some(end), Some(t)) => end + 1 >= t,
                _ => req.body_len == 0,
            };
            if complete {
                ScriptedAction::Respond {
                    status: 200,
                    headers: Vec::new(),
                    body: Vec::new(),
                }
            } else {
                let end = end_inclusive.unwrap_or(0);
                ScriptedAction::Respond {
                    status: 308,
                    headers: vec![("Range".into(), format!("bytes=0-{end}"))],
                    body: Vec::new(),
                }
            }
        }
    }

    fn write_temp(bytes: &[u8]) -> (tempfile::TempDir, std::path::PathBuf) {
        let dir = tempfile::tempdir().unwrap();
        let path = dir.path().join("spool.bin");
        std::fs::write(&path, bytes).unwrap();
        (dir, path)
    }

    fn upload(client: &GcsResumableClient, key: &str, path: &Path) {
        ensure_test_storage_runtime().block_on(async {
            let total = std::fs::metadata(path).unwrap().len();
            client
                .upload("bucket", key, path, total)
                .await
                .expect("upload");
        });
    }

    #[test]
    fn resumable_initiate_has_no_uploads_query() {
        let host_holder = Arc::new(Mutex::new(String::new()));
        let recorder = Recorder::spawn({
            let host_holder = Arc::clone(&host_holder);
            move |req| {
                let host = host_holder.lock().unwrap().clone();
                happy_handler(host)(req)
            }
        });
        *host_holder.lock().unwrap() = recorder.url();
        let client = GcsResumableClient::for_test(recorder.url(), "test-token");
        let (_dir, path) = write_temp(b"hello-resumable");
        upload(&client, "logs/run.log", &path);

        let requests = recorder.requests();
        let initiate = requests
            .iter()
            .find(|r| r.method == "POST")
            .expect("initiate POST");
        assert_eq!(initiate.x_goog_resumable.as_deref(), Some("start"));
        assert!(
            !initiate.query.contains("uploads"),
            "initiate must not use XML multipart: {:?}",
            initiate.query
        );
        assert_eq!(initiate.body_len, 0);
        assert!(
            initiate.path.contains("logs%2Frun"),
            "object key slash must stay percent-encoded: {}",
            initiate.path
        );
        assert!(
            !initiate.path.contains("/logs/run"),
            "reqwest must not decode %2F into a path segment: {}",
            initiate.path
        );
        let puts: Vec<_> = requests.iter().filter(|r| r.method == "PUT").collect();
        assert_eq!(puts.len(), 1);
        assert_eq!(puts[0].body_len, b"hello-resumable".len());
        assert_eq!(puts[0].content_range.as_deref(), Some("bytes 0-14/15"));
        assert_eq!(puts[0].path, "/upload-session");
    }

    #[test]
    fn zero_byte_object_finalizes_with_star_range() {
        let host_holder = Arc::new(Mutex::new(String::new()));
        let recorder = Recorder::spawn({
            let host_holder = Arc::clone(&host_holder);
            move |req| happy_handler(host_holder.lock().unwrap().clone())(req)
        });
        *host_holder.lock().unwrap() = recorder.url();
        let client = GcsResumableClient::for_test(recorder.url(), "test-token");
        let (_dir, path) = write_temp(b"");
        upload(&client, "empty.bin", &path);
        let puts: Vec<_> = recorder
            .requests()
            .into_iter()
            .filter(|r| r.method == "PUT")
            .collect();
        assert_eq!(puts.len(), 1);
        assert_eq!(puts[0].body_len, 0);
        assert_eq!(puts[0].content_range.as_deref(), Some("bytes */0"));
    }

    fn content_range_start(range: &str) -> Option<u64> {
        let spec = range.strip_prefix("bytes ")?;
        if spec.starts_with('*') {
            return None;
        }
        spec.split('-').next()?.parse().ok()
    }

    fn is_status_query(range: &str) -> bool {
        range.contains("*/") && !range.ends_with("*/0")
    }

    #[test]
    fn intermediate_308_short_range_advances_only_to_range_end() {
        const COMMITTED: u64 = CHUNK_ALIGNMENT as u64;
        let host_holder = Arc::new(Mutex::new(String::new()));
        let first_full_chunk = Arc::new(AtomicUsize::new(0));
        let recorder = Recorder::spawn({
            let host_holder = Arc::clone(&host_holder);
            let first_full_chunk = Arc::clone(&first_full_chunk);
            move |req| {
                if req.method == "POST" {
                    return ScriptedAction::Respond {
                        status: 201,
                        headers: vec![(
                            "Location".into(),
                            session_location(&host_holder.lock().unwrap()),
                        )],
                        body: Vec::new(),
                    };
                }
                let range = req.content_range.as_deref().unwrap_or("");
                if is_status_query(range) {
                    return ScriptedAction::Respond {
                        status: 308,
                        headers: vec![("Range".into(), format!("bytes=0-{}", COMMITTED - 1))],
                        body: Vec::new(),
                    };
                }
                let start = content_range_start(range).unwrap_or(0);
                if req.body_len == CHUNK_BYTES
                    && start == 0
                    && first_full_chunk.fetch_add(1, Ordering::SeqCst) == 0
                {
                    return ScriptedAction::Respond {
                        status: 308,
                        headers: vec![("Range".into(), format!("bytes=0-{}", COMMITTED - 1))],
                        body: Vec::new(),
                    };
                }
                let end_inclusive = range
                    .split('-')
                    .nth(1)
                    .and_then(|s| s.split('/').next())
                    .and_then(|s| s.parse::<u64>().ok())
                    .unwrap_or(0);
                let total = range.rsplit('/').next().and_then(|s| s.parse::<u64>().ok());
                if total.is_some_and(|t| end_inclusive + 1 >= t) {
                    ScriptedAction::Respond {
                        status: 200,
                        headers: Vec::new(),
                        body: Vec::new(),
                    }
                } else {
                    ScriptedAction::Respond {
                        status: 308,
                        headers: vec![("Range".into(), format!("bytes=0-{end_inclusive}"))],
                        body: Vec::new(),
                    }
                }
            }
        });
        *host_holder.lock().unwrap() = recorder.url();
        let client = GcsResumableClient::for_test(recorder.url(), "test-token");
        let total = CHUNK_BYTES + 1;
        let (_dir, path) = write_temp(&vec![0xABu8; total]);
        upload(&client, "out/big.bin", &path);

        let data_puts: Vec<_> = recorder
            .requests()
            .into_iter()
            .filter(|r| r.method == "PUT" && r.body_len > 0)
            .collect();
        assert!(
            data_puts.len() >= 2,
            "a short 308 must be followed by another data PUT: {data_puts:?}"
        );
        assert_eq!(data_puts[0].body_len, CHUNK_BYTES);
        let second_start = data_puts[1]
            .content_range
            .as_deref()
            .and_then(content_range_start)
            .expect("second PUT Content-Range");
        assert_eq!(
            second_start, COMMITTED,
            "must resume at Range end+1 ({COMMITTED}), not skip to {}: {:?}",
            CHUNK_BYTES, data_puts[1].content_range
        );
        assert_ne!(
            second_start, CHUNK_BYTES as u64,
            "must not treat the uncommitted tail of the first PUT as stored"
        );
    }

    #[test]
    fn completing_308_does_not_succeed_until_200() {
        let host_holder = Arc::new(Mutex::new(String::new()));
        let data_puts = Arc::new(AtomicUsize::new(0));
        let recorder = Recorder::spawn({
            let host_holder = Arc::clone(&host_holder);
            let data_puts = Arc::clone(&data_puts);
            move |req| {
                if req.method == "POST" {
                    return ScriptedAction::Respond {
                        status: 201,
                        headers: vec![(
                            "Location".into(),
                            session_location(&host_holder.lock().unwrap()),
                        )],
                        body: Vec::new(),
                    };
                }
                let range = req.content_range.as_deref().unwrap_or("");
                if is_status_query(range) {
                    return ScriptedAction::Respond {
                        status: 200,
                        headers: Vec::new(),
                        body: Vec::new(),
                    };
                }
                if data_puts.fetch_add(1, Ordering::SeqCst) == 0 {
                    return ScriptedAction::Respond {
                        status: 308,
                        headers: vec![("Range".into(), "bytes=0-14".into())],
                        body: Vec::new(),
                    };
                }
                ScriptedAction::Respond {
                    status: 200,
                    headers: Vec::new(),
                    body: Vec::new(),
                }
            }
        });
        *host_holder.lock().unwrap() = recorder.url();
        let client = GcsResumableClient::for_test(recorder.url(), "test-token");
        let (_dir, path) = write_temp(b"hello-resumable");
        upload(&client, "logs/run.log", &path);
        let puts: Vec<_> = recorder
            .requests()
            .into_iter()
            .filter(|r| r.method == "PUT")
            .collect();
        assert!(
            puts.len() >= 2,
            "a 308 on the completing PUT must query or retry, not return Ok: {puts:?}"
        );
        assert_eq!(puts[0].content_range.as_deref(), Some("bytes 0-14/15"));
        assert!(
            puts.iter()
                .any(|p| p.content_range.as_deref().is_some_and(is_status_query)
                    || puts.iter().filter(|p| p.body_len > 0).count() >= 2),
            "completion must be a later 200/201, via status query or retry: {puts:?}"
        );
    }

    #[test]
    fn zero_byte_308_is_not_success_until_200() {
        let host_holder = Arc::new(Mutex::new(String::new()));
        let finals = Arc::new(AtomicUsize::new(0));
        let recorder = Recorder::spawn({
            let host_holder = Arc::clone(&host_holder);
            let finals = Arc::clone(&finals);
            move |req| {
                if req.method == "POST" {
                    return ScriptedAction::Respond {
                        status: 201,
                        headers: vec![(
                            "Location".into(),
                            session_location(&host_holder.lock().unwrap()),
                        )],
                        body: Vec::new(),
                    };
                }
                if req.content_range.as_deref() == Some("bytes */0") {
                    if finals.fetch_add(1, Ordering::SeqCst) == 0 {
                        return ScriptedAction::Respond {
                            status: 308,
                            headers: Vec::new(),
                            body: Vec::new(),
                        };
                    }
                    return ScriptedAction::Respond {
                        status: 200,
                        headers: Vec::new(),
                        body: Vec::new(),
                    };
                }
                ScriptedAction::Drop
            }
        });
        *host_holder.lock().unwrap() = recorder.url();
        let client = GcsResumableClient::for_test(recorder.url(), "test-token");
        let (_dir, path) = write_temp(b"");
        upload(&client, "empty.bin", &path);
        let puts: Vec<_> = recorder
            .requests()
            .into_iter()
            .filter(|r| r.method == "PUT")
            .collect();
        assert!(
            puts.iter()
                .filter(|p| p.content_range.as_deref() == Some("bytes */0"))
                .count()
                >= 2,
            "bytes */0 returning 308 must be retried until 200/201: {puts:?}"
        );
        assert_eq!(finals.load(Ordering::SeqCst), 2);
    }

    #[test]
    fn payload_over_chunk_is_split_and_never_one_body() {
        let host_holder = Arc::new(Mutex::new(String::new()));
        let recorder = Recorder::spawn({
            let host_holder = Arc::clone(&host_holder);
            move |req| happy_handler(host_holder.lock().unwrap().clone())(req)
        });
        *host_holder.lock().unwrap() = recorder.url();
        let client = GcsResumableClient::for_test(recorder.url(), "test-token");
        let total = CHUNK_BYTES + 1;
        let payload = vec![0xABu8; total];
        let (_dir, path) = write_temp(&payload);
        upload(&client, "out/big.bin", &path);

        let puts: Vec<_> = recorder
            .requests()
            .into_iter()
            .filter(|r| r.method == "PUT")
            .collect();
        assert_eq!(puts.len(), 2, "16 MiB + 1 must be two chunks: {puts:?}");
        assert_eq!(puts[0].body_len, CHUNK_BYTES);
        assert_eq!(puts[0].body_len % CHUNK_ALIGNMENT, 0);
        assert_eq!(puts[1].body_len, 1);
        assert!(
            puts.iter().all(|p| p.body_len <= CHUNK_BYTES),
            "no chunk may exceed 16 MiB: {puts:?}"
        );
        assert_ne!(
            puts[0].body_len, total,
            "the caller must not PUT the whole object as one Vec"
        );
        let first = content_range(0, CHUNK_BYTES as u64, total as u64);
        let second = content_range(CHUNK_BYTES as u64, 1, total as u64);
        assert_eq!(puts[0].content_range.as_deref(), Some(first.as_str()));
        assert_eq!(puts[1].content_range.as_deref(), Some(second.as_str()));
    }

    #[test]
    fn payload_of_exactly_one_chunk_is_a_single_put() {
        let host_holder = Arc::new(Mutex::new(String::new()));
        let recorder = Recorder::spawn({
            let host_holder = Arc::clone(&host_holder);
            move |req| happy_handler(host_holder.lock().unwrap().clone())(req)
        });
        *host_holder.lock().unwrap() = recorder.url();
        let client = GcsResumableClient::for_test(recorder.url(), "test-token");
        let payload = vec![0xCDu8; CHUNK_BYTES];
        let (_dir, path) = write_temp(&payload);
        upload(&client, "out/exact.bin", &path);
        let puts: Vec<_> = recorder
            .requests()
            .into_iter()
            .filter(|r| r.method == "PUT")
            .collect();
        assert_eq!(puts.len(), 1);
        assert_eq!(puts[0].body_len, CHUNK_BYTES);
        let range = content_range(0, CHUNK_BYTES as u64, CHUNK_BYTES as u64);
        assert_eq!(puts[0].content_range.as_deref(), Some(range.as_str()));
    }

    #[test]
    fn resumable_403_is_not_retried_and_does_not_mention_put_multipart() {
        let posts = Arc::new(AtomicUsize::new(0));
        let recorder = Recorder::spawn({
            let posts = Arc::clone(&posts);
            move |req| {
                if req.method == "POST" {
                    posts.fetch_add(1, Ordering::SeqCst);
                    return ScriptedAction::Respond {
                        status: 403,
                        headers: Vec::new(),
                        body: b"<Error><Code>AccessDenied</Code><Message>Access denied.</Message></Error>"
                            .to_vec(),
                    };
                }
                ScriptedAction::Drop
            }
        });
        let client = GcsResumableClient::for_test(recorder.url(), "test-token");
        let (_dir, path) = write_temp(b"nope");
        let err = ensure_test_storage_runtime().block_on(async {
            client
                .upload("bucket", "logs/run.log", &path, 4)
                .await
                .expect_err("403 must surface")
        });
        let msg = err.to_string();
        assert!(msg.contains("storage.objects.create"), "{msg}");
        assert!(msg.contains("logs/run.log"), "{msg}");
        assert!(!msg.contains("put_multipart"), "{msg}");
        assert_eq!(
            posts.load(Ordering::SeqCst),
            1,
            "403 AccessDenied must not retry"
        );
    }

    #[test]
    fn resumable_401_on_initiate_then_201_succeeds() {
        let posts = Arc::new(AtomicUsize::new(0));
        let host_holder = Arc::new(Mutex::new(String::new()));
        let recorder = Recorder::spawn({
            let posts = Arc::clone(&posts);
            let host_holder = Arc::clone(&host_holder);
            move |req| {
                if req.method == "POST" {
                    let n = posts.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        return ScriptedAction::Respond {
                            status: 401,
                            headers: Vec::new(),
                            body: b"<Error><Code>AuthenticationRequired</Code><Message>Authentication required.</Message></Error>"
                                .to_vec(),
                        };
                    }
                }
                happy_handler(host_holder.lock().unwrap().clone())(req)
            }
        });
        *host_holder.lock().unwrap() = recorder.url();
        let client = GcsResumableClient::for_test(recorder.url(), "test-token");
        let (_dir, path) = write_temp(b"retry-401");
        upload(&client, "out/ok.bin", &path);
        assert!(
            posts.load(Ordering::SeqCst) >= 2,
            "a 401 AuthenticationRequired blip must be retried"
        );
        assert!(
            recorder
                .requests()
                .iter()
                .any(|r| r.method == "POST" && r.x_goog_resumable.as_deref() == Some("start")),
            "the retried initiate must still be resumable, not POST ?uploads="
        );
    }

    #[test]
    fn resumable_5xx_on_initiate_is_retried() {
        let posts = Arc::new(AtomicUsize::new(0));
        let host_holder = Arc::new(Mutex::new(String::new()));
        let recorder = Recorder::spawn({
            let posts = Arc::clone(&posts);
            let host_holder = Arc::clone(&host_holder);
            move |req| {
                if req.method == "POST" {
                    let n = posts.fetch_add(1, Ordering::SeqCst);
                    if n == 0 {
                        return ScriptedAction::Respond {
                            status: 500,
                            headers: Vec::new(),
                            body: b"unavailable".to_vec(),
                        };
                    }
                }
                happy_handler(host_holder.lock().unwrap().clone())(req)
            }
        });
        *host_holder.lock().unwrap() = recorder.url();
        let client = GcsResumableClient::for_test(recorder.url(), "test-token");
        let (_dir, path) = write_temp(b"retry-me");
        upload(&client, "out/ok.bin", &path);
        assert!(posts.load(Ordering::SeqCst) >= 2);
    }

    #[test]
    fn copy_file_from_local_on_gcs_backend_uses_resumable_not_store_multipart() {
        let host_holder = Arc::new(Mutex::new(String::new()));
        let recorder = Recorder::spawn({
            let host_holder = Arc::clone(&host_holder);
            move |req| happy_handler(host_holder.lock().unwrap().clone())(req)
        });
        *host_holder.lock().unwrap() = recorder.url();
        ensure_test_storage_runtime();
        let store = Arc::new(InMemory::new());
        let backend = ObjectStoreBackend::from_gcs_resumable_for_test(
            "gs://bucket",
            store.clone(),
            GcsResumableClient::for_test(recorder.url(), "test-token"),
        );
        let (_dir, path) = write_temp(b"spool-bytes");
        backend
            .copy_file_from_local(&path, "out/spool.bin")
            .unwrap();

        let requests = recorder.requests();
        assert!(
            requests.iter().any(|r| r.method == "POST"
                && r.x_goog_resumable.as_deref() == Some("start")
                && !r.query.contains("uploads")),
            "production gs:// copy must initiate resumable: {requests:?}"
        );
        assert!(
            requests
                .iter()
                .any(|r| r.method == "PUT" && r.content_range.is_some()),
            "production gs:// copy must PUT chunks: {requests:?}"
        );
        ensure_test_storage_runtime().block_on(async {
            use futures::StreamExt;
            use object_store::ObjectStore;
            let listed: Vec<_> = store
                .list(None)
                .map(|m| m.expect("list").location)
                .collect()
                .await;
            assert!(
                listed.is_empty(),
                "resumable publish must not also put_multipart into the type-erased store: {listed:?}"
            );
        });
    }
}
