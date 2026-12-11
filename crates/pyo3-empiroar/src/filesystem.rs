//! PyO3 `_FilesystemSpec` class and `extract_filesystem_spec` free function.

use std::collections::HashMap;

use empiroar::storage::{parse_remote, Scheme, REMOTE_CONNECT_TIMEOUT};
use pyo3::prelude::*;

/// Storage scheme exposed to Python — the single scheme discriminant crossing
/// the boundary.
///
/// Mirrors [`Scheme`] and delegates its `uri_prefix` to it, so Python dispatches
/// on the scheme identity and reads the scheme literal from here rather than
/// re-encoding `"gs://"`/`"s3://"` itself. The scheme literals stay owned by the
/// `empiroar-storage` crate ([`Scheme::uri_prefix`]).
#[pyclass(eq, eq_int, name = "Scheme", skip_from_py_object)]
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum PyScheme {
    Local,
    Gcs,
    S3,
}

impl From<Scheme> for PyScheme {
    fn from(scheme: Scheme) -> Self {
        match scheme {
            Scheme::Local => PyScheme::Local,
            Scheme::Gcs => PyScheme::Gcs,
            Scheme::S3 => PyScheme::S3,
        }
    }
}

impl From<PyScheme> for Scheme {
    fn from(scheme: PyScheme) -> Self {
        match scheme {
            PyScheme::Local => Scheme::Local,
            PyScheme::Gcs => Scheme::Gcs,
            PyScheme::S3 => Scheme::S3,
        }
    }
}

#[pymethods]
impl PyScheme {
    /// Scheme URI prefix (`"gs://"`/`"s3://"`); `None` for local paths.
    ///
    /// Delegates to [`Scheme::uri_prefix`], the single source of truth for scheme
    /// literals, mapping its empty-string local sentinel to `None`.
    #[getter]
    fn uri_prefix(&self) -> Option<String> {
        let prefix = Scheme::from(*self).uri_prefix();
        (!prefix.is_empty()).then(|| prefix.to_string())
    }

    fn __repr__(&self) -> String {
        format!("Scheme.{self:?}")
    }
}

/// Filesystem specification exposed to Python.
///
/// Describes how to connect to the storage backend where empiroar writes its
/// output.  Python callers use this to open the same storage location with
/// their own client (e.g. `gcsfs`, `fsspec`, `boto3`).
#[pyclass]
pub struct _FilesystemSpec {
    /// Storage scheme; the single source of truth for both the dispatch
    /// discriminant and (via [`PyScheme::uri_prefix`]) the scheme literal.
    #[pyo3(get)]
    pub scheme: PyScheme,
    /// Remote object-store bucket name; `None` for local paths.
    #[pyo3(get)]
    pub bucket: Option<String>,
    /// Root prefix within the bucket, or the full local path.
    #[pyo3(get)]
    pub root_prefix: String,
    /// Client options (e.g. `{"connect_timeout": "30s"}` for remote stores).
    #[pyo3(get)]
    pub client_options: HashMap<String, String>,
}

#[pymethods]
impl _FilesystemSpec {
    fn __repr__(&self) -> String {
        format!(
            "_FilesystemSpec(scheme={:?}, bucket={:?}, root_prefix={:?})",
            self.scheme, self.bucket, self.root_prefix
        )
    }
}

/// Parse a path string into its filesystem components without any PyO3 overhead.
///
/// Returns `(scheme, bucket, root_prefix, client_options)`.
///
/// This is the pure-Rust core of `extract_filesystem_spec`, extracted so that
/// unit tests can call it without needing the Python GIL. Scheme detection and
/// the bucket/prefix split delegate to [`empiroar::storage::parse_remote`]/
/// [`Scheme`], the single source of truth shared with the Rust storage backend,
/// so the Python boundary cannot drift from it.
pub(crate) fn parse_filesystem_spec(
    path: &str,
) -> (PyScheme, Option<String>, String, HashMap<String, String>) {
    match parse_remote(path) {
        Some(location) => {
            let mut client_options = HashMap::new();
            client_options.insert(
                "connect_timeout".to_string(),
                format!("{}s", REMOTE_CONNECT_TIMEOUT.as_secs()),
            );

            (
                location.scheme.into(),
                Some(location.bucket),
                location.prefix,
                client_options,
            )
        }
        None => (PyScheme::Local, None, path.to_string(), HashMap::new()),
    }
}

/// Construct a `_FilesystemSpec` from an output path string.
///
/// For remote paths (`gs://bucket/prefix`, `s3://bucket/prefix`):
///   - `scheme = Scheme.Gcs` or `Scheme.S3` per the scheme
///   - `bucket` = the bucket name
///   - `root_prefix` = everything after the first `/` (empty string if none)
///   - `client_options = {"connect_timeout": "30s"}`
///
/// For all other paths (treated as local):
///   - `scheme = Scheme.Local`
///   - `bucket = None`
///   - `root_prefix` = the path as given
///   - `client_options` = `{}`
#[pyfunction]
pub fn extract_filesystem_spec(path: &str) -> _FilesystemSpec {
    let (scheme, bucket, root_prefix, client_options) = parse_filesystem_spec(path);
    _FilesystemSpec {
        scheme,
        bucket,
        root_prefix,
        client_options,
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn test_gcs_path_returns_gcs_scheme_and_bucket() {
        let (scheme, bucket, root_prefix, client_options) =
            parse_filesystem_spec("gs://bucket/some/prefix");
        assert_eq!(scheme, PyScheme::Gcs);
        assert_eq!(scheme.uri_prefix(), Some("gs://".to_string()));
        assert_eq!(bucket, Some("bucket".to_string()));
        assert_eq!(root_prefix, "some/prefix");
        assert_eq!(
            client_options.get("connect_timeout"),
            Some(&"30s".to_string())
        );
    }

    #[test]
    fn test_s3_path_returns_s3_scheme_and_bucket() {
        let (scheme, bucket, root_prefix, client_options) =
            parse_filesystem_spec("s3://bucket/some/prefix");
        assert_eq!(scheme, PyScheme::S3);
        assert_eq!(scheme.uri_prefix(), Some("s3://".to_string()));
        assert_eq!(bucket, Some("bucket".to_string()));
        assert_eq!(root_prefix, "some/prefix");
        assert_eq!(
            client_options.get("connect_timeout"),
            Some(&"30s".to_string())
        );
    }

    #[test]
    fn test_local_path_returns_local_scheme() {
        let (scheme, bucket, root_prefix, client_options) = parse_filesystem_spec("/local/path");
        assert_eq!(scheme, PyScheme::Local);
        assert_eq!(scheme.uri_prefix(), None);
        assert_eq!(bucket, None);
        assert_eq!(root_prefix, "/local/path");
        assert!(client_options.is_empty());
    }

    #[test]
    fn test_remote_connect_timeout_matches_storage_crate_constant() {
        // empiroar_storage::REMOTE_CONNECT_TIMEOUT = Duration::from_secs(30) → "30s",
        // reported identically for every remote scheme.
        let (_, _, _, client_options) = parse_filesystem_spec("gs://my-bucket/data");
        assert_eq!(
            client_options.get("connect_timeout"),
            Some(&"30s".to_string())
        );
    }
}
