//! URI scheme parsing for storage paths.
//!
//! Single source of truth for deciding whether a path targets the local
//! filesystem or a remote object store, and for splitting a remote URI into its
//! `scheme://bucket/prefix` parts. Modules should not match
//! `path.starts_with("gs://")` inline; they route through [`scheme_of`],
//! [`is_remote`], or [`parse_remote`] so adding a new scheme is a one-line
//! change here rather than an edit scattered across caller crates.

/// Storage scheme parsed from a path/URI.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum Scheme {
    /// Local filesystem path (anything without a recognized remote scheme).
    Local,
    /// Google Cloud Storage (`gs://`).
    Gcs,
    /// AWS S3 or an S3-compatible store (`s3://`).
    S3,
}

impl Scheme {
    /// The `scheme://` URI prefix for remote schemes; empty for [`Scheme::Local`].
    pub fn uri_prefix(self) -> &'static str {
        match self {
            Scheme::Local => "",
            Scheme::Gcs => "gs://",
            Scheme::S3 => "s3://",
        }
    }

    /// True for any non-local scheme.
    pub fn is_remote(self) -> bool {
        !matches!(self, Scheme::Local)
    }
}

/// A parsed remote object-store location: `scheme://bucket/prefix`.
///
/// `scheme` is always a remote scheme (never [`Scheme::Local`]). `prefix` may be
/// empty and never carries a trailing slash.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct RemoteLocation {
    pub scheme: Scheme,
    pub bucket: String,
    pub prefix: String,
}

impl RemoteLocation {
    /// The bucket key `uri` names, or `None` when `uri` is not a URI in this
    /// location's scheme and bucket. The key is exact, never relative to
    /// `prefix`; `scheme://bucket` and `scheme://bucket/` name the empty key.
    pub(crate) fn key_of<'a>(&self, uri: &'a str) -> Option<&'a str> {
        let rest = uri.strip_prefix(self.scheme.uri_prefix())?;
        let bucket = rest.split_once('/').map_or(rest, |(bucket, _)| bucket);
        (bucket == self.bucket).then(|| strip_scheme_and_bucket(uri))
    }
}

impl std::fmt::Display for RemoteLocation {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        write!(f, "{}{}", self.scheme.uri_prefix(), self.bucket)?;
        if !self.prefix.is_empty() {
            write!(f, "/{}", self.prefix)?;
        }
        Ok(())
    }
}

/// Classify a path by scheme. Anything that is not a recognized remote URI is
/// treated as a local filesystem path.
pub fn scheme_of(path: &str) -> Scheme {
    if path.starts_with(Scheme::Gcs.uri_prefix()) {
        Scheme::Gcs
    } else if path.starts_with(Scheme::S3.uri_prefix()) {
        Scheme::S3
    } else {
        Scheme::Local
    }
}

/// True when `path` targets a remote object store rather than the local
/// filesystem.
pub fn is_remote(path: &str) -> bool {
    scheme_of(path).is_remote()
}

/// Split a remote `scheme://bucket/prefix` URI into its parts.
///
/// Returns `None` for local paths. The returned `prefix` is everything after the
/// bucket with any trailing slash trimmed (empty when the URI is just
/// `scheme://bucket`).
pub fn parse_remote(path: &str) -> Option<RemoteLocation> {
    let scheme = scheme_of(path);
    let uri_prefix = scheme.uri_prefix();
    if uri_prefix.is_empty() {
        return None;
    }
    let rest = path.strip_prefix(uri_prefix)?;
    let mut parts = rest.splitn(2, '/');
    let bucket = parts.next().unwrap_or("").to_string();
    let prefix = parts
        .next()
        .map(|s| s.trim_end_matches('/'))
        .unwrap_or("")
        .to_string();
    Some(RemoteLocation {
        scheme,
        bucket,
        prefix,
    })
}

/// File key in, parent key out.
///
/// Only `gs://` and `s3://` are split as URIs ([`scheme_of`]). Every other
/// string, including `memory://` and `file://`, is split on `/` and is not
/// returned as a `scheme://` parent. [`std::path::Path`] keeps `memory://bucket`
/// as the parent of `memory://bucket/key`, and `PathBuf::from` of a `memory:`
/// parent creates a local directory. A bare name, or a remote URI with no
/// key, resolves to `.`, which is a sentinel, not a parent.
///
/// This helper trims a trailing slash, then returns the parent of what remains.
/// `gs://bucket/dir/exp.vcf/` parents to `gs://bucket/dir`. `gs://bucket/dir/`
/// parents to `gs://bucket`, not to itself. A caller that already has a
/// directory trims its own slash and does not call this: partitioned `ld`
/// output does that in `ld_report_output_root`. Local [`Path`] drops a trailing
/// slash the same way.
///
/// The run log and a single-file sidecar both need this parent. Opening either
/// on the file path itself creates `pairs.parquet/logs/` and turns the result
/// path into a directory.
pub fn parent_dir(uri: &str) -> String {
    let uri = uri.trim_end_matches('/');
    if uri.is_empty() {
        return ".".to_string();
    }
    let parent = if is_remote(uri) {
        let scheme_at = uri.find("://").expect("remote URI has a scheme");
        let rest = &uri[scheme_at + 3..];
        rest.rfind('/')
            .filter(|&slash| slash > 0)
            .map(|slash| uri[..scheme_at + 3 + slash].to_string())
    } else if uri.contains("://") {
        // Not a storage URI. Do not hand it to Path: the parent of
        // `memory://bucket/key` is still `memory://bucket`.
        uri.rfind('/')
            .filter(|&slash| slash > 0)
            .map(|slash| uri[..slash].to_string())
            .filter(|parent| !parent.contains("://"))
    } else {
        std::path::Path::new(uri)
            .parent()
            .filter(|parent| !parent.as_os_str().is_empty())
            .map(|parent| parent.to_string_lossy().into_owned())
    };
    parent.unwrap_or_else(|| ".".to_string())
}

/// Strip a leading `scheme://bucket/` from an object key, returning the key
/// relative to the bucket. Non-remote paths are returned unchanged.
///
/// Unlike [`parse_remote`], this preserves a trailing slash on the key so that
/// directory-style paths round-trip. `scheme://bucket` (no key) yields `""`.
pub fn strip_scheme_and_bucket(path: &str) -> &str {
    let scheme = scheme_of(path);
    let uri_prefix = scheme.uri_prefix();
    if uri_prefix.is_empty() {
        return path;
    }
    let rest = &path[uri_prefix.len()..];
    match rest.find('/') {
        Some(idx) => &rest[idx + 1..],
        None => "",
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn parent_dir_of_local_paths_and_object_uris() {
        assert_eq!(parent_dir("exp.vcf"), ".");
        assert_eq!(parent_dir("out/exp.vcf"), "out");
        assert_eq!(parent_dir("/data/pairs.parquet"), "/data");
        assert_eq!(parent_dir("/data/pairs.parquet/"), "/data");
        assert_eq!(parent_dir("/exp.vcf"), "/");
        assert_eq!(parent_dir("gs://bucket/dir/exp.vcf.gz"), "gs://bucket/dir");
        assert_eq!(parent_dir("gs://bucket/dir/exp.vcf"), "gs://bucket/dir");
        assert_eq!(parent_dir("gs://bucket/dir/exp.vcf/"), "gs://bucket/dir");
        assert_eq!(parent_dir("s3://bucket/exp"), "s3://bucket");
        assert_eq!(parent_dir("s3://bucket/exp/"), "s3://bucket");
        assert_eq!(parent_dir("gs://bucket"), ".");
        assert_eq!(parent_dir("gs://bucket/"), ".");
        assert_eq!(parent_dir("gs://bucket/dir/"), "gs://bucket");
        // Unrecognized schemes are local strings. Path must not return a URI
        // parent: PathBuf::from("memory:") creates a local directory.
        assert_eq!(parent_dir("memory://bucket/key"), ".");
        assert_eq!(parent_dir("memory://bucket/dir/key"), ".");
        assert_eq!(parent_dir("file://tmp/exp.vcf"), ".");
    }

    #[test]
    fn scheme_of_classifies_each_scheme() {
        assert_eq!(scheme_of("gs://bucket/x"), Scheme::Gcs);
        assert_eq!(scheme_of("s3://bucket/x"), Scheme::S3);
        assert_eq!(scheme_of("/local/path"), Scheme::Local);
        assert_eq!(scheme_of("relative/path"), Scheme::Local);
        assert_eq!(scheme_of(""), Scheme::Local);
    }

    #[test]
    fn is_remote_matches_scheme_classification() {
        assert!(is_remote("gs://b/x"));
        assert!(is_remote("s3://b/x"));
        assert!(!is_remote("/local/x"));
        assert!(!is_remote("memory://x")); // unrecognized scheme -> treated local
    }

    #[test]
    fn parse_remote_splits_bucket_and_prefix() {
        let loc = parse_remote("s3://my-bucket/some/prefix").unwrap();
        assert_eq!(loc.scheme, Scheme::S3);
        assert_eq!(loc.bucket, "my-bucket");
        assert_eq!(loc.prefix, "some/prefix");

        let loc = parse_remote("gs://only-bucket").unwrap();
        assert_eq!(loc.scheme, Scheme::Gcs);
        assert_eq!(loc.bucket, "only-bucket");
        assert_eq!(loc.prefix, "");
    }

    #[test]
    fn parse_remote_trims_trailing_slash_on_prefix() {
        let loc = parse_remote("s3://b/prefix/").unwrap();
        assert_eq!(loc.prefix, "prefix");
    }

    #[test]
    fn parse_remote_is_none_for_local() {
        assert!(parse_remote("/local/path").is_none());
        assert!(parse_remote("relative").is_none());
    }

    #[test]
    fn key_of_is_the_exact_key_in_the_same_scheme_and_bucket() {
        let loc = parse_remote("gs://b/x/out").unwrap();
        assert_eq!(loc.key_of("gs://b/x/out/chrom=1"), Some("x/out/chrom=1"));
        assert_eq!(loc.key_of("gs://b/y/meta"), Some("y/meta"));
        assert_eq!(loc.key_of("gs://b/x/out_meta/"), Some("x/out_meta/"));
        assert_eq!(loc.key_of("gs://b"), Some(""));
        assert_eq!(loc.key_of("gs://b/"), Some(""));
        assert_eq!(loc.key_of("gs://bb/x/out"), None);
        assert_eq!(loc.key_of("gs://other/x/out"), None);
        assert_eq!(loc.key_of("s3://b/x/out"), None);
    }

    #[test]
    fn remote_location_displays_as_its_uri() {
        assert_eq!(
            parse_remote("s3://b/x/out/").unwrap().to_string(),
            "s3://b/x/out"
        );
        assert_eq!(parse_remote("gs://b").unwrap().to_string(), "gs://b");
    }

    #[test]
    fn strip_scheme_and_bucket_returns_key() {
        assert_eq!(strip_scheme_and_bucket("gs://bucket/a/b/c"), "a/b/c");
        assert_eq!(strip_scheme_and_bucket("s3://bucket/a/b/c"), "a/b/c");
        // trailing slash preserved (directory-style key)
        assert_eq!(strip_scheme_and_bucket("s3://bucket/a/b/"), "a/b/");
        // no key
        assert_eq!(strip_scheme_and_bucket("s3://bucket"), "");
        // local unchanged
        assert_eq!(strip_scheme_and_bucket("/local/path"), "/local/path");
    }
}
