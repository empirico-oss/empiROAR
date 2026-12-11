//! Scheme-parameterized `object_store` construction.
//!
//! Single source of truth for turning a [`RemoteLocation`] into an
//! `Arc<dyn ObjectStore>`, applying the per-scheme credential policy
//! ([`configure_gcs_builder`](crate::gcs_builder::configure_gcs_builder),
//! [`configure_s3_builder`](crate::s3_builder::configure_s3_builder)). Both
//! [`ObjectStoreBackend`](crate::backend::ObjectStoreBackend) and the genotype /
//! LOCO parquet loaders consume this so store construction and credential
//! resolution are not duplicated (and cannot drift) across call sites.

use crate::gcs_builder::configure_gcs_builder;
use crate::s3_builder::configure_s3_builder;
use crate::scheme::{RemoteLocation, Scheme};
use object_store::gcp::GoogleCloudStorage;
use object_store::{ClientOptions, ObjectStore};
use std::error::Error;
use std::sync::Arc;
use std::time::Duration;

/// Connect timeout applied to remote object-store clients.
pub const REMOTE_CONNECT_TIMEOUT: Duration = Duration::from_secs(30);

/// Default [`ClientOptions`] for remote object-store clients.
pub fn default_client_options() -> ClientOptions {
    ClientOptions::new().with_connect_timeout(REMOTE_CONNECT_TIMEOUT)
}

/// Build a bucket-scoped object store for `location`, applying the credential
/// policy for its scheme.
///
/// The returned store is scoped to the bucket but NOT wrapped with the key
/// prefix: callers either resolve keys themselves (`ObjectStoreBackend` maps a
/// full URI to its exact key and joins only scheme-less keys under the prefix)
/// or wrap the store in a `PrefixStore`.
///
/// Errors if `location.scheme` is [`Scheme::Local`], which has no object store,
/// or if `location.bucket` is empty (e.g. from parsing `s3://` or `gs:///prefix`),
/// which would otherwise fail deep inside the client builder with an opaque error.
pub fn build_object_store(
    location: &RemoteLocation,
    client_options: ClientOptions,
) -> Result<Arc<dyn ObjectStore>, Box<dyn Error + Send + Sync>> {
    if location.scheme.is_remote() && location.bucket.is_empty() {
        return Err(format!(
            "Missing bucket in remote path '{}...': expected {}bucket/prefix",
            location.scheme.uri_prefix(),
            location.scheme.uri_prefix()
        )
        .into());
    }
    match location.scheme {
        Scheme::Gcs => Ok(Arc::new(build_google_cloud_storage(
            location,
            client_options,
        )?)),
        Scheme::S3 => {
            let builder = configure_s3_builder(&location.bucket, client_options);
            let store = builder
                .build()
                .map_err(|e| format!("Failed to create S3 client: {e}"))?;
            Ok(Arc::new(store))
        }
        Scheme::Local => {
            Err("build_object_store called with a local scheme; no object store exists".into())
        }
    }
}

/// Concrete GCS client, before [`build_object_store`] type-erases it.
///
/// [`GoogleCloudStorage::credentials`] is only on the concrete type. Callers
/// that must clone the provider (resumable publish) construct here, then wrap
/// the same client in `Arc<dyn ObjectStore>` themselves.
pub(crate) fn build_google_cloud_storage(
    location: &RemoteLocation,
    client_options: ClientOptions,
) -> Result<GoogleCloudStorage, Box<dyn Error + Send + Sync>> {
    if location.scheme != Scheme::Gcs {
        return Err("build_google_cloud_storage called with a non-GCS scheme".into());
    }
    if location.bucket.is_empty() {
        return Err(format!(
            "Missing bucket in remote path '{}...': expected {}bucket/prefix",
            location.scheme.uri_prefix(),
            location.scheme.uri_prefix()
        )
        .into());
    }
    let builder = configure_gcs_builder(&location.bucket, client_options)?;
    builder
        .build()
        .map_err(|e| format!("Failed to create GCS client: {e}").into())
}

/// Build an object store for `location` whose keys are relative to
/// `location.prefix`, by wrapping [`build_object_store`] in a `PrefixStore`.
///
/// This is what a reader that holds *root-relative* paths needs: the whole point
/// of a prefixed store is that a path like
/// `sample_set_id=EUR/chrom=1/part-0.parquet` can be handed straight to
/// `ObjectStore::get` (or to `ParquetObjectReader`) without every call site
/// re-joining the bucket prefix and risking a single- or double-slash mismatch
/// that surfaces only as a 404.
///
/// An empty prefix returns the bucket-scoped store unwrapped, since a
/// `PrefixStore` over `""` is pure overhead.
pub fn build_prefixed_object_store(
    location: &RemoteLocation,
    client_options: ClientOptions,
) -> Result<Arc<dyn ObjectStore>, Box<dyn Error + Send + Sync>> {
    let store = build_object_store(location, client_options)?;
    if location.prefix.is_empty() {
        return Ok(store);
    }
    Ok(Arc::new(object_store::prefix::PrefixStore::new(
        store,
        object_store::path::Path::from(location.prefix.as_str()),
    )))
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::scheme::parse_remote;

    #[test]
    fn build_object_store_rejects_local_scheme() {
        let location = RemoteLocation {
            scheme: Scheme::Local,
            bucket: String::new(),
            prefix: String::new(),
        };
        let err = build_object_store(&location, default_client_options())
            .expect_err("local scheme must be rejected");
        assert!(err.to_string().contains("local scheme"));
    }

    #[test]
    fn build_object_store_rejects_empty_bucket() {
        // `s3://` and `gs:///prefix` parse to an empty bucket; reject with a clear
        // error here rather than failing opaquely inside the client builder.
        for path in ["s3://", "gs:///prefix"] {
            let location = parse_remote(path).expect("remote scheme parses");
            assert!(
                location.bucket.is_empty(),
                "expected empty bucket for {path}"
            );
            let err = build_object_store(&location, default_client_options())
                .expect_err("empty bucket must be rejected");
            assert!(
                err.to_string().contains("Missing bucket"),
                "unexpected error for {path}: {err}"
            );
        }
    }

    #[test]
    fn build_object_store_builds_s3_from_parsed_location() {
        let location = parse_remote("s3://test-bucket/prefix").unwrap();
        let store = build_object_store(&location, default_client_options());
        assert!(store.is_ok(), "s3 store must build: {store:?}");
    }

    #[test]
    fn build_object_store_builds_gcs_from_parsed_location() {
        let location = parse_remote("gs://test-bucket/prefix").unwrap();
        let store = build_object_store(&location, default_client_options());
        assert!(store.is_ok(), "gcs store must build: {store:?}");
    }

    /// A store built for a prefixed root must be wrapped, and the wrapper must
    /// carry the location's prefix: that wrapping is the whole contract callers
    /// holding root-relative paths depend on, and `PrefixStore`'s `Display` is
    /// the one place it is observable without a live bucket.
    #[test]
    fn build_prefixed_object_store_wraps_a_non_empty_prefix() {
        for path in [
            "s3://test-bucket/some/prefix",
            "gs://test-bucket/some/prefix",
        ] {
            let location = parse_remote(path).expect("remote scheme parses");
            let store = build_prefixed_object_store(&location, default_client_options())
                .expect("prefixed store must build");
            assert_eq!(
                store.to_string(),
                "PrefixObjectStore(some/prefix)",
                "unexpected store for {path}"
            );
        }
    }

    /// A trailing slash on the root must not become part of the prefix, or every
    /// key would be joined one separator too deep and 404.
    #[test]
    fn build_prefixed_object_store_ignores_a_trailing_slash() {
        let location = parse_remote("s3://test-bucket/some/prefix/").expect("remote parses");
        let store = build_prefixed_object_store(&location, default_client_options())
            .expect("prefixed store must build");
        assert_eq!(store.to_string(), "PrefixObjectStore(some/prefix)");
    }

    /// An empty prefix must return the bucket-scoped store itself: a
    /// `PrefixStore` over `""` is pure indirection.
    #[test]
    fn build_prefixed_object_store_leaves_a_bucket_root_unwrapped() {
        let location = parse_remote("s3://test-bucket").expect("remote parses");
        assert!(location.prefix.is_empty(), "bucket root has no prefix");
        let store = build_prefixed_object_store(&location, default_client_options())
            .expect("bucket-root store must build");
        assert_eq!(store.to_string(), "AmazonS3(test-bucket)");
    }

    /// The prefixed builder must surface [`build_object_store`]'s rejections
    /// rather than wrapping a store it failed to build.
    #[test]
    fn build_prefixed_object_store_propagates_construction_errors() {
        let local = RemoteLocation {
            scheme: Scheme::Local,
            bucket: String::new(),
            prefix: "some/prefix".to_string(),
        };
        let err = build_prefixed_object_store(&local, default_client_options())
            .expect_err("local scheme must be rejected");
        assert!(
            err.to_string().contains("local scheme"),
            "unexpected: {err}"
        );

        let no_bucket = parse_remote("s3://").expect("remote parses");
        let err = build_prefixed_object_store(&no_bucket, default_client_options())
            .expect_err("empty bucket must be rejected");
        assert!(
            err.to_string().contains("Missing bucket"),
            "unexpected: {err}"
        );
    }
}
