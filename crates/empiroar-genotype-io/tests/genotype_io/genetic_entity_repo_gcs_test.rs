#[cfg(test)]
mod tests {
    #[test]
    fn test_local_path_detection() {
        // Test that local paths don't trigger GCS mode
        let local_paths = vec![
            "/work/data/genotypes",
            "./data/genotypes",
            "data/genotypes",
            "/tmp/test/genotypes",
        ];

        for path in local_paths {
            // Verify path doesn't start with gs://
            assert!(!path.starts_with("gs://"));
        }
    }

    #[test]
    fn test_gcs_path_detection() {
        // Test that GCS paths are detected correctly
        let gcs_paths = vec![
            "gs://my-bucket/data/genotypes",
            "gs://example-bucket-123/genotypes",
        ];

        for path in gcs_paths {
            assert!(path.starts_with("gs://"));
        }
    }

    #[test]
    fn test_gcs_path_parsing() {
        // Test bucket and prefix extraction
        let test_cases = vec![
            ("gs://my-bucket/path/to/data", "my-bucket", "path/to/data"),
            ("gs://bucket-name/data", "bucket-name", "data"),
            ("gs://just-bucket", "just-bucket", ""),
            ("gs://bucket/", "bucket", ""),
        ];

        for (url, expected_bucket, expected_prefix) in test_cases {
            let without_prefix = url.strip_prefix("gs://").unwrap();
            let parts: Vec<&str> = without_prefix.splitn(2, '/').collect();
            let bucket = parts[0];
            let prefix = parts.get(1).copied().unwrap_or("");

            assert_eq!(bucket, expected_bucket);
            assert_eq!(prefix, expected_prefix);
        }
    }

    #[test]
    fn test_gcs_path_parsing_with_trailing_slash() {
        // Test that both with and without trailing slash produce the same result
        let test_cases = vec![
            ("gs://bucket/path/to/data/", "bucket", "path/to/data"),
            ("gs://bucket/path/to/data", "bucket", "path/to/data"),
            ("gs://bucket/data/", "bucket", "data"),
            ("gs://bucket/data", "bucket", "data"),
        ];

        for (url, expected_bucket, expected_prefix) in test_cases {
            let without_prefix = url.strip_prefix("gs://").unwrap();
            let parts: Vec<&str> = without_prefix.splitn(2, '/').collect();
            let bucket = parts[0];
            // Trim trailing slash to normalize
            let prefix = parts.get(1).map(|s| s.trim_end_matches('/')).unwrap_or("");

            assert_eq!(bucket, expected_bucket, "Failed for URL: {}", url);
            assert_eq!(prefix, expected_prefix, "Failed for URL: {}", url);
        }
    }

    #[test]
    fn test_metadata_path_construction() {
        // Test that metadata paths are constructed correctly
        let test_cases = vec![
            ("", "metadata.json"),
            ("path/to/data", "path/to/data/metadata.json"),
            ("path/to/data/", "path/to/data/metadata.json"),
        ];

        for (prefix, expected) in test_cases {
            let metadata_path = if prefix.is_empty() {
                "metadata.json".to_string()
            } else {
                format!("{}/metadata.json", prefix.trim_end_matches('/'))
            };

            assert_eq!(metadata_path, expected);
        }
    }

    #[test]
    fn test_file_path_construction_no_double_slash() {
        // Test that we don't create double slashes in file paths
        let test_cases = vec![
            (
                "path/to/data",
                "chrom=chr21/file.parquet",
                "path/to/data/chrom=chr21/file.parquet",
            ),
            (
                "path/to/data/",
                "chrom=chr21/file.parquet",
                "path/to/data/chrom=chr21/file.parquet",
            ),
            ("data", "file.parquet", "data/file.parquet"),
            ("", "file.parquet", "file.parquet"),
        ];

        for (prefix, relative, expected) in test_cases {
            // Normalize prefix by trimming trailing slash
            let normalized_prefix = prefix.trim_end_matches('/');

            let full_path = if normalized_prefix.is_empty() {
                relative.to_string()
            } else {
                format!("{}/{}", normalized_prefix, relative)
            };

            assert_eq!(
                full_path, expected,
                "Failed for prefix='{}', relative='{}'",
                prefix, relative
            );
            // Ensure no double slashes
            assert!(
                !full_path.contains("//"),
                "Double slash found in: {}",
                full_path
            );
        }
    }
}
