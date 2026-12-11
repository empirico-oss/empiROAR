//! Format-neutral glob expansion for sharded genotype inputs.
//!
//! `convert` accepts a glob over input shards (`data/chr*.bed`,
//! `gs://bucket/cohort/chr*.vcf.gz`) and concatenates them into one dataset. The
//! expansion strategy is identical for every input format — only the accepted
//! file extensions differ — so it lives here rather than in a format crate, and
//! both `empiroar-convert` (PLINK) and `empiroar-vcf` reach it without either
//! depending on the other.
//!
//! Local patterns are expanded by [`glob::glob`]. Remote patterns cannot be:
//! object stores have no glob API, so a single `list_all_objects_with_prefix`
//! call on the longest wildcard-free prefix is followed by client-side
//! [`glob::Pattern`] matching against the reassembled URI. That is one API call
//! regardless of how many objects match.
//!
//! Results are **sorted lexicographically**. This matters beyond tidiness:
//! callers assign part-file indices in the order shards are returned, so an
//! unsorted result makes output layout depend on filesystem or object-store
//! enumeration order.

use std::error::Error;

use glob::Pattern;

use crate::backend::create_storage_backend;
use crate::scheme::is_remote;

/// Expand a shard glob into a sorted list of paths or URIs.
///
/// The local branch needs no setup at all and never touches the runtime;
/// the remote branch creates its listing backend through
/// [`crate::backend::create_storage_backend`], consuming the storage policy
/// a composition root accepted — with nothing accepted the expansion fails
/// with the named [`crate::StorageRuntimeError::PolicyNotAccepted`]
/// diagnosis before any store/client construction or listing request.
///
/// `extensions` filters matches by suffix and is matched case-insensitively
/// *without* a leading dot: `&["bed"]` accepts `chr1.bed` and `chr1.BED`;
/// `&["vcf.gz", "vcf", "bcf"]` accepts all three spellings, including the
/// two-part `vcf.gz` that [`std::path::Path::extension`] cannot express. An
/// empty slice accepts every match. Returns an empty vector when nothing
/// matches; deciding whether that is an error belongs to the caller, which
/// knows what the user asked for.
///
/// # Arguments
///
/// * `pattern` — the glob to expand, local or `gs://`/`s3://`.
/// * `extensions` — suffix filter, case-insensitive, no leading dot; an
///   empty slice accepts every match.
///
/// # Errors
///
/// Propagates the backend-creation failure of the remote branch,
/// including the typed storage-owner error when no policy has been
/// accepted; the local branch performs only glob I/O.
pub fn expand_shard_glob(
    pattern: &str,
    extensions: &[&str],
) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
    let mut matches = if is_remote(pattern) {
        expand_remote(pattern, extensions, create_storage_backend)?
    } else {
        expand_local(pattern, extensions)?
    };
    matches.sort();
    matches.dedup();
    Ok(matches)
}

fn expand_local(
    pattern: &str,
    extensions: &[&str],
) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
    let mut files = Vec::new();
    for entry in glob::glob(pattern).map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })? {
        let path = entry.map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?;
        let candidate = path.to_string_lossy().to_string();
        if has_accepted_extension(&candidate, extensions) {
            files.push(candidate);
        }
    }
    Ok(files)
}

fn expand_remote(
    pattern: &str,
    extensions: &[&str],
    create_backend: impl FnOnce(
        &str,
    ) -> Result<
        std::sync::Arc<dyn crate::backend::StorageBackend>,
        Box<dyn Error + Send + Sync>,
    >,
) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
    let scan_prefix = scan_prefix_for_pattern(pattern);
    let storage = create_backend(&scan_prefix)?;
    let objects = storage.list_all_objects_with_prefix(&scan_prefix)?;
    let glob_pattern =
        Pattern::new(pattern).map_err(|e| -> Box<dyn Error + Send + Sync> { e.into() })?;

    let mut matches = Vec::new();
    for rel in objects {
        let full = format!("{}/{}", scan_prefix.trim_end_matches('/'), rel);
        if has_accepted_extension(&full, extensions) && glob_pattern.matches(&full) {
            matches.push(full);
        }
    }
    Ok(matches)
}

/// Longest wildcard-free directory prefix of `pattern`, used as the listing
/// prefix for remote expansion.
///
/// `gs://b/cohort/chr*.vcf.gz` yields `gs://b/cohort`. A pattern with no
/// wildcard yields its own parent directory, so a literal URI still lists the
/// directory containing it rather than the object itself.
pub fn scan_prefix_for_pattern(pattern: &str) -> String {
    let prefix = match pattern.find(['*', '?', '[']) {
        Some(pos) => &pattern[..pos],
        None => pattern,
    };

    if let Some((dir, _)) = prefix.rsplit_once('/') {
        dir.trim_end_matches('/').to_string()
    } else {
        prefix.to_string()
    }
}

/// Suffix match against `.<ext>`, case-insensitive. An empty list accepts all.
fn has_accepted_extension(candidate: &str, extensions: &[&str]) -> bool {
    if extensions.is_empty() {
        return true;
    }
    let lowered = candidate.to_ascii_lowercase();
    extensions
        .iter()
        .any(|ext| lowered.ends_with(&format!(".{}", ext.to_ascii_lowercase())))
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::fs;

    #[test]
    fn scan_prefix_strips_the_wildcard_segment() {
        assert_eq!(
            scan_prefix_for_pattern("gs://bucket/cohort/chr*.vcf.gz"),
            "gs://bucket/cohort"
        );
        assert_eq!(
            scan_prefix_for_pattern("s3://bucket/a/b/*/c.bed"),
            "s3://bucket/a/b"
        );
    }

    /// A `?` or `[` wildcard must truncate the prefix just like `*`, otherwise a
    /// remote listing would use a prefix containing a literal wildcard character
    /// and match nothing.
    #[test]
    fn scan_prefix_handles_every_wildcard_class() {
        assert_eq!(
            scan_prefix_for_pattern("gs://bucket/cohort/chr?.bed"),
            "gs://bucket/cohort"
        );
        assert_eq!(
            scan_prefix_for_pattern("gs://bucket/cohort/chr[12].bed"),
            "gs://bucket/cohort"
        );
    }

    /// A literal (wildcard-free) pattern must reduce to its parent directory,
    /// not to itself — listing an object as if it were a prefix returns nothing.
    #[test]
    fn scan_prefix_of_literal_uri_is_its_parent() {
        assert_eq!(
            scan_prefix_for_pattern("gs://bucket/cohort/chr1.vcf.gz"),
            "gs://bucket/cohort"
        );
    }

    #[test]
    fn multi_part_extensions_match() {
        assert!(has_accepted_extension("a/chr1.vcf.gz", &["vcf.gz"]));
        assert!(has_accepted_extension("a/chr1.VCF.GZ", &["vcf.gz"]));
        // `.vcf.gz` must not be accepted by a bare `vcf` filter, or a plain-VCF
        // reader would be handed a bgzipped file.
        assert!(!has_accepted_extension("a/chr1.vcf.gz", &["vcf"]));
        assert!(has_accepted_extension("a/chr1.vcf", &["vcf.gz", "vcf"]));
    }

    #[test]
    fn empty_extension_list_accepts_everything() {
        assert!(has_accepted_extension("a/anything.xyz", &[]));
    }

    #[test]
    fn local_expansion_filters_by_extension_and_sorts() {
        let dir = tempfile::tempdir().unwrap();
        // Created in an order that is neither sorted nor reverse-sorted, so a
        // passing assertion cannot be an accident of creation order.
        for name in ["chr2.bed", "chr10.bed", "chr1.bed", "chr1.bim", "notes.txt"] {
            fs::write(dir.path().join(name), b"x").unwrap();
        }
        let pattern = format!("{}/chr*", dir.path().display());

        let found = expand_shard_glob(&pattern, &["bed"]).unwrap();
        let names: Vec<String> = found
            .iter()
            .map(|p| {
                std::path::Path::new(p)
                    .file_name()
                    .unwrap()
                    .to_string_lossy()
                    .to_string()
            })
            .collect();

        // Lexicographic, so chr10 precedes chr2. That is deliberate: it is
        // stable, and callers that need biological order sort by canonical
        // chromosome themselves.
        assert_eq!(names, vec!["chr1.bed", "chr10.bed", "chr2.bed"]);
    }

    /// The whole point of sorting is that output layout must not depend on
    /// directory enumeration order. Expanding the same directory twice must give
    /// the identical sequence.
    #[test]
    fn local_expansion_is_stable_across_calls() {
        let dir = tempfile::tempdir().unwrap();
        for i in 0..25 {
            fs::write(dir.path().join(format!("shard{i}.vcf.gz")), b"x").unwrap();
        }
        let pattern = format!("{}/*.vcf.gz", dir.path().display());

        let first = expand_shard_glob(&pattern, &["vcf.gz"]).unwrap();
        let second = expand_shard_glob(&pattern, &["vcf.gz"]).unwrap();
        assert_eq!(first.len(), 25);
        assert_eq!(first, second);
    }

    #[test]
    fn no_matches_is_empty_not_an_error() {
        let dir = tempfile::tempdir().unwrap();
        let pattern = format!("{}/*.bed", dir.path().display());
        assert!(expand_shard_glob(&pattern, &["bed"]).unwrap().is_empty());
    }
}
