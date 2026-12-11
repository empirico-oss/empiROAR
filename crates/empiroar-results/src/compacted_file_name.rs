//! The leaf name compaction publishes inside each partition directory.
//!
//! The staging engine's merge/publish/rollback algorithm is name-agnostic: it
//! compacts staged batches into exactly one leaf per partition, merging that
//! leaf with itself when it already exists. This value is the one decision
//! that names the leaf. [`CompactedFileName::DataParquet`] keeps the
//! single-leaf layout every analysis without per-run naming writes; a run
//! part names the leaf after the run that produced it, so a partition can
//! hold one leaf per run without any writer reading or rewriting another
//! run's rows.

use std::error::Error;
use std::num::NonZeroU32;

/// The leaf name compaction publishes inside each partition directory.
///
/// Constructed only through the validating constructors, so a path-unsafe
/// run id can never reach a published object name.
/// [`CompactedFileName::DataParquet`] is the single leaf per partition the
/// default constructor publishes; [`CompactedFileName::first_run_part`]
/// names the leaf after a run.
///
/// # Examples
///
/// ```
/// use empiroar_results::CompactedFileName;
///
/// let leaf = CompactedFileName::first_run_part("gwas-named").unwrap();
/// assert_eq!(leaf.file_name(), "gwas-named-part-001.parquet");
/// assert_eq!(
///     CompactedFileName::DataParquet.file_name(),
///     "data.parquet"
/// );
/// ```
#[derive(Clone, Debug, PartialEq, Eq)]
pub enum CompactedFileName {
    /// `data.parquet`: the single leaf per partition, written by every
    /// analysis that has no per-run naming.
    DataParquet,
    /// `<run_id>-part-<NNN>.parquet`, with the part index zero-padded to at
    /// least three digits.
    RunPart(RunPart),
}

/// The payload of [`CompactedFileName::RunPart`]: a run id plus a part index.
///
/// Deliberately constructible only inside this module. The fields are
/// private, and the type is not re-exported, so a `RunPart` leaf cannot be
/// built unvalidated from outside the crate — the enum's validating
/// constructors are the only public way in. Outside code can still match and
/// bind the payload, but cannot forge one.
#[derive(Clone, Debug, PartialEq, Eq)]
pub struct RunPart {
    run_id: String,
    part: NonZeroU32,
}

impl CompactedFileName {
    /// Part 1 of `run_id`: the leaf a run publishes while no multipart
    /// rotation exists.
    ///
    /// # Arguments
    /// * `run_id` - The run's own identifier, used verbatim as the leaf's
    ///   prefix. Errors if it is empty, contains `/` or `\`, or starts with
    ///   `.` — defence in depth, since `RunId` already guarantees this
    ///   charset but this type must stay safe for any caller.
    pub fn first_run_part(run_id: &str) -> Result<Self, Box<dyn Error + Send + Sync>> {
        Self::run_part(run_id, NonZeroU32::MIN)
    }

    /// An explicit part of `run_id`.
    ///
    /// # Arguments
    /// * `run_id` - The run's own identifier; validated as in
    ///   [`Self::first_run_part`].
    /// * `part` - The one-based part index, zero-padded to at least three
    ///   digits when rendered. Production writes part 1 only; this exists so
    ///   the `<run_id>-part-<NNN>.parquet` contract is one constructor rather
    ///   than a formatter special case.
    pub fn run_part(run_id: &str, part: NonZeroU32) -> Result<Self, Box<dyn Error + Send + Sync>> {
        validate_run_id(run_id)?;
        Ok(Self::RunPart(RunPart {
            run_id: run_id.to_string(),
            part,
        }))
    }

    /// The leaf's file name: `data.parquet`, or
    /// `<run_id>-part-<NNN>.parquet` with the part padded to at least three
    /// digits. Wider indices render without truncation (`1000`, `12345`).
    pub fn file_name(&self) -> String {
        match self {
            Self::DataParquet => "data.parquet".to_string(),
            Self::RunPart(run_part) => {
                format!("{}-part-{:03}.parquet", run_part.run_id, run_part.part)
            }
        }
    }

    /// The object path compaction publishes for one partition:
    /// `{root}/{partition_key}/{file_name}`, with a trailing `/` on the root
    /// trimmed so `gs://bucket/out/` and `gs://bucket/out` agree.
    pub(crate) fn path(&self, root: &str, partition_key: &str) -> String {
        format!(
            "{}/{partition_key}/{}",
            root.trim_end_matches('/'),
            self.file_name()
        )
    }
}

/// Reject run ids that could escape the partition directory or hide the
/// leaf: empty names, path separators (`/`, `\`), and a leading `.` (a hidden
/// file, and `.`/`..` directory traversals).
fn validate_run_id(run_id: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
    if run_id.is_empty() {
        return Err("run part file name requires a non-empty run id".into());
    }
    if run_id.starts_with('.') {
        return Err(format!("run part file name run id {run_id:?} must not start with '.'").into());
    }
    if run_id.contains('/') || run_id.contains('\\') {
        return Err(format!(
            "run part file name run id {run_id:?} must not contain path separators"
        )
        .into());
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::num::NonZeroU32;

    #[test]
    fn data_parquet_file_name_is_unchanged() {
        assert_eq!(CompactedFileName::DataParquet.file_name(), "data.parquet");
    }

    #[test]
    fn run_part_pads_to_three_digits() {
        let part = NonZeroU32::new(1).unwrap();
        assert_eq!(
            CompactedFileName::run_part("r1", part).unwrap().file_name(),
            "r1-part-001.parquet"
        );
        let part = NonZeroU32::new(999).unwrap();
        assert_eq!(
            CompactedFileName::run_part("r1", part).unwrap().file_name(),
            "r1-part-999.parquet"
        );
    }

    #[test]
    fn run_part_does_not_truncate_past_999() {
        let part = NonZeroU32::new(1000).unwrap();
        assert_eq!(
            CompactedFileName::run_part("r1", part).unwrap().file_name(),
            "r1-part-1000.parquet"
        );
        let part = NonZeroU32::new(12345).unwrap();
        assert_eq!(
            CompactedFileName::run_part("r1", part).unwrap().file_name(),
            "r1-part-12345.parquet"
        );
    }

    #[test]
    fn run_ids_with_dots_and_dashes_are_kept_verbatim() {
        assert_eq!(
            CompactedFileName::first_run_part("gwas.v2-a_b")
                .unwrap()
                .file_name(),
            "gwas.v2-a_b-part-001.parquet"
        );
    }

    #[test]
    fn run_part_rejects_unsafe_run_ids() {
        let part = NonZeroU32::new(1).unwrap();
        for run_id in ["", "a/b", "a\\b", ".hidden"] {
            assert!(
                CompactedFileName::run_part(run_id, part).is_err(),
                "run id {run_id:?} must be rejected"
            );
            assert!(
                CompactedFileName::first_run_part(run_id).is_err(),
                "run id {run_id:?} must be rejected by first_run_part too"
            );
        }
    }

    #[test]
    fn path_joins_root_key_and_name() {
        let name = CompactedFileName::first_run_part("r1").unwrap();
        assert_eq!(
            name.path("memory://final/", "chrom=chr1"),
            "memory://final/chrom=chr1/r1-part-001.parquet"
        );
        assert_eq!(
            CompactedFileName::DataParquet.path("gs://bucket/out", "chrom=chr1"),
            "gs://bucket/out/chrom=chr1/data.parquet"
        );
    }
}
