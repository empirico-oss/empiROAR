//! Local filesystem [`StorageBackend`](super::StorageBackend).

use super::{cas_storage_err, copy_file_bytes, sidecar_path, StorageBackend};
use crate::conditional::{content_hash, ConditionalWriteError, ObjectVersion, VersionedRead};
use std::error::Error;
use std::ffi::OsString;
use std::fmt;
use std::fs;
use std::io;
use std::path::{Path, PathBuf};

/// Local filesystem implementation of StorageBackend.
///
/// This implementation wraps standard library filesystem operations.
#[derive(Debug, Clone, Default)]
pub struct LocalStorageBackend;

impl LocalStorageBackend {
    pub fn new() -> Self {
        Self
    }
}

impl StorageBackend for LocalStorageBackend {
    fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        Ok(Self::stat_or_absent(Path::new(path))?.is_some())
    }

    fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        let p = Path::new(path);
        // Hiding a stat failure as absence risks append part-name collisions.
        if Self::stat_or_absent(p)?.is_none() {
            return Ok(Vec::new());
        }

        Self::list_immediate_child_names(
            p,
            fs::read_dir(p).map(|entries| entries.map(|entry| entry.map(|d| d.file_name()))),
        )
    }

    fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        Ok(Self::stat_or_absent(Path::new(path))?.is_some_and(|md| md.is_dir()))
    }

    fn create_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        fs::create_dir_all(path)?;
        Ok(())
    }

    fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        let p = Path::new(path);
        if p.exists() {
            fs::remove_dir_all(p)?;
        }
        Ok(())
    }

    fn remove_file(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        let path = Path::new(path);
        if path.exists() {
            fs::remove_file(path)?;
        }
        Ok(())
    }

    fn supports_exact_file_removal(&self) -> bool {
        true
    }

    fn write_file(&self, path: &str, data: Vec<u8>) -> Result<(), Box<dyn Error + Send + Sync>> {
        use std::io::Write;

        let path = Path::new(path);

        // Ensure parent directory exists
        let parent = path.parent();
        if let Some(p) = parent {
            if !p.exists() {
                fs::create_dir_all(p)?;
            }
        }

        // Write file with explicit fsync to ensure durability
        let mut file = fs::File::create(path)?;
        file.write_all(&data)?;
        file.sync_all()?;

        // Sync parent directory to ensure the directory entry is visible
        // This is critical for the file to be immediately visible after write
        if let Some(p) = parent {
            if let Ok(dir) = fs::File::open(p) {
                // Ignore errors on directory sync - some filesystems don't support it
                let _ = dir.sync_all();
            }
        }

        Ok(())
    }

    fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        Ok(fs::read(path)?)
    }

    fn read_range(
        &self,
        path: &str,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        use std::io::{Read, Seek, SeekFrom};

        if len == 0 {
            return Ok(Vec::new());
        }
        let mut file = fs::File::open(path)?;
        file.seek(SeekFrom::Start(offset))?;

        // `read` is permitted to return fewer bytes than the buffer holds even
        // mid-file, so loop until the buffer is full or the file ends. Truncating
        // to what was actually read gives the short-read semantics the trait
        // documents.
        let mut buf = vec![0u8; len];
        let mut filled = 0;
        while filled < len {
            match file.read(&mut buf[filled..])? {
                0 => break,
                n => filled += n,
            }
        }
        buf.truncate(filled);
        Ok(buf)
    }

    fn file_size(&self, path: &str) -> Result<u64, Box<dyn Error + Send + Sync>> {
        Ok(fs::metadata(path)?.len())
    }

    fn file_version_tag(&self, path: &str) -> Result<Option<String>, Box<dyn Error + Send + Sync>> {
        // Nanosecond mtime where the filesystem records it. Coarse-granularity
        // filesystems make this a weak signal rather than a wrong one — an edit
        // inside one tick that preserves the size would go unnoticed — which is
        // why cache users are given a way to switch caching off entirely.
        let modified = fs::metadata(path)?.modified()?;
        let since_epoch = modified
            .duration_since(std::time::UNIX_EPOCH)
            .map(|d| d.as_nanos().to_string())
            // A pre-1970 mtime is legal; render it rather than failing, since
            // equality is all that is ever asked of the tag.
            .unwrap_or_else(|e| format!("-{}", e.duration().as_nanos()));
        Ok(Some(format!("mtime:{since_epoch}")))
    }

    fn copy_file_to_local(
        &self,
        source_path: &str,
        destination_path: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        if let Some(parent) = destination_path.parent() {
            fs::create_dir_all(parent)?;
        }
        let (output, _) = copy_file_bytes(Path::new(source_path), destination_path)?;
        output.sync_all()?;
        Ok(())
    }

    /// Copy into place through a sibling temp file, then rename.
    ///
    /// The rename is what makes the destination appear atomically for one
    /// publisher of this target, matching the all-or-nothing visibility an
    /// object-store PUT gives for free. Copying straight onto the destination
    /// would leave a truncated file visible for the length of the copy, which
    /// for an export is long enough to matter. The sidecar name is fixed
    /// (`.{name}.publish`); a second publisher of the same target is not
    /// excluded by this method.
    ///
    /// This is not `fs::copy`. `fs::copy` preserves source permission bits with
    /// `fchmod`, and a GCS-FUSE mount returns EPERM for that syscall before
    /// copying payload. [`copy_file_bytes`] uses `io::copy`, which
    /// takes `copy_file_range` / `sendfile` and falls back to a read/write loop.
    /// Content and the atomic rename are the contract; mode bits are not.
    fn copy_file_from_local(
        &self,
        source_path: &Path,
        destination_path: &str,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        let target = Path::new(destination_path);
        if let Some(parent) = target.parent() {
            if !parent.as_os_str().is_empty() {
                fs::create_dir_all(parent)?;
            }
        }
        // Same directory as the target so the rename stays within one
        // filesystem; `fs::rename` across devices fails rather than falling
        // back to a copy.
        let staged = sidecar_path(target, ".", ".publish");
        let result = (|| -> io::Result<()> {
            let (output, _) = copy_file_bytes(source_path, &staged)?;
            output.sync_all()?;
            fs::rename(&staged, target)?;
            // The directory entry is not durable until the parent is synced.
            // Some filesystems reject a directory sync; the file bytes are
            // already durable, so that rejection is not a failed publish.
            if let Some(parent) = target.parent() {
                if !parent.as_os_str().is_empty() {
                    if let Ok(dir) = fs::File::open(parent) {
                        let _ = dir.sync_all();
                    }
                }
            }
            Ok(())
        })();
        if result.is_err() {
            let _ = fs::remove_file(&staged);
        }
        result?;
        Ok(())
    }

    fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        Ok(Self::stat_or_absent(Path::new(path))?.is_some_and(|md| md.is_file()))
    }

    fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        let p = Path::new(path);
        // A stat failure cannot prove emptiness and must stop the write-mode preflight.
        match Self::stat_or_absent(p)? {
            Some(md) if md.is_dir() => Self::has_parquet_in_dir(
                p,
                fs::read_dir(p).map(|entries| entries.map(|entry| entry.map(|d| d.path()))),
            ),
            _ => Ok(false),
        }
    }

    fn join_path(&self, base: &str, component: &str) -> String {
        let base_path = Path::new(base);
        base_path.join(component).to_string_lossy().to_string()
    }

    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        let prefix_path = Path::new(prefix);
        if !prefix_path.exists() {
            return Ok(Vec::new());
        }

        let mut results = Vec::new();
        Self::list_all_objects_recursive(prefix_path, prefix, &mut results)?;
        Ok(results)
    }

    fn read_file_with_version(
        &self,
        path: &str,
    ) -> Result<Option<VersionedRead>, Box<dyn Error + Send + Sync>> {
        match fs::read(path) {
            Ok(bytes) => {
                let version = ObjectVersion::from_content(&bytes);
                Ok(Some((bytes, version)))
            }
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(Box::new(e) as Box<dyn Error + Send + Sync>),
        }
    }

    fn write_file_conditional(
        &self,
        path: &str,
        data: Vec<u8>,
        expected: Option<&ObjectVersion>,
    ) -> Result<ObjectVersion, ConditionalWriteError> {
        match expected {
            None => self.create_new_local(path, data),
            Some(version) => {
                let expected_hash = version.as_content_hash().ok_or_else(|| {
                    ConditionalWriteError::Storage(
                        "local backend received a non-content-hash version token".into(),
                    )
                })?;
                self.compare_and_swap_local(path, data, expected_hash)
            }
        }
    }
}

impl LocalStorageBackend {
    /// Atomic create-only write via `O_EXCL`. The OS guarantees exactly one
    /// concurrent creator succeeds; the rest observe `AlreadyExists`.
    fn create_new_local(
        &self,
        path: &str,
        data: Vec<u8>,
    ) -> Result<ObjectVersion, ConditionalWriteError> {
        use std::io::Write;

        let target = Path::new(path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(cas_storage_err)?;
        }
        let mut file = match fs::OpenOptions::new()
            .write(true)
            .create_new(true)
            .open(target)
        {
            Ok(file) => file,
            Err(e) if e.kind() == io::ErrorKind::AlreadyExists => {
                return Err(ConditionalWriteError::AlreadyExists)
            }
            Err(e) => return Err(cas_storage_err(e)),
        };
        file.write_all(&data).map_err(cas_storage_err)?;
        file.sync_all().map_err(cas_storage_err)?;
        Ok(ObjectVersion::from_content(&data))
    }

    /// Compare-and-swap: under an exclusive advisory lock, verify the current
    /// bytes still hash to `expected_hash`, then atomically replace via
    /// temp-file + rename. The lock serializes concurrent updaters on one host
    /// so the check-then-swap is not itself racy; a rename replaces the inode
    /// so readers never observe a partial file. The lock is advisory, so all
    /// writers must go through this method for the guarantee to hold.
    fn compare_and_swap_local(
        &self,
        path: &str,
        data: Vec<u8>,
        expected_hash: u64,
    ) -> Result<ObjectVersion, ConditionalWriteError> {
        use fs4::fs_std::FileExt;
        use std::io::Write;

        let target = Path::new(path);
        if let Some(parent) = target.parent() {
            fs::create_dir_all(parent).map_err(cas_storage_err)?;
        }

        // Sidecar lock file, held for the whole check-then-swap. Locking a
        // sidecar rather than the target keeps the lock valid across the rename
        // that replaces the target inode. flock is released automatically if
        // the process dies, so there is no stale-lock recovery to manage. The
        // lock is named as a dotfile (`.<name>.lock`) so it stays hidden when
        // users browse the dataset directory.
        let lock_path = sidecar_path(target, ".", ".lock");
        let lock_file = fs::OpenOptions::new()
            .write(true)
            .create(true)
            .truncate(false)
            .open(&lock_path)
            .map_err(cas_storage_err)?;
        FileExt::lock_exclusive(&lock_file).map_err(cas_storage_err)?;

        let tmp_path = sidecar_path(target, ".", ".tmp");
        let result = (|| {
            let current = match fs::read(target) {
                Ok(bytes) => bytes,
                // A CAS against a version implies the object existed when read;
                // if it is gone now, the precondition no longer holds.
                Err(e) if e.kind() == io::ErrorKind::NotFound => {
                    return Err(ConditionalWriteError::PreconditionFailed)
                }
                Err(e) => return Err(cas_storage_err(e)),
            };
            if content_hash(&current) != expected_hash {
                return Err(ConditionalWriteError::PreconditionFailed);
            }

            let mut tmp = fs::File::create(&tmp_path).map_err(cas_storage_err)?;
            tmp.write_all(&data).map_err(cas_storage_err)?;
            tmp.sync_all().map_err(cas_storage_err)?;
            fs::rename(&tmp_path, target).map_err(cas_storage_err)?;
            Ok(ObjectVersion::from_content(&data))
        })();

        // If the swap failed after the temp file was created (e.g. rename
        // failed), don't leave a stale temp behind for the next attempt to
        // trip over. On success the rename consumed it, so this is a no-op.
        if result.is_err() {
            let _ = fs::remove_file(&tmp_path);
        }

        // Best-effort unlock; the lock also drops with the file handle.
        let _ = FileExt::unlock(&lock_file);
        result
    }
}

#[derive(Debug)]
enum DirProbeAction {
    Stat,
    ListDirectory,
}

/// Keeps path context for display-only callers and the I/O source for classification.
#[derive(Debug)]
pub(super) struct DirProbeError {
    action: DirProbeAction,
    pub(super) path: PathBuf,
    pub(super) source: io::Error,
}

impl DirProbeError {
    fn stat(path: &Path, source: io::Error) -> Box<dyn Error + Send + Sync> {
        Box::new(Self {
            action: DirProbeAction::Stat,
            path: path.to_path_buf(),
            source,
        })
    }

    fn listing(path: &Path, source: io::Error) -> Box<dyn Error + Send + Sync> {
        Box::new(Self {
            action: DirProbeAction::ListDirectory,
            path: path.to_path_buf(),
            source,
        })
    }
}

impl fmt::Display for DirProbeError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "failed to {} '{}': {}",
            match self.action {
                DirProbeAction::Stat => "stat",
                DirProbeAction::ListDirectory => "list directory",
            },
            self.path.display(),
            self.source
        )
    }
}

impl Error for DirProbeError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        Some(&self.source)
    }
}

impl LocalStorageBackend {
    /// Metadata for `path`, `None` when the path provably does not exist.
    ///
    /// Only `NotFound` proves absence. Every other stat failure is returned,
    /// including a regular file standing where a parent directory would be,
    /// so a probe never reads "could not look" as "not there".
    fn stat_or_absent(path: &Path) -> Result<Option<fs::Metadata>, Box<dyn Error + Send + Sync>> {
        Self::classify_stat(path, fs::metadata(path))
    }

    /// Fault-injection seam for [`Self::stat_or_absent`].
    fn classify_stat(
        path: &Path,
        stat: io::Result<fs::Metadata>,
    ) -> Result<Option<fs::Metadata>, Box<dyn Error + Send + Sync>> {
        match stat {
            Ok(md) => Ok(Some(md)),
            Err(e) if e.kind() == io::ErrorKind::NotFound => Ok(None),
            Err(e) => Err(DirProbeError::stat(path, e)),
        }
    }

    /// Map an open failure and each per-entry failure of a directory listing
    /// onto `DirProbeError` context.
    ///
    /// The one mapping shared by the listing seams (`list_immediate_child_names`,
    /// `has_parquet_in_dir`): neither may read an open or entry failure as an
    /// empty/unoccupied directory, and both must name `dir` and retain the I/O
    /// source. The returned iterator stays lazy, so the parquet probe's
    /// first-match short circuit never pulls later entries.
    fn listing_entries<'a, T>(
        dir: &'a Path,
        listing: io::Result<impl Iterator<Item = io::Result<T>> + 'a>,
    ) -> Result<
        impl Iterator<Item = Result<T, Box<dyn Error + Send + Sync>>> + 'a,
        Box<dyn Error + Send + Sync>,
    > {
        let entries = listing.map_err(|e| DirProbeError::listing(dir, e))?;
        Ok(entries.map(move |entry| entry.map_err(|e| DirProbeError::listing(dir, e))))
    }

    /// Fault-injection seam for `list_directory`; the open/entry failure
    /// mapping is shared with the parquet probe in `listing_entries`.
    fn list_immediate_child_names(
        dir: &Path,
        listing: io::Result<impl Iterator<Item = io::Result<OsString>>>,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        let mut names = Vec::new();

        for entry in Self::listing_entries(dir, listing)? {
            // Preserve the existing policy of skipping names this String API cannot represent.
            if let Some(name) = entry?.to_str() {
                names.push(name.to_string());
            }
        }

        Ok(names)
    }

    /// Private fault-injection seam: listing failures are not portably reproducible
    /// on disk (root bypasses permissions); entry paths avoid fabricating DirEntry.
    /// The open/entry failure mapping is shared with the name listing in
    /// `listing_entries`.
    fn has_parquet_in_dir(
        dir: &Path,
        listing: io::Result<impl Iterator<Item = io::Result<PathBuf>>>,
    ) -> Result<bool, Box<dyn Error + Send + Sync>> {
        for entry in Self::listing_entries(dir, listing)? {
            let path = entry?;
            if let Some(ext) = path.extension() {
                if ext == "parquet" {
                    return Ok(true);
                }
            }
        }
        Ok(false)
    }

    /// Recursively list all files under a directory.
    fn list_all_objects_recursive(
        current: &Path,
        root_prefix: &str,
        results: &mut Vec<String>,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        if current.is_file() {
            // Convert to relative path from root_prefix
            if let Ok(relative) = current.strip_prefix(root_prefix) {
                results.push(relative.to_string_lossy().to_string());
            }
            return Ok(());
        }

        if current.is_dir() {
            for entry in fs::read_dir(current)? {
                let entry = entry?;
                let path = entry.path();
                Self::list_all_objects_recursive(&path, root_prefix, results)?;
            }
        }

        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::ffi::OsString;
    use std::io;
    use std::path::{Path, PathBuf};

    #[test]
    fn local_read_file_missing_path_errors() {
        let backend = LocalStorageBackend::new();
        let err = backend
            .read_file("/no/such/empiroar/file")
            .expect_err("reading a nonexistent file must error");
        assert_eq!(
            err.downcast_ref::<io::Error>().map(|e| e.kind()),
            Some(io::ErrorKind::NotFound)
        );
    }

    #[test]
    fn local_copy_file_to_local_missing_source_errors() {
        let backend = LocalStorageBackend::new();
        let temp = tempfile::tempdir().unwrap();
        let dest = temp.path().join("nested/out.bin");
        let err = backend
            .copy_file_to_local("/no/such/empiroar/source", &dest)
            .expect_err("copying a nonexistent source must error");
        assert_eq!(
            err.downcast_ref::<io::Error>().map(|e| e.kind()),
            Some(io::ErrorKind::NotFound)
        );
    }

    #[test]
    fn dir_probe_error_display_names_action_path_and_source() {
        for (err, expected) in [
            (
                DirProbeError::stat(Path::new("/probe/blocked"), io::Error::other("boom")),
                "failed to stat '/probe/blocked': boom",
            ),
            (
                DirProbeError::listing(Path::new("/probe/blocked"), io::Error::other("boom")),
                "failed to list directory '/probe/blocked': boom",
            ),
        ] {
            assert_eq!(err.to_string(), expected);
            let source = err
                .source()
                .expect("the original I/O failure must remain in the error chain")
                .downcast_ref::<io::Error>()
                .expect("the source must retain its I/O error type");
            assert_eq!(source.kind(), io::ErrorKind::Other);
            assert_eq!(source.to_string(), "boom");
            assert!(source.source().is_none());
        }
    }

    #[test]
    fn classify_stat_reads_only_not_found_as_absent() {
        let probe = Path::new("/probe/stat");
        let absent = LocalStorageBackend::classify_stat(
            probe,
            Err(io::Error::from(io::ErrorKind::NotFound)),
        )
        .expect("absence is not a probe failure");
        assert!(absent.is_none());

        for kind in [
            io::ErrorKind::PermissionDenied,
            io::ErrorKind::NotADirectory,
        ] {
            let err = LocalStorageBackend::classify_stat(probe, Err(io::Error::from(kind)))
                .expect_err("a stat failure must not read as absent");
            let probe_err = err
                .downcast_ref::<DirProbeError>()
                .expect("the stat failure keeps its probe type");
            assert_eq!(probe_err.path, probe);
            assert_eq!(probe_err.source.kind(), kind);
        }
    }

    #[test]
    fn local_existence_probes_fail_closed_on_a_stat_failure() {
        let backend = LocalStorageBackend::new();
        let temp = tempfile::tempdir().unwrap();
        let file = temp.path().join("prune.in");
        fs::write(&file, b"chr1:1:A:T\n").unwrap();
        let missing = temp.path().join("missing");
        let missing = missing.to_str().unwrap();

        assert!(!backend.exists(missing).unwrap());
        assert!(!backend.is_directory(missing).unwrap());
        assert!(!backend.file_exists(missing).unwrap());
        assert!(backend.file_exists(file.to_str().unwrap()).unwrap());
        assert!(!backend.is_directory(file.to_str().unwrap()).unwrap());
        assert!(backend.is_directory(temp.path().to_str().unwrap()).unwrap());

        // Under a regular file (ENOTDIR) and past NAME_MAX (ENAMETOOLONG) stat
        // fails without proving the path is absent.
        let under_file = file.join("child");
        let too_long = temp.path().join("x".repeat(512));
        for path in [under_file.to_str().unwrap(), too_long.to_str().unwrap()] {
            for (probe, result) in [
                ("exists", backend.exists(path)),
                ("is_directory", backend.is_directory(path)),
                ("file_exists", backend.file_exists(path)),
            ] {
                let err = result.expect_err(probe);
                assert!(
                    err.to_string().starts_with("failed to stat"),
                    "{probe} {path}: {err}"
                );
            }
        }
    }

    #[test]
    fn has_parquet_in_dir_open_failure_propagates_with_path_and_io_source() {
        let open_failure: io::Result<std::vec::IntoIter<io::Result<PathBuf>>> =
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "simulated directory-open failure",
            ));

        let err =
            LocalStorageBackend::has_parquet_in_dir(Path::new("/probe/blocked"), open_failure)
                .expect_err("a directory-open failure must not read as unoccupied");

        let message = err.to_string();
        assert!(
            message.contains("/probe/blocked"),
            "the backend must name the probed directory, got: {message}"
        );
        let probe = err
            .downcast_ref::<DirProbeError>()
            .expect("the probe error must keep its own type");
        assert_eq!(probe.source.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            probe
                .source
                .to_string()
                .contains("simulated directory-open failure"),
            "the I/O failure must be retained verbatim"
        );
        assert_eq!(probe.path, Path::new("/probe/blocked"));
    }

    #[test]
    fn has_parquet_in_dir_entry_failure_propagates_even_with_parquet_later() {
        let listed: Vec<io::Result<PathBuf>> = vec![
            Ok(PathBuf::from("part-0.txt")),
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "simulated mid-listing entry failure",
            )),
            Ok(PathBuf::from("part-1.parquet")),
        ];

        let err = LocalStorageBackend::has_parquet_in_dir(
            Path::new("/probe/flaky"),
            Ok(listed.into_iter()),
        )
        .expect_err("a per-entry listing failure must not read as unoccupied");

        let message = err.to_string();
        assert!(
            message.contains("/probe/flaky"),
            "the backend must name the probed directory, got: {message}"
        );
        let probe = err
            .downcast_ref::<DirProbeError>()
            .expect("the probe error must keep its own type");
        assert_eq!(probe.source.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            probe
                .source
                .to_string()
                .contains("simulated mid-listing entry failure"),
            "the I/O failure must be retained verbatim"
        );
    }

    #[test]
    fn has_parquet_in_dir_occupancy_follows_immediate_child_names() {
        let dir = Path::new("/probe/occupied-or-not");

        let empty: Vec<io::Result<PathBuf>> = vec![];
        assert!(!LocalStorageBackend::has_parquet_in_dir(dir, Ok(empty.into_iter())).unwrap());

        let non_parquet = vec![
            Ok(PathBuf::from("part-0.txt")),
            Ok(PathBuf::from("part-1.PARQUET")),
            Ok(PathBuf::from("part-2.parquet.bak")),
        ];
        assert!(
            !LocalStorageBackend::has_parquet_in_dir(dir, Ok(non_parquet.into_iter())).unwrap()
        );

        let occupied = vec![
            Ok(PathBuf::from("part-0.txt")),
            Ok(PathBuf::from("part-1.parquet")),
        ];
        assert!(LocalStorageBackend::has_parquet_in_dir(dir, Ok(occupied.into_iter())).unwrap());
    }

    #[test]
    fn has_parquet_in_dir_short_circuits_before_consuming_entries_after_first_match() {
        let dir = Path::new("/probe/short-circuit");

        // Characterizes the existing short circuit: occupancy is decided at the
        // first match, so a failure sitting after it must stay unconsumed.
        // Draining the listing would flip a decided probe to an error.
        let listed: Vec<io::Result<PathBuf>> = vec![
            Ok(PathBuf::from("part-0.parquet")),
            Err(io::Error::other("simulated post-match entry failure")),
        ];
        assert!(LocalStorageBackend::has_parquet_in_dir(dir, Ok(listed.into_iter())).unwrap());

        // A pull past the match panics, so an eager drain (collect, try_fold)
        // aborts the test instead of passing: the probe must stop at the match.
        let matched: Vec<io::Result<PathBuf>> = vec![Ok(PathBuf::from("part-0.parquet"))];
        let listed = matched.into_iter().chain(std::iter::once_with(|| {
            panic!("occupancy is decided at the first parquet match")
        }));
        assert!(LocalStorageBackend::has_parquet_in_dir(dir, Ok(listed)).unwrap());
    }

    #[test]
    fn list_immediate_child_names_open_failure_propagates_with_path_and_io_source() {
        let open_failure: io::Result<std::vec::IntoIter<io::Result<OsString>>> =
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "simulated directory-open failure",
            ));

        let err = LocalStorageBackend::list_immediate_child_names(
            Path::new("/probe/blocked"),
            open_failure,
        )
        .expect_err("a directory-open failure must not read as an empty listing");

        let message = err.to_string();
        assert!(
            message.contains("/probe/blocked"),
            "the backend must name the listed directory, got: {message}"
        );
        let probe = err
            .downcast_ref::<DirProbeError>()
            .expect("the probe error must keep its own type");
        assert_eq!(probe.source.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            probe
                .source
                .to_string()
                .contains("simulated directory-open failure"),
            "the I/O failure must be retained verbatim"
        );
        assert_eq!(probe.path, Path::new("/probe/blocked"));
    }

    #[test]
    fn list_immediate_child_names_entry_failure_propagates_despite_valid_names() {
        let listed: Vec<io::Result<OsString>> = vec![
            Ok(OsString::from("part-0.parquet")),
            Err(io::Error::new(
                io::ErrorKind::PermissionDenied,
                "simulated mid-listing entry failure",
            )),
        ];

        let err = LocalStorageBackend::list_immediate_child_names(
            Path::new("/probe/flaky"),
            Ok(listed.into_iter()),
        )
        .expect_err("a per-entry listing failure must not read as a partial listing");

        let message = err.to_string();
        assert!(
            message.contains("/probe/flaky"),
            "the backend must name the listed directory, got: {message}"
        );
        let probe = err
            .downcast_ref::<DirProbeError>()
            .expect("the probe error must keep its own type");
        assert_eq!(probe.source.kind(), io::ErrorKind::PermissionDenied);
        assert!(
            probe
                .source
                .to_string()
                .contains("simulated mid-listing entry failure"),
            "the I/O failure must be retained verbatim"
        );
        assert_eq!(probe.path, Path::new("/probe/flaky"));
    }

    #[cfg(unix)]
    #[test]
    fn list_immediate_child_names_skips_non_utf8_names() {
        use std::os::unix::ffi::OsStringExt;

        // Inject bytes directly because APFS refuses non-UTF-8 names on disk.
        let listed: Vec<io::Result<OsString>> = vec![
            Ok(OsString::from_vec(b"part-\xff.parquet".to_vec())),
            Ok(OsString::from("part-0.parquet")),
        ];

        let names = LocalStorageBackend::list_immediate_child_names(
            Path::new("/probe/mixed"),
            Ok(listed.into_iter()),
        )
        .unwrap();

        assert_eq!(
            names,
            vec!["part-0.parquet".to_string()],
            "only the non-UTF-8 name is skipped; its valid sibling still lists"
        );
    }
}
