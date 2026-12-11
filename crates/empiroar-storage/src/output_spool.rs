//! A seekable output that becomes an object when it is finished.
//!
//! # Why a writer needs this
//!
//! Some container formats cannot be written in one forward pass. A BGEN header
//! carries the variant count `M`, and a writer streaming variants does not know
//! it until the last one is written, so it has to seek back to byte 8 and patch
//! the field. An object store offers no such thing: a PUT is atomic and there is
//! nothing to seek.
//!
//! [`OutputSpool`] resolves that by writing to a local file either way, and
//! uploading on [`OutputSpool::finish`] when the destination is remote. A local
//! destination is written in place, so the common case pays nothing.
//!
//! # Why `finish` is not `Drop`
//!
//! An upload can fail, and a failed upload has to be reported. A destructor that
//! swallowed the error would leave the caller believing a dataset exists that
//! does not, which is the failure this whole module exists to make impossible.

use std::fs::File;
use std::io::{self, BufWriter, Seek, SeekFrom, Write};
use std::path::PathBuf;
use std::sync::Arc;

use crate::{is_remote, StorageBackend};

/// Write buffer size.
///
/// A container writer emits its framing one field at a time — a BGEN variant
/// costs about fifteen `write_all` calls before its payload — and an unbuffered
/// `File` turns each into a syscall, which at whole-genome scale dominates the
/// export. A probability payload larger than this bypasses the buffer entirely
/// (`BufWriter` writes straight through above its capacity), so the bulk bytes
/// are not copied twice.
const WRITE_BUFFER_BYTES: usize = 256 * 1024;

/// Where a spooled output ends up.
enum Destination {
    /// Written straight through; nothing to do on finish.
    Local(PathBuf),
    /// Staged locally, then uploaded as one object.
    Remote {
        storage: Arc<dyn StorageBackend>,
        uri: String,
        staged: PathBuf,
    },
}

/// A `Write + Seek` sink that lands at a local path or an object-store URI.
///
/// Buffered, and safely so: `BufWriter`'s own `Seek` flushes before it moves the
/// cursor, so a writer that seeks back to patch a header field still patches the
/// bytes it means to.
pub struct OutputSpool {
    file: BufWriter<File>,
    destination: Destination,
    /// Kept alive so the staging directory outlives the file inside it.
    _staging: Option<tempfile::TempDir>,
}

impl OutputSpool {
    /// Open a spool for `uri`, creating any missing local parent directory.
    pub fn create(uri: &str, storage: Arc<dyn StorageBackend>) -> io::Result<Self> {
        if is_remote(uri) {
            let staging = tempfile::TempDir::new()?;
            let staged = staging.path().join("output");
            let file = File::create(&staged)?;
            Ok(Self {
                file: BufWriter::with_capacity(WRITE_BUFFER_BYTES, file),
                destination: Destination::Remote {
                    storage,
                    uri: uri.to_string(),
                    staged,
                },
                _staging: Some(staging),
            })
        } else {
            let path = PathBuf::from(uri);
            if let Some(parent) = path.parent() {
                if !parent.as_os_str().is_empty() {
                    std::fs::create_dir_all(parent)?;
                }
            }
            let file = File::create(&path)?;
            Ok(Self {
                file: BufWriter::with_capacity(WRITE_BUFFER_BYTES, file),
                destination: Destination::Local(path),
                _staging: None,
            })
        }
    }

    /// Flush, upload if remote, and report where the output landed.
    ///
    /// Buffering moves the moment a write can fail: a full disk surfaces here
    /// rather than at the `write_all` that overflowed the buffer, so this error
    /// must never be discarded.
    pub fn finish(mut self) -> io::Result<String> {
        self.file
            .flush()
            .map_err(|e| io::Error::other(format!("failed to flush the output buffer: {e}")))?;
        match self.destination {
            Destination::Local(path) => Ok(path.to_string_lossy().into_owned()),
            Destination::Remote {
                storage,
                uri,
                staged,
            } => {
                drop(self.file);
                // Streamed rather than read into a `Vec` and handed to
                // `write_file`: an export is as large as the cohort, and a peak
                // RSS equal to the output is the difference between a
                // whole-genome BGEN or PGEN export that runs and one that is
                // killed by the OOM reaper on the machine that wrote it.
                storage
                    .copy_file_from_local(&staged, &uri)
                    .map_err(|e| io::Error::other(format!("failed to upload {uri}: {e}")))?;
                Ok(uri)
            }
        }
    }
}

impl Write for OutputSpool {
    fn write(&mut self, buf: &[u8]) -> io::Result<usize> {
        self.file.write(buf)
    }
    fn flush(&mut self) -> io::Result<()> {
        self.file.flush()
    }
}

impl Seek for OutputSpool {
    fn seek(&mut self, pos: SeekFrom) -> io::Result<u64> {
        self.file.seek(pos)
    }
}
