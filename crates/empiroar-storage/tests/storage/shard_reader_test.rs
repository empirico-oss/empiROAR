//! Tests for [`empiroar_storage::shard_reader`].
//!
//! These target [`RangeReader`] specifically, because it is the only part of the
//! module whose behaviour is not obvious from its type. `ShardHandle::Local`
//! hands back a `BufReader<File>` and `RemoteAccess::Stage` delegates to
//! `copy_file_to_local`; the remote-range path, by contrast, has two properties
//! that a decoder silently depends on and that nothing asserted before this file
//! existed:
//!
//! 1. a scan issues each aligned range **exactly once**, and the fetch offset is
//!    *floored* to a block multiple rather than taken from the cursor. Get either
//!    wrong and the reader still returns correct bytes, so only a request count
//!    catches it. Note that the flooring is invisible to a purely sequential read:
//!    `Read::read` never returns past the end of the cached block, so the cursor
//!    re-aligns itself at every boundary. It is observable only after a seek to an
//!    unaligned offset outside the cached block, which is exactly what an
//!    index-driven batch read does, so the test below covers both in one pass;
//! 2. an object that returns no bytes inside its declared length is an **error**,
//!    not EOF. Reporting EOF would hand the decoder a silently truncated stream,
//!    which is the failure mode to guard against.

use std::error::Error;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::{Arc, Mutex};

use empiroar_storage::shard_reader::RangeReader;
use empiroar_storage::{InMemoryStorageBackend, StorageBackend};

/// A [`StorageBackend`] that records every `read_range` and otherwise delegates.
///
/// `InMemoryStorageBackend` alone cannot express either property under test: the
/// first needs the *sequence of requests*, not the bytes, and the second needs a
/// backend that under-delivers on purpose.
struct RecordingBackend {
    inner: Arc<dyn StorageBackend>,
    /// Every `(offset, len)` asked for, in call order.
    ranges: Mutex<Vec<(u64, usize)>>,
    /// When set, `read_range` returns an empty vec from this call index onward,
    /// standing in for an object replaced by a shorter one mid-read.
    truncate_from_call: Option<usize>,
}

impl RecordingBackend {
    fn new(inner: Arc<dyn StorageBackend>) -> Self {
        Self {
            inner,
            ranges: Mutex::new(Vec::new()),
            truncate_from_call: None,
        }
    }

    fn truncating_from(mut self, call_index: usize) -> Self {
        self.truncate_from_call = Some(call_index);
        self
    }

    fn ranges(&self) -> Vec<(u64, usize)> {
        self.ranges.lock().expect("lock is never poisoned").clone()
    }
}

impl StorageBackend for RecordingBackend {
    fn read_range(
        &self,
        path: &str,
        offset: u64,
        len: usize,
    ) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        let call_index = {
            let mut ranges = self.ranges.lock().expect("lock is never poisoned");
            ranges.push((offset, len));
            ranges.len() - 1
        };
        if self
            .truncate_from_call
            .is_some_and(|from| call_index >= from)
        {
            return Ok(Vec::new());
        }
        self.inner.read_range(path, offset, len)
    }

    // Everything below is plain delegation; none of it is exercised here.
    fn exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.exists(path)
    }
    fn list_directory(&self, path: &str) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        self.inner.list_directory(path)
    }
    fn is_directory(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.is_directory(path)
    }
    fn create_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.create_dir_all(path)
    }
    fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.remove_dir_all(path)
    }
    fn remove_file(&self, path: &str) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.remove_file(path)
    }
    fn supports_exact_file_removal(&self) -> bool {
        self.inner.supports_exact_file_removal()
    }
    fn write_file(&self, path: &str, data: Vec<u8>) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.write_file(path, data)
    }
    fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn Error + Send + Sync>> {
        self.inner.read_file(path)
    }
    fn file_size(&self, path: &str) -> Result<u64, Box<dyn Error + Send + Sync>> {
        self.inner.file_size(path)
    }
    fn copy_file_to_local(
        &self,
        source_path: &str,
        destination_path: &Path,
    ) -> Result<(), Box<dyn Error + Send + Sync>> {
        self.inner.copy_file_to_local(source_path, destination_path)
    }
    fn file_exists(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.file_exists(path)
    }
    fn has_parquet_files(&self, path: &str) -> Result<bool, Box<dyn Error + Send + Sync>> {
        self.inner.has_parquet_files(path)
    }
    fn join_path(&self, base: &str, component: &str) -> String {
        self.inner.join_path(base, component)
    }
    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn Error + Send + Sync>> {
        self.inner.list_all_objects_with_prefix(prefix)
    }
}

const URI: &str = "gs://bucket/shard.bin";
const BLOCK: usize = 4096;

/// A body whose every byte is a function of its offset, so a misplaced range
/// shows up as wrong *content* and not merely a wrong count.
fn body(len: usize) -> Vec<u8> {
    (0..len).map(|i| (i % 251) as u8).collect()
}

fn recording(len: usize) -> Arc<RecordingBackend> {
    let inner = Arc::new(InMemoryStorageBackend::new());
    inner
        .write_file(URI, body(len))
        .expect("in-memory write cannot fail");
    Arc::new(RecordingBackend::new(inner))
}

fn reader(backend: &Arc<RecordingBackend>, len: u64) -> RangeReader {
    RangeReader::new(
        Arc::clone(backend) as Arc<dyn StorageBackend>,
        URI.to_string(),
        len,
        BLOCK,
    )
}

#[test]
fn a_remote_shard_reads_through_aligned_blocks() {
    // 2.5 blocks, so the final range is a partial one.
    let len = BLOCK * 2 + BLOCK / 2;
    let backend = recording(len);
    let mut reader = reader(&backend, len as u64);

    let mut got = Vec::new();
    reader.read_to_end(&mut got).expect("sequential read");

    assert_eq!(got, body(len), "bytes must survive the block boundaries");
    assert_eq!(
        backend.ranges(),
        vec![
            (0, BLOCK),
            (BLOCK as u64, BLOCK),
            (2 * BLOCK as u64, BLOCK / 2),
        ],
        "each aligned block must be fetched exactly once, and the tail request \
         must be the true remainder rather than a full block over the end"
    );

    // Now the half the sequential pass cannot see. The cache currently holds the
    // tail block, so seeking back to an offset 7 bytes into block 1 is a miss, and
    // the refill must be floored to the block boundary. Fetching `block_bytes`
    // starting at the cursor instead would still return the right byte here while
    // permanently misaligning the cache, so every later boundary crossing would
    // re-fetch bytes it already held.
    reader
        .seek(SeekFrom::Start(BLOCK as u64 + 7))
        .expect("seek");
    let mut one = [0u8; 1];
    reader
        .read_exact(&mut one)
        .expect("read after the backwards seek");
    assert_eq!(one[0], ((BLOCK + 7) % 251) as u8);
    assert_eq!(
        backend.ranges().last().copied(),
        Some((BLOCK as u64, BLOCK)),
        "the refill offset must be floored to the block boundary, not the cursor"
    );
}

#[test]
fn a_seek_inside_the_cached_block_issues_no_request() {
    let len = BLOCK * 2;
    let backend = recording(len);
    let mut reader = reader(&backend, len as u64);

    let mut first = [0u8; 16];
    reader.read_exact(&mut first).expect("prime the cache");
    assert_eq!(backend.ranges(), vec![(0, BLOCK)]);

    // Backwards and forwards inside [0, BLOCK) — the pattern an index-driven
    // batch read produces when two anchors land in the same block.
    for pos in [0u64, 4095, 1000] {
        reader.seek(SeekFrom::Start(pos)).expect("seek");
        let mut one = [0u8; 1];
        reader.read_exact(&mut one).expect("read");
        assert_eq!(one[0], (pos as usize % 251) as u8);
    }
    assert_eq!(
        backend.ranges(),
        vec![(0, BLOCK)],
        "three seeks within the cached block must not refill it"
    );

    // Crossing the boundary is the one refill, and it is aligned.
    reader
        .seek(SeekFrom::Start(BLOCK as u64 + 7))
        .expect("seek");
    let mut one = [0u8; 1];
    reader.read_exact(&mut one).expect("read");
    assert_eq!(backend.ranges(), vec![(0, BLOCK), (BLOCK as u64, BLOCK)]);
}

#[test]
fn seeking_past_the_end_reports_eof_without_a_request() {
    let len = BLOCK;
    let backend = recording(len);
    let mut reader = reader(&backend, len as u64);

    let at = reader
        .seek(SeekFrom::Start(len as u64 * 4))
        .expect("seeking past the end is legal for a reader");
    assert_eq!(at, len as u64 * 4);

    let mut buf = [0u8; 8];
    assert_eq!(reader.read(&mut buf).expect("read at eof"), 0);
    assert!(
        backend.ranges().is_empty(),
        "past-the-end is decided from the known length, not by asking the store"
    );
}

#[test]
fn seeking_before_the_start_is_an_error_not_a_wrap() {
    let backend = recording(BLOCK);
    let mut reader = reader(&backend, BLOCK as u64);
    let err = reader
        .seek(SeekFrom::Current(-1))
        .expect_err("a negative absolute position must not wrap to u64::MAX");
    assert_eq!(err.kind(), std::io::ErrorKind::InvalidInput);
}

#[test]
fn an_object_that_shrinks_mid_read_is_an_error_not_a_short_stream() {
    // The reader was told the object is two blocks long, but the store stops
    // delivering after the first — a truncated or replaced object.
    let len = BLOCK * 2;
    let inner = Arc::new(InMemoryStorageBackend::new());
    inner
        .write_file(URI, body(len))
        .expect("in-memory write cannot fail");
    let backend = Arc::new(RecordingBackend::new(inner).truncating_from(1));
    let mut reader = reader(&backend, len as u64);

    let mut got = Vec::new();
    let err = reader
        .read_to_end(&mut got)
        .expect_err("a short delivery inside the declared length must fail");

    assert_eq!(err.kind(), std::io::ErrorKind::UnexpectedEof);
    assert!(
        err.to_string().contains("changed while it was being read"),
        "the message must say the object moved under us, not merely 'eof': {err}"
    );
    assert_eq!(
        got.len(),
        BLOCK,
        "the first block was legitimately delivered and is kept; the point is \
         that the caller is told the rest is missing instead of seeing a clean \
         end of stream at half the length"
    );
}

#[test]
fn a_zero_length_object_is_empty_without_a_request() {
    let backend = recording(0);
    let reader = reader(&backend, 0);
    assert!(reader.is_empty());
    assert_eq!(reader.len(), 0);
    assert_eq!(reader.uri(), URI);
    assert!(backend.ranges().is_empty());
}
