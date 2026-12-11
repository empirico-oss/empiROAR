//! `OutputSpool`: seek-back-and-patch, on a local path and on an object store.
//!
//! The sink is buffered, so the case worth pinning is a writer that patches a
//! header field it could not know until the last record — BGEN's variant count.
//! `BufWriter` flushes before it seeks, but nothing in the type system says so,
//! and a regression there would corrupt the header of every exported file while
//! raising no error.

use std::io::{Seek, SeekFrom, Write};
use std::sync::Arc;

use empiroar_storage::output_spool::OutputSpool;
use empiroar_storage::{InMemoryStorageBackend, LocalStorageBackend, StorageBackend};
use tempfile::TempDir;

fn local() -> Arc<dyn StorageBackend> {
    Arc::new(LocalStorageBackend::new())
}

/// Enough bytes to overflow the write buffer several times over, so the patched
/// field is long since out of the buffer and back on disk by the time the seek
/// happens. A buffer-sized payload would pass with the flush removed.
const BULK: usize = 1024 * 1024;

#[test]
fn a_patched_header_field_survives_a_buffered_write() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("out.bin");

    let mut spool = OutputSpool::create(&path.to_string_lossy(), local()).unwrap();
    spool.write_all(&[0u8; 8]).unwrap();
    spool.write_all(&vec![7u8; BULK]).unwrap();
    spool.seek(SeekFrom::Start(4)).unwrap();
    spool.write_all(&99u32.to_le_bytes()).unwrap();
    let landed = spool.finish().unwrap();

    assert_eq!(landed, path.to_string_lossy());
    let bytes = std::fs::read(&path).unwrap();
    assert_eq!(bytes.len(), 8 + BULK, "the seek must not truncate");
    assert_eq!(
        u32::from_le_bytes(bytes[4..8].try_into().unwrap()),
        99,
        "the patched field"
    );
    assert!(
        bytes[8..].iter().all(|b| *b == 7),
        "the bulk payload must be untouched by the patch"
    );
}

#[test]
fn a_remote_destination_becomes_one_object_on_finish() {
    let storage = Arc::new(InMemoryStorageBackend::new());
    let uri = "gs://bucket/cohort/out.bin";

    let mut spool = OutputSpool::create(uri, storage.clone()).unwrap();
    spool.write_all(&[0u8; 8]).unwrap();
    spool.write_all(&vec![3u8; BULK]).unwrap();
    spool.seek(SeekFrom::Start(4)).unwrap();
    spool.write_all(&42u32.to_le_bytes()).unwrap();

    // Nothing may exist until `finish`: a reader that found a half-written
    // object could not tell it from a complete one.
    assert!(!storage.file_exists(uri).unwrap());

    let landed = spool.finish().unwrap();
    assert_eq!(landed, uri);

    let bytes = storage.read_file(uri).unwrap();
    assert_eq!(bytes.len(), 8 + BULK);
    assert_eq!(u32::from_le_bytes(bytes[4..8].try_into().unwrap()), 42);
}

#[test]
fn a_missing_local_parent_directory_is_created() {
    let dir = TempDir::new().unwrap();
    let path = dir.path().join("nested/deeper/out.bin");

    let mut spool = OutputSpool::create(&path.to_string_lossy(), local()).unwrap();
    spool.write_all(b"payload").unwrap();
    spool.finish().unwrap();

    assert_eq!(std::fs::read(&path).unwrap(), b"payload");
}
