//! Numbered part writer for a cloud run log.
//!
//! One writer uploads complete lines of a local spool past a cursor. A failed
//! put leaves the cursor, so the retry rewrites the same part number.

use std::fs::File;
use std::io::{Read, Seek, SeekFrom};
use std::path::Path;
use std::sync::mpsc::{self, Receiver, RecvTimeoutError};
use std::sync::Arc;
use std::thread;
use std::time::Duration;

use empiroar_storage::StorageBackend;

/// When the uploader runs and how large a part may be.
#[derive(Debug, Clone, Copy)]
pub(crate) struct UploadSchedule {
    /// Upload whatever is waiting at least this often.
    pub(crate) interval: Duration,
    /// How often the spool is checked against `max_segment_bytes`.
    pub(crate) poll: Duration,
    /// Largest part. A part ends on a newline unless one line is longer.
    pub(crate) max_segment_bytes: u64,
    /// How long `finish` and `shutdown` wait for an in-flight put.
    ///
    /// The uploader notices stop only between parts. A put already inside
    /// A put inside `upload_one` holds `JoinHandle::join` until the storage call
    /// returns, and a stalled GCS put has no request timeout. Past this
    /// deadline the caller returns and the thread is detached. Parts already
    /// uploaded stay; publish does not run.
    pub(crate) join_timeout: Duration,
}

impl Default for UploadSchedule {
    fn default() -> Self {
        Self {
            interval: Duration::from_secs(45),
            poll: Duration::from_secs(5),
            max_segment_bytes: 8 * 1024 * 1024,
            // Longer than one 16 MiB part on a slow link, short enough that a
            // Batch task cannot stay RUNNING for hours after the analysis
            // has already recorded failure.
            join_timeout: Duration::from_secs(120),
        }
    }
}

/// Why a bounded close wait did not finish.
///
/// `TimedOut` is the only variant that detaches a worker. `finish` matches
/// it to keep the slot reserved. The display text stays stable because the
/// session warning and the stall tests read it.
pub(crate) enum CloseError {
    TimedOut { what: String, deadline: Duration },
    Failed(String),
}

impl CloseError {
    pub(crate) fn is_timed_out(&self) -> bool {
        matches!(self, Self::TimedOut { .. })
    }
}

impl std::fmt::Display for CloseError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::TimedOut { what, deadline } => {
                write!(f, "{what} did not return within {deadline:?}")
            }
            Self::Failed(message) => f.write_str(message),
        }
    }
}

/// Spool length the uploader and `finish` both read. A missing spool is empty.
pub(crate) fn spool_len(spool: &Path) -> u64 {
    std::fs::metadata(spool).map(|meta| meta.len()).unwrap_or(0)
}

/// Why `upload_through` returned without an error.
pub(crate) enum UploadPass {
    /// Every complete line through `len` was uploaded, or nothing was pending.
    CaughtUp,
    /// Stop was received, or the stop sender was dropped. The in-flight put
    /// already returned. Later parts were not started.
    Stopped,
}

/// Uploads the complete lines of a local spool past a cursor, one numbered
/// part at a time. The uploader thread owns this; `finish` takes it back only
/// after that thread has joined.
pub(crate) struct SegmentWriter {
    pub(crate) storage: Arc<dyn StorageBackend>,
    pub(crate) logs_dir: String,
    pub(crate) object_name: String,
    pub(crate) prefix: String,
    max_segment_bytes: u64,
    /// Byte offset of the last successfully uploaded part. Advanced only after
    /// `write_file` returns.
    pub(crate) cursor: u64,
    /// Next part number. A failed put does not increment it.
    pub(crate) next_part: u32,
}

impl SegmentWriter {
    pub(crate) fn new(
        storage: Arc<dyn StorageBackend>,
        output_root: &str,
        object_name: String,
        schedule: &UploadSchedule,
    ) -> Self {
        let logs_dir = storage.join_path(output_root, "logs");
        let prefix = storage.join_path(&logs_dir, &format!("{object_name}.d"));
        Self {
            storage,
            logs_dir,
            object_name,
            prefix,
            max_segment_bytes: schedule.max_segment_bytes,
            cursor: 0,
            next_part: 1,
        }
    }

    /// Whether an earlier attempt with this run id left parts. A second
    /// numbering must not append to them. Only `part-NNNNNN.log` counts; a
    /// sibling such as `part-notes.txt` is not a part.
    ///
    /// A missing prefix is not a prior attempt. `list_directory` of a prefix
    /// that was never written is an empty list on the local and in-memory
    /// backends, and not-found on an object store. A 403 is not absence: the
    /// bucket may already hold `part-000001.log`, and treating denial as empty
    /// would restart the numbering and overwrite it. Any other list error
    /// still refuses, so a partial listing cannot hide a part.
    pub(crate) fn has_existing_parts(&self) -> Result<bool, String> {
        match self.storage.list_directory(&self.prefix) {
            Ok(names) => Ok(names.iter().any(|name| is_part_name(name))),
            Err(err) if list_is_absent(err.as_ref()) => Ok(false),
            Err(err) => Err(err.to_string()),
        }
    }

    pub(crate) fn part_path(&self, part: u32) -> String {
        self.storage
            .join_path(&self.prefix, &format!("part-{part:06}.log"))
    }

    pub(crate) fn pending(&self, spool_len: u64) -> u64 {
        spool_len.saturating_sub(self.cursor)
    }

    /// `part-NNNNNN.log` is six digits. Past 999_999 the name is seven digits,
    /// `is_part_name` ignores it, and `delete_parts` walks through a wrapped 0.
    fn reserve_part(&self) -> Result<u32, String> {
        const MAX_PART: u32 = 999_999;
        if self.next_part == 0 || self.next_part > MAX_PART {
            return Err(format!(
                "run log part number {} exceeds {MAX_PART}; refusing a name is_part_name would ignore",
                self.next_part
            ));
        }
        Ok(self.next_part)
    }

    /// Upload at most one part from `spool[cursor..len]`. A failed put leaves
    /// the cursor, so the retry rewrites the same key.
    pub(crate) fn upload_one(&mut self, spool: &Path, len: u64) -> Result<bool, String> {
        if len <= self.cursor {
            return Ok(false);
        }
        let part = self.reserve_part()?;
        let mut file = File::open(spool).map_err(|err| err.to_string())?;
        let want = (len - self.cursor).min(self.max_segment_bytes);
        file.seek(SeekFrom::Start(self.cursor))
            .map_err(|err| err.to_string())?;
        let mut chunk = Vec::with_capacity(want as usize);
        (&mut file)
            .take(want)
            .read_to_end(&mut chunk)
            .map_err(|err| err.to_string())?;
        let Some(complete) = complete_prefix(&chunk, self.max_segment_bytes) else {
            return Ok(false);
        };
        chunk.truncate(complete);
        let path = self.part_path(part);
        self.storage
            .write_file(&path, chunk)
            .map_err(|err| format!("{path}: {err}"))?;
        self.cursor += complete as u64;
        self.next_part += 1;
        Ok(true)
    }

    /// `upload_through` on a worker, bounded by `deadline`.
    ///
    /// The caller-thread upload is what `finish` does after the uploader
    /// has joined. A put inside it has the same missing request timeout as
    /// the live uploader. On timeout the worker is detached and the parts
    /// it may still write are left in place. The cursor stays where it was:
    /// `finish` must not publish or delete over a put that is still running.
    pub(crate) fn upload_through_deadline(
        &mut self,
        spool: &Path,
        len: u64,
        deadline: Duration,
    ) -> Result<(), CloseError> {
        let spool = spool.to_path_buf();
        self.on_deadline("run log tail upload", deadline, move |writer| {
            writer.upload_through(&spool, len, None).map(|_| ())
        })
    }

    pub(crate) fn upload_cancel_tail_deadline(
        &mut self,
        spool: &Path,
        len: u64,
        deadline: Duration,
    ) -> Result<(), CloseError> {
        let spool = spool.to_path_buf();
        self.on_deadline("run log cancel tail", deadline, move |writer| {
            writer.upload_cancel_tail(&spool, len)
        })
    }

    /// Move this writer to a worker, run `body`, and take the advanced cursor
    /// back. A timeout detaches the worker and leaves this cursor unchanged.
    fn on_deadline(
        &mut self,
        what: &str,
        deadline: Duration,
        body: impl FnOnce(&mut Self) -> Result<(), String> + Send + 'static,
    ) -> Result<(), CloseError> {
        let (tx, rx) = mpsc::channel();
        let mut writer = SegmentWriter {
            storage: Arc::clone(&self.storage),
            logs_dir: self.logs_dir.clone(),
            object_name: self.object_name.clone(),
            prefix: self.prefix.clone(),
            max_segment_bytes: self.max_segment_bytes,
            cursor: self.cursor,
            next_part: self.next_part,
        };
        let waiting = thread::Builder::new()
            .name("empiroar-log-tail".to_string())
            .spawn(move || {
                let result = body(&mut writer);
                let _ = tx.send((writer, result));
            });
        let Ok(waiting) = waiting else {
            return Err(CloseError::Failed(format!("{what} thread did not start")));
        };
        match rx.recv_timeout(deadline) {
            Ok((writer, Ok(()))) => {
                self.cursor = writer.cursor;
                self.next_part = writer.next_part;
                Ok(())
            }
            Ok((writer, Err(err))) => {
                self.cursor = writer.cursor;
                self.next_part = writer.next_part;
                Err(CloseError::Failed(err))
            }
            Err(RecvTimeoutError::Timeout) => {
                drop(waiting);
                Err(CloseError::TimedOut {
                    what: what.to_string(),
                    deadline,
                })
            }
            Err(RecvTimeoutError::Disconnected) => {
                Err(CloseError::Failed(format!("{what} stopped unexpectedly")))
            }
        }
    }

    /// Upload every complete line through `len`, one part at a time.
    ///
    /// `stopped` is checked before each part. A put already inside
    /// `upload_one` finishes; this loop does not start the next one. `None`
    /// is the finish path, which has already joined the uploader.
    ///
    /// `Stopped` is distinct from a finished pass. The receiver is consumed
    /// by this check, and the caller still holds the sender, so the outer
    /// worker cannot discover the same stop by polling again.
    pub(crate) fn upload_through(
        &mut self,
        spool: &Path,
        len: u64,
        stopped: Option<&Receiver<()>>,
    ) -> Result<UploadPass, String> {
        loop {
            if let Some(stopped) = stopped {
                match stopped.try_recv() {
                    Ok(()) => return Ok(UploadPass::Stopped),
                    Err(mpsc::TryRecvError::Disconnected) => return Ok(UploadPass::Stopped),
                    Err(mpsc::TryRecvError::Empty) => {}
                }
            }
            if !self.upload_one(spool, len)? {
                return Ok(UploadPass::CaughtUp);
            }
        }
    }

    /// Cancel tail: complete lines, then the torn fragment if one remains.
    ///
    /// A live upload refuses a torn tail so a later tick can finish the line.
    /// Cancel is the last upload. Leaving the fragment in the spool drops it
    /// when the spool is removed.
    fn upload_cancel_tail(&mut self, spool: &Path, len: u64) -> Result<(), String> {
        self.upload_through(spool, len, None)?;
        self.upload_torn_tail(spool, len)
    }

    pub(crate) fn upload_torn_tail(&mut self, spool: &Path, len: u64) -> Result<(), String> {
        if len <= self.cursor {
            return Ok(());
        }
        let mut file = File::open(spool).map_err(|err| err.to_string())?;
        let want = len - self.cursor;
        file.seek(SeekFrom::Start(self.cursor))
            .map_err(|err| err.to_string())?;
        let mut chunk = Vec::with_capacity(want as usize);
        (&mut file)
            .take(want)
            .read_to_end(&mut chunk)
            .map_err(|err| err.to_string())?;
        if chunk.is_empty() {
            return Ok(());
        }
        let part = self.reserve_part()?;
        let path = self.part_path(part);
        self.storage
            .write_file(&path, chunk)
            .map_err(|err| format!("{path}: {err}"))?;
        self.cursor = len;
        self.next_part += 1;
        Ok(())
    }

    /// Publish `spool` as `logs/{object}`. Parts stay until this returns `Ok`.
    ///
    /// `copy_file_from_local` on GCS is a resumable upload with a connect
    /// timeout and no request timeout. `deadline` is how long `finish` waits
    /// for that call. On timeout the copy thread is detached and this returns
    /// `Err`, so the caller does not delete parts a put may still be writing.
    pub(crate) fn publish(&self, spool: &Path, deadline: Duration) -> Result<String, CloseError> {
        let dest = self.storage.join_path(&self.logs_dir, &self.object_name);
        let storage = Arc::clone(&self.storage);
        let spool = spool.to_path_buf();
        let dest_for_copy = dest.clone();
        let (tx, rx) = mpsc::channel();
        let waiting = thread::Builder::new()
            .name("empiroar-log-publish".to_string())
            .spawn(move || {
                let result = storage
                    .copy_file_from_local(&spool, &dest_for_copy)
                    .map_err(|err| err.to_string());
                let _ = tx.send(result);
            });
        let Ok(waiting) = waiting else {
            return Err(CloseError::Failed(format!(
                "run log publish thread did not start for {dest}"
            )));
        };
        match rx.recv_timeout(deadline) {
            Ok(Ok(())) => Ok(dest),
            Ok(Err(err)) => Err(CloseError::Failed(err)),
            Err(RecvTimeoutError::Timeout) => {
                // The copy keeps the in-flight resumable PUT. Detach it so
                // this `finish` can return; the caller must not delete the
                // parts that PUT may still be writing.
                drop(waiting);
                Err(CloseError::TimedOut {
                    what: "run log publish".to_string(),
                    deadline,
                })
            }
            Err(RecvTimeoutError::Disconnected) => Err(CloseError::Failed(format!(
                "run log publish stopped unexpectedly for {dest}"
            ))),
        }
    }

    /// Delete exactly the parts this writer uploaded. No listing.
    pub(crate) fn delete_parts(&self) {
        for part in 1..self.next_part {
            if let Err(err) = self.storage.remove_file(&self.part_path(part)) {
                super::warn_logging(format!(
                    "run log part {} could not be deleted after publish: {err}",
                    self.part_path(part)
                ));
            }
        }
    }
}

/// A list of a prefix that does not exist. The local backend reports
/// not-found. Access denied is not absence: a 403 can hide parts that a
/// retry must not overwrite.
pub(crate) fn list_is_absent(err: &dyn std::error::Error) -> bool {
    let mut current = Some(err);
    while let Some(source) = current {
        let message = source.to_string();
        let debug = format!("{source:?}");
        if message.contains("NotFound")
            || message.contains("not found")
            || message.contains("No such file")
            || message.contains("404")
            || debug.contains("NotFound")
        {
            return true;
        }
        current = source.source();
    }
    false
}

/// `part-NNNNNN.log`. Anything else under the prefix is not a prior attempt.
pub(crate) fn is_part_name(name: &str) -> bool {
    let Some(rest) = name.strip_prefix("part-") else {
        return false;
    };
    let Some(digits) = rest.strip_suffix(".log") else {
        return false;
    };
    digits.len() == 6 && digits.bytes().all(|byte| byte.is_ascii_digit())
}

/// Length of the part `chunk` yields: through its last newline, or all of it
/// when it is a full segment of one unterminated line. `None` for a torn tail.
fn complete_prefix(chunk: &[u8], max_segment_bytes: u64) -> Option<usize> {
    match chunk.iter().rposition(|&byte| byte == b'\n') {
        Some(index) => Some(index + 1),
        None if chunk.len() as u64 == max_segment_bytes => Some(chunk.len()),
        None => None,
    }
}
