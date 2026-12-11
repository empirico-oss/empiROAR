//! Live uploader thread for numbered cloud log parts.
//!
//! One thread uploads complete lines past the writer cursor on the schedule.
//! `finish` stops that thread between parts, then the sink publishes.

use std::path::Path;
use std::sync::mpsc::{Receiver, RecvTimeoutError, SyncSender};
use std::thread::JoinHandle;
use std::time::Instant;

use super::segments_writer::{spool_len, SegmentWriter, UploadPass, UploadSchedule};

pub(crate) struct Uploader {
    pub(crate) stop: SyncSender<()>,
    pub(crate) handle: JoinHandle<SegmentWriter>,
}

pub(crate) fn upload_until_stopped(
    mut writer: SegmentWriter,
    spool: &Path,
    schedule: UploadSchedule,
    stopped: &Receiver<()>,
) -> SegmentWriter {
    let mut last_upload = Instant::now();
    let mut failing = false;
    loop {
        match stopped.recv_timeout(schedule.poll) {
            Err(RecvTimeoutError::Timeout) => {}
            Err(RecvTimeoutError::Disconnected) | Ok(()) => return writer,
        }
        let due = last_upload.elapsed() >= schedule.interval;
        if !due && writer.pending(spool_len(spool)) < schedule.max_segment_bytes {
            continue;
        }
        // The session worker owns the spool. `metadata.len()` can include a
        // line the worker has not finished writing; `complete_prefix` refuses
        // that torn tail, and the cursor advances only after the put returns.
        let len = spool_len(spool);
        let before = writer.cursor;
        // Stop between parts. The put already in `upload_one` finishes; the
        // next part does not start, so a cancel does not wait out the rest
        // of the spool. A stop observed here has been taken off the channel,
        // so this loop returns instead of treating the pass as another tick.
        match writer.upload_through(spool, len, Some(stopped)) {
            Ok(UploadPass::Stopped) => return writer,
            Ok(UploadPass::CaughtUp) => {
                if writer.cursor != before {
                    last_upload = Instant::now();
                }
                failing = false;
            }
            Err(err) if !failing => {
                failing = true;
                log::warn!("run log segment upload failed, will retry: {err}");
            }
            Err(_) => {}
        }
    }
}
