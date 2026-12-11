//! Shutdown, abort, and cancel for a staging repository.
//!
//! These methods own the happens-after edges between the writer, the
//! compaction coordinator, publication rollback, and staging cleanup.

use std::error::Error;
use std::fs;

use log::debug;

use empiroar_core::cancel::Cancelled;

use crate::record::ArrowResultRecord;
#[cfg(doc)]
use crate::record::ResultsRepository;

use super::finalize::RepositoryLifecycle;
use super::StagingResultsRepository;

impl<T: ArrowResultRecord + Clone + Send + 'static> StagingResultsRepository<T> {
    /// Close the write channel and join the writer pool, returning the seconds
    /// spent in the join.
    ///
    /// Idempotent: the sender is `take`n and the handles are drained, so a
    /// second call is a no-op. Every path that stops using this repository —
    /// `finalize` and abort alike — must go through here, because it
    /// is the only happens-after edge on "all staged files are closed on
    /// disk". Compaction reading a still-open file sees a footerless parquet
    /// (a former flake); `remove_dir_all` racing one sees the writer
    /// fail mid-`create`. A pool of one is the previous single-thread join.
    pub(super) fn shutdown_writer(&self) -> Result<f64, Box<dyn Error>> {
        // Drop the shared sender, then join every pool thread. A pool of one
        // is the previous single-handle join. A larger pool still has one
        // happens-after edge: this method returns only after every writer
        // has exited, so compaction and `remove_dir_all` cannot race an
        // open staged file.
        Ok(self
            .writer_pool
            .shutdown(&self.cancelled, &self.writer_error))
    }

    /// Stop accepting compaction work and join the coordinator's threads,
    /// returning the seconds spent doing so.
    ///
    /// Idempotent, since the coordinator is `take`n and its own `shutdown` is.
    /// Like [`Self::shutdown_writer`], this is a happens-after edge on staging:
    /// a compaction worker reads staged files, so the directory may not be
    /// removed until the workers are joined.
    pub(super) fn shutdown_coordinator(&self) -> f64 {
        let start = std::time::Instant::now();
        let mut coord_guard = self.compaction_coordinator.lock().unwrap();
        if let Some(coord) = coord_guard.take() {
            debug!("Shutting down compaction coordinator...");
            coord.shutdown();
            debug!("Compaction coordinator shut down");
        }
        start.elapsed().as_secs_f64()
    }

    /// Stop queue acceptance, discard pending work, and join only operations
    /// that were already active when shutdown began.
    pub(super) fn stop_background_work(&self) {
        self.cancelled.request();
        self.writer_pool.request_cancel();

        let mut coord_guard = self.compaction_coordinator.lock().unwrap();
        if let Some(coord) = coord_guard.take() {
            coord.cancel();
        }
        drop(coord_guard);
        // Cancel owns this path. A write error recorded while draining is not
        // the outcome `finish_cancelled_finalize` returns.
        let _ = self.shutdown_writer();
    }

    /// Abandon the run: quiesce every background thread, roll back publications
    /// not yet committed, and remove staged data while retaining any
    /// publication journal. A partition committed by
    /// [`ResultsRepository::on_partition_complete`] under
    /// [`Self::with_partition_commits`] stays published.
    ///
    /// For the error path, where the caller is propagating a failure and will
    /// never call `finalize`. Ordering is the whole point: dropping the
    /// repository would eventually close the channels, but cleanup issued while
    /// a thread is still working deletes directories out from under it.
    ///
    /// Queue acceptance is closed first, then both the coordinator and writer
    /// are joined before rollback. The coordinator step only bites for a caller
    /// that drives `on_partition_complete`, since otherwise no compaction is
    /// dispatched before `finalize` — it is here so that `abort` is total for
    /// any `T`, rather than correct only for the callers that happen not to
    /// compact mid-run.
    ///
    /// Reached through [`ResultsRepository::abort`].
    pub(super) fn abort_run(&self) -> Result<(), Box<dyn Error + Send + Sync>> {
        {
            let mut lifecycle = self.lifecycle.lock().unwrap();
            match &*lifecycle {
                RepositoryLifecycle::Live | RepositoryLifecycle::Failed(_) => {
                    *lifecycle = RepositoryLifecycle::Finalizing;
                }
                RepositoryLifecycle::Aborted => return Ok(()),
                RepositoryLifecycle::RollbackFailed(error) => return Err(error.clone().into()),
                RepositoryLifecycle::Committed => {
                    return Err("committed staging repository cannot be aborted".into());
                }
                RepositoryLifecycle::Cancelled => return Err(Box::new(Cancelled)),
                RepositoryLifecycle::Finalizing => {
                    return Err("staging repository operation is already in progress".into());
                }
            }
        }
        self.stop_background_work();
        let result = self
            .publication_journal
            .rollback_all(&self.final_storage)
            .and_then(|()| self.cleanup_after_rollback());
        let mut lifecycle = self.lifecycle.lock().unwrap();
        *lifecycle = match &result {
            Ok(()) => RepositoryLifecycle::Aborted,
            Err(error) => RepositoryLifecycle::RollbackFailed(error.to_string()),
        };
        self.lifecycle_changed.notify_all();
        result
    }

    /// Cancel the run without draining queued writes or promoting staged rows.
    /// Active Parquet and storage calls are joined at their next boundary.
    /// Publications not yet committed roll back; a committed partition stays.
    pub fn cancel(&self) -> Result<(), Box<dyn Error + Send + Sync>> {
        loop {
            let mut lifecycle = self.lifecycle.lock().unwrap();
            match &*lifecycle {
                RepositoryLifecycle::Live | RepositoryLifecycle::Failed(_) => {
                    *lifecycle = RepositoryLifecycle::Finalizing;
                    break;
                }
                RepositoryLifecycle::Cancelled => return Ok(()),
                RepositoryLifecycle::RollbackFailed(error) => return Err(error.clone().into()),
                RepositoryLifecycle::Committed => {
                    return Err("committed staging repository cannot be cancelled".into());
                }
                RepositoryLifecycle::Aborted => {
                    return Err("aborted staging repository cannot be cancelled".into());
                }
                RepositoryLifecycle::Finalizing => {
                    self.cancelled.request();
                    drop(
                        self.lifecycle_changed
                            .wait_while(lifecycle, |state| {
                                matches!(*state, RepositoryLifecycle::Finalizing)
                            })
                            .unwrap(),
                    );
                }
            }
        }
        self.stop_background_work();
        let rollback = self.rollback_cancelled_run();
        if let Err(error) = rollback {
            *self.lifecycle.lock().unwrap() =
                RepositoryLifecycle::RollbackFailed(error.to_string());
            self.lifecycle_changed.notify_all();
            return Err(error);
        }
        debug!(
            "Cancellation left {} payload reclamation thread(s) running",
            self.reclamation.pending()
        );
        let result = self.cleanup_after_rollback();
        let mut lifecycle = self.lifecycle.lock().unwrap();
        *lifecycle = match &result {
            Ok(()) => RepositoryLifecycle::Cancelled,
            Err(error) => RepositoryLifecycle::Failed(error.to_string()),
        };
        self.lifecycle_changed.notify_all();
        result
    }

    /// Remove staged data after rollback while retaining the journal. Only a
    /// successful commit may discard the run's rollback information.
    pub(super) fn cleanup_after_rollback(&self) -> Result<(), Box<dyn Error + Send + Sync>> {
        if !self.publication_journal.root.exists() {
            return self.cleanup_staging();
        }
        for entry in fs::read_dir(&self.staging_dir)? {
            let path = entry?.path();
            if path == self.publication_journal.root {
                continue;
            }
            if path.is_dir() {
                fs::remove_dir_all(path)?;
            } else {
                fs::remove_file(path)?;
            }
        }
        Ok(())
    }

    /// Remove the staging directory.
    ///
    /// Private on purpose: removing staging is only safe once the writer *and*
    /// the compaction workers have been quiesced, and that ordering is not
    /// expressible in a signature. The two callers that establish it are
    /// `finalize`, abort, and [`Self::cancel`]; anything else
    /// reintroduces the race those methods exist to prevent.
    pub(super) fn cleanup_staging(&self) -> Result<(), Box<dyn Error + Send + Sync>> {
        if self.staging_dir.exists() {
            fs::remove_dir_all(&self.staging_dir)?;
            debug!("Cleaned up staging directory: {:?}", self.staging_dir);
        }
        Ok(())
    }
}
