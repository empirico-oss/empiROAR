//! Finalize cost accounting and repository lifecycle.
//!
//! `finalize` collapses six operations into one duration in run metadata.
//! [`StagingFinalizeProfile`] splits that duration. [`RepositoryLifecycle`] is
//! the terminal state those steps leave behind.

/// Per-step cost of a staging finalize, plus staged-file accounting.
///
/// `finalize` collapses six distinct operations -- draining the writer, two
/// compaction triggers, a drain, coordinator shutdown, and staging cleanup -- into
/// one duration in run metadata. When a run spends a long time "writing", that
/// number cannot say which of the six it was. This splits them.
#[derive(Debug, Default, Clone)]
pub struct StagingFinalizeProfile {
    /// Staged parquet files the background writer created. One `store_batch` call
    /// produces one file *per partition the batch spans*, so a batch whose rows
    /// belong to many partitions fans out into many single-row files. Compare
    /// against rows staged to size the amplification.
    pub staged_files_written: u64,
    /// Rows handed to the background writer, summed over staged files.
    pub staged_rows_written: u64,
    /// Accepted-write tickets whose `.tmp` rename has landed, plus tickets
    /// retired because the send failed before enqueue. A retired ticket did
    /// not write a file. It is in the set so a later wait is not stuck on a
    /// hole that will never publish.
    ///
    /// Tickets are assigned in `store_batch` order, starting at 1. A later
    /// ticket can finish first when the writer pool has more than one thread.
    /// `published_through` is the contiguous prefix: every ticket in
    /// `1..=published_through` has landed or been retired. The set holds
    /// only tickets above the prefix; each is pruned when the prefix reaches
    /// it.
    published_tickets: std::collections::BTreeSet<u64>,
    published_through: u64,
    pub writer_join_seconds: f64,
    pub pending_compaction_seconds: f64,
    pub wait_for_compactions_seconds: f64,
    pub final_compaction_seconds: f64,
    pub coordinator_shutdown_seconds: f64,
    pub cleanup_seconds: f64,
    pub total_seconds: f64,
}

#[derive(Debug)]
pub(super) enum RepositoryLifecycle {
    Live,
    Finalizing,
    Committed,
    Aborted,
    Cancelled,
    Failed(String),
    RollbackFailed(String),
}

impl StagingFinalizeProfile {
    /// Record that `ticket` has been renamed into place.
    pub(crate) fn note_published(&mut self, ticket: u64) {
        self.note_ticket(ticket);
    }

    /// A ticket was taken and then never enqueued. It closes the ticket
    /// without counting a staged file.
    pub(crate) fn note_retired(&mut self, ticket: u64) {
        self.note_ticket(ticket);
    }

    fn note_ticket(&mut self, ticket: u64) {
        if self.settled(ticket) {
            return;
        }
        self.published_tickets.insert(ticket);
        while self.published_tickets.remove(&(self.published_through + 1)) {
            self.published_through += 1;
        }
    }

    /// Distinct tickets published or retired so far, across every partition.
    /// Grows with each settled ticket whether or not it was pruned.
    pub(crate) fn settled_ticket_count(&self) -> u64 {
        self.published_through + self.published_tickets.len() as u64
    }

    /// Whether each of `tickets` has published or been retired.
    ///
    /// A missing sibling ticket does not keep these closed. An empty slice
    /// is closed: there is nothing to wait for.
    pub(crate) fn published_tickets(&self, tickets: &[u64]) -> bool {
        tickets.iter().all(|ticket| self.settled(*ticket))
    }

    /// Ticket 0 is never assigned and is always settled.
    fn settled(&self, ticket: u64) -> bool {
        ticket <= self.published_through || self.published_tickets.contains(&ticket)
    }
    /// Mean rows per staged file. `1.0` means every staged file holds a single
    /// row -- maximal write amplification.
    pub fn mean_rows_per_staged_file(&self) -> f64 {
        if self.staged_files_written == 0 {
            0.0
        } else {
            self.staged_rows_written as f64 / self.staged_files_written as f64
        }
    }
}

#[cfg(test)]
mod tests {
    use super::StagingFinalizeProfile;

    /// Out-of-order tickets wait in the set until the contiguous prefix
    /// reaches them, and leave it then, so the set stays bounded by the
    /// writes in flight. Every settled ticket still counts as progress, and
    /// a ticket at or below the prefix stays closed.
    #[test]
    fn the_ticket_set_holds_only_tickets_above_the_prefix() {
        let mut profile = StagingFinalizeProfile::default();
        profile.note_published(3);
        profile.note_published(5);
        assert_eq!(profile.published_tickets.len(), 2);
        assert!(profile.published_tickets(&[3, 5]));
        assert!(!profile.published_tickets(&[1]));
        profile.note_published(1);
        profile.note_retired(2);
        assert_eq!(profile.published_tickets.iter().collect::<Vec<_>>(), [&5]);
        assert_eq!(profile.settled_ticket_count(), 4);
        profile.note_published(4);
        assert!(profile.published_tickets.is_empty());
        assert_eq!(profile.settled_ticket_count(), 5);
        profile.note_published(2);
        assert!(profile.published_tickets.is_empty());
        assert_eq!(profile.settled_ticket_count(), 5);
        assert!(profile.published_tickets(&[0, 1, 2, 3, 4, 5]));
        assert!(!profile.published_tickets(&[6]));
    }
}
