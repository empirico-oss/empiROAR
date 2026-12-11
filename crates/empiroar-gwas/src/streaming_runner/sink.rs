//! Where a run's rows go: a results repository, or back to the caller.

use std::error::Error;
use std::sync::Mutex;

use crate::entities::AssociationResult;
use crate::results_repo::ResultsRepository;

/// The run's one sink. A run either writes its rows or returns them, never
/// both, so the two cannot drift apart.
pub(crate) enum Sink {
    Repository(Box<dyn ResultsRepository<AssociationResult>>),
    Capture(ResultCapture),
}

impl Sink {
    /// The repository the scan stores, publishes and finalizes into.
    pub(super) fn repository(&self) -> &dyn ResultsRepository<AssociationResult> {
        match self {
            Self::Repository(repository) => repository.as_ref(),
            Self::Capture(capture) => capture,
        }
    }

    /// The rows a capturing run returns. `None` for a repository.
    pub(super) fn take_captured(&self) -> Option<Vec<AssociationResult>> {
        match self {
            Self::Repository(_) => None,
            Self::Capture(capture) => Some(capture.take()),
        }
    }
}

/// Keeps every stored row, in store order, until the run hands them back.
/// It publishes nothing and seals nothing, so the scan stores into it as it
/// stores into any repository.
#[derive(Default)]
pub(crate) struct ResultCapture(Mutex<Vec<AssociationResult>>);

impl ResultCapture {
    fn take(&self) -> Vec<AssociationResult> {
        std::mem::take(&mut *self.0.lock().unwrap_or_else(|e| e.into_inner()))
    }
}

impl ResultsRepository<AssociationResult> for ResultCapture {
    fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        self.0
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .extend_from_slice(results);
        Ok(())
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}
