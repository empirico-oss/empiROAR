//! How many resolved phenotypes an analysis holds at once.
//!
//! The plan only slices an existing id list. It does not load phenotypes,
//! read genotypes, or know which command will execute a slice. `batches`
//! borrows the caller's storage: a batch is a subslice, not a copied `Vec`.

use std::num::NonZeroUsize;

/// Rejected operator batch size.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum PhenotypeBatchRequestError {
    /// `--phenotype-batch-size 0` is not a batch.
    Zero,
}

impl std::fmt::Display for PhenotypeBatchRequestError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            Self::Zero => write!(f, "--phenotype-batch-size must be >= 1"),
        }
    }
}

impl std::error::Error for PhenotypeBatchRequestError {}

/// Effective width of one phenotype slice.
///
/// `None` from the operator becomes one batch covering every resolved id.
/// An explicit size is clamped to the resolved count so a request larger
/// than the run still performs one pass.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct PhenotypeBatchPlan {
    batch_size: NonZeroUsize,
}

impl PhenotypeBatchPlan {
    /// Validate an operator request before it is stored on a command config.
    ///
    /// `None` is the production default. `Some(0)` is the only rejected value.
    pub fn parse_requested(
        requested: Option<usize>,
    ) -> Result<Option<NonZeroUsize>, PhenotypeBatchRequestError> {
        match requested {
            None => Ok(None),
            Some(0) => Err(PhenotypeBatchRequestError::Zero),
            Some(n) => Ok(Some(NonZeroUsize::new(n).expect("non-zero checked above"))),
        }
    }

    /// Width used to slice `phenotype_count` resolved ids.
    ///
    /// An empty id list still yields a plan of width 1. [`Self::batches`] on
    /// an empty slice is empty, and [`Self::pass_count`] is 0.
    pub fn resolve(phenotype_count: usize, requested: Option<NonZeroUsize>) -> Self {
        let width = match requested {
            Some(requested) if phenotype_count > 0 => requested.get().min(phenotype_count),
            _ => phenotype_count.max(1),
        };
        Self {
            batch_size: NonZeroUsize::new(width).expect("width is at least 1"),
        }
    }

    pub fn batch_size(&self) -> usize {
        self.batch_size.get()
    }

    /// Genotype passes required to cover `phenotype_count` ids.
    ///
    /// Zero ids is zero passes. Otherwise this is `ceil(count / width)`.
    pub fn pass_count(&self, phenotype_count: usize) -> usize {
        if phenotype_count == 0 {
            0
        } else {
            phenotype_count.div_ceil(self.batch_size.get())
        }
    }

    pub fn is_single_pass(&self, phenotype_count: usize) -> bool {
        self.pass_count(phenotype_count) <= 1
    }

    /// Borrowed contiguous slices. No id is copied and no batch `Vec` is allocated.
    pub fn batches<'a, T>(&self, items: &'a [T]) -> impl Iterator<Item = &'a [T]> {
        items.chunks(self.batch_size.get())
    }
}

#[cfg(test)]
mod tests {
    use super::PhenotypeBatchPlan;

    fn ids(n: usize) -> Vec<String> {
        (0..n).map(|i| format!("p{i}")).collect()
    }

    #[test]
    fn omitted_request_is_one_batch_of_every_id() {
        let plan = PhenotypeBatchPlan::resolve(16, None);
        assert_eq!(plan.batch_size(), 16);
        assert_eq!(plan.pass_count(16), 1);
        assert!(plan.is_single_pass(16));
        let items = ids(16);
        let batches: Vec<&[String]> = plan.batches(&items).collect();
        assert_eq!(batches.len(), 1);
        assert!(std::ptr::eq(batches[0], items.as_slice()));
    }

    #[test]
    fn single_phenotype_stays_one_pass() {
        let plan = PhenotypeBatchPlan::resolve(1, None);
        assert_eq!(plan.pass_count(1), 1);
        assert_eq!(plan.batch_size(), 1);
    }

    #[test]
    fn explicit_width_chunks_in_order_without_copying_ids() {
        let requested = PhenotypeBatchPlan::parse_requested(Some(3)).unwrap();
        let plan = PhenotypeBatchPlan::resolve(16, requested);
        assert_eq!(plan.batch_size(), 3);
        assert_eq!(plan.pass_count(16), 6);
        let items = ids(16);
        let batches: Vec<&[String]> = plan.batches(&items).collect();
        assert_eq!(
            batches.iter().map(|batch| batch.len()).collect::<Vec<_>>(),
            vec![3, 3, 3, 3, 3, 1]
        );
        let covered: Vec<&str> = batches
            .iter()
            .flat_map(|batch| batch.iter().map(String::as_str))
            .collect();
        assert_eq!(
            covered,
            items.iter().map(String::as_str).collect::<Vec<_>>()
        );
        assert!(std::ptr::eq(batches[0].as_ptr(), items.as_slice().as_ptr()));
    }

    #[test]
    fn request_above_the_count_clamps_to_one_pass() {
        let requested = PhenotypeBatchPlan::parse_requested(Some(99)).unwrap();
        let plan = PhenotypeBatchPlan::resolve(16, requested);
        assert_eq!(plan.batch_size(), 16);
        assert_eq!(plan.pass_count(16), 1);
    }

    #[test]
    fn width_one_is_one_pass_per_phenotype() {
        let requested = PhenotypeBatchPlan::parse_requested(Some(1)).unwrap();
        let plan = PhenotypeBatchPlan::resolve(16, requested);
        assert_eq!(plan.pass_count(16), 16);
        let items = ids(16);
        assert_eq!(plan.batches(&items).count(), 16);
    }

    #[test]
    fn empty_resolved_input_has_no_passes() {
        let plan = PhenotypeBatchPlan::resolve(0, None);
        assert_eq!(plan.pass_count(0), 0);
        let items: [String; 0] = [];
        assert_eq!(plan.batches(&items).count(), 0);
    }

    #[test]
    fn zero_request_is_rejected_before_a_plan_exists() {
        let err = PhenotypeBatchPlan::parse_requested(Some(0)).unwrap_err();
        assert_eq!(err.to_string(), "--phenotype-batch-size must be >= 1");
    }
}
