//! Memory-budgeted accumulator slots.
//!
//! One accumulator is `|U| * (2 * allele_buckets + 2 + K) * 4` bytes of flat
//! counters plus `19` bytes of sliced planes per master index in `U`'s range
//! (`|U| * (56 + 4K) + 19 * span` while there are six allele buckets), so one per rayon
//! thread is unbounded in both the cohort size and the pool width. The slot
//! count is `min(threads, budget / slot_bytes)`, and a slot is chosen by the clamped
//! [`rayon::current_thread_index`]. Threads beyond the slot count share the
//! last slot through its mutex: slower, never wrong, because accumulation is
//! commutative.

use std::fmt;
use std::sync::Mutex;

use super::accumulator::{Accumulator, CompactIndex};

const MIB: usize = 1024 * 1024;
const AUTO_FLOOR_BYTES: usize = 2048 * MIB;

/// Where the memory budget came from, for logs and run metadata.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BudgetSource {
    Explicit,
    Auto,
}

impl BudgetSource {
    pub fn as_str(self) -> &'static str {
        match self {
            BudgetSource::Explicit => "explicit",
            BudgetSource::Auto => "auto",
        }
    }
}

/// Resolved accumulator budget.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct MemoryBudget {
    pub bytes: usize,
    pub source: BudgetSource,
}

impl MemoryBudget {
    /// A positive `mib` is used as given. `None` or zero is a quarter of usable
    /// RAM, floored at 2048 MiB and never above that RAM.
    pub fn resolve(mib: Option<usize>) -> Self {
        match mib.filter(|m| *m > 0) {
            Some(mib) => Self {
                bytes: mib.saturating_mul(MIB),
                source: BudgetSource::Explicit,
            },
            None => Self {
                bytes: auto_budget_bytes(empiroar_runtime::run_metadata::detect_usable_ram_bytes()),
                source: BudgetSource::Auto,
            },
        }
    }
}

fn auto_budget_bytes(usable_ram: Option<u64>) -> usize {
    match usable_ram {
        Some(ram) => {
            let ram = usize::try_from(ram).unwrap_or(usize::MAX);
            (ram / 4).max(AUTO_FLOOR_BYTES).min(ram)
        }
        None => AUTO_FLOOR_BYTES,
    }
}

/// The budget cannot hold even one accumulator.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BudgetTooSmall {
    pub n_samples: usize,
    pub span: u64,
    pub n_sample_sets: usize,
    pub need_bytes: usize,
    pub budget_bytes: usize,
}

impl fmt::Display for BudgetTooSmall {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "sample-qc needs {} bytes for one accumulator ({} samples over master span {}, {} \
             sample sets) but the budget is {} bytes; raise --sample-qc-memory-mib",
            self.need_bytes, self.n_samples, self.span, self.n_sample_sets, self.budget_bytes,
        )
    }
}

impl std::error::Error for BudgetTooSmall {}

/// How many accumulators this run holds.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SlotPlan {
    pub slots: usize,
    pub slot_bytes: usize,
}

impl SlotPlan {
    pub(crate) fn new(
        index: &CompactIndex,
        n_sample_sets: usize,
        threads: usize,
        budget_bytes: usize,
    ) -> Result<Self, BudgetTooSmall> {
        let n_samples = index.len();
        let slot_bytes = Accumulator::bytes_for(index, n_sample_sets);
        if slot_bytes > budget_bytes {
            return Err(BudgetTooSmall {
                n_samples,
                span: index.master_span(),
                n_sample_sets,
                need_bytes: slot_bytes,
                budget_bytes,
            });
        }
        let fit = budget_bytes.checked_div(slot_bytes).unwrap_or(usize::MAX);
        Ok(Self {
            slots: threads.max(1).min(fit.max(1)),
            slot_bytes,
        })
    }

    pub fn total_bytes(&self) -> usize {
        self.slots.saturating_mul(self.slot_bytes)
    }
}

/// Accumulators indexed by rayon worker.
pub(crate) struct SlotPool {
    slots: Vec<Mutex<Accumulator>>,
}

impl SlotPool {
    pub(crate) fn new(plan: SlotPlan, index: &CompactIndex, n_sample_sets: usize) -> Self {
        Self {
            slots: (0..plan.slots)
                .map(|_| Mutex::new(Accumulator::new(index, n_sample_sets)))
                .collect(),
        }
    }

    /// Run `f` against the calling worker's accumulator.
    pub(crate) fn with_slot<R>(&self, f: impl FnOnce(&mut Accumulator) -> R) -> R {
        let last = self.slots.len() - 1;
        let index = rayon::current_thread_index().map_or(last, |thread| thread.min(last));
        let mut guard = self.slots[index]
            .lock()
            .unwrap_or_else(|poisoned| poisoned.into_inner());
        f(&mut guard)
    }

    /// Sum every slot into one accumulator.
    pub(crate) fn reduce(self) -> Accumulator {
        let mut slots = self
            .slots
            .into_iter()
            .map(|slot| slot.into_inner().unwrap_or_else(|p| p.into_inner()));
        let mut total = slots.next().expect("a slot plan holds at least one slot");
        for slot in slots {
            total.merge(&slot);
        }
        total
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_identity::sample_utils::SampleSet;

    fn cohort(n: u32) -> CompactIndex {
        CompactIndex::from_sample_sets(&[SampleSet::all_samples(n, "all".into())])
    }

    #[test]
    fn a_budget_below_one_slot_is_refused() {
        let need = Accumulator::bytes_for(&cohort(1000), 1);
        let err = SlotPlan::new(&cohort(1000), 1, 8, need - 1).unwrap_err();
        assert_eq!(err.need_bytes, need);
        assert_eq!(err.span, 1000);
        let message = err.to_string();
        assert!(message.contains(&need.to_string()));
        assert!(message.contains(&(need - 1).to_string()));
        assert!(message.contains("--sample-qc-memory-mib"));
        assert!(message.contains("1000"));
    }

    #[test]
    fn slots_are_capped_by_the_budget() {
        let need = Accumulator::bytes_for(&cohort(1000), 1);
        let plan = SlotPlan::new(&cohort(1000), 1, 8, 2 * need + need / 2).unwrap();
        assert_eq!(plan.slots, 2);
        assert!(plan.total_bytes() <= 2 * need + need / 2);
    }

    #[test]
    fn slots_are_capped_by_threads() {
        let plan = SlotPlan::new(&cohort(10), 1, 3, usize::MAX).unwrap();
        assert_eq!(plan.slots, 3);
    }

    #[test]
    fn an_empty_cohort_still_gets_one_slot() {
        let plan = SlotPlan::new(&cohort(0), 1, 4, 0).unwrap();
        assert_eq!(plan.slots, 4);
        assert_eq!(plan.slot_bytes, 0);
    }

    #[test]
    fn a_subset_slot_charges_sliced_planes_over_its_master_range() {
        let index =
            CompactIndex::from_sample_sets(&[SampleSet::from_indices(&[0, 99_999], "sub".into())]);
        let plan = SlotPlan::new(&index, 1, 1, usize::MAX).unwrap();
        assert_eq!(plan.slot_bytes, Accumulator::bytes_for(&index, 1));
        assert!(plan.slot_bytes >= 100_000 * 19);
        let err = SlotPlan::new(&index, 1, 1, plan.slot_bytes - 1).unwrap_err();
        let message = err.to_string();
        assert!(message.contains("100000"));
        assert!(message.contains("2"));
        assert!(message.contains(&err.need_bytes.to_string()));
        assert!(message.contains(&err.budget_bytes.to_string()));
    }

    #[test]
    fn auto_budget_is_a_quarter_of_ram_floored_and_capped() {
        let gib = 1024 * MIB as u64;
        assert_eq!(auto_budget_bytes(Some(64 * gib)), 16 * gib as usize);
        assert_eq!(auto_budget_bytes(Some(4 * gib)), AUTO_FLOOR_BYTES);
        assert_eq!(auto_budget_bytes(Some(gib)), gib as usize);
        assert_eq!(auto_budget_bytes(None), AUTO_FLOOR_BYTES);
    }

    #[test]
    fn explicit_budget_overrides_auto() {
        let budget = MemoryBudget::resolve(Some(64));
        assert_eq!(budget.bytes, 64 * MIB);
        assert_eq!(budget.source, BudgetSource::Explicit);
        assert_eq!(MemoryBudget::resolve(Some(0)).source, BudgetSource::Auto);
    }

    #[test]
    fn reduce_sums_every_slot() {
        let index = cohort(2);
        let plan = SlotPlan::new(&index, 1, 3, usize::MAX).unwrap();
        let pool = SlotPool::new(plan, &index, 1);
        for slot in &pool.slots {
            let mut acc = slot.lock().unwrap();
            acc.missing[1] += 1;
            acc.totals.n_variants += 1;
        }
        let total = pool.reduce();
        assert_eq!(total.missing, vec![0, 3]);
        assert_eq!(total.totals().n_variants, 3);
    }
}
