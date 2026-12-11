//! Building a position map from a CPRA allowlist must allocate one
//! chromosome key per distinct chromosome, not one string per id. This
//! binary owns the process allocator so the count is not disturbed by the
//! identity crate's other unit tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::Arc;

use ahash::AHashSet;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_identity::variant_utils::Allowlist;

struct CountingAlloc {
    allocations: AtomicUsize,
}

impl CountingAlloc {
    const fn new() -> Self {
        Self {
            allocations: AtomicUsize::new(0),
        }
    }
}

unsafe impl GlobalAlloc for CountingAlloc {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        self.allocations.fetch_add(1, Ordering::Relaxed);
        unsafe { System.alloc(layout) }
    }

    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        unsafe { System.dealloc(ptr, layout) }
    }
}

#[global_allocator]
static ALLOC: CountingAlloc = CountingAlloc::new();

fn cpra_allowlist(chromosomes: &[&str], per_chrom: usize) -> Allowlist {
    let mut set = AHashSet::with_capacity(chromosomes.len() * per_chrom);
    for chrom in chromosomes {
        for index in 0..per_chrom {
            let id: Arc<str> = Arc::from(format!("{chrom}:{index}:A:T"));
            set.insert(id);
        }
    }
    Allowlist::from_set(set, "synthetic", "--variant-list").expect("non-empty")
}

#[test]
fn position_map_allocates_one_chromosome_key_not_one_string_per_id() {
    let allowlist = cpra_allowlist(&["chr1", "chr2"], 64);
    let before = ALLOC.allocations.load(Ordering::Relaxed);
    let plan = VariantSelectionPlan::with_allowlist(None, Vec::new(), allowlist);
    let allocated = ALLOC.allocations.load(Ordering::Relaxed) - before;

    let positions = plan.variant_positions_by_chrom().expect("position map");
    for chrom in ["chr1", "chr2"] {
        let positions = positions.get(chrom).expect(chrom);
        assert_eq!(positions.len(), 64);
        assert_eq!(positions.first().copied(), Some(0));
        assert_eq!(positions.last().copied(), Some(63));
    }
    // `with_allowlist` also allocates the plan's position-map `Arc`. The
    // map itself is one key per chromosome plus the position vectors
    // doubling from capacity 1 (7 reallocations for 64 `u32`s). A regression
    // that allocates a chromosome `String` per id is at least 128
    // allocations and fails this bound.
    assert!(
        allocated < 32,
        "position map allocated {allocated} times for 128 ids on two chromosomes"
    );
}
