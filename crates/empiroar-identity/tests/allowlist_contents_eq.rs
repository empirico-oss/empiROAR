//! Content comparison of two independently loaded allowlists must not
//! allocate a third set. This binary owns the process allocator so the
//! count is not disturbed by the identity crate's other unit tests.

use std::alloc::{GlobalAlloc, Layout, System};
use std::io::Write;
use std::sync::atomic::{AtomicUsize, Ordering};

use empiroar_identity::variant_source::SampleSetBinding;
use empiroar_identity::variant_utils::SampleSetAllowlists;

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

fn list_file(ids: &[&str]) -> tempfile::NamedTempFile {
    let mut file = tempfile::NamedTempFile::new().expect("temp file");
    for id in ids {
        writeln!(file, "{id}").expect("write");
    }
    file
}

#[test]
fn equal_contents_from_two_files_allocate_nothing_to_compare() {
    let left_file = list_file(&["chr1:1:A:T", "chr1:2:G:C", "rs9"]);
    let right_file = list_file(&["rs9", "chr1:2:G:C", "chr1:1:A:T"]);
    let left_path = left_file.path().to_str().expect("utf8").to_string();
    let right_path = right_file.path().to_str().expect("utf8").to_string();

    let mut allowlists = SampleSetAllowlists::new(&[], &[], None);
    let left = allowlists
        .load(&left_path, &SampleSetBinding::Cohort, "--variants")
        .expect("left");
    let mut other = SampleSetAllowlists::new(&[], &[], None);
    let right = other
        .load(&right_path, &SampleSetBinding::Cohort, "--variant-list")
        .expect("right");

    assert!(
        !left.ids.ptr_eq(&right.ids),
        "two files must not share one Arc"
    );
    assert_eq!(left.ids.len(), right.ids.len());

    let before = ALLOC.allocations.load(Ordering::Relaxed);
    assert!(
        left.ids.contents_eq(&right.ids),
        "the same ids compare equal by content"
    );
    let allocated = ALLOC.allocations.load(Ordering::Relaxed) - before;
    assert_eq!(
        allocated, 0,
        "content comparison allocated a third set ({allocated} allocations)"
    );
}
