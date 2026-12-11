//! glibc allocator tuning.
//!
//! Both calls are no-ops off glibc (macOS, Windows, musl). They lower
//! resident memory on glibc Linux on a best-effort basis; no memory bound
//! may depend on them.

use std::num::NonZeroU16;

/// Return freed heap pages to the OS, so memory a finished phase dropped
/// stops counting toward resident size (glibc `malloc_trim(0)`).
///
/// The call walks every arena, so its cost grows with the heap. Call it
/// after a large buffer is dropped and before the next large allocation,
/// never in a per-variant or per-row loop.
pub fn release_freed_pages() {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: `malloc_trim` only releases free heap memory; it takes no
    // pointers and leaves live allocations untouched.
    unsafe {
        libc::malloc_trim(0);
    }
}

/// Cap glibc malloc arenas at `max_arenas` (`mallopt(M_ARENA_MAX, ..)`).
///
/// glibc creates another arena when a thread finds the arena it tried
/// locked, up to 8 per core on 64-bit. Each arena reserves its own heaps of
/// address space; only touched pages are resident, but pages freed inside an
/// arena tend to stay resident, so many arenas hold more memory than one
/// live working set needs. A cap bounds that retention. Allocating threads
/// then contend on the shared arenas' locks, which can cost wall time.
///
/// Fire-and-forget: glibc accepts any positive `M_ARENA_MAX`, so there is no
/// result to check. The call has to run before worker threads allocate: a
/// later call does not remove arenas that already exist.
pub fn cap_malloc_arenas(max_arenas: NonZeroU16) {
    #[cfg(all(target_os = "linux", target_env = "gnu"))]
    // SAFETY: `mallopt` sets an allocator tunable; it takes no pointers.
    unsafe {
        libc::mallopt(libc::M_ARENA_MAX, i32::from(max_arenas.get()));
    }
    #[cfg(not(all(target_os = "linux", target_env = "gnu")))]
    let _ = max_arenas;
}
