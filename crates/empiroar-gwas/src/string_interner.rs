//! Run-scoped string interner.
//!
//! The same `(sample_set_id, phenotype_id, chromosome)` triplet appears in
//! tens of thousands of `AssociationResult` rows and dozens of triplet-keyed
//! caches (the error ledger, projection cache, null-model cache, ...).
//! Centralising the `Arc<str>` allocation in one place keeps that identity
//! single-sourced: every collaborator handed an `Arc<str>` from
//! [`StringInterner::intern`] is byte-equal to every other handle for the
//! same logical string and can be hashed by pointer or by content
//! interchangeably.

use std::sync::Arc;

use dashmap::DashMap;

/// Interns short repeated strings (sample-set IDs, phenotype IDs,
/// chromosomes) into shared `Arc<str>` handles.
///
/// Backed by a `DashMap` for thread-safe insert and lookup. The map only
/// grows; entries live as long as the interner. Designed for run-scoped
/// strings whose total cardinality is bounded (≤ thousands), not for
/// per-row identifiers.
#[derive(Debug, Default)]
pub struct StringInterner {
    table: DashMap<String, Arc<str>>,
}

impl StringInterner {
    /// Build an empty interner.
    pub fn new() -> Self {
        Self::default()
    }

    /// Return the interned `Arc<str>` for `s`. Inserts on first observation;
    /// later calls for the same string return clones of the cached handle.
    ///
    /// A hit looks up by borrowed `&str` and allocates nothing. A miss
    /// builds the `String` map key before taking the entry, because
    /// `DashMap::entry` takes an owned key. The `Arc<str>` is allocated
    /// only inside the vacant arm. A concurrent insert that won the race
    /// returns the handle the map retained and drops the unused key.
    #[inline]
    pub fn intern(&self, s: &str) -> Arc<str> {
        if let Some(interned) = self.table.get(s) {
            return Arc::clone(&interned);
        }
        self.insert_absent(s, None)
    }

    /// Return the canonical handle for `value`.
    ///
    /// A hit looks the string up by borrow and clones the handle the map
    /// retained. It does not allocate. A miss builds the `String` map key
    /// before taking the entry and stores `value` only when this call wins
    /// the vacant arm. When a concurrent insert wins that race, the caller
    /// receives the allocation the map kept and the unused key is dropped.
    #[inline]
    pub fn intern_arc(&self, value: &Arc<str>) -> Arc<str> {
        if let Some(interned) = self.table.get(value.as_ref()) {
            return Arc::clone(&interned);
        }
        self.insert_absent(value.as_ref(), Some(value))
    }

    /// Insert `s` if it is still absent. `offered` is stored when present,
    /// so a caller that already holds an `Arc<str>` does not allocate
    /// another. The `Arc` is built only inside the vacant arm.
    fn insert_absent(&self, s: &str, offered: Option<&Arc<str>>) -> Arc<str> {
        use dashmap::mapref::entry::Entry;
        match self.table.entry(s.to_string()) {
            Entry::Occupied(entry) => Arc::clone(entry.get()),
            Entry::Vacant(entry) => {
                let stored = match offered {
                    Some(value) => Arc::clone(value),
                    None => Arc::from(s),
                };
                entry.insert(Arc::clone(&stored));
                stored
            }
        }
    }

    /// Number of distinct strings currently interned. Test-only diagnostic.
    #[cfg(test)]
    pub fn len(&self) -> usize {
        self.table.len()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use std::sync::Arc;

    #[test]
    fn intern_returns_same_handle_across_calls() {
        let interner = StringInterner::new();
        let a = interner.intern("eur");
        let b = interner.intern("eur");
        // Same logical string -> same Arc allocation.
        assert!(Arc::ptr_eq(&a, &b));
        assert_eq!(interner.len(), 1);
    }

    #[test]
    fn intern_arc_reuses_the_callers_handle_after_the_first_insert() {
        let interner = StringInterner::new();
        let first = Arc::from("eur");
        let canonical = interner.intern_arc(&first);
        assert!(Arc::ptr_eq(&first, &canonical));

        let again = interner.intern_arc(&first);
        assert!(Arc::ptr_eq(&first, &again));

        let foreign = Arc::from("eur");
        assert!(!Arc::ptr_eq(&first, &foreign));
        let resolved = interner.intern_arc(&foreign);
        assert!(Arc::ptr_eq(&first, &resolved));
        assert_eq!(interner.len(), 1);
    }

    #[test]
    fn intern_and_intern_arc_share_one_handle() {
        let interner = StringInterner::new();
        let from_str = interner.intern("chr1");
        let from_arc = interner.intern_arc(&Arc::from("chr1"));
        assert!(Arc::ptr_eq(&from_str, &from_arc));
    }

    #[test]
    fn intern_distinguishes_different_strings() {
        let interner = StringInterner::new();
        let a = interner.intern("eur");
        let b = interner.intern("afr");
        assert!(!Arc::ptr_eq(&a, &b));
        assert_eq!(interner.len(), 2);
    }

    #[test]
    fn concurrent_intern_arc_keeps_one_allocation() {
        use std::thread;
        let interner = Arc::new(StringInterner::new());
        let handles: Vec<_> = (0..16)
            .map(|_| {
                let interner = Arc::clone(&interner);
                thread::spawn(move || {
                    let offered = Arc::from("eur");
                    interner.intern_arc(&offered)
                })
            })
            .collect();
        let resolved: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        let first = &resolved[0];
        assert!(resolved.iter().all(|handle| Arc::ptr_eq(first, handle)));
        assert_eq!(interner.len(), 1);
    }

    #[test]
    fn concurrent_intern_and_intern_arc_share_one_handle() {
        use std::thread;
        let interner = Arc::new(StringInterner::new());
        let handles: Vec<_> = (0..16)
            .map(|i| {
                let interner = Arc::clone(&interner);
                thread::spawn(move || {
                    if i % 2 == 0 {
                        interner.intern("shared")
                    } else {
                        interner.intern_arc(&Arc::from("shared"))
                    }
                })
            })
            .collect();
        let resolved: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        let first = &resolved[0];
        assert!(resolved.iter().all(|handle| Arc::ptr_eq(first, handle)));
        assert_eq!(interner.len(), 1);
    }

    #[test]
    fn concurrent_intern_misses_share_one_handle() {
        use std::sync::Barrier;
        use std::thread;
        let interner = Arc::new(StringInterner::new());
        let barrier = Arc::new(Barrier::new(32));
        let handles: Vec<_> = (0..32)
            .map(|_| {
                let interner = Arc::clone(&interner);
                let barrier = Arc::clone(&barrier);
                thread::spawn(move || {
                    barrier.wait();
                    interner.intern("contended")
                })
            })
            .collect();
        let resolved: Vec<_> = handles
            .into_iter()
            .map(|handle| handle.join().unwrap())
            .collect();
        let first = &resolved[0];
        assert!(resolved.iter().all(|handle| Arc::ptr_eq(first, handle)));
        assert_eq!(interner.len(), 1);
    }

    #[test]
    fn intern_is_thread_safe() {
        use std::thread;
        let interner = Arc::new(StringInterner::new());
        let handles: Vec<_> = (0..16)
            .map(|i| {
                let interner = Arc::clone(&interner);
                thread::spawn(move || {
                    for _ in 0..100 {
                        interner.intern(&format!("sample_set_{i}"));
                        interner.intern("shared");
                    }
                })
            })
            .collect();
        for h in handles {
            h.join().unwrap();
        }
        // 16 unique sample_set_* + 1 shared.
        assert_eq!(interner.len(), 17);
    }
}
