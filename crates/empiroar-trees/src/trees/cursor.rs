//! The only place tskit tree iteration happens.
//!
//! # Why this module is a hard boundary
//!
//! tskit 0.16.3's `Tree` is a `StreamingIterator` whose seek path does not
//! compose with its iteration path. Two behaviours, both verified against the
//! vendored C library rather than inferred from the docs:
//!
//! * `TreeSequence::tree_iterator_at_position` calls `tsk_tree_seek`, which
//!   *does* position the tree on the interval containing the requested
//!   coordinate — but leaves the wrapper's `advanced` flag at `0`. So
//!   `StreamingIterator::get()` returns `None` for a tree that is fully
//!   materialised and perfectly usable through the inherent methods.
//! * Because `tsk_tree_seek` also sets `index` to a real index, the first
//!   `advance()` takes the `tsk_tree_next` branch and moves *past* the sought
//!   tree. A caller who follows the ordinary `while let Some(t) = { it.advance();
//!   it.get() }` idiom therefore silently loses every site in the first tree of
//!   its window — and, since the row count came from the site table, would emit
//!   the right number of rows with the wrong genotypes.
//!
//! [`TreeCursor`] closes over both: the sought tree is handed out first, from the
//! inherent methods, and only subsequent trees come from `advance()`. Every seek
//! is checked against the interval it claims to have landed on, so a future tskit
//! change to either behaviour surfaces as [`TreesError::CursorDesync`]
//! rather than as quietly wrong genotypes.
//!
//! # Why a cursor is reused rather than rebuilt per window
//!
//! Positioning a *fresh* tree is not the window's own cost, and at cohort scale it
//! is not a small one either. Again from the vendored C library: `tsk_tree_init`
//! ends in `tsk_tree_clear`, which walks `num_nodes + 1` slots of the quintuply
//! linked tree before the tree has been positioned at all, so building one is
//! `O(num_nodes)` — millions of nodes at 500k diploids, paid for a window that may
//! hold a hundred rare variants. And `tsk_tree_seek` dispatches on the tree's
//! index: a freshly initialised tree has `index == -1`, which always takes
//! `tsk_tree_seek_from_null` — a binary search over the breakpoints plus a forward
//! pass over every edge that precedes the target — rather than the local
//! `tsk_tree_seek_linear`. Both are paid again, from scratch, by every window, so
//! a cursor per window makes the setup and not the carrier decode dominate a run
//! of tens of thousands of windows.
//!
//! [`TreeCursor::seek_forward`] is the other half of the design: it moves an
//! existing cursor to a later position with `advance()`, which is the same
//! edge-diff work `tsk_tree_seek_linear` would do and none of the
//! re-initialisation. A caller that keeps one cursor per (reader slot, tree
//! sequence, chromosome) — [`crate::source`] does, one slot per budgeted reader —
//! pays the `O(num_nodes)` build once per chromosome instead of once per window. A *backward* target has no cheap path in
//! this version of tskit, since the only seek surface it exposes
//! (`tree_iterator_at_position`) constructs a new tree; the caller rebuilds for
//! that case, and the plan's ascending rows make it rare.
//!
//! # Flags
//!
//! `SAMPLE_LISTS | NO_SAMPLE_COUNTS`, together, in one place.
//!
//! `SAMPLE_LISTS` is what makes [`TreeCursor::carriers`] legal — it builds the
//! left/right sample lists the walk uses, and its absence makes `samples()`
//! return an error.
//!
//! `NO_SAMPLE_COUNTS` is there for three reasons, all read off the vendored C
//! library rather than inferred from the option's name:
//!
//! * **Memory, which is the binding constraint.** `tsk_tree_init` allocates
//!   `num_samples` and `num_tracked_samples` only when the option is *absent*:
//!   two `tsk_size_t` (`u64`) arrays over `num_nodes + 1` slots, so 16 more bytes
//!   per node slot per cursor. That is the exact term
//!   [`crate::decode::budget`] is built around — `CURSOR_BYTES_PER_NODE_SLOT`
//!   would go from 40 to 56 — and a pooled cursor is resident for a whole write,
//!   one per reader. At 40M nodes and eight readers it is about 5 GB, paid on
//!   every run.
//! * **A second root-ward walk per edge diff.** `tsk_tree_insert_edge` and
//!   `tsk_tree_remove_edge` maintain those counts up the path to the root inside
//!   `if (!(self->options & TSK_NO_SAMPLE_COUNTS))`, alongside the
//!   `tsk_tree_update_sample_lists` walk `SAMPLE_LISTS` already performs. A
//!   constant factor rather than an asymptotic one, on every tree crossed.
//! * **It disables tskit's root tracking, and that is why isolation is resolved
//!   from `parent`/`left_child` here.** `tsk_tree_clear` seeds the root list only
//!   `if (sample_counts && root_threshold == 1 ...)`, and the edge insert/remove
//!   paths call `tsk_tree_insert_root`/`tsk_tree_remove_root` inside the same
//!   guard. So under these flags `Tree::roots()` is **empty for every tree**,
//!   however the sequence coalesces — measured, not assumed: a fixture whose
//!   roots are `[4, 5, 6]` without the flag reports `[]` with it, and
//!   `roots_are_empty_under_this_crates_flags` pins that. Dropping the flag to
//!   get roots back would buy the memory above, so
//!   [`TreeCursor::is_isolated`] asks the two arrays that answer the same
//!   question and cost nothing.

use tskit::{DoubleEndedStreamingIterator, StreamingIterator};

use crate::error::{Result, TreesError};
use crate::trees::handle::TreeSeqHandle;

/// The tree flags this crate always uses. See the module docs.
fn tree_flags() -> tskit::TreeFlags {
    tskit::TreeFlags::SAMPLE_LISTS | tskit::TreeFlags::NO_SAMPLE_COUNTS
}

/// A forward cursor over the trees of a tree sequence.
///
/// Borrows the sequence immutably, so any number of cursors may run concurrently
/// over one shared [`TreeSeqHandle`] — which is exactly what serving
/// out-of-order `next_batch` calls from a rayon pool requires.
pub struct TreeCursor<'ts> {
    tree: tskit::Tree<'ts>,
    /// Set only by [`TreeCursor::at_position`]: the sought tree is current but
    /// has not been handed out yet, and must be consumed *before* the first
    /// `advance()`. See the module docs.
    sought_unconsumed: bool,
    /// True once a tree has been handed out and not yet invalidated.
    current_valid: bool,
    /// Latched once the sequence is exhausted, because tskit's iteration *wraps*:
    /// the failing `tsk_tree_next` ends in `tsk_tree_clear`, which resets `index`
    /// to `-1`, and the wrapper's next `advance()` reads that index and calls
    /// `tsk_tree_first` instead. A second `advance()` past the end would therefore
    /// hand out tree 0 as though the walk had continued — rows decoded from the
    /// wrong end of the chromosome, with nothing to notice it. A pooled cursor
    /// outlives the window that exhausted it, so this has to be latched here and
    /// not left to each caller's loop.
    exhausted: bool,
}

impl<'ts> TreeCursor<'ts> {
    /// A cursor positioned before the first tree. The first [`TreeCursor::advance`]
    /// lands on it.
    pub fn from_start(handle: &'ts TreeSeqHandle) -> Result<Self> {
        let tree = handle
            .inner()
            .tree_iterator(tree_flags())
            .map_err(|e| TreesError::Tskit {
                context: format!(
                    "creating a tree iterator over {}",
                    handle.origin().display()
                ),
                source: Box::new(e),
            })?;
        Ok(Self {
            tree,
            sought_unconsumed: false,
            current_valid: false,
            exhausted: false,
        })
    }

    /// A cursor positioned *on* the tree whose interval contains `position`.
    ///
    /// Unlike [`TreeCursor::from_start`], the first [`TreeCursor::advance`] returns
    /// `true` without moving: it hands out the tree that was sought. `expected_bp`
    /// is used only to make a desync message name the window that went wrong.
    pub fn at_position(
        handle: &'ts TreeSeqHandle,
        position: f64,
        expected_bp: u32,
    ) -> Result<Self> {
        if !position.is_finite() || position < 0.0 || position >= handle.sequence_length() {
            return Err(TreesError::Config {
                detail: format!(
                    "seek position {position} is outside the tree sequence's coordinate space \
                     [0, {})",
                    handle.sequence_length()
                ),
            });
        }
        let tree = handle
            .inner()
            .tree_iterator_at_position(tree_flags(), position)
            .map_err(|e| TreesError::Tskit {
                context: format!("seeking to position {position} for bp {expected_bp}"),
                source: Box::new(e),
            })?;
        let (left, right) = tree.interval();
        let (left, right) = (f64::from(left), f64::from(right));
        // The contract tskit does not give us in the type system. Checked on every
        // seek because the failure mode is silent: rows from the wrong tree.
        if !(left <= position && position < right) {
            return Err(TreesError::CursorDesync {
                expected_bp,
                got_interval: (left, right),
            });
        }
        Ok(Self {
            tree,
            sought_unconsumed: true,
            current_valid: false,
            exhausted: false,
        })
    }

    /// Move to the next tree. Returns `false` once the sequence is exhausted, at
    /// which point no accessor on this cursor is meaningful.
    ///
    /// Stays exhausted once it is. See the `exhausted` field: the underlying
    /// iterator does not.
    pub fn advance(&mut self) -> bool {
        if self.sought_unconsumed {
            // The sought tree is already materialised; handing it out is the whole
            // point of `at_position`. Do not call `advance()` on the underlying
            // iterator here — that would skip it.
            self.sought_unconsumed = false;
            self.current_valid = true;
            return true;
        }
        if self.exhausted {
            return false;
        }
        self.tree.advance();
        self.current_valid = self.tree.get().is_some();
        self.exhausted = !self.current_valid;
        self.current_valid
    }

    /// The `[left, right)` of the tree this cursor sits on, or `None` when it sits
    /// on none: fresh from [`TreeCursor::from_start`], or past the last tree.
    ///
    /// Distinct from [`TreeCursor::interval`], which is only meaningful after a
    /// successful advance. A caller has to decide whether a cursor can reach a
    /// target *before* it knows that, which is what the pooled case needs: a cursor
    /// sitting on no tree can serve nothing and has to be rebuilt.
    pub fn current_interval(&self) -> Option<(f64, f64)> {
        // A sought-but-unconsumed tree is fully materialised — that quirk is why
        // this type exists — so its interval is readable even though `get()` would
        // report no tree at all.
        (self.current_valid || self.sought_unconsumed).then(|| {
            let (l, r) = self.tree.interval();
            (f64::from(l), f64::from(r))
        })
    }

    /// Move forward until the current tree's interval contains `position`, then
    /// leave it current.
    ///
    /// The forward-only half of [`TreeCursor::seek_to`], kept separate because a
    /// caller that knows its targets ascend gets a guarantee out of it: a walk that
    /// cannot silently double back over trees it has already handed out. The pooled
    /// reader wants the bidirectional one; a single ascending pass wants this.
    ///
    /// Either way the walk is the cheap half of the cursor lifecycle, and the reason a
    /// pooled cursor is worth the bookkeeping: every tree this crosses costs its edge
    /// diff, and none of them costs an `O(num_nodes)` tree construction or a seek from
    /// null. `expected_bp` names the ROAR base pair in a failure message, exactly as
    /// in [`TreeCursor::at_position`].
    ///
    /// Three failures, all [`TreesError::CursorDesync`], because all three
    /// mean the cursor is not on the tree the caller is about to decode from and
    /// the alternative to an error is silently wrong genotypes:
    ///
    /// * the sequence ran out before `position` was reached,
    /// * this cursor sits on no tree at all, so there is nothing to walk,
    /// * `position` lies *before* the interval the walk stopped on — either a
    ///   backward target, which is [`TreeCursor::seek_to`]'s job, or a gap between
    ///   trees, which is nobody's.
    pub fn seek_forward(&mut self, position: f64, expected_bp: u32) -> Result<()> {
        if self.sought_unconsumed {
            // The tree `at_position` sought is materialised but has not been handed
            // out, and the target usually lies inside it. Consuming it here rather
            // than advancing is the same rule `advance` follows, and skipping it
            // would be the silent loss the module docs open with.
            self.sought_unconsumed = false;
            self.current_valid = true;
        }
        if !self.current_valid && !self.advance() {
            // No tree was landed on, so there is no interval to report; the empty
            // one at the target is the honest answer.
            return Err(TreesError::CursorDesync {
                expected_bp,
                got_interval: (position, position),
            });
        }
        loop {
            let (left, right) = self.interval();
            if position < left {
                // Reported rather than served: seeking backward means building a
                // fresh tree, and whether to pay for that is the caller's decision,
                // not a cost this method may quietly incur.
                return Err(TreesError::CursorDesync {
                    expected_bp,
                    got_interval: (left, right),
                });
            }
            if position < right {
                return Ok(());
            }
            if !self.advance() {
                return Err(TreesError::CursorDesync {
                    expected_bp,
                    got_interval: (left, right),
                });
            }
        }
    }

    /// Move to the previous tree. Returns `false` when there is none.
    ///
    /// The mirror of [`TreeCursor::advance`], and it exists for the same reason:
    /// `tsk_tree_prev` walks one edge diff, so a cursor that has overshot its target
    /// can come back for the price of the trees it crosses rather than for a fresh
    /// `O(num_nodes)` tree. It is deliberately *not* callable on an exhausted cursor:
    /// the underlying `advance_back` dispatches on the same `index == -1` that
    /// `advance` does, so on a cleared tree it would silently call `tsk_tree_last`
    /// and land on the far end of the sequence.
    fn advance_back(&mut self) -> bool {
        if self.sought_unconsumed {
            self.sought_unconsumed = false;
            self.current_valid = true;
            return true;
        }
        if self.exhausted {
            return false;
        }
        self.tree.advance_back();
        self.current_valid = self.tree.get().is_some();
        // Running off the *front* leaves the underlying tree cleared exactly as
        // running off the back does, so it latches for the same reason: the next
        // `advance` would otherwise wrap to the first tree.
        self.exhausted = !self.current_valid;
        self.current_valid
    }

    /// Move in whichever direction reaches the tree containing `position`, then
    /// leave it current.
    ///
    /// This is what a pooled cursor should be asked for, and
    /// [`TreeCursor::seek_forward`] is the special case that refuses to go back.
    /// Both directions cost their edge diffs and neither builds a tree, so there is
    /// no reason for the caller to prefer rebuilding over walking back — the only
    /// targets a live cursor cannot serve are the ones outside the sequence.
    ///
    /// Fails as [`TreesError::CursorDesync`] when the cursor sits on no tree,
    /// when the sequence runs out in either direction before `position` is reached,
    /// or when the walk stops on a tree that does not contain `position` — a gap
    /// between trees. A cursor left by a failed seek is still live and still
    /// self-consistent; it is simply somewhere else.
    pub fn seek_to(&mut self, position: f64, expected_bp: u32) -> Result<()> {
        if self.sought_unconsumed {
            self.sought_unconsumed = false;
            self.current_valid = true;
        }
        if !self.current_valid && !self.advance() {
            return Err(TreesError::CursorDesync {
                expected_bp,
                got_interval: (position, position),
            });
        }
        loop {
            let (left, right) = self.interval();
            if position < left {
                if !self.advance_back() {
                    return Err(TreesError::CursorDesync {
                        expected_bp,
                        got_interval: (left, right),
                    });
                }
                // A backward step that overshoots means `position` fell in neither
                // tree, so it is in a gap rather than further back. Checked here
                // because the loop's forward half would otherwise walk straight
                // back to where it started, forever.
                let (_, back_right) = self.interval();
                if position >= back_right {
                    return Err(TreesError::CursorDesync {
                        expected_bp,
                        got_interval: self.interval(),
                    });
                }
                continue;
            }
            if position < right {
                return Ok(());
            }
            if !self.advance() {
                return Err(TreesError::CursorDesync {
                    expected_bp,
                    got_interval: (left, right),
                });
            }
        }
    }

    /// `[left, right)` in the tree sequence's coordinate space.
    pub fn interval(&self) -> (f64, f64) {
        debug_assert!(
            self.current_valid,
            "interval() before a successful advance()"
        );
        let (l, r) = self.tree.interval();
        (f64::from(l), f64::from(r))
    }

    /// This tree's index in the sequence.
    pub fn index(&self) -> i32 {
        self.tree.index()
    }

    /// The site table indices whose positions fall in this tree's interval, in
    /// increasing position order.
    ///
    /// Returned as indices rather than positions so the caller can reach the
    /// mutations for each site without a second search: the planner and the
    /// decoder both key on site id.
    pub fn site_ids(&self) -> impl Iterator<Item = usize> + '_ {
        debug_assert!(
            self.current_valid,
            "site_ids() before a successful advance()"
        );
        self.tree
            .site_iter()
            .map(|s| usize::try_from(i32::from(s.id())).unwrap_or(usize::MAX))
    }

    /// The sample nodes at or below `node` in this tree.
    ///
    /// This is the crate's *only* genotype decode primitive. Its cost is
    /// proportional to the number of carriers, not to the cohort size, which is
    /// why peak memory and per-row time stay flat as the number of sites grows —
    /// and why nothing here ever asks tskit for a genotype array.
    pub fn carriers(&self, node: i32) -> Result<impl Iterator<Item = i32> + '_> {
        debug_assert!(
            self.current_valid,
            "carriers() before a successful advance()"
        );
        let iter = self
            .tree
            .samples(tskit::NodeId::from(node))
            .map_err(|e| TreesError::Tskit {
                context: format!(
                    "walking the sample list below node {node} in tree {}",
                    self.tree.index()
                ),
                source: Box::new(e),
            })?;
        Ok(iter.map(i32::from))
    }

    /// Whether `node` has no ancestry at all over this tree's interval.
    ///
    /// tskit's own definition of an *isolated* node: no parent and no children
    /// here. A sample in that state inherited from nothing, so its genotype is
    /// unknown rather than ancestral — `variant.genotypes` reports `-1` and
    /// `write_vcf(isolated_as_missing=True)`, tskit's default, emits `.|.`.
    /// [`crate::plan::isolation`] is what turns that into a ROAR missing call,
    /// and this is the only primitive it needs.
    ///
    /// Note what is *not* isolated: a sample node that is also an internal node
    /// has a null parent and a non-null left child, and carries the ancestral
    /// state rather than no state.
    ///
    /// Asked of `parent` and `left_child` rather than of `roots()`, which
    /// `NO_SAMPLE_COUNTS` leaves permanently empty — see the module's `# Flags`.
    /// Both accessors return `Some(NodeId::NULL)` for *absent* and `None` for a
    /// node outside this tree's arrays. A node that came out of the node table
    /// cannot be out of range; the unreachable case is reported as isolated,
    /// because an uncalled genotype is the honest answer when the tree cannot be
    /// asked and the alternative is an invented hom-ref.
    pub fn is_isolated(&self, node: i32) -> bool {
        debug_assert!(
            self.current_valid,
            "is_isolated() before a successful advance()"
        );
        let node = tskit::NodeId::from(node);
        let absent = |id: Option<tskit::NodeId>| id.is_none_or(|id| id.is_null());
        absent(self.tree.parent(node)) && absent(self.tree.left_child(node))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;

    /// The behaviour the module exists for. A plain `advance(); get()` loop over a
    /// sought iterator loses the first tree; this asserts the cursor does not.
    #[test]
    fn a_sought_cursor_yields_the_tree_containing_the_position_first() {
        let h = fixtures::three_tree_diploid_cohort();
        // 150.0 is inside the middle tree, [100, 200).
        let mut c = TreeCursor::at_position(&h, 150.0, 150).expect("seek should succeed");
        assert!(c.advance(), "the sought tree must be handed out");
        assert_eq!(c.index(), 1, "the sought tree, not the one after it");
        assert_eq!(c.interval(), (100.0, 200.0));
        assert!(c.advance());
        assert_eq!(c.index(), 2);
        assert_eq!(c.interval(), (200.0, 300.0));
        assert!(!c.advance(), "past the end");
    }

    /// A sought window and a full forward pass must agree on which sites belong to
    /// which tree, or the two passes of the reference workflow would disagree.
    #[test]
    fn seeking_agrees_with_a_full_forward_pass() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut full = Vec::new();
        let mut c = TreeCursor::from_start(&h).unwrap();
        while c.advance() {
            full.push((c.index(), c.interval(), c.site_ids().collect::<Vec<_>>()));
        }
        assert_eq!(full.len(), 3, "fixture has three trees");

        for (idx, (left, _right), _) in &full {
            let mut sought = TreeCursor::at_position(&h, *left, *left as u32).unwrap();
            let mut got = Vec::new();
            while sought.advance() {
                got.push((
                    sought.index(),
                    sought.interval(),
                    sought.site_ids().collect::<Vec<_>>(),
                ));
            }
            let expected: Vec<_> = full.iter().filter(|(i, _, _)| i >= idx).cloned().collect();
            assert_eq!(
                got, expected,
                "seeking to tree {idx} then streaming forward"
            );
        }
    }

    /// `SAMPLE_LISTS` is what makes this legal; the assertion is that the flag
    /// pair in `tree_flags` has not drifted.
    #[test]
    fn carriers_walks_the_sample_list_under_a_node() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut c = TreeCursor::from_start(&h).unwrap();
        assert!(c.advance());
        let root_carriers: Vec<i32> = {
            // Every sample sits below the root of a fully-coalesced tree.
            let mut v: Vec<i32> = c.carriers(fixtures::ROOT_NODE).unwrap().collect();
            v.sort_unstable();
            v
        };
        let mut all: Vec<i32> = h.sample_nodes().collect();
        all.sort_unstable();
        assert_eq!(root_carriers, all);
    }

    /// Fact 1 of the flag decision, pinned. `NO_SAMPLE_COUNTS` disables tskit's
    /// root tracking outright, so `roots()` is empty for every tree of every
    /// sequence under these flags — including a fully coalesced one, which plainly
    /// *has* a root. That is why [`TreeCursor::is_isolated`] reads `parent` and
    /// `left_child` instead, and this test is what stops a future reader
    /// rediscovering it by writing a root-based implementation that silently finds
    /// nothing.
    #[test]
    fn roots_are_empty_under_this_crates_flags() {
        for handle in [
            fixtures::three_tree_diploid_cohort(),
            fixtures::isolated_individual_cohort(),
        ] {
            let mut c = TreeCursor::from_start(&handle).expect("cursor");
            let mut trees = 0;
            while c.advance() {
                trees += 1;
                let roots: Vec<i32> = c.tree.roots().map(i32::from).collect();
                assert!(
                    roots.is_empty(),
                    "tree {} reported roots {roots:?}",
                    c.index()
                );
            }
            assert!(
                trees > 0,
                "the fixture must have trees for this to say anything"
            );
        }
    }

    /// The isolation predicate against the two arrays it reads, on the fixture
    /// whose doc comment writes them down. Both halves of the condition matter:
    /// node 6 has a null parent and is not isolated, sample node 0 has a parent
    /// and is not isolated, and nodes 4 and 5 have neither.
    #[test]
    fn is_isolated_is_a_null_parent_and_a_null_left_child() {
        let h = fixtures::isolated_individual_cohort();
        let mut c = TreeCursor::from_start(&h).expect("cursor");
        assert!(c.advance(), "the fixture's single tree");
        assert_eq!(
            c.tree
                .parent_array()
                .iter()
                .map(|n| i32::from(*n))
                .collect::<Vec<_>>(),
            vec![6, 6, 6, 6, -1, -1, -1, -1],
            "the fixture's documented parent array"
        );
        assert_eq!(
            c.tree
                .left_child_array()
                .iter()
                .map(|n| i32::from(*n))
                .collect::<Vec<_>>(),
            vec![-1, -1, -1, -1, -1, -1, 0, -1],
            "the fixture's documented left-child array"
        );
        for node in [0, 1, 2, 3] {
            assert!(!c.is_isolated(node), "sample node {node} has a parent");
        }
        assert!(c.is_isolated(4));
        assert!(c.is_isolated(5));
        assert!(
            !c.is_isolated(6),
            "the coalesced root has no parent but does have a child, so it has ancestry below it"
        );
    }

    #[test]
    fn a_leaf_carries_only_itself() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut c = TreeCursor::from_start(&h).unwrap();
        assert!(c.advance());
        let carriers: Vec<i32> = c.carriers(3).unwrap().collect();
        assert_eq!(carriers, vec![3]);
    }

    /// The pooled lifecycle, end to end: one cursor serves every tree of the
    /// fixture by walking forward, and lands on the same intervals a cursor built
    /// per position would have.
    #[test]
    fn one_cursor_seeks_forward_across_every_tree_it_is_asked_for() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut pooled = TreeCursor::from_start(&h).unwrap();
        for (position, expected) in [
            (10.0, (0.0, 100.0)),
            (50.0, (0.0, 100.0)),
            (150.0, (100.0, 200.0)),
            (210.0, (200.0, 300.0)),
            (299.0, (200.0, 300.0)),
        ] {
            pooled
                .seek_forward(position, position as u32)
                .expect("an ascending target is a forward walk");
            assert_eq!(pooled.interval(), expected, "seeking forward to {position}");
            let fresh = TreeCursor::at_position(&h, position, position as u32).unwrap();
            assert_eq!(
                fresh.current_interval(),
                Some(expected),
                "a freshly built cursor must agree at {position}"
            );
        }
    }

    /// A sought cursor's first `seek_forward` must consume the tree `at_position`
    /// left current instead of advancing past it — the same protocol `advance`
    /// follows, and the one the pooled reader relies on when it rebuilds.
    #[test]
    fn seeking_forward_from_a_sought_cursor_consumes_the_sought_tree() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut c = TreeCursor::at_position(&h, 150.0, 150).unwrap();
        assert_eq!(c.current_interval(), Some((100.0, 200.0)));
        c.seek_forward(150.0, 150)
            .expect("the sought tree contains it");
        assert_eq!(c.index(), 1, "the sought tree, not the one after it");
        // And the protocol is not left stale: the next advance moves on by one.
        assert!(c.advance());
        assert_eq!(c.index(), 2);
    }

    /// The forward-only contract, held even though `seek_to` can now serve this
    /// target. It has to be an error and not a silent no-op: a method that says it
    /// only goes forward and then quietly goes back would make decoding from a tree
    /// that ends before the site possible again, which is the failure this module
    /// exists to make loud.
    #[test]
    fn seeking_backward_is_a_desync_rather_than_a_silent_reseek() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut c = TreeCursor::at_position(&h, 250.0, 250).unwrap();
        c.seek_forward(250.0, 250).unwrap();
        let err = c
            .seek_forward(50.0, 50)
            .expect_err("50.0 is before the tree the cursor sits on");
        assert!(matches!(
            err,
            TreesError::CursorDesync {
                expected_bp: 50,
                got_interval: (200.0, 300.0)
            }
        ));
    }

    /// The counterpart of the test above, and the reason `seek_to` exists: the same
    /// backward target `seek_forward` refuses is served by walking, so a pooled cursor
    /// never has to buy a tree to read a file in a different order.
    #[test]
    fn seeking_to_a_backward_target_walks_there_rather_than_refusing() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut c = TreeCursor::at_position(&h, 250.0, 250).unwrap();
        c.seek_to(250.0, 250).unwrap();
        assert_eq!(c.interval(), (200.0, 300.0));
        c.seek_to(50.0, 50).expect("a backward target is walked to");
        assert_eq!(c.interval(), (0.0, 100.0));
        // And forward again from there, so the walk is not one-way.
        c.seek_to(150.0, 150).expect("forward again");
        assert_eq!(c.interval(), (100.0, 200.0));
    }

    /// A target outside the sequence is still a desync in both directions: walking
    /// makes more targets reachable, not all of them.
    #[test]
    fn seeking_to_a_target_outside_the_sequence_is_a_desync_in_both_directions() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut c = TreeCursor::at_position(&h, 50.0, 50).unwrap();
        c.seek_to(50.0, 50).unwrap();
        let len = h.sequence_length();
        assert!(
            c.seek_to(len + 1_000.0, 9_999).is_err(),
            "past the last tree"
        );
    }

    /// Past the end stays past the end. tskit's own iteration wraps around — the
    /// failing `tsk_tree_next` clears the tree, and the next `advance()` reads
    /// `index == -1` as "start from the first tree" — so a cursor that outlives the
    /// window which exhausted it would otherwise hand out tree 0 next.
    #[test]
    fn an_exhausted_cursor_stays_exhausted_rather_than_wrapping_to_the_first_tree() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut c = TreeCursor::from_start(&h).unwrap();
        let mut seen = 0;
        while c.advance() {
            seen += 1;
        }
        assert_eq!(seen, 3, "the fixture's three trees");
        assert!(
            !c.advance(),
            "a second advance past the end must still be false"
        );
        assert!(!c.advance());
        assert_eq!(
            c.current_interval(),
            None,
            "an exhausted cursor sits on no tree, which is what makes the pooled \
             reader rebuild instead of reusing it"
        );
        let err = c
            .seek_forward(10.0, 10)
            .expect_err("there is nothing left to walk");
        assert!(matches!(err, TreesError::CursorDesync { .. }));
    }

    /// A target past the end of the sequence, from a live cursor: the walk runs out
    /// of trees, and that is a desync rather than a cursor left on the last tree.
    #[test]
    fn seeking_forward_past_the_last_tree_is_a_desync() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut c = TreeCursor::from_start(&h).unwrap();
        assert!(c.advance());
        let err = c
            .seek_forward(h.sequence_length() + 10.0, 999)
            .expect_err("no tree covers a coordinate past the sequence");
        assert!(matches!(err, TreesError::CursorDesync { .. }));
    }

    #[test]
    fn a_cursor_before_the_first_tree_reports_no_interval() {
        let h = fixtures::three_tree_diploid_cohort();
        let mut c = TreeCursor::from_start(&h).unwrap();
        assert_eq!(c.current_interval(), None);
        assert!(c.advance());
        assert_eq!(c.current_interval(), Some((0.0, 100.0)));
    }

    #[test]
    fn seeking_outside_the_coordinate_space_is_rejected() {
        let h = fixtures::three_tree_diploid_cohort();
        let len = h.sequence_length();
        assert!(matches!(
            TreeCursor::at_position(&h, len, len as u32),
            Err(TreesError::Config { .. })
        ));
        assert!(matches!(
            TreeCursor::at_position(&h, -1.0, 0),
            Err(TreesError::Config { .. })
        ));
    }
}
