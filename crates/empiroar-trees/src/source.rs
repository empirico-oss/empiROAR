//! A `GenotypeBatchSource` over a tree sequence.
//!
//! # Random access over a forward cursor
//!
//! [`GenotypeBatchSource::next_batch`] is *stateless random access*: `&self`
//! behind `Sync`, called concurrently and out of order from a rayon pool, one
//! window per parquet row group. A `.trees` file is a *stateful forward cursor*.
//! The two are reconciled by the plan rather than by locking: a window looks up
//! its own rows in the [`ChromPlan`], puts a [`TreeCursor`] on the coordinate of
//! its first row's site, and streams forward through the trees those rows occupy.
//!
//! Nothing a window decides depends on another window, so window order cannot
//! affect the answer — the property is a consequence of the shape rather than of
//! careful sequencing, which is what makes it testable by simply reading the same
//! chromosome several ways and comparing. The one piece of shared mutable state is
//! the cursor pool below, and it holds no answer: a slot that has been reused, or
//! shared, yields the same rows as one built fresh. No spill file, and nothing
//! buffered beyond the batch itself.
//!
//! Two window boundaries are not special cases here but they are the ones that
//! break a naive implementation, so they are named: a window may begin in the
//! middle of a tree (several sites share one tree) and in the middle of a
//! multiallelic site (one site's ALTs share one position and one tree). The first
//! is handled by seeking to the site rather than to the tree, the second by
//! keying the cursor on the site row so consecutive ALTs of one site neither
//! re-seek nor re-read the site table.
//!
//! # Why the cursor outlives the window
//!
//! A cursor per window is the obvious reading of "stateless", and it is the wrong
//! shape at the scale this crate targets. Building a tskit tree is `O(num_nodes)`
//! before it is positioned at all, and positioning a *fresh* tree always takes
//! tskit's seek-from-null path — a scan over the edges preceding the window — so
//! both costs are paid again by every one of tens of thousands of windows, and the
//! cursor lifecycle rather than the carrier decode ends up dominating the run.
//! [`crate::trees::cursor`] has the specifics.
//!
//! So one cursor, one [`RowBuilder`] and one resolved isolation set are pooled per
//! **(reader slot, chromosome)** and moved *forward* into each window, which costs
//! the edge diffs between the two positions and nothing else. Two things keep that
//! from weakening anything above:
//!
//! * A window whose first site lies *behind* the pooled cursor cannot be served by
//!   walking forward, so the cursor is rebuilt at that coordinate. Within a parquet
//!   file the writer's windows ascend and each file is one rayon task, which makes
//!   the rebuild rare — but "rare" is a performance claim, not a correctness one,
//!   and the descending case is a test.
//! * The seek target is verified against the interval the cursor lands on, every
//!   row, exactly as before. Pooling makes that check *more* load-bearing, not
//!   less: a cursor that has already moved is the one thing that could decode a row
//!   from a neighbouring tree, and that failure is silent. It leaves as
//!   [`TreesError::CursorDesync`] instead.
//!
//! # Isolated samples are resolved per tree, not per row
//!
//! A sample with no ancestry over a tree's interval is uncalled at every site in
//! that interval, so the question is about the tree rather than the row.
//! [`crate::plan::isolation`] narrows it to a candidate list once per tree sequence,
//! and [`IsolatedColumns`] below memoises the resolved columns on the cursor's tree
//! index — which is the identity of the thing the answer is about, so a cursor that
//! walks, walks back, or is rebuilt invalidates the memo by changing the key. With
//! no candidates, which is every fully coalesced run, the whole path is one
//! `Bitmap::is_empty` per row.
//!
//! # Why the source owns the pool, and borrows the tree sequence
//!
//! The pool is a field — one `Mutex<Option<PooledReader>>` per slot — and that is a
//! lifetime decision before it is a tidiness one. A pooled cursor borrows the tree
//! sequence it walks for longer than any one call to
//! [`TreesGenotypeSource::read_window`], which a `thread_local!` can only express by
//! making that borrow `'static`, and the only way to hand a `thread_local!` a
//! `'static` tree sequence is to leak one. The leak is *per constructed source* and
//! permanent, so a driver ingesting 22 chromosomes as 22 sources keeps 22 whole ARGs
//! resident until the process exits — gigabytes apiece at the cohort sizes this crate
//! targets, and invisible because nothing looks like it is holding them. Borrowing the
//! caller's handle instead gives the source a lifetime, lets the cursors live inside
//! it, and makes dropping the source free every tree it built: the caller's
//! `Arc<TreeSeqHandle>` is then the only owner there ever was.
//!
//! There is one slot per *budgeted reader* — not one per ambient rayon thread, and
//! see [`slot_count`] for why the difference is a memory bound rather than a style
//! choice. Slots are indexed by [`rayon::current_thread_index`], and the index is
//! clamped rather than trusted: a pool wider than the budget was sized for, and a
//! caller outside any pool, both land on the last slot. Two threads that land on
//! one slot serialise on its mutex and are *slower*; they cannot be wrong, because
//! a reader re-seeks for every site row it has not already claimed and every seek
//! is checked against the interval it lands on. Sharing a slot is a performance
//! outcome, never a correctness one — which is what makes queueing the right answer
//! to a wide pool and an extra tree the wrong one.
//!
//! Because a pool belongs to one source, the only thing a slot needs to be keyed on
//! is the chromosome. Two sources over different tree sequences cannot reach each
//! other's cursors at all — the failure a process-wide cache had to carry a handle
//! identity to prevent is unrepresentable here — while two chromosomes of one source
//! do still alternate through one slot, which is what the key is for.
//!
//! # An empty batch means past the end, and nothing else
//!
//! The writer treats a zero-row batch as the end of the chromosome and commits
//! what it already has, with exit code 0. So every failure in this module —
//! an unknown chromosome, a site row the tree sequence does not have, a seek that
//! lands on the wrong tree, a carrier walk that cannot resolve a node — leaves
//! through `Err`. There are exactly two `Ok`-with-no-rows returns in
//! `TreesGenotypeSource::read_window` — private, so deliberately not an intra-doc
//! link — and both are commented as such. *Fewer*
//! rows than requested is a third thing again, legitimate for a filtering
//! decorator and never produced here: a window of this source is either the
//! plan's rows for that index range, or an error.
//!
//! # Why `count` is admitted rather than clamped
//!
//! [`crate::decode::budget`] exists because a row's memory cost is a function of
//! the cohort, not a constant, so the number of rows a batch may hold has to be
//! derived. It is tempting to enforce that here by clamping `count` down to
//! [`BatchBudget::max_rows`] — but the writer's windows sit on a *fixed grid*:
//! `write_parquet_file_with_summary_with_storage` computes each window's `start`
//! as `file_index * batches_per_file * rows_per_batch + group_index *
//! rows_per_batch`, never from how many rows the previous window returned. Rows a
//! clamp declined to read are therefore never asked for again — a silently
//! truncated dataset, the exact failure the trait's empty-batch rule exists to
//! prevent, reached by a different route.
//!
//! So the budget's job is to *size* `GenotypeShardWriteOptions::rows_per_batch`
//! before the write starts ([`TreesGenotypeSource::rows_per_batch`] is that
//! figure), and its job here is admission: a window wider than the budget means
//! the writer was configured from something other than the budget, and that is an
//! error naming both numbers rather than a quietly smaller batch.
//!
//! [`GenotypeBatchSource::next_batch`]: empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource::next_batch

use std::io;
use std::sync::{Arc, Mutex, PoisonError};

use croaring::Bitmap;
use empiroar_genotype_io::parquet_utils::genotype_source::{GenotypeBatch, GenotypeBatchSource};

use crate::decode::budget::{BatchBudget, RowCostModel, TreeSeqFootprint};
use crate::decode::rowbuild::RowBuilder;
use crate::error::{Result, TreesError};
use crate::plan::chrom_plan::{ChromPlan, PlannedRow};
use crate::plan::isolation::IsolationCandidates;
use crate::trees::cursor::TreeCursor;
use crate::trees::handle::TreeSeqHandle;

/// A tree sequence and its plans, served as a [`GenotypeBatchSource`].
///
/// Borrows the handle and holds the plans behind `Arc`s rather than owning either:
/// the same handle and the same plans are what the reference pass read, and
/// re-deriving them for the ingest pass would reintroduce the possibility that the
/// two passes disagree. The borrow is also what bounds the pooled cursors' lives to
/// the source's — see the module docs.
pub struct TreesGenotypeSource<'ts> {
    handle: &'ts TreeSeqHandle,
    /// One plan per chromosome, in the order chromosomes are written. A `Vec` and
    /// not a map: a whole-genome run has at most a couple of dozen entries, so the
    /// linear scan in [`TreesGenotypeSource::plan`] costs a handful of string
    /// compares per *batch* — against a decode that walks thousands of carriers —
    /// while a map would add a second place the chromosome order is recorded.
    plans: Vec<Arc<ChromPlan>>,
    /// The sample nodes this tree sequence can isolate, scanned once at plan time.
    /// One per tree sequence and not per chromosome, which is why it arrives
    /// beside the plans rather than on one of them — see
    /// [`crate::plan::isolation`].
    isolation: Arc<IsolationCandidates>,
    budget: BatchBudget,
    /// One pooled reader per concurrent reader, indexed by rayon thread. See the
    /// module docs for why the pool lives here rather than in a `thread_local!`, and
    /// for why two threads landing on one slot is only slower.
    readers: Vec<Mutex<Option<PooledReader<'ts>>>>,
}

// Every window the writer reads concurrently borrows this same value. Asserted
// because `GenotypeBatchSource: Sync` would otherwise fail at the impl below with
// a message about a trait bound rather than about the field that broke it. The
// `Mutex` is what makes the pool `Sync`, and it carries a `tskit::Tree`, which is
// `Send`.
static_assert_send_sync!(TreesGenotypeSource<'static>);

/// Hand-written for the same reason [`TreeSeqHandle`]'s is: the useful summary of a
/// source is the shape of what it will write, and a derived impl would print every
/// plan's tables into a failing assertion's output.
impl std::fmt::Debug for TreesGenotypeSource<'_> {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("TreesGenotypeSource")
            .field("origin", &self.handle.origin())
            .field(
                "rows_per_chrom",
                &self
                    .plans
                    .iter()
                    .map(|plan| (plan.chrom(), plan.row_count()))
                    .collect::<Vec<_>>(),
            )
            .field("budget", &format_args!("{}", self.budget))
            .field("isolation", &self.isolation)
            .finish()
    }
}

impl<'ts> TreesGenotypeSource<'ts> {
    /// Assemble a source from a tree sequence, its plans, and a batch budget.
    ///
    /// `plans` is in write order and must be non-empty: a source with no
    /// chromosomes reports no variants, and the writer commits an empty dataset
    /// with exit code 0 — the same silent-truncation failure an empty batch
    /// causes, one level up.
    ///
    /// The plans must describe one cohort. `get_sample_ids` can answer with only
    /// one column order, so two plans built against different tree sequences would
    /// make every bitmap on one of them index the wrong samples; the ids are
    /// compared once here rather than trusted.
    ///
    /// `isolation` is a required argument and not an option, because the failure
    /// of omitting it is silent: an isolated sample falls out of the carrier walk
    /// as a non-carrier and is written hom-ref. `PlannedCohort::isolation_candidates`
    /// is where a caller gets it, scanned once for the tree sequence the plans came
    /// from.
    pub fn new(
        handle: &'ts TreeSeqHandle,
        plans: Vec<Arc<ChromPlan>>,
        isolation: Arc<IsolationCandidates>,
        budget: BatchBudget,
    ) -> Result<Self> {
        let Some(first) = plans.first() else {
            return Err(TreesError::Config {
                detail: format!(
                    "no chromosome plans for {}; a source with no chromosomes would write an \
                     empty dataset rather than fail",
                    handle.origin().display()
                ),
            });
        };
        for (index, plan) in plans.iter().enumerate() {
            if plans[..index].iter().any(|p| p.chrom() == plan.chrom()) {
                return Err(TreesError::Config {
                    detail: format!(
                        "chromosome {} has two plans; each chromosome's rows are addressed by one \
                         ordinal range, so a second plan for it would be unreachable",
                        plan.chrom()
                    ),
                });
            }
            // `Arc::ptr_eq` first because `ChromPlan::build_all` shares one column
            // map across every chromosome, which makes the common case a pointer
            // compare; per-chromosome `ChromPlan::build` produces equal maps behind
            // different `Arc`s, so the slice compare is the fallback and not the
            // rule.
            let same_cohort = Arc::ptr_eq(
                &plan.shared_sample_columns(),
                &first.shared_sample_columns(),
            ) || plan.sample_columns().sample_ids()
                == first.sample_columns().sample_ids();
            if !same_cohort {
                return Err(TreesError::Config {
                    detail: format!(
                        "plans for {} and {} describe different cohorts ({} and {} columns); one \
                         source reports one sample order, so their genotype bitmaps cannot both \
                         be indexed by it",
                        first.chrom(),
                        plan.chrom(),
                        first.sample_columns().num_individuals(),
                        plan.sample_columns().num_individuals(),
                    ),
                });
            }
        }
        // Allocated only after every check above has passed, so a rejected plan set
        // costs nothing. The slots are empty until a window populates one: a source
        // that is built and never read holds no tree.
        let slots = slot_count(budget.readers());
        Ok(Self {
            handle,
            plans,
            isolation,
            budget,
            readers: (0..slots).map(|_| Mutex::new(None)).collect(),
        })
    }

    /// [`TreesGenotypeSource::new`] with a budget derived from the cohort.
    ///
    /// The cost model is [`RowCostModel::neutral_coalescent`] over the plans' own
    /// individual count, which is the only carrier estimate available before a
    /// genotype has been decoded. `readers` must be the parallelism the writer will
    /// actually run at ([`rayon::current_num_threads`], or whatever the shard
    /// options set): every reader holds a batch at once, so passing `1` for a
    /// 16-thread run does not shrink the peak, it multiplies the ceiling by 16.
    pub fn with_neutral_budget(
        handle: &'ts TreeSeqHandle,
        plans: Vec<Arc<ChromPlan>>,
        isolation: Arc<IsolationCandidates>,
        readers: usize,
    ) -> Result<Self> {
        let individuals = plans
            .first()
            .map_or(1, |plan| plan.sample_columns().num_individuals());
        // The handle's own tables rather than any figure derived from the cohort: it
        // sizes the pooled cursor every reader holds for the whole write, and — as
        // the footprint — the loaded tree sequence those cursors walk, which is the
        // larger of the two at any real edge count. Both are read off the one handle
        // that is right here, so neither can describe another tree sequence.
        let cost =
            RowCostModel::neutral_coalescent(individuals).with_tree_nodes(handle.num_nodes());
        Self::new(
            handle,
            plans,
            isolation,
            BatchBudget::with_default_ceiling(cost, TreeSeqFootprint::of(handle), readers),
        )
    }

    /// The tree sequence every batch decodes from.
    pub fn handle(&self) -> &'ts TreeSeqHandle {
        self.handle
    }

    /// The plans, in write order. `Arc`s so a caller assembling a report or a
    /// reference pass can hold one without borrowing the source.
    pub fn plans(&self) -> &[Arc<ChromPlan>] {
        &self.plans
    }

    /// The plan for `chrom`, or `None` when this source does not carry it.
    pub fn plan(&self, chrom: &str) -> Option<&ChromPlan> {
        self.plans
            .iter()
            .find(|plan| plan.chrom() == chrom)
            .map(Arc::as_ref)
    }

    pub fn budget(&self) -> BatchBudget {
        self.budget
    }

    /// The window width this source is budgeted for.
    ///
    /// This is the figure `GenotypeShardWriteOptions::rows_per_batch` must be set
    /// to. A wider window is rejected by [`TreesGenotypeSource::next_batch`]
    /// rather than silently shortened; see the module docs.
    pub fn rows_per_batch(&self) -> usize {
        self.budget.max_rows().get()
    }

    /// Decode rows `[start, start + count)` of `chrom`.
    ///
    /// The whole of `next_batch` apart from the conversion to `io::Error`, kept in
    /// the crate's own `Result` so that every failure below carries its structured
    /// context right up to the seam.
    fn read_window(&self, chrom: &str, start: usize, count: usize) -> Result<GenotypeBatch> {
        let plan = self.plan(chrom).ok_or_else(|| TreesError::Config {
            detail: format!(
                "no plan for chromosome {chrom} in {}; this source reports {}",
                self.handle.origin().display(),
                self.chromosome_list()
            ),
        })?;

        // FIRST of the two empty batches: the caller asked for no rows. `clamp`
        // reserves `None` for exactly this input, which is why it is matched rather
        // than compared against zero here.
        let Some(rows) = self.budget.clamp(count) else {
            return Ok(GenotypeBatch::default());
        };
        if rows.get() < count {
            // Admission, not clamping. See the module docs: the writer's windows
            // are on a fixed grid, so returning `rows.get()` rows here would lose
            // the rest of this window for good.
            return Err(TreesError::Config {
                detail: format!(
                    "the writer asked for a {count}-row window of {chrom} but the batch budget \
                     allows {} rows ({}); set rows_per_batch from the budget, or raise its \
                     memory ceiling",
                    rows.get(),
                    self.budget
                ),
            });
        }
        // SECOND of the two: the window starts at or past the end of the
        // chromosome, which is the trait's "there is nothing there". Distinct from
        // the short *final* window, which `ChromPlan::window` clamps and which is
        // returned below with fewer rows than requested precisely because it does
        // have rows.
        if start >= plan.row_count() {
            return Ok(GenotypeBatch::default());
        }

        let window = plan.window(start, rows.get());
        // Poisoning is recovered from rather than propagated: a panic inside a decode
        // leaves nothing in the slot that the next seat does not re-establish —
        // `ReaderCursor::seat` clears its claimed site row *before* the cursor moves —
        // so refusing the slot afterwards would cost a worker its cursor for the rest
        // of the run and buy no safety.
        let mut slot = self.slot().lock().unwrap_or_else(PoisonError::into_inner);
        // Split so the cursor can be handed out immutably while the builder is
        // borrowed mutably; they are two fields of one pooled reader and the borrow
        // checker needs to be told so.
        let PooledReader {
            cursor,
            builder,
            isolated,
            ..
        } = PooledReader::for_target(&mut slot, self.handle, plan);
        let mut decoded = Vec::with_capacity(window.len());
        for row in window {
            let seated = cursor.seat(row)?;
            // Resolved per tree rather than per row, and cached across the rows of
            // one tree; a coalesced tree sequence never gets past the emptiness
            // check inside.
            let uncalled = isolated.for_tree(&self.isolation, seated);
            decoded.push(builder.build_row(plan.chrom(), self.handle, seated, row, uncalled)?);
        }
        Ok(GenotypeBatch::new(decoded))
    }

    /// This caller's pooled-reader slot.
    ///
    /// Clamped rather than indexed directly, and the clamp is what bounds residency
    /// rather than merely avoiding a panic. A thread index past the end means the
    /// write is running on a wider pool than the budget was sized for; queueing two
    /// readers behind one mutex costs time, whereas giving the extra worker its own
    /// slot would cost a whole tree the ceiling did not admit. See [`slot_count`].
    /// A caller on no rayon pool at all — a test, a single-threaded driver — reports
    /// no index and shares the last slot on the same terms.
    fn slot(&self) -> &Mutex<Option<PooledReader<'ts>>> {
        let last = self.readers.len() - 1;
        let index = rayon::current_thread_index().map_or(last, |thread| thread.min(last));
        &self.readers[index]
    }

    /// The chromosomes this source carries, for an error message.
    fn chromosome_list(&self) -> String {
        self.plans
            .iter()
            .map(|plan| plan.chrom())
            .collect::<Vec<_>>()
            .join(", ")
    }

    /// Every pooled reader dropped, so the next window rebuilds its cursor.
    ///
    /// Test-only. Production has no use for it — dropping the source does the same
    /// thing and more — but the tests that count tree constructions need to say which
    /// reads a count covers.
    #[cfg(test)]
    fn clear_pool(&self) {
        for slot in &self.readers {
            *slot.lock().unwrap_or_else(PoisonError::into_inner) = None;
        }
    }

    /// Trees this source's pooled readers have *built*, as opposed to walked to, or
    /// `None` when no slot holds a reader at all.
    ///
    /// Summed across slots because which slot served a window is a scheduling detail;
    /// the claim pooling makes is about the total, which must stay near one per
    /// chromosome.
    /// Slots currently holding a reader, which is how many tskit trees this source
    /// has resident.
    ///
    /// The figure [`BatchBudget::readers`] was charged for. Counted rather than
    /// inferred from the slot count, because an unpopulated slot costs nothing and
    /// the claim is about trees, not about `Vec` entries.
    #[cfg(test)]
    fn resident_cursors(&self) -> usize {
        self.readers
            .iter()
            .filter(|slot| {
                slot.lock()
                    .unwrap_or_else(PoisonError::into_inner)
                    .is_some()
            })
            .count()
    }

    #[cfg(test)]
    fn pooled_rebuilds(&self) -> Option<usize> {
        let mut total = None;
        for slot in &self.readers {
            if let Some(reader) = slot.lock().unwrap_or_else(PoisonError::into_inner).as_ref() {
                *total.get_or_insert(0) += reader.cursor.rebuilds;
            }
        }
        total
    }
}

/// How many pooled-reader slots a source keeps: one per budgeted reader.
///
/// The reader count is what the memory ceiling was divided by, and what one
/// resident cursor each was charged against — see
/// [`RowCostModel::resident_bytes_per_reader`]. A populated slot *is* a tskit tree,
/// `O(num_nodes)` several arrays over, so a slot beyond that count is a tree the
/// ceiling never admitted. Sizing the pool from `rayon::current_num_threads()`
/// instead is how a 1-reader budget on a 16-thread pool comes to hold sixteen
/// trees against a ceiling that paid for one, which is the failure the budget
/// exists to stop rather than a contention problem to route around.
///
/// So the ambient pool does not widen this, and a pool wider than the budget
/// queues instead: [`TreesGenotypeSource::slot`] clamps a thread index into range,
/// which is slower and bounded where an extra slot would be resident and
/// unbounded. Production never reaches that arm — `trees_ingest` installs a pool
/// of exactly the width it sized the budget for — so the clamp is what keeps an
/// embedder or a test that skips that wrapper inside the ceiling it stated.
fn slot_count(readers: usize) -> usize {
    readers.max(1)
}

impl GenotypeBatchSource for TreesGenotypeSource<'_> {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        // The only statement in the impl, so there is one place where a
        // `TreesError` could be mistaken for an empty batch, and it does not.
        self.read_window(chrom, start, count)
            .map_err(io::Error::from)
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.plans
            .iter()
            .map(|plan| plan.chrom().to_string())
            .collect()
    }

    /// The plan's row count, which is a table read and never a decoded count.
    ///
    /// The writer derives its window grid from this before the first genotype is
    /// touched, so it has to be exact rather than an estimate — that requirement is
    /// the reason [`ChromPlan`] exists. Zero for a chromosome this source does not
    /// carry: the trait cannot report an error here, and the writer only asks about
    /// chromosomes it got from [`GenotypeBatchSource::get_chromosomes`], so a zero
    /// is a question about another dataset rather than a truncation of this one.
    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.plan(chrom).map_or(0, ChromPlan::row_count)
    }

    /// The column order every bitmap in every batch is indexed against.
    ///
    /// Read straight off the plan's column map — the same `Arc` handed to
    /// [`RowBuilder::new`] above — so the ids in `metadata.json` and the columns in
    /// the bitmaps cannot drift. `new` rejected a plan set that disagreed about the
    /// cohort, so the first plan speaks for all of them.
    fn get_sample_ids(&self) -> Vec<String> {
        self.plans
            .first()
            .map(|plan| plan.sample_columns().sample_ids().to_vec())
            .unwrap_or_default()
    }
}

/// One slot's cursor and row builder, kept alive between windows.
///
/// A single reader per slot rather than a map keyed by chromosome: a rayon worker
/// serves a run of consecutive windows of one chromosome, so one reader absorbs the
/// run, and a worker that moves to another chromosome pays a rebuild it would have
/// paid anyway. What a second reader would buy is a cursor for the chromosome the
/// slot has stopped reading.
///
/// The chromosome is the whole key. A process-wide cache also had to record which
/// tree sequence and which column map a reader belonged to, because two unrelated
/// sources could reach one slot; a pool owned by one source cannot be reached by
/// another, so both of those would now be constants.
struct PooledReader<'ts> {
    chrom: String,
    cursor: ReaderCursor<'ts>,
    builder: RowBuilder,
    /// The uncalled columns of whichever tree the cursor last sat on. Pooled with
    /// the cursor because it is keyed on the cursor's tree and is refilled exactly
    /// when the cursor crosses a breakpoint.
    isolated: IsolatedColumns,
}

impl<'ts> PooledReader<'ts> {
    /// The slot's reader for `plan`, rebuilt when the slot holds another chromosome.
    ///
    /// The rebuild is the whole cost of a mismatch, and it is the same
    /// `O(num_nodes)` tree construction a per-window cursor paid every time.
    fn for_target<'slot>(
        slot: &'slot mut Option<Self>,
        handle: &'ts TreeSeqHandle,
        plan: &ChromPlan,
    ) -> &'slot mut Self {
        let hit = slot
            .as_ref()
            .is_some_and(|reader| reader.chrom == plan.chrom());
        if !hit {
            *slot = Some(Self {
                chrom: plan.chrom().to_string(),
                cursor: ReaderCursor::new(handle),
                builder: RowBuilder::new(plan.shared_sample_columns()),
                isolated: IsolatedColumns::default(),
            });
        }
        slot.as_mut().expect("populated immediately above")
    }
}

/// One reader's memo of which columns are uncalled in the tree it is sitting on.
///
/// Isolation depends on the tree and not on the site, and consecutive rows of a
/// window share a tree, so resolving per row would repeat one answer for every
/// site in an interval. Keyed on [`TreeCursor::index`] rather than on a row or a
/// coordinate: that is the identity of the thing the answer is about, so a cursor
/// that walked forward, walked *back*, or was rebuilt at another coordinate
/// invalidates the memo by changing the key rather than by anyone remembering to
/// clear it.
///
/// The bitmap is retained across trees so a run of windows reuses one allocation;
/// `IsolationCandidates::resolve_into` refills it rather than adding to it, which
/// is what keeps a stale column from surviving a breakpoint.
#[derive(Debug, Default)]
struct IsolatedColumns {
    /// The tree `columns` was resolved for, or `None` before the first resolution.
    tree: Option<i32>,
    columns: Bitmap,
}

impl IsolatedColumns {
    /// The uncalled columns of `cursor`'s current tree.
    ///
    /// The first branch is the whole isolation cost of a fully coalesced tree
    /// sequence, which is every ordinary msprime run: with no candidate there is
    /// nothing any tree could isolate, so the permanently empty bitmap is handed
    /// straight back and no tree is ever interrogated.
    fn for_tree(&mut self, candidates: &IsolationCandidates, cursor: &TreeCursor<'_>) -> &Bitmap {
        if candidates.is_empty() {
            return &self.columns;
        }
        let tree = cursor.index();
        if self.tree != Some(tree) {
            candidates.resolve_into(cursor, &mut self.columns);
            self.tree = Some(tree);
        }
        &self.columns
    }
}

/// The forward-cursor discipline for one reader.
///
/// Exists to keep three facts in one place: which tree the cursor is on, which site
/// row it was seated for, and that the only motion it makes by itself is forward.
/// Rows within a chromosome ascend by site coordinate, so a run of ascending windows
/// reads as one forward walk. A target *behind* the cursor is not an error here — it
/// is a window the writer read out of order — but it cannot be walked to, so it
/// rebuilds the cursor at that coordinate, which is the only backward seek tskit
/// 0.16.3 offers.
struct ReaderCursor<'ts> {
    handle: &'ts TreeSeqHandle,
    /// `None` until the first row is seated. The seek target is a *row's* site
    /// coordinate, so it is not known when the reader is created, and seeking to
    /// the start of the sequence instead would walk every tree before the window.
    cursor: Option<TreeCursor<'ts>>,
    /// The site row the cursor was last seated for.
    seated_site: Option<usize>,
    /// How many trees this reader has *built*, as opposed to walked to. Pooling is
    /// worth its bookkeeping exactly insofar as this stays near one per chromosome,
    /// and nothing else about a batch reveals which of the two paths served it.
    #[cfg(test)]
    rebuilds: usize,
}

impl<'ts> ReaderCursor<'ts> {
    fn new(handle: &'ts TreeSeqHandle) -> Self {
        Self {
            handle,
            cursor: None,
            seated_site: None,
            #[cfg(test)]
            rebuilds: 0,
        }
    }

    /// Position the cursor on the tree containing `row`'s site and hand it out.
    fn seat(&mut self, row: PlannedRow<'_>) -> Result<&TreeCursor<'ts>> {
        if self.seated_site == Some(row.site_row) {
            // Rows split out of one multiallelic site share a site row, hence a
            // coordinate and a tree — across a window boundary as much as within
            // one. Re-reading the site table and re-walking the interval check per
            // ALT would buy nothing: `carriers_for_row` verifies containment again
            // for every row regardless.
            return Ok(self
                .cursor
                .as_ref()
                .expect("a seated site row implies a cursor"));
        }
        let position = self.site_position(row)?;
        // Given up before the cursor moves rather than after it arrives. Every path
        // below either seats the cursor on `position` or fails, and because this
        // cursor outlives the window, a failure that left the old site row claimed
        // would let the next window take the fast path above onto a tree the cursor
        // has since walked off.
        self.seated_site = None;
        // Walking is the whole design, and it is why a run of windows costs its own
        // span rather than a tree construction each. Direction does not enter into
        // it: `seek_to` crosses trees in either direction for their edge diffs, so
        // any target inside the sequence is reachable from any live cursor. The only
        // cursor that can serve nothing is one sitting on no tree — new, or run off
        // an end — and that is the sole condition below.
        let live = self
            .cursor
            .as_ref()
            .and_then(TreeCursor::current_interval)
            .is_some();
        if live {
            self.cursor
                .as_mut()
                .expect("a live interval implies a cursor")
                .seek_to(position, row.pos)?;
        } else {
            #[cfg(test)]
            {
                self.rebuilds += 1;
            }
            // Dropped *before* the replacement is built, not after. `at_position` is
            // the one path here that allocates a tree, and an exhausted cursor still
            // holds its own; letting the two overlap would double a reader's resident
            // peak at precisely the node counts `BatchBudget` charges it for, so the
            // model would understate the run by a whole tree per reader.
            self.cursor = None;
            let mut cursor = TreeCursor::at_position(self.handle, position, row.pos)?;
            cursor.seek_to(position, row.pos)?;
            self.cursor = Some(cursor);
        }
        self.seated_site = Some(row.site_row);
        Ok(self.cursor.as_ref().expect("seated immediately above"))
    }

    /// The tree-sequence coordinate to seek to for `row`.
    ///
    /// `row.pos` is the ROAR base pair — `round(local)` with collision bumps, and
    /// offset by the chromosome's start on every chromosome after the first — so it
    /// is not a coordinate and must never be used as one.
    fn site_position(&self, row: PlannedRow<'_>) -> Result<f64> {
        self.handle
            .site(row.site_row)
            .map(|site| site.position)
            .ok_or_else(|| TreesError::Tskit {
                context: format!(
                    "reading site table row {} of {} to seek bp {}",
                    row.site_row,
                    self.handle.origin().display(),
                    row.pos
                ),
                source: "the site table is shorter than the plan's own site rows; the plan was \
                         built from a different tree sequence"
                    .into(),
            })
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::plan::chrom_plan::ChromPlan;
    use crate::plan::chroms::{ChromInterval, ChromSpec};
    use crate::plan::PlanPolicy;
    use empiroar_genotype_io::parquet_utils::OrientedVariantRow;
    use rayon::prelude::*;

    /// A budget wide enough that it never clamps.
    ///
    /// Window width is the variable under test in most of what follows, so the
    /// budget must not become a second, hidden one. The one test that is about the
    /// budget builds its own.
    fn generous_budget(handle: &TreeSeqHandle, individuals: usize) -> BatchBudget {
        BatchBudget::new(
            RowCostModel::new(individuals, 1),
            TreeSeqFootprint::of(handle),
            1 << 40,
            1,
        )
        .expect("a terabyte fits")
    }

    /// The candidates of a fixture, scanned the way `PlannedCohort` does.
    fn isolation_of(handle: &TreeSeqHandle, plan: &ChromPlan) -> Arc<IsolationCandidates> {
        Arc::new(
            IsolationCandidates::scan(handle, plan.sample_columns()).expect("the edge table reads"),
        )
    }

    /// A single-chromosome source over a whole fixture.
    fn source_over<'ts>(handle: &'ts TreeSeqHandle, chrom: &str) -> TreesGenotypeSource<'ts> {
        let spec = ChromSpec::single(chrom, handle.sequence_length())
            .expect("fixtures use canonical labels");
        let plan =
            ChromPlan::build(handle, &spec, chrom, &PlanPolicy::default()).expect("fixture plans");
        let individuals = plan.sample_columns().num_individuals();
        let isolation = isolation_of(handle, &plan);
        TreesGenotypeSource::new(
            handle,
            vec![Arc::new(plan)],
            isolation,
            generous_budget(handle, individuals),
        )
        .expect("one plan over one cohort")
    }

    /// Everything about a row a window boundary could get wrong: its identity, its
    /// labels, and all three bitmaps as column lists.
    ///
    /// `missings` is in here rather than left out because the isolation set is
    /// resolved per *tree* and memoised across rows, so a window boundary that fell
    /// inside a tree — or a memo that outlived its tree — would change exactly this
    /// field and nothing else.
    type RowShape = (String, u32, String, String, Vec<u32>, Vec<u32>, Vec<u32>);

    fn shape(row: &OrientedVariantRow) -> RowShape {
        let md = row.metadata();
        (
            md.id.clone(),
            md.pos,
            md.ref_allele.clone(),
            md.alt_allele.clone(),
            row.genotype().hets.iter().collect(),
            row.genotype().encoded_homs.iter().collect(),
            row.genotype().missings.iter().collect(),
        )
    }

    fn shapes(batch: &GenotypeBatch) -> Vec<RowShape> {
        batch.rows.iter().map(shape).collect()
    }

    /// The whole chromosome in one batch, which every other read is compared to.
    fn read_whole(source: &TreesGenotypeSource<'_>, chrom: &str) -> Vec<RowShape> {
        let rows = source.get_variants_per_chrom(chrom);
        let batch = source.next_batch(chrom, 0, rows).expect("one batch");
        assert_eq!(batch.len(), rows, "a full window must return every row");
        shapes(&batch)
    }

    /// The window starts the writer would use for a given width, including the one
    /// past the end that stops it.
    fn window_starts(rows: usize, width: usize) -> Vec<usize> {
        (0..=rows.div_ceil(width) * width).step_by(width).collect()
    }

    fn read_in_windows(
        source: &TreesGenotypeSource<'_>,
        chrom: &str,
        width: usize,
    ) -> Vec<RowShape> {
        let rows = source.get_variants_per_chrom(chrom);
        let mut out = Vec::new();
        for start in window_starts(rows, width) {
            let batch = source.next_batch(chrom, start, width).expect("window");
            if start >= rows {
                assert!(
                    batch.is_empty(),
                    "a window at or past the end must be empty, not {} rows",
                    batch.len()
                );
            }
            out.extend(shapes(&batch));
        }
        out
    }

    /// The property the whole design is for: window width is a memory knob, not a
    /// parameter of the answer. Widths 1, 2, 3 and 7 all fall differently across the
    /// fixture's three trees and its six sites.
    #[test]
    fn every_window_width_yields_the_identical_rows() {
        let handle = fixtures::three_tree_diploid_cohort();
        let source = source_over(&handle, "chr1");
        let whole = read_whole(&source, "chr1");
        assert_eq!(whole.len(), 6, "the fixture plans six rows");
        for width in [1, 2, 3, 7] {
            assert_eq!(
                read_in_windows(&source, "chr1", width),
                whole,
                "windows of {width} rows disagree with a single full batch"
            );
        }
    }

    /// Width invariance over every fixture shape, checked against the plan rather
    /// than against another read of the same source: the rows a window emits must be
    /// the plan's rows for that index range, so the positions a full pass produces
    /// are `plan.positions()` exactly, in order, whatever width they arrive in.
    ///
    /// The shapes that differ from the three-tree fixture are the ones this catches:
    /// a site whose ALTs must not be re-seeked between, two sites that round to one
    /// base pair, and a site whose nested mutations make a carrier's final state
    /// depend on being decoded from the right tree.
    #[test]
    fn a_windowed_read_reproduces_the_plans_rows_for_every_fixture_shape() {
        for (label, handle) in [
            ("multiallelic", fixtures::multiallelic_diploid_cohort()),
            ("colliding positions", fixtures::colliding_position_cohort()),
            (
                "nested mutations",
                fixtures::nested_mutation_diploid_cohort(),
            ),
        ] {
            let source = source_over(&handle, "chr1");
            let planned = source.plan("chr1").expect("chr1").positions().to_vec();
            let whole = read_whole(&source, "chr1");
            for width in [1, 2, 3, 7] {
                let read = read_in_windows(&source, "chr1", width);
                assert_eq!(
                    read.iter().map(|(_, pos, ..)| *pos).collect::<Vec<_>>(),
                    planned,
                    "{label} at width {width} did not reproduce the plan's positions"
                );
                assert_eq!(read, whole, "{label} at width {width} changed the rows");
            }
        }
    }

    /// The test that justifies stateless random access. A shuffled read exercises
    /// the case a forward-cursor implementation with any retained state gets wrong:
    /// a later window read before an earlier one.
    #[test]
    fn windows_read_out_of_order_yield_the_identical_rows() {
        let handle = fixtures::three_tree_diploid_cohort();
        let source = source_over(&handle, "chr1");
        let whole = read_whole(&source, "chr1");
        // A fixed permutation rather than an RNG: the point is to read window 4
        // before window 0, and a seeded shuffle would only obscure which order
        // failed.
        for order in [vec![2, 0, 1], vec![1, 2, 0], vec![2, 1, 0]] {
            let mut rows = vec![None; whole.len()];
            for window in order {
                let start = window * 2;
                let batch = source.next_batch("chr1", start, 2).expect("window");
                for (offset, row) in shapes(&batch).into_iter().enumerate() {
                    rows[start + offset] = Some(row);
                }
            }
            let read: Vec<RowShape> = rows
                .into_iter()
                .map(|r| r.expect("every row read"))
                .collect();
            assert_eq!(read, whole, "reading windows out of order changed the rows");
        }
    }

    /// The same again from a rayon pool, which is how the writer actually calls
    /// this. Also the only test that exercises `Sync` at run time rather than at
    /// compile time.
    #[test]
    fn windows_read_concurrently_yield_the_identical_rows() {
        let handle = fixtures::three_tree_diploid_cohort();
        let source = source_over(&handle, "chr1");
        let whole = read_whole(&source, "chr1");
        let mut concurrent: Vec<(usize, Vec<RowShape>)> = window_starts(whole.len(), 1)
            .into_par_iter()
            .map(|start| {
                let batch = source.next_batch("chr1", start, 1).expect("window");
                (start, shapes(&batch))
            })
            .collect();
        concurrent.sort_by_key(|(start, _)| *start);
        let read: Vec<RowShape> = concurrent.into_iter().flat_map(|(_, rows)| rows).collect();
        assert_eq!(read, whole, "concurrent windows changed the rows");
    }

    /// A pool wider than the budget must queue, not allocate. Sizing the slots from
    /// `rayon::current_num_threads()` made a source admitted for one reader hold one
    /// tskit tree per worker — `O(num_nodes)` each, against a ceiling that paid for
    /// one — and no assertion anywhere caught it, because the rows come back correct
    /// either way. The residency is therefore what is asserted, not the rows.
    ///
    /// Eight workers against a one-reader budget, on a pool this test builds rather
    /// than on whatever the runner's global pool happens to be, so the numbers are
    /// the same on a laptop and on a CI box with two cores.
    #[test]
    fn a_pool_wider_than_the_budget_holds_one_tree_per_budgeted_reader() {
        let handle = fixtures::three_tree_diploid_cohort();
        let source = source_over(&handle, "chr1");
        assert_eq!(source.budget().readers(), 1, "the budget under test");
        let whole = read_whole(&source, "chr1");
        source.clear_pool();

        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(8)
            .build()
            .expect("a pool of eight");
        let read: Vec<RowShape> = pool.install(|| {
            let mut windows: Vec<(usize, Vec<RowShape>)> = (0..whole.len())
                .into_par_iter()
                .map(|start| {
                    let batch = source.next_batch("chr1", start, 1).expect("window");
                    (start, shapes(&batch))
                })
                .collect();
            windows.sort_by_key(|(start, _)| *start);
            windows.into_iter().flat_map(|(_, rows)| rows).collect()
        });
        assert_eq!(read, whole, "queueing on one cursor changed the rows");
        assert_eq!(
            source.resident_cursors(),
            source.budget().readers(),
            "eight workers on a one-reader budget hold more trees than the ceiling admitted"
        );
    }

    /// The scale finding as a property rather than a benchmark: the window order the
    /// writer actually uses builds one tree for the whole chromosome and walks it,
    /// instead of paying an `O(num_nodes)` construction and a seek from null per
    /// window. Six single-row windows over three trees is the smallest shape in which
    /// the two are different numbers.
    #[test]
    fn ascending_windows_build_one_cursor_and_walk_it_forward() {
        let handle = fixtures::three_tree_diploid_cohort();
        let source = source_over(&handle, "chr1");
        let whole = read_whole(&source, "chr1");
        source.clear_pool();
        assert_eq!(
            read_in_windows(&source, "chr1", 1),
            whole,
            "reusing the cursor changed the rows"
        );
        assert_eq!(
            source.pooled_rebuilds(),
            Some(1),
            "six ascending windows must cost one tree construction, not six"
        );
    }

    /// The case ascending reads cannot exercise, and the one a pooled cursor could
    /// get wrong: a window whose first site sits *behind* the cursor. The rows have
    /// to be the same rows whichever way the file is read, which is what keeps window
    /// order a memory knob rather than a parameter of the answer.
    ///
    /// The rebuild count is the second half of the claim and the sharper one: `1`, for
    /// the cursor the first window opened. A backward target is walked with
    /// `tsk_tree_prev` rather than paid for with a fresh tree, so *no* window order
    /// over one chromosome costs more than a single tree construction. Reading this
    /// assertion as `3` would mean backward seeks had gone back to rebuilding.
    #[test]
    fn windows_read_in_descending_order_yield_the_identical_rows() {
        let handle = fixtures::three_tree_diploid_cohort();
        let source = source_over(&handle, "chr1");
        let whole = read_whole(&source, "chr1");
        source.clear_pool();
        let mut rows = vec![None; whole.len()];
        for start in (0..whole.len()).step_by(2).rev() {
            let batch = source.next_batch("chr1", start, 2).expect("window");
            for (offset, row) in shapes(&batch).into_iter().enumerate() {
                rows[start + offset] = Some(row);
            }
        }
        let read: Vec<RowShape> = rows
            .into_iter()
            .map(|r| r.expect("every row read"))
            .collect();
        assert_eq!(
            read, whole,
            "reading windows in descending order changed the rows"
        );
        assert_eq!(
            source.pooled_rebuilds(),
            Some(1),
            "a backward target is walked, so descending reads build one tree in total"
        );
    }

    /// The leak this source's lifetime exists to close. A pool in a `thread_local!`
    /// needs a `'static` tree sequence, which means leaking one per constructed
    /// source — gigabytes that nothing appears to be holding and that no amount of
    /// dropping recovers. Borrowing the handle instead makes the caller's `Arc` the
    /// only owner, so the ARG goes away when the source does.
    #[test]
    fn dropping_a_source_frees_the_tree_sequence_it_read() {
        let handle = Arc::new(fixtures::three_tree_diploid_cohort());
        let weak = Arc::downgrade(&handle);
        {
            let source = source_over(&handle, "chr1");
            // Read from a rayon pool, so the slots the cursors live in are actually
            // populated: an empty pool would release the sequence whatever held it,
            // and the assertion below would prove nothing.
            let rows = source.get_variants_per_chrom("chr1");
            let read: usize = (0..rows)
                .into_par_iter()
                .map(|start| source.next_batch("chr1", start, 1).expect("window").len())
                .sum();
            assert_eq!(read, rows, "every row read before the source is dropped");
            assert!(
                source.pooled_rebuilds().is_some(),
                "no slot holds a cursor, so this would pass even with the leak"
            );
        }
        drop(handle);
        assert!(
            weak.upgrade().is_none(),
            "the tree sequence outlived the source that read it"
        );
    }

    /// The long-lived-process case the finding is about: a driver that ingests one
    /// chromosome per source, in one process, must not accumulate one resident ARG
    /// per source. Two in sequence is the smallest shape in which a per-source leak
    /// is visible at all.
    #[test]
    fn sources_built_in_sequence_each_free_their_own_tree_sequence() {
        let mut weaks = Vec::new();
        for handle in [
            fixtures::three_tree_diploid_cohort(),
            fixtures::multiallelic_diploid_cohort(),
        ] {
            let handle = Arc::new(handle);
            weaks.push(Arc::downgrade(&handle));
            let source = source_over(&handle, "chr1");
            read_whole(&source, "chr1");
        }
        for (index, weak) in weaks.iter().enumerate() {
            assert!(
                weak.upgrade().is_none(),
                "tree sequence {index} was still resident after its source was dropped"
            );
        }
    }

    /// Two chromosomes of one source, which is the case a whole-genome
    /// run reaches: `chr2`'s rows live at coordinates `chr1`'s cursor has already
    /// walked past, so a cursor reused across the two would seek backward on every
    /// alternation — and a cursor that did not notice would decode `chr2` from
    /// `chr1`'s trees.
    #[test]
    fn interleaved_reads_of_two_chromosomes_do_not_share_a_cursor() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::new(vec![
            ChromInterval::new("chr1", 0.0, 150.0),
            ChromInterval::new("chr2", 150.0, 300.0),
        ])
        .expect("two canonical labels covering the sequence");
        let plans = ChromPlan::build_all(&handle, &spec, &PlanPolicy::default()).expect("plans");
        let individuals = plans[0].sample_columns().num_individuals();
        let isolation = isolation_of(&handle, &plans[0]);
        let source = TreesGenotypeSource::new(
            &handle,
            plans.into_iter().map(Arc::new).collect(),
            isolation,
            generous_budget(&handle, individuals),
        )
        .expect("one cohort, two chromosomes");

        let chr1 = read_whole(&source, "chr1");
        let chr2 = read_whole(&source, "chr2");
        source.clear_pool();
        let mut got1 = Vec::new();
        let mut got2 = Vec::new();
        for start in 0..3 {
            got1.extend(shapes(&source.next_batch("chr1", start, 1).expect("chr1")));
            got2.extend(shapes(&source.next_batch("chr2", start, 1).expect("chr2")));
        }
        assert_eq!(got1, chr1, "chr1 read alternately with chr2");
        assert_eq!(got2, chr2, "chr2 read alternately with chr1");
    }

    /// A window boundary inside a multiallelic site. The fixture's three ALTs at bp
    /// 20 share a site row, a position and a tree, so a decoder that keys its cursor
    /// on the position, or that assumes a window begins at a site, splits them
    /// wrongly.
    #[test]
    fn a_window_boundary_inside_a_multiallelic_site_is_correct_on_both_sides() {
        let handle = fixtures::multiallelic_diploid_cohort();
        let source = source_over(&handle, "chr1");
        let whole = read_whole(&source, "chr1");
        assert_eq!(
            whole
                .iter()
                .map(|(_, pos, r, a, ..)| (*pos, r.as_str(), a.as_str()))
                .collect::<Vec<_>>(),
            vec![
                (20, "A", "C"),
                (20, "A", "G"),
                (20, "A", "T"),
                (60, "C", "T")
            ],
            "the fixture's documented split"
        );

        let left = source.next_batch("chr1", 0, 2).expect("left of the split");
        let right = source.next_batch("chr1", 2, 2).expect("right of the split");
        assert_eq!(shapes(&left), whole[..2], "the first two ALTs of the site");
        assert_eq!(
            shapes(&right),
            whole[2..],
            "the third ALT, then the next site"
        );
        // A single-row window puts a boundary on both sides of every ALT.
        assert_eq!(read_in_windows(&source, "chr1", 1), whole);
    }

    /// The three meanings of a row count, kept apart. Only the first two produce an
    /// empty batch, and a short final window is neither.
    #[test]
    fn only_a_zero_width_or_past_the_end_window_is_empty() {
        let handle = fixtures::three_tree_diploid_cohort();
        let source = source_over(&handle, "chr1");
        let rows = source.get_variants_per_chrom("chr1");
        assert_eq!(rows, 6);

        assert!(
            source
                .next_batch("chr1", 0, 0)
                .expect("zero width")
                .is_empty(),
            "a zero-row window has nothing to return"
        );
        assert!(
            source
                .next_batch("chr1", rows, 4)
                .expect("at the end")
                .is_empty(),
            "a window starting exactly at the row count is past the end"
        );
        assert!(
            source
                .next_batch("chr1", rows + 100, 4)
                .expect("beyond the end")
                .is_empty(),
            "a window starting beyond the row count is past the end"
        );
        assert_eq!(
            source.next_batch("chr1", 4, 4).expect("short final").len(),
            2,
            "a short final window is fewer rows, not an empty batch"
        );
    }

    /// The failure that must never be an empty batch. The plan's later rows sit at
    /// coordinates 110 through 250, which do not exist in a 100-long tree sequence,
    /// so seeking them fails — and the batch has to fail with it rather than come
    /// back short and let the writer commit four rows as the whole chromosome.
    #[test]
    fn a_plan_from_another_tree_sequence_errs_rather_than_returning_an_empty_batch() {
        let planned = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", planned.sequence_length()).expect("canonical");
        let plan = Arc::new(
            ChromPlan::build(&planned, &spec, "chr1", &PlanPolicy::default()).expect("plans"),
        );
        let individuals = plan.sample_columns().num_individuals();
        // A different, shorter tree sequence under the same plan.
        let shorter = fixtures::multiallelic_diploid_cohort();
        let isolation = isolation_of(&planned, &plan);
        let source = TreesGenotypeSource::new(
            &shorter,
            vec![Arc::clone(&plan)],
            isolation,
            generous_budget(&shorter, individuals),
        )
        .expect("the plan set itself is consistent");

        let whole = source.next_batch("chr1", 0, plan.row_count());
        assert!(
            whole.is_err(),
            "a plan whose coordinates are outside the tree sequence must fail, not truncate"
        );
        let tail = source.next_batch("chr1", 4, 2);
        assert!(
            tail.is_err(),
            "the window containing only unreachable coordinates must fail too"
        );
    }

    /// An unknown chromosome is a question this source cannot answer, and answering
    /// it with an empty batch would report the chromosome as fully written.
    #[test]
    fn an_unknown_chromosome_is_an_error_not_an_empty_batch() {
        let handle = fixtures::three_tree_diploid_cohort();
        let source = source_over(&handle, "chr1");
        assert!(source.next_batch("chr2", 0, 4).is_err());
        assert_eq!(
            source.get_variants_per_chrom("chr2"),
            0,
            "the trait cannot report an error here, so a chromosome this source does not \
             carry has no variants"
        );
    }

    /// Each chromosome's rows are its own. `chr2` starts at coordinate 150, so its
    /// positions restart from its own interval — the bug this asserts against is a
    /// decoder or planner that used the raw tree-sequence coordinate and gave `chr2`
    /// positions 150, 210 and 250.
    #[test]
    fn two_chromosomes_from_one_tree_sequence_do_not_leak_rows() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::new(vec![
            ChromInterval::new("chr1", 0.0, 150.0),
            ChromInterval::new("chr2", 150.0, 300.0),
        ])
        .expect("two canonical labels covering the sequence");
        let plans = ChromPlan::build_all(&handle, &spec, &PlanPolicy::default()).expect("plans");
        let individuals = plans[0].sample_columns().num_individuals();
        let isolation = isolation_of(&handle, &plans[0]);
        let source = TreesGenotypeSource::new(
            &handle,
            plans.into_iter().map(Arc::new).collect(),
            isolation,
            generous_budget(&handle, individuals),
        )
        .expect("one cohort, two chromosomes");

        assert_eq!(source.get_chromosomes(), vec!["chr1", "chr2"]);
        assert_eq!(source.get_variants_per_chrom("chr1"), 3);
        assert_eq!(source.get_variants_per_chrom("chr2"), 3);

        let chr1 = read_whole(&source, "chr1");
        let chr2 = read_whole(&source, "chr2");
        assert_eq!(
            chr1.iter().map(|(_, pos, ..)| *pos).collect::<Vec<_>>(),
            vec![10, 50, 110],
            "chr1 keeps the coordinates it shares with the tree sequence"
        );
        assert_eq!(
            chr2.iter().map(|(_, pos, ..)| *pos).collect::<Vec<_>>(),
            // Coordinate 150 is chr2's own base pair 1, not 150.
            vec![1, 60, 100],
            "chr2's positions are local to chr2"
        );
        for (id, ..) in &chr1 {
            assert!(id.starts_with("chr1:"), "chr1 row labelled {id}");
        }
        for (id, ..) in &chr2 {
            assert!(id.starts_with("chr2:"), "chr2 row labelled {id}");
        }
        // Windowing one chromosome must not reach into the other's rows.
        assert_eq!(read_in_windows(&source, "chr1", 2), chr1);
        assert_eq!(read_in_windows(&source, "chr2", 2), chr2);
    }

    /// The budget bounds memory by sizing the writer's windows, so a window wider
    /// than it allows means the writer was configured from somewhere else. The
    /// writer's window starts are a fixed grid, so shortening the batch here would
    /// drop the rest of the window silently — the failure has to be loud.
    #[test]
    fn a_window_wider_than_the_budget_is_an_error_not_a_short_batch() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", handle.sequence_length()).expect("canonical");
        let plan = ChromPlan::build(&handle, &spec, "chr1", &PlanPolicy::default()).expect("plans");
        // The smallest ceiling that affords a single row per batch. Smaller is not a
        // one-row budget any more but a refusal, which `BatchBudget`'s own tests own.
        let cost = RowCostModel::new(4, 1);
        let footprint = TreeSeqFootprint::of(&handle);
        let budget = BatchBudget::new(
            cost,
            footprint,
            footprint.bytes() + cost.resident_bytes_per_reader() + cost.bytes_per_row(),
            1,
        )
        .expect("exactly one row is affordable");
        assert_eq!(budget.max_rows().get(), 1);
        let isolation = isolation_of(&handle, &plan);
        let source = TreesGenotypeSource::new(&handle, vec![Arc::new(plan)], isolation, budget)
            .expect("one plan");

        assert_eq!(
            source.rows_per_batch(),
            1,
            "the figure rows_per_batch takes"
        );
        assert_eq!(
            source
                .next_batch("chr1", 0, 1)
                .expect("a budgeted window")
                .len(),
            1
        );
        assert!(
            source.next_batch("chr1", 0, 4).is_err(),
            "a window four times the budget must fail rather than come back with one row"
        );
        assert!(
            source
                .next_batch("chr1", 0, 0)
                .expect("still empty")
                .is_empty(),
            "a zero-width window is still the one empty answer"
        );
    }

    /// The sample order the bitmaps are indexed against must come from the same
    /// column map the decoder used, or `metadata.json` names the wrong samples.
    #[test]
    fn sample_ids_come_from_the_plans_own_column_map() {
        let handle = fixtures::three_tree_diploid_cohort();
        let source = source_over(&handle, "chr1");
        let expected = source
            .plan("chr1")
            .expect("chr1")
            .sample_columns()
            .sample_ids()
            .to_vec();
        assert_eq!(source.get_sample_ids(), expected);
        assert_eq!(source.get_sample_ids().len(), fixtures::COHORT_INDIVIDUALS);
    }

    /// A source with no chromosomes reports no variants, which the writer commits
    /// as an empty dataset with exit code 0 — the same silent success an empty batch
    /// produces, so it is rejected at construction.
    #[test]
    fn a_source_with_no_plans_is_rejected() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", handle.sequence_length()).expect("canonical");
        let plan = ChromPlan::build(&handle, &spec, "chr1", &PlanPolicy::default()).expect("plans");
        let err = TreesGenotypeSource::new(
            &handle,
            Vec::new(),
            isolation_of(&handle, &plan),
            generous_budget(&handle, 4),
        )
        .expect_err("no plans");
        assert!(err.to_string().contains("no chromosome plans"), "{err}");
    }

    /// One source reports one sample order. Two plans over different cohorts would
    /// make every bitmap on one of them index the wrong individuals, which nothing
    /// downstream could detect.
    #[test]
    fn plans_over_different_cohorts_are_rejected() {
        let four = fixtures::three_tree_diploid_cohort();
        let three = fixtures::multiallelic_diploid_cohort();
        let chr1 = ChromPlan::build(
            &four,
            &ChromSpec::single("chr1", four.sequence_length()).expect("canonical"),
            "chr1",
            &PlanPolicy::default(),
        )
        .expect("plans");
        let chr2 = ChromPlan::build(
            &three,
            &ChromSpec::single("chr2", three.sequence_length()).expect("canonical"),
            "chr2",
            &PlanPolicy::default(),
        )
        .expect("plans");
        let isolation = isolation_of(&four, &chr1);
        let err = TreesGenotypeSource::new(
            &four,
            vec![Arc::new(chr1), Arc::new(chr2)],
            isolation,
            generous_budget(&four, 4),
        )
        .expect_err("two cohorts");
        assert!(err.to_string().contains("different cohorts"), "{err}");
    }

    /// Two plans for one chromosome would put two ordinal ranges behind one name,
    /// and only the first would ever be read.
    #[test]
    fn two_plans_for_one_chromosome_are_rejected() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", handle.sequence_length()).expect("canonical");
        let policy = PlanPolicy::default();
        let first = Arc::new(ChromPlan::build(&handle, &spec, "chr1", &policy).expect("plans"));
        let second = Arc::new(ChromPlan::build(&handle, &spec, "chr1", &policy).expect("plans"));
        let isolation = isolation_of(&handle, &first);
        let err = TreesGenotypeSource::new(
            &handle,
            vec![first, second],
            isolation,
            generous_budget(&handle, 4),
        )
        .expect_err("duplicate chromosome");
        assert!(err.to_string().contains("two plans"), "{err}");
    }

    /// Isolation is memoised on the tree, and a window may begin anywhere, so the
    /// memo has to be invalidated by the cursor's motion rather than by a window
    /// boundary. The fixture's breakpoint at coordinate 100 sits between its two
    /// rows: a memo that outlived its tree would report the second row's uncalled
    /// individual on the first row, or the first row's empty set on the second.
    #[test]
    fn a_window_that_crosses_a_breakpoint_re_resolves_the_uncalled_columns() {
        let handle = fixtures::partial_ancestry_cohort();
        let source = source_over(&handle, "chr1");
        let whole = read_whole(&source, "chr1");
        assert_eq!(
            whole
                .iter()
                .map(|(_, pos, .., missings)| (*pos, missings.clone()))
                .collect::<Vec<_>>(),
            vec![(10, vec![]), (150, vec![1])],
            "n3 loses its parent at coordinate 100, so only the later row is uncalled"
        );
        for width in [1, 2, 7] {
            assert_eq!(
                read_in_windows(&source, "chr1", width),
                whole,
                "windows of {width} row(s) disagree about which columns are uncalled"
            );
        }
        // And in the other direction, which is where a memo keyed on anything but
        // the tree would survive across the breakpoint.
        let later = source.next_batch("chr1", 1, 1).expect("the second row");
        let earlier = source.next_batch("chr1", 0, 1).expect("the first row");
        assert_eq!(shapes(&later), whole[1..]);
        assert_eq!(shapes(&earlier), whole[..1]);
    }

    /// An individual with no ancestry anywhere is uncalled on every row of every
    /// window, which is the property a reader that only unions carriers gets wrong
    /// in the hom-ref direction.
    #[test]
    fn an_isolated_individual_is_uncalled_in_every_window() {
        let handle = fixtures::isolated_individual_cohort();
        let source = source_over(&handle, "chr1");
        let whole = read_whole(&source, "chr1");
        for (id, .., missings) in &whole {
            assert_eq!(
                missings,
                &vec![fixtures::ISOLATED_COLUMN],
                "row {id} does not report the isolated individual"
            );
        }
        for width in [1, 3] {
            assert_eq!(read_in_windows(&source, "chr1", width), whole);
        }
    }

    /// The neutral budget must derive its cohort size from the plans rather than
    /// defaulting to one individual, since the whole figure scales with it.
    #[test]
    fn the_neutral_budget_is_sized_from_the_plans_cohort() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", handle.sequence_length()).expect("canonical");
        let plan = ChromPlan::build(&handle, &spec, "chr1", &PlanPolicy::default()).expect("plans");
        let isolation = isolation_of(&handle, &plan);
        let source =
            TreesGenotypeSource::with_neutral_budget(&handle, vec![Arc::new(plan)], isolation, 4)
                .expect("one plan");
        assert_eq!(
            source.budget().cost().individuals(),
            fixtures::COHORT_INDIVIDUALS
        );
        assert_eq!(source.budget().readers(), 4);
        assert_eq!(
            source.budget().cost().tree_nodes(),
            source.handle().num_nodes(),
            "the resident cursor is sized from the node table, not from the cohort's floor"
        );
        assert_eq!(
            source.budget().footprint().edges(),
            source.handle().num_edges(),
            "the tree sequence is priced from the edge table it actually has"
        );
        assert_eq!(source.rows_per_batch(), source.budget().max_rows().get());
    }
}
