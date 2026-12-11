//! Bounding how much a single batch may hold in memory.
//!
//! # Why a batch size cannot simply be a site count
//!
//! The writer asks a source for `count` rows at a time, and the natural knob a
//! caller reaches for is "50 000 sites per batch" — the figure the issue itself
//! suggests. That knob is in the wrong units. A row's cost is not a site, it is
//! three roaring bitmaps over the cohort, and at 500k diploid samples a single
//! common variant's bitmaps are tens of kilobytes. Worse, the multiplier is not
//! one: `write_chrom_partitions_with_mappings_with_storage` reads windows
//! concurrently from a rayon pool, so what has to fit in RAM is
//!
//! ```text
//! concurrent readers x rows per batch x bytes per row
//! ```
//!
//! and only the middle term is under a caller's control. A fixed site count is
//! therefore a memory limit that varies by two orders of magnitude with the
//! cohort — fine on a 1000-sample fixture, an OOM at biobank scale. [`BatchBudget`]
//! inverts the relation: the caller states a ceiling and how many readers will run,
//! and the budget states how many rows fit.
//!
//! # Why a per-reader term sits alongside the per-row one
//!
//! A batch is not all a reader holds. Each one also keeps a pooled
//! [`TreeCursor`](crate::trees::TreeCursor) — see [`crate::trees::cursor`] for why
//! it is pooled — and tskit sizes a tree's arrays by the node table, which at
//! cohort scale is millions of entries several arrays over. Such an allocation is
//! transient: a cursor is built and dropped inside one window, so it belongs
//! to no ceiling in particular. Pooling made it *resident* for the whole write, one
//! per reader, which is precisely why it now belongs in the model. Leaving it out
//! would make the stated ceiling smaller than the run's true floor at exactly the
//! cohort sizes the ceiling exists for.
//!
//! # Why the tree sequence is a flat term and not a share of one
//!
//! Neither of those terms is the largest. Before a reader exists the `.trees` file
//! has been loaded, and what tskit holds for it — five tables plus the arrays a
//! `tsk_treeseq_t` derives from them — scales with the **edge table**, which is
//! unrelated to the cohort and unbounded in it. [`TreeSeqFootprint`] prices it.
//! Two measured ingests differing in nothing but their edge count peaked at 1.25
//! and 3.96 GiB while every modelled figure stayed byte-identical; the runs are in
//! `crates/empiroar-simulation/examples/README.md`.
//!
//! It is charged **once for the run**, not once per reader, and it is taken off the
//! ceiling before the division rather than out of a reader's share. Unlike a batch
//! it cannot be made smaller by reading fewer rows at a time, and carving an
//! irreducible cost out of a divisible share is the trap named above for cursors:
//! the budget would floor the batch instead of reporting that the machine is too
//! small for the file. So the relation the budget solves is
//!
//! ```text
//! tree sequence + readers x (resident cursor + rows per batch x bytes per row)
//! ```
//!
//! and only `rows per batch` is still the unknown.
//!
//! # Why a derived floor is not what a ceiling is charged
//!
//! Every constant here is read off a struct layout rather than fitted to a run,
//! which makes each of them a *floor*: what the fields occupy, not what the
//! allocator spent. For most terms that is the conservative direction, since the
//! batch term is over-counted several times over anyway. For the edge table it is
//! the dangerous one, and the reason is the refusal below — [`BatchBudget::new`]
//! subtracts the footprint from a stated ceiling and then names the remainder as
//! the smallest ceiling that works, so an operator who sizes a container from that
//! message sizes it from a figure the process is known to exceed. A number that
//! *admits* a run has to miss in the opposite direction from a number that
//! describes a layout. So the edge term — the only one measured in isolation, and
//! the one that decides the sum — is charged at
//! [`TREE_SEQ_CHARGED_BYTES_PER_EDGE_ROW`] and reported beside its derived floor,
//! and the two constructors charge the same figure so that the default's ceiling
//! is one `new` would still admit.
//!
//! # Why the clamp cannot return zero
//!
//! [`GenotypeBatchSource::next_batch`] gives three distinct meanings to a returned
//! row count: `count` rows means the window was read, *fewer* means rows were
//! legitimately dropped, and **zero means the window starts past the end of the
//! chromosome** — at which point the writer stops and commits what it has. So a
//! source that clamped a one-row window down to zero rows would not produce a
//! smaller batch, it would truncate the dataset and exit 0. That is why
//! [`BatchBudget::clamp`] hands back a [`NonZeroUsize`] and reserves `None` for the
//! one input that genuinely asks for nothing: the type makes the truncating case
//! unrepresentable rather than documenting it as a rule to remember.
//!
//! # Why an unaffordable ceiling is an error and not a small batch
//!
//! The row count being non-zero is settled at construction rather than rescued at
//! use: [`BatchBudget::new`] refuses a ceiling that cannot pay for the tree
//! sequence, its readers' resident cursors and one row each. Flooring at one row
//! instead looks like the conservative choice and is the dangerous one — at biobank
//! node counts the cursors alone outsize a plausible-looking ceiling, and the run
//! that follows writes one row per parquet row group and exits 0. That is
//! pathological I/O wearing the costume of a success, and no log line is a
//! substitute for refusing before a file is opened. With the refusal there is one
//! code path and no floor.
//!
//! The footprint gets a refusal of its own rather than sharing that one, because it
//! is a different problem with a different remedy: a billion-edge chromosome is 50
//! GB resident whatever the batch size, so the answer is a bigger machine or a
//! simplified tree sequence, not a smaller window. Stating it at startup is the
//! whole value — the alternative is an OOM kill an hour into a run, with the
//! largest allocation already made by `TreeSeqHandle::load` before any budget was
//! consulted.
//!
//! [`GenotypeBatchSource::next_batch`]: empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource::next_batch

use std::fmt;
use std::mem;
use std::num::NonZeroUsize;

use empiroar_genotype_io::parquet_utils::OrientedVariantRow;

use crate::error::{Result, TreesError};
use crate::plan::ploidy::PLOIDY;
use crate::trees::handle::TreeSeqHandle;

/// Default allowance for one chromosome's concurrent batches, in bytes.
///
/// 2 GiB, which is a budget rather than a measurement: it is the share of a
/// worker machine this crate is willing to spend on batches in flight, leaving the
/// plan (about 20 bytes a row, see [`crate::plan::chrom_plan`]) and the parquet
/// writer's own row-group buffers outside it.
///
/// This constant is the batch allowance only. The default ceiling is not: the
/// readers' pooled cursors and the loaded tree sequence ([`TreeSeqFootprint`])
/// are floors no batch size can lower, so [`BatchBudget::with_default_ceiling`]
/// adds them on top of this figure rather than subtracting them from it. That is
/// what makes the
/// default *usable* rather than merely generous: a cursor costs about 40 bytes a
/// node, so at eight readers and a fixed 2 GiB total, a node table over roughly 6.6 M
/// nodes leaves a reader's share unable to afford a single row — and a share that
/// cannot afford a row is a state [`BatchBudget::new`] refuses. Carving the cursors
/// out of the constant would therefore make a caller who named no ceiling at all be
/// told its run is unaffordable, at exactly the cohort sizes this crate targets.
/// Adding them makes the node table move the total rather than eat the batch, and is
/// why `with_default_ceiling` can be infallible. A caller who knows the machine
/// should say so; nothing here reads the system's memory, because a container's
/// limit and the host's total are routinely different numbers and guessing wrong
/// in the optimistic direction is what produces an OOM kill instead of a slow run.
pub const DEFAULT_MEMORY_CEILING_BYTES: usize = 2 << 30;

/// Elements one roaring container spans.
const CONTAINER_SPAN: usize = 1 << 16;

/// Bytes an array container spends per member: the `u16` low half of the value.
const BYTES_PER_ARRAY_ELEMENT: usize = 2;

/// Bytes a bitset container spends regardless of cardinality. croaring converts an
/// array container to a bitset once it passes 4096 members, which is what makes the
/// per-row cost saturate rather than grow linearly with the carrier count.
const BITSET_CONTAINER_BYTES: usize = CONTAINER_SPAN / 8;

/// Per-container bookkeeping: the container struct plus its slot in the bitmap's
/// key, typecode and pointer arrays. Rounded up generously — it is paid a handful
/// of times per row, so precision here buys nothing and under-counting costs an
/// OOM.
const CONTAINER_OVERHEAD_BYTES: usize = 32;

/// A `roaring_bitmap_t` and its empty `roaring_array_t`.
const BITMAP_BYTES: usize = 64;

/// Bitmaps per row: `hets`, `encoded_homs`, `missings`.
const BITMAPS_PER_ROW: usize = 3;

/// Heap held by a row's label strings — `chrom`, `genetic_entity_id`, `ref`, `alt`.
/// The id dominates (`chr22:123456789:A:T`), and short-string allocations round up
/// to the allocator's granularity, so this is the size class rather than the sum of
/// the lengths.
const LABEL_BYTES: usize = 64;

/// Bytes tskit's per-tree arrays spend on one node slot.
///
/// Counted off `tsk_tree_init` rather than estimated, because at cohort scale this
/// is the term that decides the budget: the quintuply linked tree and its edge map
/// — `parent`, `left_child`, `right_child`, `left_sib`, `right_sib`, `edge` — are
/// six `tsk_id_t` (`i32`) per slot, `num_children` is a `tsk_size_t` (`u64`), and
/// `SAMPLE_LISTS` adds `left_sample` and `right_sample`, two more `i32`.
/// `NO_SAMPLE_COUNTS` is what keeps `num_samples` and `num_tracked_samples` out of
/// this sum; both flags are set in one place, [`crate::trees::cursor`].
const CURSOR_BYTES_PER_NODE_SLOT: usize = 6 * 4 + 8 + 2 * 4;

/// Bytes the sample-list chain spends per sample node: `next_sample`, one
/// `tsk_id_t`.
const CURSOR_BYTES_PER_SAMPLE_NODE: usize = 4;

/// The `tsk_tree_t` and the wrapper around it, as a size class rather than a
/// `size_of`: a few hundred bytes against arrays measured in tens of megabytes, and
/// naming a tskit type here would put a second module in the crate that knows about
/// tskit. See [`crate::trees`].
const CURSOR_STRUCT_BYTES: usize = 512;

/// Bytes a one-base allele state costs in a table's packed state column.
///
/// The five constants below price each table's *offset* column exactly, because it
/// is a fixed-width array; the state itself is a variable-length slice into a
/// packed `char` column and can only be charged per row as a size class. One base
/// is what a SNP's ancestral and derived states are, and it is a byte against a
/// hundred — an indel-heavy sequence under-runs this term and nothing else, which
/// is why it is stated rather than folded silently into the sums.
const TREE_SEQ_STATE_BYTES: usize = 1;

/// Bytes the loaded tree sequence spends per edge-table row.
///
/// Counted off the vendored tskit 0.16.3 headers for the same reason
/// [`CURSOR_BYTES_PER_NODE_SLOT`] is, and it is the term that decides the whole
/// footprint: an ARG's edge table is the only one of the five with no bound in the
/// cohort or the variant count. `tsk_edge_table_t` in `tables.h` gives `left` and
/// `right` as `double`, `parent` and `child` as `tsk_id_t` (`i32`, since
/// `_TSK_BIG_TABLES` is not set) and `metadata_offset` as `tsk_size_t` (`u64`);
/// `tsk_table_collection_t.indexes` adds `edge_insertion_order` and
/// `edge_removal_order`, one `tsk_id_t` each, which a tree sequence must have built
/// to be valid at all. Forty bytes, against 41.1, 47.4 and 49.1 measured on three
/// independent runs — below all three, because a derived floor that is stated
/// honestly is worth more than a fitted constant that tracks one machine.
const TREE_SEQ_BYTES_PER_EDGE_ROW: usize = 8 + 8 + 4 + 4 + 8 + 2 * 4;

/// Bytes an edge-table row is *charged* at, as opposed to derived at.
///
/// [`TREE_SEQ_BYTES_PER_EDGE_ROW`] is a floor, and a floor is the wrong figure to
/// admit a run against. [`BatchBudget::new`] subtracts the footprint from a stated
/// ceiling and then names the remainder as the smallest ceiling that would work —
/// so charging the floor means a container limit set from that message is set from
/// a number the process is known to exceed, and the run is OOM-killed having been
/// admitted on paper. An under-count is the safe direction for a figure that
/// describes a layout and the dangerous one for a figure that decides admission.
///
/// Fifty is the largest of the three measurements rounded up. Each isolates this
/// term rather than fitting the whole model to it: two runs of the 8-thread pair
/// and one of the 14-thread rows in `crates/empiroar-simulation/examples/README.md`
/// differ in nothing but their edge count, so the measured peak divided by the
/// edge difference is the edge table and its allocator slack alone — 41.1, 47.4 and
/// 49.1 bytes per edge. What the extra ten bytes over the derived floor buy is not
/// a better model of `tsk_edge_table_t`, which is exact; it is the growth-doubling
/// slack and page rounding a real allocation costs on top of a layout, which no
/// header can state.
const TREE_SEQ_CHARGED_BYTES_PER_EDGE_ROW: usize = 50;

/// Bytes the loaded tree sequence spends per node-table row.
///
/// `tsk_node_table_t`: `flags` (`tsk_flags_t`, `u32`), `time` (`double`),
/// `population` and `individual` (`tsk_id_t`), `metadata_offset` (`tsk_size_t`).
/// `tsk_treeseq_init_nodes` adds `sample_index_map`, one `tsk_id_t` per node.
/// Distinct from [`CURSOR_BYTES_PER_NODE_SLOT`], which is per node *per reader*:
/// this is the table, that is the tree walking it.
const TREE_SEQ_BYTES_PER_NODE_ROW: usize = 4 + 8 + 4 + 4 + 8 + 4;

/// Bytes the loaded tree sequence spends per site-table row.
///
/// `tsk_site_table_t` contributes `position` (`double`), `ancestral_state_offset`
/// and `metadata_offset` (`tsk_size_t`), plus the state bytes. The larger half is
/// derived: `tsk_treeseq_init_sites` materialises a whole `tsk_site_t` per site in
/// `tree_sites_mem` — `id` and its padding, `position`, and three
/// pointer-plus-length pairs, 64 bytes — and keys `site_mutations` and
/// `site_mutations_length` off the site table as well. At 100M sites that derived
/// half alone is 8 GB, which is why the site table is priced rather than waved
/// through as small beside the edges.
const TREE_SEQ_BYTES_PER_SITE_ROW: usize =
    8 + 8 + 8 + TREE_SEQ_STATE_BYTES + (8 + 8 + 3 * (8 + 8)) + 8 + 8;

/// Bytes the loaded tree sequence spends per mutation-table row.
///
/// `tsk_mutation_table_t`: `node`, `site` and `parent` (`tsk_id_t`), `time`
/// (`double`), `derived_state_offset` and `metadata_offset` (`tsk_size_t`), plus
/// the state bytes. `tsk_treeseq_init_sites` again dominates, materialising a
/// `tsk_mutation_t` per mutation in `site_mutations_mem`: four `tsk_id_t` fields,
/// `time`, three pointer-plus-length pairs and `edge` with its padding, 80 bytes.
const TREE_SEQ_BYTES_PER_MUTATION_ROW: usize =
    4 + 4 + 4 + 8 + 8 + 8 + TREE_SEQ_STATE_BYTES + (4 * 4 + 8 + 3 * (8 + 8) + 8);

/// Bytes the loaded tree sequence spends per individual-table row.
///
/// `tsk_individual_table_t`: `flags` (`tsk_flags_t`) and the `location_offset`,
/// `parents_offset` and `metadata_offset` columns (`tsk_size_t`).
/// `tsk_treeseq_init_individuals` adds `individual_nodes` (a pointer) and
/// `individual_nodes_length` (a `tsk_size_t`) per individual, and
/// `individual_nodes_mem` per node that names one — sized by tskit at
/// `sizeof(tsk_node_t)` rather than `sizeof(tsk_id_t)`, 40 bytes, which is
/// over-allocation on tskit's part and is charged here because it is what the
/// process holds. That last term plus the `samples` array's `tsk_id_t` are keyed on
/// sample nodes, so they enter at [`PLOIDY`] per individual — the one place this
/// module relies on the crate's diploid invariant rather than on a header.
const TREE_SEQ_BYTES_PER_INDIVIDUAL_ROW: usize = 4 + 3 * 8 + 8 + 8 + PLOIDY * (40 + 4);

/// How many copies of a batch are live at once.
///
/// `ParquetSerializingSource::generate_batch` builds an Arrow `RecordBatch` from
/// the `GenotypeBatch` while the batch is still alive, so the serialised bytes and
/// the bitmaps they came from coexist for the duration of the conversion. Costing a
/// row once would understate the peak by exactly the factor that matters.
const LIVE_COPIES: usize = 2;

/// Euler–Mascheroni constant, for the harmonic-number approximation below.
const EULER_MASCHERONI: f64 = 0.577_215_664_901_532_9;

/// What one decoded row costs in memory, derived rather than declared.
///
/// # The estimate
///
/// A row is an [`OrientedVariantRow`]: four label strings and three roaring
/// bitmaps whose combined membership is the row's carriers. So
///
/// ```text
/// bytes per row = LIVE_COPIES x (row struct + labels + 3 bitmap headers + containers)
/// containers    = min(1 + individuals / 65536, carriers) x overhead
///                 + min(2 bytes x carriers, 8192 bytes x containers)
/// ```
///
/// The inner `min` is the part worth stating: a roaring bitmap over `individuals`
/// columns cannot exceed one bitset container per 65 536 columns whatever its
/// cardinality, so a common variant costs `individuals / 8` bytes and not `2 x
/// carriers`. Modelling only the sparse arm would price a 500k-sample common
/// variant at 1 MB instead of 64 KB and shrink every batch by 16x for nothing.
///
/// # Where the carrier count comes from
///
/// [`RowCostModel::neutral_coalescent`] derives it from the cohort size alone,
/// which is the only figure available before a single genotype has been decoded.
/// Under the standard neutral site-frequency spectrum the number of sites with
/// derived allele count `i` is proportional to `1 / i`, so the *mean* derived count
/// over segregating sites is
///
/// ```text
/// (n - 1) / H(n - 1)   ~= n / (ln n + gamma),  n = haplotypes = 2 x individuals
/// ```
///
/// At 500k diploids that is about 69 500 haplotypes per site — not the singleton a
/// "rare-variant dominated cohort" suggests, because the mean of a `1/i` spectrum
/// is dominated by its tail while its median sits near `sqrt(n)`. Budgeting on the
/// median would be budgeting for half the rows and being killed by the other half,
/// so the mean is the right statistic even though it looks pessimistic next to a
/// singleton-heavy variant list.
///
/// A caller with a measured distribution, or one who deliberately simulated common
/// variation, passes it through [`RowCostModel::new`] instead.
///
/// # The reader's resident cost
///
/// [`RowCostModel::resident_bytes_per_reader`] is the second term, and it scales with
/// the node table rather than with the cohort: one pooled tree cursor per reader,
/// held for the whole write. The node count cannot be derived from the number of
/// individuals — a recombining sequence has an unbounded multiple of one tree's
/// nodes — so `new` assumes a single fully coalesced tree and a caller holding a
/// tree sequence replaces that floor through [`RowCostModel::with_tree_nodes`].
///
/// The third term is not here. What the loaded tree sequence itself holds is
/// [`TreeSeqFootprint`], which a [`BatchBudget`] carries beside this model rather
/// than inside it: everything in a cost model is priced *per reader* or *per row*,
/// and the footprint is neither.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct RowCostModel {
    individuals: usize,
    expected_carriers: usize,
    /// Rows in the node table, which is what tskit sizes a tree's arrays by. A
    /// floor derived from `individuals` until someone who has read the table says
    /// otherwise.
    tree_nodes: usize,
}

impl RowCostModel {
    /// A cost model with an explicit carrier count.
    ///
    /// `expected_carriers` is clamped into `1..=individuals`: a bitmap cannot hold
    /// more members than there are columns, and a zero-carrier estimate would price
    /// a row at its labels alone and hand back a batch size no ceiling constrains.
    pub fn new(individuals: usize, expected_carriers: usize) -> Self {
        let individuals = individuals.max(1);
        Self {
            individuals,
            expected_carriers: expected_carriers.clamp(1, individuals),
            tree_nodes: single_tree_nodes(individuals),
        }
    }

    /// The same model against a tree sequence whose node table length is known.
    ///
    /// Worth passing whenever a handle is at hand: the default is one tree's worth
    /// of nodes, and every recombination breakpoint in a real sequence adds more, so
    /// the default understates the resident cursor — the term the ceiling is least
    /// able to absorb. Floored at the cohort's own sample nodes, which the node
    /// table contains at a minimum, so a zero cannot price a cursor at nothing.
    pub fn with_tree_nodes(self, tree_nodes: usize) -> Self {
        Self {
            tree_nodes: tree_nodes.max(self.individuals.saturating_mul(PLOIDY)),
            ..self
        }
    }

    /// A cost model whose carrier count is the neutral-coalescent mean for a cohort
    /// of `individuals` diploids. See the type docs for the derivation.
    pub fn neutral_coalescent(individuals: usize) -> Self {
        let individuals = individuals.max(1);
        let haplotypes = individuals.saturating_mul(PLOIDY);
        Self::new(individuals, mean_derived_allele_count(haplotypes))
    }

    pub fn individuals(&self) -> usize {
        self.individuals
    }

    pub fn expected_carriers(&self) -> usize {
        self.expected_carriers
    }

    pub fn tree_nodes(&self) -> usize {
        self.tree_nodes
    }

    /// Bytes one reader holds for the whole write, whatever its batch contains.
    ///
    /// The pooled tree cursor's arrays dominate: `num_nodes + 1` slots of the
    /// quintuply linked tree and the sample lists, plus one entry per sample node
    /// for the sample-list chain. The row builder's two column buffers are counted
    /// with them because they are resident for the same reason and by the same
    /// decision — either buffer may have held every carrier of some row, and neither
    /// gives its capacity back.
    pub fn resident_bytes_per_reader(&self) -> usize {
        let slots = self.tree_nodes.saturating_add(1);
        let sample_nodes = self.individuals.saturating_mul(PLOIDY);
        let cursor = slots
            .saturating_mul(CURSOR_BYTES_PER_NODE_SLOT)
            .saturating_add(sample_nodes.saturating_mul(CURSOR_BYTES_PER_SAMPLE_NODE))
            .saturating_add(CURSOR_STRUCT_BYTES);
        let scratch = self
            .expected_carriers
            .saturating_mul(2)
            .saturating_mul(mem::size_of::<u32>());
        cursor.saturating_add(scratch)
    }

    /// Bytes one row occupies while a batch holding it is being serialised.
    pub fn bytes_per_row(&self) -> usize {
        let per_copy = mem::size_of::<OrientedVariantRow>()
            .saturating_add(LABEL_BYTES)
            .saturating_add(self.genotype_bytes());
        per_copy.saturating_mul(LIVE_COPIES).max(1)
    }

    /// The three bitmaps, counted once over their combined membership.
    ///
    /// A carrier appears in exactly one of `hets` and `encoded_homs`, so the
    /// element total is the carrier count however the two split; only the container
    /// headers are paid twice, and those are already rounded up.
    fn genotype_bytes(&self) -> usize {
        let containers = (self.individuals / CONTAINER_SPAN + 1).min(self.expected_carriers);
        let sparse = containers
            .saturating_mul(CONTAINER_OVERHEAD_BYTES)
            .saturating_add(
                self.expected_carriers
                    .saturating_mul(BYTES_PER_ARRAY_ELEMENT),
            );
        let dense = containers.saturating_mul(CONTAINER_OVERHEAD_BYTES + BITSET_CONTAINER_BYTES);
        BITMAPS_PER_ROW
            .saturating_mul(BITMAP_BYTES)
            .saturating_add(sparse.min(dense))
    }
}

/// What the loaded tree sequence occupies, before a reader or a batch exists.
///
/// The five table lengths, priced by the per-row constants above. Held as lengths
/// rather than as a single byte total so the refusal can name the **edge count** —
/// the figure a caller can act on, since it is the one that decides the sum and the
/// one that a `simplify` or a narrower interval changes.
///
/// # What it deliberately does not price
///
/// Metadata bytes, and the `breakpoints` array. Metadata is a schema-less blob
/// whose length is unbounded and which msprime output does not carry, so only its
/// fixed-width offset column is charged; a tree sequence with populated metadata
/// under-runs this estimate, and that is the one direction it can. `breakpoints` is
/// eight bytes per *tree*, which is not one of the five lengths and is kilobytes
/// where the edge table is gigabytes — adding a sixth field to carry it would cost
/// more in API than it measures.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct TreeSeqFootprint {
    edges: usize,
    nodes: usize,
    sites: usize,
    mutations: usize,
    individuals: usize,
}

impl TreeSeqFootprint {
    /// The footprint of a loaded tree sequence, read off its own tables.
    ///
    /// The handle is the single source of truth for every length here, which is
    /// what keeps this figure and the node count
    /// [`RowCostModel::with_tree_nodes`] takes from drifting apart: both are the
    /// same five table reads on the same handle, and a caller that has one has the
    /// other.
    pub fn of(handle: &TreeSeqHandle) -> Self {
        Self {
            edges: handle.num_edges(),
            nodes: handle.num_nodes(),
            sites: handle.num_sites(),
            mutations: handle.num_mutations(),
            individuals: handle.num_individuals(),
        }
    }

    /// A footprint from table lengths directly.
    ///
    /// Private: production reads a handle, and a second public way in would be a
    /// second place the lengths could be wrong. The tests below need arbitrary
    /// shapes, including ones no fixture could hold.
    #[cfg(test)]
    fn from_lengths(
        edges: usize,
        nodes: usize,
        sites: usize,
        mutations: usize,
        individuals: usize,
    ) -> Self {
        Self {
            edges,
            nodes,
            sites,
            mutations,
            individuals,
        }
    }

    /// Rows in the edge table — the term that decides [`TreeSeqFootprint::bytes`].
    pub fn edges(&self) -> usize {
        self.edges
    }

    /// Rows in the node table, which is also what sizes a reader's pooled cursor.
    pub fn nodes(&self) -> usize {
        self.nodes
    }

    /// Bytes the tree sequence is charged against a ceiling.
    ///
    /// The figure every arithmetic in this module uses, and the default a caller
    /// should reach for. It is [`TreeSeqFootprint::derived_floor_bytes`] with the
    /// edge term at [`TREE_SEQ_CHARGED_BYTES_PER_EDGE_ROW`] instead of at the layout
    /// floor: the edge table is the only one of the five that was measured in
    /// isolation, and all three measurements came in above what the header derives.
    /// The other four are 3.4% of a real footprint between them and are left at
    /// their derived price, because inflating a term nothing measured would be
    /// guessing dressed as caution.
    pub fn bytes(&self) -> usize {
        self.derived_floor_bytes().saturating_add(
            self.edges
                .saturating_mul(TREE_SEQ_CHARGED_BYTES_PER_EDGE_ROW - TREE_SEQ_BYTES_PER_EDGE_ROW),
        )
    }

    /// What tskit's own table layout says the five tables occupy.
    ///
    /// Reported rather than charged: the refusals name it beside
    /// [`TreeSeqFootprint::bytes`] so a caller can see which part of the figure is
    /// derived from a header and which part is measured slack, and the tests pin it
    /// so a tskit layout change is a deliberate edit. Admitting a run against it is
    /// the mistake [`TREE_SEQ_CHARGED_BYTES_PER_EDGE_ROW`] exists to prevent.
    pub fn derived_floor_bytes(&self) -> usize {
        self.edges
            .saturating_mul(TREE_SEQ_BYTES_PER_EDGE_ROW)
            .saturating_add(self.nodes.saturating_mul(TREE_SEQ_BYTES_PER_NODE_ROW))
            .saturating_add(self.sites.saturating_mul(TREE_SEQ_BYTES_PER_SITE_ROW))
            .saturating_add(
                self.mutations
                    .saturating_mul(TREE_SEQ_BYTES_PER_MUTATION_ROW),
            )
            .saturating_add(
                self.individuals
                    .saturating_mul(TREE_SEQ_BYTES_PER_INDIVIDUAL_ROW),
            )
    }
}

/// How many rows one batch may hold.
///
/// Immutable and `Copy`: every concurrent reader consults the same budget, and a
/// budget that could be adjusted mid-run would make the peak it exists to bound
/// depend on when a reader happened to read it.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct BatchBudget {
    cost: RowCostModel,
    /// Charged once against the ceiling rather than once per reader: see the
    /// module docs on why an irreducible term must not enter a divisible share.
    footprint: TreeSeqFootprint,
    readers: usize,
    ceiling_bytes: usize,
    max_rows: NonZeroUsize,
}

impl BatchBudget {
    /// Derive a budget from a cost model, a ceiling, and how many readers will hold
    /// a batch at once.
    ///
    /// `readers` is the rayon parallelism the writer will use, not one: the ceiling
    /// is divided by it because every worker holds a batch simultaneously. Passing
    /// `1` here for a 16-thread run does not produce a smaller peak, it produces a
    /// peak 16 times the ceiling.
    ///
    /// The tree sequence comes off the ceiling **once**, before the division, and a
    /// ceiling it does not fit inside is refused by name of the edge count. That
    /// refusal is the one this constructor is most worth having: the footprint is
    /// flat in the batch size, so there is no row count that rescues it, and the
    /// allocation it describes is made by `TreeSeqHandle::load` long before anything
    /// here runs. A billion-edge chromosome states over 46 GiB at startup instead of
    /// being killed an hour in.
    ///
    /// What remains is then divided, and each reader's resident cost — its pooled
    /// cursor, see [`RowCostModel::resident_bytes_per_reader`] — comes off its share
    /// first, because no number of rows per batch can make that allocation smaller.
    ///
    /// A remainder that cannot pay for that plus one row per reader is refused here
    /// rather than honoured with a floor of one row per batch. See the module docs:
    /// the floor turns a misconfiguration into a run that writes a row per parquet
    /// row group and exits 0. Both refusals name every term of the arithmetic and the
    /// smallest ceiling that would work, because "raise the ceiling" without a figure
    /// leaves the caller to rediscover the node count for itself.
    pub fn new(
        cost: RowCostModel,
        footprint: TreeSeqFootprint,
        ceiling_bytes: usize,
        readers: usize,
    ) -> Result<Self> {
        let readers = readers.max(1);
        let resident = cost.resident_bytes_per_reader();
        let bytes_per_row = cost.bytes_per_row();
        let tree_sequence = footprint.bytes();
        let smallest = tree_sequence
            .saturating_add(readers.saturating_mul(resident.saturating_add(bytes_per_row)));
        // Subtracted once for the run, not once per reader, and refused outright
        // when it does not fit: dividing a negative remainder among readers would
        // report a batch problem for what is a machine problem.
        let Some(for_readers) = ceiling_bytes.checked_sub(tree_sequence) else {
            return Err(TreesError::Config {
                detail: format!(
                    "a memory ceiling of {ceiling_bytes} bytes cannot hold the tree sequence \
                     itself: its {} edges and the four other tables are charged \
                     {tree_sequence} bytes once loaded, before a reader or a batch exists — \
                     {} bytes by tskit's own table layout, charged above that derived floor \
                     because every edge table measured came in above it. Reading fewer rows at \
                     a time does not lower that, so the smallest workable ceiling is {smallest} \
                     bytes. Run on a machine that size, simplify the tree sequence, or split it \
                     into shorter intervals",
                    footprint.edges(),
                    footprint.derived_floor_bytes(),
                ),
            });
        };
        // Saturating because a remainder that cannot even afford the cursors divides
        // to zero rows and leaves through the refusal below, not through an underflow.
        let rows = (for_readers / readers).saturating_sub(resident) / bytes_per_row;
        let Some(max_rows) = NonZeroUsize::new(rows) else {
            return Err(TreesError::Config {
                detail: format!(
                    "a memory ceiling of {ceiling_bytes} bytes cannot afford one row per reader \
                     across {readers} reader(s): the loaded tree sequence is charged \
                     {tree_sequence} bytes of it over {} edges ({} by tskit's table layout, \
                     charged above that derived floor), each reader's pooled tree cursor over \
                     {} nodes holds {resident} bytes for the whole write, and a row costs \
                     {bytes_per_row} bytes, so the smallest workable ceiling is {smallest} \
                     bytes. Raise the ceiling, lower the thread count, or state no ceiling and \
                     let the default size itself from the tree sequence",
                    footprint.edges(),
                    footprint.derived_floor_bytes(),
                    cost.tree_nodes(),
                ),
            });
        };
        Ok(Self {
            cost,
            footprint,
            readers,
            ceiling_bytes,
            max_rows,
        })
    }

    /// [`BatchBudget::new`] with a ceiling of [`DEFAULT_MEMORY_CEILING_BYTES`] for
    /// batches *plus* what the readers' cursors and the tree sequence unavoidably
    /// hold.
    ///
    /// The sum, rather than the constant alone, because `new`'s ceiling bounds the
    /// whole read while the constant is an allowance for batches: a caller who names
    /// no ceiling is saying how much it will spend on data in flight, and neither the
    /// cursors nor the loaded tree sequence is data in flight — they are the price of
    /// reading at all. See the constant for what subtracting the cursors instead does
    /// at cohort scale.
    ///
    /// The footprint is added on the same terms and for a sharper version of the same
    /// reason. It is not merely large, it is *irreducible*: a 1e9-edge chromosome is
    /// 50 GB whatever the batch size, so subtracting it from a fixed 2 GiB would
    /// refuse every biobank-scale run outright, and a run that is unaffordable at
    /// every batch size is not a statement a default should be making. Added, the
    /// default says what it always said — spend about 2 GiB on rows in flight — and
    /// the edge table moves the total rather than eating the batch. A caller who
    /// genuinely cannot exceed a number says so through [`BatchBudget::new`], where
    /// the footprint is subtracted and an unaffordable tree sequence is refused by
    /// name; that is the right answer for a container limit and the wrong one for a
    /// default.
    ///
    /// Infallible by construction rather than by luck. The batch allowance is raised
    /// to a row per reader before the residents and the footprint are added, so the
    /// ceiling handed to `new` is at least `tree sequence + readers x (resident + one
    /// row)` — precisely the figure `new` refuses below. The `max` costs nothing in
    /// the ordinary case, where a row is kilobytes against a 2 GiB constant, and only
    /// binds for a cohort so wide that a single row outsizes the whole default
    /// allowance.
    pub fn with_default_ceiling(
        cost: RowCostModel,
        footprint: TreeSeqFootprint,
        readers: usize,
    ) -> Self {
        let readers = readers.max(1);
        let residents = cost.resident_bytes_per_reader().saturating_mul(readers);
        let for_batches =
            DEFAULT_MEMORY_CEILING_BYTES.max(readers.saturating_mul(cost.bytes_per_row()));
        let ceiling = for_batches
            .saturating_add(residents)
            .saturating_add(footprint.bytes());
        Self::new(cost, footprint, ceiling, readers).expect(
            "the ceiling is built as the tree sequence plus readers x (resident cursor + at \
             least one row), which is what new requires",
        )
    }

    /// The most rows a batch may hold.
    pub fn max_rows(&self) -> NonZeroUsize {
        self.max_rows
    }

    pub fn cost(&self) -> RowCostModel {
        self.cost
    }

    pub fn footprint(&self) -> TreeSeqFootprint {
        self.footprint
    }

    pub fn readers(&self) -> usize {
        self.readers
    }

    pub fn ceiling_bytes(&self) -> usize {
        self.ceiling_bytes
    }

    /// What the loaded tree sequence, `readers` full batches and their resident
    /// cursors occupy — the figure the ceiling is about.
    ///
    /// Never above [`BatchBudget::ceiling_bytes`], because a budget that would exceed
    /// its ceiling is one [`BatchBudget::new`] declined to build. Worth reporting all
    /// the same: the useful question in a log is not whether the ceiling held but how
    /// much of it the chosen row count actually spends.
    pub fn peak_bytes(&self) -> usize {
        self.max_rows
            .get()
            .saturating_mul(self.cost.bytes_per_row())
            .saturating_add(self.cost.resident_bytes_per_reader())
            .saturating_mul(self.readers)
            .saturating_add(self.footprint.bytes())
    }

    /// Bytes a batch of `rows` rows is estimated to occupy.
    pub fn estimated_bytes(&self, rows: usize) -> usize {
        rows.saturating_mul(self.cost.bytes_per_row())
    }

    /// The number of rows to read for a window of `requested` rows.
    ///
    /// `None` means the caller asked for no rows at all, which is the only case in
    /// which a source may answer with an empty batch. Every other input yields at
    /// least one row: see the module docs on why a zero here would truncate a
    /// dataset silently.
    pub fn clamp(&self, requested: usize) -> Option<NonZeroUsize> {
        let requested = NonZeroUsize::new(requested)?;
        Some(requested.min(self.max_rows))
    }
}

/// Reads as a log line, because that is where this figure belongs: a run that was
/// killed is much easier to explain with the batch size it chose in the output.
impl fmt::Display for BatchBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} rows/batch ({} bytes/row for {} individuals at ~{} carriers, {} resident \
             bytes/reader over {} tree nodes, {} byte tree sequence over {} edges, {} readers, \
             {} byte ceiling, {} byte peak)",
            self.max_rows,
            self.cost.bytes_per_row(),
            self.cost.individuals(),
            self.cost.expected_carriers(),
            self.cost.resident_bytes_per_reader(),
            self.cost.tree_nodes(),
            self.footprint.bytes(),
            self.footprint.edges(),
            self.readers,
            self.ceiling_bytes,
            self.peak_bytes(),
        )
    }
}

/// Nodes in a single fully coalesced tree over `individuals` diploids.
///
/// `2h` for `h` haplotypes, one more than the exact `2h - 1`, which keeps this an
/// over-estimate of the thing it stands in for rather than an under-estimate. It is
/// still a *floor* on a real tree sequence's node table, since recombination adds
/// nodes without bound — [`RowCostModel::with_tree_nodes`] is how a caller replaces
/// it with the truth.
fn single_tree_nodes(individuals: usize) -> usize {
    individuals.saturating_mul(PLOIDY).saturating_mul(2).max(2)
}

/// The mean derived allele count over segregating sites in a sample of
/// `haplotypes`, under the standard neutral site-frequency spectrum.
///
/// `(n - 1) / H(n - 1)` with `H(k) ~= ln k + gamma`, which is within 1% of the
/// exact harmonic number by `k = 5` and is the reason this is a closed form rather
/// than a loop over a million reciprocals.
fn mean_derived_allele_count(haplotypes: usize) -> usize {
    if haplotypes <= 2 {
        return 1;
    }
    let k = (haplotypes - 1) as f64;
    let harmonic = k.ln() + EULER_MASCHERONI;
    // `harmonic` exceeds 1 for every `k >= 2`, so the division is well defined, and
    // the result is at least 1 for the same reason.
    (k / harmonic).ceil() as usize
}

#[cfg(test)]
mod tests {
    use super::*;

    /// A tree sequence of nothing.
    ///
    /// Most of what follows is about the per-reader division, and the footprint is a
    /// flat term that would only be a second variable in those assertions. It has
    /// tests of its own below, and the arithmetic tests that *are* about it say so by
    /// naming an edge count.
    fn no_tree_sequence() -> TreeSeqFootprint {
        TreeSeqFootprint::from_lengths(0, 0, 0, 0, 0)
    }

    /// A tree sequence of `edges` edges and nothing else, for isolating the term the
    /// measurement isolated: two runs whose only difference was the edge table.
    fn edges_only(edges: usize) -> TreeSeqFootprint {
        TreeSeqFootprint::from_lengths(edges, 0, 0, 0, 0)
    }

    /// The finding this constructor was made fallible for. A stated ceiling that
    /// cannot buy its readers' cursors and a row each floors at one row per
    /// batch, which at these node counts is a run that writes one row per parquet row
    /// group and exits 0. Every input below is such a ceiling — nothing left at all,
    /// less than half a cursor, and a GiB that looks generous until the node table is
    /// priced — and each must be refused before a file is opened.
    #[test]
    fn a_ceiling_that_cannot_buy_a_row_per_reader_is_refused() {
        let cost = RowCostModel::neutral_coalescent(500_000).with_tree_nodes(40_000_000);
        for (ceiling, readers) in [
            (0, 64),
            (cost.resident_bytes_per_reader() / 2, 1),
            (1 << 30, 8),
        ] {
            let Err(err) = BatchBudget::new(cost, no_tree_sequence(), ceiling, readers) else {
                panic!("a ceiling of {ceiling} bytes must not afford {readers} reader(s)");
            };
            let message = err.to_string();
            // The node count above all: it is the term that dominates at scale and the
            // one a caller cannot read off its own configuration.
            for expected in [
                cost.tree_nodes().to_string(),
                cost.resident_bytes_per_reader().to_string(),
                cost.bytes_per_row().to_string(),
                ceiling.to_string(),
                readers.to_string(),
            ] {
                assert!(
                    message.contains(&expected),
                    "the refusal must name {expected}: {message}"
                );
            }
        }
    }

    /// The figure the refusal names has to be the one that works, or it is a number
    /// in a message rather than a remedy. One row at exactly that ceiling, and a
    /// refusal one byte per reader below it.
    #[test]
    fn the_smallest_ceiling_the_refusal_names_buys_exactly_one_row() {
        let cost = RowCostModel::neutral_coalescent(500_000).with_tree_nodes(40_000_000);
        let footprint = edges_only(1_000_000);
        let readers = 8;
        let smallest =
            footprint.bytes() + readers * (cost.resident_bytes_per_reader() + cost.bytes_per_row());
        let budget =
            BatchBudget::new(cost, footprint, smallest, readers).expect("the named ceiling works");
        assert_eq!(budget.max_rows().get(), 1);
        assert_eq!(budget.peak_bytes(), smallest, "it is spent exactly");
        assert!(BatchBudget::new(cost, footprint, smallest - readers, readers).is_err());
    }

    /// The one input that may legitimately produce an empty batch, kept distinct in
    /// the type rather than in a comment.
    #[test]
    fn a_window_of_no_rows_is_the_only_thing_that_clamps_to_nothing() {
        let budget =
            BatchBudget::with_default_ceiling(RowCostModel::new(1_000, 2), no_tree_sequence(), 4);
        assert_eq!(budget.clamp(0), None);
        assert!(budget.clamp(1).is_some());
    }

    #[test]
    fn clamping_is_the_identity_below_the_budget_and_saturates_above_it() {
        let cost = RowCostModel::new(10_000, 40);
        // A ceiling chosen so the budget is exactly 100 rows, to test the boundary
        // rather than a value near it. Each reader's resident cursor is part of what
        // its share has to cover, so the ceiling has to buy that before it buys a
        // single row.
        let readers = 8;
        let ceiling = (cost.resident_bytes_per_reader() + cost.bytes_per_row() * 100) * readers;
        let budget = BatchBudget::new(cost, no_tree_sequence(), ceiling, readers)
            .expect("a hundred rows fit");
        assert_eq!(budget.max_rows().get(), 100);
        for (requested, expected) in [(1, 1), (99, 99), (100, 100), (101, 100), (10_000, 100)] {
            assert_eq!(
                budget.clamp(requested).map(NonZeroUsize::get),
                Some(expected),
                "clamp({requested})"
            );
        }
    }

    /// The peak is readers x (cursor + batch), so growing the pool must shrink the
    /// batch — by *more* than the pool factor, because every added reader brings its
    /// own resident cursor and spends part of its share on that before it holds a
    /// single row. A budget that ignored the reader count would be wrong by the pool
    /// size, which is the failure this module was written to stop.
    #[test]
    fn more_concurrent_readers_shrink_the_batch_faster_than_proportionally() {
        let cost = RowCostModel::new(200_000, 300);
        let empty = no_tree_sequence();
        let one =
            BatchBudget::new(cost, empty, DEFAULT_MEMORY_CEILING_BYTES, 1).expect("affordable");
        let sixteen =
            BatchBudget::new(cost, empty, DEFAULT_MEMORY_CEILING_BYTES, 16).expect("affordable");
        assert!(
            sixteen.max_rows().get() < one.max_rows().get() / 16,
            "{sixteen} is not more than sixteen times smaller than {one}"
        );
        // The share left for rows is what divides exactly, so that is where the
        // relation is asserted.
        let rows_from = |budget: BatchBudget| {
            (budget.ceiling_bytes() / budget.readers() - cost.resident_bytes_per_reader())
                / cost.bytes_per_row()
        };
        assert_eq!(one.max_rows().get(), rows_from(one));
        assert_eq!(sixteen.max_rows().get(), rows_from(sixteen));
        // Both spend the whole ceiling to within one row per reader, which is the
        // property the division exists for.
        for budget in [one, sixteen] {
            assert!(budget.peak_bytes() <= budget.ceiling_bytes(), "{budget}");
            assert!(
                budget.ceiling_bytes() - budget.peak_bytes()
                    <= budget.readers() * cost.bytes_per_row() + budget.readers(),
                "{budget} leaves more of the ceiling unused than a row per reader"
            );
        }
        assert_eq!(
            BatchBudget::new(cost, empty, DEFAULT_MEMORY_CEILING_BYTES, 0)
                .expect("affordable")
                .max_rows(),
            one.max_rows(),
            "a zero reader count is one reader, not a division by zero"
        );
    }

    /// The finding this term was added for. A cursor is `O(num_nodes)` several
    /// arrays over and, since it is pooled per reader rather than built per window,
    /// it is resident for the whole write — so a ceiling that priced only rows would
    /// be a ceiling the run exceeds before it reads anything.
    #[test]
    fn the_resident_cursor_is_charged_per_reader_and_not_per_row() {
        let sparse = RowCostModel::new(500_000, 300);
        let dense_trees = sparse.with_tree_nodes(40_000_000);
        assert_eq!(
            sparse.bytes_per_row(),
            dense_trees.bytes_per_row(),
            "the node table has nothing to do with what a row costs"
        );
        assert_eq!(
            dense_trees.resident_bytes_per_reader() - sparse.resident_bytes_per_reader(),
            (40_000_000 - sparse.tree_nodes()) * CURSOR_BYTES_PER_NODE_SLOT,
            "the node table is the term that scales, one slot's worth of arrays per node"
        );

        // Wide enough that both models can afford their cursors, since what is under
        // test here is the arithmetic and not the refusal.
        let ceiling = 64 << 30;
        let readers = 16;
        let empty = no_tree_sequence();
        let modest = BatchBudget::new(sparse, empty, ceiling, readers).expect("affordable");
        let real = BatchBudget::new(dense_trees, empty, ceiling, readers).expect("affordable");
        assert!(
            real.max_rows() < modest.max_rows(),
            "the resident cursor has to come out of the batch, not out of thin air"
        );
        assert_eq!(
            real.peak_bytes(),
            readers
                * (real.max_rows().get() * dense_trees.bytes_per_row()
                    + dense_trees.resident_bytes_per_reader()),
            "the peak is readers x (cursor + batch)"
        );
        assert!(real.peak_bytes() <= ceiling);
    }

    /// The node count cannot be derived from the cohort, so the default is a floor
    /// and the override is the truth. Both must be usable, and neither may price a
    /// cursor at nothing.
    #[test]
    fn the_default_node_count_is_a_single_trees_floor_that_a_caller_can_replace() {
        let cost = RowCostModel::new(1_000, 10);
        assert_eq!(
            cost.tree_nodes(),
            4_000,
            "twice the haplotypes: one fully coalesced tree over the cohort"
        );
        assert_eq!(cost.with_tree_nodes(9_000_000).tree_nodes(), 9_000_000);
        assert_eq!(
            cost.with_tree_nodes(0).tree_nodes(),
            2_000,
            "a node table holds the cohort's sample nodes at the very least"
        );
        assert_eq!(
            RowCostModel::new(0, 0).tree_nodes(),
            4,
            "an empty cohort is one individual, whose two haplotypes make a four-node tree"
        );
    }

    #[test]
    fn the_per_row_cost_grows_with_the_cohort_and_with_the_carrier_count() {
        let small = RowCostModel::new(1_000, 10).bytes_per_row();
        let more_carriers = RowCostModel::new(1_000, 500).bytes_per_row();
        let bigger_cohort = RowCostModel::new(500_000, 500).bytes_per_row();
        assert!(small < more_carriers, "{small} < {more_carriers}");
        assert!(
            more_carriers < bigger_cohort,
            "{more_carriers} < {bigger_cohort}",
        );
    }

    /// The saturating arm of the estimate. A bitmap over `individuals` columns
    /// cannot cost more than one bitset container per 65 536 columns, so pricing a
    /// common variant at two bytes a carrier would shrink every batch by an order of
    /// magnitude for no reason.
    #[test]
    fn the_per_row_cost_saturates_at_the_dense_bitmap_form() {
        let individuals = 500_000;
        let containers = individuals / CONTAINER_SPAN + 1;
        let dense_ceiling = LIVE_COPIES
            * (mem::size_of::<OrientedVariantRow>()
                + LABEL_BYTES
                + BITMAPS_PER_ROW * BITMAP_BYTES
                + containers * (CONTAINER_OVERHEAD_BYTES + BITSET_CONTAINER_BYTES));
        let everyone = RowCostModel::new(individuals, individuals).bytes_per_row();
        assert_eq!(everyone, dense_ceiling);
        assert!(
            everyone < LIVE_COPIES * BYTES_PER_ARRAY_ELEMENT * individuals,
            "the sparse arm must not be the one that wins at full cardinality"
        );
    }

    /// The neutral mean is `(n - 1) / H(n - 1)`; these are the arithmetic values, so
    /// a change to the estimate has to be a deliberate edit rather than a drift.
    #[test]
    fn the_neutral_carrier_estimate_is_the_site_frequency_spectrum_mean() {
        for (individuals, expected) in [(500_000, 69_480usize), (50_000, 8_272), (1_000, 245)] {
            let got = RowCostModel::neutral_coalescent(individuals).expected_carriers();
            let n = (2 * individuals - 1) as f64;
            let exact = (n / (n.ln() + EULER_MASCHERONI)).ceil() as usize;
            assert_eq!(got, expected, "cohort of {individuals}");
            assert_eq!(got, exact);
        }
    }

    /// Sublinear in the cohort: the mean carrier count rises with `n / ln n`, so the
    /// per-row cost must grow more slowly than the cohort does — which is what makes
    /// a fixed byte ceiling viable at all.
    #[test]
    fn the_neutral_carrier_estimate_grows_sublinearly_with_the_cohort() {
        let mut previous = RowCostModel::neutral_coalescent(1_000);
        for individuals in [10_000, 100_000, 500_000] {
            let model = RowCostModel::neutral_coalescent(individuals);
            assert!(
                model.expected_carriers() > previous.expected_carriers(),
                "carriers must rise with the cohort"
            );
            assert!(
                (model.expected_carriers() as f64) / (model.individuals() as f64)
                    < (previous.expected_carriers() as f64) / (previous.individuals() as f64),
                "the carrier fraction must fall as the cohort grows"
            );
            previous = model;
        }
        let tiny = RowCostModel::neutral_coalescent(1);
        assert_eq!(tiny.expected_carriers(), 1, "a lone diploid carries itself");
        assert_eq!(RowCostModel::new(10, 0).expected_carriers(), 1);
        assert_eq!(RowCostModel::new(10, 1_000).expected_carriers(), 10);
    }

    /// The regression test for the arithmetic that made the resident cursor term
    /// dangerous: a node table big enough that `readers x resident` alone exceeds a
    /// fixed 2 GiB total. Carved out of the ceiling, a reader's share could not afford
    /// one row, which [`BatchBudget::new`] now refuses outright — so a caller who
    /// named no ceiling would be told its run is unaffordable. `with_default_ceiling`
    /// adds the residents on top instead, so the node count moves the ceiling rather
    /// than eating the batch.
    #[test]
    fn a_node_table_larger_than_the_whole_default_ceiling_still_buys_a_real_batch() {
        let readers = 8;
        // 40-odd bytes a node at 40M nodes is ~1.6GB a reader: an order of magnitude
        // past the 2 GiB the default grants batches, and past what eight readers could
        // ever carve out of it.
        let cost = RowCostModel::neutral_coalescent(500_000).with_tree_nodes(40_000_000);
        assert!(
            cost.resident_bytes_per_reader() > DEFAULT_MEMORY_CEILING_BYTES / readers,
            "the test is only meaningful if one cursor outsizes a reader's share"
        );
        let budget = BatchBudget::with_default_ceiling(cost, no_tree_sequence(), readers);
        assert!(
            budget.max_rows().get() > 1,
            "batches collapsed to {} row(s) under a large node table: {budget}",
            budget.max_rows().get()
        );
        // The batch half of the peak is still the 2 GiB the default grants, to within
        // the rows that do not divide evenly -- the node table moved the total, not the
        // allowance.
        let batch_bytes = budget
            .max_rows()
            .get()
            .saturating_mul(budget.cost().bytes_per_row())
            .saturating_mul(readers);
        assert!(
            batch_bytes <= DEFAULT_MEMORY_CEILING_BYTES
                && batch_bytes > DEFAULT_MEMORY_CEILING_BYTES / 2,
            "expected the batch allowance to be spent, got {batch_bytes} bytes"
        );
        assert!(
            budget.peak_bytes() <= budget.ceiling_bytes(),
            "a default ceiling is by construction one the run can hold: {budget}"
        );
    }

    /// The `max` in [`BatchBudget::with_default_ceiling`], which only binds for a
    /// cohort so wide that a single row outsizes the whole 2 GiB batch allowance. It
    /// is what keeps the default infallible for *every* cost model rather than for
    /// the plausible ones, so it is pinned rather than left to inspection.
    #[test]
    fn the_default_ceiling_affords_a_row_even_when_one_row_outsizes_the_allowance() {
        let individuals = 1 << 40;
        let cost = RowCostModel::new(individuals, individuals);
        assert!(
            cost.bytes_per_row() > DEFAULT_MEMORY_CEILING_BYTES,
            "the test only means anything if one row cannot fit the allowance"
        );
        let budget = BatchBudget::with_default_ceiling(cost, no_tree_sequence(), 4);
        assert_eq!(budget.max_rows().get(), 1);
    }

    /// The point of the whole module, in numbers: at biobank scale the batch size a
    /// caller would have configured by hand is far too large, and the budget says so
    /// without being told the cohort's carrier distribution.
    #[test]
    fn a_biobank_scale_cohort_is_clamped_far_below_the_issues_suggested_batch_size() {
        let budget = BatchBudget::with_default_ceiling(
            RowCostModel::neutral_coalescent(500_000),
            no_tree_sequence(),
            rayon::current_num_threads().max(8),
        );
        let suggested = 50_000;
        assert!(
            budget.max_rows().get() < suggested / 10,
            "expected a hard clamp, got {budget}"
        );
        assert_eq!(
            budget.clamp(suggested).map(NonZeroUsize::get),
            Some(budget.max_rows().get())
        );
        // A cohort small enough to fit is left alone: the budget must not become a
        // fixed batch size for every run.
        let fixture = BatchBudget::with_default_ceiling(
            RowCostModel::neutral_coalescent(4),
            edges_only(24),
            4,
        );
        assert_eq!(
            fixture.clamp(suggested).map(NonZeroUsize::get),
            Some(suggested),
            "a four-individual fixture must not be clamped"
        );
    }

    #[test]
    fn estimated_bytes_is_the_per_row_cost_times_the_row_count() {
        let cost = RowCostModel::new(1_000, 10);
        let budget = BatchBudget::with_default_ceiling(cost, no_tree_sequence(), 2);
        assert_eq!(budget.estimated_bytes(0), 0);
        assert_eq!(budget.estimated_bytes(7), 7 * cost.bytes_per_row());
    }

    /// The per-row constants, as concrete byte figures, so that a change to the
    /// tskit layout this module was read off has to be a deliberate edit rather than
    /// a drift. Each is the sum of one table's fixed-width columns and whatever
    /// `tsk_treeseq_init_*` derives from that table; the constants' own docs carry
    /// the field-by-field derivation.
    ///
    /// Forty bytes an edge is the load-bearing one. It sits below all three
    /// independent measurements of the same quantity — 41.1, 47.4 and 49.1 bytes per
    /// edge — which is the direction a derived floor should miss in, and it is fitted
    /// to none of them.
    #[test]
    fn the_tree_sequence_footprint_is_the_tskit_table_layout() {
        assert_eq!(TREE_SEQ_BYTES_PER_EDGE_ROW, 40);
        assert_eq!(TREE_SEQ_BYTES_PER_NODE_ROW, 32);
        assert_eq!(TREE_SEQ_BYTES_PER_SITE_ROW, 105);
        assert_eq!(TREE_SEQ_BYTES_PER_MUTATION_ROW, 117);
        assert_eq!(TREE_SEQ_BYTES_PER_INDIVIDUAL_ROW, 132);

        // The shape the benchmark measured, so this figure is comparable with the one
        // in `empiroar-simulation/examples/README.md`.
        let measured = TreeSeqFootprint::from_lengths(81_940_004, 40_005, 500_000, 500_000, 10_000);
        assert_eq!(measured.derived_floor_bytes(), 3_391_200_320);
        assert_eq!(
            measured.derived_floor_bytes() - measured.edges() * TREE_SEQ_BYTES_PER_EDGE_ROW,
            113_600_160,
            "the other four tables together, which is 3.4% of the sum — the reason the \
             refusal names the edge count rather than only the total"
        );
    }

    /// The charged rate against the measurements it comes from, as arithmetic rather
    /// than as a comment. Every one of the three isolations of the edge term must sit
    /// *below* what a ceiling is charged, or the admission figure is back to being a
    /// floor under another name.
    #[test]
    fn the_charged_edge_rate_is_above_every_measured_edge_table() {
        assert_eq!(TREE_SEQ_CHARGED_BYTES_PER_EDGE_ROW, 50);
        // Tenths of a byte per edge, as thousandths, so the comparison is exact.
        for measured_milli in [41_100, 47_400, 49_100] {
            assert!(
                TREE_SEQ_CHARGED_BYTES_PER_EDGE_ROW * 1_000 > measured_milli,
                "{measured_milli} milli-bytes per edge was measured above the charged rate"
            );
            assert!(
                TREE_SEQ_BYTES_PER_EDGE_ROW * 1_000 < measured_milli,
                "the derived rate is supposed to be a floor under every measurement"
            );
        }

        // Only the edge term moves: the other four tables were never measured apart
        // from each other, and inflating an unmeasured term is a guess wearing the
        // costume of caution.
        let footprint =
            TreeSeqFootprint::from_lengths(81_940_004, 40_005, 500_000, 500_000, 10_000);
        assert_eq!(
            footprint.bytes() - footprint.derived_floor_bytes(),
            footprint.edges() * (TREE_SEQ_CHARGED_BYTES_PER_EDGE_ROW - TREE_SEQ_BYTES_PER_EDGE_ROW)
        );
        assert_eq!(
            TreeSeqFootprint::from_lengths(0, 40_005, 500_000, 500_000, 10_000).bytes(),
            TreeSeqFootprint::from_lengths(0, 40_005, 500_000, 500_000, 10_000)
                .derived_floor_bytes(),
            "an edgeless tree sequence is charged exactly its derived floor"
        );
    }

    /// The failure the charged rate exists to stop, as the two ceilings that bracket
    /// it. An operator reads "the smallest workable ceiling is N bytes" out of a
    /// refusal and sets a container limit to N. If N were derived from the 40-byte
    /// floor, the run it admits is one whose edge table has been measured at up to
    /// 49.1 bytes per edge — admitted on paper and OOM-killed in fact. So the ceiling
    /// the floor would have admitted has to be refused, and the one the message names
    /// has to work.
    #[test]
    fn a_ceiling_the_derived_floor_would_admit_is_refused_when_the_edge_table_is_charged() {
        let cost = RowCostModel::neutral_coalescent(500_000).with_tree_nodes(2_000_007);
        let footprint = edges_only(1_000_000_000);
        let readers = 8;
        let per_reader = cost.resident_bytes_per_reader() + cost.bytes_per_row();

        let from_the_floor = footprint.derived_floor_bytes() + readers * per_reader;
        let Err(err) = BatchBudget::new(cost, footprint, from_the_floor, readers) else {
            panic!("a ceiling sized from the derived floor must not admit a measured edge table");
        };
        // Both figures, so the difference between them is visible in the message
        // rather than only in this module.
        let message = err.to_string();
        for expected in [
            footprint.derived_floor_bytes().to_string(),
            footprint.bytes().to_string(),
        ] {
            assert!(
                message.contains(&expected),
                "the refusal must name {expected}: {message}"
            );
        }

        assert!(
            footprint.bytes() >= footprint.derived_floor_bytes() * 49 / 40,
            "the charged footprint does not cover the highest edge table measured"
        );
        let charged = footprint.bytes() + readers * per_reader;
        let budget =
            BatchBudget::new(cost, footprint, charged, readers).expect("the named ceiling works");
        assert_eq!(budget.max_rows().get(), 1);
        assert_eq!(budget.peak_bytes(), charged, "it is spent exactly");
    }

    /// The property the measurement revealed, as the two runs that revealed it: 10 000
    /// diploids by 500 000 sites at 1 024 and at 4 096 trees, no stated ceiling, eight
    /// readers. Every modelled figure was byte-identical — same cohort, same node
    /// table, same rows per batch, same 2.0126 GiB modelled peak — while the measured
    /// peaks were 1.25 and 3.96 GiB, apart by the size of the edge tables. A model
    /// that cannot tell those two runs apart bounds neither of them.
    #[test]
    fn two_runs_differing_only_in_edge_count_no_longer_model_the_same_peak() {
        let cost = RowCostModel::neutral_coalescent(10_000).with_tree_nodes(40_005);
        let readers = 8;
        let fewer = BatchBudget::with_default_ceiling(cost, edges_only(20_500_004), readers);
        let more = BatchBudget::with_default_ceiling(cost, edges_only(81_940_004), readers);

        assert_eq!(
            fewer.max_rows(),
            more.max_rows(),
            "the default adds the tree sequence rather than carving it out, so the window \
             width is the one both runs actually used"
        );
        assert_eq!(
            more.peak_bytes() - fewer.peak_bytes(),
            (81_940_004 - 20_500_004) * TREE_SEQ_CHARGED_BYTES_PER_EDGE_ROW,
            "the only difference between the two runs is their edge tables"
        );
        // 2.86 GiB apart, against the 2.71 GiB the two runs actually differed by:
        // over, which is the side an admission figure belongs on. The derived floor
        // puts the same difference at 2.29 GiB, under the measurement — right for a
        // layout, wrong for a ceiling.
        assert!(
            more.peak_bytes() - fewer.peak_bytes()
                > more.footprint().derived_floor_bytes() - fewer.footprint().derived_floor_bytes(),
            "{more} is not charged above the floor {fewer} derives"
        );
        assert!(
            more.peak_bytes() - fewer.peak_bytes() > 2 << 30,
            "{more} is not gigabytes above {fewer}"
        );
    }

    /// The flat term, stated as the arithmetic rather than as prose: growing the
    /// reader count grows the cursor term and shrinks the batch term, and leaves the
    /// tree sequence exactly where it was. Charging it per reader — the shape a term
    /// carved out of a reader's share would have — would multiply a 3 GiB tree
    /// sequence by sixteen and refuse every run on the machine that can hold it.
    #[test]
    fn the_tree_sequence_is_charged_once_for_the_run_and_not_once_per_reader() {
        let cost = RowCostModel::new(10_000, 300).with_tree_nodes(40_005);
        let footprint = edges_only(20_500_004);
        let ceiling = 64 << 30;

        for readers in [1, 4, 16] {
            let budget = BatchBudget::new(cost, footprint, ceiling, readers).expect("affordable");
            let per_reader = readers
                * (budget.max_rows().get() * cost.bytes_per_row()
                    + cost.resident_bytes_per_reader());
            assert_eq!(
                budget.peak_bytes() - per_reader,
                footprint.bytes(),
                "at {readers} reader(s) the tree sequence enters the peak {} times over",
                (budget.peak_bytes() - per_reader) / footprint.bytes()
            );
            assert!(budget.peak_bytes() <= ceiling, "{budget}");

            // Sharper than the peak, because it is what the batch size is derived
            // from: taking the footprint off the ceiling once must give the same row
            // count as a caller who had simply named a ceiling that much lower.
            let lowered = BatchBudget::new(
                cost,
                no_tree_sequence(),
                ceiling - footprint.bytes(),
                readers,
            )
            .expect("affordable");
            assert_eq!(budget.max_rows(), lowered.max_rows());
        }

        // The shape the bug would have had. Charged to each reader's share instead,
        // sixteen readers pay for sixteen tree sequences and the batch collapses --
        // the same failure the module docs describe for cursors.
        let per_reader_instead = BatchBudget::new(
            cost,
            no_tree_sequence(),
            ceiling - 16 * footprint.bytes(),
            16,
        )
        .expect("affordable");
        let charged_once = BatchBudget::new(cost, footprint, ceiling, 16).expect("affordable");
        assert!(
            per_reader_instead.max_rows() < charged_once.max_rows(),
            "the two ways of charging the term are indistinguishable in this fixture, so the \
             test proves nothing"
        );
    }

    /// The refusal the whole change is for: 1e9 edges is 37 GiB resident whatever the
    /// batch size, and that is an OOM kill an hour into a run because the
    /// allocation is made by `TreeSeqHandle::load` before any budget exists. It has to
    /// be a startup error naming the edge count, since that is the figure a caller can
    /// act on — by simplifying, by splitting the interval, or by choosing a machine.
    #[test]
    fn a_ceiling_smaller_than_the_tree_sequence_is_refused_by_name_of_the_edge_count() {
        let cost = RowCostModel::neutral_coalescent(500_000).with_tree_nodes(2_000_007);
        let footprint = edges_only(1_000_000_000);
        assert!(
            footprint.bytes() > 46 << 30,
            "the test only means anything if the tree sequence outsizes a plausible machine"
        );

        let ceiling = 8 << 30;
        let Err(err) = BatchBudget::new(cost, footprint, ceiling, 8) else {
            panic!("a ceiling below the tree sequence's own footprint must be refused");
        };
        let message = err.to_string();
        for expected in [
            footprint.edges().to_string(),
            footprint.bytes().to_string(),
            ceiling.to_string(),
        ] {
            assert!(
                message.contains(&expected),
                "the refusal must name {expected}: {message}"
            );
        }

        // One byte under the footprint is refused, and the smallest ceiling the
        // message names works — or the figure is a number in a message rather than a
        // remedy.
        let smallest =
            footprint.bytes() + 8 * (cost.resident_bytes_per_reader() + cost.bytes_per_row());
        assert!(message.contains(&smallest.to_string()));
        assert!(BatchBudget::new(cost, footprint, footprint.bytes() - 1, 8).is_err());
        let budget =
            BatchBudget::new(cost, footprint, smallest, 8).expect("the named ceiling works");
        assert_eq!(budget.max_rows().get(), 1);
    }

    /// The counterpart of the refusal above, and the reason the two constructors
    /// differ. A footprint larger than the whole 2 GiB batch allowance must not make a
    /// caller who named no ceiling be told its run is unaffordable: `with_default_ceiling`
    /// adds the tree sequence on top, exactly as it does the cursors, so the edge table
    /// moves the total rather than eating the batch.
    #[test]
    fn the_default_ceiling_stays_affordable_under_a_tree_sequence_larger_than_itself() {
        let readers = 8;
        let cost = RowCostModel::neutral_coalescent(500_000).with_tree_nodes(2_000_007);
        let footprint = edges_only(1_000_000_000);
        assert!(
            footprint.bytes() > DEFAULT_MEMORY_CEILING_BYTES,
            "the test is only meaningful if the tree sequence outsizes the whole allowance"
        );

        let budget = BatchBudget::with_default_ceiling(cost, footprint, readers);
        assert!(
            budget.max_rows().get() > 1,
            "batches collapsed to {} row(s) under a large tree sequence: {budget}",
            budget.max_rows().get()
        );
        // The batch half is still the 2 GiB the default grants, to within the rows
        // that do not divide evenly: the edge table moved the total, not the allowance.
        let batch_bytes = budget.max_rows().get() * budget.cost().bytes_per_row() * readers;
        assert!(
            batch_bytes <= DEFAULT_MEMORY_CEILING_BYTES
                && batch_bytes > DEFAULT_MEMORY_CEILING_BYTES / 2,
            "expected the batch allowance to be spent, got {batch_bytes} bytes"
        );
        assert_eq!(
            budget.ceiling_bytes() - budget.footprint().bytes(),
            BatchBudget::with_default_ceiling(cost, no_tree_sequence(), readers).ceiling_bytes(),
            "the footprint is the only thing it added"
        );
        assert!(budget.peak_bytes() <= budget.ceiling_bytes(), "{budget}");
    }
}
