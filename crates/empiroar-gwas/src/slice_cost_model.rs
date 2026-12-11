//! Peak-memory estimate of a GWAS run at one phenotype slice width, and the
//! widest slice a memory budget admits.
//!
//! The model is pure: [`SliceShape`] holds the numbers the caller read from
//! the opened inputs. Every charge is an upper bound on what the run holds
//! at once; each constant cites where it comes from: the code, or the `dev-c4`
//! baseline (`tests/end_to_end_tests/benchmarks/phenotype_slices/baselines/dev-c4.json`).
//! That baseline was measured before phenotype state became slice-scoped, so
//! the estimate is not checked against the current code until it is
//! re-measured, and `--memory-budget` stays opt-in.
//!
//! Two phases do not stack. The availability union runs in setup, before
//! LOCO offsets, null fits or genotype blocks exist, so a run's peak is the
//! larger of the union pass and the scan. The workflows job sizing
//! (`empiroar.workflows.tools.gwas.sizing`) splits phenotypes across jobs;
//! this model only picks the slice width inside one run.

use std::fmt;
use std::num::NonZeroUsize;

use empiroar_identity::wide_phenotype_table::DEFAULT_PASS_SCAN_BUDGET;

use crate::streaming_runner::GWAS_DECODE_WIDTH;

const MIB: u64 = 1 << 20;
const GIB: u64 = 1 << 30;

/// Peak RSS beside the modeled terms: the binary, MKL, polars and rayon
/// pools, and the genotype metadata. The `dev-c4` QT c-slope arms (P = 8,
/// width 8, n = 50,000, 20 covariates, 8 threads, 500 variants per
/// chromosome) peak at 476, 539, 681, 938 and 1459 MiB at C = 1, 2, 4, 8
/// and 16. Each arm plans one block per chromosome (500 variants under the
/// default 20,000-variant block), so this model charges it min(4, C)
/// resident blocks and two more identity maps at the fixture's 13,941
/// stored bytes per variant: 8.8, 17.4 and, from C = 4, 34.6 MiB. Less
/// those, the peaks' least-squares intercept is 394.9 MiB (slope 64.1 MiB
/// per chromosome); less the covariates (16.0 MiB), phenotype values (12.6
/// MiB) and worker scratch (6.1 MiB) this model charges at that shape,
/// 360.1 MiB, rounded up.
const PROCESS_BYTES: u64 = 361 * MIB;

/// Multiplies every charge. On `dev-c4`, eight passes of eight binary
/// phenotypes each peak 1.244 times the first pass with three sample sets
/// (`bt-p64-w8-c2-a3`, 536 to 668 MiB) and 1.185 times with one
/// (`bt-p64-w8-c2-a1`); passes of equal width hold equal state, so the
/// growth is allocator retention.
const ALLOCATOR_FACTOR: Ratio = Ratio::new(5, 4);

/// A factor applied as an exact integer ratio, so a charge never depends on
/// float rounding.
#[derive(Debug, Clone, Copy)]
struct Ratio {
    numerator: u64,
    denominator: u64,
}

impl Ratio {
    const fn new(numerator: u64, denominator: u64) -> Self {
        Self {
            numerator,
            denominator,
        }
    }

    /// `raw` times the ratio, rounded up; saturates at `u64::MAX`.
    fn ceil_mul(self, raw: u64) -> u64 {
        let scaled =
            (u128::from(self.numerator) * u128::from(raw)).div_ceil(u128::from(self.denominator));
        u64::try_from(scaled).unwrap_or(u64::MAX)
    }

    /// The most `raw` whose [`Self::ceil_mul`] is at most `bytes`, for
    /// `bytes < u64::MAX` (at `u64::MAX` every larger `raw` saturates to it
    /// too): `ceil(n r / d) <= b` holds exactly when `r <= floor(d b / n)`.
    fn floor_div(self, bytes: u64) -> u64 {
        (u128::from(self.denominator) * u128::from(bytes) / u128::from(self.numerator)) as u64
    }
}

impl fmt::Display for Ratio {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}/{}", self.numerator, self.denominator)
    }
}

/// Bytes per master sample of one (phenotype, sample set) pair's state that
/// is indexed by master sample: QT residuals and master-indexed
/// `adjusted_y`, or the BT master-to-projection map, plus eligibility
/// bitmaps.
const PAIR_BYTES_PER_MASTER_SAMPLE: u64 = 16;

/// Bytes per live sample of one pair's state beside its design rows: BT
/// residuals, weights, sample indices and the null-fit and Firth vectors;
/// QT fit rows. On `dev-c4` (n = 50,000, 21 design columns) a binary
/// phenotype adds 11.0 MiB per retained chromosome (`bt-p8-w8-c2-a1` to
/// `-c4-a1`, 88 MiB over 8 phenotypes); its 8.0 MiB of design rows leave
/// 62 bytes per sample.
const PAIR_BYTES_PER_SET_SAMPLE: u64 = 56;

/// Bytes per master sample of one pair's LOCO offsets for one chromosome
/// (A x N x n_master values per chromosome scope). The `dev-c4` LOCO
/// p-slope arms (`qt-p64` to `qt-p256-w8-c4-a1-loco`, 1298 to 2566 MiB)
/// add 6.6 MiB per phenotype over four chromosomes, 34.6 bytes per offset
/// value including the reader's decode buffers.
const LOCO_BYTES_PER_MASTER_SAMPLE: u64 = 36;

/// Bytes per sample, per design column, per worker thread of binary
/// scoring scratch. A dense Firth fit holds two `n x p` arrays
/// (`firth.rs`: the weighted design and the hat buffer), so the bound is
/// per sample, not per carrier. The
/// `dev-c4` BT arms' C = 0 intercept is 143 MiB above the QT arms' (555
/// versus 412 MiB at 8 threads, n = 50,000, 21 columns); two design rows and
/// eight vectors per sample per thread are 153 MiB there, 147 MiB above the
/// quantitative charge.
const BINARY_SCRATCH_DESIGN_ROWS: u64 = 2;
const BINARY_SCRATCH_VECTORS: u64 = 8;
/// Quantitative scoring walks carriers only; two vectors per sample per
/// thread bound its scratch.
const QUANTITATIVE_SCRATCH_VECTORS: u64 = 2;

/// Bytes a decoded block holds per stored uncompressed byte of its row
/// groups. Unmeasured: the in-memory size of a decoded block has not been
/// compared with its stored size. The stored column is the portable
/// serialization of the three bitmaps, which croaring holds at about the
/// same size; the 25% margin is for the decoded id and allele strings. On a
/// dataset of the `dev-c4` fixture spec (50,000 samples, frequencies uniform on
/// 0.05 to 0.5) the serialized bitmaps are 13,907 of the 13,941 stored
/// bytes per variant.
const DECODE_FACTOR: Ratio = Ratio::new(5, 4);
/// Heap of one decoded variant beside its struct and bitmap payload: its
/// variant id.
const DECODED_VARIANT_HEAP_BYTES: u64 = 64;
/// Header and allocation of one in-memory roaring container. A variant
/// holds at most three per 65,536 samples.
const CONTAINER_OVERHEAD: u64 = 48;
/// Heap of one identity map entry: its variant-id key and the decoded
/// chromosome string.
const IDENTITY_HEAP_BYTES: u64 = 64;
/// Hash-table slots per identity entry at most: a map sized for `n`
/// entries holds the next power of two above `8n / 7` slots.
const IDENTITY_SLOTS_PER_ENTRY: Ratio = Ratio::new(16, 7);
/// Identity maps alive beside those of the resident blocks: the scan
/// builds a block's variant identities from its decoded map before it drops
/// that map, and the processor keeps the previous block's identities until
/// the next block replaces them, from one slice into the next
/// (`streaming_runner::orchestrator`, `scan_slice`).
const EXTRA_IDENTITY_MAPS: u64 = 2;

/// Blocks of result rows staged at once per pair: the block being scored
/// and the one the writer pool is encoding.
const STAGED_BLOCKS: u64 = 2;
/// Heap of one staged row beside the struct: its variant and phenotype ids.
const ROW_HEAP_BYTES: u64 = 64;

/// Bytes per planned (sample set, chromosome, phenotype) triplet of the
/// control plane: the planned triplet, its manifest key, its error-ledger
/// entry and its staging partition index key. Not separable in the
/// `dev-c4` baseline; four keyed entries of about 200 bytes each, with
/// margin. A guess until the control plane is measured.
const CONTROL_PLANE_BYTES_PER_TRIPLET: u64 = 1024;

/// Bytes per phenotype per count scope of the availability counts.
const AVAILABILITY_COUNT_BYTES: u64 = 64;

/// A size budget's exclusive bound: 2^34 GiB is 2^64 bytes, past `u64`.
const MAX_BUDGET_GIB: f64 = (1u64 << 34) as f64;

/// Share of detected memory `--memory-budget auto` uses, leaving room for
/// what the model does not see (other processes, page cache pressure).
const AUTO_BUDGET_FRACTION: f64 = 0.9;

/// `--memory-budget`: a size in GiB, or `auto` for a share of the memory
/// this process can use (the cgroup limit when set, else physical RAM).
///
/// Built only by parsing `48`, `48G`, `48GiB` (any case) or `auto`, so a
/// size is always finite and positive. Displays as `48GiB` or `auto`, which
/// parse back to the same value.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct MemoryBudget(Budget);

#[derive(Debug, Clone, Copy, PartialEq)]
enum Budget {
    Auto,
    Gib(f64),
}

impl MemoryBudget {
    /// The budget in bytes. `usable` reads the detected memory that `auto`
    /// takes its share of; a size never calls it.
    pub(crate) fn bytes(self, usable: impl FnOnce() -> Option<u64>) -> Result<u64, String> {
        match self.0 {
            Budget::Gib(gib) => Ok((gib * GIB as f64) as u64),
            Budget::Auto => usable()
                .map(|bytes| (bytes as f64 * AUTO_BUDGET_FRACTION) as u64)
                .ok_or_else(|| {
                    "--memory-budget auto could not detect usable memory; pass a size in GiB"
                        .to_string()
                }),
        }
    }

    /// Whether this is `auto`, a share of detected memory.
    pub(crate) fn is_auto(self) -> bool {
        matches!(self.0, Budget::Auto)
    }
}

impl std::str::FromStr for MemoryBudget {
    type Err = String;

    /// `auto`, or a plain decimal (`48`, `12.5`) with an optional `G` or
    /// `GiB` suffix, any case. The error names no flag: each boundary adds
    /// its own.
    fn from_str(value: &str) -> Result<Self, Self::Err> {
        if value.eq_ignore_ascii_case("auto") {
            return Ok(Self(Budget::Auto));
        }
        let number = strip_suffix_ignoring_case(value, "gib")
            .or_else(|| strip_suffix_ignoring_case(value, "g"))
            .unwrap_or(value);
        match number.parse::<f64>() {
            Ok(gib) if is_plain_decimal(number) && gib >= MAX_BUDGET_GIB => Err(format!(
                "must be below {MAX_BUDGET_GIB} GiB (2^64 bytes); got {value:?}, which is at \
                 least {MAX_BUDGET_GIB} GiB after rounding"
            )),
            Ok(gib) if is_plain_decimal(number) && gib > 0.0 => Ok(Self(Budget::Gib(gib))),
            _ => Err(format!(
                "must be a positive size in GiB below {MAX_BUDGET_GIB} (48, 12.5, 48G or 48GiB) \
                 or `auto`, got {value:?}"
            )),
        }
    }
}

fn strip_suffix_ignoring_case<'a>(value: &'a str, suffix: &str) -> Option<&'a str> {
    let split = value.len().checked_sub(suffix.len())?;
    let (number, tail) = (value.get(..split)?, value.get(split..)?);
    tail.eq_ignore_ascii_case(suffix).then_some(number)
}

/// Digits, optionally a `.` and more digits: no sign, exponent, bare `.`
/// or whitespace.
fn is_plain_decimal(number: &str) -> bool {
    let digits = |part: &str| !part.is_empty() && part.bytes().all(|byte| byte.is_ascii_digit());
    match number.split_once('.') {
        Some((whole, fraction)) => digits(whole) && digits(fraction),
        None => digits(number),
    }
}

impl fmt::Display for MemoryBudget {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self.0 {
            Budget::Auto => f.write_str("auto"),
            Budget::Gib(gib) => write!(f, "{gib}GiB"),
        }
    }
}

/// The run as the model sees it.
#[derive(Debug, Clone)]
pub(crate) struct SliceShape {
    /// P: resolved phenotypes.
    pub(crate) phenotypes: usize,
    /// C: chromosomes the run plans.
    pub(crate) chromosomes: usize,
    pub(crate) master_samples: usize,
    /// Member count of each sample set; one entry per set (A).
    pub(crate) sample_set_sizes: Vec<usize>,
    /// Design columns, intercept included.
    pub(crate) design_columns: usize,
    pub(crate) threads: usize,
    /// The planned blocks, from the genotype footers.
    pub(crate) blocks: BlockFootprint,
    /// Threads one block's segments decode on at once.
    pub(crate) decode_threads: usize,
    /// Resolved prefetch channel capacity; 1 is synchronous.
    pub(crate) prefetch_depth: usize,
    pub(crate) loco: bool,
    /// False only when the trait type is quantitative.
    pub(crate) binary_possible: bool,
    /// Bytes one phenotype's loaded values hold per load.
    pub(crate) phenotype_load_bytes: usize,
    /// Phenotype footers kept across loads for the whole run.
    pub(crate) kept_footer_bytes: usize,
    /// What one availability chunk load holds.
    pub(crate) availability_chunk_bytes: usize,
    /// Footer bytes of each shard the availability pass holds when its
    /// budget fits them all, in shard order.
    pub(crate) pass_footers: Vec<usize>,
    /// Loads the availability pass makes.
    pub(crate) availability_loads: usize,
}

/// What the genotype footers bound about the run's planned blocks, over
/// every planned chromosome.
#[derive(Debug, Clone, Default, PartialEq)]
pub(crate) struct BlockFootprint {
    /// Rows of the largest block.
    block_variants: usize,
    /// Upper bound on the blocks the plan forms.
    planned_blocks: usize,
    /// Upper bound on the stored uncompressed bytes of any one block.
    stored_bytes: u64,
    /// Per planned chromosome, the row groups one block's decode reads.
    row_group_decode: Vec<RowGroupDecode>,
}

impl BlockFootprint {
    /// Adds one planned chromosome: the rows of its largest block, a bound
    /// on the stored bytes of any of its blocks, the blocks it plans and the
    /// row groups one of its blocks decodes.
    pub(crate) fn add_chromosome(
        &mut self,
        block_rows: usize,
        block_bytes: u64,
        blocks: usize,
        decode: RowGroupDecode,
    ) {
        self.block_variants = self.block_variants.max(block_rows);
        self.stored_bytes = self.stored_bytes.max(block_bytes);
        self.planned_blocks = self.planned_blocks.saturating_add(blocks);
        self.row_group_decode.push(decode);
    }

    #[cfg(test)]
    pub(crate) fn block_variants(&self) -> usize {
        self.block_variants
    }

    #[cfg(test)]
    pub(crate) fn planned_blocks(&self) -> usize {
        self.planned_blocks
    }

    #[cfg(test)]
    pub(crate) fn stored_bytes(&self) -> u64 {
        self.stored_bytes
    }

    /// The most stored bytes of row groups decoding at once on `threads`
    /// threads, over every planned chromosome.
    #[cfg(test)]
    pub(crate) fn in_flight_bytes(&self, threads: usize) -> u64 {
        self.row_group_decode
            .iter()
            .map(|chrom| chrom.in_flight_bytes(threads))
            .max()
            .unwrap_or(0)
    }
}

/// The row groups of one planned chromosome as a block's decode reads
/// them.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct RowGroupDecode {
    /// Stored uncompressed bytes of the chromosome's largest row groups,
    /// largest first, as many as one block's segments read at most.
    largest_first: Vec<u64>,
}

impl RowGroupDecode {
    /// The `segments` largest of one chromosome's row-group stored `bytes`,
    /// when one block's segments read at most `segments` row groups.
    pub(crate) fn from_group_bytes(mut bytes: Vec<u64>, segments: usize) -> Self {
        let largest_first = |a: &u64, b: &u64| b.cmp(a);
        if segments == 0 {
            bytes.clear();
        } else if segments < bytes.len() {
            bytes.select_nth_unstable_by(segments - 1, largest_first);
            bytes.truncate(segments);
        }
        bytes.sort_unstable_by(largest_first);
        Self {
            largest_first: bytes,
        }
    }

    /// Stored bytes of the row groups decoding at once on `threads`
    /// threads: at most that many of a block's row groups, the largest.
    fn in_flight_bytes(&self, threads: usize) -> u64 {
        self.largest_first
            .iter()
            .take(threads.max(1))
            .fold(0u64, |total, &bytes| total.saturating_add(bytes))
    }
}

/// One named term of an estimate.
#[derive(Debug, Clone, Copy, PartialEq)]
struct Charge {
    name: &'static str,
    bytes: u64,
}

fn charge(name: &'static str, bytes: u64) -> Charge {
    Charge { name, bytes }
}

fn sum(charges: &[Charge]) -> u64 {
    charges
        .iter()
        .fold(0u64, |total, c| total.saturating_add(c.bytes))
}

/// An estimated peak: the allocator factor times the fixed charges plus
/// `width` times the allocator factor times the per-phenotype charges, each
/// product rounded up, so [`Self::bytes`] is exactly
/// `baseline_bytes + width * per_phenotype_bytes`.
#[derive(Debug, Clone, PartialEq)]
pub(crate) struct Estimate {
    fixed: Vec<Charge>,
    per_phenotype: Vec<Charge>,
    width: usize,
}

impl Estimate {
    pub(crate) fn bytes(&self) -> u64 {
        self.baseline_bytes()
            .saturating_add((self.width as u64).saturating_mul(self.per_phenotype_bytes()))
    }

    /// The fixed charges, allocator factor included.
    pub(crate) fn baseline_bytes(&self) -> u64 {
        allocated(sum(&self.fixed))
    }

    /// One phenotype's charges, allocator factor included.
    pub(crate) fn per_phenotype_bytes(&self) -> u64 {
        allocated(sum(&self.per_phenotype))
    }
}

/// `raw` times the allocator factor, rounded up.
fn allocated(raw: u64) -> u64 {
    ALLOCATOR_FACTOR.ceil_mul(raw)
}

/// The most raw bytes whose [`allocated`] charge is at most `bytes`, for
/// `bytes < u64::MAX`.
fn unallocated(bytes: u64) -> u64 {
    ALLOCATOR_FACTOR.floor_div(bytes)
}

impl fmt::Display for Estimate {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let terms = |charges: &[Charge]| {
            charges
                .iter()
                .map(|c| format!("{} {}", c.name, Mib(c.bytes)))
                .collect::<Vec<_>>()
                .join(" + ")
        };
        if self.per_phenotype.is_empty() {
            return write!(
                f,
                "{} = allocator factor {ALLOCATOR_FACTOR} x ({})",
                Gib(self.bytes()),
                terms(&self.fixed)
            );
        }
        write!(
            f,
            "{} = {} + {} x {}: allocator factor {ALLOCATOR_FACTOR} x ({}) and \
             {ALLOCATOR_FACTOR} x ({}) per phenotype",
            Gib(self.bytes()),
            Mib(self.baseline_bytes()),
            self.width,
            Mib(self.per_phenotype_bytes()),
            terms(&self.fixed),
            terms(&self.per_phenotype)
        )
    }
}

struct Mib(u64);

impl fmt::Display for Mib {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.1} MiB", self.0 as f64 / MIB as f64)
    }
}

struct Gib(u64);

impl fmt::Display for Gib {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{:.2} GiB", self.0 as f64 / GIB as f64)
    }
}

/// What a budget admits.
#[derive(Debug, Clone)]
pub(crate) struct BudgetedSlices {
    pub(crate) width: NonZeroUsize,
    /// Footer bytes the availability pass may hold.
    pub(crate) pass_scan_budget: usize,
    pub(crate) scan: Estimate,
    pub(crate) union_pass: Estimate,
}

/// An availability pass whose budget holds fewer footers than it reads.
#[derive(Debug, Clone, Copy, PartialEq)]
pub(crate) struct CappedPass {
    /// Shards the uncapped pass holds.
    pub(crate) shards: usize,
    /// Of those, the shards the capped pass cannot hold.
    pub(crate) unheld: usize,
    /// Footer bytes the shards it holds take.
    pub(crate) held_bytes: usize,
    /// At most this many opens past one per shard: an unheld shard is
    /// opened by every load that reads it.
    pub(crate) reopens: usize,
}

/// A budget the run cannot meet; refused before any work.
#[derive(Debug, Clone)]
pub(crate) enum BudgetError {
    /// The availability pass holding no footers.
    UnionPass { budget: u64, estimate: Estimate },
    /// The scan state no slice width changes.
    Baseline { budget: u64, estimate: Estimate },
    /// One phenotype per slice.
    WidthOne { budget: u64, estimate: Estimate },
}

impl fmt::Display for BudgetError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let (budget, what, estimate) = match self {
            Self::UnionPass { budget, estimate } => {
                (budget, "the phenotype availability pass", estimate)
            }
            Self::Baseline { budget, estimate } => (
                budget,
                "the scan state shared by every slice width",
                estimate,
            ),
            Self::WidthOne { budget, estimate } => (budget, "one phenotype per slice", estimate),
        };
        write!(
            f,
            "--memory-budget {} cannot fit {what}: estimated {estimate}",
            Gib(*budget)
        )
    }
}

impl std::error::Error for BudgetError {}

/// The estimate of one run shape.
pub(crate) struct SliceCostModel {
    shape: SliceShape,
}

impl SliceCostModel {
    pub(crate) fn new(shape: SliceShape) -> Self {
        Self { shape }
    }

    /// The scan's peak at `width` phenotypes per slice.
    pub(crate) fn scan(&self, width: usize) -> Estimate {
        Estimate {
            fixed: self.scan_fixed(),
            per_phenotype: self.per_phenotype(),
            width,
        }
    }

    /// The availability pass's peak holding `held_footer_bytes` of footers.
    pub(crate) fn union_pass(&self, held_footer_bytes: usize) -> Estimate {
        let s = &self.shape;
        let scopes = s.sample_set_sizes.len().max(1) as u64;
        Estimate {
            fixed: vec![
                charge("process", PROCESS_BYTES),
                charge("kept phenotype footers", s.kept_footer_bytes as u64),
                charge("held phenotype footers", held_footer_bytes as u64),
                charge("availability chunk", s.availability_chunk_bytes as u64),
                charge(
                    "availability counts",
                    (s.phenotypes as u64 * scopes * AVAILABILITY_COUNT_BYTES)
                        .saturating_add((scopes + 2) * bitmap_bytes(s.master_samples)),
                ),
            ],
            per_phenotype: Vec::new(),
            width: 0,
        }
    }

    /// The widest slice and the availability pass budget `budget` bytes
    /// admit. Refuses a budget the scan baseline, one phenotype per slice,
    /// or the availability pass holding no footers exceeds, in that order.
    /// The width is the widest whose scan estimate is at most `budget`.
    pub(crate) fn plan(&self, budget: u64) -> Result<BudgetedSlices, BudgetError> {
        let empty = self.scan(0);
        let base = empty.baseline_bytes();
        if base > budget {
            return Err(BudgetError::Baseline {
                budget,
                estimate: empty,
            });
        }
        let per_phenotype = empty.per_phenotype_bytes().max(1);
        let fits = (budget - base) / per_phenotype;
        let width = NonZeroUsize::new(fits.min(self.shape.phenotypes.max(1) as u64) as usize)
            .ok_or_else(|| BudgetError::WidthOne {
                budget,
                estimate: self.scan(1),
            })?;

        let floor = self.union_pass(0);
        if floor.bytes() > budget {
            return Err(BudgetError::UnionPass {
                budget,
                estimate: floor,
            });
        }
        // The footers the pass may hold beside its other charges: the most
        // whose allocated total stays within the budget.
        let room = unallocated(budget).saturating_sub(sum(&floor.fixed));
        let pass_scan_budget = DEFAULT_PASS_SCAN_BUDGET.min(room as usize);
        Ok(BudgetedSlices {
            width,
            pass_scan_budget,
            scan: self.scan(width.get()),
            union_pass: self.union_pass(pass_scan_budget.min(self.pass_footer_demand())),
        })
    }

    /// Footer bytes the uncapped availability pass holds.
    pub(crate) fn pass_footer_demand(&self) -> usize {
        self.shape
            .pass_footers
            .iter()
            .fold(0, |total, &bytes| total.saturating_add(bytes))
    }

    /// The availability pass under `pass_scan_budget`, when that holds
    /// fewer footers than the pass reads. Shards are held first-fit in shard
    /// order, as the phenotype table holds them.
    pub(crate) fn capped_pass(&self, pass_scan_budget: usize) -> Option<CappedPass> {
        if pass_scan_budget >= self.pass_footer_demand() {
            return None;
        }
        let mut held = 0usize;
        let unheld = self
            .shape
            .pass_footers
            .iter()
            .filter(|&&bytes| {
                let fits = held.saturating_add(bytes) <= pass_scan_budget;
                if fits {
                    held += bytes;
                }
                !fits
            })
            .count();
        Some(CappedPass {
            shards: self.shape.pass_footers.len(),
            unheld,
            held_bytes: held,
            reopens: unheld.saturating_mul(self.shape.availability_loads.saturating_sub(1)),
        })
    }

    /// The width below which the scan leaves workers idle: two phenotypes
    /// per thread, or every phenotype.
    pub(crate) fn preferred_min_width(&self) -> usize {
        self.shape
            .phenotypes
            .min(self.shape.threads.saturating_mul(2))
            .max(1)
    }

    fn scan_fixed(&self) -> Vec<Charge> {
        let s = &self.shape;
        let n_master = s.master_samples as u64;
        let sets = s.sample_set_sizes.len() as u64;
        let design = s.design_columns as u64;
        let largest_set = s.sample_set_sizes.iter().copied().max().unwrap_or(0) as u64;
        let scratch_per_sample = if s.binary_possible {
            (BINARY_SCRATCH_DESIGN_ROWS * design + BINARY_SCRATCH_VECTORS) * 8
        } else {
            QUANTITATIVE_SCRATCH_VECTORS * 8
        };
        let triplets = (s.phenotypes as u64)
            .saturating_mul(s.chromosomes as u64)
            .saturating_mul(sets);
        vec![
            charge("process", PROCESS_BYTES),
            charge("kept phenotype footers", s.kept_footer_bytes as u64),
            charge("covariates", n_master * design * 8 * (1 + sets)),
            self.decoded_blocks(),
            self.row_group_decode(),
            charge(
                "worker scratch",
                (s.threads as u64)
                    .saturating_mul(largest_set)
                    .saturating_mul(scratch_per_sample),
            ),
            charge(
                "control plane",
                triplets.saturating_mul(CONTROL_PLANE_BYTES_PER_TRIPLET),
            ),
        ]
    }

    /// Blocks the prefetch queue and the decode hold at once, never more
    /// than the plan forms: each block decoded at once is a distinct block
    /// of one slice's plan, which streams through one source in plan order,
    /// decoding each block once and dropped before the next slice starts
    /// (`streaming_runner::orchestrator`). Decode-ahead crosses chromosome
    /// ends, so the cap counts every planned chromosome's blocks. Each
    /// resident block has an identity map, and two more can be alive
    /// ([`EXTRA_IDENTITY_MAPS`]).
    fn decoded_blocks(&self) -> Charge {
        let s = &self.shape;
        let variants = s.blocks.block_variants as u64;
        let chunks = (s.master_samples as u64).div_ceil(1 << 16);
        let payload = DECODE_FACTOR
            .ceil_mul(s.blocks.stored_bytes)
            .saturating_add(variants * (decoded_variant_bytes() + 3 * chunks * CONTAINER_OVERHEAD));
        let resident = decoded_blocks_held(s.prefetch_depth).min(s.blocks.planned_blocks as u64);
        charge(
            "decoded blocks",
            resident.saturating_mul(payload).saturating_add(
                (resident + EXTRA_IDENTITY_MAPS).saturating_mul(variants * identity_entry_bytes()),
            ),
        )
    }

    /// The whole row groups the block being decoded reads at once, beside
    /// the block itself: its segments decode concurrently on the decode
    /// threads, one segment per row group, and each decodes its row group
    /// whole, then copies the rows the block keeps before dropping the rest
    /// (`RowGroupWithOffset::select_rows`). The prefetch worker decodes
    /// [`GWAS_DECODE_WIDTH`] blocks at a time, and one block's decode runs
    /// at most one segment per decode thread at once (genotype-io
    /// `map_in_order`, per call): that many of a block's largest row groups,
    /// per block decoding, bound them. Charged once, beside the held blocks,
    /// at the chromosome where it is largest.
    fn row_group_decode(&self) -> Charge {
        let s = &self.shape;
        let stored = s
            .blocks
            .row_group_decode
            .iter()
            .map(|chrom| chrom.in_flight_bytes(s.decode_threads))
            .max()
            .unwrap_or(0)
            .saturating_mul(GWAS_DECODE_WIDTH as u64);
        charge("row-group decode", DECODE_FACTOR.ceil_mul(stored))
    }

    fn per_phenotype(&self) -> Vec<Charge> {
        let s = &self.shape;
        let n_master = s.master_samples as u64;
        let sets = s.sample_set_sizes.len() as u64;
        let per_set_sample = s.design_columns as u64 * 8 + PAIR_BYTES_PER_SET_SAMPLE;
        let state = s
            .sample_set_sizes
            .iter()
            .map(|&size| n_master * PAIR_BYTES_PER_MASTER_SAMPLE + size as u64 * per_set_sample)
            .fold(s.phenotype_load_bytes as u64, u64::saturating_add);
        let row_bytes = std::mem::size_of::<crate::AssociationResult>() as u64 + ROW_HEAP_BYTES;
        vec![
            charge("phenotype state", state),
            charge(
                "LOCO offsets",
                if s.loco {
                    sets * n_master * LOCO_BYTES_PER_MASTER_SAMPLE
                } else {
                    0
                },
            ),
            charge(
                "staged rows",
                STAGED_BLOCKS * s.blocks.block_variants as u64 * sets * row_bytes,
            ),
        ]
    }
}

/// Decoded blocks alive at once: `depth + 2` with prefetch, one without.
/// A prefetch channel of capacity `depth` holds `depth` blocks; the worker
/// holds the [`GWAS_DECODE_WIDTH`] blocks it decodes together, which it is
/// either decoding or waiting to send, never both; the scan holds the one
/// it scores (`empiroar_genotype_io::block_prefetch`). The scan drops each
/// block at the end of its loop before it pulls the next
/// (`streaming_runner::orchestrator`, `scan_slice`), so depth 1, which
/// decodes on the scan's thread, holds one block.
fn decoded_blocks_held(prefetch_depth: usize) -> u64 {
    if prefetch_depth <= 1 {
        1
    } else {
        (prefetch_depth + GWAS_DECODE_WIDTH + 1) as u64
    }
}

/// Bytes of one decoded variant beside its bitmap payload: its struct
/// (three bitmap headers and its id) and its id's heap.
fn decoded_variant_bytes() -> u64 {
    std::mem::size_of::<empiroar_core::genetic_utils::ETXRoaringGenotype>() as u64
        + DECODED_VARIANT_HEAP_BYTES
}

/// Bytes of one variant's entry in one identity map: the larger of the
/// decoded map's and the scan's entry, its hash-table slots and control
/// byte, and its heap.
fn identity_entry_bytes() -> u64 {
    use empiroar_genotype_io::genetic_entity_repo::DecodedVariantIdentity;
    let entry = std::mem::size_of::<(String, DecodedVariantIdentity)>().max(std::mem::size_of::<(
        String,
        crate::vectorized_batch_processor::VariantIdentity,
    )>());
    IDENTITY_SLOTS_PER_ENTRY.ceil_mul(entry as u64 + 1) + IDENTITY_HEAP_BYTES
}

/// Upper bound on one roaring bitmap over `samples`: one bit per sample.
fn bitmap_bytes(samples: usize) -> u64 {
    (samples as u64).div_ceil(8)
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The `dev-c4` QT c-slope arm at one chromosome, which the baseline
    /// and the current code hold alike: 476 MiB observed.
    fn dev_c4_qt() -> SliceShape {
        SliceShape {
            phenotypes: 8,
            chromosomes: 1,
            master_samples: 50_000,
            sample_set_sizes: vec![50_000],
            design_columns: 21,
            threads: 8,
            blocks: arm_blocks(1),
            decode_threads: 8,
            prefetch_depth: 2,
            loco: false,
            binary_possible: false,
            phenotype_load_bytes: 50_000 * 33,
            kept_footer_bytes: 0,
            availability_chunk_bytes: 8 * 50_000 * 33,
            pass_footers: Vec::new(),
            availability_loads: 1,
        }
    }

    /// One chromosome planning `planned` blocks of `rows` rows and `bytes`
    /// stored bytes, decoded from row groups of `groups` stored bytes, at
    /// most `segments` of them per block.
    fn one_chromosome(
        rows: usize,
        bytes: u64,
        planned: usize,
        groups: &[u64],
        segments: usize,
    ) -> BlockFootprint {
        let mut blocks = BlockFootprint::default();
        blocks.add_chromosome(
            rows,
            bytes,
            planned,
            RowGroupDecode::from_group_bytes(groups.to_vec(), segments),
        );
        blocks
    }

    /// The `dev-c4` arms' blocks: `chromosomes` of 500 variants, one block
    /// each under the default 20,000-variant block, at the fixture's 13,941
    /// stored bytes per variant.
    fn arm_blocks(chromosomes: usize) -> BlockFootprint {
        let mut blocks = BlockFootprint::default();
        for _ in 0..chromosomes {
            blocks.add_chromosome(
                500,
                500 * 13_941,
                1,
                RowGroupDecode::from_group_bytes(Vec::new(), 0),
            );
        }
        blocks
    }

    fn scan_bytes(shape: SliceShape, width: usize) -> u64 {
        SliceCostModel::new(shape).scan(width).bytes()
    }

    /// Arms the constants were not fitted on: the SPA arms (`--binary-
    /// correction spa`, plain and forced; observed 577 and 576 MiB). They
    /// run without Firth, so the dense-Firth scratch is margin there.
    ///
    /// The other held-out arms cannot be compared. The baseline code kept
    /// each phenotype's state once per chromosome and preloaded every
    /// phenotype's values and LOCO offsets; slice-scoped state removed both, so the
    /// multi-chromosome QT, LOCO and width arms (for example
    /// `qt-p8-w8-c16-a1`, 1459 MiB) measure state the current code no
    /// longer holds. The estimate has not been re-checked against the current code.
    #[test]
    fn held_out_spa_arms_are_not_underestimated() {
        let mut shape = dev_c4_qt();
        shape.chromosomes = 2;
        shape.blocks = arm_blocks(2);
        shape.binary_possible = true;
        let estimate = SliceCostModel::new(shape).scan(8).bytes();
        for (arm, observed_mib) in [
            ("bt-p8-w8-c2-a1-spa", 577),
            ("bt-p8-w8-c2-a1-forced-spa", 576),
        ] {
            assert_not_below(arm, estimate, observed_mib);
        }
    }

    /// `estimate` is at least the `observed` peak; the margin is reported.
    fn assert_not_below(arm: &str, estimate: u64, observed_mib: u64) {
        let margin = estimate as f64 / MIB as f64 - observed_mib as f64;
        println!(
            "{arm}: estimated {}, observed {observed_mib} MiB, margin {margin:.1} MiB",
            Mib(estimate)
        );
        assert!(
            margin >= 0.0,
            "{arm}: {} < {observed_mib} MiB",
            Mib(estimate)
        );
    }

    #[test]
    fn the_single_chromosome_baseline_arm_is_not_underestimated() {
        assert_not_below("qt-p8-w8-c1-a1", scan_bytes(dev_c4_qt(), 8), 476);
    }

    /// Each charge grows with P, N, C and threads, so no term is mis-signed.
    #[test]
    fn the_estimate_is_monotonic_in_phenotypes_samples_chromosomes_and_threads() {
        let grow: [(&str, fn(&mut SliceShape, usize)); 4] = [
            ("P", |s, k| s.phenotypes = 8 * k),
            ("N", |s, k| {
                s.master_samples = 50_000 * k;
                s.sample_set_sizes = vec![50_000 * k];
            }),
            ("C", |s, k| {
                s.chromosomes = k;
                s.blocks = arm_blocks(k);
            }),
            ("threads", |s, k| s.threads = 8 * k),
        ];
        for loco in [false, true] {
            for binary_possible in [false, true] {
                for (name, set) in grow {
                    let mut previous = None;
                    for k in 1..=4 {
                        let mut shape = dev_c4_qt();
                        shape.loco = loco;
                        shape.binary_possible = binary_possible;
                        set(&mut shape, k);
                        let bytes = scan_bytes(shape, 8);
                        if let Some(previous) = previous {
                            assert!(bytes > previous, "{name} x{k}: {bytes} <= {previous}");
                        }
                        previous = Some(bytes);
                    }
                }
            }
        }
    }

    #[test]
    fn the_estimate_grows_with_width_and_with_each_sample_set() {
        let model = SliceCostModel::new(dev_c4_qt());
        assert!(model.scan(2).bytes() > model.scan(1).bytes());
        let mut three_sets = dev_c4_qt();
        three_sets.sample_set_sizes = vec![50_000; 3];
        assert!(scan_bytes(three_sets, 8) > scan_bytes(dev_c4_qt(), 8));
    }

    /// The width is the widest the budget fits, capped at P; one byte less
    /// than its estimate drops a phenotype.
    #[test]
    fn plan_picks_the_widest_slice_the_budget_fits() {
        let mut shape = dev_c4_qt();
        shape.phenotypes = 1000;
        let model = SliceCostModel::new(shape);
        let at_40 = model.scan(40).bytes();
        let plan = model.plan(at_40).expect("fits");
        assert_eq!(plan.width.get(), 40);
        assert!(plan.scan.bytes() <= at_40);
        assert_eq!(model.plan(at_40 - 2).expect("fits").width.get(), 39);
        assert_eq!(model.plan(u64::MAX / 4).expect("fits").width.get(), 1000);
    }

    #[test]
    fn plan_refuses_a_budget_below_the_baseline_naming_every_component() {
        let model = SliceCostModel::new(dev_c4_qt());
        let error = model.plan(100 * MIB).unwrap_err();
        assert!(matches!(error, BudgetError::Baseline { .. }), "{error}");
        let message = error.to_string();
        for name in [
            "--memory-budget 0.10 GiB",
            "process",
            "kept phenotype footers",
            "covariates",
            "decoded blocks",
            "row-group decode",
            "worker scratch",
            "control plane",
            "phenotype state",
            "LOCO offsets",
            "staged rows",
        ] {
            assert!(message.contains(name), "{name} missing from: {message}");
        }
    }

    /// The refusals and the first admitted width sit exactly on the
    /// recorded charges.
    #[test]
    fn the_refusal_boundaries_are_the_recorded_charges() {
        let model = SliceCostModel::new(dev_c4_qt());
        let baseline = model.scan(0).baseline_bytes();
        let one = model.scan(1).bytes();
        assert!(
            model.union_pass(0).bytes() <= one,
            "the availability pass fits"
        );
        assert!(matches!(
            model.plan(baseline - 1),
            Err(BudgetError::Baseline { .. })
        ));
        let width_one = model.plan(one - 1).unwrap_err();
        assert!(
            matches!(width_one, BudgetError::WidthOne { .. }),
            "{width_one}"
        );
        assert!(width_one.to_string().contains("one phenotype per slice"));
        assert_eq!(model.plan(one).expect("fits").width.get(), 1);
    }

    /// With an availability pass above the scan at width 1, the refusal and
    /// the first admitted budget sit exactly on that pass's allocated floor,
    /// which then leaves no footer room.
    #[test]
    fn the_availability_refusal_boundary_is_its_allocated_floor() {
        let mut shape = dev_c4_qt();
        shape.availability_chunk_bytes = 64 * GIB as usize;
        shape.pass_footers = vec![4 * MIB as usize];
        let model = SliceCostModel::new(shape);
        let floor = model.union_pass(0).bytes();
        assert!(
            floor > model.scan(1).bytes(),
            "the availability pass dominates"
        );
        assert!(matches!(
            model.plan(floor - 1),
            Err(BudgetError::UnionPass { .. })
        ));
        let plan = model.plan(floor).expect("fits");
        assert_eq!(plan.pass_scan_budget, 0);
        assert!(plan.union_pass.bytes() <= floor);
        let capped = model.capped_pass(0).expect("the footer does not fit");
        assert_eq!((capped.shards, capped.unheld), (1, 1));
    }

    /// The printed total is the two printed charges it sums.
    #[test]
    fn an_estimate_prints_the_two_recorded_charges_it_sums() {
        let scan = SliceCostModel::new(dev_c4_qt()).scan(3);
        let printed = scan.to_string();
        let sum = format!(
            "{} = {} + 3 x {}: allocator factor {ALLOCATOR_FACTOR} x (process ",
            Gib(scan.bytes()),
            Mib(scan.baseline_bytes()),
            Mib(scan.per_phenotype_bytes())
        );
        assert!(printed.starts_with(&sum), "{printed}");
        assert!(printed.ends_with(") per phenotype"), "{printed}");
    }

    /// A budget at the top of the byte range plans in bounded time: the
    /// rounding helpers do not step a byte at a time.
    #[test]
    fn a_saturated_budget_plans_promptly() {
        let (sent, received) = std::sync::mpsc::channel();
        std::thread::spawn(move || {
            let model = SliceCostModel::new(dev_c4_qt());
            let width = model.plan(u64::MAX).map(|plan| plan.width.get());
            let _ = sent.send((unallocated(u64::MAX), width.ok()));
        });
        let (raw, width) = received
            .recv_timeout(std::time::Duration::from_secs(5))
            .expect("plan(u64::MAX) returned within 5 s");
        assert_eq!(raw, (u128::from(u64::MAX) * 4 / 5) as u64);
        assert_eq!(width, Some(dev_c4_qt().phenotypes));
    }

    #[test]
    fn unallocated_is_the_inverse_bound_of_allocated() {
        for raw in 0..4_000u64 {
            assert_eq!(allocated(raw), (raw as f64 * 1.25).ceil() as u64, "{raw}");
        }
        for bytes in 0..4_000u64 {
            let largest = (0..=bytes)
                .rev()
                .find(|&raw| allocated(raw) <= bytes)
                .expect("0 always fits");
            assert_eq!(unallocated(bytes), largest, "{bytes}");
        }
        assert_eq!(allocated(u64::MAX), u64::MAX, "saturates");
        assert_eq!(allocated(unallocated(u64::MAX)), u64::MAX);
    }

    #[test]
    fn plan_refuses_a_budget_the_availability_pass_exceeds() {
        let mut shape = dev_c4_qt();
        shape.availability_chunk_bytes = 64 * GIB as usize;
        let model = SliceCostModel::new(shape);
        assert!(model.scan(1).bytes() < 32 * GIB, "the scan fits");
        let error = model.plan(32 * GIB).unwrap_err();
        assert!(matches!(error, BudgetError::UnionPass { .. }), "{error}");
        let message = error.to_string();
        for name in [
            "availability pass",
            "held phenotype footers",
            "availability chunk",
        ] {
            assert!(message.contains(name), "{name} missing from: {message}");
        }
    }

    /// The availability pass holds what the budget leaves beside its
    /// other charges, never more than the default; a budget that fits every
    /// footer keeps the default pass budget.
    #[test]
    fn the_availability_pass_budget_is_capped_by_the_memory_budget() {
        let mut shape = dev_c4_qt();
        shape.pass_footers = vec![GIB as usize; 3];
        let model = SliceCostModel::new(shape);
        let floor = sum(&model.union_pass(0).fixed);
        let half = floor + GIB + GIB / 2;
        let budget = allocated(half);
        let plan = model.plan(budget).expect("fits");
        assert!(plan.pass_scan_budget < 3 * GIB as usize);
        assert!(plan.pass_scan_budget >= (GIB + GIB / 2) as usize - 1);
        assert!(plan.union_pass.bytes() <= budget);
        assert!(
            model.union_pass(plan.pass_scan_budget + 1).bytes() > budget,
            "the pass holds the most footers the budget fits"
        );

        let roomy = model.plan(64 * GIB).expect("fits");
        assert_eq!(roomy.pass_scan_budget, DEFAULT_PASS_SCAN_BUDGET);
    }

    /// A budget admits exactly the widths whose scan estimate, the sum of
    /// the two recorded charges, it covers.
    #[test]
    fn the_planned_width_is_the_widest_whose_scan_estimate_fits() {
        let mut shape = dev_c4_qt();
        shape.phenotypes = 1_000;
        let model = SliceCostModel::new(shape);
        for width in [1, 2, 7, 999] {
            let fits = model.scan(width).bytes();
            assert_eq!(
                fits,
                model.scan(width).baseline_bytes()
                    + width as u64 * model.scan(width).per_phenotype_bytes()
            );
            for budget in [fits, model.scan(width + 1).bytes() - 1] {
                let plan = model.plan(budget).expect("fits");
                assert_eq!(plan.width.get(), width, "budget {budget}");
                assert_eq!(plan.scan.bytes(), fits);
            }
        }
    }

    /// A capped pass holds shards first-fit in shard order; each shard it
    /// cannot hold is opened by every availability load.
    #[test]
    fn a_capped_pass_counts_the_shards_it_cannot_hold_and_their_reopens() {
        let mut shape = dev_c4_qt();
        shape.pass_footers = vec![3, 5, 2, 4];
        shape.availability_loads = 3;
        let model = SliceCostModel::new(shape);
        assert_eq!(model.capped_pass(14), None, "every footer fits");
        assert_eq!(
            model.capped_pass(6),
            Some(CappedPass {
                shards: 4,
                unheld: 2,
                held_bytes: 5,
                reopens: 4
            }),
            "3 and 2 fit; 5 and 4 reopen on loads two and three"
        );
        assert_eq!(model.capped_pass(0).map(|pass| pass.unheld), Some(4));
    }

    /// A plan of at least as many blocks as the queue holds.
    fn many_blocks() -> SliceShape {
        let mut shape = dev_c4_qt();
        shape.blocks = one_chromosome(500, 500 * 13_941, 100, &[], 0);
        shape
    }

    /// A resident block's bitmap payload and per-variant bytes, and one
    /// identity map of its variants, at `dev_c4_qt`'s 500 variants of
    /// 13,941 stored bytes over one roaring chunk.
    fn arm_block_charges() -> (u64, u64) {
        let payload = DECODE_FACTOR.ceil_mul(500 * 13_941)
            + 500 * (decoded_variant_bytes() + 3 * CONTAINER_OVERHEAD);
        (payload, 500 * identity_entry_bytes())
    }

    /// The blocks are charged from the bytes the dataset stores: four
    /// resident blocks at depth 2, each with an identity map, and two more
    /// maps.
    #[test]
    fn decoded_blocks_come_from_the_stored_bytes() {
        let stored = SliceCostModel::new(many_blocks());
        let (payload, identities) = arm_block_charges();
        assert_eq!(stored.decoded_blocks().bytes, 4 * payload + 6 * identities);
        let mut sparse = many_blocks();
        sparse.blocks = one_chromosome(500, 500 * 200, 100, &[], 0);
        assert!(SliceCostModel::new(sparse).decoded_blocks().bytes < stored.decoded_blocks().bytes);
    }

    /// A plan of fewer blocks than the queue holds cannot have more
    /// decoded at once. Each resident block has an identity map and two
    /// more can be alive, so the maps are the resident blocks plus two.
    #[test]
    fn held_blocks_are_capped_at_the_blocks_the_plan_forms() {
        let (payload, identities) = arm_block_charges();
        for (depth, planned, blocks, maps) in [
            (2, 1, 1, 3),
            (2, 2, 2, 4),
            (2, 3, 3, 5),
            (2, 4, 4, 6),
            (2, 100, 4, 6),
            (1, 1, 1, 3),
            (1, 7, 1, 3),
        ] {
            let mut shape = dev_c4_qt();
            shape.prefetch_depth = depth;
            shape.blocks = one_chromosome(500, 500 * 13_941, planned, &[], 0);
            assert_eq!(
                SliceCostModel::new(shape).decoded_blocks().bytes,
                blocks * payload + maps * identities,
                "depth {depth}, {planned} planned block(s)"
            );
        }
    }

    /// The default 20,000-row block over 1,000-row row groups on 8 decode
    /// threads: of the 21 groups a block touches, 8 are read whole at once.
    /// Charged once; with the held blocks, which include the one being
    /// decoded, it covers that block's window and its 8 whole groups.
    #[test]
    fn the_row_group_decode_is_charged_once_at_the_decode_threads() {
        let mut shape = many_blocks();
        shape.blocks = one_chromosome(20_000, 20_000_000, 100, &[1_000_000; 40], 21);
        shape.decode_threads = 8;
        let model = SliceCostModel::new(shape.clone());
        let decode = model.row_group_decode().bytes;
        assert_eq!(decode, DECODE_FACTOR.ceil_mul(8 * 1_000_000));
        let held = decoded_blocks_held(shape.prefetch_depth);
        assert!(model.decoded_blocks().bytes + decode >= held * 20_000_000 + 8 * 1_000_000);

        shape.decode_threads = 1;
        assert_eq!(
            SliceCostModel::new(shape).row_group_decode().bytes,
            DECODE_FACTOR.ceil_mul(1_000_000),
            "a serial decode reads one group at a time"
        );
    }

    /// Prefetched blocks of one chromosome can sit beside the decode of the
    /// next, so the held blocks are charged at the largest window and the
    /// decode at the largest concurrent groups, each over every chromosome.
    #[test]
    fn the_held_blocks_and_the_decode_take_their_own_chromosome_maximum() {
        let mut shape = dev_c4_qt();
        let mut blocks = BlockFootprint::default();
        blocks.add_chromosome(
            500,
            5_000,
            1,
            RowGroupDecode::from_group_bytes(vec![2_500; 3], 3),
        );
        blocks.add_chromosome(
            500,
            1_000,
            1,
            RowGroupDecode::from_group_bytes(vec![10_000], 1),
        );
        shape.blocks = blocks;
        let model = SliceCostModel::new(shape);
        assert_eq!(model.shape.blocks.stored_bytes, 5_000, "chr1's window");
        assert_eq!(
            model.row_group_decode().bytes,
            DECODE_FACTOR.ceil_mul(10_000),
            "chr2's one 10,000-byte group, not chr1's three of 2,500"
        );
    }

    /// At most the decode threads' count of a block's row groups are in
    /// flight, so their charge is the largest groups' sum, not that many
    /// times the largest.
    #[test]
    fn the_row_group_decode_charges_the_largest_groups_in_flight() {
        let mut shape = dev_c4_qt();
        shape.decode_threads = 2;
        shape.blocks = one_chromosome(500, 5_000, 1, &[3_000, 10_000, 1_000, 5_000], 4);
        assert_eq!(
            SliceCostModel::new(shape).row_group_decode().bytes,
            DECODE_FACTOR.ceil_mul(10_000 + 5_000)
        );
    }

    /// A block touches at most `segments` row groups, so no more of them are
    /// kept, the largest first; none when it reads none.
    #[test]
    fn a_row_group_decode_keeps_the_largest_groups_a_block_reads() {
        let decode = |bytes: &[u64], segments| {
            RowGroupDecode::from_group_bytes(bytes.to_vec(), segments).largest_first
        };
        assert_eq!(decode(&[3, 9, 1, 7, 5], 3), [9, 7, 5]);
        assert_eq!(decode(&[3, 9, 1], 5), [9, 3, 1]);
        assert_eq!(decode(&[3, 9, 1], 0), Vec::<u64>::new());
        assert_eq!(decode(&[], 2), Vec::<u64>::new());
    }

    /// A decoded block, counted while alive.
    struct LiveBlock(std::sync::Arc<LiveCount>);

    #[derive(Default)]
    struct LiveCount {
        now: std::sync::atomic::AtomicU64,
        most: std::sync::atomic::AtomicU64,
    }

    impl LiveBlock {
        fn decoded(count: &std::sync::Arc<LiveCount>) -> Self {
            use std::sync::atomic::Ordering::SeqCst;
            let now = count.now.fetch_add(1, SeqCst) + 1;
            count.most.fetch_max(now, SeqCst);
            Self(std::sync::Arc::clone(count))
        }
    }

    impl Drop for LiveBlock {
        fn drop(&mut self) {
            self.0.now.fetch_sub(1, std::sync::atomic::Ordering::SeqCst);
        }
    }

    /// The GWAS scan's block source at each depth, the synchronous one at
    /// depth 1, drained by a consumer that drops each block before it pulls
    /// the next, as `scan_slice` does: the decoded blocks alive at once
    /// never pass the blocks the model holds, and reach them while the
    /// consumer holds its first block.
    #[test]
    fn the_held_blocks_are_what_the_gwas_block_source_holds() {
        use empiroar_genotype_io::genetic_entity_repo::BlockMetadata;
        use std::sync::atomic::Ordering::SeqCst;

        for depth in 1..=4 {
            let held = decoded_blocks_held(depth);
            let count = std::sync::Arc::new(LiveCount::default());
            let blocks: Vec<BlockMetadata> = (0..depth + 8)
                .map(|block_index| BlockMetadata {
                    row_groups: Vec::new(),
                    block_index,
                    total_variants: 0,
                    global_start_snp: 0,
                    global_end_snp: 0,
                    chromosome: "chr1".to_string(),
                })
                .collect();
            let decoded = std::sync::Arc::clone(&count);
            let mut source = crate::streaming_runner::PlannedBlockSource::decoding(
                blocks,
                depth,
                2,
                std::sync::Arc::new(move |_, _| Ok(LiveBlock::decoded(&decoded))),
            )
            .unwrap();

            let first = source.next_block().unwrap().expect("a first block");
            let deadline = std::time::Instant::now() + std::time::Duration::from_secs(30);
            while count.now.load(SeqCst) < held && std::time::Instant::now() < deadline {
                std::thread::sleep(std::time::Duration::from_millis(1));
            }
            assert_eq!(count.now.load(SeqCst), held, "depth {depth}: reached");
            drop(first);
            while let Some(block) = source.next_block().unwrap() {
                drop(block);
            }
            assert!(
                count.most.load(SeqCst) <= held,
                "depth {depth}: {} alive, {held} held",
                count.most.load(SeqCst)
            );
        }
    }

    #[test]
    fn decoded_blocks_held_are_depth_plus_two_with_prefetch_and_one_without() {
        assert_eq!(decoded_blocks_held(1), 1);
        assert_eq!(decoded_blocks_held(2), 4);
        assert_eq!(decoded_blocks_held(4), 6);
    }

    #[test]
    fn the_preferred_minimum_is_two_phenotypes_per_thread_or_every_phenotype() {
        let mut shape = dev_c4_qt();
        shape.phenotypes = 1000;
        assert_eq!(SliceCostModel::new(shape.clone()).preferred_min_width(), 16);
        shape.phenotypes = 5;
        assert_eq!(SliceCostModel::new(shape).preferred_min_width(), 5);
    }

    /// A size whose byte count does not fit `u64` is refused at parse time,
    /// in every spelling, including a fraction that rounds up to the bound
    /// and digits too many for any float.
    #[test]
    fn memory_budget_refuses_a_size_past_the_byte_range() {
        let too_many_digits = "9".repeat(400);
        for spelling in [
            "17179869184",
            "17179869184GiB",
            "17179869184g",
            "17179869183.99999999",
            too_many_digits.as_str(),
        ] {
            let refusal = spelling.parse::<MemoryBudget>().unwrap_err();
            assert!(
                refusal.contains("below 17179869184 GiB")
                    && refusal.contains("at least 17179869184 GiB after rounding"),
                "{spelling}: {refusal}"
            );
        }
        let largest: MemoryBudget = "17179869183".parse().expect("fits u64");
        assert_eq!(largest.bytes(|| None), Ok(17_179_869_183 << 30));
        let malformed = "-1".parse::<MemoryBudget>().unwrap_err();
        assert!(malformed.contains("below 17179869184"), "{malformed}");
    }

    /// `auto` over the largest detectable memory plans: its share fits u64.
    #[test]
    fn auto_with_the_most_detected_memory_plans() {
        let auto: MemoryBudget = "auto".parse().expect("auto");
        let budget = auto.bytes(|| Some(u64::MAX)).expect("detected");
        let model = SliceCostModel::new(dev_c4_qt());
        let plan = model.plan(budget).expect("fits");
        assert_eq!(plan.width.get(), dev_c4_qt().phenotypes);
    }

    #[test]
    fn a_ratio_multiplies_exactly_rounding_up_and_saturating() {
        assert_eq!(
            [0, 1, 4, 5, 13_941].map(|raw| DECODE_FACTOR.ceil_mul(raw)),
            [0, 2, 5, 7, 17_427]
        );
        assert_eq!(DECODE_FACTOR.ceil_mul(u64::MAX), u64::MAX);
        assert_eq!(DECODE_FACTOR.to_string(), "5/4");
    }

    #[test]
    fn memory_budget_parses_gib_and_auto() {
        let parse = |value: &str| value.parse::<MemoryBudget>().expect("valid");
        for spelling in ["48", "48G", "48g", "48GiB", "48gib", "48GIB", "48.0"] {
            assert_eq!(parse(spelling), parse("48"), "{spelling}");
            assert_eq!(parse(spelling).to_string(), "48GiB", "{spelling}");
        }
        assert_eq!(parse("AUTO").to_string(), "auto");
        for bad in [
            "0", "0.0", "-1", "+48", "1e3", "1E3G", ".5", "48.", "4.8.1", " 48", "48 ", "48 G",
            "nan", "inf", "48GB", "48M", "G", "GiB", "lots", "", "４８",
        ] {
            let error = bad.parse::<MemoryBudget>().expect_err(bad);
            assert!(!error.contains("memory"), "{error}");
        }
        for budget in ["auto", "48", "0.25"] {
            assert_eq!(
                parse(budget).to_string().parse::<MemoryBudget>(),
                Ok(parse(budget))
            );
        }
        let unread = || -> Option<u64> { panic!("a size reads no detected memory") };
        assert_eq!(parse("0.5").bytes(unread), Ok(GIB / 2));
        assert_eq!(parse("auto").bytes(|| Some(10 * GIB)), Ok(9 * GIB));
        assert!(parse("auto").bytes(|| None).is_err());
    }
}
