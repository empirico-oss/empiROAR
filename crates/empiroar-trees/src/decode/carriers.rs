//! The carrier walk: the only genotype decode primitive this crate uses.
//!
//! # A row's carriers are not the union of its mutations' carriers
//!
//! One planned row is one ALT of one site, and
//! [`PlannedRow::mutation_rows`](crate::plan::chrom_plan::PlannedRow::mutation_rows)
//! names the mutations whose derived state is that ALT. The obvious rule — walk
//! those mutations' sample lists and union the results — is correct only for a
//! site carrying a single mutation, which is most sites and none of the
//! interesting ones:
//!
//! * A mutation nested inside another *overwrites* it for the haplotypes below.
//!   tskit's own genotype semantics are to visit a site's mutations in table
//!   order and assign the derived state to every sample below the node, so the
//!   last write wins: a haplotype below an `A>T` mutation and below a nested
//!   `A>C` mutation is a `C`, and counting it on the `T` row inflates that row's
//!   allele count. Nothing downstream can notice — the row is still biallelic and
//!   its MAC is still plausible — which is why this is resolved here rather than
//!   checked later.
//! * Two mutations of the *same* state on one lineage (a recurrent mutation) both
//!   cover a haplotype. Adding up carrier visits then makes one haplotype look
//!   like two, and a het is written as an alt-hom.
//!
//! Both disappear once each haplotype's *final* state is resolved before anything
//! is counted, which is what [`CarrierWalk`] does.
//!
//! A mutation back to the ancestral state — a **reversion** — is the third shape,
//! and it reaches this walk like any other. What it does not have is a row of its
//! own: [`crate::plan::alleles::split_site`] drops it, because a REF equal to its
//! own ALT is not a variant. It stays in the mutation table, and the walk's
//! mutation range is taken from *there* rather than from the mutations a row names
//! (see below), so a reversion is visited regardless, its ordinal's `carries_alt`
//! flag is left `false`, and every haplotype whose final state it decides is
//! skipped — correctly a carrier of no ALT at that site.
//!
//! **That is why there is no subtraction step.** A reverted haplotype is never
//! counted onto a row and then taken back off it: the walk resolves each
//! haplotype's final state *before* anything is counted, so a reversion is just a
//! nested mutation to a third state that happens to equal the REF, and the single
//! ordering rule above covers it with nothing added. `a_reversion_takes_its_
//! carriers_off_the_row_it_reverts` and
//! `a_nested_mutation_takes_its_carriers_off_the_overridden_row` exercise the same
//! mechanism, which is the point.
//!
//! # Where recency comes from
//!
//! From the mutation table's order, not from [`RawMutation::parent`]: tskit sorts
//! mutations within a site parents before children, so among the mutations
//! covering a haplotype the last one in table order is the most recent. Following
//! `parent` would mean rebuilding the mutation forest to learn what the table's
//! order already states, and would still need the tree to decide which haplotypes
//! each mutation covers.
//!
//! # Why one row's decode reads the whole site
//!
//! A mutation belonging to a *different* ALT of the same site still overrides, and
//! so does one belonging to no ALT at all, so the walk reads the site's entire
//! mutation range — contiguous, because the table is sorted by site, and derived
//! from the table rather than from what the plan named, which is what makes a
//! reversion reachable — and marks which of those mutations belong to the row being
//! decoded. Decoding a *k*-ALT site row by row therefore walks it *k* times. `k`
//! is 1 for the overwhelming majority of sites and a small number otherwise, and
//! that is a better trade than caching a decoded site inside a reusable walker:
//! such a cache is keyed on a site row, and a stale hit — the same walker reused
//! against another tree sequence — would be silently wrong genotypes rather than
//! a slow run.
//!
//! # Cost
//!
//! Per row, `O(c log c)` time and `O(c)` scratch, where `c` is the number of
//! carrier visits at the site: the sum over the site's mutations of the samples
//! below each one. Nothing is proportional to the cohort. In particular there is
//! no `vec![0u8; num_individuals]` to count copies into: at 500k individuals and
//! 10M rows, clearing that array would be 5e12 byte writes and would dwarf the
//! walks it serves. Grouping haplotypes by individual is done by sorting the
//! visit list instead, which under a real cohort's site frequency spectrum is a
//! sort of a handful of elements.
//!
//! [`RawMutation::parent`]: crate::trees::handle::RawMutation::parent

use std::mem;
use std::ops::Range;
use std::sync::Arc;

use crate::error::{Result, TreesError};
use crate::plan::chrom_plan::PlannedRow;
use crate::plan::ploidy::{SampleColumns, PLOIDY};
use crate::trees::cursor::TreeCursor;
use crate::trees::handle::TreeSeqHandle;

/// One individual's ALT dosage on one row.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct CarrierColumn {
    /// The genotype column, which is the diploid individual.
    pub column: u32,
    /// How many of that individual's haplotypes have this row's ALT as their
    /// final state: 1 for a het, 2 for an alt-hom. Never 0 — a non-carrier is
    /// absent from the list rather than present with a zero, which is what keeps
    /// the output proportional to the carriers.
    pub copies: u8,
}

/// A reusable carrier walk.
///
/// One per batch worker, not one per row: the buffers are the whole point, and a
/// walk that allocated them per row would spend more time in the allocator than
/// in tskit at the singleton-heavy end of the frequency spectrum. Holds the
/// [`SampleColumns`] rather than taking it per call so that the column map used
/// to decode genotypes cannot differ from the one that produced
/// `get_sample_ids`.
#[derive(Debug)]
pub struct CarrierWalk {
    columns: Arc<SampleColumns>,
    /// One entry per carrier visit: the haplotype slot (`column * PLOIDY +
    /// haplotype`) and the visiting mutation's ordinal within its site. Sorted in
    /// place, so a haplotype's final state is the last entry of its slot's run.
    visits: Vec<(u32, u32)>,
    /// Indexed by mutation ordinal within the site: whether that mutation carries
    /// the ALT of the row being decoded. A mutation that does not still overrides,
    /// which is why they are all walked and only the winner is tested.
    carries_alt: Vec<bool>,
    /// The result, ascending by column.
    carriers: Vec<CarrierColumn>,
}

impl CarrierWalk {
    pub fn new(columns: Arc<SampleColumns>) -> Self {
        Self {
            columns,
            visits: Vec::new(),
            carries_alt: Vec::new(),
            carriers: Vec::new(),
        }
    }

    /// The column map every decoded row is indexed against.
    pub fn columns(&self) -> &SampleColumns {
        &self.columns
    }

    /// The individuals carrying `row`'s ALT, ascending by column.
    ///
    /// `cursor` must already be on the tree whose interval contains the row's
    /// site; seeking belongs to the source that owns the cursor, since a batch
    /// seeks once and then streams forward through many sites. That the caller got
    /// it right is checked rather than assumed: reading a site from the wrong tree
    /// yields carriers that are plausible but wrong, which is precisely the failure
    /// [`TreesError::CursorDesync`] exists to make loud.
    ///
    /// The returned slice borrows this walk's scratch and is invalidated by the
    /// next call.
    pub fn carriers_for_row(
        &mut self,
        handle: &TreeSeqHandle,
        cursor: &TreeCursor<'_>,
        row: PlannedRow<'_>,
    ) -> Result<&[CarrierColumn]> {
        let site = handle.site(row.site_row).ok_or_else(|| TreesError::Tskit {
            context: format!(
                "reading site table row {} of {} for bp {}",
                row.site_row,
                handle.origin().display(),
                row.pos
            ),
            source: "the site table is shorter than the plan's own site rows".into(),
        })?;
        ensure_tree_covers(cursor, site.position, row.pos)?;

        // A haplotype slot is `column * PLOIDY + haplotype`, so the check that it
        // fits `u32` is a property of the cohort, not of the row — done once per
        // row rather than once per carrier. A cohort this large is already
        // unrepresentable: ROAR bitmaps index columns with `u32`.
        let haplotypes = self.columns.num_haplotypes();
        u32::try_from(haplotypes).map_err(|_| TreesError::Config {
            detail: format!(
                "{haplotypes} haplotype slots do not fit a u32, so they cannot index a ROAR \
                 bitmap"
            ),
        })?;

        let mutations = site_mutation_range(handle, row.site_row, row.mutation_rows)?;

        self.carries_alt.clear();
        self.carries_alt.resize(mutations.len(), false);
        for mutation_row in row.mutation_rows {
            let ordinal = usize::try_from(*mutation_row)
                .ok()
                .and_then(|m| m.checked_sub(mutations.start))
                .filter(|o| *o < mutations.len())
                .ok_or_else(|| TreesError::Tskit {
                    context: format!(
                        "locating mutation table row {mutation_row} among the mutations of site \
                         row {}",
                        row.site_row
                    ),
                    source: "the plan names a mutation outside its own site's mutation range"
                        .into(),
                })?;
            self.carries_alt[ordinal] = true;
        }

        self.visits.clear();
        for (ordinal, mutation_row) in mutations.clone().enumerate() {
            let mutation = handle
                .mutation(mutation_row)
                .ok_or_else(|| short_mutation_table(mutation_row))?;
            let ordinal = ordinal as u32;
            for node in cursor.carriers(mutation.node)? {
                let (column, haplotype) = self.columns.column_of(node).ok_or_else(|| {
                    // Unreachable rather than skippable: a node in a tree's sample
                    // list is by definition a sample node, so a miss means the
                    // column map describes a different tree sequence than the
                    // cursor walks. Skipping it quietly would drop real carriers.
                    // `Config` and not a new variant: the fault is the pairing of
                    // two inputs, which is what that variant already names.
                    TreesError::Config {
                        detail: format!(
                            "node {node} appears in the sample list below mutation row \
                             {mutation_row} but is not a sample column; the column map and the \
                             tree cursor must come from the same tree sequence"
                        ),
                    }
                })?;
                let slot = (column as u32) * (PLOIDY as u32) + u32::from(haplotype);
                self.visits.push((slot, ordinal));
            }
        }

        // Ascending by slot, and within a slot ascending by mutation ordinal, so
        // the last entry of each slot's run is the mutation that decided that
        // haplotype's state. Unstable is enough: the key is a total order, since a
        // mutation visits a haplotype at most once.
        self.visits.sort_unstable();

        self.carriers.clear();
        let mut visit = 0;
        while visit < self.visits.len() {
            let slot = self.visits[visit].0;
            let mut last = visit;
            while last + 1 < self.visits.len() && self.visits[last + 1].0 == slot {
                last += 1;
            }
            let winner = self.visits[last].1 as usize;
            visit = last + 1;
            if !self.carries_alt[winner] {
                continue;
            }
            let column = slot / (PLOIDY as u32);
            match self.carriers.last_mut() {
                // Slots ascend, so a column's haplotypes are adjacent and the
                // entry to extend is always the last one.
                Some(entry) if entry.column == column => entry.copies += 1,
                _ => self.carriers.push(CarrierColumn { column, copies: 1 }),
            }
            debug_assert!(
                self.carriers
                    .last()
                    .is_some_and(|e| e.copies as usize <= PLOIDY),
                "a diploid individual cannot carry more than {PLOIDY} copies; a slot was counted \
                 twice"
            );
        }

        Ok(&self.carriers)
    }

    /// Bytes of scratch this walk holds, by capacity.
    ///
    /// Exposed so a test can assert the buffers stop growing: their whole purpose
    /// is to be bounded by the widest site seen rather than by the number of rows
    /// decoded.
    pub fn heap_bytes(&self) -> usize {
        self.visits.capacity() * mem::size_of::<(u32, u32)>()
            + self.carries_alt.capacity()
            + self.carriers.capacity() * mem::size_of::<CarrierColumn>()
    }
}

/// Confirm `cursor` is on the tree whose interval contains `position`.
///
/// One comparison per row against the failure it prevents: a source that
/// advanced its cursor one tree too far, or not far enough, would decode every
/// following site from a tree in which its mutation's node means different
/// carriers — see `fixtures::three_tree_diploid_cohort`, which re-pairs
/// its clades at each breakpoint precisely so that mistake is visible. Named in
/// prose rather than linked: `fixtures` is behind a non-default feature, so a
/// default documentation build has no such item.
fn ensure_tree_covers(cursor: &TreeCursor<'_>, position: f64, pos: u32) -> Result<()> {
    let (left, right) = cursor.interval();
    if left <= position && position < right {
        return Ok(());
    }
    Err(TreesError::CursorDesync {
        expected_bp: pos,
        got_interval: (left, right),
    })
}

/// The mutation table rows belonging to one site.
///
/// Found by expanding from a mutation the plan already named rather than by
/// searching: the table is sorted by site, so a site's mutations are contiguous,
/// and the walk has to visit all of them anyway. That makes this `O(mutations at
/// the site)` with two extra table reads, and it cannot disagree with the plan
/// about which site a row came from — the anchor is checked.
fn site_mutation_range(
    handle: &TreeSeqHandle,
    site_row: usize,
    mutation_rows: &[u32],
) -> Result<Range<usize>> {
    let anchor = *mutation_rows.first().ok_or_else(|| TreesError::Tskit {
        context: format!("reading the mutations of site row {site_row}"),
        source: "a planned row has no mutations, though an ALT exists only because a mutation \
                 created it"
            .into(),
    })?;
    let anchor = usize::try_from(anchor).map_err(|_| short_mutation_table(usize::MAX))?;
    let site_id = i32::try_from(site_row).map_err(|_| TreesError::Tskit {
        context: format!("site table row {site_row} does not fit a tskit id"),
        source: "tskit table ids are i32".into(),
    })?;

    let anchor_site = handle
        .mutation(anchor)
        .ok_or_else(|| short_mutation_table(anchor))?
        .site;
    if anchor_site != site_id {
        return Err(TreesError::Tskit {
            context: format!(
                "reading the mutations of site row {site_row} from {}",
                handle.origin().display()
            ),
            source: format!(
                "the plan puts mutation row {anchor} at site {site_row}, but the table puts it at \
                 site {anchor_site}; the plan was built from a different tree sequence"
            )
            .into(),
        });
    }

    let mut start = anchor;
    while start > 0 {
        let previous = handle
            .mutation(start - 1)
            .ok_or_else(|| short_mutation_table(start - 1))?;
        if previous.site != site_id {
            break;
        }
        start -= 1;
    }
    let mut end = anchor + 1;
    let num_mutations = handle.num_mutations();
    while end < num_mutations {
        let next = handle
            .mutation(end)
            .ok_or_else(|| short_mutation_table(end))?;
        if next.site != site_id {
            break;
        }
        end += 1;
    }
    Ok(start..end)
}

fn short_mutation_table(row: usize) -> TreesError {
    TreesError::Tskit {
        context: format!("reading mutation table row {row}"),
        source: "the mutation table is shorter than its own row count".into(),
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::plan::chroms::ChromSpec;
    use crate::plan::PlanPolicy;

    /// Decode every row of a plan into `(bp, ref, alt, carriers)`, seeking a fresh
    /// cursor per row.
    ///
    /// Per row rather than one streaming cursor because these tests are about the
    /// walk, not about cursor management: a fresh seek is the shape that cannot
    /// accidentally pass by having advanced correctly.
    fn decode_all(
        handle: &TreeSeqHandle,
        chrom: &str,
        length: f64,
    ) -> Vec<(u32, String, String, Vec<CarrierColumn>)> {
        let spec = ChromSpec::single(chrom, length).expect("canonical label");
        let plan =
            crate::plan::chrom_plan::ChromPlan::build(handle, &spec, chrom, &PlanPolicy::default())
                .expect("the fixture plans");
        let mut walk = CarrierWalk::new(plan.shared_sample_columns());
        plan.rows()
            .map(|row| {
                let position = handle.site(row.site_row).expect("site row").position;
                let mut cursor =
                    TreeCursor::at_position(handle, position, row.pos).expect("seek to the site");
                assert!(cursor.advance(), "the sought tree is handed out first");
                let carriers = walk
                    .carriers_for_row(handle, &cursor, row)
                    .expect("decodable")
                    .to_vec();
                (
                    row.pos,
                    row.ref_allele().to_string(),
                    row.alt_allele().to_string(),
                    carriers,
                )
            })
            .collect()
    }

    fn het(column: u32) -> CarrierColumn {
        CarrierColumn { column, copies: 1 }
    }

    fn alt_hom(column: u32) -> CarrierColumn {
        CarrierColumn { column, copies: 2 }
    }

    /// The correctness anchor for the crate: every genotype of the three-tree
    /// fixture, against the carriers its doc comment writes down.
    #[test]
    fn every_row_of_the_three_tree_fixture_decodes_to_its_documented_carriers() {
        let handle = fixtures::three_tree_diploid_cohort();
        let decoded = decode_all(&handle, "chr1", 300.0);
        let expected = vec![
            // 10.0 A>T on node 8: samples 0 and 1, so individual 0 is an alt-hom.
            (10u32, "A", "T", vec![alt_hom(0)]),
            // 50.0 C>G on node 3: one haplotype of individual 1.
            (50, "C", "G", vec![het(1)]),
            // 110.0 G>A on node 10, which pairs samples 0 and 2 in tree 1 only.
            (110, "G", "A", vec![het(0), het(1)]),
            // 150.0 T>C on node 1.
            (150, "T", "C", vec![het(0)]),
            // 210.0 A>G on node 12, which pairs samples 0 and 3 in tree 2 only.
            (210, "A", "G", vec![het(0), het(1)]),
            // 250.0 C>T on node 5.
            (250, "C", "T", vec![het(2)]),
        ];
        let expected: Vec<_> = expected
            .into_iter()
            .map(|(pos, r, a, carriers)| (pos, r.to_string(), a.to_string(), carriers))
            .collect();
        assert_eq!(decoded, expected);
    }

    /// The re-pairing in the fixture exists so that reading a site from the wrong
    /// tree is visible. Both halves are asserted: that the wrong tree really would
    /// have given a different answer, and that the walk refuses to give it.
    #[test]
    fn decoding_a_site_from_the_wrong_tree_is_refused_and_would_have_changed_the_answer() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", 300.0).expect("canonical label");
        let plan = crate::plan::chrom_plan::ChromPlan::build(
            &handle,
            &spec,
            "chr1",
            &PlanPolicy::default(),
        )
        .expect("the fixture plans");
        // bp 110 is the site on node 10, which exists only in tree 1.
        let row = plan
            .rows()
            .find(|r| r.pos == 110)
            .expect("the fixture has a site at 110");
        let node = handle
            .mutation(row.mutation_rows[0] as usize)
            .expect("mutation row")
            .node;

        let right_tree = {
            let mut cursor = TreeCursor::at_position(&handle, 110.0, 110).expect("seek");
            assert!(cursor.advance());
            let mut carriers: Vec<i32> = cursor.carriers(node).expect("sample list").collect();
            carriers.sort_unstable();
            carriers
        };
        let mut wrong = TreeCursor::at_position(&handle, 10.0, 10).expect("seek");
        assert!(wrong.advance());
        let wrong_tree = {
            let mut carriers: Vec<i32> = wrong.carriers(node).expect("sample list").collect();
            carriers.sort_unstable();
            carriers
        };
        assert_ne!(
            right_tree, wrong_tree,
            "the fixture must re-pair its clades, or this test proves nothing"
        );

        let mut walk = CarrierWalk::new(plan.shared_sample_columns());
        let err = walk
            .carriers_for_row(&handle, &wrong, row)
            .expect_err("the tree does not contain the site");
        assert!(
            matches!(
                err,
                TreesError::CursorDesync {
                    expected_bp: 110,
                    ..
                }
            ),
            "{err}"
        );
    }

    /// A multiallelic site's rows must each get their own ALT's carriers, and the
    /// mutation table order of that fixture is deliberately not the ALT order.
    #[test]
    fn each_alt_of_a_multiallelic_site_gets_only_its_own_carriers() {
        let handle = fixtures::multiallelic_diploid_cohort();
        let decoded = decode_all(&handle, "chr1", 100.0);
        assert_eq!(
            decoded
                .iter()
                .map(|(pos, r, a, carriers)| (*pos, r.as_str(), a.as_str(), carriers.clone()))
                .collect::<Vec<_>>(),
            vec![
                (20, "A", "C", vec![het(2)]),
                (20, "A", "G", vec![alt_hom(0)]),
                (20, "A", "T", vec![alt_hom(1)]),
                (60, "C", "T", vec![het(0)]),
            ]
        );
    }

    /// The ordering rule. A nested mutation to a third state takes its haplotypes
    /// away from the row of the mutation it descends from; the union-of-carriers
    /// implementation would report individual 1 as an alt-hom on the `A>T` row.
    #[test]
    fn a_nested_mutation_takes_its_carriers_off_the_overridden_row() {
        let handle = fixtures::nested_mutation_diploid_cohort();
        let decoded = decode_all(&handle, "chr1", 100.0);
        let (pos, ref_allele, alt_allele, carriers) = &decoded[1];
        assert_eq!(
            (*pos, ref_allele.as_str(), alt_allele.as_str()),
            (10, "A", "T")
        );
        assert_eq!(
            carriers,
            &vec![alt_hom(0)],
            "individual 1's haplotypes ended up C, not T"
        );
        let (_, _, alt_allele, carriers) = &decoded[0];
        assert_eq!(alt_allele, "C");
        assert_eq!(carriers, &vec![alt_hom(1)]);
    }

    /// The same ordering rule, applied to a mutation whose derived state *is* the
    /// ancestral one. Structurally a reversion is a nested mutation to a third
    /// state; the third state merely happens to be the REF, so the row it would
    /// have owned does not exist and the haplotypes it wins are carriers of
    /// nothing.
    ///
    /// All four shapes the fixture carries are asserted at once, because what the
    /// walk has to get right is the same in each and the fixture's value is that it
    /// holds them side by side.
    #[test]
    fn a_reversion_takes_its_carriers_off_the_row_it_reverts() {
        let handle = fixtures::reverting_mutation_cohort();
        let decoded = decode_all(&handle, "chr1", 100.0);
        assert_eq!(
            decoded
                .iter()
                .map(|(pos, r, a, carriers)| (*pos, r.as_str(), a.as_str(), carriers.clone()))
                .collect::<Vec<_>>(),
            vec![
                // Individual 1 lies below the A>T mutation and below the reversion,
                // so its haplotypes ended up A. A union of the T row's own
                // mutation's carriers reports it as a second alt-hom.
                (10, "A", "T", vec![alt_hom(0)]),
                // The reversion here is below no other mutation, so it reverts
                // nothing -- and must cost this row nothing either.
                (50, "C", "T", vec![alt_hom(0)]),
                // Two ALTs and a reversion that is neither of them: individual 1 is
                // absent from both rows, not moved onto the other one.
                (70, "A", "C", vec![alt_hom(2), alt_hom(3)]),
                (70, "A", "T", vec![alt_hom(0)]),
            ]
        );
        assert!(
            decoded.iter().all(|(pos, ..)| *pos != 30),
            "the site whose only mutation is a reversion segregates nothing and has no row"
        );
    }

    /// The mechanism the case above rests on, asserted directly: the walk's mutation
    /// range comes from the *mutation table*, not from what the plan named, so a
    /// reversion is visited even though no row claims it. Were the range derived
    /// from `mutation_rows` instead, the reversion would never be seen, its
    /// haplotypes would keep the reverted mutation as their winner, and the row
    /// above would gain a carrier back.
    #[test]
    fn a_rows_mutation_range_covers_the_reversion_no_row_names() {
        let handle = fixtures::reverting_mutation_cohort();
        let spec = ChromSpec::single("chr1", 100.0).expect("canonical label");
        let plan = crate::plan::chrom_plan::ChromPlan::build(
            &handle,
            &spec,
            "chr1",
            &PlanPolicy::default(),
        )
        .expect("the fixture plans");
        let row = plan.row(0).expect("the row at bp 10");
        assert_eq!(
            row.mutation_rows,
            [0],
            "the plan names the ALT's mutation only"
        );
        assert_eq!(
            site_mutation_range(&handle, row.site_row, row.mutation_rows).expect("range"),
            0..2,
            "the reversion at mutation row 1 is walked regardless"
        );
    }

    /// A recurrent mutation of the same state covers a haplotype twice. Counting
    /// visits instead of resolving final states turns that het into an alt-hom.
    #[test]
    fn a_recurrent_mutation_does_not_count_a_haplotype_twice() {
        let handle = fixtures::nested_mutation_diploid_cohort();
        let decoded = decode_all(&handle, "chr1", 100.0);
        let (pos, ref_allele, alt_allele, carriers) = &decoded[2];
        assert_eq!(
            (*pos, ref_allele.as_str(), alt_allele.as_str()),
            (50, "G", "A")
        );
        assert_eq!(
            carriers,
            &vec![het(2)],
            "one haplotype covered by two mutations is still one copy"
        );
    }

    /// A plan may name a mutation that belongs to a *later* site while still
    /// anchoring on one of its own, which passes the anchor check and only shows up
    /// when the row's mutations are mapped onto the site's range. The ordinal that
    /// maps them is used to index `carries_alt` directly, so the bound on it is what
    /// stands between a malformed plan and an out-of-bounds panic: an ordinal equal
    /// to the range's length must be rejected, not accepted and then indexed.
    #[test]
    fn a_row_naming_a_mutation_one_past_its_sites_range_is_an_error_not_a_panic() {
        let handle = fixtures::nested_mutation_diploid_cohort();
        let spec = ChromSpec::single("chr1", 100.0).expect("canonical label");
        let plan = crate::plan::chrom_plan::ChromPlan::build(
            &handle,
            &spec,
            "chr1",
            &PlanPolicy::default(),
        )
        .expect("plan");
        let rows: Vec<_> = plan.rows().collect();
        let row = rows
            .iter()
            .find(|r| r.site_row == 0)
            .expect("the fixture has a site at row 0");

        // Site 0 owns mutation rows 0 and 1, so 2 is the first ordinal past the end
        // -- and it is a real mutation row, at site 1, which is what keeps the anchor
        // check quiet. Anchoring on 0 is what makes the range 0..2 rather than an
        // error about a foreign anchor.
        let mut malformed = *row;
        malformed.mutation_rows = &[0, 2];
        assert_eq!(
            site_mutation_range(&handle, 0, malformed.mutation_rows).expect("range"),
            0..2,
            "the anchor is one of site 0's own mutations, so the range must resolve"
        );

        let mut cursor = TreeCursor::at_position(&handle, 10.0, 10).expect("seek");
        assert!(cursor.advance());
        let mut walk = CarrierWalk::new(plan.shared_sample_columns());
        let err = walk
            .carriers_for_row(&handle, &cursor, malformed)
            .expect_err("mutation row 2 is outside site 0's range");
        assert!(matches!(err, TreesError::Tskit { .. }), "{err}");
        assert!(
            err.to_string()
                .contains("outside its own site's mutation range"),
            "{err}"
        );
    }

    /// Three mutations of one derived state over a single haplotype. The run scan
    /// has to walk a slot's visits to the *end* to find the mutation that decided
    /// that haplotype's state, and to leave nothing of the run behind: a scan that
    /// stopped one short would resolve the tail as a second run of the same slot and
    /// count the haplotype twice, turning this het into an alt-hom.
    ///
    /// Two visits cannot show this -- stopping one short of a two-visit run still
    /// lands on its last entry -- which is why it takes its own fixture.
    #[test]
    fn a_haplotype_mutated_three_times_is_still_one_copy() {
        let handle = fixtures::thrice_mutated_site_cohort();
        let decoded = decode_all(&handle, "chr1", 100.0);
        assert_eq!(decoded.len(), 1, "four mutations of one state are one row");
        let (pos, ref_allele, alt_allele, carriers) = &decoded[0];
        assert_eq!(
            (*pos, ref_allele.as_str(), alt_allele.as_str()),
            (10, "G", "A")
        );
        assert_eq!(
            carriers,
            &vec![het(0), het(1)],
            "one haplotype is one copy however many mutations cover it"
        );
    }

    /// The site's whole mutation range is what the ordering rule needs, and it is
    /// derived from the plan's anchor rather than searched for, so the boundary
    /// cases (first and last site of the table) are asserted directly.
    #[test]
    fn a_sites_mutation_range_is_found_from_any_of_its_own_mutations() {
        let handle = fixtures::nested_mutation_diploid_cohort();
        assert_eq!(site_mutation_range(&handle, 0, &[0]).expect("site 0"), 0..2);
        assert_eq!(site_mutation_range(&handle, 0, &[1]).expect("site 0"), 0..2);
        assert_eq!(site_mutation_range(&handle, 1, &[3]).expect("site 1"), 2..4);
    }

    /// A plan built from another tree sequence points its rows at mutations that
    /// sit at different sites. That is a fingerprint-level mistake, but the walk
    /// must not decode a plausible row out of it.
    #[test]
    fn a_mutation_anchor_at_the_wrong_site_is_an_error() {
        let handle = fixtures::nested_mutation_diploid_cohort();
        let err = site_mutation_range(&handle, 0, &[3]).expect_err("mutation 3 is at site 1");
        assert!(matches!(err, TreesError::Tskit { .. }));
        assert!(err.to_string().contains("different tree sequence"), "{err}");
    }

    /// The buffers exist to be bounded by the widest site, not by the run. If they
    /// grew per row, a whole-genome pass would end up holding a visit list
    /// proportional to the number of variants.
    #[test]
    fn the_scratch_buffers_stop_growing_after_the_first_few_rows() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", 300.0).expect("canonical label");
        let plan = crate::plan::chrom_plan::ChromPlan::build(
            &handle,
            &spec,
            "chr1",
            &PlanPolicy::default(),
        )
        .expect("the fixture plans");
        let mut walk = CarrierWalk::new(plan.shared_sample_columns());

        let mut settled = None;
        // Several passes over the same rows: a buffer that grew with rows decoded
        // would keep growing on the second pass, where a buffer sized by the
        // widest site has already stopped.
        for pass in 0..4 {
            for row in plan.rows() {
                let position = handle.site(row.site_row).expect("site row").position;
                let mut cursor = TreeCursor::at_position(&handle, position, row.pos).expect("seek");
                assert!(cursor.advance());
                walk.carriers_for_row(&handle, &cursor, row)
                    .expect("decodable");
            }
            if pass == 0 {
                settled = Some(walk.heap_bytes());
            } else {
                assert_eq!(
                    Some(walk.heap_bytes()),
                    settled,
                    "scratch grew on pass {pass} despite seeing the same sites"
                );
            }
        }
    }

    /// A cursor sitting on the tree *before* a site's own tree must be refused.
    ///
    /// `ensure_tree_covers` is the one comparison standing between a mis-advanced
    /// cursor and a batch of silently wrong genotypes, and the interval it checks
    /// is half-open: `[left, right)`. A site at exactly `right` belongs to the
    /// *next* tree, where its mutation's node means different carriers -- see
    /// [`crate::fixtures::three_tree_diploid_cohort`], which re-pairs its clades at
    /// each breakpoint precisely so that mistake changes the answer. Accepting the
    /// right edge here is therefore the exact off-by-one the guard exists to stop.
    ///
    /// Asserted against the function directly rather than through a decode, because
    /// a correct source never presents the cursor this way: the only way to
    /// exercise the guard is to build the desync it is named after. Without this,
    /// relaxing the comparison to `position <= right` changed no test in the crate.
    #[test]
    fn the_tree_covers_guard_refuses_a_position_on_the_intervals_right_edge() {
        let handle = fixtures::three_tree_diploid_cohort();
        let mut cursor = TreeCursor::from_start(&handle).expect("a cursor over the fixture");
        assert!(cursor.advance(), "the first tree");
        assert_eq!(cursor.interval(), (0.0, 100.0), "fixture tree 0");

        // Inside, and on the *closed* left edge: both are covered.
        ensure_tree_covers(&cursor, 0.0, 0).expect("the left edge is inside a half-open interval");
        ensure_tree_covers(&cursor, 99.5, 100).expect("plainly inside");

        // The *open* right edge is not: 100.0 is the first coordinate of tree 1.
        let err = ensure_tree_covers(&cursor, 100.0, 100)
            .expect_err("100.0 belongs to tree 1, whose interval is [100, 200)");
        match err {
            TreesError::CursorDesync {
                expected_bp,
                got_interval,
            } => {
                assert_eq!(expected_bp, 100, "the bp the caller asked for");
                assert_eq!(got_interval, (0.0, 100.0), "the interval actually held");
            }
            other => panic!("expected a CursorDesync, got {other:?}"),
        }

        // ... and neither is a coordinate a whole tree beyond it.
        ensure_tree_covers(&cursor, 150.0, 150).expect_err("a whole tree too far");
    }

    /// Every buffer `heap_bytes` claims to account for must actually reach the
    /// total, and the total must be the size the widest site explains.
    ///
    /// The sibling test above asserts the figure *settles* -- it stops growing once
    /// the widest site has been seen -- which is the boundedness claim the crate
    /// rests on. But a figure that is stable is not necessarily a figure that is
    /// right: `heap_bytes` was only ever compared against itself, so returning `0`,
    /// returning `1`, or swapping any of its four operators changed no test in the
    /// crate. cargo-mutants finds nine such mutants here.
    ///
    /// Two independent checks, because either alone is weak:
    ///
    /// * the **envelope** is derived from what the walk *returns* -- a carrier's
    ///   `copies` is a haplotype that must have been visited, and a row names the
    ///   mutations whose flags must have been sized -- so it pins the magnitude
    ///   without reference to how `heap_bytes` adds things up; and
    /// * the **identity** re-adds the three capacities in the test. That is
    ///   deliberately a second copy of the formula: it cannot catch a shared
    ///   misunderstanding of what should be counted, but it is what makes a single
    ///   swapped operator or dropped term fail, which the envelope's slack allows
    ///   through.
    #[test]
    fn scratch_bytes_account_for_every_buffer_and_no_more() {
        let handle = fixtures::multiallelic_diploid_cohort();
        let spec = ChromSpec::single("chr1", handle.sequence_length()).expect("canonical label");
        let plan = crate::plan::chrom_plan::ChromPlan::build(
            &handle,
            &spec,
            "chr1",
            &PlanPolicy::default(),
        )
        .expect("the fixture plans");
        let mut walk = CarrierWalk::new(plan.shared_sample_columns());

        // Lower bounds on each buffer's high-water mark, taken from what the walk
        // hands back rather than from what it holds.
        let mut most_haplotypes = 0usize;
        let mut most_mutations = 0usize;
        let mut most_carriers = 0usize;
        for row in plan.rows() {
            let position = handle.site(row.site_row).expect("site row").position;
            let mut cursor = TreeCursor::at_position(&handle, position, row.pos).expect("seek");
            assert!(cursor.advance());
            let mutations = row.mutation_rows.len();
            let carriers = walk
                .carriers_for_row(&handle, &cursor, row)
                .expect("decodable");
            let haplotypes: usize = carriers.iter().map(|c| usize::from(c.copies)).sum();
            most_haplotypes = most_haplotypes.max(haplotypes);
            most_mutations = most_mutations.max(mutations);
            most_carriers = most_carriers.max(carriers.len());
        }
        assert!(
            most_haplotypes > 0 && most_carriers > 0,
            "the fixture must actually produce carriers for this to bound anything"
        );

        let bytes = walk.heap_bytes();

        // Envelope. Each buffer's capacity is at least the largest length it held,
        // so the sum of those lengths is a floor; doubling growth puts the ceiling
        // within a small factor, and the slack is what an operator swap has to
        // clear.
        let floor = most_haplotypes * mem::size_of::<(u32, u32)>()
            + most_mutations
            + most_carriers * mem::size_of::<CarrierColumn>();
        assert!(
            bytes >= floor,
            "{bytes} bytes cannot hold {most_haplotypes} visits, {most_mutations} mutation flags \
             and {most_carriers} carriers ({floor} bytes at minimum)"
        );
        assert!(
            bytes <= 4 * floor + 256,
            "{bytes} bytes is far more than the widest site explains ({floor} bytes at minimum); \
             a term is being multiplied rather than added"
        );

        // Identity, re-added here so a swapped operator in the source disagrees.
        let expected = walk.visits.capacity() * mem::size_of::<(u32, u32)>()
            + walk.carries_alt.capacity()
            + walk.carriers.capacity() * mem::size_of::<CarrierColumn>();
        assert_eq!(
            bytes,
            expected,
            "heap_bytes must be the three capacities, in bytes: visits {}, carries_alt {}, \
             carriers {}",
            walk.visits.capacity(),
            walk.carries_alt.capacity(),
            walk.carriers.capacity()
        );
    }
}
