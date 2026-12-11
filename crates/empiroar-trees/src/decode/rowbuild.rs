//! Carriers to `ETXRoaringGenotype`.
//!
//! The last step of the decode path, and the narrowest: a planned row plus the
//! carriers of its ALT becomes the row shape `empiroar-genotype-io`'s writer
//! consumes. Everything genuinely decided elsewhere stays elsewhere — which rows
//! exist and what they are labelled is [`crate::plan`], who carries the ALT is
//! [`crate::decode::carriers`], and what REF and ALT finally mean is the
//! reference-alignment stage this crate composes rather than reimplements.
//!
//! # What the bitmaps mean here
//!
//! `hets` holds the columns with one carried haplotype, `encoded_homs` the
//! columns with two, and hom-ref is the implicit remainder — no bitmap lists it,
//! which is what keeps a row's storage proportional to its carriers rather than to
//! the cohort.
//!
//! `missings` holds the columns tskit calls **isolated** over the tree this row's
//! site sits in: an individual at least one of whose haplotypes has no parent and
//! no children there, and which therefore inherited nothing. Hom-ref is the
//! *remainder*, so a sample that is absent from every bitmap is being asserted to
//! carry the ancestral allele — which is a claim, not an abstention, and the one
//! an isolated sample has no data to support. The candidate set and the
//! per-tree resolution are [`crate::plan::isolation`]'s; what this module owns is
//! that **missing wins**, below.
//!
//! The distinction that does survive, and that this crate still refuses to
//! conflate: an isolated sample is *genuinely uncalled ancestry*, a fact about the
//! tree sequence that tskit's own readers report the same way, whereas
//! `add_missingness` *simulates* the absence of data by masking calls over an
//! already-written dataset. One is read out of the input; the other is injected
//! afterwards as its own operation, over ROAR, and neither is a substitute for the
//! other.
//!
//! # Why missing wins over a carried haplotype
//!
//! `ETXRoaringGenotype`'s three bitmaps are indexed by **individual column** and
//! there is no half-missing state. A diploid with one isolated haplotype and one
//! carrying the ALT therefore has to resolve to one of the four states, and the
//! honest one is missing: half of the genotype is unknown, so the genotype is.
//! That is not a policy invented here — it is the rule `empiroar-vcf` already
//! applies to a half-call such as `./1` (`semantics::HalfCallPolicy`, whose
//! default is `Missing` precisely so a bulk ingest never invents a call), and it
//! is what the oracle reads out of tskit, which flags an individual whenever any
//! of its haplotype genotypes is negative.
//!
//! The consequence is mechanical and load-bearing: a missing column must be
//! *removed* from `hets` and `encoded_homs` rather than merely added to
//! `missings`. Leaving it in both would put one column in two bitmaps and break
//! the format's pairwise-disjointness invariant, which every downstream count
//! reads as a hom-ref that is also missing.
//!
//! # Why the labels are provisional
//!
//! The ancestral state goes in `ref_allele` and the derived state in
//! `alt_allele`, with [`VariantOrientation::PROVISIONAL_PLINK`] — a *guess*, in
//! exactly the sense PLINK's A1/A2 are a guess, not an authoritative REF/ALT the
//! way a VCF's are. A synthetic reference is generated with a minority of sites
//! deliberately made alt-major, and it is `empiroar-convert`'s
//! `ReferenceAligningSource` — named in prose rather than linked, because this crate
//! deliberately has no edge to convert — that resolves those into `Swapped`.
//! Emitting `ALT_ENCODED` here would claim the orientation is already final and
//! quietly disable that.
//!
//! # Reuse
//!
//! One [`RowBuilder`] per batch worker. The two `Vec<u32>` column buffers are
//! reused across every row it builds; the [`croaring::Bitmap`]s themselves cannot
//! be, because the row that is handed to the writer owns them. That is why they
//! are built from a sorted slice in one call rather than by adding columns one at
//! a time as the carriers arrive.

use std::mem;
use std::sync::Arc;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_genotype_io::parquet_utils::genotype_source::VariantMetadata;
use empiroar_genotype_io::parquet_utils::{OrientedVariantRow, RoarVariantInfo};

use crate::decode::carriers::CarrierWalk;
use crate::error::Result;
use crate::plan::chrom_plan::PlannedRow;
use crate::plan::ploidy::{SampleColumns, PLOIDY};
use crate::trees::cursor::TreeCursor;
use crate::trees::handle::TreeSeqHandle;

/// Builds ROAR rows out of planned rows, reusing its buffers across a batch.
#[derive(Debug)]
pub struct RowBuilder {
    walk: CarrierWalk,
    /// Columns with one and with two carried haplotypes, in ascending order.
    /// Ascending because the carrier walk emits them that way and croaring's bulk
    /// insert is at its cheapest on sorted input.
    hets: Vec<u32>,
    encoded_homs: Vec<u32>,
}

impl RowBuilder {
    pub fn new(columns: Arc<SampleColumns>) -> Self {
        Self {
            walk: CarrierWalk::new(columns),
            hets: Vec::new(),
            encoded_homs: Vec::new(),
        }
    }

    /// The column map every row this builder produces is indexed against. The
    /// source's `get_sample_ids` must come from the same one.
    pub fn columns(&self) -> &SampleColumns {
        self.walk.columns()
    }

    /// Decode one planned row.
    ///
    /// `cursor` must already sit on the tree whose interval contains the row's
    /// site; [`CarrierWalk::carriers_for_row`] rejects a cursor that does not.
    ///
    /// `isolated` is the columns uncalled over that same tree, resolved once per
    /// tree by the caller — see [`crate::plan::isolation`]. Empty is both the
    /// common case and the cheap one: a fully coalesced tree sequence passes an
    /// empty bitmap for every row and this method never touches it beyond one
    /// emptiness check. Passed in rather than derived here because the answer is a
    /// property of the tree and not of the row, and re-deriving it per row is the
    /// `O(num_samples)` cost this crate exists to avoid.
    pub fn build_row(
        &mut self,
        chrom: &str,
        handle: &TreeSeqHandle,
        cursor: &TreeCursor<'_>,
        row: PlannedRow<'_>,
        isolated: &Bitmap,
    ) -> Result<OrientedVariantRow> {
        let carriers = self.walk.carriers_for_row(handle, cursor, row)?;

        self.hets.clear();
        self.encoded_homs.clear();
        for carrier in carriers {
            // `copies` is 1 or 2 by construction — a diploid individual has two
            // haplotype slots and the walk resolves each one once — so the two
            // buffers cannot both receive a column, which is what makes the
            // bitmaps disjoint without an intersection test per row.
            if carrier.copies as usize >= PLOIDY {
                self.encoded_homs.push(carrier.column);
            } else {
                self.hets.push(carrier.column);
            }
        }

        // Two owned copies of the id are unavoidable: the metadata and the
        // genotype each keep their own, and the genotype's travels with the
        // bitmaps into GWAS block decode where no metadata is present.
        let id = format!(
            "{chrom}:{}:{}:{}",
            row.pos,
            row.ref_allele(),
            row.alt_allele()
        );
        let mut hets = Bitmap::of(&self.hets);
        let mut encoded_homs = Bitmap::of(&self.encoded_homs);
        // One emptiness check is the whole isolation cost of a coalesced run, and
        // it guards the two set differences rather than letting them run over
        // every row for no change.
        let missings = if isolated.is_empty() {
            Bitmap::new()
        } else {
            // Removed, not merely recorded: an individual with one isolated
            // haplotype and one carrying the ALT arrives here as a het, and
            // leaving it in both bitmaps is how the format's disjointness
            // invariant breaks. See the module docs on why missing wins.
            hets.andnot_inplace(isolated);
            // The alt-hom arm cannot bite in practice, and is here rather than argued
            // away: an alt-hom has both haplotypes below a mutation, so neither
            // is isolated. That argument lives in two other modules, and the
            // invariant is cheaper to hold locally than to re-derive whenever one
            // of them changes.
            encoded_homs.andnot_inplace(isolated);
            isolated.clone()
        };
        debug_assert!(
            !hets.intersect(&encoded_homs),
            "a column cannot be both a het and an alt-hom on row {id}"
        );
        debug_assert!(
            !hets.intersect(&missings),
            "an uncalled column cannot also be a het on row {id}"
        );
        debug_assert!(
            !encoded_homs.intersect(&missings),
            "an uncalled column cannot also be an alt-hom on row {id}"
        );
        // Deliberately not `run_optimize`d here: `ParquetSerializingSource` does
        // that on the way to Arrow, and doing it twice costs a pass over every
        // container for no change.
        let genotype =
            ETXRoaringGenotype::from_bitmaps(id.clone(), hets, encoded_homs, missings, PROVISIONAL);
        let metadata = VariantMetadata {
            chrom: chrom.to_string(),
            pos: row.pos,
            id,
            ref_allele: row.ref_allele().to_string(),
            alt_allele: row.alt_allele().to_string(),
            info: RoarVariantInfo::empty(),
        };
        // `new` rather than `try_new`: the orientation was applied to the genotype
        // two lines above, so a consistency check here would only assert that
        // `from_bitmaps` does what it says. The check that matters is the writer's
        // `ensure_all_consistent`, which sees rows after alignment has had its say.
        Ok(OrientedVariantRow::new(metadata, PROVISIONAL, genotype))
    }

    /// Bytes of reusable scratch held, by capacity. See
    /// [`CarrierWalk::heap_bytes`].
    pub fn heap_bytes(&self) -> usize {
        self.walk.heap_bytes()
            + (self.hets.capacity() + self.encoded_homs.capacity()) * mem::size_of::<u32>()
    }
}

/// The orientation every decoded row starts in. Named once so the decode path and
/// its documentation cannot drift apart.
const PROVISIONAL: VariantOrientation = VariantOrientation::PROVISIONAL_PLINK;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::plan::chrom_plan::ChromPlan;
    use crate::plan::chroms::ChromSpec;
    use crate::plan::isolation::IsolationCandidates;
    use crate::plan::PlanPolicy;

    /// Build every row of a fixture, seeking a cursor per row.
    ///
    /// The isolation candidates are scanned here rather than passed in, so every
    /// test below sees the same wiring the source builds: a fixture that isolates
    /// nobody yields an empty bitmap per row without the test having to say so.
    fn build_all(handle: &TreeSeqHandle, chrom: &str, length: f64) -> Vec<OrientedVariantRow> {
        let spec = ChromSpec::single(chrom, length).expect("canonical label");
        let plan = ChromPlan::build(handle, &spec, chrom, &PlanPolicy::default())
            .expect("the fixture plans");
        let candidates =
            IsolationCandidates::scan(handle, plan.sample_columns()).expect("the edge table reads");
        let mut builder = RowBuilder::new(plan.shared_sample_columns());
        let mut isolated = Bitmap::new();
        plan.rows()
            .map(|row| {
                let position = handle.site(row.site_row).expect("site row").position;
                let mut cursor =
                    TreeCursor::at_position(handle, position, row.pos).expect("seek to the site");
                assert!(cursor.advance(), "the sought tree is handed out first");
                candidates.resolve_into(&cursor, &mut isolated);
                builder
                    .build_row(chrom, handle, &cursor, row, &isolated)
                    .expect("decodable")
            })
            .collect()
    }

    fn columns(bitmap: &Bitmap) -> Vec<u32> {
        bitmap.iter().collect()
    }

    /// A row reduced to what a reader of the fixture's doc comment can check:
    /// position, labels, and the two carrier bitmaps as column lists.
    type RowShape<'a> = (u32, &'a str, &'a str, Vec<u32>, Vec<u32>);

    /// A row reduced to its base pair and all three bitmaps, for the tests whose
    /// subject is which bitmap a column lands in rather than how it is labelled.
    type CallShape = (u32, Vec<u32>, Vec<u32>, Vec<u32>);

    /// The same anchor as the carrier walk's, one layer up: the fixture's
    /// documented het and alt-hom individuals as the bitmaps a writer would store.
    #[test]
    fn the_three_tree_fixture_becomes_the_bitmaps_its_docs_describe() {
        let rows = build_all(&fixtures::three_tree_diploid_cohort(), "chr1", 300.0);
        let observed: Vec<RowShape<'_>> = rows
            .iter()
            .map(|row| {
                (
                    row.metadata().pos,
                    row.metadata().ref_allele.as_str(),
                    row.metadata().alt_allele.as_str(),
                    columns(&row.genotype().hets),
                    columns(&row.genotype().encoded_homs),
                )
            })
            .collect();
        assert_eq!(
            observed,
            vec![
                (10, "A", "T", vec![], vec![0]),
                (50, "C", "G", vec![1], vec![]),
                (110, "G", "A", vec![0, 1], vec![]),
                (150, "T", "C", vec![0], vec![]),
                (210, "A", "G", vec![0, 1], vec![]),
                (250, "C", "T", vec![2], vec![]),
            ]
        );
    }

    /// Pairwise disjointness is the format's invariant and holds unconditionally,
    /// so it is asserted over the isolating fixtures as well as the coalesced
    /// ones. Those are the shapes that can break it: a column that is both a
    /// carrier and uncalled is the failure the removal in `build_row` exists for.
    #[test]
    fn the_three_bitmaps_stay_pairwise_disjoint() {
        for handle in [
            fixtures::three_tree_diploid_cohort(),
            fixtures::nested_mutation_diploid_cohort(),
            fixtures::isolated_individual_cohort(),
            fixtures::partial_ancestry_cohort(),
        ] {
            let length = handle.sequence_length();
            for row in build_all(&handle, "chr1", length) {
                let g = row.genotype();
                assert!(!g.hets.intersect(&g.encoded_homs), "row {}", g.variant_id);
                assert!(!g.hets.intersect(&g.missings), "row {}", g.variant_id);
                assert!(
                    !g.encoded_homs.intersect(&g.missings),
                    "row {}",
                    g.variant_id
                );
            }
        }
    }

    /// The narrower claim: a *fully coalesced* tree sequence has no uncalled
    /// ancestry, so nothing is missing until `add_missingness` says so. It is not
    /// a property of every tree sequence, which is what the two fixtures above are
    /// for.
    #[test]
    fn a_fully_coalesced_fixture_has_no_missing_calls() {
        for handle in [
            fixtures::three_tree_diploid_cohort(),
            fixtures::nested_mutation_diploid_cohort(),
        ] {
            let length = handle.sequence_length();
            for row in build_all(&handle, "chr1", length) {
                let g = row.genotype();
                assert!(
                    g.missings.is_empty(),
                    "row {} has missing calls",
                    g.variant_id
                );
            }
        }
    }

    /// An individual with no ancestry is uncalled at *every* site, and absent from
    /// both carrier bitmaps. A reader that only unions carriers reports it hom-ref
    /// — a genotype nothing in the tree sequence supports.
    #[test]
    fn an_isolated_individual_is_missing_at_every_site() {
        let rows = build_all(&fixtures::isolated_individual_cohort(), "chr1", 100.0);
        let observed: Vec<RowShape<'_>> = rows
            .iter()
            .map(|row| {
                (
                    row.metadata().pos,
                    row.metadata().ref_allele.as_str(),
                    row.metadata().alt_allele.as_str(),
                    columns(&row.genotype().hets),
                    columns(&row.genotype().encoded_homs),
                )
            })
            .collect();
        assert_eq!(
            observed,
            vec![
                (10, "A", "T", vec![1], vec![0]),
                (50, "C", "G", vec![1], vec![]),
            ],
            "the fixture's documented carriers, with column 2 in neither"
        );
        for row in &rows {
            assert_eq!(
                columns(&row.genotype().missings),
                vec![fixtures::ISOLATED_COLUMN],
                "row {} must report the isolated individual as uncalled",
                row.genotype().variant_id
            );
        }
    }

    /// The case a naive "union the isolated columns into `missings`" implementation
    /// gets wrong. At bp 150 individual 1 has one isolated haplotype and one
    /// carrying the ALT, so the carrier walk hands up a het for column 1; the
    /// individual is nonetheless *missing*, and column 1 must be gone from `hets`
    /// rather than sitting in two bitmaps at once.
    #[test]
    fn a_half_isolated_individual_is_missing_rather_than_het() {
        let rows = build_all(&fixtures::partial_ancestry_cohort(), "chr1", 200.0);
        let shapes: Vec<CallShape> = rows
            .iter()
            .map(|row| {
                let g = row.genotype();
                (
                    row.metadata().pos,
                    columns(&g.hets),
                    columns(&g.encoded_homs),
                    columns(&g.missings),
                )
            })
            .collect();
        assert_eq!(
            shapes,
            vec![
                // Tree 0: everyone has a parent, so the row is an ordinary het.
                (10, vec![0], vec![], vec![]),
                // Tree 1: n2 carries the ALT and n3 is isolated, so the
                // individual is uncalled and appears in `missings` alone.
                (150, vec![], vec![], vec![1]),
            ]
        );
    }

    /// A recurrent mutation covers one haplotype twice. At this layer the
    /// difference between counting visits and resolving states is a het bitmap
    /// versus an alt-hom bitmap — a wrong dosage for that individual at that
    /// variant, in the stored data.
    #[test]
    fn a_recurrent_mutation_writes_a_het_and_not_an_alt_hom() {
        let rows = build_all(&fixtures::nested_mutation_diploid_cohort(), "chr1", 100.0);
        let row = rows
            .iter()
            .find(|r| r.metadata().pos == 50)
            .expect("the fixture has a site at bp 50");
        assert_eq!(columns(&row.genotype().hets), vec![2]);
        assert!(row.genotype().encoded_homs.is_empty());
    }

    /// A reverted individual must be in *none* of a row's bitmaps: not a het, not an
    /// alt-hom, and not missing either — its ancestry is intact and its call is
    /// hom-ref, which ROAR stores as the implicit remainder.
    ///
    /// The layer matters. One bitmap up from the carrier walk, the difference
    /// between resolving final states and unioning carriers is a wrong dosage in the
    /// stored data for every reverted individual at every reverted site, on rows
    /// that stay biallelic with a plausible allele count.
    #[test]
    fn a_reverted_individual_is_in_none_of_a_rows_bitmaps() {
        let rows = build_all(&fixtures::reverting_mutation_cohort(), "chr1", 100.0);
        let shapes: Vec<CallShape> = rows
            .iter()
            .map(|row| {
                let g = row.genotype();
                (
                    row.metadata().pos,
                    columns(&g.hets),
                    columns(&g.encoded_homs),
                    columns(&g.missings),
                )
            })
            .collect();
        assert_eq!(
            shapes,
            vec![
                (10, vec![], vec![0], vec![]),
                (50, vec![], vec![0], vec![]),
                (70, vec![], vec![2, 3], vec![]),
                (70, vec![], vec![0], vec![]),
            ]
        );
        assert_eq!(
            rows.iter()
                .map(|r| r.metadata().id.as_str())
                .collect::<Vec<_>>(),
            vec!["chr1:10:A:T", "chr1:50:C:T", "chr1:70:A:C", "chr1:70:A:T"],
            "the reversion is not an ALT, so no row is labelled with a REF equal to its ALT"
        );
    }

    /// The id is the canonical `chrom:pos:ref:alt` every other ROAR producer
    /// writes, and it is carried on the genotype as well as the metadata because
    /// block decode sees only the genotype.
    #[test]
    fn a_rows_id_is_canonical_and_matches_its_genotype() {
        let rows = build_all(&fixtures::three_tree_diploid_cohort(), "chr1", 300.0);
        assert_eq!(rows[0].metadata().id, "chr1:10:A:T");
        assert_eq!(rows[0].metadata().chrom, "chr1");
        assert_eq!(rows[0].genotype().variant_id, "chr1:10:A:T");
    }

    /// Provisional, not authoritative: the reference pass makes a minority of
    /// sites alt-major, and only the aligner may turn one of those into `Swapped`.
    /// A decoder claiming a final orientation would make that pass a no-op.
    #[test]
    fn decoded_rows_carry_the_provisional_orientation_the_aligner_expects() {
        for row in build_all(&fixtures::three_tree_diploid_cohort(), "chr1", 300.0) {
            assert_eq!(row.orientation(), VariantOrientation::PROVISIONAL_PLINK);
            row.ensure_consistent()
                .expect("the genotype mirrors the row's orientation");
        }
    }

    /// A multiallelic site's rows share a bp, so their ids differ only in the ALT.
    /// If they did not, two rows of one site would collide in every join keyed on
    /// the variant id.
    #[test]
    fn the_rows_of_a_multiallelic_site_get_distinct_ids_at_one_base_pair() {
        let rows = build_all(&fixtures::multiallelic_diploid_cohort(), "chr1", 100.0);
        let ids: Vec<&str> = rows.iter().map(|r| r.metadata().id.as_str()).collect();
        assert_eq!(
            ids,
            vec!["chr1:20:A:C", "chr1:20:A:G", "chr1:20:A:T", "chr1:60:C:T"]
        );
    }

    /// The buffers must be bounded by the widest row, not by the number of rows: at
    /// tens of millions of rows a per-row allocation is the difference between
    /// minutes and hours, and a per-row *growth* is a leak.
    #[test]
    fn the_builders_scratch_stops_growing_after_the_first_pass() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", 300.0).expect("canonical label");
        let plan = ChromPlan::build(&handle, &spec, "chr1", &PlanPolicy::default())
            .expect("the fixture plans");
        let mut builder = RowBuilder::new(plan.shared_sample_columns());
        let nothing_isolated = Bitmap::new();

        let mut settled = None;
        for pass in 0..4 {
            for row in plan.rows() {
                let position = handle.site(row.site_row).expect("site row").position;
                let mut cursor = TreeCursor::at_position(&handle, position, row.pos).expect("seek");
                assert!(cursor.advance());
                builder
                    .build_row("chr1", &handle, &cursor, row, &nothing_isolated)
                    .expect("decodable");
            }
            if pass == 0 {
                settled = Some(builder.heap_bytes());
            } else {
                assert_eq!(
                    Some(builder.heap_bytes()),
                    settled,
                    "scratch grew on pass {pass} over the same rows"
                );
            }
        }
    }

    /// The builder's own two buffers must reach the total, not just the walk's.
    ///
    /// Same reasoning as [`CarrierWalk::heap_bytes`]'s accounting test, and the same
    /// finding: the sibling test above asserts the figure settles, which left seven
    /// mutants uncaught here -- returning `1`, and every operator in the expression
    /// swapped. The envelope is taken from the bitmaps the builder *writes*, since a
    /// column in `hets` is a `u32` that had to be buffered; the identity re-adds the
    /// parts so a swapped operator disagrees. `walk.heap_bytes()` enters both as a
    /// component rather than being re-derived, because it has its own test.
    #[test]
    fn scratch_bytes_account_for_the_builders_buffers_as_well_as_the_walks() {
        let handle = fixtures::three_tree_diploid_cohort();
        let spec = ChromSpec::single("chr1", 300.0).expect("canonical label");
        let plan = ChromPlan::build(&handle, &spec, "chr1", &PlanPolicy::default())
            .expect("the fixture plans");
        let mut builder = RowBuilder::new(plan.shared_sample_columns());

        let nothing_isolated = Bitmap::new();
        let mut most_hets = 0usize;
        let mut most_alt_homs = 0usize;
        for row in plan.rows() {
            let position = handle.site(row.site_row).expect("site row").position;
            let mut cursor = TreeCursor::at_position(&handle, position, row.pos).expect("seek");
            assert!(cursor.advance());
            let built = builder
                .build_row("chr1", &handle, &cursor, row, &nothing_isolated)
                .expect("decodable");
            most_hets = most_hets.max(columns(&built.genotype().hets).len());
            most_alt_homs = most_alt_homs.max(columns(&built.genotype().encoded_homs).len());
        }
        assert!(
            most_hets > 0 && most_alt_homs > 0,
            "the fixture must fill both buffers for this to bound either"
        );

        let bytes = builder.heap_bytes();
        let walk = builder.walk.heap_bytes();
        let floor = walk + (most_hets + most_alt_homs) * mem::size_of::<u32>();
        assert!(
            bytes >= floor,
            "{bytes} bytes cannot hold the walk's {walk} plus {most_hets} het and \
             {most_alt_homs} alt-hom columns ({floor} bytes at minimum)"
        );
        assert!(
            bytes <= 4 * floor + 256,
            "{bytes} bytes is far more than the widest row explains ({floor} at minimum)"
        );

        let expected = walk
            + (builder.hets.capacity() + builder.encoded_homs.capacity()) * mem::size_of::<u32>();
        assert_eq!(
            bytes,
            expected,
            "heap_bytes must be the walk's scratch plus both column buffers: hets {}, \
             encoded_homs {}",
            builder.hets.capacity(),
            builder.encoded_homs.capacity()
        );
    }
}
