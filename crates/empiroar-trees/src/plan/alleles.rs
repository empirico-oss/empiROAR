//! Turning a tskit site into one or more biallelic REF/ALT rows.
//!
//! ROAR rows are biallelic: one REF, one ALT, three disjoint bitmaps. A tskit
//! site is not — it carries an ancestral state and any number of mutations, whose
//! derived states may name several distinct alleles. So a site with *k* distinct
//! derived states becomes *k* rows, one per ALT, which is the `multiallelic =
//! "split"` behaviour the issue specifies.
//!
//! # A mutation back to the ancestral state is not an ALT
//!
//! A **reversion** — a mutation whose derived state equals the site's ancestral
//! state — names no new allele. A row built for it would carry a REF equal to its
//! ALT, which is not a variant and which no carrier bitmap could be about, so it
//! is dropped before the split counts states: *k* above is the number of distinct
//! derived states **other than the ancestral one**, and a reversion consumes
//! neither a row nor a label index. This is the same arithmetic tskit's own
//! `variant.alleles` does, which reuses allele index 0 for such a state.
//!
//! Dropped from the *rows*, not from the site. The reversion stays in the mutation
//! table, and [`crate::decode::carriers`] walks a site's entire mutation range
//! rather than only the mutations a row names — so the haplotypes a reversion
//! covers resolve to the ancestral state and appear on no row of the site. That is
//! what makes dropping it correct rather than merely convenient: the carriers it
//! takes back are subtracted by the decode's ordering rule, not lost.
//!
//! A site whose mutations *all* revert therefore yields no rows at all, on the
//! same terms as a site with no mutations: every haplotype's final state is the
//! ancestral one, so it segregates nothing and the planner counts it as
//! monomorphic. Reversions are not exotic at scale — two mutations landing on one
//! integer coordinate happen about `M^2/(2L)` times, and JC69 returns the second
//! to the ancestral base one time in three — so a whole-genome run meets hundreds
//! of thousands of them.
//!
//! Everything here is a total function of one site's own contents. That is the
//! property the two passes of the reference workflow rely on: the REF the FASTA
//! writer puts at a bp and the REF the ingest pass labels that row with are the
//! same string because they are computed by the same function from the same
//! bytes, not because two code paths were written to agree.
//!
//! Planning walks the site table once per reference pass, so every buffer the
//! split needs is owned by the caller and reused: see [`SplitScratch`].

use crate::error::{Result, TreesError};
use crate::plan::policy::{
    is_nucleotide_state, nucleotide_label, AlleleLabelling, MAX_LABELLED_STATES,
};

/// One mutation of the site being split.
///
/// Carries the mutation's own table index because the decoder needs it: the
/// carriers of a row are the sample nodes below the nodes of *its* mutations, and
/// re-deriving which mutations belong to which ALT during decode would mean
/// re-running this policy on a hot path — and would be a second place for it to
/// change.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct SiteMutation<'a> {
    /// Index into the mutation table.
    pub mutation_index: usize,
    /// The mutation's derived state, exactly as the table stores it.
    pub derived_state: &'a [u8],
}

/// One biallelic row split out of a site.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BiallelicRow {
    /// This ALT's index within the site, in emission order. `0` for a biallelic
    /// site; `0..k` for a site with `k` ALTs.
    pub alt_index: usize,
    /// The REF label. Identical across every row of a site.
    pub ref_allele: String,
    /// The ALT label.
    pub alt_allele: String,
    /// The mutation table rows whose derived state is this ALT. Never empty:
    /// an ALT exists because a mutation created it.
    pub mutation_indices: Vec<usize>,
}

impl BiallelicRow {
    /// Whether the ALT is a single base, and so can be written into the synthetic
    /// reference as an alt-major site.
    ///
    /// A REF is always a single base (see [`nucleotide_label`] and
    /// [`is_nucleotide_state`]), but the fifth and later ALTs of a relabelled site
    /// are two-character words, and the FASTA holds exactly one base per position.
    /// The reference pass must not draw such a row alt-major; this is how it tells.
    pub fn alt_is_single_base(&self) -> bool {
        self.alt_allele.len() == 1
    }

    /// A row with no allele yet, for [`SplitScratch`] to fill in.
    ///
    /// Deliberately not a `Default` impl: a row with no ALT is not a row anyone
    /// outside this module should be able to make, since a carrier bitmap about no
    /// ALT has no meaning.
    fn blank() -> Self {
        Self {
            alt_index: 0,
            ref_allele: String::new(),
            alt_allele: String::new(),
            mutation_indices: Vec::new(),
        }
    }
}

/// The buffers [`split_site_into`] works in, owned by the caller and reused across
/// sites.
///
/// One of these per planning pass, never one per site. Planning is a table-only
/// walk whose whole justification is that it is cheap enough to run twice, once per
/// reference pass, and it visits tens of millions of sites; a site carrying two or
/// three mutations must therefore cost no allocation at all. Once these buffers
/// have grown to the widest site seen so far, none of them allocates again.
#[derive(Debug)]
pub struct SplitScratch {
    /// Indices into the site's `mutations` slice, sorted into row order.
    order: Vec<usize>,
    /// One entry per distinct derived state, in row order: the index *within the
    /// site's `mutations` slice* of a mutation carrying that state. An index rather
    /// than the state bytes, so this buffer borrows nothing from the site it was
    /// last used on and needs no lifetime parameter to outlive it.
    groups: Vec<usize>,
    /// Row storage. Only the first `groups.len()` rows are ever handed out; the
    /// rest are kept for the `String` and `Vec` capacity they already hold.
    rows: Vec<BiallelicRow>,
    /// The relabelling vocabulary, materialised once. [`nucleotide_label`] builds a
    /// fresh `String` per call, and a run under
    /// [`AlleleLabelling::RelabelNonNucleotide`] over a binary mutation model — the
    /// case that opt-in exists for — relabels every row of every site. Built
    /// unconditionally rather than per policy: it is 20 short strings once per
    /// planning pass, against a branch per site.
    labels: Vec<String>,
}

impl SplitScratch {
    /// Empty buffers, with the label vocabulary built.
    pub fn new() -> Self {
        Self {
            order: Vec::new(),
            groups: Vec::new(),
            rows: Vec::new(),
            labels: (0..MAX_LABELLED_STATES)
                .map(|index| {
                    nucleotide_label(index).expect("every index below the cap is labelled")
                })
                .collect(),
        }
    }
}

impl Default for SplitScratch {
    fn default() -> Self {
        Self::new()
    }
}

/// Split one site into its biallelic rows, in a deterministic order, allocating a
/// fresh `Vec` for them.
///
/// The convenience form, for a caller with one site in hand. The planning loop uses
/// [`split_site_into`] instead, because at tens of millions of sites this `Vec` and
/// the `String`s in it are the dominant cost of a pass that otherwise only reads
/// tables.
///
/// A site yields no rows when it has no mutations, and equally when every mutation
/// it has is a reversion. Neither is an error: both are monomorphic, and a ROAR row
/// with no ALT has no meaning — there is nothing for a carrier bitmap to be about.
pub fn split_site(
    site_position: f64,
    ancestral_state: &[u8],
    mutations: &[SiteMutation<'_>],
    labelling: AlleleLabelling,
) -> Result<Vec<BiallelicRow>> {
    let mut scratch = SplitScratch::new();
    let rows = split_site_into(
        site_position,
        ancestral_state,
        mutations,
        labelling,
        &mut scratch,
    )?;
    Ok(rows.to_vec())
}

/// Split one site into its biallelic rows inside `scratch`, in a deterministic
/// order, and hand back the rows it wrote.
///
/// Identical in what it decides to [`split_site`]; it only differs in where the
/// rows live. `scratch` may hold a wider site's rows from a previous call: every
/// buffer this touches is cleared before it is written, and only the rows this site
/// filled are returned, so nothing of the previous site can leak into the plan.
///
/// `mutations` may arrive in any order: the row order is derived from the derived
/// states themselves, never from the mutation table's order — see
/// `group_distinct_states` for why that distinction decides whether the two passes
/// agree. The caller is expected to reuse one buffer for `mutations` too, since at
/// tens of millions of sites a per-site allocation for two or three mutations is
/// pure overhead.
pub fn split_site_into<'scratch>(
    site_position: f64,
    ancestral_state: &[u8],
    mutations: &[SiteMutation<'_>],
    labelling: AlleleLabelling,
    scratch: &'scratch mut SplitScratch,
) -> Result<&'scratch [BiallelicRow]> {
    let fail = |detail: String| TreesError::Alleles {
        site_position,
        detail,
    };

    if ancestral_state.is_empty() {
        // The REF is what the reference FASTA writes at this bp and what
        // alignment compares against. There is no defensible substitute, and a
        // placeholder would make every row at this site align by accident.
        return Err(fail(
            "ancestral state is empty, so the site has no REF allele".to_string(),
        ));
    }
    if mutations.is_empty() {
        return Ok(&[]);
    }

    group_distinct_states(ancestral_state, mutations, scratch);

    // Plus one for the REF. Reversions are already gone from `groups`, so a site
    // whose mutations all revert counts one state, as an unmutated site does.
    let distinct_states = scratch.groups.len() + 1;
    if distinct_states > MAX_LABELLED_STATES {
        return Err(fail(format!(
            "site has {distinct_states} distinct allele states, more than the {MAX_LABELLED_STATES} \
             the allele labelling policy can name"
        )));
    }

    // The decision is per site, not per state. Relabelling only the
    // non-nucleotide states of a mixed site would risk mapping a state onto a
    // letter another state already uses; relabelling all of them cannot.
    let all_nucleotide = is_nucleotide_state(ancestral_state)
        && scratch
            .groups
            .iter()
            .all(|&i| is_nucleotide_state(mutations[i].derived_state));

    if !all_nucleotide && labelling == AlleleLabelling::RequireNucleotide {
        let offender = std::iter::once(ancestral_state)
            .chain(scratch.groups.iter().map(|&i| mutations[i].derived_state))
            .find(|s| !is_nucleotide_state(s))
            .expect("a non-nucleotide site has a non-nucleotide state");
        // Both remedies spelled out, in both vocabularies. A file from a binary
        // mutation model hits this on its first site, so someone who has never
        // read this crate has to be able to get past it from the message alone.
        return Err(fail(format!(
            "allele state {} is not a single nucleotide, and the allele labelling policy is \
             '{}'. Either author the tree sequence with a nucleotide mutation model \
             (`msprime.sim_mutations(ts, model=msprime.JC69())`), or opt in to relabelling \
             with `--trees-allele-labelling {}` (Python: \
             `PlanPolicy(allele_labelling=AlleleLabelling.RELABEL_NON_NUCLEOTIDE)`), which \
             maps this site's states onto nucleotides positionally — the REF and ALT it \
             produces are deterministic but arbitrary, and nothing downstream can tell them \
             from real ones",
            render(offender),
            AlleleLabelling::RequireNucleotide,
            AlleleLabelling::RelabelNonNucleotide
        )));
    }

    // Split apart so the label vocabulary can be read while the rows are written;
    // both live in the scratch, and only the borrow checker needs convincing that
    // the two do not overlap.
    let SplitScratch {
        groups,
        rows,
        labels,
        ..
    } = scratch;

    // The REF is resolved before any row is written, so a site whose ancestral
    // state has no label fails without leaving half-filled rows behind.
    let ref_allele = label(labels, all_nucleotide, 0, ancestral_state).ok_or_else(|| {
        fail(format!(
            "no label is available for allele state {} at index 0",
            render(ancestral_state)
        ))
    })?;

    for (alt_index, &representative) in groups.iter().enumerate() {
        let state = mutations[representative].derived_state;
        let label_index = alt_index + 1;
        let alt_allele = label(labels, all_nucleotide, label_index, state).ok_or_else(|| {
            fail(format!(
                "no label is available for allele state {} at index {label_index}",
                render(state)
            ))
        })?;
        // Written in place rather than pushed: clearing a `String` keeps its
        // buffer, replacing the row would drop it.
        let row = &mut rows[alt_index];
        row.alt_index = alt_index;
        row.ref_allele.clear();
        row.ref_allele.push_str(ref_allele);
        row.alt_allele.clear();
        row.alt_allele.push_str(alt_allele);
    }

    Ok(&rows[..groups.len()])
}

/// Group the site's mutations by derived state, sorted by the state's raw bytes,
/// recording each group's mutation table rows in the scratch row that will become
/// that ALT.
///
/// Sorted rather than taken in mutation table order. tskit's mutation order is a
/// sort artefact — the table is ordered by site and then by time and parentage,
/// which says nothing about allele identity — so an ALT's index within its site,
/// and therefore its `chr:pos:ref:alt` id and its label, would change if either
/// pass ever re-sorted or regenerated the tables. Sorting by the state bytes is a
/// total order over the site's own contents, so both passes reach the same answer
/// from the same site no matter how it was written.
///
/// Reversions are filtered out here, before the grouping rather than after it, so
/// that every count downstream — the number of rows, the state count the labelling
/// vocabulary is checked against, and the ALT index a relabelled site's label comes
/// from — is taken over the alleles that actually exist. Dropping a group later
/// would leave a reversion holding label index 1 and shift every real ALT's label
/// by one.
fn group_distinct_states(
    ancestral_state: &[u8],
    mutations: &[SiteMutation<'_>],
    scratch: &mut SplitScratch,
) {
    let SplitScratch {
        order,
        groups,
        rows,
        ..
    } = scratch;

    order.clear();
    order.extend((0..mutations.len()).filter(|i| mutations[*i].derived_state != ancestral_state));
    order.sort_by(|a, b| {
        mutations[*a]
            .derived_state
            .cmp(mutations[*b].derived_state)
            // The tie-break keeps the mutation index lists themselves ordered, so
            // two runs over the same site produce byte-identical plans.
            .then(
                mutations[*a]
                    .mutation_index
                    .cmp(&mutations[*b].mutation_index),
            )
    });

    groups.clear();
    let mut current: Option<&[u8]> = None;
    for &i in order.iter() {
        let mutation = mutations[i];
        if current != Some(mutation.derived_state) {
            current = Some(mutation.derived_state);
            groups.push(i);
            if groups.len() > rows.len() {
                rows.push(BiallelicRow::blank());
            }
            // The row may be one a wider site filled in earlier, and a mutation
            // index left behind would attach that site's carriers to this row.
            rows[groups.len() - 1].mutation_indices.clear();
        }
        rows[groups.len() - 1]
            .mutation_indices
            .push(mutation.mutation_index);
    }
}

/// The label for one allele state: the state's own base when the site is passed
/// through untouched, or the vocabulary's word for `index` when the site is being
/// relabelled. `None` only past the end of the vocabulary.
///
/// A borrow either way, so labelling a row allocates nothing.
fn label<'a>(
    labels: &'a [String],
    all_nucleotide: bool,
    index: usize,
    state: &'a [u8],
) -> Option<&'a str> {
    if all_nucleotide {
        // `is_nucleotide_state` guarantees one ASCII byte, so this is exact.
        std::str::from_utf8(state).ok()
    } else {
        labels.get(index).map(String::as_str)
    }
}

/// Allele states are arbitrary bytes in the table schema; render them lossily so
/// an error message is always printable.
fn render(state: &[u8]) -> String {
    if state.is_empty() {
        "<empty>".to_string()
    } else {
        format!("\"{}\"", String::from_utf8_lossy(state))
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// Spelled out at every call site that needs it, never taken from
    /// [`AlleleLabelling::default`]: relabelling is the opt-in arm, and a test
    /// that reached it through the default would keep passing if the default moved
    /// back — which is the regression this arm's tests exist to catch.
    const RELABEL: AlleleLabelling = AlleleLabelling::RelabelNonNucleotide;

    fn muts<'a>(entries: &[(usize, &'a [u8])]) -> Vec<SiteMutation<'a>> {
        entries
            .iter()
            .map(|(mutation_index, derived_state)| SiteMutation {
                mutation_index: *mutation_index,
                derived_state,
            })
            .collect()
    }

    fn split(
        ancestral: &[u8],
        entries: &[(usize, &[u8])],
        labelling: AlleleLabelling,
    ) -> Result<Vec<BiallelicRow>> {
        split_site(100.0, ancestral, &muts(entries), labelling)
    }

    /// One site the way these tests spell it: an ancestral state and the
    /// `(mutation table row, derived state)` pairs of its mutations.
    type Site<'a> = (&'a [u8], &'a [(usize, &'a [u8])]);

    fn pairs(rows: &[BiallelicRow]) -> Vec<(&str, &str)> {
        rows.iter()
            .map(|r| (r.ref_allele.as_str(), r.alt_allele.as_str()))
            .collect()
    }

    #[test]
    fn a_nucleotide_site_keeps_its_own_alleles() {
        let rows = split(b"C", &[(4, b"G")], AlleleLabelling::default()).expect("splittable");
        assert_eq!(pairs(&rows), vec![("C", "G")]);
        assert_eq!(rows[0].alt_index, 0);
        assert_eq!(rows[0].mutation_indices, vec![4]);
    }

    /// A binary mutation model is what a caller opts in for: `"0"`/`"1"` has no
    /// reference base and must be labelled before a row can exist.
    #[test]
    fn a_binary_model_site_is_labelled_onto_nucleotides() {
        let rows = split(b"0", &[(0, b"1")], RELABEL).expect("splittable");
        assert_eq!(pairs(&rows), vec![("A", "C")]);
    }

    /// A mixed site is the case that forces the policy to be per-site: labelling
    /// only the `"0"` would give REF `A` and ALT `A`.
    #[test]
    fn a_site_mixing_nucleotide_and_non_nucleotide_states_relabels_all_of_them() {
        let rows = split(b"0", &[(0, b"A")], RELABEL).expect("splittable");
        assert_eq!(pairs(&rows), vec![("A", "C")]);
        assert_ne!(
            rows[0].ref_allele, rows[0].alt_allele,
            "a REF equal to its ALT is not a variant"
        );
    }

    #[test]
    fn a_multiallelic_site_becomes_one_row_per_distinct_alt() {
        let rows = split(
            b"A",
            &[(0, b"T"), (1, b"C"), (2, b"G"), (3, b"T")],
            AlleleLabelling::default(),
        )
        .expect("splittable");
        assert_eq!(pairs(&rows), vec![("A", "C"), ("A", "G"), ("A", "T")]);
        assert_eq!(
            rows.iter().map(|r| r.alt_index).collect::<Vec<_>>(),
            [0, 1, 2]
        );
        assert_eq!(
            rows[2].mutation_indices,
            vec![0, 3],
            "both mutations carrying T belong to the same row"
        );
    }

    /// The plausible wrong implementation takes the mutations in table order. Two
    /// orderings of the same site must produce identical rows, or a re-sorted
    /// table would silently renumber ALTs between the two passes.
    #[test]
    fn mutation_table_order_does_not_affect_the_rows() {
        let forward = split(
            b"A",
            &[(0, b"T"), (1, b"C"), (2, b"G")],
            AlleleLabelling::default(),
        )
        .expect("splittable");
        let shuffled = split(
            b"A",
            &[(2, b"G"), (0, b"T"), (1, b"C")],
            AlleleLabelling::default(),
        )
        .expect("splittable");
        assert_eq!(forward, shuffled);
    }

    /// Beyond the fourth state the labels are two-character words, which the
    /// reference cannot store as a base. The rows are still emitted — losing them
    /// would lose carriers — but they must be identifiable.
    #[test]
    fn a_site_past_four_states_gets_multi_character_alt_labels() {
        let rows = split(b"0", &[(0, b"1"), (1, b"2"), (2, b"3"), (3, b"4")], RELABEL)
            .expect("splittable");
        assert_eq!(
            pairs(&rows),
            vec![("A", "C"), ("A", "G"), ("A", "T"), ("A", "AA")]
        );
        assert!(rows[..3].iter().all(BiallelicRow::alt_is_single_base));
        assert!(!rows[3].alt_is_single_base());
    }

    #[test]
    fn a_site_with_no_mutations_yields_no_rows() {
        let rows = split(b"A", &[], AlleleLabelling::default()).expect("splittable");
        assert!(rows.is_empty());
    }

    #[test]
    fn an_empty_ancestral_state_is_an_error() {
        let err = split(b"", &[(0, b"1")], AlleleLabelling::default()).expect_err("no REF");
        assert!(matches!(err, TreesError::Alleles { .. }));
        assert!(err.to_string().contains("REF"), "{err}");
    }

    /// A reversion has no ALT of its own — a row whose REF equals its ALT is not a
    /// variant — so it contributes no row while its mutation stays in the table,
    /// which is where the decode's ordering rule reaches it.
    #[test]
    fn a_reversion_contributes_no_row_and_leaves_the_alt_it_reverts_alone() {
        let rows = split(b"A", &[(0, b"T"), (1, b"A")], AlleleLabelling::default())
            .expect("a reversion is a shape, not a refusal");
        assert_eq!(pairs(&rows), vec![("A", "T")]);
        assert_eq!(
            rows[0].mutation_indices,
            vec![0],
            "the reversion belongs to no row; naming it here would make the decode count \
             its haplotypes as carriers of T"
        );
    }

    /// Every haplotype of such a site ends on the ancestral state, so it segregates
    /// nothing. The planner drops it as monomorphic, which it can only do if this
    /// function hands back the same emptiness a site with no mutations gives it.
    #[test]
    fn a_site_whose_only_mutations_are_reversions_yields_no_rows() {
        let reverting =
            split(b"A", &[(0, b"A"), (1, b"A")], AlleleLabelling::default()).expect("splittable");
        let unmutated = split(b"A", &[], AlleleLabelling::default()).expect("splittable");
        assert!(reverting.is_empty());
        assert_eq!(reverting, unmutated);
    }

    /// A reversion is the ancestral state, not a third one, so a site carrying it
    /// splits into one row per *other* derived state and no more.
    #[test]
    fn a_three_state_site_with_a_reversion_keeps_only_its_two_real_alts() {
        let rows = split(
            b"A",
            &[(0, b"T"), (1, b"A"), (2, b"C")],
            AlleleLabelling::default(),
        )
        .expect("splittable");
        assert_eq!(pairs(&rows), vec![("A", "C"), ("A", "T")]);
        assert_eq!(rows[0].mutation_indices, vec![2]);
        assert_eq!(rows[1].mutation_indices, vec![0]);
    }

    /// The relabelling arm is where dropping a reversion late rather than before
    /// grouping would still be visible: labels are assigned by ALT index, so a
    /// reversion that consumed index 1 would shift every real ALT's label by one and
    /// produce a deterministic, arbitrary, and *wrong* REF/ALT pair.
    #[test]
    fn a_reversion_consumes_no_label_from_the_relabelling_vocabulary() {
        let rows = split(b"0", &[(0, b"1"), (1, b"0"), (2, b"2")], RELABEL).expect("splittable");
        assert_eq!(pairs(&rows), vec![("A", "C"), ("A", "G")]);
    }

    #[test]
    fn more_states_than_the_policy_can_label_is_an_error() {
        let owned: Vec<Vec<u8>> = (0..MAX_LABELLED_STATES)
            .map(|i| format!("state{i}").into_bytes())
            .collect();
        let entries: Vec<(usize, &[u8])> = owned
            .iter()
            .enumerate()
            .map(|(i, s)| (i, s.as_slice()))
            .collect();
        let err = split(b"anc", &entries, RELABEL).expect_err("too many states");
        assert!(err.to_string().contains("distinct allele states"), "{err}");

        // One fewer state is exactly at the cap and must still succeed, so the
        // boundary is asserted rather than assumed.
        let ok = split(b"anc", &entries[..MAX_LABELLED_STATES - 1], RELABEL).expect("at the cap");
        assert_eq!(ok.len(), MAX_LABELLED_STATES - 1);
    }

    /// Taken through [`AlleleLabelling::default`] on purpose: refusing a
    /// binary-model site is what an unconfigured run must do, and a relabelled
    /// REF/ALT is indistinguishable from a real one once it is in a dataset.
    #[test]
    fn the_default_policy_rejects_a_binary_site_and_accepts_a_nucleotide_one() {
        let err = split(b"0", &[(0, b"1")], AlleleLabelling::default())
            .expect_err("binary states are not nucleotides");
        assert!(err.to_string().contains("not a single nucleotide"), "{err}");
        let rows =
            split(b"A", &[(0, b"T")], AlleleLabelling::default()).expect("nucleotide states pass");
        assert_eq!(pairs(&rows), vec![("A", "T")]);
    }

    /// The refusal has to be actionable without reading this file: a default
    /// msprime run hits it on its first site, and each of the three remedies is
    /// the only one available to some caller — authoring the tree sequence
    /// differently, the CLI flag, or the Python field.
    #[test]
    fn the_refusal_names_both_remedies_in_both_vocabularies() {
        let message = split(b"0", &[(0, b"1")], AlleleLabelling::RequireNucleotide)
            .expect_err("binary states are not nucleotides")
            .to_string();
        for remedy in [
            "msprime.JC69()",
            "--trees-allele-labelling relabel-non-nucleotide",
            "AlleleLabelling.RELABEL_NON_NUCLEOTIDE",
        ] {
            assert!(message.contains(remedy), "{remedy} missing from: {message}");
        }
    }

    /// Both passes call this function; equal inputs must give equal output down to
    /// the mutation index lists, since those decide which carriers a row gets.
    #[test]
    fn splitting_the_same_site_twice_gives_identical_rows() {
        let entries: &[(usize, &[u8])] = &[(7, b"1"), (2, b"2"), (5, b"1")];
        let first = split(b"0", entries, RELABEL).expect("splittable");
        let second = split(b"0", entries, RELABEL).expect("splittable");
        assert_eq!(first, second);
        assert_eq!(
            first[0].mutation_indices,
            vec![5, 7],
            "mutation indices are ordered within a row"
        );
    }

    /// The sites a reused scratch is most likely to corrupt: a wide site with
    /// two-character labels and long mutation lists, then narrower ones. A buffer
    /// that is appended to rather than cleared produces `"AAC"` for an ALT or an
    /// extra mutation index, neither of which crashes — it just plans the wrong
    /// row, so this is asserted against the allocating form site by site.
    #[test]
    fn a_reused_scratch_plans_the_same_rows_as_a_fresh_one() {
        // Widest first, so every later site is working in buffers that hold longer
        // strings and longer mutation lists than it needs.
        let sites: &[Site<'_>] = &[
            (
                b"0",
                &[(0, b"1"), (1, b"2"), (2, b"3"), (3, b"4"), (4, b"5")],
            ),
            (b"A", &[(5, b"T")]),
            (b"A", &[(6, b"T"), (7, b"C"), (8, b"T")]),
            (b"0", &[(9, b"1")]),
            (b"C", &[(10, b"G"), (11, b"A")]),
        ];

        let mut scratch = SplitScratch::new();
        // Twice around, so every call after the first is working in buffers a
        // previous site left dirty.
        for _ in 0..2 {
            for (ancestral, entries) in sites {
                let expected = split(ancestral, entries, RELABEL).expect("splittable");
                let actual =
                    split_site_into(100.0, ancestral, &muts(entries), RELABEL, &mut scratch)
                        .expect("splittable");
                assert_eq!(actual, expected.as_slice());
            }
        }
    }

    /// A rejected site must not leave rows behind that the next site then inherits.
    /// The refusal used here is the labelling-vocabulary cap, which — unlike the
    /// empty ancestral state — is reached only *after* grouping has already written
    /// its states and mutation indices into the buffers.
    #[test]
    fn a_scratch_reused_after_a_rejected_site_plans_the_next_site_correctly() {
        let mut scratch = SplitScratch::new();
        let wide = muts(&[(0, b"1"), (1, b"2"), (2, b"3"), (3, b"4")]);
        let ok = split_site_into(1.0, b"0", &wide, RELABEL, &mut scratch).expect("splittable");
        assert_eq!(ok.len(), 4);

        let owned: Vec<Vec<u8>> = (0..MAX_LABELLED_STATES)
            .map(|i| format!("state{i}").into_bytes())
            .collect();
        let entries: Vec<(usize, &[u8])> = owned
            .iter()
            .enumerate()
            .map(|(i, s)| (i + 4, s.as_slice()))
            .collect();
        split_site_into(2.0, b"anc", &muts(&entries), RELABEL, &mut scratch)
            .expect_err("more states than the vocabulary can name");

        let after = muts(&[(60, b"G")]);
        let rows = split_site_into(3.0, b"C", &after, RELABEL, &mut scratch).expect("splittable");
        assert_eq!(pairs(rows), vec![("C", "G")]);
        assert_eq!(rows[0].mutation_indices, vec![60]);
    }

    /// A monomorphic site returns no rows without touching the scratch, so the
    /// rows the previous site left in it must not be handed out.
    #[test]
    fn a_monomorphic_site_returns_no_rows_from_a_used_scratch() {
        let mut scratch = SplitScratch::new();
        let mutations = muts(&[(0, b"T")]);
        assert_eq!(
            split_site_into(
                1.0,
                b"A",
                &mutations,
                AlleleLabelling::default(),
                &mut scratch
            )
            .expect("splittable")
            .len(),
            1
        );
        assert!(
            split_site_into(2.0, b"A", &[], AlleleLabelling::default(), &mut scratch)
                .expect("splittable")
                .is_empty()
        );
    }
}
