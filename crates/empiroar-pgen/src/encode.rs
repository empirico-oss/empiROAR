//! Choosing how to store one variant record, and writing its bytes.
//!
//! The mirror of [`crate::decode`], and correctness-critical for the same
//! reason: every encoding here decodes into a plausible genotype vector when it
//! is wrong. A difflist whose group sizes forget the bias moves calls onto
//! neighbouring samples; a 1-bit selector naming the wrong pair inverts them.
//! Nothing raises an error.
//!
//! # Where these layouts come from
//!
//! From `pgen_spec.tex` (pinned at plink-ng `946e0a6c`) and from inverting this
//! crate's own decoder, whose constants are already spec-sourced and whose
//! tests assert against the specification's worked examples. **Not** from
//! another encoder. The specification and
//! [`crate::decode`] are the permitted sources, and the external oracle is
//! what proves the answer.
//!
//! # Why the exact minimum rather than a heuristic
//!
//! Bits 0-2 of a record type admit eight values and the specification reserves
//! one, so for a biallelic hard-call record the candidates below are the
//! *complete* set it defines. Given a complete set, taking the smallest is
//! simpler to state than any threshold rule and cannot lose to one per record.
//! It is not globally optimal, because choosing an LD record denies the next
//! variant a fresher base -- see [`LdBase`] -- but that is a property of the
//! sequence, not of any record.
//!
//! # Why bitmaps rather than a call vector
//!
//! A difflist is "the ascending sample indices outside one category, with their
//! calls", which is what a roaring bitmap already is. Handing this a dense
//! `Vec<HardCallCategory>` would mean flattening three bitmaps into N entries
//! and then walking all N to find the few that matter. Taking the bitmaps makes
//! the category counts a cardinality query rather than a pass, makes an entry
//! list cost O(entries) rather than O(samples), and lets both LD candidates be
//! *sized* by set algebra that never materialises a difference at all.

use croaring::Bitmap;

use crate::difflist::{difflist_lower_bound, write_difflist};
use crate::spec::{
    bitarray_bytes, one_bit_selector, packed_2bit_bytes, HardCallCategory, MainTrack,
};

/// How many candidates can be in flight: three difflist-outside, one 1-bit, and
/// the two LD forms. Raw is measured arithmetically and never queued.
const MAX_CANDIDATES: usize = 6;

/// The longest difflist a record of this kind may carry.
///
/// # Why there is a cap at all, and where these numbers come from
///
/// A difflist is not merely "smaller when it is shorter": past a point the
/// format forbids one outright. `plink2 --validate` refuses a file that goes
/// over, even though plink2's own reader, `--export vcf` and `--pgen-diff` all
/// accept it and return the right genotypes. Producing a record smaller than
/// raw is therefore not sufficient -- it also has to be one the format allows,
/// and nothing about the bytes reveals the difference.
///
/// Both limits were **measured** against real plink2 rather than read out of
/// another encoder. The probe laid out variants whose difflists
/// grow by one entry each, asked which one `plink2 --validate` named first, and
/// read the refused record's actual difflist length back out of the bytes. It
/// is checked in at `tests/pgen_reference_oracle/measure_difflist_caps.py` and
/// re-derives this table, so the numbers below can be reproduced rather than
/// taken on trust, and re-measured if a future plink2 moves them:
///
/// | samples | longest standalone | longest inside a 1-bit record |
/// |---------|--------------------|-------------------------------|
/// | 160     | 20                 | 9                             |
/// | 320     | 40                 | 19                            |
/// | 400     | 50                 | 24                            |
/// | 640     | 80                 | 39                            |
/// | 999     | 124                | 61                            |
/// | 1000    | 125                | 61                            |
/// | 1001    | 125                | 61                            |
/// | 1005    | 125                | 61                            |
/// | 1600    | 200                | 99                            |
///
/// A standalone difflist -- the whole of a type 4, 6, 7, 2 or 3 record -- fits
/// `N/8`. The difflist *inside* a 1-bit record is held to `N/16 - 1`, which is
/// tighter and is not a rounding artefact: at 1000 samples `N/16` is 62.5 and
/// the longest accepted is 61, not 62.
///
/// Both divisions truncate, which the four-figure rows are there to establish
/// and which no multiple of 8 could: 999/8 is 124.875 and the cap is 124, while
/// 1005/8 is 125.625 and the cap is still 125.
///
/// The practical effect is that a variant with between an eighth and roughly a
/// fifth of its calls outside one category cannot use a difflist even
/// though one would be smaller, and falls to the 1-bit encoding or to raw --
/// which is what plink2 does with those variants too.
fn max_difflist_entries(track: MainTrack, sample_count: u32) -> usize {
    match track {
        MainTrack::OneBit => ((sample_count / 16) as usize).saturating_sub(1),
        _ => (sample_count / 8) as usize,
    }
}

/// One variant's calls, as three ascending sample sets.
///
/// # Invariants
///
/// **No index at or beyond `sample_count`.** The encoder counts with
/// `cardinality` and sizes candidates by set algebra, so a stray index past the
/// cohort would not merely be skipped: it would inflate a count, and the chosen
/// encoding could then disagree with its own entry list.
///
/// **The three sets are pairwise disjoint**, since a sample has one call. The
/// sizing arithmetic leans on this everywhere -- the four `agree` terms are
/// disjoint groups only if their inputs are, and hom-REF is defined as whatever
/// is in none of the three. Note that [`Self::code_of`] would *resolve* an
/// overlap by priority while the counts would not, so an overlap makes the two
/// disagree rather than raising anything.
///
/// Establishing both is the caller's job. `ProjectedCalls` in
/// [`crate::export`] is the only production construction site and takes its
/// three sets from `ExportCalls`, which decodes them from one ROAR row.
#[derive(Debug, Clone, Copy)]
pub struct VariantCalls<'a> {
    pub hets: &'a Bitmap,
    pub alt_homs: &'a Bitmap,
    pub missings: &'a Bitmap,
    pub sample_count: u32,
}

impl VariantCalls<'_> {
    /// The PGEN two-bit code for one sample.
    ///
    /// Hom-REF is the fallthrough because it is not stored: the three bitmaps
    /// are disjoint and everything outside them is hom-REF. That is also why
    /// hom-REF is code `0`, and why a zeroed buffer is already a valid hom-REF
    /// record.
    #[inline]
    fn code_of(&self, sample: u32) -> u8 {
        if self.hets.contains(sample) {
            1
        } else if self.alt_homs.contains(sample) {
            2
        } else if self.missings.contains(sample) {
            3
        } else {
            0
        }
    }

    /// Samples per category, indexed by PGEN code.
    ///
    /// Hom-REF comes from the union rather than from `n` minus the three
    /// cardinalities. The two agree whenever the sets are disjoint, as the type
    /// requires, but the union cannot underflow if they ever are not -- and an
    /// underflow here would wrap into a `u64` that then sizes every candidate
    /// and passes the difflist cap check.
    fn counts(&self, occupied: &Bitmap) -> [u64; 4] {
        [
            u64::from(self.sample_count) - occupied.cardinality(),
            self.hets.cardinality(),
            self.alt_homs.cardinality(),
            self.missings.cardinality(),
        ]
    }

    /// The stored bitmap for a category, for the three that have one.
    fn bitmap_of(&self, code: u8) -> Option<&Bitmap> {
        match code {
            1 => Some(self.hets),
            2 => Some(self.alt_homs),
            3 => Some(self.missings),
            _ => None,
        }
    }
}

/// The most recent record that was not LD-compressed: what the LD encodings
/// diff against.
///
/// Owned rather than borrowed, because the calls handed to the writer point
/// into a decode scratch buffer that the next variant overwrites. `occupied` is
/// cached beside the three bitmaps since both LD candidates need it and
/// rebuilding it per variant would be two unions a row for nothing.
#[derive(Debug)]
struct LdBase {
    hets: Bitmap,
    alt_homs: Bitmap,
    missings: Bitmap,
    /// `hets | alt_homs | missings`; hom-REF is its complement.
    occupied: Bitmap,
}

/// Buffers reused across every variant of an export.
///
/// One allocation per buffer for a whole run rather than one per row: at
/// whole-genome scale the per-variant allocation is the cost, not the encoding.
#[derive(Debug, Default)]
pub struct EncodeScratch {
    /// The winning record's bytes.
    body: Vec<u8>,
    /// The candidate currently being measured.
    candidate: Vec<u8>,
    ids: Vec<u32>,
    codes: Vec<u8>,
    /// `hets | alt_homs | missings` for the variant in hand.
    occupied: Bitmap,
    /// The complement of `occupied`, built only when a candidate needs it.
    hom_ref: Bitmap,
    hom_ref_ready: bool,
    /// The sample set the candidate in hand lists.
    set: Bitmap,
    /// One term of a set expression, so building one allocates nothing.
    tmp: Bitmap,
    base: Option<LdBase>,
}

impl EncodeScratch {
    pub fn new() -> Self {
        Self::default()
    }

    /// Forget the LD base, so the next record cannot be LD-compressed.
    ///
    /// Called at a variant block boundary. The specification forbids the first
    /// record of a block from being LD-compressed, and
    /// [`crate::header::PgenHeader::ld_base_of`] relies on that to terminate
    /// its backward scan instead of walking into the previous block.
    pub fn drop_ld_base(&mut self) {
        self.base = None;
    }

    /// The hom-REF set, materialised on first use for this variant.
    ///
    /// Lazy on purpose. For a rare variant the complement is nearly the whole
    /// cohort, so this is the one genuinely O(N) structure the encoder can
    /// build, and only the inverted-LD candidate ever needs it -- the 1-bit
    /// candidate avoids it by subtracting from `occupied` instead.
    fn hom_ref(&mut self, sample_count: u32) -> &Bitmap {
        if !self.hom_ref_ready {
            self.hom_ref.clone_from(&self.occupied);
            self.hom_ref.flip_inplace(0..sample_count);
            self.hom_ref_ready = true;
        }
        &self.hom_ref
    }
}

/// One candidate encoding, before it is known whether it is worth building.
#[derive(Debug, Clone, Copy)]
struct Candidate {
    track: MainTrack,
    /// Entries its difflist would carry.
    entries: usize,
    /// Bytes ahead of that difflist: the 1-bit selector and bitarray, else none.
    prefix: usize,
}

impl Candidate {
    fn lower_bound(&self, sample_count: u32) -> usize {
        self.prefix + difflist_lower_bound(self.entries, sample_count)
    }
}

/// Choose the smallest legal encoding for one variant and write its bytes.
///
/// Returns the record type byte and the body, borrowed from `scratch`. The
/// caller appends the body and records the pair in the index; the buffers are
/// reused on the next call.
pub fn choose_record<'s>(
    calls: &VariantCalls<'_>,
    scratch: &'s mut EncodeScratch,
) -> (u8, &'s [u8]) {
    let n = calls.sample_count;

    // The disjointness [`VariantCalls`] documents, checked where the encoder
    // takes delivery of the value. An overlap is not caught anywhere else: the
    // counts and `code_of` would simply disagree about the offending sample,
    // and the record written would be internally consistent and wrong. Three
    // vectorized intersections, and only in a debug build -- a release export
    // pays nothing, and every test pays for a caller that got this wrong.
    debug_assert!(
        calls.hets.and_cardinality(calls.alt_homs) == 0
            && calls.hets.and_cardinality(calls.missings) == 0
            && calls.alt_homs.and_cardinality(calls.missings) == 0,
        "a sample has one call, so the het, hom-ALT and missing sets must be pairwise disjoint"
    );

    // Wanted by the difflist-outside-hom-REF candidate, by both LD candidates'
    // size algebra, by the hom-REF count, and by the base this record may
    // become. Two vectorized unions, once per variant.
    scratch.occupied.clone_from(calls.hets);
    scratch.occupied.or_inplace(calls.alt_homs);
    scratch.occupied.or_inplace(calls.missings);
    scratch.hom_ref_ready = false;
    let counts = calls.counts(&scratch.occupied);

    let (candidates, queued) = enumerate_candidates(calls, &counts, scratch);

    // Raw needs no trial encoding: its size is fixed by the cohort. Starting
    // from it means a candidate is built only when it could already win.
    let mut best_track = MainTrack::Raw;
    let mut best_len = packed_2bit_bytes(n as usize);
    scratch.body.clear();

    let mut order = [0usize; MAX_CANDIDATES];
    order.iter_mut().enumerate().for_each(|(i, slot)| *slot = i);
    order[..queued].sort_by_key(|&i| candidates[i].lower_bound(n));

    for &index in &order[..queued] {
        let candidate = candidates[index];
        if candidate.lower_bound(n) >= best_len {
            // Ascending by lower bound, so nothing after this can win either.
            break;
        }
        let listed = encode_candidate(calls, &counts, candidate, scratch);

        // The cap was applied to a *predicted* entry count, and for the two LD
        // tracks that prediction comes from cardinality algebra that never
        // materialises the set it is sizing. Re-checking against what was
        // actually listed makes the cap an enforced invariant rather than a
        // consequence of the algebra being right, because the failure it guards
        // against is silent: an over-long difflist decodes correctly through
        // every reader and is refused only by `plink2 --validate`.
        debug_assert_eq!(
            listed, candidate.entries,
            "{:?} listed {listed} entries against a predicted {}",
            candidate.track, candidate.entries
        );
        if listed > max_difflist_entries(candidate.track, n) {
            continue;
        }

        if scratch.candidate.len() < best_len {
            best_len = scratch.candidate.len();
            best_track = candidate.track;
            std::mem::swap(&mut scratch.body, &mut scratch.candidate);
        }
    }

    if best_track == MainTrack::Raw {
        write_raw(calls, &mut scratch.body);
    }

    // Only a self-contained record can serve as the next base. Adopting in
    // place reuses the base's allocations rather than cloning four fresh
    // bitmaps every time the base advances.
    if !best_track.is_ld_compressed() {
        adopt_base(calls, scratch);
    }

    (best_track.to_type_byte(), &scratch.body)
}

/// Every candidate worth considering, sized without building any of them.
fn enumerate_candidates(
    calls: &VariantCalls<'_>,
    counts: &[u64; 4],
    scratch: &EncodeScratch,
) -> ([Candidate; MAX_CANDIDATES], usize) {
    let n = u64::from(calls.sample_count);
    let mut out = [Candidate {
        track: MainTrack::Raw,
        entries: 0,
        prefix: 0,
    }; MAX_CANDIDATES];
    let mut queued = 0;

    // Every candidate below carries a difflist, so every one is subject to a
    // length cap. Admitting an over-long one produces a file that decodes
    // correctly everywhere and that `plink2 --validate` rejects.
    let admit = |out: &mut [Candidate; MAX_CANDIDATES], queued: &mut usize, c: Candidate| {
        if c.entries <= max_difflist_entries(c.track, calls.sample_count) {
            out[*queued] = c;
            *queued += 1;
        }
    };

    for default in [
        HardCallCategory::HomRef,
        HardCallCategory::HomAlt,
        HardCallCategory::Missing,
    ] {
        admit(
            &mut out,
            &mut queued,
            Candidate {
                track: MainTrack::DifflistOutside(default),
                entries: (n - counts[default.to_pgen_code() as usize]) as usize,
                prefix: 0,
            },
        );
    }

    if let Some((low, high)) = one_bit_pair(counts) {
        admit(
            &mut out,
            &mut queued,
            Candidate {
                track: MainTrack::OneBit,
                entries: (n - counts[low as usize] - counts[high as usize]) as usize,
                // The selector byte, then one bit per sample.
                prefix: 1 + bitarray_bytes(calls.sample_count as usize),
            },
        );
    }

    if let Some(base) = scratch.base.as_ref() {
        // Sized by cardinality algebra alone. Counting the samples that already
        // agree with the base is four vectorized queries; materialising the
        // difference first would be a pass over the cohort per candidate, for a
        // candidate that usually loses.
        let agree = calls.hets.and_cardinality(&base.hets)
            + calls.alt_homs.and_cardinality(&base.alt_homs)
            + calls.missings.and_cardinality(&base.missings)
            // Hom-REF on both sides: outside the union of the two occupied sets.
            + (n - scratch.occupied.or_cardinality(&base.occupied));
        admit(
            &mut out,
            &mut queued,
            Candidate {
                track: MainTrack::LdDiff,
                entries: (n - agree) as usize,
                prefix: 0,
            },
        );

        // The inverted form compares against the base with hom-REF and hom-ALT
        // exchanged, so the two homozygous terms cross over: this record's
        // hom-ALTs have to meet the base's hom-REFs, and its hom-REFs the
        // base's hom-ALTs. Both are `andnot` against an occupied set, so
        // neither complement is built.
        let agree_inverted = calls.hets.and_cardinality(&base.hets)
            + calls.missings.and_cardinality(&base.missings)
            + calls.alt_homs.andnot_cardinality(&base.occupied)
            + base.alt_homs.andnot_cardinality(&scratch.occupied);
        admit(
            &mut out,
            &mut queued,
            Candidate {
                track: MainTrack::LdDiffInverted,
                entries: (n - agree_inverted) as usize,
                prefix: 0,
            },
        );
    }

    (out, queued)
}

/// The two commonest categories, as PGEN codes ordered low then high.
///
/// `None` when fewer than two categories are present: a 1-bit record would then
/// spend a bitarray distinguishing something from nothing, and the
/// difflist-outside candidate for the single occupied category is strictly
/// smaller.
fn one_bit_pair(counts: &[u64; 4]) -> Option<(u8, u8)> {
    let mut order = [0u8, 1, 2, 3];
    order.sort_by_key(|&code| std::cmp::Reverse(counts[code as usize]));
    if counts[order[1] as usize] == 0 {
        return None;
    }
    let (low, high) = (order[0].min(order[1]), order[0].max(order[1]));
    // Every pair of distinct codes is one the specification names, so this is
    // total in practice. Consulted rather than assumed so that the writer's
    // table and the reader's stay the same table.
    one_bit_selector(low, high).map(|_| (low, high))
}

/// Main track encoding `0`: a packed array of two-bit codes.
///
/// Zeroed and then scattered into rather than walked sample by sample. Hom-REF
/// is code `0`, so after the memset every hom-REF sample is already right and
/// only the samples in the three bitmaps cost anything.
fn write_raw(calls: &VariantCalls<'_>, out: &mut Vec<u8>) {
    out.clear();
    out.resize(packed_2bit_bytes(calls.sample_count as usize), 0);
    for code in [1u8, 2, 3] {
        let bitmap = calls.bitmap_of(code).expect("1, 2 and 3 are stored");
        for sample in bitmap.iter() {
            out[sample as usize / 4] |= code << ((sample as usize % 4) * 2);
        }
    }
}

/// Build one candidate's bytes, returning how many entries its difflist listed.
///
/// The count is returned rather than recomputed by the caller because it is the
/// only thing that proves the record is legal, and only this function knows it.
fn encode_candidate(
    calls: &VariantCalls<'_>,
    counts: &[u64; 4],
    candidate: Candidate,
    scratch: &mut EncodeScratch,
) -> usize {
    let n = calls.sample_count;
    scratch.candidate.clear();

    let pre_inversion = match candidate.track {
        MainTrack::Raw => unreachable!("raw is measured rather than encoded"),
        MainTrack::DifflistOutside(default) => {
            listed_set(calls, default, scratch);
            false
        }
        MainTrack::OneBit => {
            write_one_bit_prefix(calls, counts, scratch);
            false
        }
        MainTrack::LdDiff => {
            difference_set(calls, false, scratch);
            false
        }
        MainTrack::LdDiffInverted => {
            difference_set(calls, true, scratch);
            true
        }
    };

    collect_entries(calls, pre_inversion, scratch);
    let EncodeScratch {
        ids,
        codes,
        candidate: out,
        ..
    } = scratch;
    write_difflist(ids, codes, n, out);
    ids.len()
}

/// The samples a difflist-outside record lists: everything but `default`.
fn listed_set(calls: &VariantCalls<'_>, default: HardCallCategory, scratch: &mut EncodeScratch) {
    match default {
        // The union is already to hand, and it is exactly the non-hom-REFs.
        HardCallCategory::HomRef => scratch.set.clone_from(&scratch.occupied),
        HardCallCategory::HomAlt | HardCallCategory::Missing => {
            let inside = calls
                .bitmap_of(default.to_pgen_code())
                .expect("hom-ALT and missing are stored");
            scratch.set.clone_from(inside);
            scratch.set.flip_inplace(0..calls.sample_count);
        }
        HardCallCategory::Het => unreachable!("encoding 5 is reserved by the specification"),
    }
}

/// The 1-bit record's selector and bitarray, and the set its difflist corrects.
fn write_one_bit_prefix(calls: &VariantCalls<'_>, counts: &[u64; 4], scratch: &mut EncodeScratch) {
    let n = calls.sample_count;
    let (low, high) = one_bit_pair(counts).expect("the candidate was admitted");
    scratch
        .candidate
        .push(one_bit_selector(low, high).expect("a legal pair"));

    // Hom-REF is code 0 and so is always the *low* member of any pair, which is
    // what guarantees `high` is one of the three stored bitmaps and spares this
    // the complement.
    let high_bitmap = calls.bitmap_of(high).expect("high is never hom-REF");
    let bits_at = scratch.candidate.len();
    scratch
        .candidate
        .resize(bits_at + bitarray_bytes(n as usize), 0);
    for sample in high_bitmap.iter() {
        scratch.candidate[bits_at + sample as usize / 8] |= 1 << (sample as usize % 8);
    }

    // The difflist carries everyone in neither category. Samples outside the
    // pair are left clear in the bitarray and corrected here, which is what
    // makes the difflist's override semantics load-bearing rather than
    // decorative.
    match calls.bitmap_of(low) {
        // Both members are stored: complement their union.
        Some(low_bitmap) => {
            scratch.set.clone_from(low_bitmap);
            scratch.set.or_inplace(high_bitmap);
            scratch.set.flip_inplace(0..n);
        }
        // The low member is hom-REF, so the complement of the pair is the
        // occupied set minus the high category -- no complement needed.
        None => {
            scratch.set.clone_from(&scratch.occupied);
            scratch.set.andnot_inplace(high_bitmap);
        }
    }
}

/// The samples whose call differs from the base, optionally comparing against
/// the base with hom-REF and hom-ALT exchanged.
///
/// The four categories partition the cohort, so a sample whose call differs
/// must disagree about membership of at least one of them, and the union of the
/// disagreements over any three is already the whole difference. That is why
/// hom-REF needs no term of its own here.
fn difference_set(calls: &VariantCalls<'_>, inverted: bool, scratch: &mut EncodeScratch) {
    let n = calls.sample_count;
    if inverted {
        // Under inversion this record's hom-ALTs are its hom-REFs, so the
        // homozygous term is the hom-REF set against the base's hom-ALTs.
        scratch.hom_ref(n);
    }
    let EncodeScratch {
        set,
        tmp,
        hom_ref,
        base,
        ..
    } = scratch;
    let base = base.as_ref().expect("an LD candidate requires a base");
    let homozygous = if inverted { &*hom_ref } else { calls.alt_homs };

    // Built with in-place operations against two reused bitmaps rather than
    // `a.xor(b)` expressions, which would allocate a fresh bitmap per term per
    // variant.
    set.clone_from(calls.hets);
    set.xor_inplace(&base.hets);
    for (mine, theirs) in [
        (calls.missings, &base.missings),
        (homozygous, &base.alt_homs),
    ] {
        tmp.clone_from(mine);
        tmp.xor_inplace(theirs);
        set.or_inplace(tmp);
    }
}

/// Walk the chosen set in ascending order, recording each sample's call.
///
/// `pre_inversion` is for record type `3`, whose difflist carries the calls
/// *before* the final hom-REF/hom-ALT swap. The decoder inverts after patching,
/// so the encoder has to invert before listing.
fn collect_entries(calls: &VariantCalls<'_>, pre_inversion: bool, scratch: &mut EncodeScratch) {
    let EncodeScratch {
        set, ids, codes, ..
    } = scratch;
    ids.clear();
    codes.clear();
    for sample in set.iter() {
        let code = calls.code_of(sample);
        ids.push(sample);
        codes.push(if pre_inversion {
            HardCallCategory::from_pgen_code(code)
                .inverted()
                .to_pgen_code()
        } else {
            code
        });
    }
}

fn adopt_base(calls: &VariantCalls<'_>, scratch: &mut EncodeScratch) {
    match scratch.base.as_mut() {
        Some(base) => {
            base.hets.clone_from(calls.hets);
            base.alt_homs.clone_from(calls.alt_homs);
            base.missings.clone_from(calls.missings);
            base.occupied.clone_from(&scratch.occupied);
        }
        None => {
            scratch.base = Some(LdBase {
                hets: calls.hets.clone(),
                alt_homs: calls.alt_homs.clone(),
                missings: calls.missings.clone(),
                occupied: scratch.occupied.clone(),
            })
        }
    }
}
