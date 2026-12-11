//! The VCF genotype decode table.
//!
//! Read this file as the specification for what `empiroar-vcf` believes a VCF
//! genotype means. `DS` in particular is decoded through noodles' untyped
//! series API — noodles-vcf has no `DS` key constant, because `DS` is a
//! convention of imputation tools rather than a reserved VCF key — so nothing
//! in the type system pins that behaviour. These assertions do.
//!
//! Fixtures are literal VCF text parsed by noodles rather than hand-built
//! `RecordBuf`s, so the tests exercise the same parse production does and a
//! reader can check a case against the VCF spec without knowing noodles.

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;
use empiroar_core::hard_call_rule::{
    resolve_hard_call_rule, HardCallChoice, HardCallRule, RuleSupport, SourceField,
};
use empiroar_vcf::semantics::{
    DecodeErrorKind, HalfCallPolicy, MultiallelicPolicy, MultiallelicSplitter, PloidyPolicy,
    SkipReason, SymbolicAltPolicy, UnknownContigPolicy, VcfDecodeOptions, VcfGenotypeDecoder,
};
use noodles::vcf::variant::RecordBuf;
use noodles::vcf::Header;

/// `choice` resolved to read `field`, as a plan resolves it from a header.
fn rule(field: SourceField, choice: HardCallChoice) -> HardCallRule {
    let reads = RuleSupport {
        file: Ok(field),
        probability: Ok(field),
        dosage: Ok(field),
    };
    resolve_hard_call_rule("test.vcf", None, &reads, Some(choice)).unwrap()
}

fn reading(field: SourceField, choice: HardCallChoice) -> VcfDecodeOptions {
    VcfDecodeOptions {
        hard_calls: rule(field, choice),
        ..VcfDecodeOptions::default()
    }
}

/// `--hard-calls dosage` reading `DS`.
fn ds(max_dosage_distance: f32) -> VcfDecodeOptions {
    reading(
        SourceField::Ds,
        HardCallChoice::Dosage {
            max_dosage_distance,
        },
    )
}

/// `--hard-calls probability` reading `GP`.
fn gp(min_probability: f32) -> VcfDecodeOptions {
    reading(
        SourceField::Gp,
        HardCallChoice::Probability { min_probability },
    )
}

/// `--hard-calls dosage` reading the expected dosage under `GP`.
fn gp_dosage(max_dosage_distance: f32) -> VcfDecodeOptions {
    reading(
        SourceField::Gp,
        HardCallChoice::Dosage {
            max_dosage_distance,
        },
    )
}

const HEADER: &str = "\
##fileformat=VCFv4.3
##contig=<ID=chr1,length=1000000>
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"ALT dosage\">
##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype posteriors\">
##FORMAT=<ID=PL,Number=G,Type=Integer,Description=\"Phred likelihoods\">
";

/// The same header, but with `DS` declared `Type=String`.
///
/// Real imputation output does this, and it is the only route by which a
/// non-numeric `DS` reaches this crate's own parser rather than noodles'.
const STRING_DS_HEADER: &str = "\
##fileformat=VCFv4.3
##contig=<ID=chr1,length=1000000>
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
##FORMAT=<ID=DS,Number=A,Type=String,Description=\"ALT dosage\">
";

/// Parse a header plus body into a header and its records.
///
/// `samples` are the sample column names; each line of `body` is a full VCF
/// data line, tab-separated from `CHROM` onward.
fn parse_with(header_text: &str, samples: &[&str], body: &str) -> (Header, Vec<RecordBuf>) {
    let mut text = String::from(header_text);
    text.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
    for sample in samples {
        text.push('\t');
        text.push_str(sample);
    }
    text.push('\n');
    text.push_str(body);

    let mut reader = noodles::vcf::io::Reader::new(text.as_bytes());
    let header = reader.read_header().expect("header must parse");
    let records = reader
        .record_bufs(&header)
        .collect::<std::io::Result<Vec<_>>>()
        .expect("records must parse");
    (header, records)
}

/// Parse a body with `sample_count` generically-named samples.
fn parse_n_with(header_text: &str, sample_count: usize, body: &str) -> (Header, Vec<RecordBuf>) {
    let names: Vec<String> = (0..sample_count).map(|i| format!("s{i}")).collect();
    let refs: Vec<&str> = names.iter().map(String::as_str).collect();
    parse_with(header_text, &refs, body)
}

/// Parse a body with `sample_count` generically-named samples and the standard
/// numerically-typed header.
fn parse_n(sample_count: usize, body: &str) -> (Header, Vec<RecordBuf>) {
    parse_n_with(HEADER, sample_count, body)
}

/// Compact per-sample rendering of a decoded row: `0` hom-ref, `1` het,
/// `2` hom-alt, `.` missing. Keeps the assertions readable as a table.
fn render(genotype: &ETXRoaringGenotype, sample_count: usize) -> String {
    (0..sample_count)
        .map(|i| {
            let i = i as u32;
            let het = genotype.hets.contains(i);
            let hom = genotype.encoded_homs.contains(i);
            let missing = genotype.missings.contains(i);
            assert!(
                usize::from(het) + usize::from(hom) + usize::from(missing) <= 1,
                "sample {i} is in more than one bitmap: het={het} hom={hom} missing={missing}"
            );
            match (het, hom, missing) {
                (true, _, _) => '1',
                (_, true, _) => '2',
                (_, _, true) => '.',
                _ => '0',
            }
        })
        .collect()
}

/// Decode ALT `alt_index` of the single record in `body` under `options`.
fn decode_with(
    options: VcfDecodeOptions,
    sample_count: usize,
    body: &str,
    alt_index: usize,
) -> String {
    let (header, records) = parse_n(sample_count, body);
    let decoder = VcfGenotypeDecoder::new(options).expect("options must validate");
    let mut out = ETXRoaringGenotype::new("v".to_string());
    decoder
        .decode(&records[0], &header, alt_index, &mut out)
        .unwrap_or_else(|e| panic!("decode must succeed: {e}"));
    render(&out, sample_count)
}

/// As [`decode_with`], with an explicit header.
fn decode_with_header(
    header_text: &str,
    options: VcfDecodeOptions,
    sample_count: usize,
    body: &str,
    alt_index: usize,
) -> String {
    let (header, records) = parse_n_with(header_text, sample_count, body);
    let decoder = VcfGenotypeDecoder::new(options).expect("options must validate");
    let mut out = ETXRoaringGenotype::new("v".to_string());
    decoder
        .decode(&records[0], &header, alt_index, &mut out)
        .unwrap_or_else(|e| panic!("decode must succeed: {e}"));
    render(&out, sample_count)
}

/// Decode ALT 0 of the single record in `body` under default options.
fn decode(sample_count: usize, body: &str) -> String {
    decode_with(VcfDecodeOptions::default(), sample_count, body, 0)
}

/// Decode expecting failure, returning the error kind.
fn decode_err(
    options: VcfDecodeOptions,
    sample_count: usize,
    body: &str,
    alt_index: usize,
) -> DecodeErrorKind {
    decode_err_with(HEADER, options, sample_count, body, alt_index)
}

/// As [`decode_err`], with an explicit header.
fn decode_err_with(
    header_text: &str,
    options: VcfDecodeOptions,
    sample_count: usize,
    body: &str,
    alt_index: usize,
) -> DecodeErrorKind {
    let (header, records) = parse_n_with(header_text, sample_count, body);
    let decoder = VcfGenotypeDecoder::new(options).expect("options must validate");
    let mut out = ETXRoaringGenotype::new("v".to_string());
    decoder
        .decode(&records[0], &header, alt_index, &mut out)
        .expect_err("decode must fail")
        .kind()
        .clone()
}

// ---------------------------------------------------------------------------
// GT
// ---------------------------------------------------------------------------

/// The base case, and the one that must never change: a caller's own hard call
/// is stored verbatim, and phase is dropped (`0|1` decodes as `0/1` does).
#[test]
fn gt_maps_the_four_diploid_states_and_ignores_phase() {
    let calls = decode(
        5,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\t1/1\t./.\t0|1\n",
    );
    assert_eq!(calls, "012.1");
}

/// A haploid ALT call is a homozygote by default. This is PLINK's convention
/// for male chrX/chrY, and it is what keeps allele-count arithmetic agreeing
/// between the two formats — a haploid ALT contributes one ALT copy out of one.
#[test]
fn gt_haploid_collapses_to_homozygous_by_default() {
    let calls = decode(2, "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0\t1\n");
    assert_eq!(calls, "02");
}

#[test]
fn gt_haploid_becomes_missing_under_haploid_as_missing() {
    let options = VcfDecodeOptions {
        ploidy: PloidyPolicy::HaploidAsMissing,
        ..Default::default()
    };
    let calls = decode_with(options, 2, "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0\t1\n", 0);
    assert_eq!(calls, "..");
}

#[test]
fn gt_haploid_aborts_under_diploid_only() {
    let options = VcfDecodeOptions {
        ploidy: PloidyPolicy::DiploidOnly,
        ..Default::default()
    };
    let kind = decode_err(options, 1, "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t1\n", 0);
    assert_eq!(kind, DecodeErrorKind::UnsupportedPloidy { ploidy: 1 });
}

/// A half-call is genuinely unknown, so the default is missing rather than an
/// invented allele. PLINK 2's `--vcf-half-call` defaults to `error`; the
/// deviation is deliberate and both of its other modes are available.
#[test]
fn gt_half_call_is_missing_by_default() {
    let calls = decode(2, "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t./1\t1/.\n");
    assert_eq!(calls, "..");
}

#[test]
fn gt_half_call_becomes_het_under_reference_policy() {
    let options = VcfDecodeOptions {
        half_call: HalfCallPolicy::Reference,
        ..Default::default()
    };
    let calls = decode_with(options, 2, "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t./1\t./0\n", 0);
    // `./1` gains a REF copy and becomes a het; `./0` gains one and is hom-ref.
    assert_eq!(calls, "10");
}

#[test]
fn gt_half_call_aborts_under_error_policy() {
    let options = VcfDecodeOptions {
        half_call: HalfCallPolicy::Error,
        ..Default::default()
    };
    let kind = decode_err(options, 1, "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t./1\n", 0);
    assert_eq!(kind, DecodeErrorKind::HalfCall { ploidy: 2 });
}

/// The split rule that is easiest to get wrong: on the row for ALT 1, a `0/2`
/// call has no copy of ALT 1, so it is hom-**ref**, not het. This is
/// `bcftools norm -m-any` and it is forced by storage — the row has one ALT
/// slot, so allele 2 has nowhere to go.
#[test]
fn gt_folds_other_alts_into_ref_per_split_row() {
    let body = "chr1\t100\t.\tA\tG,T\t.\t.\t.\tGT\t0/1\t0/2\t1/2\t2/2\n";
    let row_g = decode_with(VcfDecodeOptions::default(), 4, body, 0);
    let row_t = decode_with(VcfDecodeOptions::default(), 4, body, 1);
    // ALT=G row: 0/1 het, 0/2 hom-ref, 1/2 het, 2/2 hom-ref.
    assert_eq!(row_g, "1010");
    // ALT=T row: 0/1 hom-ref, 0/2 het, 1/2 het, 2/2 hom-alt.
    assert_eq!(row_t, "0112");
}

#[test]
fn gt_collapses_ploidy_above_two_by_alt_copy_count() {
    let calls = decode(3, "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/0/0\t0/1/1\t1/1/1\n");
    assert_eq!(calls, "012");
}

/// A row's orientation is authoritative, never provisional: VCF REF/ALT are
/// definitional, so reference alignment has nothing left to decide.
#[test]
fn decoded_rows_are_marked_alt_encoded() {
    let (header, records) = parse_n(1, "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\n");
    let decoder = VcfGenotypeDecoder::default();
    let mut out = ETXRoaringGenotype::new("v".to_string());
    decoder.decode(&records[0], &header, 0, &mut out).unwrap();
    assert_eq!(out.orientation(), VariantOrientation::ALT_ENCODED);
}

/// Decoding into a reused buffer must not leak the previous row's calls.
#[test]
fn decode_clears_the_output_buffer() {
    let body = "chr1\t100\t.\tA\tG,T\t.\t.\t.\tGT\t1/1\t0/0\n";
    let (header, records) = parse_n(2, body);
    let decoder = VcfGenotypeDecoder::default();
    let mut out = ETXRoaringGenotype::new("v".to_string());
    decoder.decode(&records[0], &header, 0, &mut out).unwrap();
    assert_eq!(render(&out, 2), "20");
    // ALT=T: neither sample carries allele 2, so both are hom-ref and the
    // previous row's hom-alt must be gone.
    decoder.decode(&records[0], &header, 1, &mut out).unwrap();
    assert_eq!(render(&out, 2), "00");
}

// ---------------------------------------------------------------------------
// DS
// ---------------------------------------------------------------------------

/// The windows at distance 0.5, asserted at the exact boundary values: they tile
/// `[0, 2]`, so 0.5 and 1.5 sit on two windows each and both go to het.
#[test]
fn ds_at_distance_one_half_calls_both_shared_edges_het() {
    let calls = decode_with(
        ds(0.5),
        7,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tDS\t0.0\t0.4999\t0.5\t1.0\t1.5\t1.5001\t2.0\n",
        0,
    );
    assert_eq!(calls, "0011122");
}

/// Below 0.5 the windows leave gaps, and a dosage in a gap is missing. Each
/// window is closed at both ends, computed once in f32.
#[test]
fn ds_between_the_windows_is_missing() {
    let calls = decode_with(
        ds(0.1),
        9,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tDS\t0.05\t0.1\t0.11\t0.9\t1.0\t1.1\t1.15\t1.9\t1.95\n",
        0,
    );
    assert_eq!(calls, "00.111.22");
}

/// An impossible dosage becomes missing rather than aborting. This is the
/// documented policy and the one place in the decoder where nonsense data does
/// not stop the run — worth pinning precisely because it is the exception.
#[test]
fn ds_outside_the_dosage_range_is_missing() {
    let calls = decode_with(
        ds(0.5),
        4,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tDS\t-0.1\t2.5\t.\t1.0\n",
        0,
    );
    assert_eq!(calls, "...1");
}

/// At distance 0.5 the windows cover `[0, 2]`, so every finite in-range dosage
/// yields a call: no uncertain-call missingness at all.
#[test]
fn ds_at_distance_one_half_calls_every_in_range_dosage() {
    let calls = decode_with(
        ds(0.5),
        3,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tDS\t0.501\t0.999\t1.499\n",
        0,
    );
    assert_eq!(calls, "111", "every in-range dosage must yield a call");
}

/// `DS` counts ALT copies at the sample's own ploidy, read from its `GT`. A
/// haploid 1.0 is one copy of one, so it is rescaled to 2.0 and called hom-alt,
/// not het; a triploid 1.5 is half the copies, het.
#[test]
fn ds_is_rescaled_by_the_ploidy_of_the_samples_gt() {
    let body = "chr1\t100\t.\tA\tG\t.\t.\t.\tGT:DS\t1:1.0\t0:0.0\t0/1:1.0\t0/1/1:1.5\t./.:1.0\n";
    assert_eq!(decode_with(ds(0.1), 5, body, 0), "20111");
}

/// Without `GT` there is no ploidy to read, so the dosage is taken as diploid.
#[test]
fn ds_without_gt_is_read_as_diploid() {
    let calls = decode_with(ds(0.1), 2, "chr1\t100\t.\tA\tG\t.\t.\t.\tDS\t1.0\t2.0\n", 0);
    assert_eq!(calls, "12");
}

/// The ploidy policy applies to the ploidy `GT` states, as it does for `GT`
/// and `GP`.
#[test]
fn ds_follows_the_ploidy_policy_for_the_ploidy_gt_states() {
    let body = "chr1\t100\t.\tA\tG\t.\t.\t.\tGT:DS\t1:1.0\t0/1:1.0\n";
    let haploid_missing = VcfDecodeOptions {
        ploidy: PloidyPolicy::HaploidAsMissing,
        ..ds(0.1)
    };
    assert_eq!(decode_with(haploid_missing, 2, body, 0), ".1");

    let diploid_only = VcfDecodeOptions {
        ploidy: PloidyPolicy::DiploidOnly,
        ..ds(0.1)
    };
    assert_eq!(
        decode_err(diploid_only, 2, body, 0),
        DecodeErrorKind::UnsupportedPloidy { ploidy: 1 }
    );
}

/// A `Type=String` `DS` carrying a real number is parsed rather than refused:
/// losing a whole run to a header typo is worse than reading the obvious value.
#[test]
fn ds_declared_as_a_string_is_still_read_as_a_number() {
    let calls = decode_with_header(
        STRING_DS_HEADER,
        ds(0.5),
        3,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tDS\t0.0\t1.0\t2.0\n",
        0,
    );
    assert_eq!(calls, "012");
}

/// A `DS` that is genuinely not a number still aborts. Reached through the
/// `Type=String` header, because a `Type=Float` header makes noodles itself
/// refuse the record first — both routes abort, neither is silently skipped.
#[test]
fn ds_that_is_not_a_number_aborts() {
    let kind = decode_err_with(
        STRING_DS_HEADER,
        ds(0.5),
        1,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tDS\tNaNish\n",
        0,
    );
    match kind {
        DecodeErrorKind::NotNumeric { key, raw } => {
            assert_eq!(key, "DS");
            assert_eq!(raw, "NaNish");
        }
        other => panic!("expected NotNumeric, got {other:?}"),
    }
}

/// The companion route: with `DS` declared `Type=Float`, noodles rejects the
/// bad value during record parsing. Pinned so a future noodles upgrade that
/// started tolerating it — coercing to `NaN`, say — is a visible test failure
/// rather than a cohort of silently-missing calls.
#[test]
fn a_non_float_ds_under_a_float_header_is_rejected_by_the_parser() {
    let mut text = String::from(HEADER);
    text.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\n");
    text.push_str("chr1\t100\t.\tA\tG\t.\t.\t.\tDS\tNaNish\n");
    let mut reader = noodles::vcf::io::Reader::new(text.as_bytes());
    let header = reader.read_header().expect("header must parse");
    let result: std::io::Result<Vec<_>> = reader.record_bufs(&header).collect();
    assert!(
        result.is_err(),
        "noodles must refuse a non-float DS under a Type=Float header"
    );
}

/// `DS` is `Number=A`, so a split row must read *its own* component. Reading
/// component 0 for every row would attribute ALT 1's dosage to ALT 2.
#[test]
fn ds_selects_the_component_matching_the_split_row() {
    let body = "chr1\t100\t.\tA\tG,T\t.\t.\t.\tDS\t0.1,1.9\t1.9,0.1\n";
    let row_g = decode_with(ds(0.5), 2, body, 0);
    let row_t = decode_with(ds(0.5), 2, body, 1);
    assert_eq!(row_g, "02");
    assert_eq!(row_t, "20");
}

/// A single `DS` value at a multiallelic site is not `Number=A`, so there is no
/// honest component to read for *either* ALT. Guessing would duplicate one
/// dosage onto every allele of the site.
///
/// Both rows are asserted deliberately. The ALT-2 row was always refused, because
/// there was no component 1 to read; the ALT-1 row was not, and it is the one that
/// mattered — a scalar `1.8` was happily returned as ALT 1's dosage and stored as
/// a confident hom-alt.
#[test]
fn ds_scalar_at_a_split_site_aborts_rather_than_guessing() {
    let body = "chr1\t100\t.\tA\tG,T\t.\t.\t.\tDS\t1.0\n";
    for alt_index in [0, 1] {
        match decode_err(ds(0.5), 1, body, alt_index) {
            DecodeErrorKind::DsCardinality { found, alt_count } => {
                assert_eq!((found, alt_count), (1, 2), "ALT index {alt_index}");
            }
            other => panic!("ALT index {alt_index}: expected DsCardinality, got {other:?}"),
        }
    }
}

/// The inversion case, and the reason `DS` is length-checked in both directions.
///
/// `DS 1.9,0.1` under `Number=R` says: 1.9 copies of REF, 0.1 copies of ALT —
/// a hom-*ref* sample. Read as `Number=A` it says 1.9 copies of ALT, which is
/// hom-alt. A header declaring `Number=R` is refused before decoding (see
/// `plan_test.rs`); a mis-declared one is still refused here, on the count,
/// because nothing about the values distinguishes the two layouts.
#[test]
fn a_number_r_dosage_declared_number_a_is_refused_on_the_count() {
    match decode_err(ds(0.5), 1, "chr1\t100\t.\tA\tG\t.\t.\t.\tDS\t1.9,0.1\n", 0) {
        DecodeErrorKind::DsCardinality { found, alt_count } => {
            assert_eq!((found, alt_count), (2, 1));
        }
        other => panic!("expected DsCardinality, got {other:?}"),
    }
}

/// `Number=A` at a 3-ALT site under `FirstAltOnly` still carries three values,
/// because the cardinality is a property of the *record*, not of the row being
/// emitted. Pinned so the length check is never "fixed" to compare against the
/// emitted row count.
#[test]
fn ds_cardinality_is_checked_against_the_record_not_the_emitted_row() {
    let options = VcfDecodeOptions {
        multiallelic: MultiallelicPolicy::FirstAltOnly,
        ..ds(0.5)
    };
    let row = decode_with(
        options,
        2,
        "chr1\t100\t.\tA\tG,T,C\t.\t.\t.\tDS\t1.9,0.0,0.1\t0.0,1.9,0.1\n",
        0,
    );
    assert_eq!(row, "20");
}

/// A `GT` allele index with no matching `ALT` has no meaning in VCF 4.3
/// (s1.6.2 defines values only up to the number of ALTs present), so it aborts.
///
/// The failure it replaces was the quiet kind. Every unrecognised index would
/// fall into the "some other ALT, therefore reference" arm that makes the
/// multiallelic fold work, so `GT 0/2 2/2 0/7` at a one-ALT site decoded to three
/// confident hom-refs with nothing anywhere to record it. The commonest cause is
/// a pipeline that rewrote `ALT` without rewriting `GT`, which is exactly the
/// case where the whole file is wrong and looks fine.
#[test]
fn gt_allele_index_beyond_the_alt_list_aborts() {
    let kind = decode_err(
        VcfDecodeOptions::default(),
        3,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\t0/2\t1/1\n",
        0,
    );
    match kind {
        DecodeErrorKind::GtAlleleOutOfRange {
            position,
            alt_count,
        } => assert_eq!((position, alt_count), (2, 1)),
        other => panic!("expected GtAlleleOutOfRange, got {other:?}"),
    }
}

/// The bound is the record's own ALT count, so every declared ALT still folds
/// into REF on a sibling row. Pinned alongside the check above, because the two
/// are one line apart and confusing them would break `norm -m-any` semantics.
#[test]
fn gt_indices_within_the_alt_list_still_fold_into_reference() {
    let body = "chr1\t100\t.\tA\tG,T,C\t.\t.\t.\tGT\t0/1\t0/3\t3/3\n";
    let row_g = decode_with(VcfDecodeOptions::default(), 3, body, 0);
    assert_eq!(row_g, "100");
    let row_c = decode_with(VcfDecodeOptions::default(), 3, body, 2);
    assert_eq!(row_c, "012");
}

// ---------------------------------------------------------------------------
// GP
// ---------------------------------------------------------------------------

/// The floor is the scientific policy in this module: ROAR has no "uncertain"
/// state, so an unfloored argmax would turn a flat posterior into a confident
/// call indistinguishable downstream from a real one.
#[test]
fn gp_argmax_applies_the_confidence_floor() {
    let calls = decode_with(
        gp(0.9),
        4,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t0.95,0.03,0.02\t0.05,0.9,0.05\t\
         0.1,0.1,0.8\t0.4,0.3,0.3\n",
        0,
    );
    // Sample 2 sits exactly at the 0.9 floor and is called; samples 3 and 4
    // fall short and become missing even though their argmax is clear.
    assert_eq!(calls, "01..");
}

#[test]
fn gp_respects_a_custom_floor() {
    let calls = decode_with(
        gp(0.5),
        2,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t0.1,0.1,0.8\t0.4,0.3,0.3\n",
        0,
    );
    assert_eq!(calls, "2.");
}

/// An exact tie resolves to the lower genotype index, deterministically. The
/// value of this test is not the choice but that the choice is stable: a
/// decode that depended on iteration order would produce different datasets
/// from the same bytes.
#[test]
fn gp_breaks_an_exact_tie_toward_the_lower_genotype() {
    let calls = decode_with(
        gp(0.4),
        2,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t0.4,0.4,0.2\t0.2,0.4,0.4\n",
        0,
    );
    // First sample ties 0/0 against 0/1 and takes hom-ref; second ties 0/1
    // against 1/1 and takes het.
    assert_eq!(calls, "01");
}

/// VCFv4.2 described `GP` as phred-scaled while VCFv4.3 defines it as a
/// probability. Reading a phred-scaled field as a probability would invert
/// every call in the file, so a value above 1 aborts rather than being guessed
/// at or silently rescaled, under either rule that reads `GP`.
#[test]
fn gp_that_is_phred_scaled_aborts_instead_of_being_guessed() {
    for options in [gp(0.9), gp_dosage(0.1)] {
        let kind = decode_err(options, 1, "chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t0,30,60\n", 0);
        match kind {
            DecodeErrorKind::GpNotProbability { value } => assert_eq!(value, 30.0),
            other => panic!("expected GpNotProbability, got {other:?}"),
        }
    }
}

/// `GP` is `Number=G`: a 2-ALT diploid record carries six posteriors in the
/// order `0/0, 0/1, 1/1, 0/2, 1/2, 2/2`, not three. A winner that uses a
/// *different* ALT is missing on this row rather than hom-ref, because folding
/// a confident ALT-2 call into hom-ref would assert what the data denies.
#[test]
fn gp_reads_the_full_number_g_layout_at_a_split_site() {
    // index(a, b) = b * (b + 1) / 2 + a, so 2/2 is index 5.
    let body = "chr1\t100\t.\tA\tG,T\t.\t.\t.\tGP\t0,0,0,0,0,0.95\t0,0,0.95,0,0,0\n";
    let row_g = decode_with(gp(0.9), 2, body, 0);
    let row_t = decode_with(gp(0.9), 2, body, 1);
    // Sample 1 is confidently 2/2: missing on the ALT=G row, hom-alt on ALT=T.
    // Sample 2 is confidently 1/1: hom-alt on ALT=G, missing on ALT=T.
    assert_eq!(row_g, ".2");
    assert_eq!(row_t, "2.");
}

#[test]
fn gp_haploid_layout_is_recognised_by_length() {
    let calls = decode_with(
        gp(0.9),
        2,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t0.95,0.05\t0.05,0.95\n",
        0,
    );
    assert_eq!(calls, "02");
}

#[test]
fn gp_with_an_impossible_length_aborts() {
    let kind = decode_err(
        gp(0.9),
        1,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t0.5,0.3,0.1,0.1\n",
        0,
    );
    match kind {
        DecodeErrorKind::GpLength {
            found,
            haploid,
            diploid,
        } => assert_eq!((found, haploid, diploid), (4, 2, 3)),
        other => panic!("expected GpLength, got {other:?}"),
    }
}

#[test]
fn gp_that_is_entirely_missing_is_a_missing_call() {
    let calls = decode_with(
        gp(0.9),
        2,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t.,.,.\t0.95,0.03,0.02\n",
        0,
    );
    assert_eq!(calls, ".0");
}

// ---------------------------------------------------------------------------
// Dosage from GP
// ---------------------------------------------------------------------------

/// The expected ALT count `p(0/1) + 2 p(1/1)`, called by the dosage windows.
/// `0.5, 0.5, 0` has dosage 0.5, between the windows at distance 0.1 and on the
/// shared hom-ref/het edge at 0.5, which goes to het.
#[test]
fn dosage_from_gp_calls_the_expected_alt_count() {
    let body = "chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t\
                0.95,0.05,0\t0.05,0.9,0.05\t0,0.05,0.95\t0.5,0.5,0\t0,0.02,0.98\n";
    assert_eq!(decode_with(gp_dosage(0.1), 5, body, 0), "012.2");
    assert_eq!(decode_with(gp_dosage(0.5), 5, body, 0), "01212");
}

/// Unlike the probability rule, a sample confidently carrying another ALT is
/// not missing on this row: its expected copies of this ALT are zero, as `DS`
/// would state for the split row.
#[test]
fn dosage_from_gp_counts_only_this_rows_alt_at_a_split_site() {
    // Genotype order 0/0, 0/1, 1/1, 0/2, 1/2, 2/2.
    let body = "chr1\t100\t.\tA\tG,T\t.\t.\t.\tGP\t0,0,0,0,0,1\t0,0,0,0,1,0\t0,0,1,0,0,0\n";
    assert_eq!(decode_with(gp_dosage(0.1), 3, body, 0), "012");
    assert_eq!(decode_with(gp_dosage(0.1), 3, body, 1), "210");
}

/// A haploid vector's expected count is rescaled by `2 / ploidy` onto the
/// diploid windows, so one ALT copy of one is hom-alt.
#[test]
fn dosage_from_gp_rescales_a_haploid_vector() {
    let body = "chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t0.95,0.05\t0.05,0.95\t0.5,0.5\n";
    assert_eq!(decode_with(gp_dosage(0.1), 3, body, 0), "021");

    let haploid_missing = VcfDecodeOptions {
        ploidy: PloidyPolicy::HaploidAsMissing,
        ..gp_dosage(0.1)
    };
    assert_eq!(decode_with(haploid_missing, 3, body, 0), "...");
}

/// A vector with any absent value has no expected dosage.
#[test]
fn dosage_from_gp_with_an_absent_value_is_missing() {
    let body = "chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t.,.,.\t0.9,.,0.1\t0.95,0.05,0\n";
    assert_eq!(decode_with(gp_dosage(0.1), 3, body, 0), "..0");
}

// ---------------------------------------------------------------------------
// One field per rule
// ---------------------------------------------------------------------------

/// The rule names the field, and that field decides **every** sample —
/// including the one whose `GT` is `./.` but whose `DS` is a confident 1.8.
/// Falling back per sample would put two samples of the same variant on two
/// different definitions of a call. Under `dosage` the `GT` alleles are never
/// consulted; only `GT`'s ploidy is read, to scale the dosage.
#[test]
fn the_rules_field_decides_every_sample_whatever_the_others_say() {
    let body = "chr1\t100\t.\tA\tG\t.\t.\t.\tGT:DS\t0/1:1.0\t./.:1.8\t0/0:0.0\t1/1:0.1\n";
    assert_eq!(
        decode(4, body),
        "1.02",
        "under file the second sample stays missing: DS is never consulted"
    );
    assert_eq!(
        decode_with(ds(0.5), 4, body, 0),
        "1200",
        "under dosage the GT alleles are ignored; only GT's ploidy (diploid here) is read"
    );
}

#[test]
fn a_record_without_the_rules_field_aborts_naming_it() {
    let kind = decode_err(
        ds(0.5),
        1,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tGT:GP\t0/1:0,1,0\n",
        0,
    );
    match kind {
        DecodeErrorKind::NoUsableField { wanted, present } => {
            assert_eq!(wanted, "DS");
            assert_eq!(present, vec!["GT", "GP"]);
        }
        other => panic!("expected NoUsableField, got {other:?}"),
    }
}

// ---------------------------------------------------------------------------
// Multiallelic splitting
// ---------------------------------------------------------------------------

/// `emitted_rows` is what the persisted row-anchor sidecar counts in. If it
/// ever consulted anything but the record, every anchor would point at the
/// wrong variant and the dataset would be corrupt with no error anywhere.
#[test]
fn split_emits_one_row_per_alt() {
    let (_, records) = parse_n(1, "chr1\t100\t.\tA\tG,T,C\t.\t.\t.\tGT\t0/1\n");
    let splitter = MultiallelicSplitter::new(&VcfDecodeOptions::default());
    let plan = splitter.plan(&records[0]).unwrap();
    assert_eq!(plan.emitted, vec![0, 1, 2]);
    assert!(plan.skipped.is_empty());
    assert_eq!(splitter.emitted_rows(&records[0]).unwrap(), 3);
}

#[test]
fn emitted_rows_is_a_pure_function_of_the_record() {
    let (_, records) = parse_n(
        1,
        "chr1\t100\t.\tA\tG,T\t.\t.\t.\tGT\t0/1\nchr1\t200\t.\tA\tC\t.\t.\t.\tGT\t1/1\n",
    );
    let splitter = MultiallelicSplitter::new(&VcfDecodeOptions::default());
    for record in &records {
        let first = splitter.emitted_rows(record).unwrap();
        // Repeat interleaved with the other record so a hidden cursor or cache
        // would show up as a differing second answer.
        for other in &records {
            let _ = splitter.emitted_rows(other).unwrap();
        }
        assert_eq!(splitter.emitted_rows(record).unwrap(), first);
    }
    assert_eq!(splitter.emitted_rows(&records[0]).unwrap(), 2);
    assert_eq!(splitter.emitted_rows(&records[1]).unwrap(), 1);
}

#[test]
fn first_alt_only_tallies_the_alts_it_drops() {
    let options = VcfDecodeOptions {
        multiallelic: MultiallelicPolicy::FirstAltOnly,
        ..Default::default()
    };
    let (_, records) = parse_n(1, "chr1\t100\t.\tA\tG,T,C\t.\t.\t.\tGT\t0/1\n");
    let plan = MultiallelicSplitter::new(&options)
        .plan(&records[0])
        .unwrap();
    assert_eq!(plan.emitted, vec![0]);
    assert_eq!(
        plan.skipped.iter().map(|s| s.alt_index).collect::<Vec<_>>(),
        vec![1, 2]
    );
    assert!(plan
        .skipped
        .iter()
        .all(|s| s.reason == SkipReason::NotFirstAlt));
}

#[test]
fn multiallelic_error_policy_refuses_the_record() {
    let options = VcfDecodeOptions {
        multiallelic: MultiallelicPolicy::Error,
        ..Default::default()
    };
    let (_, records) = parse_n(1, "chr1\t100\t.\tA\tG,T\t.\t.\t.\tGT\t0/1\n");
    let err = MultiallelicSplitter::new(&options)
        .plan(&records[0])
        .expect_err("a multiallelic record must be refused");
    assert_eq!(
        err.kind(),
        &DecodeErrorKind::MultiallelicRefused { alt_count: 2 }
    );
    // A biallelic record still passes under the same policy.
    let (_, biallelic) = parse_n(1, "chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/1\n");
    assert_eq!(
        MultiallelicSplitter::new(&options)
            .emitted_rows(&biallelic[0])
            .unwrap(),
        1
    );
}

/// A `*` or `<DEL>` written into the ROAR `alt` column would flow silently into
/// every downstream join keyed on `chrom:pos:REF:ALT`, so it aborts by default.
#[test]
fn symbolic_alts_abort_by_default() {
    for alt in ["<DEL>", "*", "]chr1:200]A"] {
        let body = format!("chr1\t100\t.\tA\t{alt}\t.\t.\t.\tGT\t0/1\n");
        let (_, records) = parse_n(1, &body);
        let Err(err) = MultiallelicSplitter::new(&VcfDecodeOptions::default()).plan(&records[0])
        else {
            panic!("ALT '{alt}' is not a literal base sequence and must be refused");
        };
        assert!(
            matches!(
                err.kind(),
                DecodeErrorKind::SymbolicAlt { alt_index: 0, .. }
            ),
            "ALT '{alt}' must be refused as symbolic, got {:?}",
            err.kind()
        );
        // The message has to name the allele: an operator seeing this in a
        // 24-shard bulk run needs to know which site to pre-filter.
        assert!(
            err.to_string().contains(alt),
            "message must quote the allele"
        );
    }
}

#[test]
fn symbolic_alts_can_be_skipped_leaving_the_literal_alts() {
    let options = VcfDecodeOptions {
        symbolic_alt: SymbolicAltPolicy::Skip,
        ..Default::default()
    };
    let (_, records) = parse_n(1, "chr1\t100\t.\tA\tG,*,T\t.\t.\t.\tGT\t0/1\n");
    let plan = MultiallelicSplitter::new(&options)
        .plan(&records[0])
        .unwrap();
    assert_eq!(plan.emitted, vec![0, 2]);
    assert_eq!(plan.skipped.len(), 1);
    assert_eq!(plan.skipped[0].alt_index, 1);
    assert_eq!(plan.skipped[0].reason, SkipReason::SymbolicAlt);
    assert_eq!(plan.emitted_rows(), 2);
}

// ---------------------------------------------------------------------------
// Options validation and the sidecar policy fingerprint
// ---------------------------------------------------------------------------

/// A decoder applies `file` to `GT`, `probability` to `GP`, and `dosage` to
/// `DS` or `GP`. Any other pairing, or a merged rule naming no field, is refused
/// when the decoder is configured rather than per sample.
#[test]
fn options_validation_rejects_a_rule_no_vcf_field_supplies() {
    let probability = HardCallChoice::Probability {
        min_probability: 0.9,
    };
    let merged = HardCallRule::file(SourceField::Gt)
        .merged_with(HardCallRule::file(SourceField::Ds))
        .unwrap();
    let cases = [
        (
            "is not one a VCF decoder applies",
            rule(SourceField::Ds, HardCallChoice::File),
        ),
        (
            "is not one a VCF decoder applies",
            rule(SourceField::Gt, probability),
        ),
        (
            "is not one a VCF decoder applies",
            rule(SourceField::Probabilities, probability),
        ),
        ("names no field to read", merged),
    ];
    for (fragment, hard_calls) in cases {
        let options = VcfDecodeOptions {
            hard_calls,
            ..Default::default()
        };
        let err = options
            .validate()
            .expect_err("an inapplicable rule must be rejected");
        assert!(
            err.contains(fragment),
            "error must mention '{fragment}', got: {err}"
        );
        assert!(
            VcfGenotypeDecoder::new(options).is_err(),
            "the decoder constructor must validate too"
        );
    }
    for options in [
        VcfDecodeOptions::default(),
        ds(0.5),
        gp(0.9),
        gp_dosage(0.1),
    ] {
        options.validate().expect("every VCF rule must validate");
    }
}

/// A persisted row-anchor sidecar counts rows under exactly one decode policy.
/// If the fingerprint missed a field, a stale sidecar would be accepted and the
/// ordinal seek would land on the wrong variant.
#[test]
fn the_policy_fingerprint_changes_with_every_field_that_changes_decoding() {
    let base = VcfDecodeOptions::default();
    let baseline = base.policy_fingerprint(None);

    let mut variants: Vec<String> = [
        HardCallChoice::Probability {
            min_probability: 0.9,
        },
        HardCallChoice::Probability {
            min_probability: 0.8,
        },
        HardCallChoice::Dosage {
            max_dosage_distance: 0.1,
        },
        HardCallChoice::Dosage {
            max_dosage_distance: 0.5,
        },
    ]
    .into_iter()
    .map(|choice| base.policy_fingerprint(Some(choice)))
    .collect();
    variants.extend(
        [
            VcfDecodeOptions {
                multiallelic: MultiallelicPolicy::FirstAltOnly,
                ..Default::default()
            },
            VcfDecodeOptions {
                symbolic_alt: SymbolicAltPolicy::Skip,
                ..Default::default()
            },
            // Was missing once, so the test did not honour its own name: a
            // sidecar built under `Skip` — which drops whole records and so
            // changes every ordinal after the first unplaced contig — would have
            // been reused verbatim for an `Error` run.
            VcfDecodeOptions {
                unknown_contig: UnknownContigPolicy::Skip,
                ..Default::default()
            },
            VcfDecodeOptions {
                ploidy: PloidyPolicy::DiploidOnly,
                ..Default::default()
            },
            VcfDecodeOptions {
                half_call: HalfCallPolicy::Reference,
                ..Default::default()
            },
        ]
        .iter()
        .map(|options| options.policy_fingerprint(None)),
    );
    let mut seen = vec![baseline];
    for fingerprint in variants {
        assert!(!seen.contains(&fingerprint), "fingerprint collided");
        seen.push(fingerprint);
    }
}

/// The digest covers the choice and not the field it resolves to, which comes
/// from the header: a warm run computes it before reading one. A run without a
/// choice proceeds only as `file`, so the two digest alike.
#[test]
fn the_policy_fingerprint_covers_the_choice_not_the_resolved_field() {
    let dosage = HardCallChoice::Dosage {
        max_dosage_distance: 0.1,
    };
    assert_eq!(
        ds(0.1).policy_fingerprint(Some(dosage)),
        gp_dosage(0.1).policy_fingerprint(Some(dosage)),
    );
    assert_eq!(
        VcfDecodeOptions::default().policy_fingerprint(None),
        VcfDecodeOptions::default().policy_fingerprint(Some(HardCallChoice::File)),
    );
}

/// The default policy digest, pinned to a literal.
///
/// The tests above are purely differential — they stay true if the digest
/// function is replaced wholesale. That is the case this pin covers: a sidecar
/// written by yesterday's build must be *rejected* if the meaning of its bytes
/// changed, and *accepted* if it did not, so the digest of the default policy
/// is a compatibility constant and not an implementation detail.
///
/// Changing this literal deliberately invalidates every `.roaridx` in the field.
/// That is sometimes right — but it must be a decision, and without a literal
/// here it is not even visible.
#[test]
fn the_default_decode_policy_fingerprint_is_pinned_to_a_literal() {
    // FNV-1a over
    //   hard_calls=file;multi=SplitToBiallelic;symbolic=Error;contig=Error;\
    //   ploidy=Collapse;half=Missing
    // The same literal appears in `index_test.rs`, which pins the serialized
    // sidecar this digest is stored in.
    assert_eq!(
        VcfDecodeOptions::default().policy_fingerprint(None),
        "693381313e4b96b5",
        "the default decode policy's digest changed, so every sidecar already \
         written is now a cache miss: confirm that is intended"
    );
}

/// A digest is only a compatibility constant if it survives a rebuild, so pin
/// the width and alphabet too — a switch to a shorter or differently-formatted
/// hash would otherwise pass the literal check only by coincidence.
#[test]
fn a_policy_fingerprint_is_sixteen_lowercase_hex_digits() {
    for options in [
        VcfDecodeOptions::default(),
        VcfDecodeOptions {
            half_call: HalfCallPolicy::Error,
            ..Default::default()
        },
    ] {
        let digest = options.policy_fingerprint(None);
        assert_eq!(digest.len(), 16, "unexpected digest width for {digest}");
        assert!(
            digest
                .chars()
                .all(|c| c.is_ascii_digit() || ('a'..='f').contains(&c)),
            "digest must be lowercase hex, got {digest}"
        );
    }
}
