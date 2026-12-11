// Included into `parquet_ld_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

// --- Extended metrics (signed r / D' + coupled alleles) ---------------------

/// One row of an extended-metrics LD report.
#[derive(Debug, Clone)]
struct ExtLDRow {
    variant1: String,
    variant2: String,
    r2: f64,
    dprime: f64,
    r_signed: f64,
    dprime_signed: f64,
    phase: String,
    aaf1: f64,
    aaf2: f64,
    index_variant: Option<String>,
    neighbor_variant: Option<String>,
}

fn opt_string_col(batch: &RecordBatch, name: &str) -> Option<StringArray> {
    batch
        .column_by_name(name)
        .map(|c| c.as_any().downcast_ref::<StringArray>().unwrap().to_owned())
}

/// Read all rows of an extended-metrics LD parquet (index/neighbor columns are
/// optional and only present for index-mode extended runs).
fn read_ld_parquet_extended(path: &Path) -> Vec<ExtLDRow> {
    let file = File::open(path).unwrap();
    let reader = ParquetRecordBatchReaderBuilder::try_new(file)
        .unwrap()
        .build()
        .unwrap();
    let mut out = Vec::new();
    for batch_result in reader {
        let batch = batch_result.unwrap();
        let v1 = batch
            .column_by_name("variant1")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let v2 = batch
            .column_by_name("variant2")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let r2 = batch
            .column_by_name("r2")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let dp = batch
            .column_by_name("dprime")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let rs = batch
            .column_by_name("r_signed")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let dps = batch
            .column_by_name("dprime_signed")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let phase = batch
            .column_by_name("phase")
            .unwrap()
            .as_any()
            .downcast_ref::<StringArray>()
            .unwrap();
        let aaf1 = batch
            .column_by_name("aaf1")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let aaf2 = batch
            .column_by_name("aaf2")
            .unwrap()
            .as_any()
            .downcast_ref::<Float64Array>()
            .unwrap();
        let idx = opt_string_col(&batch, "index_variant");
        let nbr = opt_string_col(&batch, "neighbor_variant");
        for i in 0..batch.num_rows() {
            out.push(ExtLDRow {
                variant1: v1.value(i).to_string(),
                variant2: v2.value(i).to_string(),
                r2: r2.value(i),
                dprime: dp.value(i),
                r_signed: rs.value(i),
                dprime_signed: dps.value(i),
                phase: phase.value(i).to_string(),
                aaf1: aaf1.value(i),
                aaf2: aaf2.value(i),
                index_variant: idx.as_ref().map(|a| a.value(i).to_string()),
                neighbor_variant: nbr.as_ref().map(|a| a.value(i).to_string()),
            });
        }
    }
    out
}

#[test]
fn test_extended_metrics_sign_and_phase_haplotypes() {
    // Two pairs with known covariance direction over 10 samples:
    //   A (chr1:1000:C:G): alt-hom on {0,1,2,3,4}
    //   B (chr1:1100:A:T): alt-hom on {0,1,2,3,4}  -> perfectly correlated (+)
    //   C (chr1:1200:G:A): alt-hom on {5,6,7,8,9}  -> anti-correlated with A (-)
    // Each variant's ALT frequency is 5/10 = 0.5, so ALT is the (tie-kept) minor
    // allele everywhere. The `phase` string is minor-referenced (PLINK
    // `--r2 in-phase` parity): positive coupling puts the two minor alleles on
    // the first haplotype (`minor1 minor2 / other1 other2`), negative coupling
    // crosses them (`minor1 other2 / other1 minor2`).
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_ext_sign")
        .tempdir()
        .unwrap();
    let variants = vec![
        VariantSpec::new("chr1:1000:C:G", 1000, [], [0, 1, 2, 3, 4], []),
        VariantSpec::new("chr1:1100:A:T", 1100, [], [0, 1, 2, 3, 4], []),
        VariantSpec::new("chr1:1200:G:A", 1200, [], [5, 6, 7, 8, 9], []),
    ];
    write_variants_parquet(&temp_dir, "chr1.parquet", &variants);
    write_metadata(
        &temp_dir,
        10,
        &[FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 1200,
        }],
    );

    let output_path = temp_dir.path().join("ld_ext.parquet");
    let config = LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        extended_metrics: true,
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_extended(&output_path);
    let ab = rows
        .iter()
        .find(|r| r.variant1 == "chr1:1000:C:G" && r.variant2 == "chr1:1100:A:T")
        .expect("A-B pair present");
    let ac = rows
        .iter()
        .find(|r| r.variant1 == "chr1:1000:C:G" && r.variant2 == "chr1:1200:G:A")
        .expect("A-C pair present");

    // A-B: identical carriers -> positive, |r|=1. r_signed = +sqrt(r2).
    assert!(
        ab.r_signed > 0.0,
        "A-B should be positively coupled: {ab:?}"
    );
    assert!((ab.r_signed - ab.r2.sqrt()).abs() < 1e-12);
    assert!(ab.dprime_signed > 0.0);
    // Positive coupling, minor alleles G (var1) and T (var2): minors co-inherited
    // on hap1 -> "GT/CA" (other alleles C, A on hap2).
    assert_eq!(ab.phase, "GT/CA");
    // ALT frequency is 5/10 at both loci.
    assert!((ab.aaf1 - 0.5).abs() < 1e-12);
    assert!((ab.aaf2 - 0.5).abs() < 1e-12);

    // A-C: disjoint carriers -> negative covariance. r_signed = -sqrt(r2).
    assert!(
        ac.r_signed < 0.0,
        "A-C should be negatively coupled: {ac:?}"
    );
    assert!((ac.r_signed + ac.r2.sqrt()).abs() < 1e-12);
    assert!(ac.dprime_signed < 0.0);
    // Negative coupling, minor alleles G (var1) and A (var2): crossed ->
    // "G{other2}/{other1}A" = "GG/CA" (var2 REF is G, var1 REF is C).
    assert_eq!(ac.phase, "GG/CA");
    assert!((ac.aaf1 - 0.5).abs() < 1e-12);
    assert!((ac.aaf2 - 0.5).abs() < 1e-12);
}

/// Regression for the reported "ALT-major variant1 + near-singleton variant2"
/// row. The ALT-referenced `dprime_signed` is negative (variant1's ALT `C` is in
/// repulsion with variant2's ALT `C`), but the two *minor* alleles co-segregate,
/// so the minor-referenced `phase` reports `TC/CG` (variant1 minor `T` on the
/// same haplotype as variant2 minor `C`) — matching PLINK's `A1A1/A2A2`. This
/// locks the frame separation: the emitted `phase` follows the same minor frame
/// as the `window_dprime_minor` gate, while `dprime_signed` stays ALT-referenced.
/// The self-contained `aaf1` / `aaf2` columns expose why (var1 ALT major, var2
/// ALT a singleton) without a downstream join.
#[test]
fn test_phase_minor_frame_alt_major_singleton() {
    const N: u32 = 100;
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_phase_minor")
        .tempdir()
        .unwrap();
    // var1 chr22:16575525:T:C — ALT `C` is major (AAF 0.75, minor = REF `T`):
    //   50 alt-hom C/C on {0..49}, 50 het T/C on {50..99}.
    // var2 chr22:16592322:G:C — ALT `C` is a singleton (AAF 0.005, minor = ALT
    //   `C`): one het G/C at sample 99, which also carries a `T` at var1.
    let variants = vec![
        VariantSpec::new("chr22:16575525:T:C", 16_575_525, 50..100, 0..50, []),
        VariantSpec::new("chr22:16592322:G:C", 16_592_322, [99u32], [], []),
    ];
    write_variants_parquet(&temp_dir, "chr22.parquet", &variants);
    write_metadata(
        &temp_dir,
        N,
        &[FileMappingSpec {
            chrom: "22",
            file_path: "chr22.parquet",
            min_pos: 16_575_525,
            max_pos: 16_592_322,
        }],
    );

    let output_path = temp_dir.path().join("ld.parquet");
    let config = LDConfig {
        window_kb: 250,
        ld_window: 100,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        extended_metrics: true,
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_extended(&output_path);
    let row = rows
        .iter()
        .find(|r| r.variant1 == "chr22:16575525:T:C" && r.variant2 == "chr22:16592322:G:C")
        .expect("var1-var2 pair present");

    // ALT frame: variant1 ALT `C` in repulsion with variant2 ALT `C`.
    assert!(
        row.dprime_signed < 0.0,
        "ALT-referenced dprime_signed must be negative: {row:?}"
    );
    assert!(
        row.r_signed < 0.0,
        "ALT-referenced r_signed negative: {row:?}"
    );
    // Minor frame: the two minor alleles (T at var1, C at var2) co-segregate ->
    // "TC/CG" (PLINK A1A1/A2A2), the opposite-looking frame the gate keys on.
    assert_eq!(row.phase, "TC/CG");
    // Self-contained QC: var1 ALT major (0.75), var2 ALT a singleton (0.005).
    assert!((row.aaf1 - 0.75).abs() < 1e-12, "aaf1: {row:?}");
    assert!((row.aaf2 - 0.005).abs() < 1e-12, "aaf2: {row:?}");
}

/// On a `minor_allele_encoded` dataset the LD engine must report `dprime_signed`
/// / `r_signed` relative to the *original* ALT allele, not the minor-encoded
/// storage slot. This exercises the fix by holding the stored bitmaps fixed and
/// flipping a single locus's storage orientation: `alt_referenced` must negate
/// the sign (one complement) while leaving `|D'|` / `|r|` unchanged.
#[test]
fn test_minor_encoded_dprime_signed_is_alt_referenced() {
    // Perfectly correlated pair over 10 samples: stored A-B covariance is
    // positive on both datasets (bitmaps are identical).
    let variants = || {
        vec![
            VariantSpec::new("chr1:1000:C:G", 1000, [], [0, 1, 2, 3, 4], []),
            VariantSpec::new("chr1:1100:A:T", 1100, [], [0, 1, 2, 3, 4], []),
        ]
    };
    let mapping = || {
        vec![FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 1100,
        }]
    };
    let config = || LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        extended_metrics: true,
        ..LDConfig::default()
    };

    // STANDARD dataset: stored slot IS the original ALT, so the reported sign is
    // the raw stored (positive) sign.
    let std_dir = tempfile::Builder::new()
        .prefix("ld_alt_ref_std")
        .tempdir()
        .unwrap();
    write_variants_parquet(&std_dir, "chr1.parquet", &variants());
    write_metadata(&std_dir, 10, &mapping());
    let std_out = std_dir.path().join("ld.parquet");
    calculate_ld_from_parquet(std_dir.path(), config(), &std_out).unwrap();
    let std_rows = read_ld_parquet_extended(&std_out);
    let std_ab = std_rows
        .iter()
        .find(|r| r.variant1 == "chr1:1000:C:G" && r.variant2 == "chr1:1100:A:T")
        .expect("A-B present (standard)");
    assert!(
        std_ab.dprime_signed > 0.0 && std_ab.r_signed > 0.0,
        "standard dataset keeps the raw positive stored sign: {std_ab:?}"
    );

    // minor_allele_encoded dataset with identical stored bitmaps, but B's stored
    // slot is the complement of the original ALT (encoded_allele_flip = true).
    // A single complement must negate the composite covariance sign, so the
    // original-ALT-referenced `dprime_signed` / `r_signed` flip to negative
    // while the magnitudes are unchanged.
    let enc_dir = tempfile::Builder::new()
        .prefix("ld_alt_ref_enc")
        .tempdir()
        .unwrap();
    let oriented = vec![
        OrientedVariantSpec::new(
            VariantSpec::new("chr1:1000:C:G", 1000, [], [0, 1, 2, 3, 4], []),
            false,
            false,
        ),
        OrientedVariantSpec::new(
            VariantSpec::new("chr1:1100:A:T", 1100, [], [0, 1, 2, 3, 4], []),
            false,
            true,
        ),
    ];
    write_variants_parquet_oriented(&enc_dir, "chr1.parquet", &oriented);
    write_metadata_encoded(&enc_dir, 10, &mapping());
    let enc_out = enc_dir.path().join("ld.parquet");
    calculate_ld_from_parquet(enc_dir.path(), config(), &enc_out).unwrap();
    let enc_rows = read_ld_parquet_extended(&enc_out);
    let enc_ab = enc_rows
        .iter()
        .find(|r| r.variant1 == "chr1:1000:C:G" && r.variant2 == "chr1:1100:A:T")
        .expect("A-B present (encoded)");

    assert!(
        enc_ab.dprime_signed < 0.0 && enc_ab.r_signed < 0.0,
        "one storage flip must negate the ALT-referenced sign: {enc_ab:?}"
    );
    // Magnitudes are flip-invariant: only the sign changes.
    assert!((enc_ab.dprime_signed + std_ab.dprime_signed).abs() < 1e-12);
    assert!((enc_ab.r_signed + std_ab.r_signed).abs() < 1e-12);
    assert!((enc_ab.r2 - std_ab.r2).abs() < 1e-12);
    assert!((enc_ab.dprime - std_ab.dprime).abs() < 1e-12);
}

/// Physically complement a variant's genotype dosage (`x -> 2 - x`) over
/// `n_samples`: hom-ref samples become alt-hom and vice versa, hets and
/// missings are unchanged. This is the original-ALT decoding of a stored
/// `encoded_allele_flip = true` (minor-encoded) row, used to build the
/// ground-truth STANDARD equivalent of an encoded fixture.
fn complement_variant(spec: &VariantSpec, n_samples: u32) -> VariantSpec {
    use std::collections::HashSet;
    let hets: HashSet<u32> = spec.hets.iter().copied().collect();
    let alt: HashSet<u32> = spec.alt_homs.iter().copied().collect();
    let miss: HashSet<u32> = spec.missings.iter().copied().collect();
    let new_alt: Vec<u32> = (0..n_samples)
        .filter(|s| !hets.contains(s) && !alt.contains(s) && !miss.contains(s))
        .collect();
    VariantSpec::new(
        &spec.id,
        spec.pos,
        spec.hets.clone(),
        new_alt,
        spec.missings.clone(),
    )
}

/// `window_dprime_minor` must decide "minor" from the original-ALT frequency
/// over the analyzed (QC-observed) subset, not from the full-cohort storage
/// orientation.
///
/// Ground-truth check: a `minor_allele_encoded` dataset whose stored slot is
/// the complement of the original ALT (`encoded_allele_flip = true`) must
/// produce byte-identical signed metrics **and** identical `window_dprime_minor`
/// emission to a STANDARD dataset whose bitmaps are the *physically decoded*
/// original-ALT genotypes. If the engine leaked the storage orientation into
/// either the ALT sign or the minor decision, these two runs would diverge.
///
/// The fixture deliberately uses a locus (L) that is REF-minor over the cohort
/// (so `encoded_allele_flip = true`) but whose original ALT is the *minor*
/// allele over the observed samples — the exact "subset crosses 0.5" case.
#[test]
fn test_minor_encoded_window_dprime_minor_matches_decoded_standard() {
    const N: u32 = 10;
    // L: original ALT is a minority (alt-hom on {0,1}) => ALT is the observed
    // minor. Full-cohort minor is REF, so it is stored complemented
    // (encoded_allele_flip = true): the stored slot counts the REF majority.
    // M: original ALT alt-hom on {0,1,2}, stored as-is (flip = false).
    let l_orig = VariantSpec::new("chr1:1000:A:T", 1000, [], [0, 1], []);
    let m_orig = VariantSpec::new("chr1:1100:C:G", 1100, [], [0, 1, 2], []);

    // Encoded storage: L's stored bitmaps are the complement of the original
    // ALT (so the stored slot is the minor-over-cohort REF), M is stored as-is.
    let l_stored = complement_variant(&l_orig, N);
    let oriented = vec![
        OrientedVariantSpec::new(
            VariantSpec::new(
                &l_stored.id,
                l_stored.pos,
                l_stored.hets.clone(),
                l_stored.alt_homs.clone(),
                l_stored.missings.clone(),
            ),
            false,
            true,
        ),
        OrientedVariantSpec::new(
            VariantSpec::new(
                &m_orig.id,
                m_orig.pos,
                m_orig.hets.clone(),
                m_orig.alt_homs.clone(),
                m_orig.missings.clone(),
            ),
            false,
            false,
        ),
    ];

    let mapping = || {
        vec![FileMappingSpec {
            chrom: "1",
            file_path: "chr1.parquet",
            min_pos: 1000,
            max_pos: 1100,
        }]
    };
    // When probing the minor gate, it is the ONLY active gate (no OR fallback),
    // so emission reflects the minor-referenced decision alone. For the baseline
    // signed row (minor_gate = None) an unsigned |D'| gate emits every pair.
    let make_config = |minor_gate: Option<f64>| LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: None,
        window_dprime: if minor_gate.is_some() {
            None
        } else {
            Some(0.0)
        },
        window_dprime_minor: minor_gate,
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        extended_metrics: true,
        ..LDConfig::default()
    };

    // Encoded run.
    let enc_dir = tempfile::Builder::new()
        .prefix("ld_subset_minor_enc")
        .tempdir()
        .unwrap();
    write_variants_parquet_oriented(&enc_dir, "chr1.parquet", &oriented);
    write_metadata_encoded(&enc_dir, N, &mapping());
    let enc_out = enc_dir.path().join("ld.parquet");
    calculate_ld_from_parquet(enc_dir.path(), make_config(None), &enc_out).unwrap();
    let enc = read_ld_parquet_extended(&enc_out);
    let enc_lm = enc
        .iter()
        .find(|r| r.variant1 == "chr1:1000:A:T" && r.variant2 == "chr1:1100:C:G")
        .expect("L-M pair present (encoded)");

    // Decoded-STANDARD ground truth: original-ALT bitmaps, no encoding.
    let std_dir = tempfile::Builder::new()
        .prefix("ld_subset_minor_std")
        .tempdir()
        .unwrap();
    write_variants_parquet(&std_dir, "chr1.parquet", &[l_orig, m_orig]);
    write_metadata(&std_dir, N, &mapping());
    let std_out = std_dir.path().join("ld.parquet");
    calculate_ld_from_parquet(std_dir.path(), make_config(None), &std_out).unwrap();
    let std = read_ld_parquet_extended(&std_out);
    let std_lm = std
        .iter()
        .find(|r| r.variant1 == "chr1:1000:A:T" && r.variant2 == "chr1:1100:C:G")
        .expect("L-M pair present (standard)");

    // The encoded dataset, corrected to original ALT, matches the decoded
    // STANDARD dataset bit-for-bit on every signed metric and phase allele.
    assert_eq!(
        enc_lm.dprime_signed.to_bits(),
        std_lm.dprime_signed.to_bits(),
        "encoded dprime_signed must equal decoded-standard: enc={enc_lm:?} std={std_lm:?}"
    );
    assert_eq!(enc_lm.r_signed.to_bits(), std_lm.r_signed.to_bits());
    assert_eq!(enc_lm.phase, std_lm.phase);
    // The encoded frame recovers the original-ALT frequency as `1 - stored_freq`,
    // so `aaf` can differ from the decoded-standard direct count by a couple of
    // ULPs; the values (and thus the minor decision) are equal to tolerance.
    assert!((enc_lm.aaf1 - std_lm.aaf1).abs() < 1e-12);
    assert!((enc_lm.aaf2 - std_lm.aaf2).abs() < 1e-12);
    assert_eq!(enc_lm.r2.to_bits(), std_lm.r2.to_bits());
    assert_eq!(enc_lm.dprime.to_bits(), std_lm.dprime.to_bits());

    // The minor gate must emit the same set on both datasets for every
    // threshold: the minor decision is driven by the observed original-ALT
    // frequency, which is identical between the encoded and decoded-standard
    // runs. Probe both signs of the minor gate.
    for thresh in [-0.5_f64, 0.5_f64] {
        let enc_min_dir = enc_dir.path().join(format!("ld_min_{thresh}.parquet"));
        calculate_ld_from_parquet(enc_dir.path(), make_config(Some(thresh)), &enc_min_dir).unwrap();
        let enc_kept = read_ld_parquet_extended(&enc_min_dir)
            .iter()
            .any(|r| r.variant1 == "chr1:1000:A:T" && r.variant2 == "chr1:1100:C:G");

        let std_min_dir = std_dir.path().join(format!("ld_min_{thresh}.parquet"));
        calculate_ld_from_parquet(std_dir.path(), make_config(Some(thresh)), &std_min_dir).unwrap();
        let std_kept = read_ld_parquet_extended(&std_min_dir)
            .iter()
            .any(|r| r.variant1 == "chr1:1000:A:T" && r.variant2 == "chr1:1100:C:G");

        assert_eq!(
            enc_kept, std_kept,
            "window_dprime_minor emission must match decoded-standard at thresh={thresh}"
        );
    }
}

#[test]
fn test_extended_metrics_unsigned_values_match_classic() {
    // The base r2/dprime columns of an extended run must be bit-identical to a
    // classic run, and |r_signed| == sqrt(r2), |dprime_signed| == dprime.
    let make = |extended: bool| {
        let temp_dir = tempfile::Builder::new()
            .prefix("ld_ext_parity")
            .tempdir()
            .unwrap();
        write_varied_five(&temp_dir);
        let output_path = temp_dir.path().join("ld.parquet");
        let config = LDConfig {
            window_kb: 1000,
            ld_window: 100,
            window_r2: Some(0.0),
            num_threads: 1,
            metrics: LdMetrics::R2Dprime,
            extended_metrics: extended,
            ..LDConfig::default()
        };
        calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();
        (temp_dir, output_path)
    };

    let (_c_dir, classic_path) = make(false);
    let (_e_dir, ext_path) = make(true);
    let classic = read_ld_parquet_rows(&classic_path);
    let extended = read_ld_parquet_extended(&ext_path);
    assert_eq!(classic.len(), extended.len());
    for (c, e) in classic.iter().zip(extended.iter()) {
        assert_eq!(c.variant1, e.variant1);
        assert_eq!(c.variant2, e.variant2);
        assert_eq!(c.r2.to_bits(), e.r2.to_bits(), "r2 drift under extended");
        assert_eq!(
            c.dprime.to_bits(),
            e.dprime.to_bits(),
            "dprime drift under extended"
        );
        assert!((e.r_signed.abs() - e.r2.sqrt()).abs() < 1e-12);
        assert!((e.dprime_signed.abs() - e.dprime).abs() < 1e-12);
    }
}

#[test]
fn test_extended_metrics_index_mode_emits_identity_columns() {
    // Extended + index mode emits index_variant/neighbor_variant, with the
    // index correctly identified regardless of which position column it lands
    // in.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_ext_index")
        .tempdir()
        .unwrap();
    write_varied_five(&temp_dir);

    let index_id = "chr1:1200:A:T".to_string();
    let output_path = temp_dir.path().join("ld_ext_index.parquet");
    let config = LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        extended_metrics: true,
        index_targets: Some(IndexTargets {
            variant_ids: vec![index_id.clone()],
            region: None,
            ..Default::default()
        }),
        ..LDConfig::default()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    let rows = read_ld_parquet_extended(&output_path);
    assert_eq!(rows.len(), 4, "expected 4 index pairs, got {rows:?}");
    for r in &rows {
        assert_eq!(
            r.index_variant.as_deref(),
            Some(index_id.as_str()),
            "index_variant column must always name the index: {r:?}"
        );
        let neighbor = r.neighbor_variant.as_deref().unwrap();
        assert_ne!(neighbor, index_id, "neighbor must be the other endpoint");
        assert!(
            r.variant1 == index_id || r.variant2 == index_id,
            "pair must touch the index"
        );
    }
}

/// Recursively collect `(variant1, variant2, r2)` from every `part-*.parquet`
/// under a sharded output directory, sorted so a set-equality comparison with
/// a single-file run is order-independent (shards land in a different order
/// than a single file, but the multiset of pairs must be identical).
fn read_sharded_r2_sorted(dir: &Path) -> Vec<(String, String, u64)> {
    fn collect(dir: &Path, out: &mut Vec<(String, String, u64)>) {
        for entry in std::fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                collect(&path, out);
            } else if path.extension().and_then(|e| e.to_str()) == Some("parquet") {
                for (v1, v2, r2) in read_ld_parquet_r2(&path) {
                    // Compare r² by bit pattern so the parity check is exact
                    // (the metric math is identical across output shapes).
                    out.push((v1, v2, r2.to_bits()));
                }
            }
        }
    }
    let mut out = Vec::new();
    collect(dir, &mut out);
    out.sort();
    out
}

/// Two chromosomes, each with enough in-window variants that the all-by-all
/// pair count comfortably exceeds a small shard target, so at least one
/// chromosome rolls into multiple `part-NNNN.parquet` shards.
fn write_two_chrom_dense(temp_dir: &TempDir) {
    // 30 variants 10 bp apart per chromosome, all inside a 1 kb window ->
    // C(30,2) = 435 pairs per chromosome (870 total), well above a 100-row
    // shard target.
    let make = |chrom: &str| -> Vec<VariantSpec> {
        (0..30)
            .map(|i| {
                let pos = 1000 + i * 10;
                // Vary alt-hom support so pair r² values differ across pairs.
                let alt: Vec<u32> = (0..(5 + (i % 11))).collect();
                VariantSpec::new(&format!("{chrom}:{pos}:A:T"), pos, [], alt, [])
            })
            .collect()
    };
    write_variants_parquet(temp_dir, "chr1.parquet", &make("chr1"));
    write_variants_parquet(temp_dir, "chr2.parquet", &make("chr2"));
    write_metadata(
        temp_dir,
        100,
        &[
            FileMappingSpec {
                chrom: "chr1",
                file_path: "chr1.parquet",
                min_pos: 1000,
                max_pos: 1290,
            },
            FileMappingSpec {
                chrom: "chr2",
                file_path: "chr2.parquet",
                min_pos: 1000,
                max_pos: 1290,
            },
        ],
    );
}

fn shard_dense_config() -> LDConfig {
    LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        ..LDConfig::default()
    }
}

#[test]
fn test_partition_shard_rows_zero_writes_single_file() {
    // The default (0) preserves the historical single-flat-file behavior: the
    // output path is a file, not a directory.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_shard_off")
        .tempdir()
        .unwrap();
    write_two_chrom_dense(&temp_dir);

    let output_path = temp_dir.path().join("ld_single.parquet");
    let config = LDConfig {
        partition_shard_rows: 0,
        ..shard_dense_config()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_path).unwrap();

    assert!(
        output_path.is_file(),
        "shard_rows=0 must write a single file"
    );
    let rows = read_ld_parquet_r2(&output_path);
    assert_eq!(rows.len(), 870, "expected 435 pairs per chromosome");
}

#[test]
fn test_partition_shard_rows_writes_chrom_partitioned_shards() {
    // With a small shard target the dense fixture rolls each chromosome into
    // multiple part files under its own `chrom=<C>/` directory.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_shard_on")
        .tempdir()
        .unwrap();
    write_two_chrom_dense(&temp_dir);

    let output_dir = temp_dir.path().join("ld_sharded");
    let config = LDConfig {
        partition_shard_rows: 100,
        ..shard_dense_config()
    };
    calculate_ld_from_parquet(temp_dir.path(), config, &output_dir).unwrap();

    assert!(output_dir.is_dir(), "sharded output must be a directory");
    let chr1_dir = output_dir.join("chrom=chr1");
    let chr2_dir = output_dir.join("chrom=chr2");
    assert!(chr1_dir.is_dir(), "chrom=chr1 dir must exist");
    assert!(chr2_dir.is_dir(), "chrom=chr2 dir must exist");

    let shard_count = |dir: &Path| -> usize {
        std::fs::read_dir(dir)
            .unwrap()
            .filter(|e| {
                let p = e.as_ref().unwrap().path();
                p.extension().and_then(|x| x.to_str()) == Some("parquet")
            })
            .count()
    };
    // 435 pairs per chromosome at a 100-row hard cap -> ceil(435/100) = 5
    // shards each (four full 100-row shards plus a 35-row remainder). The cap is
    // enforced by slicing batches, so the count is exact, not a lower bound.
    assert_eq!(
        shard_count(&chr1_dir),
        5,
        "chr1: 435 pairs at a 100-row cap must roll into exactly 5 shards"
    );
    assert_eq!(
        shard_count(&chr2_dir),
        5,
        "chr2: 435 pairs at a 100-row cap must roll into exactly 5 shards"
    );

    // First shard is the zero-padded part-0000.parquet.
    assert!(
        chr1_dir.join("part-0000.parquet").is_file(),
        "first shard must be part-0000.parquet"
    );
}

#[test]
fn test_partition_shard_rows_output_matches_single_file() {
    // Parity: the multiset of emitted pairs (and their r² bits) is identical
    // between the single-file and sharded runs for the same config.
    let temp_dir = tempfile::Builder::new()
        .prefix("ld_shard_parity")
        .tempdir()
        .unwrap();
    write_two_chrom_dense(&temp_dir);

    let single_path = temp_dir.path().join("ld_single.parquet");
    calculate_ld_from_parquet(
        temp_dir.path(),
        LDConfig {
            partition_shard_rows: 0,
            ..shard_dense_config()
        },
        &single_path,
    )
    .unwrap();

    let sharded_dir = temp_dir.path().join("ld_sharded");
    calculate_ld_from_parquet(
        temp_dir.path(),
        LDConfig {
            partition_shard_rows: 100,
            ..shard_dense_config()
        },
        &sharded_dir,
    )
    .unwrap();

    let mut single: Vec<(String, String, u64)> = read_ld_parquet_r2(&single_path)
        .into_iter()
        .map(|(v1, v2, r2)| (v1, v2, r2.to_bits()))
        .collect();
    single.sort();
    let sharded = read_sharded_r2_sorted(&sharded_dir);

    assert_eq!(
        single.len(),
        sharded.len(),
        "row count must match between single-file and sharded output"
    );
    assert_eq!(
        single, sharded,
        "the sharded output must contain exactly the same pairs as the single file"
    );
}

// --- variant-set (IndexPairing::WithinSet) tests ---

/// Base LD config for the variant-set tests: emit every computed pair
/// (`window_r2 = Some(0.0)`, the all-by-all gate) so the pairing restriction is
/// the only thing that shapes the output. Gates are overridden per test.
fn within_set_config(variant_ids: Vec<String>, set_ids: Vec<String>) -> LDConfig {
    LDConfig {
        window_kb: 1000,
        ld_window: 100,
        window_r2: Some(0.0),
        num_threads: 1,
        metrics: LdMetrics::R2Dprime,
        index_targets: Some(IndexTargets {
            variant_ids,
            region: None,
            pairing: IndexPairing::WithinSet,
            set_ids,
        }),
        ..LDConfig::default()
    }
}

fn sorted_pair_keys(rows: &[LDRow]) -> Vec<(String, String)> {
    let mut keys: Vec<(String, String)> = rows
        .iter()
        .map(|r| (r.variant1.clone(), r.variant2.clone()))
        .collect();
    keys.sort();
    keys
}
