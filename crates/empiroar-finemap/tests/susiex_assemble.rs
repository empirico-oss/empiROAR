use std::collections::HashMap;
use std::sync::Arc;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, VariantOrientation};
use empiroar_finemap::susiex::assemble::{
    candidate_variants, select, AncestryPanelInput, AssembleError, AssembleOptions,
    AssembledRegion, RegionVariant, SampleSizeMode, ZScoreSource,
};
use empiroar_identity::sample_utils::SampleIndex;
use empiroar_ld::{
    signed_r_matrix_from_genotypes, subset_variant_stats, LdSampleSubset, VariantSubsetStats,
};
use empiroar_sumstats::{Allele, AllelePair, EffectOrientation, SumstatRow, TestType};

const N: usize = 40;

fn genotype(id: &str, dosage: impl Fn(usize) -> u8) -> ETXRoaringGenotype {
    let (mut het, mut alt) = (Bitmap::new(), Bitmap::new());
    for i in 0..N {
        match dosage(i) {
            1 => het.add(i as u32),
            2 => alt.add(i as u32),
            _ => {}
        }
    }
    ETXRoaringGenotype::from_bitmaps(
        id.to_string(),
        het,
        alt,
        Bitmap::new(),
        VariantOrientation::PROVISIONAL_PLINK,
    )
}

fn row(id: &str, position: u32, beta: f64, se: f64, p: f64, n: u32) -> SumstatRow {
    SumstatRow {
        variant_id: Arc::from(id),
        chrom: Arc::from("1"),
        position,
        alleles: AllelePair::new(Allele::new("G"), Allele::new("A")),
        effect_orientation: Some(EffectOrientation::Alt),
        beta,
        se,
        p_value: p,
        eaf: None,
        n_samples: n,
        n_cases: None,
        n_controls: None,
        test_type: TestType::LinearRegression,
    }
}

/// Samples 0..20 are ancestry A, 20..40 ancestry B.
///
/// - `v100`: polymorphic in both.
/// - `v200`: polymorphic in both, GWAS only in A.
/// - `v300`: monomorphic in B (absent from B's panel).
/// - `v050`: rare in A (1 het of 20 -> MAF 0.025), common in B.
fn fixture() -> (HashMap<Arc<str>, ETXRoaringGenotype>, SampleIndex) {
    let g = [
        genotype("v100", |i| (i % 3) as u8),
        genotype("v200", |i| ((i / 2) % 3) as u8),
        genotype("v300", |i| if i < 20 { (i % 2) as u8 } else { 0 }),
        genotype("v050", |i| {
            if i < 20 {
                u8::from(i == 3)
            } else {
                (i % 2) as u8
            }
        }),
    ];
    let map = g
        .into_iter()
        .map(|g| (Arc::from(g.variant_id.as_str()), g))
        .collect();
    let index = SampleIndex::from_owned((0..N).map(|i| format!("s{i}")).collect());
    (map, index)
}

fn subset(index: &SampleIndex, range: std::ops::Range<usize>) -> LdSampleSubset {
    let ids: Vec<String> = range.map(|i| format!("s{i}")).collect();
    LdSampleSubset::from_ids(&ids, index).unwrap()
}

fn stats(
    candidates: &[RegionVariant],
    genotypes: &HashMap<Arc<str>, ETXRoaringGenotype>,
    subset: &LdSampleSubset,
) -> Vec<Option<VariantSubsetStats>> {
    candidates
        .iter()
        .map(|v| {
            genotypes
                .get(&v.variant_id)
                .and_then(|g| subset_variant_stats(g, subset, DatasetGenotypeCoding::default()))
        })
        .collect()
}

/// Select, then assemble with each ancestry's LD over exactly the variants
/// the selection asks for.
fn assemble(
    candidates: &[RegionVariant],
    ancestries: &[(&str, &[SumstatRow], &LdSampleSubset)],
    genotypes: &HashMap<Arc<str>, ETXRoaringGenotype>,
    options: &AssembleOptions,
) -> Result<AssembledRegion, AssembleError> {
    let stats: Vec<_> = ancestries
        .iter()
        .map(|(_, _, s)| stats(candidates, genotypes, s))
        .collect();
    let inputs: Vec<AncestryPanelInput<'_>> = ancestries
        .iter()
        .zip(&stats)
        .map(|((id, rows, _), stats)| AncestryPanelInput {
            sample_set_id: id,
            rows,
            stats,
        })
        .collect();
    select(candidates, &inputs, options)?.assemble(|k, ids| {
        signed_r_matrix_from_genotypes(
            ids,
            genotypes,
            ancestries[k].2,
            DatasetGenotypeCoding::default(),
        )
    })
}

#[test]
fn assembles_union_presence_order_and_maf_filter() {
    let (genotypes, index) = fixture();
    let rows_a = vec![
        row("v300", 300, 0.2, 0.05, 1e-4, 1_000),
        row("v100", 100, 0.5, 0.1, 1e-6, 1_000),
        row("v200", 200, -0.3, 0.1, 1e-3, 990),
        row("v050", 50, 0.1, 0.1, 0.3, 1_000),
    ];
    let rows_b = vec![
        row("v100", 100, 0.4, 0.1, 1e-5, 2_000),
        row("v300", 300, 0.1, 0.1, 0.3, 2_000),
        row("v050", 50, 0.2, 0.1, 0.04, 2_000),
    ];
    let candidates = candidate_variants(&[&rows_a, &rows_b]).unwrap();
    let ids: Vec<Arc<str>> = candidates.iter().map(|v| v.variant_id.clone()).collect();
    assert_eq!(
        ids.iter().map(|s| s.as_ref()).collect::<Vec<_>>(),
        ["v050", "v100", "v200", "v300"]
    );
    let (sub_a, sub_b) = (subset(&index, 0..20), subset(&index, 20..40));
    let options = AssembleOptions {
        maf: 0.05,
        ..AssembleOptions::default()
    };
    let region = assemble(
        &candidates,
        &[("A", &rows_a, &sub_a), ("B", &rows_b, &sub_b)],
        &genotypes,
        &options,
    )
    .unwrap();

    let model: Vec<&str> = region
        .variants
        .iter()
        .map(|v| v.variant_id.as_ref())
        .collect();
    assert_eq!(model, ["v050", "v100", "v200", "v300"]);
    let inputs = &region.inputs;
    // v050 below the A MAF floor, present in B.
    assert!(!inputs.is_present(0, 0) && inputs.is_present(1, 0));
    assert!(!region.in_panel[0][0]);
    // v200: A only (no B GWAS row) but still in B's LD panel.
    assert!(inputs.is_present(0, 2) && !inputs.is_present(1, 2));
    assert!(region.in_panel[1][2]);
    // v300 monomorphic in B: not in B's panel, zero LD row there.
    assert!(!region.in_panel[1][3]);
    let p = 4;
    assert!((0..p).all(|j| j == 3 || inputs.ld(1)[3 * p + j] == 0.0));
    assert_eq!(inputs.ld(1)[3 * p + 3], 1.0);

    assert_eq!(inputs.n_gwas(), &[1_000, 2_000]);
    let expected = (0.5 / 0.1) / 1_000f64.sqrt();
    assert_eq!(inputs.beta(0)[1], expected);
    assert_eq!(inputs.p_value(1)[2], 1.0);
    assert_eq!(inputs.tau_sq()[0], expected * expected);

    assert_eq!(region.ancestries[0].n_maf_filtered, 1);
    assert_eq!(region.ancestries[1].n_present, 2);
}

/// The per-sample-set columns of the result tables: each GWAS row's effect for
/// ALT, kept whether or not the variant is in that LD panel, and the panel's
/// allele counts.
#[test]
fn keeps_alt_referenced_gwas_rows_and_panel_allele_counts() {
    let (genotypes, index) = fixture();
    let ref_oriented = SumstatRow {
        alleles: AllelePair::new(Allele::new("A"), Allele::new("G")),
        effect_orientation: Some(EffectOrientation::Ref),
        ..row("v100", 100, 0.4, 0.1, 1e-5, 2_000)
    };
    let rows_a = vec![
        row("v050", 50, 0.1, 0.1, 0.3, 1_000),
        row("v100", 100, 0.5, 0.1, 1e-6, 1_000),
        row("v200", 200, -0.3, 0.1, 1e-3, 990),
        row("v300", 300, 0.2, 0.05, 1e-4, 1_000),
    ];
    let rows_b = vec![
        row("v050", 50, 0.2, 0.1, 0.04, 2_000),
        ref_oriented,
        row("v300", 300, 0.1, 0.1, 0.3, 2_000),
    ];
    let candidates = candidate_variants(&[&rows_a, &rows_b]).unwrap();
    let (sub_a, sub_b) = (subset(&index, 0..20), subset(&index, 20..40));
    let options = AssembleOptions {
        maf: 0.05,
        ..AssembleOptions::default()
    };
    let region = assemble(
        &candidates,
        &[("A", &rows_a, &sub_a), ("B", &rows_b, &sub_b)],
        &genotypes,
        &options,
    )
    .unwrap();
    let model: Vec<&str> = region
        .variants
        .iter()
        .map(|v| v.variant_id.as_ref())
        .collect();
    assert_eq!(model, ["v050", "v100", "v200", "v300"]);

    let b_v100 = region.gwas[1][1].unwrap();
    assert_eq!(b_v100.beta, -0.4);
    assert_eq!(
        (b_v100.se, b_v100.p_value, b_v100.n_samples),
        (0.1, 1e-5, 2_000)
    );
    assert_eq!(region.gwas[0][1].unwrap().beta, 0.5);

    // v050 is below A's MAF floor: out of the panel, but its row and counts stay.
    assert!(!region.in_panel[0][0] && !region.inputs.is_present(0, 0));
    assert_eq!(region.gwas[0][0].unwrap().p_value, 0.3);
    let a_v050 = region.panel_stats[0][0].unwrap();
    assert_eq!((a_v050.minor_allele_count, a_v050.n_called), (1, 20));
    assert_eq!(a_v050.alt_freq, 0.025);
    // v200 has no B row but is in B's panel.
    assert!(region.gwas[1][2].is_none() && region.in_panel[1][2]);
    // v300 is monomorphic in B: a row, but no panel counts.
    assert!(region.gwas[1][3].is_some() && region.panel_stats[1][3].is_none());
}

/// LD computed only over each panel's model variants gives the same model
/// matrices, entry for entry, as LD over every candidate: a pair's value does
/// not depend on which other variants share the request.
#[test]
fn panel_only_ld_equals_ld_over_every_candidate() {
    let (genotypes, index) = fixture();
    let rows_a = vec![
        row("v050", 50, 0.1, 0.1, 0.3, 1_000),
        row("v100", 100, 0.5, 0.1, 1e-6, 1_000),
        row("v200", 200, -0.3, 0.1, 1e-3, 990),
        row("v300", 300, 0.2, 0.05, 1e-4, 1_000),
    ];
    let rows_b = vec![
        row("v050", 50, 0.2, 0.1, 0.04, 2_000),
        row("v100", 100, 0.4, 0.1, 1e-5, 2_000),
        row("v300", 300, 0.1, 0.1, 0.3, 2_000),
    ];
    let candidates = candidate_variants(&[&rows_a, &rows_b]).unwrap();
    let ids: Vec<Arc<str>> = candidates.iter().map(|v| v.variant_id.clone()).collect();
    let subsets = [subset(&index, 0..20), subset(&index, 20..40)];
    let options = AssembleOptions {
        maf: 0.05,
        ..AssembleOptions::default()
    };
    let region = assemble(
        &candidates,
        &[("A", &rows_a, &subsets[0]), ("B", &rows_b, &subsets[1])],
        &genotypes,
        &options,
    )
    .unwrap();

    let model: Vec<usize> = region
        .variants
        .iter()
        .map(|v| ids.iter().position(|id| *id == v.variant_id).unwrap())
        .collect();
    let p = model.len();
    for (k, s) in subsets.iter().enumerate() {
        let full =
            signed_r_matrix_from_genotypes(&ids, &genotypes, s, DatasetGenotypeCoding::default());
        for (i, &ci) in model.iter().enumerate() {
            for (j, &cj) in model.iter().enumerate() {
                let both = region.in_panel[k][i] && region.in_panel[k][j];
                let expected = if i == j {
                    1.0
                } else if both {
                    full.get(ci, cj)
                } else {
                    0.0
                };
                assert_eq!(region.inputs.ld(k)[i * p + j], expected, "{k} {i} {j}");
            }
            assert_eq!(region.panel_stats[k][i], full.stats(ci));
        }
    }
}

#[test]
fn ld_requests_cover_only_model_variants_in_each_panel() {
    let (genotypes, index) = fixture();
    let rows_a = vec![
        row("v050", 50, 0.1, 0.1, 0.3, 1_000),
        row("v300", 300, 0.2, 0.05, 1e-4, 1_000),
    ];
    let rows_b = vec![row("v300", 300, 0.1, 0.1, 0.3, 2_000)];
    let candidates = candidate_variants(&[&rows_a, &rows_b]).unwrap();
    let (sub_a, sub_b) = (subset(&index, 0..20), subset(&index, 20..40));
    let stats_a = stats(&candidates, &genotypes, &sub_a);
    let stats_b = stats(&candidates, &genotypes, &sub_b);
    let options = AssembleOptions {
        maf: 0.05,
        ..AssembleOptions::default()
    };
    let inputs = [
        AncestryPanelInput {
            sample_set_id: "A",
            rows: &rows_a,
            stats: &stats_a,
        },
        AncestryPanelInput {
            sample_set_id: "B",
            rows: &rows_b,
            stats: &stats_b,
        },
    ];
    let selection = select(&candidates, &inputs, &options).unwrap();
    // v050 is below the floor in A and has no B row: not a model variant.
    assert_eq!(selection.n_variants(), 1);
    assert_eq!(selection.ld_variants(0), vec![Arc::<str>::from("v300")]);
    // v300 is monomorphic in B: B's LD is over nothing.
    assert!(selection.ld_variants(1).is_empty());

    // The real builder on B's empty panel: LD over no variants is an empty
    // matrix, and the region fails with an error naming B (recorded per
    // region by the runner) instead of panicking in the LD kernel.
    let subsets = [&sub_a, &sub_b];
    let err = selection
        .assemble(|k, ids| {
            signed_r_matrix_from_genotypes(
                ids,
                &genotypes,
                subsets[k],
                DatasetGenotypeCoding::default(),
            )
        })
        .err()
        .unwrap();
    assert!(
        matches!(&err, AssembleError::NoPresentVariants { sample_set_id } if sample_set_id == "B"),
        "{err}"
    );

    let selection = select(&candidates, &inputs, &options).unwrap();
    let wrong = signed_r_matrix_from_genotypes(
        &[Arc::from("v100")],
        &genotypes,
        &sub_a,
        DatasetGenotypeCoding::default(),
    );
    let err = selection.assemble(|_, _| wrong.clone()).unwrap_err();
    assert!(matches!(err, AssembleError::LdOrderMismatch { .. }));

    let short = &stats_a[..1];
    let err = select(
        &candidates,
        &[AncestryPanelInput {
            sample_set_id: "A",
            rows: &rows_a,
            stats: short,
        }],
        &options,
    )
    .err()
    .unwrap();
    assert!(matches!(err, AssembleError::StatsLengthMismatch { .. }));
}

#[test]
fn signed_p_and_effective_n_options() {
    let (genotypes, index) = fixture();
    let mut rows = vec![row("v100", 100, -0.01, 1.0, 1e-8, 1_500)];
    rows[0].n_cases = Some(500);
    rows[0].n_controls = Some(1_000);
    let candidates = candidate_variants(&[&rows]).unwrap();
    let options = AssembleOptions {
        z_source: ZScoreSource::SignedP,
        sample_size: SampleSizeMode::Effective,
        low_case_emac: 1e9,
        ..AssembleOptions::default()
    };
    let all = subset(&index, 0..40);
    let region = assemble(&candidates, &[("A", &rows, &all)], &genotypes, &options).unwrap();
    let n_eff = (4.0f64 / (1.0 / 500.0 + 1.0 / 1_000.0)).round() as u32;
    assert_eq!(region.inputs.n_gwas(), &[n_eff]);
    assert!((region.z[0][0] + 5.730_728_868_23).abs() < 1e-6);
    assert_eq!(region.ancestries[0].low_case_emac.len(), 1);
}

/// Case EMAC is `2 * n_cases * MAF`. `eaf` is the effect-allele frequency, so
/// a REF-oriented 0.9 and an ALT-oriented 0.9 have the same MAF. A missing
/// `eaf` falls back to the panel ALT frequency.
#[test]
fn case_emac_uses_minor_allele_frequency() {
    let (genotypes, index) = fixture();
    let mut high_alt = row("v100", 100, 0.5, 0.1, 1e-6, 1_000);
    high_alt.eaf = Some(0.9);
    high_alt.n_cases = Some(40);
    let mut low_alt = row("v200", 200, -0.3, 0.1, 1e-3, 1_000);
    low_alt.eaf = Some(0.1);
    low_alt.n_cases = Some(40);
    let mut mid = row("v300", 300, 0.2, 0.05, 1e-4, 1_000);
    mid.eaf = Some(0.4);
    mid.n_cases = Some(40);
    let mut ref_oriented = row("v400", 400, 0.2, 0.1, 1e-4, 1_000);
    ref_oriented.effect_orientation = Some(EffectOrientation::Ref);
    ref_oriented.eaf = Some(0.9);
    ref_oriented.n_cases = Some(40);
    let mut from_panel = row("v050", 50, 0.1, 0.1, 0.3, 1_000);
    from_panel.eaf = None;
    from_panel.n_cases = Some(40);
    // v400 is not in the genotype fixture; a row still needs panel stats to
    // stay in the model, so give it v100's genotypes under its own id.
    let mut genotypes = genotypes;
    let src = genotypes.get(&Arc::from("v100")).unwrap().clone();
    genotypes.insert(
        Arc::from("v400"),
        ETXRoaringGenotype::from_bitmaps(
            "v400".to_string(),
            src.hets.clone(),
            src.encoded_homs.clone(),
            src.missings.clone(),
            src.orientation(),
        ),
    );

    let rows = vec![high_alt, low_alt, mid, ref_oriented, from_panel];
    let candidates = candidate_variants(&[&rows]).unwrap();
    // v050's panel MAF is 0.025; the default floor would drop it from the model
    // before case EMAC is counted.
    let options = AssembleOptions {
        maf: 0.0,
        low_case_emac: 10.0,
        ..AssembleOptions::default()
    };
    let sub_a = subset(&index, 0..20);
    let region = assemble(&candidates, &[("A", &rows, &sub_a)], &genotypes, &options).unwrap();
    let flagged: Vec<&str> = region.ancestries[0]
        .low_case_emac
        .iter()
        .map(|id| id.as_ref())
        .collect();
    // v100: MAF 0.1, EMAC 8. v200: MAF 0.1, EMAC 8. v300: MAF 0.4, EMAC 32.
    // v400: REF eaf 0.9 is still MAF 0.1, EMAC 8. v050: panel alt_freq 0.025,
    // MAF 0.025, EMAC 2.
    assert_eq!(flagged, ["v050", "v100", "v200", "v400"]);
}

#[test]
fn signed_p_drops_rows_with_a_nan_p_value() {
    let (genotypes, index) = fixture();
    let mut rows = vec![
        row("v100", 100, 0.5, 0.1, 1e-6, 1_000),
        row("v300", 300, 0.2, 0.1, 1e-3, 1_000),
    ];
    rows[1].p_value = f64::NAN;
    let candidates = candidate_variants(&[&rows]).unwrap();
    let options = AssembleOptions {
        z_source: ZScoreSource::SignedP,
        maf: 0.0,
        ..AssembleOptions::default()
    };
    let all = subset(&index, 0..40);
    let region = assemble(&candidates, &[("A", &rows, &all)], &genotypes, &options).unwrap();
    let ids: Vec<&str> = region
        .variants
        .iter()
        .map(|v| v.variant_id.as_ref())
        .collect();
    assert_eq!(ids, ["v100"]);
    assert_eq!(region.ancestries[0].n_nonfinite_z, 1);
    assert!(region.z[0].iter().all(|z| z.is_finite()));
}

#[test]
fn unknown_effect_orientation_is_an_error() {
    let (genotypes, index) = fixture();
    let mut rows = vec![row("v100", 100, 0.5, 0.1, 1e-6, 1_000)];
    rows[0].effect_orientation = None;
    let candidates = candidate_variants(&[&rows]).unwrap();
    let all = subset(&index, 0..40);
    let err = assemble(
        &candidates,
        &[("A", &rows, &all)],
        &genotypes,
        &AssembleOptions::default(),
    )
    .unwrap_err();
    assert!(matches!(
        err,
        AssembleError::UnknownEffectOrientation { .. }
    ));
}
