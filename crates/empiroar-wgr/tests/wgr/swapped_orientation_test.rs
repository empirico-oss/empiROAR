//! WGR matrix fill on Swapped reference rows.

use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_wgr::runner::DefaultWgrRunner;

#[path = "../support/reference_swapped_fixture.rs"]
mod reference_swapped_fixture;
#[path = "../support/swapped_golden.rs"]
mod swapped_golden;

use reference_swapped_fixture::run_swapped_reference_convert_fixture;
use swapped_golden::assert_parquet_alt_dosages;

#[test]
fn swapped_wgr_matrix_matches_oriented_dosage() {
    let fixture = run_swapped_reference_convert_fixture();
    let master_ids = fixture.sample_ids.clone();
    let master_n = master_ids.len() as u32;

    let mut positions: Vec<u32> = fixture.swapped_by_pos.keys().copied().collect();
    positions.sort_unstable();
    let swapped_variants: Vec<_> = positions
        .iter()
        .map(|pos| fixture.swapped_by_pos.get(pos).unwrap().clone())
        .collect();

    let matrix = DefaultWgrRunner::convert_variants_to_matrix_static(
        &swapped_variants,
        &master_ids,
        DatasetGenotypeCoding::from_metadata(true),
        master_n,
    )
    .expect("swapped matrix");

    for (col, variant) in swapped_variants.iter().enumerate() {
        let column: Vec<f64> = matrix.column(col).iter().copied().collect();
        assert_parquet_alt_dosages(
            &column,
            variant,
            &fixture.sample_set.samples,
            master_n,
            DatasetGenotypeCoding::from_metadata(true),
            &format!("WGR matrix pos {}", positions[col]),
        );
    }
}

#[test]
fn swapped_wgr_matrix_tier_b_coding_matches_parquet_alt_golden() {
    let fixture = run_swapped_reference_convert_fixture();
    let master_ids = fixture.sample_ids.clone();
    let master_n = master_ids.len() as u32;
    let tier_b_coding = DatasetGenotypeCoding::STANDARD;

    let mut positions: Vec<u32> = fixture.swapped_by_pos.keys().copied().collect();
    positions.sort_unstable();
    let swapped_variants: Vec<_> = positions
        .iter()
        .map(|pos| fixture.swapped_by_pos.get(pos).unwrap().clone())
        .collect();

    let matrix = DefaultWgrRunner::convert_variants_to_matrix_static(
        &swapped_variants,
        &master_ids,
        tier_b_coding,
        master_n,
    )
    .expect("tier-B swapped matrix");

    for (col, variant) in swapped_variants.iter().enumerate() {
        let column: Vec<f64> = matrix.column(col).iter().copied().collect();
        assert_parquet_alt_dosages(
            &column,
            variant,
            &fixture.sample_set.samples,
            master_n,
            tier_b_coding,
            &format!("WGR tier-B matrix pos {}", positions[col]),
        );
    }
}

#[test]
fn swapped_sparse_fill_matches_oriented_dosage() {
    let fixture = run_swapped_reference_convert_fixture();
    let n_samples = fixture.sample_set.samples.cardinality() as usize;
    let master_n = n_samples as u32;
    let coding = DatasetGenotypeCoding::from_metadata(true);
    for (pos, swapped) in &fixture.swapped_by_pos {
        let matrix = DefaultWgrRunner::convert_variants_to_matrix_static(
            std::slice::from_ref(swapped),
            &fixture.sample_ids,
            coding,
            master_n,
        )
        .expect("single-variant matrix fill");
        let got: Vec<f64> = matrix.column(0).iter().copied().collect();
        assert_parquet_alt_dosages(
            &got,
            swapped,
            &fixture.sample_set.samples,
            master_n,
            coding,
            &format!("sparse fill pos {pos}"),
        );
    }
}
