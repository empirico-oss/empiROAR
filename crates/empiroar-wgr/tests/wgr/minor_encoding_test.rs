//! WGR matrix fill on Tier-A minor-encoded convert output.

use std::fs::File;
use std::io::Write;

use empiroar::cli::args::ConvertArgs;
use empiroar::cli::commands::{convert_config_from_args, execute_plink_conversion};
use empiroar_convert::optimize_layout::LayoutOptimization;
use empiroar_core::genotype_orientation::{
    alt_coded_view_for_tier_a, mean_alt_coded_dosage, resolve_alt_dosage, DatasetGenotypeCoding,
};
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_storage::WriteMode;
use empiroar_wgr::runner::DefaultWgrRunner;
use empiroar_wgr::sparse_carrier;
use tempfile::TempDir;

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

fn write_no_reference_plink(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    let bed = dir.path().join("minor.bed");
    let bim = dir.path().join("minor.bim");
    let fam = dir.path().join("minor.fam");

    let mut bim_file = File::create(&bim).unwrap();
    writeln!(bim_file, "1\tv:10:G:A\t0\t10\tG\tA").unwrap();

    let mut fam_file = File::create(&fam).unwrap();
    for i in 0..4 {
        writeln!(fam_file, "0\ts{i}\t0\t0\t0\t-9").unwrap();
    }

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    // hom-ref, hom-alt, hom-alt, het -> alt major
    bed_file.write_all(&[0b00_10_10_01]).unwrap();
    (bed, bim, fam)
}

fn convert_minor_encoded_plink(tmp: &TempDir) -> (String, Vec<String>) {
    let (bed, bim, fam) = write_no_reference_plink(tmp);
    let out = tmp.path().join("out");
    let output_path = out.to_str().unwrap().to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("convert");

    let repo = ParquetGenotypeRepository::new(&output_path).expect("open repo");
    assert!(repo.metadata.minor_allele_encoded);
    let sample_ids = repo.metadata.sample_ids.clone();
    (output_path, sample_ids)
}

fn load_first_variant(path: &str) -> empiroar_core::genetic_utils::ETXRoaringGenotype {
    let repo = ParquetGenotypeRepository::new(path).expect("open");
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(1000))
        .expect("plan");
    let variants =
        ParquetGenotypeRepository::process_block_from_metadata(&blocks[0]).expect("block");
    variants.into_iter().next().expect("one variant")
}

#[test]
fn tier_a_alt_major_wgr_matrix_matches_alt_coded_dosage() {
    let tmp = TempDir::new().expect("tmp");
    let (path, sample_ids) = convert_minor_encoded_plink(&tmp);
    let variant = load_first_variant(&path);
    assert!(
        variant.encoded_allele_flip(),
        "alt-major site should flip at convert"
    );

    let matrix = DefaultWgrRunner::convert_variants_to_matrix_static(
        std::slice::from_ref(&variant),
        &sample_ids,
        DatasetGenotypeCoding::from_metadata(true),
        sample_ids.len() as u32,
    )
    .expect("matrix");

    let master_n = sample_ids.len() as u32;
    let mut alt_coded =
        empiroar_core::genetic_utils::ETXRoaringGenotype::new(variant.variant_id.clone());
    alt_coded_view_for_tier_a(
        &variant,
        variant.encoded_allele_flip(),
        master_n,
        &mut alt_coded,
    );
    let valid = croaring::Bitmap::from_range(0..master_n);
    let mean = mean_alt_coded_dosage(&alt_coded, &valid, true);
    let oriented = alt_coded.as_oriented();
    for (row, _sample_id) in sample_ids.iter().enumerate() {
        let expected = resolve_alt_dosage(oriented, row as u32, mean);
        assert!(
            (matrix[[row, 0]] - expected).abs() < 1e-12,
            "sample row {row}: got {} expected {}",
            matrix[[row, 0]],
            expected
        );
    }

    let wrong = DefaultWgrRunner::convert_variants_to_matrix_static(
        std::slice::from_ref(&variant),
        &sample_ids,
        DatasetGenotypeCoding::STANDARD,
        sample_ids.len() as u32,
    );
    let err = wrong.expect_err("tier-A flip must be rejected when minor_allele_encoded=false");
    assert!(
        err.to_string().contains("encoded_allele_flip=true"),
        "unexpected error: {err}"
    );
}

#[test]
fn tier_a_sparse_densify_matches_dense_wgr_matrix() {
    let tmp = TempDir::new().expect("tmp");
    let (path, sample_ids) = convert_minor_encoded_plink(&tmp);
    let variant = load_first_variant(&path);
    let variants = [variant];

    let dense = DefaultWgrRunner::convert_variants_to_matrix_static(
        &variants,
        &sample_ids,
        DatasetGenotypeCoding::from_metadata(true),
        sample_ids.len() as u32,
    )
    .expect("dense");

    let mut sparse = ndarray::Array2::<f64>::zeros((sample_ids.len(), 1));
    sparse_carrier::densify_variants_into_matrix(
        &variants,
        sample_ids.len(),
        &mut sparse,
        DatasetGenotypeCoding::from_metadata(true),
        sample_ids.len() as u32,
    )
    .expect("sparse");

    assert!((dense[[0, 0]] - sparse[[0, 0]]).abs() < 1e-12);
    assert!((dense[[1, 0]] - sparse[[1, 0]]).abs() < 1e-12);
    assert!((dense[[2, 0]] - sparse[[2, 0]]).abs() < 1e-12);
    assert!((dense[[3, 0]] - sparse[[3, 0]]).abs() < 1e-12);
}
