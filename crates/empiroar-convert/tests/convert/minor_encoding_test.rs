//! Minor-allele bitmap encoding at convert.

use std::fs::File;
use std::io::Write;

use arrow::array::{BooleanArray, StringArray};
use empiroar::cli::args::{ConvertArgs, InputFormat};
use empiroar::cli::commands::{
    convert_config_from_args, execute_plink_conversion, execute_roar_conversion,
};
use empiroar_convert::optimize_layout::LayoutOptimization;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::parquet_utils;
use empiroar_storage::WriteMode;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use tempfile::TempDir;

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

fn read_first_batch(path: &str) -> arrow::record_batch::RecordBatch {
    let repo = ParquetGenotypeRepository::new(path).expect("open");
    let mapping = &repo.metadata.file_mappings[0];
    let parquet_path = repo.resolve_file_path(&mapping.file_path);
    let file = File::open(parquet_path).expect("open parquet");
    ParquetRecordBatchReaderBuilder::try_new(file)
        .expect("builder")
        .build()
        .expect("reader")
        .into_iter()
        .next()
        .expect("batch")
        .expect("ok")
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
    // 4 samples: hom-ref, hom-alt, hom-alt, het -> alt major (ac_alt=5, ac_ref=2)
    bed_file.write_all(&[0b00_10_10_01]).unwrap();
    (bed, bim, fam)
}

#[test]
fn minor_encoding_sets_metadata_and_flip_on_alt_major_site() {
    let tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = write_no_reference_plink(&tmp);
    let out = TempDir::new().expect("out");
    let output_path = out.path().to_str().unwrap().to_string();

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

    let meta = parquet_utils::read_existing_metadata(&output_path)
        .expect("read metadata")
        .expect("metadata exists");
    assert!(meta.minor_allele_encoded);

    let batch = read_first_batch(&output_path);
    assert_eq!(batch.num_rows(), 1);

    let ref_col = batch
        .column_by_name("ref")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let alt_col = batch
        .column_by_name("alt")
        .unwrap()
        .as_any()
        .downcast_ref::<StringArray>()
        .unwrap();
    let flip_col = batch
        .column_by_name("encoded_allele_flip")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();

    assert_eq!(ref_col.value(0), "A");
    assert_eq!(alt_col.value(0), "G");
    assert!(
        flip_col.value(0),
        "alt-major full cohort should hom-complement at convert"
    );
}

#[test]
fn roar_to_roar_minor_encode_is_idempotent() {
    let tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = write_no_reference_plink(&tmp);

    let first_path = tmp.path().join("first").to_str().unwrap().to_string();
    let mut args = ConvertArgs::for_plink_bed_triplet(
        first_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;
    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("first convert");

    let second_path = tmp.path().join("second").to_str().unwrap().to_string();
    let mut roar_args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    roar_args.bed = None;
    roar_args.bim = None;
    roar_args.fam = None;
    roar_args.from = InputFormat::Roar;
    roar_args.input = Some(first_path.clone());
    roar_args.output = second_path.clone();
    roar_args.optimize_layout = false;
    roar_args.working_dir = tmp.path().to_str().unwrap().to_string();
    roar_args.write_mode = WriteMode::Overwrite;
    let roar_config = convert_config_from_args(roar_args, &budget(1)).expect("roar config");
    execute_roar_conversion(roar_config).expect("roar to roar");

    let first = read_first_batch(&first_path);
    let second = read_first_batch(&second_path);
    assert_eq!(first.num_rows(), second.num_rows());

    let flip1 = first
        .column_by_name("encoded_allele_flip")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    let flip2 = second
        .column_by_name("encoded_allele_flip")
        .unwrap()
        .as_any()
        .downcast_ref::<BooleanArray>()
        .unwrap();
    assert_eq!(flip1.value(0), flip2.value(0));
}
