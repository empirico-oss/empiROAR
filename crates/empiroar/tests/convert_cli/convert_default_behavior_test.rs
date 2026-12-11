//! Backwards-compatibility + source-order-preservation guard for the
//! `convert` command's new `--optimize-layout` flag (on by default).
//!
//! Asserts the documented contract that `--optimize-layout=false` (and the
//! no-op fallback path when no optimization inputs are supplied) writes
//! samples in the input source's order byte-for-byte. PLINK input keeps
//! FAM order; roar input keeps the input dataset's `metadata.json:sample_ids`.

use std::fs::{self, File};
use std::io::{self, Write};
use std::path::{Path, PathBuf};

use empiroar::cli::args::{ConvertArgs, InputFormat};
use empiroar::cli::commands::{
    convert_config_from_args, execute_plink_conversion, execute_roar_conversion,
};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::{
    make_genotypes_schema, write_all_partitions, DatasetCodingMetadata, ParquetSerializingSource,
    SimulatedGenotypeSource,
};
use empiroar_identity::sample_set_config::read_sample_ids_from_file;
use empiroar_storage::WriteMode;
use tempfile::TempDir;

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

/// Build a tiny PLINK BED/BIM/FAM fixture: 10 variants × 4 individuals.
/// The FAM ordering is `IND1, IND2, IND3, IND4`.
fn create_test_plink_files(dir: &Path) -> io::Result<(PathBuf, PathBuf, PathBuf)> {
    let bed_path = dir.join("plink.bed");
    let bim_path = dir.join("plink.bim");
    let fam_path = dir.join("plink.fam");

    {
        let mut bim_file = File::create(&bim_path)?;
        for (chrom, pos) in [
            ("1", 1000),
            ("1", 1100),
            ("1", 1200),
            ("1", 1300),
            ("1", 1400),
            ("2", 2000),
            ("2", 2100),
            ("2", 2200),
            ("2", 2300),
            ("2", 2400),
        ] {
            writeln!(bim_file, "{chrom}\tchr{chrom}:{pos}:A:T\t0\t{pos}\tA\tT")?;
        }
    }
    {
        let mut fam_file = File::create(&fam_path)?;
        writeln!(fam_file, "FAM1\tIND1\t0\t0\t1\t-9")?;
        writeln!(fam_file, "FAM1\tIND2\t0\t0\t2\t-9")?;
        writeln!(fam_file, "FAM2\tIND3\t0\t0\t1\t-9")?;
        writeln!(fam_file, "FAM2\tIND4\t0\t0\t2\t-9")?;
    }
    {
        let mut bed_file = File::create(&bed_path)?;
        bed_file.write_all(&[0x6c, 0x1b, 0x01])?;
        let genotype_data = [
            0b00_01_10_11u8,
            0b00_00_00_00u8,
            0b01_01_01_01u8,
            0b10_10_10_10u8,
            0b11_11_11_11u8,
            0b00_01_10_11u8,
            0b01_10_11_00u8,
            0b10_11_00_01u8,
            0b11_00_01_10u8,
            0b00_01_10_11u8,
        ];
        bed_file.write_all(&genotype_data)?;
    }
    Ok((bed_path, bim_path, fam_path))
}

fn read_metadata_sample_ids(roar_path: &str) -> Vec<String> {
    let repo = ParquetGenotypeRepository::new(roar_path).expect("open roar");
    repo.metadata.sample_ids.clone()
}

#[test]
fn plink_default_no_inputs_preserves_fam_order_with_warning() {
    let plink_tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = create_test_plink_files(plink_tmp.path()).expect("plink fixture");

    let output_tmp = TempDir::new().expect("tmp");
    let output_path = output_tmp.path().to_str().expect("utf8").to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().expect("utf8"),
        bim.to_str().expect("utf8"),
        fam.to_str().expect("utf8"),
    );
    args.working_dir = plink_tmp.path().to_str().expect("utf8").to_string();
    args.write_mode = WriteMode::Overwrite;
    // Defaults: optimize_layout = true, but no sample-set/covariate inputs
    // → resolves to NoOp.

    let config = convert_config_from_args(args, &budget(1)).expect("config");
    execute_plink_conversion(config).expect("convert plink");

    let fam_ids = read_sample_ids_from_file(fam.to_str().expect("utf8")).expect("read fam");
    let out_ids = read_metadata_sample_ids(&output_path);
    assert_eq!(
        out_ids, fam_ids,
        "default no-op fallback must write samples in FAM order"
    );
}

#[test]
fn plink_optimize_layout_false_preserves_fam_order_silently() {
    let plink_tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = create_test_plink_files(plink_tmp.path()).expect("plink fixture");

    let output_tmp = TempDir::new().expect("tmp");
    let output_path = output_tmp.path().to_str().expect("utf8").to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().expect("utf8"),
        bim.to_str().expect("utf8"),
        fam.to_str().expect("utf8"),
    );
    args.working_dir = plink_tmp.path().to_str().expect("utf8").to_string();
    args.write_mode = WriteMode::Overwrite;
    args.optimize_layout = false;

    let config = convert_config_from_args(args, &budget(1)).expect("config");
    execute_plink_conversion(config).expect("convert plink");

    let fam_ids = read_sample_ids_from_file(fam.to_str().expect("utf8")).expect("read fam");
    let out_ids = read_metadata_sample_ids(&output_path);
    assert_eq!(
        out_ids, fam_ids,
        "--optimize-layout=false must preserve FAM order byte-for-byte"
    );
}

#[test]
fn plink_optimize_layout_false_ignores_supplied_optimization_flags() {
    let plink_tmp = TempDir::new().expect("tmp");
    let (bed, bim, fam) = create_test_plink_files(plink_tmp.path()).expect("plink fixture");

    // Build a sample-set-config that would, if respected, reorder samples
    // [IND4, IND3, IND2, IND1]. The --optimize-layout=false opt-out must
    // ignore this and preserve FAM order anyway.
    let sample_set_tmp = TempDir::new().expect("tmp");
    let reverse_fam = sample_set_tmp.path().join("reverse.fam");
    fs::write(&reverse_fam, "IND4\nIND3\nIND2\nIND1\n").expect("write reverse fam");
    let jsonl_path = sample_set_tmp.path().join("ancestries.jsonl");
    fs::write(
        &jsonl_path,
        format!(
            r#"{{"sample_set_id":"reverse","sample_set_ids":"{}"}}"#,
            reverse_fam.to_str().expect("utf8")
        ),
    )
    .expect("write jsonl");

    let output_tmp = TempDir::new().expect("tmp");
    let output_path = output_tmp.path().to_str().expect("utf8").to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().expect("utf8"),
        bim.to_str().expect("utf8"),
        fam.to_str().expect("utf8"),
    );
    args.working_dir = plink_tmp.path().to_str().expect("utf8").to_string();
    args.write_mode = WriteMode::Overwrite;
    args.optimize_layout = false;
    args.sample_set_config = Some(jsonl_path.to_str().expect("utf8").to_string());

    let config = convert_config_from_args(args, &budget(1)).expect("config");
    execute_plink_conversion(config).expect("convert plink");

    let fam_ids = read_sample_ids_from_file(fam.to_str().expect("utf8")).expect("read fam");
    let out_ids = read_metadata_sample_ids(&output_path);
    assert_eq!(
        out_ids, fam_ids,
        "--optimize-layout=false must ignore sample-set-config when set"
    );
}

#[test]
fn roar_from_roar_optimize_layout_false_preserves_input_sample_ids_byte_for_byte() {
    let input_tmp = TempDir::new().expect("tmp");
    let input_path = input_tmp.path().to_str().expect("utf8").to_string();
    let source = ParquetSerializingSource::new(SimulatedGenotypeSource);
    let schema = make_genotypes_schema();
    let write_options = GenotypeShardWriteOptions {
        rows_per_batch: 5,
        batches_per_file: 2,
        ..Default::default()
    };
    write_all_partitions(
        &input_path,
        schema,
        &source,
        &write_options,
        1,
        "fixture",
        DatasetCodingMetadata::TIER_C,
    )
    .expect("write fixture");

    let output_tmp = TempDir::new().expect("tmp");
    let output_path = output_tmp.path().to_str().expect("utf8").to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.from = InputFormat::Roar;
    args.input = Some(input_path.clone());
    args.output = output_path.clone();
    args.optimize_layout = false;
    args.write_mode = WriteMode::Overwrite;

    let config = convert_config_from_args(args, &budget(1)).expect("config");
    execute_roar_conversion(config).expect("convert roar");

    let input_ids = read_metadata_sample_ids(&input_path);
    let output_ids = read_metadata_sample_ids(&output_path);
    assert_eq!(
        output_ids, input_ids,
        "--from roar --optimize-layout=false must preserve input sample_ids verbatim"
    );
}
