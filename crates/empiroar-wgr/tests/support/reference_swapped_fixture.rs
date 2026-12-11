//! Shared reference-alignment swapped-row fixture for convert / GWAS / WGR tests.

use std::collections::HashMap;
use std::fs::{self, File};
use std::io::Write;

use empiroar::cli::args::ConvertArgs;
use empiroar::cli::commands::{convert_config_from_args, execute_plink_conversion};
use empiroar_convert::convert::{AlignmentStatus, ConversionReportMetadata};
use empiroar_convert::optimize_layout::LayoutOptimization;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::variant_id::extract_position;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::sample_utils::SampleSet;
use empiroar_storage::WriteMode;
use tempfile::TempDir;

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

pub struct SwappedConvertFixture {
    #[allow(dead_code)]
    pub baseline_by_pos: HashMap<u32, ETXRoaringGenotype>,
    pub swapped_by_pos: HashMap<u32, ETXRoaringGenotype>,
    pub sample_set: SampleSet,
    pub sample_ids: Vec<String>,
}

fn write_reference_fasta(dir: &TempDir) -> std::path::PathBuf {
    let fasta_path = dir.path().join("ref.fa");
    let mut fasta = File::create(&fasta_path).unwrap();
    writeln!(fasta, ">1").unwrap();
    writeln!(fasta, "ACGTACGTACGTACGTACGT").unwrap();
    let fai_path = dir.path().join("ref.fa.fai");
    let mut fai = File::create(&fai_path).unwrap();
    writeln!(fai, "1\t20\t3\t20\t21").unwrap();
    fasta_path
}

fn set_plink_genotype(variant_bytes: &mut [u8], sample_idx: usize, code: u8) {
    let byte_idx = sample_idx / 4;
    let bit_offset = (sample_idx % 4) * 2;
    variant_bytes[byte_idx] =
        (variant_bytes[byte_idx] & !(0b11 << bit_offset)) | (code << bit_offset);
}

fn write_reference_swapped_plink_triplet(
    dir: &TempDir,
) -> (std::path::PathBuf, std::path::PathBuf, std::path::PathBuf) {
    const SAMPLE_COUNT: usize = 12;
    const VARIANT_COUNT: usize = 3;
    let bytes_per_variant = SAMPLE_COUNT.div_ceil(4);

    let bed = dir.path().join("qc_swapped.bed");
    let bim = dir.path().join("qc_swapped.bim");
    let fam = dir.path().join("qc_swapped.fam");

    let mut bim_file = File::create(&bim).unwrap();
    let variants = [(2u32, "C", "T"), (5, "A", "G"), (7, "G", "T")];
    for (pos, a1, a2) in variants {
        writeln!(bim_file, "1\t1:{pos}:{a1}:{a2}\t0\t{pos}\t{a1}\t{a2}").unwrap();
    }

    let mut fam_file = File::create(&fam).unwrap();
    for sample_idx in 0..SAMPLE_COUNT {
        writeln!(fam_file, "0\tsample_{sample_idx}\t0\t0\t0\t-9").unwrap();
    }

    let mut bed_payload = vec![0xFFu8; VARIANT_COUNT * bytes_per_variant];

    for i in 0..3 {
        set_plink_genotype(&mut bed_payload[0..bytes_per_variant], i, 0b10);
    }
    for i in 3..6 {
        set_plink_genotype(&mut bed_payload[0..bytes_per_variant], i, 0b00);
    }
    set_plink_genotype(&mut bed_payload[0..bytes_per_variant], 7, 0b01);
    for i in 8..SAMPLE_COUNT {
        set_plink_genotype(&mut bed_payload[0..bytes_per_variant], i, 0b00);
    }

    let v1 = &mut bed_payload[bytes_per_variant..2 * bytes_per_variant];
    for i in 0..2 {
        set_plink_genotype(v1, i, 0b00);
    }
    for i in 2..5 {
        set_plink_genotype(v1, i, 0b10);
    }
    for i in 8..SAMPLE_COUNT {
        set_plink_genotype(v1, i, 0b00);
    }

    let v2 = &mut bed_payload[2 * bytes_per_variant..3 * bytes_per_variant];
    for i in [0u32, 2, 4, 6] {
        set_plink_genotype(v2, i as usize, 0b10);
    }
    for i in [1u32, 5] {
        set_plink_genotype(v2, i as usize, 0b00);
    }
    set_plink_genotype(v2, 3, 0b01);
    for i in 8..SAMPLE_COUNT {
        set_plink_genotype(v2, i, 0b00);
    }

    let mut bed_file = File::create(&bed).unwrap();
    bed_file.write_all(&[0x6c, 0x1b, 0x01]).unwrap();
    bed_file.write_all(&bed_payload).unwrap();
    (bed, bim, fam)
}

fn run_plink_convert(
    tmp: &TempDir,
    output_dir: &TempDir,
    bed: &std::path::Path,
    bim: &std::path::Path,
    fam: &std::path::Path,
    reference: Option<&std::path::Path>,
) -> String {
    let output_path = output_dir.path().to_str().unwrap().to_string();
    let mut args = ConvertArgs::for_plink_bed_triplet(
        output_path.clone(),
        bed.to_str().unwrap(),
        bim.to_str().unwrap(),
        fam.to_str().unwrap(),
    );
    args.reference = reference.map(|p| p.to_str().unwrap().to_string());
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;

    let mut config = convert_config_from_args(args, &budget(1)).expect("config");
    config.layout_optimization = LayoutOptimization::Disabled;
    execute_plink_conversion(config).expect("convert");
    output_path
}

fn load_genotypes_by_position(
    repo: &ParquetGenotypeRepository,
) -> HashMap<u32, ETXRoaringGenotype> {
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(100))
        .expect("plan blocks");
    let mut by_pos = HashMap::new();
    for block in blocks {
        let oriented = ParquetGenotypeRepository::process_block_oriented_from_metadata(&block)
            .expect("decode block");
        for oriented in oriented {
            let g = ETXRoaringGenotype::from_oriented_owned(oriented);
            let pos = extract_position(&g.variant_id)
                .unwrap_or_else(|| panic!("unexpected variant id {}", g.variant_id));
            by_pos.insert(pos, g);
        }
    }
    by_pos
}

pub fn run_swapped_reference_convert_fixture() -> SwappedConvertFixture {
    let tmp = TempDir::new().expect("tmp");
    let fasta = write_reference_fasta(&tmp);
    let (bed, bim, fam) = write_reference_swapped_plink_triplet(&tmp);

    let baseline_out = TempDir::new().expect("baseline out");
    let baseline_path = run_plink_convert(&tmp, &baseline_out, &bed, &bim, &fam, None);

    let swapped_out = TempDir::new().expect("swapped out");
    let swapped_path = run_plink_convert(&tmp, &swapped_out, &bed, &bim, &fam, Some(&fasta));

    let baseline_repo = ParquetGenotypeRepository::new(&baseline_path).expect("open baseline roar");
    let swapped_repo = ParquetGenotypeRepository::new(&swapped_path).expect("open swapped roar");

    assert_eq!(
        baseline_repo.metadata.total_entity_count,
        swapped_repo.metadata.total_entity_count,
    );

    let report: ConversionReportMetadata = serde_json::from_slice(
        &fs::read(swapped_out.path().join("conversion_report.json")).expect("read report"),
    )
    .expect("parse report");
    assert_eq!(report.report.total_kept, 3);
    assert_eq!(
        report.report.kept_by_status.get(&AlignmentStatus::Swapped),
        Some(&3)
    );

    SwappedConvertFixture {
        baseline_by_pos: load_genotypes_by_position(&baseline_repo),
        swapped_by_pos: load_genotypes_by_position(&swapped_repo),
        sample_set: SampleSet::all_samples(
            baseline_repo.metadata.sample_ids.len() as u32,
            "all".to_string(),
        ),
        sample_ids: baseline_repo.metadata.sample_ids.clone(),
    }
}
