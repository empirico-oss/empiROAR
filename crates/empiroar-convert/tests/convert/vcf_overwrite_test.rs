//! `--write-mode overwrite` over a dataset `convert --from vcf` already wrote.

use std::fs;
use std::path::Path;

use empiroar::cli::args::{ConvertArgs, InputFormat};
use empiroar::cli::commands::convert_config_from_args;
use empiroar::cli::{Source, Sourced};
use empiroar_convert::run_convert;
use empiroar_genotype_io::genetic_entity_repo::{GenotypeRepository, ParquetGenotypeRepository};
use empiroar_storage::WriteMode;
use empiroar_vcf::SidecarPolicy;
use tempfile::TempDir;

const HEADER: &str = "##fileformat=VCFv4.3
##contig=<ID=chr1,length=1000>
##contig=<ID=chr2,length=1000>
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\ts0\ts1\ts2\ts3
";

const BODY: &str = "\
chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\t1/1\t./.
chr1\t200\t.\tC\tT\t.\t.\t.\tGT\t0/1\t0/1\t0/0\t1/1
chr2\t100\t.\tG\tA\t.\t.\t.\tGT\t1/1\t0/0\t0/1\t0/0
chr2\t200\t.\tT\tC\t.\t.\t.\tGT\t0/0\t0/0\t0/1\t0/1
";

/// `BODY` with chr2's last call naming an allele the record does not have. The
/// site scan accepts it; decoding that record's genotypes fails, after the
/// chromosomes are planned and written.
const UNDECODABLE: &str = "\
chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\t1/1\t./.
chr1\t200\t.\tC\tT\t.\t.\t.\tGT\t0/1\t0/1\t0/0\t1/1
chr2\t100\t.\tG\tA\t.\t.\t.\tGT\t1/1\t0/0\t0/1\t0/0
chr2\t200\t.\tT\tC\t.\t.\t.\tGT\t0/0\t0/0\t0/1\t0/3
";

fn ingest(dir: &TempDir, body: &str) -> Result<(), String> {
    let vcf = dir.path().join("in.vcf");
    fs::write(&vcf, format!("{HEADER}{body}")).unwrap();
    let output = dir.path().join("out.roar");
    let mut args = ConvertArgs::for_plink_bed_triplet(output.to_str().unwrap(), "b", "i", "f");
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.from = InputFormat::Vcf;
    args.vcf = Some(vcf.to_str().unwrap().to_owned());
    args.vcf_index_cache = SidecarPolicy::Off;
    args.optimize_layout = false;
    args.working_dir = dir.path().join("work").to_str().unwrap().to_owned();
    args.write_mode = WriteMode::Overwrite;
    let config =
        convert_config_from_args(args, &Sourced::new(1, Source::Explicit)).expect("config");
    run_convert(config).map_err(|err| err.to_string())
}

/// `metadata.json` and every part file it names, byte for byte.
fn committed_bytes(roar: &Path) -> Vec<(String, Vec<u8>)> {
    let mut committed = vec![(
        "metadata.json".to_owned(),
        fs::read(roar.join("metadata.json")).expect("metadata.json"),
    )];
    let repo = ParquetGenotypeRepository::new(roar.to_str().unwrap()).expect("readable");
    for mapping in &repo.metadata.file_mappings {
        let bytes = fs::read(repo.resolve_file_path(&mapping.file_path)).expect("named part");
        committed.push((mapping.file_path.clone(), bytes));
    }
    committed
}

fn variant_ids(roar: &Path) -> Vec<String> {
    let repo = ParquetGenotypeRepository::new(roar.to_str().unwrap()).expect("readable");
    repo.stream_variants(64, None)
        .expect("stream")
        .flat_map(|chunk| chunk.expect("decodable chunk"))
        .map(|genotype| genotype.variant_id.clone())
        .collect()
}

/// An overwrite that fails while decoding genotypes commits nothing and
/// removes nothing, so the previous dataset still reads, byte for byte.
#[test]
fn an_overwrite_that_fails_mid_run_leaves_the_previous_dataset() {
    let dir = TempDir::new().unwrap();
    let roar = dir.path().join("out.roar");
    ingest(&dir, BODY).expect("first ingest");
    let before = committed_bytes(&roar);

    let err = ingest(&dir, UNDECODABLE).expect_err("an undecodable GT must fail the run");
    assert!(err.contains("GT names allele 3"), "{err}");

    assert_eq!(committed_bytes(&roar), before);
    assert_eq!(
        variant_ids(&roar),
        [
            "chr1:100:A:G",
            "chr1:200:C:T",
            "chr2:100:G:A",
            "chr2:200:T:C"
        ]
    );
}
