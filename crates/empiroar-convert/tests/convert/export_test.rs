//! VCF export end-to-end: `run_export` wrapper + `VcfExporter::execute`
//! filtering, re-indexing, and error paths. Builds a small roar dataset with
//! `ParquetGenotypeRepository::build_dataset`, exports to a local VCF, and
//! asserts exact VCF content / filter counts against a hand-computed oracle.

use std::fs;

use empiroar::cli::args::{ConvertArgs, InputFormat, OutputFormat};
use empiroar::cli::commands::{
    convert_config_from_args, execute_roar_to_plink_export, execute_roar_to_vcf_export,
};
use empiroar_convert::vcf::export::{run_export, VcfExportConfig, VcfExporter};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::hard_call_rule::{HardCallRule, SourceField};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::parquet_utils::{parse_parquet_dataset_metadata, read_existing_metadata};
use empiroar_storage::WriteMode;

use empiroar::cli::{Source, Sourced};

/// An explicit-tier resolved thread budget (the mappings take the resolved
/// `runtime.threads` shape).
fn budget(count: u32) -> Sourced<u32> {
    Sourced::new(count, Source::Explicit)
}

/// Stamp the dataset-level coding contract that production convert attaches;
/// `build_dataset` always writes Tier-C defaults (`minor_allele_encoded=false`).
fn set_minor_allele_encoded(roar: &str) {
    let metadata_path = std::path::Path::new(roar).join("metadata.json");
    let bytes = fs::read(&metadata_path).unwrap();
    let mut metadata = parse_parquet_dataset_metadata(
        bytes,
        roar,
        // Local fixture: the local backend satisfies the inference contract.
        &empiroar_storage::LocalStorageBackend::new(),
    )
    .unwrap();
    metadata.minor_allele_encoded = true;
    fs::write(
        &metadata_path,
        serde_json::to_vec_pretty(&metadata).unwrap(),
    )
    .unwrap();
}

/// Build a 4-sample Tier-A (`minor_allele_encoded=true`) dataset with one
/// `encoded_allele_flip=true` row. ALT is the major allele, so the stored
/// `encoded_homs` slot holds hom-REF (minor) samples and the true ALT
/// homozygotes are implicit. VCF export must complement against the full cohort
/// to recover hom-ALT/hom-REF, or GT calls invert.
fn build_tier_a_flip_dataset(dir: &std::path::Path) -> String {
    let roar_dir = dir.join("tier_a.roar");
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    // Source truth (parquet-ALT): S0 het, S1/S2 hom-ALT, S3 hom-REF.
    // Tier-A flip storage: stored encoded_homs = complement({S0,S1,S2}) = {S3}.
    let mut flip = make_genotype("chr1:100:A:G", &[0], &[3], &[]);
    flip.set_encoded_allele_is_alt(true);
    flip.set_encoded_allele_flip(true);
    let genotypes = vec![flip];
    let n = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("tier-a flip export test")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .expect("build tier-a roar dataset");
    assert_eq!(n, 1);
    let roar = roar_dir.to_str().unwrap().to_string();
    set_minor_allele_encoded(&roar);
    roar
}

/// Build a 4-sample dataset carrying an `encoded_allele_flip=true` row but
/// leaving the dataset stamped Tier-C (`minor_allele_encoded=false`). The
/// per-row flip contradicts the dataset contract and must be rejected at decode.
fn build_flip_row_on_tier_c_dataset(dir: &std::path::Path) -> String {
    let roar_dir = dir.join("mismatch.roar");
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    let mut flip = make_genotype("chr1:100:A:G", &[0], &[3], &[]);
    flip.set_encoded_allele_flip(true);
    let genotypes = vec![flip];
    let n = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("coding mismatch export test")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .expect("build mismatch roar dataset");
    assert_eq!(n, 1);
    roar_dir.to_str().unwrap().to_string()
}

fn make_genotype(
    variant_id: &str,
    het: &[u32],
    hom_alt: &[u32],
    missing: &[u32],
) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    for &i in het {
        g.hets.add(i);
    }
    for &i in hom_alt {
        g.encoded_homs.add(i);
    }
    for &i in missing {
        g.missings.add(i);
    }
    g
}

/// Build a 4-sample, 2-variant roar dataset and return its path (kept alive
/// by the returned `TempDir`).
fn build_dataset(dir: &std::path::Path) -> String {
    let roar_dir = dir.join("dataset.roar");
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    let genotypes = vec![
        // chr1:100 — S0=het, S1=hom_alt, S2=missing, S3=hom_ref
        make_genotype("chr1:100:A:G", &[0], &[1], &[2]),
        // chr1:200 — all hom_ref
        make_genotype("chr1:200:C:T", &[], &[], &[]),
    ];
    let n = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("export test")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .expect("build roar dataset");
    assert_eq!(n, 2);
    roar_dir.to_str().unwrap().to_string()
}

/// Build a 4-sample Tier-B dataset with one reference-swapped row
/// (`encoded_allele_is_alt=false`), where the `encoded_homs` slot stores REF
/// homozygotes. VCF export must decode this to parquet-ALT before emitting GT,
/// or hom-ref/hom-alt calls invert.
fn build_swapped_dataset(dir: &std::path::Path) -> String {
    let roar_dir = dir.join("swapped.roar");
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    // Swapped row: het=S0, stored encoded_homs=S1 (REF hom), missing=S2.
    // The uncovered S3 is the true ALT homozygote after decode.
    let mut swapped = make_genotype("chr1:100:A:G", &[0], &[1], &[2]);
    swapped.set_encoded_allele_is_alt(false);
    let genotypes = vec![swapped];
    let n = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("swapped export test")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .expect("build swapped roar dataset");
    assert_eq!(n, 1);
    roar_dir.to_str().unwrap().to_string()
}

#[test]
fn run_export_decodes_swapped_tier_b_genotypes_to_parquet_alt() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_swapped_dataset(tmp.path());
    let out = tmp.path().join("swapped.vcf");

    run_export(VcfExportConfig {
        input_path: input,
        output_path: out.to_str().unwrap().to_string(),
        variant_list_file: None,
        include_samples_file: None,
        exclude_samples_file: None,
        num_threads: 1,
        ..Default::default()
    })
    .expect("run_export should succeed on swapped dataset");

    let vcf = fs::read_to_string(&out).unwrap();
    let v1 = vcf.lines().find(|l| l.contains("chr1:100")).unwrap();
    let gts: Vec<&str> = v1.split('\t').skip(9).collect();
    // Decoded parquet-ALT: S0=het, S1=hom_ref (was stored as alt_hom slot),
    // S2=missing, S3=hom_alt (the complement). The undecoded/legacy path would
    // wrongly emit S1="1/1" and S3="0/0".
    assert_eq!(gts, vec!["0/1", "0/0", "./.", "1/1"]);
}

#[test]
fn run_export_decodes_tier_a_flip_genotypes_to_parquet_alt() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_tier_a_flip_dataset(tmp.path());
    let out = tmp.path().join("tier_a.vcf");

    run_export(VcfExportConfig {
        input_path: input,
        output_path: out.to_str().unwrap().to_string(),
        variant_list_file: None,
        include_samples_file: None,
        exclude_samples_file: None,
        num_threads: 1,
        ..Default::default()
    })
    .expect("run_export should succeed on tier-a flip dataset");

    let vcf = fs::read_to_string(&out).unwrap();
    let v1 = vcf.lines().find(|l| l.contains("chr1:100")).unwrap();
    let gts: Vec<&str> = v1.split('\t').skip(9).collect();
    // Decoded parquet-ALT: S0=het, S1/S2=hom-ALT (implicit complement),
    // S3=hom-REF (stored in the flipped encoded_homs slot). Emitting the
    // stored bitmaps undecoded would wrongly call S3="1/1" and S1/S2="0/0".
    assert_eq!(gts, vec!["0/1", "1/1", "1/1", "0/0"]);
}

#[test]
fn execute_errors_when_flip_row_contradicts_tier_c_metadata() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_flip_row_on_tier_c_dataset(tmp.path());
    let out = tmp.path().join("mismatch.vcf");

    let err = VcfExporter::new(VcfExportConfig {
        input_path: input,
        output_path: out.to_str().unwrap().to_string(),
        variant_list_file: None,
        include_samples_file: None,
        exclude_samples_file: None,
        num_threads: 1,
        ..Default::default()
    })
    .execute()
    .expect_err("flip row on Tier-C metadata must error at decode");
    assert!(
        err.to_string().contains("Genotype coding mismatch"),
        "got: {err}"
    );
    assert_eq!(
        fs::read_dir(tmp.path())
            .unwrap()
            .map(|entry| entry.unwrap().file_name())
            .filter(|name| name != "mismatch.roar")
            .collect::<Vec<_>>(),
        Vec::<std::ffi::OsString>::new(),
        "a failed export must leave no output and no staging file"
    );
}

#[test]
fn a_failed_overwrite_keeps_the_previous_vcf() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_flip_row_on_tier_c_dataset(tmp.path());
    let out = tmp.path().join("mismatch.vcf");
    fs::write(&out, b"previous export").unwrap();

    VcfExporter::new(VcfExportConfig {
        input_path: input,
        output_path: out.to_str().unwrap().to_string(),
        num_threads: 1,
        ..Default::default()
    })
    .execute()
    .expect_err("flip row on Tier-C metadata must error at decode");
    assert_eq!(fs::read(&out).unwrap(), b"previous export");
    assert_eq!(
        fs::read_dir(tmp.path()).unwrap().count(),
        2,
        "only the input dataset and the previous export may remain"
    );
}

#[test]
fn run_export_writes_full_vcf_with_all_samples_and_variants() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let out = tmp.path().join("out.vcf");

    run_export(VcfExportConfig {
        input_path: input,
        output_path: out.to_str().unwrap().to_string(),
        variant_list_file: None,
        include_samples_file: None,
        exclude_samples_file: None,
        num_threads: 1,
        ..Default::default()
    })
    .expect("run_export should succeed");

    let vcf = fs::read_to_string(&out).unwrap();
    let lines: Vec<&str> = vcf.lines().collect();
    // Header + 2 variant lines.
    assert_eq!(lines[0], "##fileformat=VCFv4.2");
    let header = lines.iter().find(|l| l.starts_with("#CHROM")).unwrap();
    assert!(header.ends_with("\tS0\tS1\tS2\tS3"), "header: {header}");

    let v1 = lines.iter().find(|l| l.contains("chr1:100")).unwrap();
    let gts: Vec<&str> = v1.split('\t').skip(9).collect();
    // S0=het, S1=hom_alt, S2=missing, S3=hom_ref.
    assert_eq!(gts, vec!["0/1", "1/1", "./.", "0/0"]);
}

#[test]
fn execute_include_samples_reindexes_carriers_to_new_positions() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let out = tmp.path().join("subset.vcf");

    // Keep only S1 and S3 -> new indices 0 and 1.
    let include = tmp.path().join("include.txt");
    fs::write(&include, "S1\nS3\n").unwrap();

    let result = VcfExporter::new(VcfExportConfig {
        input_path: input,
        output_path: out.to_str().unwrap().to_string(),
        variant_list_file: None,
        include_samples_file: Some(include.to_str().unwrap().to_string()),
        exclude_samples_file: None,
        num_threads: 1,
        ..Default::default()
    })
    .execute()
    .expect("execute with sample subset");

    assert_eq!(result.sample_count, 2);
    assert_eq!(result.variants_written, 2);

    let vcf = fs::read_to_string(&out).unwrap();
    let header = vcf.lines().find(|l| l.starts_with("#CHROM")).unwrap();
    assert!(header.ends_with("\tS1\tS3"), "subset header: {header}");

    // chr1:100 had S1=hom_alt (old idx 1 -> new idx 0), S3=hom_ref (old 3 -> new 1).
    // S0(het) and S2(missing) are dropped.
    let v1 = vcf.lines().find(|l| l.contains("chr1:100")).unwrap();
    let gts: Vec<&str> = v1.split('\t').skip(9).collect();
    assert_eq!(gts, vec!["1/1", "0/0"], "reindexed genotypes for S1,S3");
}

#[test]
fn execute_variant_list_reads_only_listed_rows() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let out = tmp.path().join("filtered.vcf");

    // Only keep chr1:100; chr1:200 must not be exported.
    let variants = tmp.path().join("variants.txt");
    fs::write(&variants, "chr1:100:A:G\n").unwrap();

    let result = VcfExporter::new(VcfExportConfig {
        input_path: input,
        output_path: out.to_str().unwrap().to_string(),
        variant_list_file: Some(variants.to_str().unwrap().to_string()),
        include_samples_file: None,
        exclude_samples_file: None,
        num_threads: 1,
        ..Default::default()
    })
    .execute()
    .expect("execute with variant list");

    assert_eq!(result.variants_written, 1);
    // The read is planned from the list, so the unlisted row is never read and
    // is not a skip: `variants_skipped` counts rows read and dropped.
    assert_eq!(result.variants_skipped, 0);

    let vcf = fs::read_to_string(&out).unwrap();
    assert!(vcf.contains("chr1:100"));
    assert!(
        !vcf.contains("chr1:200"),
        "filtered variant must not appear"
    );
}

/// `convert --from roar --to <to>`, through the same arguments the CLI takes.
fn roar_export_args(input: &str, to: OutputFormat, output: &str, working: &str) -> ConvertArgs {
    let mut args = ConvertArgs::for_plink_bed_triplet(output, "b", "i", "f");
    args.from = InputFormat::Roar;
    args.to = to;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(input.to_string());
    args.optimize_layout = false;
    args.working_dir = working.to_string();
    args.write_mode = WriteMode::Overwrite;
    args
}

fn convert(args: ConvertArgs) {
    empiroar_convert::run_convert(convert_config_from_args(args, &budget(1)).expect("config"))
        .expect("convert");
}

fn hard_calls_of(roar: &str) -> Option<HardCallRule> {
    read_existing_metadata(roar)
        .expect("read metadata")
        .expect("metadata exists")
        .hard_calls
}

#[test]
fn a_plink_ingest_records_file_over_the_genotypes() {
    let tmp = tempfile::tempdir().unwrap();
    let working = tmp.path().to_str().unwrap();
    let prefix = tmp.path().join("exported").to_str().unwrap().to_string();
    let reingested = tmp
        .path()
        .join("reingested.roar")
        .to_str()
        .unwrap()
        .to_string();
    convert(roar_export_args(
        &build_dataset(tmp.path()),
        OutputFormat::Plink,
        &prefix,
        working,
    ));

    let mut args = ConvertArgs::for_plink_bed_triplet(
        &reingested,
        format!("{prefix}.bed"),
        format!("{prefix}.bim"),
        format!("{prefix}.fam"),
    );
    args.optimize_layout = false;
    args.working_dir = working.to_string();
    convert(args);

    assert_eq!(
        hard_calls_of(&reingested),
        Some(HardCallRule::file(SourceField::Genotypes))
    );
}

#[test]
fn a_pgen_ingest_records_file_over_the_hard_call_track() {
    let tmp = tempfile::tempdir().unwrap();
    let working = tmp.path().to_str().unwrap();
    let prefix = tmp.path().join("exported").to_str().unwrap().to_string();
    let reingested = tmp
        .path()
        .join("reingested.roar")
        .to_str()
        .unwrap()
        .to_string();
    convert(roar_export_args(
        &build_dataset(tmp.path()),
        OutputFormat::Pgen,
        &prefix,
        working,
    ));

    let mut args = roar_export_args("unused", OutputFormat::Roar, &reingested, working);
    args.from = InputFormat::Pgen;
    args.input = None;
    args.pgen = Some(format!("{prefix}.pgen"));
    convert(args);

    assert_eq!(
        hard_calls_of(&reingested),
        Some(HardCallRule::file(SourceField::HardCallTrack))
    );
}

#[test]
fn execute_roar_to_plink_export_writes_bed_bim_fam_triplet() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let export_prefix = tmp.path().join("exported").to_str().unwrap().to_string();

    // Roar-input, `--to plink` export path.
    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.to = OutputFormat::Plink;
    args.from = InputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(input);
    args.output = export_prefix.clone();
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;
    let config = convert_config_from_args(args, &budget(1)).expect("config");

    execute_roar_to_plink_export(config).expect("roar -> plink export");

    // A PLINK triplet must be produced with all 4 samples and 2 variants.
    let fam = fs::read_to_string(format!("{export_prefix}.fam")).expect("read fam");
    assert_eq!(
        fam.lines().count(),
        4,
        "FAM must have one line per sample, got: {fam:?}"
    );
    let bim = fs::read_to_string(format!("{export_prefix}.bim")).expect("read bim");
    assert_eq!(bim.lines().count(), 2, "BIM must have one line per variant");
    assert!(bim.contains("100"), "BIM should list the chr1:100 variant");
    assert!(bim.contains("200"), "BIM should list the chr1:200 variant");
    assert!(
        std::path::Path::new(&format!("{export_prefix}.bed")).exists(),
        "BED file must be written"
    );
}

/// The `--to vcf` twin of the test above: the same `ConvertArgs` -> `ConvertConfig`
/// -> exporter path the CLI takes, which is the only thing the retired
/// `export-vcf` subcommand covered.
#[test]
fn execute_roar_to_vcf_export_writes_a_vcf_through_convert_args() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let out = tmp
        .path()
        .join("exported.vcf")
        .to_str()
        .unwrap()
        .to_string();

    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.to = OutputFormat::Vcf;
    args.from = InputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(input);
    args.output = out.clone();
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;
    let config = convert_config_from_args(args, &budget(1)).expect("config");

    execute_roar_to_vcf_export(config).expect("roar -> vcf export");

    let vcf = fs::read_to_string(&out).expect("read exported vcf");
    // The header lines the retired hand-rolled writer never emitted, and without
    // which the output cannot be tabix-indexed.
    assert!(vcf.contains("##fileformat=VCFv4.2"), "{vcf}");
    assert!(vcf.contains("##contig=<ID=chr1>"), "{vcf}");
    assert!(
        vcf.contains("##FORMAT=<ID=GT,"),
        "GT must be declared: {vcf}"
    );
    let chrom_line = vcf
        .lines()
        .find(|l| l.starts_with("#CHROM"))
        .expect("#CHROM line");
    assert_eq!(
        chrom_line.split('\t').skip(9).count(),
        4,
        "one column per sample: {chrom_line}"
    );
    assert_eq!(
        vcf.lines().filter(|l| !l.starts_with('#')).count(),
        2,
        "one record per variant: {vcf}"
    );
}

#[test]
fn execute_errors_when_all_samples_excluded() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_dataset(tmp.path());
    let out = tmp.path().join("empty.vcf");

    // Exclude every sample -> zero remain -> execute must Err.
    let exclude = tmp.path().join("exclude.txt");
    fs::write(&exclude, "S0\nS1\nS2\nS3\n").unwrap();

    let err = VcfExporter::new(VcfExportConfig {
        input_path: input,
        output_path: out.to_str().unwrap().to_string(),
        variant_list_file: None,
        include_samples_file: None,
        exclude_samples_file: Some(exclude.to_str().unwrap().to_string()),
        num_threads: 1,
        ..Default::default()
    })
    .execute()
    .expect_err("all-samples-excluded must error");
    assert!(err.to_string().contains("No samples remain"), "got: {err}");
}

#[test]
fn execute_rejects_gene_burden_dataset() {
    use empiroar_core::genetic_entity_type::GeneticEntityType;
    use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;

    let tmp = tempfile::tempdir().unwrap();
    let roar_dir = tmp.path().join("burden.roar");
    let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
    let genotypes = vec![make_genotype("gene:GENE1:MASK:TX:0.01", &[0], &[1], &[2])];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("burden export test")
        .coding(DatasetCodingMetadata {
            genetic_entity_type: GeneticEntityType::GeneBurden,
            ..DatasetCodingMetadata::TIER_C
        })
        .build()
        .expect("build burden dataset");

    let out = tmp.path().join("burden.vcf");
    let err = VcfExporter::new(VcfExportConfig {
        input_path: roar_dir.to_str().unwrap().to_string(),
        output_path: out.to_str().unwrap().to_string(),
        variant_list_file: None,
        include_samples_file: None,
        exclude_samples_file: None,
        num_threads: 1,
        ..Default::default()
    })
    .execute()
    .expect_err("VCF export must reject a gene-burden dataset");
    assert!(err.to_string().contains("biological"), "got: {err}");
}

// ---------------------------------------------------------------------------
// `--to plink --filter-samples`: the exported cohort, not just the QC cohort
// ---------------------------------------------------------------------------

/// Build a 6-sample, 1-variant dataset carrying all four PLINK call classes,
/// arranged so that a subset export must both drop samples and renumber the
/// survivors:
///
/// | sample | call    | in the subset below |
/// |--------|---------|---------------------|
/// | S0     | het     | dropped             |
/// | S1     | hom-alt | dropped             |
/// | S2     | het     | kept -> 0           |
/// | S3     | hom-alt | kept -> 1           |
/// | S4     | missing | kept -> 2           |
/// | S5     | hom-ref | kept -> 3           |
///
/// Every kept sample has a distinct call, so an assertion over the read-back
/// triplet cannot pass by inspecting homozygotes alone — the trap both known
/// orientation bugs fall into.
fn build_all_call_classes_dataset(dir: &std::path::Path) -> String {
    let roar_dir = dir.join("call_classes.roar");
    let sample_ids: Vec<String> = (0..6).map(|i| format!("S{i}")).collect();
    let genotypes = vec![make_genotype("chr1:100:A:G", &[0, 2], &[1, 3], &[4])];
    let n = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("all call classes export test")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .expect("build all-call-classes roar dataset");
    assert_eq!(n, 1);
    roar_dir.to_str().unwrap().to_string()
}

/// Run the roar -> plink export path, optionally with a `--filter-samples` file.
fn export_plink(
    tmp: &std::path::Path,
    input: &str,
    prefix_name: &str,
    filter_samples: Option<&str>,
) -> String {
    let prefix = tmp.join(prefix_name).to_str().unwrap().to_string();
    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.to = OutputFormat::Plink;
    args.from = InputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(input.to_string());
    args.output = prefix.clone();
    args.optimize_layout = false;
    args.working_dir = tmp.to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;
    args.filter_samples = filter_samples.map(str::to_string);
    let config = convert_config_from_args(args, &budget(1)).expect("config");
    execute_roar_to_plink_export(config).expect("roar -> plink export");
    prefix
}

/// Read a triplet back through the production PLINK reader and return, per
/// variant, the (het, hom-alt, missing) sample indices it decodes.
fn read_back_calls(prefix: &str) -> (Vec<String>, Vec<(Vec<u32>, Vec<u32>, Vec<u32>)>) {
    use empiroar_genotype_io::parquet_utils::{GenotypeBatchSource, PlinkGenotypeSource};

    let source = PlinkGenotypeSource::new(
        std::path::Path::new(&format!("{prefix}.bed")),
        std::path::Path::new(&format!("{prefix}.bim")),
        std::path::Path::new(&format!("{prefix}.fam")),
    )
    .expect("re-open the exported triplet");

    let chroms = source.get_chromosomes();
    assert_eq!(
        chroms.len(),
        1,
        "fixture is single-chromosome, got {chroms:?}"
    );
    let count = source.get_variants_per_chrom(&chroms[0]);
    let batch = source
        .next_batch(&chroms[0], 0, count)
        .expect("read the exported variants back");

    let calls = batch
        .rows
        .iter()
        .map(|row| {
            let g = row.genotype();
            (
                g.hets.to_vec(),
                g.encoded_homs.to_vec(),
                g.missings.to_vec(),
            )
        })
        .collect();
    (source.get_sample_ids(), calls)
}

#[test]
fn plink_export_filter_samples_subsets_the_fam_and_the_packed_bed() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_all_call_classes_dataset(tmp.path());

    let filter_file = tmp.path().join("keep.txt");
    // Whole-line comments and blank lines are skipped. A trailing comment is
    // column 2, not stripped text: `S1  # skip` is the id `#`, so S1 is absent
    // from the cohort. S4 stays on its own line.
    fs::write(
        &filter_file,
        "# keep the last four\nS2\nS3\n\nS4\nS1  # skip\nS5\n",
    )
    .expect("write filter-samples file");

    let filtered = export_plink(
        tmp.path(),
        &input,
        "filtered",
        Some(filter_file.to_str().unwrap()),
    );

    // 1. The `.fam` is the subset, in dataset order.
    let fam = fs::read_to_string(format!("{filtered}.fam")).expect("read fam");
    let fam_ids: Vec<&str> = fam
        .lines()
        .map(|l| l.split('\t').nth(1).expect("fam has an IID column"))
        .collect();
    assert_eq!(
        fam_ids,
        vec!["S2", "S3", "S4", "S5"],
        "FAM must list exactly the filtered cohort, in dataset order; S1  # skip must not add S1"
    );
    assert!(
        !fam_ids.contains(&"S1"),
        "a trailing comment is column 2, so S1  # skip does not select S1"
    );

    // 2. The `.bed` is packed to the subset's width, not the source cohort's.
    // 3 magic bytes + ceil(4/4) = 4; the unfiltered export needs ceil(6/4) = 2.
    let bed_len = fs::metadata(format!("{filtered}.bed"))
        .expect("stat bed")
        .len();
    assert_eq!(
        bed_len, 4,
        "BED must be packed for 4 samples (1 byte/variant), not 6 (2 bytes/variant)"
    );

    // 3. Every kept sample's call survives at its new index, all four classes.
    let (read_ids, calls) = read_back_calls(&filtered);
    assert_eq!(read_ids, vec!["S2", "S3", "S4", "S5"]);
    assert_eq!(calls.len(), 1, "one variant");
    let (hets, hom_alts, missings) = &calls[0];
    assert_eq!(hets, &vec![0], "S2 was het and is now sample 0");
    assert_eq!(hom_alts, &vec![1], "S3 was hom-alt and is now sample 1");
    assert_eq!(missings, &vec![2], "S4 was missing and is now sample 2");
    // S5 is hom-ref: absent from all three bitmaps, which is the fourth class.
}

#[test]
fn a_filtered_plink_export_agrees_with_the_full_export_on_the_samples_it_keeps() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_all_call_classes_dataset(tmp.path());

    let filter_file = tmp.path().join("keep.txt");
    fs::write(&filter_file, "S2\nS3\nS4\nS5\n").expect("write filter-samples file");

    let full = export_plink(tmp.path(), &input, "full", None);
    let filtered = export_plink(
        tmp.path(),
        &input,
        "subset",
        Some(filter_file.to_str().unwrap()),
    );

    let (full_ids, full_calls) = read_back_calls(&full);
    let (subset_ids, subset_calls) = read_back_calls(&filtered);

    assert_eq!(full_ids.len(), 6, "the unfiltered export keeps everyone");
    let kept: Vec<u32> = subset_ids
        .iter()
        .map(|id| {
            full_ids
                .iter()
                .position(|f| f == id)
                .expect("every kept sample exists in the full export") as u32
        })
        .collect();
    assert_eq!(kept, vec![2, 3, 4, 5]);

    // The oracle: restrict the full export to the kept source indices, in kept
    // order, and it must reproduce the subset export exactly. This compares
    // hets and missings as well as homozygotes, so an orientation flip
    // introduced by the subset path cannot hide behind symmetric hom classes.
    let restrict = |bitmap: &[u32]| -> Vec<u32> {
        kept.iter()
            .enumerate()
            .filter(|(_, source_idx)| bitmap.contains(source_idx))
            .map(|(new_idx, _)| new_idx as u32)
            .collect()
    };

    assert_eq!(full_calls.len(), subset_calls.len());
    for (variant, (full_variant, subset_variant)) in
        full_calls.iter().zip(subset_calls.iter()).enumerate()
    {
        assert_eq!(
            (
                restrict(&full_variant.0),
                restrict(&full_variant.1),
                restrict(&full_variant.2)
            ),
            subset_variant.clone(),
            "variant {variant}: subset export disagrees with the restricted full export"
        );
    }

    let full_bim = fs::read_to_string(format!("{full}.bim")).expect("read full bim");
    let subset_bim = fs::read_to_string(format!("{filtered}.bim")).expect("read subset bim");
    assert_eq!(
        full_bim, subset_bim,
        "a sample filter must not change variant records or allele coding"
    );
}

#[test]
fn plink_export_refuses_a_filter_that_keeps_no_samples() {
    let tmp = tempfile::tempdir().unwrap();
    let input = build_all_call_classes_dataset(tmp.path());

    let filter_file = tmp.path().join("nobody.txt");
    fs::write(&filter_file, "NOT_IN_THIS_DATASET\n").expect("write filter-samples file");

    let prefix = tmp.path().join("empty").to_str().unwrap().to_string();
    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.to = OutputFormat::Plink;
    args.from = InputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(input);
    args.output = prefix;
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;
    args.filter_samples = Some(filter_file.to_str().unwrap().to_string());
    let config = convert_config_from_args(args, &budget(1)).expect("config");

    let err = execute_roar_to_plink_export(config)
        .expect_err("an export with no samples must be refused, not written");
    assert!(
        err.to_string().contains("No samples remain"),
        "message should name the cause, got: {err}"
    );
}

#[test]
fn qc_thresholds_are_computed_over_exactly_the_samples_the_export_writes() {
    let tmp = tempfile::tempdir().unwrap();
    let roar_dir = tmp.path().join("qc_scope.roar");
    let sample_ids: Vec<String> = (0..6).map(|i| format!("S{i}")).collect();
    let genotypes = vec![
        // Its only carrier is S0, which the filter drops: MAC over the exported
        // cohort is 0, so `--min-mac 1` must reject it.
        make_genotype("chr1:100:A:G", &[0], &[], &[]),
        // Its carrier S2 is exported: MAC 1, so it survives.
        make_genotype("chr1:200:C:T", &[2], &[], &[]),
    ];
    let n = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("qc scope test")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .expect("build qc-scope roar dataset");
    assert_eq!(n, 2);
    let input = roar_dir.to_str().unwrap().to_string();

    let filter_file = tmp.path().join("keep.txt");
    fs::write(&filter_file, "S2\nS3\nS4\nS5\n").expect("write filter-samples file");

    let prefix = tmp.path().join("qc_scope").to_str().unwrap().to_string();
    let mut args = ConvertArgs::for_plink_bed_triplet("placeholder", "b", "i", "f");
    args.to = OutputFormat::Plink;
    args.from = InputFormat::Roar;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(input);
    args.output = prefix.clone();
    args.optimize_layout = false;
    args.working_dir = tmp.path().to_str().unwrap().to_string();
    args.write_mode = WriteMode::Overwrite;
    args.filter_samples = Some(filter_file.to_str().unwrap().to_string());
    args.variant_qc.min_mac = Some(1);
    let config = convert_config_from_args(args, &budget(1)).expect("config");
    execute_roar_to_plink_export(config).expect("roar -> plink export");

    // The ordering this pins: `ConvertVariantFilter` holds its `SampleSet` in
    // the dataset's ORIGINAL index space, so the export must apply QC before
    // renumbering. Renumber first and the set would name the wrong samples,
    // and this pair of variants would come out the other way round.
    let bim = fs::read_to_string(format!("{prefix}.bim")).expect("read bim");
    assert!(
        !bim.contains("\t100\t"),
        "chr1:100's only carrier was filtered out, so MAC=0 must reject it; bim: {bim:?}"
    );
    assert!(
        bim.contains("\t200\t"),
        "chr1:200's carrier is in the exported cohort, so MAC=1 must keep it; bim: {bim:?}"
    );
    assert_eq!(bim.lines().count(), 1);
}
