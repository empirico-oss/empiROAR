//! `--from vcf` hard calls through the real convert pipeline.
//!
//! The goldens pin the part-file bytes the three migrated rules write. Their
//! digests were captured before `--hard-calls` reached this format, on the
//! decoder's per-record field fallback with its fixed thresholds: `GT` as
//! written, `DS` against the 0.5/1.5 band, and `GP` by argmax above 0.9. The
//! rules that replace them must write the same bytes.

use std::path::Path;

use empiroar_convert::run::{ConvertConfig, ConvertInputFormat, ConvertOutputFormat};
use empiroar_convert::run_convert;
use empiroar_convert::vcf_ingest::VcfIngestSettings;
use empiroar_core::hard_call_rule::HardCallChoice;
use empiroar_genotype_io::genotype_parquet_write::GenotypeColumnCompression;
use empiroar_genotype_io::sidecar::fnv1a64;
use empiroar_storage::WriteMode;
use empiroar_vcf::SidecarPolicy;
use tempfile::TempDir;

const SAMPLES: [&str; 8] = ["s0", "s1", "s2", "s3", "s4", "s5", "s6", "s7"];

const GT_HEADER: &str = "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n";
const DS_HEADER: &str = "##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"ALT dosage\">\n";
const GP_HEADER: &str =
    "##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype posteriors\">\n";

/// Every diploid state, phase, a half-call, a split site and haploid calls.
const GT_BODY: &str = "\
chr1\t100\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\t1/1\t./.\t0|1\t1|0\t./1\t1/1
chr1\t200\t.\tC\tT,G\t.\t.\t.\tGT\t0/1\t0/2\t1/2\t2/2\t0/0\t./.\t1/1\t0/1
chr1\t300\t.\tG\tA\t.\t.\t.\tGT\t1\t0\t0/1\t1/1\t0/0\t0/1\t./.\t1/1
chr2\t150\t.\tT\tC\t.\t.\t.\tGT\t0/0\t0/0\t0/1\t1/1\t1/1\t0/1\t0/0\t./.
";

/// Both band edges, values just past them, out-of-range values, a split site
/// reading its own component, and absent values.
const DS_BODY: &str = "\
chr1\t100\t.\tA\tG\t.\t.\t.\tDS\t0.0\t0.49\t0.5\t1.0\t1.5\t1.51\t2.0\t2.5
chr1\t200\t.\tC\tT,G\t.\t.\t.\tDS\t0.1,1.9\t1.9,0.1\t0.5,1.5\t.,1.0\t1.0,.\t0.0,0.0\t2.0,0.0\t-1.0,3.0
chr1\t300\t.\tG\tA\t.\t.\t.\tDS\t.\t0.2\t1.8\t0.6\t1.4\t0.0\t2.0\t0.51
chr2\t150\t.\tT\tC\t.\t.\t.\tDS\t1.49\t0.0\t0.501\t1.499\t1.0\t2.0\t0.3\t1.7
";

/// The floor and just below it, a flat posterior, an absent vector, a split
/// site's `Number=G` layout with a winner on the other ALT, and haploid vectors.
const GP_BODY: &str = "\
chr1\t100\t.\tA\tG\t.\t.\t.\tGP\t0.95,0.04,0.01\t0.02,0.95,0.03\t0.01,0.04,0.95\t0.34,0.33,0.33\t0.90,0.05,0.05\t0.89,0.06,0.05\t.,.,.\t0.0,1.0,0.0
chr1\t200\t.\tC\tT,G\t.\t.\t.\tGP\t0,0,0,0,0,1\t0,0.95,0,0.05,0,0\t0,0,0.95,0,0.05,0\t0.95,0,0,0.05,0,0\t0,0,0,0.95,0.05,0\t0,0,0,0,0.95,0.05\t0.5,0.5,0,0,0,0\t.,.,.,.,.,.
chr1\t300\t.\tG\tA\t.\t.\t.\tGP\t0.95,0.05\t0.05,0.95\t0.5,0.5\t0.91,0.09\t1.0,0.0\t0.0,1.0\t0.95,0.04,0.01\t0.01,0.04,0.95
chr2\t150\t.\tT\tC\t.\t.\t.\tGP\t0.1,0.1,0.8\t0.4,0.3,0.3\t0.05,0.9,0.05\t0.95,0.03,0.02\t0.0,0.0,1.0\t0.2,0.7,0.1\t0.92,0.04,0.04\t0.03,0.03,0.94
";

fn write_vcf(dir: &Path, name: &str, format_header: &str, body: &str) -> String {
    let mut text = String::from(
        "##fileformat=VCFv4.3\n##contig=<ID=chr1,length=1000>\n##contig=<ID=chr2,length=1000>\n",
    );
    text.push_str(format_header);
    text.push_str("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT\t");
    text.push_str(&SAMPLES.join("\t"));
    text.push('\n');
    text.push_str(body);
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path.to_string_lossy().into_owned()
}

fn ingest_config(input: &str, output: &str, working: &str) -> ConvertConfig {
    ConvertConfig {
        input_path: None,
        concat_samples: Vec::new(),
        concat_outer: false,
        bed_path: None,
        bim_path: None,
        fam_path: None,
        bed_glob: None,
        from: ConvertInputFormat::Vcf,
        to: ConvertOutputFormat::Roar,
        output_path: output.to_string(),
        chromosomes: None,
        num_threads: 1,
        rows_per_batch: 2,
        batches_per_file: 2,
        genotype_compression: GenotypeColumnCompression::default(),
        description: "golden".to_string(),
        write_mode: WriteMode::ErrorIfExists,
        backup_metadata: false,
        variant_list_file: None,
        min_mac: None,
        max_mac: None,
        min_maf: None,
        max_maf: None,
        max_missingness: None,
        min_hwe_pvalue: None,
        filter_sample_set_file: None,
        exclude_sample_set_file: None,
        working_dir: working.to_string(),
        resource_profile_enabled: false,
        resource_profile_interval_seconds: 10.0,
        resource_profile_output_timeseries: None,
        layout_optimization: empiroar_convert::optimize_layout::LayoutOptimization::Disabled,
        reference_path: None,
        reference_unaligned_variants: Default::default(),
        bim_ref_allele: Default::default(),
        ref_from_id: false,
        embed_variant_qc: false,
        embed_variant_qc_hwe: false,
        hard_calls: None,
        vcf: VcfIngestSettings {
            input: Some(input.to_string()),
            sidecar: SidecarPolicy::Off,
            ..Default::default()
        },
        bgen: Default::default(),
        bgen_export: Default::default(),
        pgen: Default::default(),
        trees: Default::default(),
    }
}

fn metadata(output: &str) -> serde_json::Value {
    serde_json::from_slice(&std::fs::read(format!("{output}/metadata.json")).unwrap()).unwrap()
}

/// FNV-1a over every part file's bytes, in `file_mappings` order.
fn part_file_digest(output: &str) -> String {
    let mut bytes = Vec::new();
    for mapping in metadata(output)["file_mappings"].as_array().unwrap() {
        let path = mapping["file_path"].as_str().unwrap();
        bytes.extend(std::fs::read(Path::new(output).join(path)).unwrap());
    }
    format!("{:016x}", fnv1a64(&bytes))
}

const PROBABILITY: HardCallChoice = HardCallChoice::Probability {
    min_probability: 0.9,
};
const BAND: HardCallChoice = HardCallChoice::Dosage {
    max_dosage_distance: 0.5,
};

struct Run {
    _dir: TempDir,
    input: String,
    output: String,
    working: String,
}

impl Run {
    fn new(name: &str, format_header: &str, body: &str) -> Self {
        let dir = TempDir::new().unwrap();
        let input = write_vcf(dir.path(), &format!("{name}.vcf"), format_header, body);
        let output = dir.path().join("out.roar").to_string_lossy().into_owned();
        let working = dir.path().join("work").to_string_lossy().into_owned();
        Self {
            _dir: dir,
            input,
            output,
            working,
        }
    }

    fn config(&self, hard_calls: Option<HardCallChoice>) -> ConvertConfig {
        ConvertConfig {
            hard_calls,
            ..ingest_config(&self.input, &self.output, &self.working)
        }
    }

    fn convert(&self, hard_calls: Option<HardCallChoice>) -> Result<(), String> {
        run_convert(self.config(hard_calls)).map_err(|e| e.to_string())
    }

    fn refusal(&self, hard_calls: Option<HardCallChoice>) -> String {
        let message = self
            .convert(hard_calls)
            .expect_err("the ingest must be refused");
        assert_no_part_files(&self.output);
        message
    }

    fn report(&self) -> serde_json::Value {
        serde_json::from_slice(
            &std::fs::read(format!("{}/vcf_ingest_report.json", self.output)).unwrap(),
        )
        .unwrap()
    }
}

/// Refused before any write: no part file exists under `output`.
fn assert_no_part_files(output: &str) {
    let parquet = walk(Path::new(output))
        .into_iter()
        .filter(|path| path.extension().is_some_and(|e| e == "parquet"))
        .count();
    assert_eq!(parquet, 0, "a refusal must come before any part file");
}

fn walk(dir: &Path) -> Vec<std::path::PathBuf> {
    let Ok(entries) = std::fs::read_dir(dir) else {
        return Vec::new();
    };
    entries
        .flatten()
        .flat_map(|entry| {
            let path = entry.path();
            if path.is_dir() {
                walk(&path)
            } else {
                vec![path]
            }
        })
        .collect()
}

/// Convert `body` under `hard_calls` and return the part-file digest.
fn convert_digest(
    name: &str,
    format_header: &str,
    body: &str,
    hard_calls: HardCallChoice,
) -> String {
    let run = Run::new(name, format_header, body);
    run.convert(Some(hard_calls))
        .expect("the ingest must succeed");
    part_file_digest(&run.output)
}

#[test]
fn gt_under_file_writes_the_golden_bytes() {
    assert_eq!(
        convert_digest("gt", GT_HEADER, GT_BODY, HardCallChoice::File),
        "6873e79324ca3c8e"
    );
}

#[test]
fn diploid_ds_under_dosage_one_half_writes_the_golden_bytes() {
    assert_eq!(
        convert_digest("ds", DS_HEADER, DS_BODY, BAND),
        "a681d682cced37ab"
    );
}

#[test]
fn gp_under_probability_writes_the_golden_bytes() {
    assert_eq!(
        convert_digest("gp", GP_HEADER, GP_BODY, PROBABILITY),
        "1dcac0d3cadfcf98"
    );
}

/// The goldens tell the rules apart, so matching one is not a coincidence of
/// fixtures that every rule calls alike.
#[test]
fn the_goldens_distinguish_the_thresholds() {
    let narrower = HardCallChoice::Dosage {
        max_dosage_distance: 0.4,
    };
    assert_ne!(
        convert_digest("ds", DS_HEADER, DS_BODY, narrower),
        "a681d682cced37ab"
    );
    let lower = HardCallChoice::Probability {
        min_probability: 0.5,
    };
    assert_ne!(
        convert_digest("gp", GP_HEADER, GP_BODY, lower),
        "1dcac0d3cadfcf98"
    );
}

/// A hard-call-only header needs no choice, and the dataset and the report
/// both record the rule.
#[test]
fn gt_without_a_choice_is_file_and_records_it() {
    let run = Run::new("gt", GT_HEADER, GT_BODY);
    run.convert(None).unwrap();
    assert_eq!(part_file_digest(&run.output), "6873e79324ca3c8e");

    let recorded = serde_json::json!({"rule": "file", "field": "GT"});
    assert_eq!(metadata(&run.output)["hard_calls"], recorded);
    let report = run.report();
    assert_eq!(report["hard_calls"], recorded);
    assert_eq!(report["rows"], 5);
    for key in ["gt_rows", "ds_rows", "gp_rows"] {
        assert!(report.get(key).is_none(), "{key} was replaced by rows");
    }
}

#[test]
fn dosage_records_its_threshold_and_field() {
    let run = Run::new("ds", DS_HEADER, DS_BODY);
    run.convert(Some(HardCallChoice::Dosage {
        max_dosage_distance: 0.1,
    }))
    .unwrap();
    let recorded = serde_json::json!({"rule": "dosage", "max_dosage_distance": 0.1, "field": "DS"});
    assert_eq!(metadata(&run.output)["hard_calls"], recorded);
    assert_eq!(run.report()["hard_calls"], recorded);
}

/// No default once the header declares a dosage or a probability, and every
/// refusal names the input and lands before any part file.
#[test]
fn the_refusal_matrix() {
    let ds = Run::new("ds", DS_HEADER, DS_BODY);
    let gp = Run::new("gp", GP_HEADER, GP_BODY);
    let gt = Run::new("gt", GT_HEADER, GT_BODY);

    let cases = [
        (&ds, None, "stores genotype dosages, not hard calls"),
        (&gp, None, "stores genotype probabilities, not hard calls"),
        (
            &ds,
            Some(PROBABILITY),
            "--hard-calls probability cannot be used with",
        ),
        (
            &ds,
            Some(HardCallChoice::File),
            "its header declares no FORMAT/GT",
        ),
        (
            &gp,
            Some(HardCallChoice::File),
            "its header declares no FORMAT/GT",
        ),
        (
            &gt,
            Some(BAND),
            "its header declares neither FORMAT/DS nor FORMAT/GP",
        ),
        (&gt, Some(PROBABILITY), "its header declares no FORMAT/GP"),
    ];
    for (run, choice, fragment) in cases {
        let message = run.refusal(choice);
        assert!(message.contains(fragment), "{choice:?}: {message}");
        assert!(message.contains(&run.input), "{choice:?}: {message}");
    }
}

/// `dosage` reads the expected dosage from `GP` when the header declares no
/// `DS`, and records that field.
#[test]
fn dosage_on_a_gp_only_header_reads_gp() {
    let run = Run::new("gp", GP_HEADER, GP_BODY);
    run.convert(Some(BAND)).unwrap();
    assert_eq!(
        metadata(&run.output)["hard_calls"],
        serde_json::json!({"rule": "dosage", "max_dosage_distance": 0.5, "field": "GP"})
    );
}

/// A record lacking the rule's field is refused naming the shard and the
/// record, before any write, with a cached sidecar too.
#[test]
fn a_record_without_the_field_is_refused_before_any_write_on_a_warm_sidecar() {
    let header = format!("{GT_HEADER}{GP_HEADER}");
    let body = "\
chr1\t100\t.\tA\tG\t.\t.\t.\tGT:GP\t0/0:1,0,0\t0/1:0,1,0\t1/1:0,0,1\t0/0:1,0,0\t0/0:1,0,0\t0/0:1,0,0\t0/0:1,0,0\t0/0:1,0,0
chr2\t100\t.\tA\tG\t.\t.\t.\tGT\t0/0\t0/1\t1/1\t0/0\t0/0\t0/0\t0/0\t0/0
";
    let run = Run::new("partial", &header, body);
    let cached = |choice| ConvertConfig {
        vcf: VcfIngestSettings {
            input: Some(run.input.clone()),
            sidecar: SidecarPolicy::Auto,
            ..Default::default()
        },
        ..run.config(choice)
    };
    run_convert(cached(Some(HardCallChoice::File))).expect("every record carries GT");
    assert!(Path::new(&format!("{}.roaridx", run.input)).exists());

    std::fs::remove_dir_all(&run.output).unwrap();
    let message = run_convert(cached(Some(PROBABILITY)))
        .expect_err("record 2 carries no GP")
        .to_string();
    assert_no_part_files(&run.output);
    assert!(message.contains(&run.input), "{message}");
    assert!(message.contains("record 2"), "{message}");
    assert!(message.contains("not GP"), "{message}");
}

/// Shards resolving one rule to different fields are refused naming both.
#[test]
fn a_cohort_reading_two_fields_is_refused_naming_both_shards() {
    let dir = TempDir::new().unwrap();
    let ds = write_vcf(
        dir.path(),
        "cohort.a.vcf",
        DS_HEADER,
        "chr1\t100\t.\tA\tG\t.\t.\t.\tDS\t0\t1\t2\t0\t0\t0\t0\t0\n",
    );
    let gp = write_vcf(
        dir.path(),
        "cohort.b.vcf",
        GP_HEADER,
        "chr2\t100\t.\tA\tG\t.\t.\t.\tGP\t1,0,0\t0,1,0\t0,0,1\t1,0,0\t1,0,0\t1,0,0\t1,0,0\t1,0,0\n",
    );
    let output = dir.path().join("out.roar").to_string_lossy().into_owned();
    let working = dir.path().join("work").to_string_lossy().into_owned();
    let config = ConvertConfig {
        hard_calls: Some(BAND),
        vcf: VcfIngestSettings {
            glob: Some(
                dir.path()
                    .join("cohort.*.vcf")
                    .to_string_lossy()
                    .into_owned(),
            ),
            sidecar: SidecarPolicy::Off,
            ..Default::default()
        },
        ..ingest_config(&ds, &output, &working)
    };

    let message = run_convert(config)
        .expect_err("DS and GP in one run")
        .to_string();
    assert_no_part_files(&output);
    assert!(message.contains(&ds), "{message}");
    assert!(message.contains(&gp), "{message}");
}
