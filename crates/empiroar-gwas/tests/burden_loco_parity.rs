//! Gene-burden GWAS with LOCO offsets against the plain-variant run.
//!
//! A burden id (`gene:...`) carries no chromosome, so every LOCO and
//! work-manifest key must come from the block's decoded identity. Each
//! burden here has one member variant, so the burden dataset holds the
//! same genotypes on the same chromosome and position as the variant
//! dataset. With per-chromosome offsets that differ, a burden row matches
//! its member's row only when the burden was scored with its own
//! chromosome's offsets; each case also checks that swapping the two
//! chromosomes' offsets moves the variant rows. The runner refuses a block
//! row without a decoded identity, so a passing burden run also shows every
//! burden id was in the identity map rather than parsed to `"unknown"`.
//!
//! A legacy variant dataset whose ids and stored `chrom` column spell
//! chromosomes without the `chr` prefix (`1:100001:A:T`) decodes to `1`,
//! while its partitions and the LOCO offsets are keyed `chr1`. Its rows must
//! match the canonical-id dataset's, keep the stored `1` in the chromosome
//! column, and so match what the id-parsing keys produced before.

use std::collections::BTreeMap;
use std::fs;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use arrow::array::{ArrayRef, Float64Array, ListArray, StringArray};
use arrow::buffer::OffsetBuffer;
use arrow::datatypes::{DataType, Field, Schema};
use arrow::record_batch::RecordBatch;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_gwas::binary_correction::BinaryCorrection;
use empiroar_gwas::run::{execute_gwas_analysis, GwasConfig};
use empiroar_gwas::{AssociationResult, PhenotypePlan, RegressionType};
use empiroar_storage::partition_encoding::build_partition_segment;
use empiroar_storage::WriteMode;
use polars::prelude::{df, ParquetWriter};
use tempfile::TempDir;

#[allow(dead_code)]
#[path = "support/gwas_budget_fixture.rs"]
mod fixture;

const N_SAMPLES: usize = 60;
const PHENOTYPE: &str = "trait";
const SAMPLE_SET: &str = "cohort";
const POSITION: u32 = 100_001;
/// Chromosome, member variant id, burden gene. One single-member burden each.
const ENTITIES: [(&str, &str, &str); 2] = [
    ("chr1", "chr1:100001:A:T", "GENE1"),
    ("chr2", "chr2:100001:A:T", "GENE2"),
];

/// [`ENTITIES`]' member variants as a legacy dataset spells them.
const LEGACY_IDS: [(&str, &str); 2] = [("1", "1:100001:A:T"), ("2", "2:100001:A:T")];

fn burden_id(gene: &str) -> String {
    format!("gene:{gene}:MASK:TX:0.01")
}

struct Cohort {
    sample_ids: Vec<String>,
    /// One dosage and one offset series per entry of [`ENTITIES`].
    dosage: Vec<Vec<u8>>,
    offset: Vec<Vec<f64>>,
    quantitative: Vec<f64>,
    binary: Vec<i32>,
}

fn cohort() -> Cohort {
    let mut cohort = Cohort {
        sample_ids: Vec::with_capacity(N_SAMPLES),
        dosage: vec![Vec::with_capacity(N_SAMPLES); ENTITIES.len()],
        offset: vec![Vec::with_capacity(N_SAMPLES); ENTITIES.len()],
        quantitative: Vec::with_capacity(N_SAMPLES),
        binary: Vec::with_capacity(N_SAMPLES),
    };
    for i in 0..N_SAMPLES {
        let g1 = (i % 3) as u8;
        let g2 = ((i / 2) % 3) as u8;
        let noise = ((i * 17) % 11) as f64 * 0.05 - 0.2;
        cohort.sample_ids.push(format!("s{i:02}"));
        cohort.dosage[0].push(g1);
        cohort.dosage[1].push(g2);
        cohort
            .quantitative
            .push(1.2 * f64::from(g1) + 0.7 * f64::from(g2) + noise);
        cohort.binary.push(i32::from((i % 5) < 2));
        cohort.offset[0].push(0.8 * f64::from(g1) + ((i * 3) % 7) as f64 * 0.11 - 0.3);
        cohort.offset[1].push(-0.5 * f64::from(g2) + ((i * 5) % 9) as f64 * 0.13 - 0.25);
    }
    cohort
}

fn genotype(variant_id: &str, dosage: &[u8]) -> ETXRoaringGenotype {
    let mut genotype = ETXRoaringGenotype::new(variant_id.to_string());
    for (i, &g) in dosage.iter().enumerate() {
        match g {
            0 => {}
            1 => {
                genotype.hets.add(i as u32);
            }
            2 => {
                genotype.encoded_homs.add(i as u32);
            }
            other => panic!("dosage {other} is not 0, 1, or 2"),
        }
    }
    genotype
}

fn write_variant_roar(dir: &Path, cohort: &Cohort) -> PathBuf {
    write_roar(
        &dir.join("variants.roar"),
        cohort,
        ENTITIES.map(|(_, variant_id, _)| variant_id),
    )
}

/// One variant per entry of [`ENTITIES`], in order.
fn write_roar(roar: &Path, cohort: &Cohort, variant_ids: [&str; 2]) -> PathBuf {
    let genotypes: Vec<_> = variant_ids
        .iter()
        .zip(&cohort.dosage)
        .map(|(variant_id, dosage)| genotype(variant_id, dosage))
        .collect();
    ParquetGenotypeRepository::build_dataset(&genotypes, cohort.sample_ids.clone())
        .output_path(roar.to_str().expect("utf8"))
        .description("burden LOCO parity variants")
        .rows_per_batch(1)
        .batches_per_file(1)
        .threads(1)
        .build()
        .expect("write variant roar");
    roar.to_path_buf()
}

/// Burden definitions with one member each, aggregated by the production
/// burden writer into a gene-burden roar dataset.
fn write_burden_roar(dir: &Path, variants: &Path) -> PathBuf {
    let definitions = dir.join("burdens.parquet");
    let item = Arc::new(Field::new("item", DataType::Utf8, false));
    let schema = Arc::new(Schema::new(vec![
        Field::new("gene", DataType::Utf8, false),
        Field::new("burden_id", DataType::Utf8, false),
        Field::new("transcript_id", DataType::Utf8, false),
        Field::new("freq", DataType::Float64, false),
        Field::new("burden_positions_list", DataType::List(item.clone()), false),
    ]));
    let offsets: Vec<i32> = (0..=ENTITIES.len() as i32).collect();
    let members = ListArray::try_new(
        item,
        OffsetBuffer::new(offsets.into()),
        Arc::new(StringArray::from_iter_values(
            ENTITIES.iter().map(|(_, variant_id, _)| *variant_id),
        )),
        None,
    )
    .expect("members");
    let columns: Vec<ArrayRef> = vec![
        Arc::new(StringArray::from_iter_values(
            ENTITIES.iter().map(|(_, _, gene)| *gene),
        )),
        Arc::new(StringArray::from(vec!["MASK"; ENTITIES.len()])),
        Arc::new(StringArray::from(vec!["TX"; ENTITIES.len()])),
        Arc::new(Float64Array::from(vec![0.01; ENTITIES.len()])),
        Arc::new(members),
    ];
    let batch = RecordBatch::try_new(schema.clone(), columns).expect("definitions");
    let file = fs::File::create(&definitions).expect("definitions file");
    let mut writer = parquet::arrow::ArrowWriter::try_new(file, schema, None).expect("writer");
    writer.write(&batch).expect("write definitions");
    writer.close().expect("close definitions");

    let roar = dir.join("burdens.roar");
    empiroar_genotype_io::agg_burdens::process_gene_burdens(
        variants.to_str().expect("utf8"),
        definitions.to_str().expect("utf8"),
        roar.to_str().expect("utf8"),
        5000,
        WriteMode::Overwrite,
    )
    .expect("burden aggregation");
    roar
}

fn write_phenotype(dir: &Path, cohort: &Cohort, quantitative: bool) -> PathBuf {
    let path = dir.join("pheno.parquet");
    let mut frame = if quantitative {
        df! {
            "person_id" => cohort.sample_ids.clone(),
            PHENOTYPE => cohort.quantitative.clone(),
        }
    } else {
        df! {
            "person_id" => cohort.sample_ids.clone(),
            PHENOTYPE => cohort.binary.clone(),
        }
    }
    .expect("phenotype frame");
    let file = fs::File::create(&path).expect("create phenotype parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write phenotype parquet");
    path
}

/// `<root>/sample_set_id=<ID>/chrom=<CHR>/phenotype_id=<PHE>/offsets.parquet`,
/// one offset series per entry of [`ENTITIES`].
fn write_loco_root(root: &Path, sample_set: &str, sample_ids: &[String], offsets: [&[f64]; 2]) {
    for ((chrom, _, _), offsets) in ENTITIES.iter().zip(offsets) {
        let part = root
            .join(build_partition_segment("sample_set_id", sample_set).expect("sample set"))
            .join(build_partition_segment("chrom", chrom).expect("chrom"))
            .join(build_partition_segment("phenotype_id", PHENOTYPE).expect("phenotype"));
        fs::create_dir_all(&part).expect("offset partition");
        let mut frame = df! {
            "sample_id" => sample_ids.to_vec(),
            "loco_offset" => offsets.to_vec(),
        }
        .expect("offset frame");
        let file = fs::File::create(part.join("offsets.parquet")).expect("offset parquet");
        ParquetWriter::new(file)
            .finish(&mut frame)
            .expect("write offset parquet");
    }
}

fn gwas_config(
    genetic: &Path,
    pheno: &Path,
    loco: &Path,
    work: &Path,
    trait_type: &str,
    sample_ids: &[String],
) -> GwasConfig {
    fs::create_dir_all(work).expect("work dir");
    let sample_set = work.join("cohort.txt");
    fs::write(&sample_set, sample_ids.join("\n") + "\n").expect("sample set");
    let mut config = fixture::minimal_gwas_config(work.join("out").to_str().expect("utf8"));
    config.genetic_data_path = genetic.to_str().expect("utf8").to_string();
    config.phenotype_data_path = pheno.to_str().expect("utf8").to_string();
    config.working_dir = work.join("staging").to_str().expect("utf8").to_string();
    config.phenotype_plan = PhenotypePlan::from_requested(Some(vec![PHENOTYPE.to_string()]));
    config.trait_type = Some(trait_type.to_string());
    config.cli_sample_sets = vec![format!(
        "{SAMPLE_SET}={}",
        sample_set.to_str().expect("utf8")
    )];
    config.loco_root_config = empiroar_gwas::loco_offset_repo::LocoRootConfig::default()
        .with_global_default(loco.to_str().expect("utf8").to_string());
    config.block_size = 8;
    config.min_cell_count_threshold = 1;
    config.consistent_test_type_trigger_mcc = 1;
    config.min_effective_mac_filter = Some(0);
    config.firth_threshold = 0.0;
    config.binary_correction = BinaryCorrection::None;
    config.return_results_in_memory = true;
    config
}

fn run_gwas(config: GwasConfig, label: &str) -> Vec<AssociationResult> {
    execute_gwas_analysis(config)
        .unwrap_or_else(|err| panic!("{label} gwas failed: {err}"))
        .unwrap_or_else(|| panic!("{label} in-memory capture returned None"))
}

/// The statistics a burden row must share with its member's row.
#[derive(Debug, Clone, PartialEq)]
struct Stats {
    position: u32,
    regression_type: RegressionType,
    p_value: f64,
    beta: Option<f32>,
    standard_error: Option<f32>,
    score_statistic: Option<f64>,
    chi_square: Option<f64>,
    error_kind: Option<String>,
}

/// Rows keyed by chromosome. Exactly one `entity_id` row per chromosome.
fn by_chromosome(
    rows: &[AssociationResult],
    entity_id: impl Fn(&str) -> String,
    label: &str,
) -> BTreeMap<String, Stats> {
    let mut map = BTreeMap::new();
    for row in rows {
        let chromosome = row.chromosome.to_string();
        assert_eq!(
            row.variant_phenotype_pair.variant_id,
            entity_id(&chromosome),
            "{label}: row id on {chromosome}"
        );
        let stats = Stats {
            position: row.position,
            regression_type: row.regression_type.clone(),
            p_value: row.p_value,
            beta: row.beta,
            standard_error: row.standard_error,
            score_statistic: row.score_statistic,
            chi_square: row.chi_square,
            error_kind: row.error_kind.map(|kind| format!("{kind:?}")),
        };
        assert!(
            map.insert(chromosome.clone(), stats).is_none(),
            "{label}: duplicate row on {chromosome}"
        );
    }
    map
}

fn assert_burden_matches_variants(
    trait_type: &str,
    regression_type: RegressionType,
    configure: impl Fn(&mut GwasConfig),
) {
    let cohort = cohort();
    let temp = TempDir::new().expect("temp");
    let variants = write_variant_roar(temp.path(), &cohort);
    let burdens = write_burden_roar(temp.path(), &variants);
    let pheno = write_phenotype(temp.path(), &cohort, trait_type == "quantitative");
    let loco = temp.path().join("loco");
    write_loco_root(
        &loco,
        SAMPLE_SET,
        &cohort.sample_ids,
        [&cohort.offset[0], &cohort.offset[1]],
    );
    let swapped_loco = temp.path().join("loco_swapped");
    write_loco_root(
        &swapped_loco,
        SAMPLE_SET,
        &cohort.sample_ids,
        [&cohort.offset[1], &cohort.offset[0]],
    );

    let run = |genetic: &Path, loco: &Path, label: &str| {
        let work = temp.path().join(label);
        let mut config = gwas_config(genetic, &pheno, loco, &work, trait_type, &cohort.sample_ids);
        configure(&mut config);
        run_gwas(config, label)
    };
    let variant_rows = run(&variants, &loco, "variants");
    let burden_rows = run(&burdens, &loco, "burdens");
    let swapped_rows = run(&variants, &swapped_loco, "swapped");

    let member_of = |chrom: &str| {
        ENTITIES
            .iter()
            .find(|(c, _, _)| *c == chrom)
            .unwrap_or_else(|| panic!("unexpected chromosome {chrom}"))
    };
    let expected = by_chromosome(
        &variant_rows,
        |chrom| member_of(chrom).1.to_string(),
        "variants",
    );
    let got = by_chromosome(
        &burden_rows,
        |chrom| burden_id(member_of(chrom).2),
        "burdens",
    );
    let swapped = by_chromosome(
        &swapped_rows,
        |chrom| member_of(chrom).1.to_string(),
        "swapped",
    );

    assert_eq!(
        expected.len(),
        ENTITIES.len(),
        "{trait_type}: variant run must emit one row per chromosome: {expected:?}"
    );
    for (chrom, stats) in &expected {
        assert_eq!(stats.position, POSITION);
        assert_eq!(stats.regression_type, regression_type);
        assert_eq!(stats.error_kind, None, "{trait_type}: variant row errored");
        let other = &swapped[chrom];
        assert_eq!(other.error_kind, None, "{trait_type}: swapped row errored");
        assert_ne!(
            (other.beta, other.p_value),
            (stats.beta, stats.p_value),
            "{trait_type}: {chrom} must depend on its own LOCO offsets"
        );
    }
    assert_eq!(
        got, expected,
        "{trait_type}: burden rows must match their member variant rows"
    );
}

#[test]
fn quantitative_burden_with_loco_matches_member_variants() {
    assert_burden_matches_variants("quantitative", RegressionType::LinearRegression, |_| {});
}

#[test]
fn binary_burden_with_loco_matches_member_variants() {
    assert_burden_matches_variants("binary", RegressionType::ScoreTest, |_| {});
}

fn force_firth(config: &mut GwasConfig) {
    config.binary_correction = BinaryCorrection::Firth;
    config.firth_threshold = 1.0;
    config.fet_max_mac = 0;
}

/// Every pair refits with Firth, whose offsets are keyed by chromosome on
/// their own path. Both entities have MAC 60, above the default sparse
/// threshold of 50, so this fits the dense path.
#[test]
fn firth_burden_with_loco_matches_member_variants() {
    assert_burden_matches_variants("binary", RegressionType::FirthRegression, force_firth);
}

/// A sparse threshold above MAC 60 routes every pair to the sparse-carrier
/// fit, whose Firth-null moments are cached per chromosome.
#[test]
fn sparse_firth_burden_with_loco_matches_member_variants() {
    assert_burden_matches_variants("binary", RegressionType::FirthRegression, |config| {
        force_firth(config);
        config.firth_sparse_mac_threshold = 1000;
    });
}

fn assert_legacy_ids_match_canonical(
    trait_type: &str,
    regression_type: RegressionType,
    configure: impl Fn(&mut GwasConfig),
) {
    let cohort = cohort();
    let temp = TempDir::new().expect("temp");
    let canonical = write_variant_roar(temp.path(), &cohort);
    let legacy = write_roar(
        &temp.path().join("legacy.roar"),
        &cohort,
        LEGACY_IDS.map(|(_, variant_id)| variant_id),
    );
    let pheno = write_phenotype(temp.path(), &cohort, trait_type == "quantitative");
    let loco = temp.path().join("loco");
    write_loco_root(
        &loco,
        SAMPLE_SET,
        &cohort.sample_ids,
        [&cohort.offset[0], &cohort.offset[1]],
    );

    let run = |genetic: &Path, label: &str| {
        let work = temp.path().join(label);
        let mut config = gwas_config(
            genetic,
            &pheno,
            &loco,
            &work,
            trait_type,
            &cohort.sample_ids,
        );
        configure(&mut config);
        run_gwas(config, label)
    };
    let expected = by_chromosome(
        &run(&canonical, "canonical"),
        |chrom| {
            let (_, variant_id, _) = ENTITIES.iter().find(|(c, _, _)| *c == chrom).expect("chr");
            variant_id.to_string()
        },
        "canonical",
    );
    let got = by_chromosome(
        &run(&legacy, "legacy"),
        |chrom| {
            let (_, variant_id) = LEGACY_IDS.iter().find(|(c, _)| *c == chrom).expect("chr");
            variant_id.to_string()
        },
        "legacy",
    );

    for ((chrom, _, _), (legacy_chrom, _)) in ENTITIES.iter().zip(LEGACY_IDS) {
        let stats = &expected[*chrom];
        assert_eq!(stats.regression_type, regression_type);
        assert_eq!(
            stats.error_kind, None,
            "{trait_type}: canonical row errored"
        );
        assert_eq!(
            got.get(legacy_chrom),
            Some(stats),
            "{trait_type}: legacy {legacy_chrom} row must match canonical {chrom}: {got:?}"
        );
    }
}

#[test]
fn quantitative_legacy_chromosome_ids_with_loco_match_canonical() {
    assert_legacy_ids_match_canonical("quantitative", RegressionType::LinearRegression, |_| {});
}

#[test]
fn binary_legacy_chromosome_ids_with_loco_match_canonical() {
    assert_legacy_ids_match_canonical("binary", RegressionType::ScoreTest, |_| {});
}

#[test]
fn firth_legacy_chromosome_ids_with_loco_match_canonical() {
    assert_legacy_ids_match_canonical("binary", RegressionType::FirthRegression, force_firth);
}

#[test]
fn sparse_firth_legacy_chromosome_ids_with_loco_match_canonical() {
    assert_legacy_ids_match_canonical("binary", RegressionType::FirthRegression, |config| {
        force_firth(config);
        config.firth_sparse_mac_threshold = 1000;
    });
}

/// Rows read back from a written GWAS output: every column as text, plus the
/// Hive partition values from the path. Keyed by (sample set, phenotype,
/// variant).
fn read_written_rows(root: &Path) -> BTreeMap<(String, String, String), BTreeMap<String, String>> {
    use arrow::util::display::array_value_to_string;
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let mut rows = BTreeMap::new();
    let mut pending = vec![root.to_path_buf()];
    while let Some(dir) = pending.pop() {
        for entry in fs::read_dir(&dir).expect("read output dir") {
            let path = entry.expect("dir entry").path();
            if path.is_dir() {
                pending.push(path);
                continue;
            }
            if path.extension().is_none_or(|ext| ext != "parquet") {
                continue;
            }
            let partitions: Vec<(String, String)> = path
                .strip_prefix(root)
                .expect("under root")
                .components()
                .filter_map(|c| c.as_os_str().to_str()?.split_once('='))
                .map(|(k, v)| (k.to_string(), v.to_string()))
                .collect();
            let file = fs::File::open(&path).expect("open result parquet");
            let reader = ParquetRecordBatchReaderBuilder::try_new(file)
                .expect("parquet reader")
                .build()
                .expect("batches");
            for batch in reader {
                let batch = batch.expect("batch");
                for row in 0..batch.num_rows() {
                    let mut values: BTreeMap<String, String> = partitions.iter().cloned().collect();
                    for (field, column) in batch.schema().fields().iter().zip(batch.columns()) {
                        let value = array_value_to_string(column, row).expect("display value");
                        values.insert(field.name().clone(), value);
                    }
                    let key = (
                        values["sample_set_id"].clone(),
                        values["phenotype_id"].clone(),
                        values["genetic_entity_id"].clone(),
                    );
                    assert!(rows.insert(key, values).is_none(), "duplicate written row");
                }
            }
        }
    }
    rows
}

/// Cross-ancestry consistent test types: set `a`'s score rows clear
/// `consistent_test_type_p_threshold`, so set `b`'s rows are reprocessed
/// with Firth through `BlockIndex`'s key chromosomes, `firth_readiness` and
/// `reprocess_variant_with_firth_within`. That pass runs only when results
/// are written, so this reads them back from disk.
#[test]
fn cross_ancestry_firth_legacy_chromosome_ids_match_canonical() {
    const SETS: [(&str, std::ops::Range<usize>); 2] = [("a", 0..30), ("b", 30..60)];
    let mut cohort = cohort();
    for i in SETS[0].1.clone() {
        cohort.binary[i] = i32::from(cohort.dosage[0][i] + cohort.dosage[1][i] >= 2);
    }
    let temp = TempDir::new().expect("temp");
    let canonical = write_variant_roar(temp.path(), &cohort);
    let legacy = write_roar(
        &temp.path().join("legacy.roar"),
        &cohort,
        LEGACY_IDS.map(|(_, variant_id)| variant_id),
    );
    let pheno = write_phenotype(temp.path(), &cohort, false);
    let loco = temp.path().join("loco");
    for (set, _) in &SETS {
        write_loco_root(
            &loco,
            set,
            &cohort.sample_ids,
            [&cohort.offset[0], &cohort.offset[1]],
        );
    }

    let run = |genetic: &Path, label: &str| {
        let work = temp.path().join(label);
        let mut config = gwas_config(genetic, &pheno, &loco, &work, "binary", &cohort.sample_ids);
        config.cli_sample_sets = SETS
            .iter()
            .map(|(set, members)| {
                let path = work.join(format!("{set}.txt"));
                let ids: Vec<&str> = members
                    .clone()
                    .map(|i| cohort.sample_ids[i].as_str())
                    .collect();
                fs::write(&path, ids.join("\n") + "\n").expect("sample set file");
                format!("{set}={}", path.display())
            })
            .collect();
        config.binary_correction = BinaryCorrection::Firth;
        config.firth_threshold = 1e-12;
        config.fet_max_mac = 0;
        config.consistent_test_type_across_sample_sets = true;
        config.consistent_test_type_p_threshold = 0.05;
        config.consistent_test_type_mcc_threshold = 1;
        config.consistent_test_type_mac_threshold = 1;
        config.return_results_in_memory = false;
        execute_gwas_analysis(config).unwrap_or_else(|err| panic!("{label} gwas failed: {err}"));
        read_written_rows(&work.join("out"))
    };
    let expected = run(&canonical, "canonical");
    let got = run(&legacy, "legacy");

    assert_eq!(expected.len(), 4, "two sets x two variants: {expected:#?}");
    for ((chrom, canonical_id, _), (legacy_chrom, legacy_id)) in ENTITIES.iter().zip(LEGACY_IDS) {
        for (set, _) in &SETS {
            let want = &expected[&(
                set.to_string(),
                PHENOTYPE.to_string(),
                canonical_id.to_string(),
            )];
            let have = &got[&(
                set.to_string(),
                PHENOTYPE.to_string(),
                legacy_id.to_string(),
            )];
            let regression = if *set == "b" {
                "FirthRegression"
            } else {
                "ScoreTest"
            };
            assert_eq!(
                want["regression_type"], regression,
                "{set} {chrom}: {want:#?}"
            );
            let forced = if *set == "b" { "true" } else { "" };
            assert_eq!(want["forced_firth"], forced, "{set} {chrom}: {want:#?}");
            assert_eq!(want["error_kind"], "", "{set} {chrom}: {want:#?}");
            assert_eq!(want["chrom"], *chrom);
            assert_eq!(
                have["chrom"], legacy_chrom,
                "{set}: rows keep the stored spelling"
            );
            let differing: Vec<&String> = want
                .keys()
                .filter(|column| !["chrom", "genetic_entity_id"].contains(&column.as_str()))
                .filter(|column| want[*column] != have[*column])
                .collect();
            assert!(
                differing.is_empty(),
                "{set} {chrom} differs in {differing:?}: {want:#?} vs {have:#?}"
            );
        }
    }
}
