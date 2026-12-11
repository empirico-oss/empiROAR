//! Slice width and phenotype order are scheduling-only (results
//! contract). A run at `--phenotype-batch-size` 1, 7 and 9, and unbatched, each
//! over a shuffled phenotype list, must write the logical rows of an
//! unbatched run over the list in order: the same partitions, the same rows
//! in each, and every column exactly equal. Inline meta rows are compared the
//! same way, and the meta sidecar's counters must be equal too.
//!
//! Every run reads LOCO offsets that differ per sample set, chromosome and
//! phenotype, splits the cohort into two sample sets and pools them with
//! inline IVW meta. Each phenotype is missing for a different number of
//! samples in each set, so every (phenotype, set) pair has its own cohort.
//! Nine phenotypes make width 7 leave a short second slice and width 1
//! rebuild every slice-scoped state (null fits, projections, QT packs, Firth
//! and SPA state, LOCO offsets) per phenotype. Two blocks per chromosome put
//! a block boundary inside every chromosome scope.
//!
//! Catches width- or order-dependent results: a cache keyed without its
//! slice, or by sample set without its phenotype; a phenotype scored with
//! another's offsets, cohort or null model; a partition published twice or
//! not at all; and meta pooling part of a slice.

use std::collections::{BTreeMap, BTreeSet};
use std::num::NonZeroUsize;
use std::path::{Path, PathBuf};

use arrow::datatypes::DataType;
use arrow::util::display::{ArrayFormatter, FormatOptions};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_gwas::binary_correction::BinaryCorrection;
use empiroar_gwas::loco_offset_repo::LocoRootConfig;
use empiroar_gwas::meta::{CohortAdmission, IVW_FE_METHOD_DESCRIPTOR};
use empiroar_gwas::run::{execute_gwas_analysis, GwasConfig, PhenotypeSlicing};
use empiroar_gwas::{z_threshold_from_pvalue, PhenotypePlan};
use empiroar_storage::partition_encoding::build_partition_segment;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;
use polars::prelude::{df, Column, DataFrame, ParquetWriter};

#[allow(dead_code)]
#[path = "support/gwas_budget_fixture.rs"]
mod fixture;

const SAMPLES: u32 = 80;
const SETS: [&str; 2] = ["pop1", "pop2"];
const CHROMS: [&str; 2] = ["chr1", "chr2"];
/// One variant per carrier stride on every chromosome.
const STRIDES: [u32; 6] = [3, 4, 5, 6, 7, 11];
/// Six variants per chromosome at four per block: two blocks each.
const BLOCK_SIZE: usize = 4;
const PHENOTYPES: usize = 9;
const COVARIATES: [&str; 2] = ["age", "pc1"];

/// How the covariate columns are generated. `Exact` values are integers and
/// multiples of 0.25, so every partial sum of them is exact and the order of a
/// sum cannot change a result. `Irregular` values are not representable that
/// way, so a sum depends on its order at rounding level.
#[derive(Clone, Copy, Debug)]
enum Covariates {
    Exact,
    Irregular,
}

impl Covariates {
    fn age(self, i: u32) -> f64 {
        match self {
            Self::Exact => 30.0 + f64::from((i * 17) % 41),
            Self::Irregular => 30.0 + f64::from((i * 17) % 41) * 0.37 + f64::from(i) * 0.0113,
        }
    }

    fn pc1(self, i: u32) -> f64 {
        match self {
            Self::Exact => f64::from((i * 11) % 9) * 0.25 - 1.0,
            Self::Irregular => {
                f64::from((i * 11) % 9) * 0.123_456_7 - 1.0 + f64::from(i) * 0.000_71
            }
        }
    }

    /// Largest relative difference of an f64 cell between two runs; nonzero
    /// also admits [`F32_ULPS`] in f32 cells.
    fn tolerance(self) -> f64 {
        match self {
            Self::Exact => 0.0,
            Self::Irregular => 1e-9,
        }
    }
}

/// A score p below this takes the trait's correction (Firth or SPA), so a
/// binary run writes both corrected and score rows.
const CORRECTION_P: f64 = 0.5;

#[derive(Clone, Copy, Debug)]
enum Trait {
    Quantitative,
    Binary,
    BinarySpa,
}

impl Trait {
    fn phenotype(self, k: usize) -> String {
        match self {
            Self::Quantitative => format!("qt_{k}"),
            Self::Binary | Self::BinarySpa => format!("bt_{k}"),
        }
    }

    /// Phenotype `k` of sample `i`, or `None` when it is missing. Binary
    /// columns hold cases and controls in both sample sets.
    fn value(self, i: u32, k: usize) -> Option<f64> {
        if is_missing(i, k) {
            return None;
        }
        let k = k as u32;
        Some(match self {
            Self::Quantitative => {
                f64::from(i % (k + 2)) * (0.3 + 0.1 * f64::from(k))
                    + f64::from((i * (7 + 2 * k) + 3 * k) % 13) * 0.1
            }
            // 2 + k is coprime with 11 for every k below 9.
            Self::Binary | Self::BinarySpa => f64::from(u8::from((i * (2 + k) + k) % 11 < 4)),
        })
    }

    fn configure(self, config: &mut GwasConfig) {
        if let Self::Quantitative = self {
            config.trait_type = Some("quantitative".into());
            return;
        }
        config.trait_type = Some("binary".into());
        config.min_cell_count_threshold = 0;
        if let Self::Binary = self {
            config.firth_threshold = CORRECTION_P;
            config.fet_max_mac = 0;
        } else {
            config.binary_correction = BinaryCorrection::Spa;
            config.spa_pthresh = CORRECTION_P;
            config.spa_z_threshold = z_threshold_from_pvalue(CORRECTION_P);
            config.fet_max_mac = 0;
        }
    }

    /// The regression types the reference run must write.
    fn regression_types(self) -> &'static [&'static str] {
        match self {
            Self::Quantitative => &["LinearRegression"],
            Self::Binary => &["FirthRegression", "ScoreTest"],
            Self::BinarySpa => &["SPA", "ScoreTest"],
        }
    }
}

/// Phenotype `k` is missing for `k + 1` samples of `pop1` and `k + 10` of
/// `pop2`, scattered by a permutation of each set's 40 members (7 is coprime
/// with 40). Every (phenotype, set) pair misses a different number of
/// samples, so no two pairs share a cohort.
fn is_missing(i: u32, k: usize) -> bool {
    let k = k as u32;
    let within_set = i / 2;
    (within_set * 7 + k) % (SAMPLES / 2) < k + 1 + 9 * set_of(i) as u32
}

fn sample_id(i: u32) -> String {
    format!("S{i:03}")
}

/// Sample `i` belongs to `SETS[set_of(i)]`; the halves interleave so both
/// sets span every genotype and phenotype pattern.
fn set_of(i: u32) -> usize {
    (i % 2) as usize
}

/// Inputs shared by every run of one test: the dataset, the phenotype and
/// covariate tables, the two sample-set files and a LOCO root.
struct Inputs {
    root: PathBuf,
    genetic: PathBuf,
    phenotypes: PathBuf,
    covariates: PathBuf,
    loco: PathBuf,
    sample_sets: Vec<String>,
}

impl Inputs {
    fn write(root: &Path, trait_: Trait, covariate_values: Covariates) -> Self {
        let ids: Vec<String> = (0..SAMPLES).map(sample_id).collect();
        let genetic = root.join("dataset.roar");
        ParquetGenotypeRepository::build_dataset(&genotypes(), ids.clone())
            .output_path(genetic.to_str().expect("utf8"))
            .description("phenotype slice equality fixture")
            .rows_per_batch(BLOCK_SIZE)
            .batches_per_file(1)
            .threads(1)
            .build()
            .expect("build fixture dataset");

        let phenotypes = root.join("phenotypes.parquet");
        let mut columns = vec![Column::new("person_id".into(), ids.clone())];
        columns.extend((0..PHENOTYPES).map(|k| {
            let values: Vec<Option<f64>> = (0..SAMPLES).map(|i| trait_.value(i, k)).collect();
            Column::new(trait_.phenotype(k).into(), values)
        }));
        write_parquet(
            &phenotypes,
            DataFrame::new_infer_height(columns).expect("phenotype frame"),
        );

        let covariates = root.join("covariates.parquet");
        let age: Vec<f64> = (0..SAMPLES).map(|i| covariate_values.age(i)).collect();
        let pc1: Vec<f64> = (0..SAMPLES).map(|i| covariate_values.pc1(i)).collect();
        write_parquet(
            &covariates,
            df!("person_id" => ids, COVARIATES[0] => age, COVARIATES[1] => pc1)
                .expect("covariate frame"),
        );

        let sample_sets = SETS
            .iter()
            .enumerate()
            .map(|(set, name)| {
                let path = root.join(format!("{name}.txt"));
                let members: Vec<String> = (0..SAMPLES)
                    .filter(|&i| set_of(i) == set)
                    .map(sample_id)
                    .collect();
                std::fs::write(&path, members.join("\n") + "\n").expect("sample set file");
                format!("{name}={}", path.display())
            })
            .collect();

        Self {
            root: root.to_path_buf(),
            genetic,
            phenotypes,
            covariates,
            loco: write_loco_root(&root.join("loco"), trait_),
            sample_sets,
        }
    }

    /// One run over `order` (indices into the phenotypes) at `slicing`,
    /// writing GWAS rows to `<label>/gwas` and meta rows to `<label>/meta`.
    fn run(&self, trait_: Trait, label: &str, order: &[usize], slicing: PhenotypeSlicing) -> Run {
        let dir = self.root.join(label);
        let gwas = dir.join("gwas");
        let meta = dir.join("meta");
        let mut config = fixture::minimal_gwas_config(gwas.to_str().expect("utf8"));
        config.genetic_data_path = self.genetic.display().to_string();
        config.phenotype_data_path = self.phenotypes.display().to_string();
        config.covariate_data_path = Some(self.covariates.display().to_string());
        config.covariate_list = Some(COVARIATES.map(String::from).to_vec());
        config.working_dir = dir.join("staging").display().to_string();
        config.phenotype_plan = PhenotypePlan::from_requested(Some(
            order.iter().map(|&k| trait_.phenotype(k)).collect(),
        ));
        config.cli_sample_sets = self.sample_sets.clone();
        config.loco_root_config =
            LocoRootConfig::default().with_global_default(self.loco.display().to_string());
        config.block_size = BLOCK_SIZE;
        config.phenotype_slicing = slicing;
        config.meta_output_dir = Some(meta.display().to_string());
        config.meta_method = IVW_FE_METHOD_DESCRIPTOR.method_id.to_string();
        config.meta_min_cohorts = 2;
        config.meta_min_cohort_mcc = 0;
        config.meta_cohort_admission = CohortAdmission::OFF;
        trait_.configure(&mut config);
        execute_gwas_analysis(config).unwrap_or_else(|err| panic!("{label}: {err:#}"));
        Run {
            gwas: Table::read(&gwas),
            meta: Table::read(&meta),
            meta_counters: meta_counters(&meta),
        }
    }
}

/// `chr{c}:{position}:A:G` per entry of [`STRIDES`] on each chromosome. The
/// carrier pattern shifts with the chromosome, so the chromosomes differ.
fn genotypes() -> Vec<ETXRoaringGenotype> {
    let mut genotypes = Vec::new();
    for (c, chrom) in CHROMS.iter().enumerate() {
        for (v, stride) in STRIDES.into_iter().enumerate() {
            let mut genotype = ETXRoaringGenotype::new(format!("{chrom}:{}:A:G", 1000 + 100 * v));
            for i in 0..SAMPLES {
                match (i + 2 * c as u32 + v as u32) % stride {
                    0 => genotype.encoded_homs.add(i),
                    1 => genotype.hets.add(i),
                    _ => {}
                }
            }
            genotypes.push(genotype);
        }
    }
    genotypes
}

/// `<root>/sample_set_id=<set>/chrom=<c>/phenotype_id=<p>/offsets.parquet`
/// over each set's samples. The values rotate with the chromosome and the
/// phenotype, so a row scored with another chromosome's or phenotype's
/// offsets changes its statistics.
fn write_loco_root(root: &Path, trait_: Trait) -> PathBuf {
    for (set, name) in SETS.iter().enumerate() {
        let members: Vec<u32> = (0..SAMPLES).filter(|&i| set_of(i) == set).collect();
        for (c, chrom) in CHROMS.iter().enumerate() {
            for k in 0..PHENOTYPES {
                let phenotype = trait_.phenotype(k);
                let leaf = root
                    .join(build_partition_segment("sample_set_id", name).unwrap())
                    .join(build_partition_segment("chrom", chrom).unwrap())
                    .join(build_partition_segment("phenotype_id", &phenotype).unwrap());
                std::fs::create_dir_all(&leaf).unwrap();
                let offsets: Vec<f64> = members
                    .iter()
                    .map(|&i| 0.05 * (((i as usize + 2 * c + k) % 5) as f64 - 2.0))
                    .collect();
                let ids: Vec<String> = members.iter().copied().map(sample_id).collect();
                write_parquet(
                    &leaf.join("offsets.parquet"),
                    df!("sample_id" => ids, "loco_offset" => offsets).expect("offset frame"),
                );
            }
        }
    }
    root.to_path_buf()
}

fn write_parquet(path: &Path, mut frame: DataFrame) {
    let file = std::fs::File::create(path).expect("create parquet");
    ParquetWriter::new(file)
        .finish(&mut frame)
        .expect("write parquet");
}

/// A row: column name to rendered value. Rendering prints every float in
/// its shortest round-trip form, so equal rows have exactly equal values.
type Row = BTreeMap<String, String>;

/// Rows keyed by hive partition directory and `genetic_entity_id`, the
/// canonical sort key of the results contract. File names are outside the
/// contract and are not part of the key.
type Rows = BTreeMap<(PathBuf, String), Row>;

/// Every result row under one output root, with each column's type.
struct Table {
    rows: Rows,
    types: BTreeMap<String, DataType>,
}

struct Run {
    gwas: Table,
    meta: Table,
    meta_counters: BTreeMap<String, u64>,
}

impl Table {
    /// Every result row under `root`, outside `metadata/`. A key seen twice
    /// is a duplicate row and fails.
    fn read(root: &Path) -> Self {
        let mut table = Self {
            rows: Rows::new(),
            types: BTreeMap::new(),
        };
        let mut pending = vec![root.to_path_buf()];
        while let Some(dir) = pending.pop() {
            for entry in std::fs::read_dir(&dir).expect("read output dir") {
                let path = entry.expect("dir entry").path();
                if path.is_dir() {
                    if path.file_name().is_some_and(|name| name != "metadata") {
                        pending.push(path);
                    }
                    continue;
                }
                if path.extension().is_none_or(|ext| ext != "parquet") {
                    continue;
                }
                let partition = dir.strip_prefix(root).expect("under root").to_path_buf();
                table.add_file(&path, &partition, root);
            }
        }
        table
    }

    fn add_file(&mut self, path: &Path, partition: &Path, root: &Path) {
        let file = std::fs::File::open(path).expect("open result parquet");
        let reader = ParquetRecordBatchReaderBuilder::try_new(file)
            .expect("parquet reader")
            .build()
            .expect("batches");
        let options = FormatOptions::default().with_null("null");
        for batch in reader {
            let batch = batch.expect("result batch");
            let schema = batch.schema();
            for field in schema.fields() {
                let known = self
                    .types
                    .entry(field.name().clone())
                    .or_insert_with(|| field.data_type().clone());
                assert_eq!(
                    known,
                    field.data_type(),
                    "{}: column {} changes type across files",
                    path.display(),
                    field.name()
                );
            }
            let formatters: Vec<_> = batch
                .columns()
                .iter()
                .map(|column| ArrayFormatter::try_new(column.as_ref(), &options).unwrap())
                .collect();
            for row in 0..batch.num_rows() {
                let rendered: Row = schema
                    .fields()
                    .iter()
                    .zip(&formatters)
                    .map(|(field, formatter)| {
                        (field.name().clone(), formatter.value(row).to_string())
                    })
                    .collect();
                let key = (
                    partition.to_path_buf(),
                    rendered["genetic_entity_id"].clone(),
                );
                assert!(
                    self.rows.insert(key.clone(), rendered).is_none(),
                    "duplicate row {key:?} under {}",
                    root.display()
                );
            }
        }
    }

    fn partitions(&self) -> BTreeMap<&Path, usize> {
        let mut counts = BTreeMap::new();
        for (partition, _) in self.rows.keys() {
            *counts.entry(partition.as_path()).or_default() += 1;
        }
        counts
    }

    fn column_values(&self, column: &str) -> BTreeSet<&str> {
        self.rows.values().map(|row| row[column].as_str()).collect()
    }
}

/// The `n_*` counters of the one meta sidecar under `meta`. Each must be a
/// non-negative integer, so a counter that changes type fails rather than
/// drops out of the comparison.
fn meta_counters(meta: &Path) -> BTreeMap<String, u64> {
    let sidecars: Vec<PathBuf> = std::fs::read_dir(meta.join("metadata"))
        .expect("meta metadata dir")
        .map(|entry| entry.expect("dir entry").path())
        .filter(|path| path.extension().is_some_and(|ext| ext == "jsonl"))
        .collect();
    assert_eq!(sidecars.len(), 1, "{sidecars:?}");
    let text = std::fs::read_to_string(&sidecars[0]).expect("read meta sidecar");
    let record: serde_json::Value =
        serde_json::from_str(text.lines().last().expect("a sidecar record")).unwrap();
    record["analysis_specific"]
        .as_object()
        .expect("meta analysis_specific")
        .iter()
        .filter(|(name, _)| name.starts_with("n_"))
        .map(|(name, value)| {
            let count = value
                .as_u64()
                .unwrap_or_else(|| panic!("meta counter {name} is not a count: {value}"));
            (name.clone(), count)
        })
        .collect()
}

/// How far one column's differing cells are apart: the count, the largest
/// absolute difference and the largest distance in units in the last place
/// of the column's float width. Non-float cells only count.
#[derive(Default)]
struct ColumnDrift {
    cells: usize,
    max_abs: f64,
    max_ulps: u64,
}

impl ColumnDrift {
    fn add(&mut self, data_type: Option<&DataType>, have: &str, want: &str) {
        self.cells += 1;
        let ulps = match data_type {
            Some(DataType::Float32) => float_pair::<f32>(have, want).map(|(a, b)| ulps32(a, b)),
            Some(DataType::Float64) => float_pair::<f64>(have, want).map(|(a, b)| ulps64(a, b)),
            _ => None,
        };
        let Some(ulps) = ulps else {
            return;
        };
        self.max_ulps = self.max_ulps.max(ulps);
        if let Some((a, b)) = float_pair::<f64>(have, want) {
            self.max_abs = self.max_abs.max((a - b).abs());
        }
    }
}

fn float_pair<T: std::str::FromStr>(a: &str, b: &str) -> Option<(T, T)> {
    Some((a.parse().ok()?, b.parse().ok()?))
}

/// Distance between two floats in representable steps; the sign bit is
/// folded so that -0.0 and 0.0 are zero steps apart.
fn ulps64(a: f64, b: f64) -> u64 {
    let ordered = |x: f64| {
        let bits = x.to_bits() as i64;
        if bits < 0 {
            i64::MIN - bits
        } else {
            bits
        }
    };
    ordered(a).abs_diff(ordered(b))
}

fn ulps32(a: f32, b: f32) -> u64 {
    let ordered = |x: f32| {
        let bits = x.to_bits() as i32;
        if bits < 0 {
            i32::MIN - bits
        } else {
            bits
        }
    };
    u64::from(ordered(a).abs_diff(ordered(b)))
}

/// Single-precision steps a nonzero tolerance admits: an f64 that differs at
/// rounding level can round to the neighbouring f32.
const F32_ULPS: u64 = 2;

/// Whether two float cells agree under a nonzero `relative_tolerance`: f64
/// cells to that fraction of the larger magnitude, f32 cells to
/// [`F32_ULPS`]. Non-float cells are never within tolerance.
fn within(data_type: Option<&DataType>, have: &str, want: &str, relative_tolerance: f64) -> bool {
    if relative_tolerance == 0.0 {
        return false;
    }
    match data_type {
        Some(DataType::Float32) => {
            float_pair::<f32>(have, want).is_some_and(|(a, b)| ulps32(a, b) <= F32_ULPS)
        }
        Some(DataType::Float64) => float_pair::<f64>(have, want)
            .is_some_and(|(a, b)| (a - b).abs() <= relative_tolerance * a.abs().max(b.abs())),
        _ => false,
    }
}

/// `actual` holds exactly `expected`'s keys, and each row equals its
/// expected row in every column, to `relative_tolerance` in float columns. A failure reports, per column, how many
/// cells differ and the largest absolute and ULP difference, then the first
/// differing cells.
fn assert_rows_equal(case: &str, actual: &Table, expected: &Table, relative_tolerance: f64) {
    const SHOWN: usize = 20;
    assert_eq!(
        actual.types, expected.types,
        "{case}: column names or types"
    );
    for (side, table) in [("actual", actual), ("expected", expected)] {
        for (key, row) in &table.rows {
            assert!(
                row.keys().eq(table.types.keys()),
                "{case}: {side} {key:?} has columns {:?}",
                row.keys().collect::<Vec<_>>()
            );
        }
    }
    let actual_keys: BTreeSet<_> = actual.rows.keys().collect();
    let expected_keys: BTreeSet<_> = expected.rows.keys().collect();
    assert_eq!(
        actual_keys,
        expected_keys,
        "{case}: extra {:?}, missing {:?}",
        actual_keys.difference(&expected_keys).collect::<Vec<_>>(),
        expected_keys.difference(&actual_keys).collect::<Vec<_>>()
    );
    let mut drift: BTreeMap<&str, ColumnDrift> = BTreeMap::new();
    let mut cells = Vec::new();
    for (key, want) in &expected.rows {
        let have = &actual.rows[key];
        for (column, value) in want {
            let got = have.get(column).map_or("<absent>", String::as_str);
            let types = expected.types.get(column);
            if got != value && !within(types, got, value, relative_tolerance) {
                drift.entry(column.as_str()).or_default().add(
                    expected.types.get(column),
                    got,
                    value,
                );
                cells.push(format!("{key:?} {column}: {got} != {value}"));
            }
        }
    }
    let summary: Vec<String> = drift
        .iter()
        .map(|(column, d)| {
            format!(
                "{column}: {} cells, max |diff| {:e}, max {} ULP",
                d.cells, d.max_abs, d.max_ulps
            )
        })
        .collect();
    assert!(
        cells.is_empty(),
        "{case}: {} cells differ\n{}\nfirst {SHOWN}:\n{}",
        cells.len(),
        summary.join("\n"),
        cells[..cells.len().min(SHOWN)].join("\n")
    );
}

/// The unbatched run over the phenotypes in order is the reference; every
/// width over the shuffled order must equal it, rows and meta counters.
/// Unbatched over the shuffled order isolates the order from the width.
fn assert_slices_are_scheduling_only(trait_: Trait, covariates: Covariates) {
    let temp = tempfile::tempdir().unwrap();
    let inputs = Inputs::write(temp.path(), trait_, covariates);
    let in_order: Vec<usize> = (0..PHENOTYPES).collect();
    // 4 is coprime with 9: 0, 4, 8, 3, 7, 2, 6, 1, 5.
    let shuffled: Vec<usize> = (0..PHENOTYPES).map(|k| k * 4 % PHENOTYPES).collect();
    let reference = inputs.run(trait_, "reference", &in_order, PhenotypeSlicing::OnePass);

    let gwas_partitions = reference.gwas.partitions();
    assert_eq!(
        gwas_partitions.len(),
        SETS.len() * PHENOTYPES * CHROMS.len()
    );
    assert!(
        gwas_partitions.values().all(|&n| n == STRIDES.len()),
        "{gwas_partitions:?}"
    );
    let meta_partitions = reference.meta.partitions();
    assert_eq!(meta_partitions.len(), PHENOTYPES * CHROMS.len());
    assert!(
        meta_partitions.values().all(|&n| n == STRIDES.len()),
        "{meta_partitions:?}"
    );
    let types = reference.gwas.column_values("regression_type");
    assert!(
        trait_.regression_types().iter().all(|t| types.contains(t)),
        "{trait_:?} must write {:?}, wrote {types:?}",
        trait_.regression_types()
    );
    assert!(reference.meta_counters["n_meta_records"] > 0);
    // Each (phenotype, set) pair has its own complete-case count.
    let sample_counts = reference.gwas.column_values("n_samples");
    assert_eq!(
        sample_counts.len(),
        SETS.len() * PHENOTYPES,
        "{sample_counts:?}"
    );

    // Width 9 is one slice through the batched path; `None` is one pass.
    for width in [Some(1), Some(7), Some(PHENOTYPES), None] {
        let slicing = PhenotypeSlicing::width(width.and_then(NonZeroUsize::new));
        let label = format!("width-{}", width.map_or("all".into(), |w| w.to_string()));
        let run = inputs.run(trait_, &label, &shuffled, slicing);
        let case = format!("{trait_:?} {label}");
        let tolerance = covariates.tolerance();
        assert_rows_equal(
            &format!("{case} gwas"),
            &run.gwas,
            &reference.gwas,
            tolerance,
        );
        assert_rows_equal(
            &format!("{case} meta"),
            &run.meta,
            &reference.meta,
            tolerance,
        );
        assert_eq!(
            run.meta_counters, reference.meta_counters,
            "{case} meta counters"
        );
    }
}

#[test]
fn quantitative_rows_are_equal_at_every_width_and_phenotype_order() {
    assert_slices_are_scheduling_only(Trait::Quantitative, Covariates::Exact);
}

#[test]
fn firth_binary_rows_are_equal_at_every_width_and_phenotype_order() {
    assert_slices_are_scheduling_only(Trait::Binary, Covariates::Exact);
}

#[test]
fn spa_binary_rows_are_equal_at_every_width_and_phenotype_order() {
    assert_slices_are_scheduling_only(Trait::BinarySpa, Covariates::Exact);
}

/// A quantitative trait that shares a carrier walk with others sums its
/// `Xᵀg` over the group's union cohort and subtracts the carriers outside its
/// own, so with covariates whose partial sums are inexact its rows depend on
/// the group, and so on the slice width, at rounding level only.
#[test]
fn quantitative_rows_agree_to_rounding_across_widths_with_irregular_covariates() {
    assert_slices_are_scheduling_only(Trait::Quantitative, Covariates::Irregular);
}
