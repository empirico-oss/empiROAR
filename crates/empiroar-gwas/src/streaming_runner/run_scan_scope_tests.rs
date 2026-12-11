//! Lifetimes of the per-pair state the scan builds lazily: the chromosome
//! scope's and the slice's.
//!
//! An observer reads the watched builds at every `on_chrom_complete`. The
//! previous chromosome's scope has been closed by then and the completing
//! one's has not, so each reading is the state one chromosome holds.

use std::collections::HashMap;
use std::error::Error;
use std::path::{Path, PathBuf};
use std::sync::{Arc, Mutex};

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, BlockPlanRequest, GenericResult, GeneticEntityIterator, GenotypeRepository,
};

use crate::binary_correction::BinaryCorrection;
use crate::entities::AssociationResult;
use crate::loco_offset_repo::read_spy;
use crate::results_repo::ResultsRepository;
use crate::run::GwasConfig;
use crate::streaming_runner::phenotype_load::slice_load_spy::{self, Alive, LoadStart};
use crate::streaming_runner::StreamingGwasRunner;
use crate::test_support::{
    alternating_cases, runnable_gwas_config_with_chroms, write_phenotype_columns,
};
use crate::vectorized_batch_processor::null_model::{
    null_fit_builds, spy_null_fit_builds, take_null_fit_builds, take_null_model_fit_chromosomes_for,
};
use crate::vectorized_batch_processor::quantitative::{
    qt_group_builds, spy_qt_group_builds, take_qt_group_builds, QtGroupBuild,
};
use crate::vectorized_batch_processor::SliceCacheCounts;
use crate::vectorized_batch_processor::{
    projection_builds, spy_projection_builds, take_projection_builds, ProjectionBuild,
};

const SETS: [&str; 2] = ["pop1", "pop2"];
/// `runnable_gwas_config_with_chroms` writes 60 samples, split 30/30 into
/// `SETS`, and three variants per chromosome at origin + 0, 100, 200.
const SAMPLES_PER_SET: usize = 30;
const CHROMS: [(&str, u32); 2] = [("chr1", 100), ("chr2", 100)];

fn quantitative() -> Vec<f64> {
    (0..60u32)
        .map(|i| f64::from(i % 3) * 0.7 + f64::from((i * 7) % 11) * 0.1)
        .collect()
}

fn config(dir: &Path, phenotypes: &[(&str, Vec<f64>)], loco: bool) -> GwasConfig {
    config_over(dir, &CHROMS, phenotypes, loco)
}

/// Two-chromosome persisted-run config over `phenotypes`, with the dataset
/// storing the chromosome names in `chroms`. Every binary row with a score p
/// below 1 goes to Firth, so the Firth state fills. Under `loco`, every
/// phenotype has offsets on both chromosomes.
fn config_over(
    dir: &Path,
    chroms: &[(&str, u32)],
    phenotypes: &[(&str, Vec<f64>)],
    loco: bool,
) -> GwasConfig {
    let mut config = runnable_gwas_config_with_chroms(dir, chroms);
    write_phenotype_columns(&config, phenotypes);
    let ids: Vec<String> = phenotypes.iter().map(|(id, _)| (*id).to_string()).collect();
    config.phenotype_plan = empiroar_core::PhenotypePlan::from_requested(Some(ids.clone()));
    config.firth_threshold = 1.0;
    config.min_cell_count_threshold = 0;
    config.consistent_test_type_trigger_mcc = 0;
    config.fet_max_mac = 0;
    if loco {
        config.loco_root_config = crate::loco_offset_repo::LocoRootConfig::default()
            .with_global_default(
                write_loco_root(dir, chroms, &ids)
                    .to_string_lossy()
                    .into_owned(),
            );
    }
    config
}

/// `<root>/sample_set_id=<set>/chrom=<c>/phenotype_id=<p>/offsets.parquet`,
/// covering each set's own samples, with `c` canonical as WGR writes it.
/// Each chromosome takes the same values over a different rotation of the
/// samples, so no intercept absorbs the difference: a row scored with
/// another chromosome's offsets changes its statistics.
pub(super) fn write_loco_root(
    dir: &Path,
    chroms: &[(&str, u32)],
    phenotype_ids: &[String],
) -> PathBuf {
    use empiroar_storage::partition_encoding::build_partition_segment;
    use polars::prelude::*;

    let root = dir.join("loco");
    for (set_idx, set) in SETS.into_iter().enumerate() {
        let samples: Vec<String> = (0..SAMPLES_PER_SET)
            .map(|i| format!("S{}", set_idx * SAMPLES_PER_SET + i))
            .collect();
        for (chrom_index, (stored, _)) in chroms.iter().enumerate() {
            let chrom = empiroar_core::chromosome::canonical(stored).expect("fixture chromosome");
            for phenotype_id in phenotype_ids {
                let leaf = root
                    .join(build_partition_segment("sample_set_id", set).unwrap())
                    .join(build_partition_segment("chrom", &chrom).unwrap())
                    .join(build_partition_segment("phenotype_id", phenotype_id).unwrap());
                std::fs::create_dir_all(&leaf).unwrap();
                let offsets: Vec<f64> = (0..samples.len())
                    .map(|i| 0.05 * (((i + 2 * chrom_index) % 5) as f64 - 2.0))
                    .collect();
                let mut frame = df!(
                    "sample_id" => samples.clone(),
                    "loco_offset" => offsets,
                )
                .unwrap();
                let mut file = std::fs::File::create(leaf.join("offsets.parquet")).unwrap();
                ParquetWriter::new(&mut file).finish(&mut frame).unwrap();
            }
        }
    }
    root
}

fn prepared_runner(config: GwasConfig) -> StreamingGwasRunner {
    let write_mode = config.write_mode;
    crate::run::prepare_gwas_pipeline(
        config,
        crate::run::SharedRunHandles::default(),
        None,
        None,
        write_mode,
    )
    .expect("fixture prepares")
    .into_run()
    .expect("a fresh output root is not skipped")
    .streaming_runner
}

#[derive(Default)]
struct Scan {
    /// The chromosome of each boundary, in order.
    boundaries: Mutex<Vec<String>>,
    rows: Mutex<Vec<String>>,
    /// The watched phenotypes' QT packs at each boundary.
    scopes: Mutex<Vec<ScopeReading>>,
    /// Watched builds already read at an earlier boundary, per phenotype.
    builds_read: Mutex<HashMap<String, usize>>,
    /// Per boundary, each watched phenotype's packs built so far and how
    /// many of them are alive.
    pack_lifetimes: Mutex<Vec<std::collections::BTreeMap<String, (usize, usize)>>>,
    scope_open_after_run: Mutex<bool>,
    /// Every watched build of the run, by phenotype.
    qt_builds: Mutex<Vec<(String, QtGroupBuild)>>,
    /// Per boundary, the chromosome of every watched projection built so
    /// far and whether it is alive.
    projection_lifetimes: Mutex<Vec<Vec<(String, bool)>>>,
    /// Watched projections still alive once the run returns, read while the
    /// runner still holds its processor.
    projections_alive_after_run: Mutex<usize>,
    /// Per boundary, the chromosome of every watched projection built so far
    /// and its Firth null-moments builds, `None` once the projection is
    /// freed or when it holds no Firth null state.
    firth_readings: Mutex<Vec<Vec<(String, Option<usize>)>>>,
    /// Every watched projection build of the run: its set and chromosome.
    projection_builds: Mutex<Vec<(String, String)>>,
    /// Per boundary, the chromosome of every watched null fit stored so far
    /// and whether it is alive.
    fit_lifetimes: Mutex<Vec<Vec<(String, bool)>>>,
    /// Watched null fits still alive once the run returns.
    fits_alive_after_run: Mutex<usize>,
    /// Per boundary and watched phenotype, the chromosome of every LOCO read
    /// that included it so far and whether the read is alive.
    read_lifetimes: Mutex<Vec<std::collections::BTreeMap<String, Vec<(String, bool)>>>>,
    /// Watched LOCO reads still alive once the run returns.
    reads_alive_after_run: Mutex<usize>,
    /// Whether the run aborted the results repository.
    aborted: Mutex<bool>,
}

/// The watched QT packs at one boundary. Packs are held weakly.
#[derive(Debug, PartialEq)]
struct ScopeReading {
    /// Phenotypes and chromosome keys of the packs built since the previous
    /// boundary, sorted and deduplicated.
    phenotype_ids: Vec<String>,
    chromosomes: Vec<String>,
    /// Packs built since the previous boundary, and how many are alive.
    built: usize,
    alive: usize,
    /// Packs built before the previous boundary that are still alive.
    earlier_alive: usize,
}

impl Scan {
    fn chromosomes(&self) -> Vec<String> {
        self.boundaries.lock().unwrap().clone()
    }

    fn sorted_rows(&self) -> Vec<String> {
        let mut rows = self.rows.lock().unwrap().clone();
        rows.sort();
        rows
    }

    /// How many stored rows are on `chromosome`.
    fn rows_on(&self, chromosome: &str) -> usize {
        self.rows
            .lock()
            .unwrap()
            .iter()
            .filter(|row| row.split('/').nth(2) == Some(chromosome))
            .count()
    }
}

struct RowRecorder(Arc<Scan>);

/// `row` as [`Scan::rows`] records it.
pub(super) fn row_line(row: &AssociationResult) -> String {
    format!(
        "{}/{}/{}/{}/{:?}/{:?}/{:x}/{:?}/{:?}",
        row.sample_set_id,
        row.variant_phenotype_pair.phenotype_id,
        row.chromosome,
        row.variant_phenotype_pair.variant_id,
        row.regression_type,
        row.forced_firth,
        row.p_value.to_bits(),
        row.beta,
        row.error_kind,
    )
}

impl ResultsRepository<AssociationResult> for RowRecorder {
    fn store_batch(&self, results: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        self.0
            .rows
            .lock()
            .unwrap()
            .extend(results.iter().map(row_line));
        Ok(())
    }

    fn finalize(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn abort(&self) -> Result<(), Box<dyn Error>> {
        *self.0.aborted.lock().unwrap() = true;
        Ok(())
    }
}

struct BoundaryProbe {
    scan: Arc<Scan>,
    /// Phenotypes whose QT pack builds the spy records.
    watched: Vec<String>,
    /// Phenotypes whose projection builds the spy records.
    watched_binary: Vec<String>,
    /// Phenotypes whose stored null fits and LOCO reads the spies record.
    watched_loco: Vec<String>,
}

impl BoundaryProbe {
    fn read_scope(&self) -> ScopeReading {
        let mut builds_read = self.scan.builds_read.lock().unwrap();
        let mut phenotype_ids = Vec::new();
        let mut chromosomes = Vec::new();
        let (mut built, mut alive, mut earlier_alive) = (0, 0, 0);
        for id in &self.watched {
            let builds = qt_group_builds(id);
            let read = builds_read.insert(id.clone(), builds.len()).unwrap_or(0);
            let is_alive = |build: &&QtGroupBuild| build.groups.upgrade().is_some();
            earlier_alive += builds[..read].iter().filter(is_alive).count();
            for build in &builds[read..] {
                phenotype_ids.push(id.clone());
                chromosomes.push(build.chromosome.clone());
            }
            built += builds.len() - read;
            alive += builds[read..].iter().filter(is_alive).count();
        }
        for list in [&mut phenotype_ids, &mut chromosomes] {
            list.sort();
            list.dedup();
        }
        ScopeReading {
            phenotype_ids,
            chromosomes,
            built,
            alive,
            earlier_alive,
        }
    }
}

impl crate::block_observer::BlockObserver for BoundaryProbe {
    fn on_results(&self, _: &[AssociationResult]) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_block_complete(&self, _: u64) -> Result<(), Box<dyn Error>> {
        Ok(())
    }

    fn on_chrom_complete(&self, chrom: &str) -> Result<(), Box<dyn Error>> {
        self.scan.boundaries.lock().unwrap().push(chrom.to_string());
        let reading = self.read_scope();
        self.scan.scopes.lock().unwrap().push(reading);
        let lifetimes = self
            .watched
            .iter()
            .map(|id| {
                let builds = qt_group_builds(id);
                let alive = builds
                    .iter()
                    .filter(|build| build.groups.upgrade().is_some())
                    .count();
                (id.clone(), (builds.len(), alive))
            })
            .collect();
        self.scan.pack_lifetimes.lock().unwrap().push(lifetimes);
        let projections = self
            .watched_binary
            .iter()
            .flat_map(|id| projection_builds(id))
            .map(|build| (build.chromosome, build.projection.upgrade().is_some()))
            .collect();
        self.scan
            .projection_lifetimes
            .lock()
            .unwrap()
            .push(projections);
        let firth = self
            .watched_binary
            .iter()
            .flat_map(|id| projection_builds(id))
            .map(|build| {
                let moments = build.projection.upgrade().and_then(|projection| {
                    projection
                        .firth_null()
                        .ok()
                        .map(|firth| firth.moments_builds())
                });
                (build.chromosome, moments)
            })
            .collect();
        self.scan.firth_readings.lock().unwrap().push(firth);
        let fits = self
            .watched_loco
            .iter()
            .flat_map(|id| null_fit_builds(id))
            .map(|build| (build.chromosome, build.model.upgrade().is_some()))
            .collect();
        self.scan.fit_lifetimes.lock().unwrap().push(fits);
        let reads = self
            .watched_loco
            .iter()
            .map(|id| {
                let reads = read_spy::reads(id)
                    .into_iter()
                    .map(|read| (read.chromosome, read.offsets.upgrade().is_some()))
                    .collect();
                (id.clone(), reads)
            })
            .collect();
        self.scan.read_lifetimes.lock().unwrap().push(reads);
        Ok(())
    }

    fn on_run_complete(&self) -> Result<(), Box<dyn Error>> {
        Ok(())
    }
}

/// Runs `runner` once, unbatched.
fn scan(runner: StreamingGwasRunner) -> Arc<Scan> {
    scan_watching(runner, &[])
}

/// [`scan`], with the QT pack builds of `watched` recorded.
fn scan_watching(runner: StreamingGwasRunner, watched: &[&str]) -> Arc<Scan> {
    scan_watching_all(runner, watched, &[], &[])
}

/// [`scan`], with the projection builds of `watched` recorded.
fn scan_watching_binary(runner: StreamingGwasRunner, watched: &[&str]) -> Arc<Scan> {
    scan_watching_all(runner, &[], watched, &[])
}

fn scan_watching_all(
    runner: StreamingGwasRunner,
    watched: &[&str],
    watched_binary: &[&str],
    watched_loco: &[&str],
) -> Arc<Scan> {
    let scan = Arc::new(Scan::default());
    let mut runner = runner.with_results_repository(Box::new(RowRecorder(Arc::clone(&scan))));
    for id in watched {
        spy_qt_group_builds(id);
    }
    for id in watched_binary {
        spy_projection_builds(id);
    }
    for id in watched_loco {
        spy_null_fit_builds(id);
        read_spy::watch(id);
    }
    let ids = |ids: &[&str]| ids.iter().map(|id| (*id).to_string()).collect();
    runner.add_block_observer(Arc::new(BoundaryProbe {
        scan: Arc::clone(&scan),
        watched: ids(watched),
        watched_binary: ids(watched_binary),
        watched_loco: ids(watched_loco),
    }));
    runner.run().expect("run");
    *scan.scope_open_after_run.lock().unwrap() = runner.processor().chromosome_scope_is_open();
    {
        let mut builds = scan.qt_builds.lock().unwrap();
        for id in watched {
            builds.extend(
                take_qt_group_builds(id)
                    .into_iter()
                    .map(|build| ((*id).to_string(), build)),
            );
        }
    }
    let mut alive = 0;
    {
        let mut builds = scan.projection_builds.lock().unwrap();
        for build in watched_binary
            .iter()
            .flat_map(|id| take_projection_builds(id))
        {
            alive += usize::from(build.projection.upgrade().is_some());
            builds.push((build.sample_set_id, build.chromosome));
        }
    }
    *scan.projections_alive_after_run.lock().unwrap() = alive;
    *scan.fits_alive_after_run.lock().unwrap() = watched_loco
        .iter()
        .flat_map(|id| take_null_fit_builds(id))
        .filter(|build| build.model.upgrade().is_some())
        .count();
    *scan.reads_alive_after_run.lock().unwrap() = watched_loco
        .iter()
        .flat_map(|id| read_spy::take(id))
        .filter(|read| read.offsets.upgrade().is_some())
        .count();
    scan
}

/// A repository without a block plan, so the runner takes the
/// `stream_variants` fallback and blocks `order` in `chunk_size` variants.
struct StreamInOrder {
    inner: Arc<dyn GenotypeRepository>,
    order: Vec<String>,
}

impl GenotypeRepository for StreamInOrder {
    fn get_by_variant_id(&self, variant_id: &str) -> GenericResult<Option<ETXRoaringGenotype>> {
        self.inner.get_by_variant_id(variant_id)
    }

    fn get_by_variant_ids(
        &self,
        variant_ids: &[String],
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        self.inner.get_by_variant_ids(variant_ids)
    }

    fn stream_by_position(
        &self,
        chromosome: &str,
        start_pos: u64,
        end_pos: u64,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        self.inner
            .stream_by_position(chromosome, start_pos, end_pos)
    }

    fn stream_variants(
        &self,
        chunk_size: usize,
        sample_filter: Option<&[String]>,
    ) -> GenericResult<GeneticEntityIterator<'_>> {
        let mut by_id = HashMap::new();
        for chunk in self.inner.stream_variants(chunk_size, sample_filter)? {
            for variant in chunk? {
                by_id.insert(variant.variant_id.clone(), variant);
            }
        }
        let ordered: Vec<GenericResult<Vec<ETXRoaringGenotype>>> = self
            .order
            .iter()
            .map(|id| {
                by_id
                    .get(id)
                    .cloned()
                    .map(|variant| vec![variant])
                    .ok_or_else(|| format!("fixture has no variant {id}").into())
            })
            .collect();
        Ok(Box::new(ordered.into_iter()))
    }

    fn plan_blocks(&self, _request: &BlockPlanRequest<'_>) -> GenericResult<Vec<BlockMetadata>> {
        Ok(Vec::new())
    }

    fn as_any(&self) -> &dyn std::any::Any {
        self
    }
}

pub(super) fn streamed_in_order(
    config: GwasConfig,
    order: &[String],
    chunk_size: usize,
) -> StreamingGwasRunner {
    let mut runner = prepared_runner(config);
    runner.genotype_repository = Arc::new(StreamInOrder {
        inner: Arc::clone(&runner.genotype_repository),
        order: order.to_vec(),
    });
    runner.chunk_size = std::num::NonZeroUsize::new(chunk_size).expect("a non-zero chunk");
    runner
}

/// A dataset that stores unprefixed names; its cache keys are `chr1`, `chr2`.
const UNPREFIXED: [(&str, u32); 2] = [("1", 100), ("2", 100)];

pub(super) fn variant_id(chroms: &[(&str, u32)], chrom: usize, k: u32) -> String {
    let (name, origin) = chroms[chrom];
    format!("{name}:{}:A:G", origin + 100 * k)
}

/// Each chromosome's three variants, one chromosome after the other.
pub(super) fn ordered(chroms: &[(&str, u32)]) -> Vec<String> {
    (0..chroms.len())
        .flat_map(|chrom| (0..3).map(move |k| variant_id(chroms, chrom, k)))
        .collect()
}

/// The same variants, alternating chromosomes.
pub(super) fn interleaved(chroms: &[(&str, u32)]) -> Vec<String> {
    (0..3)
        .flat_map(|k| (0..chroms.len()).map(move |chrom| variant_id(chroms, chrom, k)))
        .collect()
}

// Stage files are included, not submodules, so harness filters stay
// `streaming_runner::run_scan::scope_tests::<test>`. The fresh-process
// cancel children depend on that path. Included files share this module
// in both directions.
include!("run_scan_scope_tests/chromosome_scope.rs");
include!("run_scan_scope_tests/slice_lifetime.rs");
include!("run_scan_scope_tests/pair_state.rs");
include!("run_scan_scope_tests/cross_ancestry.rs");
include!("run_scan_scope_tests/partition_cost.rs");
include!("run_scan_scope_tests/slice_release.rs");
