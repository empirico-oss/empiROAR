//! `experimental finemap-susiex` run owner: regions in, tables and sidecar out.

use std::collections::{BTreeMap, BTreeSet};
use std::path::PathBuf;
use std::sync::atomic::{AtomicUsize, Ordering};
use std::sync::{Arc, Mutex};
use std::time::Instant;

use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_ld::LdSampleSubset;
use empiroar_parquet::{ParquetWriteOptions, PartitionedShardSink, RollingShardWriter};
use empiroar_results::ArrowResultRecord;
use empiroar_runtime::parameter_report::{
    ParameterKind, ParameterReport, ParameterReportBuilder, ParameterSource,
};
use empiroar_runtime::run_metadata::{RunAnnotations, RunKind, RunReport, RunSession};
use empiroar_storage::{create_storage_backend, WriteMode, WriteModeSupport};
use empiroar_sumstats::{GwasParquetSumstatSource, SumstatSource};
use log::{info, warn};
use serde::Serialize;
use serde_json::{json, Value};

use super::assemble::{AssembleOptions, AssembledRegion};
use super::export::write_susiex_inputs;
use super::model::{fit, FitStatus, SusiexFit, SusiexParams};
use super::results::{
    AncestryVariantStats, CredibleSetAncestry, CredibleSetRow, CsVariantRow, VariantAncestryLbfRow,
    VariantAncestryRow, CREDIBLE_SETS_TABLE, CS_VARIANTS_TABLE, PARTITION_COLUMN,
    VARIANT_ANCESTRY_LBF_TABLE, VARIANT_ANCESTRY_TABLE,
};
use crate::error::FinemapError;
use crate::region::{load_region, Ancestry, Region};

/// Sidecar identity. Prefix `finemap_susiex_run`, `analysis_type` `finemap_susiex`.
pub const FINEMAP_SUSIEX_RUN: RunKind = RunKind::new("finemap_susiex", "finemap_susiex_run");

/// One ancestry's LD samples, already read from its sample file.
#[derive(Debug, Clone)]
pub struct SampleSetSpec {
    pub sample_set_id: String,
    /// LD panel members; `None` is every sample in the genotype dataset (the
    /// implicit `all_samples` set GWAS uses when no sample set is named).
    pub sample_ids: Option<Vec<String>>,
}

#[derive(Debug, Clone)]
pub struct SusiexRequest {
    /// Root of an empiroar GWAS output tree.
    pub gwas_output: String,
    pub phenotype: String,
    /// Roar dataset the GWAS ran on; supplies LD.
    pub genetic_data: String,
    /// Ancestries, in output order. Each must be a `sample_set_id` of the GWAS tree.
    pub sample_sets: Vec<SampleSetSpec>,
    pub regions: Vec<Region>,
    pub params: SusiexParams,
    pub assemble: AssembleOptions,
    pub max_region_variants: usize,
    /// Regions loaded and fitted at once. Peak memory grows with it: each
    /// region in flight holds its genotypes and one dense LD matrix per
    /// sample set.
    pub region_concurrency: usize,
    pub output: String,
    pub write_mode: WriteMode,
    /// Write each region's assembled inputs in the SuSiEx binary's format here.
    pub export_susiex_inputs: Option<String>,
    pub annotations: RunAnnotations,
    pub explicit: BTreeSet<String>,
    pub source: ParameterSource,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RegionAncestryReport {
    pub sample_set_id: String,
    pub n_gwas: u32,
    pub n_sumstat_rows: usize,
    pub n_panel: usize,
    pub n_maf_filtered: usize,
    pub n_present: usize,
    pub tau_sq: f64,
    pub sigma_sq: Option<f64>,
    pub n_low_case_emac: usize,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct RegionReport {
    pub region_id: String,
    /// `converged`, `diverged`, `max_iter_reached`, or `error`.
    pub status: String,
    pub error: Option<String>,
    pub n_variants: usize,
    pub n_sig: Option<usize>,
    pub iterations: Option<usize>,
    pub n_credible_sets: usize,
    pub elbo: Option<f64>,
    pub ancestries: Vec<RegionAncestryReport>,
}

#[derive(Debug, Clone, Serialize, PartialEq)]
pub struct SusiexSummary {
    pub run_id: String,
    pub gwas_output: String,
    pub phenotype: String,
    pub genetic_data: String,
    pub sample_sets: Vec<String>,
    pub zscore_source: String,
    pub sample_size: String,
    pub maf: f64,
    pub low_case_emac: f64,
    pub n_sig: usize,
    pub mult_step: bool,
    pub level: f64,
    pub min_purity: f64,
    pub pval_thresh: f64,
    pub max_iter: usize,
    pub tol: f64,
    pub max_region_variants: usize,
    pub n_regions: usize,
    pub n_regions_converged: usize,
    pub n_credible_sets: usize,
    pub regions: Vec<RegionReport>,
    pub table_rows: BTreeMap<String, u64>,
}

/// Fitted output of one region, kept until every region is done so each table
/// is written once.
#[derive(Default)]
struct Tables {
    credible_sets: Vec<CredibleSetRow>,
    cs_variants: Vec<CsVariantRow>,
    variant_ancestry: Vec<VariantAncestryRow>,
    variant_ancestry_lbf: Vec<VariantAncestryLbfRow>,
}

impl Tables {
    fn append(&mut self, mut other: Tables) {
        self.credible_sets.append(&mut other.credible_sets);
        self.cs_variants.append(&mut other.cs_variants);
        self.variant_ancestry.append(&mut other.variant_ancestry);
        self.variant_ancestry_lbf
            .append(&mut other.variant_ancestry_lbf);
    }
}

pub fn validate_request(request: &SusiexRequest) -> Result<(), FinemapError> {
    let invalid = |m: String| Err(FinemapError::Invalid(m));
    // One phenotype per run, so a skippable unit would be the whole run.
    WriteModeSupport {
        overwrite: true,
        append_skip_existing: false,
    }
    .admit(
        (),
        request.write_mode,
        "experimental finemap-susiex",
        "the fine-mapping tables",
    )
    .map_err(|e| FinemapError::Invalid(e.to_string()))?;
    if request.sample_sets.is_empty() {
        return invalid("at least one sample set is required".into());
    }
    let mut seen = BTreeSet::new();
    for s in &request.sample_sets {
        if !seen.insert(s.sample_set_id.as_str()) {
            return invalid(format!("sample set '{}' given twice", s.sample_set_id));
        }
    }
    if request.regions.is_empty() {
        return invalid("at least one --region is required".into());
    }
    let mut seen = BTreeSet::new();
    for region in &request.regions {
        if !seen.insert(region.id()) {
            return invalid(format!("region {region} given twice"));
        }
    }
    let p = &request.params;
    if !(p.level > 0.0 && p.level < 1.0) {
        return invalid(format!("--level must be in (0, 1), got {}", p.level));
    }
    if !(0.0..=1.0).contains(&p.min_purity) {
        return invalid(format!(
            "--min-purity must be in [0, 1], got {}",
            p.min_purity
        ));
    }
    if !(p.pval_thresh > 0.0 && p.pval_thresh <= 1.0) {
        return invalid(format!(
            "--pval-thresh must be in (0, 1], got {}",
            p.pval_thresh
        ));
    }
    if p.n_sig == 0 || p.max_iter == 0 || p.tol.is_nan() || p.tol <= 0.0 {
        return invalid("--n-sig, --max-iter and --tol must be positive".into());
    }
    if !(0.0..0.5).contains(&request.assemble.maf) {
        return invalid(format!(
            "--maf must be in [0, 0.5), got {}",
            request.assemble.maf
        ));
    }
    if request.max_region_variants == 0 {
        return invalid("--max-region-variants must be positive".into());
    }
    if request.region_concurrency == 0 {
        return invalid("--region-concurrency must be positive".into());
    }
    Ok(())
}

pub fn run_susiex(request: SusiexRequest) -> Result<SusiexSummary, FinemapError> {
    validate_request(&request)?;
    let report = parameter_report(&request)?;
    let session = RunSession::open(
        FINEMAP_SUSIEX_RUN,
        request.annotations.clone(),
        &request.output,
        request.write_mode,
    )?
    .with_parameter_report(report);
    let failed = summary(&request, String::new(), Vec::new(), BTreeMap::new());
    session.run(
        |session| -> Result<_, FinemapError> {
            let writers = TableWriters::open(&request)?;
            let (regions, tables) = execute(&request)?;
            let table_rows = writers.write(&tables)?;
            let out = summary(&request, session.run_id().to_string(), regions, table_rows);
            Ok((out.clone(), RunReport::ok(out)))
        },
        move || failed,
    )
}

fn execute(request: &SusiexRequest) -> Result<(Vec<RegionReport>, Tables), FinemapError> {
    let repo = ParquetGenotypeRepository::new(&request.genetic_data)
        .map_err(|e| FinemapError::io(&format!("open {}", request.genetic_data), e))?;
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    let master = Arc::clone(repo.sample_index());
    let storage = create_storage_backend(&request.gwas_output)
        .map_err(|e| FinemapError::io(&format!("open {}", request.gwas_output), e))?;

    let mut ancestries = Vec::with_capacity(request.sample_sets.len());
    for spec in &request.sample_sets {
        // Same intersection GWAS applies to a sample file: ids the dataset
        // does not carry are not part of the cohort.
        let ld_samples = match &spec.sample_ids {
            None => LdSampleSubset::all(&master),
            Some(ids) => {
                let known: Vec<String> = ids
                    .iter()
                    .filter(|id| master.get_index(id).is_some())
                    .cloned()
                    .collect();
                if known.len() < ids.len() {
                    warn!(
                        "sample set '{}': {} of {} ids are not in the genotype dataset and are not used for LD",
                        spec.sample_set_id,
                        ids.len() - known.len(),
                        ids.len()
                    );
                }
                LdSampleSubset::from_ids(&known, &master)
                    .map_err(|e| FinemapError::Invalid(e.to_string()))?
            }
        };
        if ld_samples.n_samples() < 2 {
            return Err(FinemapError::Invalid(format!(
                "sample set '{}' has {} samples in {}",
                spec.sample_set_id,
                ld_samples.n_samples(),
                request.genetic_data
            )));
        }
        let sumstats = GwasParquetSumstatSource::discover(
            &request.gwas_output,
            storage.as_ref(),
            &spec.sample_set_id,
            &request.phenotype,
            Some(&request.phenotype),
        )
        .map_err(|e| FinemapError::io("discover GWAS output", e))?;
        ancestries.push(Ancestry {
            sample_set_id: spec.sample_set_id.clone(),
            sumstats: Box::new(sumstats) as Box<dyn SumstatSource>,
            ld_samples,
        });
    }

    let phenotype: Arc<str> = Arc::from(request.phenotype.as_str());
    let n_regions = request.regions.len();
    let outcomes = map_concurrent(n_regions, request.region_concurrency, |i| {
        let region = &request.regions[i];
        info!("finemap-susiex: region {region} ({} of {n_regions})", i + 1);
        fine_map_region(request, region, &ancestries, &repo, coding, &phenotype)
    });
    let mut tables = Tables::default();
    let mut reports = Vec::with_capacity(n_regions);
    for outcome in outcomes {
        let (report, region_tables) = outcome?;
        reports.push(report);
        tables.append(region_tables);
    }
    Ok((reports, tables))
}

/// `f(0..n)` on up to `workers` threads, results in index order.
///
/// Workers are plain threads, so the rayon work inside `f` (genotype stats, LD)
/// shares the global pool across the regions in flight, while each region's
/// serial steps (summary-statistic reads, the fit) overlap one another.
fn map_concurrent<T: Send>(n: usize, workers: usize, f: impl Fn(usize) -> T + Sync) -> Vec<T> {
    let next = AtomicUsize::new(0);
    let slots: Vec<Mutex<Option<T>>> = (0..n).map(|_| Mutex::new(None)).collect();
    std::thread::scope(|scope| {
        for _ in 0..workers.clamp(1, n.max(1)) {
            scope.spawn(|| loop {
                let i = next.fetch_add(1, Ordering::Relaxed);
                if i >= n {
                    break;
                }
                let out = f(i);
                *slots[i].lock().unwrap_or_else(|e| e.into_inner()) = Some(out);
            });
        }
    });
    slots
        .into_iter()
        .map(|slot| {
            slot.into_inner()
                .unwrap_or_else(|e| e.into_inner())
                .expect("every index is claimed by a worker")
        })
        .collect()
}

/// Load, fit and tabulate one region. A region that cannot be loaded is
/// reported, not fatal; a failed input export is fatal.
fn fine_map_region(
    request: &SusiexRequest,
    region: &Region,
    ancestries: &[Ancestry],
    repo: &ParquetGenotypeRepository,
    coding: DatasetGenotypeCoding,
    phenotype: &Arc<str>,
) -> Result<(RegionReport, Tables), FinemapError> {
    let started = Instant::now();
    let assembled = match load_region(
        region,
        ancestries,
        repo,
        coding,
        &request.assemble,
        request.max_region_variants,
    ) {
        Ok(assembled) => assembled,
        Err(error) => {
            warn!("finemap-susiex: region {region} skipped: {error}");
            return Ok((error_report(region, error.to_string()), Tables::default()));
        }
    };
    let loaded = started.elapsed();
    for ancestry in &assembled.ancestries {
        if ancestry.n_nonfinite_z > 0 {
            warn!(
                "finemap-susiex: region {region}, sample set '{}': dropped {} rows whose z is not finite (NaN p-value?)",
                ancestry.sample_set_id, ancestry.n_nonfinite_z
            );
        }
        if !ancestry.low_case_emac.is_empty() {
            warn!(
                "finemap-susiex: region {region}, sample set '{}': {} variants below --low-case-emac {} (e.g. {})",
                ancestry.sample_set_id,
                ancestry.low_case_emac.len(),
                request.assemble.low_case_emac,
                ancestry.low_case_emac[0]
            );
        }
    }
    if let Some(dir) = &request.export_susiex_inputs {
        let dir = PathBuf::from(dir).join(region_dir_name(region));
        write_susiex_inputs(&dir, region, &assembled)
            .map_err(|e| FinemapError::io(&format!("export {}", dir.display()), e))?;
    }
    let fit_started = Instant::now();
    let result = fit(&assembled.inputs, &request.params);
    info!(
        "finemap-susiex: region {region}: {} variants, loaded in {:.1}s, fit in {:.1}s",
        assembled.variants.len(),
        loaded.as_secs_f64(),
        fit_started.elapsed().as_secs_f64()
    );
    let region_id: Arc<str> = Arc::from(region.id().as_str());
    let mut tables = Tables::default();
    collect_rows(phenotype, &region_id, &assembled, &result, &mut tables);
    Ok((region_report(region, &assembled, &result), tables))
}

/// Filesystem-safe directory name for a region's exported inputs.
pub fn region_dir_name(region: &Region) -> String {
    format!("{}_{}_{}", region.chrom, region.start, region.end)
}

fn error_report(region: &Region, error: String) -> RegionReport {
    RegionReport {
        region_id: region.id(),
        status: "error".into(),
        error: Some(error),
        n_variants: 0,
        n_sig: None,
        iterations: None,
        n_credible_sets: 0,
        elbo: None,
        ancestries: Vec::new(),
    }
}

fn region_report(region: &Region, assembled: &AssembledRegion, result: &SusiexFit) -> RegionReport {
    let finite = |v: f64| v.is_finite().then_some(v);
    RegionReport {
        region_id: region.id(),
        status: result.status.as_str().into(),
        error: None,
        n_variants: assembled.variants.len(),
        n_sig: Some(result.n_sig),
        iterations: Some(result.iterations),
        n_credible_sets: result.credible_sets.len(),
        elbo: finite(result.elbo),
        ancestries: assembled
            .ancestries
            .iter()
            .enumerate()
            .map(|(k, a)| RegionAncestryReport {
                sample_set_id: a.sample_set_id.clone(),
                n_gwas: a.n_gwas,
                n_sumstat_rows: a.n_sumstat_rows,
                n_panel: a.n_panel,
                n_maf_filtered: a.n_maf_filtered,
                n_present: a.n_present,
                tau_sq: assembled.inputs.tau_sq()[k],
                sigma_sq: finite(result.sigma_sq[k]),
                n_low_case_emac: a.low_case_emac.len(),
            })
            .collect(),
    }
}

fn collect_rows(
    phenotype: &Arc<str>,
    region_id: &Arc<str>,
    assembled: &AssembledRegion,
    result: &SusiexFit,
    tables: &mut Tables,
) {
    if result.status != FitStatus::Converged {
        return;
    }
    let sample_sets: Vec<Arc<str>> = assembled
        .ancestries
        .iter()
        .map(|a| Arc::from(a.sample_set_id.as_str()))
        .collect();
    let stats = |k: usize, j: usize| -> AncestryVariantStats {
        let gwas = assembled.gwas[k][j];
        let panel = assembled.panel_stats[k][j];
        let present = assembled.inputs.is_present(k, j);
        AncestryVariantStats {
            sample_set_id: Arc::clone(&sample_sets[k]),
            beta: gwas.map(|g| g.beta),
            standard_error: gwas.map(|g| g.se),
            p_value: gwas.map(|g| g.p_value),
            z: present.then(|| assembled.z[k][j]),
            n_samples: gwas.map(|g| g.n_samples),
            aaf: panel.map(|s| s.alt_freq),
            maf: panel.map(|s| s.alt_freq.min(1.0 - s.alt_freq)),
            mac: panel.map(|s| s.minor_allele_count),
            in_ld_panel: assembled.in_panel[k][j],
            present,
        }
    };
    for (j, v) in assembled.variants.iter().enumerate() {
        for k in 0..sample_sets.len() {
            tables.variant_ancestry.push(VariantAncestryRow {
                phenotype_id: Arc::clone(phenotype),
                region_id: Arc::clone(region_id),
                variant_id: Arc::clone(&v.variant_id),
                chrom: Arc::clone(&v.chrom),
                position: v.position,
                ref_allele: Arc::clone(&v.ref_allele),
                alt_allele: Arc::clone(&v.alt_allele),
                overall_pip: result.pip[j],
                stats: stats(k, j),
            });
        }
    }
    for (i, cs) in result.credible_sets.iter().enumerate() {
        let cs_id = (i + 1) as u32;
        let lead_j = cs.variants[cs.max_member];
        let lead = &assembled.variants[lead_j];
        tables.credible_sets.push(CredibleSetRow {
            phenotype_id: Arc::clone(phenotype),
            region_id: Arc::clone(region_id),
            cs_id,
            cs_length: cs.variants.len() as u32,
            purity: cs.purity,
            max_pip_variant_id: Arc::clone(&lead.variant_id),
            max_pip_position: lead.position,
            max_pip: cs.cs_pip[cs.max_member],
            min_p_value: cs.min_p_value,
            n_sig: result.n_sig as u32,
            ancestries: sample_sets
                .iter()
                .enumerate()
                .map(|(k, sample_set_id)| {
                    let lead_gwas = assembled.gwas[k][lead_j];
                    CredibleSetAncestry {
                        sample_set_id: Arc::clone(sample_set_id),
                        posthoc_prob: cs.posthoc.as_ref().map(|p| p[k]),
                        min_p_value: cs.min_p_value_by_ancestry[k],
                        lead_beta: lead_gwas.map(|g| g.beta),
                        lead_standard_error: lead_gwas.map(|g| g.se),
                        lead_p_value: lead_gwas.map(|g| g.p_value),
                        lead_aaf: assembled.panel_stats[k][lead_j].map(|s| s.alt_freq),
                    }
                })
                .collect(),
        });
        for (&j, &cs_pip) in cs.variants.iter().zip(&cs.cs_pip) {
            let v = &assembled.variants[j];
            for k in 0..sample_sets.len() {
                tables.cs_variants.push(CsVariantRow {
                    phenotype_id: Arc::clone(phenotype),
                    region_id: Arc::clone(region_id),
                    cs_id,
                    variant_id: Arc::clone(&v.variant_id),
                    chrom: Arc::clone(&v.chrom),
                    position: v.position,
                    ref_allele: Arc::clone(&v.ref_allele),
                    alt_allele: Arc::clone(&v.alt_allele),
                    cs_pip,
                    overall_pip: result.pip[j],
                    log_bf: cs.log_bf[k][j],
                    stats: stats(k, j),
                });
            }
        }
        for (j, v) in assembled.variants.iter().enumerate() {
            for (k, sample_set_id) in sample_sets.iter().enumerate() {
                tables.variant_ancestry_lbf.push(VariantAncestryLbfRow {
                    phenotype_id: Arc::clone(phenotype),
                    region_id: Arc::clone(region_id),
                    cs_id,
                    variant_id: Arc::clone(&v.variant_id),
                    sample_set_id: Arc::clone(sample_set_id),
                    cs_pip: cs.alpha[j],
                    log_bf: cs.log_bf[k][j],
                });
            }
        }
    }
}

/// One open partition writer per table. Opening applies the write mode, so
/// existing output is refused (or cleared, under overwrite) before any region
/// is fitted.
struct TableWriters {
    credible_sets: RollingShardWriter,
    cs_variants: RollingShardWriter,
    variant_ancestry: RollingShardWriter,
    variant_ancestry_lbf: RollingShardWriter,
}

impl TableWriters {
    fn open(request: &SusiexRequest) -> Result<Self, FinemapError> {
        Ok(Self {
            credible_sets: open_writer::<CredibleSetRow>(request, CREDIBLE_SETS_TABLE)?,
            cs_variants: open_writer::<CsVariantRow>(request, CS_VARIANTS_TABLE)?,
            variant_ancestry: open_writer::<VariantAncestryRow>(request, VARIANT_ANCESTRY_TABLE)?,
            variant_ancestry_lbf: open_writer::<VariantAncestryLbfRow>(
                request,
                VARIANT_ANCESTRY_LBF_TABLE,
            )?,
        })
    }

    fn write(self, tables: &Tables) -> Result<BTreeMap<String, u64>, FinemapError> {
        Ok(BTreeMap::from([
            (
                CREDIBLE_SETS_TABLE.to_string(),
                write_rows(
                    self.credible_sets,
                    CREDIBLE_SETS_TABLE,
                    &tables.credible_sets,
                )?,
            ),
            (
                CS_VARIANTS_TABLE.to_string(),
                write_rows(self.cs_variants, CS_VARIANTS_TABLE, &tables.cs_variants)?,
            ),
            (
                VARIANT_ANCESTRY_TABLE.to_string(),
                write_rows(
                    self.variant_ancestry,
                    VARIANT_ANCESTRY_TABLE,
                    &tables.variant_ancestry,
                )?,
            ),
            (
                VARIANT_ANCESTRY_LBF_TABLE.to_string(),
                write_rows(
                    self.variant_ancestry_lbf,
                    VARIANT_ANCESTRY_LBF_TABLE,
                    &tables.variant_ancestry_lbf,
                )?,
            ),
        ]))
    }
}

fn open_writer<T: ArrowResultRecord>(
    request: &SusiexRequest,
    table: &str,
) -> Result<RollingShardWriter, FinemapError> {
    let root = format!("{}/{table}", request.output.trim_end_matches('/'));
    let storage = create_storage_backend(&root).map_err(|e| FinemapError::io(&root, e))?;
    PartitionedShardSink::create_with_mode(
        &root,
        storage,
        PARTITION_COLUMN,
        T::schema(),
        ParquetWriteOptions::default(),
        1_000_000,
        request.write_mode,
    )
    .and_then(|sink| sink.partition_writer(&request.phenotype))
    .map_err(|e| FinemapError::io(table, e))
}

fn write_rows<T: ArrowResultRecord>(
    mut writer: RollingShardWriter,
    table: &str,
    records: &[T],
) -> Result<u64, FinemapError> {
    if !records.is_empty() {
        let batch = T::populate_record_batch(records, &T::schema())
            .map_err(|e| FinemapError::io(table, e))?;
        writer
            .append_batch(&batch)
            .map_err(|e| FinemapError::io(table, e))?;
    }
    writer.finish().map_err(|e| FinemapError::io(table, e))?;
    Ok(records.len() as u64)
}

fn summary(
    request: &SusiexRequest,
    run_id: String,
    regions: Vec<RegionReport>,
    table_rows: BTreeMap<String, u64>,
) -> SusiexSummary {
    let p = &request.params;
    SusiexSummary {
        run_id,
        gwas_output: request.gwas_output.clone(),
        phenotype: request.phenotype.clone(),
        genetic_data: request.genetic_data.clone(),
        sample_sets: request
            .sample_sets
            .iter()
            .map(|s| s.sample_set_id.clone())
            .collect(),
        zscore_source: request.assemble.z_source.as_str().into(),
        sample_size: request.assemble.sample_size.as_str().into(),
        maf: request.assemble.maf,
        low_case_emac: request.assemble.low_case_emac,
        n_sig: p.n_sig,
        mult_step: p.mult_step,
        level: p.level,
        min_purity: p.min_purity,
        pval_thresh: p.pval_thresh,
        max_iter: p.max_iter,
        tol: p.tol,
        max_region_variants: request.max_region_variants,
        n_regions: request.regions.len(),
        n_regions_converged: regions.iter().filter(|r| r.status == "converged").count(),
        n_credible_sets: regions.iter().map(|r| r.n_credible_sets).sum(),
        regions,
        table_rows,
    }
}

pub fn parameter_report(request: &SusiexRequest) -> Result<ParameterReport, FinemapError> {
    let p = &request.params;
    let a = &request.assemble;
    let entries: Vec<(&str, Value)> = vec![
        ("gwas_output", json!(request.gwas_output)),
        ("phenotype", json!(request.phenotype)),
        ("genetic_data", json!(request.genetic_data)),
        (
            "sample_set",
            json!(request
                .sample_sets
                .iter()
                .map(|s| &s.sample_set_id)
                .collect::<Vec<_>>()),
        ),
        (
            "region",
            json!(request.regions.iter().map(Region::id).collect::<Vec<_>>()),
        ),
        ("output", json!(request.output)),
        ("n_sig", json!(p.n_sig)),
        ("level", json!(p.level)),
        ("min_purity", json!(p.min_purity)),
        ("pval_thresh", json!(p.pval_thresh)),
        ("max_iter", json!(p.max_iter)),
        ("tol", json!(p.tol)),
        ("mult_step", json!(p.mult_step)),
        ("maf", json!(a.maf)),
        ("zscore_source", json!(a.z_source.as_str())),
        ("sample_size", json!(a.sample_size.as_str())),
        ("low_case_emac", json!(a.low_case_emac)),
        ("max_region_variants", json!(request.max_region_variants)),
        ("region_concurrency", json!(request.region_concurrency)),
        ("export_susiex_inputs", json!(request.export_susiex_inputs)),
        ("write_mode", json!(request.write_mode.to_string())),
    ];
    let mut builder = ParameterReportBuilder::new();
    for (name, value) in entries {
        builder = if request.explicit.contains(name) {
            builder.explicit(name, ParameterKind::Parameter, value, request.source)
        } else {
            builder.defaulted(name, ParameterKind::Parameter, value)
        }
        .map_err(|e| FinemapError::io("parameter report", e))?;
    }
    builder
        .build()
        .map_err(|e| FinemapError::io("parameter report", e))
}

#[cfg(test)]
mod tests {
    use super::*;

    fn request() -> SusiexRequest {
        SusiexRequest {
            gwas_output: "/results/gwas".into(),
            phenotype: "ldl".into(),
            genetic_data: "/data/cohort.roar".into(),
            sample_sets: ["EUR", "AFR"]
                .iter()
                .map(|id| SampleSetSpec {
                    sample_set_id: id.to_string(),
                    sample_ids: Some(vec!["s1".into(), "s2".into()]),
                })
                .collect(),
            regions: vec![
                "1:1000000-1500000".parse().unwrap(),
                "2:10-20".parse().unwrap(),
            ],
            params: SusiexParams::default(),
            assemble: AssembleOptions::default(),
            max_region_variants: 10_000,
            region_concurrency: 4,
            output: "/results/finemap-susiex".into(),
            write_mode: WriteMode::ErrorIfExists,
            export_susiex_inputs: None,
            annotations: RunAnnotations::default(),
            explicit: BTreeSet::from(["gwas_output".to_string(), "phenotype".to_string()]),
            source: ParameterSource::Cli,
        }
    }

    fn converged_region() -> RegionReport {
        RegionReport {
            region_id: "1:1000000-1500000".into(),
            status: "converged".into(),
            error: None,
            n_variants: 1_204,
            n_sig: Some(5),
            iterations: Some(7),
            n_credible_sets: 2,
            elbo: Some(-123_456.5),
            ancestries: vec![
                RegionAncestryReport {
                    sample_set_id: "EUR".into(),
                    n_gwas: 300_000,
                    n_sumstat_rows: 1_150,
                    n_panel: 1_100,
                    n_maf_filtered: 40,
                    n_present: 1_090,
                    tau_sq: 0.0016,
                    sigma_sq: Some(0.998),
                    n_low_case_emac: 0,
                },
                RegionAncestryReport {
                    sample_set_id: "AFR".into(),
                    n_gwas: 40_000,
                    n_sumstat_rows: 1_190,
                    n_panel: 1_180,
                    n_maf_filtered: 5,
                    n_present: 1_170,
                    tau_sq: 0.0009,
                    sigma_sq: Some(1.001),
                    n_low_case_emac: 3,
                },
            ],
        }
    }

    #[test]
    fn finemap_susiex_golden_sidecars() {
        let request = request();
        let regions = vec![
            converged_region(),
            error_report(
                &request.regions[1],
                "no variant in the region has both LD and summary statistics in any sample set"
                    .into(),
            ),
        ];
        let table_rows = BTreeMap::from([
            (CREDIBLE_SETS_TABLE.to_string(), 2),
            (CS_VARIANTS_TABLE.to_string(), 18),
            (VARIANT_ANCESTRY_TABLE.to_string(), 2_408),
            (VARIANT_ANCESTRY_LBF_TABLE.to_string(), 4_816),
        ]);
        let completed_summary = summary(&request, "fixture-completed".into(), regions, table_rows);
        assert_eq!(completed_summary.n_regions_converged, 1);
        assert_eq!(completed_summary.n_credible_sets, 2);
        let golden = empiroar_run_metadata_conformance::Golden::new(
            "finemap-susiex",
            FINEMAP_SUSIEX_RUN,
            include_str!("../../../empiroar/schemas/finemap_susiex_run_metadata.schema.json"),
        )
        .with_parameter_report(parameter_report(&request).unwrap());
        let completed = golden.completed(RunReport::ok(completed_summary));
        assert_eq!(completed["status"], "ok");
        let failed =
            golden.failed(|| summary(&request, String::new(), Vec::new(), BTreeMap::new()));
        assert_eq!(failed["analysis_specific"]["n_regions"], 2);
    }

    #[test]
    fn requests_with_bad_bounds_are_refused() {
        let mut bad = request();
        bad.params.level = 1.0;
        assert!(validate_request(&bad).is_err());
        let mut dup = request();
        dup.sample_sets.push(dup.sample_sets[0].clone());
        assert!(validate_request(&dup).is_err());
        let mut twice = request();
        twice.regions.push(twice.regions[0].clone());
        assert!(validate_request(&twice).is_err());
        let mut serial_zero = request();
        serial_zero.region_concurrency = 0;
        assert!(validate_request(&serial_zero).is_err());
        assert!(validate_request(&request()).is_ok());
    }

    #[test]
    fn concurrent_regions_come_back_in_input_order() {
        for workers in [1, 3, 64] {
            let out = map_concurrent(50, workers, |i| {
                std::thread::sleep(std::time::Duration::from_micros(
                    ((50 - i) * 37 % 400) as u64,
                ));
                i * i
            });
            assert_eq!(
                out,
                (0..50).map(|i| i * i).collect::<Vec<_>>(),
                "{workers} workers"
            );
        }
        assert!(map_concurrent(0, 4, |i| i).is_empty());
    }
}
