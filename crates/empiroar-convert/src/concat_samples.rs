//! Sample-axis concatenation of roar datasets, or of one BGEN per sample set.
//!
//! Each input is opened once and shared. The default join requires the same
//! variant rows in every input: `next_batch` reads that chromosome-local
//! window from every input. `--concat-outer` builds a per-chromosome union of
//! site keys and, for a cohort that lacks a site, stores that cohort's sample
//! span as missing. Either way each present row is decoded to parquet-ALT,
//! shifted by the prefix sample count, and concatenated. Minor-allele encoding
//! of the merged cohort is applied by the existing convert wrapper, not here.

use std::collections::HashMap;
use std::error::Error;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use croaring::Bitmap;
use empiroar_bgen::{BgenGenotypeSource, BgenIngestPlan, BgenPlanOptions};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{DatasetGenotypeCoding, VariantOrientation};
use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, IdentityColumns, ParquetGenotypeRepository,
};
use empiroar_genotype_io::parquet_utils::{
    make_genotypes_schema, resolve_chromosome_subset,
    write_chrom_partitions_with_mappings_with_storage, write_metadata_run_metrics_with_storage,
    DatasetCodingMetadata, GenotypeBatch, GenotypeBatchSource, MetadataContribution,
    OrientedVariantRow, ParquetSerializingSource, RoarGenotypeSource, VariantMetadata,
};
use empiroar_runtime::resource_profile::{ResourceProfileConfig, ResourceProfileSession};
use empiroar_storage::AdmittedWritePlan;
use log::{info, warn};

use crate::convert::wrap_with_minor_encoding;
use crate::optimize_layout::LayoutOptimization;
use crate::run::{ConvertConfig, ConvertOutputPlan};
use crate::sharded_write::PlannedWrites;
use empiroar_genotype_io::parquet_utils::chromosome_write_plan::commit_replacing;

const COLLISION_ID_LIMIT: usize = 8;

/// How variant rows across cohorts are combined.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ConcatJoin {
    /// Every cohort must contain the same sites. A private site is an error.
    Inner,
    /// A site present in any cohort is kept. A cohort that lacks it contributes
    /// a missing bitmap over its sample span.
    Outer,
}

/// One site in one input, in that input's chromosome-local order.
#[derive(Debug, Clone)]
struct IndexedSite {
    ordinal: usize,
    pos: u32,
    ref_allele: String,
    alt_allele: String,
    id: String,
}

/// Sites of one chromosome in one input.
///
/// `sites` stays in chromosome-local ordinal order. `by_key` is the same
/// sites sorted by `(pos, ref, alt)` so the outer-join merge can walk them
/// without assuming the file stored alleles in that order.
#[derive(Clone)]
struct ChromIndex {
    sites: Vec<IndexedSite>,
    by_key: Vec<usize>,
}

impl ChromIndex {
    fn new(sites: Vec<IndexedSite>) -> Result<Self, String> {
        for pair in sites.windows(2) {
            if pair[1].pos < pair[0].pos {
                return Err(format!(
                    "position {} follows {} within one chromosome. Re-export the cohort with \
                     positions non-decreasing on each chromosome before concatenating.",
                    pair[1].pos, pair[0].pos
                ));
            }
        }
        let mut by_key: Vec<usize> = (0..sites.len()).collect();
        by_key.sort_by(|&left, &right| {
            sites[left]
                .pos
                .cmp(&sites[right].pos)
                .then_with(|| sites[left].ref_allele.cmp(&sites[right].ref_allele))
                .then_with(|| sites[left].alt_allele.cmp(&sites[right].alt_allele))
                .then_with(|| sites[left].ordinal.cmp(&sites[right].ordinal))
        });
        Ok(Self { sites, by_key })
    }
}

/// One output site: which inputs have it, and the metadata of the first that does.
struct UnionSite {
    key: String,
    metadata: VariantMetadata,
    /// `Some(local ordinal)` when that input contains the site.
    present: Vec<Option<usize>>,
}

/// One opened cohort, plus the global sample-index offset of its local index 0.
struct ConcatInput {
    path: String,
    source: Arc<dyn GenotypeBatchSource + Send + Sync>,
    offset: i64,
    n_samples: u32,
    coding: DatasetGenotypeCoding,
    /// Per-chromosome site keys. Built for both joins: the inner join compares
    /// them up front, and the outer join uses them to decide which cohort is
    /// missing at each output site.
    index: HashMap<String, ChromIndex>,
}

/// Streaming source that concatenates cohort windows on the sample axis.
pub struct ConcatSamplesSource {
    inputs: Vec<ConcatInput>,
    chromosomes: Vec<String>,
    sample_ids: Vec<String>,
    join: ConcatJoin,
    /// Output sites per chromosome. Empty for the inner join, which uses each
    /// input's own ordinal space.
    union: HashMap<String, Vec<UnionSite>>,
    /// The first input's coding with the merged `hard_calls`; the inputs are
    /// checked to agree on the rest.
    coding: DatasetCodingMetadata,
}

impl ConcatSamplesSource {
    /// Open roar `paths` in order and check the sample-axis contract.
    ///
    /// `chromosomes`, when non-empty, is the requested subset. The inner join
    /// requires every input to contain each requested chromosome. The outer
    /// join writes a requested chromosome that any input contains, and fills
    /// the others as missing.
    pub fn open(
        paths: &[String],
        block_size: usize,
        chromosomes: Option<&[String]>,
        outer: bool,
    ) -> Result<Self, Box<dyn Error>> {
        if paths.len() < 2 {
            return Err(too_few_cohorts("roar datasets").into());
        }
        reject_duplicate_paths(paths)?;

        let block_size = block_size.max(1);
        let mut opened = Vec::with_capacity(paths.len());
        for path in paths {
            let source = RoarGenotypeSource::new(path, block_size)
                .map_err(|err| format!("--concat-samples failed to open '{path}': {err}"))?;
            let dataset = source.repository().metadata.coding();
            let coding = DatasetGenotypeCoding::from_dataset_metadata(
                dataset.minor_allele_encoded,
                dataset.reference_used,
            );
            let roar_format_version = source.repository().metadata.roar_format_version;
            let sample_ids = source.repository().metadata.sample_ids.clone();
            opened.push(OpenedCohort {
                path: path.clone(),
                source: Arc::new(source),
                coding,
                dataset,
                roar_format_version: Some(roar_format_version),
                sample_ids,
                prepared_index: None,
            });
        }
        Self::from_opened(opened, chromosomes, outer)
    }

    fn from_opened(
        opened: Vec<OpenedCohort>,
        chromosomes: Option<&[String]>,
        outer: bool,
    ) -> Result<Self, Box<dyn Error>> {
        let join = if outer {
            ConcatJoin::Outer
        } else {
            ConcatJoin::Inner
        };
        let mut inputs = Vec::with_capacity(opened.len());
        let mut sample_ids = Vec::new();
        let mut offset: i64 = 0;
        for cohort in &opened {
            let n_samples_usize = cohort.sample_ids.len();
            let n_samples = u32::try_from(n_samples_usize).map_err(|_| {
                format!(
                    "--concat-samples: '{}' has {n_samples_usize} samples, which exceeds \
                     u32::MAX",
                    cohort.path
                )
            })?;
            inputs.push(ConcatInput {
                path: cohort.path.clone(),
                source: Arc::clone(&cohort.source),
                offset,
                n_samples,
                coding: cohort.coding,
                index: HashMap::new(),
            });
            offset =
                offset
                    .checked_add(i64::from(n_samples))
                    .ok_or_else(|| -> Box<dyn Error> {
                        format!(
                        "--concat-samples: combined sample count exceeds the bitmap offset range \
                         at '{}'",
                        cohort.path
                    )
                        .into()
                    })?;
            sample_ids.extend(cohort.sample_ids.iter().cloned());
        }

        check_shared_metadata(&opened)?;
        let hard_calls = shared_hard_calls(&opened)?;
        reject_shared_sample_ids(&opened)?;

        let requested = chromosomes.filter(|names| !names.is_empty());
        let chromosomes = resolve_chromosomes(&inputs, requested, join)?;
        for (input, cohort) in inputs.iter_mut().zip(opened.iter()) {
            input.index = match cohort.prepared_index.clone() {
                Some(index) => index,
                None => index_roar_sites(&cohort.path, &chromosomes)?,
            };
        }
        if join == ConcatJoin::Inner {
            check_inner_keys(&inputs, &chromosomes)?;
        }
        let union = if join == ConcatJoin::Outer {
            build_union(&inputs, &chromosomes)?
        } else {
            HashMap::new()
        };
        if chromosomes.iter().all(|chrom| match join {
            ConcatJoin::Inner => inputs[0].source.get_variants_per_chrom(chrom) == 0,
            ConcatJoin::Outer => union.get(chrom).is_none_or(|sites| sites.is_empty()),
        }) {
            return Err(
                "--concat-samples: nothing to concatenate (the chromosome list has zero variants)"
                    .into(),
            );
        }
        log_join(join, &inputs, &chromosomes, &union);

        let first = &opened[0];
        Ok(Self {
            inputs,
            chromosomes,
            sample_ids,
            join,
            union,
            coding: first.dataset.with_hard_calls(hard_calls),
        })
    }

    fn coding(&self) -> DatasetCodingMetadata {
        self.coding
    }

    /// Sites each input stored as missing. Zero for every input on the inner join.
    ///
    /// Counted from the union index, not from the write. The writer calls
    /// `next_batch` concurrently, so a counter incremented there would race
    /// and would also count a site once per retry of a window.
    fn missing_fill_counts(&self) -> Vec<(String, u64)> {
        self.inputs
            .iter()
            .enumerate()
            .map(|(input_index, input)| {
                let filled = if self.join == ConcatJoin::Outer {
                    self.union
                        .values()
                        .map(|sites| {
                            sites
                                .iter()
                                .filter(|site| site.present[input_index].is_none())
                                .count()
                        })
                        .sum::<usize>() as u64
                } else {
                    0
                };
                (input.path.clone(), filled)
            })
            .collect()
    }
}

/// A cohort after its source is open, before sample offsets are assigned.
struct OpenedCohort {
    path: String,
    source: Arc<dyn GenotypeBatchSource + Send + Sync>,
    coding: DatasetGenotypeCoding,
    /// The coding contract `metadata.json` states for this cohort.
    dataset: DatasetCodingMetadata,
    roar_format_version: Option<u32>,
    sample_ids: Vec<String>,
    /// Site keys already collected while the source was planned. Roar leaves
    /// this empty and indexes from parquet identity columns when the join is
    /// outer. BGEN fills it during the scan-backed plan, for both joins.
    prepared_index: Option<HashMap<String, ChromIndex>>,
}

impl GenotypeBatchSource for ConcatSamplesSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        if count == 0 || !self.chromosomes.iter().any(|name| name == chrom) {
            return Ok(GenotypeBatch::default());
        }
        match self.join {
            ConcatJoin::Inner => self.next_inner_batch(chrom, start, count),
            ConcatJoin::Outer => self.next_outer_batch(chrom, start, count),
        }
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.chromosomes.clone()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        if !self.chromosomes.iter().any(|name| name == chrom) {
            return 0;
        }
        match self.join {
            ConcatJoin::Inner => self.inputs[0].source.get_variants_per_chrom(chrom),
            ConcatJoin::Outer => self.union.get(chrom).map(|sites| sites.len()).unwrap_or(0),
        }
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.sample_ids.clone()
    }

    fn hard_calls(&self) -> Option<HardCallRule> {
        self.coding.hard_calls
    }
}

impl ConcatSamplesSource {
    fn next_inner_batch(
        &self,
        chrom: &str,
        start: usize,
        count: usize,
    ) -> io::Result<GenotypeBatch> {
        // The open-time check already required the same keys. Fetch by the
        // matched local ordinal so two cohorts that stored the same alleles in
        // a different file order still shift the matching site.
        let sites = inner_window_sites(&self.inputs, chrom, start, count)?;
        if sites.is_empty() {
            return Ok(GenotypeBatch::default());
        }
        let mut fetched: Vec<HashMap<usize, OrientedVariantRow>> =
            Vec::with_capacity(self.inputs.len());
        for (input_index, input) in self.inputs.iter().enumerate() {
            fetched.push(fetch_present_runs(input, chrom, &sites, input_index)?);
        }

        let mut merged = Vec::with_capacity(sites.len());
        for (row_index, site) in sites.iter().enumerate() {
            let mut windows = Vec::with_capacity(self.inputs.len());
            for (input_index, input) in self.inputs.iter().enumerate() {
                let local = site.present[input_index].ok_or_else(|| {
                    io::Error::other(format!(
                        "--concat-samples: '{}' lacks {chrom} key {} on the inner join",
                        input.path, site.key
                    ))
                })?;
                let row = fetched[input_index].get(&local).ok_or_else(|| {
                    io::Error::other(format!(
                        "--concat-samples: '{}' did not return {chrom} local ordinal {local} \
                         for key {}",
                        input.path, site.key
                    ))
                })?;
                windows.push(row);
            }
            merged.push(merge_aligned_row(
                &self.inputs,
                &windows,
                chrom,
                start + row_index,
                site,
            )?);
        }
        Ok(GenotypeBatch::new(merged))
    }

    fn next_outer_batch(
        &self,
        chrom: &str,
        start: usize,
        count: usize,
    ) -> io::Result<GenotypeBatch> {
        let Some(sites) = self.union.get(chrom) else {
            return Ok(GenotypeBatch::default());
        };
        if start >= sites.len() {
            return Ok(GenotypeBatch::default());
        }
        let end = (start + count).min(sites.len());
        let window = &sites[start..end];

        // One fetch per input per contiguous run of local ordinals. A cohort
        // that lacks the whole window contributes nothing and is filled below.
        let mut fetched: Vec<HashMap<usize, OrientedVariantRow>> =
            Vec::with_capacity(self.inputs.len());
        for (input_index, input) in self.inputs.iter().enumerate() {
            fetched.push(fetch_present_runs(input, chrom, window, input_index)?);
        }

        let mut merged = Vec::with_capacity(window.len());
        for (row_index, site) in window.iter().enumerate() {
            let ordinal = start + row_index;
            let mut hets = Vec::with_capacity(self.inputs.len());
            let mut alt_homs = Vec::with_capacity(self.inputs.len());
            let mut missings = Vec::with_capacity(self.inputs.len());
            for (input_index, input) in self.inputs.iter().enumerate() {
                match site.present[input_index] {
                    Some(local) => {
                        let row = fetched[input_index].get(&local).ok_or_else(|| {
                            io::Error::other(format!(
                                "--concat-samples: '{}' did not return {chrom} local ordinal \
                                 {local} for key {}",
                                input.path, site.key
                            ))
                        })?;
                        check_present_row(input, row, site, chrom, ordinal)?;
                        let shifted =
                            decode_and_shift(input, row.genotype(), chrom, ordinal, &site.key)?;
                        hets.push(shifted.0);
                        alt_homs.push(shifted.1);
                        missings.push(shifted.2);
                    }
                    None => {
                        hets.push(Bitmap::new());
                        alt_homs.push(Bitmap::new());
                        missings.push(missing_span(input.offset, input.n_samples)?);
                    }
                }
            }
            let hets = combine_shifted(&hets, "hets", chrom, ordinal, &site.key, &self.inputs)?;
            let alt_homs = combine_shifted(
                &alt_homs,
                "encoded_homs",
                chrom,
                ordinal,
                &site.key,
                &self.inputs,
            )?;
            let missings = combine_shifted(
                &missings,
                "missings",
                chrom,
                ordinal,
                &site.key,
                &self.inputs,
            )?;
            let variant_id = site.metadata.id.clone();
            merged.push(OrientedVariantRow::new(
                site.metadata.clone(),
                VariantOrientation::ALT_ENCODED,
                ETXRoaringGenotype::from_bitmaps(
                    variant_id,
                    hets,
                    alt_homs,
                    missings,
                    VariantOrientation::ALT_ENCODED,
                ),
            ));
        }
        Ok(GenotypeBatch::new(merged))
    }
}

/// View of one chromosome so the writer can ask for "this chrom" while the
/// shared source still holds every input.
struct ChromScopedConcatSource {
    inner: Arc<ConcatSamplesSource>,
    chrom: String,
    chromosomes: Vec<String>,
}

impl ChromScopedConcatSource {
    fn new(inner: Arc<ConcatSamplesSource>, chrom: String) -> Self {
        let chromosomes = vec![chrom.clone()];
        Self {
            inner,
            chrom,
            chromosomes,
        }
    }
}

impl GenotypeBatchSource for ChromScopedConcatSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        if chrom != self.chrom {
            return Ok(GenotypeBatch::default());
        }
        self.inner.next_batch(chrom, start, count)
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.chromosomes.clone()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        if chrom == self.chrom {
            self.inner.get_variants_per_chrom(chrom)
        } else {
            0
        }
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.inner.get_sample_ids()
    }

    fn hard_calls(&self) -> Option<HardCallRule> {
        self.inner.hard_calls()
    }
}

/// `--from roar --to roar --concat-samples`: write the concatenated cohort.
///
/// Uses the same partition writer and metadata commit as roar convert, and
/// plans each chromosome so `error-if-exists` and `overwrite` match the other
/// ingest writers. `append-skip-existing` was refused at admission: a
/// sample-axis concat rewrites every chromosome, so appending onto an existing
/// prefix would duplicate sites or republish a foreign chromosome under the
/// merged sample list.
/// Layout optimization that would permute is refused before any file is
/// opened. The clap default with no sample-set or covariate inputs is `NoOp`
/// and is not an error.
pub(crate) fn execute_concat_samples(
    config: ConvertConfig,
    admitted: &AdmittedWritePlan<ConvertOutputPlan>,
) -> Result<(), Box<dyn Error>> {
    config.reject_hard_calls("--from roar")?;
    empiroar_genotype_io::parquet_utils::qc_embedding::reject_if_embed_variant_qc_requested(
        config.embed_variant_qc,
        config.embed_variant_qc_hwe,
    )?;
    if let LayoutOptimization::Active(_) = &config.layout_optimization {
        return Err(
            "--optimize-layout cannot permute samples during --concat-samples. Concatenate \
             first, then re-run `convert --from roar` with --sample-set if you need ancestry \
             blocks."
                .into(),
        );
    }
    if config.reference_path.is_some() {
        return Err(
            "--reference cannot be used with --concat-samples: concat does not realign.".into(),
        );
    }
    // The mode matrix also refuses these. This is the library entry, which
    // never passed through clap, so a hand-built config cannot silently write
    // the unfiltered cohort.
    reject_unhonoured_filters(&config)?;

    let start_time = std::time::Instant::now();
    let resource_profile_config = ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: std::time::Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    };
    let resource_profile_session = ResourceProfileSession::start(resource_profile_config);

    let result = (|| -> Result<usize, Box<dyn Error>> {
        let paths = cohort_paths(&config, "roar datasets")?;
        let block_size = config.rows_per_batch.max(1);
        let opened_source = ConcatSamplesSource::open(
            &paths,
            block_size,
            config.chromosomes.as_deref(),
            config.concat_outer,
        )?;
        // `open` already built the source. Re-enter through the shared writer
        // by reconstructing from the same paths would scan twice, so roar
        // writes from the source it just opened.
        write_concat_source(&config, admitted, Arc::new(opened_source))
    })();

    let total_rows = match result {
        Ok(rows) => rows,
        Err(err) => {
            resource_profile_session.abort();
            return Err(err);
        }
    };
    finish_profile(
        &config,
        resource_profile_session,
        start_time,
        total_rows,
        "Roar",
    )?;
    Ok(())
}

fn write_concat_source(
    config: &ConvertConfig,
    admitted: &AdmittedWritePlan<ConvertOutputPlan>,
    source: Arc<ConcatSamplesSource>,
) -> Result<usize, Box<dyn Error>> {
    let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|err| -> Box<dyn Error> { err })?;
    let existing_metadata =
        empiroar_genotype_io::parquet_utils::read_existing_metadata_with_storage(
            &config.output_path,
            output_storage.as_ref(),
        )?;
    {
        let output_sample_ids = source.get_sample_ids();
        let master_n_samples = u32::try_from(output_sample_ids.len()).map_err(|_| {
            format!(
                "--concat-samples: merged cohort has {} samples, which exceeds u32::MAX",
                output_sample_ids.len()
            )
        })?;
        let coding = source.coding();
        let chromosomes = source.get_chromosomes();
        let schema = make_genotypes_schema();
        // No position spans: they decide skips, and admission refused the only
        // mode that skips.
        let no_spans = vec![Vec::new(); chromosomes.len()];
        let planned = PlannedWrites::plan(
            config,
            &chromosomes,
            &no_spans,
            existing_metadata.as_ref(),
            output_storage.as_ref(),
        )?;
        let replaced =
            planned.begin(config, existing_metadata.as_ref(), output_storage.as_ref())?;

        let per_chrom_results: Vec<(
            usize,
            Vec<empiroar_genotype_io::parquet_utils::ChromosomeFileMapping>,
        )> = {
            use rayon::prelude::*;
            planned
                .par_iter()
                .map(|(chrom, plan)| {
                    empiroar_core::cancel::check_cancelled()?;
                    let chrom_source: Box<dyn GenotypeBatchSource> = Box::new(
                        ChromScopedConcatSource::new(Arc::clone(&source), chrom.clone()),
                    );
                    // Merged rows are parquet-ALT (`encoded_allele_flip=false`).
                    // The wrapper recomputes flip against the merged cohort.
                    // `input_minor_allele_encoded` stays false so a per-input
                    // flip is not preserved as if it were the merged minor allele.
                    let encoded_source =
                        wrap_with_minor_encoding(chrom_source, master_n_samples, false);
                    let serializing = ParquetSerializingSource::new(encoded_source);
                    let summary = write_chrom_partitions_with_mappings_with_storage(
                        &config.output_path,
                        chrom.as_str(),
                        plan.start_file_index,
                        schema.clone(),
                        &serializing,
                        &config.shard_write_options(),
                        output_storage.as_ref(),
                    )?;
                    Ok::<_, Box<dyn Error + Send + Sync>>((
                        summary.rows_written,
                        summary.file_mappings,
                    ))
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|err| -> Box<dyn Error> { err })?
        };

        let total_rows: usize = per_chrom_results.iter().map(|(rows, _)| *rows).sum();
        if total_rows == 0 {
            return Err(
                "--concat-samples: nothing to concatenate (no variant rows were written)".into(),
            );
        }
        let all_mappings = per_chrom_results
            .into_iter()
            .flat_map(|(_, mappings)| mappings)
            .collect();

        empiroar_core::cancel::check_cancelled()?;
        commit_replacing(
            &config.output_path,
            MetadataContribution {
                sample_ids: output_sample_ids,
                description: config.description.clone(),
                new_file_mappings: all_mappings,
                duration_seconds: None,
                resource_profile: None,
                coding: DatasetCodingMetadata {
                    minor_allele_encoded: true,
                    ..coding
                },
            },
            admitted.mode(),
            replaced,
            output_storage.as_ref(),
        )?;
        for (path, filled) in source.missing_fill_counts() {
            if filled > 0 {
                warn!(
                    "--concat-outer: '{path}' stored {filled} site(s) as missing. Those samples \
                     had no genotype at those sites, including any chromosome the cohort does \
                     not contain."
                );
            }
        }
        Ok(total_rows)
    }
}

fn finish_profile(
    config: &ConvertConfig,
    resource_profile_session: ResourceProfileSession,
    start_time: std::time::Instant,
    total_rows: usize,
    label: &str,
) -> Result<(), Box<dyn Error>> {
    let resource_profile_outcome = resource_profile_session.finish();
    empiroar_core::cancel::check_cancelled()?;
    let elapsed = start_time.elapsed();
    let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|err| -> Box<dyn Error> { err })?;
    write_metadata_run_metrics_with_storage(
        &config.output_path,
        elapsed.as_secs_f64(),
        resource_profile_outcome.summary,
        output_storage.as_ref(),
    )?;
    info!(
        "{label} sample-axis concat complete in {:.2?}. Wrote {} variants.",
        elapsed, total_rows
    );
    Ok(())
}

/// `--from bgen --to roar --concat-samples`: each path is one sample set.
///
/// `--bgen` is the first cohort when it is set. `--bgen-glob` is shards of one
/// cohort and is refused here. Each file is planned on its own. The default
/// inner join still requires the same site rows in every file. `--concat-outer`
/// is what keeps a site present in only some files.
pub(crate) fn execute_concat_bgen_samples(
    config: ConvertConfig,
    admitted: &AdmittedWritePlan<ConvertOutputPlan>,
) -> Result<(), Box<dyn Error>> {
    empiroar_genotype_io::parquet_utils::qc_embedding::reject_if_embed_variant_qc_requested(
        config.embed_variant_qc,
        config.embed_variant_qc_hwe,
    )?;
    if let LayoutOptimization::Active(_) = &config.layout_optimization {
        return Err(
            "--optimize-layout cannot permute samples during --concat-samples. Concatenate \
             first, then re-run `convert --from roar` with --sample-set if you need ancestry \
             blocks."
                .into(),
        );
    }
    if config.reference_path.is_some() {
        return Err(
            "--reference cannot be used with --concat-samples: concat does not realign.".into(),
        );
    }
    reject_unhonoured_filters(&config)?;
    if config.bgen.glob.is_some() {
        return Err(
            "--bgen-glob cannot be combined with --concat-samples. --bgen-glob is shards of \
             one sample set. Each --concat-samples path is a different sample set."
                .into(),
        );
    }
    if config.bgen.sample_file.is_some() {
        return Err(
            "--bgen-sample cannot describe more than one sample set. --concat-samples BGEN \
             cohorts must embed their own sample identifiers."
                .into(),
        );
    }

    let start_time = std::time::Instant::now();
    let resource_profile_session = ResourceProfileSession::start(ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: std::time::Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    });

    let result = (|| -> Result<usize, Box<dyn Error>> {
        let paths = cohort_paths_from(
            config.bgen.input.as_ref(),
            &config.concat_samples,
            "BGEN sample sets",
        )?;
        let opened = open_bgen_cohorts(&paths, &config)?;
        let source = ConcatSamplesSource::from_opened(
            opened,
            config.chromosomes.as_deref(),
            config.concat_outer,
        )?;
        write_concat_source(&config, admitted, Arc::new(source))
    })();

    let total_rows = match result {
        Ok(rows) => rows,
        Err(err) => {
            resource_profile_session.abort();
            return Err(err);
        }
    };
    finish_profile(
        &config,
        resource_profile_session,
        start_time,
        total_rows,
        "BGEN",
    )?;
    Ok(())
}

fn open_bgen_cohorts(
    paths: &[String],
    config: &ConvertConfig,
) -> Result<Vec<OpenedCohort>, Box<dyn Error>> {
    let mut opened = Vec::with_capacity(paths.len());
    for path in paths {
        let storage = empiroar_storage::create_storage_backend(path)
            .map_err(|err| -> Box<dyn Error> { err })?;
        let options = BgenPlanOptions {
            decode: config.bgen.decode.clone(),
            stride: config.rows_per_batch.max(1),
            sidecar: config.bgen.sidecar,
            remote_access: config.bgen.remote_access,
            read_block_bytes: config.bgen.read_block_bytes,
            working_dir: Some(PathBuf::from(&config.working_dir)),
            // One shared sample file cannot name N disjoint sample sets.
            sample_file: None,
        };
        let plan = BgenIngestPlan::build(path, &options, &storage)
            .map_err(|err| format!("--concat-samples failed to open BGEN '{path}': {err}"))?;
        if plan.shards().len() != 1 {
            return Err(format!(
                "--concat-samples: '{path}' matched {} BGEN files. Each --concat-samples path \
                 is one sample set; --bgen-glob is how shards of one cohort are named.",
                plan.shards().len()
            )
            .into());
        }
        if plan.sample_ids().is_empty() {
            return Err(format!(
                "--concat-samples: '{path}' has no embedded sample identifiers. A shared \
                 --bgen-sample file cannot describe more than one sample set."
            )
            .into());
        }
        let sample_ids = plan.sample_ids().to_vec();
        // The scan already walked identifying data. Materialize the site keys
        // once here so the outer join does not scan the file a second time,
        // and so the inner join can compare keys without decoding probabilities.
        let index = index_bgen_sites(&plan, config.chromosomes.as_deref())?;
        let dataset = DatasetCodingMetadata::TIER_C.with_hard_calls(
            crate::bgen_ingest::recorded_hard_calls(plan.decode_options()),
        );
        let source: Arc<dyn GenotypeBatchSource + Send + Sync> =
            Arc::new(BgenGenotypeSource::open(Arc::new(plan)));
        opened.push(OpenedCohort {
            path: path.clone(),
            source,
            // BGEN allele 0 is REF. Rows leave the decoder ALT-encoded.
            coding: DatasetGenotypeCoding::from_dataset_metadata(false, false),
            dataset,
            roar_format_version: None,
            sample_ids,
            prepared_index: Some(index),
        });
    }
    Ok(opened)
}

fn reject_unhonoured_filters(config: &ConvertConfig) -> Result<(), Box<dyn Error>> {
    let used = config.row_filter_flags();
    if used.is_empty() {
        return Ok(());
    }
    Err(crate::filter_refusal::concat(&used).into())
}

fn cohort_paths(config: &ConvertConfig, kind: &str) -> Result<Vec<String>, Box<dyn Error>> {
    cohort_paths_from(config.input_path.as_ref(), &config.concat_samples, kind)
}

fn cohort_paths_from(
    first: Option<&String>,
    extra: &[String],
    kind: &str,
) -> Result<Vec<String>, Box<dyn Error>> {
    let mut paths = Vec::new();
    if let Some(input) = first {
        paths.push(input.clone());
    }
    paths.extend(extra.iter().cloned());
    if paths.len() < 2 {
        return Err(too_few_cohorts(kind).into());
    }
    Ok(paths)
}

fn too_few_cohorts(kind: &str) -> String {
    format!(
        "--concat-samples requires at least two {kind} (the ordered list is the first cohort, \
         when present, then each --concat-samples path). Name another cohort."
    )
}

fn reject_duplicate_paths(paths: &[String]) -> Result<(), Box<dyn Error>> {
    let mut seen: HashMap<&str, usize> = HashMap::new();
    for (index, path) in paths.iter().enumerate() {
        if let Some(first) = seen.insert(path.as_str(), index) {
            return Err(format!(
                "--concat-samples lists '{path}' twice (cohort positions {first} and {index})"
            )
            .into());
        }
    }
    Ok(())
}

fn check_shared_metadata(inputs: &[OpenedCohort]) -> Result<(), Box<dyn Error>> {
    let first = &inputs[0];
    for input in inputs.iter().skip(1) {
        if input.dataset.genetic_entity_type != first.dataset.genetic_entity_type {
            return Err(format!(
                "--concat-samples: genetic_entity_type disagrees between '{}' ({}) and '{}' ({})",
                first.path,
                first.dataset.genetic_entity_type,
                input.path,
                input.dataset.genetic_entity_type
            )
            .into());
        }
        if input.roar_format_version != first.roar_format_version {
            return Err(format!(
                "--concat-samples: roar_format_version disagrees between '{}' ({}) and '{}' \
                 ({}). Re-convert the older dataset before concatenating.",
                first.path,
                display_version(first.roar_format_version),
                input.path,
                display_version(input.roar_format_version)
            )
            .into());
        }
        if input.dataset.reference_used != first.dataset.reference_used {
            return Err(format!(
                "--concat-samples: reference_used disagrees between '{}' ({}) and '{}' ({})",
                first.path, first.dataset.reference_used, input.path, input.dataset.reference_used
            )
            .into());
        }
        if input.dataset.reference_unaligned_variants != first.dataset.reference_unaligned_variants
        {
            return Err(format!(
                "--concat-samples: reference_unaligned_variants disagrees between '{}' and '{}'",
                first.path, input.path
            )
            .into());
        }
    }
    Ok(())
}

/// The merged cohort's `hard_calls`: the inputs' rules merged through
/// [`HardCallRule::merged_with`], so the result does not depend on input order.
/// Inputs made by a different rule or threshold are refused; a field-only
/// difference records the field as `mixed`. An input that states no rule has
/// unknown provenance, so the merged cohort records none.
fn shared_hard_calls(inputs: &[OpenedCohort]) -> Result<Option<HardCallRule>, Box<dyn Error>> {
    let mut stated = inputs
        .iter()
        .filter_map(|input| Some((input, input.dataset.hard_calls?)));
    let Some((first, first_rule)) = stated.next() else {
        return Ok(None);
    };
    let merged = stated
        .try_fold(first_rule, |merged, (input, rule)| {
            merged.merged_with(rule).ok_or((input, rule))
        })
        .map_err(|(other, other_rule)| {
            format!(
                "--concat-samples: hard_calls disagrees between '{}' ({first_rule}) and '{}' \
                 ({other_rule}). Concatenate cohorts whose hard calls were made by the same \
                 rule and threshold.",
                first.path, other.path
            )
        })?;
    if let Some(unstated) = inputs
        .iter()
        .find(|input| input.dataset.hard_calls.is_none())
    {
        warn!(
            "--concat-samples: '{}' records no hard_calls, so the merged cohort records none \
             either",
            unstated.path
        );
        return Ok(None);
    }
    Ok(Some(merged))
}

fn display_version(value: Option<u32>) -> String {
    match value {
        Some(value) => value.to_string(),
        None => "None".to_string(),
    }
}

fn reject_shared_sample_ids(inputs: &[OpenedCohort]) -> Result<(), Box<dyn Error>> {
    for input in inputs {
        let mut seen: HashMap<&str, ()> = HashMap::new();
        for sample_id in &input.sample_ids {
            if seen.insert(sample_id.as_str(), ()).is_some() {
                return Err(format!(
                    "--concat-samples: '{}' lists sample id '{sample_id}' more than once. Fix \
                     that cohort before concatenating.",
                    input.path
                )
                .into());
            }
        }
    }
    let mut owners: HashMap<&str, &str> = HashMap::new();
    let mut collisions: Vec<String> = Vec::new();
    for input in inputs {
        for sample_id in &input.sample_ids {
            if let Some(previous) = owners.insert(sample_id.as_str(), input.path.as_str()) {
                if collisions.len() < COLLISION_ID_LIMIT {
                    collisions.push(format!(
                        "'{sample_id}' in '{previous}' and '{}'",
                        input.path
                    ));
                }
            }
        }
    }
    if collisions.is_empty() {
        return Ok(());
    }
    Err(format!(
        "--concat-samples: shared sample id across inputs (no rename-on-collision; rename \
         metadata.json sample_ids before concat): {}",
        collisions.join(", ")
    )
    .into())
}

fn resolve_chromosomes(
    inputs: &[ConcatInput],
    requested: Option<&[String]>,
    join: ConcatJoin,
) -> Result<Vec<String>, Box<dyn Error>> {
    match join {
        ConcatJoin::Inner => shared_chromosomes(inputs, requested),
        ConcatJoin::Outer => outer_chromosomes(inputs, requested),
    }
}

fn shared_chromosomes(
    inputs: &[ConcatInput],
    requested: Option<&[String]>,
) -> Result<Vec<String>, Box<dyn Error>> {
    let first = inputs[0].source.get_chromosomes();
    for input in inputs.iter().skip(1) {
        let chromosomes = input.source.get_chromosomes();
        if chromosomes != first {
            let only_first: Vec<&str> = first
                .iter()
                .filter(|chrom| !chromosomes.iter().any(|other| other == *chrom))
                .map(String::as_str)
                .collect();
            let only_other: Vec<&str> = chromosomes
                .iter()
                .filter(|chrom| !first.iter().any(|other| other == *chrom))
                .map(String::as_str)
                .collect();
            return Err(format!(
                "--concat-samples: chromosome list disagrees between '{}' {first:?} and '{}' \
                 {chromosomes:?} (only in first: {only_first:?}; only in other: {only_other:?}). \
                 Pass --concat-outer to keep a chromosome present in only some cohorts; samples \
                 from a cohort that lacks it are stored as missing.",
                inputs[0].path, input.path
            )
            .into());
        }
        for chrom in &first {
            let expected = inputs[0].source.get_variants_per_chrom(chrom);
            let actual = input.source.get_variants_per_chrom(chrom);
            if actual != expected {
                return Err(format!(
                    "--concat-samples: variant count on {chrom} disagrees between '{}' ({expected}) \
                     and '{}' ({actual}). Pass --concat-outer to keep sites present in only some \
                     cohorts; samples from a cohort that lacks a site are stored as missing.",
                    inputs[0].path, input.path
                )
                .into());
            }
        }
    }

    select_requested(first, requested)
}

fn outer_chromosomes(
    inputs: &[ConcatInput],
    requested: Option<&[String]>,
) -> Result<Vec<String>, Box<dyn Error>> {
    let mut chromosomes = Vec::new();
    for input in inputs {
        for chrom in input.source.get_chromosomes() {
            if !chromosomes.iter().any(|existing| existing == &chrom) {
                chromosomes.push(chrom);
            }
        }
    }
    chromosomes.sort_by_key(|chrom| empiroar_core::chromosome::sort_key(chrom));
    if requested.is_none() && chromosomes.is_empty() {
        return Err("--concat-samples: none of the cohorts contain a chromosome".into());
    }
    select_requested(chromosomes, requested)
}

/// Keep the `requested` chromosomes of `available`, in `available`'s order.
/// `None` keeps them all. A requested chromosome `available` lacks, or an alias
/// spelling of one it holds, is an error.
fn select_requested(
    available: Vec<String>,
    requested: Option<&[String]>,
) -> Result<Vec<String>, Box<dyn Error>> {
    let Some(requested) = requested else {
        return Ok(available);
    };
    let selection = resolve_chromosome_subset(requested, available.iter().map(String::as_str))
        .map_err(|e| format!("--chromosomes: {e}"))?;
    Ok(available
        .into_iter()
        .filter(|chrom| selection.as_slice().contains(chrom))
        .collect())
}

fn inner_window_sites(
    inputs: &[ConcatInput],
    chrom: &str,
    start: usize,
    count: usize,
) -> io::Result<Vec<UnionSite>> {
    let Some(anchor) = inputs[0].index.get(chrom) else {
        return Ok(Vec::new());
    };
    if start >= anchor.by_key.len() || count == 0 {
        return Ok(Vec::new());
    }
    let end = (start + count).min(anchor.by_key.len());
    let mut sites = Vec::with_capacity(end - start);
    for key_ordinal in start..end {
        let left = &anchor.sites[anchor.by_key[key_ordinal]];
        let mut present = vec![Some(left.ordinal)];
        for input in inputs.iter().skip(1) {
            let slot = input
                .index
                .get(chrom)
                .and_then(|index| index.by_key.get(key_ordinal).copied())
                .ok_or_else(|| {
                    io::Error::other(format!(
                        "--concat-samples: '{}' has no {chrom} site at key order {key_ordinal}",
                        input.path
                    ))
                })?;
            present.push(Some(index_ordinal(input, chrom, slot)));
        }
        sites.push(UnionSite {
            key: site_key(left.pos, &left.ref_allele, &left.alt_allele),
            metadata: VariantMetadata {
                chrom: chrom.to_string(),
                pos: left.pos,
                id: left.id.clone(),
                ref_allele: left.ref_allele.clone(),
                alt_allele: left.alt_allele.clone(),
                info: empiroar_genotype_io::parquet_utils::RoarVariantInfo::empty(),
            },
            present,
        });
    }
    Ok(sites)
}

fn index_ordinal(input: &ConcatInput, chrom: &str, slot: usize) -> usize {
    input
        .index
        .get(chrom)
        .map(|index| index.sites[slot].ordinal)
        .unwrap_or(slot)
}

fn merge_aligned_row(
    inputs: &[ConcatInput],
    rows: &[&OrientedVariantRow],
    chrom: &str,
    ordinal: usize,
    site: &UnionSite,
) -> io::Result<OrientedVariantRow> {
    let anchor = rows[0];
    let anchor_key = row_key(anchor.metadata());
    let expected = format!("{chrom}:{}", site.key);
    if anchor_key != expected {
        return Err(io::Error::other(format!(
            "--concat-samples: variant-row mismatch at {chrom} ordinal {ordinal} in '{}': \
             index expected {expected}, decode returned {anchor_key}",
            inputs[0].path
        )));
    }
    for (input, row) in inputs.iter().zip(rows.iter()).skip(1) {
        let key = row_key(row.metadata());
        if key != anchor_key {
            return Err(io::Error::other(format!(
                "--concat-samples: variant-row mismatch at {chrom} ordinal {ordinal} between \
                 '{}' ({anchor_key}) and '{}' ({key})",
                inputs[0].path, input.path
            )));
        }
        if row.orientation().encoded_allele_is_alt != anchor.orientation().encoded_allele_is_alt {
            return Err(io::Error::other(format!(
                "--concat-samples: encoded_allele_is_alt disagrees at {chrom} ordinal {ordinal} \
                 key {anchor_key} between '{}' ({}) and '{}' ({})",
                inputs[0].path,
                anchor.orientation().encoded_allele_is_alt,
                input.path,
                row.orientation().encoded_allele_is_alt
            )));
        }
        if row.metadata().id != anchor.metadata().id {
            return Err(io::Error::other(format!(
                "--concat-samples: genetic_entity_id disagrees at {chrom} ordinal {ordinal} \
                 key {anchor_key} between '{}' ({}) and '{}' ({})",
                inputs[0].path,
                anchor.metadata().id,
                input.path,
                row.metadata().id
            )));
        }
    }

    let mut hets = Vec::with_capacity(inputs.len());
    let mut alt_homs = Vec::with_capacity(inputs.len());
    let mut missings = Vec::with_capacity(inputs.len());
    for (input, row) in inputs.iter().zip(rows.iter()) {
        let (shifted_hets, shifted_alts, shifted_missings) =
            decode_and_shift(input, row.genotype(), chrom, ordinal, &anchor_key)?;
        hets.push(shifted_hets);
        alt_homs.push(shifted_alts);
        missings.push(shifted_missings);
    }

    let hets = combine_shifted(&hets, "hets", chrom, ordinal, &anchor_key, inputs)?;
    let alt_homs = combine_shifted(
        &alt_homs,
        "encoded_homs",
        chrom,
        ordinal,
        &anchor_key,
        inputs,
    )?;
    let missings = combine_shifted(&missings, "missings", chrom, ordinal, &anchor_key, inputs)?;
    let variant_id = anchor.metadata().id.clone();
    Ok(OrientedVariantRow::new(
        anchor.metadata().clone(),
        VariantOrientation::ALT_ENCODED,
        ETXRoaringGenotype::from_bitmaps(
            variant_id,
            hets,
            alt_homs,
            missings,
            VariantOrientation::ALT_ENCODED,
        ),
    ))
}

fn check_inner_keys(inputs: &[ConcatInput], chromosomes: &[String]) -> Result<(), Box<dyn Error>> {
    let anchor = &inputs[0];
    for chrom in chromosomes {
        let expected = anchor
            .index
            .get(chrom)
            .map(|index| index.sites.len())
            .unwrap_or(0);
        let expected_count = anchor.source.get_variants_per_chrom(chrom);
        if expected != expected_count {
            return Err(format!(
                "--concat-samples: '{}' chromosome {chrom} identity index has {expected} site(s) \
                 but the genotype source reports {expected_count}",
                anchor.path
            )
            .into());
        }
        for input in inputs.iter().skip(1) {
            let sites = input
                .index
                .get(chrom)
                .map(|index| index.by_key.len())
                .unwrap_or(0);
            if sites != expected {
                return Err(format!(
                    "--concat-samples: variant count on {chrom} disagrees between '{}' \
                     ({expected}) and '{}' ({sites}). Pass --concat-outer to keep sites present \
                     in only some cohorts; samples from a cohort that lacks a site are stored as \
                     missing.",
                    anchor.path, input.path
                )
                .into());
            }
            let left_index = anchor.index.get(chrom);
            let right_index = input.index.get(chrom);
            for key_ordinal in 0..expected {
                let left = &left_index
                    .map(|index| &index.sites[index.by_key[key_ordinal]])
                    .expect("anchor index length was checked");
                let right = &right_index
                    .map(|index| &index.sites[index.by_key[key_ordinal]])
                    .expect("input index length was checked");
                if left.pos != right.pos
                    || left.ref_allele != right.ref_allele
                    || left.alt_allele != right.alt_allele
                {
                    return Err(format!(
                        "--concat-samples: variant-row mismatch at {chrom} key order {key_ordinal} \
                         between '{}' ({}:{}:{}:{}) and '{}' ({}:{}:{}:{}). Pass --concat-outer \
                         to keep a site present in only one cohort; samples from the cohort that \
                         lacks it are stored as missing.",
                        anchor.path,
                        chrom,
                        left.pos,
                        left.ref_allele,
                        left.alt_allele,
                        input.path,
                        chrom,
                        right.pos,
                        right.ref_allele,
                        right.alt_allele
                    )
                    .into());
                }
                if left.id != right.id {
                    return Err(format!(
                        "--concat-samples: genetic_entity_id disagrees at {chrom} key \
                         {}:{}:{}:{} between '{}' ({}) and '{}' ({})",
                        chrom,
                        left.pos,
                        left.ref_allele,
                        left.alt_allele,
                        anchor.path,
                        left.id,
                        input.path,
                        right.id
                    )
                    .into());
                }
            }
        }
    }
    Ok(())
}

fn build_union(
    inputs: &[ConcatInput],
    chromosomes: &[String],
) -> Result<HashMap<String, Vec<UnionSite>>, Box<dyn Error>> {
    let mut union = HashMap::new();
    for chrom in chromosomes {
        let mut cursors = vec![0usize; inputs.len()];
        let mut sites = Vec::new();
        loop {
            let mut best: Option<(u32, &str, &str)> = None;
            for (input_index, input) in inputs.iter().enumerate() {
                let Some(chrom_index) = input.index.get(chrom) else {
                    continue;
                };
                let cursor = cursors[input_index];
                if cursor >= chrom_index.by_key.len() {
                    continue;
                }
                let site = &chrom_index.sites[chrom_index.by_key[cursor]];
                let candidate = (site.pos, site.ref_allele.as_str(), site.alt_allele.as_str());
                let take = match best {
                    None => true,
                    Some(current) => candidate < current,
                };
                if take {
                    best = Some(candidate);
                }
            }
            let Some((pos, ref_allele, alt_allele)) = best else {
                break;
            };
            let key = site_key(pos, ref_allele, alt_allele);
            let mut present = vec![None; inputs.len()];
            let mut metadata = None;
            for (input_index, input) in inputs.iter().enumerate() {
                let Some(chrom_index) = input.index.get(chrom) else {
                    continue;
                };
                let cursor = cursors[input_index];
                if cursor >= chrom_index.by_key.len() {
                    continue;
                }
                let site = &chrom_index.sites[chrom_index.by_key[cursor]];
                if site.pos != pos || site.ref_allele != ref_allele || site.alt_allele != alt_allele
                {
                    continue;
                }
                if let Some(existing) = metadata.as_ref() {
                    if site.id != *existing {
                        return Err(format!(
                            "--concat-samples: genetic_entity_id disagrees at {chrom}:{key} \
                             between the first cohort that has it ({existing}) and '{}' ({})",
                            input.path, site.id
                        )
                        .into());
                    }
                } else {
                    metadata = Some(site.id.clone());
                }
                present[input_index] = Some(site.ordinal);
                cursors[input_index] = cursor + 1;
            }
            let id = metadata.ok_or_else(|| -> Box<dyn Error> {
                format!("--concat-samples: union cursor stalled at {chrom}:{key}").into()
            })?;
            sites.push(UnionSite {
                key,
                metadata: VariantMetadata {
                    chrom: chrom.clone(),
                    pos,
                    id,
                    ref_allele: ref_allele.to_string(),
                    alt_allele: alt_allele.to_string(),
                    info: empiroar_genotype_io::parquet_utils::RoarVariantInfo::empty(),
                },
                present,
            });
        }
        union.insert(chrom.clone(), sites);
    }
    Ok(union)
}

fn read_input_window(
    input: &ConcatInput,
    chrom: &str,
    start: usize,
    count: usize,
) -> io::Result<Vec<OrientedVariantRow>> {
    input
        .source
        .next_batch(chrom, start, count)
        .map(|batch| batch.rows)
        .map_err(|err| {
            io::Error::other(format!(
                "--concat-samples failed reading '{chrom}' [{start}, {}) from '{}': {err}",
                start + count,
                input.path
            ))
        })
}

fn fetch_present_runs(
    input: &ConcatInput,
    chrom: &str,
    window: &[UnionSite],
    input_index: usize,
) -> io::Result<HashMap<usize, OrientedVariantRow>> {
    let mut fetched = HashMap::new();
    let mut run_start: Option<usize> = None;
    let mut run_end = 0usize;
    let flush = |fetched: &mut HashMap<usize, OrientedVariantRow>,
                 start: usize,
                 end: usize|
     -> io::Result<()> {
        let rows = read_input_window(input, chrom, start, end - start)?;
        if rows.len() != end - start {
            return Err(io::Error::other(format!(
                "--concat-samples: '{}' returned {} row(s) for {chrom} [{start}, {end})",
                input.path,
                rows.len()
            )));
        }
        for (offset, row) in rows.into_iter().enumerate() {
            fetched.insert(start + offset, row);
        }
        Ok(())
    };
    for site in window {
        match site.present[input_index] {
            Some(ordinal) => match run_start {
                Some(_start) if ordinal == run_end => run_end = ordinal + 1,
                Some(start) => {
                    flush(&mut fetched, start, run_end)?;
                    run_start = Some(ordinal);
                    run_end = ordinal + 1;
                }
                None => {
                    run_start = Some(ordinal);
                    run_end = ordinal + 1;
                }
            },
            None => {
                if let Some(start) = run_start.take() {
                    flush(&mut fetched, start, run_end)?;
                }
            }
        }
    }
    if let Some(start) = run_start {
        flush(&mut fetched, start, run_end)?;
    }
    Ok(fetched)
}

fn check_present_row(
    input: &ConcatInput,
    row: &OrientedVariantRow,
    site: &UnionSite,
    chrom: &str,
    ordinal: usize,
) -> io::Result<()> {
    let key = row_key(row.metadata());
    let expected = format!("{chrom}:{}", site.key);
    if key != expected {
        return Err(io::Error::other(format!(
            "--concat-samples: variant-row mismatch at {chrom} output ordinal {ordinal} in \
             '{}': index expected {expected}, decode returned {key}",
            input.path
        )));
    }
    if !row.orientation().encoded_allele_is_alt {
        return Err(io::Error::other(format!(
            "--concat-samples: encoded_allele_is_alt is false at {chrom} output ordinal \
             {ordinal} key {expected} in '{}'",
            input.path
        )));
    }
    if row.metadata().id != site.metadata.id {
        return Err(io::Error::other(format!(
            "--concat-samples: genetic_entity_id disagrees at {chrom} output ordinal {ordinal} \
             key {expected} between the first cohort that has it ({}) and '{}' ({})",
            site.metadata.id,
            input.path,
            row.metadata().id
        )));
    }
    Ok(())
}

fn missing_span(offset: i64, n_samples: u32) -> io::Result<Bitmap> {
    // The span is the cohort's own sample range in the merged index. It must
    // not overlap a genotype bit from this cohort: those bits, after the
    // shift, occupy the same range. A cohort that has the site never takes
    // this path.
    if n_samples == 0 {
        return Ok(Bitmap::new());
    }
    let start = u32::try_from(offset).map_err(|_| {
        io::Error::other(format!(
            "--concat-samples: missing-span offset {offset} is outside u32"
        ))
    })?;
    let end = offset
        .checked_add(i64::from(n_samples))
        .ok_or_else(|| io::Error::other("--concat-samples: missing-span offset overflow"))?;
    if end > i64::from(u32::MAX) + 1 {
        return Err(io::Error::other(format!(
            "--concat-samples: missing span [{offset}, {end}) exceeds u32::MAX"
        )));
    }
    Ok(Bitmap::from_range(start..start + n_samples))
}

fn index_bgen_sites(
    plan: &BgenIngestPlan,
    requested: Option<&[String]>,
) -> Result<HashMap<String, ChromIndex>, Box<dyn Error>> {
    if plan.shards().len() != 1 {
        return Err("--concat-samples: a BGEN cohort index requires exactly one shard".into());
    }
    let mut index = HashMap::new();
    for chrom in plan.chromosomes() {
        if let Some(requested) = requested {
            if !requested.is_empty() && !requested.iter().any(|name| name == chrom) {
                continue;
            }
        }
        let emitted = plan
            .emitted_sites(chrom)
            .ok_or_else(|| format!("--concat-samples: BGEN plan has no site index for {chrom}"))?;
        if emitted.len() != plan.rows_per_chrom(chrom) {
            return Err(format!(
                "--concat-samples: BGEN chromosome {chrom} has {} site key(s) and {} emitted \
                 row(s). The index was built without site keys; rebuild it.",
                emitted.len(),
                plan.rows_per_chrom(chrom)
            )
            .into());
        }
        let mut sites = Vec::with_capacity(emitted.len());
        let mut seen: HashMap<String, ()> = HashMap::with_capacity(emitted.len());
        for site in emitted {
            let key = site_key(site.pos, &site.ref_allele, &site.alt_allele);
            if seen.insert(key.clone(), ()).is_some() {
                return Err(format!(
                    "--concat-samples: BGEN chromosome {chrom} repeats site {key}"
                )
                .into());
            }
            sites.push(IndexedSite {
                ordinal: sites.len(),
                pos: site.pos,
                ref_allele: site.ref_allele.clone(),
                alt_allele: site.alt_allele.clone(),
                id: site.id.clone(),
            });
        }
        index.insert(
            chrom.clone(),
            ChromIndex::new(sites).map_err(|err| {
                format!("--concat-samples: BGEN chromosome {chrom} is not ordered: {err}")
            })?,
        );
    }
    Ok(index)
}

fn site_key(pos: u32, ref_allele: &str, alt_allele: &str) -> String {
    format!("{pos}:{ref_allele}:{alt_allele}")
}

fn row_key(metadata: &VariantMetadata) -> String {
    format!(
        "{}:{}:{}:{}",
        metadata.chrom, metadata.pos, metadata.ref_allele, metadata.alt_allele
    )
}

fn log_join(
    join: ConcatJoin,
    inputs: &[ConcatInput],
    chromosomes: &[String],
    union: &HashMap<String, Vec<UnionSite>>,
) {
    match join {
        ConcatJoin::Inner => info!(
            "--concat-samples: inner join of {} cohort(s) on {} chromosome(s). A site or \
             chromosome present in only some cohorts is an error. Pass --concat-outer to keep \
             those sites and store the absent cohort's samples as missing.",
            inputs.len(),
            chromosomes.len()
        ),
        ConcatJoin::Outer => {
            warn!(
                "--concat-outer: full outer join of {} cohort(s). A site present in only some \
                 cohorts is kept. Every sample from a cohort that lacks that site, including a \
                 cohort that lacks the whole chromosome, is stored as missing, not as \
                 homozygous reference.",
                inputs.len()
            );
            for (input_index, input) in inputs.iter().enumerate() {
                let mut absent = 0usize;
                for chrom in chromosomes {
                    let Some(sites) = union.get(chrom) else {
                        continue;
                    };
                    absent += sites
                        .iter()
                        .filter(|site| site.present[input_index].is_none())
                        .count();
                }
                if absent > 0 {
                    warn!(
                        "--concat-outer: '{}' is missing {absent} site(s). Those samples are \
                         stored as missing at those sites.",
                        input.path
                    );
                }
            }
        }
    }
}

fn index_roar_sites(
    path: &str,
    chromosomes: &[String],
) -> Result<HashMap<String, ChromIndex>, Box<dyn Error>> {
    let repo = ParquetGenotypeRepository::new(path)
        .map_err(|err| format!("--concat-samples failed to index '{path}': {err}"))?;
    let available: std::collections::HashSet<String> = repo
        .metadata
        .file_mappings
        .iter()
        .map(|mapping| mapping.chrom.clone())
        .collect();
    let mut index = HashMap::new();
    for chrom in chromosomes {
        if !available.contains(chrom) {
            continue;
        }
        // Identity columns only. The genotypes blob stays unread until a
        // window that actually contains this site is decoded.
        let mut sites = Vec::new();
        let mut seen: HashMap<String, ()> = HashMap::new();
        // `usize::MAX` is one block per chromosome: the planner still slices
        // by row group, and each block's rows stay in file order.
        let plan = empiroar_identity::variant_selection_plan::VariantSelectionPlan::new(
            Some(std::collections::HashSet::from([chrom.clone()])),
            Vec::new(),
            None,
        );
        let blocks = repo
            .plan_blocks(&BlockPlanRequest::new(usize::MAX).with_selection_plan(&plan))
            .map_err(|err| format!("--concat-samples failed to plan '{path}' {chrom}: {err}"))?;
        for block in &blocks {
            if block.chromosome != *chrom {
                continue;
            }
            let identities = ParquetGenotypeRepository::process_block_identities_ordered(
                block,
                IdentityColumns::LocusAndAlleles,
            )
            .map_err(|err| {
                format!("--concat-samples failed to read identities from '{path}' {chrom}: {err}")
            })?;
            for (id, identity) in identities {
                let alleles = identity.alleles.as_ref().ok_or_else(|| {
                    format!("--concat-samples: '{path}' {chrom} site '{id}' has no ref/alt columns")
                })?;
                let key = site_key(identity.position, alleles.reference(), alleles.alternate());
                let ordinal = sites.len();
                if seen.insert(key.clone(), ()).is_some() {
                    return Err(
                        format!("--concat-samples: '{path}' repeats site {chrom}:{key}").into(),
                    );
                }
                sites.push(IndexedSite {
                    ordinal,
                    pos: identity.position,
                    ref_allele: alleles.reference().to_string(),
                    alt_allele: alleles.alternate().to_string(),
                    id,
                });
            }
        }
        index.insert(
            chrom.clone(),
            ChromIndex::new(sites).map_err(|err| {
                format!("--concat-samples: '{path}' chromosome {chrom} is not ordered: {err}")
            })?,
        );
    }
    Ok(index)
}

/// Decode one input row to parquet-ALT, then shift every set bit by `offset`.
///
/// `into_alt_coded_for_analysis` keeps the decoded bitmaps private, so the
/// three bitmaps are copied out once. The shift itself is `Bitmap::add_offset`.
pub fn shift_alt_decoded_bitmaps(
    genotype: ETXRoaringGenotype,
    coding: DatasetGenotypeCoding,
    n_samples: u32,
    offset: i64,
) -> Result<(Bitmap, Bitmap, Bitmap), String> {
    reject_out_of_range(&genotype.hets, n_samples, "hets")?;
    reject_out_of_range(&genotype.encoded_homs, n_samples, "encoded_homs")?;
    reject_out_of_range(&genotype.missings, n_samples, "missings")?;
    // ALT decode can set a bit that storage left unset (the complement of a
    // flipped minor hom). Check the decoded bitmaps, not only the stored ones,
    // and refuse an offset that would drop a bit past u32::MAX.
    let shifted_end = (offset as u64)
        .checked_add(u64::from(n_samples))
        .ok_or_else(|| "bitmap offset overflow".to_string())?;
    if shifted_end > u64::from(u32::MAX) + 1 {
        return Err(format!(
            "bitmap offset {offset} plus n_samples {n_samples} exceeds u32::MAX"
        ));
    }
    let decoded = coding
        .into_alt_coded_for_analysis(genotype, n_samples)
        .map_err(|err| err.to_string())?;
    let decoded = decoded.genotype();
    reject_out_of_range(&decoded.hets, n_samples, "decoded hets")?;
    reject_out_of_range(&decoded.encoded_homs, n_samples, "decoded encoded_homs")?;
    reject_out_of_range(&decoded.missings, n_samples, "decoded missings")?;
    let shifted = (
        decoded.hets.add_offset(offset),
        decoded.encoded_homs.add_offset(offset),
        decoded.missings.add_offset(offset),
    );
    if shifted.0.cardinality() != decoded.hets.cardinality()
        || shifted.1.cardinality() != decoded.encoded_homs.cardinality()
        || shifted.2.cardinality() != decoded.missings.cardinality()
    {
        return Err(format!(
            "bitmap shift by {offset} dropped a set bit (n_samples {n_samples})"
        ));
    }
    Ok(shifted)
}

fn decode_and_shift(
    input: &ConcatInput,
    genotype: &ETXRoaringGenotype,
    chrom: &str,
    ordinal: usize,
    key: &str,
) -> io::Result<(Bitmap, Bitmap, Bitmap)> {
    // `into_alt_coded_for_analysis` consumes the genotype. The source row is
    // still borrowed by the window, so this is the one clone on the hot path.
    shift_alt_decoded_bitmaps(
        genotype.clone(),
        input.coding,
        input.n_samples,
        input.offset,
    )
    .map_err(|err| {
        io::Error::other(format!(
            "--concat-samples: cannot decode '{chrom}' ordinal {ordinal} key {key} from '{}': \
             {err}",
            input.path
        ))
    })
}

fn reject_out_of_range(bitmap: &Bitmap, n_samples: u32, slot: &str) -> Result<(), String> {
    if let Some(maximum) = bitmap.maximum() {
        if maximum >= n_samples {
            return Err(format!(
                "bitmap index {maximum} in {slot} is >= n_samples {n_samples} (corrupt input)"
            ));
        }
    }
    Ok(())
}

fn combine_shifted(
    parts: &[Bitmap],
    slot: &str,
    chrom: &str,
    ordinal: usize,
    key: &str,
    inputs: &[ConcatInput],
) -> io::Result<Bitmap> {
    let mut combined = Bitmap::new();
    let mut cardinality = 0u64;
    for (input, part) in inputs.iter().zip(parts.iter()) {
        if part.and_cardinality(&combined) != 0 {
            return Err(io::Error::other(format!(
                "--concat-samples: shifted {slot} bitmaps overlap at {chrom} ordinal {ordinal} \
                 key {key} when adding '{}' (offset {}); this is a concat bug, not an input \
                 collision",
                input.path, input.offset
            )));
        }
        cardinality += part.cardinality();
        combined = combined.or(part);
    }
    if combined.cardinality() != cardinality {
        return Err(io::Error::other(format!(
            "--concat-samples: shifted {slot} cardinality changed at {chrom} ordinal {ordinal} \
             key {key} (expected {cardinality}, got {})",
            combined.cardinality()
        )));
    }
    Ok(combined)
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_core::genotype_orientation::VariantOrientation;

    fn bitmap(indices: &[u32]) -> Bitmap {
        Bitmap::of(indices)
    }

    fn genotype(
        het: &[u32],
        hom_alt: &[u32],
        missing: &[u32],
        is_alt: bool,
        flip: bool,
    ) -> ETXRoaringGenotype {
        ETXRoaringGenotype::from_bitmaps(
            "chr1:100:A:T".to_string(),
            bitmap(het),
            bitmap(hom_alt),
            bitmap(missing),
            VariantOrientation {
                encoded_allele_is_alt: is_alt,
                encoded_allele_flip: flip,
            },
        )
    }

    #[test]
    fn shift_moves_decoded_alt_bits_by_the_prefix_offset() {
        let coding = DatasetGenotypeCoding::from_dataset_metadata(false, false);
        let (hets, alts, missings) =
            shift_alt_decoded_bitmaps(genotype(&[0], &[1], &[], true, false), coding, 2, 4)
                .expect("shift");
        assert_eq!(hets.to_vec(), vec![4]);
        assert_eq!(alts.to_vec(), vec![5]);
        assert!(missings.is_empty());
    }

    #[test]
    fn tier_a_flip_is_decoded_before_the_offset_is_applied() {
        // Stored encoded_homs is the minor (REF) hom. ALT decode complements
        // against n_samples, so local index 0 becomes the ALT hom, then shifts.
        let coding = DatasetGenotypeCoding::from_dataset_metadata(true, false);
        let stored = genotype(&[], &[1], &[], true, true);
        let (hets, alts, missings) =
            shift_alt_decoded_bitmaps(stored, coding, 2, 3).expect("tier-a shift");
        assert!(hets.is_empty(), "hets={:?}", hets.to_vec());
        assert_eq!(
            alts.to_vec(),
            vec![3],
            "decoded ALT hom must shift, not invert"
        );
        assert!(missings.is_empty());
    }

    #[test]
    fn an_index_past_n_samples_is_a_corrupt_input_error() {
        let coding = DatasetGenotypeCoding::from_dataset_metadata(false, false);
        let err = shift_alt_decoded_bitmaps(genotype(&[2], &[], &[], true, false), coding, 2, 0)
            .expect_err("out of range");
        assert!(err.contains("corrupt input"), "{err}");
        assert!(err.contains(">= n_samples"), "{err}");
    }

    #[test]
    fn an_encoded_hom_index_past_n_samples_names_the_encoded_homs_slot() {
        let coding = DatasetGenotypeCoding::from_dataset_metadata(false, false);
        let err = shift_alt_decoded_bitmaps(genotype(&[], &[2], &[], true, false), coding, 2, 0)
            .expect_err("out of range");
        assert!(
            err.contains("in encoded_homs"),
            "concat error must name the encoded slot: {err}"
        );
    }
}
