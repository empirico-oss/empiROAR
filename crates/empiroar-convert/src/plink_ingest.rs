//! PLINK `.bed`/`.bim`/`.fam` to roar (`convert --from plink`).
//!
//! Each `.bim` is parsed once, before any writer starts. The orientation
//! preflight, the chromosome plan and the `--variant-list` check read those
//! records, and each triplet's genotype source is then built from them rather
//! than parsing the file again.

mod output_cohort;

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::path::PathBuf;
use std::sync::Arc;
use std::time::{Duration, Instant};

use log::{info, warn};
use rayon::prelude::*;

use empiroar_core::hard_call_rule::{HardCallRule, SourceField};
use empiroar_genotype_io::parquet_utils::{
    make_genotypes_schema, merge_metadata_state, write_chrom_partitions_with_mappings_with_storage,
    write_filtered_metadata_with_storage, write_metadata_run_metrics_with_storage,
    ChromosomeFileMapping, DatasetCodingMetadata, GenotypeBatchSource, MetadataContribution,
    ParquetDatasetMetadata, ParquetSerializingSource, PlinkGenotypeSource,
};
use empiroar_genotype_io::plink_utils::{ChromStats, ParsedBim};
use empiroar_genotype_io::variant_list::VariantList;
use empiroar_genotype_io::variant_row_filter::{
    VariantFilterStats, VariantFilterStatsSink, VariantRowFilter,
};
use empiroar_runtime::resource_profile::{
    write_resource_profile_timeseries, ResourceProfileConfig, ResourceProfileSession,
};
use empiroar_storage::StorageBackend;

use empiroar_genotype_io::sample_selection::SampleFilterProvenance;

use crate::run::ConvertConfig;
use crate::sharded_write::PlannedWrites;
use empiroar_genotype_io::parquet_utils::chromosome_write_plan::{
    commit_replacing, ChunkWriteAction, ReplacedChromosomes,
};
use output_cohort::{OutputCohort, OutputCohortSource};

/// The PLINK variant filter and the sink its per-row decisions are counted in.
type RowFilter = (Arc<dyn VariantRowFilter>, Arc<dyn VariantFilterStatsSink>);

pub fn execute_plink_conversion(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    use empiroar_genotype_io::plink_utils::{compute_chrom_stats, read_fam_file};

    config.reject_hard_calls("--from plink")?;
    config.reject_exclude_samples("`--from plink`")?;
    empiroar_genotype_io::parquet_utils::qc_embedding::reject_if_embed_variant_qc_requested(
        config.embed_variant_qc,
        config.embed_variant_qc_hwe,
    )?;

    let start_time = Instant::now();
    let resource_profile_config = ResourceProfileConfig {
        enabled: config.resource_profile_enabled,
        interval: Duration::from_secs_f64(config.resource_profile_interval_seconds),
        output_timeseries_path: config.resource_profile_output_timeseries.clone(),
    };
    let resource_profile_session = ResourceProfileSession::start(resource_profile_config);
    let mut config = config;
    let result: Result<usize, Box<dyn Error>> = (|| {
        let staged_inputs = crate::convert_input_staging::stage_convert_inputs(
            config.bed_path.as_deref(),
            config.bim_path.as_deref(),
            config.fam_path.as_deref(),
            config.bed_glob.as_deref(),
            config.variant_list_file.as_deref(),
            config.filter_sample_set_file.as_deref(),
            &config.working_dir,
        )?;
        config.variant_list_file = staged_inputs.staged_variant_list_file;
        config.filter_sample_set_file = staged_inputs.staged_filter_samples_file;

        let variant_list = config
            .variant_list_file
            .as_deref()
            .map(VariantList::load)
            .transpose()?;
        let mut variant_list_matcher = variant_list.as_ref().map(|list| list.matcher());

        let mut triplets = Vec::with_capacity(staged_inputs.triplets.len());
        for staged in staged_inputs.triplets {
            empiroar_core::cancel::check_cancelled()?;
            let bim = ParsedBim::read(&staged.bim_path)?;
            if let Some(matcher) = variant_list_matcher.as_mut() {
                for id in bim.canonical_ids() {
                    matcher.observe(id);
                }
            }
            // When `--ref-from-id` is set, reject rsID/synthesized-id inputs
            // before any writer starts, so a BIM that cannot be oriented from
            // its ids fails fast with no orphaned output. This guarantee is
            // scoped to the convert entry point; direct library callers of
            // PlinkGenotypeSource / PlinkAlleleAligner{ref_from_id} are
            // responsible for the same check (see PlinkAlleleAligner::align).
            if config.ref_from_id {
                crate::convert::ref_from_id_preflight::validate_ref_from_id_bim(
                    bim.records(),
                    &staged.bim_path,
                )?;
            }
            triplets.push(PlinkTriplet {
                bed_path: staged.bed_path,
                fam_path: staged.fam_path,
                chrom_stats: compute_chrom_stats(bim.records()),
                bim,
            });
        }
        if triplets.is_empty() {
            return Err("No PLINK triplets were resolved for conversion".into());
        }
        if let Some(matcher) = variant_list_matcher {
            matcher.finish()?;
        }

        let fam_ids = read_fam_file(&triplets[0].fam_path)?;
        for t in triplets.iter().skip(1) {
            let ids = read_fam_file(&t.fam_path)?;
            if ids != fam_ids {
                return Err(format!("Sample ID mismatch: {}", t.fam_path.display()).into());
            }
        }

        info!("Converting PLINK files to parquet format...");
        info!(
            "  - Inputs: {} triplet(s), output: {}, threads: {}, genotype compression: {}",
            triplets.len(),
            config.output_path,
            config.num_threads,
            config.genotype_compression,
        );
        execute_triplet_conversion(
            &config,
            triplets,
            &fam_ids,
            variant_list.map(VariantList::into_ids),
        )
    })();
    let total_rows = match result {
        Ok(rows) => rows,
        Err(err) => {
            resource_profile_session.abort();
            return Err(err);
        }
    };

    let resource_profile_outcome = resource_profile_session.finish();
    empiroar_core::cancel::check_cancelled()?;
    if let (Some(timeseries_path), Some(samples)) = (
        resource_profile_outcome.output_timeseries_path.as_deref(),
        resource_profile_outcome.samples.as_deref(),
    ) {
        let timeseries_result = empiroar_storage::create_storage_backend(timeseries_path)
            .map_err(|e| e.to_string())
            .and_then(|timeseries_storage| {
                write_resource_profile_timeseries(
                    samples,
                    timeseries_path,
                    timeseries_storage.as_ref(),
                )
                .map_err(|e| e.to_string())
            });
        if let Err(err) = timeseries_result {
            warn!(
                "Resource profile time series write failed; continuing without it: {}",
                err
            );
        }
    }
    let elapsed = start_time.elapsed();
    let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|e| -> Box<dyn Error> { e })?;
    write_metadata_run_metrics_with_storage(
        &config.output_path,
        elapsed.as_secs_f64(),
        resource_profile_outcome.summary,
        output_storage.as_ref(),
    )?;
    info!(
        "Conversion complete in {:.2?}. Wrote {} variants",
        elapsed, total_rows
    );
    Ok(())
}

struct PlinkTriplet {
    bed_path: PathBuf,
    fam_path: PathBuf,
    chrom_stats: HashMap<String, ChromStats>,
    bim: ParsedBim,
}

struct PlinkAlignmentContext {
    /// Indexed FASTA when `--reference` is supplied. Orientation via
    /// `--ref-from-id` / `--bim-ref-allele a1|a2` runs without it; `unknown`
    /// requires it.
    reference: Option<Arc<dyn crate::convert::ReferenceGenome>>,
    aligner: Arc<dyn crate::convert::AlleleAligner>,
    report: Arc<crate::convert::ConversionReportAccumulator>,
    unaligned_policy: empiroar_core::ReferenceUnalignedVariants,
}

/// Whether reference-aware alignment should run at all. Alignment is engaged
/// when a FASTA is supplied, when the id declares REF/ALT (`--ref-from-id`), or
/// when a BIM column is declared the reference (`--bim-ref-allele a1|a2`).
/// Plain `unknown` with no FASTA has nothing to orient against, so the
/// provisional PLINK labels stand and alignment is skipped.
fn plink_alignment_requested(config: &ConvertConfig) -> bool {
    config.reference_path.is_some()
        || config.ref_from_id
        || config.bim_ref_allele != empiroar_core::BimRefAllele::Unknown
}

fn build_plink_alignment_context(
    config: &ConvertConfig,
) -> Result<Option<PlinkAlignmentContext>, Box<dyn Error>> {
    if !plink_alignment_requested(config) {
        warn!(
            "No --reference / --ref-from-id / --bim-ref-allele supplied; PLINK alleles use default orientation (A1=ALT, A2=REF) without reference validation"
        );
        return Ok(None);
    }
    let reference: Option<Arc<dyn crate::convert::ReferenceGenome>> = match &config.reference_path {
        Some(path) => Some(Arc::new(crate::convert::FastaReferenceGenome::open(path)?)),
        None => None,
    };
    Ok(Some(PlinkAlignmentContext {
        reference,
        aligner: Arc::new(crate::convert::PlinkAlleleAligner::new(
            config.bim_ref_allele,
            config.ref_from_id,
        )),
        report: Arc::new(crate::convert::ConversionReportAccumulator::new()),
        unaligned_policy: config.reference_unaligned_variants,
    }))
}

/// The PLINK ingest's decorator stack. The cohort remap runs after the
/// variant filter inside `source` (QC counts in `.fam` index space) and
/// before minor encoding, which complements against the written cohort's
/// width.
fn wrap_plink_genotype_source(
    source: Arc<PlinkGenotypeSource>,
    alignment: Option<&PlinkAlignmentContext>,
    cohort: &Arc<OutputCohort>,
) -> Box<dyn GenotypeBatchSource> {
    use crate::convert::{wrap_with_minor_encoding, ReferenceAligningSource};

    let mut boxed: Box<dyn GenotypeBatchSource> = if let Some(ctx) = alignment {
        Box::new(ReferenceAligningSource::wrap(
            source,
            Arc::clone(&ctx.aligner),
            ctx.reference.clone(),
            Arc::clone(&ctx.report),
            ctx.unaligned_policy,
        ))
    } else {
        Box::new(source)
    };
    if cohort.needs_remap() {
        boxed = Box::new(OutputCohortSource::wrap(boxed, Arc::clone(cohort)));
    }
    wrap_with_minor_encoding(boxed, cohort.sample_ids().len() as u32, false)
}

fn execute_triplet_conversion(
    config: &ConvertConfig,
    triplets: Vec<PlinkTriplet>,
    fam_ids: &[String],
    variant_ids: Option<HashSet<String>>,
) -> Result<usize, Box<dyn Error>> {
    let filter_path = config.filter_sample_set_file.as_deref();
    let filter_samples = filter_path
        .map(empiroar_genotype_io::sample_selection::load_sample_id_set)
        .transpose()?;
    let cohort = Arc::new(OutputCohort::resolve(
        fam_ids,
        filter_samples.as_ref(),
        filter_path.map(|path| SampleFilterProvenance {
            flag: "--filter-samples",
            path,
        }),
        &config.layout_optimization,
    )?);
    let row_filter = build_row_filter(config, variant_ids, &cohort, fam_ids)?;
    let alignment = build_plink_alignment_context(config)?;

    let mut chromosomes: Vec<String> = triplets
        .iter()
        .flat_map(|t| t.chrom_stats.keys().cloned())
        .collect::<HashSet<_>>()
        .into_iter()
        .collect();
    chromosomes.sort();
    config.retain_requested_chromosomes(&mut chromosomes)?;

    let (sources, chrom_stats): (Vec<Arc<PlinkGenotypeSource>>, Vec<_>) = triplets
        .into_iter()
        .map(|t| {
            let source = PlinkGenotypeSource::from_parsed(
                &t.bed_path,
                t.bim,
                fam_ids.to_vec(),
                row_filter.clone(),
            );
            (Arc::new(source), t.chrom_stats)
        })
        .unzip();

    let output_storage = empiroar_storage::create_storage_backend(&config.output_path)
        .map_err(|e| -> Box<dyn Error> { e })?;
    let existing_metadata =
        empiroar_genotype_io::parquet_utils::read_existing_metadata_with_storage(
            &config.output_path,
            output_storage.as_ref(),
        )?;

    let written = write_chromosomes(
        config,
        &chromosomes,
        &sources,
        &chrom_stats,
        &cohort,
        alignment.as_ref(),
        existing_metadata.as_ref(),
        output_storage.as_ref(),
    )?;
    commit_or_refuse_empty(
        config,
        &cohort,
        written.mappings,
        written.replaced,
        existing_metadata.as_ref(),
        row_filter.as_ref(),
        alignment.as_ref(),
        output_storage.as_ref(),
    )?;
    write_reports(
        config,
        row_filter,
        alignment.as_ref(),
        output_storage.as_ref(),
    )?;
    Ok(written.rows)
}

/// The variant filter, with `--filter-samples` as its QC population. `None`
/// when no variant list or threshold was given.
fn build_row_filter(
    config: &ConvertConfig,
    variant_ids: Option<HashSet<String>>,
    cohort: &OutputCohort,
    fam_ids: &[String],
) -> Result<Option<RowFilter>, Box<dyn Error>> {
    use empiroar_variant_ops::convert_filters::{ConvertVariantFilter, FilterStatsAccumulator};

    let filter = ConvertVariantFilter::new_with_variant_ids(
        variant_ids,
        config.thresholds(),
        config.min_hwe_pvalue,
        cohort.qc_samples(),
        fam_ids,
    )?;
    Ok(filter
        .map(|filter| -> RowFilter { (Arc::new(filter), Arc::new(FilterStatsAccumulator::new())) }))
}

struct WrittenChromosomes {
    rows: usize,
    mappings: Vec<ChromosomeFileMapping>,
    replaced: ReplacedChromosomes,
}

/// Plan every chromosome, then claim and write each, in parallel across
/// chromosomes and in position order across the triplets within one.
#[allow(clippy::too_many_arguments)]
fn write_chromosomes(
    config: &ConvertConfig,
    chromosomes: &[String],
    sources: &[Arc<PlinkGenotypeSource>],
    chrom_stats: &[HashMap<String, ChromStats>],
    cohort: &Arc<OutputCohort>,
    alignment: Option<&PlinkAlignmentContext>,
    existing_metadata: Option<&ParquetDatasetMetadata>,
    output_storage: &dyn StorageBackend,
) -> Result<WrittenChromosomes, Box<dyn Error>> {
    let schema = make_genotypes_schema();
    let triplets: Vec<Vec<(usize, &ChromStats)>> = chromosomes
        .iter()
        .map(|chrom| {
            let mut chrom_triplets: Vec<(usize, &ChromStats)> = chrom_stats
                .iter()
                .enumerate()
                .filter_map(|(idx, stats)| stats.get(chrom.as_str()).map(|s| (idx, s)))
                .collect();
            chrom_triplets.sort_by_key(|(_, stats)| stats.min_pos);
            chrom_triplets
        })
        .collect();
    let chunk_ranges: Vec<Vec<(u32, u32)>> = triplets
        .iter()
        .map(|chrom_triplets| {
            chrom_triplets
                .iter()
                .map(|(_, stats)| (stats.min_pos, stats.max_pos))
                .collect()
        })
        .collect();
    let planned = PlannedWrites::plan(
        config,
        chromosomes,
        &chunk_ranges,
        existing_metadata,
        output_storage,
    )?;
    let replaced = planned.begin(config, existing_metadata, output_storage)?;

    let per_chrom: Vec<(usize, Vec<ChromosomeFileMapping>)> =
        empiroar_runtime::span_block!("convert.process_chromosomes", {
            #[cfg_attr(not(feature = "otel"), allow(clippy::let_unit_value))]
            let otel_cx = empiroar_runtime::otel_capture_context!();
            planned
                .par_iter()
                .zip(triplets.par_iter())
                .map(|((chrom, plan), chrom_triplets)| {
                    empiroar_core::cancel::check_cancelled()?;
                    empiroar_runtime::otel_attach_context!(otel_cx);
                    let mut rows = 0usize;
                    let mut file_idx = plan.start_file_index;
                    let mut mappings = Vec::new();
                    for (chunk_idx, (triplet_idx, _)) in chrom_triplets.iter().enumerate() {
                        empiroar_core::cancel::check_cancelled()?;
                        if matches!(
                            plan.chunk_actions[chunk_idx],
                            ChunkWriteAction::SkipExisting
                        ) {
                            continue;
                        }
                        let genotype_source = wrap_plink_genotype_source(
                            Arc::clone(&sources[*triplet_idx]),
                            alignment,
                            cohort,
                        );
                        let source = ParquetSerializingSource::new(genotype_source);
                        let summary = write_chrom_partitions_with_mappings_with_storage(
                            &config.output_path,
                            chrom.as_str(),
                            file_idx,
                            schema.clone(),
                            &source,
                            &config.shard_write_options(),
                            output_storage,
                        )?;
                        rows += summary.rows_written;
                        // Advance by the indices this call reserved, not by the
                        // files it actually wrote: an empty window writes
                        // nothing but still owns its part index, and reusing it
                        // would overwrite a live part file.
                        file_idx += summary.indices_consumed;
                        mappings.extend(summary.file_mappings);
                    }

                    Ok::<_, Box<dyn Error + Send + Sync>>((rows, mappings))
                })
                .collect::<Result<Vec<_>, _>>()
                .map_err(|e| -> Box<dyn Error> { e })?
        });

    Ok(WrittenChromosomes {
        rows: per_chrom.iter().map(|(rows, _)| *rows).sum(),
        mappings: per_chrom
            .into_iter()
            .flat_map(|(_, mappings)| mappings)
            .collect(),
        replaced,
    })
}

/// Commit the written parts, or refuse a run whose filters kept nothing.
///
/// The refusal is counted by the filter rather than from the rows written,
/// which is also zero for a resumed run whose chunks were all already present.
/// Rejecting every row this run read is refused only when the committed
/// dataset would hold no variants, which the commit's own merge decides: an
/// overwrite replaces the whole metadata, so it keeps nothing from before, not
/// even chromosomes it did not read; an append or error-if-exists run keeps
/// what is already committed and succeeds. A refused run commits nothing, so
/// an overwrite's previous dataset stays as it was.
fn commit_or_refuse_empty(
    config: &ConvertConfig,
    cohort: &OutputCohort,
    new_file_mappings: Vec<ChromosomeFileMapping>,
    replaced: ReplacedChromosomes,
    existing_metadata: Option<&ParquetDatasetMetadata>,
    row_filter: Option<&RowFilter>,
    alignment: Option<&PlinkAlignmentContext>,
    output_storage: &dyn StorageBackend,
) -> Result<(), Box<dyn Error>> {
    let nothing_passed = row_filter.and_then(|(_, stats)| {
        let stats = stats.snapshot();
        (stats.total_input > 0 && stats.passed == 0)
            .then(|| no_variants_remain(config, &stats, cohort.qc_samples().map(<[String]>::len)))
    });
    let contribution = MetadataContribution {
        sample_ids: cohort.sample_ids().to_vec(),
        description: config.description.clone(),
        new_file_mappings,
        duration_seconds: None,
        resource_profile: None,
        coding: DatasetCodingMetadata::new(
            alignment.is_some(),
            true,
            alignment.map(|ctx| ctx.unaligned_policy),
        )
        .with_hard_calls(Some(HardCallRule::file(SourceField::Genotypes))),
    };
    if let Some(message) = nothing_passed {
        let committed = merge_metadata_state(existing_metadata, &contribution, config.write_mode)?;
        if committed.total_entity_count == 0 {
            return Err(message.into());
        }
    }

    empiroar_core::cancel::check_cancelled()?;
    commit_replacing(
        &config.output_path,
        contribution,
        config.write_mode,
        replaced,
        output_storage,
    )
}

/// The filter statistics and the reference-alignment report, beside the
/// committed dataset.
fn write_reports(
    config: &ConvertConfig,
    row_filter: Option<RowFilter>,
    alignment: Option<&PlinkAlignmentContext>,
    output_storage: &dyn StorageBackend,
) -> Result<(), Box<dyn Error>> {
    if let Some((filter, stats_acc)) = row_filter {
        empiroar_core::cancel::check_cancelled()?;
        let final_stats = stats_acc.snapshot();
        let mut filter_criteria = filter.filter_criteria();
        filter_criteria.variant_list_file = config.variant_list_file.clone();
        write_filtered_metadata_with_storage(
            &config.output_path,
            &final_stats,
            filter_criteria,
            Some(filter.sample_set_id().to_string()),
            output_storage,
        )?;
        info!(
            "Filter statistics: total input {}, passed {}, filtered {} ({})",
            final_stats.total_input,
            final_stats.passed,
            final_stats.total_filtered(),
            final_stats.to_filter_tally()
        );
    }

    if let Some(ctx) = alignment {
        empiroar_core::cancel::check_cancelled()?;
        let report = ctx.report.finish();
        crate::convert::write_conversion_report_with_storage(
            &config.output_path,
            config.reference_path.as_deref(),
            &report,
            output_storage,
        )?;
        info!(
            "Reference alignment: kept {}, skipped {}",
            report.total_kept, report.total_skipped
        );
    }
    Ok(())
}

/// Why a PLINK ingest's filters kept nothing: each flag that rejected rows,
/// with its count, and the cohort the thresholds were counted over when
/// `--filter-samples` narrowed it.
fn no_variants_remain(
    config: &ConvertConfig,
    stats: &VariantFilterStats,
    qc_samples: Option<usize>,
) -> String {
    let given = config.row_filter_flags();
    let named = |candidates: &[&'static str]| {
        candidates
            .iter()
            .copied()
            .filter(|flag| given.contains(flag))
            .collect::<Vec<_>>()
            .join("/")
    };
    let rejections = [
        (stats.rejected_by_variant_list, named(&["--variant-list"])),
        (stats.rejected_by_mac, named(&["--min-mac", "--max-mac"])),
        (stats.rejected_by_maf, named(&["--min-maf", "--max-maf"])),
        (stats.rejected_by_missingness, named(&["--max-missing"])),
        (stats.rejected_by_hwe, named(&["--min-hwe"])),
    ];
    let reasons: Vec<String> = rejections
        .iter()
        .filter(|(count, _)| *count > 0)
        .map(|(count, flags)| format!("{flags} rejected {count}"))
        .collect();
    let mut message = format!(
        "No variants remain after filtering: all {} input variants were rejected ({}).",
        stats.total_input,
        reasons.join(", ")
    );
    let thresholds_rejected = stats.total_input > stats.rejected_by_variant_list;
    if let Some(samples) = qc_samples.filter(|_| thresholds_rejected) {
        message.push_str(&format!(
            " The thresholds are counted over the {samples} --filter-samples samples."
        ));
    }
    message
}
