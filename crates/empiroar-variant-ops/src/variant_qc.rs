use std::error::Error;
use std::path::Path;
use std::time::Instant;

use polars::prelude::*;
use rayon::prelude::*;

use crate::variant_qc_timing::PhaseTimer;
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{AltCodedGenotype, DatasetGenotypeCoding};
use empiroar_genotype_io::container_scope::union_decode_scope;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockMetadata, BlockPlanRequest, GenotypeRepository, IdentityColumns, ParquetGenotypeRepository,
};
use empiroar_identity::sample_utils::SampleSet;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use empiroar_identity::variant_utils::{RegionalInterval, VariantFilter};

/// Controls which sample ID lists to resolve from bitmap intersections
#[derive(Debug, Clone)]
pub struct SampleIdOptions {
    pub all_sample_ids: Vec<String>,
    pub include_missing: bool,
    pub include_ref: bool,
}

/// Borrowed view of SampleIdOptions for passing into batch functions
#[derive(Debug, Clone, Copy)]
pub struct SampleIdOptionsRef<'a> {
    pub all_sample_ids: &'a [String],
    pub include_missing: bool,
    pub include_ref: bool,
}

impl SampleIdOptions {
    pub fn as_ref(&self) -> SampleIdOptionsRef<'_> {
        SampleIdOptionsRef {
            all_sample_ids: &self.all_sample_ids,
            include_missing: self.include_missing,
            include_ref: self.include_ref,
        }
    }
}

/// Comprehensive variant QC metrics for a single variant within a sample set
#[derive(Debug, Clone)]
pub struct VariantQCMetrics {
    pub sample_set_id: String,
    pub variant_id: String,
    /// ROAR chromosome partition the variant was read from.
    ///
    /// Empty when the metric was built without a dataset partition (unit tests
    /// and the single-variant helper). The results writer refuses to emit a
    /// row whose chromosome is empty: the Hive path has no honest value for it.
    pub chrom: String,

    pub n_het: u32,
    pub n_hom_alt: u32,
    pub n_hom_ref: u32,
    pub n_missing: u32,
    pub n_not_missing: u32,

    pub ac: u32,
    pub aaf: f64,
    pub maf: f64,
    pub mac: u32,

    pub hwe_pvalue: Option<f64>,

    pub het_sample_ids: Option<Vec<String>>,
    pub hom_alt_sample_ids: Option<Vec<String>>,
    pub missing_sample_ids: Option<Vec<String>>,
    pub hom_ref_sample_ids: Option<Vec<String>>,
}

/// Legacy struct for backward compatibility
#[derive(Debug)]
pub struct VariantQC {
    pub maf: f64,
    pub missingness: f64,
    pub hwe_pvalue: f64,
}

impl VariantQC {
    pub fn new(maf: f64, missingness: f64, hwe_pvalue: f64) -> Self {
        Self {
            maf,
            missingness,
            hwe_pvalue,
        }
    }
}

/// Batch variant QC function that processes multiple variants for one sample set.
///
/// When `sample_id_opts` is `Some`, resolves bitmap indices to sample ID strings.
/// Het and hom-alt lists are always included; missing and ref are gated by the booleans.
pub fn calculate_batch_variant_qc_metrics(
    genotypes: &[AltCodedGenotype],
    sample_set: &SampleSet,
    hwe_enabled: bool,
    sample_id_opts: Option<SampleIdOptionsRef<'_>>,
) -> Vec<VariantQCMetrics> {
    calculate_batch_variant_qc_metrics_for_chrom(
        genotypes,
        sample_set,
        hwe_enabled,
        sample_id_opts,
        "",
    )
}

/// [`calculate_batch_variant_qc_metrics`] with the ROAR chromosome partition
/// the batch was read from. `chrom` is stored on every row; it is not parsed
/// out of the variant id.
pub fn calculate_batch_variant_qc_metrics_for_chrom(
    genotypes: &[AltCodedGenotype],
    sample_set: &SampleSet,
    hwe_enabled: bool,
    sample_id_opts: Option<SampleIdOptionsRef<'_>>,
    chrom: &str,
) -> Vec<VariantQCMetrics> {
    let batch_size = genotypes.len();
    let mut results = Vec::with_capacity(batch_size);

    let mut batch_counts = Vec::with_capacity(batch_size);
    let mut acs = Vec::with_capacity(batch_size);
    let mut aafs = Vec::with_capacity(batch_size);
    let mut mafs = Vec::with_capacity(batch_size);
    let mut macs = Vec::with_capacity(batch_size);
    let mut batch_sample_ids: Vec<(
        Option<Vec<String>>,
        Option<Vec<String>>,
        Option<Vec<String>>,
        Option<Vec<String>>,
    )> = Vec::with_capacity(batch_size);

    let sample_set_size = sample_set.samples.cardinality();

    use empiroar_core::genotype_orientation::naive_bitmap_counts;

    for alt_coded in genotypes {
        let genotype = alt_coded.genotype();
        let (n_het, n_hom_alt, n_missing, n_total) =
            naive_bitmap_counts(genotype, &sample_set.samples);
        let n_hom_ref = n_total
            .saturating_sub(n_missing)
            .saturating_sub(n_hom_alt)
            .saturating_sub(n_het);
        let n_het = n_het as u32;
        let n_hom_alt = n_hom_alt as u32;
        let n_hom_ref = n_hom_ref as u32;
        let n_missing = n_missing as u32;
        let n_not_missing = sample_set_size as u32 - n_missing;

        batch_counts.push((n_het, n_hom_alt, n_hom_ref, n_missing, n_not_missing));

        if let Some(opts) = sample_id_opts {
            let resolve = |bitmap: &croaring::Bitmap| -> Vec<String> {
                bitmap
                    .iter()
                    .map(|idx| opts.all_sample_ids[idx as usize].clone())
                    .collect()
            };

            let het_ids = resolve(&genotype.hets.and(&sample_set.samples));
            let hom_alt_ids = resolve(&genotype.encoded_homs.and(&sample_set.samples));

            let missing_ids = if opts.include_missing {
                Some(resolve(&sample_set.samples.and(&genotype.missings)))
            } else {
                None
            };

            let ref_ids = if opts.include_ref {
                let ref_bitmap = sample_set
                    .samples
                    .andnot(&genotype.hets)
                    .andnot(&genotype.encoded_homs)
                    .andnot(&genotype.missings);
                Some(resolve(&ref_bitmap))
            } else {
                None
            };

            batch_sample_ids.push((Some(het_ids), Some(hom_alt_ids), missing_ids, ref_ids));
        } else {
            batch_sample_ids.push((None, None, None, None));
        }
    }

    for &(n_het, n_hom_alt, _, _, n_not_missing) in &batch_counts {
        let ac = n_het + 2 * n_hom_alt;
        let aaf = if n_not_missing == 0 {
            0.0
        } else {
            ac as f64 / (2.0 * n_not_missing as f64)
        };
        let maf = if aaf < 0.5 { aaf } else { 1.0 - aaf };
        let mac = if aaf < 0.5 {
            ac
        } else {
            n_not_missing * 2 - ac
        };

        acs.push(ac);
        aafs.push(aaf);
        mafs.push(maf);
        macs.push(mac);
    }

    let hwe_pvalues = if hwe_enabled {
        let hwe_counts: Vec<(u32, u32, u32)> = batch_counts
            .iter()
            .map(|&(n_het, n_hom_alt, n_hom_ref, _, _)| (n_hom_ref, n_het, n_hom_alt))
            .collect();
        Some(calculate_batch_hwe_pvalues(&hwe_counts))
    } else {
        None
    };

    for (i, alt_coded) in genotypes.iter().enumerate() {
        let genotype = alt_coded.genotype();
        let (n_het, n_hom_alt, n_hom_ref, n_missing, n_not_missing) = batch_counts[i];
        let hwe_pvalue = hwe_pvalues.as_ref().map(|pvalues| pvalues[i]);
        let (het_sample_ids, hom_alt_sample_ids, missing_sample_ids, hom_ref_sample_ids) =
            std::mem::take(&mut batch_sample_ids[i]);

        results.push(VariantQCMetrics {
            sample_set_id: sample_set.sample_set_id.clone(),
            variant_id: genotype.variant_id.clone(),
            chrom: chrom.to_string(),
            n_het,
            n_hom_alt,
            n_hom_ref,
            n_missing,
            n_not_missing,
            ac: acs[i],
            aaf: aafs[i],
            maf: mafs[i],
            mac: macs[i],
            hwe_pvalue,
            het_sample_ids,
            hom_alt_sample_ids,
            missing_sample_ids,
            hom_ref_sample_ids,
        });
    }

    results
}

/// Convenience wrapper for single variant processing.
pub fn calculate_variant_qc_metrics(
    genotype: &AltCodedGenotype,
    sample_set: &SampleSet,
    hwe_enabled: bool,
) -> VariantQCMetrics {
    let results = calculate_batch_variant_qc_metrics(
        std::slice::from_ref(genotype),
        sample_set,
        hwe_enabled,
        None,
    );
    results.into_iter().next().unwrap()
}

/// Batch Hardy-Weinberg equilibrium p-value calculation.
///
/// Each entry is `(n_hom_ref, n_het, n_hom_alt)`; the returned value is the
/// two-sided mid-p exact HWE p-value (see [`hwe_exact_midp_pvalue`]).
fn calculate_batch_hwe_pvalues(counts: &[(u32, u32, u32)]) -> Vec<f64> {
    counts
        .iter()
        .map(|&(n_hom_ref, n_het, n_hom_alt)| hwe_exact_midp_pvalue(n_hom_ref, n_het, n_hom_alt))
        .collect()
}

/// Two-sided mid-p exact Hardy-Weinberg p-value over the Levene-Haldane
/// distribution of the heterozygote count, conditional on the observed allele
/// counts.
///
/// # Algorithm
///
/// Let `n_a` be the minor-allele count and `n_b = 2N - n_a` the major-allele
/// count. The pmf of the heterozygote count `H` (conditional on `n_a`) obeys
/// `P(h+2)/P(h) = (n_a - h)(n_b - h) / ((h+2)(h+1))`. The unnormalized pmf is
/// anchored at `1.0` at the mode (its largest value), so nothing overflows
/// regardless of `N`, and the outward walk stops once terms fall below the
/// mode's 53-bit precision (`< 1e-16`). The mid-p tail is
/// `(sum of P(x) strictly below P(obs) + 0.5 * sum of P(x) equal to P(obs)) / pN`,
/// where terms tied with the observed use Hail's relative `1e-12` tolerance and
/// the tail sum runs down to `P(obs) * 0.5e-16` on each side.
pub(crate) fn hwe_exact_midp_pvalue(n_hom_ref: u32, n_het: u32, n_hom_alt: u32) -> f64 {
    let n = n_hom_ref as u64 + n_het as u64 + n_hom_alt as u64;
    if n == 0 {
        // No samples: no test performed.
        return 1.0;
    }

    // Condition on the minor-allele count. `n_a` counts the rarer allele; which
    // homozygote is "ref" vs "alt" is irrelevant to HWE, so the smaller
    // homozygote class defines the rare allele.
    let rare_hom = n_hom_ref.min(n_hom_alt) as u64;
    let n_a = n_het as u64 + 2 * rare_hom; // minor-allele count
    let n_b = 2 * n - n_a; // major-allele count

    // With fewer than two minor alleles the support is a single point (all
    // heterozygous, or monomorphic). Under mid-p that lone outcome is
    // half-weighted -> 0.5
    if n_a < 2 {
        return 0.5;
    }

    let n_a_i = n_a as i64;
    let n_b_i = n_b as i64;
    let obs_het = n_het as i64;

    // Mode: nearest integer of the correct parity to (n_a+1)(n_b+1)/(2N+3).
    let parity = (n_a % 2) as i64;
    let mode_real = ((n_a + 1) as f64) * ((n_b + 1) as f64) / ((2 * n + 3) as f64);
    let mode =
        (2 * (((mode_real - parity as f64) / 2.0).round() as i64) + parity).clamp(parity, n_a_i);

    // Recurrence step ratios (unnormalized pmf anchored at the mode = 1.0).
    let step_up = |h: i64| {
        ((n_a_i - h) as f64) * ((n_b_i - h) as f64) / (((h + 2) as f64) * ((h + 1) as f64))
    };
    let step_down = |h: i64| {
        (h as f64) * ((h - 1) as f64) / (((n_a_i - h + 2) as f64) * ((n_b_i - h + 2) as f64))
    };

    // Unnormalized probability of the observed heterozygote count, walked from
    // the mode directly so it is correct even deep in a truncated tail
    let p_obs = {
        let mut w = 1.0_f64;
        let mut h = mode;
        while h < obs_het {
            w *= step_up(h);
            h += 2;
            if w == 0.0 {
                break;
            }
        }
        while h > obs_het {
            w *= step_down(h);
            h -= 2;
            if w == 0.0 {
                break;
            }
        }
        w
    };
    if p_obs == 0.0 {
        return 0.0;
    }

    // Normalizer: sum of all non-negligible terms (mode plus both tails > 1e-16).
    let mut p_n = 0.0_f64;
    {
        let mut h = mode;
        let mut w = 1.0_f64;
        while w > 1e-16 {
            p_n += w;
            if h + 2 > n_a_i {
                break;
            }
            w *= step_up(h);
            h += 2;
            if w == 0.0 {
                break;
            }
        }
    }
    {
        let mut h = mode;
        let mut w = 1.0_f64;
        while h - 2 >= parity {
            w *= step_down(h);
            h -= 2;
            if w <= 1e-16 || w == 0.0 {
                break;
            }
            p_n += w;
        }
    }

    // Mid-p tail: sum every outcome no more probable than the observed one, in
    // unnormalized units, over both directions from the mode. `pRU` includes the
    // mode; the left side starts at `mode - 2` so the observed is counted once.
    const TIE_TOL: f64 = 1e-12;
    let cutoff = p_obs * 0.5e-16;
    let mut mid_unn = 0.0_f64;

    // Right side (mode outward, inclusive of the mode).
    {
        let mut h = mode;
        let mut w = 1.0_f64;
        loop {
            let eps = f64::MIN_POSITIVE + TIE_TOL * w.max(p_obs);
            if (w - p_obs).abs() <= eps {
                mid_unn += 0.5 * w; // tied with the observed outcome
            } else if w < p_obs {
                if w <= cutoff {
                    break; // fell below the mid-p precision floor
                }
                mid_unn += w;
            }
            // w > p_obs: more probable than observed, not in the tail.
            if h + 2 > n_a_i {
                break;
            }
            w *= step_up(h);
            h += 2;
            if w == 0.0 {
                break;
            }
        }
    }

    // Left side (mode - 2 outward).
    {
        let mut h = mode;
        let mut w = 1.0_f64;
        while h - 2 >= parity {
            w *= step_down(h);
            h -= 2;
            if w == 0.0 {
                break;
            }
            let eps = f64::MIN_POSITIVE + TIE_TOL * w.max(p_obs);
            if (w - p_obs).abs() <= eps {
                mid_unn += 0.5 * w;
            } else if w < p_obs {
                if w <= cutoff {
                    break;
                }
                mid_unn += w;
            }
            // w > p_obs: skip and keep walking outward.
        }
    }

    (mid_unn / p_n).clamp(0.0, 1.0)
}

/// Plan that prunes files to the requested chromosomes and, when a variant
/// list is also set, keeps that list as a row-level id allowlist.
///
/// Chromosome restriction is the dataset partition, not a parse of the variant
/// id. An id-derived position map is not applied on top of a named chromosome
/// set: RSIDs do not parse to `chrom:pos:ref:alt`, and a missing entry in that
/// map would drop every requested ROAR file. CPRA ids still match by equality.
/// A variant list with no named chromosomes keeps [`VariantSelectionPlan::new`]
/// position pruning, which is what GWAS and LD use.
///
/// `regions` are added on top of either shape and prune row groups by their
/// footer position range. They narrow, never widen, the other dimensions.
pub(crate) fn selection_plan(
    variant_filter: Option<&VariantFilter>,
    chromosomes: Option<&[String]>,
    regions: &[RegionalInterval],
) -> Option<VariantSelectionPlan> {
    let plan = id_and_chromosome_plan(variant_filter, chromosomes);
    if regions.is_empty() {
        return plan;
    }
    Some(
        plan.unwrap_or_default()
            .with_regional_intervals(regions.to_vec()),
    )
}

fn id_and_chromosome_plan(
    variant_filter: Option<&VariantFilter>,
    chromosomes: Option<&[String]>,
) -> Option<VariantSelectionPlan> {
    let Some(chromosomes) = chromosomes.filter(|names| !names.is_empty()) else {
        return variant_filter.map(VariantSelectionPlan::from_variant_filter);
    };
    let variant_ids = variant_filter.and_then(|filter| {
        VariantSelectionPlan::from_variant_filter(filter)
            .variant_id_set()
            .map(|ids| ids.iter().cloned().collect())
    });
    Some(
        VariantSelectionPlan::with_chromosome_filter_without_position_pruning(
            chromosomes.iter().cloned(),
            variant_ids,
        ),
    )
}

/// Configuration for the variant QC runner
#[derive(Debug, Clone)]
pub struct VariantQCConfig {
    pub num_threads: Option<usize>,
    pub hwe_enabled: bool,
    pub batch_size: usize,
    pub sample_id_options: Option<SampleIdOptions>,
}

impl Default for VariantQCConfig {
    fn default() -> Self {
        Self {
            num_threads: None,
            hwe_enabled: false,
            batch_size: 1000,
            sample_id_options: None,
        }
    }
}

/// Results from variant QC analysis
#[derive(Debug)]
pub struct VariantQCResults {
    /// QC metrics for each variant and sample set combination
    pub metrics: Vec<VariantQCMetrics>,
    /// Processing statistics
    pub total_variants_processed: usize,
    /// Processing time in milliseconds
    pub processing_time_ms: u64,
}

#[derive(Debug, Clone, Copy)]
pub struct StorageCodingContext {
    pub dataset_coding: DatasetGenotypeCoding,
    pub master_n_samples: u32,
}

/// Parallel variant QC runner that streams variants from a genotype repository
///
/// This is the main entry point for running variant QC analysis on large datasets.
/// It efficiently processes variants in parallel using rayon.
pub struct VariantQCRunner<'a> {
    genotype_repo: &'a dyn GenotypeRepository,
    config: VariantQCConfig,
    storage_coding: StorageCodingContext,
}

impl<'a> VariantQCRunner<'a> {
    /// Create a new variant QC runner
    pub fn new(
        genotype_repo: &'a dyn GenotypeRepository,
        config: VariantQCConfig,
        storage_coding: StorageCodingContext,
    ) -> Self {
        Self {
            genotype_repo,
            config,
            storage_coding,
        }
    }

    /// Run variant QC analysis, optionally filtering to specific variants.
    #[cfg_attr(
        feature = "otel",
        tracing::instrument(skip_all, name = "variant_qc.run_analysis")
    )]
    pub fn run_qc_analysis(
        &self,
        sample_sets: &[SampleSet],
        variant_filter: Option<&VariantFilter>,
    ) -> Result<VariantQCResults, Box<dyn Error>> {
        self.run_qc_analysis_with_timer(sample_sets, variant_filter, None, &[], &PhaseTimer::new())
    }

    /// Same as [`run_qc_analysis`] but credits per-phase wall-clock to a caller-supplied
    /// [`PhaseTimer`]. Allows the CLI driver to combine streaming-loop timings with
    /// setup / output timings into a single phase report.
    ///
    /// When the `qc-debug-timing` feature is disabled (the default), every `timer`
    /// call compiles to a no-op on a zero-sized type — production builds incur no
    /// cost from this method.
    /// `chromosomes` restricts the block plan to those ROAR partitions. A
    /// variant-list filter still applies as a row allowlist, but it does not
    /// prune a named partition through an id-derived position map.
    ///
    /// `regions` prune row groups by footer position, and each decoded row of
    /// a selected row group is kept only when its stored `chrom`/`pos` lies in
    /// an interval.
    pub fn run_qc_analysis_with_timer(
        &self,
        sample_sets: &[SampleSet],
        variant_filter: Option<&VariantFilter>,
        chromosomes: Option<&[String]>,
        regions: &[RegionalInterval],
        timer: &PhaseTimer,
    ) -> Result<VariantQCResults, Box<dyn Error>> {
        let start_time = Instant::now();

        let pool_g = timer.start();
        let _pool = if let Some(num_threads) = self.config.num_threads {
            Some(
                rayon::ThreadPoolBuilder::new()
                    .num_threads(num_threads)
                    .build()?,
            )
        } else {
            None
        };
        timer.stop("setup.rayon_pool", pool_g);

        let filtering = variant_filter.is_some();
        log::info!(
            "Starting variant QC analysis with {} sample sets (filtered={})",
            sample_sets.len(),
            filtering
        );
        log::info!(
            "Configuration: HWE={}, batch_size={}, threads={:?}",
            self.config.hwe_enabled,
            self.config.batch_size,
            self.config.num_threads
        );

        let sample_id_opts_ref = self.config.sample_id_options.as_ref().map(|o| o.as_ref());
        let hwe_enabled = self.config.hwe_enabled;
        let storage_coding = self.storage_coding;

        // Try to push the variant filter into parquet row-group / file skipping.
        // Predicates that cannot be evaluated from a variant ID alone (allele lists,
        // variant types, MAF, biallelic, custom predicates) are intentionally left
        // for the post-decode `matches_variant` safety net below.
        let plan_g = timer.start();
        let selection_plan = selection_plan(variant_filter, chromosomes, regions);
        // One block is decoded once and counted against every configured set.
        // The universe is that union, built before the request borrows it.
        // A smaller universe under-counts hom-alt on a complemented row.
        let decode_scope = union_decode_scope(
            &sample_sets
                .iter()
                .map(|sample_set| &sample_set.samples)
                .collect::<Vec<_>>(),
        );
        let request = BlockPlanRequest::new(self.config.batch_size)
            .with_selection_plan_opt(selection_plan.as_ref())
            .with_decode_scope(&decode_scope);
        let block_metadata = self.genotype_repo.plan_blocks(&request)?;
        timer.stop("compute.parquet_planning", plan_g);

        // A named chromosome set with an empty plan is an empty result: the
        // runner entry point has already rejected absent partitions, so
        // planning pruned every file (for example a disjoint variant list). Do not
        // stream — `stream_variants` has no partition chromosome and would
        // decode a batch the selection plan already excluded. Streaming is only
        // the unfiltered / no-chromosome-filter fallback (mocks, repos that
        // plan nothing unless a chromosome was named). Intervals are the same
        // case: an empty plan means no row group overlaps any of them, and the
        // stream carries no stored position to check them against.
        let named_chromosomes = chromosomes.is_some_and(|names| !names.is_empty());
        let interval_plan = selection_plan
            .as_ref()
            .filter(|plan| plan.regional_interval_map().is_some());
        let (all_metrics, total_variants) = if block_metadata.is_empty()
            && (named_chromosomes || interval_plan.is_some())
        {
            log::info!(
                "No block plan produced for a named chromosome set or region; returning an empty result"
            );
            (Vec::new(), 0)
        } else if block_metadata.is_empty() {
            log::info!("No block plan produced (planned blocks=0); using stream_variants fallback");
            self.run_streaming_fallback(
                sample_sets,
                variant_filter,
                chromosomes,
                sample_id_opts_ref,
                hwe_enabled,
                storage_coding,
                timer,
            )?
        } else {
            log::info!(
                "Block plan produced {} blocks (push-down active={})",
                block_metadata.len(),
                selection_plan.as_ref().is_some_and(|p| p.has_any_filter())
            );
            self.run_planned_blocks(
                block_metadata,
                sample_sets,
                &decode_scope,
                variant_filter,
                interval_plan,
                sample_id_opts_ref,
                hwe_enabled,
                storage_coding,
                timer,
            )?
        };

        let processing_time = start_time.elapsed();

        log::info!(
            "Variant QC analysis completed: {} variants processed in {:?}",
            total_variants,
            processing_time
        );

        Ok(VariantQCResults {
            metrics: all_metrics,
            total_variants_processed: total_variants,
            processing_time_ms: processing_time.as_millis() as u64,
        })
    }

    /// Read planned blocks in parallel, apply the ID-only safety-net filter, then
    /// decode survivors and run per-sample-set bitmap QC. Each block
    /// reads only the row groups selected by `plan_blocks`, so workloads with a
    /// small variant filter touch only the relevant files / row groups.
    ///
    /// `interval_plan` is set only when the plan carries `--region` intervals.
    /// Those blocks decode the stored locus beside the genotypes, since the
    /// oriented decode carries the id alone and an RSID id has no position.
    fn run_planned_blocks(
        &self,
        block_metadata: Vec<BlockMetadata>,
        sample_sets: &[SampleSet],
        decode_scope: &Bitmap,
        variant_filter: Option<&VariantFilter>,
        interval_plan: Option<&VariantSelectionPlan>,
        sample_id_opts_ref: Option<crate::variant_qc::SampleIdOptionsRef<'_>>,
        hwe_enabled: bool,
        storage_coding: StorageCodingContext,
        timer: &PhaseTimer,
    ) -> Result<(Vec<VariantQCMetrics>, usize), Box<dyn Error>> {
        let mut sample_set_order: Vec<usize> = (0..sample_sets.len()).collect();
        sample_set_order.sort_by_key(|&i| sample_sets[i].sample_count());

        // Use `String` as the per-worker error type because `Box<dyn Error>` is
        // not `Send` and rayon requires Send across worker boundaries. The
        // outer function converts the string back into `Box<dyn Error>`.
        let block_results: Vec<(Vec<VariantQCMetrics>, usize)> = block_metadata
            .into_par_iter()
            .map(|block| -> Result<(Vec<VariantQCMetrics>, usize), String> {
                let decode_g = timer.start();
                let raw = match interval_plan {
                    Some(plan) => {
                        let (genotypes, loci) =
                            ParquetGenotypeRepository::process_block_with_identities_from_metadata(
                                &block,
                                IdentityColumns::Locus,
                                false,
                            )
                            .map_err(|e| {
                                format!("process_block_with_identities_from_metadata failed: {e}")
                            })?;
                        genotypes
                            .into_iter()
                            .filter(|variant| {
                                loci.get(&variant.variant_id).is_some_and(|locus| {
                                    plan.contains_position(&locus.chrom, locus.position)
                                })
                            })
                            .collect::<Vec<_>>()
                    }
                    None => ParquetGenotypeRepository::process_block_oriented_from_metadata(&block)
                        .map_err(|e| format!("process_block_oriented_from_metadata failed: {}", e))?
                        .into_iter()
                        .map(ETXRoaringGenotype::from_oriented_owned)
                        .collect::<Vec<_>>(),
                };
                timer.stop("io.process_block", decode_g);

                let filter_g = timer.start();
                let kept_raw: Vec<ETXRoaringGenotype> = match variant_filter {
                    Some(filter) => raw
                        .into_iter()
                        .filter(|variant| filter.matches_variant(&variant.variant_id))
                        .collect(),
                    None => raw,
                };
                timer.stop("compute.variant_filter", filter_g);

                if kept_raw.is_empty() {
                    return Ok((Vec::new(), 0));
                }

                let storage_decode_g = timer.start();
                let decoded: Vec<AltCodedGenotype> = kept_raw
                    .into_iter()
                    .map(|variant| {
                        storage_coding
                            .dataset_coding
                            .into_alt_coded_for_analysis_within(variant, decode_scope)
                            .map_err(|e| e.to_string())
                    })
                    .collect::<Result<Vec<_>, String>>()?;
                timer.stop("compute.storage_decode", storage_decode_g);

                let kept_count = decoded.len();
                let metrics_capacity = kept_count * sample_sets.len();
                let mut metrics = Vec::with_capacity(metrics_capacity);
                let qc_g = timer.start();
                for &ss_idx in &sample_set_order {
                    metrics.extend(calculate_batch_variant_qc_metrics_for_chrom(
                        &decoded,
                        &sample_sets[ss_idx],
                        hwe_enabled,
                        sample_id_opts_ref,
                        &block.chromosome,
                    ));
                }
                timer.stop("compute.bitmap_qc", qc_g);

                Ok((metrics, kept_count))
            })
            .collect::<Result<Vec<_>, String>>()
            .map_err(|e| -> Box<dyn Error> { e.into() })?;

        let total_variants: usize = block_results.iter().map(|(_, n)| *n).sum();
        let total_metrics: usize = block_results.iter().map(|(m, _)| m.len()).sum();
        let mut all_metrics = Vec::with_capacity(total_metrics);
        for (metrics, _) in block_results {
            all_metrics.extend(metrics);
        }

        Ok((all_metrics, total_variants))
    }

    /// Streaming fallback for repositories that return no block plan
    /// (non-parquet mocks, fully-pruned plans). Mirrors the legacy iterator
    /// behaviour: pull batches from `stream_variants`, apply the ID-only filter,
    /// decode survivors, and run per-sample-set bitmap QC sequentially per batch.
    fn run_streaming_fallback(
        &self,
        sample_sets: &[SampleSet],
        variant_filter: Option<&VariantFilter>,
        chromosomes: Option<&[String]>,
        sample_id_opts_ref: Option<crate::variant_qc::SampleIdOptionsRef<'_>>,
        hwe_enabled: bool,
        storage_coding: StorageCodingContext,
        timer: &PhaseTimer,
    ) -> Result<(Vec<VariantQCMetrics>, usize), Box<dyn Error>> {
        let estimated_metrics_per_batch = self.config.batch_size * sample_sets.len();
        let mut all_metrics = Vec::with_capacity(estimated_metrics_per_batch * 4);
        let mut total_variants = 0;
        let mut batch_idx = 0;

        let stream_g = timer.start();
        let variant_stream = self
            .genotype_repo
            .stream_variants(self.config.batch_size, None)?;
        timer.stop("setup.stream_open", stream_g);
        // Caller enters this path only when no chromosome filter was named.
        // The stream still has no partition chromosome; the continue below is
        // defensive if a named set is ever passed in, and must not be the
        // reason a named empty plan returns no rows.

        let mut sample_set_order: Vec<usize> = (0..sample_sets.len()).collect();
        sample_set_order.sort_by_key(|&i| sample_sets[i].sample_count());

        let mut variant_stream = variant_stream;
        loop {
            let io_g = timer.start();
            let next = variant_stream.next();
            timer.stop("io.next_batch", io_g);

            let Some(variant_batch_result) = next else {
                break;
            };
            let raw = variant_batch_result?;
            if raw.is_empty() {
                continue;
            }

            batch_idx += 1;

            let raw_count = raw.len();
            let filter_g = timer.start();
            let kept_raw: Vec<ETXRoaringGenotype> = match variant_filter {
                Some(filter) => raw
                    .into_iter()
                    .filter(|variant| filter.matches_variant(&variant.variant_id))
                    .collect(),
                None => raw,
            };
            timer.stop("compute.variant_filter", filter_g);

            if kept_raw.is_empty() {
                continue;
            }

            let storage_decode_g = timer.start();
            let decoded = kept_raw
                .into_iter()
                .map(|variant| {
                    storage_coding
                        .dataset_coding
                        .into_alt_coded_for_analysis(variant, storage_coding.master_n_samples)
                })
                .collect::<Result<Vec<_>, _>>()?;
            timer.stop("compute.storage_decode", storage_decode_g);

            log::debug!(
                "Streaming fallback batch {} ({}/{} variants kept)",
                batch_idx,
                decoded.len(),
                raw_count
            );

            // Defensive: the caller already returns empty when chromosomes are
            // named and the plan is empty, so this path is not how that case
            // is handled. A named set still has no partition to match here.
            if chromosomes.is_some_and(|names| !names.is_empty()) {
                continue;
            }

            total_variants += decoded.len();
            all_metrics.reserve(decoded.len() * sample_sets.len());

            let qc_g = timer.start();
            let batch_metrics: Vec<VariantQCMetrics> = sample_set_order
                .par_iter()
                .flat_map(|&ss_idx| {
                    calculate_batch_variant_qc_metrics(
                        &decoded,
                        &sample_sets[ss_idx],
                        hwe_enabled,
                        sample_id_opts_ref,
                    )
                })
                .collect();
            timer.stop("compute.bitmap_qc", qc_g);

            all_metrics.extend(batch_metrics);
        }

        Ok((all_metrics, total_variants))
    }
}

impl VariantQCResults {
    /// Get metrics for a specific variant and sample set
    pub fn get_metrics(&self, variant_id: &str, sample_set_id: &str) -> Option<&VariantQCMetrics> {
        self.metrics
            .iter()
            .find(|m| m.variant_id == variant_id && m.sample_set_id == sample_set_id)
    }

    /// Get all metrics for a specific variant across all sample sets
    pub fn get_variant_metrics(&self, variant_id: &str) -> Vec<&VariantQCMetrics> {
        self.metrics
            .iter()
            .filter(|m| m.variant_id == variant_id)
            .collect()
    }

    /// Get all metrics for a specific sample set across all variants
    pub fn get_sample_set_metrics(&self, sample_set_id: &str) -> Vec<&VariantQCMetrics> {
        self.metrics
            .iter()
            .filter(|m| m.sample_set_id == sample_set_id)
            .collect()
    }

    /// Get summary statistics for the analysis
    pub fn summary(&self) -> VariantQCSummary {
        let sample_sets: std::collections::HashSet<_> =
            self.metrics.iter().map(|m| &m.sample_set_id).collect();

        let variants: std::collections::HashSet<_> =
            self.metrics.iter().map(|m| &m.variant_id).collect();

        VariantQCSummary {
            total_variants: variants.len(),
            total_sample_sets: sample_sets.len(),
            total_metrics: self.metrics.len(),
            processing_time_ms: self.processing_time_ms,
        }
    }

    fn build_dataframe(&self) -> Result<DataFrame, Box<dyn Error>> {
        let mut sample_set_ids = Vec::new();
        let mut variant_ids = Vec::new();
        let mut n_hets = Vec::new();
        let mut n_hom_alts = Vec::new();
        let mut n_hom_refs = Vec::new();
        let mut n_missings = Vec::new();
        let mut n_not_missings = Vec::new();
        let mut acs = Vec::new();
        let mut aafs = Vec::new();
        let mut mafs = Vec::new();
        let mut macs = Vec::new();
        let mut hwe_pvalues = Vec::new();

        for metric in &self.metrics {
            sample_set_ids.push(metric.sample_set_id.clone());
            variant_ids.push(metric.variant_id.clone());
            n_hets.push(metric.n_het);
            n_hom_alts.push(metric.n_hom_alt);
            n_hom_refs.push(metric.n_hom_ref);
            n_missings.push(metric.n_missing);
            n_not_missings.push(metric.n_not_missing);
            acs.push(metric.ac);
            aafs.push(metric.aaf);
            mafs.push(metric.maf);
            macs.push(metric.mac);
            hwe_pvalues.push(metric.hwe_pvalue);
        }

        let mut columns: Vec<Column> = vec![
            Series::new("sample_set_id".into(), sample_set_ids).into(),
            Series::new("genetic_entity_id".into(), variant_ids).into(),
            Series::new("n_het".into(), n_hets).into(),
            Series::new("n_hom_alt".into(), n_hom_alts).into(),
            Series::new("n_hom_ref".into(), n_hom_refs).into(),
            Series::new("n_missing".into(), n_missings).into(),
            Series::new("n_not_missing".into(), n_not_missings).into(),
            Series::new("ac".into(), acs).into(),
            Series::new("aaf".into(), aafs).into(),
            Series::new("maf".into(), mafs).into(),
            Series::new("mac".into(), macs).into(),
            Series::new("hwe_pvalue".into(), hwe_pvalues).into(),
        ];

        let has_het_ids = self
            .metrics
            .first()
            .is_some_and(|m| m.het_sample_ids.is_some());
        let has_missing_ids = self
            .metrics
            .first()
            .is_some_and(|m| m.missing_sample_ids.is_some());
        let has_ref_ids = self
            .metrics
            .first()
            .is_some_and(|m| m.hom_ref_sample_ids.is_some());

        let build_list_column =
            |name: &str, extractor: &dyn Fn(&VariantQCMetrics) -> &Option<Vec<String>>| -> Column {
                let chunked: ListChunked = self
                    .metrics
                    .iter()
                    .map(|m| {
                        extractor(m)
                            .as_ref()
                            .map(|ids| Series::new(PlSmallStr::EMPTY, ids))
                    })
                    .collect();
                chunked.with_name(name.into()).into_series().into()
            };

        if has_het_ids {
            columns.push(build_list_column("het_sample_ids", &|m| &m.het_sample_ids));
            columns.push(build_list_column("hom_alt_sample_ids", &|m| {
                &m.hom_alt_sample_ids
            }));
        }

        if has_missing_ids {
            columns.push(build_list_column("missing_sample_ids", &|m| {
                &m.missing_sample_ids
            }));
        }

        if has_ref_ids {
            columns.push(build_list_column("hom_ref_sample_ids", &|m| {
                &m.hom_ref_sample_ids
            }));
        }

        Ok(DataFrame::new_infer_height(columns)?)
    }

    /// Export results to a local parquet file.
    pub fn export_to_parquet<P: AsRef<Path>>(&self, output_path: P) -> Result<(), Box<dyn Error>> {
        let mut df = self.build_dataframe()?;
        let mut file = std::fs::File::create(output_path)?;
        ParquetWriter::new(&mut file).finish(&mut df)?;
        Ok(())
    }

    /// Serialize results to parquet bytes (for upload to GCS or other backends).
    pub fn export_to_bytes(&self) -> Result<Vec<u8>, Box<dyn Error>> {
        let mut df = self.build_dataframe()?;
        let mut buf = Vec::new();
        ParquetWriter::new(&mut buf).finish(&mut df)?;
        Ok(buf)
    }
}

/// Summary statistics for variant QC analysis
#[derive(Debug, Clone)]
pub struct VariantQCSummary {
    pub total_variants: usize,
    pub total_sample_sets: usize,
    pub total_metrics: usize,
    pub processing_time_ms: u64,
}

impl VariantQCMetrics {
    /// Get missingness rate for this variant in this sample set
    pub fn missingness_rate(&self) -> f64 {
        let total_samples = self.n_missing + self.n_not_missing;
        if total_samples == 0 {
            0.0
        } else {
            self.n_missing as f64 / total_samples as f64
        }
    }

    /// Check if this variant is monomorphic (no variation)
    pub fn is_monomorphic(&self) -> bool {
        self.maf == 0.0
    }

    /// Check if this variant has rare alleles (MAF < 0.05)
    pub fn is_rare(&self) -> bool {
        self.maf < 0.05
    }
}

/// Run variant-QC from a resolved config (CLI-free entry point).
pub fn run_variant_qc(config: crate::run::VariantQcConfig) -> Result<(), Box<dyn Error>> {
    crate::run::execute_variant_qc_analysis(config)
}
