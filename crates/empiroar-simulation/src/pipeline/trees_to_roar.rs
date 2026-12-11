//! `trees_to_roar`: a tree sequence in, a ROAR dataset out.
//!
//! Delegation, and nothing else. The ingest itself is
//! [`empiroar_convert::trees_ingest`] — the same `--from trees` direction a
//! `convert` invocation reaches, driving the same plan, the same reference
//! aligner, the same minor encoding, the same per-chromosome fan-out and the
//! same CAS metadata commit as `--from pgen`. What is left here is the
//! prototype's own vocabulary: a config a Python caller sends as JSON, and a
//! result it reads back.
//!
//! # Why this is not a pipeline any more
//!
//! It was one, and it was the fourth copy of a run shape that `empiroar-convert`
//! already owned three of. The copies had begun to drift — different log levels,
//! different handling of the failure path — which is the ordinary fate of a
//! composition duplicated per caller. The reason it *could not* be convert's
//! until now was a dependency cycle: the tree-sequence reader lived in this
//! crate, and this crate depends on convert for the alignment stack. Splitting
//! the reader out into `empiroar-trees` removed the cycle, and this module is
//! what is left once the duplication goes with it.
//!
//! The checks that made the old pipeline worth reading did not disappear with
//! it. The plan-fingerprint verification and the local-FASTA refusal both moved
//! into convert and are documented there; this module's `validate` still rejects
//! an empty path and a remote reference before anything is opened, so a
//! misconfigured call fails in the same place it always did.

use serde::{Deserialize, Serialize};

use empiroar_convert::convert::ReferenceUnalignedVariants;
use empiroar_convert::run::{ConvertConfig, ConvertInputFormat, ConvertOutputFormat};
use empiroar_convert::trees_ingest::{run_trees_ingest, TreesIngestOutcome, TreesIngestSettings};
use empiroar_storage::{is_remote, WriteMode};

use empiroar_trees::plan::chrom_plan::PlanSummary;
use empiroar_trees::plan::{ChromLayout, PlanPolicy, PlannedCohort, RunIrregularities};
use empiroar_trees::StepTimings;

use crate::error::{Result, SimulationError};

use super::dataset::{ChromWriteSummary, WriteTuning};
use super::reference::require_path;

/// Inputs to [`trees_to_roar`].
#[derive(Debug, Clone, Default, PartialEq, Serialize, Deserialize)]
#[serde(default, deny_unknown_fields)]
pub struct TreesToRoarConfig {
    /// Path to the `.trees` file. Required.
    pub trees_path: String,
    /// Destination `.roar` dataset root. Required; overwritten if it exists.
    pub output_path: String,
    /// How the coordinate space is divided into chromosomes. Must match the layout
    /// the reference was written under, which the fingerprint check enforces.
    pub chroms: ChromLayout,
    /// The plan policy. Must equal the policy in the reference report when a
    /// reference is supplied.
    pub policy: PlanPolicy,
    /// A FASTA written by [`super::reference::reference_from_tree`]. `None` writes a
    /// Tier C dataset whose REF/ALT labels are the decoder's provisional ones.
    pub reference_fasta: Option<String>,
    /// What to do with a row the reference matches neither allele of. Only
    /// consulted when `reference_fasta` is `Some`.
    pub unaligned_variants: ReferenceUnalignedVariants,
    /// Decode memory ceiling, divided across readers to size a batch. Defaults to
    /// [`empiroar_trees::decode::budget::DEFAULT_MEMORY_CEILING_BYTES`].
    pub memory_ceiling_bytes: Option<usize>,
    pub tuning: WriteTuning,
    /// `metadata.json:description`. Defaults to a line naming the tree sequence.
    pub description: Option<String>,
}

impl TreesToRoarConfig {
    pub fn new(trees_path: impl Into<String>, output_path: impl Into<String>) -> Self {
        Self {
            trees_path: trees_path.into(),
            output_path: output_path.into(),
            ..Default::default()
        }
    }

    /// Align against a reference written by pass one.
    pub fn with_reference(mut self, fasta_path: impl Into<String>) -> Self {
        self.reference_fasta = Some(fasta_path.into());
        self
    }

    pub fn validate(&self) -> Result<()> {
        require_path("trees_path", &self.trees_path)?;
        require_path("output_path", &self.output_path)?;
        if let Some(fasta) = &self.reference_fasta {
            require_path("reference_fasta", fasta)?;
            reject_remote_reference(fasta)?;
        }
        Ok(self.policy.validate()?)
    }

    /// The convert run this config is equivalent to.
    ///
    /// Every field of [`ConvertConfig`] is named rather than defaulted, which is
    /// deliberate: a flag convert adds later shows up here as a compile error, and
    /// a prototype silently inheriting a new convert behaviour is worse than
    /// having to decide what it should mean. The values that are not this config's
    /// to choose are the ones a `trees_to_roar` has never offered — no row
    /// filters, no layout optimization, no resource profile — and `Overwrite` is
    /// the write mode because a plan describes a whole cohort: half a cohort
    /// appended to another run's half is a dataset whose bitmaps index two
    /// different sample orders.
    fn convert_config(&self) -> ConvertConfig {
        ConvertConfig {
            input_path: None,
            concat_samples: Vec::new(),
            concat_outer: false,
            bed_path: None,
            bim_path: None,
            fam_path: None,
            bed_glob: None,
            from: ConvertInputFormat::Trees,
            to: ConvertOutputFormat::Roar,
            output_path: self.output_path.clone(),
            chromosomes: None,
            num_threads: self.tuning.resolved_threads(),
            // Overridden by the decode budget, which is the only width the trees
            // source will accept; named here so the field is not left meaning
            // something the run does not do.
            rows_per_batch: 0,
            batches_per_file: self.tuning.resolved_batches_per_file(),
            genotype_compression: Default::default(),
            description: self.description.clone().unwrap_or_else(|| {
                format!("empiroar-simulation trees_to_roar from {}", self.trees_path)
            }),
            write_mode: WriteMode::Overwrite,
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
            working_dir: String::new(),
            resource_profile_enabled: false,
            resource_profile_interval_seconds: 10.0,
            resource_profile_output_timeseries: None,
            layout_optimization: empiroar_convert::optimize_layout::LayoutOptimization::Disabled,
            reference_path: self.reference_fasta.clone(),
            reference_unaligned_variants: self.unaligned_variants,
            bim_ref_allele: Default::default(),
            ref_from_id: false,
            embed_variant_qc: false,
            embed_variant_qc_hwe: false,
            hard_calls: None,
            vcf: Default::default(),
            bgen: Default::default(),
            bgen_export: Default::default(),
            pgen: Default::default(),
            trees: TreesIngestSettings {
                trees_path: Some(self.trees_path.clone()),
                chroms: self.chroms.clone(),
                policy: self.policy,
                memory_ceiling_bytes: self.memory_ceiling_bytes,
                reference_report: None,
            },
        }
    }
}

/// What [`trees_to_roar`] wrote.
///
/// `PartialEq` is deliberately absent: [`ConversionReport`] does not implement it,
/// and a hand-written comparison over the rest would be a second definition of
/// what "the same result" means.
///
/// [`ConversionReport`]: empiroar_convert::convert::ConversionReport
#[derive(Debug, Clone, Serialize, Deserialize)]
pub struct TreesToRoarResult {
    /// The `.trees` file the rows came from.
    pub trees_path: String,
    pub output_path: String,
    pub reference_fasta: Option<String>,
    /// Whether a reference actually informed the labels, as stamped into
    /// `metadata.json`. Derived from the stack that was built, never declared.
    pub reference_used: bool,
    pub minor_allele_encoded: bool,
    /// The policy that was in force, or `None` when no reference was consulted and
    /// nothing could be unaligned.
    pub unaligned_variants: Option<ReferenceUnalignedVariants>,
    /// Diploid individuals, which is the dataset's sample count.
    pub individuals: usize,
    /// One entry per written Hive partition, in write order.
    pub chroms: Vec<ChromWriteSummary>,
    /// One entry per planned chromosome, including any that planned no rows.
    pub plans: Vec<PlanSummary>,
    /// Rows the plan holds.
    pub rows_planned: u64,
    /// Rows actually written. Below `rows_planned` exactly when
    /// `unaligned_variants` is `Drop` and some row matched neither allele.
    pub rows_written: u64,
    pub sites: u64,
    pub files_written: usize,
    /// The decode window the budget chose, which is also the parquet row-group
    /// size. Reported because it is the knob that explains a run's peak memory.
    pub rows_per_batch: usize,
    /// Threads the write ran on, and the reader count the budget divided by.
    pub threads: usize,
    /// Alignment tallies, or `None` when no reference was consulted.
    pub alignment: Option<empiroar_convert::convert::ConversionReport>,
    /// Where those tallies were written, beside the dataset.
    pub conversion_report_path: Option<String>,
    pub irregularities: RunIrregularities,
    pub timings: StepTimings,
}

impl From<TreesIngestOutcome> for TreesToRoarResult {
    /// Restate convert's outcome as this package's result document.
    ///
    /// The two are field-for-field the same, and are two types: these
    /// names are the Python API's and are pinned by
    /// `python/empiroar-simulation`'s dataclasses, so letting convert's internal
    /// struct *be* the serialised contract would make a rename inside convert a
    /// silent break of a package it has never heard of.
    fn from(outcome: TreesIngestOutcome) -> Self {
        Self {
            trees_path: outcome.trees_path,
            output_path: outcome.output_path,
            reference_fasta: outcome.reference_fasta,
            reference_used: outcome.reference_used,
            minor_allele_encoded: outcome.minor_allele_encoded,
            unaligned_variants: outcome.unaligned_variants,
            individuals: outcome.individuals,
            chroms: outcome
                .chroms
                .into_iter()
                .map(|chrom| ChromWriteSummary {
                    chrom: chrom.chrom,
                    rows_written: chrom.rows_written,
                    files_written: chrom.files_written,
                    min_pos: chrom.min_pos,
                    max_pos: chrom.max_pos,
                    seconds: chrom.seconds,
                })
                .collect(),
            plans: outcome.plans,
            rows_planned: outcome.rows_planned,
            rows_written: outcome.rows_written,
            sites: outcome.sites,
            files_written: outcome.files_written,
            rows_per_batch: outcome.rows_per_batch,
            threads: outcome.threads,
            alignment: outcome.alignment,
            conversion_report_path: outcome.conversion_report_path,
            irregularities: outcome.irregularities,
            timings: outcome.timings,
        }
    }
}

/// Convert a tree sequence to a ROAR dataset.
///
/// The convert projection carries no storage settings of its own: a
/// remote output consumes the process's accepted storage policy and a
/// local one needs no setup.
pub fn trees_to_roar(config: &TreesToRoarConfig) -> Result<TreesToRoarResult> {
    config.validate()?;
    Ok(run_trees_ingest(&config.convert_config(), None)?.into())
}

/// The half of [`trees_to_roar`] that runs against an existing plan.
///
/// Exists so [`super::cohort`] can drive the ingest over the *same*
/// [`PlannedCohort`] the reference pass wrote from, rather than over a second one
/// built from the same file. The fingerprint check inside convert still runs over
/// it; see that module for why it is not skipped for being redundant.
pub fn ingest(cohort: &PlannedCohort, config: &TreesToRoarConfig) -> Result<TreesToRoarResult> {
    config.validate()?;
    Ok(run_trees_ingest(&config.convert_config(), Some(cohort))?.into())
}

fn reject_remote_reference(fasta_path: &str) -> Result<()> {
    if is_remote(fasta_path) {
        return Err(SimulationError::Config {
            detail: format!(
                "reference_fasta {fasta_path} is a remote object, but the aligner resolves a \
                 base by mmapping the FASTA and cannot read one from an object store; copy it \
                 to a local path first"
            ),
        });
    }
    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::fixtures;
    use crate::pipeline::reference::{reference_from_tree, ReferenceFromTreeConfig};
    use empiroar_genotype_io::parquet_utils::genotype_source::GenotypeBatchSource;
    use empiroar_genotype_io::parquet_utils::RoarGenotypeSource;
    use empiroar_storage::{LocalStorageBackend, StorageBackend};
    use empiroar_trees::reference_report::ReferenceReport;
    use empiroar_trees::TreesError;

    struct Paths {
        _dir: tempfile::TempDir,
        trees: String,
        fasta: String,
        output: String,
    }

    fn paths() -> Paths {
        let dir = tempfile::tempdir().expect("tempdir");
        let trees_path = dir.path().join("cohort.trees");
        fixtures::dump(&fixtures::three_tree_diploid_cohort(), &trees_path).expect("dump");
        Paths {
            trees: trees_path.to_str().expect("utf8").to_owned(),
            fasta: dir
                .path()
                .join("ref.fasta")
                .to_str()
                .expect("utf8")
                .to_owned(),
            output: dir
                .path()
                .join("out.roar")
                .to_str()
                .expect("utf8")
                .to_owned(),
            _dir: dir,
        }
    }

    #[test]
    fn a_tier_c_ingest_writes_every_planned_row() {
        let p = paths();
        let result = trees_to_roar(&TreesToRoarConfig::new(&p.trees, &p.output)).expect("ingest");
        assert_eq!(result.rows_written, 6);
        assert_eq!(result.rows_planned, 6);
        assert!(!result.reference_used, "no reference was supplied");
        assert!(result.minor_allele_encoded);
        assert!(result.alignment.is_none());
        assert!(result.conversion_report_path.is_none());
        assert_eq!(result.individuals, fixtures::COHORT_INDIVIDUALS);

        let reopened = RoarGenotypeSource::new(&p.output, 8).expect("reopen");
        assert_eq!(reopened.get_variants_per_chrom("chr1"), 6);
    }

    #[test]
    fn a_reference_aligned_ingest_writes_a_conversion_report_and_claims_tier_b() {
        let p = paths();
        reference_from_tree(&ReferenceFromTreeConfig::new(&p.trees, &p.fasta)).expect("reference");
        let result =
            trees_to_roar(&TreesToRoarConfig::new(&p.trees, &p.output).with_reference(&p.fasta))
                .expect("ingest");

        assert!(result.reference_used);
        assert_eq!(
            result.unaligned_variants,
            Some(ReferenceUnalignedVariants::Keep)
        );
        let report = result.alignment.expect("a reference was consulted");
        assert_eq!(report.total_input, 6);
        assert_eq!(
            report.total_kept, 6,
            "every fixture site has a written base"
        );
        let path = result
            .conversion_report_path
            .expect("a report path accompanies a report");
        assert!(
            LocalStorageBackend::new()
                .file_exists(&path)
                .unwrap_or(false),
            "conversion_report.json must exist at {path}"
        );
    }

    /// The check that stops a silently misaligned dataset. Mutating only the
    /// fingerprint leaves the policy, the contig list and the row count intact, so
    /// nothing but the fingerprint comparison can catch it.
    ///
    /// The comparison itself is convert's now. What this asserts is that the
    /// refusal still arrives as a `TreesError` a caller can match on rather than
    /// as convert's `Box<dyn Error>` flattened to a string.
    #[test]
    fn a_mutated_reference_fingerprint_is_rejected_rather_than_warned_about() {
        let p = paths();
        let reference =
            reference_from_tree(&ReferenceFromTreeConfig::new(&p.trees, &p.fasta)).expect("pass 1");

        let storage = LocalStorageBackend::new();
        let mut report =
            ReferenceReport::read(&reference.report_path, &storage).expect("read report");
        let original = report.contigs[0].fingerprint.value();
        report.contigs[0].fingerprint =
            empiroar_trees::plan::PlanFingerprint::from_value(original ^ 0xDEAD_BEEF);
        report
            .write(&reference.report_path, &storage)
            .expect("rewrite report");

        let err =
            trees_to_roar(&TreesToRoarConfig::new(&p.trees, &p.output).with_reference(&p.fasta))
                .expect_err("a divergent plan must fail the run");
        match err {
            SimulationError::Trees(TreesError::PlanFingerprintMismatch {
                chrom,
                expected,
                found,
            }) => {
                assert_eq!(chrom, "chr1");
                assert_eq!(expected, original ^ 0xDEAD_BEEF);
                assert_eq!(found, original);
            }
            other => panic!("expected PlanFingerprintMismatch, got {other:?}"),
        }
    }

    /// A policy the reference was not written under changes which sites are drawn
    /// alt-major, so the FASTA's bases are for a different run even when the
    /// positions coincide.
    #[test]
    fn an_ingest_under_a_different_policy_is_rejected() {
        let p = paths();
        reference_from_tree(&ReferenceFromTreeConfig::new(&p.trees, &p.fasta)).expect("pass 1");
        let mut config = TreesToRoarConfig::new(&p.trees, &p.output).with_reference(&p.fasta);
        config.policy.alt_major_seed ^= 1;
        let err = trees_to_roar(&config).expect_err("a different policy must fail");
        // The comparison is [`ReferenceReport::verify_plan`]'s, which is
        // `empiroar-trees`', so the refusal arrives wrapped.
        assert!(
            matches!(err, SimulationError::Trees(TreesError::Config { .. })),
            "got {err:?}"
        );
    }

    #[test]
    fn a_remote_reference_is_rejected_with_a_message_about_mmap() {
        let config = TreesToRoarConfig::new("/tmp/x.trees", "/tmp/out.roar")
            .with_reference("gs://bucket/ref.fasta");
        let err = config.validate().expect_err("remote reference");
        let message = err.to_string();
        assert!(message.contains("mmap"), "got {message}");
    }

    #[test]
    fn the_config_round_trips_through_json() {
        let config = TreesToRoarConfig::new("/tmp/x.trees", "/tmp/ref.fasta")
            .with_reference("/tmp/ref.fasta");
        let json = serde_json::to_string(&config).expect("serialise");
        let back: TreesToRoarConfig = serde_json::from_str(&json).expect("deserialise");
        assert_eq!(back, config);
    }

    /// The projection onto `ConvertConfig` is where a prototype could quietly
    /// inherit a convert behaviour it never offered, so the values that must stay
    /// off are asserted rather than assumed.
    #[test]
    fn the_convert_projection_carries_no_filter_and_no_layout_optimization() {
        let config = TreesToRoarConfig::new("/tmp/x.trees", "/tmp/out.roar");
        let converted = config.convert_config();
        assert_eq!(converted.from, ConvertInputFormat::Trees);
        assert_eq!(converted.to, ConvertOutputFormat::Roar);
        assert_eq!(converted.write_mode, WriteMode::Overwrite);
        assert!(converted.variant_list_file.is_none());
        assert!(converted.min_mac.is_none());
        assert!(converted.filter_sample_set_file.is_none());
        assert!(!converted.resource_profile_enabled);
        assert!(matches!(
            converted.layout_optimization,
            empiroar_convert::optimize_layout::LayoutOptimization::Disabled
        ));
        assert_eq!(
            converted.trees.trees_path.as_deref(),
            Some("/tmp/x.trees"),
            "the tree sequence must reach the ingest that reads it"
        );
    }
}
