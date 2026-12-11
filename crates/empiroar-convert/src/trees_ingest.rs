//! Tree sequence → roar ingest: the convert-side wiring around `empiroar-trees`.
//!
//! `empiroar-trees` decides what rows a `.trees` file holds and serves them
//! through `GenotypeBatchSource`. It knows nothing about [`ConvertConfig`], the
//! parquet writer, `metadata.json` or the decorator stack. [`run`] is the seam,
//! and like [`crate::pgen_ingest`] it is thin: the trees path reaches the *same*
//! per-chromosome fan-out, the same minor encoding, the same CAS metadata commit
//! and the same reference aligner as PLINK, VCF, BGEN and PGEN.
//!
//! # Why this one direction is behind a feature
//!
//! `tskit` vendors eight C translation units and runs `bindgen`, which needs
//! `libclang` on the build host. `empiroar-convert` is in `empiroar-cli`'s
//! *default* feature set, so an unconditional dependency would put all of that
//! into every release binary, container image and wheel, for a direction only a
//! simulated cohort reaches. So `empiroar-convert/trees` is off by default and
//! `empiroar-simulation` turns it on.
//!
//! The gate is here and **not** on the `--from trees` clap variant. A gated
//! variant would make the generated CLI surface depend on which features the
//! generating build enabled, so `cargo xtask codegen --check` would pass or fail
//! by build configuration. `--from trees` therefore always parses, and a build
//! without the feature refuses it by name from [`execute_trees_conversion`]
//! below rather than emitting an unknown-value parse error.
//!
//! [`TreesIngestSettings`] is likewise always declared, because
//! `ConvertConfig::trees` is an ordinary field that every caller constructing a
//! config has to name. Only the two fields whose *types* come from
//! `empiroar-trees` are gated, so a `..Default::default()` construction compiles
//! either way. [`TreesIngestSettings::from_cli`] is the seam that keeps the
//! *facade* free of the same edge: it takes the flag values as strings and
//! numbers and owns the parse, so `crates/empiroar/src/cli` never names a
//! `ChromLayout` or an `AlleleLabelling`. Its two implementations mirror
//! [`execute_trees_conversion`] — with the reader it parses, without it it
//! refuses by name any flag it could not honour, because a build that quietly
//! dropped `--trees-chroms` would write a one-chromosome dataset for a run that
//! asked for twenty-two.
//!
//! # Writing one dataset a chromosome at a time, concurrently
//!
//! A cohort too large to ingest in one process — the shape this direction exists
//! for is 500k samples and ~100M variants — is authored as one `.trees` file per
//! chromosome and ingested by one process per file, all appending into the same
//! ROAR dataset:
//!
//! ```text
//! empiroar convert --from trees --trees chr21.trees --trees-chroms chr21 \
//!     --to roar --output cohort.roar --write-mode append-skip-existing
//! ```
//!
//! Those invocations are safe to run **concurrently**, and the safety is
//! structural rather than incidental. Every chromosome is staked with a
//! create-only `chrom=<name>/.claim` marker before any part file is written
//! (`empiroar_genotype_io::parquet_utils::claim_chromosome`, reached through
//! [`crate::sharded_write`]), so two processes that overlap on a chromosome fail
//! loud instead of both computing the same next `part-N.parquet` index; and
//! `metadata.json` is committed by compare-and-swap
//! (`commit_metadata_incremental_cas`), so N writers converge on the union of
//! their contributions with no lock service and no finalize step.
//!
//! Three conditions are the caller's, and each is enforced rather than assumed:
//!
//! * **Disjoint chromosomes.** One `--trees-chroms` value per process, each
//!   naming a chromosome no other process is writing. An overlap is the claim
//!   marker's error.
//! * **Distinct claim owners.** `EMPIROAR_RUN_ID` names the run that owns a
//!   claim, and a claim held by the *same* owner is treated as a resumable
//!   re-entry. Sharing one value across processes that run at the same time is
//!   therefore the one way to turn the overlap error back into a silent
//!   collision; leave it unset and each process is identified by host and pid.
//! * **One cohort.** The metadata merge requires `sample_ids` to be identical and
//!   identically ordered across every writer, so the per-chromosome `.trees`
//!   files must carry the same individuals in the same order.
//!
//! `--write-mode append-skip-existing` is load-bearing and not a preference: it
//! is the only mode that claims. `error-if-exists` relies on pre-existing-file
//! errors, and `overwrite` has single-writer semantics.
//!
//! `--reference` composes with this, with the same per-process discipline: each
//! process verifies its own plan against the report beside its own FASTA, so the
//! reference pass that wrote that report must have been run under the layout and
//! policy that process declares. That is what the layout and policy flags are
//! for — see [`TreesIngestSettings::from_cli`].

#[cfg(feature = "trees")]
mod run;

#[cfg(feature = "trees")]
pub use run::{TreesChromWrite, TreesIngestOutcome};

use std::error::Error;

use crate::run::ConvertConfig;

/// Everything `--from trees` needs that no other input format has.
///
/// Deliberately five fields. `--reference`, `--reference-unaligned-variants`,
/// `--threads`, `--rows-per-batch`, `--batches-per-file`,
/// `--genotype-compression`, `--output`, `--description` and `--write-mode` are
/// not tree-sequence vocabulary and already live on [`ConvertConfig`]; restating
/// any of them here would give the trees path a second opinion about a flag every
/// other path reads from one place.
#[derive(Debug, Clone, Default)]
pub struct TreesIngestSettings {
    /// The `.trees` file. No glob spelling: a tree sequence is one cohort in one
    /// file, and there is no sharded form to expand.
    pub trees_path: Option<String>,
    /// How the coordinate space is divided into chromosomes. Must match the
    /// layout the reference was written under, which the fingerprint check
    /// enforces.
    #[cfg(feature = "trees")]
    pub chroms: empiroar_trees::plan::ChromLayout,
    /// The plan policy. Must equal the policy in the reference report when a
    /// reference is supplied.
    #[cfg(feature = "trees")]
    pub policy: empiroar_trees::plan::PlanPolicy,
    /// Decode memory ceiling, divided across readers to size a batch. `None`
    /// takes `empiroar_trees::decode::budget::DEFAULT_MEMORY_CEILING_BYTES`.
    pub memory_ceiling_bytes: Option<usize>,
    /// The reference report to verify against. `None` takes the one beside the
    /// `--reference` FASTA, which is where the pass that wrote it puts it.
    pub reference_report: Option<String>,
}

impl TreesIngestSettings {
    /// The one tree sequence this run reads, or an error naming what was missing.
    pub fn path(&self) -> Result<&str, Box<dyn Error>> {
        match self.trees_path.as_deref().map(str::trim) {
            Some(path) if !path.is_empty() => Ok(path),
            // Names `--trees`, the flag the user actually sets, and matches the
            // wording `mode_matrix`'s own `TreeSequence` arm uses. The two refusals
            // are reachable from the same run, so they must not name the direction
            // one way and the flag another.
            _ => Err("--from trees requires --trees to name a tree sequence".into()),
        }
    }
}

/// Everything the CLI has to say about a `--from trees` run, in types the facade
/// can name.
///
/// A struct rather than seven positional parameters: all seven are `Option`s and
/// four of them are `Option<&str>`, so a caller that transposed two would
/// compile. Field-initialised from `ConvertArgs`, which puts the flag name and
/// the field name one token apart at the only call site.
#[derive(Debug, Clone, Default)]
pub struct TreesCliFlags<'a> {
    /// `--trees`.
    pub trees_path: Option<&'a str>,
    /// `--trees-chroms`.
    pub chroms: Option<&'a str>,
    /// `--trees-allele-labelling`.
    pub allele_labelling: Option<&'a str>,
    /// `--trees-alt-major-fraction`.
    pub alt_major_fraction: Option<f64>,
    /// `--trees-alt-major-seed`.
    pub alt_major_seed: Option<u64>,
    /// `--trees-memory-ceiling-bytes`.
    pub memory_ceiling_bytes: Option<usize>,
    /// `--trees-reference-report`.
    pub reference_report: Option<&'a str>,
}

impl TreesCliFlags<'_> {
    /// `--trees-memory-ceiling-bytes`, refusing the one value that would be read
    /// as absent.
    ///
    /// The ingest treats `Some(0)` as "no ceiling given" and substitutes the
    /// reader's default, so accepting a zero would run the cohort under a budget
    /// nobody asked for. Refused rather than clamped, since there is no ceiling a
    /// caller who typed `0` can be assumed to have meant.
    fn memory_ceiling(&self) -> Result<Option<usize>, Box<dyn Error>> {
        if self.memory_ceiling_bytes == Some(0) {
            return Err(
                "--trees-memory-ceiling-bytes must be greater than zero; omit the \
                        flag to take the reader's default ceiling"
                    .into(),
            );
        }
        Ok(self.memory_ceiling_bytes)
    }

    /// The layout and policy flags that were supplied, by flag name.
    ///
    /// Only these four, because only these are stored in a field whose *type*
    /// comes from `empiroar-trees` and therefore exists in one build and not the
    /// other. `--trees`, `--trees-memory-ceiling-bytes` and
    /// `--trees-reference-report` are honoured either way.
    #[cfg(not(feature = "trees"))]
    fn typed_flags_supplied(&self) -> Vec<&'static str> {
        [
            self.chroms.map(|_| "--trees-chroms"),
            self.allele_labelling.map(|_| "--trees-allele-labelling"),
            self.alt_major_fraction
                .map(|_| "--trees-alt-major-fraction"),
            self.alt_major_seed.map(|_| "--trees-alt-major-seed"),
        ]
        .into_iter()
        .flatten()
        .collect()
    }
}

/// Resolve the CLI's raw flag values into settings the ingest can run.
///
/// The parse lives here rather than in the facade because the types it parses
/// into are `empiroar-trees`'s, and the facade has no edge to that crate — see
/// the module docs for why the edge is optional and why the `--from trees` clap
/// *value* deliberately is not.
///
/// Everything is validated here rather than at the site that consumes it, so a
/// malformed spec or an out-of-range fraction is a startup error instead of one
/// found after the resource-profile session has opened and a tree sequence has
/// been read.
#[cfg(feature = "trees")]
impl TreesIngestSettings {
    pub fn from_cli(flags: &TreesCliFlags<'_>) -> Result<Self, Box<dyn Error>> {
        use empiroar_trees::plan::chroms::ChromSpec;
        use empiroar_trees::plan::{AlleleLabelling, ChromLayout, PlanPolicy};

        let mut policy = PlanPolicy::default();
        if let Some(value) = flags.allele_labelling {
            policy.allele_labelling = value.parse::<AlleleLabelling>()?;
        }
        if let Some(fraction) = flags.alt_major_fraction {
            policy.alt_major_fraction = fraction;
        }
        if let Some(seed) = flags.alt_major_seed {
            policy.alt_major_seed = seed;
        }
        policy.validate()?;

        let chroms = match flags.chroms.map(str::trim) {
            // A `:` is what distinguishes the two spellings a layout has, and a
            // bare canonical name is the common one. The spec form is parsed now
            // so a typo in a breakpoint is reported before the file is opened;
            // `ChromSpec::validate_for` needs the tree sequence's length and so
            // still runs in the planner, which is where an out-of-range
            // breakpoint is caught. A bare name has nothing to parse — its
            // canonicalisation is `ChromSpec::single`'s, for the same reason.
            Some(value) if value.contains(':') => {
                ChromSpec::parse(value)?;
                ChromLayout::spec(value)
            }
            Some(value) => ChromLayout::single(value),
            None => ChromLayout::default(),
        };

        Ok(Self {
            trees_path: flags.trees_path.map(str::to_owned),
            chroms,
            policy,
            memory_ceiling_bytes: flags.memory_ceiling()?,
            reference_report: flags.reference_report.map(str::to_owned),
        })
    }
}

/// The same resolution in a build without the reader.
///
/// It cannot store a layout or a policy — those fields do not exist here — so it
/// refuses the flags that set them by name. Ignoring them would be worse than the
/// refusal: `--trees-chroms chr21` dropped on the floor writes the whole
/// coordinate space as `chr1`, which is a successful run of something other than
/// what was asked for.
#[cfg(not(feature = "trees"))]
impl TreesIngestSettings {
    pub fn from_cli(flags: &TreesCliFlags<'_>) -> Result<Self, Box<dyn Error>> {
        let supplied = flags.typed_flags_supplied();
        if !supplied.is_empty() {
            return Err(format!(
                "{} cannot be honoured in this build: `empiroar-convert` was compiled without \
                 its `trees` feature, which is off by default so that the shipped CLI, \
                 container image and wheels do not carry tskit and the C toolchain its build \
                 needs. Rebuild with `cargo build -p empiroar-cli --features trees`, or use \
                 the `empiroar[simulation]` package, which enables it.",
                supplied.join(", ")
            )
            .into());
        }

        Ok(Self {
            trees_path: flags.trees_path.map(str::to_owned),
            memory_ceiling_bytes: flags.memory_ceiling()?,
            reference_report: flags.reference_report.map(str::to_owned),
        })
    }
}

/// Tree sequence → roar conversion, for the `run_convert` dispatch.
#[cfg(feature = "trees")]
pub fn execute_trees_conversion(config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    run_trees_ingest(&config, None).map(|_| ())
}

/// Tree sequence → roar conversion, reporting what it did. A tree sequence holds
/// genotypes only, so `--hard-calls` is refused before anything is read.
///
/// `cohort` is a plan the caller already built for this tree sequence; `None`
/// plans it here.
#[cfg(feature = "trees")]
pub fn run_trees_ingest(
    config: &ConvertConfig,
    cohort: Option<&empiroar_trees::plan::PlannedCohort>,
) -> Result<TreesIngestOutcome, Box<dyn Error>> {
    config.reject_hard_calls("--from trees")?;
    run::run_trees_ingest(config, cohort)
}

/// The refusal a build without the `trees` feature gives.
///
/// Named so the caller knows what to turn on rather than being told the format is
/// unknown: `--from trees` parsed, the direction exists, and this build simply
/// does not carry the reader.
#[cfg(not(feature = "trees"))]
pub fn execute_trees_conversion(_config: ConvertConfig) -> Result<(), Box<dyn Error>> {
    Err(
        "--from trees is not available in this build: `empiroar-convert` was compiled without \
         its `trees` feature, which is off by default so that the shipped CLI, container image \
         and wheels do not carry tskit and the C toolchain its build needs. Rebuild with \
         `cargo build -p empiroar-cli --features trees`, or use the `empiroar[simulation]` \
         package, which enables it."
            .into(),
    )
}

/// Where the end-to-end coverage of this direction lives, and why it is not here.
///
/// A Tier B run needs a *synthetic reference* FASTA and the fingerprinted report
/// beside it, and the pass that writes both is `empiroar-simulation`'s — this
/// crate reads a reference, it does not draw one. So the ingest is driven end to
/// end from `empiroar-simulation`'s `pipeline_end_to_end` and from its
/// `trees_to_roar` unit tests, which reach `run_trees_ingest` through a one-line
/// delegation and assert the written dataset row by row through
/// `RoarGenotypeSource`: every genotype the fixture documents, alt-major
/// positions coming back `Swapped` with their calls unchanged, and a tampered
/// fingerprint stopping the run before `metadata.json` exists.
///
/// Reproducing that here would mean a second `.trees` fixture, a hand-built
/// FASTA and a hand-built report, and would make `cargo test -p empiroar-convert`
/// compile tskit through a dev-dependency — for coverage of the thinner half of
/// the same path. What stays here is what has no other home: the settings, and
/// the two build configurations' contracts.
#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn a_missing_trees_path_is_refused_by_name() {
        let err = TreesIngestSettings::default()
            .path()
            .expect_err("no path was set");
        assert!(err.to_string().contains("--from trees"), "got {err}");
    }

    #[test]
    fn a_blank_trees_path_is_refused_rather_than_reaching_the_filesystem() {
        let settings = TreesIngestSettings {
            trees_path: Some("   ".to_owned()),
            ..Default::default()
        };
        assert!(settings.path().is_err());
    }

    /// `--from trees` reaches this module in every build, and says something
    /// actionable in both. Without the reader it names the feature; with it, the
    /// run gets as far as asking for the path it was not given.
    #[test]
    fn the_dispatch_refuses_legibly_in_whichever_build_this_is() {
        let config = ConvertConfig {
            from: crate::run::ConvertInputFormat::Trees,
            ..crate::run::inert_config()
        };
        let err = crate::run_convert(config).expect_err("no tree sequence was named");
        let message = err.to_string();
        if cfg!(feature = "trees") {
            assert!(message.contains("--from trees requires"), "got {message}");
        } else {
            assert!(message.contains("trees` feature"), "got {message}");
        }
    }

    /// The entry the simulation pipeline calls directly refuses too.
    #[cfg(feature = "trees")]
    #[test]
    fn run_trees_ingest_refuses_hard_calls_before_reading() {
        let config = ConvertConfig {
            from: crate::run::ConvertInputFormat::Trees,
            hard_calls: Some(empiroar_core::hard_call_rule::HardCallChoice::File),
            ..crate::run::inert_config()
        };
        let message = run_trees_ingest(&config, None).unwrap_err().to_string();
        assert!(
            message.starts_with("--hard-calls file cannot be used with --from trees"),
            "{message}"
        );
    }

    /// A tree sequence holds genotypes, not probabilities, so `--hard-calls` is
    /// refused rather than ignored in a build that can read one.
    #[test]
    fn hard_calls_are_refused_in_whichever_build_this_is() {
        let config = ConvertConfig {
            from: crate::run::ConvertInputFormat::Trees,
            hard_calls: Some(empiroar_core::hard_call_rule::HardCallChoice::File),
            ..crate::run::inert_config()
        };
        let message = crate::run_convert(config)
            .expect_err("--hard-calls must not reach the reader")
            .to_string();
        if cfg!(feature = "trees") {
            assert!(
                message.starts_with(
                    "--hard-calls file cannot be used with --from trees: its input already \
                     holds only hard calls."
                ),
                "got {message}"
            );
        } else {
            assert!(message.contains("trees` feature"), "got {message}");
        }
    }

    /// The gated fields default to the plan vocabulary's own defaults, which is
    /// what makes `..Default::default()` a usable construction for a caller that
    /// only knows the path.
    #[cfg(feature = "trees")]
    #[test]
    fn the_default_settings_carry_a_runnable_plan_policy() {
        let settings = TreesIngestSettings::default();
        assert!(settings.policy.validate().is_ok());
        assert_eq!(
            settings.chroms,
            empiroar_trees::plan::ChromLayout::default(),
            "one chromosome over the whole coordinate space"
        );
        assert_eq!(
            settings.policy.allele_labelling,
            empiroar_trees::plan::AlleleLabelling::RequireNucleotide,
            "an unconfigured run must not invent REF/ALT for a binary mutation model"
        );
    }

    fn flags(trees_path: &str) -> TreesCliFlags<'_> {
        TreesCliFlags {
            trees_path: Some(trees_path),
            ..Default::default()
        }
    }

    /// Omitting every layout and policy flag has to leave the settings exactly
    /// where `Default` puts them, in whichever build this is: that is what makes
    /// the flags additive rather than a second source of defaults.
    #[test]
    fn omitting_the_layout_and_policy_flags_leaves_the_defaults_alone() {
        let settings = TreesIngestSettings::from_cli(&flags("cohort.trees")).expect("resolvable");
        assert_eq!(settings.path().expect("a path was given"), "cohort.trees");
        assert_eq!(settings.memory_ceiling_bytes, None);
        assert_eq!(settings.reference_report, None);
        #[cfg(feature = "trees")]
        {
            let defaults = TreesIngestSettings::default();
            assert_eq!(settings.chroms, defaults.chroms);
            assert_eq!(settings.policy, defaults.policy);
        }
    }

    /// Zero is the one numeric value the ingest cannot tell from "unset", so it
    /// is the one that must not be accepted silently.
    #[test]
    fn a_zero_memory_ceiling_is_refused_in_either_build() {
        let err = TreesIngestSettings::from_cli(&TreesCliFlags {
            memory_ceiling_bytes: Some(0),
            ..flags("cohort.trees")
        })
        .expect_err("zero is not a ceiling");
        assert!(
            err.to_string().contains("--trees-memory-ceiling-bytes"),
            "got {err}"
        );
    }

    /// The layout and policy flags are the two fields the feature gates, so the
    /// two builds answer differently on purpose: one parses them, the other
    /// refuses them by name rather than writing a dataset that does not match
    /// what was asked for.
    #[test]
    fn the_layout_and_policy_flags_are_parsed_or_refused_by_name() {
        let supplied = TreesCliFlags {
            chroms: Some("chr21"),
            allele_labelling: Some("relabel-non-nucleotide"),
            alt_major_fraction: Some(0.25),
            alt_major_seed: Some(7),
            memory_ceiling_bytes: Some(1 << 30),
            reference_report: Some("ref.plan.json"),
            ..flags("chr21.trees")
        };
        let resolved = TreesIngestSettings::from_cli(&supplied);

        #[cfg(feature = "trees")]
        {
            use empiroar_trees::plan::{AlleleLabelling, ChromLayout};
            let settings = resolved.expect("every value is well formed");
            assert_eq!(settings.chroms, ChromLayout::single("chr21"));
            assert_eq!(
                settings.policy.allele_labelling,
                AlleleLabelling::RelabelNonNucleotide
            );
            assert_eq!(settings.policy.alt_major_fraction, 0.25);
            assert_eq!(settings.policy.alt_major_seed, 7);
            assert_eq!(settings.memory_ceiling_bytes, Some(1 << 30));
            assert_eq!(settings.reference_report.as_deref(), Some("ref.plan.json"));
        }
        #[cfg(not(feature = "trees"))]
        {
            let message = resolved
                .expect_err("this build has no field to store a layout in")
                .to_string();
            for flag in [
                "--trees-chroms",
                "--trees-allele-labelling",
                "--trees-alt-major-fraction",
                "--trees-alt-major-seed",
            ] {
                assert!(message.contains(flag), "{flag} unnamed in: {message}");
            }
            assert!(message.contains("trees` feature"), "got {message}");
        }
    }

    /// A value containing `:` is the breakpoint spelling, and it is parsed at
    /// startup so a malformed one is not discovered after a tree sequence has
    /// been loaded.
    #[cfg(feature = "trees")]
    #[test]
    fn a_breakpoint_spelling_is_parsed_eagerly_and_a_malformed_one_is_refused() {
        let settings = TreesIngestSettings::from_cli(&TreesCliFlags {
            chroms: Some("chr1:0-100,chr2:100-300"),
            ..flags("cohort.trees")
        })
        .expect("a well-formed spec");
        assert_eq!(
            settings.chroms,
            empiroar_trees::plan::ChromLayout::spec("chr1:0-100,chr2:100-300")
        );

        let err = TreesIngestSettings::from_cli(&TreesCliFlags {
            chroms: Some("chr1:0-100,chr2:oops"),
            ..flags("cohort.trees")
        })
        .expect_err("'oops' is not a coordinate");
        assert!(err.to_string().contains("chr2:oops"), "got {err}");
    }

    /// An unparseable policy value must name what it would accept: the two
    /// spellings live on `AlleleLabelling`, and this is the path that proves the
    /// CLI reaches them rather than carrying its own copy.
    #[cfg(feature = "trees")]
    #[test]
    fn an_unknown_allele_labelling_lists_the_accepted_spellings() {
        let err = TreesIngestSettings::from_cli(&TreesCliFlags {
            allele_labelling: Some("nucleotides-please"),
            ..flags("cohort.trees")
        })
        .expect_err("not a policy spelling");
        let message = err.to_string();
        assert!(message.contains("require-nucleotide"), "got {message}");
        assert!(message.contains("relabel-non-nucleotide"), "got {message}");
    }

    /// The policy's own range check, reached at startup: an out-of-range fraction
    /// would otherwise surface as "no site was ever drawn alt-major", which looks
    /// like a working run.
    #[cfg(feature = "trees")]
    #[test]
    fn an_out_of_range_alt_major_fraction_is_refused_before_the_file_is_opened() {
        let err = TreesIngestSettings::from_cli(&TreesCliFlags {
            alt_major_fraction: Some(1.5),
            ..flags("cohort.trees")
        })
        .expect_err("a fraction above one");
        assert!(err.to_string().contains("alt_major_fraction"), "got {err}");
    }
}
