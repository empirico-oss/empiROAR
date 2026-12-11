//! Shared CLI utilities: the checked global thread budget and small input
//! tokenizers (CSV tag list, CSV-or-file phenotype filter, chromosome list).
//! These helpers belong here because every subcommand parses the same shapes;
//! consolidating them keeps the per-command handlers thin.
//!
//! # The process-global Rayon budget
//!
//! The rayon global pool can be initialized exactly once per process, so the
//! facade owns one synchronized record of the budget it installed — the
//! effective thread count *and* the settings source it came from. Every
//! CLI/Python run checks its resolved budget against that record before any
//! work starts:
//!
//! - an **equal** effective count from any source is idempotent (the first
//!   provenance stays recorded);
//! - a **differing** count is a named conflict reporting both counts and both
//!   sources, before any analysis worker is spawned;
//! - a global pool that already exists while the record is empty was
//!   initialized by a caller outside empiroar — its provenance cannot be
//!   established, so the request fails as **untracked** instead of silently
//!   claiming success.
//!
//! This replaces rayon's first-wins semantics, which silently dropped every
//! later request and let an unknown pool govern all analysis parallelism.

use log::info;
use std::error::Error;
use std::sync::{Mutex, MutexGuard};

use empiroar_core::chromosome::selection::ChromosomeSelection;
use empiroar_genotype_io::genetic_entity_repo::GenotypeRepository;
use empiroar_identity::phenotype_io::read_phenotype_ids_from_file;
use empiroar_settings::{Source, Sourced};

/// Resolve the CLI resource-profiler interval in seconds.
pub(crate) fn clamped_resource_profile_interval(interval: f64) -> f64 {
    if interval.is_finite() && interval > 0.0 {
        interval.max(0.1)
    } else {
        10.0
    }
}

#[cfg(any(feature = "gwas", feature = "wgr"))]
pub(crate) fn parse_case_count_gate(
    min_cases: Option<u32>,
    case_overrides: &[String],
    min_controls: Option<u32>,
    control_overrides: &[String],
) -> Result<empiroar_core::phenotype::CaseCountGate, Box<dyn Error>> {
    use super::variant_qc_args::parse_threshold_overrides;
    use empiroar_core::phenotype::CaseCountGate;

    Ok(CaseCountGate::from_case_and_control_pairs(
        min_cases,
        parse_threshold_overrides("--min-case-count-override", case_overrides)?,
        min_controls,
        parse_threshold_overrides("--min-control-count-override", control_overrides)?,
    ))
}

/// Refuse explicit trait types that cannot use the gate before any input opens.
#[cfg(any(feature = "gwas", feature = "wgr"))]
pub(crate) fn validate_trait_type_for_case_count_gate(
    trait_type: Option<&str>,
    gate: &empiroar_core::phenotype::CaseCountGate,
) -> Result<(), Box<dyn Error>> {
    let Some(trait_type) = trait_type else {
        return Ok(());
    };
    match trait_type {
        "binary" => info!("Explicit trait type: Binary"),
        "quantitative" if gate.is_active() => {
            return Err(
                "--min-case-count and --min-control-count require a binary trait; --trait-type quantitative was set"
                    .into(),
            );
        }
        "quantitative" => info!("Explicit trait type: Quantitative"),
        _ => {
            return Err(format!(
                "Invalid trait type '{trait_type}'. Use 'binary' or 'quantitative'"
            )
            .into());
        }
    }
    Ok(())
}

/// The effective worker count a command mapping uses for domain parallelism.
///
/// The mapping twin of the checked pool owner: every `*_config_from_args`
/// builder turns the resolved `runtime.threads` budget into the domain's
/// thread count through this one function, so "the pool and the domain
/// parallelism use the same effective budget" is structural rather than
/// something each mapping re-derives (and can get wrong) per command.
///
/// # Arguments
///
/// * `threads` — the resolved `runtime.threads` field of the process settings
///   snapshot (value and source together), as handed down by the entry
///   points.
pub fn effective_thread_count(threads: &Sourced<u32>) -> usize {
    threads.value as usize
}

/// The budget this process installed for the global rayon pool, if empiroar
/// installed one.
///
/// `None` means empiroar has not configured the pool yet — either nothing
/// ran, or an outside caller initialized rayon first (which the check
/// diagnoses as an untracked pool rather than recording a provenance it
/// cannot establish).
static INSTALLED_THREAD_BUDGET: Mutex<Option<Sourced<u32>>> = Mutex::new(None);

/// Lock the installed-budget record, recovering from poisoning.
///
/// A panic while holding the lock can only leave the previous record intact
/// (the write is a plain assignment), so the poisoned guard is recovered
/// rather than propagated — the same discipline the process-logging and
/// PyO3-selection owners use.
fn lock_installed_thread_budget() -> MutexGuard<'static, Option<Sourced<u32>>> {
    INSTALLED_THREAD_BUDGET
        .lock()
        .unwrap_or_else(|poisoned| poisoned.into_inner())
}

/// rayon-core's Display text for `build_global` on an already-initialized
/// global pool (rayon-core 1.13.0 keeps the error's kind private, so this
/// exact text is the only available discriminable signal).
const RAYON_GLOBAL_POOL_ALREADY_INITIALIZED: &str =
    "The global thread pool has already been initialized.";

/// Why a thread-budget request failed, naming the resource, the offending
/// values, and their safe source labels.
///
/// Every variant is a *diagnosis*: the contract is that an
/// incompatible later request reports the initialized and requested values
/// with their sources before work starts, and an external pool is named as
/// untracked instead of being claimed.
#[derive(Debug)]
pub enum ThreadBudgetError {
    /// The request conflicts with the budget this process already installed:
    /// carries both counts and both sources.
    Conflict {
        /// The budget the process already installed.
        installed: Sourced<u32>,
        /// The refused request.
        requested: Sourced<u32>,
    },
    /// The global pool was initialized by a caller outside empiroar before
    /// the first entry point, so no provenance can be established for it.
    UntrackedPool {
        /// The refused request (the pool's own budget is unknowable).
        requested: Sourced<u32>,
    },
    /// A non-positive count: rayon treats `num_threads(0)` as "use your own
    /// default", which would silently diverge from the requested budget, so
    /// zero is refused by name like every other settings input.
    Invalid {
        /// The offending count as supplied (a display string so an
        /// overflowing `usize` stays representable).
        found: String,
        /// Where the refused request claimed to come from.
        source: Source,
    },
    /// rayon itself failed to build the pool (for example spawning the
    /// worker threads failed).
    Build {
        /// The requested count.
        threads: u32,
        /// Where the request came from.
        source: Source,
        /// The rayon build failure.
        error: rayon::ThreadPoolBuildError,
    },
}

impl Error for ThreadBudgetError {
    fn source(&self) -> Option<&(dyn Error + 'static)> {
        match self {
            ThreadBudgetError::Build { error, .. } => Some(error),
            _ => None,
        }
    }
}

impl std::fmt::Display for ThreadBudgetError {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        match self {
            ThreadBudgetError::Conflict {
                installed,
                requested,
            } => write!(
                f,
                "process thread budget conflict: the global Rayon thread pool is \
                 already initialized with {} threads from {}; refusing the \
                 requested {} threads from {} (runtime.threads); restart the \
                 process with a single thread budget or make the requests agree",
                installed.value, installed.source, requested.value, requested.source
            ),
            ThreadBudgetError::UntrackedPool { requested } => write!(
                f,
                "untracked global Rayon thread pool: the pool was initialized by \
                 a caller outside empiroar before the first run, so its budget \
                 and provenance cannot be established; refusing to claim the \
                 requested {} threads from {} (runtime.threads); initialize the \
                 pool through empiroar (a CLI --threads, EMPIROAR_THREADS, or \
                 runtime.threads budget, or the Python run surface) or remove \
                 the external initialization",
                requested.value, requested.source
            ),
            ThreadBudgetError::Invalid { found, source } => write!(
                f,
                "invalid thread budget: runtime.threads must be a positive \
                 integer, got {} from {}",
                found, source
            ),
            ThreadBudgetError::Build {
                threads,
                source,
                error,
            } => write!(
                f,
                "failed to configure the global thread pool with {} threads \
                 from {}: {}",
                threads, source, error
            ),
        }
    }
}

/// What a budget request must do against the installed record.
///
/// The pure half of [`configure_thread_pool_checked`]: everything except the
/// `build_global` attempt itself, factored out so the decision table (first
/// install / equal idempotence / conflict) is testable without touching the
/// process-global pool.
#[derive(Debug)]
enum BudgetDecision {
    /// The record is empty: the caller must attempt the rayon build and, on
    /// success, record the budget.
    NotInstalled,
    /// An equal count is already installed: the request is satisfied.
    Satisfied,
}

/// Compare a budget request against the installed record (pure).
///
/// Equal effective counts are idempotent regardless of their sources, while a
/// differing count is a conflict carrying both counts and both sources.
fn decide_budget(
    record: Option<&Sourced<u32>>,
    requested: &Sourced<u32>,
) -> Result<BudgetDecision, ThreadBudgetError> {
    match record {
        None => Ok(BudgetDecision::NotInstalled),
        Some(installed) if installed.value == requested.value => Ok(BudgetDecision::Satisfied),
        Some(installed) => Err(ThreadBudgetError::Conflict {
            installed: installed.clone(),
            requested: requested.clone(),
        }),
    }
}

/// Configure the global rayon pool from a resolved `runtime.threads` budget.
///
/// The checked owner of the process-global pool. Callers hand
/// the *resolved* snapshot value — effective count plus its settings source
/// — and this function keeps the one synchronized record of what was
/// installed, comparing every subsequent request against it:
///
/// - first request: builds the pool and records `(count, source)`;
/// - equal count from any source: idempotent success (first provenance kept);
/// - differing count: [`ThreadBudgetError::Conflict`] naming both counts and
///   both sources, before any work;
/// - pool already initialized while no record exists: an outside caller
///   initialized rayon first, so [`ThreadBudgetError::UntrackedPool`] is
///   returned — never a silent claim of an unverified pool.
///
/// # Arguments
///
/// * `threads` — the resolved `runtime.threads` field of the process
///   settings snapshot (value and source together). Counts are validated
///   positive here as the last guard before pool creation.
///
/// # Errors
///
/// Returns [`ThreadBudgetError`] (never a silent first-wins swallow):
/// `Invalid` for a non-positive count, `Conflict` for a differing budget
/// against the installed record, `UntrackedPool` when an external caller
/// initialized rayon before the first entry point, and `Build` when rayon
/// itself cannot construct the pool.
pub fn configure_thread_pool_checked(threads: &Sourced<u32>) -> Result<(), ThreadBudgetError> {
    if threads.value == 0 {
        return Err(ThreadBudgetError::Invalid {
            found: threads.value.to_string(),
            source: threads.source.clone(),
        });
    }
    let requested = threads.clone();

    // The whole check-and-install is one critical section: two concurrent
    // entry points cannot race `build_global`, and the record write happens
    // before the lock releases.
    let mut record = lock_installed_thread_budget();
    match decide_budget(record.as_ref(), &requested)? {
        BudgetDecision::Satisfied => return Ok(()),
        BudgetDecision::NotInstalled => {}
    }

    match rayon::ThreadPoolBuilder::new()
        .num_threads(requested.value as usize)
        .build_global()
    {
        Ok(()) => {
            *record = Some(requested.clone());
            info!(
                "Configured global thread pool with {} threads from {}",
                requested.value, requested.source
            );
            Ok(())
        }
        Err(error) => Err(classify_first_install_error(&requested, error)),
    }
}

/// Classify a failed *first* install attempt.
///
/// rayon-core 1.13.0's `ThreadPoolBuildError` exposes no typed predicate for
/// the already-initialized kind (its `kind` field is private), so the Display
/// text is the only discriminable signal. The text
/// is compared for **exact** equality only to *classify* a failure of the
/// first install: at this point the record is empty, so an already-initialized
/// pool is by construction one empiroar did not install, and the request fails
/// by name as untracked. A rayon wording change fails toward `Build` — a
/// loud, real error — never toward a silent success.
fn classify_first_install_error(
    requested: &Sourced<u32>,
    error: rayon::ThreadPoolBuildError,
) -> ThreadBudgetError {
    if error.to_string() == RAYON_GLOBAL_POOL_ALREADY_INITIALIZED {
        ThreadBudgetError::UntrackedPool {
            requested: requested.clone(),
        }
    } else {
        ThreadBudgetError::Build {
            threads: requested.value,
            source: requested.source.clone(),
            error,
        }
    }
}

/// The budget this process installed for the global rayon pool, if any.
///
/// A side-effect-free diagnostic of the installed record (the pool-owning
/// twin of the storage runtime's already-initialized check): reading it
/// initializes nothing — neither the pool nor the logger — so entry points
/// and tests may inspect the installed budget before any run. `None` means
/// empiroar has not configured the pool in this process.
pub fn installed_thread_budget() -> Option<Sourced<u32>> {
    lock_installed_thread_budget().clone()
}

/// Parse a `--target-chromosomes` / `--chromosomes` CSV into canonical names.
///
/// `21` and `chr21` both become `chr21`. An unrecognised token is an error, so
/// a typo cannot select nothing and still succeed.
pub fn parse_chromosomes_from_opt(
    chrom_str: Option<String>,
) -> Result<Vec<String>, Box<dyn Error>> {
    let Some(csv) = chrom_str else {
        return Ok(vec![]);
    };
    Ok(ChromosomeSelection::parse(csv.split(','))?.into_vec())
}

/// Check canonical `requested` chromosomes against the partitions `repo` holds.
///
/// An empty request means every chromosome and is returned without consulting
/// the dataset. A named chromosome must occur verbatim among the dataset's
/// partitions; the refusal is prefixed with `--target-chromosomes` so it
/// precedes any claim or output.
pub(crate) fn resolve_requested_chromosomes(
    requested: &[String],
    repo: &dyn GenotypeRepository,
) -> Result<Vec<String>, Box<dyn Error>> {
    let selection = ChromosomeSelection::parse(requested.iter().map(String::as_str))?;
    if selection.is_all() {
        return Ok(selection.into_vec());
    }
    let resolved = selection
        .resolve(&repo.dataset_chromosomes())
        .map_err(|err| format!("--target-chromosomes: {err}"))?;
    Ok(resolved.into_vec())
}

/// Resolve `--phenotypes <csv>` and `--phenotype-list <file>` into a single
/// optional filter shared by every subcommand that selects phenotypes.
///
/// Precedence: a non-empty CSV always wins; otherwise the file path is read
/// (errors surface as `Failed to read --phenotype-list file '...'`; a remote
/// path consumes the storage policy the composition root accepted); a
/// missing CSV with a missing file returns `None` ("no user filter"). The
/// `Option<_>` shape preserves the GWAS handler's "None means defer to the
/// runner's default phenotype enumeration" contract.
pub fn resolve_phenotype_filter(
    csv: Option<&str>,
    list_path: Option<&str>,
) -> Result<Option<Vec<String>>, Box<dyn Error>> {
    if let Some(s) = csv {
        let ids: Vec<String> = s
            .split(',')
            .map(|s| s.trim().to_string())
            .filter(|s| !s.is_empty())
            .collect();
        if !ids.is_empty() {
            return Ok(Some(ids));
        }
    }
    if let Some(path) = list_path {
        let ids = read_phenotype_ids_from_file(path).map_err(|e| -> Box<dyn Error> {
            format!("Failed to read --phenotype-list file '{}': {}", path, e).into()
        })?;
        if !ids.is_empty() {
            return Ok(Some(ids));
        }
    }
    Ok(None)
}

#[cfg(test)]
mod tests {
    use super::*;

    fn budget(threads: u32, source: Source) -> Sourced<u32> {
        Sourced::new(threads, source)
    }

    // The decision table against the installed record: pure, no global pool.
    // The full process-global lifecycle (real installs, conflicts through the
    // funnels, external pools) lives in the dedicated fresh-process
    // integration binaries tests/thread_budget_*.rs.

    #[test]
    fn an_empty_record_requests_an_install() {
        let requested = budget(4, Source::Explicit);
        assert!(matches!(
            decide_budget(None, &requested).unwrap(),
            BudgetDecision::NotInstalled
        ));
    }

    #[test]
    fn an_equal_count_from_any_source_is_satisfied() {
        let requested = budget(4, Source::Explicit);
        let same_source = budget(4, Source::Explicit);
        let other_source = budget(
            4,
            Source::Env {
                name: "EMPIROAR_THREADS",
            },
        );
        let yaml_source = budget(
            4,
            Source::Yaml {
                path: None,
                key: "runtime.threads",
            },
        );
        for record in [&same_source, &other_source, &yaml_source] {
            assert!(matches!(
                decide_budget(Some(record), &requested).unwrap(),
                BudgetDecision::Satisfied
            ));
        }
    }

    #[test]
    fn a_differing_count_conflicts_with_both_counts_and_both_sources() {
        let installed = budget(
            3,
            Source::Yaml {
                path: Some(std::path::PathBuf::from("/selected/settings.yaml")),
                key: "runtime.threads",
            },
        );
        let requested = budget(
            8,
            Source::Env {
                name: "EMPIROAR_THREADS",
            },
        );
        let error = decide_budget(Some(&installed), &requested).unwrap_err();
        let ThreadBudgetError::Conflict {
            installed: err_installed,
            requested: err_requested,
        } = &error
        else {
            panic!("expected a conflict, got {error:?}");
        };
        assert_eq!(err_installed.value, 3);
        assert_eq!(err_requested.value, 8);
        let message = error.to_string();
        assert!(
            message.contains("3") && message.contains("8"),
            "both counts: {message}"
        );
        assert!(
            message.contains("yaml(/selected/settings.yaml, runtime.threads)"),
            "the installed source label: {message}"
        );
        assert!(
            message.contains("env(EMPIROAR_THREADS)"),
            "the requested source label: {message}"
        );
        assert!(
            message.contains("runtime.threads") && message.contains("thread pool"),
            "the resource is named: {message}"
        );
    }

    #[test]
    fn the_untracked_diagnosis_names_the_pool_the_request_and_the_remedy() {
        let requested = budget(6, Source::Default);
        let error = ThreadBudgetError::UntrackedPool {
            requested: requested.clone(),
        };
        let message = error.to_string();
        assert!(message.contains("untracked"), "{message}");
        assert!(
            message.contains("6") && message.contains("default"),
            "the refused request: {message}"
        );
        assert!(
            message.contains("outside empiroar") && message.contains("provenance"),
            "why it cannot be claimed: {message}"
        );
    }

    #[test]
    fn a_non_positive_budget_is_refused_by_name() {
        // The checked owner guards the resolved shape: a zero count must
        // never reach rayon, where 0 silently means "rayon's own default".
        let error = configure_thread_pool_checked(&budget(0, Source::Default)).unwrap_err();
        assert!(error.to_string().contains("positive"), "{error}");
    }
}
