//! What each `convert` mode accepts, as a table rather than a nest of `if`s.
//!
//! # Why this is a table
//!
//! `convert` is a two-axis mode switch — `--from` names the input format, `--to`
//! the output — and most flags belong to exactly one axis position. A `--vcf-*`
//! flag configures VCF *ingest*, so it is inert under `--to vcf`, which is an
//! export. `--min-maf` is honoured by the PLINK exporter and not by the VCF one.
//! Silently ignoring a flag whose whole purpose is to make a run stricter is the
//! wrong way to be wrong, so every one of these has to be refused.
//!
//! Written as one rejection function per (flag group, mode) pair, that is
//! O(formats squared) hand-written checks, and the failure mode is a missing
//! pair rather than a wrong one — nothing fails, the flag is just quietly
//! ignored. Here each mode declares the flag groups it *honours* and everything
//! else is refused by construction, so a new format adds rows and cannot forget
//! a rejection it never wrote.
//!
//! # Two layers, on purpose
//!
//! These checks run at parse time, before a glob is expanded or a shard opened.
//! They are **not** the only enforcement: each ingest path refuses the same
//! flags again, because it is reachable as a library entry point with a
//! hand-built `ConvertConfig` that never passed through clap. This layer exists
//! so the CLI fails immediately and names the mode; that one exists so the
//! guarantee holds for every caller.

use std::error::Error;

use crate::cli::args::{ConvertArgs, InputFormat, OutputFormat};
use empiroar_convert::filter_refusal::{self, FilterFlag, FilterKind, RowFilterValues};

/// A set of flags that stand or fall together for a given mode.
///
/// Grouped by *what they configure* rather than by name, because that is what
/// decides which modes can honour them.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum FlagGroup {
    /// `--vcf`, `--vcf-glob`, and the `--vcf-*` decoder policy flags.
    VcfIngest,
    /// `--bgen`, `--bgen-glob`, and the `--bgen-*` decoder policy flags.
    BgenIngest,
    /// The `--bgen-*` flags that configure the *writer* rather than the reader.
    BgenExport,
    /// `--pgen`, `--pgen-glob`, and the `--pgen-*` reader flags.
    PgenIngest,
    /// `--trees` and the `--trees-*` layout, policy and reader flags.
    TreesIngest,
    /// `--hard-calls` and its two thresholds. Honoured by the ingests whose input
    /// can carry probabilities or dosages; each format's ingest decides which
    /// values it supports.
    HardCalls,
    /// The threshold filters: MAC, MAF, missingness, HWE.
    QcFilters,
    /// `--variant-list`.
    VariantList,
    /// `--filter-samples`.
    FilterSamples,
    /// `--exclude-samples`.
    ExcludeSamples,
    /// `--chromosomes`. Every mode honours it today; the group exists so that a
    /// new mode has to declare it rather than silently ignore the flag.
    Chromosomes,
    /// `--concat-samples` and `--concat-outer`. Sample-axis union of roar
    /// datasets or of one-BGEN-per-sample-set inputs. Only `--from roar --to
    /// roar` and `--from bgen --to roar` honour it; every other mode must
    /// refuse it rather than ignore a cohort the caller asked to merge.
    ConcatSamples,
}

/// Every group, so validation can iterate the complement of what a mode honours.
///
/// A `const` array rather than a derive so that adding a variant without adding
/// it here is a visible omission in one place instead of a silently unchecked
/// group.
const ALL_GROUPS: &[FlagGroup] = &[
    FlagGroup::VcfIngest,
    FlagGroup::BgenIngest,
    FlagGroup::BgenExport,
    FlagGroup::PgenIngest,
    FlagGroup::TreesIngest,
    FlagGroup::HardCalls,
    FlagGroup::QcFilters,
    FlagGroup::VariantList,
    FlagGroup::FilterSamples,
    FlagGroup::ExcludeSamples,
    FlagGroup::Chromosomes,
    FlagGroup::ConcatSamples,
];

impl FlagGroup {
    /// The flags in this group that were given a value: supplied, for an
    /// `Option` with no default, or set off its default otherwise.
    ///
    /// A mode that ignores a flag with a default cannot tell "unset" from
    /// "explicitly set to the default" — and does not need to. What matters is
    /// catching a run that asked for something specific and would not get it.
    fn flags_in_use(self, a: &ConvertArgs) -> Vec<&'static str> {
        match self {
            Self::VcfIngest => vcf_flags_in_use(a),
            Self::BgenIngest => bgen_ingest_flags_in_use(a),
            Self::BgenExport => bgen_export_flags_in_use(a),
            Self::PgenIngest => pgen_ingest_flags_in_use(a),
            Self::TreesIngest => trees_ingest_flags_in_use(a),
            Self::HardCalls => {
                let mut used = single(a.hard_calls.is_some(), "--hard-calls");
                if a.hard_call_min_probability.is_some() {
                    used.push("--hard-call-min-probability");
                }
                if a.hard_call_max_dosage_distance.is_some() {
                    used.push("--hard-call-max-dosage-distance");
                }
                used
            }
            Self::QcFilters | Self::VariantList | Self::FilterSamples | Self::ExcludeSamples => {
                row_filters_in(a, self)
                    .into_iter()
                    .map(|filter| filter.flag())
                    .collect()
            }
            Self::Chromosomes => single(a.chromosomes.is_some(), "--chromosomes"),
            Self::ConcatSamples => {
                let mut used = single(!a.concat_samples.is_empty(), "--concat-samples");
                if a.concat_outer {
                    used.push("--concat-outer");
                }
                used
            }
        }
    }
}

impl FlagGroup {
    /// The groups that drop variant rows or sample columns. Every mode that
    /// refuses them gives one remedy for all of them, so they are refused
    /// together rather than one group per run.
    fn is_row_filter(self) -> bool {
        matches!(
            self,
            Self::QcFilters | Self::VariantList | Self::FilterSamples | Self::ExcludeSamples
        )
    }
}

/// Every row filter given, with its group and its value as typed.
fn row_filters(a: &ConvertArgs) -> Vec<(FlagGroup, FilterFlag)> {
    RowFilterValues {
        variant_list: a.variant_list.as_deref(),
        min_mac: a.variant_qc.min_mac,
        max_mac: a.variant_qc.max_mac,
        min_maf: a.variant_qc.min_maf,
        max_maf: a.variant_qc.max_maf,
        max_missing: a.variant_qc.max_missing,
        min_hwe: a.min_hwe,
        filter_samples: a.filter_samples.as_deref(),
        exclude_samples: a.exclude_samples.as_deref(),
    }
    .given()
    .into_iter()
    .map(|filter| {
        let group = match filter.kind() {
            FilterKind::VariantList => FlagGroup::VariantList,
            FilterKind::Threshold => FlagGroup::QcFilters,
            FilterKind::KeepSamples => FlagGroup::FilterSamples,
            FilterKind::DropSamples => FlagGroup::ExcludeSamples,
        };
        (group, filter)
    })
    .collect()
}

fn row_filters_in(a: &ConvertArgs, group: FlagGroup) -> Vec<FilterFlag> {
    row_filters(a)
        .into_iter()
        .filter(|(of, _)| *of == group)
        .map(|(_, filter)| filter)
        .collect()
}

fn single(in_use: bool, flag: &'static str) -> Vec<&'static str> {
    if in_use {
        vec![flag]
    } else {
        Vec::new()
    }
}

/// The `--vcf-*` flags that were given a value other than their default.
fn vcf_flags_in_use(a: &ConvertArgs) -> Vec<&'static str> {
    use crate::cli::embed_defaults as d;
    use crate::vcf::{
        HalfCallPolicy, MultiallelicPolicy, PloidyPolicy, RemoteAccess, SidecarPolicy,
        SymbolicAltPolicy, UnknownContigPolicy,
    };
    let mut used = Vec::new();
    if a.vcf.is_some() {
        used.push("--vcf");
    }
    if a.vcf_glob.is_some() {
        used.push("--vcf-glob");
    }
    if a.vcf_multiallelic != MultiallelicPolicy::default() {
        used.push("--vcf-multiallelic");
    }
    if a.vcf_symbolic_alt != SymbolicAltPolicy::default() {
        used.push("--vcf-symbolic-alt");
    }
    if a.vcf_unknown_contig != UnknownContigPolicy::default() {
        used.push("--vcf-unknown-contig");
    }
    if a.vcf_ploidy != PloidyPolicy::default() {
        used.push("--vcf-ploidy");
    }
    if a.vcf_half_call != HalfCallPolicy::default() {
        used.push("--vcf-half-call");
    }
    if a.vcf_index_cache != SidecarPolicy::default() {
        used.push("--vcf-index-cache");
    }
    if a.vcf_remote_access != RemoteAccess::default() {
        used.push("--vcf-remote-access");
    }
    if a.vcf_read_block_size != d::CONVERT_VCF_READ_BLOCK_SIZE {
        used.push("--vcf-read-block-size");
    }
    if a.vcf_reference_check {
        used.push("--vcf-reference-check");
    }
    used
}

/// The `--bgen-*` flags that configure ingest and were given a non-default value.
fn bgen_ingest_flags_in_use(a: &ConvertArgs) -> Vec<&'static str> {
    use crate::bgen::SymbolicAllelePolicy;
    use crate::cli::embed_defaults as d;
    use crate::vcf::{RemoteAccess, SidecarPolicy};
    let mut used = Vec::new();
    if a.bgen.is_some() {
        used.push("--bgen");
    }
    if a.bgen_glob.is_some() {
        used.push("--bgen-glob");
    }
    if a.bgen_sample.is_some() {
        used.push("--bgen-sample");
    }
    if a.bgen_symbolic_allele != SymbolicAllelePolicy::default() {
        used.push("--bgen-symbolic-allele");
    }
    if a.bgen_index_cache != SidecarPolicy::default() {
        used.push("--bgen-index-cache");
    }
    if a.bgen_remote_access != RemoteAccess::default() {
        used.push("--bgen-remote-access");
    }
    if a.bgen_read_block_size != d::CONVERT_BGEN_READ_BLOCK_SIZE {
        used.push("--bgen-read-block-size");
    }
    used
}

/// The `--pgen-*` flags that configure ingest and were given a non-default value.
fn pgen_ingest_flags_in_use(a: &ConvertArgs) -> Vec<&'static str> {
    use crate::cli::embed_defaults as d;
    use crate::pgen::RemoteAccess;
    let mut used = Vec::new();
    if a.pgen.is_some() {
        used.push("--pgen");
    }
    if a.pgen_glob.is_some() {
        used.push("--pgen-glob");
    }
    if a.pgen_pvar.is_some() {
        used.push("--pgen-pvar");
    }
    if a.pgen_psam.is_some() {
        used.push("--pgen-psam");
    }
    if a.pgen_remote_access != RemoteAccess::default() {
        used.push("--pgen-remote-access");
    }
    if a.pgen_read_block_size != d::CONVERT_PGEN_READ_BLOCK_SIZE {
        used.push("--pgen-read-block-size");
    }
    used
}

/// The `--trees*` flags that were given a value.
///
/// All `Option`s with no clap default, so "in use" is simply "supplied" — unlike
/// the VCF, BGEN and PGEN groups, whose policy flags carry defaults and can only
/// be compared against them.
fn trees_ingest_flags_in_use(a: &ConvertArgs) -> Vec<&'static str> {
    let mut used = Vec::new();
    if a.trees.is_some() {
        used.push("--trees");
    }
    if a.trees_chroms.is_some() {
        used.push("--trees-chroms");
    }
    if a.trees_allele_labelling.is_some() {
        used.push("--trees-allele-labelling");
    }
    if a.trees_alt_major_fraction.is_some() {
        used.push("--trees-alt-major-fraction");
    }
    if a.trees_alt_major_seed.is_some() {
        used.push("--trees-alt-major-seed");
    }
    if a.trees_memory_ceiling_bytes.is_some() {
        used.push("--trees-memory-ceiling-bytes");
    }
    if a.trees_reference_report.is_some() {
        used.push("--trees-reference-report");
    }
    used
}

/// The `--bgen-*` flags that configure the writer.
fn bgen_export_flags_in_use(a: &ConvertArgs) -> Vec<&'static str> {
    use crate::cli::embed_defaults as d;
    let mut used = Vec::new();
    if a.bgen_bits != d::CONVERT_BGEN_BITS {
        used.push("--bgen-bits");
    }
    if a.bgen_compression != crate::bgen::Compression::Zlib {
        used.push("--bgen-compression");
    }
    used
}

/// Which input spelling a mode requires.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum InputSpelling {
    /// A roar dataset at `--input`.
    RoarDataset,
    /// A PLINK triplet or `--bed-glob`.
    PlinkTriplet,
    /// `--vcf` or `--vcf-glob`, validated in full by `VcfIngestSettings::pattern`.
    VcfShards,
    /// `--bgen` or `--bgen-glob`, validated in full by
    /// `BgenIngestSettings::pattern`.
    BgenShards,
    /// `--pgen` or `--pgen-glob`, validated in full by
    /// `PgenIngestSettings::pattern`.
    PgenFilesets,
    /// `--trees`, validated in full by `TreesIngestSettings::path`.
    TreeSequence,
}

/// One `(from, to)` combination and what it accepts.
struct ModeSpec {
    /// How the mode is named in a rejection, already quoted.
    label: &'static str,
    /// The flag groups this mode can actually honour. Everything in
    /// [`ALL_GROUPS`] outside this list is refused.
    honours: &'static [FlagGroup],
    /// Where this mode reads its input from.
    input: InputSpelling,
    kind: ModeKind,
}

/// What a mode does with its input, which decides why it refuses a row filter
/// and so what the user should do instead.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum ModeKind {
    /// VCF, BGEN, PGEN or a tree sequence into roar. It cannot drop rows
    /// without breaking its ordinal contract: the plan's row anchors count
    /// unfiltered rows.
    PlannedIngest,
    /// PLINK into roar. It streams rows with no ordinal plan and drops the
    /// ones its filters reject, so a refusal never cites row anchors.
    StreamingIngest,
    /// `--from roar --to roar`: a new layout of a roar dataset. Filtering one
    /// is `variant-filter`'s job, so there is a single implementation of it.
    Rewrite,
    /// A roar dataset out to another format. It has no code to honour the
    /// filter.
    Export,
}

/// The mode table.
///
/// `--to plink` and `--to vcf` both read the dataset at `--input`, so `--from`
/// says nothing on those paths: clap has already collapsed an unset `--from`
/// into its `plink` default by the time this runs, so there is no way to tell an
/// explicit `--from plink` from no flag at all. Those rows therefore match any
/// `--from`.
fn lookup(from: InputFormat, to: OutputFormat) -> ModeSpec {
    match to {
        OutputFormat::Plink => ModeSpec {
            label: "`--to plink`",
            honours: &[
                FlagGroup::Chromosomes,
                FlagGroup::QcFilters,
                FlagGroup::VariantList,
                FlagGroup::FilterSamples,
            ],
            input: InputSpelling::RoarDataset,
            kind: ModeKind::Export,
        },
        OutputFormat::Bgen => ModeSpec {
            label: "`--to bgen`",
            honours: &[
                FlagGroup::Chromosomes,
                FlagGroup::BgenExport,
                FlagGroup::VariantList,
                FlagGroup::FilterSamples,
                FlagGroup::ExcludeSamples,
            ],
            input: InputSpelling::RoarDataset,
            kind: ModeKind::Export,
        },
        OutputFormat::Pgen => ModeSpec {
            label: "`--to pgen`",
            honours: &[
                FlagGroup::Chromosomes,
                FlagGroup::VariantList,
                FlagGroup::FilterSamples,
                FlagGroup::ExcludeSamples,
            ],
            input: InputSpelling::RoarDataset,
            kind: ModeKind::Export,
        },
        OutputFormat::Vcf => ModeSpec {
            label: "`--to vcf`",
            honours: &[
                FlagGroup::Chromosomes,
                FlagGroup::VariantList,
                FlagGroup::FilterSamples,
                FlagGroup::ExcludeSamples,
            ],
            input: InputSpelling::RoarDataset,
            kind: ModeKind::Export,
        },
        // The same row filters as `--to vcf`, because it is the same selection:
        // rows by variant id, columns by sample list. What differs is the cap on
        // how many rows it will emit, which is not a flag and so is not a group
        // here — the exporter owns it (`empiroar_convert::tsv_export`).
        OutputFormat::Tsv => ModeSpec {
            label: "`--to tsv`",
            honours: &[
                FlagGroup::Chromosomes,
                FlagGroup::VariantList,
                FlagGroup::FilterSamples,
                FlagGroup::ExcludeSamples,
            ],
            input: InputSpelling::RoarDataset,
            kind: ModeKind::Export,
        },
        OutputFormat::Roar => match from {
            InputFormat::Plink => ModeSpec {
                label: "`--from plink`",
                honours: &[
                    FlagGroup::Chromosomes,
                    FlagGroup::QcFilters,
                    FlagGroup::VariantList,
                    FlagGroup::FilterSamples,
                ],
                input: InputSpelling::PlinkTriplet,
                kind: ModeKind::StreamingIngest,
            },
            InputFormat::Roar => ModeSpec {
                label: "`--from roar`",
                honours: &[FlagGroup::Chromosomes, FlagGroup::ConcatSamples],
                input: InputSpelling::RoarDataset,
                kind: ModeKind::Rewrite,
            },
            InputFormat::Vcf => ModeSpec {
                label: "`--from vcf`",
                honours: &[
                    FlagGroup::Chromosomes,
                    FlagGroup::VcfIngest,
                    FlagGroup::HardCalls,
                ],
                input: InputSpelling::VcfShards,
                kind: ModeKind::PlannedIngest,
            },
            InputFormat::Bgen => ModeSpec {
                label: "`--from bgen`",
                honours: &[
                    FlagGroup::Chromosomes,
                    FlagGroup::BgenIngest,
                    FlagGroup::HardCalls,
                    FlagGroup::ConcatSamples,
                ],
                input: InputSpelling::BgenShards,
                kind: ModeKind::PlannedIngest,
            },
            InputFormat::Pgen => ModeSpec {
                label: "`--from pgen`",
                honours: &[
                    FlagGroup::Chromosomes,
                    FlagGroup::PgenIngest,
                    FlagGroup::HardCalls,
                ],
                input: InputSpelling::PgenFilesets,
                kind: ModeKind::PlannedIngest,
            },
            InputFormat::Trees => ModeSpec {
                label: "`--from trees`",
                honours: &[FlagGroup::Chromosomes, FlagGroup::TreesIngest],
                input: InputSpelling::TreeSequence,
                kind: ModeKind::PlannedIngest,
            },
        },
    }
}

/// Refuse every flag this mode cannot honour, then check the input spelling.
pub fn validate(
    a: &ConvertArgs,
    from: InputFormat,
    to: OutputFormat,
) -> Result<(), Box<dyn Error>> {
    let spec = lookup(from, to);

    let mut refused_row_groups = Vec::new();
    for group in ALL_GROUPS {
        if spec.honours.contains(group) {
            continue;
        }
        if group.is_row_filter() {
            refused_row_groups.push(*group);
            continue;
        }
        let used = group.flags_in_use(a);
        if used.is_empty() {
            continue;
        }
        return Err(refusal(*group, &spec, &used).into());
    }
    let refused_filters: Vec<(FlagGroup, FilterFlag)> = row_filters(a)
        .into_iter()
        .filter(|(group, _)| refused_row_groups.contains(group))
        .collect();
    if !refused_filters.is_empty() {
        return Err(row_filter_refusal(a, &spec, &refused_filters).into());
    }

    validate_input_spelling(a, &spec)?;
    reject_concat_filters(a)
}

/// One refusal naming every row filter this mode cannot honour, worded by
/// what the run was: a concat, a roar rewrite, an ingest, or an export.
fn row_filter_refusal(
    a: &ConvertArgs,
    spec: &ModeSpec,
    refused: &[(FlagGroup, FilterFlag)],
) -> String {
    let flags: Vec<&'static str> = refused.iter().map(|(_, filter)| filter.flag()).collect();
    if !a.concat_samples.is_empty() {
        return filter_refusal::concat(&flags);
    }
    let only_exclude = refused
        .iter()
        .all(|(group, _)| *group == FlagGroup::ExcludeSamples);
    if only_exclude && spec.honours.contains(&FlagGroup::FilterSamples) {
        return filter_refusal::exclude_samples(spec.label);
    }
    match spec.kind {
        ModeKind::Rewrite => {
            let filters: Vec<FilterFlag> = refused.iter().map(|(_, f)| f.clone()).collect();
            filter_refusal::roar_rewrite(
                a.input.as_deref(),
                &a.output,
                &filters,
                layout_requested(a),
            )
        }
        ModeKind::PlannedIngest => filter_refusal::ingest(spec.label, &flags),
        ModeKind::StreamingIngest => format!(
            "{} {} not supported by {}. Convert first, then filter the roar dataset with \
             `variant-filter`.",
            flags.join(", "),
            if flags.len() == 1 { "is" } else { "are" },
            spec.label,
        ),
        ModeKind::Export => format!(
            "{} {} not supported by {}; it filters rows by --variant-list only. Pre-filter \
             with `variant-filter`, or export via `--to plink`, which does honour {}.",
            flags.join(", "),
            if flags.len() == 1 { "is" } else { "are" },
            spec.label,
            if flags.len() == 1 { "it" } else { "them" },
        ),
    }
}

/// Whether the run names a layout for `--from roar` to apply. Judged from the
/// flags alone, because this table never opens a file: a sample-set config
/// that turns out to be empty still gets the second-pass note.
fn layout_requested(a: &ConvertArgs) -> bool {
    super::layout_request(a).names_layout_inputs()
}

/// The `--concat-samples` flag combinations no single group can refuse.
///
/// Row filters are not among them: neither concat mode honours any, so the
/// table above has already refused them.
fn reject_concat_filters(a: &ConvertArgs) -> Result<(), Box<dyn Error>> {
    if a.concat_outer && a.concat_samples.is_empty() {
        return Err(
            "--concat-outer requires --concat-samples. It selects the full outer join of \
             variant sites across the named cohorts."
                .into(),
        );
    }
    if a.concat_samples.is_empty() {
        return Ok(());
    }
    if a.from == InputFormat::Bgen && a.bgen_glob.is_some() {
        return Err(
            "--bgen-glob cannot be combined with --concat-samples. --bgen-glob is shards of \
             one sample set. Each --concat-samples path is a different sample set; name the \
             first with --bgen."
                .into(),
        );
    }
    if a.from == InputFormat::Bgen && a.bgen_sample.is_some() {
        return Err(
            "--bgen-sample cannot describe more than one sample set. --concat-samples BGEN \
             cohorts must embed their own sample identifiers."
                .into(),
        );
    }
    Ok(())
}

/// Why a mode will not accept a flag group, in the terms the user needs.
///
/// Each reason names the remedy, because a refusal that does not is a dead end.
fn refusal(group: FlagGroup, spec: &ModeSpec, used: &[&'static str]) -> String {
    let listed = used.join(", ");
    match group {
        FlagGroup::VcfIngest => inert_here("VCF ingest (`--from vcf --to roar`)", spec, used),
        FlagGroup::BgenIngest => inert_here("BGEN ingest (`--from bgen --to roar`)", spec, used),
        FlagGroup::PgenIngest => inert_here("PGEN ingest (`--from pgen --to roar`)", spec, used),
        FlagGroup::BgenExport => inert_here("the BGEN writer (`--to bgen`)", spec, used),
        FlagGroup::TreesIngest => inert_here(
            "msprime/tskit tree-sequence ingest (`--from trees --to roar`)",
            spec,
            used,
        ),
        FlagGroup::HardCalls => format!(
            "{listed} cannot be used with {}: its input already holds only hard calls. \
             --hard-calls applies only to --from vcf, --from bgen and --from pgen.",
            spec.label
        ),
        FlagGroup::Chromosomes => format!(
            "--chromosomes is not supported by {}; drop it to convert every chromosome.",
            spec.label
        ),
        FlagGroup::ConcatSamples => format!(
            "--concat-samples is only valid with `--from roar --to roar` or `--from bgen \
             --to roar`, not {}. Concatenate samples into a roar dataset first, then \
             convert that dataset.",
            spec.label
        ),
        FlagGroup::QcFilters
        | FlagGroup::VariantList
        | FlagGroup::FilterSamples
        | FlagGroup::ExcludeSamples => {
            unreachable!("row filters are refused together by `row_filter_refusal`")
        }
    }
}

/// The refusal every format-specific group gives: the flags configure something
/// this mode is not, and the two ways out are dropping them or changing the mode.
///
/// One function rather than one copy per group, because the only thing that
/// differs between them is the phrase naming what the group configures.
/// `configures` is that phrase, already spelled as it reads mid-sentence. Both
/// the list and the plural agreement are derived from `used` rather than passed,
/// so the two cannot come to disagree about how many flags there were.
fn inert_here(configures: &str, spec: &ModeSpec, used: &[&'static str]) -> String {
    let (verb, pronoun) = if used.len() == 1 {
        ("configures", "it")
    } else {
        ("configure", "them")
    };
    format!(
        "{} {verb} {configures}, which {} is not. Drop {pronoun}, or change the mode.",
        used.join(", "),
        spec.label
    )
}

/// The modes that read their input from `--input`, as one phrase.
///
/// Three ingest spellings quote this back when `--input` shows up where it does
/// not belong. Spelled once because it grew wrong three separate ways as export
/// formats were added: each new `--to` had to be appended to every copy, and the
/// copies drifted instead.
const ROAR_DATASET_MODES: &str = "--to plink, --to vcf, --to bgen, --to tsv, or --from roar";

/// Every input spelling that is not this mode's is a startup error, not a
/// silent preference.
fn validate_input_spelling(a: &ConvertArgs, spec: &ModeSpec) -> Result<(), Box<dyn Error>> {
    let plink_in_use =
        a.bed_glob.is_some() || a.bed.is_some() || a.bim.is_some() || a.fam.is_some();
    let label = spec.label;

    match spec.input {
        InputSpelling::RoarDataset => {
            // `--concat-samples` is a second cohort list, not a substitute for
            // the mode's input spelling. Without it, `--from roar` and every
            // export still require exactly one `--input`.
            if a.input.is_none() && a.concat_samples.is_empty() {
                return Err(
                    format!("`convert` {label} requires --input/-i (roar dataset path)").into(),
                );
            }
            if plink_in_use {
                return Err(format!(
                    "{label} is mutually exclusive with --bed-glob and --bed/--bim/--fam"
                )
                .into());
            }
        }
        InputSpelling::PlinkTriplet => {
            if a.input.is_some() {
                return Err(format!("--input/-i is only valid with {ROAR_DATASET_MODES}").into());
            }
            if a.bed_glob.is_some() && (a.bed.is_some() || a.bim.is_some() || a.fam.is_some()) {
                return Err("--bed-glob is mutually exclusive with --bed/--bim/--fam".into());
            }
            if a.bed_glob.is_none() && (a.bed.is_none() || a.bim.is_none() || a.fam.is_none()) {
                return Err(
                    "Either --bed-glob or all of --bed/--bim/--fam are required for --from plink"
                        .into(),
                );
            }
        }
        InputSpelling::VcfShards => {
            if a.input.is_some() {
                return Err(format!(
                    "--input/-i is only valid with {ROAR_DATASET_MODES}; name VCF shards \
                     with --vcf or --vcf-glob"
                )
                .into());
            }
            if plink_in_use {
                return Err(format!(
                    "{label} is mutually exclusive with --bed-glob and --bed/--bim/--fam"
                )
                .into());
            }
        }
        InputSpelling::BgenShards => {
            if a.input.is_some() {
                return Err(format!(
                    "--input/-i is only valid with {ROAR_DATASET_MODES}; name BGEN shards \
                     with --bgen or --bgen-glob"
                )
                .into());
            }
            if plink_in_use {
                return Err(format!(
                    "{label} is mutually exclusive with --bed-glob and --bed/--bim/--fam"
                )
                .into());
            }
        }
        InputSpelling::TreeSequence => {
            if a.input.is_none() && a.trees.is_none() {
                return Err(format!("`convert` {label} requires --trees").into());
            }
            if a.input.is_some() {
                return Err(format!(
                    "--input/-i is only valid with {ROAR_DATASET_MODES}; name the tree \
                     sequence with --trees"
                )
                .into());
            }
            if plink_in_use {
                return Err(format!(
                    "{label} is mutually exclusive with --bed-glob and --bed/--bim/--fam"
                )
                .into());
            }
        }
        InputSpelling::PgenFilesets => {
            if a.input.is_some() {
                return Err(format!(
                    "--input/-i is only valid with {ROAR_DATASET_MODES}; name PLINK 2 filesets \
                     with --pgen or --pgen-glob"
                )
                .into());
            }
            if plink_in_use {
                return Err(format!(
                    "{label} is mutually exclusive with --bed-glob and --bed/--bim/--fam. A \
                     PLINK 2 fileset is named by its .pgen, and its .pvar and .psam are found \
                     from that stem"
                )
                .into());
            }
        }
    }
    Ok(())
}

#[cfg(test)]
mod honours_tests;

#[cfg(test)]
mod tests {
    use super::*;
    use clap::ValueEnum;

    /// Only the three ingests whose input can carry probabilities or dosages
    /// honour the group.
    #[test]
    fn only_vcf_bgen_and_pgen_ingest_honour_the_hard_call_flags() {
        for &from in InputFormat::value_variants() {
            for &to in OutputFormat::value_variants() {
                let spec = lookup(from, to);
                let honoured = to == OutputFormat::Roar
                    && matches!(
                        from,
                        InputFormat::Vcf | InputFormat::Bgen | InputFormat::Pgen
                    );
                assert_eq!(
                    spec.honours.contains(&FlagGroup::HardCalls),
                    honoured,
                    "{from:?} -> {to:?}"
                );
            }
        }
    }

    fn mode_args(from: InputFormat, to: OutputFormat, input: InputSpelling) -> ConvertArgs {
        let mut a = ConvertArgs::for_bed_glob("out", "*.bed");
        a.from = from;
        a.to = to;
        if input != InputSpelling::PlinkTriplet {
            a.bed_glob = None;
        }
        match input {
            InputSpelling::RoarDataset => a.input = Some("cohort.roar".into()),
            InputSpelling::PlinkTriplet => {}
            InputSpelling::VcfShards => a.vcf = Some("cohort.vcf".into()),
            InputSpelling::BgenShards => a.bgen = Some("cohort.bgen".into()),
            InputSpelling::PgenFilesets => a.pgen = Some("cohort.pgen".into()),
            InputSpelling::TreeSequence => a.trees = Some("cohort.trees".into()),
        }
        a
    }

    type GroupFixture = (FlagGroup, &'static [&'static str], fn(&mut ConvertArgs));

    // Independent of ALL_GROUPS so an omitted group fails the walk rather than
    // silently disappearing from both the validator and its test.
    const GROUP_FIXTURES: &[GroupFixture] = &[
        (FlagGroup::VcfIngest, &["--vcf-multiallelic"], |a| {
            a.vcf_multiallelic = crate::vcf::MultiallelicPolicy::Error;
        }),
        (FlagGroup::BgenIngest, &["--bgen-sample"], |a| {
            a.bgen_sample = Some("cohort.sample".into());
        }),
        (FlagGroup::BgenExport, &["--bgen-bits"], |a| {
            a.bgen_bits = 16
        }),
        (FlagGroup::PgenIngest, &["--pgen-pvar"], |a| {
            a.pgen_pvar = Some("cohort.pvar".into());
        }),
        (FlagGroup::TreesIngest, &["--trees-chroms"], |a| {
            a.trees_chroms = Some("chromosomes.tsv".into());
        }),
        (
            FlagGroup::HardCalls,
            &["--hard-call-min-probability"],
            |a| {
                a.hard_call_min_probability = Some(0.9);
            },
        ),
        (FlagGroup::QcFilters, &["--min-maf", "--max-missing"], |a| {
            a.variant_qc.min_maf = Some(0.01);
            a.variant_qc.max_missing = Some(0.1);
        }),
        (FlagGroup::VariantList, &["--variant-list"], |a| {
            a.variant_list = Some("variants.txt".into());
        }),
        (FlagGroup::FilterSamples, &["--filter-samples"], |a| {
            a.filter_samples = Some("keep.txt".into());
        }),
        (FlagGroup::ExcludeSamples, &["--exclude-samples"], |a| {
            a.exclude_samples = Some("drop.txt".into());
        }),
        (FlagGroup::Chromosomes, &["--chromosomes"], |a| {
            a.chromosomes = Some("chr1".into());
        }),
        (FlagGroup::ConcatSamples, &["--concat-samples"], |a| {
            a.concat_samples = vec!["other-cohort".into()];
        }),
    ];

    #[test]
    fn every_mode_accepts_its_declared_groups_and_refuses_the_complement() {
        for group in ALL_GROUPS {
            assert!(
                GROUP_FIXTURES
                    .iter()
                    .any(|(covered, _, _)| covered == group),
                "add a fixture for {group:?}"
            );
        }
        for &from in InputFormat::value_variants() {
            for &to in OutputFormat::value_variants() {
                let spec = lookup(from, to);
                let baseline = mode_args(from, to, spec.input);
                validate(&baseline, from, to)
                    .unwrap_or_else(|err| panic!("{from:?} -> {to:?} baseline: {err}"));
                // Activate one group at a time so an earlier refusal can't mask it.
                for &(group, flags, set) in GROUP_FIXTURES {
                    let mut args = baseline.clone();
                    set(&mut args);
                    let result = validate(&args, from, to);
                    if spec.honours.contains(&group) {
                        result.unwrap_or_else(|err| panic!("{from:?} -> {to:?} {group:?}: {err}"));
                        continue;
                    }
                    let Err(err) = result else {
                        panic!("{from:?} -> {to:?} accepted {group:?}");
                    };
                    let err = err.to_string();
                    assert!(
                        err.contains(spec.label) && flags.iter().all(|flag| err.contains(flag)),
                        "{from:?} -> {to:?} {group:?}: {err}"
                    );
                    if group.is_row_filter() {
                        // Only planned ingests refuse row filters for their row anchors.
                        assert_eq!(
                            err.contains("row anchors"),
                            spec.kind == ModeKind::PlannedIngest,
                            "{from:?} -> {to:?} {group:?}: {err}"
                        );
                    }
                    if spec.kind == ModeKind::Export && group == FlagGroup::QcFilters {
                        assert!(err.contains("filters rows by --variant-list only"), "{err}");
                        assert!(!err.contains("--min-mac"), "{err}");
                    }
                }
            }
        }
    }

    #[test]
    fn roar_input_modes_require_input_and_refuse_plink_inputs() {
        for &from in InputFormat::value_variants() {
            for &to in OutputFormat::value_variants() {
                if to == OutputFormat::Roar && from != InputFormat::Roar {
                    continue;
                }
                let spec = lookup(from, to);
                assert_eq!(spec.input, InputSpelling::RoarDataset, "{from:?} -> {to:?}");
                let mut args = mode_args(from, to, InputSpelling::RoarDataset);
                args.input = None;
                let err = validate(&args, from, to).unwrap_err().to_string();
                assert!(
                    err.contains("requires --input") && err.contains(spec.label),
                    "{err}"
                );

                args.input = Some("cohort.roar".into());
                args.bed = Some("cohort.bed".into());
                let err = validate(&args, from, to).unwrap_err().to_string();
                assert!(
                    err.contains("mutually exclusive") && err.contains(spec.label),
                    "{err}"
                );
            }
        }
    }

    #[test]
    fn vcf_and_tsv_exports_accept_selection_but_not_qc_thresholds() {
        // The complement walk checks enforcement against lookup. Pin these
        // export rows independently so a change to lookup cannot hide drift.
        for to in [OutputFormat::Vcf, OutputFormat::Tsv] {
            let spec = lookup(InputFormat::Plink, to);
            assert_eq!(
                spec.honours,
                [
                    FlagGroup::Chromosomes,
                    FlagGroup::VariantList,
                    FlagGroup::FilterSamples,
                    FlagGroup::ExcludeSamples,
                ],
                "{to:?}"
            );
        }
    }

    #[derive(clap::Parser)]
    struct ConvertCli {
        #[command(flatten)]
        args: ConvertArgs,
    }

    /// The modes that honour `group`, in the words the `--help` text uses.
    fn honoured_by(group: FlagGroup) -> String {
        let exports: Vec<OutputFormat> = OutputFormat::value_variants()
            .iter()
            .copied()
            .filter(|&to| to != OutputFormat::Roar)
            .collect();
        let mut modes: Vec<String> = InputFormat::value_variants()
            .iter()
            .filter(|&&from| lookup(from, OutputFormat::Roar).honours.contains(&group))
            .map(|&from| lookup(from, OutputFormat::Roar).label.to_owned())
            .collect();
        let exporting: Vec<OutputFormat> = exports
            .iter()
            .copied()
            .filter(|&to| lookup(InputFormat::Plink, to).honours.contains(&group))
            .collect();
        if exporting.len() == exports.len() {
            modes.push("every `--to` export".to_owned());
        } else {
            modes.extend(
                exporting
                    .iter()
                    .map(|&to| lookup(InputFormat::Plink, to).label.to_owned()),
            );
        }
        match modes.split_last() {
            Some((last, [])) => format!("Honoured by {last}"),
            Some((last, rest)) => format!("Honoured by {} and {last}", rest.join(", ")),
            None => panic!("{group:?} is honoured by no mode"),
        }
    }

    /// `--help` says where each filter applies. The phrase is rebuilt from the
    /// table, so a mode that starts or stops honouring a filter fails here
    /// until the help text says so.
    #[test]
    fn each_filter_flags_help_names_the_modes_that_honour_it() {
        use clap::CommandFactory;
        let command = ConvertCli::command();
        let flags: [(FlagGroup, &[&str], bool); 5] = [
            (
                FlagGroup::QcFilters,
                &["min-mac", "max-mac", "min-maf", "max-maf", "max-missing"],
                true,
            ),
            (FlagGroup::QcFilters, &["min-hwe"], false),
            (FlagGroup::VariantList, &["variant-list"], false),
            (FlagGroup::FilterSamples, &["filter-samples"], false),
            (FlagGroup::ExcludeSamples, &["exclude-samples"], false),
        ];
        for (group, longs, shared) in flags {
            // The five shared flags are also flattened into GWAS, WGR, LD,
            // ld-prune and variant-filter. The sentence names convert so
            // those commands do not claim they refuse the bound by mode.
            let expected = if shared {
                "Convert honours this flag for `--from plink` and `--to plink`".to_string()
            } else {
                honoured_by(group)
            };
            for long in longs {
                let arg = command
                    .get_arguments()
                    .find(|arg| arg.get_long() == Some(long))
                    .unwrap_or_else(|| panic!("--{long} is a convert flag"));
                let help = arg
                    .get_long_help()
                    .or(arg.get_help())
                    .map(|help| help.to_string())
                    .unwrap_or_default();
                let help = help.split_whitespace().collect::<Vec<_>>().join(" ");
                assert!(
                    help.contains(&expected),
                    "--{long} help must say \"{expected}\", got: {help}"
                );
            }
        }
        for command_name in ["gwas", "wgr", "ld"] {
            let command = crate::cli::args::Cli::command()
                .find_subcommand(command_name)
                .unwrap_or_else(|| panic!("{command_name}"))
                .clone();
            for long in ["min-mac", "max-mac", "min-maf", "max-maf", "max-missing"] {
                let help = command
                    .get_arguments()
                    .find(|arg| arg.get_long() == Some(long))
                    .map(|arg| {
                        arg.get_long_help()
                            .or(arg.get_help())
                            .map(|help| help.to_string())
                            .unwrap_or_default()
                    })
                    .unwrap_or_default();
                assert!(
                    !help.contains("Honoured by"),
                    "{command_name} --{long} must not say the flag is honoured by every command: {help}"
                );
                assert!(
                    help.contains("Convert honours this flag"),
                    "{command_name} --{long} must scope the mode sentence to convert: {help}"
                );
            }
        }
    }

    /// Every mode names `--chromosomes` explicitly: a direction that neither
    /// honours nor refuses it is how the flag came to be silently dropped by
    /// every export.
    #[test]
    fn every_mode_honours_the_chromosome_subset() {
        for &from in InputFormat::value_variants() {
            for &to in OutputFormat::value_variants() {
                let spec = lookup(from, to);
                assert!(
                    spec.honours.contains(&FlagGroup::Chromosomes),
                    "{from:?} -> {to:?} does not declare --chromosomes"
                );
            }
        }
    }
}
