//! The write-mode contract: one row per command and argument case that accepts
//! `--write-mode`, with the modes its domain admits and how it applies them.
//!
//! The rows render the `configuration.md` section between
//! [`DOC_BEGIN`] and [`DOC_END`] and the JSON fixture the Python contract
//! test drives (`python/empiroar/tests/test_write_mode_contract.py`). The
//! domains' `WriteModeSupport` literals are the source of truth: a row that
//! disagrees with one fails that test. [`validate`] checks the rows against the
//! clap model on every codegen run, so a deleted row or a new
//! `write_mode` field without one fails `cargo xtask codegen`.

use std::collections::{BTreeMap, BTreeSet};

use anyhow::{Context, Result, bail};

use syn::Item;

use crate::{RendererModel, kebab_case_ident, nested_parent_command, parse_value_enums};

const DOC_BEGIN: &str = "<!-- @generated write-mode-matrix begin -->";
const DOC_END: &str = "<!-- @generated write-mode-matrix end -->";

/// The optional modes a domain admits; `error-if-exists` always is. Mirrors
/// `empiroar_storage::WriteModeSupport`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct WriteModeSupport {
    overwrite: bool,
    append_skip_existing: bool,
}

const ALL_MODES: WriteModeSupport = WriteModeSupport {
    overwrite: true,
    append_skip_existing: true,
};
const NO_SKIP: WriteModeSupport = WriteModeSupport {
    overwrite: true,
    append_skip_existing: false,
};

/// Where a run refuses output that already exists under `error-if-exists`.
/// A mode the row does not support is refused at admission, before any
/// of these.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
enum RefusalPoint {
    /// Before the analysis computes; input metadata may already be read.
    BeforeCompute,
    /// After every unit is planned, before the first write.
    BeforeFirstWrite,
    /// When the run reaches each unit, so earlier units may already be written.
    AsReached,
}

impl RefusalPoint {
    fn label(self) -> &'static str {
        match self {
            Self::BeforeCompute => "before compute",
            Self::BeforeFirstWrite => "before first write",
            Self::AsReached => "as reached",
        }
    }
}

#[derive(Debug, Clone, Copy)]
struct WriteModeRow {
    /// Clap tokens. Joined by a space they are the command the refusal names.
    command: &'static [&'static str],
    /// The argument case, or `""` for a command with one.
    case: &'static str,
    /// The scope literal the domain's refusal names.
    scope: &'static str,
    support: WriteModeSupport,
    /// What one write-mode decision covers.
    unit: &'static str,
    refusal_point: RefusalPoint,
    /// Whether skip leaves a unit out of the computation, not only the write.
    skip_avoids_compute: bool,
    /// Arguments after the command tokens that reach this case's admission,
    /// with `{missing}` for an input path that does not exist. The contract
    /// test adds `--output` and `--write-mode`.
    argv: &'static [&'static str],
}

const CONVERT_UNIT: &str = "chromosome; `overwrite` replaces the dataset catalog";
const EXPORT_UNIT: &str = "the export's files";
const ROAR_PARTS_UNIT: &str = "chromosome under `append-skip-existing`; the dataset otherwise";

const fn convert_ingest(
    case: &'static str,
    scope: &'static str,
    argv: &'static [&'static str],
) -> WriteModeRow {
    WriteModeRow {
        command: &["convert"],
        case,
        scope,
        support: ALL_MODES,
        unit: CONVERT_UNIT,
        refusal_point: RefusalPoint::BeforeFirstWrite,
        skip_avoids_compute: true,
        argv,
    }
}

const fn convert_export(
    case: &'static str,
    scope: &'static str,
    argv: &'static [&'static str],
) -> WriteModeRow {
    WriteModeRow {
        command: &["convert"],
        case,
        scope,
        support: NO_SKIP,
        unit: EXPORT_UNIT,
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv,
    }
}

const fn grm_flat(
    case: &'static str,
    scope: &'static str,
    unit: &'static str,
    argv: &'static [&'static str],
) -> WriteModeRow {
    WriteModeRow {
        command: &["grm"],
        case,
        scope,
        support: NO_SKIP,
        unit,
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv,
    }
}

const GWAS_INPUTS: &[&str] = &[
    "--genetic-data",
    "{missing}",
    "--phenotype-data",
    "{missing}",
];

const WRITE_MODE_MATRIX: &[WriteModeRow] = &[
    WriteModeRow {
        command: &["gwas"],
        case: "",
        scope: "per-(sample set, chromosome, phenotype) partitions",
        support: ALL_MODES,
        unit: "`(sample_set_id, phenotype_id, chrom)` partition",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: true,
        argv: GWAS_INPUTS,
    },
    WriteModeRow {
        command: &["gwas-conditional"],
        case: "",
        scope: "a conditional region run",
        support: NO_SKIP,
        unit: "the run's region files, named by its run id",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &[
            "--genetic-data",
            "{missing}",
            "--phenotype-data",
            "{missing}",
            "--region",
            "chr1:1-2",
        ],
    },
    WriteModeRow {
        command: &["gwas-conditional-loci"],
        case: "",
        scope: "a conditional-loci run",
        support: NO_SKIP,
        unit: "the sample set's per-round and summary partitions, under a root named by the run id",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &[
            "--genetic-data",
            "{missing}",
            "--phenotype-data",
            "{missing}",
            "--gwas-output",
            "{missing}",
            "--phenotypes",
            "p1",
            "--sample-set",
            "s1={missing}",
        ],
    },
    WriteModeRow {
        command: &["meta"],
        case: "",
        scope: "per-(phenotype, chromosome) meta partitions",
        support: ALL_MODES,
        unit: "`(phenotype_id, chrom)` partition",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: true,
        argv: &["--gwas-output", "{missing}"],
    },
    convert_ingest(
        "`--from plink`",
        "--from plink",
        &[
            "--from",
            "plink",
            "--bed",
            "{missing}",
            "--bim",
            "{missing}",
            "--fam",
            "{missing}",
        ],
    ),
    convert_ingest(
        "`--from vcf`",
        "--from vcf",
        &["--from", "vcf", "--vcf", "{missing}"],
    ),
    convert_ingest(
        "`--from bgen`",
        "--from bgen",
        &["--from", "bgen", "--bgen", "{missing}"],
    ),
    convert_ingest(
        "`--from pgen`",
        "--from pgen",
        &["--from", "pgen", "--pgen", "{missing}"],
    ),
    convert_ingest(
        "`--from trees`",
        "--from trees",
        &["--from", "trees", "--trees", "{missing}"],
    ),
    convert_ingest(
        "`--from roar`",
        "--from roar",
        &["--from", "roar", "--input", "{missing}"],
    ),
    WriteModeRow {
        command: &["convert"],
        case: "`--concat-samples`",
        scope: "--concat-samples",
        support: NO_SKIP,
        unit: CONVERT_UNIT,
        refusal_point: RefusalPoint::BeforeFirstWrite,
        skip_avoids_compute: false,
        argv: &[
            "--from",
            "roar",
            "--input",
            "{missing}",
            "--concat-samples",
            "{missing}",
        ],
    },
    convert_export(
        "`--to plink`",
        "--to plink",
        &["--from", "roar", "--input", "{missing}", "--to", "plink"],
    ),
    convert_export(
        "`--to vcf`",
        "--to vcf",
        &["--from", "roar", "--input", "{missing}", "--to", "vcf"],
    ),
    convert_export(
        "`--to bgen`",
        "--to bgen",
        &["--from", "roar", "--input", "{missing}", "--to", "bgen"],
    ),
    convert_export(
        "`--to pgen`",
        "--to pgen",
        &["--from", "roar", "--input", "{missing}", "--to", "pgen"],
    ),
    convert_export(
        "`--to tsv`",
        "--to tsv",
        &["--from", "roar", "--input", "{missing}", "--to", "tsv"],
    ),
    WriteModeRow {
        command: &["wgr"],
        case: "",
        scope: "per-(sample set, chromosome, phenotype) LOCO partitions",
        support: ALL_MODES,
        unit: "`(sample_set_id, chrom, phenotype_id)` partition; `error-if-exists` refuses \
               any partition of a planned sample set, and a skip run whose partitions all exist \
               computes nothing",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &[
            "--genetic-data",
            "{missing}",
            "--phenotype-data",
            "{missing}",
            "--covariate-data",
            "{missing}",
            "--phenotypes",
            "p1",
        ],
    },
    WriteModeRow {
        command: &["pca"],
        case: "",
        scope: "per-sample-set PCA tables",
        support: ALL_MODES,
        unit: "per-sample-set table",
        refusal_point: RefusalPoint::AsReached,
        skip_avoids_compute: false,
        argv: &["--genetic-data", "{missing}"],
    },
    WriteModeRow {
        command: &["pca-project"],
        case: "",
        scope: "per-sample-set projection tables",
        support: ALL_MODES,
        unit: "per-sample-set table",
        refusal_point: RefusalPoint::AsReached,
        skip_avoids_compute: false,
        argv: &["--genetic-data", "{missing}", "--loadings", "{missing}"],
    },
    WriteModeRow {
        command: &["grm"],
        case: "`--output-formats parquet` (screen-refine without `--grm-part`)",
        scope: "--output-formats parquet",
        support: ALL_MODES,
        unit: "`grm/sample_set_id=<id>/`",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &["--genetic-data", "{missing}", "--output-formats", "parquet"],
    },
    grm_flat(
        "`--output-formats saige-mtx`",
        "--output-formats saige-mtx",
        "`<id>.sparseGRM.mtx` and `.sampleIDs.txt`",
        &[
            "--genetic-data",
            "{missing}",
            "--output-formats",
            "saige-mtx",
        ],
    ),
    grm_flat(
        "`--output-formats gcta-sp` (without a dense `--grm-part`)",
        "--output-formats gcta-sp",
        "`<id>.grm.sp` and `.grm.id`",
        &["--genetic-data", "{missing}", "--output-formats", "gcta-sp"],
    ),
    grm_flat(
        "`--output-formats gcta-bin` (without a dense `--grm-part`)",
        "--output-formats gcta-bin",
        "`<id>.grm.bin`, `.grm.N.bin` and `.grm.id`",
        &[
            "--genetic-data",
            "{missing}",
            "--compute-mode",
            "dense",
            "--output-formats",
            "gcta-bin",
        ],
    ),
    WriteModeRow {
        command: &["grm"],
        case: "parquet with a flat format",
        scope: "--output-formats saige-mtx",
        support: NO_SKIP,
        unit: "each requested format's files",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &[
            "--genetic-data",
            "{missing}",
            "--output-formats",
            "parquet,saige-mtx",
        ],
    },
    WriteModeRow {
        command: &["grm"],
        case: "tiled parquet part (parquet only, with a cutoff: dense, or screen-refine \
               with `--grm-part`)",
        scope: "a tiled parquet GRM part",
        support: ALL_MODES,
        unit: "`grm_part=<P>/`, skipped only with `_part_complete.json`",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: true,
        argv: &["--genetic-data", "{missing}", "--grm-part", "1/2"],
    },
    WriteModeRow {
        command: &["grm"],
        case: "GCTA scatter part (dense `--grm-part` with `gcta-sp` or `gcta-bin`)",
        scope: "a GCTA scatter part",
        support: ALL_MODES,
        unit: "`<id>.part_<K>_<P>.grm.*`, skipped only when complete",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: true,
        argv: &[
            "--genetic-data",
            "{missing}",
            "--compute-mode",
            "dense",
            "--grm-part",
            "1/2",
            "--output-formats",
            "gcta-sp",
        ],
    },
    WriteModeRow {
        command: &["grm-gather"],
        case: "",
        scope: "a gathered GRM fileset",
        support: NO_SKIP,
        unit: "the gathered files of each requested format",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &["--grm-input", "{missing}", "--genetic-data", "{missing}"],
    },
    WriteModeRow {
        command: &["king"],
        case: "",
        scope: "KING output tables",
        support: ALL_MODES,
        unit: "per-sample-set table",
        refusal_point: RefusalPoint::AsReached,
        skip_avoids_compute: false,
        argv: &["--genetic-data", "{missing}"],
    },
    WriteModeRow {
        command: &["variant-qc"],
        case: "",
        scope: "per-(sample set, chromosome) partitions",
        support: ALL_MODES,
        unit: "`(sample_set_id, chrom)` partition",
        refusal_point: RefusalPoint::AsReached,
        skip_avoids_compute: false,
        argv: &["--genetic-data", "{missing}"],
    },
    WriteModeRow {
        command: &["sample-qc"],
        case: "",
        scope: "per-sample-set partitions",
        support: ALL_MODES,
        unit: "`sample_set_id` partition",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: true,
        argv: &["--genetic-data", "{missing}"],
    },
    WriteModeRow {
        command: &["variant-filter"],
        case: "",
        scope: "per-chromosome ROAR parts",
        support: ALL_MODES,
        unit: ROAR_PARTS_UNIT,
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &["--input", "{missing}"],
    },
    WriteModeRow {
        command: &["experimental", "sample"],
        case: "",
        scope: "per-chromosome ROAR parts",
        support: ALL_MODES,
        unit: ROAR_PARTS_UNIT,
        refusal_point: RefusalPoint::BeforeFirstWrite,
        skip_avoids_compute: false,
        argv: &["--input", "{missing}", "--count", "1"],
    },
    WriteModeRow {
        command: &["experimental", "burden"],
        case: "",
        scope: "a burden dataset",
        support: NO_SKIP,
        unit: "the whole dataset",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &["--input", "{missing}", "--burdens", "{missing}"],
    },
    WriteModeRow {
        command: &["ld-prune"],
        case: "",
        scope: "per-sample-set prune partitions",
        support: ALL_MODES,
        unit: "`(sample_set_id, chrom)` partition",
        refusal_point: RefusalPoint::AsReached,
        skip_avoids_compute: true,
        argv: &["--genetic-data", "{missing}"],
    },
    WriteModeRow {
        command: &["ld-clump"],
        case: "",
        scope: "per-(sample set, phenotype) clump units",
        support: ALL_MODES,
        unit: "`(sample_set_id, phenotype_id)` unit",
        refusal_point: RefusalPoint::AsReached,
        skip_avoids_compute: false,
        argv: &["--genetic-data", "{missing}", "--gwas-results", "{missing}"],
    },
    WriteModeRow {
        command: &["ld"],
        case: "single-file output",
        scope: "single-file output",
        support: NO_SKIP,
        unit: "the output file",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &["--genetic-data", "{missing}", "--all-by-all"],
    },
    WriteModeRow {
        command: &["ld"],
        case: "`--partition-shard-rows`",
        scope: "sharded output (--partition-shard-rows)",
        support: ALL_MODES,
        unit: "`chrom=` directory",
        refusal_point: RefusalPoint::AsReached,
        skip_avoids_compute: true,
        argv: &[
            "--genetic-data",
            "{missing}",
            "--all-by-all",
            "--partition-shard-rows",
            "1000",
        ],
    },
    WriteModeRow {
        command: &["pheno-assoc"],
        case: "",
        scope: "per-(predictor, response) partitions",
        support: ALL_MODES,
        unit: "`(sample_set_id, response_id)` partition under `append-skip-existing`; the \
               output root otherwise",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: true,
        argv: &[
            "--predictor-data",
            "{missing}",
            "--response-data",
            "{missing}",
        ],
    },
    WriteModeRow {
        command: &["experimental", "mr"],
        case: "",
        scope: "the pairwise MR tables",
        support: NO_SKIP,
        unit: "the pairwise tables' outcome partitions",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &["--gwas-results", "{missing}"],
    },
    WriteModeRow {
        command: &["experimental", "finemap-susiex"],
        case: "",
        scope: "the fine-mapping tables",
        support: NO_SKIP,
        unit: "the four tables' phenotype partition",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &[
            "--gwas-output",
            "{missing}",
            "--phenotype",
            "p",
            "--genetic-data",
            "{missing}",
            "--region",
            "1:1-2",
        ],
    },
    WriteModeRow {
        command: &["experimental", "multicombo"],
        case: "",
        scope: "a multicombo dataset",
        support: NO_SKIP,
        unit: "the whole dataset and its manifest",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &["--input", "{missing}", "--combos", "{missing}"],
    },
    WriteModeRow {
        command: &["experimental", "gwas-filter"],
        case: "",
        scope: "filtered result partitions",
        support: ALL_MODES,
        unit: "`--partition-by` directory",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &["--gwas-results", "{missing}", "--p-threshold", "1e-5"],
    },
    WriteModeRow {
        command: &["experimental", "hail-filter"],
        case: "",
        scope: "filtered result partitions",
        support: ALL_MODES,
        unit: "`--partition-by` directory",
        refusal_point: RefusalPoint::BeforeCompute,
        skip_avoids_compute: false,
        argv: &["--hail-tables", "{missing}", "--p-threshold", "1e-5"],
    },
];

/// Check [`WRITE_MODE_MATRIX`] against the clap model and the argument values
/// that each need their own row.
pub(crate) fn validate(model: &RendererModel, cases: &CaseValues) -> Result<()> {
    validate_rows(model, cases, WRITE_MODE_MATRIX)
}

/// Bails when a `--write-mode` command has no row, a row names a command
/// without `--write-mode`, a command's rows do not cover its cases one row
/// each, or a row that refuses skip claims skip avoids compute.
fn validate_rows(model: &RendererModel, cases: &CaseValues, rows: &[WriteModeRow]) -> Result<()> {
    let surfaces = write_mode_surfaces(model)?;
    for row in rows {
        let command = row.command.join(" ");
        if !surfaces.contains(&command) {
            bail!("WRITE_MODE_MATRIX names `{command}`, which has no --write-mode in args.rs");
        }
        if row.skip_avoids_compute && !row.support.append_skip_existing {
            bail!(
                "WRITE_MODE_MATRIX `{command}` case `{}` refuses append-skip-existing but \
                 claims skip avoids compute",
                row.case
            );
        }
    }
    let covered: BTreeSet<String> = rows.iter().map(|row| row.command.join(" ")).collect();
    let missing: Vec<&str> = surfaces.difference(&covered).map(String::as_str).collect();
    if !missing.is_empty() {
        bail!(
            "--write-mode surfaces without a WRITE_MODE_MATRIX row: {}",
            missing.join(", ")
        );
    }
    validate_cases(rows, &cases.required())
}

/// A command listed in `required` has one row per case; every other command
/// has one row with an empty case.
fn validate_cases(rows: &[WriteModeRow], required: &BTreeMap<&str, Vec<String>>) -> Result<()> {
    let mut by_command: BTreeMap<String, Vec<String>> = BTreeMap::new();
    for row in rows {
        by_command
            .entry(row.command.join(" "))
            .or_default()
            .push(case_key(row.case));
    }
    for (command, mut keys) in by_command {
        let expected = required
            .get(command.as_str())
            .cloned()
            .unwrap_or_else(|| vec![String::new()]);
        for case in &expected {
            let Some(index) = keys.iter().position(|key| key == case) else {
                bail!("WRITE_MODE_MATRIX `{command}` has no row for case `{case}`");
            };
            keys.swap_remove(index);
        }
        if let Some(extra) = keys.first() {
            bail!("WRITE_MODE_MATRIX `{command}` has a repeated or unknown case `{extra}`");
        }
    }
    Ok(())
}

/// The part of a case label that names it: backticks dropped, and any
/// parenthesised qualifier after it.
fn case_key(case: &str) -> String {
    let plain = case.replace('`', "");
    match plain.split_once(" (") {
        Some((key, _)) => key.to_string(),
        None => plain,
    }
}

/// Argument values that each need a row of their command, read from the
/// sources that declare them.
pub(crate) struct CaseValues {
    convert_from: Vec<String>,
    convert_to: Vec<String>,
    grm_formats: Vec<String>,
}

impl CaseValues {
    /// `args_source` declares the `InputFormat` and `OutputFormat` clap value
    /// enums. `grm_entities_source` declares `GrmOutputFormat`, whose
    /// kebab-case variants are the `--output-formats` values.
    pub(crate) fn parse(args_source: &str, grm_entities_source: &str) -> Result<Self> {
        let enums = parse_value_enums(&syn::parse_file(args_source).context("parse args.rs")?);
        let values = |name: &str| {
            enums
                .get(name)
                .cloned()
                .with_context(|| format!("args.rs declares no value enum {name}"))
        };
        // `--to roar` is ingest, which the `--from` rows cover.
        let convert_to = values("OutputFormat")?
            .into_iter()
            .filter(|value| value != "roar")
            .collect();
        let grm_formats = enum_variants(grm_entities_source, "GrmOutputFormat")?
            .iter()
            .map(|variant| kebab_case_ident(variant))
            .collect();
        Ok(Self {
            convert_from: values("InputFormat")?,
            convert_to,
            grm_formats,
        })
    }

    fn required(&self) -> BTreeMap<&'static str, Vec<String>> {
        let flags = |flag: &str, values: &[String]| -> Vec<String> {
            values
                .iter()
                .map(|value| format!("{flag} {value}"))
                .collect()
        };
        let mut convert = flags("--from", &self.convert_from);
        convert.extend(flags("--to", &self.convert_to));
        convert.push("--concat-samples".to_string());
        let mut grm = flags("--output-formats", &self.grm_formats);
        grm.extend(
            [
                "parquet with a flat format",
                "tiled parquet part",
                "GCTA scatter part",
            ]
            .map(String::from),
        );
        let ld = ["single-file output", "--partition-shard-rows"].map(String::from);
        BTreeMap::from([("convert", convert), ("grm", grm), ("ld", ld.to_vec())])
    }
}

fn enum_variants(source: &str, name: &str) -> Result<Vec<String>> {
    let file = syn::parse_file(source).with_context(|| format!("parse the source of {name}"))?;
    file.items
        .iter()
        .find_map(|item| match item {
            Item::Enum(declared) if declared.ident == name => Some(
                declared
                    .variants
                    .iter()
                    .map(|variant| variant.ident.to_string())
                    .collect(),
            ),
            _ => None,
        })
        .with_context(|| format!("no enum {name} in its source"))
}

/// Every clap command whose args struct declares `write_mode`, directly or
/// through `#[command(flatten)]`, as its space-joined tokens.
fn write_mode_surfaces(model: &RendererModel) -> Result<BTreeSet<String>> {
    let mut surfaces = BTreeSet::new();
    for args in model.structs.keys() {
        if !declares_write_mode(model, args) {
            continue;
        }
        for command in model
            .commands
            .iter()
            .filter(|c| c.args.as_deref() == Some(args))
        {
            surfaces.insert(command.command.clone());
        }
        for (enum_name, commands) in &model.nested_commands {
            for command in commands.iter().filter(|c| c.args.as_deref() == Some(args)) {
                let parent = nested_parent_command(model, enum_name)?;
                surfaces.insert(format!("{} {}", parent.command, command.command));
            }
        }
    }
    Ok(surfaces)
}

fn declares_write_mode(model: &RendererModel, args: &str) -> bool {
    model.structs.get(args).is_some_and(|declared| {
        declared.fields.iter().any(|field| {
            if field.flatten {
                declares_write_mode(model, &field.ty.replace(' ', ""))
            } else {
                field.name == "write_mode"
            }
        })
    })
}

/// `existing` with the section between [`DOC_BEGIN`] and [`DOC_END`]
/// rendered from [`WRITE_MODE_MATRIX`].
pub(crate) fn render_doc_section(existing: &str) -> Result<String> {
    let start = existing
        .find(DOC_BEGIN)
        .with_context(|| format!("configuration.md is missing `{DOC_BEGIN}`"))?;
    let end = existing[start..]
        .find(DOC_END)
        .map(|offset| start + offset)
        .with_context(|| {
            format!("configuration.md is missing `{DOC_END}` after the begin marker")
        })?;
    Ok(format!(
        "{}{DOC_BEGIN}\n{}{}",
        &existing[..start],
        doc_table(WRITE_MODE_MATRIX),
        &existing[end..]
    ))
}

fn doc_table(rows: &[WriteModeRow]) -> String {
    let mut table = String::from(
        "<!-- Rendered from WRITE_MODE_MATRIX in xtask/src/write_mode_matrix.rs by \
         `cargo xtask codegen`; edit it there. -->\n\n\
         | Command | Case | Unit | `overwrite` | `append-skip-existing` | Existing output refused | \
         Skip avoids compute |\n\
         | --- | --- | --- | --- | --- | --- | --- |\n",
    );
    for row in rows {
        let skip_avoids_compute = match (row.support.append_skip_existing, row.skip_avoids_compute)
        {
            (false, _) => "—",
            (true, true) => "yes",
            (true, false) => "no",
        };
        table.push_str(&format!(
            "| `{}` | {} | {} | {} | {} | {} | {} |\n",
            row.command.join(" "),
            row.case,
            row.unit,
            admitted(row.support.overwrite),
            admitted(row.support.append_skip_existing),
            row.refusal_point.label(),
            skip_avoids_compute,
        ));
    }
    table
}

fn admitted(supported: bool) -> &'static str {
    if supported { "yes" } else { "refused" }
}

/// The JSON fixture: one row object per line, in matrix order.
pub(crate) fn render_fixture() -> String {
    let rows: Vec<String> = WRITE_MODE_MATRIX.iter().map(fixture_row).collect();
    format!(
        "{{\n  \"_generated\": \"by cargo xtask codegen from WRITE_MODE_MATRIX in \
         xtask/src/write_mode_matrix.rs; do not edit\",\n  \"rows\": [\n    {}\n  ]\n}}\n",
        rows.join(",\n    ")
    )
}

fn fixture_row(row: &WriteModeRow) -> String {
    format!(
        "{{\"command\": {}, \"case\": {}, \"scope\": {}, \"overwrite\": {}, \
         \"append_skip_existing\": {}, \"unit\": {}, \"refusal_point\": {}, \
         \"skip_avoids_compute\": {}, \"argv\": {}}}",
        json_strings(row.command),
        json_string(row.case),
        json_string(row.scope),
        row.support.overwrite,
        row.support.append_skip_existing,
        json_string(row.unit),
        json_string(row.refusal_point.label()),
        row.skip_avoids_compute,
        json_strings(row.argv),
    )
}

fn json_strings(values: &[&str]) -> String {
    let items: Vec<String> = values.iter().map(|value| json_string(value)).collect();
    format!("[{}]", items.join(", "))
}

fn json_string(value: &str) -> String {
    let mut quoted = String::with_capacity(value.len() + 2);
    quoted.push('"');
    for character in value.chars() {
        match character {
            '"' => quoted.push_str("\\\""),
            '\\' => quoted.push_str("\\\\"),
            character if character.is_control() => {
                quoted.push_str(&format!("\\u{:04x}", character as u32))
            }
            character => quoted.push(character),
        }
    }
    quoted.push('"');
    quoted
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::parse_renderer_model;

    fn workspace_source(path: &str) -> String {
        let root = std::path::PathBuf::from(env!("CARGO_MANIFEST_DIR"));
        std::fs::read_to_string(root.parent().unwrap().join(path)).unwrap()
    }

    fn workspace_model() -> RendererModel {
        parse_renderer_model(&workspace_source("crates/empiroar/src/cli/args.rs")).unwrap()
    }

    fn workspace_cases() -> CaseValues {
        CaseValues::parse(
            &workspace_source("crates/empiroar/src/cli/args.rs"),
            &workspace_source("crates/empiroar-genetic-utils/src/grm/entities.rs"),
        )
        .unwrap()
    }

    /// No argument values, for the synthetic clap model, whose commands each
    /// have one case.
    fn no_cases() -> CaseValues {
        CaseValues {
            convert_from: Vec::new(),
            convert_to: Vec::new(),
            grm_formats: Vec::new(),
        }
    }

    /// The real rows less every row of `command` whose case key is `case`.
    fn without(command: &str, case: &str) -> Vec<WriteModeRow> {
        let rows: Vec<WriteModeRow> = WRITE_MODE_MATRIX
            .iter()
            .filter(|row| !(row.command.join(" ") == command && case_key(row.case) == case))
            .copied()
            .collect();
        assert_eq!(rows.len() + 1, WRITE_MODE_MATRIX.len(), "{command} {case}");
        rows
    }

    fn row(command: &'static [&'static str]) -> WriteModeRow {
        WriteModeRow {
            command,
            case: "",
            scope: "",
            support: ALL_MODES,
            unit: "",
            refusal_point: RefusalPoint::BeforeCompute,
            skip_avoids_compute: false,
            argv: &[],
        }
    }

    /// `Flat` takes `write_mode` only through `#[command(flatten)]`, as
    /// `gwas-conditional` takes it through `GwasArgs`.
    const SYNTHETIC_ARGS: &str = r#"
        pub enum Commands { Top(TopArgs), Flat(FlatArgs), Plain(PlainArgs), Group(GroupArgs) }
        pub struct TopArgs { #[arg(long = "write-mode")] pub write_mode: WriteMode }
        pub struct FlatArgs { #[command(flatten)] pub top: TopArgs }
        pub struct PlainArgs { #[arg(long = "value")] pub value: String }
        pub struct GroupArgs { #[command(subcommand)] pub command: GroupCommands }
        pub enum GroupCommands { Leaf(TopArgs) }
    "#;

    #[test]
    fn the_matrix_covers_every_write_mode_surface_in_args_rs() {
        validate(&workspace_model(), &workspace_cases()).unwrap();
    }

    #[test]
    fn roar_is_not_an_export_case() {
        assert!(!workspace_cases().convert_to.contains(&"roar".to_string()));
    }

    #[test]
    fn deleting_a_case_row_fails() {
        for (command, case) in [
            ("convert", "--from bgen"),
            ("convert", "--to tsv"),
            ("convert", "--concat-samples"),
            ("grm", "--output-formats gcta-bin"),
            ("grm", "tiled parquet part"),
            ("ld", "--partition-shard-rows"),
        ] {
            let error = validate_rows(
                &workspace_model(),
                &workspace_cases(),
                &without(command, case),
            )
            .unwrap_err()
            .to_string();
            assert_eq!(
                error,
                format!("WRITE_MODE_MATRIX `{command}` has no row for case `{case}`")
            );
        }
    }

    #[test]
    fn a_new_argument_value_without_a_row_fails() {
        let mut cases = workspace_cases();
        cases.convert_from.push("zarr".to_string());
        let error = validate_rows(&workspace_model(), &cases, WRITE_MODE_MATRIX)
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "WRITE_MODE_MATRIX `convert` has no row for case `--from zarr`"
        );
    }

    #[test]
    fn a_second_row_for_a_one_case_command_fails() {
        let model = parse_renderer_model(SYNTHETIC_ARGS).unwrap();
        let extra = WriteModeRow {
            case: "another case",
            ..row(&["top"])
        };
        let rows = [
            row(&["top"]),
            extra,
            row(&["flat"]),
            row(&["group", "leaf"]),
        ];
        let error = validate_rows(&model, &no_cases(), &rows)
            .unwrap_err()
            .to_string();
        assert_eq!(
            error,
            "WRITE_MODE_MATRIX `top` has a repeated or unknown case `another case`"
        );
    }

    #[test]
    fn a_case_key_drops_backticks_and_the_qualifier() {
        assert_eq!(case_key("`--from plink`"), "--from plink");
        assert_eq!(
            case_key("`--output-formats gcta-sp` (without a dense `--grm-part`)"),
            "--output-formats gcta-sp"
        );
        assert_eq!(case_key(""), "");
    }

    #[test]
    fn surfaces_include_flattened_and_nested_write_mode_commands() {
        let model = parse_renderer_model(SYNTHETIC_ARGS).unwrap();
        let surfaces: Vec<String> = write_mode_surfaces(&model).unwrap().into_iter().collect();
        assert_eq!(surfaces, ["flat", "group leaf", "top"]);
    }

    #[test]
    fn a_write_mode_command_without_a_row_fails() {
        let model = parse_renderer_model(SYNTHETIC_ARGS).unwrap();
        let error = validate_rows(
            &model,
            &no_cases(),
            &[row(&["top"]), row(&["group", "leaf"])],
        )
        .unwrap_err()
        .to_string();
        assert_eq!(
            error,
            "--write-mode surfaces without a WRITE_MODE_MATRIX row: flat"
        );
    }

    #[test]
    fn deleting_a_real_row_fails() {
        let error = validate_rows(
            &workspace_model(),
            &workspace_cases(),
            &without("grm-gather", ""),
        )
        .unwrap_err()
        .to_string();
        assert_eq!(
            error,
            "--write-mode surfaces without a WRITE_MODE_MATRIX row: grm-gather"
        );
    }

    #[test]
    fn a_row_for_a_command_without_write_mode_fails() {
        let model = parse_renderer_model(SYNTHETIC_ARGS).unwrap();
        let rows = [
            row(&["top"]),
            row(&["flat"]),
            row(&["group", "leaf"]),
            row(&["plain"]),
        ];
        let error = validate_rows(&model, &no_cases(), &rows)
            .unwrap_err()
            .to_string();
        assert!(
            error.contains("`plain`, which has no --write-mode"),
            "{error}"
        );
    }

    #[test]
    fn a_row_that_refuses_skip_cannot_claim_skip_avoids_compute() {
        let model = parse_renderer_model(SYNTHETIC_ARGS).unwrap();
        let refusing = WriteModeRow {
            support: NO_SKIP,
            skip_avoids_compute: true,
            ..row(&["top"])
        };
        let error = validate_rows(
            &model,
            &no_cases(),
            &[refusing, row(&["flat"]), row(&["group", "leaf"])],
        )
        .unwrap_err()
        .to_string();
        assert!(error.contains("claims skip avoids compute"), "{error}");
    }

    #[test]
    fn the_doc_section_is_replaced_between_the_markers_only() {
        let existing = format!("before\n{DOC_BEGIN}\nstale\n{DOC_END}\nafter\n");
        let rendered = render_doc_section(&existing).unwrap();
        assert!(rendered.starts_with(&format!("before\n{DOC_BEGIN}\n<!-- Rendered")));
        assert!(rendered.ends_with(&format!("|\n{DOC_END}\nafter\n")));
        assert!(!rendered.contains("stale"));
        assert_eq!(render_doc_section(&rendered).unwrap(), rendered);
    }

    #[test]
    fn a_doc_without_the_markers_fails() {
        let error = render_doc_section("no markers\n").unwrap_err().to_string();
        assert!(error.contains(DOC_BEGIN), "{error}");
    }

    #[test]
    fn a_fixture_row_escapes_and_lists_every_field() {
        let rendered = fixture_row(&WriteModeRow {
            case: "say \"hi\"",
            argv: &["--input", "{missing}"],
            ..row(&["experimental", "mr"])
        });
        assert_eq!(
            rendered,
            "{\"command\": [\"experimental\", \"mr\"], \"case\": \"say \\\"hi\\\"\", \
             \"scope\": \"\", \"overwrite\": true, \"append_skip_existing\": true, \"unit\": \"\", \
             \"refusal_point\": \"before compute\", \"skip_avoids_compute\": false, \
             \"argv\": [\"--input\", \"{missing}\"]}"
        );
    }
}
