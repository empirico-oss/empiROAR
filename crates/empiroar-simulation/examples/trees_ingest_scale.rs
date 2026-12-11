//! What a `--from trees` ingest actually costs, at a cohort size worth measuring.
//!
//! The direction exists for a biobank-shaped cohort — ~500k diploids by ~100M
//! variants, authored one chromosome at a time — and until this example there was
//! no measurement of it at any size. Every fixture in the workspace is three to
//! twenty-four individuals, and the only quantitative statement about biobank
//! scale was the arithmetic in [`empiroar_trees::decode::budget`], whose per-row
//! and per-reader constants had never been compared against a run. Printing the
//! **modelled** peak beside the **measured** one is the single thing this example
//! is for; everything else it reports is context for that comparison.
//!
//! # What is measured
//!
//! The shipped path. The fixture is generated and dumped to a real `.trees` file,
//! then [`run_trees_ingest`] is called — the same entry point
//! `convert --from trees` reaches — so the plan, the isolation scan, the pooled
//! cursors, the reference-free decorator stack, the per-chromosome fan-out and the
//! CAS metadata commit are all the production ones. Nothing here reimplements a
//! step in order to time it.
//!
//! Generation is timed and reported but is **not** part of the ingest figures: it
//! builds tskit tables, which is authoring rather than reading. The handle is
//! dropped before the ingest starts so the tables are not resident while the read
//! path is being profiled — see the caveat in `README.md`, since an allocator that
//! does not return freed pages can still leave them in the high-water mark.
//!
//! # No msprime
//!
//! msprime is GPLv3 and is deliberately absent from the workspace lock and from
//! every dependency group, so a benchmark that needed it would be one nobody could
//! run. The cohort comes from [`fixtures::scaled_diploid_cohort`], which builds the
//! tables directly and documents the allele-frequency spectrum it draws — the
//! property that decides whether a rows/second figure means anything, since a
//! generator putting every mutation on a leaf would benchmark the cheapest row the
//! format has.
//!
//! # Release is required
//!
//! The workspace rule against `--release` is about the build and test loop, where
//! it buys nothing but link time. It does not apply here: the carrier walk, the
//! roaring set operations and the parquet encode are all the kind of code a debug
//! build slows by an order of magnitude and not uniformly, so a debug number would
//! be neither usable as a throughput figure nor comparable between two shapes. Run
//! it as
//!
//! ```text
//! cargo run --release -p empiroar-simulation --example trees_ingest_scale -- \
//!     --individuals 10000 --sites 200000 --trees 512 --output-dir /tmp/scale
//! ```
//!
//! `--help` lists every knob. Measured numbers, the machine they came from, and an
//! extrapolation to 500k x 100M are recorded in `README.md` beside this file.

use std::error::Error;
use std::fs;
use std::path::{Path, PathBuf};
use std::time::Instant;

use clap::Parser;
use serde_json::json;

use empiroar_convert::optimize_layout::LayoutOptimization;
use empiroar_convert::run::{ConvertConfig, ConvertInputFormat, ConvertOutputFormat};
use empiroar_convert::trees_ingest::{run_trees_ingest, TreesIngestOutcome, TreesIngestSettings};
use empiroar_genotype_io::parquet_utils::read_existing_metadata;
use empiroar_simulation::fixtures::{self, ScaledCohort};
use empiroar_storage::{StorageWorkers, WriteMode};
use empiroar_trees::decode::budget::{BatchBudget, RowCostModel, TreeSeqFootprint};
use empiroar_trees::plan::ChromLayout;
use empiroar_trees::StepTimings;

/// Accept this process's selected `runtime.storage_workers` policy.
///
/// The example is its own composition root — nothing above `main` resolves
/// settings for it — so it resolves exactly the way the facade entry points
/// do, through the same public stages of the pure settings crate: capture the
/// environment, select the settings file, load it, resolve. The count the
/// ingest's remote output would consume is therefore the *selected* one
/// (explicit/env/YAML/derived) with its safe source, never a count this
/// example invents. Acceptance constructs no runtime; a local output — this
/// benchmark's only supported shape — never consults the policy at all.
fn accept_selected_storage_policy() -> Result<StorageWorkers, Box<dyn Error>> {
    let env = empiroar_settings::EnvMap::from_iter(
        std::env::vars_os()
            .filter_map(|(key, value)| Some((key.into_string().ok()?, value.into_string().ok()?))),
    );
    let selected_path =
        empiroar_settings::select_settings_file(env.get("EMPIROAR_SETTINGS_FILE"), &env)?;
    let document = empiroar_settings::load_selected_document(selected_path.as_deref())?;
    // A document is present exactly when a path was selected, so pairing
    // them is total — the same invariant the facade resolver states.
    let selected = document
        .as_ref()
        .zip(selected_path.as_deref())
        .map(|(doc, path)| empiroar_settings::SelectedDocument::from_file(path, doc));
    let snapshot = empiroar_settings::resolve_settings(empiroar_settings::ResolveInputs {
        env: &env,
        selected,
        explicit: empiroar_settings::ExplicitSettings::new(),
        quiet: false,
    })?;
    let workers = StorageWorkers::from_settings(&snapshot.runtime.storage_workers);
    empiroar_storage::configure_storage_policy(&workers)?;
    Ok(workers)
}

/// How often the resource profiler samples, in seconds.
///
/// The session floors this at 100 ms, so it is the floor. Peak RSS is a sampled
/// maximum rather than a watermark the kernel keeps for us, which means a run
/// shorter than a few seconds reports a peak from a handful of observations and
/// may miss a transient one entirely. That is a reason to run the larger shapes,
/// not a reason to sample faster: the sampler walks the process table and at a
/// shorter interval it starts to appear in its own measurement.
const PROFILE_INTERVAL_SECONDS: f64 = 0.1;

/// Bytes per GiB, for putting the modelled peak in the units the profiler reports.
const BYTES_PER_GIB: f64 = (1u64 << 30) as f64;

#[derive(Parser, Debug, Clone)]
#[command(
    name = "trees_ingest_scale",
    about = "Measure a --from trees ingest and compare its peak memory against the decode \
             budget's model"
)]
struct Args {
    /// Diploid individuals, which is the genotype column count.
    #[arg(long, default_value_t = 1_000)]
    individuals: usize,

    /// Sites, each biallelic, so this is also the planned row count.
    #[arg(long, default_value_t = 20_000)]
    sites: usize,

    /// Trees, which is one more than the number of recombination breakpoints.
    /// Every breakpoint re-pairs the leaves, so this is what makes the decode do
    /// per-tree work rather than reuse one cached answer.
    #[arg(long, default_value_t = 64)]
    trees: usize,

    /// Seed for the leaf permutations and the mutation-node draw. The cohort is a
    /// function of this and the three counts above, and of nothing else.
    #[arg(long, default_value_t = 0x5CA1_AB1E)]
    seed: u64,

    /// Writer threads, which is also the reader count the budget divides its
    /// ceiling by. Zero takes rayon's ambient pool width.
    #[arg(long, default_value_t = 0)]
    threads: usize,

    /// Decode memory ceiling in bytes. Omitted takes
    /// `DEFAULT_MEMORY_CEILING_BYTES` plus the readers' resident cursors, which is
    /// what a run that names no ceiling gets.
    #[arg(long)]
    memory_ceiling_bytes: Option<usize>,

    /// Where the `.trees` file and the ROAR dataset are written. Created if it
    /// does not exist; an existing dataset under it is overwritten.
    #[arg(long, default_value = "target/trees_ingest_scale")]
    output_dir: PathBuf,
}

impl Args {
    /// The thread count the run will actually use, resolved once so the budget
    /// reconstruction below divides by the same figure the write ran at.
    fn resolved_threads(&self) -> usize {
        match self.threads {
            0 => rayon::current_num_threads().max(1),
            explicit => explicit,
        }
    }

    fn cohort(&self) -> ScaledCohort {
        ScaledCohort {
            individuals: self.individuals,
            trees: self.trees,
            sites: self.sites,
            seed: self.seed,
        }
    }
}

/// The tree sequence, as it was before the handle was dropped.
///
/// Carries the [`TreeSeqFootprint`] itself rather than the table lengths it was
/// built from, because the budget the report reconstructs needs exactly that value
/// and re-deriving one from copied counts would be a second place the ingest's own
/// model could be mis-stated. The node count sizes every reader's resident cursor
/// and the edge count is both what `scan_isolation` walks one row at a time and
/// what dominates the footprint, so both are read back off it.
struct Shape {
    footprint: TreeSeqFootprint,
    sequence_length: f64,
    generate_seconds: f64,
    dump_seconds: f64,
}

fn main() -> Result<(), Box<dyn Error>> {
    let args = Args::parse();
    let threads = args.resolved_threads();
    // Accepted before anything is written so the run's remote I/O (if any
    // were asked for) consumes the selected policy; the runtime itself stays
    // lazy until a remote caller actually needs it.
    accept_selected_storage_policy()?;

    fs::create_dir_all(&args.output_dir)?;
    let trees_path = args.output_dir.join("scaled.trees");
    let dataset_path = args.output_dir.join("scaled.roar");

    let shape = generate(&args, &trees_path)?;

    let config = convert_config(&args, threads, &trees_path, &dataset_path)?;
    let started = Instant::now();
    let outcome = run_trees_ingest(&config, None)?;
    let ingest_seconds = started.elapsed().as_secs_f64();

    // Reconstructed rather than plumbed out of the ingest, from the same two
    // inputs `build_source` uses. Asserted against the row count the run actually
    // chose, so a divergence between this and the shipped construction is a panic
    // here rather than a modelled peak silently describing another budget.
    let budget = rebuild_budget(&args, threads, shape.footprint)?;
    assert_eq!(
        budget.max_rows().get(),
        outcome.rows_per_batch,
        "the reconstructed budget must be the one the ingest ran under"
    );

    let measured_peak_gib = measured_peak_gib(&dataset_path)?;
    report(
        &args,
        threads,
        &shape,
        &outcome,
        budget,
        ingest_seconds,
        measured_peak_gib,
    );
    Ok(())
}

/// Build the cohort and write it out as a real `.trees` file.
///
/// A file rather than the in-process handle because `TreeSeqHandle::load` and the
/// `load_trees` step are part of what the ingest is being measured on, and a
/// handle passed in directly would skip both.
fn generate(args: &Args, trees_path: &Path) -> Result<Shape, Box<dyn Error>> {
    let started = Instant::now();
    let handle = fixtures::scaled_diploid_cohort(args.cohort())?;
    let generate_seconds = started.elapsed().as_secs_f64();

    let footprint = TreeSeqFootprint::of(&handle);
    let sequence_length = handle.sequence_length();

    let started = Instant::now();
    fixtures::dump(&handle, trees_path)?;
    let dump_seconds = started.elapsed().as_secs_f64();

    // Before the ingest, not after the run. The tables are the generator's and
    // holding them through the read would put authoring memory into the figure the
    // budget is being checked against.
    drop(handle);

    Ok(Shape {
        footprint,
        sequence_length,
        generate_seconds,
        dump_seconds,
    })
}

/// The convert run this example measures.
///
/// Every field is named rather than defaulted, for the same reason
/// `TreesToRoarConfig::convert_config` names them: a flag convert adds later
/// should be a compile error here rather than a behaviour this benchmark silently
/// starts measuring. Two values differ from what `trees_to_roar` would send, and
/// both are the point of the example — the resource profile is **on**, because its
/// summary is the measured peak, and `--reference` is off, because a synthetic
/// reference would put a FASTA mmap and the aligner into a figure that is supposed
/// to be the reader's.
///
/// The convert projection carries no storage budget: a remote output would
/// consume the policy this process accepted at startup, and the default run
/// writes locally and never consults the owner at all.
fn convert_config(
    args: &Args,
    threads: usize,
    trees_path: &Path,
    dataset_path: &Path,
) -> Result<ConvertConfig, Box<dyn Error>> {
    Ok(ConvertConfig {
        input_path: None,
        concat_samples: Vec::new(),
        concat_outer: false,
        bed_path: None,
        bim_path: None,
        fam_path: None,
        bed_glob: None,
        from: ConvertInputFormat::Trees,
        to: ConvertOutputFormat::Roar,
        output_path: utf8(dataset_path)?.to_owned(),
        chromosomes: None,
        num_threads: threads,
        // Overridden by the decode budget, which is the only width the trees
        // source accepts; named so the field does not read as a knob this run has.
        rows_per_batch: 0,
        batches_per_file: 8,
        genotype_compression: Default::default(),
        description: "empiroar-simulation trees_ingest_scale".to_owned(),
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
        // The one profiler this example starts, and it starts it by asking the
        // ingest's own lifecycle for it: `run_binary_ingest` already wraps every
        // binary-format ingest in a `ResourceProfileSession` and writes its summary
        // into `metadata.json`. A second `ResourceProfiler` around the call would
        // measure the same process twice and report whichever sampler happened to
        // catch the higher value.
        resource_profile_enabled: true,
        resource_profile_interval_seconds: PROFILE_INTERVAL_SECONDS,
        resource_profile_output_timeseries: None,
        layout_optimization: LayoutOptimization::Disabled,
        reference_path: None,
        reference_unaligned_variants: Default::default(),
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
            trees_path: Some(utf8(trees_path)?.to_owned()),
            chroms: ChromLayout::default(),
            policy: Default::default(),
            memory_ceiling_bytes: args.memory_ceiling_bytes,
            reference_report: None,
        },
    })
}

/// The budget the ingest built for itself, rebuilt from its two inputs.
///
/// Mirrors `trees_ingest::run::build_source`: the cost model is the neutral
/// coalescent mean over the cohort, the node count and the footprint are the tree
/// sequence's real ones rather than the model's defaults, and a stated ceiling takes
/// `BatchBudget::new` while an unstated one takes `with_default_ceiling`.
fn rebuild_budget(
    args: &Args,
    threads: usize,
    footprint: TreeSeqFootprint,
) -> Result<BatchBudget, Box<dyn Error>> {
    let cost =
        RowCostModel::neutral_coalescent(args.individuals).with_tree_nodes(footprint.nodes());
    match args.memory_ceiling_bytes.filter(|ceiling| *ceiling > 0) {
        Some(ceiling) => Ok(BatchBudget::new(cost, footprint, ceiling, threads)?),
        None => Ok(BatchBudget::with_default_ceiling(cost, footprint, threads)),
    }
}

/// The run's peak resident memory, read back out of the dataset it was stamped
/// into.
///
/// `None` when the session collected no sample, which a run shorter than the
/// profiler's interval can produce. Reported as absent rather than as zero: a
/// zero here would read as a measurement that contradicts the model.
fn measured_peak_gib(dataset_path: &Path) -> Result<Option<f64>, Box<dyn Error>> {
    let metadata = read_existing_metadata(utf8(dataset_path)?)?.ok_or_else(|| {
        format!(
            "the ingest reported success but wrote no metadata.json under {}",
            dataset_path.display()
        )
    })?;
    Ok(metadata
        .resource_profile
        .map(|summary| summary.mem_resident_max_gib))
}

/// One JSON line for a harness, then the same numbers laid out for a reader.
fn report(
    args: &Args,
    threads: usize,
    shape: &Shape,
    outcome: &TreesIngestOutcome,
    budget: BatchBudget,
    ingest_seconds: f64,
    measured_peak_gib: Option<f64>,
) {
    let rows = outcome.rows_written as f64;
    let rows_per_second = rows / ingest_seconds;
    let calls_per_second = rows_per_second * outcome.individuals as f64;
    let modelled_peak_gib = budget.peak_bytes() as f64 / BYTES_PER_GIB;
    // The comparison the example exists for. Above one means the model under-counts
    // the run, which is the dangerous direction: a ceiling honoured on paper and
    // exceeded in fact.
    let measured_over_modelled = measured_peak_gib.map(|measured| measured / modelled_peak_gib);

    println!(
        "{}",
        json!({
            "individuals": outcome.individuals,
            "sites": outcome.sites,
            "trees": args.trees,
            "seed": args.seed,
            "threads": threads,
            "nodes": shape.footprint.nodes(),
            "edges": shape.footprint.edges(),
            "tree_sequence_bytes": shape.footprint.bytes(),
            "sequence_length": shape.sequence_length,
            "rows_planned": outcome.rows_planned,
            "rows_written": outcome.rows_written,
            "files_written": outcome.files_written,
            "rows_per_batch": outcome.rows_per_batch,
            "budget": budget.to_string(),
            "memory_ceiling_bytes": budget.ceiling_bytes(),
            "bytes_per_row": budget.cost().bytes_per_row(),
            "resident_bytes_per_reader": budget.cost().resident_bytes_per_reader(),
            "generate_seconds": shape.generate_seconds,
            "dump_seconds": shape.dump_seconds,
            "ingest_seconds": ingest_seconds,
            "steps": step_object(&outcome.timings),
            "rows_per_second": rows_per_second,
            "genotype_calls_per_second": calls_per_second,
            "modelled_peak_gib": modelled_peak_gib,
            "measured_peak_gib": measured_peak_gib,
            "measured_over_modelled": measured_over_modelled,
        })
    );

    println!();
    println!(
        "cohort         {} diploids x {} sites, {} trees, seed {:#x}",
        outcome.individuals, outcome.sites, args.trees, args.seed
    );
    println!(
        "tree sequence  {} nodes, {} edges, {:.3} GiB resident, coordinate space [0, {})",
        shape.footprint.nodes(),
        shape.footprint.edges(),
        shape.footprint.bytes() as f64 / BYTES_PER_GIB,
        shape.sequence_length
    );
    println!(
        "generation     {:.3}s build + {:.3}s dump (authoring, not part of the ingest)",
        shape.generate_seconds, shape.dump_seconds
    );
    println!("budget         {budget}");
    println!();
    println!("{:<28} {:>12}", "step", "seconds");
    for step in outcome.timings.steps() {
        println!("{:<28} {:>12.3}", step.step, step.seconds);
    }
    println!("{:<28} {:>12.3}", "(whole ingest)", ingest_seconds);
    println!();
    println!(
        "throughput     {rows_per_second:.0} rows/s, {calls_per_second:.0} genotype calls/s over \
         {threads} thread(s)"
    );
    println!(
        "rows           {} written of {} planned, {} file(s), {} rows/batch",
        outcome.rows_written, outcome.rows_planned, outcome.files_written, outcome.rows_per_batch
    );
    match (measured_peak_gib, measured_over_modelled) {
        (Some(measured), Some(ratio)) => println!(
            "peak memory    {measured:.3} GiB measured against {modelled_peak_gib:.3} GiB \
             modelled ({ratio:.2}x)"
        ),
        _ => println!(
            "peak memory    {modelled_peak_gib:.3} GiB modelled; the profiler collected no \
             sample, so this run is too short to have measured one"
        ),
    }
}

/// The timing breakdown as a JSON object, in execution order.
///
/// Repeated names are not possible here — the per-chromosome steps are already
/// `write_chrom.<name>` — so an object is safe and is what a harness wants to
/// index into.
fn step_object(timings: &StepTimings) -> serde_json::Value {
    let mut out = serde_json::Map::new();
    for step in timings.steps() {
        out.insert(step.step.clone(), json!(step.seconds));
    }
    serde_json::Value::Object(out)
}

fn utf8(path: &Path) -> Result<&str, Box<dyn Error>> {
    path.to_str()
        .ok_or_else(|| format!("{} is not valid UTF-8", path.display()).into())
}
