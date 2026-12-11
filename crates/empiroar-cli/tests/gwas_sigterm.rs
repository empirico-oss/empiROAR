//! A Spot preemption delivers SIGTERM. Partitions a GWAS run published
//! before the signal must survive it, and an `append-skip-existing` resume
//! must then produce the rows of a clean run. With inline meta, the meta
//! partitions published beside them survive too.
//!
//! The binary runs with `EMPIROAR_GWAS_TEST_HOLD_AFTER_CHROM`, a hold behind
//! the off-by-default `test-hooks` feature that parks the scan after
//! publishing that chromosome until the run is cancelled and logs a marker.
//! The test signals once the run log shows that marker and the filesystem
//! shows each expected chr1 partition's leaf, committed (staging's journal
//! holds an `entry-<N>` naming every uncommitted publication), so the
//! signal lands at the same point on every run.
#![cfg(unix)]

use std::collections::BTreeMap;
use std::path::{Path, PathBuf};
use std::process::{Command, Stdio};
use std::time::{Duration, Instant};

use arrow::util::display::{ArrayFormatter, FormatOptions};
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

const SAMPLES: usize = 60;
const VARIANTS_PER_CHROMOSOME: usize = 8;
const HOLD_ENV: &str = "EMPIROAR_GWAS_TEST_HOLD_AFTER_CHROM";
const HELD_LOG: &str = "Holding the scan after publishing";
const TIMEOUT: Duration = Duration::from_secs(120);

fn empiroar() -> Command {
    let mut command = Command::new(env!("CARGO_BIN_EXE_empiroar"));
    command.env_clear();
    command
}

fn run_to_completion(mut command: Command, what: &str) {
    let output = command.output().expect("the empiroar binary runs");
    assert!(
        output.status.success(),
        "{what} failed ({}):\n{}",
        output.status,
        String::from_utf8_lossy(&output.stderr)
    );
}

/// A converted PLINK dataset over chromosomes 1 then 2, with quantitative
/// `phenotypes` for every sample, and optionally two sample sets of half
/// the samples each.
struct Fixture {
    root: PathBuf,
    dataset: PathBuf,
    phenotypes: PathBuf,
    sample_sets: Vec<String>,
}

impl Fixture {
    /// `chr_prefix` spells the variant ids `chr1:...` rather than `1:...`.
    fn write(root: &Path, chr_prefix: bool, phenotypes: &[&str], sample_sets: bool) -> Self {
        let plink = root.join("plink");
        std::fs::create_dir_all(&plink).unwrap();
        let prefix = if chr_prefix { "chr" } else { "" };
        let mut bim = String::new();
        for chrom in [1, 2] {
            for v in 0..VARIANTS_PER_CHROMOSOME {
                let pos = 1000 + 100 * v;
                bim.push_str(&format!(
                    "{chrom}\t{prefix}{chrom}:{pos}:A:T\t0\t{pos}\tA\tT\n"
                ));
            }
        }
        std::fs::write(plink.join("plink.bim"), bim).unwrap();
        let fam: String = (0..SAMPLES)
            .map(|i| format!("FAM1\tIND{i:03}\t0\t0\t{}\t-9\n", 1 + i % 2))
            .collect();
        std::fs::write(plink.join("plink.fam"), fam).unwrap();
        // SNP-major BED: magic, then four samples per byte. Codes 00, 10 and
        // 11 are the two homozygotes and the heterozygote; nothing is missing.
        let mut bed = vec![0x6C, 0x1B, 0x01];
        for v in 0..2 * VARIANTS_PER_CHROMOSOME {
            for chunk in (0..SAMPLES).collect::<Vec<_>>().chunks(4) {
                let byte = chunk.iter().enumerate().fold(0u8, |byte, (slot, &s)| {
                    let code = [0b00, 0b10, 0b11][(s * 3 + v * 7 + s / 5) % 3];
                    byte | (code << (2 * slot))
                });
                bed.push(byte);
            }
        }
        std::fs::write(plink.join("plink.bed"), bed).unwrap();

        let dataset = root.join("ds.roar");
        let mut convert = empiroar();
        convert
            .arg("convert")
            .arg("--bed")
            .arg(plink.join("plink.bed"))
            .arg("--bim")
            .arg(plink.join("plink.bim"))
            .arg("--fam")
            .arg(plink.join("plink.fam"))
            .arg("--output")
            .arg(&dataset);
        run_to_completion(convert, "convert");

        let phenotype_file = root.join("pheno.csv");
        let mut csv = format!("person_id,{}\n", phenotypes.join(","));
        for i in 0..SAMPLES {
            let values: Vec<String> = (0..phenotypes.len())
                .map(|p| {
                    let scale = 0.7 - 0.3 * p as f64;
                    format!("{}", (i % 3) as f64 * scale + ((i * 7) % 11) as f64 * 0.1)
                })
                .collect();
            csv.push_str(&format!("IND{i:03},{}\n", values.join(",")));
        }
        std::fs::write(&phenotype_file, csv).unwrap();

        let sample_sets = if sample_sets {
            ["pop1", "pop2"]
                .into_iter()
                .enumerate()
                .map(|(half, name)| {
                    let path = root.join(format!("{name}.txt"));
                    let ids: Vec<String> = (half * SAMPLES / 2..(half + 1) * SAMPLES / 2)
                        .map(|i| format!("IND{i:03}"))
                        .collect();
                    std::fs::write(&path, ids.join("\n")).unwrap();
                    format!("{name}={}", path.display())
                })
                .collect()
        } else {
            Vec::new()
        };
        Self {
            root: root.to_path_buf(),
            dataset,
            phenotypes: phenotype_file,
            sample_sets,
        }
    }

    fn gwas(&self, output: &Path, run_id: &str, extra: &[&str]) -> Command {
        let mut command = empiroar();
        command
            .arg("gwas")
            .arg("--genetic-data")
            .arg(&self.dataset)
            .arg("--phenotype-data")
            .arg(&self.phenotypes)
            .arg("--output")
            .arg(output)
            .arg("--working-dir")
            .arg(self.root.join(format!("work-{run_id}")))
            .args(["--run-id", run_id])
            .args(extra);
        for sample_set in &self.sample_sets {
            command.args(["--sample-set", sample_set]);
        }
        command
    }

    /// Runs `command` held after chromosome 1, sends SIGTERM once the hold
    /// marker is logged and `ready` holds, and returns the run log once the
    /// run exits. The run must fail.
    fn interrupt_after_chr1(&self, mut command: Command, ready: impl Fn() -> bool) -> String {
        let log = self.root.join("interrupted.log");
        command
            .env(HOLD_ENV, "chr1")
            .env("EMPIROAR_LOG_LEVEL", "info")
            .stdout(Stdio::null())
            .stderr(std::fs::File::create(&log).unwrap());
        let mut child = command.spawn().expect("the empiroar binary runs");
        let deadline = Instant::now() + TIMEOUT;
        loop {
            let text = std::fs::read_to_string(&log).unwrap_or_default();
            if text.contains(HELD_LOG) && ready() {
                break;
            }
            if let Some(status) = child.try_wait().unwrap() {
                panic!("the run exited ({status}) before it was ready:\n{text}");
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                panic!("the run never got ready:\n{text}");
            }
            std::thread::sleep(Duration::from_millis(20));
        }
        // SAFETY: signals the child this test spawned and has not yet reaped.
        assert_eq!(unsafe { libc::kill(child.id() as i32, libc::SIGTERM) }, 0);
        let deadline = Instant::now() + TIMEOUT;
        let status = loop {
            if let Some(status) = child.try_wait().unwrap() {
                break status;
            }
            if Instant::now() >= deadline {
                let _ = child.kill();
                panic!("the run did not exit after SIGTERM");
            }
            std::thread::sleep(Duration::from_millis(20));
        };
        let text = std::fs::read_to_string(&log).unwrap();
        assert!(!status.success(), "a cancelled run must fail:\n{text}");
        text
    }
}

/// Every result row under `root`, by partition directory, each partition's
/// rows rendered and sorted. Rendering prints every float in its shortest
/// round-trip form, so equal maps mean exactly equal values.
fn rows_by_partition(root: &Path) -> BTreeMap<PathBuf, Vec<String>> {
    let mut rows: BTreeMap<PathBuf, Vec<String>> = BTreeMap::new();
    let mut stack = vec![root.to_path_buf()];
    while let Some(dir) = stack.pop() {
        let Ok(entries) = std::fs::read_dir(&dir) else {
            continue;
        };
        for entry in entries.flatten() {
            let path = entry.path();
            if path.is_dir() && path.file_name().is_some_and(|name| name != "metadata") {
                stack.push(path);
            } else if path.extension().is_some_and(|ext| ext == "parquet") {
                let partition = dir.strip_prefix(root).unwrap().to_path_buf();
                rows.entry(partition)
                    .or_default()
                    .extend(rendered_rows(&path));
            }
        }
    }
    for partition_rows in rows.values_mut() {
        partition_rows.sort();
    }
    rows
}

fn rendered_rows(path: &Path) -> Vec<String> {
    let reader = ParquetRecordBatchReaderBuilder::try_new(std::fs::File::open(path).unwrap())
        .unwrap()
        .build()
        .unwrap();
    let options = FormatOptions::default().with_null("null");
    let mut rows = Vec::new();
    for batch in reader {
        let batch = batch.unwrap();
        let formatters: Vec<_> = batch
            .columns()
            .iter()
            .map(|column| ArrayFormatter::try_new(column.as_ref(), &options).unwrap())
            .collect();
        for row in 0..batch.num_rows() {
            let cells: Vec<String> = formatters
                .iter()
                .map(|formatter| formatter.value(row).to_string())
                .collect();
            rows.push(cells.join("|"));
        }
    }
    rows
}

/// The published chr1 leaves under the output roots `outputs`, and, of
/// those, the ones a staging journal under `working` still names as
/// uncommitted.
fn chr1_leaves(outputs: &[&Path], working: &Path) -> (Vec<PathBuf>, Vec<PathBuf>) {
    let mut leaves = Vec::new();
    let mut uncommitted_paths = Vec::new();
    let roots = outputs.iter().map(|root| (*root, true));
    for (root, collect) in roots.chain([(working, false)]) {
        let mut stack = vec![root.to_path_buf()];
        while let Some(dir) = stack.pop() {
            let Ok(entries) = std::fs::read_dir(&dir) else {
                continue;
            };
            for entry in entries.flatten() {
                let path = entry.path();
                let name = entry.file_name().to_string_lossy().into_owned();
                if collect && path.extension().is_some_and(|ext| ext == "parquet") {
                    if dir.ends_with("chrom=chr1") {
                        leaves.push(path);
                    }
                } else if !collect && name.starts_with("entry-") {
                    if let Ok(final_path) = std::fs::read_to_string(path.join("path")) {
                        uncommitted_paths.push(PathBuf::from(final_path));
                    }
                } else if path.is_dir() {
                    stack.push(path);
                }
            }
        }
    }
    let uncommitted = leaves
        .iter()
        .filter(|leaf| uncommitted_paths.contains(leaf))
        .cloned()
        .collect();
    (leaves, uncommitted)
}

/// The value of the `column=` segment of a partition directory.
fn segment(partition: &Path, column: &str) -> String {
    let prefix = format!("{column}=");
    partition
        .components()
        .find_map(|part| {
            part.as_os_str()
                .to_str()
                .and_then(|segment| segment.strip_prefix(prefix.as_str()))
                .map(str::to_string)
        })
        .unwrap_or_else(|| panic!("no {prefix} segment in {}", partition.display()))
}

fn sidecar_status(output: &Path, run_id: &str) -> String {
    let path = output
        .join("metadata")
        .join(format!("gwas_run__{run_id}.jsonl"));
    let text =
        std::fs::read_to_string(&path).unwrap_or_else(|e| panic!("read {}: {e}", path.display()));
    let last = text.lines().last().expect("a sidecar record");
    let record: serde_json::Value = serde_json::from_str(last).unwrap();
    record["status"].as_str().unwrap_or_default().to_string()
}

/// Inline meta pools the 30-sample cohorts' rows: the production MAC and
/// cell-count gates would drop every one and leave no meta row to check.
const META_GATES: [&str; 4] = ["--meta-min-mac", "0", "--meta-min-cohort-mcc", "0"];

/// Interrupts a run once `committed[i]` chr1 partitions are published and
/// committed under its `i`th output root, checks that exactly those survive
/// on chromosome `chrom`, then resumes with `append-skip-existing` and
/// compares every root to a clean run's. The roots are the GWAS output
/// and, when `committed` has a second count, the inline meta output.
/// Returns the partitions that survived under each root.
fn sigterm_then_resume(
    fixture: &Fixture,
    extra: &[&str],
    committed: &[usize],
    chrom: &str,
) -> Vec<Vec<PathBuf>> {
    let roots = |name: &str| -> Vec<PathBuf> {
        let mut roots = vec![fixture.root.join(name)];
        if committed.len() == 2 {
            roots.push(fixture.root.join(format!("{name}-meta")));
        }
        roots
    };
    let gwas = |roots: &[PathBuf], run_id: &str| {
        let mut command = fixture.gwas(&roots[0], run_id, extra);
        if let Some(meta) = roots.get(1) {
            command.arg("--meta-output-dir").arg(meta).args(META_GATES);
        }
        command
    };
    let output = roots("out");
    let working = fixture.root.join("work-cancelled");
    let log = fixture.interrupt_after_chr1(gwas(&output, "cancelled"), || {
        let outputs: Vec<&Path> = output.iter().map(PathBuf::as_path).collect();
        let (leaves, uncommitted) = chr1_leaves(&outputs, &working);
        leaves.len() == committed.iter().sum::<usize>() && uncommitted.is_empty()
    });
    assert_eq!(sidecar_status(&output[0], "cancelled"), "failed", "{log}");

    let after_signal: Vec<_> = output.iter().map(|root| rows_by_partition(root)).collect();
    for (survived, &count) in after_signal.iter().zip(committed) {
        assert_eq!(survived.len(), count, "{:?}", survived.keys());
        for (partition, rows) in survived {
            assert_eq!(
                segment(partition, "chrom"),
                chrom,
                "{}",
                partition.display()
            );
            assert_eq!(
                rows.len(),
                VARIANTS_PER_CHROMOSOME,
                "{}",
                partition.display()
            );
        }
    }

    let mut resume = gwas(&output, "resumed");
    resume.args(["--write-mode", "append-skip-existing"]);
    run_to_completion(resume, "append-skip-existing resume");
    let clean_output = roots("clean");
    run_to_completion(gwas(&clean_output, "clean"), "clean run");

    for ((root, clean_root), survived) in output.iter().zip(&clean_output).zip(&after_signal) {
        let clean = rows_by_partition(clean_root);
        assert_eq!(rows_by_partition(root), clean, "{}", root.display());
        for (partition, rows) in survived {
            assert_eq!(&clean[partition], rows, "{} changed", partition.display());
        }
    }
    after_signal
        .iter()
        .map(|survived| survived.keys().cloned().collect())
        .collect()
}

#[test]
fn sigterm_keeps_published_partitions_and_a_resume_matches_a_clean_run() {
    let temp = tempfile::tempdir().unwrap();
    let fixture = Fixture::write(temp.path(), true, &["qt"], false);
    sigterm_then_resume(&fixture, &[], &[1], "chr1");
    assert_eq!(rows_by_partition(&temp.path().join("clean")).len(), 2);
}

/// Two sample sets, two phenotypes scanned one per pass, and variant ids
/// without a `chr` prefix. The signal lands after the first pass publishes
/// chromosome 1: both sample sets' partitions of that pass's phenotype
/// survive, and the resume completes the other phenotype and chromosome 2.
#[test]
fn sigterm_in_a_batched_multi_set_run_keeps_every_partition_of_the_held_chromosome() {
    let temp = tempfile::tempdir().unwrap();
    let fixture = Fixture::write(temp.path(), false, &["qt_a", "qt_b"], true);
    let survivors =
        sigterm_then_resume(&fixture, &["--phenotype-batch-size", "1"], &[2], "chr1").remove(0);
    let sets: Vec<String> = survivors
        .iter()
        .map(|p| segment(p, "sample_set_id"))
        .collect();
    assert_eq!(sets, ["pop1", "pop2"]);
    let phenotypes: Vec<String> = survivors
        .iter()
        .map(|p| segment(p, "phenotype_id"))
        .collect();
    assert_eq!(phenotypes[0], phenotypes[1], "one pass's phenotype");
    assert_eq!(rows_by_partition(&temp.path().join("clean")).len(), 8);
}

/// With inline meta, a meta partition is published and committed once both
/// sample sets' GWAS partitions of it are. A SIGTERM after chromosome 1
/// keeps chr1's two GWAS partitions and its meta partition, each complete,
/// and an `append-skip-existing` resume completes both outputs as a clean
/// run writes them.
#[test]
fn sigterm_with_inline_meta_keeps_matching_gwas_and_meta_partitions() {
    let temp = tempfile::tempdir().unwrap();
    let fixture = Fixture::write(temp.path(), true, &["qt"], true);
    sigterm_then_resume(&fixture, &[], &[2, 1], "chr1");
    assert_eq!(rows_by_partition(&temp.path().join("clean-meta")).len(), 2);
}

/// One phenotype per slice with inline meta: the signal lands after the
/// first slice publishes chromosome 1, which keeps that slice's GWAS
/// partitions and its one meta partition, and the resume completes the
/// other phenotype and chromosome 2 in both outputs.
#[test]
fn sigterm_in_a_batched_run_with_inline_meta_keeps_the_held_slice_in_both_outputs() {
    let temp = tempfile::tempdir().unwrap();
    let fixture = Fixture::write(temp.path(), false, &["qt_a", "qt_b"], true);
    let survivors =
        sigterm_then_resume(&fixture, &["--phenotype-batch-size", "1"], &[2, 1], "chr1");
    let phenotype = segment(&survivors[0][0], "phenotype_id");
    assert_eq!(
        survivors[1],
        [PathBuf::from(format!(
            "phenotype_id={phenotype}/chrom=chr1"
        ))]
    );
    assert_eq!(rows_by_partition(&temp.path().join("clean-meta")).len(), 4);
}

/// A SIGTERM that lands after chr1's GWAS partitions committed but before
/// its meta partition did: here that partition's compaction cannot write
/// (a regular file holds its directory's name), the deterministic stand-in
/// for a compaction still running at the signal. The `append-skip-existing`
/// resume replays chr1's meta from the committed GWAS partitions, streams
/// chr2 for both outputs, and both then equal a clean run's.
#[test]
fn a_resume_replays_the_meta_partition_a_sigterm_left_uncommitted() {
    let temp = tempfile::tempdir().unwrap();
    let fixture = Fixture::write(temp.path(), true, &["qt"], true);
    let gwas = |output: &Path, meta: &Path, run_id: &str| {
        let mut command = fixture.gwas(output, run_id, &[]);
        command.arg("--meta-output-dir").arg(meta).args(META_GATES);
        command
    };
    let output = temp.path().join("out");
    let meta = temp.path().join("out-meta");
    let blocker = meta.join("phenotype_id=qt").join("chrom=chr1");
    std::fs::create_dir_all(blocker.parent().unwrap()).unwrap();
    std::fs::write(&blocker, b"").unwrap();
    let working = temp.path().join("work-cancelled");
    let log = fixture.interrupt_after_chr1(gwas(&output, &meta, "cancelled"), || {
        let (leaves, uncommitted) = chr1_leaves(&[&output], &working);
        leaves.len() == 2 && uncommitted.is_empty()
    });
    assert_eq!(sidecar_status(&output, "cancelled"), "failed", "{log}");
    assert_eq!(rows_by_partition(&output).len(), 2);
    assert!(rows_by_partition(&meta).is_empty());

    std::fs::remove_file(&blocker).unwrap();
    let mut resume = gwas(&output, &meta, "resumed");
    resume.args(["--write-mode", "append-skip-existing"]);
    run_to_completion(resume, "append-skip-existing resume");
    let clean_output = temp.path().join("clean");
    let clean_meta = temp.path().join("clean-meta");
    run_to_completion(gwas(&clean_output, &clean_meta, "clean"), "clean run");
    assert_eq!(rows_by_partition(&output), rows_by_partition(&clean_output));
    let replayed = rows_by_partition(&meta);
    assert_eq!(replayed.len(), 2);
    assert_eq!(replayed, rows_by_partition(&clean_meta));
}
