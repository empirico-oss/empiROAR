//! `--write-mode` for the roar rewrite, every export, and concat.
//!
//! Each case drives `run_convert` with the arguments the CLI takes. "Unchanged"
//! means every byte under the output, compared before and after.

use std::collections::BTreeMap;
use std::fs;
use std::path::Path;

use empiroar::cli::args::{ConvertArgs, InputFormat, OutputFormat};
use empiroar::cli::commands::convert_config_from_args;
use empiroar::cli::{Source, Sourced};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::parquet_utils::read_existing_metadata;
use empiroar_storage::WriteMode;
use tempfile::TempDir;

fn genotype(id: &str, het: &[u32], hom_alt: &[u32]) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(id.to_string());
    het.iter().for_each(|&i| {
        g.hets.add(i);
    });
    hom_alt.iter().for_each(|&i| {
        g.encoded_homs.add(i);
    });
    g
}

/// A 4-sample roar dataset over chr1 and chr2, one part per `rows` variants.
fn build_input(dir: &Path, name: &str, rows: usize) -> String {
    let path = dir.join(name).to_str().unwrap().to_owned();
    let genotypes = vec![
        genotype("chr1:100:A:G", &[0], &[1]),
        genotype("chr1:200:C:T", &[2], &[]),
        genotype("chr1:300:G:A", &[], &[3]),
        genotype("chr2:100:A:G", &[1], &[]),
        genotype("chr2:200:C:T", &[0, 3], &[2]),
    ];
    ParquetGenotypeRepository::build_dataset(&genotypes, (0..4).map(|i| format!("S{i}")).collect())
        .output_path(&path)
        .rows_per_batch(rows)
        .batches_per_file(1)
        .build()
        .expect("build input dataset");
    path
}

fn args(input: &str, to: OutputFormat, output: &str, mode: WriteMode) -> ConvertArgs {
    let mut args = ConvertArgs::for_plink_bed_triplet(output, "b", "i", "f");
    args.from = InputFormat::Roar;
    args.to = to;
    args.bed = None;
    args.bim = None;
    args.fam = None;
    args.input = Some(input.to_owned());
    args.optimize_layout = false;
    args.working_dir = std::env::temp_dir().to_string_lossy().into_owned();
    args.write_mode = mode;
    args
}

fn run(args: ConvertArgs) -> Result<(), String> {
    let config = convert_config_from_args(args, &Sourced::new(1, Source::Explicit))
        .map_err(|e| e.to_string())?;
    empiroar_convert::run_convert(config).map_err(|e| e.to_string())
}

/// Every file under `root`, by relative path, with its bytes.
fn snapshot(root: &Path) -> BTreeMap<String, Vec<u8>> {
    fn walk(root: &Path, dir: &Path, out: &mut BTreeMap<String, Vec<u8>>) {
        for entry in fs::read_dir(dir).unwrap() {
            let path = entry.unwrap().path();
            if path.is_dir() {
                walk(root, &path, out);
            } else {
                let relative = path.strip_prefix(root).unwrap().to_string_lossy();
                out.insert(relative.into_owned(), fs::read(&path).unwrap());
            }
        }
    }
    let mut out = BTreeMap::new();
    walk(root, root, &mut out);
    out
}

fn files_in(dir: &Path) -> Vec<String> {
    let mut names: Vec<String> = fs::read_dir(dir)
        .unwrap()
        .map(|e| e.unwrap().file_name().to_string_lossy().into_owned())
        .collect();
    names.sort();
    names
}

/// The part files `metadata.json` references in `chrom`, by file name.
fn referenced_parts(root: &str, chrom: &str) -> Vec<String> {
    let mut names: Vec<String> = read_existing_metadata(root)
        .unwrap()
        .expect("metadata.json")
        .file_mappings
        .into_iter()
        .filter(|m| m.chrom == chrom)
        .map(|m| m.file_path.rsplit('/').next().unwrap().to_owned())
        .collect();
    names.sort();
    names
}

const R6_SKIP_SUFFIX: &str = "; supported: error-if-exists, overwrite";

// ---------------------------------------------------------------------------
// --from roar --to roar
// ---------------------------------------------------------------------------

#[test]
fn a_roar_rewrite_rerun_under_error_if_exists_refuses_and_changes_nothing() {
    let dir = TempDir::new().unwrap();
    let input = build_input(dir.path(), "in.roar", 2);
    let output = dir.path().join("out.roar");
    let out = output.to_str().unwrap();
    run(args(
        &input,
        OutputFormat::Roar,
        out,
        WriteMode::ErrorIfExists,
    ))
    .expect("first run");
    let before = snapshot(&output);

    let error = run(args(
        &input,
        OutputFormat::Roar,
        out,
        WriteMode::ErrorIfExists,
    ))
    .expect_err("a rerun onto existing chromosomes must be refused");

    assert!(error.contains("error-if-exists"), "{error}");
    assert_eq!(
        snapshot(&output),
        before,
        "no byte of the output may change"
    );
}

/// Eight chromosomes of `variants` each over `samples`, one variant per part.
fn build_wide_input(dir: &Path, name: &str, samples: &[&str], variants: u32) -> String {
    let path = dir.join(name).to_str().unwrap().to_owned();
    let genotypes: Vec<ETXRoaringGenotype> = (1..=8)
        .flat_map(|chrom| {
            (1..=variants)
                .map(move |pos| genotype(&format!("chr{chrom}:{}:A:G", pos * 100), &[0], &[1]))
        })
        .collect();
    ParquetGenotypeRepository::build_dataset(
        &genotypes,
        samples.iter().map(|s| s.to_string()).collect(),
    )
    .output_path(&path)
    .rows_per_batch(1)
    .batches_per_file(1)
    .build()
    .expect("build wide input");
    path
}

/// Every part file under `root` and every part `metadata.json` references.
fn parts_on_disk_and_referenced(root: &Path) -> (Vec<String>, Vec<String>) {
    let on_disk: Vec<String> = snapshot(root)
        .into_keys()
        .filter(|path| path.ends_with(".parquet"))
        .collect();
    let mut referenced: Vec<String> = read_existing_metadata(root.to_str().unwrap())
        .unwrap()
        .expect("metadata.json")
        .file_mappings
        .into_iter()
        .map(|m| m.file_path)
        .collect();
    referenced.sort();
    (on_disk, referenced)
}

/// Every chromosome is planned before any is written, so a refusal of chr1
/// leaves chr2..chr8 unwritten even though nothing there collides, and no
/// metadata backup lands either.
#[test]
fn a_partly_overlapping_roar_rerun_under_error_if_exists_writes_nothing() {
    let dir = TempDir::new().unwrap();
    let input = build_wide_input(dir.path(), "in.roar", &["S0", "S1", "S2", "S3"], 20);
    let output = dir.path().join("out.roar");
    let out = output.to_str().unwrap();
    let mut first = args(&input, OutputFormat::Roar, out, WriteMode::ErrorIfExists);
    first.chromosomes = Some("chr1".to_owned());
    first.rows_per_batch = 1;
    first.batches_per_file = 1;
    run(first).expect("chr1 only");
    let before = snapshot(&output);

    let mut rerun = args(&input, OutputFormat::Roar, out, WriteMode::ErrorIfExists);
    rerun.rows_per_batch = 1;
    rerun.batches_per_file = 1;
    rerun.backup_metadata = true;
    let error = run(rerun).expect_err("chr1 collides");

    assert!(error.contains("chr1"), "{error}");
    assert_eq!(
        snapshot(&output),
        before,
        "no byte of the output may change"
    );

    let mut skip = args(
        &input,
        OutputFormat::Roar,
        out,
        WriteMode::AppendSkipExisting,
    );
    skip.rows_per_batch = 1;
    skip.batches_per_file = 1;
    run(skip).expect("skip writes the missing chromosomes");
    let (on_disk, referenced) = parts_on_disk_and_referenced(&output);
    assert_eq!(
        on_disk, referenced,
        "every part on disk is in metadata.json"
    );
    assert_eq!(referenced.len(), 8 * 20);
}

#[test]
fn a_partly_overlapping_concat_rerun_under_error_if_exists_writes_nothing() {
    let dir = TempDir::new().unwrap();
    let a = build_wide_input(dir.path(), "a.roar", &["A0", "A1"], 20);
    let b = build_wide_input(dir.path(), "b.roar", &["B0", "B1"], 20);
    let output = dir.path().join("out.roar");
    let out = output.to_str().unwrap();
    let concat = |chromosomes: Option<&str>| {
        let mut args = args(&a, OutputFormat::Roar, out, WriteMode::ErrorIfExists);
        args.concat_samples = vec![b.clone()];
        args.chromosomes = chromosomes.map(str::to_owned);
        args.rows_per_batch = 1;
        args.batches_per_file = 1;
        args.backup_metadata = true;
        args
    };
    run(concat(Some("chr1"))).expect("chr1 only");
    let before = snapshot(&output);

    let error = run(concat(None)).expect_err("chr1 collides");

    assert!(error.contains("chr1"), "{error}");
    assert_eq!(
        snapshot(&output),
        before,
        "no byte of the output may change"
    );
}

/// The overwrite writes fewer parts than the dataset it replaces, so the old
/// higher-numbered parts are exactly what a merge-by-path commit leaves.
#[test]
fn a_roar_rewrite_overwrite_leaves_only_the_parts_its_catalog_references() {
    let dir = TempDir::new().unwrap();
    let many_parts = build_input(dir.path(), "many.roar", 1);
    let one_part = build_input(dir.path(), "one.roar", 10);
    let output = dir.path().join("out.roar");
    let out = output.to_str().unwrap();
    let mut first = args(
        &many_parts,
        OutputFormat::Roar,
        out,
        WriteMode::ErrorIfExists,
    );
    first.rows_per_batch = 1;
    first.batches_per_file = 1;
    run(first).expect("first run");
    assert_eq!(files_in(&output.join("chrom=chr1")).len(), 3);

    run(args(
        &one_part,
        OutputFormat::Roar,
        out,
        WriteMode::Overwrite,
    ))
    .expect("overwrite");

    for chrom in ["chr1", "chr2"] {
        assert_eq!(
            files_in(&output.join(format!("chrom={chrom}"))),
            referenced_parts(out, chrom),
            "{chrom}: every part on disk must be in metadata.json"
        );
    }
    let dataset = ParquetGenotypeRepository::new(out).expect("the new dataset opens");
    assert_eq!(dataset.metadata.total_entity_count, 5);
}

/// The commit is what switches datasets. When it cannot happen, the previous
/// dataset is still the live one, and none of its parts were removed.
#[cfg(unix)]
#[test]
fn a_roar_rewrite_overwrite_that_fails_leaves_the_previous_dataset_readable() {
    use std::os::unix::fs::PermissionsExt;

    let dir = TempDir::new().unwrap();
    let input = build_input(dir.path(), "in.roar", 2);
    let output = dir.path().join("out.roar");
    let out = output.to_str().unwrap();
    run(args(
        &input,
        OutputFormat::Roar,
        out,
        WriteMode::ErrorIfExists,
    ))
    .expect("first run");
    let metadata_before = fs::read(output.join("metadata.json")).unwrap();
    let parts_before = files_in(&output.join("chrom=chr1"));

    // The chromosome directories stay writable, so the new parts land; only
    // `metadata.json` in the root cannot be replaced.
    let metadata = output.join("metadata.json");
    fs::set_permissions(&metadata, fs::Permissions::from_mode(0o444)).unwrap();
    fs::set_permissions(&output, fs::Permissions::from_mode(0o555)).unwrap();
    let result = run(args(&input, OutputFormat::Roar, out, WriteMode::Overwrite));
    fs::set_permissions(&output, fs::Permissions::from_mode(0o755)).unwrap();
    fs::set_permissions(&metadata, fs::Permissions::from_mode(0o644)).unwrap();

    result.expect_err("a commit that cannot be written must fail the run");
    assert_eq!(
        fs::read(output.join("metadata.json")).unwrap(),
        metadata_before
    );
    let on_disk = files_in(&output.join("chrom=chr1"));
    assert!(
        parts_before.iter().all(|part| on_disk.contains(part)),
        "the previous parts must survive: {on_disk:?}"
    );
    let dataset = ParquetGenotypeRepository::new(out).expect("the previous dataset opens");
    assert_eq!(dataset.metadata.total_entity_count, 5);
}

#[test]
fn a_roar_rewrite_skip_writes_only_the_missing_chromosome_and_claims_it() {
    let dir = TempDir::new().unwrap();
    let input = build_input(dir.path(), "in.roar", 2);
    let output = dir.path().join("out.roar");
    let out = output.to_str().unwrap();
    let mut first = args(&input, OutputFormat::Roar, out, WriteMode::ErrorIfExists);
    first.chromosomes = Some("chr1".to_owned());
    run(first).expect("chr1 only");
    let chr1_before = snapshot(&output.join("chrom=chr1"));

    run(args(
        &input,
        OutputFormat::Roar,
        out,
        WriteMode::AppendSkipExisting,
    ))
    .expect("skip run");

    let chr1_after = snapshot(&output.join("chrom=chr1"));
    let chr1_parts: BTreeMap<_, _> = chr1_after
        .iter()
        .filter(|(name, _)| name.ends_with(".parquet"))
        .collect();
    assert_eq!(
        chr1_parts,
        chr1_before.iter().collect::<BTreeMap<_, _>>(),
        "chr1 was already present and must not be rewritten"
    );
    assert!(
        output.join("chrom=chr2/.claim").exists(),
        "chr2 must be claimed"
    );
    assert_eq!(referenced_parts(out, "chr2"), ["part-0.parquet"]);
    let dataset = ParquetGenotypeRepository::new(out).unwrap();
    assert_eq!(dataset.metadata.total_entity_count, 5);
}

// ---------------------------------------------------------------------------
// Exports
// ---------------------------------------------------------------------------

/// Every export, with the files it writes for `stem`.
fn exports(stem: &Path) -> Vec<(OutputFormat, String, Vec<String>)> {
    let stem = stem.to_str().unwrap();
    let members = |exts: &[&str]| exts.iter().map(|e| format!("{stem}.{e}")).collect();
    vec![
        (
            OutputFormat::Plink,
            stem.to_owned(),
            members(&["bed", "bim", "fam"]),
        ),
        (
            OutputFormat::Pgen,
            stem.to_owned(),
            members(&["pgen", "pvar", "psam"]),
        ),
        (OutputFormat::Vcf, format!("{stem}.vcf"), members(&["vcf"])),
        (
            OutputFormat::Bgen,
            format!("{stem}.bgen"),
            members(&["bgen"]),
        ),
        (OutputFormat::Tsv, format!("{stem}.tsv"), members(&["tsv"])),
    ]
}

/// The rerun reads a dataset that does not exist, so a refusal that names the
/// existing export proves the target was checked before the input was opened.
#[test]
fn an_export_rerun_under_error_if_exists_refuses_before_opening_the_input() {
    let dir = TempDir::new().unwrap();
    let input = build_input(dir.path(), "in.roar", 2);
    let missing = dir.path().join("missing.roar");
    for (to, output, members) in exports(&dir.path().join("exported")) {
        run(args(&input, to, &output, WriteMode::ErrorIfExists))
            .unwrap_or_else(|e| panic!("{to:?}: first export: {e}"));
        let before: Vec<Vec<u8>> = members.iter().map(|m| fs::read(m).unwrap()).collect();

        let error = run(args(
            missing.to_str().unwrap(),
            to,
            &output,
            WriteMode::ErrorIfExists,
        ))
        .expect_err("a rerun must be refused");

        assert!(
            error.starts_with(&format!(
                "convert --to {}: refusing to write over an existing",
                format!("{to:?}").to_lowercase()
            )) && error.contains(&members[0])
                && error.contains("pass --write-mode overwrite to replace it"),
            "{to:?}: {error}"
        );
        let after: Vec<Vec<u8>> = members.iter().map(|m| fs::read(m).unwrap()).collect();
        assert_eq!(after, before, "{to:?}: no byte of the export may change");
    }
}

#[test]
fn an_export_overwrite_replaces_the_existing_target() {
    let dir = TempDir::new().unwrap();
    let input = build_input(dir.path(), "in.roar", 2);
    let keep = dir.path().join("keep.txt");
    fs::write(&keep, "S0\nS1\n").unwrap();
    for (to, output, members) in exports(&dir.path().join("exported")) {
        run(args(&input, to, &output, WriteMode::ErrorIfExists)).unwrap();
        let before: Vec<Vec<u8>> = members.iter().map(|m| fs::read(m).unwrap()).collect();

        let mut again = args(&input, to, &output, WriteMode::Overwrite);
        again.filter_samples = Some(keep.to_str().unwrap().to_owned());
        run(again).unwrap_or_else(|e| panic!("{to:?}: overwrite: {e}"));

        let after: Vec<Vec<u8>> = members.iter().map(|m| fs::read(m).unwrap()).collect();
        assert_ne!(
            after, before,
            "{to:?}: the two-sample export must replace the four"
        );
        let leftovers: Vec<String> = files_in(dir.path())
            .into_iter()
            .filter(|name| name.contains("publishing") || name.contains("partial"))
            .collect();
        assert!(leftovers.is_empty(), "{to:?}: {leftovers:?}");
    }
}

/// Refused at admission: the input does not exist and the output is fresh, so
/// the refusal text is the only possible error.
#[test]
fn append_skip_existing_is_refused_for_every_export_on_a_fresh_output() {
    let dir = TempDir::new().unwrap();
    let missing = dir.path().join("missing.roar");
    for (to, output, _) in exports(&dir.path().join("exported")) {
        let error = run(args(
            missing.to_str().unwrap(),
            to,
            &output,
            WriteMode::AppendSkipExisting,
        ))
        .expect_err("skip has no unit in an export");
        let flag = format!("{to:?}").to_lowercase();
        assert_eq!(
            error,
            format!(
                "convert: --write-mode append-skip-existing is not supported for --to \
                 {flag}{R6_SKIP_SUFFIX}"
            )
        );
    }
    assert_eq!(files_in(dir.path()), Vec::<String>::new());
}

// ---------------------------------------------------------------------------
// --concat-samples
// ---------------------------------------------------------------------------

#[test]
fn append_skip_existing_is_refused_for_concat_before_any_input_is_opened() {
    let dir = TempDir::new().unwrap();
    let output = dir.path().join("out.roar");
    for from in [InputFormat::Roar, InputFormat::Bgen] {
        let mut concat = args(
            "/missing/a.roar",
            OutputFormat::Roar,
            output.to_str().unwrap(),
            WriteMode::AppendSkipExisting,
        );
        concat.from = from;
        concat.concat_samples = vec!["/missing/b".to_owned(), "/missing/c".to_owned()];
        if from == InputFormat::Bgen {
            concat.input = None;
            concat.bgen = Some("/missing/a.bgen".to_owned());
        }

        let error = run(concat).expect_err("concat has no unit to skip");
        assert_eq!(
            error,
            format!(
                "convert: --write-mode append-skip-existing is not supported for \
                 --concat-samples{R6_SKIP_SUFFIX}"
            ),
            "{from:?}"
        );
    }
    assert!(!output.exists());
}
