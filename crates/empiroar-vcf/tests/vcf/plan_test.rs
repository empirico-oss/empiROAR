//! The cohort contract: what a glob of shards has to satisfy before anything is
//! written.
//!
//! The plan exists so that every cohort-level error is a *pre-write* error. Each
//! invariant here has a post-write counterpart that is far worse: a permuted
//! sample list fails the metadata CAS after part files are already on disk, and
//! two shards claiming the same position make the concatenated ordinal space
//! ambiguous with nothing anywhere to report it. So the assertions are about
//! which error comes back, not merely that one does.
//!
//! The layout tests carry most of the weight. Ordinals are assigned per
//! chromosome in position order, and the parquet writer's random access is
//! nothing but arithmetic on those ordinals — an off-by-one shard boundary reads
//! the wrong variants and reports success.

use std::fs::File;
use std::io::Write;
use std::path::{Path, PathBuf};
use std::sync::Arc;

use empiroar_core::hard_call_rule::HardCallChoice;
use empiroar_storage::shard_reader::ShardHandle;
use empiroar_storage::{LocalStorageBackend, StorageBackend};
use empiroar_vcf::index::{sidecar_uri_for, working_dir_sidecar_for, ShardIndex};
use empiroar_vcf::plan::{
    IndexedShard, SidecarPolicy, VcfIngestPlan, VcfPlanError, VcfPlanOptions,
};
use empiroar_vcf::semantics::{MultiallelicPolicy, VcfDecodeOptions};
use tempfile::TempDir;

const META: &str = "\
##fileformat=VCFv4.3
##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">
";

fn header(samples: &[&str]) -> String {
    let mut line = String::from("#CHROM\tPOS\tID\tREF\tALT\tQUAL\tFILTER\tINFO\tFORMAT");
    for sample in samples {
        line.push('\t');
        line.push_str(sample);
    }
    line.push('\n');
    line
}

/// One record, biallelic unless `alt` names several ALTs.
fn row(chrom: &str, pos: u32, alt: &str, samples: usize) -> String {
    let mut line = format!("{chrom}\t{pos}\t.\tA\t{alt}\t.\t.\t.\tGT");
    for _ in 0..samples {
        line.push_str("\t0/1");
    }
    line.push('\n');
    line
}

/// A shard carrying `count` biallelic records on `chrom`, starting at `first_pos`
/// and stepping by 100.
fn biallelic_body(chrom: &str, first_pos: u32, count: u32, samples: usize) -> String {
    (0..count)
        .map(|i| row(chrom, first_pos + i * 100, "G", samples))
        .collect()
}

fn write_shard(dir: &Path, name: &str, samples: &[&str], body: &str) -> PathBuf {
    let path = dir.join(name);
    let mut file = File::create(&path).expect("fixture must be writable");
    file.write_all(META.as_bytes()).unwrap();
    file.write_all(header(samples).as_bytes()).unwrap();
    file.write_all(body.as_bytes()).unwrap();
    file.flush().unwrap();
    path
}

const TWO_SAMPLES: &[&str] = &["s1", "s2"];

/// A shard of `count` biallelic chr1 records, two samples.
fn simple_shard(dir: &Path, name: &str, first_pos: u32, count: u32) -> PathBuf {
    write_shard(
        dir,
        name,
        TWO_SAMPLES,
        &biallelic_body("chr1", first_pos, count, 2),
    )
}

fn storage() -> Arc<dyn StorageBackend> {
    Arc::new(LocalStorageBackend::new())
}

/// Options that touch no sidecar at all, so a layout test measures the layout
/// and not the cache.
fn no_sidecar() -> VcfPlanOptions {
    VcfPlanOptions {
        sidecar: SidecarPolicy::Off,
        ..VcfPlanOptions::default()
    }
}

fn indexed(path: &Path, options: &VcfPlanOptions) -> IndexedShard {
    let handle = ShardHandle::local(path).expect("fixture must be stat-able");
    let index = ShardIndex::build(&handle, options.stride, &options.decode, options.hard_calls)
        .expect("fixture must index cleanly");
    IndexedShard { handle, index }
}

/// Plan straight from files, bypassing the glob — which is how the cohort
/// invariants get tested without depending on enumeration order.
fn plan_from(paths: &[&PathBuf], options: &VcfPlanOptions) -> Result<VcfIngestPlan, VcfPlanError> {
    let shards = paths.iter().map(|p| indexed(p, options)).collect();
    VcfIngestPlan::from_indexed(shards, options)
}

fn plan_glob(
    dir: &Path,
    pattern: &str,
    options: &VcfPlanOptions,
) -> Result<VcfIngestPlan, VcfPlanError> {
    let pattern = dir.join(pattern).to_string_lossy().into_owned();
    VcfIngestPlan::build(&pattern, options, &storage())
}

/// The shard URIs each chromosome's ordinal space is built from, in ordinal
/// order — the plan's whole output reduced to what a reader can check by eye.
fn span_uris(plan: &VcfIngestPlan, chrom: &str) -> Vec<(String, usize, usize)> {
    plan.spans(chrom)
        .iter()
        .map(|span| {
            let uri = plan.shards()[span.shard].uri();
            let name = uri.rsplit('/').next().unwrap_or(uri).to_string();
            (name, span.start, span.rows)
        })
        .collect()
}

#[test]
fn a_single_shard_glob_plans_one_contiguous_ordinal_space() {
    let dir = TempDir::new().unwrap();
    simple_shard(dir.path(), "only.vcf", 1000, 5);

    let plan = plan_glob(dir.path(), "*.vcf", &no_sidecar()).expect("one shard must plan");

    assert_eq!(plan.sample_ids(), ["s1", "s2"]);
    assert_eq!(plan.chromosomes(), ["chr1"]);
    assert_eq!(plan.rows_per_chrom("chr1"), 5);
    assert_eq!(span_uris(&plan, "chr1"), [("only.vcf".to_string(), 0, 5)]);
    assert_eq!(plan.pos_span("chr1"), Some((1000, 1400)));
}

/// Ordinals follow position, not the URI. The fixture names are deliberately
/// alphabetised *against* their position order, because a glob returns sorted
/// URIs and a layout that quietly used that order would pass a test where the
/// two agree.
#[test]
fn ordinals_follow_position_order_not_glob_order() {
    let dir = TempDir::new().unwrap();
    simple_shard(dir.path(), "a.vcf", 3000, 2); // last by position
    simple_shard(dir.path(), "b.vcf", 1000, 3); // first
    simple_shard(dir.path(), "c.vcf", 2000, 4); // middle

    let plan = plan_glob(dir.path(), "*.vcf", &no_sidecar()).expect("three shards must plan");

    assert_eq!(
        span_uris(&plan, "chr1"),
        [
            ("b.vcf".to_string(), 0, 3),
            ("c.vcf".to_string(), 3, 4),
            ("a.vcf".to_string(), 7, 2),
        ]
    );
    assert_eq!(plan.rows_per_chrom("chr1"), 9);
}

/// The same shard set in a different input order must produce the same ordinal
/// space, since the persisted part-file assignment is derived from it.
#[test]
fn the_layout_is_identical_whatever_order_the_shards_arrive_in() {
    let dir = TempDir::new().unwrap();
    let a = simple_shard(dir.path(), "a.vcf", 3000, 2);
    let b = simple_shard(dir.path(), "b.vcf", 1000, 3);
    let c = simple_shard(dir.path(), "c.vcf", 2000, 4);

    let forward = plan_from(&[&a, &b, &c], &no_sidecar()).expect("must plan");
    let shuffled = plan_from(&[&c, &a, &b], &no_sidecar()).expect("must plan");
    let reversed = plan_from(&[&c, &b, &a], &no_sidecar()).expect("must plan");

    let expected = [
        ("b.vcf".to_string(), 0, 3),
        ("c.vcf".to_string(), 3, 4),
        ("a.vcf".to_string(), 7, 2),
    ];
    assert_eq!(span_uris(&forward, "chr1"), expected);
    assert_eq!(span_uris(&shuffled, "chr1"), expected);
    assert_eq!(span_uris(&reversed, "chr1"), expected);
}

/// One shard per chromosome, which is the commonest sharding in the wild.
#[test]
fn a_twenty_four_shard_whole_genome_glob_plans_in_canonical_order() {
    let dir = TempDir::new().unwrap();
    let chroms: Vec<String> = (1..=22)
        .map(|i| format!("chr{i}"))
        .chain(["chrX".to_string(), "chrY".to_string()])
        .collect();
    // Named by a scrambled numeric prefix so neither the glob's sorted URIs nor
    // the creation order matches canonical chromosome order.
    for (i, chrom) in chroms.iter().enumerate() {
        let name = format!("shard-{:02}-{chrom}.vcf", (i * 7) % 24);
        write_shard(
            dir.path(),
            &name,
            TWO_SAMPLES,
            &biallelic_body(chrom, 1000, (i as u32) + 1, 2),
        );
    }

    let plan = plan_glob(dir.path(), "shard-*.vcf", &no_sidecar()).expect("24 shards must plan");

    assert_eq!(plan.chromosomes(), chroms.as_slice());
    for (i, chrom) in chroms.iter().enumerate() {
        assert_eq!(plan.rows_per_chrom(chrom), i + 1, "{chrom}");
        assert_eq!(plan.spans(chrom).len(), 1, "{chrom}");
    }
}

/// A shard carrying several chromosomes is ordered *within* each one. The
/// fixture makes the two orders disagree: shard `x` is first on chr1 and last on
/// chr2. One global sort by position would get one of the two wrong.
#[test]
fn a_multi_chromosome_shard_is_ordered_per_chromosome() {
    let dir = TempDir::new().unwrap();
    let mut x_body = biallelic_body("chr1", 1000, 2, 2);
    x_body.push_str(&biallelic_body("chr2", 9000, 3, 2));
    let x = write_shard(dir.path(), "x.vcf", TWO_SAMPLES, &x_body);

    let mut y_body = biallelic_body("chr1", 5000, 4, 2);
    y_body.push_str(&biallelic_body("chr2", 1000, 5, 2));
    let y = write_shard(dir.path(), "y.vcf", TWO_SAMPLES, &y_body);

    let plan = plan_from(&[&x, &y], &no_sidecar()).expect("must plan");

    assert_eq!(
        span_uris(&plan, "chr1"),
        [("x.vcf".to_string(), 0, 2), ("y.vcf".to_string(), 2, 4)]
    );
    assert_eq!(
        span_uris(&plan, "chr2"),
        [("y.vcf".to_string(), 0, 5), ("x.vcf".to_string(), 5, 3)]
    );
    assert_eq!(plan.chromosomes(), ["chr1", "chr2"]);
}

/// Each chromosome's ordinals start at zero: the writer's plan is per partition,
/// so a cohort-global counter would put chr2's rows past the end of chr2.
#[test]
fn ordinal_spaces_are_per_chromosome_and_each_starts_at_zero() {
    let dir = TempDir::new().unwrap();
    let mut body = biallelic_body("chr1", 1000, 3, 2);
    body.push_str(&biallelic_body("chr2", 1000, 4, 2));
    let path = write_shard(dir.path(), "both.vcf", TWO_SAMPLES, &body);

    let plan = plan_from(&[&path], &no_sidecar()).expect("must plan");

    assert_eq!(plan.spans("chr1")[0].start, 0);
    assert_eq!(plan.spans("chr2")[0].start, 0);
    assert_eq!(plan.locate("chr2", 0), Some((0, 0)));
}

#[test]
fn locate_maps_every_ordinal_to_the_right_shard_and_local_ordinal() {
    let dir = TempDir::new().unwrap();
    let b = simple_shard(dir.path(), "b.vcf", 1000, 3); // ordinals 0..3
    let c = simple_shard(dir.path(), "c.vcf", 2000, 4); // ordinals 3..7
    let a = simple_shard(dir.path(), "a.vcf", 3000, 2); // ordinals 7..9

    let plan = plan_from(&[&a, &b, &c], &no_sidecar()).expect("must plan");
    // `shards` keeps the input order, so these are the indices `locate` returns.
    let (a_idx, b_idx, c_idx) = (0usize, 1usize, 2usize);

    let expected = [
        (b_idx, 0),
        (b_idx, 1),
        (b_idx, 2),
        (c_idx, 0),
        (c_idx, 1),
        (c_idx, 2),
        (c_idx, 3),
        (a_idx, 0),
        (a_idx, 1),
    ];
    for (ordinal, want) in expected.iter().enumerate() {
        assert_eq!(
            plan.locate("chr1", ordinal),
            Some(*want),
            "ordinal {ordinal}"
        );
    }

    // One past the end, far past the end, and an absent chromosome are all
    // `None` rather than a clamped answer: a clamp would silently re-read the
    // last variant instead of ending the batch.
    assert_eq!(plan.locate("chr1", 9), None);
    assert_eq!(plan.locate("chr1", 10_000), None);
    assert_eq!(plan.locate("chr7", 0), None);
    assert_eq!(plan.rows_per_chrom("chr7"), 0);
    assert!(plan.spans("chr7").is_empty());
}

/// Ordinals count emitted rows, so a split site contributes its full ALT count.
/// This is the invariant the whole sidecar design rests on.
#[test]
fn split_multiallelic_sites_contribute_every_row_to_the_ordinal_space() {
    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}{}",
        row("chr1", 1000, "G", 2),
        row("chr1", 2000, "G,T,C", 2),
        row("chr1", 3000, "G", 2),
    );
    let path = write_shard(dir.path(), "split.vcf", TWO_SAMPLES, &body);

    let plan = plan_from(&[&path], &no_sidecar()).expect("must plan");

    // Three VCF lines, five emitted rows.
    assert_eq!(plan.rows_per_chrom("chr1"), 5);
    assert_eq!(plan.spans("chr1")[0].rows, 5);
    assert_eq!(plan.locate("chr1", 4), Some((0, 4)));
    assert_eq!(plan.locate("chr1", 5), None);
}

#[test]
fn the_skip_tally_aggregates_across_shards() {
    let dir = TempDir::new().unwrap();
    let options = VcfPlanOptions {
        decode: VcfDecodeOptions {
            multiallelic: MultiallelicPolicy::FirstAltOnly,
            ..VcfDecodeOptions::default()
        },
        ..no_sidecar()
    };
    let first = write_shard(
        dir.path(),
        "first.vcf",
        TWO_SAMPLES,
        &row("chr1", 1000, "G,T,C", 2),
    );
    let second = write_shard(
        dir.path(),
        "second.vcf",
        TWO_SAMPLES,
        &row("chr1", 2000, "G,T", 2),
    );

    let plan = plan_from(&[&first, &second], &options).expect("must plan");

    // Two ALTs dropped in the first shard, one in the second.
    assert_eq!(plan.skipped().not_first_alt, 3);
    assert_eq!(plan.skipped().total(), 3);
    assert_eq!(plan.rows_per_chrom("chr1"), 2);
}

#[test]
fn pos_span_covers_the_whole_cohort_not_one_shard() {
    let dir = TempDir::new().unwrap();
    let a = simple_shard(dir.path(), "a.vcf", 5000, 2); // 5000..5100
    let b = simple_shard(dir.path(), "b.vcf", 1000, 3); // 1000..1200

    let plan = plan_from(&[&a, &b], &no_sidecar()).expect("must plan");

    assert_eq!(plan.pos_span("chr1"), Some((1000, 5100)));
    assert_eq!(plan.pos_span("chr9"), None);
}

/// A genuinely different sample set. Named samples in the message matter more
/// than the counts: "23 vs 24" sends the user counting, "NA12878 is missing"
/// sends them to the shard.
#[test]
fn a_mismatched_sample_set_is_refused_with_the_names_that_differ() {
    let dir = TempDir::new().unwrap();
    let a = write_shard(
        dir.path(),
        "a.vcf",
        &["s1", "s2"],
        &biallelic_body("chr1", 1000, 2, 2),
    );
    let b = write_shard(
        dir.path(),
        "b.vcf",
        &["s1", "s3", "s4"],
        &biallelic_body("chr1", 5000, 2, 3),
    );

    let err = plan_from(&[&a, &b], &no_sidecar()).expect_err("a different cohort must be refused");
    match &err {
        VcfPlanError::SampleSetMismatch {
            reference_count,
            shard_count,
            missing,
            extra,
            shard_uri,
            ..
        } => {
            assert_eq!(*reference_count, 2);
            assert_eq!(*shard_count, 3);
            assert_eq!(missing, &["s2".to_string()]);
            assert_eq!(extra, &["s3".to_string(), "s4".to_string()]);
            assert!(shard_uri.ends_with("b.vcf"), "{shard_uri}");
        }
        other => panic!("expected SampleSetMismatch, got {other:?}"),
    }
    let message = err.to_string();
    assert!(message.contains("s2"), "{message}");
}

/// A permutation is the dangerous one: every sample is present, so a count check
/// passes, and the bitmaps would be filed against the wrong people for every
/// variant in the shard. It gets its own error because the fix is different —
/// re-order the file, not find the missing samples.
#[test]
fn a_permuted_sample_order_is_refused_as_its_own_distinct_error() {
    let dir = TempDir::new().unwrap();
    let a = write_shard(
        dir.path(),
        "a.vcf",
        &["s1", "s2", "s3"],
        &biallelic_body("chr1", 1000, 2, 3),
    );
    let b = write_shard(
        dir.path(),
        "b.vcf",
        &["s1", "s3", "s2"],
        &biallelic_body("chr1", 5000, 2, 3),
    );

    let err = plan_from(&[&a, &b], &no_sidecar()).expect_err("a permutation must be refused");
    match &err {
        VcfPlanError::SampleOrderMismatch {
            column,
            expected,
            found,
            ..
        } => {
            // 1-based, and the first two columns agree.
            assert_eq!(*column, 2);
            assert_eq!(expected, "s2");
            assert_eq!(found, "s3");
        }
        other => panic!("expected SampleOrderMismatch, got {other:?}"),
    }
    let message = err.to_string();
    assert!(message.contains("bcftools view -S"), "{message}");
}

/// Two shards claiming the same positions make the concatenated ordinal space
/// ambiguous: the same variant would occupy two ordinals, and the row count the
/// writer plans from would exceed the distinct variants that exist.
#[test]
fn overlapping_shard_spans_are_refused() {
    let dir = TempDir::new().unwrap();
    let a = simple_shard(dir.path(), "a.vcf", 1000, 5); // 1000..1400
    let b = simple_shard(dir.path(), "b.vcf", 1200, 5); // 1200..1600

    let err = plan_from(&[&a, &b], &no_sidecar()).expect_err("overlapping shards must be refused");
    match &err {
        VcfPlanError::OverlappingSpans {
            chrom,
            first_span,
            second_span,
            ..
        } => {
            assert_eq!(chrom, "chr1");
            assert_eq!(*first_span, (1000, 1400));
            assert_eq!(*second_span, (1200, 1600));
        }
        other => panic!("expected OverlappingSpans, got {other:?}"),
    }
}

/// Touching at a single position is still an overlap. Two shards that both carry
/// position 2000 is exactly the duplicated-boundary-variant mistake, so the
/// check is `<=`, not `<`.
#[test]
fn shards_sharing_one_boundary_position_are_refused() {
    let dir = TempDir::new().unwrap();
    let a = simple_shard(dir.path(), "a.vcf", 1000, 11); // 1000..2000
    let b = simple_shard(dir.path(), "b.vcf", 2000, 3); // 2000..2200

    let err = plan_from(&[&a, &b], &no_sidecar()).expect_err("a shared position must be refused");
    assert!(
        matches!(err, VcfPlanError::OverlappingSpans { .. }),
        "{err:?}"
    );
}

/// The complement of the check above: adjacent-but-disjoint is the normal case
/// and must not be caught by it.
#[test]
fn adjacent_disjoint_shards_plan_cleanly() {
    let dir = TempDir::new().unwrap();
    let a = simple_shard(dir.path(), "a.vcf", 1000, 11); // 1000..2000
    let b = simple_shard(dir.path(), "b.vcf", 2100, 3); // 2100..2300

    let plan = plan_from(&[&a, &b], &no_sidecar()).expect("adjacent shards must plan");

    assert_eq!(plan.rows_per_chrom("chr1"), 14);
    assert_eq!(plan.pos_span("chr1"), Some((1000, 2300)));
}

/// Shards on different chromosomes cannot overlap however their positions
/// compare — the ordinal spaces are separate.
#[test]
fn identical_position_ranges_on_different_chromosomes_are_not_an_overlap() {
    let dir = TempDir::new().unwrap();
    let a = write_shard(
        dir.path(),
        "a.vcf",
        TWO_SAMPLES,
        &biallelic_body("chr1", 1000, 3, 2),
    );
    let b = write_shard(
        dir.path(),
        "b.vcf",
        TWO_SAMPLES,
        &biallelic_body("chr2", 1000, 3, 2),
    );

    let plan = plan_from(&[&a, &b], &no_sidecar()).expect("must plan");

    assert_eq!(plan.chromosomes(), ["chr1", "chr2"]);
    assert_eq!(plan.rows_per_chrom("chr1"), 3);
    assert_eq!(plan.rows_per_chrom("chr2"), 3);
}

/// A glob that matched nothing is a typo nine times out of ten, and the one
/// thing it must not do is quietly produce an empty dataset.
#[test]
fn a_glob_that_matches_nothing_is_its_own_error() {
    let dir = TempDir::new().unwrap();
    simple_shard(dir.path(), "only.vcf", 1000, 2);

    let err = plan_glob(dir.path(), "absent-*.vcf", &no_sidecar())
        .expect_err("an empty glob must be refused");
    assert!(matches!(err, VcfPlanError::NoShards { .. }), "{err:?}");
}

/// Non-VCF files in the same directory are not shards, so a glob that only
/// catches those is still empty rather than a parse failure.
#[test]
fn the_glob_matches_only_vcf_extensions() {
    let dir = TempDir::new().unwrap();
    simple_shard(dir.path(), "cohort.vcf", 1000, 2);
    File::create(dir.path().join("cohort.txt")).unwrap();
    File::create(dir.path().join("notes.md")).unwrap();

    let plan = plan_glob(dir.path(), "*", &no_sidecar()).expect("the VCF must be found");
    assert_eq!(plan.shards().len(), 1);
    assert!(plan.shards()[0].uri().ends_with("cohort.vcf"));
}

/// Header-only shards are a truncated upload, not a cohort of zero variants.
#[test]
fn a_shard_set_with_no_variants_at_all_is_refused() {
    let dir = TempDir::new().unwrap();
    write_shard(dir.path(), "empty.vcf", TWO_SAMPLES, "");

    let err =
        plan_glob(dir.path(), "*.vcf", &no_sidecar()).expect_err("no variants must be refused");
    match err {
        VcfPlanError::NoVariants { shard_count } => assert_eq!(shard_count, 1),
        other => panic!("expected NoVariants, got {other:?}"),
    }
}

#[test]
fn sidecar_off_leaves_nothing_behind() {
    let dir = TempDir::new().unwrap();
    let path = simple_shard(dir.path(), "cohort.vcf", 1000, 3);

    plan_glob(dir.path(), "*.vcf", &no_sidecar()).expect("must plan");

    let sidecar = sidecar_uri_for(&path.to_string_lossy());
    assert!(
        !Path::new(&sidecar).exists(),
        "SidecarPolicy::Off must not write {sidecar}"
    );
}

#[test]
fn sidecar_read_only_never_creates_one() {
    let dir = TempDir::new().unwrap();
    let path = simple_shard(dir.path(), "cohort.vcf", 1000, 3);
    let options = VcfPlanOptions {
        sidecar: SidecarPolicy::ReadOnly,
        ..VcfPlanOptions::default()
    };

    plan_glob(dir.path(), "*.vcf", &options).expect("must plan");

    let sidecar = sidecar_uri_for(&path.to_string_lossy());
    assert!(
        !Path::new(&sidecar).exists(),
        "SidecarPolicy::ReadOnly must not write {sidecar}"
    );
}

/// The point of the cache is that the warm run is the same plan, not merely a
/// faster one — a sidecar that produced different ordinals would corrupt a
/// resumed dataset.
#[test]
fn a_warm_sidecar_run_plans_exactly_what_the_cold_run_planned() {
    let dir = TempDir::new().unwrap();
    let a = simple_shard(dir.path(), "a.vcf", 3000, 2);
    let b = simple_shard(dir.path(), "b.vcf", 1000, 3);
    let options = VcfPlanOptions::default(); // SidecarPolicy::Auto

    let cold = plan_glob(dir.path(), "*.vcf", &options).expect("cold run must plan");
    for path in [&a, &b] {
        let sidecar = sidecar_uri_for(&path.to_string_lossy());
        assert!(Path::new(&sidecar).exists(), "Auto must write {sidecar}");
    }

    let warm = plan_glob(dir.path(), "*.vcf", &options).expect("warm run must plan");

    assert_eq!(warm.sample_ids(), cold.sample_ids());
    assert_eq!(warm.chromosomes(), cold.chromosomes());
    assert_eq!(span_uris(&warm, "chr1"), span_uris(&cold, "chr1"));
    assert_eq!(warm.pos_span("chr1"), cold.pos_span("chr1"));
    assert_eq!(warm.skipped(), cold.skipped());
}

/// A sidecar that cannot be written beside its shard goes to the working
/// directory — and is *read back* from there on the next run.
///
/// A read-only input mount is the ordinary case for a shared cohort, not an
/// exception, so this is the only place a sidecar can exist for it. A fallback the
/// loader never looks at would be the worst of both: the cost of writing one plus
/// a full re-scan of every shard, every run, with nothing reporting either.
///
/// Reuse is proved by tampering rather than by timing: the sidecar's skip tally is
/// outside the fingerprint, so a warm run that reports the tampered number can
/// only have read the file.
#[test]
fn a_sidecar_written_to_the_working_directory_is_read_back_from_there() {
    let root = TempDir::new().unwrap();
    let shard_dir = root.path().join("read-only-mount");
    let work = root.path().join("work");
    std::fs::create_dir_all(&shard_dir).unwrap();
    let shard = simple_shard(&shard_dir, "cohort.vcf", 1000, 4);
    let uri = shard.to_string_lossy().into_owned();

    let options = VcfPlanOptions {
        working_dir: Some(work.clone()),
        ..VcfPlanOptions::default() // SidecarPolicy::Auto
    };

    // r-x: the shard stays readable, but no new file can be created beside it.
    let restore = read_only(&shard_dir);
    let cold = plan_glob(&shard_dir, "*.vcf", &options);
    let cold = match cold {
        Ok(plan) => plan,
        Err(e) => {
            restore();
            panic!("a read-only shard directory must still plan: {e:?}");
        }
    };
    assert_eq!(cold.rows_per_chrom("chr1"), 4);

    let beside = sidecar_uri_for(&uri);
    let fallback = working_dir_sidecar_for(&work, &uri);
    let beside_exists = Path::new(&beside).exists();
    let fallback_exists = Path::new(&fallback).exists();

    // Tamper before restoring permissions, so the warm run below cannot quietly
    // write a fresh sidecar beside the shard and read that instead.
    let tampered = if fallback_exists {
        let mut json: serde_json::Value =
            serde_json::from_slice(&std::fs::read(&fallback).unwrap()).unwrap();
        json["skipped"]["symbolic_alt"] = serde_json::json!(7);
        std::fs::write(&fallback, serde_json::to_vec(&json).unwrap()).unwrap();
        true
    } else {
        false
    };

    let warm = plan_glob(&shard_dir, "*.vcf", &options);
    restore();

    assert!(
        !beside_exists,
        "the shard's own directory is read-only, so nothing may appear at {beside}"
    );
    assert!(
        fallback_exists,
        "Auto must fall back to the working directory; nothing at {fallback}"
    );
    assert!(tampered);
    let warm = warm.expect("the warm run must plan");
    assert_eq!(
        warm.skipped().symbolic_alt,
        7,
        "the warm run re-scanned the shard instead of reading {fallback}"
    );
    assert_eq!(warm.rows_per_chrom("chr1"), cold.rows_per_chrom("chr1"));
}

/// The fallback name is unique per shard URI, not per basename.
///
/// `s3://bucket/release-a/chr1.vcf.gz` and `s3://bucket/release-b/chr1.vcf.gz`
/// share a basename, and under one glob they are indexed by two threads at once —
/// a basename-only name would have them writing the same file in the same run,
/// and one shard would then load the other's anchors.
#[test]
fn two_shards_sharing_a_basename_get_distinct_working_directory_sidecars() {
    let dir = Path::new("/tmp/roar-work");
    let a = working_dir_sidecar_for(dir, "s3://bucket/release-a/chr1.vcf.gz");
    let b = working_dir_sidecar_for(dir, "s3://bucket/release-b/chr1.vcf.gz");

    assert_ne!(a, b);
    for name in [&a, &b] {
        assert!(name.starts_with("/tmp/roar-work/"), "{name}");
        assert!(name.ends_with("chr1.vcf.gz.roaridx"), "{name}");
    }
    // Stable across calls: a name that varied per run would never be found again.
    assert_eq!(
        a,
        working_dir_sidecar_for(dir, "s3://bucket/release-a/chr1.vcf.gz")
    );
}

/// A chromosome every one of whose rows was dropped is absent from the plan, not
/// present with a zero-row span.
///
/// A zero-row span would make `locate_span` answer for an ordinal it holds no rows
/// for, and the reader's `take` would then be `0` — advancing nothing, forever, in
/// the middle of a convert. `ShardIndex::build_as` cannot produce one, but
/// `ShardIndex::load` deserializes whatever sidecar it finds, so the guard is in
/// the layout rather than in the builder.
#[test]
fn a_chromosome_with_no_emitted_rows_is_left_out_of_the_layout() {
    let dir = TempDir::new().unwrap();
    let body = format!(
        "{}{}",
        biallelic_body("chr1", 1000, 2, 2),
        biallelic_body("chr2", 5000, 2, 2)
    );
    let path = write_shard(dir.path(), "two-chroms.vcf", TWO_SAMPLES, &body);
    let options = no_sidecar();

    let handle = ShardHandle::local(&path).unwrap();
    let index =
        ShardIndex::build(&handle, options.stride, &options.decode, options.hard_calls).unwrap();
    let mut json = serde_json::to_value(&index).unwrap();
    assert_eq!(json["chroms"]["chr2"]["emitted_rows"].as_u64(), Some(2));
    json["chroms"]["chr2"]["emitted_rows"] = serde_json::json!(0);
    json["chroms"]["chr2"]["anchors"] = serde_json::json!([]);
    let tampered: ShardIndex = serde_json::from_value(json).unwrap();

    let plan = VcfIngestPlan::from_indexed(
        vec![IndexedShard {
            handle,
            index: tampered,
        }],
        &options,
    )
    .expect("a chromosome with no rows is a shard that dropped them, not a broken cohort");

    assert_eq!(plan.chromosomes(), ["chr1"]);
    assert!(plan.spans("chr2").is_empty());
    assert_eq!(plan.rows_per_chrom("chr2"), 0);
    assert!(plan.locate_span("chr2", 0).is_none());
    assert_eq!(plan.rows_per_chrom("chr1"), 2);
}

// ---------------------------------------------------------------------------
// Hard calls
// ---------------------------------------------------------------------------

const GT_FORMAT: &str = "##FORMAT=<ID=GT,Number=1,Type=String,Description=\"Genotype\">\n";
const DS_FORMAT: &str = "##FORMAT=<ID=DS,Number=A,Type=Float,Description=\"ALT dosage\">\n";
const GP_FORMAT: &str =
    "##FORMAT=<ID=GP,Number=G,Type=Float,Description=\"Genotype posteriors\">\n";
const DS_R_FORMAT: &str =
    "##FORMAT=<ID=DS,Number=R,Type=Float,Description=\"Per-allele dosage\">\n";

const PROBABILITY: HardCallChoice = HardCallChoice::Probability {
    min_probability: 0.9,
};
const DOSAGE: HardCallChoice = HardCallChoice::Dosage {
    max_dosage_distance: 0.1,
};

/// A two-sample shard whose header declares `formats` and whose records each
/// carry the `FORMAT` column and per-sample values given.
fn imputed_shard(
    dir: &Path,
    name: &str,
    formats: &[&str],
    first_pos: u32,
    records: &[(&str, &str)],
) -> PathBuf {
    let mut text = String::from("##fileformat=VCFv4.3\n");
    for format in formats {
        text.push_str(format);
    }
    text.push_str(&header(TWO_SAMPLES));
    for (i, (keys, value)) in records.iter().enumerate() {
        text.push_str(&format!(
            "chr1\t{}\t.\tA\tG\t.\t.\t.\t{keys}\t{value}\t{value}\n",
            first_pos + i as u32 * 100
        ));
    }
    let path = dir.join(name);
    std::fs::write(&path, text).unwrap();
    path
}

fn choosing(hard_calls: Option<HardCallChoice>) -> VcfPlanOptions {
    VcfPlanOptions {
        hard_calls,
        ..no_sidecar()
    }
}

/// Each rule reads one field, resolved from what the header declares; `dosage`
/// reads `DS`, or the expected dosage from `GP` where no `DS` is declared.
#[test]
fn the_rule_is_resolved_from_the_header_to_one_field() {
    let dir = TempDir::new().unwrap();
    let full = imputed_shard(
        dir.path(),
        "full.vcf",
        &[GT_FORMAT, DS_FORMAT, GP_FORMAT],
        1000,
        &[("GT:DS:GP", "0/1:1.0:0,1,0")],
    );
    let gp_only = imputed_shard(dir.path(), "gp.vcf", &[GP_FORMAT], 1000, &[("GP", "0,1,0")]);

    let field = |path: &PathBuf, choice| {
        let options = choosing(Some(choice));
        plan_from(&[path], &options)
            .unwrap()
            .hard_calls()
            .to_string()
    };
    assert_eq!(field(&full, HardCallChoice::File), "file (GT)");
    assert_eq!(
        field(&full, PROBABILITY),
        "probability (GP, min probability 0.9)"
    );
    assert_eq!(field(&full, DOSAGE), "dosage (DS, max dosage distance 0.1)");
    assert_eq!(
        field(&gp_only, DOSAGE),
        "dosage (GP, max dosage distance 0.1)"
    );

    let plan = plan_from(&[&full], &choosing(Some(DOSAGE))).unwrap();
    assert_eq!(plan.decode_options().hard_calls, plan.hard_calls());
}

/// No default once the header declares a dosage or a probability: the refusal
/// lists the rules this shard can supply, and only those.
#[test]
fn a_header_declaring_dosages_or_probabilities_needs_a_choice() {
    let dir = TempDir::new().unwrap();
    let ds_only = imputed_shard(dir.path(), "ds.vcf", &[DS_FORMAT], 1000, &[("DS", "1.0")]);

    let err = plan_glob(dir.path(), "ds.vcf", &choosing(None)).expect_err("DS needs a choice");
    let message = err.to_string();
    assert!(matches!(err, VcfPlanError::HardCalls(_)), "{message}");
    assert!(
        message.starts_with(&format!(
            "{} stores genotype dosages, not hard calls. Choose how hard calls are made:",
            ds_only.to_string_lossy()
        )),
        "{message}"
    );
    assert!(message.contains("--hard-calls dosage"), "{message}");
    assert!(!message.contains("--hard-calls file"), "{message}");
    assert!(!message.contains("--hard-calls probability"), "{message}");

    let gt_only = simple_shard(dir.path(), "gt.vcf", 5000, 1);
    let plan = plan_from(&[&gt_only], &choosing(None)).expect("GT alone needs no choice");
    assert_eq!(plan.hard_calls().to_string(), "file (GT)");
}

/// A rule the shard cannot supply is refused with the reason and the rules it
/// can supply.
#[test]
fn a_rule_the_header_cannot_supply_is_refused_with_the_reason() {
    let dir = TempDir::new().unwrap();
    let gt_only = simple_shard(dir.path(), "gt.vcf", 1000, 1);

    let message = plan_glob(dir.path(), "gt.vcf", &choosing(Some(PROBABILITY)))
        .expect_err("GT alone cannot supply probability")
        .to_string();
    assert!(
        message.starts_with(&format!(
            "--hard-calls probability cannot be used with {}: its header declares no FORMAT/GP. \
             Choose one of:\n  --hard-calls file",
            gt_only.to_string_lossy()
        )),
        "{message}"
    );
}

/// `Number=R` puts the REF dosage first, so reading it per ALT inverts every
/// call. `dosage` is refused, and no fallback to `GP` is made.
#[test]
fn a_number_r_dosage_cannot_supply_the_dosage_rule() {
    let dir = TempDir::new().unwrap();
    imputed_shard(
        dir.path(),
        "r.vcf",
        &[GT_FORMAT, DS_R_FORMAT, GP_FORMAT],
        1000,
        &[("GT:DS:GP", "0/1:0.0,1.0:0,1,0")],
    );

    let message = plan_glob(dir.path(), "r.vcf", &choosing(Some(DOSAGE)))
        .expect_err("a Number=R DS cannot be read per ALT")
        .to_string();
    assert!(message.contains("Number=R, ordered REF first"), "{message}");
    assert!(message.contains("--hard-calls probability"), "{message}");

    let message = plan_glob(dir.path(), "r.vcf", &choosing(None))
        .expect_err("still needs a choice")
        .to_string();
    assert!(!message.contains("--hard-calls dosage"), "{message}");
}

/// One field per run: shards resolving one choice to different fields are
/// refused naming both, whatever order they arrive in.
#[test]
fn shards_resolving_the_rule_to_different_fields_are_refused_naming_both() {
    let dir = TempDir::new().unwrap();
    let ds = imputed_shard(
        dir.path(),
        "a-ds.vcf",
        &[GT_FORMAT, DS_FORMAT],
        1000,
        &[("GT:DS", "0/1:1.0")],
    );
    let gp = imputed_shard(
        dir.path(),
        "b-gp.vcf",
        &[GT_FORMAT, GP_FORMAT],
        5000,
        &[("GT:GP", "0/1:0,1,0")],
    );

    let err = plan_glob(dir.path(), "*.vcf", &choosing(Some(DOSAGE)))
        .expect_err("DS in one shard and GP in another must be refused");
    match &err {
        VcfPlanError::HardCallFieldMismatch {
            first_uri,
            second_uri,
            ..
        } => {
            assert_eq!(first_uri, &ds.to_string_lossy());
            assert_eq!(second_uri, &gp.to_string_lossy());
        }
        other => panic!("expected HardCallFieldMismatch, got {other:?}"),
    }
    let message = err.to_string();
    assert!(
        message.contains("dosage (DS, max dosage distance 0.1)"),
        "{message}"
    );
    assert!(
        message.contains("dosage (GP, max dosage distance 0.1)"),
        "{message}"
    );

    let plan = plan_glob(dir.path(), "*.vcf", &choosing(Some(HardCallChoice::File)))
        .expect("both shards read GT under file");
    assert_eq!(plan.hard_calls().to_string(), "file (GT)");
}

/// A warm run resolves the rule from the sidecar's header facts, reading no
/// header. Proved by tampering: a sidecar claiming `GP` is declared makes a run
/// with no choice refuse a shard whose real header declares only `GT`.
#[test]
fn a_warm_run_resolves_the_rule_from_the_sidecar_not_the_header() {
    let dir = TempDir::new().unwrap();
    let path = simple_shard(dir.path(), "cohort.vcf", 1000, 2);
    let options = VcfPlanOptions::default(); // SidecarPolicy::Auto

    plan_glob(dir.path(), "*.vcf", &options).expect("the cold run must plan");
    let sidecar = sidecar_uri_for(&path.to_string_lossy());
    let mut json: serde_json::Value =
        serde_json::from_slice(&std::fs::read(&sidecar).unwrap()).unwrap();
    json["declared"]["gp"] = serde_json::json!(true);
    std::fs::write(&sidecar, serde_json::to_vec(&json).unwrap()).unwrap();

    let message = plan_glob(dir.path(), "*.vcf", &options)
        .expect_err("the tampered facts must be what the warm run resolves from")
        .to_string();
    assert!(
        message.contains("stores genotype probabilities"),
        "{message}"
    );
}

/// A sidecar built under one rule is not reused under another, so the per-record
/// field check runs again before anything is written.
#[test]
fn a_cached_sidecar_does_not_skip_the_per_record_field_check() {
    let dir = TempDir::new().unwrap();
    let path = imputed_shard(
        dir.path(),
        "cohort.vcf",
        &[GT_FORMAT, GP_FORMAT],
        1000,
        &[("GT:GP", "0/1:0,1,0"), ("GT", "0/1")],
    );
    let file = VcfPlanOptions {
        hard_calls: Some(HardCallChoice::File),
        ..VcfPlanOptions::default()
    };
    plan_glob(dir.path(), "*.vcf", &file).expect("every record carries GT");
    assert!(Path::new(&sidecar_uri_for(&path.to_string_lossy())).exists());

    let probability = VcfPlanOptions {
        hard_calls: Some(PROBABILITY),
        ..VcfPlanOptions::default()
    };
    let message = plan_glob(dir.path(), "*.vcf", &probability)
        .expect_err("the second record carries no GP")
        .to_string();
    assert!(message.contains("record 2"), "{message}");
    assert!(message.contains("not GP"), "{message}");
}

/// Drop a directory's write bit, returning the closure that puts it back.
///
/// Restoring matters: `TempDir`'s own cleanup cannot delete out of a directory it
/// may not write to, and the failure surfaces as a leaked temp directory rather
/// than as a test failure.
fn read_only(dir: &Path) -> impl Fn() + use<'_> {
    use std::os::unix::fs::PermissionsExt;
    let original = std::fs::metadata(dir).unwrap().permissions();
    std::fs::set_permissions(dir, PermissionsExt::from_mode(0o500)).unwrap();
    move || {
        std::fs::set_permissions(dir, original.clone()).unwrap();
    }
}
