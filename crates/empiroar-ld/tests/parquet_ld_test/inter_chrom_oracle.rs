// Included into `parquet_ld_test`. Every included file shares
// that module, in both directions. Do not wrap one in `mod`: the harness
// filter names would move.

// =====================================================================
// Inter-chromosomal report: resident brute-force value oracle
// =====================================================================
//
// `inter_chrom_emits_only_cross_chromosome_pairs` and
// `inter_chrom_tiling_is_invariant_to_tranche_size` in `inter_chrom.rs`
// assert WHICH pairs clear the emit gate. That is not
// enough to guard a scheduling rework of the ICLD report, because a rework
// that decoded, cached, and crossed tranches differently — or built the output
// batch on a parallel worker instead of the driver — could keep the pair set
// exactly and still move a value: an r2 drifted by a ulp, a D' taken from the
// wrong endpoint, a row indexed into the wrong resident tranche slice.
//
// The tests below therefore compute ground truth in the test, from one
// resident buffer holding the entire candidate universe, and compare every
// emitted column bit for bit.

/// Samples in the ICLD oracle fixture.
///
/// Must exceed `packed_dense::DENSE_PACK_THRESHOLD` (4096) with head-room for
/// the rotated carrier pattern, because every fixture variant has to be dense
/// for the kernel dispatch to be pinned (see [`build_icld_oracle_fixture`]).
const ICLD_ORACLE_SAMPLES: u32 = 4400;

/// The two allele-frequency profiles the fixture alternates between, as
/// `(het_ct, alt_ct)`.
///
/// Both sum to 4100 carriers — above `DENSE_PACK_THRESHOLD` — so every variant
/// is dense. The first has an original-ALT frequency of `4350/8800 ≈ 0.494`
/// (below 0.5) and the second `5600/8800 ≈ 0.636` (above it), so
/// `LdSign::minor_referenced` genuinely flips on a mixed-profile pair and the
/// extended-metrics `phase` / signed columns are exercised in both directions.
const ICLD_PROFILES: [(u32, u32); 2] = [(3850, 250), (2600, 1500)];

/// Carrier index lists for one fixture variant: a fixed dosage pattern
/// (`het_ct` ones then `alt_ct` twos) rotated by `off` around the sample axis.
///
/// Rotating rather than sliding keeps `het_ct + alt_ct` exactly constant — so
/// every variant stays dense — while letting two variants' `dosage 2` and
/// `dosage 0` blocks land far apart. That is what spreads r2 across the fixture
/// instead of pinning nearly every pair at 1.0, which would make a bit-equality
/// assertion a comparison of one repeated constant.
fn rotated_carriers(
    total_samples: u32,
    het_ct: u32,
    alt_ct: u32,
    off: u32,
) -> (Vec<u32>, Vec<u32>) {
    let mut hets = Vec::with_capacity(het_ct as usize);
    let mut alts = Vec::with_capacity(alt_ct as usize);
    for s in 0..total_samples {
        let p = (s + off) % total_samples;
        if p < het_ct {
            hets.push(s);
        } else if p < het_ct + alt_ct {
            alts.push(s);
        }
    }
    (hets, alts)
}

/// The shared three-chromosome ICLD fixture: a written roar dataset plus the
/// exact [`VariantSpec`]s of its QC-passing candidates, so the oracle can
/// rebuild the universe without reading anything the engine produced.
struct IcldOracleFixture {
    dir: TempDir,
    /// `(metadata chromosome label, QC-passing candidates in position order)` in
    /// `empiroar_core::chromosome::sort_key` order — the same chromosome-major
    /// order `plan_inter_chrom_tiles` assigns global `seq` in, and therefore the
    /// order that decides which endpoint of a pair lands in `variant1`.
    ///
    /// The monomorphic padding rows written alongside them (see
    /// [`build_icld_oracle_fixture`]) are deliberately absent: the engine drops
    /// them before the scan, so they are not part of the candidate universe.
    chroms: Vec<(&'static str, Vec<VariantSpec>)>,
}

/// One dense candidate variant of the ICLD fixture. `gi` picks the
/// allele-frequency profile and the carrier rotation.
fn icld_dense_variant(chrom_no: u32, pos: u32, gi: usize) -> VariantSpec {
    let profile = gi % ICLD_PROFILES.len();
    let (het_ct, alt_ct) = ICLD_PROFILES[profile];
    // Distinct alleles per profile so a swapped REF/ALT in the `phase` column
    // cannot pass unnoticed.
    let (ref_allele, alt_allele) = if profile == 0 { ("A", "T") } else { ("G", "C") };
    // 611 is coprime with the sample count, so no two candidates in the fixture
    // share a rotation and none are identical.
    let off = ((gi as u32) * 611) % ICLD_ORACLE_SAMPLES;
    let (hets, alts) = rotated_carriers(ICLD_ORACLE_SAMPLES, het_ct, alt_ct, off);
    VariantSpec::new(
        &format!("chr{chrom_no}:{pos}:{ref_allele}:{alt_allele}"),
        pos,
        hets,
        alts,
        [],
    )
}

/// A monomorphic (all-ref) padding row: written to parquet so the chromosome
/// spans more than one planned block, then dropped by the engine's
/// unconditional zero-variance QC rule before the scan, so it never enters the
/// candidate universe the oracle crosses.
fn icld_padding_variant(chrom_no: u32, pos: u32) -> VariantSpec {
    VariantSpec::new(&format!("chr{chrom_no}:{pos}:A:T"), pos, [], [], [])
}

/// Build the three-chromosome, all-dense, missing-free ICLD fixture.
///
/// # Why the kernel dispatch is pinned, and why that makes bit-identity legitimate
///
/// `ld_prune::kernel::pair_r2_with_planes` is `pub(crate)`: an integration test
/// cannot call the engine's *dispatcher*, only the individual public
/// `packed_dense` kernels. So the fixture removes every degree of freedom from
/// that dispatch instead:
///
/// * **No missing genotypes anywhere.** Every `VariantSpec` is built with an
///   empty `missings`, so `m1 == 0 && m2 == 0` on every pair and both
///   has-missing branches (`calculate_r2_dense_missing` and
///   `calculate_r2_bitset_missing`) are unreachable.
/// * **Every variant carries `>= DENSE_PACK_THRESHOLD` carriers**
///   (`ICLD_PROFILES` both sum to 4100 against a 4096 threshold; asserted per
///   variant in [`resident_universe`]), so `carrier_dense` holds on both sides.
/// * **Planes are always present**: the runs below pin
///   `dense_fast_path = DenseFastPath::On` and `pack_mode = PackMode::All`, so
///   the source packs every QC-passing variant.
///
/// Those three facts leave exactly one reachable branch of the dispatcher: the
/// no-missing packed 4-term kernel `calculate_r2_dense` and its `(r2, D')` /
/// signed siblings `calculate_ld_metrics_dense` /
/// `calculate_ld_metrics_signed_dense`. The oracle calls those public kernels
/// directly, which is why equality is expected down to `to_bits()` rather than
/// within a tolerance. `inter_chrom_report_r2_matches_resident_brute_force_oracle`
/// additionally runs one arm with `DenseFastPath::Off`, proving the oracle's
/// kernel choice is immaterial on this fixture (the croaring path agrees bit for
/// bit), and the prune-side oracle in `ld_prune_test.rs` asserts the engine's own
/// routing counters to show the packed branch is the one actually taken.
fn build_icld_oracle_fixture() -> IcldOracleFixture {
    // Blocks are formed by packing row groups up to `LD_BLOCK_VARIANTS` (4096)
    // ROWS -- not one block per parquet file -- so a chromosome spans more than
    // one block only once it carries more than 4096 rows. Tranche boundaries
    // fall on whole blocks, so without that chr1 would plan as a single tranche
    // at every `EMPIROAR_ICLD_TRANCHE_VARIANTS` value and the tiling sweep would
    // be vacuous.
    //
    // chr1 therefore carries 8400 rows of which only two 140-row bands are real
    // candidates; every other row is monomorphic (all-ref) and dropped by the
    // engine's unconditional zero-variance QC rule before the scan. That buys
    // three planned blocks for the cost of decoding empty bitmaps rather than
    // 8400 dense ones. The bands sit at rows 0 and 4096 so the first two blocks
    // own one each, and 140 candidates per band is above the engine's
    // 128-variant A-side stripe, so the cross-product runs as several concurrent
    // rayon tasks in both tranche layouts (140 per tranche when cut per block,
    // 280 as one whole-chromosome tranche).
    const CHR1_ROWS: usize = 8400;
    const CHR1_BANDS: [usize; 2] = [0, 4096];
    const BAND_LEN: usize = 140;
    // chr2 and chr3 stay small: chr1 as the A side must see more than one later
    // chromosome, and chr2 must be exercised as an A side itself, but neither
    // needs to be wide to do that.
    const SMALL_CHROM: usize = 6;

    let dir = tempfile::Builder::new()
        .prefix("ld_icld_oracle")
        .tempdir()
        .unwrap();

    let mut gi = 0usize;
    let mut chr1_rows: Vec<VariantSpec> = Vec::with_capacity(CHR1_ROWS);
    let mut chr1_candidates: Vec<VariantSpec> = Vec::with_capacity(CHR1_BANDS.len() * BAND_LEN);
    for i in 0..CHR1_ROWS {
        let pos = 1_000 + (i as u32) * 10;
        if CHR1_BANDS.iter().any(|&b| i >= b && i < b + BAND_LEN) {
            chr1_rows.push(icld_dense_variant(1, pos, gi));
            chr1_candidates.push(icld_dense_variant(1, pos, gi));
            gi += 1;
        } else {
            chr1_rows.push(icld_padding_variant(1, pos));
        }
    }
    let mut small_chrom = |chrom_no: u32, base_pos: u32| -> Vec<VariantSpec> {
        (0..SMALL_CHROM)
            .map(|i| {
                let v = icld_dense_variant(chrom_no, base_pos + (i as u32) * 10, gi);
                gi += 1;
                v
            })
            .collect()
    };
    let chr2 = small_chrom(2, 2_000_000);
    let chr3 = small_chrom(3, 3_000_000);

    write_variants_parquet(&dir, "chr1.parquet", &chr1_rows);
    write_variants_parquet(&dir, "chr2.parquet", &chr2);
    write_variants_parquet(&dir, "chr3.parquet", &chr3);

    let small = SMALL_CHROM as u32;
    write_metadata(
        &dir,
        ICLD_ORACLE_SAMPLES,
        &[
            FileMappingSpec {
                chrom: "1",
                file_path: "chr1.parquet",
                min_pos: 1_000,
                max_pos: 1_000 + (CHR1_ROWS as u32 - 1) * 10,
            },
            FileMappingSpec {
                chrom: "2",
                file_path: "chr2.parquet",
                min_pos: 2_000_000,
                max_pos: 2_000_000 + (small - 1) * 10,
            },
            FileMappingSpec {
                chrom: "3",
                file_path: "chr3.parquet",
                min_pos: 3_000_000,
                max_pos: 3_000_000 + (small - 1) * 10,
            },
        ],
    );
    std::fs::create_dir_all(dir.path().join("out")).unwrap();

    IcldOracleFixture {
        dir,
        chroms: vec![("1", chr1_candidates), ("2", chr2), ("3", chr3)],
    }
}

/// The fixture, built once per test binary. Three tests cross the same
/// universe, and writing ~290 dense variants is the expensive part.
fn icld_oracle_fixture() -> &'static IcldOracleFixture {
    static FIXTURE: std::sync::OnceLock<IcldOracleFixture> = std::sync::OnceLock::new();
    FIXTURE.get_or_init(build_icld_oracle_fixture)
}

/// One variant of the resident brute-force universe.
///
/// Holds exactly the arguments the `packed_dense` kernels take, so the oracle
/// reproduces the engine's arithmetic rather than approximating it.
struct ResidentVariant {
    id: String,
    /// `(ref, alt)` off the `chr:pos:ref:alt` id, as the `phase` column uses.
    alleles: (String, String),
    planes: PackedPlanes,
    het_ct: u64,
    alt_ct: u64,
    /// Original-ALT frequency over the analysed subset. The fixture has no
    /// missingness and is not minor-allele-encoded, so this is
    /// `(het + 2*alt) / (2*N)` — what `variant_orig_alt_freq` computes under
    /// `DatasetGenotypeCoding::STANDARD`.
    aaf: f64,
}

/// Construct the entire candidate universe into one resident buffer, straight
/// from the fixture's `VariantSpec`s — nothing here touches the streaming
/// driver, the block planner, or the parquet decode path.
///
/// Also asserts the two fixture invariants that pin the kernel dispatch
/// (missing-free, and every variant at or above `DENSE_PACK_THRESHOLD`), so the
/// bit-identity claim cannot be quietly invalidated by a fixture edit.
fn resident_universe(fixture: &IcldOracleFixture) -> Vec<Vec<ResidentVariant>> {
    fixture
        .chroms
        .iter()
        .map(|(_label, variants)| {
            variants
                .iter()
                .map(|v| {
                    assert!(
                        v.missings.is_empty(),
                        "{}: fixture must be missing-free to pin the kernel dispatch",
                        v.id
                    );
                    let hets = bitmap_from(&v.hets);
                    let alts = bitmap_from(&v.alt_homs);
                    let het_ct = hets.cardinality();
                    let alt_ct = alts.cardinality();
                    assert!(
                        het_ct + alt_ct >= DENSE_PACK_THRESHOLD,
                        "{}: {} carriers is below DENSE_PACK_THRESHOLD {}, so the pair \
                         dispatch is not pinned to the packed kernel",
                        v.id,
                        het_ct + alt_ct,
                        DENSE_PACK_THRESHOLD
                    );
                    let mut fields = v.id.split(':').skip(2);
                    let ref_allele = fields.next().expect("ref allele in id").to_string();
                    let alt_allele = fields.next().expect("alt allele in id").to_string();
                    ResidentVariant {
                        id: v.id.clone(),
                        alleles: (ref_allele, alt_allele),
                        planes: pack_bitmaps(&hets, &alts, &Bitmap::new(), ICLD_ORACLE_SAMPLES),
                        het_ct,
                        alt_ct,
                        aaf: (het_ct as f64 + 2.0 * alt_ct as f64)
                            / (2.0 * ICLD_ORACLE_SAMPLES as f64),
                    }
                })
                .collect()
        })
        .collect()
}

/// Every cross-chromosome `(variant1, variant2)` pair of the resident universe,
/// with `variant1` on the earlier chromosome — the orientation
/// `stream_cross_chrom_tiles` emits, since its outer loop runs over the earlier
/// chromosome and the inner loop starts at `a_idx + 1`.
fn cross_chrom_pairs(
    universe: &[Vec<ResidentVariant>],
) -> Vec<(&ResidentVariant, &ResidentVariant)> {
    let mut pairs = Vec::new();
    for a_idx in 0..universe.len() {
        for b_chrom in universe.iter().skip(a_idx + 1) {
            for a in &universe[a_idx] {
                for b in b_chrom {
                    pairs.push((a, b));
                }
            }
        }
    }
    pairs
}

/// Run `body` inside a freshly built rayon pool of `threads` threads.
///
/// This is how the thread-count sweep is varied in-process. Rayon's *global*
/// pool is built once per process, so a `RAYON_NUM_THREADS` set from inside a
/// test is a no-op. An installed pool works here because the ICLD report
/// builds no pool of its own: `calculate_ld` dispatches into
/// `calculate_ld_inter_chrom` *before* the window reporter's
/// `ThreadPoolBuilder` (so `LDConfig::num_threads` is not even read on this
/// path). It therefore runs `cross_product_tranche`'s `into_par_iter` and the
/// parallel block decode on whichever pool is current. Same technique as the
/// in-crate `approx_mis_is_deterministic_across_thread_counts`.
///
/// Asserts both that the installed pool is the size requested and — for a
/// multi-thread pool — that a wide `par_iter` inside it really lands on more
/// than one OS thread, so a sweep cannot silently degrade into "every arm ran
/// single-threaded on the caller".
fn in_rayon_pool<T: Send>(threads: usize, body: impl FnOnce() -> T + Send) -> T {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(threads)
        .build()
        .expect("build scoped rayon pool");
    pool.install(|| {
        assert_eq!(
            rayon::current_num_threads(),
            threads,
            "installed pool reports a different width than requested"
        );
        if threads > 1 {
            use rayon::prelude::*;
            let observed: std::collections::HashSet<std::thread::ThreadId> = (0..threads * 32)
                .into_par_iter()
                .map(|_| {
                    // A short sleep keeps a task resident long enough that
                    // work-stealing genuinely spreads the batch.
                    std::thread::sleep(std::time::Duration::from_micros(200));
                    std::thread::current().id()
                })
                .collect();
            assert!(
                observed.len() > 1,
                "a {threads}-thread pool executed every task on a single thread, \
                 so this arm is not actually varying the thread count"
            );
        }
        body()
    })
}

/// Run one ICLD report over the shared fixture and return `(output path,
/// summary)`.
///
/// `tranche` is the `EMPIROAR_ICLD_TRANCHE_VARIANTS` override, which is
/// process-global: the caller must hold [`ICLD_TRANCHE_ENV_LOCK`].
fn run_icld_report(
    fixture: &IcldOracleFixture,
    tranche: &str,
    threads: usize,
    tag: &str,
    config: LDConfig,
) -> (PathBuf, LdReportSummary) {
    let output_path = fixture
        .dir
        .path()
        .join("out")
        .join(format!("{tag}.parquet"));
    std::env::set_var("EMPIROAR_ICLD_TRANCHE_VARIANTS", tranche);
    let dataset = fixture.dir.path();
    let out = output_path.clone();
    let summary = in_rayon_pool(threads, move || {
        calculate_ld_from_parquet(dataset, config, &out).expect("icld report")
    });
    (output_path, summary)
}

/// Base config for an ICLD oracle run.
///
/// `window_r2 = Some(0.0)` is the all-by-all gate, so **every** cross-chromosome
/// pair is emitted and the oracle has to reproduce all of them (an r2 gate would
/// let a drifted value hide by falling out of the report). It also turns off
/// the r² bound skip inside the engine (the skip requires `window_r2 > 0.0`),
/// which is belt-and-braces on top of `r2_bound_skip: R2BoundSkip::Off`.
fn icld_oracle_config(metrics: LdMetrics, extended: bool, dense: DenseFastPath) -> LDConfig {
    LDConfig {
        window_r2: Some(0.0),
        metrics,
        extended_metrics: extended,
        inter_chrom: true,
        dense_fast_path: dense,
        pack_mode: PackMode::All,
        r2_bound_skip: R2BoundSkip::Off,
        ..LDConfig::default()
    }
}

/// Assert chr1 really plans as more than one block, and that its first block is
/// a full 4096 rows.
///
/// Both halves matter: tranche boundaries fall on whole blocks, so a
/// single-block chr1 would make the many-tranche arm of every sweep identical to
/// the single-tranche arm; and the first block being exactly 4096 rows is what
/// puts the fixture's two candidate bands (rows 0 and 4096) into *different*
/// blocks, so the many-tranche arm really does split the candidate universe
/// across tranches rather than cutting it in a padding-only region.
fn assert_chr1_spans_multiple_blocks(fixture: &IcldOracleFixture) {
    let repo = ParquetGenotypeRepository::new(fixture.dir.path()).unwrap();
    let blocks = repo
        .plan_blocks(&BlockPlanRequest::new(4096))
        .expect("plan blocks");
    let chr1: Vec<&BlockMetadata> = blocks.iter().filter(|b| b.chromosome == "1").collect();
    assert!(
        chr1.len() >= 2,
        "chr1 planned as {} block(s); the many-tranche arm would be identical to \
         the single-tranche arm",
        chr1.len()
    );
    assert_eq!(
        chr1[0].total_variants, 4096,
        "chr1's first block is not a full 4096 rows, so the fixture's second \
         candidate band does not fall in a later block"
    );
}

/// Compare the engine's `(variant1, variant2, r2)` rows against the oracle.
///
/// Row *order* is deliberately not asserted: `cross_product_tranche` documents
/// its row order as unspecified because it merges parallel stripes. Pair
/// identity, pair count, and the exact bits of every value are asserted.
fn assert_r2_rows_match_oracle(
    rows: &[(String, String, f64)],
    oracle: &HashMap<(String, String), f64>,
    tag: &str,
) {
    assert_eq!(rows.len(), oracle.len(), "[{tag}] emitted pair count");
    let mut seen: HashMap<(String, String), f64> = HashMap::with_capacity(rows.len());
    for (v1, v2, r2) in rows {
        let key = (v1.clone(), v2.clone());
        assert!(
            seen.insert(key.clone(), *r2).is_none(),
            "[{tag}] pair {key:?} emitted twice"
        );
        let expected = oracle.get(&key).unwrap_or_else(|| {
            panic!("[{tag}] engine emitted pair {key:?} absent from the oracle")
        });
        assert_eq!(
            r2.to_bits(),
            expected.to_bits(),
            "[{tag}] r2 mismatch on {key:?}: engine={r2:?} oracle={expected:?}"
        );
    }
    // rows.len() == oracle.len() with no duplicates and every key present makes
    // the two key sets equal.
    assert_eq!(seen.len(), oracle.len(), "[{tag}] distinct pair count");
}

/// Value-level guard for the ICLD report's `r2` column: every emitted r2 must
/// equal, bit for bit, an r2 computed in the test from a resident brute-force
/// cross-product of the whole candidate universe.
///
/// Pins what the pair-set tests cannot: the value itself. A scheduling rework
/// that keeps the emitted pair set but computes a pair from the wrong resident
/// tranche slice, or accumulates counts in an order that loses a bit, fails
/// here.
///
/// Swept over both knobs the rework changes — the tranche layout
/// (`EMPIROAR_ICLD_TRANCHE_VARIANTS`) and the rayon thread count — plus one
/// `DenseFastPath::Off` arm that shows the oracle's kernel choice is immaterial
/// on this fixture (croaring and the packed kernel agree bit for bit).
#[test]
fn inter_chrom_report_r2_matches_resident_brute_force_oracle() {
    let fixture = icld_oracle_fixture();
    let universe = resident_universe(fixture);
    let oracle: HashMap<(String, String), f64> = cross_chrom_pairs(&universe)
        .into_iter()
        .map(|(a, b)| {
            let r2 = calculate_r2_dense(
                &a.planes,
                a.het_ct,
                a.alt_ct,
                &b.planes,
                b.het_ct,
                b.alt_ct,
                ICLD_ORACLE_SAMPLES,
            );
            ((a.id.clone(), b.id.clone()), r2)
        })
        .collect();

    // Non-vacuity. The universe spans three chromosomes with a wide middle-as-A
    // case, and the r2 values genuinely vary, so bit-equality below is not a
    // comparison of one repeated constant.
    let sizes: Vec<usize> = universe.iter().map(Vec::len).collect();
    let expected_pairs = sizes[0] * sizes[1] + sizes[0] * sizes[2] + sizes[1] * sizes[2];
    assert_eq!(oracle.len(), expected_pairs, "oracle pair count");
    let distinct: std::collections::HashSet<u64> = oracle.values().map(|r| r.to_bits()).collect();
    assert!(
        distinct.len() > 100,
        "only {} distinct r2 values across {} pairs; the fixture is too degenerate \
         for a bit-equality assertion to mean anything",
        distinct.len(),
        oracle.len()
    );
    assert_chr1_spans_multiple_blocks(fixture);

    let _guard = ICLD_TRANCHE_ENV_LOCK.lock().unwrap();
    for (tranche, tranche_tag) in [("1", "many"), ("100000000", "single")] {
        for threads in [1usize, 4] {
            let tag = format!("r2_{tranche_tag}_t{threads}");
            let (path, summary) = run_icld_report(
                fixture,
                tranche,
                threads,
                &tag,
                icld_oracle_config(LdMetrics::R2, false, DenseFastPath::On),
            );
            assert_eq!(summary.total_pairs, oracle.len(), "[{tag}] summary pairs");
            // The engine's surviving candidate universe must be exactly the one
            // the oracle crossed: every monomorphic padding row dropped, every
            // dense candidate kept.
            assert_eq!(
                summary.total_qc_pass,
                sizes.iter().sum::<usize>(),
                "[{tag}] QC-passing candidate count"
            );
            assert_r2_rows_match_oracle(&read_ld_parquet_r2(&path), &oracle, &tag);
        }
    }
    // Croaring cross-check: with the dense fast path off the engine routes every
    // pair through `calculate_r2_cached` instead. It must still agree with the
    // packed oracle bit for bit, which is what makes the oracle's kernel choice
    // a non-assumption.
    let (path, _) = run_icld_report(
        fixture,
        "1",
        4,
        "r2_dense_off",
        icld_oracle_config(LdMetrics::R2, false, DenseFastPath::Off),
    );
    assert_r2_rows_match_oracle(&read_ld_parquet_r2(&path), &oracle, "dense_off");
    std::env::remove_var("EMPIROAR_ICLD_TRANCHE_VARIANTS");
}

/// Value-level guard for the ICLD report's `dprime` column on a plain
/// `--metrics r2,dprime` run (no extended metrics).
///
/// Kept separate from the extended test because the engine takes a *different*
/// kernel when no signed output is requested: `compute_pair_metrics` only calls
/// the signed kernel when `need_signed`, so an unsigned `r2,dprime` run goes
/// through `calculate_ld_metrics_dense`. The two are documented to agree on
/// `(r2, D')` but nothing else pins that end to end.
#[test]
fn inter_chrom_dprime_column_matches_unsigned_dense_kernel() {
    let fixture = icld_oracle_fixture();
    let universe = resident_universe(fixture);
    let oracle: HashMap<(String, String), (f64, f64)> = cross_chrom_pairs(&universe)
        .into_iter()
        .map(|(a, b)| {
            let metrics = calculate_ld_metrics_dense(
                &a.planes,
                a.het_ct,
                a.alt_ct,
                &b.planes,
                b.het_ct,
                b.alt_ct,
                ICLD_ORACLE_SAMPLES,
            );
            ((a.id.clone(), b.id.clone()), metrics)
        })
        .collect();
    let distinct_dprime: std::collections::HashSet<u64> =
        oracle.values().map(|(_, d)| d.to_bits()).collect();
    assert!(
        distinct_dprime.len() > 50,
        "only {} distinct D' values; fixture too degenerate",
        distinct_dprime.len()
    );

    let _guard = ICLD_TRANCHE_ENV_LOCK.lock().unwrap();
    for (tranche, tranche_tag) in [("1", "many"), ("100000000", "single")] {
        for threads in [1usize, 4] {
            let tag = format!("dprime_{tranche_tag}_t{threads}");
            let (path, _) = run_icld_report(
                fixture,
                tranche,
                threads,
                &tag,
                icld_oracle_config(LdMetrics::R2Dprime, false, DenseFastPath::On),
            );
            let rows = read_ld_parquet_rows(&path);
            assert_eq!(rows.len(), oracle.len(), "[{tag}] emitted pair count");
            let mut seen: std::collections::HashSet<(String, String)> =
                std::collections::HashSet::with_capacity(rows.len());
            for row in &rows {
                let key = (row.variant1.clone(), row.variant2.clone());
                assert!(
                    seen.insert(key.clone()),
                    "[{tag}] pair {key:?} emitted twice"
                );
                let (r2, dprime) = oracle
                    .get(&key)
                    .unwrap_or_else(|| panic!("[{tag}] pair {key:?} absent from the oracle"));
                assert_eq!(row.r2.to_bits(), r2.to_bits(), "[{tag}] r2 on {key:?}");
                assert_eq!(
                    row.dprime.to_bits(),
                    dprime.to_bits(),
                    "[{tag}] dprime on {key:?}: engine={} oracle={dprime}",
                    row.dprime
                );
            }
        }
    }
    std::env::remove_var("EMPIROAR_ICLD_TRANCHE_VARIANTS");
}

/// Test-side mirror of `parquet_ld::phase_haplotypes`, which is crate-private.
///
/// ALT is the minor allele iff its subset frequency is `<= 0.5`, matching
/// `LdSign::minor_referenced`'s `> 0.5` major-flip convention; `Positive`
/// couples the two minor alleles on the first haplotype, `Negative` crosses
/// them, and `Zero` reports no phase.
fn oracle_phase(
    minor_sign: LdSign,
    ref1: &str,
    alt1: &str,
    aaf1: f64,
    ref2: &str,
    alt2: &str,
    aaf2: f64,
) -> String {
    let (minor1, other1) = if aaf1 <= 0.5 {
        (alt1, ref1)
    } else {
        (ref1, alt1)
    };
    let (minor2, other2) = if aaf2 <= 0.5 {
        (alt2, ref2)
    } else {
        (ref2, alt2)
    };
    match minor_sign {
        LdSign::Positive => format!("{minor1}{minor2}/{other1}{other2}"),
        LdSign::Negative => format!("{minor1}{other2}/{other1}{minor2}"),
        LdSign::Zero => String::new(),
    }
}

/// Value-level guard for the ICLD report's **extended** columns
/// (`--extended-metrics` with `--metrics r2,dprime`): `r_signed`,
/// `dprime_signed`, `phase`, `aaf1`, `aaf2`, plus `r2` / `dprime`.
///
/// These columns had no coverage at all, and the rework moves the batch
/// construction that produces them (`build_pair_metric_batch_split`) onto
/// parallel workers — where an endpoint mix-up between the two resident tranche
/// slices would swap `aaf1`/`aaf2`, invert a sign, or take `phase`'s alleles
/// from the wrong variant while leaving `r2` intact and the pair set unchanged.
///
/// The oracle computes the signed kernel directly and then applies the two
/// referencing steps the engine applies: the dataset is not minor-allele-encoded
/// (`DatasetGenotypeCoding::STANDARD`), so the ALT-referenced sign is the
/// kernel's sign unchanged, and the minor-referenced sign flips once per locus
/// whose original-ALT frequency exceeds 0.5.
#[test]
fn inter_chrom_extended_metrics_match_resident_brute_force_oracle() {
    let fixture = icld_oracle_fixture();
    let universe = resident_universe(fixture);
    let oracle: HashMap<(String, String), ExtLDRow> = cross_chrom_pairs(&universe)
        .into_iter()
        .map(|(a, b)| {
            let (r2, dprime, stored_sign) = calculate_ld_metrics_signed_dense(
                &a.planes,
                a.het_ct,
                a.alt_ct,
                &b.planes,
                b.het_ct,
                b.alt_ct,
                ICLD_ORACLE_SAMPLES,
            );
            // STANDARD coding: neither locus's stored ALT slot is complemented,
            // so the ALT-referenced sign is the kernel's sign unchanged.
            let alt_sign = stored_sign;
            let minor_sign = alt_sign.minor_referenced(a.aaf, b.aaf);
            let mult = alt_sign.multiplier();
            (
                (a.id.clone(), b.id.clone()),
                ExtLDRow {
                    variant1: a.id.clone(),
                    variant2: b.id.clone(),
                    r2,
                    dprime,
                    r_signed: mult * r2.sqrt(),
                    dprime_signed: mult * dprime,
                    phase: oracle_phase(
                        minor_sign,
                        &a.alleles.0,
                        &a.alleles.1,
                        a.aaf,
                        &b.alleles.0,
                        &b.alleles.1,
                        b.aaf,
                    ),
                    aaf1: a.aaf,
                    aaf2: b.aaf,
                    // Inter-chromosomal output never carries the index-identity
                    // columns (there is no anchor endpoint across chromosomes).
                    index_variant: None,
                    neighbor_variant: None,
                },
            )
        })
        .collect();

    // Non-vacuity: the signed columns must actually take both directions, and
    // the fixture must produce more than one phase string, or a signed-column
    // regression could hide behind a constant.
    let positive = oracle.values().filter(|r| r.r_signed > 0.0).count();
    let negative = oracle.values().filter(|r| r.r_signed < 0.0).count();
    assert!(
        positive > 0 && negative > 0,
        "signed columns are one-directional ({positive} positive, {negative} negative); \
         the fixture cannot catch a sign inversion"
    );
    let phases: std::collections::HashSet<&str> =
        oracle.values().map(|r| r.phase.as_str()).collect();
    assert!(
        phases.len() > 1,
        "only one distinct phase string ({phases:?}); the minor-allele referencing \
         is not being exercised"
    );
    // Both allele-frequency profiles must appear, so a mixed-profile pair really
    // does flip the minor-referenced sign relative to the ALT-referenced one.
    let distinct_aaf: std::collections::HashSet<u64> = oracle
        .values()
        .flat_map(|r| [r.aaf1.to_bits(), r.aaf2.to_bits()])
        .collect();
    assert_eq!(
        distinct_aaf.len(),
        2,
        "expected exactly the two fixture allele-frequency profiles"
    );

    let _guard = ICLD_TRANCHE_ENV_LOCK.lock().unwrap();
    for (tranche, tranche_tag) in [("1", "many"), ("100000000", "single")] {
        for threads in [1usize, 4] {
            let tag = format!("ext_{tranche_tag}_t{threads}");
            let (path, summary) = run_icld_report(
                fixture,
                tranche,
                threads,
                &tag,
                icld_oracle_config(LdMetrics::R2Dprime, true, DenseFastPath::On),
            );
            assert_eq!(summary.total_pairs, oracle.len(), "[{tag}] summary pairs");
            let emitted = read_ld_parquet_extended(&path);
            assert_eq!(emitted.len(), oracle.len(), "[{tag}] emitted row count");
            // Keyed by pair because the ICLD row order is unspecified; the
            // length check above plus this one make the key sets equal.
            let rows: HashMap<(String, String), ExtLDRow> = emitted
                .into_iter()
                .map(|r| ((r.variant1.clone(), r.variant2.clone()), r))
                .collect();
            assert_eq!(rows.len(), oracle.len(), "[{tag}] distinct pair count");
            for (key, expected) in &oracle {
                let got = rows
                    .get(key)
                    .unwrap_or_else(|| panic!("[{tag}] oracle pair {key:?} was not emitted"));
                assert!(
                    got.index_variant.is_none() && got.neighbor_variant.is_none(),
                    "[{tag}] inter-chromosomal output must not carry index-identity columns"
                );
                for (column, g, e) in [
                    ("r2", got.r2, expected.r2),
                    ("dprime", got.dprime, expected.dprime),
                    ("r_signed", got.r_signed, expected.r_signed),
                    ("dprime_signed", got.dprime_signed, expected.dprime_signed),
                    ("aaf1", got.aaf1, expected.aaf1),
                    ("aaf2", got.aaf2, expected.aaf2),
                ] {
                    assert_eq!(
                        g.to_bits(),
                        e.to_bits(),
                        "[{tag}] {column} mismatch on {key:?}: engine={g:?} oracle={e:?}"
                    );
                }
                assert_eq!(got.phase, expected.phase, "[{tag}] phase on {key:?}");
            }
        }
    }
    std::env::remove_var("EMPIROAR_ICLD_TRANCHE_VARIANTS");
}
