//! In-crate clumping tests: greedy and parallel priority-MIS must select
//! the exact same lead set and produce identical clumps, plus hand-built
//! correctness fixtures.

use std::collections::HashMap;
use std::path::Path;
use std::sync::Mutex;

use croaring::Bitmap;
use rand::rngs::StdRng;
use rand::{Rng, SeedableRng};

use crate::ld_prune::model::{PreparedVariant, VariantAggregates};
use crate::ld_prune::R2BoundSkip;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::roaring_bit_counts::calculate_ld_metrics;

use super::greedy::GreedyClumper;
use super::model::{ChromClumpContext, ChromosomeClumper};
use super::priority_mis::PriorityMisClumper;
use super::resolve::{assign_clumps, Clump};

const TOTAL_SAMPLES: u32 = 200;

/// Object-store delete: a missing object is `NotFound`, not success.
struct NotFoundOnMissingDelete {
    files: Mutex<HashMap<String, Vec<u8>>>,
    root: String,
}

impl NotFoundOnMissingDelete {
    fn new() -> Self {
        Self {
            files: Mutex::new(HashMap::new()),
            root: "mem://clump".to_string(),
        }
    }

    fn seed_from(&self, dir: &Path) {
        let mut files = self.files.lock().expect("seed");
        for entry in std::fs::read_dir(dir).expect("seed dir") {
            let entry = entry.expect("seed entry");
            if !entry.file_type().expect("type").is_file() {
                continue;
            }
            let name = entry.file_name().to_string_lossy().into_owned();
            files.insert(
                format!("{}/{name}", self.root),
                std::fs::read(entry.path()).expect("seed bytes"),
            );
        }
    }

    fn remove_object(&self, name: &str) {
        self.files
            .lock()
            .expect("remove")
            .remove(&format!("{}/{name}", self.root));
    }

    fn contains(&self, name: &str) -> bool {
        self.files
            .lock()
            .expect("contains")
            .contains_key(&format!("{}/{name}", self.root))
    }
}

impl empiroar_storage::StorageBackend for NotFoundOnMissingDelete {
    fn exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        self.file_exists(path)
    }

    fn list_directory(
        &self,
        path: &str,
    ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
        let prefix = format!("{}/", path.trim_end_matches('/'));
        let files = self.files.lock().expect("list");
        Ok(files
            .keys()
            .filter_map(|key| key.strip_prefix(&prefix))
            .filter(|name| !name.contains('/'))
            .map(str::to_string)
            .collect())
    }

    fn is_directory(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        Ok(!self.list_directory(path)?.is_empty())
    }

    fn create_dir_all(&self, _path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Ok(())
    }

    fn remove_dir_all(&self, path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        let prefix = format!("{}/", path.trim_end_matches('/'));
        self.files
            .lock()
            .expect("remove dir")
            .retain(|key, _| !key.starts_with(&prefix));
        Ok(())
    }

    fn remove_file(&self, path: &str) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        match self.files.lock().expect("delete").remove(path) {
            Some(_) => Ok(()),
            None => Err(std::io::Error::new(
                std::io::ErrorKind::NotFound,
                format!("object at {path} not found"),
            )
            .into()),
        }
    }

    fn supports_exact_file_removal(&self) -> bool {
        true
    }

    fn write_file(
        &self,
        path: &str,
        data: Vec<u8>,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        self.files
            .lock()
            .expect("write")
            .insert(path.to_string(), data);
        Ok(())
    }

    fn read_file(&self, path: &str) -> Result<Vec<u8>, Box<dyn std::error::Error + Send + Sync>> {
        self.files
            .lock()
            .expect("read")
            .get(path)
            .cloned()
            .ok_or_else(|| format!("missing {path}").into())
    }

    fn copy_file_to_local(
        &self,
        _source_path: &str,
        _destination_path: &Path,
    ) -> Result<(), Box<dyn std::error::Error + Send + Sync>> {
        Err("unused".into())
    }

    fn file_exists(&self, path: &str) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        Ok(self.files.lock().expect("exists").contains_key(path))
    }

    fn has_parquet_files(
        &self,
        path: &str,
    ) -> Result<bool, Box<dyn std::error::Error + Send + Sync>> {
        let prefix = format!("{}/", path.trim_end_matches('/'));
        Ok(self
            .files
            .lock()
            .expect("parquet")
            .keys()
            .any(|key| key.starts_with(&prefix) && key.ends_with(".parquet")))
    }

    fn join_path(&self, base: &str, component: &str) -> String {
        format!("{}/{}", base.trim_end_matches('/'), component)
    }

    fn list_all_objects_with_prefix(
        &self,
        prefix: &str,
    ) -> Result<Vec<String>, Box<dyn std::error::Error + Send + Sync>> {
        let prefix = prefix.trim_end_matches('/');
        Ok(self
            .files
            .lock()
            .expect("prefix")
            .keys()
            .filter(|key| key.starts_with(prefix))
            .cloned()
            .collect())
    }
}

fn clump_write_config(output_dir: &Path, layout: super::ClumpOutputLayout) -> super::ClumpConfig {
    super::ClumpConfig {
        genetic_data_path: String::new(),
        output_dir: output_dir.to_path_buf(),
        p1: 1e-4,
        p2: 1e-2,
        r2_threshold: 0.5,
        clump_kb: 250,
        clump_mode: super::ClumpMode::default(),
        r2_bound_skip: R2BoundSkip::Exact,
        target_chromosomes: Vec::new(),
        output_layout: layout,
        write_mode: empiroar_storage::WriteMode::Overwrite,
        sample_sets: Vec::new(),
        default_sample_ids: None,
        variant_qc: empiroar_identity::sample_set_config::SampleSetVariantQcConfig::default(),
    }
}

#[test]
fn clump_entry_checkpoint_returns_explicit_cancellation() {
    const CHILD: &str = "EMPIROAR_CLUMP_CANCEL_CHILD";
    if std::env::var_os(CHILD).is_none() {
        let status = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "ld_clump::tests::clump_entry_checkpoint_returns_explicit_cancellation",
            ])
            .env(CHILD, "1")
            .status()
            .unwrap();
        assert!(status.success());
        return;
    }
    struct Reset;
    impl Drop for Reset {
        fn drop(&mut self) {
            empiroar_core::cancel::reset_cancel();
        }
    }
    let _reset = Reset;
    empiroar_core::cancel::request_cancel();

    let err = super::check_cancelled().expect_err("cancelled clump scheduler");

    assert!(empiroar_core::cancel::is_cancelled_message(
        &err.to_string()
    ));
}

#[test]
fn clump_parameter_validation_owns_complete_domain_rule() {
    assert!(super::validate_clump_parameters(1e-4, 1.0, 0.0, 1).is_ok());
    assert!(super::validate_clump_parameters(1.0, 1.0, 1.0, 250).is_ok());
    assert!(super::validate_clump_parameters(-0.1, 1.0, 0.5, 250).is_err());
    assert!(super::validate_clump_parameters(0.01, 0.001, 0.5, 250).is_err());
    assert!(super::validate_clump_parameters(0.001, 0.01, 1.1, 250).is_err());
    assert!(super::validate_clump_parameters(0.001, 0.01, 0.5, 0).is_err());
}

/// The source selector is the single validator both the CLI and the pyo3
/// `LdClumpConfig.__init__` binding reach, so its full rule set is pinned here:
/// exactly one source, and — for `parquet_results` — the required columns plus
/// the exclusive id-vs-ref/alt id-composition choice.
#[test]
fn pvalue_source_validation_requires_one_source_and_a_complete_parquet_mapping() {
    use super::validate_clump_pvalue_source as v;

    // Exactly one source: zero or more-than-one is rejected.
    assert!(v(false, false, false, false, false, false, false, false, false).is_err());
    assert!(v(true, true, false, false, false, false, false, false, false).is_err());
    // A single non-parquet source needs no column mapping.
    assert!(v(true, false, false, false, false, false, false, false, false).is_ok());
    assert!(v(false, true, false, false, false, false, false, false, false).is_ok());

    // parquet_results with a bare mapping is guided to the id field first.
    let bare =
        v(false, false, true, false, false, false, false, false, false).expect_err("no id mapping");
    assert!(
        bare.contains("parquet_variant_id_field"),
        "bare parquet mapping must name the id field: {bare}"
    );
    // Both an id and a ref/alt column is ambiguous.
    assert!(v(false, false, true, true, true, true, true, true, true).is_err());
    // A half ref/alt pair cannot compose an id.
    assert!(v(false, false, true, false, true, false, true, true, true).is_err());
    // A complete id mapping still needs p / chrom / pos.
    let missing_chrom =
        v(false, false, true, true, false, false, true, false, true).expect_err("missing chrom");
    assert!(
        missing_chrom.contains("parquet_chrom_field"),
        "{missing_chrom}"
    );
    // A complete id mapping with every required column is accepted.
    assert!(v(false, false, true, true, false, false, true, true, true).is_ok());
    // A complete compose-id (ref+alt) mapping is likewise accepted.
    assert!(v(false, false, true, false, true, true, true, true, true).is_ok());
}

/// A p-value *threshold* of exactly 0 admits no variant, so it silently turns a
/// clumping run into a no-op rather than being a legitimate "keep everything"
/// bound the way `clump_r2 = 0.0` is. The engine's own range check has always
/// been the inclusive `[0, 1]`, but the Python binding hand-rolled `(0, 1]` and
/// rejected it; consolidating the two validators here is what makes the CLI
/// agree with that, so the exclusive lower bound is pinned on both sides.
#[test]
fn zero_p_value_thresholds_are_rejected_because_they_admit_no_variant() {
    let p1_zero = super::validate_clump_parameters(0.0, 1e-2, 0.5, 250)
        .expect_err("clump_p1 = 0 admits no lead variant");
    assert!(
        p1_zero.contains("clump_p1") && p1_zero.contains("(0.0, 1.0]"),
        "error must name the field and the half-open domain: {p1_zero}"
    );
    let p2_zero = super::validate_clump_parameters(0.0, 0.0, 0.5, 250)
        .expect_err("clump_p2 = 0 admits no clump member");
    assert!(
        p2_zero.contains("(0.0, 1.0]"),
        "error must name the half-open domain: {p2_zero}"
    );
    // The r² floor keeps its inclusive lower bound: 0.0 means "no LD gate".
    assert!(super::validate_clump_parameters(1e-4, 1e-2, 0.0, 250).is_ok());
}

fn bitmap_from(samples: &[u32]) -> Bitmap {
    let mut bm = Bitmap::new();
    for &s in samples {
        bm.add(s);
    }
    bm
}

/// Build a `PreparedVariant` from explicit carrier sets at a given
/// position. MAF is computed from the carrier counts; planes/bitsets are
/// left empty so the croaring kernel runs.
fn prepared(
    variant_id: &str,
    position: u64,
    hets: &[u32],
    alts: &[u32],
    miss: &[u32],
) -> PreparedVariant {
    let mut genotype = ETXRoaringGenotype::new(variant_id.to_string());
    genotype.hets = bitmap_from(hets);
    genotype.encoded_homs = bitmap_from(alts);
    genotype.missings = bitmap_from(miss);
    let het_ct = hets.len() as u64;
    let alt_ct = alts.len() as u64;
    let miss_ct = miss.len() as u64;
    let n_not_missing = (TOTAL_SAMPLES as u64).saturating_sub(miss_ct);
    let maf = if n_not_missing == 0 {
        0.0
    } else {
        let ac = het_ct + 2 * alt_ct;
        let total_alleles = 2 * n_not_missing;
        let aaf = ac as f64 / total_alleles as f64;
        aaf.min(1.0 - aaf)
    };
    PreparedVariant {
        genotype,
        position,
        maf,
        seq: 0,
        aggs: VariantAggregates {
            het_ct,
            alt_ct,
            miss_ct,
        },
        planes: None,
        miss_bitset: None,
        carrier_idx: None,
    }
}

/// Assign sequential seqs (variants are passed in position order).
fn with_seqs(mut variants: Vec<PreparedVariant>) -> Vec<PreparedVariant> {
    for (i, v) in variants.iter_mut().enumerate() {
        v.seq = i;
    }
    variants
}

fn run_strategy<S: ChromosomeClumper>(
    strategy: &S,
    variants: &[PreparedVariant],
    p_by_seq: &[f64],
    p1: f64,
    p2: f64,
    r2_threshold: f64,
    bp_radius: u64,
) -> (Vec<bool>, Vec<Clump>) {
    run_strategy_with_skip(
        strategy,
        variants,
        p_by_seq,
        p1,
        p2,
        r2_threshold,
        bp_radius,
        R2BoundSkip::Off,
    )
}

#[allow(clippy::too_many_arguments)]
fn run_strategy_with_skip<S: ChromosomeClumper>(
    strategy: &S,
    variants: &[PreparedVariant],
    p_by_seq: &[f64],
    p1: f64,
    p2: f64,
    r2_threshold: f64,
    bp_radius: u64,
    r2_bound_skip: R2BoundSkip,
) -> (Vec<bool>, Vec<Clump>) {
    let lead_eligible: Vec<bool> = p_by_seq.iter().map(|&p| p <= p1).collect();
    let effect_by_seq: Vec<Option<f64>> = vec![None; p_by_seq.len()];
    // The context borrows its variants (the runner hands each unit a compacted
    // view of a shared decode), so the fixture's owned vector is viewed the same
    // way here.
    let variant_refs: Vec<&PreparedVariant> = variants.iter().collect();
    let ctx = ChromClumpContext {
        chrom: "chr1",
        variants: &variant_refs,
        p_by_seq,
        effect_by_seq: &effect_by_seq,
        lead_eligible: &lead_eligible,
        total_samples: TOTAL_SAMPLES,
        bp_radius,
        r2_threshold,
        r2_bound_skip,
    };
    let leads = strategy.select_leads(&ctx);
    let resolved = assign_clumps(&ctx, &leads.is_lead, p2);
    (leads.is_lead, resolved.clumps)
}

/// Canonical comparison form for a clump set (order-independent).
fn clump_signature(clumps: &[Clump]) -> Vec<(String, Vec<(String, u64)>)> {
    let mut sig: Vec<(String, Vec<(String, u64)>)> = clumps
        .iter()
        .map(|c| {
            let mut members: Vec<(String, u64)> = c
                .members
                .iter()
                .map(|m| (m.variant_id.clone(), (m.r2 * 1e9) as u64))
                .collect();
            members.sort();
            (c.lead_variant_id.clone(), members)
        })
        .collect();
    sig.sort();
    sig
}

#[test]
fn greedy_and_parallel_agree_on_hand_built_fixture() {
    // A: most significant, correlated with B (members). D: separate signal,
    // correlated with E. C correlated with A and B but C is member-only.
    let support_ab = (0..60).collect::<Vec<_>>(); // shared carriers -> high r2
    let support_de = (80..150).collect::<Vec<_>>();
    let variants = with_seqs(vec![
        prepared("chr1:1000:A:T", 1000, &[], &support_ab, &[]),
        prepared("chr1:1100:A:T", 1100, &[], &support_ab, &[]),
        prepared("chr1:1200:A:T", 1200, &[], &support_ab, &[]),
        prepared("chr1:9000:A:T", 9000, &[], &support_de, &[]),
        prepared("chr1:9100:A:T", 9100, &[], &support_de, &[]),
    ]);
    // p: A=1e-9 (lead), B=1e-6 (lead-elig), D=1e-8 (lead), E=1e-3 (member-only),
    // C=2e-3 (member-only).
    let p_by_seq = vec![1e-9, 1e-6, 2e-3, 1e-8, 1e-3];
    let p1 = 1e-4;
    let p2 = 1e-2;
    let r2 = 0.5;
    let bp_radius = 250_000;

    let (g_leads, g_clumps) =
        run_strategy(&GreedyClumper, &variants, &p_by_seq, p1, p2, r2, bp_radius);
    let (m_leads, m_clumps) = run_strategy(
        &PriorityMisClumper,
        &variants,
        &p_by_seq,
        p1,
        p2,
        r2,
        bp_radius,
    );

    assert_eq!(g_leads, m_leads, "lead sets must match");
    assert_eq!(
        clump_signature(&g_clumps),
        clump_signature(&m_clumps),
        "clump structure must match"
    );

    // A and D are leads; B is absorbed by A (within window, high r2).
    assert!(g_leads[0], "A is a lead");
    assert!(g_leads[3], "D is a lead");
    assert!(!g_leads[1], "B is absorbed by A");
}

#[test]
fn tie_break_lower_seq_becomes_lead() {
    // Two lead-eligible variants in perfect LD with equal p-value; the
    // lower-seq (earlier position) one must be the lead in both strategies.
    let support = (0..80).collect::<Vec<_>>();
    let variants = with_seqs(vec![
        prepared("chr1:1000:A:T", 1000, &[], &support, &[]),
        prepared("chr1:1100:A:T", 1100, &[], &support, &[]),
    ]);
    let p_by_seq = vec![1e-7, 1e-7];
    let (g_leads, _) = run_strategy(
        &GreedyClumper,
        &variants,
        &p_by_seq,
        1e-4,
        1e-2,
        0.5,
        250_000,
    );
    let (m_leads, _) = run_strategy(
        &PriorityMisClumper,
        &variants,
        &p_by_seq,
        1e-4,
        1e-2,
        0.5,
        250_000,
    );
    assert_eq!(g_leads, vec![true, false]);
    assert_eq!(m_leads, vec![true, false]);
}

#[test]
fn out_of_window_variants_are_separate_leads() {
    // Two perfectly correlated significant variants 1 Mb apart with a
    // 250 kb window: neither absorbs the other.
    let support = (0..80).collect::<Vec<_>>();
    let variants = with_seqs(vec![
        prepared("chr1:1000:A:T", 1000, &[], &support, &[]),
        prepared("chr1:1001000:A:T", 1_001_000, &[], &support, &[]),
    ]);
    let p_by_seq = vec![1e-9, 1e-8];
    let (g_leads, g_clumps) = run_strategy(
        &GreedyClumper,
        &variants,
        &p_by_seq,
        1e-4,
        1e-2,
        0.5,
        250_000,
    );
    assert_eq!(g_leads, vec![true, true], "both are independent leads");
    assert!(g_clumps.iter().all(|c| c.members.is_empty()));
}

#[test]
fn fuzz_greedy_equals_priority_mis() {
    // Random genotypes + p-values across many seeds: the two strategies
    // must agree on the lead set AND the full clump structure every time.
    for seed in 0..60u64 {
        let mut rng = StdRng::seed_from_u64(seed);
        let n = rng.gen_range(2..40usize);
        let mut variants = Vec::with_capacity(n);
        let mut p_by_seq = Vec::with_capacity(n);
        let mut pos = 1000u64;
        for i in 0..n {
            pos += rng.gen_range(50..40_000u64);
            // Random carrier set; overlap drives r2.
            let carrier_ct = rng.gen_range(2..120u32);
            let start = rng.gen_range(0..(TOTAL_SAMPLES - carrier_ct));
            let alts: Vec<u32> = (start..start + carrier_ct).collect();
            variants.push(prepared(&format!("chr1:{pos}:A:T"), pos, &[], &alts, &[]));
            // p-values spread across lead / member / ignore ranges.
            let exp = rng.gen_range(1..9i32);
            p_by_seq.push(10f64.powi(-exp) * rng.gen_range(1.0..9.9));
            variants[i].seq = i;
        }
        let p1 = 1e-4;
        let p2 = 1e-2;
        let r2 = 0.2;
        let bp_radius = 100_000;

        let (g_leads, g_clumps) =
            run_strategy(&GreedyClumper, &variants, &p_by_seq, p1, p2, r2, bp_radius);
        let (m_leads, m_clumps) = run_strategy(
            &PriorityMisClumper,
            &variants,
            &p_by_seq,
            p1,
            p2,
            r2,
            bp_radius,
        );

        assert_eq!(g_leads, m_leads, "seed {seed}: lead sets diverge");
        assert_eq!(
            clump_signature(&g_clumps),
            clump_signature(&m_clumps),
            "seed {seed}: clump structure diverges"
        );

        // Sanity: the selected leads form an independent set (no two leads
        // within window with r2 > threshold).
        let lead_seqs: Vec<usize> = g_leads
            .iter()
            .enumerate()
            .filter_map(|(i, &l)| l.then_some(i))
            .collect();
        for (a_i, &a) in lead_seqs.iter().enumerate() {
            for &b in &lead_seqs[a_i + 1..] {
                let dpos = variants[b].position - variants[a].position;
                if dpos <= bp_radius {
                    let (r2_ab, _) = calculate_ld_metrics(
                        &variants[a].genotype,
                        &variants[b].genotype,
                        TOTAL_SAMPLES,
                    );
                    assert!(
                        r2_ab <= r2,
                        "seed {seed}: leads {a} and {b} conflict (r2={r2_ab})"
                    );
                }
            }
        }
    }
}

#[test]
fn removed_lead_eligible_variant_joins_a_clump() {
    // B is lead-eligible but absorbed by the more-significant A; it must
    // appear as a member of A's clump (single-claim), not vanish.
    let support = (0..80).collect::<Vec<_>>();
    let variants = with_seqs(vec![
        prepared("chr1:1000:A:T", 1000, &[], &support, &[]),
        prepared("chr1:1100:A:T", 1100, &[], &support, &[]),
    ]);
    let p_by_seq = vec![1e-9, 1e-6];
    let (leads, clumps) = run_strategy(
        &GreedyClumper,
        &variants,
        &p_by_seq,
        1e-4,
        1e-2,
        0.5,
        250_000,
    );
    assert_eq!(leads, vec![true, false]);
    assert_eq!(clumps.len(), 1);
    let members: Vec<&str> = clumps[0]
        .members
        .iter()
        .map(|m| m.variant_id.as_str())
        .collect();
    assert_eq!(members, vec!["chr1:1100:A:T"]);
}

// --- clumps parquet output ------------------------------------------------

fn clump_fixture(lead: &str, position: u64, p_value: f64, bins: super::ClumpBins) -> Clump {
    Clump {
        chrom: "chr1".to_string(),
        lead_variant_id: lead.to_string(),
        lead_position: position,
        lead_p_value: p_value,
        lead_effect_size: None,
        in_window_candidates: 7,
        members: vec![super::ClumpMember {
            variant_id: format!("{lead}_member"),
            position: position + 100,
            p_value: p_value * 10.0,
            r2: 0.81,
        }],
        bins,
    }
}

/// The user-guide column table and `LdClumpRecord` must name the exclusive
/// bands `ClumpBins::add` counts. This checks the published sentences only.
/// The counter itself is pinned by `histogram_add_uses_exclusive_half_open_bands`.
#[test]
fn clump_histogram_docs_name_the_exclusive_bins() {
    let guide = include_str!("../../../../docs/user-guide/ld.md");
    let record = include_str!("../../../../python/empiroar/empiroar/results/records/results.py");
    let rows = [
        ("nsig", "Assigned members with `p >= 0.05`"),
        ("s05", "Assigned members with `0.01 <= p < 0.05`"),
        ("s01", "Assigned members with `0.001 <= p < 0.01`"),
        ("s001", "Assigned members with `0.0001 <= p < 0.001`"),
        ("s0001", "Assigned members with `p < 0.0001`"),
    ];
    for (column, meaning) in rows {
        let row = format!("| `{column}` | `{column}` | uint32 | {meaning} |");
        assert!(guide.contains(&row), "missing histogram row: {row}");
    }
    assert!(!guide.contains("Members passing `--clump-p2`"));
    assert!(record.contains("``nsig`` is ``p >= 0.05``"));
    assert!(record.contains("``s0001`` is ``p < 0.0001``"));
    assert!(record.contains("not the count of members that passed ``--clump-p2``"));
}

/// The significance histogram is five consecutive UInt32 columns, so a
/// positional batch build would accept any permutation of them silently. This
/// pins each bin to its own column through the by-name assembly, and pins the
/// codec the shared options apply (the file was uncompressed before).
#[test]
fn clumps_parquet_round_trips_by_column_name_and_is_compressed() {
    use arrow::array::{Float64Array, StringArray, UInt32Array};
    use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

    let clumps = vec![
        clump_fixture(
            "chr1:1000:A:T",
            1000,
            1e-9,
            super::ClumpBins {
                nsig: 1,
                s05: 2,
                s01: 3,
                s001: 4,
                s0001: 5,
            },
        ),
        clump_fixture(
            "chr1:5000:C:G",
            5000,
            1e-6,
            super::ClumpBins {
                nsig: 6,
                s05: 7,
                s01: 8,
                s001: 9,
                s0001: 10,
            },
        ),
    ];

    let dir = tempfile::tempdir().expect("temp dir");
    let root = dir.path().to_string_lossy();
    let storage = empiroar_storage::create_storage_backend(&root).expect("storage");
    let written = super::write_unit_outputs(
        &super::ClumpConfig {
            genetic_data_path: String::new(),
            output_dir: dir.path().to_path_buf(),
            p1: 1e-4,
            p2: 1e-2,
            r2_threshold: 0.5,
            clump_kb: 250,
            clump_mode: super::ClumpMode::default(),
            r2_bound_skip: R2BoundSkip::Exact,
            target_chromosomes: Vec::new(),
            output_layout: super::ClumpOutputLayout::Flat,
            write_mode: empiroar_storage::WriteMode::ErrorIfExists,
            sample_sets: Vec::new(),
            default_sample_ids: None,
            variant_qc: empiroar_identity::sample_set_config::SampleSetVariantQcConfig::default(),
        },
        storage.as_ref(),
        "unit",
        "clumps",
        &clumps,
    )
    .expect("writing the clumps parquet must succeed");
    assert_eq!(written.as_deref(), Some("unit__clumps.clumps.parquet"));

    // Overwrite of a partial unit must succeed when delete of a missing object
    // is NotFound, which is what GCS returns. The local backend hides that.
    let missing_delete = NotFoundOnMissingDelete::new();
    missing_delete.seed_from(dir.path());
    std::fs::remove_file(dir.path().join("unit__clumps.clumps.tsv")).unwrap();
    missing_delete.remove_object("unit__clumps.clumps.tsv");
    let mut overwrite = clump_write_config(dir.path(), super::ClumpOutputLayout::Flat);
    overwrite.output_dir = Path::new(&missing_delete.root).to_path_buf();
    super::write_unit_outputs(&overwrite, &missing_delete, "unit", "clumps", &clumps)
        .expect("overwrite must treat a missing companion as already gone");
    assert!(
        missing_delete.contains("unit__clumps.clumps.parquet"),
        "overwrite must replace the unit parquet"
    );
    assert!(
        missing_delete.contains("unit__clumps.clumps.tsv"),
        "overwrite must write the missing companion back"
    );

    let path = dir.path().join("unit__clumps.clumps.parquet");
    let file = std::fs::File::open(&path).expect("clumps parquet must exist at the named path");
    let builder = ParquetRecordBatchReaderBuilder::try_new(file).expect("parquet reader");
    let compression = builder
        .metadata()
        .row_group(0)
        .column(0)
        .compression()
        .to_string();
    let batch = builder
        .build()
        .expect("reader")
        .next()
        .expect("one row group")
        .expect("readable batch");

    assert_eq!(batch.num_rows(), 2);
    assert_eq!(&batch.schema(), &super::make_ld_clump_schema());

    let strings = |name: &str| -> Vec<String> {
        batch
            .column_by_name(name)
            .unwrap_or_else(|| panic!("missing column {name}"))
            .as_any()
            .downcast_ref::<StringArray>()
            .expect("utf8 column")
            .iter()
            .map(|v| v.unwrap_or_default().to_string())
            .collect()
    };
    let u32s = |name: &str| -> Vec<u32> {
        batch
            .column_by_name(name)
            .unwrap_or_else(|| panic!("missing column {name}"))
            .as_any()
            .downcast_ref::<UInt32Array>()
            .expect("u32 column")
            .iter()
            .map(|v| v.expect("non-null"))
            .collect()
    };

    assert_eq!(strings("chrom"), vec!["chr1", "chr1"]);
    assert_eq!(
        strings("lead_variant_id"),
        vec!["chr1:1000:A:T", "chr1:5000:C:G"]
    );
    assert_eq!(u32s("lead_position"), vec![1000, 5000]);
    assert_eq!(u32s("in_window_candidates"), vec![7, 7]);
    assert_eq!(u32s("n_clumped"), vec![1, 1]);
    // Each histogram bin lands in its own column, in bin order.
    assert_eq!(u32s("nsig"), vec![1, 6]);
    assert_eq!(u32s("s05"), vec![2, 7]);
    assert_eq!(u32s("s01"), vec![3, 8]);
    assert_eq!(u32s("s001"), vec![4, 9]);
    assert_eq!(u32s("s0001"), vec![5, 10]);
    assert!(
        strings("members")[0].starts_with("chr1:1000:A:T_member(0.81"),
        "members list should carry id(r2) pairs, got {:?}",
        strings("members")[0]
    );

    let p_values = batch
        .column_by_name("lead_p_value")
        .expect("lead_p_value")
        .as_any()
        .downcast_ref::<Float64Array>()
        .expect("f64 column");
    assert_eq!(p_values.value(0), 1e-9);
    assert_eq!(p_values.value(1), 1e-6);

    // Only the codec survives into the footer — parquet stores no ZSTD level, so
    // a read-back reports the parse default rather than the level written with.
    assert!(
        compression.starts_with("ZSTD"),
        "ld-clump parquet was uncompressed before adopting the shared write \
         options; got {compression}"
    );
}

/// The decode budget is the group-size divisor, so a budget that ignores the
/// machine caps I/O amortization on exactly the runs that need it most. On the
/// production-like shape (~450k-sample panel, ~11k significant records on the worst
/// chromosome, 16-way job concurrency) the old flat 8 GiB default derived groups
/// of 2, meaning an 8,000-phenotype run read the panel ~4,000 times; a 128 GiB
/// node affords ~19, i.e. ~420 reads.
#[test]
fn decode_budget_scales_with_detected_ram() {
    let budget_mb = super::default_decode_memory_budget_mb();
    assert!(
        budget_mb >= super::FALLBACK_DECODE_MEMORY_BUDGET_MB,
        "the derived budget must never fall below the detection-failure fallback \
         ({} MiB); got {budget_mb} MiB",
        super::FALLBACK_DECODE_MEMORY_BUDGET_MB
    );

    // When RAM is detectable the budget must actually track it, not silently
    // pin to the fallback on a large machine.
    if let Some(total_bytes) = empiroar_runtime::run_metadata::detect_total_ram_bytes() {
        let expected_mb = (total_bytes as f64 * super::DECODE_MEMORY_BUDGET_RAM_FRACTION
            / (1024.0 * 1024.0)) as usize;
        assert_eq!(
            budget_mb,
            expected_mb.max(super::FALLBACK_DECODE_MEMORY_BUDGET_MB),
            "budget must be the RAM fraction (or the fallback floor), not a flat constant"
        );
        assert!(
            budget_mb as f64 * 1024.0 * 1024.0 <= total_bytes as f64,
            "the decode budget must not exceed total RAM"
        );
    }
}

/// Build a `PreppedUnit` carrying only what [`super::plan_decode_groups`]
/// reads: the sample set it belongs to and its worst-chromosome record count.
fn prepped_unit_with_records(
    sample_set_id: &str,
    phenotype_id: &str,
    max_chrom_records: usize,
    total_samples_for_ld: u32,
) -> super::PreppedUnit {
    super::PreppedUnit {
        sample_set_id: sample_set_id.to_string(),
        phenotype_id: phenotype_id.to_string(),
        total_samples_for_ld,
        p_by_id: std::collections::HashMap::new(),
        effect_by_id: std::collections::HashMap::new(),
        significant_records: max_chrom_records,
        max_chrom_records,
        example_variant_id: None,
        prep_started: std::time::Instant::now(),
    }
}

/// Grouping must partition — every unit in exactly one group, nothing invented,
/// nothing dropped — because a lost unit is a silently missing output file.
fn assert_is_partition(groups: &[Vec<usize>], n_units: usize) {
    let mut seen: Vec<usize> = groups.iter().flatten().copied().collect();
    seen.sort_unstable();
    assert_eq!(
        seen,
        (0..n_units).collect::<Vec<_>>(),
        "decode groups must partition the units exactly once each"
    );
    assert!(
        groups.iter().all(|g| !g.is_empty()),
        "no group may be empty: {groups:?}"
    );
}

/// A single heavy phenotype must not shrink the groups of the thousands of light
/// ones. Deriving one group size from the subset's worst unit does exactly that,
/// and on a heavy-tailed phenome-wide run it collapses the shared decode back to
/// a per-unit decode. Packing sizes each group by its own worst member instead.
#[test]
fn decode_groups_pack_by_budget_so_one_outlier_does_not_shrink_every_group() {
    // 1 outlier + 63 light units, 5k-sample subset so the cap is generous.
    let mut prepped = vec![prepped_unit_with_records("s1", "outlier", 4_000_000, 5_000)];
    prepped
        .extend((0..63).map(|i| prepped_unit_with_records("s1", &format!("light{i}"), 500, 5_000)));
    let members: Vec<usize> = (0..prepped.len()).collect();

    let groups = super::plan_decode_groups("s1", &members, &prepped, 5_000, 16);
    assert_is_partition(&groups, prepped.len());

    // The outlier is heaviest, so it sorts first and lands alone (or nearly so).
    let outlier_group = groups
        .iter()
        .find(|g| g.contains(&0))
        .expect("the outlier is in some group");
    assert!(
        outlier_group.len() <= 2,
        "the heaviest unit must sit in a small group; got {} members",
        outlier_group.len()
    );

    // The light units must NOT inherit the outlier's constraint.
    let largest = groups.iter().map(Vec::len).max().unwrap_or(0);
    assert!(
        largest >= 32,
        "light units must still pack into large groups despite the outlier; largest \
         group was {largest} of {} units",
        prepped.len()
    );
    assert!(
        groups.len() < 8,
        "packing must not degenerate into many tiny groups; got {} groups",
        groups.len()
    );
}

/// The same shape under global-worst sizing is the bug this replaces: one size
/// for the whole subset, derived from `cap / worst_over_all_members`, so the
/// outlier's constraint is charged to every light unit too.
#[test]
fn global_worst_sizing_wastes_most_of_the_budget_on_light_units() {
    let samples = 5_000.0;
    let cap_records = (32.0 * 1024.0 * 1024.0 * 1024.0)
        / (16.0 * samples * super::DECODE_BYTES_PER_SAMPLE_PER_VARIANT);
    let global_worst = 4_000_000.0;
    let light = 500.0;

    let global_worst_size = (cap_records / global_worst).floor().max(1.0);
    let light_only_size = (cap_records / light).floor().max(1.0);
    assert!(
        global_worst_size <= 4.0,
        "the outlier must force a tiny uniform size (that is the premise); got \
         {global_worst_size}"
    );
    assert!(
        light_only_size / global_worst_size >= 1_000.0,
        "the light units could have packed {light_only_size} to a group but \
         global-worst sizing allows only {global_worst_size} — that discarded \
         headroom is what packing recovers"
    );
}

/// Packing must respect the budget: a group's member count times its worst
/// member's records is what one in-flight job holds resident.
#[test]
fn decode_groups_respect_the_resident_record_cap() {
    let samples: u32 = 450_000;
    let concurrency = 16;
    let budget_mb = super::default_decode_memory_budget_mb() as f64;
    let cap_records = (budget_mb * 1024.0 * 1024.0)
        / (concurrency as f64 * samples as f64 * super::DECODE_BYTES_PER_SAMPLE_PER_VARIANT);

    // A spread wide enough that a single size cannot fit all of them well.
    let sizes = [120_000usize, 60_000, 11_000, 9_000, 4_000, 1_500, 800, 400];
    let prepped: Vec<super::PreppedUnit> = (0..64)
        .map(|i| prepped_unit_with_records("s1", &format!("p{i}"), sizes[i % sizes.len()], samples))
        .collect();
    let members: Vec<usize> = (0..prepped.len()).collect();

    let groups = super::plan_decode_groups("s1", &members, &prepped, samples, concurrency);
    assert_is_partition(&groups, prepped.len());

    for group in &groups {
        let worst = group
            .iter()
            .map(|&i| prepped[i].max_chrom_records)
            .max()
            .unwrap_or(0);
        let resident = group.len() as f64 * worst as f64;
        // A single unit is always admitted even if it alone exceeds the cap —
        // the alternative is refusing to clump it at all.
        assert!(
            group.len() == 1 || resident <= cap_records,
            "group of {} x worst {worst} records = {resident:.0} exceeds the \
             {cap_records:.0}-record cap",
            group.len()
        );
    }
}

/// Group composition must be reproducible across runs: the partition is part of
/// how work is scheduled, and a nondeterministic one makes performance
/// regressions impossible to bisect.
#[test]
fn decode_group_packing_is_deterministic() {
    let samples: u32 = 100_000;
    // Deliberate ties in max_chrom_records, which is where an unstable sort
    // would show up.
    let prepped: Vec<super::PreppedUnit> = (0..40)
        .map(|i| prepped_unit_with_records("s1", &format!("p{i}"), 1_000 * (i % 4 + 1), samples))
        .collect();
    let members: Vec<usize> = (0..prepped.len()).collect();

    let first = super::plan_decode_groups("s1", &members, &prepped, samples, 8);
    for _ in 0..4 {
        assert_eq!(
            super::plan_decode_groups("s1", &members, &prepped, samples, 8),
            first,
            "packing must be deterministic, ties included"
        );
    }
    assert_is_partition(&first, prepped.len());
}

/// The exact r² bound skip is output-identical for both clumpers on non-HWE,
/// missing-free genotypes, including the issue #927 hom-alt vs het singleton
/// pair (r² = 1) that the old haplotype MAF bound skipped at `clump_r2 0.5`.
#[test]
fn clumps_are_identical_with_the_r2_bound_skip_on_and_off() {
    let range = |lo: u32, hi: u32| (lo..hi).collect::<Vec<_>>();
    let variants = with_seqs(vec![
        prepared("chr1:1000:A:T", 1000, &[], &[7], &[]),
        prepared("chr1:1100:A:T", 1100, &[7], &[], &[]),
        prepared("chr1:1200:A:T", 1200, &range(0, 100), &[], &[]),
        prepared(
            "chr1:1300:A:T",
            1300,
            &range(20, 120),
            &range(120, 140),
            &[],
        ),
        prepared("chr1:1400:A:T", 1400, &range(0, 90), &range(90, 100), &[]),
        prepared("chr1:1500:A:T", 1500, &[3, 4], &[5], &[]),
    ]);
    let p_by_seq = [1e-9, 1e-3, 1e-8, 1e-7, 1e-6, 1e-5];
    for r2 in [0.2, 0.5, 0.9] {
        for (label, on, off) in [
            (
                "greedy",
                run_strategy_with_skip(
                    &GreedyClumper,
                    &variants,
                    &p_by_seq,
                    1e-4,
                    1e-2,
                    r2,
                    1_000,
                    R2BoundSkip::Exact,
                ),
                run_strategy_with_skip(
                    &GreedyClumper,
                    &variants,
                    &p_by_seq,
                    1e-4,
                    1e-2,
                    r2,
                    1_000,
                    R2BoundSkip::Off,
                ),
            ),
            (
                "priority_mis",
                run_strategy_with_skip(
                    &PriorityMisClumper,
                    &variants,
                    &p_by_seq,
                    1e-4,
                    1e-2,
                    r2,
                    1_000,
                    R2BoundSkip::Exact,
                ),
                run_strategy_with_skip(
                    &PriorityMisClumper,
                    &variants,
                    &p_by_seq,
                    1e-4,
                    1e-2,
                    r2,
                    1_000,
                    R2BoundSkip::Off,
                ),
            ),
        ] {
            assert_eq!(on.0, off.0, "{label} leads differ at r2={r2}");
            assert_eq!(
                clump_signature(&on.1),
                clump_signature(&off.1),
                "{label} clumps differ at r2={r2}"
            );
        }
    }
    let (_, clumps) = run_strategy_with_skip(
        &GreedyClumper,
        &variants,
        &p_by_seq,
        1e-4,
        1e-2,
        0.5,
        1_000,
        R2BoundSkip::Exact,
    );
    let lead = clumps
        .iter()
        .find(|c| c.lead_variant_id == "chr1:1000:A:T")
        .expect("singleton hom-alt lead");
    assert!(
        lead.members.iter().any(|m| m.variant_id == "chr1:1100:A:T"),
        "r2 = 1 het partner must join the hom-alt lead's clump"
    );
}

/// `fast` matches `off` for both clumpers on variants with missing calls,
/// including a structural pair: the lead is missing exactly where its
/// partner carries its extra hets, so r² = 1 over the jointly called
/// samples while own-called frequencies suggest ≈ 0.17.
#[test]
fn clumps_with_missing_calls_are_identical_with_the_fast_skip_and_off() {
    let range = |lo: u32, hi: u32| (lo..hi).collect::<Vec<_>>();
    let variants = with_seqs(vec![
        prepared("chr1:1000:A:T", 1000, &range(0, 10), &[], &range(10, 60)),
        prepared("chr1:1100:A:T", 1100, &range(0, 60), &[], &[]),
        prepared(
            "chr1:1200:A:T",
            1200,
            &range(100, 160),
            &[],
            &range(180, 185),
        ),
        prepared("chr1:1300:A:T", 1300, &[3, 4], &[5], &range(170, 172)),
        prepared(
            "chr1:1400:A:T",
            1400,
            &range(60, 150),
            &range(150, 160),
            &[],
        ),
    ]);
    let p_by_seq = [1e-9, 1e-3, 1e-8, 1e-7, 1e-6];
    for r2 in [0.2, 0.5, 0.9] {
        let run = |strategy: &dyn Fn(R2BoundSkip) -> (Vec<bool>, Vec<Clump>), label: &str| {
            let (fast, off) = (strategy(R2BoundSkip::Fast), strategy(R2BoundSkip::Off));
            assert_eq!(fast.0, off.0, "{label} leads differ at r2={r2}");
            assert_eq!(
                clump_signature(&fast.1),
                clump_signature(&off.1),
                "{label} clumps differ at r2={r2}"
            );
            fast.1
        };
        let greedy = run(
            &|skip| {
                run_strategy_with_skip(
                    &GreedyClumper,
                    &variants,
                    &p_by_seq,
                    1e-4,
                    1e-2,
                    r2,
                    1_000,
                    skip,
                )
            },
            "greedy",
        );
        run(
            &|skip| {
                run_strategy_with_skip(
                    &PriorityMisClumper,
                    &variants,
                    &p_by_seq,
                    1e-4,
                    1e-2,
                    r2,
                    1_000,
                    skip,
                )
            },
            "priority_mis",
        );
        let lead = greedy
            .iter()
            .find(|c| c.lead_variant_id == "chr1:1000:A:T")
            .expect("structural lead");
        assert!(
            lead.members.iter().any(|m| m.variant_id == "chr1:1100:A:T"),
            "r2 = 1 structural partner must join the lead's clump at r2={r2}"
        );
    }
}
