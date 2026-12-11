//! Stream a synthetic multi-ancestry cohort into a `.roar` dataset.
//!
//! The overlap this generator writes is a property of this example.
//! Production convert assigns each sample one call, so PLINK, VCF, BGEN, and
//! PGEN ingest cannot put one index in two bitmaps.
//!
//! Each variant draws its own seed, so batches are deterministic and safe to
//! produce in parallel. Carriers are placed by geometric skipping, so the
//! cost is proportional to the number of carriers rather than the number of
//! samples. Ancestries are striped across roaring containers in the stored
//! order, so a small set occupies every container. A later
//! `convert --from roar` with `--sample-set-config` is what groups them.
//!
//! ```text
//! cargo run --release -p empiroar-convert --example ancestry_cohort_fixture -- \
//!     --output /tmp/cohort
//! ```

use std::fs;
use std::io;
use std::path::PathBuf;
use std::sync::Arc;

use clap::Parser;
use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genotype_parquet_write::GenotypeShardWriteOptions;
use empiroar_genotype_io::parquet_utils::{
    make_genotypes_schema, write_chrom_partitions_with_mappings, write_metadata_file,
    DatasetCodingMetadata, GenotypeBatch, GenotypeBatchSource, OrientedVariantRow,
    ParquetSerializingSource,
};
use polars::prelude::*;

const ANCESTRY_NAMES: [&str; 6] = ["anc260k", "anc80k", "anc50k", "anc30k", "anc20k", "anc10k"];
const DEFAULT_SIZES: [usize; 6] = [260_000, 80_000, 50_000, 30_000, 20_000, 10_000];

#[derive(Parser, Debug)]
struct Args {
    /// Directory that receives the `.roar` dataset and the sidecar files.
    #[arg(long)]
    output: PathBuf,

    /// Variant count. The default is the benchmark scale.
    #[arg(long, default_value_t = 200_000)]
    n_variants: usize,

    /// Override the six ancestry sizes, comma-separated. The default is
    /// `260000,80000,50000,30000,20000,10000`.
    #[arg(long)]
    ancestry_sizes: Option<String>,

    /// Balding-Nichols F_ST.
    #[arg(long, default_value_t = 0.01)]
    fst: f64,

    /// Fraction of variants drawn from the rare MAF bin.
    #[arg(long, default_value_t = 0.5)]
    rare_frac: f64,

    /// Fraction of variants drawn from the low-frequency MAF bin.
    #[arg(long, default_value_t = 0.3)]
    low_frac: f64,

    /// Per-sample missingness rate.
    #[arg(long, default_value_t = 0.01)]
    missingness: f64,

    /// Seed for the interleave and the per-variant draws.
    #[arg(long, default_value_t = 1)]
    seed: u64,

    /// Rows per parquet row group.
    #[arg(long, default_value_t = 1000)]
    rows_per_batch: usize,
}

fn main() -> Result<(), Box<dyn std::error::Error>> {
    let args = Args::parse();
    let sizes = parse_sizes(args.ancestry_sizes.as_deref())?;
    let n_samples: usize = sizes.iter().sum();
    let assignment = interleave(&sizes, args.seed);
    fs::create_dir_all(&args.output)?;

    write_sample_sidecars(&args.output, &assignment, n_samples)?;
    write_covariates(&args.output, &assignment, args.seed)?;
    write_phenotypes(&args.output, &assignment, args.seed)?;

    let source = AncestryCohortSource {
        n_variants: args.n_variants,
        assignment: Arc::new(assignment),
        fst: args.fst,
        rare_frac: args.rare_frac,
        low_frac: args.low_frac,
        missingness: args.missingness,
        seed: args.seed,
    };
    let serializing = ParquetSerializingSource::new(source);
    let schema = make_genotypes_schema();
    let options = GenotypeShardWriteOptions {
        rows_per_batch: args.rows_per_batch,
        ..GenotypeShardWriteOptions::default()
    };
    let roar = args.output.join("cohort.roar");
    fs::create_dir_all(&roar)?;
    let written = write_chrom_partitions_with_mappings(
        roar.to_str().expect("output path"),
        "chr1",
        0,
        schema,
        &serializing,
        &options,
    )?;
    write_metadata_file(
        roar.to_str().expect("output path"),
        &serializing,
        written.rows_written,
        "synthetic ancestry cohort",
        DatasetCodingMetadata::default(),
    )?;
    println!(
        "wrote {} variants x {} samples to {}",
        written.rows_written,
        n_samples,
        roar.display()
    );
    Ok(())
}

fn parse_sizes(raw: Option<&str>) -> Result<[usize; 6], Box<dyn std::error::Error>> {
    let Some(raw) = raw else {
        return Ok(DEFAULT_SIZES);
    };
    let parsed: Vec<usize> = raw
        .split(',')
        .map(|part| part.trim().parse::<usize>())
        .collect::<Result<_, _>>()?;
    if parsed.len() != 6 {
        return Err(format!("expected 6 ancestry sizes, got {}", parsed.len()).into());
    }
    let mut sizes = [0usize; 6];
    sizes.copy_from_slice(&parsed);
    Ok(sizes)
}

/// Stripe each ancestry across every roaring container.
///
/// Free master indices are visited in container-stride order, then dealt to
/// the ancestries in a deterministic rotation. An unordered layout therefore
/// puts every ancestry in every container the master occupies. A later
/// `convert --from roar` with `--sample-set-config` is what groups a set
/// into a few containers. `assignment[i]` is the ancestry of master index `i`.
fn interleave(sizes: &[usize; 6], seed: u64) -> Vec<u8> {
    const CONTAINER_WIDTH: usize = 1 << 16;
    let n: usize = sizes.iter().sum();
    let mut assignment = vec![u8::MAX; n];
    let mut order = [0u8, 1, 2, 3, 4, 5];
    let shift = (seed % 6) as usize;
    order.rotate_left(shift);
    // Free master indices, visited in container-stride order.
    let stride = CONTAINER_WIDTH % n;
    let mut free = Vec::with_capacity(n);
    if stride == 0 {
        free.extend(0..n);
    } else {
        let mut seen = vec![false; n];
        let mut cursor = (seed as usize) % n;
        while free.len() < n {
            if !seen[cursor] {
                seen[cursor] = true;
                free.push(cursor);
            }
            cursor = (cursor + CONTAINER_WIDTH) % n;
            // A residue class is exhausted when the stride returns to a seen
            // index. Step one and continue. Each index is pushed once.
            if seen[cursor] && free.len() < n {
                cursor = (cursor + 1) % n;
            }
        }
    }
    let mut offset = 0usize;
    for &ancestry in &order {
        let count = sizes[ancestry as usize];
        for slot in &free[offset..offset + count] {
            assignment[*slot] = ancestry;
        }
        offset += count;
    }
    debug_assert!(assignment.iter().all(|ancestry| *ancestry < 6));
    assignment
}

fn write_sample_sidecars(output: &PathBuf, assignment: &[u8], n_samples: usize) -> io::Result<()> {
    let mut lines = vec![String::new(); 6];
    for (index, &ancestry) in assignment.iter().enumerate() {
        lines[ancestry as usize].push_str(&format!("S{index}\n"));
    }
    let mut config = String::new();
    for (ancestry, name) in ANCESTRY_NAMES.iter().enumerate() {
        let path = output.join(format!("{name}.txt"));
        fs::write(&path, &lines[ancestry])?;
        config.push_str(&format!(
            "{{\"sample_set_id\":\"{name}\",\"sample_set_ids\":\"{}\"}}\n",
            path.display()
        ));
    }
    fs::write(output.join("sample_sets.jsonl"), config)?;
    fs::write(
        output.join("manifest.txt"),
        format!("n_samples={n_samples}\n"),
    )?;
    Ok(())
}

fn write_covariates(
    output: &PathBuf,
    assignment: &[u8],
    seed: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    // Four centroids on a simplex, plus noise, so a Hilbert order over
    // PC1-PC4 groups an ancestry without making the covariates constant.
    const CENTROIDS: [[f64; 4]; 6] = [
        [1.0, 0.0, 0.0, 0.0],
        [0.0, 1.0, 0.0, 0.0],
        [0.0, 0.0, 1.0, 0.0],
        [0.0, 0.0, 0.0, 1.0],
        [0.5, 0.5, 0.0, 0.0],
        [0.0, 0.5, 0.5, 0.0],
    ];
    let n = assignment.len();
    let mut ids = Vec::with_capacity(n);
    let mut pcs = [Vec::new(), Vec::new(), Vec::new(), Vec::new()];
    let mut age = Vec::with_capacity(n);
    let mut sex = Vec::with_capacity(n);
    for (index, &ancestry) in assignment.iter().enumerate() {
        ids.push(format!("S{index}"));
        let mut rng = Xs64::new(seed ^ ((index as u64 + 1) * 0x9E37_79B9_7F4A_7C15));
        for (pc, values) in pcs.iter_mut().enumerate() {
            let noise = (rng.unit() - 0.5) * 0.05;
            values.push(CENTROIDS[ancestry as usize][pc] + noise);
        }
        age.push(20.0 + rng.unit() * 60.0);
        sex.push(if rng.next() & 1 == 0 { 0.0 } else { 1.0 });
    }
    let mut frame = df!(
        "person_id" => ids,
        "PC1" => pcs[0].clone(),
        "PC2" => pcs[1].clone(),
        "PC3" => pcs[2].clone(),
        "PC4" => pcs[3].clone(),
        "age" => age,
        "sex" => sex,
    )?;
    let path = output.join("covariates.parquet");
    let file = std::fs::File::create(path)?;
    ParquetWriter::new(file).finish(&mut frame)?;
    Ok(())
}

fn write_phenotypes(
    output: &PathBuf,
    assignment: &[u8],
    seed: u64,
) -> Result<(), Box<dyn std::error::Error>> {
    let n = assignment.len();
    let mut ids = Vec::with_capacity(n);
    let mut bt = Vec::with_capacity(n);
    let mut qt = Vec::with_capacity(n);
    for index in 0..n {
        ids.push(format!("S{index}"));
        let mut rng = Xs64::new(seed ^ ((index as u64 + 1) * 0xBF58_476D_1CE4_E5B9));
        bt.push(if rng.unit() < 0.2 { 1.0 } else { 0.0 });
        qt.push(rng.unit() * 2.0 - 1.0);
    }
    let mut frame = df!(
        "person_id" => ids,
        "bt1" => bt,
        "qt1" => qt,
    )?;
    let path = output.join("phenotypes.parquet");
    let file = std::fs::File::create(path)?;
    ParquetWriter::new(file).finish(&mut frame)?;
    Ok(())
}

struct AncestryCohortSource {
    n_variants: usize,
    assignment: Arc<Vec<u8>>,
    fst: f64,
    rare_frac: f64,
    low_frac: f64,
    missingness: f64,
    seed: u64,
}

impl GenotypeBatchSource for AncestryCohortSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        if chrom != "chr1" || start >= self.n_variants {
            return Ok(GenotypeBatch::new(Vec::new()));
        }
        let end = (start + count).min(self.n_variants);
        let mut rows = Vec::with_capacity(end - start);
        for variant in start..end {
            rows.push(self.variant_row(variant));
        }
        Ok(GenotypeBatch::new(rows))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        vec!["chr1".to_string()]
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        if chrom == "chr1" {
            self.n_variants
        } else {
            0
        }
    }

    fn get_sample_ids(&self) -> Vec<String> {
        (0..self.assignment.len())
            .map(|index| format!("S{index}"))
            .collect()
    }
}

impl AncestryCohortSource {
    fn variant_row(&self, variant: usize) -> OrientedVariantRow {
        let mut rng = Xs64::new(self.seed ^ ((variant as u64 + 1) * 0xD1B5_4A32_D192_ED03));
        let p = self.ancestral_frequency(&mut rng);
        let mut frequencies = [0.0f64; 6];
        for (ancestry, frequency) in frequencies.iter_mut().enumerate() {
            *frequency = balding_nichols(p, self.fst, &mut rng);
            let _ = ancestry;
        }
        let mut hets = Bitmap::new();
        let mut encoded_homs = Bitmap::new();
        let mut missings = Bitmap::new();
        // Geometric skip within each ancestry. The stored order stripes each
        // set across containers, so the skip walks that ancestry's positions
        // rather than a contiguous range.
        let mut positions: [Vec<u32>; 6] = Default::default();
        for (index, &ancestry) in self.assignment.iter().enumerate() {
            positions[ancestry as usize].push(index as u32);
        }
        for (ancestry, members) in positions.iter().enumerate() {
            place_carriers(
                members,
                frequencies[ancestry],
                self.missingness,
                &mut rng,
                &mut hets,
                &mut encoded_homs,
                &mut missings,
            );
        }
        // The three bitmaps are disjoint by construction. This stays on the
        // fixture writer: a serialize-time intersection would run on every
        // genotype write, and test fixtures intentionally overlap indexes.
        debug_assert!(
            hets.and_cardinality(&encoded_homs) == 0
                && hets.and_cardinality(&missings) == 0
                && encoded_homs.and_cardinality(&missings) == 0,
            "ancestry fixture genotype bitmaps must be disjoint"
        );
        let genotype = ETXRoaringGenotype::from_bitmaps(
            format!("chr1:{}:A:G", variant + 1),
            hets,
            encoded_homs,
            missings,
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        );
        OrientedVariantRow::provisional_plink(
            "chr1".to_string(),
            (variant + 1) as u32,
            format!("chr1:{}:A:G", variant + 1),
            "G".to_string(),
            "A".to_string(),
            genotype,
        )
    }

    fn ancestral_frequency(&self, rng: &mut Xs64) -> f64 {
        let draw = rng.unit();
        if draw < self.rare_frac {
            0.001 + rng.unit() * 0.004
        } else if draw < self.rare_frac + self.low_frac {
            0.01 + rng.unit() * 0.04
        } else {
            0.05 + rng.unit() * 0.45
        }
    }
}

/// Place het / hom-alt / missing calls by one geometric walk.
///
/// Carrier probability is `p_het + p_hom + p_missing` under the same HWE
/// weights as before: missing with probability `missingness`, otherwise a
/// heterozygote with probability `2p(1-p)` and an alternate homozygote with
/// probability `p^2`. Each carrier is assigned to exactly one class by a
/// second uniform draw weighted by those three probabilities, so one index
/// cannot land in two bitmaps. Non-carriers are not scanned.
fn place_carriers(
    members: &[u32],
    frequency: f64,
    missingness: f64,
    rng: &mut Xs64,
    hets: &mut Bitmap,
    encoded_homs: &mut Bitmap,
    missings: &mut Bitmap,
) {
    let p = frequency.clamp(1e-8, 1.0 - 1e-8);
    let p_missing = missingness.clamp(0.0, 0.5);
    let p_het = (1.0 - p_missing) * 2.0 * p * (1.0 - p);
    let p_hom = (1.0 - p_missing) * p * p;
    let p_carrier = p_het + p_hom + p_missing;
    if p_carrier <= 0.0 || members.is_empty() {
        return;
    }
    if p_carrier >= 1.0 {
        for &member in members {
            assign_class(
                member,
                rng.unit(),
                p_het,
                p_hom,
                p_carrier,
                hets,
                encoded_homs,
                missings,
            );
        }
        return;
    }
    let log_keep = (1.0 - p_carrier).ln();
    let mut cursor = 0usize;
    while cursor < members.len() {
        let gap = geometric_gap(rng.unit(), log_keep);
        cursor += gap;
        if cursor >= members.len() {
            break;
        }
        assign_class(
            members[cursor],
            rng.unit(),
            p_het,
            p_hom,
            p_carrier,
            hets,
            encoded_homs,
            missings,
        );
        cursor += 1;
    }
}

fn assign_class(
    member: u32,
    draw: f64,
    p_het: f64,
    p_hom: f64,
    p_carrier: f64,
    hets: &mut Bitmap,
    encoded_homs: &mut Bitmap,
    missings: &mut Bitmap,
) {
    let threshold = draw * p_carrier;
    if threshold < p_het {
        hets.add(member);
    } else if threshold < p_het + p_hom {
        encoded_homs.add(member);
    } else {
        missings.add(member);
    }
}

fn geometric_gap(unit: f64, log_keep: f64) -> usize {
    let u = unit.clamp(1e-12, 1.0 - 1e-12);
    (u.ln() / log_keep).floor() as usize
}

/// Balding-Nichols: ancestry frequency ~ Beta(p(1-F)/F, (1-p)(1-F)/F).
fn balding_nichols(p: f64, fst: f64, rng: &mut Xs64) -> f64 {
    let f = fst.clamp(1e-6, 0.5);
    let p = p.clamp(1e-6, 1.0 - 1e-6);
    let alpha = p * (1.0 - f) / f;
    let beta = (1.0 - p) * (1.0 - f) / f;
    beta_sample(alpha, beta, rng).clamp(1e-6, 1.0 - 1e-6)
}

fn beta_sample(alpha: f64, beta: f64, rng: &mut Xs64) -> f64 {
    let x = gamma_sample(alpha, rng);
    let y = gamma_sample(beta, rng);
    x / (x + y)
}

/// Marsaglia-Tsang gamma for shape >= 1, with the boost for shape < 1.
fn gamma_sample(shape: f64, rng: &mut Xs64) -> f64 {
    if shape < 1.0 {
        let boosted = gamma_sample(shape + 1.0, rng);
        return boosted * rng.unit().powf(1.0 / shape);
    }
    let d = shape - 1.0 / 3.0;
    let c = 1.0 / (9.0 * d).sqrt();
    loop {
        let z = normal(rng);
        let v = (1.0 + c * z).powi(3);
        if v <= 0.0 {
            continue;
        }
        let u = rng.unit();
        if u < 1.0 - 0.0331 * z.powi(4) || u.ln() < 0.5 * z * z + d * (1.0 - v + v.ln()) {
            return d * v;
        }
    }
}

fn normal(rng: &mut Xs64) -> f64 {
    let u: f64 = rng.unit().clamp(1e-12, 1.0 - 1e-12);
    let v: f64 = rng.unit().clamp(1e-12, 1.0 - 1e-12);
    (-2.0 * u.ln()).sqrt() * (2.0 * std::f64::consts::PI * v).cos()
}

struct Xs64(u64);

impl Xs64 {
    fn new(seed: u64) -> Self {
        Self(seed | 1)
    }

    fn next(&mut self) -> u64 {
        let mut x = self.0;
        x ^= x << 13;
        x ^= x >> 7;
        x ^= x << 17;
        self.0 = x;
        x
    }

    fn unit(&mut self) -> f64 {
        (self.next() >> 11) as f64 / (1u64 << 53) as f64
    }
}

#[cfg(test)]
mod disjoint_bitmap_tests {
    use super::{place_carriers, Xs64};
    use croaring::Bitmap;

    fn assert_disjoint(hets: &Bitmap, encoded_homs: &Bitmap, missings: &Bitmap, label: &str) {
        assert_eq!(
            hets.and_cardinality(encoded_homs),
            0,
            "{label}: het ∩ hom-alt"
        );
        assert_eq!(hets.and_cardinality(missings), 0, "{label}: het ∩ missing");
        assert_eq!(
            encoded_homs.and_cardinality(missings),
            0,
            "{label}: hom-alt ∩ missing"
        );
    }

    /// Independent walks over the same member list put one index in more than
    /// one bitmap. The fixture writer must not: allele counts add hom-alt and
    /// het, while PLINK export overwrites in a different order.
    #[test]
    fn place_carriers_bitmaps_are_disjoint_and_nonempty() {
        const N: u32 = 5_000;
        const VARIANTS: usize = 20;
        let members: Vec<u32> = (0..N).collect();
        let mut saw_het = false;
        let mut saw_hom = false;
        let mut saw_missing = false;
        for variant in 0..VARIANTS {
            let mut rng =
                Xs64::new(0x9760_u64 ^ ((variant as u64 + 1).wrapping_mul(0x9E37_79B9_7F4A_7C15)));
            let mut hets = Bitmap::new();
            let mut encoded_homs = Bitmap::new();
            let mut missings = Bitmap::new();
            place_carriers(
                &members,
                0.3,
                0.05,
                &mut rng,
                &mut hets,
                &mut encoded_homs,
                &mut missings,
            );
            assert_disjoint(
                &hets,
                &encoded_homs,
                &missings,
                &format!("variant {variant}"),
            );
            saw_het |= !hets.is_empty();
            saw_hom |= !encoded_homs.is_empty();
            saw_missing |= !missings.is_empty();
        }
        assert!(saw_het, "het class never placed");
        assert!(saw_hom, "hom-alt class never placed");
        assert!(saw_missing, "missing class never placed");
    }

    /// Every member is a carrier when the three class probabilities sum to at
    /// least 1. Each index still lands in exactly one bitmap, and the three
    /// cardinalities add up to the member count.
    ///
    /// Frequency 1 clamps just below 1, so the hom-alt weight dominates and a
    /// short draw can miss het entirely. The class split is locked on a
    /// balanced frequency in the test below; this branch only has to be
    /// exhaustive and exclusive.
    #[test]
    fn place_carriers_assigns_every_member_exactly_once_when_carrier_probability_is_one() {
        let members: Vec<u32> = (0..64).collect();
        let mut rng = Xs64::new(0x9761);
        let mut hets = Bitmap::new();
        let mut encoded_homs = Bitmap::new();
        let mut missings = Bitmap::new();
        place_carriers(
            &members,
            1.0,
            0.2,
            &mut rng,
            &mut hets,
            &mut encoded_homs,
            &mut missings,
        );
        assert_disjoint(&hets, &encoded_homs, &missings, "p_carrier >= 1");
        let placed = hets.cardinality() + encoded_homs.cardinality() + missings.cardinality();
        assert_eq!(placed, members.len() as u64);
        assert!(placed > 0);
    }

    #[test]
    fn place_carriers_places_nothing_for_an_empty_list_or_a_zero_frequency() {
        let members: Vec<u32> = (0..32).collect();
        let mut rng = Xs64::new(0x9762);
        let mut hets = Bitmap::new();
        let mut encoded_homs = Bitmap::new();
        let mut missings = Bitmap::new();
        place_carriers(
            &[],
            0.3,
            0.05,
            &mut rng,
            &mut hets,
            &mut encoded_homs,
            &mut missings,
        );
        place_carriers(
            &members,
            0.0,
            0.0,
            &mut rng,
            &mut hets,
            &mut encoded_homs,
            &mut missings,
        );
        assert_eq!(hets.cardinality(), 0);
        assert_eq!(encoded_homs.cardinality(), 0);
        assert_eq!(missings.cardinality(), 0);
    }

    /// `missingness == 0` still splits het and hom-alt. A rare frequency still
    /// places carriers, and still places none of them in two bitmaps.
    #[test]
    fn place_carriers_keeps_classes_exclusive_at_the_probability_edges() {
        let members: Vec<u32> = (0..2_000).collect();
        let mut rng = Xs64::new(0x9763);
        let mut hets = Bitmap::new();
        let mut encoded_homs = Bitmap::new();
        let mut missings = Bitmap::new();
        place_carriers(
            &members,
            0.3,
            0.0,
            &mut rng,
            &mut hets,
            &mut encoded_homs,
            &mut missings,
        );
        assert_disjoint(&hets, &encoded_homs, &missings, "missingness 0");
        assert_eq!(missings.cardinality(), 0);
        assert!(hets.cardinality() > 0);
        assert!(encoded_homs.cardinality() > 0);

        hets.clear();
        encoded_homs.clear();
        missings.clear();
        place_carriers(
            &members,
            1e-4,
            0.0,
            &mut rng,
            &mut hets,
            &mut encoded_homs,
            &mut missings,
        );
        assert_disjoint(&hets, &encoded_homs, &missings, "rare frequency");
        assert_eq!(missings.cardinality(), 0);
        assert!(
            hets.cardinality() + encoded_homs.cardinality() > 0,
            "rare frequency placed no carriers"
        );
    }
}
