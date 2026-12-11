//! Time sample-remap kernels against the production `apply_to_genotype`.
//!
//! Not part of `cargo test`. No production call site changes.
//!
//! ```text
//! cargo run --release --example sample_remap_bench --features remap-bench -- --smoke
//! cargo run --release --example sample_remap_bench --features remap-bench -- --output /tmp/remap.json
//! ```
//!
//! Scale (the default, without `--smoke`): 2_000_000 samples, 20_000 variants,
//! keep fractions 0.75 and 0.10, three shapes (MAF 0.001, MAF 0.2, missingness
//! 0.02). Each shape runs twice. The production arm calls
//! `CachedSampleFilter::apply_to_genotype`. `--all-kernels` also times the
//! rank candidates. The scale run that selected the bit-walk left them off:
//! on the 8,192-sample smoke they were slower, and a 2M rank pass did not
//! return inside the scale budget.
//!
//! Each kernel records wall time and the same RSS summary production writes
//! under `--resource-profile`: min, max, and mean resident GiB sampled while
//! that kernel runs. VmHWM before and after is the process high-water mark,
//! which only rises, so it is not a per-kernel peak.
//!
//! Writes checksums, timings, and the memory profile. Does not write the
//! synthetic id list.

use std::env;
use std::fs;
use std::hint::black_box;
use std::io::{BufRead, BufReader};
use std::time::{Duration, Instant};

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::CachedSampleFilter;
use empiroar_identity::sample_utils::SampleIndex;
use empiroar_runtime::resource_profile::{ResourceProfileConfig, ResourceProfileSession};
use empiroar_runtime::run_metadata::ResourceProfileSummary;

const CONTAINER_SPAN: u32 = 1 << 16;

#[derive(Clone, Copy)]
enum Shape {
    Maf { maf: f64 },
    Missingness { rate: f64 },
}

impl Shape {
    fn name(self) -> &'static str {
        match self {
            Shape::Maf { maf } if maf < 0.01 => "maf_0.001",
            Shape::Maf { .. } => "maf_0.2",
            Shape::Missingness { .. } => "missingness_0.02",
        }
    }
}

struct Config {
    samples: usize,
    variants: usize,
    keep_fractions: Vec<f64>,
    shapes: Vec<Shape>,
    repeats: usize,
    output: Option<String>,
    /// Kernels to time. The scale default is the production arm plus the
    /// bit-walk oracle. `--all-kernels` adds the rank candidates.
    kernels: Vec<&'static str>,
}

struct KernelRow {
    kernel: &'static str,
    wall_ns_per_variant: f64,
    vm_hwm_before_kib: u64,
    vm_hwm_after_kib: u64,
    /// RSS samples taken while this kernel ran. `None` when the sampler
    /// recorded nothing, which a sub-100ms smoke arm can do.
    memory: Option<ResourceProfileSummary>,
    cardinality_checksum: u64,
    sample_positions: Vec<u32>,
    matches_bit_walk: bool,
}

/// Same floor as `ResourceProfiler::start`. Shorter than this and the
/// sampler can miss a kernel that returns before the first tick.
const PROFILE_INTERVAL: Duration = Duration::from_millis(100);

fn main() {
    let config = parse_args();
    let mut rows = Vec::new();
    for &keep_fraction in &config.keep_fractions {
        let (filter, keep) = build_filter(config.samples, keep_fraction);
        let container_ranks = container_rank_table(&filter);
        for &shape in &config.shapes {
            let genotypes = build_genotypes(config.samples, config.variants, shape);
            let oracle = remap_all(&genotypes, |genotype| {
                apply_bit_walk(&filter, genotype);
            });
            let oracle_checksum = checksum(&oracle);
            let oracle_sample = sample_positions(&oracle);
            for repeat in 0..config.repeats {
                for &kernel in &config.kernels {
                    let row = time_kernel(
                        kernel,
                        &genotypes,
                        &filter,
                        &keep,
                        &container_ranks,
                        &oracle_checksum,
                        &oracle_sample,
                    );
                    println!(
                        "repeat={repeat} keep={keep_fraction} shape={} kernel={} ns_per_variant={:.1} hwm_before_kib={} hwm_after_kib={} rss_min_gib={} rss_max_gib={} rss_mean_gib={} checksum={} match={}",
                        shape.name(),
                        row.kernel,
                        row.wall_ns_per_variant,
                        row.vm_hwm_before_kib,
                        row.vm_hwm_after_kib,
                        memory_field(row.memory.as_ref(), |profile| profile.mem_resident_min_gib),
                        memory_field(row.memory.as_ref(), |profile| profile.mem_resident_max_gib),
                        memory_field(row.memory.as_ref(), |profile| profile.mem_resident_mean_gib),
                        row.cardinality_checksum,
                        row.matches_bit_walk,
                    );
                    if !row.matches_bit_walk {
                        eprintln!("kernel {kernel} diverged from the bit-walk");
                        std::process::exit(1);
                    }
                    rows.push(format!(
                        "{{\"repeat\":{repeat},\"keep_fraction\":{keep_fraction},\"shape\":\"{}\",\"kernel\":\"{}\",\"wall_ns_per_variant\":{:.3},\"vm_hwm_before_kib\":{},\"vm_hwm_after_kib\":{},\"memory_profile\":{},\"cardinality_checksum\":{},\"sample_positions\":{:?},\"matches_bit_walk\":{}}}",
                        shape.name(),
                        row.kernel,
                        row.wall_ns_per_variant,
                        row.vm_hwm_before_kib,
                        row.vm_hwm_after_kib,
                        memory_profile_json(row.memory.as_ref()),
                        row.cardinality_checksum,
                        row.sample_positions,
                        row.matches_bit_walk,
                    ));
                }
            }
        }
    }
    let json = format!("[\n{}\n]\n", rows.join(",\n"));
    match &config.output {
        Some(path) => fs::write(path, json).expect("write bench json"),
        None => {
            let path = "/tmp/sample_remap_bench.json";
            fs::write(path, &json).expect("write bench json");
            println!("wrote {path}");
        }
    }
}

fn parse_args() -> Config {
    let args: Vec<String> = env::args().skip(1).collect();
    let smoke = args.iter().any(|arg| arg == "--smoke");
    let all_kernels = args.iter().any(|arg| arg == "--all-kernels");
    let kernels: Vec<&'static str> = if all_kernels {
        vec![
            "bit_walk",
            "rank_keep",
            "drop_then_rank",
            "container_rank",
            "production",
        ]
    } else {
        vec!["bit_walk", "production"]
    };
    let mut output = None;
    let mut index = 0;
    while index < args.len() {
        if args[index] == "--output" {
            output = args.get(index + 1).cloned();
            index += 2;
            continue;
        }
        index += 1;
    }
    if smoke {
        Config {
            samples: 8_192,
            variants: 64,
            keep_fractions: vec![0.75],
            shapes: vec![
                Shape::Maf { maf: 0.001 },
                Shape::Maf { maf: 0.2 },
                Shape::Missingness { rate: 0.02 },
            ],
            repeats: 1,
            output,
            kernels,
        }
    } else {
        Config {
            samples: 2_000_000,
            variants: 20_000,
            keep_fractions: vec![0.75, 0.10],
            shapes: vec![
                Shape::Maf { maf: 0.001 },
                Shape::Maf { maf: 0.2 },
                Shape::Missingness { rate: 0.02 },
            ],
            repeats: 2,
            output,
            kernels,
        }
    }
}

fn build_filter(samples: usize, keep_fraction: f64) -> (CachedSampleFilter, Bitmap) {
    let ids: Vec<String> = (0..samples).map(|index| format!("s{index}")).collect();
    let master = SampleIndex::from_owned(ids.clone());
    let kept: Vec<String> = ids
        .iter()
        .enumerate()
        .filter(|(index, _)| (*index as f64) / (samples as f64) < keep_fraction)
        .map(|(_, id)| id.clone())
        .collect();
    let filter = CachedSampleFilter::new(&kept, &master);
    let keep = filter.keep_bitmap().clone();
    (filter, keep)
}

fn build_genotypes(samples: usize, variants: usize, shape: Shape) -> Vec<ETXRoaringGenotype> {
    let mut genotypes = Vec::with_capacity(variants);
    for variant in 0..variants {
        let mut genotype = ETXRoaringGenotype::new(format!("v{variant}"));
        match shape {
            Shape::Maf { maf } => {
                // Heterozygote carriers at about 2 * maf, spaced so a sparse
                // MAF stays an array container and a common MAF fills runs.
                let stride = ((1.0 / (2.0 * maf)).round() as usize).max(1);
                let mut index = variant % stride;
                while index < samples {
                    genotype.hets.add(index as u32);
                    index += stride;
                }
            }
            Shape::Missingness { rate } => {
                let stride = ((1.0 / rate).round() as usize).max(1);
                let mut index = variant % stride;
                while index < samples {
                    genotype.missings.add(index as u32);
                    index += stride;
                }
                // A handful of scattered carriers so the three containers are
                // not all the same shape.
                genotype.hets.add((variant % samples) as u32);
                if samples > 3 {
                    genotype.encoded_homs.add(((variant * 17) % samples) as u32);
                }
            }
        }
        genotypes.push(genotype);
    }
    genotypes
}

fn time_kernel(
    kernel: &str,
    genotypes: &[ETXRoaringGenotype],
    filter: &CachedSampleFilter,
    keep: &Bitmap,
    container_ranks: &[u32],
    oracle_checksum: &u64,
    oracle_sample: &[u32],
) -> KernelRow {
    let hwm_before = vm_hwm_kib();
    // Production's `--resource-profile` sampler. It records RSS while this
    // kernel runs, which VmHWM cannot: the high-water mark never falls, so a
    // later kernel inherits the earlier peak.
    let profile = ResourceProfileSession::start(ResourceProfileConfig {
        enabled: true,
        interval: PROFILE_INTERVAL,
        output_timeseries_path: None,
    });
    let started = Instant::now();
    let remapped = remap_all(genotypes, |genotype| match kernel {
        "bit_walk" => apply_bit_walk(filter, genotype),
        "rank_keep" => apply_rank_keep(keep, genotype),
        "drop_then_rank" => apply_drop_then_rank(keep, genotype),
        "container_rank" => apply_container_rank(filter, container_ranks, genotype),
        "production" => filter.apply_to_genotype(genotype),
        _ => unreachable!("unknown kernel"),
    });
    let elapsed = started.elapsed();
    let memory = profile.finish().summary;
    let hwm_after = vm_hwm_kib();
    let cardinality_checksum = checksum(&remapped);
    let sample_positions = sample_positions(&remapped);
    // Touch the result so the compiler cannot delete the remap.
    black_box(cardinality_checksum);
    KernelRow {
        kernel: match kernel {
            "bit_walk" => "bit_walk",
            "rank_keep" => "rank_keep",
            "drop_then_rank" => "drop_then_rank",
            "container_rank" => "container_rank",
            "production" => "production",
            _ => "unknown",
        },
        wall_ns_per_variant: elapsed.as_nanos() as f64 / genotypes.len() as f64,
        vm_hwm_before_kib: hwm_before,
        vm_hwm_after_kib: hwm_after,
        memory,
        cardinality_checksum,
        sample_positions: sample_positions.clone(),
        matches_bit_walk: cardinality_checksum == *oracle_checksum
            && sample_positions == oracle_sample
            && containers_equal(&remapped, genotypes, filter),
    }
}

fn remap_all(
    genotypes: &[ETXRoaringGenotype],
    mut apply: impl FnMut(&mut ETXRoaringGenotype),
) -> Vec<ETXRoaringGenotype> {
    let mut out = Vec::with_capacity(genotypes.len());
    for genotype in genotypes {
        let mut cloned = genotype.clone();
        apply(&mut cloned);
        out.push(cloned);
    }
    out
}

/// Bit-walk oracle, copied from `reindex_bitmap_inplace`. The production arm
/// below calls `apply_to_genotype`, so a later edit of that function cannot
/// drift from the measured checksum.
fn apply_bit_walk(filter: &CachedSampleFilter, genotype: &mut ETXRoaringGenotype) {
    let mapping = filter.index_mapping();
    reindex_walk(&mut genotype.hets, mapping);
    reindex_walk(&mut genotype.encoded_homs, mapping);
    reindex_walk(&mut genotype.missings, mapping);
}

fn reindex_walk(bitmap: &mut Bitmap, mapping: &[u32]) {
    if bitmap.cardinality() == 0 {
        return;
    }
    let mut buffer = Vec::new();
    for old_idx in bitmap.iter() {
        let new_idx = mapping[old_idx as usize];
        if new_idx != CachedSampleFilter::DROPPED {
            buffer.push(new_idx);
        }
    }
    bitmap.clear();
    if !buffer.is_empty() {
        bitmap.add_many(&buffer);
    }
}

fn apply_rank_keep(keep: &Bitmap, genotype: &mut ETXRoaringGenotype) {
    rank_one(&mut genotype.hets, keep);
    rank_one(&mut genotype.encoded_homs, keep);
    rank_one(&mut genotype.missings, keep);
}

fn rank_one(bitmap: &mut Bitmap, keep: &Bitmap) {
    if bitmap.cardinality() == 0 {
        return;
    }
    let mut buffer = Vec::new();
    for old_idx in bitmap.iter() {
        if keep.contains(old_idx) {
            let new_idx = keep.rank(old_idx) - 1;
            buffer.push(new_idx as u32);
        }
    }
    bitmap.clear();
    if !buffer.is_empty() {
        bitmap.add_many(&buffer);
    }
}

fn apply_drop_then_rank(keep: &Bitmap, genotype: &mut ETXRoaringGenotype) {
    drop_then_rank_one(&mut genotype.hets, keep);
    drop_then_rank_one(&mut genotype.encoded_homs, keep);
    drop_then_rank_one(&mut genotype.missings, keep);
}

fn drop_then_rank_one(bitmap: &mut Bitmap, keep: &Bitmap) {
    if bitmap.cardinality() == 0 {
        return;
    }
    bitmap.and_inplace(keep);
    if bitmap.cardinality() == 0 {
        return;
    }
    let mut buffer = Vec::with_capacity(bitmap.cardinality() as usize);
    for old_idx in bitmap.iter() {
        buffer.push((keep.rank(old_idx) - 1) as u32);
    }
    bitmap.clear();
    bitmap.add_many(&buffer);
}

fn container_rank_table(filter: &CachedSampleFilter) -> Vec<u32> {
    let mapping = filter.index_mapping();
    let containers = mapping.len().div_ceil(CONTAINER_SPAN as usize);
    let mut ranks = vec![0u32; containers];
    let mut kept_below = 0u32;
    for (container, slot) in ranks.iter_mut().enumerate() {
        *slot = kept_below;
        let start = container * CONTAINER_SPAN as usize;
        let end = (start + CONTAINER_SPAN as usize).min(mapping.len());
        for &new_idx in &mapping[start..end] {
            if new_idx != CachedSampleFilter::DROPPED {
                kept_below += 1;
            }
        }
    }
    ranks
}

fn apply_container_rank(
    filter: &CachedSampleFilter,
    container_ranks: &[u32],
    genotype: &mut ETXRoaringGenotype,
) {
    let mapping = filter.index_mapping();
    container_one(&mut genotype.hets, mapping, container_ranks);
    container_one(&mut genotype.encoded_homs, mapping, container_ranks);
    container_one(&mut genotype.missings, mapping, container_ranks);
}

fn container_one(bitmap: &mut Bitmap, mapping: &[u32], container_ranks: &[u32]) {
    if bitmap.cardinality() == 0 {
        return;
    }
    let mut buffer = Vec::new();
    let mut kept_through = 0u32;
    let mut scanned_through = 0u32;
    let mut current_container = u32::MAX;
    for old_idx in bitmap.iter() {
        let container = old_idx / CONTAINER_SPAN;
        if container != current_container {
            kept_through = 0;
            scanned_through = container * CONTAINER_SPAN;
            current_container = container;
        }
        // Walk the keep-mapping from the last scanned index up to this bit.
        // Set bits are sparse; the walk covers only the gap, and the hot
        // prefix table stays one u32 per 2^16 container.
        let start = scanned_through as usize;
        let end = old_idx as usize;
        for &mapped in &mapping[start..=end] {
            if mapped != CachedSampleFilter::DROPPED {
                kept_through += 1;
            }
        }
        scanned_through = old_idx + 1;
        if mapping[end] != CachedSampleFilter::DROPPED {
            buffer.push(container_ranks[container as usize] + kept_through - 1);
        }
    }
    bitmap.clear();
    if !buffer.is_empty() {
        bitmap.add_many(&buffer);
    }
}

fn checksum(genotypes: &[ETXRoaringGenotype]) -> u64 {
    let mut sum = 0u64;
    for genotype in genotypes {
        sum = sum.wrapping_add(genotype.hets.cardinality());
        sum = sum.wrapping_add(genotype.encoded_homs.cardinality());
        sum = sum.wrapping_add(genotype.missings.cardinality());
    }
    sum
}

fn sample_positions(genotypes: &[ETXRoaringGenotype]) -> Vec<u32> {
    let mut positions = Vec::new();
    for genotype in genotypes.iter().take(8) {
        for bitmap in [&genotype.hets, &genotype.encoded_homs, &genotype.missings] {
            for (seen, value) in bitmap.iter().enumerate() {
                if seen >= 4 {
                    break;
                }
                positions.push(value);
            }
        }
    }
    positions
}

/// Full container iteration on a handful of variants. Cardinality alone is
/// not the equality check the issue requires.
fn containers_equal(
    remapped: &[ETXRoaringGenotype],
    originals: &[ETXRoaringGenotype],
    filter: &CachedSampleFilter,
) -> bool {
    let check = originals.len().min(4);
    for index in 0..check {
        let mut expected = originals[index].clone();
        apply_bit_walk(filter, &mut expected);
        let got = &remapped[index];
        if !bitmap_eq(&got.hets, &expected.hets)
            || !bitmap_eq(&got.encoded_homs, &expected.encoded_homs)
            || !bitmap_eq(&got.missings, &expected.missings)
        {
            return false;
        }
    }
    true
}

fn bitmap_eq(left: &Bitmap, right: &Bitmap) -> bool {
    left.iter().eq(right.iter())
}

fn memory_field(
    profile: Option<&ResourceProfileSummary>,
    field: impl Fn(&ResourceProfileSummary) -> f64,
) -> String {
    profile
        .map(|profile| format!("{:.3}", field(profile)))
        .unwrap_or_else(|| "none".to_string())
}

/// JSON object matching `ResourceProfileSummary`. `null` when the sampler
/// recorded no point for this kernel.
fn memory_profile_json(profile: Option<&ResourceProfileSummary>) -> String {
    let Some(profile) = profile else {
        return "null".to_string();
    };
    format!(
        "{{\"mem_resident_min_gib\":{:.6},\"mem_resident_max_gib\":{:.6},\"mem_resident_mean_gib\":{:.6},\"cpu_min_pct\":{:.3},\"cpu_max_pct\":{:.3},\"cpu_mean_pct\":{:.3}}}",
        profile.mem_resident_min_gib,
        profile.mem_resident_max_gib,
        profile.mem_resident_mean_gib,
        profile.cpu_min_pct,
        profile.cpu_max_pct,
        profile.cpu_mean_pct,
    )
}

fn vm_hwm_kib() -> u64 {
    let Ok(file) = fs::File::open("/proc/self/status") else {
        return 0;
    };
    for line in BufReader::new(file).lines().map_while(Result::ok) {
        if let Some(rest) = line.strip_prefix("VmHWM:") {
            let digits: String = rest.chars().filter(|ch| ch.is_ascii_digit()).collect();
            return digits.parse().unwrap_or(0);
        }
    }
    0
}
