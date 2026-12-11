use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::fs;
use std::hash::{Hash, Hasher};
use std::path::Path;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::DatasetGenotypeCoding;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;

const DEFAULT_SEED: u64 = 0x9E37_79B9_7F4A_7C15;

/// Parsed inputs for one fixture generation run.
///
/// Sample IDs and variant IDs are already resolved so the core logic is
/// decoupled from FAM / variant-list file parsing (which stays a CLI concern).
struct FixtureInputs {
    input_roar: String,
    output_roar: String,
    variant_ids: HashSet<String>,
    pop_sample_ids: Vec<String>,
    threads: usize,
    rows_per_batch: usize,
    batches_per_file: usize,
    seed: u64,
}

/// Cell / variant counts emitted for CLI reporting and test assertions.
struct FixtureSummary {
    variant_count: usize,
    sample_count: usize,
    total_cells: u64,
    missing_cells: u64,
}

struct Config {
    input_roar: String,
    output_roar: String,
    variant_list: String,
    pop_fam: String,
    threads: usize,
    rows_per_batch: usize,
    batches_per_file: usize,
    seed: u64,
}

fn parse_required_flag(args: &[String], key: &str) -> Result<String, Box<dyn Error>> {
    let mut i = 0usize;
    while i + 1 < args.len() {
        if args[i] == key {
            return Ok(args[i + 1].clone());
        }
        i += 1;
    }
    Err(format!("Missing required flag {}", key).into())
}

fn parse_optional_flag<T: std::str::FromStr>(
    args: &[String],
    key: &str,
) -> Result<Option<T>, Box<dyn Error>>
where
    <T as std::str::FromStr>::Err: std::fmt::Display,
{
    let mut i = 0usize;
    while i + 1 < args.len() {
        if args[i] == key {
            let parsed = args[i + 1]
                .parse::<T>()
                .map_err(|e| format!("Failed to parse {} value '{}': {}", key, args[i + 1], e))?;
            return Ok(Some(parsed));
        }
        i += 1;
    }
    Ok(None)
}

fn parse_args() -> Result<Config, Box<dyn Error>> {
    let args: Vec<String> = std::env::args().collect();
    if args.len() == 1 || args.iter().any(|a| a == "-h" || a == "--help") {
        println!("Generate pop1 ~50% missingness ROAR fixture.");
        println!();
        println!("Usage:");
        println!(
            "  {} --input-roar IN.roar --output-roar OUT.roar --variant-list VARIANTS.tsv --pop-fam POP1.fam [--threads 8] [--rows-per-batch 1000] [--batches-per-file 10] [--seed {}]",
            args.first().map_or("generate_missing50_fixture", String::as_str),
            DEFAULT_SEED
        );
        std::process::exit(0);
    }

    Ok(Config {
        input_roar: parse_required_flag(&args, "--input-roar")?,
        output_roar: parse_required_flag(&args, "--output-roar")?,
        variant_list: parse_required_flag(&args, "--variant-list")?,
        pop_fam: parse_required_flag(&args, "--pop-fam")?,
        threads: parse_optional_flag::<usize>(&args, "--threads")?.unwrap_or(8),
        rows_per_batch: parse_optional_flag::<usize>(&args, "--rows-per-batch")?.unwrap_or(1000),
        batches_per_file: parse_optional_flag::<usize>(&args, "--batches-per-file")?.unwrap_or(10),
        seed: parse_optional_flag::<u64>(&args, "--seed")?.unwrap_or(DEFAULT_SEED),
    })
}

fn load_variant_set(path: &str) -> Result<HashSet<String>, Box<dyn Error>> {
    let txt = fs::read_to_string(path)?;
    let mut out = HashSet::new();
    for raw in txt.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let first = line.split_whitespace().next().unwrap_or("");
        if !first.is_empty() {
            out.insert(first.to_string());
        }
    }
    if out.is_empty() {
        return Err(format!("Variant list '{}' had no variant IDs", path).into());
    }
    Ok(out)
}

fn load_pop_sample_ids_from_fam(path: &str) -> Result<Vec<String>, Box<dyn Error>> {
    let txt = fs::read_to_string(path)?;
    let mut ids = Vec::new();
    for raw in txt.lines() {
        let line = raw.trim();
        if line.is_empty() || line.starts_with('#') {
            continue;
        }
        let parts: Vec<&str> = line.split_whitespace().collect();
        if parts.len() < 2 {
            return Err(format!("Malformed FAM row in '{}': {}", path, line).into());
        }
        ids.push(parts[1].to_string());
    }
    if ids.is_empty() {
        return Err(format!("No sample IDs found in FAM '{}'", path).into());
    }
    Ok(ids)
}

fn should_mask_missing(seed: u64, variant_id: &str, sample_id: &str) -> bool {
    let mut hasher = std::collections::hash_map::DefaultHasher::new();
    seed.hash(&mut hasher);
    variant_id.hash(&mut hasher);
    sample_id.hash(&mut hasher);
    (hasher.finish() & 1) == 0
}

/// Generate the fixture: select variants, decode each source row to parquet-ALT
/// against the full source cohort, then subset to `pop_sample_ids` and inject
/// deterministic ~50% missingness on the non-missing cells.
fn run(inputs: &FixtureInputs) -> Result<FixtureSummary, Box<dyn Error>> {
    let parent = Path::new(&inputs.output_roar)
        .parent()
        .ok_or("Could not resolve output parent directory")?;
    if !parent.as_os_str().is_empty() && !parent.exists() {
        fs::create_dir_all(parent)?;
    }
    if Path::new(&inputs.output_roar).exists() {
        fs::remove_dir_all(&inputs.output_roar)?;
    }

    let repo = ParquetGenotypeRepository::new(&inputs.input_roar)?;
    let source_reference_used = repo.metadata.reference_used;
    let master_n_samples = repo.metadata.sample_ids.len() as u32;
    // Source storage-tier contract: drives the decode of each row to
    // parquet-ALT before subsetting, so orientation semantics are resolved
    // against the full source cohort (not the population subset).
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        source_reference_used,
    );

    let mut old_index_by_sample_id = HashMap::new();
    for (idx, sid) in repo.metadata.sample_ids.iter().enumerate() {
        old_index_by_sample_id.insert(sid.as_str(), idx as u32);
    }

    let mut old_indices = Vec::with_capacity(inputs.pop_sample_ids.len());
    for sid in &inputs.pop_sample_ids {
        let idx = old_index_by_sample_id
            .get(sid.as_str())
            .ok_or_else(|| format!("Sample '{}' (from pop FAM) not found in input ROAR", sid))?;
        old_indices.push(*idx);
    }

    let mut filtered_genotypes: Vec<ETXRoaringGenotype> = Vec::new();
    let mut total_cells: u64 = 0;
    let mut missing_cells: u64 = 0;
    let mut decode_scratch = ETXRoaringGenotype::new(String::new());

    let stream = repo.query().all_variants(1000).stream()?;
    for chunk in stream {
        let chunk = chunk?;
        for g in chunk {
            if !inputs.variant_ids.contains(g.variant_id.as_str()) {
                continue;
            }
            // Decode-before-subset: recover parquet-ALT carriers against the
            // full source cohort. `decoded` bitmaps are canonical (hom-ALT in
            // `encoded_homs`, hom-REF implicit), so the subset below is
            // orientation-independent.
            let decoded = coding
                .alt_coded_for_analysis(&g, master_n_samples, &mut decode_scratch)
                .map_err(|e| {
                    format!(
                        "Genotype coding mismatch for variant {}: {}",
                        g.variant_id, e
                    )
                })?;
            let decoded = decoded.genotype();

            let mut out = ETXRoaringGenotype::new(g.variant_id.clone());
            for (new_idx, old_idx) in old_indices.iter().enumerate() {
                let new_idx_u32 = new_idx as u32;
                let base_missing = decoded.missings.contains(*old_idx);
                let forced_missing = if base_missing {
                    false
                } else {
                    should_mask_missing(inputs.seed, &g.variant_id, &inputs.pop_sample_ids[new_idx])
                };
                let is_missing = base_missing || forced_missing;
                total_cells += 1;
                if is_missing {
                    out.missings.add(new_idx_u32);
                    missing_cells += 1;
                } else if decoded.hets.contains(*old_idx) {
                    out.hets.add(new_idx_u32);
                } else if decoded.encoded_homs.contains(*old_idx) {
                    out.encoded_homs.add(new_idx_u32);
                }
            }
            filtered_genotypes.push(out);
        }
    }

    if filtered_genotypes.is_empty() {
        return Err("No variants selected for fixture output".into());
    }

    let variant_count = filtered_genotypes.len();
    // Every row was decoded to parquet-ALT above, so the output is canonical
    // Tier C (`minor_allele_encoded=false`, no per-row `encoded_allele_flip`).
    // Carrying a source Tier-A/B flip across the subset boundary would be
    // unsound: the flip complement is cohort-relative, and after re-indexing to
    // a population subset the `minor_allele_encoded` invariant no longer holds.
    // `reference_used` describes allele labels (unchanged by the subset) and is
    // preserved from the source. Stamping via the builder avoids a post-hoc
    // metadata rewrite.
    ParquetGenotypeRepository::build_dataset(&filtered_genotypes, inputs.pop_sample_ids.clone())
        .output_path(&inputs.output_roar)
        .description("pop1 fixture with deterministic ~50% genotype missingness")
        .rows_per_batch(inputs.rows_per_batch)
        .batches_per_file(inputs.batches_per_file)
        .threads(inputs.threads)
        .coding(DatasetCodingMetadata::new(
            source_reference_used,
            false,
            None,
        ))
        .build()?;

    Ok(FixtureSummary {
        variant_count,
        sample_count: inputs.pop_sample_ids.len(),
        total_cells,
        missing_cells,
    })
}

fn main() -> Result<(), Box<dyn Error>> {
    let cfg = parse_args()?;

    let inputs = FixtureInputs {
        variant_ids: load_variant_set(&cfg.variant_list)?,
        pop_sample_ids: load_pop_sample_ids_from_fam(&cfg.pop_fam)?,
        input_roar: cfg.input_roar,
        output_roar: cfg.output_roar,
        threads: cfg.threads,
        rows_per_batch: cfg.rows_per_batch,
        batches_per_file: cfg.batches_per_file,
        seed: cfg.seed,
    };

    let summary = run(&inputs)?;

    let missing_rate = if summary.total_cells == 0 {
        0.0
    } else {
        summary.missing_cells as f64 / summary.total_cells as f64
    };

    println!("Fixture generated successfully");
    println!("  output_roar: {}", inputs.output_roar);
    println!("  samples: {}", summary.sample_count);
    println!("  variants: {}", summary.variant_count);
    println!("  total_cells: {}", summary.total_cells);
    println!("  missing_cells: {}", summary.missing_cells);
    println!("  missing_rate: {:.6}", missing_rate);
    println!("  seed: {}", inputs.seed);

    Ok(())
}

#[cfg(test)]
mod tests {
    use super::*;
    use empiroar_genotype_io::parquet_utils::parse_parquet_dataset_metadata;

    /// Write a small input `.roar` whose per-row orientation flags come from the
    /// supplied genotypes, then stamp the dataset-level coding contract that
    /// production convert would attach.
    fn write_input_roar(
        dir: &Path,
        name: &str,
        genotypes: &[ETXRoaringGenotype],
        sample_ids: Vec<String>,
        minor_allele_encoded: bool,
        reference_used: bool,
    ) -> String {
        let roar_dir = dir.join(name);
        let roar = roar_dir.to_str().unwrap().to_string();
        ParquetGenotypeRepository::build_dataset(genotypes, sample_ids)
            .output_path(&roar)
            .description("fixture unit-test input")
            .rows_per_batch(10)
            .batches_per_file(1)
            .build()
            .expect("build input roar");

        let metadata_path = roar_dir.join("metadata.json");
        let bytes = fs::read(&metadata_path).unwrap();
        // The fixture bin only ever reads local datasets, so the local
        // backend satisfies the parse's inference contract.
        let mut metadata = parse_parquet_dataset_metadata(
            bytes,
            &roar,
            &empiroar_storage::LocalStorageBackend::new(),
        )
        .unwrap();
        metadata.minor_allele_encoded = minor_allele_encoded;
        metadata.reference_used = reference_used;
        fs::write(
            &metadata_path,
            serde_json::to_vec_pretty(&metadata).unwrap(),
        )
        .unwrap();
        roar
    }

    fn genotype_with(
        variant_id: &str,
        hets: &[u32],
        encoded_homs: &[u32],
        missings: &[u32],
    ) -> ETXRoaringGenotype {
        let mut g = ETXRoaringGenotype::new(variant_id.to_string());
        for &i in hets {
            g.hets.add(i);
        }
        for &i in encoded_homs {
            g.encoded_homs.add(i);
        }
        for &i in missings {
            g.missings.add(i);
        }
        g
    }

    /// Class of a decoded parquet-ALT genotype for one sample.
    #[derive(Debug, PartialEq, Eq)]
    enum Call {
        HomRef,
        Het,
        HomAlt,
        Missing,
    }

    fn read_single_variant(roar: &str) -> (ETXRoaringGenotype, bool, u32) {
        let repo = ParquetGenotypeRepository::new(roar).unwrap();
        let minor = repo.metadata.minor_allele_encoded;
        let master = repo.metadata.sample_ids.len() as u32;
        let mut variants = repo.query().all_variants(1000).collect_all().unwrap();
        assert_eq!(variants.len(), 1, "expected exactly one fixture variant");
        (variants.remove(0), minor, master)
    }

    /// Decode a stored genotype to parquet-ALT and classify one sample, matching
    /// the contract a downstream consumer would apply.
    fn decoded_call(
        g: &ETXRoaringGenotype,
        minor_allele_encoded: bool,
        master_n_samples: u32,
        sample: u32,
    ) -> Call {
        let mut scratch = ETXRoaringGenotype::new(String::new());
        let decoded = DatasetGenotypeCoding::from_dataset_metadata(minor_allele_encoded, false)
            .alt_coded_for_analysis(g, master_n_samples, &mut scratch)
            .expect("decode");
        let decoded = decoded.genotype();
        if decoded.missings.contains(sample) {
            Call::Missing
        } else if decoded.hets.contains(sample) {
            Call::Het
        } else if decoded.encoded_homs.contains(sample) {
            Call::HomAlt
        } else {
            Call::HomRef
        }
    }

    /// Expected call for a subset sample given the source truth, accounting for
    /// deterministic forced missingness.
    fn expected_subset_call(
        source_truth: Call,
        seed: u64,
        variant_id: &str,
        sample_id: &str,
    ) -> Call {
        if source_truth == Call::Missing {
            return Call::Missing;
        }
        if should_mask_missing(seed, variant_id, sample_id) {
            Call::Missing
        } else {
            source_truth
        }
    }

    /// Tier-A flip input: `minor_allele_encoded=true`, ALT is major so the
    /// stored `encoded_homs` slot holds hom-REF (minor) samples and the true
    /// ALT homozygotes are implicit. Decode-before-subset must recover the ALT
    /// homozygotes for the population subset regardless of subset allele
    /// frequency.
    #[test]
    fn tier_a_flip_roundtrip_preserves_calls_and_emits_tier_c() {
        let tmp = tempfile::tempdir().unwrap();
        let variant_id = "chr1:100:A:G";
        // Source truth (parquet-ALT), 4 samples: S0 het, S1/S2 hom-ALT, S3 hom-REF.
        // ALT count = 5/8 -> ALT major -> Tier-A flip storage: complement of
        // (hets u alt_homs u missings) = {S3} stored in encoded_homs slot.
        let mut encoded = genotype_with(variant_id, &[0], &[3], &[]);
        encoded.set_encoded_allele_is_alt(true);
        encoded.set_encoded_allele_flip(true);
        let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
        let input = write_input_roar(
            tmp.path(),
            "tier_a.roar",
            std::slice::from_ref(&encoded),
            sample_ids,
            true,
            false,
        );

        // Source truth classes indexed by old sample index.
        let source_truth = |old_idx: u32| match old_idx {
            0 => Call::Het,
            1 | 2 => Call::HomAlt,
            3 => Call::HomRef,
            _ => unreachable!(),
        };

        // Subset keeps an ALT-hom (S1) and the hom-REF (S3): within this subset
        // ALT is no longer the major allele, stressing cohort-relative flip.
        let pop_sample_ids = vec!["S1".to_string(), "S3".to_string()];
        let old_for_new = [1u32, 3u32];
        let seed = 42u64;
        let output = tmp
            .path()
            .join("tier_a_out.roar")
            .to_str()
            .unwrap()
            .to_string();

        let summary = run(&FixtureInputs {
            input_roar: input,
            output_roar: output.clone(),
            variant_ids: HashSet::from([variant_id.to_string()]),
            pop_sample_ids: pop_sample_ids.clone(),
            threads: 1,
            rows_per_batch: 10,
            batches_per_file: 1,
            seed,
        })
        .expect("run tier-a fixture");
        assert_eq!(summary.variant_count, 1);
        assert_eq!(summary.sample_count, 2);
        assert_eq!(summary.total_cells, 2);

        let (out_g, out_minor, out_master) = read_single_variant(&output);
        assert!(
            !out_minor,
            "decoded output must be Tier C (minor_allele_encoded=false)"
        );
        assert_eq!(out_master, 2);
        assert!(
            !out_g.encoded_allele_flip(),
            "output rows must not carry flip"
        );
        assert!(out_g.encoded_allele_is_alt(), "output rows are parquet-ALT");

        for (new_idx, &old_idx) in old_for_new.iter().enumerate() {
            let expected = expected_subset_call(
                source_truth(old_idx),
                seed,
                variant_id,
                &pop_sample_ids[new_idx],
            );
            let got = decoded_call(&out_g, out_minor, out_master, new_idx as u32);
            assert_eq!(
                got, expected,
                "subset sample {} (source old idx {}) call mismatch",
                pop_sample_ids[new_idx], old_idx
            );
        }
    }

    /// Tier-B swapped input: `encoded_allele_is_alt=false`, row-local
    /// orientation, `minor_allele_encoded=false`. The decoded ALT homozygote is
    /// the complement of the stored slot.
    #[test]
    fn tier_b_swapped_roundtrip_preserves_calls() {
        let tmp = tempfile::tempdir().unwrap();
        let variant_id = "chr1:100:A:G";
        // Swapped storage, 4 samples: het=S0, stored encoded_homs=S1 (REF hom),
        // missing=S2. S3 is the implicit true ALT homozygote after decode.
        let mut swapped = genotype_with(variant_id, &[0], &[1], &[2]);
        swapped.set_encoded_allele_is_alt(false);
        let sample_ids: Vec<String> = (0..4).map(|i| format!("S{i}")).collect();
        let input = write_input_roar(
            tmp.path(),
            "tier_b.roar",
            std::slice::from_ref(&swapped),
            sample_ids,
            false,
            false,
        );

        // Decoded parquet-ALT truth: S0 het, S1 hom-REF, S2 missing, S3 hom-ALT.
        let source_truth = |old_idx: u32| match old_idx {
            0 => Call::Het,
            1 => Call::HomRef,
            2 => Call::Missing,
            3 => Call::HomAlt,
            _ => unreachable!(),
        };

        let pop_sample_ids = vec!["S1".to_string(), "S3".to_string()];
        let old_for_new = [1u32, 3u32];
        let seed = 7u64;
        let output = tmp
            .path()
            .join("tier_b_out.roar")
            .to_str()
            .unwrap()
            .to_string();

        run(&FixtureInputs {
            input_roar: input,
            output_roar: output.clone(),
            variant_ids: HashSet::from([variant_id.to_string()]),
            pop_sample_ids: pop_sample_ids.clone(),
            threads: 1,
            rows_per_batch: 10,
            batches_per_file: 1,
            seed,
        })
        .expect("run tier-b fixture");

        let (out_g, out_minor, out_master) = read_single_variant(&output);
        assert!(!out_minor);
        assert!(out_g.encoded_allele_is_alt() && !out_g.encoded_allele_flip());

        for (new_idx, &old_idx) in old_for_new.iter().enumerate() {
            let expected = expected_subset_call(
                source_truth(old_idx),
                seed,
                variant_id,
                &pop_sample_ids[new_idx],
            );
            let got = decoded_call(&out_g, out_minor, out_master, new_idx as u32);
            assert_eq!(
                got, expected,
                "subset sample {} (source old idx {}) call mismatch",
                pop_sample_ids[new_idx], old_idx
            );
        }
    }
}
