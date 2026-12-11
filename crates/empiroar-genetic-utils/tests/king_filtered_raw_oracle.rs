//! Check the filtered KING table against the original diploid dosages.

use std::{collections::BTreeMap, fs::File};

use arrow::array::{Array, Float64Array, StringArray, UInt32Array, UInt64Array};
use arrow::record_batch::RecordBatch;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{run_king, KingConfig};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use parquet::arrow::arrow_reader::ParquetRecordBatchReaderBuilder;

const N: usize = 96;
const MISSING: u8 = 3;
const WITNESS: (usize, usize) = (63, 64);

fn fixture() -> Vec<[u8; N]> {
    let (a, b) = WITNESS;
    let mut sites = Vec::new();
    for background in [0, MISSING, 2] {
        for x in 0..=MISSING {
            for y in 0..=MISSING {
                let v = sites.len();
                let mut site = [background; N];
                for k in 0..v % 4 {
                    site[3 + (17 * v + k) % (N - 3)] = ((v + k) % 4) as u8;
                }
                (site[a], site[b]) = (x, y);
                sites.push(site);
            }
        }
    }
    // Ten shared hets and two one-sided hets put this asymmetric pair exactly
    // at zero. Identical homozygotes (0,1) and discordant (0,2) have no denominator.
    for v in 0..12 {
        let mut site = std::array::from_fn(|s| ((s * (v + 1) + v) % 17 % 4) as u8);
        (site[a], site[b]) = (1, u8::from(v < 10));
        (site[0], site[1], site[2]) = (0, 0, 2);
        sites.push(site);
    }
    sites
}

fn enumerate(sites: &[[u8; N]], a: usize, b: usize) -> ([u64; 5], f64) {
    let (mut n, mut both_het, mut opposite, mut het_a, mut het_b) = (0, 0, 0, 0, 0);
    let mut squared_distance = 0;
    for site in sites {
        let (x, y) = (site[a], site[b]);
        if x == MISSING || y == MISSING {
            continue;
        }
        n += 1;
        both_het += u64::from(x == 1 && y == 1);
        opposite += u64::from(x.abs_diff(y) == 2);
        het_a += u64::from(x == 1);
        het_b += u64::from(y == 1);
        squared_distance += u64::from(x.abs_diff(y)).pow(2);
    }
    // Standardize the squared dosage distance by the less heterozygous sample.
    let k = 0.5 - squared_distance as f64 / (4.0 * het_a.min(het_b) as f64);
    (
        [n, both_het, opposite, het_a - both_het, het_b - both_het],
        k,
    )
}

fn column<'a, T: Array + 'static>(batch: &'a RecordBatch, name: &str) -> &'a T {
    batch
        .column_by_name(name)
        .unwrap()
        .as_any()
        .downcast_ref()
        .unwrap()
}

#[test]
fn finite_filter_matches_complete_case_dosages() {
    let sites = fixture();
    let ids: Vec<_> = (0..N).map(|s| format!("S{s:03}")).collect();
    let genotypes: Vec<_> = sites
        .iter()
        .enumerate()
        .map(|(v, calls)| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v));
            for (s, call) in calls.iter().enumerate() {
                match *call {
                    0 => (),
                    1 => g.hets.add(s as u32),
                    2 => g.encoded_homs.add(s as u32),
                    MISSING => g.missings.add(s as u32),
                    _ => unreachable!(),
                }
            }
            g
        })
        .collect();
    let tmp = tempfile::tempdir().unwrap();
    let input = tmp.path().join("input.roar");
    ParquetGenotypeRepository::build_dataset(&genotypes, ids.clone())
        .output_path(input.to_str().unwrap())
        .rows_per_batch(12)
        .batches_per_file(5)
        .build()
        .unwrap();
    let out = tmp.path().join("out");
    let mut config =
        KingConfig::with_required_paths(input.to_str().unwrap(), out.to_str().unwrap());
    config.table_filter = Some(0.0);
    config.report_counts = true;
    config.num_threads = Some(2);
    let result = run_king(config, None).unwrap();
    assert_eq!(result.n_variants_used, sites.len());
    assert_eq!(result.sample_ids, ids);

    let mut expected = BTreeMap::new();
    for b in 1..N {
        for a in 0..b {
            let (counts, k) = enumerate(&sites, a, b);
            if k >= 0.0 {
                expected.insert((a, b), (counts, k));
            }
        }
    }
    let (counts, k) = expected[&WITNESS];
    assert_eq!(k, 0.0);
    assert_ne!(counts[3], counts[4]);
    assert!(enumerate(&sites, 0, 1).1.is_nan());
    assert_eq!(enumerate(&sites, 0, 2).1, f64::NEG_INFINITY);

    for entry in out
        .join("king/sample_set_id=all_samples")
        .read_dir()
        .unwrap()
    {
        let path = entry.unwrap().path();
        if path.extension().and_then(|e| e.to_str()) != Some("parquet") {
            continue;
        }
        let reader = ParquetRecordBatchReaderBuilder::try_new(File::open(path).unwrap())
            .unwrap()
            .build()
            .unwrap();
        for batch in reader {
            let batch = batch.unwrap();
            for r in 0..batch.num_rows() {
                let a = column::<UInt32Array>(&batch, "j").value(r) as usize;
                let b = column::<UInt32Array>(&batch, "i").value(r) as usize;
                let (counts, k) = expected
                    .remove(&(a, b))
                    .unwrap_or_else(|| panic!("unexpected or duplicate pair ({a}, {b})"));
                assert_eq!(column::<StringArray>(&batch, "iid1").value(r), ids[a]);
                assert_eq!(column::<StringArray>(&batch, "iid2").value(r), ids[b]);
                let actual = ["nsnp", "hethet", "ibs0", "het1_hom2", "het2_hom1"]
                    .map(|name| column::<UInt64Array>(&batch, name).value(r));
                assert_eq!(actual, counts, "pair ({a}, {b})");
                let actual = column::<Float64Array>(&batch, "kinship").value(r);
                assert!(
                    (actual - k).abs() < 1e-12,
                    "pair ({a}, {b}): {actual} != {k}"
                );
            }
        }
    }
    assert!(
        expected.is_empty(),
        "first missing pair: {:?}",
        expected.first_key_value()
    );
}
