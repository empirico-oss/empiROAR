//! Scoped variant-filter equals a full decode on the samples QC and the writer observe.

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{
    hom_ref_bitmap_complement_within_into, DatasetGenotypeCoding, VariantOrientation,
};
use empiroar_genotype_io::container_scope::CONTAINER_WIDTH;
use empiroar_genotype_io::decode_io_stats::DecodeIoSnapshot;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_genotype_io::parquet_utils::DatasetCodingMetadata;
use empiroar_storage::WriteMode;
use empiroar_variant_ops::variant_filter::{VariantFilterConfig, VariantFilterRunner};

const MASTER_CONTAINERS: u32 = 4;

fn sample_in(container: u32, offset: u32) -> u32 {
    container * CONTAINER_WIDTH + offset
}

fn sample_id(index: u32) -> String {
    format!("S{index}")
}

fn orientation(encoded_allele_is_alt: bool, encoded_allele_flip: bool) -> VariantOrientation {
    VariantOrientation::from_parquet_columns(encoded_allele_is_alt, encoded_allele_flip)
}

fn genotype(
    variant_id: &str,
    hets: &[u32],
    encoded_homs: &[u32],
    missings: &[u32],
    encoded_allele_is_alt: bool,
    encoded_allele_flip: bool,
) -> ETXRoaringGenotype {
    let mut hets_bitmap = Bitmap::new();
    let mut alternate_homs_bitmap = Bitmap::new();
    let mut missings_bitmap = Bitmap::new();
    for &index in hets {
        hets_bitmap.add(index);
    }
    for &index in encoded_homs {
        alternate_homs_bitmap.add(index);
    }
    for &index in missings {
        missings_bitmap.add(index);
    }
    ETXRoaringGenotype::from_bitmaps(
        variant_id.to_string(),
        hets_bitmap,
        alternate_homs_bitmap,
        missings_bitmap,
        orientation(encoded_allele_is_alt, encoded_allele_flip),
    )
}

struct CodingCase {
    name: &'static str,
    minor_allele_encoded: bool,
    reference_used: bool,
    encoded_allele_is_alt: bool,
    encoded_allele_flip: bool,
}

fn coding_cases() -> Vec<CodingCase> {
    vec![
        CodingCase {
            name: "direct-storage",
            minor_allele_encoded: false,
            reference_used: false,
            encoded_allele_is_alt: true,
            encoded_allele_flip: false,
        },
        CodingCase {
            name: "flipped-minor-encoded",
            minor_allele_encoded: true,
            reference_used: false,
            encoded_allele_is_alt: true,
            encoded_allele_flip: true,
        },
        CodingCase {
            name: "unflipped-minor-encoded",
            minor_allele_encoded: true,
            reference_used: false,
            encoded_allele_is_alt: true,
            encoded_allele_flip: false,
        },
        CodingCase {
            name: "reference-swapped",
            minor_allele_encoded: false,
            reference_used: true,
            encoded_allele_is_alt: false,
            encoded_allele_flip: false,
        },
    ]
}

struct Fixture {
    _tmp: tempfile::TempDir,
    path: String,
    /// QC id in a container the output set does not touch. Stored het, so it
    /// is an ALT allele under every coding.
    qc_only: u32,

    /// Output id in a container the QC set does not touch. Stored hom on the
    /// flipped row; the writer must keep that slot.
    output_only: u32,
    /// Touched by neither set. Must stay out of the written call and the QC count.
    outside: u32,
}

fn build_dataset(coding: &CodingCase) -> Fixture {
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("dataset.roar");
    let n_samples = CONTAINER_WIDTH * MASTER_CONTAINERS;
    let sample_ids: Vec<String> = (0..n_samples).map(sample_id).collect();
    let qc_only = sample_in(0, 7);
    let output_only = sample_in(1, 11);
    let outside = sample_in(2, 3);
    let [untouched_het, untouched_hom, untouched_missing] =
        [5, 6, 7].map(|offset| sample_in(3, offset));
    // chr1:1000 is the QC-only edge: one stored het in the QC-only container
    // and one stored het the output set writes. Its QC file includes both,
    // so MAC is 2 only when the QC-only container is decoded.
    // chr1:2000 is the stored-hom base. Its QC file is the QC-only id alone,
    // a stored het, so the kept stored hom is not the QC major allele.
    // The `untouched_*` samples occupy a container neither set observes.
    let genotypes = vec![
        genotype(
            "chr1:1000:A:T",
            &[qc_only, output_only, untouched_het],
            &[untouched_hom],
            &[untouched_missing],
            coding.encoded_allele_is_alt,
            coding.encoded_allele_flip,
        ),
        genotype(
            "chr1:2000:C:G",
            &[qc_only, untouched_het],
            &[output_only, untouched_hom],
            &[untouched_missing],
            coding.encoded_allele_is_alt,
            coding.encoded_allele_flip,
        ),
    ];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("scoped variant-filter")
        .rows_per_batch(2)
        .batches_per_file(1)
        .coding(DatasetCodingMetadata::new(
            coding.reference_used,
            coding.minor_allele_encoded,
            None,
        ))
        .build()
        .unwrap();
    Fixture {
        _tmp: tmp,
        path: roar.to_str().unwrap().to_string(),
        qc_only,
        output_only,
        outside,
    }
}

fn write_ids(dir: &std::path::Path, name: &str, ids: &[String]) -> String {
    let path = dir.join(name);
    std::fs::write(&path, ids.join("\n") + "\n").unwrap();
    path.to_string_lossy().to_string()
}

struct WrittenCalls {
    calls: Vec<(String, Vec<u32>, Vec<u32>, Vec<u32>)>,
    flip: Vec<bool>,
    is_alt: Vec<bool>,
    minor_allele_encoded: bool,
    reference_used: bool,
}

fn run_filter(
    input: &str,
    output: &std::path::Path,
    include: Option<String>,
    qc: Option<String>,
    variant_list: Option<String>,
    min_mac: Option<u32>,
) -> WrittenCalls {
    let result = VariantFilterRunner::new(VariantFilterConfig {
        input_path: input.to_string(),
        output_path: output.to_string_lossy().to_string(),
        include_samples_file: include,
        qc_samples_file: qc,
        variant_list_file: variant_list,
        min_mac,
        description: "scoped filter".to_string(),
        write_mode: WriteMode::Overwrite,
        rows_per_batch: 2,
        batches_per_file: 1,
        num_threads: 1,
        ..Default::default()
    })
    .execute()
    .expect("variant-filter");
    let mut calls = Vec::new();
    let mut flip = Vec::new();
    let mut is_alt = Vec::new();
    let mut minor_allele_encoded = false;
    let mut reference_used = false;
    if output.join("metadata.json").is_file() {
        let repo = ParquetGenotypeRepository::new(output).unwrap();
        minor_allele_encoded = repo.metadata.minor_allele_encoded;
        reference_used = repo.metadata.reference_used;
        for chunk in repo.stream_variants(16, None).unwrap() {
            for genotype in chunk.unwrap() {
                flip.push(genotype.encoded_allele_flip());
                is_alt.push(genotype.encoded_allele_is_alt());
                calls.push((
                    genotype.variant_id.clone(),
                    genotype.hets.iter().collect(),
                    genotype.encoded_homs.iter().collect(),
                    genotype.missings.iter().collect(),
                ));
            }
        }
    }
    let _ = result;
    WrittenCalls {
        calls,
        flip,
        is_alt,
        minor_allele_encoded,
        reference_used,
    }
}

struct Oracle {
    passed: Vec<String>,
    calls: Vec<(String, Vec<u32>, Vec<u32>, Vec<u32>)>,
}

/// Unscoped block decode of the stored bitmaps, then the same QC and remap
/// the runner applies. The written slot is the stored call, not a complement.
/// An include-list id absent from the master is not a local index.
fn unscoped_oracle(input: &str, output_ids: &[String], qc_ids: &[String], min_mac: u32) -> Oracle {
    let repo = ParquetGenotypeRepository::new(input).unwrap();
    let master = &repo.metadata.sample_ids;
    let coding = DatasetGenotypeCoding::from_dataset_metadata(
        repo.metadata.minor_allele_encoded,
        repo.metadata.reference_used,
    );
    let index_of = |id: &str| master.iter().position(|sample| sample == id);
    let output_master: Vec<u32> = output_ids
        .iter()
        .filter_map(|id| index_of(id))
        .map(|index| index as u32)
        .collect();
    let qc_master: Vec<u32> = qc_ids
        .iter()
        .filter_map(|id| index_of(id))
        .map(|index| index as u32)
        .collect();
    let local_of = |master_index: u32| {
        output_master
            .iter()
            .position(|index| *index == master_index)
            .map(|local| local as u32)
    };

    let blocks = repo.plan_blocks(&BlockPlanRequest::new(16)).unwrap();
    let mut passed = Vec::new();
    let mut calls = Vec::new();
    for block in &blocks {
        let rows = ParquetGenotypeRepository::process_block_oriented_from_metadata(block).unwrap();
        for row in rows {
            let stored = &row.genotype;
            let mut hom_alt = stored.encoded_homs.clone();
            if coding.requires_alt_complement(stored) {
                let mut universe = Bitmap::new();
                for &index in qc_master.iter().chain(output_master.iter()) {
                    universe.add(index);
                }
                hom_ref_bitmap_complement_within_into(
                    &mut hom_alt,
                    &stored.hets,
                    &stored.encoded_homs,
                    &stored.missings,
                    &universe,
                );
            }
            let mut n_alt_alleles = 0u32;
            let mut n_called = 0u32;
            for &index in &qc_master {
                if stored.missings.contains(index) {
                    continue;
                }
                n_called += 1;
                if stored.hets.contains(index) {
                    n_alt_alleles += 1;
                } else if hom_alt.contains(index) {
                    n_alt_alleles += 2;
                }
            }
            let mac = n_alt_alleles.min(n_called.saturating_mul(2).saturating_sub(n_alt_alleles));
            if mac < min_mac {
                continue;
            }
            passed.push(stored.variant_id.clone());
            let mut hets = Vec::new();
            let mut homs = Vec::new();
            let mut missings = Vec::new();
            for &index in &output_master {
                let Some(local) = local_of(index) else {
                    continue;
                };
                if stored.hets.contains(index) {
                    hets.push(local);
                } else if stored.encoded_homs.contains(index) {
                    homs.push(local);
                } else if stored.missings.contains(index) {
                    missings.push(local);
                }
            }
            calls.push((stored.variant_id.clone(), hets, homs, missings));
        }
    }
    Oracle { passed, calls }
}

#[test]
fn scoped_variant_filter_matches_full_decode_on_the_qc_union_output_set() {
    let _guard = crate::decode_counters::lock();
    for coding in coding_cases() {
        let fixture = build_dataset(&coding);
        let repo = ParquetGenotypeRepository::new(&fixture.path).unwrap();
        assert_eq!(
            repo.metadata.minor_allele_encoded, coding.minor_allele_encoded,
            "{}",
            coding.name
        );
        assert_eq!(
            repo.metadata.reference_used, coding.reference_used,
            "{}",
            coding.name
        );

        let work = tempfile::tempdir().unwrap();
        let qc_id = sample_id(fixture.qc_only);
        let output_id = sample_id(fixture.output_only);
        let absent = "not-in-master".to_string();
        let include = write_ids(
            work.path(),
            "include.txt",
            &[output_id.clone(), absent.clone()],
        );
        let qc_edge = write_ids(
            work.path(),
            "qc-edge.txt",
            &[qc_id.clone(), output_id.clone()],
        );
        let qc_hom = write_ids(work.path(), "qc-hom.txt", &[qc_id.clone()]);
        let list_edge = write_ids(work.path(), "list-edge.txt", &["chr1:1000:A:T".to_string()]);
        let list_hom = write_ids(work.path(), "list-hom.txt", &["chr1:2000:C:G".to_string()]);

        let before = DecodeIoSnapshot::capture();
        let edge = run_filter(
            &fixture.path,
            &work.path().join("edge"),
            Some(include.clone()),
            Some(qc_edge.clone()),
            Some(list_edge.clone()),
            Some(2),
        );
        let stored_hom_run = run_filter(
            &fixture.path,
            &work.path().join("stored-hom"),
            Some(include.clone()),
            Some(qc_hom.clone()),
            Some(list_hom.clone()),
            Some(1),
        );
        let mut scoped = stored_hom_run;
        scoped.calls.extend(edge.calls);
        scoped.flip.extend(edge.flip);
        scoped.is_alt.extend(edge.is_alt);
        let delta = DecodeIoSnapshot::capture().delta(&before);
        assert!(
            delta.containers_skipped > 0,
            "{} subset must skip the untouched container, got {}",
            coding.name,
            delta.containers_skipped
        );
        assert!(delta.containers_decoded > 0, "{}", coding.name);
        assert!(delta.decoded_payload_bytes > 0, "{}", coding.name);

        let mut oracle = unscoped_oracle(
            &fixture.path,
            &[output_id.clone(), absent.clone()],
            &[qc_id.clone()],
            1,
        );
        oracle.passed.retain(|id| id == "chr1:2000:C:G");
        oracle.calls.retain(|call| call.0 == "chr1:2000:C:G");
        let edge_oracle = unscoped_oracle(
            &fixture.path,
            &[output_id.clone(), absent.clone()],
            &[qc_id, output_id],
            2,
        );
        oracle.passed.extend(
            edge_oracle
                .passed
                .into_iter()
                .filter(|id| id == "chr1:1000:A:T"),
        );
        oracle.calls.extend(
            edge_oracle
                .calls
                .into_iter()
                .filter(|call| call.0 == "chr1:1000:A:T"),
        );
        scoped.calls.sort_by(|left, right| left.0.cmp(&right.0));
        oracle.calls.sort_by(|left, right| left.0.cmp(&right.0));
        oracle.passed.sort();
        let scoped_ids: Vec<&str> = scoped.calls.iter().map(|call| call.0.as_str()).collect();
        let oracle_ids: Vec<&str> = oracle.passed.iter().map(String::as_str).collect();
        assert_eq!(scoped_ids, oracle_ids, "{}: QC kept set", coding.name);
        assert_eq!(scoped.calls, oracle.calls, "{}: written calls", coding.name);
        assert_eq!(
            scoped.minor_allele_encoded, coding.minor_allele_encoded,
            "{} output recoded minor_allele_encoded",
            coding.name
        );
        assert_eq!(
            scoped.reference_used, coding.reference_used,
            "{} output recoded reference_used",
            coding.name
        );
        assert_eq!(
            scoped.flip,
            vec![coding.encoded_allele_flip; scoped.calls.len()],
            "{} wrote a complemented orientation",
            coding.name
        );
        assert_eq!(
            scoped.is_alt,
            vec![coding.encoded_allele_is_alt; scoped.calls.len()],
            "{} wrote a complemented orientation",
            coding.name
        );
        let stored_hom = scoped
            .calls
            .iter()
            .find(|call| call.0 == "chr1:2000:C:G")
            .unwrap_or_else(|| panic!("{} did not write the stored hom row", coding.name));
        assert_eq!(
            stored_hom.2,
            vec![0],
            "{} wrote the complement of the kept stored hom",
            coding.name
        );
        assert!(
            stored_hom.1.is_empty(),
            "{} moved the kept stored hom into the het slot",
            coding.name
        );
        assert!(
            oracle.calls.iter().any(|call| call.0 == "chr1:1000:A:T"),
            "{} oracle dropped the row whose second allele lives in the QC-only container",
            coding.name
        );
        assert!(
            oracle
                .calls
                .iter()
                .any(|call| call.0 == "chr1:2000:C:G" && call.2 == vec![0]),
            "{} oracle did not keep the stored hom on the output sample",
            coding.name
        );
        assert!(
            scoped
                .calls
                .iter()
                .all(|call| call.1.len() + call.2.len() + call.3.len() <= 1),
            "{} wrote a sample the output set does not contain",
            coding.name
        );
        assert!(
            scoped.calls.iter().all(|call| !call.2.contains(&2)),
            "{} paints the absent include-list id hom-alt",
            coding.name
        );

        let before_full = DecodeIoSnapshot::capture();
        let _full_cohort = run_filter(
            &fixture.path,
            &work.path().join("full-cohort"),
            None,
            None,
            None,
            None,
        );
        let full_delta = DecodeIoSnapshot::capture().delta(&before_full);
        assert_eq!(
            full_delta.containers_skipped, 0,
            "{} full-cohort run skipped containers",
            coding.name
        );
        assert!(
            !scoped.calls.iter().any(|call| {
                call.1.contains(&fixture.outside)
                    || call.2.contains(&fixture.outside)
                    || call.3.contains(&fixture.outside)
            }),
            "{} wrote the outside master index",
            coding.name
        );
    }
}

/// Flipped minor-encoded storage puts the minor hom in `encoded_homs`. The
/// file-ALT hom is the sample in the decode universe and in none of the
/// stored bitmaps. Both QC samples together have file-ALT MAC 2. The stored
/// hom alone is file hom-ref, so the same threshold rejects it. The writer
/// keeps that stored bit and `encoded_allele_flip`.
#[test]
fn flipped_minor_encoded_mac_counts_the_complement_not_the_stored_hom() {
    let _guard = crate::decode_counters::lock();
    let tmp = tempfile::tempdir().unwrap();
    let roar = tmp.path().join("dataset.roar");
    let n_samples = CONTAINER_WIDTH * MASTER_CONTAINERS;
    let sample_ids: Vec<String> = (0..n_samples).map(sample_id).collect();
    let stored_hom = sample_in(0, 4);
    let complement_hom = sample_in(0, 8);
    let [untouched_het, untouched_hom, untouched_missing] =
        [5, 6, 7].map(|offset| sample_in(3, offset));
    let genotypes = vec![genotype(
        "chr1:3000:A:T",
        &[untouched_het],
        &[stored_hom, untouched_hom],
        &[untouched_missing],
        true,
        true,
    )];
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar.to_str().unwrap())
        .description("flipped mac")
        .rows_per_batch(1)
        .batches_per_file(1)
        .coding(DatasetCodingMetadata::new(false, true, None))
        .build()
        .unwrap();

    let work = tempfile::tempdir().unwrap();
    let stored_id = sample_id(stored_hom);
    let complement_id = sample_id(complement_hom);
    let include = write_ids(
        work.path(),
        "include.txt",
        &[stored_id.clone(), complement_id.clone()],
    );
    let qc = write_ids(
        work.path(),
        "qc.txt",
        &[stored_id.clone(), complement_id.clone()],
    );
    let input = roar.to_str().unwrap();
    let written = run_filter(
        input,
        &work.path().join("out"),
        Some(include.clone()),
        Some(qc),
        None,
        Some(2),
    );
    let oracle = unscoped_oracle(
        input,
        &[stored_id.clone(), complement_id.clone()],
        &[sample_id(stored_hom), sample_id(complement_hom)],
        2,
    );
    assert_eq!(oracle.passed, vec!["chr1:3000:A:T".to_string()]);
    assert_eq!(written.calls, oracle.calls);
    assert_eq!(written.flip, vec![true]);
    assert_eq!(written.is_alt, vec![true]);
    assert!(written.minor_allele_encoded);
    assert!(!written.reference_used);
    assert_eq!(
        written.calls[0].2,
        vec![0],
        "stored hom stays in the stored slot"
    );
    assert!(
        written.calls[0].1.is_empty() && written.calls[0].3.is_empty(),
        "complement sample is counted, not written into a stored bitmap"
    );

    let qc_stored_only = write_ids(work.path(), "qc-stored.txt", &[stored_id]);
    let error = VariantFilterRunner::new(VariantFilterConfig {
        input_path: input.to_string(),
        output_path: work
            .path()
            .join("stored-only")
            .to_string_lossy()
            .to_string(),
        include_samples_file: Some(include),
        qc_samples_file: Some(qc_stored_only),
        min_mac: Some(2),
        description: "stored hom is file hom-ref".to_string(),
        write_mode: WriteMode::Overwrite,
        rows_per_batch: 1,
        batches_per_file: 1,
        num_threads: 1,
        ..Default::default()
    })
    .execute()
    .expect_err("the stored hom is file hom-ref, so MAC is 0");
    assert!(error.to_string().contains("No variants remain"));
}
