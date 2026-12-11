use empiroar_convert::vcf::export::{VcfExportConfig, VcfExporter};
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;

fn make_genotype(
    variant_id: &str,
    het_indices: &[u32],
    hom_alt_indices: &[u32],
    missing_indices: &[u32],
) -> ETXRoaringGenotype {
    let mut g = ETXRoaringGenotype::new(variant_id.to_string());
    for &i in het_indices {
        g.hets.add(i);
    }
    for &i in hom_alt_indices {
        g.encoded_homs.add(i);
    }
    for &i in missing_indices {
        g.missings.add(i);
    }
    g
}

#[test]
fn test_export_vcf_round_trip() {
    let tmp = tempfile::tempdir().unwrap();
    let roar_dir = tmp.path().join("dataset.roar");
    let vcf_path = tmp.path().join("output.vcf");

    let sample_ids: Vec<String> = (1..=5).map(|i| format!("SAMPLE_{:03}", i)).collect();

    let genotypes = vec![
        // chr1:100:A:G -- S1=het, S3=hom_alt, S5=missing, rest hom_ref
        make_genotype("chr1:100:A:G", &[0], &[2], &[4]),
        // chr1:200:C:T -- all het
        make_genotype("chr1:200:C:T", &[0, 1, 2, 3, 4], &[], &[]),
        // chr2:50:G:A  -- all hom_ref
        make_genotype("chr2:50:G:A", &[], &[], &[]),
        // chr2:300:T:C -- S2=het, S4=het, S1=hom_alt, S3=missing, S5=missing
        make_genotype("chr2:300:T:C", &[1, 3], &[0], &[2, 4]),
    ];

    let count = ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(roar_dir.to_str().unwrap())
        .description("VCF export test")
        .rows_per_batch(10)
        .batches_per_file(1)
        .build()
        .unwrap();

    assert_eq!(count, 4);

    let config = VcfExportConfig {
        input_path: roar_dir.to_str().unwrap().to_string(),
        output_path: vcf_path.to_str().unwrap().to_string(),
        variant_list_file: None,
        include_samples_file: None,
        exclude_samples_file: None,
        num_threads: 1,
        ..Default::default()
    };

    let result = VcfExporter::new(config).execute().unwrap();
    assert_eq!(result.variants_written, 4);
    assert_eq!(result.variants_skipped, 0);
    assert_eq!(result.sample_count, 5);

    let vcf = std::fs::read_to_string(&vcf_path).unwrap();
    println!("\n=== VCF OUTPUT ===\n{}\n=== END VCF ===", vcf);

    let lines: Vec<&str> = vcf.lines().collect();

    // Header. Asserted by content rather than by line index: the noodles writer
    // emits the `##contig` lines the hand-rolled one omitted, so the `#CHROM` line
    // is not the third.
    assert_eq!(lines[0], "##fileformat=VCFv4.2");
    assert!(
        lines.iter().any(|l| l.starts_with("##FORMAT=<ID=GT")),
        "{vcf}"
    );
    // One `##contig` per chromosome, without which the output cannot be indexed.
    assert!(lines.iter().any(|l| l == &"##contig=<ID=chr1>"), "{vcf}");
    assert!(lines.iter().any(|l| l == &"##contig=<ID=chr2>"), "{vcf}");

    let chrom_line = lines
        .iter()
        .find(|l| l.starts_with("#CHROM"))
        .expect("#CHROM line");
    assert!(chrom_line.starts_with("#CHROM\tPOS\tID\tREF\tALT"));
    assert!(chrom_line.contains("SAMPLE_001"));
    assert!(chrom_line.contains("SAMPLE_005"));

    // Data lines (chr1 first, then chr2, sorted by position within each)
    let data_lines: Vec<Vec<&str>> = lines
        .iter()
        .filter(|l| !l.starts_with('#'))
        .map(|l| l.split('\t').collect())
        .collect();

    assert_eq!(data_lines.len(), 4);

    // chr1:100:A:G
    assert_eq!(data_lines[0][0], "chr1");
    assert_eq!(data_lines[0][1], "100");
    assert_eq!(data_lines[0][3], "A");
    assert_eq!(data_lines[0][4], "G");
    assert_eq!(data_lines[0][9], "0/1"); // S1 het
    assert_eq!(data_lines[0][10], "0/0"); // S2 hom_ref
    assert_eq!(data_lines[0][11], "1/1"); // S3 hom_alt
    assert_eq!(data_lines[0][12], "0/0"); // S4 hom_ref
    assert_eq!(data_lines[0][13], "./."); // S5 missing

    // chr1:200:C:T -- all het
    assert_eq!(data_lines[1][0], "chr1");
    assert_eq!(data_lines[1][1], "200");
    for i in 9..14 {
        assert_eq!(data_lines[1][i], "0/1");
    }

    // chr2:50:G:A -- all hom_ref
    assert_eq!(data_lines[2][0], "chr2");
    assert_eq!(data_lines[2][1], "50");
    for i in 9..14 {
        assert_eq!(data_lines[2][i], "0/0");
    }

    // chr2:300:T:C
    assert_eq!(data_lines[3][0], "chr2");
    assert_eq!(data_lines[3][1], "300");
    assert_eq!(data_lines[3][9], "1/1"); // S1 hom_alt
    assert_eq!(data_lines[3][10], "0/1"); // S2 het
    assert_eq!(data_lines[3][11], "./."); // S3 missing
    assert_eq!(data_lines[3][12], "0/1"); // S4 het
    assert_eq!(data_lines[3][13], "./."); // S5 missing
}
