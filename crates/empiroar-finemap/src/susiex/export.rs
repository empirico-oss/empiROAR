//! Write an assembled region in the SuSiEx binary's precomputed-LD input format.
//!
//! Debug and validation aid: feeding these files to the reference binary runs
//! it on exactly the inputs the port saw, so any output difference is an
//! algorithm difference rather than an LD or harmonization one.
//!
//! Per sample set `k` (`pop{k}` below, 1-based in the manifest's order):
//! - `pop{k}_ref.bim`: the sample set's LD-panel variants in model order.
//!   Column 5 is ALT and column 6 REF, which the reference reads as its `a2`
//!   and `a1`.
//! - `pop{k}_frq.frq`: header plus `CHR SNP A1 A2 MAF NCHROBS` rows aligned
//!   with the `.bim`, `A1` = ALT and `MAF` = ALT frequency (the reference reads
//!   the value as the frequency of its `a2`).
//! - `pop{k}.ld.bin`: the panel's square signed LD as little-endian `f32`.
//!   SuSiEx's prebuilt binary and the fixture loader both read little-endian.
//! - `pop{k}.sumstats.tsv`: `CHR SNP BP A1 A2 BETA SE P` with `A1` = REF,
//!   `A2` = ALT, `BETA` = the z statistic the port used, and `SE` = 1, so the
//!   reference's `BETA / SE / sqrt(N)` reproduces the port's standardized
//!   effect exactly.
//! - `manifest.json`: chromosome, range, sample sizes and the reference
//!   command-line arguments.

use std::fmt::Write as _;
use std::path::Path;

use serde_json::json;

use super::assemble::AssembledRegion;
use crate::region::Region;

pub fn write_susiex_inputs(
    dir: &Path,
    region: &Region,
    assembled: &AssembledRegion,
) -> std::io::Result<()> {
    std::fs::create_dir_all(dir)?;
    let inputs = &assembled.inputs;
    let p = inputs.n_variants();
    let mut ld_files = Vec::new();
    let mut sst_files = Vec::new();
    for (k, ancestry) in assembled.ancestries.iter().enumerate() {
        let stem = format!("pop{}", k + 1);
        let panel: Vec<usize> = (0..p).filter(|&j| assembled.in_panel[k][j]).collect();

        let (mut bim, mut frq) = (String::new(), String::from(" CHR SNP A1 A2 MAF NCHROBS\n"));
        for &j in &panel {
            let v = &assembled.variants[j];
            let freq = assembled.panel_stats[k][j].map_or(f64::NAN, |s| s.alt_freq);
            writeln!(
                bim,
                "{}\t{}\t0\t{}\t{}\t{}",
                region.chrom, v.variant_id, v.position, v.alt_allele, v.ref_allele
            )
            .expect("write to String");
            writeln!(
                frq,
                "{} {} {} {} {} {}",
                region.chrom,
                v.variant_id,
                v.alt_allele,
                v.ref_allele,
                freq,
                2 * ancestry.n_gwas
            )
            .expect("write to String");
        }
        std::fs::write(dir.join(format!("{stem}_ref.bim")), bim)?;
        std::fs::write(dir.join(format!("{stem}_frq.frq")), frq)?;

        let ld = inputs.ld(k);
        let mut bytes = Vec::with_capacity(panel.len() * panel.len() * 4);
        for &i in &panel {
            for &j in &panel {
                bytes.extend_from_slice(&ld[i * p + j].to_le_bytes());
            }
        }
        std::fs::write(dir.join(format!("{stem}.ld.bin")), bytes)?;

        let mut sst = String::from("CHR\tSNP\tBP\tA1\tA2\tBETA\tSE\tP\n");
        for j in 0..p {
            if !inputs.is_present(k, j) {
                continue;
            }
            let v = &assembled.variants[j];
            writeln!(
                sst,
                "{}\t{}\t{}\t{}\t{}\t{}\t1\t{}",
                region.chrom,
                v.variant_id,
                v.position,
                v.ref_allele,
                v.alt_allele,
                assembled.z[k][j],
                inputs.p_value(k)[j]
            )
            .expect("write to String");
        }
        let sst_name = format!("{stem}.sumstats.tsv");
        std::fs::write(dir.join(&sst_name), sst)?;
        ld_files.push(stem);
        sst_files.push(sst_name);
    }

    let n_gwas: Vec<u32> = assembled.ancestries.iter().map(|a| a.n_gwas).collect();
    let ones = vec!["1"; n_gwas.len()].join(",");
    let col = |c: u32| vec![c.to_string(); n_gwas.len()].join(",");
    let manifest = json!({
        "region_id": region.id(),
        "chrom": region.chrom,
        "start": region.start,
        "end": region.end,
        "sample_set_ids": assembled.ancestries.iter().map(|a| &a.sample_set_id).collect::<Vec<_>>(),
        "n_gwas": n_gwas,
        "ld_file": ld_files,
        "sst_file": sst_files,
        "susiex_args": {
            "--sst_file": sst_files.join(","),
            "--n_gwas": n_gwas.iter().map(u32::to_string).collect::<Vec<_>>().join(","),
            "--ld_file": ld_files.join(","),
            "--chr": region.chrom,
            "--bp": format!("{},{}", region.start, region.end),
            "--chr_col": ones,
            "--snp_col": col(2),
            "--bp_col": col(3),
            "--a1_col": col(4),
            "--a2_col": col(5),
            "--eff_col": col(6),
            "--se_col": col(7),
            "--pval_col": col(8),
        },
    });
    std::fs::write(
        dir.join("manifest.json"),
        serde_json::to_string_pretty(&manifest).expect("manifest serializes"),
    )
}

#[cfg(test)]
mod tests {
    use std::sync::Arc;

    use super::write_susiex_inputs;
    use crate::region::Region;
    use crate::susiex::assemble::{AncestryAssembly, AssembledRegion, RegionVariant};
    use crate::susiex::inputs::SusiexInputs;

    #[test]
    fn ld_bin_is_little_endian_f32() {
        let p = 2;
        let mut ld = vec![0.0f32; p * p];
        ld[1] = 1.5;
        ld[p] = 1.5;
        let inputs = SusiexInputs::new(
            vec![ld],
            vec![vec![0.1, 0.0]],
            vec![vec![0.5, 1.0]],
            vec![vec![true, true]],
            vec![100],
        )
        .expect("minimal inputs");
        let variant = |id: &str, position: u32| RegionVariant {
            variant_id: Arc::from(id),
            chrom: Arc::from("1"),
            position,
            ref_allele: Arc::from("A"),
            alt_allele: Arc::from("G"),
        };
        let assembled = AssembledRegion {
            variants: vec![variant("v0", 10), variant("v1", 20)],
            inputs,
            ancestries: vec![AncestryAssembly {
                sample_set_id: "pop".to_owned(),
                n_gwas: 100,
                n_sumstat_rows: 2,
                n_panel: 2,
                n_maf_filtered: 0,
                n_present: 2,
                n_nonfinite_z: 0,
                low_case_emac: Vec::new(),
            }],
            in_panel: vec![vec![true, true]],
            panel_stats: vec![vec![None, None]],
            gwas: vec![vec![None, None]],
            z: vec![vec![1.0, 0.0]],
        };
        let region = Region {
            chrom: "1".to_owned(),
            start: 1,
            end: 100,
        };
        let dir = std::env::temp_dir().join(format!(
            "susiex-ld-le-{}-{}",
            std::process::id(),
            std::time::SystemTime::now()
                .duration_since(std::time::UNIX_EPOCH)
                .expect("clock")
                .as_nanos()
        ));
        write_susiex_inputs(&dir, &region, &assembled).expect("export");
        let bytes = std::fs::read(dir.join("pop1.ld.bin")).expect("ld bin");
        let _ = std::fs::remove_dir_all(&dir);

        // Row-major panel order: diagonal, off-diagonal 1.5, off-diagonal 1.5, diagonal.
        // SusiexInputs forces the diagonal to 1.
        let expected = 1.5f32.to_le_bytes();
        assert_ne!(expected, 1.5f32.to_be_bytes());
        assert_eq!(&bytes[4..8], &expected);
        assert_eq!(&bytes[8..12], &expected);
        assert_eq!(f32::from_le_bytes(bytes[4..8].try_into().unwrap()), 1.5);
        assert_eq!(f32::from_le_bytes(bytes[0..4].try_into().unwrap()), 1.0);
    }
}
