//! MANDATORY ORACLE GATE for GCTA-compatible partitioned flat output.
//!
//! GCTA's `--make-grm-part [--sparse-cutoff]` writes per-part flat files that
//! `cat`-merge into a whole `.grm.bin` / `.grm.sp` because each part holds a
//! contiguous, ascending, globally-indexed sample-row band. empiroar's dense
//! tiled path mirrors that axis, so this suite proves:
//!
//! - dense `gcta-bin` scatter (`--no-cutoff`): `cat`-merging the per-part
//!   `.part_K_P.grm.{bin,N.bin,id}` is **byte-identical** to a single-process
//!   `gcta-bin` run,
//! - dense `gcta-sp` scatter (thresholded): `cat`-merging the per-part
//!   `.part_K_P.grm.sp`/`.grm.id` is byte-identical to a single-process
//!   `gcta-sp` run,
//! - the scalable `screen-refine` scatter (band-pair-grid parquet) gathered via
//!   `gather_scattered_sparse` reproduces the single-process `screen-refine`
//!   `.grm.sp` exactly.

use std::collections::BTreeSet;
use std::path::Path;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_genetic_utils::{
    gather_scattered_sparse, run_grm, GrmComputeMode, GrmConfig, GrmOutputFormat,
};
use empiroar_genotype_io::genetic_entity_repo::ParquetGenotypeRepository;
use empiroar_storage::WriteMode;

fn build_dataset(dir: &Path, n_samples: usize, n_variants: usize) -> String {
    let sample_ids: Vec<String> = (0..n_samples).map(|i| format!("S{i:04}")).collect();
    let genotypes: Vec<ETXRoaringGenotype> = (0..n_variants)
        .map(|v| {
            let mut g = ETXRoaringGenotype::new(format!("chr1:{}:A:G", 1000 + v as u32));
            for s in 0..n_samples {
                // Near-clone pair (1 mirrors 0) guarantees a strong surviving
                // off-diagonal so gcta-sp / screen-refine emit real cells.
                let src = if s == 1 { 0 } else { s };
                match (src * 3 + v * 7) % 5 {
                    0 | 1 => {}
                    2 | 3 => {
                        g.hets.add(s as u32);
                    }
                    _ => {
                        g.encoded_homs.add(s as u32);
                    }
                }
            }
            g
        })
        .collect();
    let path = dir.join("dataset.roar").to_str().unwrap().to_string();
    ParquetGenotypeRepository::build_dataset(&genotypes, sample_ids)
        .output_path(&path)
        .description("grm gcta part oracle fixture")
        .rows_per_batch(8)
        .batches_per_file(1)
        .build()
        .expect("build dataset");
    path
}

fn dense_cfg(dataset: &str, out: &Path) -> GrmConfig {
    let mut cfg =
        GrmConfig::with_required_paths(dataset.to_string(), out.to_str().unwrap().to_string());
    cfg.block_size = 16;
    cfg.min_maf = 0.0;
    cfg.sample_set_id = "EUR".to_string();
    cfg.compute_mode = GrmComputeMode::Dense;
    cfg
}

fn formats(fmts: &[GrmOutputFormat]) -> BTreeSet<GrmOutputFormat> {
    fmts.iter().copied().collect()
}

/// Read the whole-GRM flat file `<id>.grm.<ext>` written under `<out>/grm/`.
fn read_whole(out: &Path, ext: &str) -> Vec<u8> {
    std::fs::read(out.join("grm").join(format!("EUR.grm.{ext}")))
        .unwrap_or_else(|e| panic!("read whole .grm.{ext}: {e}"))
}

/// `cat` the per-part `<id>.part_<K>_*.grm.<ext>` files (sorted by name, which
/// is ascending part order thanks to zero-padding) into one byte buffer.
fn cat_parts(out: &Path, ext: &str) -> Vec<u8> {
    let dir = out.join("grm");
    let mut files: Vec<_> = std::fs::read_dir(&dir)
        .unwrap_or_else(|e| panic!("read {}: {e}", dir.display()))
        .map(|e| e.unwrap().path())
        .filter(|p| {
            let name = p.file_name().and_then(|n| n.to_str()).unwrap_or("");
            name.starts_with("EUR.part_") && name.ends_with(&format!(".grm.{ext}"))
        })
        .collect();
    files.sort();
    let mut out_bytes = Vec::new();
    for f in files {
        out_bytes.extend_from_slice(&std::fs::read(&f).unwrap());
    }
    out_bytes
}

#[test]
fn gcta_bin_parts_cat_merge_byte_identical_to_single_process() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let n = 20usize;
    let dataset = build_dataset(tmp.path(), n, 60);

    // Single-process gcta-bin (full dense; --no-cutoff => relatedness_cutoff None).
    let single = tmp.path().join("single");
    let mut cfg = dense_cfg(&dataset, &single);
    cfg.relatedness_cutoff = None;
    cfg.output_formats = formats(&[GrmOutputFormat::GctaBin]);
    run_grm(cfg).expect("single gcta-bin");

    for &k in &[2usize, 3, n] {
        let out = tmp.path().join(format!("scatter_k{k}"));
        for p in 1..=k {
            let mut cfg = dense_cfg(&dataset, &out);
            cfg.relatedness_cutoff = None;
            cfg.grm_band_rows = 7;
            cfg.grm_part = Some((p, k));
            cfg.output_formats = formats(&[GrmOutputFormat::GctaBin]);
            run_grm(cfg).unwrap_or_else(|e| panic!("gcta-bin part {p}/{k}: {e}"));
        }
        for ext in ["bin", "N.bin", "id"] {
            assert_eq!(
                cat_parts(&out, ext),
                read_whole(&single, ext),
                "cat of .grm.{ext} parts (K={k}) != single-process gcta-bin"
            );
        }
    }
}

#[test]
fn gcta_sp_parts_cat_merge_byte_identical_to_single_process() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let n = 18usize;
    let dataset = build_dataset(tmp.path(), n, 50);
    let cutoff = 0.05;

    // Single-process gcta-sp (thresholded). Dense mode + cutoff + gcta-sp is the
    // whole-matrix path (no grm_part).
    let single = tmp.path().join("single");
    let mut cfg = dense_cfg(&dataset, &single);
    cfg.relatedness_cutoff = Some(cutoff);
    cfg.output_formats = formats(&[GrmOutputFormat::GctaSp]);
    run_grm(cfg).expect("single gcta-sp");

    for &k in &[2usize, 3, n] {
        let out = tmp.path().join(format!("scatter_k{k}"));
        for p in 1..=k {
            let mut cfg = dense_cfg(&dataset, &out);
            cfg.relatedness_cutoff = Some(cutoff);
            cfg.grm_band_rows = 5;
            cfg.grm_part = Some((p, k));
            cfg.output_formats = formats(&[GrmOutputFormat::GctaSp]);
            run_grm(cfg).unwrap_or_else(|e| panic!("gcta-sp part {p}/{k}: {e}"));
        }
        for ext in ["sp", "id"] {
            assert_eq!(
                cat_parts(&out, ext),
                read_whole(&single, ext),
                "cat of .grm.{ext} parts (K={k}) != single-process gcta-sp"
            );
        }
    }
}

#[test]
fn screen_refine_scatter_gathered_matches_single_process_sp() {
    let tmp = tempfile::tempdir().expect("tempdir");
    let n = 24usize;
    let dataset = build_dataset(tmp.path(), n, 80);
    let cutoff = 0.05;

    // Single-process screen-refine .grm.sp (whole-matrix sparse path).
    let single = tmp.path().join("single");
    let mut cfg =
        GrmConfig::with_required_paths(dataset.clone(), single.to_str().unwrap().to_string());
    cfg.block_size = 16;
    cfg.min_maf = 0.0;
    cfg.sample_set_id = "EUR".to_string();
    cfg.compute_mode = GrmComputeMode::ScreenRefine;
    cfg.relatedness_cutoff = Some(cutoff);
    cfg.output_formats = formats(&[GrmOutputFormat::GctaSp]);
    run_grm(cfg).expect("single screen-refine gcta-sp");
    let single_sp = read_whole(&single, "sp");

    // Scatter screen-refine to parquet parts, then gather to one .grm.sp.
    let scatter = tmp.path().join("scatter");
    let k = 4usize;
    for p in 1..=k {
        let mut cfg =
            GrmConfig::with_required_paths(dataset.clone(), scatter.to_str().unwrap().to_string());
        cfg.block_size = 16;
        cfg.min_maf = 0.0;
        cfg.sample_set_id = "EUR".to_string();
        cfg.compute_mode = GrmComputeMode::ScreenRefine;
        cfg.relatedness_cutoff = Some(cutoff);
        cfg.grm_part = Some((p, k));
        cfg.output_formats = formats(&[GrmOutputFormat::Parquet]);
        run_grm(cfg).unwrap_or_else(|e| panic!("screen-refine part {p}/{k}: {e}"));
    }

    let gathered = tmp.path().join("gathered");
    gather_scattered_sparse(
        scatter.to_str().unwrap(),
        gathered.to_str().unwrap(),
        "EUR",
        &[GrmOutputFormat::GctaSp],
        WriteMode::ErrorIfExists,
        || {
            Ok(ParquetGenotypeRepository::new(&dataset)?
                .metadata
                .sample_ids
                .clone())
        },
    )
    .expect("gather");
    let gathered_sp = read_whole(&gathered, "sp");

    assert_eq!(
        gathered_sp, single_sp,
        "gathered screen-refine .grm.sp != single-process screen-refine .grm.sp"
    );
}
