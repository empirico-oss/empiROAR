//! Dense, signed LD correlation matrices over a fixed variant list.
//!
//! Fine-mapping consumes the full `p x p` matrix of signed composite
//! correlations among the variants of a region, for one sample subset at a
//! time (one ancestry). The windowed reporters stream pairs to parquet and
//! never hold a matrix; this module builds one in memory from the same pair
//! kernels, so a matrix entry is bit-identical to the `r_signed` column of
//! `ld --extended-metrics` on the same samples.
//!
//! Conventions:
//! - `r[i][j] = sign(D) * sqrt(r2)`, referenced to each variant's **original
//!   ALT** allele even on a minor-allele-encoded or reference-aligned dataset.
//! - Missing genotypes are excluded pairwise (the composite-LD convention used
//!   by every LD command), so the matrix is symmetric with a unit diagonal but
//!   is not guaranteed to be positive semi-definite.
//! - Request order is kept. A variant absent from the dataset, or constant in
//!   the subset, gets an identity row and column and `alt_freq = None`.

use std::collections::{HashMap, HashSet};
use std::error::Error;
use std::sync::Arc;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::DatasetGenotypeCoding;
use empiroar_core::roaring_bit_counts::LdSign;
use empiroar_genotype_io::container_scope::union_decode_scope;
use empiroar_genotype_io::genetic_entity_repo::{
    BlockPlanRequest, CachedSampleFilter, GenotypeRepository, ParquetGenotypeRepository,
};
use empiroar_identity::sample_utils::SampleIndex;
use empiroar_identity::variant_selection_plan::VariantSelectionPlan;
use rayon::prelude::*;

use crate::ld_prune::kernel::pair_ld_metrics_signed_icld;
use crate::ld_prune::model::{PreparedVariant, VariantAggregates};
use crate::packed_dense::{pack, should_pack};

type LdMatrixResult<T> = Result<T, Box<dyn Error + Send + Sync>>;

/// A sample subset resolved against the dataset's master sample index.
///
/// Construction refuses ids the dataset does not carry: a remapped bitmap has
/// no bit for an absent sample, so it would silently count as hom-ref.
#[derive(Debug, Clone)]
pub struct LdSampleSubset {
    filter: Option<CachedSampleFilter>,
    n_samples: u32,
}

impl LdSampleSubset {
    /// Every sample in the dataset, in master order.
    pub fn all(master: &SampleIndex) -> Self {
        Self {
            filter: None,
            n_samples: master.len() as u32,
        }
    }

    /// The listed samples, in the given order.
    pub fn from_ids(sample_ids: &[String], master: &SampleIndex) -> LdMatrixResult<Self> {
        let missing: Vec<&str> = sample_ids
            .iter()
            .filter(|id| master.get_index(id).is_none())
            .map(String::as_str)
            .take(5)
            .collect();
        if !missing.is_empty() {
            return Err(format!(
                "LD sample subset lists ids absent from the genotype dataset (first: {})",
                missing.join(", ")
            )
            .into());
        }
        let mut seen = std::collections::HashSet::with_capacity(sample_ids.len());
        if let Some(dup) = sample_ids.iter().find(|id| !seen.insert(id.as_str())) {
            return Err(format!("LD sample subset lists sample '{dup}' more than once").into());
        }
        Ok(Self {
            filter: Some(CachedSampleFilter::new(sample_ids, master)),
            n_samples: sample_ids.len() as u32,
        })
    }

    pub fn n_samples(&self) -> u32 {
        self.n_samples
    }

    /// The subset's master-index samples; `None` when it is every sample.
    pub fn master_samples(&self) -> Option<&Bitmap> {
        self.filter.as_ref().map(CachedSampleFilter::keep_bitmap)
    }

    /// `(het, hom-alt, missing)` counts over the subset, without remapping.
    fn counts(&self, genotype: &ETXRoaringGenotype) -> (u64, u64, u64) {
        match self.master_samples() {
            None => (
                genotype.hets.cardinality(),
                genotype.encoded_homs.cardinality(),
                genotype.missings.cardinality(),
            ),
            Some(keep) => (
                genotype.hets.and_cardinality(keep),
                genotype.encoded_homs.and_cardinality(keep),
                genotype.missings.and_cardinality(keep),
            ),
        }
    }

    fn apply(&self, genotype: &ETXRoaringGenotype) -> ETXRoaringGenotype {
        let mut subset = genotype.clone();
        if let Some(filter) = &self.filter {
            filter.apply_to_genotype(&mut subset);
        }
        subset
    }
}

/// Per-variant allele summary over the subset the matrix was built on.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct VariantSubsetStats {
    /// Original-ALT allele frequency among called samples.
    pub alt_freq: f64,
    /// Called (non-missing) samples.
    pub n_called: u32,
    /// Minor-allele count among called samples.
    pub minor_allele_count: u64,
}

/// Dense signed correlation matrix in request order (row-major `f32`).
#[derive(Debug, Clone)]
pub struct SignedLdMatrix {
    variant_ids: Vec<Arc<str>>,
    r: Vec<f32>,
    stats: Vec<Option<VariantSubsetStats>>,
}

impl SignedLdMatrix {
    pub fn len(&self) -> usize {
        self.variant_ids.len()
    }

    pub fn is_empty(&self) -> bool {
        self.variant_ids.is_empty()
    }

    pub fn variant_ids(&self) -> &[Arc<str>] {
        &self.variant_ids
    }

    #[inline]
    pub fn get(&self, i: usize, j: usize) -> f32 {
        self.r[i * self.len() + j]
    }

    pub fn row(&self, i: usize) -> &[f32] {
        let p = self.len();
        &self.r[i * p..(i + 1) * p]
    }

    /// Row-major `p x p` values.
    pub fn values(&self) -> &[f32] {
        &self.r
    }

    /// `None` for a variant absent from the dataset or constant in the subset.
    pub fn stats(&self, i: usize) -> Option<VariantSubsetStats> {
        self.stats[i]
    }
}

/// Decode the requested variants once, keyed by variant id, for LD over
/// `subsets`.
///
/// One footer-only block plan selects the row groups whose position range
/// holds a requested id, one block per row group, so the id set is pushed down
/// as a parquet `RowFilter` in every one of them; the blocks are decoded in
/// parallel. Roaring containers outside the union of `subsets` are not
/// deserialized, so a variant decoded here must only be read through one of
/// them. A repository without a block plan falls back to
/// [`GenotypeRepository::get_by_variant_ids`].
///
/// Fetch once and build one matrix per subset with
/// [`signed_r_matrix_from_genotypes`] when several ancestries share a region.
pub fn fetch_genotypes(
    repo: &dyn GenotypeRepository,
    variant_ids: &[Arc<str>],
    subsets: &[&LdSampleSubset],
) -> LdMatrixResult<HashMap<Arc<str>, ETXRoaringGenotype>> {
    let index: HashMap<&str, &Arc<str>> = variant_ids.iter().map(|id| (id.as_ref(), id)).collect();
    let mut found = HashMap::with_capacity(variant_ids.len());
    if variant_ids.is_empty() {
        return Ok(found);
    }
    let mut keep = |genotype: ETXRoaringGenotype| {
        if let Some(id) = index.get(genotype.variant_id.as_str()) {
            found.insert(Arc::clone(id), genotype);
        }
    };

    let wanted: HashSet<String> = variant_ids.iter().map(|id| id.to_string()).collect();
    // The candidate universe is the id set. Doubling each id into both
    // chromosome spellings invents a key that can prune a real file whose
    // range excludes that position; the RowFilter still matches ids exactly.
    let plan = fetch_selection_plan(&wanted);
    let scope = decode_scope(subsets);
    let mut request = BlockPlanRequest::new(1)
        .row_group_aligned(true)
        .with_selection_plan_opt(Some(&plan));
    if let Some(scope) = &scope {
        request = request.with_decode_scope(scope);
    }
    let blocks = repo
        .plan_blocks(&request)
        .map_err(|e| -> Box<dyn Error + Send + Sync> { e.to_string().into() })?;

    if blocks.is_empty() {
        let wanted: Vec<String> = wanted.into_iter().collect();
        let chunks = repo
            .get_by_variant_ids(&wanted)
            .map_err(|e| -> Box<dyn Error + Send + Sync> { e.to_string().into() })?;
        for chunk in chunks {
            chunk
                .map_err(|e| -> Box<dyn Error + Send + Sync> { e.to_string().into() })?
                .into_iter()
                .for_each(&mut keep);
        }
        return Ok(found);
    }

    let decoded: Vec<Vec<ETXRoaringGenotype>> = blocks
        .into_par_iter()
        .map(|block| {
            ParquetGenotypeRepository::process_block_from_metadata(&block)
                .map_err(|e| e.to_string())
        })
        .collect::<Result<_, String>>()?;
    decoded.into_iter().flatten().for_each(keep);
    Ok(found)
}

/// Selection plan for a fine-mapping fetch: the requested ids only.
///
/// The position map is a file and row-group prune. It must contain only
/// chromosomes parsed from those ids, not the doubled spelling the window
/// reporter uses so bare `metadata.json` chromosomes still open a file.
fn fetch_selection_plan(wanted: &HashSet<String>) -> VariantSelectionPlan {
    VariantSelectionPlan::new(None, Vec::new(), Some(wanted.iter().cloned().collect()))
}

/// Containers every subset can read: their union, or `None` (decode in full)
/// when one of them is every sample.
fn decode_scope(subsets: &[&LdSampleSubset]) -> Option<Bitmap> {
    let samples: Option<Vec<&Bitmap>> = subsets.iter().map(|s| s.master_samples()).collect();
    samples
        .filter(|s| !s.is_empty())
        .map(|s| union_decode_scope(&s))
}

/// The allele summary of one variant over `subset`, from intersection counts
/// alone (no bitmap is copied or remapped).
///
/// `None` exactly when [`signed_r_matrix_from_genotypes`] would give the
/// variant an identity row: fewer than two called samples, or a constant
/// dosage. A variant whose stats are `None` or below a frequency floor can be
/// left out of the matrix request without changing any other entry.
pub fn subset_variant_stats(
    genotype: &ETXRoaringGenotype,
    subset: &LdSampleSubset,
    coding: DatasetGenotypeCoding,
) -> Option<VariantSubsetStats> {
    let n = subset.n_samples();
    let (het, alt, miss) = subset.counts(genotype);
    let called = u64::from(n).saturating_sub(miss);
    if called < 2 || is_constant(het, alt, called) {
        return None;
    }
    Some(stats_from_counts(
        het,
        alt,
        miss,
        coding.requires_alt_complement(genotype),
        n,
    ))
}

/// Build the signed LD matrix for one sample subset.
pub fn signed_r_matrix(
    repo: &dyn GenotypeRepository,
    variant_ids: &[Arc<str>],
    subset: &LdSampleSubset,
    coding: DatasetGenotypeCoding,
) -> LdMatrixResult<SignedLdMatrix> {
    let genotypes = fetch_genotypes(repo, variant_ids, &[subset])?;
    Ok(signed_r_matrix_from_genotypes(
        variant_ids,
        &genotypes,
        subset,
        coding,
    ))
}

/// A non-constant column: the shared prepared variant the ICLD pair dispatcher
/// reads, plus whether its stored allele is the complement of the original ALT.
struct PreparedColumn {
    variant: PreparedVariant,
    flip: bool,
}

/// Working set one upper-triangle tile should keep cache-resident: the het
/// and alt planes of a tile's row and column variants.
const TILE_BYTES: usize = 2 << 20;

/// Variants per side of a square tile. Each pair streams both variants'
/// planes; tiling reuses a tile's planes across all its pairs instead of
/// re-reading every later column from memory for each row.
fn tile_size(n: u32) -> usize {
    let column_bytes = 2 * (n as usize).div_ceil(64) * std::mem::size_of::<u64>();
    (TILE_BYTES / (2 * column_bytes).max(1)).clamp(8, 256)
}

/// Build the signed LD matrix for one subset from already-decoded genotypes.
pub fn signed_r_matrix_from_genotypes(
    variant_ids: &[Arc<str>],
    genotypes: &HashMap<Arc<str>, ETXRoaringGenotype>,
    subset: &LdSampleSubset,
    coding: DatasetGenotypeCoding,
) -> SignedLdMatrix {
    let p = variant_ids.len();
    if p == 0 {
        return SignedLdMatrix {
            variant_ids: Vec::new(),
            r: Vec::new(),
            stats: Vec::new(),
        };
    }
    let n = subset.n_samples();
    let columns: Vec<Option<PreparedColumn>> = variant_ids
        .par_iter()
        .map(|id| prepare_column(genotypes.get(id)?, subset, coding))
        .collect();

    let stats: Vec<Option<VariantSubsetStats>> = columns
        .iter()
        .map(|column| {
            column.as_ref().map(|c| {
                let aggs = &c.variant.aggs;
                stats_from_counts(aggs.het_ct, aggs.alt_ct, aggs.miss_ct, c.flip, n)
            })
        })
        .collect();

    SignedLdMatrix {
        variant_ids: variant_ids.to_vec(),
        r: signed_r(&columns, n, tile_size(n)),
        stats,
    }
}

/// The genotype restricted to `subset`, or `None` when it is constant there or
/// has fewer than two called samples.
fn prepare_column(
    genotype: &ETXRoaringGenotype,
    subset: &LdSampleSubset,
    coding: DatasetGenotypeCoding,
) -> Option<PreparedColumn> {
    let n = subset.n_samples();
    let genotype = subset.apply(genotype);
    let het = genotype.hets.cardinality();
    let alt = genotype.encoded_homs.cardinality();
    let miss = genotype.missings.cardinality();
    let called = (n as u64).saturating_sub(miss);
    if called < 2 || is_constant(het, alt, called) {
        return None;
    }
    let planes = pack_for_matrix(het, alt, miss, n).then(|| Arc::new(pack(&genotype, n)));
    let flip = coding.requires_alt_complement(&genotype);
    let stats = stats_from_counts(het, alt, miss, flip, n);
    Some(PreparedColumn {
        variant: PreparedVariant {
            genotype,
            position: 0,
            maf: stats.alt_freq.min(1.0 - stats.alt_freq),
            seq: 0,
            aggs: VariantAggregates {
                het_ct: het,
                alt_ct: alt,
                miss_ct: miss,
            },
            planes,
            miss_bitset: None,
            carrier_idx: None,
        },
        flip,
    })
}

/// Row-major `p x p` signed r from the upper triangle, mirrored.
///
/// Half the pair kernels, and the matrix is exactly symmetric whatever order a
/// kernel reads its operands. Each `tile x tile` square of the upper triangle
/// is its own task, so a region of a thousand variants still spreads over many
/// threads. An entry is 0 where either column is constant or absent.
fn signed_r(columns: &[Option<PreparedColumn>], n: u32, tile: usize) -> Vec<f32> {
    let p = columns.len();
    let n_tiles = p.div_ceil(tile);
    let span = |b: usize| b * tile..((b + 1) * tile).min(p);
    let squares: Vec<(usize, usize)> = (0..n_tiles)
        .flat_map(|bi| (bi..n_tiles).map(move |bj| (bi, bj)))
        .collect();
    let blocks: Vec<Vec<f32>> = squares
        .par_iter()
        .map(|&(bi, bj)| {
            let (rows, cols) = (span(bi), span(bj));
            let width = cols.len();
            let mut block = vec![0f32; rows.len() * width];
            for i in rows.clone() {
                let Some(ci) = columns[i].as_ref() else {
                    continue;
                };
                for j in cols.start.max(i + 1)..cols.end {
                    if let Some(cj) = columns[j].as_ref() {
                        block[(i - rows.start) * width + (j - cols.start)] =
                            pair_signed_r(ci, cj, n);
                    }
                }
            }
            block
        })
        .collect();
    // Square (bi, bj), bj >= bi, sits at first[bi] + bj - bi.
    let first: Vec<usize> = (0..n_tiles)
        .scan(0, |next, bi| {
            let at = *next;
            *next += n_tiles - bi;
            Some(at)
        })
        .collect();
    let block = |bi: usize, bj: usize| &blocks[first[bi] + bj - bi];

    let mut r = vec![0f32; p * p];
    r.par_chunks_mut(p).enumerate().for_each(|(i, row)| {
        let bi = i / tile;
        let local = i - bi * tile;
        let own_width = span(bi).len();
        for bj in 0..n_tiles {
            let cols = span(bj);
            if bj >= bi {
                let src = block(bi, bj);
                let width = cols.len();
                for j in cols.start.max(i + 1)..cols.end {
                    row[j] = src[local * width + (j - cols.start)];
                }
            }
            if bj <= bi {
                let src = block(bj, bi);
                for j in cols.start..cols.end.min(i) {
                    row[j] = src[(j - cols.start) * own_width + local];
                }
            }
        }
        row[i] = 1.0;
    });
    r
}

/// Whether to bit-pack a column for the dense pair kernel.
///
/// [`should_pack`]'s carrier threshold is tuned for windowed scans, where a
/// column meets a few neighbours; here it meets all `p - 1` others, so the
/// O(n / 64) packing cost is always repaid and the per-pair crossover is the
/// only question. Below `n / 16` carriers croaring's O(carriers)
/// intersections still win. Both kernels produce the same integer counts,
/// so the choice never changes a value.
fn pack_for_matrix(het: u64, alt: u64, miss: u64, n: u32) -> bool {
    should_pack(het, alt, miss) || het + alt >= u64::from(n) / 16
}

/// Constant dosage over the called samples: all hom-ref, all het, or all hom-alt.
fn is_constant(het: u64, alt: u64, called: u64) -> bool {
    (het == 0 && alt == 0) || het == called || alt == called
}

fn stats_from_counts(het: u64, alt: u64, miss: u64, flip: bool, n: u32) -> VariantSubsetStats {
    let called = (n as u64).saturating_sub(miss);
    let stored_alt_alleles = het + 2 * alt;
    let total_alleles = 2 * called;
    let stored_freq = stored_alt_alleles as f64 / total_alleles as f64;
    let alt_freq = if flip { 1.0 - stored_freq } else { stored_freq };
    VariantSubsetStats {
        alt_freq,
        n_called: called as u32,
        minor_allele_count: stored_alt_alleles.min(total_alleles - stored_alt_alleles),
    }
}

fn pair_signed_r(a: &PreparedColumn, b: &PreparedColumn, n: u32) -> f32 {
    let (r2, _dprime, sign) = pair_ld_metrics_signed_icld(&a.variant, &b.variant, n);
    let sign: LdSign = sign.alt_referenced(a.flip, b.flip);
    (sign.multiplier() * r2.sqrt()) as f32
}

#[cfg(test)]
mod tests {
    use super::*;
    use croaring::Bitmap;
    use empiroar_core::genotype_orientation::VariantOrientation;
    use empiroar_core::roaring_bit_counts::calculate_ld_metrics_signed;

    fn genotype(id: &str, dosages: &[Option<u8>]) -> ETXRoaringGenotype {
        let (mut het, mut alt, mut miss) = (Bitmap::new(), Bitmap::new(), Bitmap::new());
        for (i, d) in dosages.iter().enumerate() {
            match d {
                Some(1) => het.add(i as u32),
                Some(2) => alt.add(i as u32),
                None => miss.add(i as u32),
                _ => {}
            }
        }
        ETXRoaringGenotype::from_bitmaps(
            id.to_string(),
            het,
            alt,
            miss,
            VariantOrientation::PROVISIONAL_PLINK,
        )
    }

    fn pearson(x: &[Option<u8>], y: &[Option<u8>]) -> f64 {
        let pairs: Vec<(f64, f64)> = x
            .iter()
            .zip(y)
            .filter_map(|(a, b)| Some((f64::from((*a)?), f64::from((*b)?))))
            .collect();
        let n = pairs.len() as f64;
        let (mx, my) = (
            pairs.iter().map(|p| p.0).sum::<f64>() / n,
            pairs.iter().map(|p| p.1).sum::<f64>() / n,
        );
        let cov: f64 = pairs.iter().map(|p| (p.0 - mx) * (p.1 - my)).sum();
        let vx: f64 = pairs.iter().map(|p| (p.0 - mx).powi(2)).sum();
        let vy: f64 = pairs.iter().map(|p| (p.1 - my).powi(2)).sum();
        cov / (vx * vy).sqrt()
    }

    fn ids(names: &[&str]) -> Vec<Arc<str>> {
        names.iter().map(|n| Arc::from(*n)).collect()
    }

    fn fixture() -> (
        Vec<Arc<str>>,
        HashMap<Arc<str>, ETXRoaringGenotype>,
        Vec<Vec<Option<u8>>>,
    ) {
        let cols: Vec<Vec<Option<u8>>> = vec![
            vec![
                Some(0),
                Some(1),
                Some(2),
                Some(1),
                Some(0),
                Some(2),
                Some(1),
                Some(0),
            ],
            vec![
                Some(0),
                Some(1),
                Some(2),
                Some(2),
                Some(0),
                Some(1),
                Some(1),
                Some(0),
            ],
            vec![
                Some(2),
                Some(1),
                Some(0),
                Some(1),
                None,
                Some(0),
                Some(1),
                Some(2),
            ],
            vec![
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
                Some(1),
            ],
        ];
        let names = ids(&["a", "b", "c", "constant"]);
        let map = names
            .iter()
            .zip(&cols)
            .map(|(id, c)| (Arc::clone(id), genotype(id, c)))
            .collect();
        (names, map, cols)
    }

    fn master(n: usize) -> SampleIndex {
        SampleIndex::from_owned((0..n).map(|i| format!("s{i}")).collect())
    }

    #[test]
    fn entries_equal_pairwise_complete_pearson_and_are_signed() {
        let (names, map, cols) = fixture();
        let subset = LdSampleSubset::all(&master(8));
        let m =
            signed_r_matrix_from_genotypes(&names, &map, &subset, DatasetGenotypeCoding::default());
        for i in 0..3 {
            assert_eq!(m.get(i, i), 1.0);
            for j in 0..3 {
                if i != j {
                    let expected = pearson(&cols[i], &cols[j]);
                    assert!((f64::from(m.get(i, j)) - expected).abs() < 1e-6, "{i},{j}");
                    assert_eq!(m.get(i, j), m.get(j, i));
                }
            }
        }
        assert!(m.get(0, 2) < 0.0);
    }

    #[test]
    fn constant_and_absent_variants_get_identity_rows() {
        let (mut names, map, _) = fixture();
        names.push(Arc::from("absent"));
        let subset = LdSampleSubset::all(&master(8));
        let m =
            signed_r_matrix_from_genotypes(&names, &map, &subset, DatasetGenotypeCoding::default());
        for idx in [3, 4] {
            assert!(m.stats(idx).is_none());
            for j in 0..names.len() {
                assert_eq!(m.get(idx, j), if j == idx { 1.0 } else { 0.0 });
            }
        }
    }

    #[test]
    fn empty_variant_list_gives_an_empty_matrix() {
        let subset = LdSampleSubset::all(&master(8));
        let m = signed_r_matrix_from_genotypes(
            &[],
            &HashMap::new(),
            &subset,
            DatasetGenotypeCoding::default(),
        );
        assert!(m.variant_ids().is_empty());
    }

    #[test]
    fn subset_restricts_samples_and_reports_frequency() {
        let (names, map, cols) = fixture();
        let keep: Vec<String> = ["s0", "s1", "s2", "s3", "s5"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let subset = LdSampleSubset::from_ids(&keep, &master(8)).unwrap();
        let m =
            signed_r_matrix_from_genotypes(&names, &map, &subset, DatasetGenotypeCoding::default());
        let pick = |c: &Vec<Option<u8>>| -> Vec<Option<u8>> {
            [0, 1, 2, 3, 5].iter().map(|&i| c[i]).collect()
        };
        let expected = pearson(&pick(&cols[0]), &pick(&cols[1]));
        assert!((f64::from(m.get(0, 1)) - expected).abs() < 1e-6);
        let stats = m.stats(0).unwrap();
        assert_eq!(stats.n_called, 5);
        assert!((stats.alt_freq - 6.0 / 10.0).abs() < 1e-12);
        assert_eq!(stats.minor_allele_count, 4);
    }

    #[test]
    fn subset_variant_stats_match_the_matrix_stats() {
        let (mut names, mut map, _) = fixture();
        names.push(Arc::from("absent"));
        let a = map.get_mut(&names[0]).unwrap();
        *a = ETXRoaringGenotype::from_bitmaps(
            "a".to_string(),
            a.hets.clone(),
            a.encoded_homs.clone(),
            a.missings.clone(),
            VariantOrientation {
                encoded_allele_is_alt: true,
                encoded_allele_flip: true,
            },
        );
        let keep: Vec<String> = ["s0", "s2", "s3", "s4", "s6", "s7"]
            .iter()
            .map(|s| s.to_string())
            .collect();
        let index = master(8);
        for subset in [
            LdSampleSubset::all(&index),
            LdSampleSubset::from_ids(&keep, &index).unwrap(),
        ] {
            for coding in [
                DatasetGenotypeCoding::default(),
                DatasetGenotypeCoding::from_dataset_metadata(true, false),
            ] {
                let m = signed_r_matrix_from_genotypes(&names, &map, &subset, coding);
                for (i, id) in names.iter().enumerate() {
                    let direct = map
                        .get(id)
                        .and_then(|g| subset_variant_stats(g, &subset, coding));
                    assert_eq!(direct, m.stats(i), "{id}");
                }
            }
        }
    }

    #[test]
    fn fetch_plan_does_not_invent_a_chromosome_spelling() {
        let wanted = HashSet::from(["chr1:100:A:G".to_string()]);
        let plan = fetch_selection_plan(&wanted);
        let positions = plan
            .variant_positions_by_chrom()
            .expect("id-derived position map");
        assert_eq!(positions.get("chr1").map(Vec::as_slice), Some(&[100][..]));
        assert!(
            !positions.contains_key("1"),
            "a doubled bare spelling would prune a real chrom=1 file whose range excludes 100"
        );
        let requested = plan.requested_chromosomes().expect("requested chromosomes");
        assert!(requested.contains("chr1"));
        assert!(!requested.contains("1"));
    }

    #[test]
    fn decode_scope_is_the_union_unless_a_subset_is_every_sample() {
        let index = master(8);
        let a = LdSampleSubset::from_ids(&["s0".into(), "s1".into()], &index).unwrap();
        let b = LdSampleSubset::from_ids(&["s5".into()], &index).unwrap();
        let all = LdSampleSubset::all(&index);
        let scope = decode_scope(&[&a, &b]).unwrap();
        assert_eq!(scope.to_vec(), vec![0, 1, 5]);
        assert!(decode_scope(&[&a, &all]).is_none());
        assert!(decode_scope(&[]).is_none());
    }

    #[test]
    fn minor_encoded_flip_rereferences_sign_and_frequency() {
        let (names, mut map, _) = fixture();
        let flipped = VariantOrientation {
            encoded_allele_is_alt: true,
            encoded_allele_flip: true,
        };
        let a = map.get_mut(&names[0]).unwrap();
        *a = ETXRoaringGenotype::from_bitmaps(
            "a".to_string(),
            a.hets.clone(),
            a.encoded_homs.clone(),
            a.missings.clone(),
            flipped,
        );
        let subset = LdSampleSubset::all(&master(8));
        let standard =
            signed_r_matrix_from_genotypes(&names, &map, &subset, DatasetGenotypeCoding::default());
        let minor = signed_r_matrix_from_genotypes(
            &names,
            &map,
            &subset,
            DatasetGenotypeCoding::from_dataset_metadata(true, false),
        );
        assert_eq!(minor.get(0, 1), -standard.get(0, 1));
        assert_eq!(minor.get(1, 2), standard.get(1, 2));
        let (s, m) = (standard.stats(0).unwrap(), minor.stats(0).unwrap());
        assert!((s.alt_freq + m.alt_freq - 1.0).abs() < 1e-12);
        assert_eq!(s.minor_allele_count, m.minor_allele_count);
    }

    #[test]
    fn packed_dense_path_matches_croaring_kernel() {
        let n = 12_000usize;
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let names = ids(&["d0", "d1", "d2", "sparse"]);
        let mut cols: Vec<Vec<Option<u8>>> = Vec::new();
        for v in 0..4 {
            let col = (0..n)
                .map(|i| {
                    let x = next();
                    if x % 97 == 0 {
                        None
                    } else if v > 0 && v < 3 && x % 3 == 0 {
                        cols[0][i]
                    } else if v == 3 {
                        Some(u8::from((x >> 8) % 40 == 0))
                    } else {
                        Some(((x >> 8) % 3) as u8)
                    }
                })
                .collect();
            cols.push(col);
        }
        let map: HashMap<Arc<str>, ETXRoaringGenotype> = names
            .iter()
            .zip(&cols)
            .map(|(id, c)| (Arc::clone(id), genotype(id, c)))
            .collect();
        let subset = LdSampleSubset::all(&master(n));
        let m =
            signed_r_matrix_from_genotypes(&names, &map, &subset, DatasetGenotypeCoding::default());
        let g = |i: usize| &map[&names[i]];
        assert!(should_pack(
            g(0).hets.cardinality(),
            g(0).encoded_homs.cardinality(),
            0
        ));
        assert!(!should_pack(
            g(3).hets.cardinality(),
            g(3).encoded_homs.cardinality(),
            0
        ));
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    let (r2, _, sign) = calculate_ld_metrics_signed(g(i), g(j), n as u32);
                    assert_eq!(
                        m.get(i, j),
                        (sign.multiplier() * r2.sqrt()) as f32,
                        "{i},{j}"
                    );
                }
            }
        }
        assert!(m.get(0, 1) > 0.2);
    }

    #[test]
    fn small_panels_pack_common_columns_and_still_match_croaring() {
        let n = 1_000usize;
        let mut state = 0x2545_F491_4F6C_DD1Du64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        let names = ids(&["c0", "c1", "c2", "rare"]);
        let mut cols: Vec<Vec<Option<u8>>> = Vec::new();
        for v in 0..4 {
            let col = (0..n)
                .map(|i| {
                    let x = next();
                    if x % 89 == 0 {
                        None
                    } else if (1..3).contains(&v) && x % 4 == 0 {
                        cols[0][i]
                    } else if v == 3 {
                        Some(u8::from((x >> 8) % 100 == 0))
                    } else {
                        Some(((x >> 8) % 3) as u8)
                    }
                })
                .collect();
            cols.push(col);
        }
        let map: HashMap<Arc<str>, ETXRoaringGenotype> = names
            .iter()
            .zip(&cols)
            .map(|(id, c)| (Arc::clone(id), genotype(id, c)))
            .collect();
        let g = |i: usize| &map[&names[i]];
        let packs = |i: usize| {
            let x = g(i);
            pack_for_matrix(
                x.hets.cardinality(),
                x.encoded_homs.cardinality(),
                x.missings.cardinality(),
                n as u32,
            )
        };
        assert!(packs(0) && !should_pack(g(0).hets.cardinality(), 0, 0));
        assert!(!packs(3));

        let subset = LdSampleSubset::all(&master(n));
        let m =
            signed_r_matrix_from_genotypes(&names, &map, &subset, DatasetGenotypeCoding::default());
        for i in 0..4 {
            for j in 0..4 {
                if i != j {
                    let (r2, _, sign) = calculate_ld_metrics_signed(g(i), g(j), n as u32);
                    assert_eq!(
                        m.get(i, j),
                        (sign.multiplier() * r2.sqrt()) as f32,
                        "{i},{j}"
                    );
                    assert_eq!(m.get(i, j), m.get(j, i));
                }
            }
        }
    }

    #[test]
    fn every_tiling_matches_the_croaring_kernel_across_kernel_routes() {
        let n = 2_000usize;
        let mut state = 0x853C_49E6_748F_EA9Bu64;
        let mut next = || {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            state
        };
        // Cycle through: dense missing-free (packed 4-term), dense with
        // missing calls (packed 9-term), sparse (croaring), constant (identity).
        let cols: Vec<Vec<Option<u8>>> = (0..23)
            .map(|v| {
                (0..n)
                    .map(|_| {
                        let x = next();
                        match v % 4 {
                            0 => Some(((x >> 8) % 3) as u8),
                            1 if x % 50 == 0 => None,
                            1 => Some(((x >> 8) % 3) as u8),
                            2 => Some(u8::from((x >> 8) % 200 == 0)),
                            _ => Some(1),
                        }
                    })
                    .collect()
            })
            .collect();
        let names: Vec<Arc<str>> = (0..cols.len())
            .map(|v| Arc::from(format!("v{v}")))
            .collect();
        let map: HashMap<Arc<str>, ETXRoaringGenotype> = names
            .iter()
            .zip(&cols)
            .map(|(id, c)| (Arc::clone(id), genotype(id, c)))
            .collect();
        let subset = LdSampleSubset::all(&master(n));
        let coding = DatasetGenotypeCoding::default();
        let columns: Vec<Option<PreparedColumn>> = names
            .iter()
            .map(|id| prepare_column(&map[id], &subset, coding))
            .collect();
        let routes = |v: usize| {
            columns[v]
                .as_ref()
                .map(|c| (c.variant.planes.is_some(), c.variant.aggs.miss_ct > 0))
        };
        assert_eq!(routes(0), Some((true, false)));
        assert_eq!(routes(1), Some((true, true)));
        assert_eq!(routes(2), Some((false, false)));
        assert_eq!(routes(3), None);

        let p = columns.len();
        let reference = signed_r(&columns, n as u32, p);
        for i in 0..p {
            for j in 0..p {
                let expected = match (i == j, &columns[i], &columns[j]) {
                    (true, _, _) => 1.0,
                    (false, Some(_), Some(_)) => {
                        let (lo, hi) = (i.min(j), i.max(j));
                        let (r2, _, sign) = calculate_ld_metrics_signed(
                            &map[&names[lo]],
                            &map[&names[hi]],
                            n as u32,
                        );
                        (sign.multiplier() * r2.sqrt()) as f32
                    }
                    _ => 0.0,
                };
                assert_eq!(reference[i * p + j], expected, "{i},{j}");
            }
        }
        for tile in [1, 3, 5, 8, 22, 64] {
            assert_eq!(signed_r(&columns, n as u32, tile), reference, "tile {tile}");
        }
    }

    #[test]
    fn tile_size_shrinks_with_cohort_size_within_bounds() {
        assert_eq!(tile_size(1_000), 256);
        assert_eq!(tile_size(226_182), 18);
        assert_eq!(tile_size(u32::MAX), 8);
    }

    #[test]
    fn unknown_or_duplicate_sample_ids_are_refused() {
        let index = master(4);
        let unknown = vec!["s0".to_string(), "nope".to_string()];
        assert!(LdSampleSubset::from_ids(&unknown, &index).is_err());
        let dup = vec!["s0".to_string(), "s0".to_string()];
        assert!(LdSampleSubset::from_ids(&dup, &index).is_err());
    }
}
