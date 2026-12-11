//! In-memory and PLINK genotype batch sources.

use std::collections::{HashMap, HashSet};
use std::io;
use std::path::{Path, PathBuf};
use std::sync::RwLock;

use croaring::Bitmap;
use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;

use crate::plink::utils as plink_utils;

use super::genotype_source::{GenotypeBatch, GenotypeBatchSource, VariantMetadata};
use super::variant_info::RoarVariantInfo;
use super::OrientedVariantRow;

/// Simulated genotype source used by tests and benchmarks. Produces
/// deterministic 100-sample synthetic batches with a fixed `j % 4` carrier
/// pattern across 5 chromosomes.
pub struct SimulatedGenotypeSource;

impl GenotypeBatchSource for SimulatedGenotypeSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let mut rows = Vec::with_capacity(count);
        for i in 0..count {
            let global_index = start + i;
            let pos = 100_000 + global_index as u32;
            let variant_id = format!("{}:{}:A:T", chrom, pos);

            let mut hets = Bitmap::new();
            let mut alt_homs = Bitmap::new();
            let mut missings = Bitmap::new();
            for j in 0..100u32 {
                match j % 4 {
                    1 => hets.add(j),
                    2 => alt_homs.add(j),
                    3 => missings.add(j),
                    _ => {}
                }
            }

            rows.push(OrientedVariantRow::new(
                VariantMetadata {
                    chrom: chrom.to_string(),
                    pos,
                    id: variant_id.clone(),
                    ref_allele: "A".to_string(),
                    alt_allele: "T".to_string(),
                    info: RoarVariantInfo::empty(),
                },
                VariantOrientation::PROVISIONAL_PLINK,
                ETXRoaringGenotype::from_bitmaps(
                    variant_id,
                    hets,
                    alt_homs,
                    missings,
                    VariantOrientation::PROVISIONAL_PLINK,
                ),
            ));
        }
        Ok(GenotypeBatch::new(rows))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        vec![
            "chr1".to_string(),
            "chr2".to_string(),
            "chr3".to_string(),
            "chr4".to_string(),
            "chr5".to_string(),
        ]
    }

    fn get_variants_per_chrom(&self, _chrom: &str) -> usize {
        10
    }

    fn get_sample_ids(&self) -> Vec<String> {
        (1..=100).map(|i| format!("sample_{}", i)).collect()
    }
}

/// PLINK genotype source. Produces `GenotypeBatch` values directly from a
/// `.bed/.bim/.fam` triplet without parquet awareness; the writer-side
/// serialization happens inside `ParquetSerializingSource`.
pub struct PlinkGenotypeSource {
    bed_path: PathBuf,
    /// Parsed BIM records (source of truth for chromosome, position, alleles).
    /// Chromosomes are canonical per `chromosome::canonical`.
    bim_records: Vec<plink_utils::BimRecord>,
    /// Canonical `chrom:pos:allele1:allele2` variant IDs derived from
    /// `bim_records`. Precomputed once so each batch reuses the same
    /// allocations.
    canonical_variant_ids: Vec<String>,
    individual_ids: Vec<String>,
    /// Lazy index: canonical chromosome -> positions in `bim_records`.
    /// Keyed on BIM column 1 (authoritative), never on the SNP ID.
    variants_by_chrom: RwLock<Option<HashMap<String, Vec<usize>>>>,
    filter: Option<std::sync::Arc<dyn crate::variant_row_filter::VariantRowFilter>>,
    filter_stats: Option<std::sync::Arc<dyn crate::variant_row_filter::VariantFilterStatsSink>>,
}

impl PlinkGenotypeSource {
    /// Create a new PLINK genotype source
    pub fn new(bed_path: &Path, bim_path: &Path, fam_path: &Path) -> io::Result<Self> {
        Self::build(bed_path, bim_path, fam_path, None, None)
    }

    /// Create a new PLINK genotype source with filtering
    pub fn new_with_filter(
        bed_path: &Path,
        bim_path: &Path,
        fam_path: &Path,
        filter: std::sync::Arc<dyn crate::variant_row_filter::VariantRowFilter>,
        filter_stats: std::sync::Arc<dyn crate::variant_row_filter::VariantFilterStatsSink>,
    ) -> io::Result<Self> {
        Self::build(
            bed_path,
            bim_path,
            fam_path,
            Some(filter),
            Some(filter_stats),
        )
    }

    fn build(
        bed_path: &Path,
        bim_path: &Path,
        fam_path: &Path,
        filter: Option<std::sync::Arc<dyn crate::variant_row_filter::VariantRowFilter>>,
        filter_stats: Option<std::sync::Arc<dyn crate::variant_row_filter::VariantFilterStatsSink>>,
    ) -> io::Result<Self> {
        Ok(Self::from_parsed(
            bed_path,
            plink_utils::ParsedBim::read(bim_path)?,
            plink_utils::read_fam_file(fam_path)?,
            filter.zip(filter_stats),
        ))
    }

    /// A source over a `.bim` and `.fam` the caller has already read, so a
    /// caller that inspected them first does not parse them again.
    pub fn from_parsed(
        bed_path: &Path,
        bim: plink_utils::ParsedBim,
        individual_ids: Vec<String>,
        filter: Option<(
            std::sync::Arc<dyn crate::variant_row_filter::VariantRowFilter>,
            std::sync::Arc<dyn crate::variant_row_filter::VariantFilterStatsSink>,
        )>,
    ) -> Self {
        let (filter, filter_stats) = filter.unzip();
        let (bim_records, canonical_variant_ids) = bim.into_parts();
        Self {
            bed_path: bed_path.to_path_buf(),
            bim_records,
            canonical_variant_ids,
            individual_ids,
            variants_by_chrom: RwLock::new(None),
            filter,
            filter_stats,
        }
    }

    /// Preload chromosome grouping (BIM column 1, canonical) into the lazy
    /// cache so subsequent `next_batch` calls can look up variant indices
    /// in O(1).
    fn preload_chromosome_data(&self) {
        if self.variants_by_chrom.read().unwrap().is_some() {
            return;
        }

        let mut variants_by_chrom: HashMap<String, Vec<usize>> = HashMap::new();
        for (idx, record) in self.bim_records.iter().enumerate() {
            variants_by_chrom
                .entry(record.chrom.clone())
                .or_default()
                .push(idx);
        }

        *self.variants_by_chrom.write().unwrap() = Some(variants_by_chrom);
    }
}

impl GenotypeBatchSource for PlinkGenotypeSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        self.preload_chromosome_data();

        let chrom_variant_indices = {
            let guard = self.variants_by_chrom.read().unwrap();
            let map = guard
                .as_ref()
                .expect("preload_chromosome_data populates the cache");
            match map.get(chrom) {
                Some(indices) => indices.clone(),
                None => return Ok(GenotypeBatch::default()),
            }
        };

        let batch_start = start.min(chrom_variant_indices.len());
        let batch_end = (start + count).min(chrom_variant_indices.len());
        if batch_start >= batch_end {
            return Ok(GenotypeBatch::default());
        }
        let batch_variant_indices = &chrom_variant_indices[batch_start..batch_end];

        thread_local! {
            static GENOTYPE_BUFFER: std::cell::RefCell<Vec<ETXRoaringGenotype>> =
                const { std::cell::RefCell::new(Vec::new()) };
        }
        GENOTYPE_BUFFER.with(|buffer| buffer.borrow_mut().clear());

        if let Err(e) = plink_utils::process_plink_specific_variants(
            &self.bed_path,
            &self.individual_ids,
            &self.canonical_variant_ids,
            batch_variant_indices,
            &mut |genotype_bytes, individual_ids, variant_ids| {
                let roaring_genotypes = plink_utils::convert_plink_data_into_etx_roaring_genotypes(
                    genotype_bytes,
                    individual_ids,
                    variant_ids,
                );
                GENOTYPE_BUFFER.with(|buffer| {
                    buffer.borrow_mut().extend(roaring_genotypes);
                });
            },
        ) {
            // An empty batch means "past the end of this chromosome", so returning one
            // here would let the writer commit a short chromosome as a complete one and
            // silently truncate the dataset. Propagate instead.
            return Err(io::Error::other(format!(
                "PlinkGenotypeSource decode error on {chrom} at local variants \
                 {batch_start}..{batch_end}: {e}"
            )));
        };

        let mut rows = Vec::with_capacity(batch_variant_indices.len());
        GENOTYPE_BUFFER.with(|buffer| {
            let genotype_batches = buffer.borrow();
            for (offset, genotype) in genotype_batches.iter().take(count).enumerate() {
                if let Some(ref filter) = self.filter {
                    let (passes, stats) = filter.passes_filter(genotype);
                    if let Some(ref filter_stats) = self.filter_stats {
                        filter_stats.record(&stats);
                    }
                    if !passes {
                        continue;
                    }
                }

                let record = &self.bim_records[batch_variant_indices[offset]];
                rows.push(OrientedVariantRow::provisional_plink(
                    record.chrom.clone(),
                    record.position,
                    genotype.variant_id.clone(),
                    record.allele1.clone(),
                    record.allele2.clone(),
                    genotype.clone(),
                ));
            }
        });

        Ok(GenotypeBatch::new(rows))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.preload_chromosome_data();
        let guard = self.variants_by_chrom.read().unwrap();
        let mut chromosomes: Vec<_> = guard
            .as_ref()
            .expect("preload_chromosome_data populates the cache")
            .keys()
            .cloned()
            .collect();
        chromosomes.sort_by_key(|c| empiroar_core::chromosome::sort_key(c));
        chromosomes
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.preload_chromosome_data();
        let guard = self.variants_by_chrom.read().unwrap();
        guard
            .as_ref()
            .and_then(|map| map.get(chrom))
            .map_or(0, |indices| indices.len())
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.individual_ids.clone()
    }
}

/// Genotype source backed by an in-memory slice of `ETXRoaringGenotype`.
/// Used by callers that already have decoded genotypes and want to write
/// them out via the parquet pipeline (e.g. test fixtures, the
/// `write_genotypes_to_parquet_dataset` helper). Per-variant metadata is
/// reconstructed from the canonical `chrom:pos:ref:alt` variant ID.
pub struct SliceGenotypeSource {
    /// The genotypes organized by chromosome for efficient access
    chrom_groups: HashMap<String, Vec<ETXRoaringGenotype>>,
    /// Sample IDs for the dataset
    sample_ids: Vec<String>,
    /// All chromosomes available in the data
    chromosomes: Vec<String>,
}

impl SliceGenotypeSource {
    /// Create a new SliceGenotypeSource from a slice of genotypes
    pub fn new(genotypes: &[ETXRoaringGenotype], sample_ids: Vec<String>) -> Self {
        Self::new_with_filter(genotypes, sample_ids, None)
    }

    /// Create a new SliceGenotypeSource with optional chromosome filtering
    ///
    /// # Arguments
    /// * `genotypes` - Slice of genotypes to include
    /// * `sample_ids` - Sample IDs for the dataset
    /// * `chromosome_filter` - Optional list of chromosomes to include. If None, all chromosomes found in the data are included.
    pub fn new_with_filter(
        genotypes: &[ETXRoaringGenotype],
        sample_ids: Vec<String>,
        chromosome_filter: Option<&[String]>,
    ) -> Self {
        let mut chrom_groups: HashMap<String, Vec<ETXRoaringGenotype>> = HashMap::new();

        let filter_set: Option<HashSet<String>> =
            chromosome_filter.map(|chroms| chroms.iter().cloned().collect());

        for genotype in genotypes {
            // Unparseable chromosomes (e.g. rsIDs) are silently skipped; this
            // keeps back-compat with callers that mix in exogenous IDs.
            let Some(chrom) = empiroar_core::chromosome::from_variant_id(&genotype.variant_id)
            else {
                continue;
            };
            let chrom = chrom.into_owned();
            if let Some(ref filter) = filter_set {
                if !filter.contains(&chrom) {
                    continue;
                }
            }
            chrom_groups
                .entry(chrom)
                .or_default()
                .push(genotype.clone());
        }

        for variants in chrom_groups.values_mut() {
            variants.sort_by_key(|g| {
                empiroar_core::variant_id::extract_position(&g.variant_id).unwrap_or(0)
            });
        }

        let mut chromosomes: Vec<String> = chrom_groups.keys().cloned().collect();
        chromosomes.sort_by_key(|c| empiroar_core::chromosome::sort_key(c));

        Self {
            chrom_groups,
            sample_ids,
            chromosomes,
        }
    }
}

impl GenotypeBatchSource for SliceGenotypeSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let Some(variants) = self.chrom_groups.get(chrom) else {
            return Ok(GenotypeBatch::default());
        };
        let end = (start + count).min(variants.len());
        if start >= end {
            return Ok(GenotypeBatch::default());
        }

        let mut rows = Vec::with_capacity(end - start);
        for genotype in variants.iter().skip(start).take(end.saturating_sub(start)) {
            let orientation = VariantOrientation {
                encoded_allele_is_alt: genotype.encoded_allele_is_alt(),
                encoded_allele_flip: genotype.encoded_allele_flip(),
            };
            rows.push(OrientedVariantRow::new(
                VariantMetadata::from_variant_id(&genotype.variant_id, chrom),
                orientation,
                genotype.clone(),
            ));
        }

        Ok(GenotypeBatch::new(rows))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.chromosomes.clone()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.chrom_groups
            .get(chrom)
            .map_or(0, |variants| variants.len())
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.sample_ids.clone()
    }
}
