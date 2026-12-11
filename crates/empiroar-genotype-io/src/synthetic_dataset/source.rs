//! In-memory [`GenotypeBatchSource`] over synthetic rows, grouped by chromosome.

use std::collections::HashMap;
use std::io;

use croaring::Bitmap;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::VariantOrientation;

use super::SyntheticRow;
use crate::parquet_utils::genotype_source::{GenotypeBatch, GenotypeBatchSource, VariantMetadata};
use crate::parquet_utils::oriented_variant_row::OrientedVariantRow;

pub(super) struct SyntheticSource {
    sample_ids: Vec<String>,
    /// Chromosome -> rows sorted by position, then id.
    by_chrom: HashMap<String, Vec<PlacedRow>>,
    ref_allele: &'static str,
    alt_allele: &'static str,
}

/// A [`SyntheticRow`] whose chromosome is its `by_chrom` key.
struct PlacedRow {
    id: String,
    pos: u32,
    hets: Bitmap,
    encoded_homs: Bitmap,
    missings: Bitmap,
}

impl SyntheticSource {
    pub(super) fn new(
        sample_ids: Vec<String>,
        rows: Vec<SyntheticRow>,
        ref_allele: &'static str,
        alt_allele: &'static str,
    ) -> Self {
        let mut by_chrom: HashMap<String, Vec<PlacedRow>> = HashMap::new();
        for SyntheticRow {
            id,
            chrom,
            pos,
            hets,
            encoded_homs,
            missings,
        } in rows
        {
            by_chrom.entry(chrom).or_default().push(PlacedRow {
                id,
                pos,
                hets,
                encoded_homs,
                missings,
            });
        }
        for rows in by_chrom.values_mut() {
            rows.sort_by(|a, b| a.pos.cmp(&b.pos).then_with(|| a.id.cmp(&b.id)));
        }
        Self {
            sample_ids,
            by_chrom,
            ref_allele,
            alt_allele,
        }
    }

    pub(super) fn ordered_chromosomes(&self) -> Vec<String> {
        let mut chromosomes: Vec<String> = self.by_chrom.keys().cloned().collect();
        chromosomes.sort_by(|a, b| empiroar_core::chromosome::compare(a, b));
        chromosomes
    }

    fn oriented(&self, chrom: &str, row: &PlacedRow) -> OrientedVariantRow {
        let metadata = VariantMetadata {
            chrom: chrom.to_owned(),
            pos: row.pos,
            id: row.id.clone(),
            ref_allele: self.ref_allele.to_owned(),
            alt_allele: self.alt_allele.to_owned(),
            info: Default::default(),
        };
        let genotype = ETXRoaringGenotype::from_bitmaps(
            row.id.clone(),
            row.hets.clone(),
            row.encoded_homs.clone(),
            row.missings.clone(),
            VariantOrientation::PROVISIONAL_PLINK,
        );
        OrientedVariantRow::new(metadata, VariantOrientation::PROVISIONAL_PLINK, genotype)
    }
}

impl GenotypeBatchSource for SyntheticSource {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let Some(rows) = self.by_chrom.get(chrom) else {
            return Ok(GenotypeBatch::default());
        };
        let end = (start + count).min(rows.len());
        if start >= end {
            return Ok(GenotypeBatch::default());
        }
        Ok(GenotypeBatch::new(
            rows[start..end]
                .iter()
                .map(|row| self.oriented(chrom, row))
                .collect(),
        ))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.ordered_chromosomes()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.by_chrom.get(chrom).map_or(0, Vec::len)
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.sample_ids.clone()
    }
}
