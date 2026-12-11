//! Convert-time minor-allele bitmap encoding decorator.

use rayon::prelude::*;
use std::io;

use empiroar_core::genetic_utils::ETXRoaringGenotype;
use empiroar_core::genotype_orientation::{encode_to_minor_allele_into, VariantOrientation};
use empiroar_core::hard_call_rule::HardCallRule;
use empiroar_genotype_io::genetic_entity_repo::ROW_PAR_THRESHOLD;
use empiroar_genotype_io::parquet_utils::genotype_source::{GenotypeBatch, GenotypeBatchSource};
use empiroar_genotype_io::parquet_utils::OrientedVariantRow;

/// Decorates a `GenotypeBatchSource` with full-cohort minor-allele bitmap encoding.
pub struct MinorEncodingSource<S: GenotypeBatchSource> {
    inner: S,
    master_n_samples: u32,
    input_minor_allele_encoded: bool,
}

impl<S: GenotypeBatchSource> MinorEncodingSource<S> {
    pub fn wrap(inner: S, master_n_samples: u32, input_minor_allele_encoded: bool) -> Self {
        Self {
            inner,
            master_n_samples,
            input_minor_allele_encoded,
        }
    }

    pub fn inner(&self) -> &S {
        &self.inner
    }

    fn encode_batch(&self, batch: GenotypeBatch) -> GenotypeBatch {
        if batch.is_empty() {
            return batch;
        }

        let master_n_samples = self.master_n_samples;
        let input_minor = self.input_minor_allele_encoded;

        let rows: Vec<OrientedVariantRow> = batch
            .rows
            .into_par_iter()
            .with_min_len(ROW_PAR_THRESHOLD)
            .map(|row| {
                let orientation = row.orientation();
                let current_flip = input_minor.then_some(orientation.encoded_allele_flip);
                let mut out = ETXRoaringGenotype::new(row.genotype().variant_id.clone());
                let flip = encode_to_minor_allele_into(
                    row.genotype(),
                    orientation.encoded_allele_is_alt,
                    current_flip,
                    master_n_samples,
                    &mut out,
                );
                OrientedVariantRow::new(
                    row.metadata().clone(),
                    VariantOrientation {
                        encoded_allele_is_alt: orientation.encoded_allele_is_alt,
                        encoded_allele_flip: flip,
                    },
                    out,
                )
            })
            .collect();

        GenotypeBatch::new(rows)
    }
}

impl<S: GenotypeBatchSource> GenotypeBatchSource for MinorEncodingSource<S> {
    fn next_batch(&self, chrom: &str, start: usize, count: usize) -> io::Result<GenotypeBatch> {
        let batch = self.inner.next_batch(chrom, start, count)?;
        Ok(self.encode_batch(batch))
    }

    fn get_chromosomes(&self) -> Vec<String> {
        self.inner.get_chromosomes()
    }

    fn get_variants_per_chrom(&self, chrom: &str) -> usize {
        self.inner.get_variants_per_chrom(chrom)
    }

    fn get_sample_ids(&self) -> Vec<String> {
        self.inner.get_sample_ids()
    }

    fn hard_calls(&self) -> Option<HardCallRule> {
        self.inner.hard_calls()
    }
}

/// The lifetime is carried through rather than defaulted to `'static`: a source may
/// borrow what it reads (`empiroar-trees` borrows its tree sequence so that dropping
/// the source frees it), and this decorator is on every ingest path.
pub fn wrap_with_minor_encoding<'a>(
    source: Box<dyn GenotypeBatchSource + 'a>,
    master_n_samples: u32,
    input_minor_allele_encoded: bool,
) -> Box<dyn GenotypeBatchSource + 'a> {
    Box::new(MinorEncodingSource::wrap(
        source,
        master_n_samples,
        input_minor_allele_encoded,
    ))
}

#[cfg(test)]
mod tests {
    use super::*;
    use croaring::Bitmap;
    use empiroar_core::genotype_orientation::VariantOrientation;
    use empiroar_genotype_io::parquet_utils::{RoarVariantInfo, VariantMetadata};

    const N: u32 = 10;

    fn bitmap(indices: &[u32]) -> Bitmap {
        let mut b = Bitmap::new();
        for &i in indices {
            b.add(i);
        }
        b
    }

    /// A one-variant source with caller-controlled carrier bitmaps, emitted
    /// with `PROVISIONAL_PLINK` orientation (encoded_allele_is_alt=true,
    /// flip=false — i.e. not yet minor-encoded).
    struct SingleVariantSource {
        hets: Bitmap,
        alt_homs: Bitmap,
        missings: Bitmap,
    }

    impl GenotypeBatchSource for SingleVariantSource {
        fn next_batch(
            &self,
            chrom: &str,
            _start: usize,
            _count: usize,
        ) -> io::Result<GenotypeBatch> {
            let vid = format!("{chrom}:100:A:T");
            let row = OrientedVariantRow::new(
                VariantMetadata {
                    chrom: chrom.to_string(),
                    pos: 100,
                    id: vid.clone(),
                    ref_allele: "A".to_string(),
                    alt_allele: "T".to_string(),
                    info: RoarVariantInfo::empty(),
                },
                VariantOrientation::PROVISIONAL_PLINK,
                ETXRoaringGenotype::from_bitmaps(
                    vid,
                    self.hets.clone(),
                    self.alt_homs.clone(),
                    self.missings.clone(),
                    VariantOrientation::PROVISIONAL_PLINK,
                ),
            );
            Ok(GenotypeBatch::new(vec![row]))
        }

        fn get_chromosomes(&self) -> Vec<String> {
            vec!["chr1".to_string()]
        }

        fn get_variants_per_chrom(&self, _chrom: &str) -> usize {
            1
        }

        fn get_sample_ids(&self) -> Vec<String> {
            (0..N).map(|i| format!("s{i}")).collect()
        }
    }

    /// ALT already the minor allele (few alt copies): minor-encoding is a
    /// no-op on the bitmaps — hets/alt_homs/missings pass through unchanged,
    /// flip stays false, and encoded_allele_is_alt stays true.
    #[test]
    fn encode_batch_alt_minor_preserves_bitmaps_no_flip() {
        // ac_alt = 2*|alt_homs| + |hets| = 2*1 + 1 = 3; ac_ref = 2*7 + 1 = 15.
        // ac_alt < ac_ref -> alt is minor -> no complement.
        let hets = bitmap(&[0]);
        let alt_homs = bitmap(&[1]);
        let missings = bitmap(&[9]);
        let src = SingleVariantSource {
            hets: hets.clone(),
            alt_homs: alt_homs.clone(),
            missings: missings.clone(),
        };
        let encoder = MinorEncodingSource::wrap(src, N, false);
        let batch = encoder.next_batch("chr1", 0, 1).unwrap();
        assert_eq!(batch.len(), 1);
        let row = &batch.rows[0];
        let g = row.genotype();
        assert_eq!(g.hets.to_vec(), hets.to_vec(), "hets unchanged");
        assert_eq!(
            g.encoded_homs.to_vec(),
            alt_homs.to_vec(),
            "alt is minor -> alt_homs unchanged"
        );
        assert_eq!(g.missings.to_vec(), missings.to_vec(), "missings unchanged");
        assert!(
            row.orientation().encoded_allele_is_alt,
            "encoded_allele_is_alt must remain true"
        );
        assert!(
            !row.orientation().encoded_allele_flip,
            "alt-minor must not flip"
        );
    }

    /// REF is the minor allele (alt is common): minor-encoding complements
    /// `encoded_homs` to full-cohort hom-ref set and sets flip=true. Hets
    /// and missings are invariant under encoding.
    #[test]
    fn encode_batch_ref_minor_complements_alt_homs_and_flips() {
        // alt_homs = {2,3,4,5,6}, hets = {0}, missings = {9}.
        // ac_alt = 2*5 + 1 = 11; ac_ref = 2*(10-5-1-1) + 1 = 2*3 + 1 = 7.
        // ac_ref < ac_alt -> ref is minor -> complement fires (flip=true).
        let hets = bitmap(&[0]);
        let alt_homs = bitmap(&[2, 3, 4, 5, 6]);
        let missings = bitmap(&[9]);
        let src = SingleVariantSource {
            hets: hets.clone(),
            alt_homs,
            missings: missings.clone(),
        };
        let encoder = MinorEncodingSource::wrap(src, N, false);
        let batch = encoder.next_batch("chr1", 0, 1).unwrap();
        let row = &batch.rows[0];
        let g = row.genotype();

        // Complement of (hets ∪ alt_homs ∪ missings) over 0..N:
        // occupied = {0,2,3,4,5,6,9}; complement = {1,7,8}.
        assert_eq!(
            g.encoded_homs.to_vec(),
            vec![1, 7, 8],
            "ref-minor must store hom-ref complement in encoded_homs"
        );
        assert_eq!(
            g.hets.to_vec(),
            hets.to_vec(),
            "hets invariant under encoding"
        );
        assert_eq!(g.missings.to_vec(), missings.to_vec(), "missings invariant");
        assert!(
            row.orientation().encoded_allele_flip,
            "ref-minor must set encoded_allele_flip=true"
        );
    }

    /// Empty batch short-circuits: encode_batch returns it untouched.
    #[test]
    fn encode_batch_empty_is_passthrough() {
        let src = SingleVariantSource {
            hets: Bitmap::new(),
            alt_homs: Bitmap::new(),
            missings: Bitmap::new(),
        };
        let encoder = MinorEncodingSource::wrap(src, N, false);
        let empty = GenotypeBatch::new(vec![]);
        assert!(encoder.encode_batch(empty).is_empty());
    }

    /// Delegating trait methods forward to the inner source unchanged, and
    /// `inner()` exposes the wrapped source.
    #[test]
    fn delegating_methods_forward_to_inner() {
        let src = SingleVariantSource {
            hets: Bitmap::new(),
            alt_homs: Bitmap::new(),
            missings: Bitmap::new(),
        };
        let encoder = MinorEncodingSource::wrap(src, N, false);
        assert_eq!(encoder.get_chromosomes(), vec!["chr1".to_string()]);
        assert_eq!(encoder.get_variants_per_chrom("chr1"), 1);
        assert_eq!(encoder.get_sample_ids().len(), N as usize);
        assert_eq!(encoder.inner().get_variants_per_chrom("chr1"), 1);
    }

    /// `wrap_with_minor_encoding` boxes the decorator; encoding still applies
    /// through the trait object (ref-minor complement path).
    #[test]
    fn wrap_with_minor_encoding_boxes_and_encodes() {
        let src = SingleVariantSource {
            hets: bitmap(&[0]),
            alt_homs: bitmap(&[2, 3, 4, 5, 6]),
            missings: bitmap(&[9]),
        };
        let boxed = wrap_with_minor_encoding(Box::new(src), N, false);
        let batch = boxed.next_batch("chr1", 0, 1).unwrap();
        assert_eq!(
            batch.rows[0].genotype().encoded_homs.to_vec(),
            vec![1, 7, 8]
        );
    }
}
