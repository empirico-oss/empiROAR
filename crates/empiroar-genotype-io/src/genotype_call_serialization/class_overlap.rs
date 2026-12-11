use std::fmt;

use croaring::Bitmap;

/// A genotype row that places a sample in more than one of `hets`,
/// `encoded_homs` and `missings`. The writer refuses it: the analysis
/// kernels resolve an overlap by their own precedence, so storing one would
/// make results depend on which kernel read it.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct GenotypeClassOverlap {
    variant_id: String,
    overlaps: Vec<PairOverlap>,
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
struct PairOverlap {
    pair: &'static str,
    samples: u64,
}

impl fmt::Display for GenotypeClassOverlap {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "corrupt genotype row `{}`: a sample may hold only one of hets, encoded_homs \
             and missings, but",
            self.variant_id
        )?;
        for (i, overlap) in self.overlaps.iter().enumerate() {
            let separator = if i == 0 { "" } else { ";" };
            write!(
                f,
                "{separator} {} share {} sample(s)",
                overlap.pair, overlap.samples
            )?;
        }
        Ok(())
    }
}

impl std::error::Error for GenotypeClassOverlap {}

/// Refuses a row whose classes intersect. `intersect` stops at the first
/// shared sample; the count is only taken on the refusal path.
pub(crate) fn ensure_disjoint_classes(
    variant_id: &str,
    hets: &Bitmap,
    encoded_homs: &Bitmap,
    missings: &Bitmap,
) -> Result<(), GenotypeClassOverlap> {
    let overlaps: Vec<PairOverlap> = [
        ("hets and encoded_homs", hets, encoded_homs),
        ("hets and missings", hets, missings),
        ("encoded_homs and missings", encoded_homs, missings),
    ]
    .into_iter()
    .filter(|(_, a, b)| a.intersect(b))
    .map(|(pair, a, b)| PairOverlap {
        pair,
        samples: a.and_cardinality(b),
    })
    .collect();
    if overlaps.is_empty() {
        Ok(())
    } else {
        Err(GenotypeClassOverlap {
            variant_id: variant_id.to_string(),
            overlaps,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn disjoint_classes_pass() {
        let result = ensure_disjoint_classes(
            "v",
            &Bitmap::of(&[1, 2]),
            &Bitmap::of(&[3]),
            &Bitmap::of(&[4, 70_000]),
        );
        assert_eq!(result, Ok(()));
    }

    #[test]
    fn every_overlapping_pair_is_named_with_its_sample_count() {
        let error = ensure_disjoint_classes(
            "chr1:10:A:T",
            &Bitmap::of(&[1, 2, 3]),
            &Bitmap::of(&[2, 3]),
            &Bitmap::of(&[3, 9]),
        )
        .unwrap_err();
        assert_eq!(
            error.to_string(),
            "corrupt genotype row `chr1:10:A:T`: a sample may hold only one of hets, \
             encoded_homs and missings, but hets and encoded_homs share 2 sample(s); hets \
             and missings share 1 sample(s); encoded_homs and missings share 1 sample(s)"
        );
    }
}
