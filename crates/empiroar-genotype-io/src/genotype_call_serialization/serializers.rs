use std::convert::TryInto;
use std::time::Instant;

use croaring::Portable;
use empiroar_core::genetic_utils::ETXRoaringGenotype;

use super::portable_scope::{self, ScopedBitmap};
use super::{ensure_disjoint_classes, GenotypeClassOverlap, GenotypeSerializer};
use crate::container_scope::ContainerScope;

/// One genotype cell's decode cost. Summed across a batch, then recorded once.
#[derive(Debug, Clone, Copy, Default)]
pub struct DecodeContribution {
    pub payload_bytes: u64,
    pub containers_decoded: u64,
    pub containers_skipped: u64,
    pub cpu_ns: u64,
}

/// Default implementation using Roaring Bitmap's portable format
pub struct PortableGenotypeSerializer;

impl GenotypeSerializer for PortableGenotypeSerializer {
    fn serialize(&self, genotype: &ETXRoaringGenotype) -> Result<Vec<u8>, GenotypeClassOverlap> {
        ensure_disjoint_classes(
            &genotype.variant_id,
            &genotype.hets,
            &genotype.encoded_homs,
            &genotype.missings,
        )?;
        let mut buffer = Vec::new();

        // Simple serialization - just concatenate the bitmap serializations
        let hets_bytes = genotype.hets.serialize::<Portable>();
        let alt_homs_bytes = genotype.encoded_homs.serialize::<Portable>();
        let missings_bytes = genotype.missings.serialize::<Portable>();

        // Store lengths and data
        buffer.extend_from_slice(&(hets_bytes.len() as u32).to_le_bytes());
        buffer.extend_from_slice(&(alt_homs_bytes.len() as u32).to_le_bytes());
        buffer.extend_from_slice(&(missings_bytes.len() as u32).to_le_bytes());

        buffer.extend_from_slice(&hets_bytes);
        buffer.extend_from_slice(&alt_homs_bytes);
        buffer.extend_from_slice(&missings_bytes);

        Ok(buffer)
    }

    fn deserialize(&self, data: &[u8], variant_id: &str) -> Option<ETXRoaringGenotype> {
        self.deserialize_with_scope(data, variant_id, &ContainerScope::full())
            .map(|(genotype, _)| genotype)
    }
}

impl PortableGenotypeSerializer {
    /// Deserialize, keeping only roaring containers named by `scope`.
    ///
    /// A full scope is the plain path. The contribution is the caller's to
    /// sum; this method does not touch the process-wide counters, so a batch
    /// can record once.
    pub fn deserialize_with_scope(
        &self,
        data: &[u8],
        variant_id: &str,
        scope: &ContainerScope,
    ) -> Option<(ETXRoaringGenotype, DecodeContribution)> {
        if data.len() < 12 {
            return None;
        }
        let hets_size = u32::from_le_bytes(data[0..4].try_into().ok()?) as usize;
        let alt_homs_size = u32::from_le_bytes(data[4..8].try_into().ok()?) as usize;
        let missings_size = u32::from_le_bytes(data[8..12].try_into().ok()?) as usize;
        let hets_offset = 12;
        let alt_homs_offset = hets_offset + hets_size;
        let missings_offset = alt_homs_offset + alt_homs_size;
        if data.len() < missings_offset + missings_size {
            return None;
        }

        let started = Instant::now();
        let hets = decode_bitmap(&data[hets_offset..hets_offset + hets_size], scope)?;
        let encoded_homs = decode_bitmap(
            &data[alt_homs_offset..alt_homs_offset + alt_homs_size],
            scope,
        )?;
        let missings = decode_bitmap(
            &data[missings_offset..missings_offset + missings_size],
            scope,
        )?;
        let cpu_ns = started.elapsed().as_nanos() as u64;

        let genotype = ETXRoaringGenotype::from_bitmaps(
            variant_id.to_string(),
            hets.bitmap,
            encoded_homs.bitmap,
            missings.bitmap,
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        );
        let contribution = DecodeContribution {
            payload_bytes: (hets.payload_bytes
                + encoded_homs.payload_bytes
                + missings.payload_bytes) as u64,
            containers_decoded: (hets.containers_decoded
                + encoded_homs.containers_decoded
                + missings.containers_decoded) as u64,
            containers_skipped: (hets.containers_skipped
                + encoded_homs.containers_skipped
                + missings.containers_skipped) as u64,
            cpu_ns,
        };
        Some((genotype, contribution))
    }
}

fn decode_bitmap(data: &[u8], scope: &ContainerScope) -> Option<ScopedBitmap> {
    portable_scope::deserialize_scoped(data, scope)
}

#[cfg(test)]
mod tests {
    use super::*;
    use croaring::Bitmap;

    fn genotype_touching(keys: &[u32]) -> ETXRoaringGenotype {
        let mut hets = Bitmap::new();
        let mut encoded_homs = Bitmap::new();
        let mut missings = Bitmap::new();
        for (i, key) in keys.iter().enumerate() {
            let index = key * crate::container_scope::CONTAINER_WIDTH + 3;
            match i % 3 {
                0 => hets.add(index),
                1 => encoded_homs.add(index),
                _ => missings.add(index),
            }
        }
        ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:T".to_string(),
            hets,
            encoded_homs,
            missings,
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        )
    }

    #[test]
    fn deserialize_with_full_scope_matches_deserialize() {
        let serializer = PortableGenotypeSerializer;
        let genotype = genotype_touching(&[0, 1, 2, 3]);
        let bytes = serializer.serialize(&genotype).unwrap();
        let plain = serializer.deserialize(&bytes, "chr1:1:A:T").unwrap();
        let (scoped, contribution) = serializer
            .deserialize_with_scope(&bytes, "chr1:1:A:T", &ContainerScope::full())
            .unwrap();
        assert_eq!(plain.hets, scoped.hets);
        assert_eq!(plain.encoded_homs, scoped.encoded_homs);
        assert_eq!(plain.missings, scoped.missings);
        assert_eq!(contribution.containers_skipped, 0);
        assert!(contribution.containers_decoded > 0);
    }

    #[test]
    fn scoped_deserialize_drops_containers_outside_the_scope() {
        let serializer = PortableGenotypeSerializer;
        let genotype = genotype_touching(&[0, 1, 2, 3]);
        let bytes = serializer.serialize(&genotype).unwrap();
        let mut samples = Bitmap::new();
        samples.add(3);
        let scope =
            ContainerScope::from_samples(&samples, 4 * crate::container_scope::CONTAINER_WIDTH);
        let (scoped, contribution) = serializer
            .deserialize_with_scope(&bytes, "chr1:1:A:T", &scope)
            .unwrap();
        assert!(scoped.hets.contains(3));
        assert!(!scoped
            .hets
            .contains(crate::container_scope::CONTAINER_WIDTH + 3));
        assert!(contribution.containers_skipped > 0);
    }

    #[test]
    fn serialize_writes_encoded_homs_in_the_second_length_prefixed_slot() {
        let mut hets = Bitmap::new();
        hets.add(1);
        let mut encoded_homs = Bitmap::new();
        encoded_homs.add(2);
        let mut missings = Bitmap::new();
        missings.add(3);
        let genotype = ETXRoaringGenotype::from_bitmaps(
            "chr1:1:A:T".to_string(),
            hets,
            encoded_homs,
            missings,
            empiroar_core::genotype_orientation::VariantOrientation::PROVISIONAL_PLINK,
        );
        let bytes = PortableGenotypeSerializer.serialize(&genotype).unwrap();
        let hets_len = u32::from_le_bytes(bytes[0..4].try_into().unwrap()) as usize;
        let hom_len = u32::from_le_bytes(bytes[4..8].try_into().unwrap()) as usize;
        let miss_len = u32::from_le_bytes(bytes[8..12].try_into().unwrap()) as usize;
        let hets_bytes = genotype.hets.serialize::<Portable>();
        let hom_bytes = genotype.encoded_homs.serialize::<Portable>();
        let miss_bytes = genotype.missings.serialize::<Portable>();
        assert_eq!(&bytes[12..12 + hets_len], hets_bytes.as_slice());
        assert_eq!(
            &bytes[12 + hets_len..12 + hets_len + hom_len],
            hom_bytes.as_slice()
        );
        assert_eq!(&bytes[12 + hets_len + hom_len..], miss_bytes.as_slice());
        assert_ne!(hets_bytes, hom_bytes);
        assert_ne!(hom_bytes, miss_bytes);
        assert_eq!(bytes.len(), 12 + hets_len + hom_len + miss_len);
    }

    #[test]
    fn serialize_refuses_overlapping_classes() {
        let mut genotype = genotype_touching(&[0]);
        genotype.hets.add(5);
        genotype.missings.add(5);
        let error = PortableGenotypeSerializer.serialize(&genotype).unwrap_err();
        assert!(
            error
                .to_string()
                .contains("`chr1:1:A:T`: a sample may hold only one"),
            "{error}"
        );
    }
}
