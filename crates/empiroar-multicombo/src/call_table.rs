//! ALT-coded call bitmaps of every referenced variant, keyed by dataset id.

use std::collections::HashMap;
use std::sync::OnceLock;

use croaring::Bitmap;
use empiroar_core::genotype_orientation::ParquetAltCoded;

use crate::resolver::VariantIdSet;

/// Built by one fold over the plan's read allowlist, then shared read-only by
/// every combo evaluation. Indices are master sample order.
#[derive(Debug)]
pub(crate) struct CallTable {
    n_samples: u32,
    variants: HashMap<String, VariantCalls>,
}

impl CallTable {
    pub(crate) fn new(n_samples: u32) -> Self {
        Self {
            n_samples,
            variants: HashMap::new(),
        }
    }

    /// Absorb one decoded variant. `calls` must already be ALT-coded.
    ///
    /// Stored slots can overlap. They are made disjoint with the precedence
    /// GWAS reads a dosage with, hom-alt > het > missing
    /// (`empiroar_core::genotype_orientation::resolve_alt_dosage_aligned`),
    /// so a single-variant combo gives the values GWAS sees on that row.
    pub(crate) fn insert(&mut self, id: &str, calls: ParquetAltCoded<'_>) {
        let genotype = calls.genotype();
        let encoded_homs = genotype.encoded_homs.clone();
        let hets = genotype.hets.andnot(&encoded_homs);
        let mut missings = genotype.missings.andnot(&encoded_homs);
        missings.andnot_inplace(&genotype.hets);
        self.variants.insert(
            id.to_string(),
            VariantCalls::new(hets, encoded_homs, missings),
        );
    }

    /// Combine two partial tables from a parallel fold.
    pub(crate) fn merge(mut self, other: Self) -> Self {
        debug_assert_eq!(self.n_samples, other.n_samples);
        self.variants.extend(other.variants);
        self
    }

    pub(crate) fn n_samples(&self) -> u32 {
        self.n_samples
    }

    #[cfg(test)]
    pub(crate) fn ids(&self) -> impl Iterator<Item = &str> {
        self.variants.keys().map(String::as_str)
    }

    pub(crate) fn get(&self, id: &str) -> Option<(&str, &VariantCalls)> {
        self.variants
            .get_key_value(id)
            .map(|(id, calls)| (id.as_str(), calls))
    }
}

impl VariantIdSet for CallTable {
    fn contains_id(&self, id: &str) -> bool {
        self.variants.contains_key(id)
    }
}

#[cfg(test)]
impl VariantIdSet for std::collections::HashSet<String> {
    fn contains_id(&self, id: &str) -> bool {
        self.contains(id)
    }
}

/// Three disjoint slots per variant; hom-ref is implicit. The two unions are
/// the operands of a call-0 term, built on first use and kept for the run, so
/// only variants a call-0 term references pay for them.
#[derive(Debug)]
pub(crate) struct VariantCalls {
    hets: Bitmap,
    encoded_homs: Bitmap,
    missings: Bitmap,
    carriers: OnceLock<Bitmap>,
    carriers_or_missing: OnceLock<Bitmap>,
}

impl VariantCalls {
    pub(crate) fn new(hets: Bitmap, encoded_homs: Bitmap, missings: Bitmap) -> Self {
        Self {
            hets,
            encoded_homs,
            missings,
            carriers: OnceLock::new(),
            carriers_or_missing: OnceLock::new(),
        }
    }

    pub(crate) fn hets(&self) -> &Bitmap {
        &self.hets
    }

    pub(crate) fn encoded_homs(&self) -> &Bitmap {
        &self.encoded_homs
    }

    pub(crate) fn missings(&self) -> &Bitmap {
        &self.missings
    }

    pub(crate) fn carriers(&self) -> &Bitmap {
        self.carriers
            .get_or_init(|| self.hets.or(&self.encoded_homs))
    }

    /// Whether either run-level union has been built.
    #[cfg(test)]
    pub(crate) fn holds_unions(&self) -> bool {
        self.carriers.get().is_some() || self.carriers_or_missing.get().is_some()
    }

    pub(crate) fn carriers_or_missing(&self) -> &Bitmap {
        self.carriers_or_missing.get_or_init(|| {
            let mut union = self.hets.or(&self.encoded_homs);
            union.or_inplace(&self.missings);
            union
        })
    }
}

#[cfg(test)]
mod tests {
    use croaring::Bitmap;
    use empiroar_core::genotype_orientation::resolve_alt_dosage_parquet_alt;
    use empiroar_core::ETXRoaringGenotype;
    use serde_json::json;

    use super::*;
    use crate::test_cohort::evaluate;
    use crate::MissingPolicy;

    const ID: &str = "chr1:14692:C:A";

    /// Sample 1 is het and hom, 2 het and missing, 3 hom and missing, 4
    /// missing only, 5 hom-ref.
    fn overlapping() -> ETXRoaringGenotype {
        let mut row = ETXRoaringGenotype::new(ID.to_owned());
        row.hets = Bitmap::of(&[0, 1, 2]);
        row.encoded_homs = Bitmap::of(&[1, 3]);
        row.missings = Bitmap::of(&[2, 3, 4]);
        row
    }

    #[test]
    fn overlapping_slots_take_the_gwas_dosage_precedence() {
        let row = overlapping();
        let stored = ParquetAltCoded::from_harmonized_genotype(&row);
        let mut table = CallTable::new(6);
        table.insert(ID, stored);
        let gwas: Vec<Option<u8>> = (0..6)
            .map(|sample| {
                let dosage = resolve_alt_dosage_parquet_alt(stored, sample, f64::NAN);
                (!dosage.is_nan()).then_some(dosage as u8)
            })
            .collect();
        assert_eq!(gwas, [Some(1), Some(2), Some(1), Some(2), None, Some(0)]);

        for call in [0u8, 1, 2] {
            let combo = json!({"type": "multicombo", "name": "one", "default_value": 0,
                "conditions": [{"output_value": 1, "variant_calls": [{"variant": ID, "call": call}]}]});
            for policy in [
                MissingPolicy::NullIfAmbiguous,
                MissingPolicy::DefaultIfAnyMissing,
            ] {
                let values = evaluate(&combo.to_string(), &table, policy).remove(0);
                let expected: Vec<Option<u8>> = gwas
                    .iter()
                    .map(|dosage| match dosage {
                        Some(k) => Some(u8::from(*k == call)),
                        None if policy == MissingPolicy::NullIfAmbiguous => None,
                        None => Some(0),
                    })
                    .collect();
                assert_eq!(values, expected, "call {call} under {policy:?}");
            }
        }
    }
}
