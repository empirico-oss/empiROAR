//! The validated combos, their deduplicated variants, and the one read allowlist.

use std::collections::BTreeSet;

use crate::resolver::VariantResolver;
use crate::spec::{Combo, ComboSpec};
use crate::variant_key::VariantKey;

#[derive(Debug)]
pub(crate) struct ComboPlan {
    combos: Vec<Combo>,
    variants: BTreeSet<VariantKey>,
    read_allowlist: Vec<String>,
}

impl ComboPlan {
    /// The resolver decides which dataset ids each variant may be stored under.
    pub(crate) fn new(spec: ComboSpec, resolver: &VariantResolver) -> Self {
        let combos = spec.into_combos();
        let variants: BTreeSet<VariantKey> = combos
            .iter()
            .flat_map(|combo| combo.referenced().iter().cloned())
            .collect();
        let read_allowlist: BTreeSet<String> = variants
            .iter()
            .flat_map(|v| resolver.ids_to_read(v))
            .collect();
        Self {
            combos,
            variants,
            read_allowlist: read_allowlist.into_iter().collect(),
        }
    }

    pub(crate) fn combos(&self) -> &[Combo] {
        &self.combos
    }

    /// Dataset ids to read, sorted. Ids the dataset lacks are expected.
    pub(crate) fn read_allowlist(&self) -> &[String] {
        &self.read_allowlist
    }

    pub(crate) fn variants(&self) -> impl Iterator<Item = &VariantKey> {
        self.variants.iter()
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::OrientationPolicy;
    use crate::spec::Anchor;

    fn plan(jsonl: &str, policy: OrientationPolicy) -> ComboPlan {
        let spec = ComboSpec::from_jsonl(jsonl.as_bytes()).unwrap();
        ComboPlan::new(spec, &VariantResolver::new(policy))
    }

    const TWO_COMBOS: &str = r#"{"type":"multicombo","name":"cross","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr7:117559590:ATCT:A","call":1},{"variant":"1:55039874:G:A","call":1}]}]}
{"type":"multicombo","name":"same","default_value":0,"conditions":[{"output_value":1,"variant_calls":[{"variant":"chr1:55039874:G:A","call":[1,2]}]}]}"#;

    #[test]
    fn anchors_on_the_lowest_chromosome_and_its_minimum_position() {
        let plan = plan(TWO_COMBOS, OrientationPolicy::RemapSwapped);
        let cross = &plan.combos()[0];
        assert_eq!(
            cross.anchor(),
            Anchor {
                chrom: "chr1",
                position: 55039874
            }
        );
        assert_eq!(cross.chromosomes(), ["chr1", "chr7"]);
        assert_eq!(cross.entity_id(), "combo:cross");
    }

    #[test]
    fn deduplicates_variants_across_combos_and_spellings() {
        let plan = plan(TWO_COMBOS, OrientationPolicy::RemapSwapped);
        assert_eq!(plan.variants().count(), 2);
    }

    #[test]
    fn allowlist_holds_both_orientations_only_when_remapping() {
        let remap = plan(TWO_COMBOS, OrientationPolicy::RemapSwapped);
        let exact = plan(TWO_COMBOS, OrientationPolicy::ExactOnly);
        let has = |p: &ComboPlan, id: &str| p.read_allowlist().iter().any(|x| x == id);
        assert!(has(&remap, "chr1:55039874:G:A") && has(&remap, "1:55039874:G:A"));
        assert!(has(&remap, "chr1:55039874:A:G"));
        assert!(has(&exact, "chr1:55039874:G:A"));
        assert!(!has(&exact, "chr1:55039874:A:G"));
        assert_eq!(exact.read_allowlist().len(), 4);
    }
}
