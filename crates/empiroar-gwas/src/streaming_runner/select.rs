//! Per-block binary and quantitative phenotype selection.

use std::borrow::Cow;
use std::collections::HashSet;

use empiroar_core::phenotype::PhenotypeBitmap;

/// What the work manifest leaves to compute for one `(sample_set, chromosome)`.
///
/// The manifest lists remaining work only, so a pair it omits is one whose
/// partitions all exist. That is `Complete`, never "no filter".
#[derive(Debug, Clone, Copy)]
pub(crate) enum ManifestSelection<'a> {
    /// No manifest: every loaded phenotype is work.
    Unfiltered,
    /// Every partition of the pair exists: nothing is work.
    Complete,
    /// The phenotypes whose partitions do not exist yet.
    Remaining(&'a HashSet<String>),
}

impl ManifestSelection<'_> {
    pub(crate) fn selects(self, phenotype_id: &str) -> bool {
        match self {
            Self::Unfiltered => true,
            Self::Complete => false,
            Self::Remaining(ids) => ids.contains(phenotype_id),
        }
    }
}

/// Pure per-chromosome phenotype filter for the binary GWAS path.
///
/// Returns the original slice before any allocation when the manifest is
/// `Unfiltered` and the case-count gate is off, and an empty borrowed slice
/// for `Complete`. An active gate must not take the first return: a gated
/// phenotype left in the slice reaches `score_path::resolve_logistic_fit`,
/// which records `MissingPrecomputedNullModel` and, when the Fisher policy
/// emits for a missing null model, emits Fisher rows. `is_case_gated` is
/// consulted only when `case_gate_active` is true, so an off gate does not
/// look at a skip set.
pub(super) fn select_binary_phenotypes_for_block<'a>(
    phenotypes: &'a [PhenotypeBitmap],
    manifest: ManifestSelection<'_>,
    case_gate_active: bool,
    mut is_case_gated: impl FnMut(&str) -> bool,
) -> Cow<'a, [PhenotypeBitmap]> {
    match manifest {
        ManifestSelection::Complete => return Cow::Borrowed(&[]),
        ManifestSelection::Unfiltered if !case_gate_active => {
            return Cow::Borrowed(phenotypes);
        }
        _ => {}
    }
    Cow::Owned(
        phenotypes
            .iter()
            .filter(|p| manifest.selects(&p.id))
            .filter(|p| !case_gate_active || !is_case_gated(&p.id))
            .cloned()
            .collect(),
    )
}

/// Pure per-block phenotype ID selector for the quantitative GWAS path.
///
/// Mirrors [`select_binary_phenotypes_for_block`]. Returns `None` before any
/// allocation when the manifest is `Unfiltered` and the case-count gate is
/// off, so callers keep the unfiltered fast path, and an empty allowlist for
/// `Complete`. The case gate never fires for a quantitative id; the argument
/// exists so a non-LOCO run cannot forget the same early-return predicate.
pub(super) fn select_quantitative_phenotype_ids_for_block<'a, I>(
    quantitative_ids: I,
    manifest: ManifestSelection<'_>,
    case_gate_active: bool,
    mut is_case_gated: impl FnMut(&str) -> bool,
) -> Option<HashSet<String>>
where
    I: IntoIterator<Item = &'a str>,
{
    match manifest {
        ManifestSelection::Complete => return Some(HashSet::new()),
        ManifestSelection::Unfiltered if !case_gate_active => return None,
        _ => {}
    }
    Some(
        quantitative_ids
            .into_iter()
            .filter(|phenotype_id| manifest.selects(phenotype_id))
            .filter(|phenotype_id| !case_gate_active || !is_case_gated(phenotype_id))
            .map(str::to_string)
            .collect(),
    )
}

#[cfg(test)]
pub(crate) mod tests {
    use super::*;

    pub(crate) fn pheno(id: &str) -> PhenotypeBitmap {
        PhenotypeBitmap {
            id: id.to_string(),
            cases: croaring::Bitmap::new(),
            missing: croaring::Bitmap::new(),
        }
    }

    fn ids(values: &[&str]) -> HashSet<String> {
        values.iter().map(|s| s.to_string()).collect()
    }

    /// BT and QT selectors apply the same manifest contract.
    #[test]
    fn test_bt_qt_selector_manifest_symmetry() {
        let phenotypes = vec![pheno("p1"), pheno("p2"), pheno("p3")];
        let qt_ids = ["p1", "p2", "p3"];
        let manifest = ids(&["p1", "p2"]);

        let bt_ids = select_binary_phenotypes_for_block(
            &phenotypes,
            ManifestSelection::Remaining(&manifest),
            false,
            |_| false,
        )
        .iter()
        .map(|p| p.id.clone())
        .collect::<HashSet<String>>();
        let qt = select_quantitative_phenotype_ids_for_block(
            qt_ids.iter().copied(),
            ManifestSelection::Remaining(&manifest),
            false,
            |_| false,
        )
        .expect("a manifest yields a concrete allowlist");

        assert_eq!(bt_ids, qt);
        assert_eq!(qt, manifest);
    }

    /// A pair the manifest omits has every partition written, so neither
    /// trait path selects a phenotype, with or without an active gate.
    #[test]
    fn a_complete_pair_selects_nothing_on_either_trait_path() {
        let phenotypes = vec![pheno("p1"), pheno("p2")];
        for case_gate_active in [false, true] {
            let bt = select_binary_phenotypes_for_block(
                &phenotypes,
                ManifestSelection::Complete,
                case_gate_active,
                |_| false,
            );
            assert!(bt.is_empty(), "gate {case_gate_active}");

            let qt = select_quantitative_phenotype_ids_for_block(
                ["p1", "p2"],
                ManifestSelection::Complete,
                case_gate_active,
                |_| false,
            );
            assert_eq!(qt, Some(HashSet::new()), "gate {case_gate_active}");
        }
    }

    /// Without a manifest and with the gate off, the binary path returns the
    /// original slice before any allocation and the quantitative path
    /// returns `None`. Neither consults the skip predicate.
    #[test]
    fn unfiltered_off_gate_returns_the_original_slice_before_allocation() {
        let phenotypes = vec![pheno("p1"), pheno("p2")];
        let out = select_binary_phenotypes_for_block(
            &phenotypes,
            ManifestSelection::Unfiltered,
            false,
            |_| panic!("off gate consulted the skip set"),
        );
        assert!(matches!(out, Cow::Borrowed(_)));
        assert!(std::ptr::eq(out.as_ref(), phenotypes.as_slice()));

        assert!(select_quantitative_phenotype_ids_for_block(
            ["p1", "p2"],
            ManifestSelection::Unfiltered,
            false,
            |_| panic!("off gate consulted the skip set"),
        )
        .is_none());
    }

    /// An active gate drops the declined phenotype even when the manifest is
    /// absent, which is the path that would otherwise hand the original slice
    /// to `resolve_logistic_fit`.
    #[test]
    fn active_case_gate_drops_the_gated_phenotype_without_a_manifest() {
        let phenotypes = vec![pheno("rare"), pheno("common")];
        let out = select_binary_phenotypes_for_block(
            &phenotypes,
            ManifestSelection::Unfiltered,
            true,
            |id| id == "rare",
        );
        assert!(matches!(out, Cow::Owned(_)));
        assert_eq!(
            out.iter().map(|p| p.id.as_str()).collect::<Vec<_>>(),
            vec!["common"]
        );

        let qt = select_quantitative_phenotype_ids_for_block(
            ["rare", "common"],
            ManifestSelection::Unfiltered,
            true,
            |id| id == "rare",
        )
        .expect("an active gate allocates an allowlist");
        assert_eq!(qt, ids(&["common"]));
    }
}
