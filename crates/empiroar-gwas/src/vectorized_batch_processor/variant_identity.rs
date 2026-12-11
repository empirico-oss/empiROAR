//! Per-variant identity consumed on the GWAS result hot path.
//!
//! Sourced from the decoded parquet identity map rather than parsed from
//! `variant_id`, which may be an RSID. Alleles are one shared handle per
//! variant: the inner labels were interned per block by the identity pass,
//! and this wrapper is what a result row clones (one refcount bump). The
//! write schema decides whether the
//! identity pass was asked to project the labels.

use std::borrow::Cow;
use std::sync::Arc;

use empiroar_core::variant_alleles::VariantAlleles;
use empiroar_genotype_io::genetic_entity_repo::DecodedVariantIdentity;

use crate::string_interner::StringInterner;

/// Interned chromosome, genomic position, and stored alleles when the identity
/// pass had them.
#[derive(Debug, Clone)]
pub(crate) struct VariantIdentity {
    /// The stored spelling, written verbatim into result rows.
    pub chrom: Arc<str>,
    /// Canonical spelling (`1` -> `chr1`, `"unknown"` when unrecognised).
    /// Keys LOCO offsets, null models, projections, Firth caches, the work
    /// manifest and ledger records, which are all keyed canonically.
    pub key_chrom: Arc<str>,
    pub position: u32,
    /// Stored roar labels. `None` on a legacy shard and on the metadata-free
    /// streaming path. Result rows clone this handle; the labels are not
    /// parsed from `variant_id`.
    pub alleles: Option<Arc<VariantAlleles>>,
}

impl VariantIdentity {
    /// Build from a decoded identity row. Interns `chrom` from `&str` so the
    /// decoded `String` is not cloned into the cache.
    pub(crate) fn from_decoded(
        decoded: &DecodedVariantIdentity,
        interner: &StringInterner,
    ) -> Self {
        Self {
            chrom: interner.intern(&decoded.chrom),
            key_chrom: interner.intern(&key_chromosome(&decoded.chrom)),
            position: decoded.position,
            alleles: decoded.alleles.clone(),
        }
    }

    /// Derive identity from a bare `variant_id` when no decoded-column identity
    /// is available (metadata-free streaming path, or an id absent from the map).
    ///
    /// Prefers the CPRA decomposition for chrom and position. When the id is
    /// not CPRA (for example an RSID) it falls back to the canonical chromosome
    /// (if recognizable) and leaves position at `0`. Alleles stay `None`: no
    /// allele state is invented from the id.
    pub(crate) fn from_id_fallback(variant_id: &str, interner: &StringInterner) -> Self {
        let key_chrom = empiroar_core::chromosome::from_variant_id(variant_id)
            .unwrap_or(Cow::Borrowed("unknown"));
        let (chrom, position) = match empiroar_core::variant_id::parse(variant_id) {
            Some(variant_ref) => (variant_ref.chrom, variant_ref.position),
            None => (key_chrom.clone().into_owned(), 0),
        };
        Self {
            chrom: interner.intern(&chrom),
            key_chrom: interner.intern(&key_chrom),
            position,
            alleles: None,
        }
    }
}

/// The [`VariantIdentity::key_chrom`] spelling of a stored chromosome.
pub(super) fn key_chromosome(stored: &str) -> Cow<'static, str> {
    empiroar_core::chromosome::canonical(stored).unwrap_or(Cow::Borrowed("unknown"))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn from_decoded_interns_chrom_and_keeps_alleles() {
        let interner = StringInterner::new();
        let alleles = Arc::new(VariantAlleles::new(Arc::from("AC"), Arc::from("A")));
        let decoded = DecodedVariantIdentity {
            chrom: "chr7".to_string(),
            position: 5001,
            alleles: Some(Arc::clone(&alleles)),
        };
        let identity = VariantIdentity::from_decoded(&decoded, &interner);
        let again = interner.intern("chr7");
        assert!(Arc::ptr_eq(&identity.chrom, &again));
        assert!(Arc::ptr_eq(&identity.key_chrom, &again));
        assert_eq!(identity.position, 5001);
        let kept = identity.alleles.as_ref().unwrap();
        assert!(Arc::ptr_eq(kept, &alleles));
        assert_eq!(kept.reference(), "AC");
        assert_eq!(kept.alternate(), "A");
    }

    /// A legacy shard stores `1`; rows keep it, keys use `chr1`.
    #[test]
    fn from_decoded_keys_a_legacy_chromosome_canonically() {
        let interner = StringInterner::new();
        let decoded = DecodedVariantIdentity {
            chrom: "1".to_string(),
            position: 10,
            alleles: None,
        };
        let identity = VariantIdentity::from_decoded(&decoded, &interner);
        assert_eq!(identity.chrom.as_ref(), "1");
        assert_eq!(identity.key_chrom.as_ref(), "chr1");
        let fallback = VariantIdentity::from_id_fallback("1:10:A:G", &interner);
        assert_eq!(fallback.chrom.as_ref(), "1");
        assert_eq!(fallback.key_chrom.as_ref(), "chr1");
    }

    #[test]
    fn id_fallback_parses_cpra_without_inventing_alleles() {
        let interner = StringInterner::new();
        let identity = VariantIdentity::from_id_fallback("chr9:1234:A:T", &interner);
        assert_eq!(identity.chrom.as_ref(), "chr9");
        assert_eq!(identity.position, 1234);
        assert!(identity.alleles.is_none());
        assert!(Arc::ptr_eq(&identity.chrom, &interner.intern("chr9")));
    }

    #[test]
    fn rsid_fallback_yields_position_zero() {
        let interner = StringInterner::new();
        let identity = VariantIdentity::from_id_fallback("rs777", &interner);
        assert_eq!(identity.position, 0);
        assert!(identity.alleles.is_none());
        assert_ne!(identity.chrom.as_ref(), "");
    }

    /// The identity pass carries alleles; the write schema is what publishes
    /// them. `ref`/`alt` stay identity-pass names and are not output columns.
    #[test]
    fn gwas_output_schema_publishes_effect_alleles_not_raw_ref_alt() {
        let schema = crate::results_repo::gwas_results_schema();
        for name in ["effect_allele", "other_allele"] {
            let field = schema
                .field_with_name(name)
                .unwrap_or_else(|_| panic!("{name} must be a GWAS output column"));
            assert!(field.is_nullable());
        }
        for name in ["ref", "alt"] {
            assert!(
                schema.field_with_name(name).is_err(),
                "{name} must not be a GWAS output column"
            );
        }
        assert_eq!(schema.fields().len(), 41);
    }

    /// One `Arc<VariantAlleles>` clone against two separate interned `Arc<str>`
    /// clones. Ignored so the unit suite does not time it.
    #[test]
    #[ignore = "clone microbenchmark; run with --ignored --nocapture"]
    fn allele_handle_clone_microbenchmark() {
        use std::hint::black_box;
        use std::time::Instant;

        const N: usize = 336_629;
        let reference: Arc<str> = Arc::from("ACGTACGT");
        let alternate: Arc<str> = Arc::from("A");
        let wrapped = Arc::new(VariantAlleles::new(
            Arc::clone(&reference),
            Arc::clone(&alternate),
        ));

        let started = Instant::now();
        let mut sink_ref = 0usize;
        let mut sink_alt = 0usize;
        for _ in 0..N {
            let cloned_ref = black_box(Arc::clone(&reference));
            let cloned_alt = black_box(Arc::clone(&alternate));
            sink_ref += Arc::strong_count(&cloned_ref);
            sink_alt += Arc::strong_count(&cloned_alt);
        }
        let two_arcs = started.elapsed();

        let started = Instant::now();
        let mut sink_pair = 0usize;
        for _ in 0..N {
            let cloned = black_box(Arc::clone(&wrapped));
            sink_pair += Arc::strong_count(&cloned);
        }
        let one_arc = started.elapsed();

        println!(
            "allele_handle_clone n={N} two_arc_str_us={} one_arc_variant_alleles_us={} sink={sink_ref},{sink_alt},{sink_pair}",
            two_arcs.as_micros(),
            one_arc.as_micros(),
        );
    }
}
