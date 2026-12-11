//! GWAS-side glue around the shared [`empiroar_runtime::run_errors`] ledger.
//!
//! The ledger itself is the generic [`empiroar_runtime::run_errors::ErrorLedger`]
//! parameterised on [`GwasWorkUnit`], [`GwasErrorKind`], and
//! [`GwasErrorPayload`]. This module re-exports the GWAS-specific
//! aliases for ergonomics and provides two free-function recording
//! helpers that pre-aggregate common emission shapes
//! (chromosome fan-out and partial-LOCO-coverage diagnostics) on top of
//! the shared [`empiroar_runtime::run_errors::ErrorRecorder`] trait.

use std::sync::Arc;

pub use super::entities::{GwasErrorKind, GwasErrorLedger, GwasErrorPayload, GwasWorkUnit};

/// Fan a single (sample_set, phenotype) failure across every
/// chromosome in `chromosomes` by recording one event per
/// `(sample_set, phenotype, chromosome)` scope.
pub fn record_chromosome_fanout(
    recorder: &dyn empiroar_runtime::run_errors::ErrorRecorder<
        GwasWorkUnit,
        GwasErrorKind,
        GwasErrorPayload,
    >,
    sample_set: &Arc<str>,
    phenotype: &Arc<str>,
    chromosomes: &[Arc<str>],
    kind: GwasErrorKind,
    detail: Option<&str>,
) {
    let scopes: Vec<GwasWorkUnit> = chromosomes
        .iter()
        .map(|chrom| {
            GwasWorkUnit::new(
                Arc::clone(sample_set),
                Arc::clone(phenotype),
                Arc::clone(chrom),
            )
        })
        .collect();
    recorder.record_many(&scopes, kind, detail);
}

/// Fan one diagnostic across every chromosome, attaching the same payload
/// and detail to each ledger key.
///
/// [`record_chromosome_fanout`] cannot carry a payload. The case-count gate
/// still needs one record per genetic chromosome, because the ledger key
/// requires a chromosome.
pub fn record_chromosome_fanout_with_payload(
    recorder: &dyn empiroar_runtime::run_errors::ErrorRecorder<
        GwasWorkUnit,
        GwasErrorKind,
        GwasErrorPayload,
    >,
    sample_set: &Arc<str>,
    phenotype: &Arc<str>,
    chromosomes: &[Arc<str>],
    kind: GwasErrorKind,
    payload: &GwasErrorPayload,
    detail: Option<&str>,
) {
    for chrom in chromosomes {
        let scope = GwasWorkUnit::new(
            Arc::clone(sample_set),
            Arc::clone(phenotype),
            Arc::clone(chrom),
        );
        recorder.record_with_payload(&scope, kind, payload.clone(), detail);
    }
}

/// Record a partial-LOCO-coverage diagnostic with structured numerics.
/// Sets the payload via [`empiroar_runtime::run_errors::ErrorRecorder::record_with_payload`]
/// so the wire-shape carries the `loco_coverage` block exactly once
/// per scope (set-once on first call).
pub fn record_partial_loco_coverage(
    recorder: &dyn empiroar_runtime::run_errors::ErrorRecorder<
        GwasWorkUnit,
        GwasErrorKind,
        GwasErrorPayload,
    >,
    scope: &GwasWorkUnit,
    coverage: super::entities::LocoCoverageNumerics,
) {
    recorder.record_with_payload(
        scope,
        GwasErrorKind::PartialLocoCoverage,
        GwasErrorPayload::LocoCoverage(coverage),
        None,
    );
}

/// Record a per-triplet genotype coding mismatch (dataset metadata vs row flags).
pub fn record_genotype_coding_mismatch(
    recorder: &dyn empiroar_runtime::run_errors::ErrorRecorder<
        GwasWorkUnit,
        GwasErrorKind,
        GwasErrorPayload,
    >,
    sample_set_id: &str,
    phenotype_id: &str,
    chromosome: &str,
    interner: &crate::string_interner::StringInterner,
    mismatch: &empiroar_core::genotype_orientation::VariantCodingMismatch,
) {
    let scope = GwasWorkUnit::new(
        interner.intern(sample_set_id),
        interner.intern(phenotype_id),
        interner.intern(chromosome),
    );
    let detail = mismatch.to_string();
    recorder.record_with_payload(
        &scope,
        GwasErrorKind::GenotypeCodingMismatch,
        GwasErrorPayload::GenotypeCodingMismatch(mismatch.clone()),
        Some(&detail),
    );
}

/// Re-export of the shared no-op recorder. Only the crate's own unit tests
/// construct it now; production wiring passes the real ledger.
#[cfg(test)]
pub use empiroar_runtime::run_errors::NoOpRecorder as NoOpGwasRecorder;

#[cfg(test)]
mod tests {
    use super::*;
    use crate::string_interner::StringInterner;

    fn intern_key(interner: &StringInterner, ss: &str, p: &str, c: &str) -> GwasWorkUnit {
        GwasWorkUnit::new(interner.intern(ss), interner.intern(p), interner.intern(c))
    }

    #[test]
    fn record_chromosome_fanout_writes_one_per_chromosome() {
        let ledger = Arc::new(GwasErrorLedger::new(Some(GwasErrorKind::NoResultsEmitted)));
        let interner = StringInterner::new();
        let chroms: Vec<Arc<str>> = ["chr20", "chr21", "chr22"]
            .iter()
            .map(|c| interner.intern(c))
            .collect();
        let sample_set = interner.intern("afr");
        let phenotype = interner.intern("bt_HTN");
        record_chromosome_fanout(
            ledger.as_ref(),
            &sample_set,
            &phenotype,
            &chroms,
            GwasErrorKind::LocoSkip,
            Some("missing offsets"),
        );
        let summary = ledger.drain_into_summary();
        assert_eq!(summary.failures.len(), 3);
        for r in &summary.failures {
            assert_eq!(r.kind, GwasErrorKind::LocoSkip);
            assert_eq!(r.example_detail.as_deref(), Some("missing offsets"));
        }
    }

    #[test]
    fn record_partial_loco_coverage_attaches_payload() {
        let ledger = Arc::new(GwasErrorLedger::new(Some(GwasErrorKind::NoResultsEmitted)));
        let interner = StringInterner::new();
        let scope = intern_key(&interner, "eur", "bt_HTN", "chr20");
        record_partial_loco_coverage(
            ledger.as_ref(),
            &scope,
            super::super::entities::LocoCoverageNumerics {
                n_cohort_eligible: 50,
                n_loco_missing: 5,
            },
        );
        let summary = ledger.drain_into_summary();
        assert_eq!(summary.diagnostics.len(), 1);
        let payload = &summary.diagnostics[0].payload;
        assert!(matches!(
            payload,
            GwasErrorPayload::LocoCoverage(super::super::entities::LocoCoverageNumerics {
                n_cohort_eligible: 50,
                n_loco_missing: 5,
            })
        ));
    }

    #[test]
    fn record_chromosome_fanout_with_payload_copies_the_payload_to_every_chromosome() {
        use empiroar_core::phenotype::ThresholdSource;

        let ledger = Arc::new(GwasErrorLedger::new(Some(GwasErrorKind::NoResultsEmitted)));
        let interner = StringInterner::new();
        let chroms: Vec<Arc<str>> = ["chr1", "chr2"]
            .iter()
            .map(|c| interner.intern(c))
            .collect();
        let payload = GwasErrorPayload::CaseCountGate {
            n_cases: 3,
            n_controls: 840,
            threshold: Some(10),
            threshold_source: Some(ThresholdSource::Override),
            gate: Some(empiroar_core::phenotype::BinaryCountGateSide::Case),
            min_control_count: None,
            min_control_count_source: None,
        };
        record_chromosome_fanout_with_payload(
            ledger.as_ref(),
            &interner.intern("AFR"),
            &interner.intern("rare"),
            &chroms,
            GwasErrorKind::InsufficientCases,
            &payload,
            Some(
                "Insufficient cases (n_cases=3 < min_case_count=10 from override; n_controls=840)",
            ),
        );
        let summary = ledger.drain_into_summary();
        assert!(summary.failures.is_empty());
        assert_eq!(summary.diagnostics.len(), 2);
        let chromosomes: Vec<&str> = summary
            .diagnostics
            .iter()
            .map(|record| record.work_unit.chromosome.as_ref())
            .collect();
        assert_eq!(chromosomes, vec!["chr1", "chr2"]);
        assert!(summary
            .diagnostics
            .iter()
            .all(|record| record.payload == payload));
    }
}
