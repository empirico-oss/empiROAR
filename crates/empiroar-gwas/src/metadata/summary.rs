//! The end-of-run log block: a bounded rendering of [`GwasRunMetadata`].
//!
//! Every number comes from the payload the sidecar stores, and the session
//! logs the block only when it wrote that payload, so the block cannot
//! disagree with the document it names next. The line count depends on the
//! trait types and error kinds present, not on how many phenotypes or sample
//! sets the run had.

use std::collections::{BTreeMap, HashMap, HashSet};

use empiroar_runtime::run_metadata::RunReport;

use super::{GwasRunMetadata, VariantFilteringMetadata, VariantQcFilterStatsMetadata};
use crate::entities::{
    GwasErrorRecord, GwasErrorSummary, PhenotypeRegressionStats, RegressionCounts,
};
use crate::log_format::join_nonzero;

impl GwasRunMetadata {
    /// The terminal report for this payload, carrying its summary lines.
    pub(crate) fn into_report(self) -> RunReport<Self> {
        let lines = self.summary_lines();
        RunReport::ok(self).with_summary_lines(lines)
    }

    fn summary_lines(&self) -> Vec<String> {
        let mut lines = vec!["GWAS run summary:".to_string()];
        if let Some(strategy) = &self.resolved_strategy {
            lines.push(format!("  strategy: {}", strategy.brief_line()));
        }
        let groups: Vec<String> = self
            .trait_groups()
            .iter()
            .filter_map(TraitGroup::line)
            .collect();
        if groups.is_empty() {
            lines.push(format!("  rows written: {}", self.total_results_count));
        }
        lines.extend(groups);
        if let Some(filtering) = &self.variant_filtering {
            lines.extend(variant_filter_lines(filtering));
        }
        if let Some(summary) = &self.error_summary {
            lines.extend(error_lines(summary));
        }
        lines
    }

    /// Binary then quantitative. A phenotype takes the trait the run
    /// classified it as. One absent from that classification is binary only
    /// when a binary-only counter holds its rows.
    fn trait_groups(&self) -> [TraitGroup<'_>; 2] {
        let classified: HashMap<&str, bool> = self
            .global_sample_intersection
            .per_phenotype
            .iter()
            .map(|counts| (counts.phenotype_id.as_str(), counts.is_binary()))
            .collect();
        let mut groups = [TraitGroup::new("binary"), TraitGroup::new("quantitative")];
        for sample_set in &self.sample_sets {
            for phenotype in &sample_set.phenotype_stats {
                let binary = classified
                    .get(phenotype.phenotype_id.as_str())
                    .copied()
                    .unwrap_or_else(|| phenotype.counts.has_binary_rows());
                groups[usize::from(!binary)].add(&sample_set.sample_set_id, phenotype);
            }
        }
        groups
    }
}

struct TraitGroup<'a> {
    label: &'static str,
    phenotypes: HashSet<&'a str>,
    sample_sets: HashSet<&'a str>,
    pairs: usize,
    rows: u64,
    counts: RegressionCounts,
}

impl<'a> TraitGroup<'a> {
    fn new(label: &'static str) -> Self {
        Self {
            label,
            phenotypes: HashSet::new(),
            sample_sets: HashSet::new(),
            pairs: 0,
            rows: 0,
            counts: RegressionCounts::default(),
        }
    }

    fn add(&mut self, sample_set_id: &'a str, phenotype: &'a PhenotypeRegressionStats) {
        self.phenotypes.insert(&phenotype.phenotype_id);
        self.sample_sets.insert(sample_set_id);
        self.pairs += 1;
        self.rows += phenotype.results_count;
        self.counts.add(&phenotype.counts);
    }

    /// `None` when the group wrote no row.
    fn line(&self) -> Option<String> {
        if self.rows == 0 {
            return None;
        }
        debug_assert!(
            self.counts.total() <= self.rows,
            "a row landed in more than one regression counter"
        );
        let uncounted = self.rows.saturating_sub(self.counts.total());
        let by_type = join_nonzero(
            self.counts
                .by_label()
                .into_iter()
                .chain([("other", uncounted)]),
        );
        Some(format!(
            "  {}: {} ({}, {}), {} rows ({})",
            self.label,
            plural(self.pairs, "pair"),
            plural(self.phenotypes.len(), "phenotype"),
            plural(self.sample_sets.len(), "sample set"),
            self.rows,
            by_type.unwrap_or_default()
        ))
    }
}

/// Variant-QC rejections and row effective-MAC drops, summed over sample
/// sets. The per-sample-set split is already logged above and stored.
fn variant_filter_lines(filtering: &VariantFilteringMetadata) -> Vec<String> {
    let qc: Vec<&VariantQcFilterStatsMetadata> = filtering
        .sample_set_qc
        .iter()
        .filter_map(|qc| qc.stats.as_ref())
        .collect();
    let qc_sum =
        |field: fn(&VariantQcFilterStatsMetadata) -> u64| qc.iter().map(|s| field(s)).sum::<u64>();
    let row_mac = &filtering.row_effective_mac_filter;
    let mut lines = Vec::new();
    if let Some(counts) = join_nonzero([
        ("min_mac", qc_sum(|s| s.rejected_by_min_mac)),
        ("max_mac", qc_sum(|s| s.rejected_by_max_mac)),
        ("min_maf", qc_sum(|s| s.rejected_by_min_maf)),
        ("max_maf", qc_sum(|s| s.rejected_by_max_maf)),
        ("max_missing", qc_sum(|s| s.rejected_by_max_missing)),
    ]) {
        lines.push(format!(
            "  variant QC rejected, summed over sample sets: {counts}"
        ));
    }
    if let Some(counts) = join_nonzero([
        (
            "below_min",
            row_mac.iter().map(|s| s.dropped_below_min).sum(),
        ),
        (
            "above_max",
            row_mac.iter().map(|s| s.dropped_above_max).sum(),
        ),
    ]) {
        lines.push(format!(
            "  row effective-MAC filter dropped (rows): {counts}"
        ));
    }
    lines
}

/// Exceptions in rows. Failures and diagnostics in distinct (sample set,
/// phenotype) pairs: the case/control gate (`insufficient_cases`) records one
/// diagnostic per chromosome of a declined pair.
fn error_lines(summary: &GwasErrorSummary) -> Vec<String> {
    let totals = &summary.totals;
    let mut lines = Vec::new();
    if totals.n_rows_with_exceptions > 0 {
        let kinds = by_kind(&totals.exceptions_per_kind)
            .map(|kinds| format!(" ({kinds})"))
            .unwrap_or_default();
        lines.push(format!(
            "  exceptions: {} rows in {}{kinds}",
            totals.n_rows_with_exceptions,
            plural(totals.work_units_with_exceptions as usize, "scope"),
        ));
    }
    for (label, records) in [
        ("failures", &summary.failures),
        ("diagnostics", &summary.diagnostics),
    ] {
        if let Some(kinds) = pairs_by_kind(records) {
            lines.push(format!("  {label} (pairs): {kinds}"));
        }
    }
    lines
}

/// Distinct (sample set, phenotype) pairs per kind, sorted by kind.
fn pairs_by_kind(records: &[GwasErrorRecord]) -> Option<String> {
    let mut pairs: BTreeMap<&'static str, HashSet<(&str, &str)>> = BTreeMap::new();
    for record in records {
        pairs.entry(record.kind.serde_name()).or_default().insert((
            &record.work_unit.sample_set_id,
            &record.work_unit.phenotype_id,
        ));
    }
    join_nonzero(
        pairs
            .iter()
            .map(|(kind, pairs)| (*kind, pairs.len() as u64)),
    )
}

/// `kind count` pairs sorted by kind, zero counts left out.
fn by_kind(per_kind: &HashMap<String, u64>) -> Option<String> {
    let mut entries: Vec<(&str, u64)> = per_kind
        .iter()
        .map(|(kind, count)| (kind.as_str(), *count))
        .collect();
    entries.sort_unstable();
    join_nonzero(entries)
}

fn plural(count: usize, noun: &str) -> String {
    if count == 1 {
        format!("1 {noun}")
    } else {
        format!("{count} {noun}s")
    }
}

#[cfg(test)]
#[path = "summary_tests.rs"]
mod tests;
