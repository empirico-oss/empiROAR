//! What the run tells the user: the per-combo WARN lines, the end-of-run
//! summary line, and the counts the sidecar records.

use std::fmt;

use serde::Serialize;

use super::evaluate::ComboOutcome;
use super::MulticomboRequest;
use crate::{Combo, OrientationPolicy, SkipReason, ValueCounts};

/// Longest name list the sidecar records; the counts stay exact.
const NAME_LIST_CAP: usize = 100;

/// What a run did, over every combo of the spec.
///
/// Remap counts cover written combos only, since only their values depend on
/// mirrored calls; `n_remapped` counts combos, not terms. A combo is
/// high-null when more than 10% of its samples are null; the threshold is
/// for reporting, never for filtering. Every skipped combo is counted under
/// exactly one skip reason.
#[derive(Debug, Clone, Default, PartialEq, Serialize)]
pub struct RunTally {
    n_combos: usize,
    n_written: usize,
    n_skipped_absent: usize,
    n_skipped_multiallelic_swap: usize,
    n_remapped: usize,
    n_terms_swapped: usize,
    n_palindromic_swap: usize,
    n_conditions_dropped: usize,
    n_high_null: usize,
    skipped_absent_names: Vec<String>,
    remapped_names: Vec<String>,
    high_null_names: Vec<String>,
}

impl RunTally {
    pub(super) fn new(outcomes: &[ComboOutcome<'_>]) -> Self {
        let mut tally = Self::default();
        for outcome in outcomes {
            tally.observe(outcome);
        }
        tally
    }

    fn observe(&mut self, outcome: &ComboOutcome<'_>) {
        let name = outcome.combo.name();
        self.n_combos += 1;
        self.n_conditions_dropped += outcome.combo.dropped_conditions().len();
        match &outcome.result {
            Err(SkipReason::AbsentVariant { .. }) => {
                self.n_skipped_absent += 1;
                push_capped(&mut self.skipped_absent_names, name);
            }
            Err(SkipReason::MultiallelicSwap { .. }) => self.n_skipped_multiallelic_swap += 1,
            Ok((_, counts)) => {
                self.n_written += 1;
                if !outcome.swaps.is_empty() {
                    self.n_remapped += 1;
                    self.n_terms_swapped += outcome.swaps.len();
                    self.n_palindromic_swap +=
                        outcome.swaps.iter().filter(|swap| swap.palindromic).count();
                    push_capped(&mut self.remapped_names, name);
                }
                if is_high_null(counts) {
                    self.n_high_null += 1;
                    push_capped(&mut self.high_null_names, name);
                }
            }
        }
    }

    pub(super) fn n_written(&self) -> usize {
        self.n_written
    }

    pub(super) fn all_skipped(&self) -> bool {
        self.n_written == 0
    }

    fn n_skipped(&self) -> usize {
        self.n_skipped_absent + self.n_skipped_multiallelic_swap
    }

    /// The summary line on stderr: INFO when nothing was skipped, else WARN
    /// pointing at the manifest that holds every skip reason.
    pub(super) fn log(&self, manifest: &str) {
        if self.n_skipped() == 0 {
            log::info!("{self}");
        } else {
            log::warn!("{}", self.summary_with_manifest(manifest));
        }
    }

    fn summary_with_manifest(&self, manifest: &str) -> String {
        format!("{self}; see {manifest}")
    }
}

/// The stable prefix of the end-of-run summary line.
impl fmt::Display for RunTally {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "multicombo: wrote {} of {} combos; skipped {}; remapped {}; dropped {} conditions; \
             {} combos >10% null",
            self.n_written,
            self.n_combos,
            self.n_skipped(),
            self.n_remapped,
            self.n_conditions_dropped,
            self.n_high_null,
        )
    }
}

fn is_high_null(counts: &ValueCounts) -> bool {
    let n_samples = counts.zero + counts.one + counts.two + counts.null;
    counts.null * 10 > n_samples
}

/// WARNs that need only the spec, logged before the dataset is opened: each
/// dropped condition and each sex-chromosome component.
pub(super) fn warn_spec(combos: &[Combo]) {
    combos
        .iter()
        .flat_map(spec_warnings)
        .for_each(|line| log::warn!("{line}"));
}

fn spec_warnings(combo: &Combo) -> Vec<String> {
    let name = combo.name();
    let dropped = combo.dropped_conditions().iter().map(|dropped| {
        format!(
            "multicombo: combo \"{name}\": condition {} can never match because condition {} \
             always matches first; it was dropped",
            dropped.condition, dropped.shadowed_by,
        )
    });
    let sex = combo
        .chromosomes()
        .into_iter()
        .filter(|chrom| matches!(*chrom, "chrX" | "chrY"))
        .map(|chrom| {
            format!(
                "multicombo: combo \"{name}\" reads {chrom} calls as diploid; there is no \
                 hemizygous handling"
            )
        });
    dropped.chain(sex).collect()
}

/// One WARN per skipped combo and per written combo with mirrored calls.
pub(super) fn warn_outcome(outcome: &ComboOutcome<'_>) {
    if let Some(line) = outcome_warning(outcome) {
        log::warn!("{line}");
    }
}

fn outcome_warning(outcome: &ComboOutcome<'_>) -> Option<String> {
    let name = outcome.combo.name();
    match &outcome.result {
        Err(reason) => Some(format!(
            "multicombo: combo \"{name}\" skipped: {reason}; it has no output row"
        )),
        Ok(_) if !outcome.swaps.is_empty() => {
            let terms: Vec<String> = outcome
                .swaps
                .iter()
                .map(|swap| format!("{} as {}", swap.variant, swap.dataset_id))
                .collect();
            let palindromic = outcome.swaps.iter().filter(|s| s.palindromic).count();
            Some(format!(
                "multicombo: combo \"{name}\": {} variant(s) are stored with REF and ALT \
                 swapped, so their calls were mirrored ({}){}; pass --no-allele-swap-remap to \
                 treat them as absent instead",
                terms.len(),
                terms.join(", "),
                palindromic_note(palindromic),
            ))
        }
        Ok(_) => None,
    }
}

fn palindromic_note(palindromic: usize) -> String {
    if palindromic == 0 {
        String::new()
    } else {
        format!(
            " ({palindromic} of them A/T or C/G, where a swap cannot be told from a strand flip)"
        )
    }
}

fn push_capped(names: &mut Vec<String>, name: &str) {
    if names.len() < NAME_LIST_CAP {
        names.push(name.to_owned());
    }
}

/// The error text when no combo produced a row: what happened, where the
/// reasons are, and what to check.
pub(super) fn all_skipped_message(
    request: &MulticomboRequest,
    outcomes: &[ComboOutcome<'_>],
    manifest: &str,
) -> String {
    let example = outcomes
        .iter()
        .find_map(|outcome| {
            let reason = outcome.result.as_ref().err()?;
            Some(format!(
                "; for example combo \"{}\": {reason}",
                outcome.combo.name()
            ))
        })
        .unwrap_or_default();
    let remap_hint = match request.orientation {
        OrientationPolicy::ExactOnly => {
            ", or drop --no-allele-swap-remap if --input stores them with REF and ALT swapped \
             (never mirror a term's calls by hand where --input stores another ALT at the same \
             position: that count is spread over several rows)"
        }
        OrientationPolicy::RemapSwapped => "",
    };
    format!(
        "experimental multicombo: all {n} combos were skipped, so '{output}' holds no dataset: \
         none was written and any earlier one there was removed{example}. Every combo's reason is in \
         '{manifest}'. Check that each combo variant is written chr:pos:ref:alt with the alleles \
         --input '{input}' stores{remap_hint}.",
        n = outcomes.len(),
        output = request.output,
        input = request.input,
    )
}

#[cfg(test)]
mod tests {
    use serde_json::json;

    use super::*;
    use crate::run::evaluate::evaluate_all;
    use crate::test_cohort::{call_table, plan, resolve};
    use crate::{ConditionWalk, MissingPolicy};

    fn tally() -> RunTally {
        RunTally {
            n_combos: 3000,
            n_written: 2981,
            n_skipped_absent: 19,
            n_remapped: 42,
            n_conditions_dropped: 5,
            n_high_null: 4,
            ..RunTally::default()
        }
    }

    #[test]
    fn summary_line_format_is_stable() {
        assert_eq!(
            tally().to_string(),
            "multicombo: wrote 2981 of 3000 combos; skipped 19; remapped 42; \
             dropped 5 conditions; 4 combos >10% null"
        );
    }

    #[test]
    fn a_skipped_run_points_at_the_manifest() {
        assert_eq!(
            tally().summary_with_manifest("/out/_empiroar/multicombo_manifest.parquet"),
            "multicombo: wrote 2981 of 3000 combos; skipped 19; remapped 42; \
             dropped 5 conditions; 4 combos >10% null; \
             see /out/_empiroar/multicombo_manifest.parquet"
        );
    }

    /// `swapped` reads two swapped rows, one palindromic; `gone` is absent;
    /// `shadow` drops a condition and has a chrX component.
    #[test]
    fn warnings_name_the_combo_the_swapped_ids_and_the_fix() {
        let term = |variant: &str, call: u8| json!({"variant": variant, "call": call});
        let combo = |name: &str, conditions: serde_json::Value| {
            json!({"type": "multicombo", "name": name, "default_value": 0, "conditions": conditions})
                .to_string()
        };
        let jsonl = [
            combo("swapped", json!([{"output_value": 1, "variant_calls": [
                term("chr1:100:A:G", 1), term("chr1:200:A:T", 1)]}])),
            combo("gone", json!([{"output_value": 1, "variant_calls": [term("chr3:1:A:G", 1)]}])),
            combo("shadow", json!([
                {"output_value": 1, "variant_calls": [term("chrX:5:C:T", 1)]},
                {"output_value": 2, "variant_calls": [term("chrX:5:C:T", 1), term("chr2:7:A:G", 1)]}])),
        ]
        .join("\n");
        let orientation = OrientationPolicy::RemapSwapped;
        let plan = plan(&jsonl, orientation);
        let table = call_table(&[
            ("1:100:G:A", &[Some(1)]),
            ("chr1:200:T:A", &[Some(1)]),
            ("chrX:5:C:T", &[Some(1)]),
            ("chr2:7:A:G", &[Some(1)]),
        ]);
        let resolution = resolve(&plan, &table, orientation);
        let walk = ConditionWalk::new(MissingPolicy::NullIfAmbiguous);
        let outcomes = evaluate_all(&plan, &resolution, &table, walk);
        let warnings: Vec<Option<String>> = outcomes.iter().map(outcome_warning).collect();

        assert_eq!(
            warnings,
            [
                Some(
                    "multicombo: combo \"swapped\": 2 variant(s) are stored with REF and ALT \
                     swapped, so their calls were mirrored (chr1:100:A:G as 1:100:G:A, \
                     chr1:200:A:T as chr1:200:T:A) (1 of them A/T or C/G, where a swap cannot \
                     be told from a strand flip); pass --no-allele-swap-remap to treat them as \
                     absent instead"
                        .to_owned()
                ),
                Some(
                    "multicombo: combo \"gone\" skipped: absent variant(s) chr3:1:A:G; it has \
                     no output row"
                        .to_owned()
                ),
                None,
            ]
        );
        assert!(spec_warnings(&plan.combos()[0]).is_empty());
        assert_eq!(
            spec_warnings(&plan.combos()[2]),
            [
                "multicombo: combo \"shadow\": condition 2 can never match because condition 1 \
                 always matches first; it was dropped",
                "multicombo: combo \"shadow\" reads chrX calls as diploid; there is no \
                 hemizygous handling",
            ]
        );
    }

    #[test]
    fn high_null_is_strictly_more_than_a_tenth() {
        let counts = |null| ValueCounts {
            zero: 10 - null,
            one: 0,
            two: 0,
            null,
        };
        assert!(!is_high_null(&counts(1)));
        assert!(is_high_null(&counts(2)));
    }

    #[test]
    fn name_lists_keep_the_first_names_up_to_the_cap() {
        let mut names = Vec::new();
        for i in 0..NAME_LIST_CAP + 5 {
            push_capped(&mut names, &format!("c{i}"));
        }
        assert_eq!(names.len(), NAME_LIST_CAP);
        assert_eq!(names[0], "c0");
    }
}
