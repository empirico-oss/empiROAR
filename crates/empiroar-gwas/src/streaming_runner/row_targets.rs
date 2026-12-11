//! Cross-ancestry target flags for compact result rows.

use super::row::{CompactResultRow, CrossAncestryThresholds};

/// Rows whose work cannot fit Firth (`firth_ready[i] == false`) neither
/// trigger a cross-ancestry pass nor become its targets: reprocessing one
/// could only replace its row with a Firth failure.
pub(crate) fn compute_cross_ancestry_targets(
    rows: &[CompactResultRow],
    firth_ready: &[bool],
    variant_count: usize,
    phenotype_count: usize,
    thresholds: &CrossAncestryThresholds,
) -> Vec<bool> {
    assert_eq!(rows.len(), firth_ready.len(), "one readiness flag per row");
    let group_count = variant_count * phenotype_count;
    let mut trigger_masks: Vec<u128> = vec![0; group_count];

    for (row, &ready) in rows.iter().zip(firth_ready) {
        if ready && row.is_trigger(thresholds.p_threshold, thresholds.min_mcc_trigger) {
            let group_idx =
                (row.variant_idx as usize) * phenotype_count + row.phenotype_idx as usize;
            trigger_masks[group_idx] |= 1u128 << row.sample_set_idx;
        }
    }

    let mut target_flags = vec![false; rows.len()];
    for (idx, row) in rows.iter().enumerate() {
        let group_idx = (row.variant_idx as usize) * phenotype_count + row.phenotype_idx as usize;
        let trigger_mask = trigger_masks[group_idx];
        if trigger_mask == 0 {
            continue;
        }
        let sample_bit = 1u128 << row.sample_set_idx;
        if (trigger_mask & sample_bit) != 0 {
            continue;
        }
        if firth_ready[idx] && row.is_eligible(thresholds.mcc_eligible, thresholds.mac_eligible) {
            target_flags[idx] = true;
        }
    }

    target_flags
}
