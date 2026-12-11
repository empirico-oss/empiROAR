//! Fixed and adaptive locus windows.
//!
//! Groups significant candidates into per-chromosome windows, grows adaptive
//! windows, merges overlaps, and resolves each merged window into a locus.

use log::debug;

use empiroar_identity::variant_utils::RegionalInterval;

use super::{DiscoveryParams, LeadCandidate, LocusRegion, LocusShape};

/// Collapse candidates sharing a `variant_id` into a single entry, keeping the
/// one with the smallest (most significant) p-value. Ties on p-value are broken
/// deterministically by keeping the first occurrence, which is stable because
/// duplicate rows for the same variant carry the same chrom/position. Preserves
/// first-seen order of the surviving representatives.
pub(super) fn dedup_candidates_keep_best_p(candidates: Vec<LeadCandidate>) -> Vec<LeadCandidate> {
    // Index of the surviving representative per variant id, into `out`.
    let mut index_by_id: std::collections::HashMap<String, usize> =
        std::collections::HashMap::new();
    let mut out: Vec<LeadCandidate> = Vec::with_capacity(candidates.len());
    for c in candidates {
        match index_by_id.get(&c.variant_id).copied() {
            Some(existing) => {
                if c.p_value < out[existing].p_value {
                    out[existing] = c;
                }
            }
            None => {
                index_by_id.insert(c.variant_id.clone(), out.len());
                out.push(c);
            }
        }
    }
    out
}

/// A candidate window: an interval plus the significant variants inside it,
/// carrying its discovery-shape accounting so the merge pass can aggregate it.
#[derive(Debug, Clone)]
pub(super) struct Window {
    start_pos: u32,
    end_pos: u32,
    members: Vec<usize>,
    /// Span of the fixed floor window of this window's seed lead.
    floor_span_bp: u32,
    /// Span after adaptive growth, before overlap merge (== floor for fixed).
    grown_span_bp: u32,
    /// Adaptive extension steps taken to grow this window (0 for fixed).
    extension_steps: usize,
}

/// FixedMerge windows: greedily open a fixed `+/- buffer` window around the
/// most significant unclaimed hit and claim every hit inside it, iterating in
/// ascending-p order until every significant variant is claimed. Faithful to
/// the reference sketch's first pass.
pub(super) fn fixed_windows(candidates: &[LeadCandidate], buffer_bp: u32) -> Vec<Window> {
    let order = ascending_p_order(candidates);
    let mut claimed = vec![false; candidates.len()];
    let mut windows: Vec<Window> = Vec::new();

    for &lead in &order {
        if claimed[lead] {
            continue;
        }
        let pos = candidates[lead].position;
        let start_pos = pos.saturating_sub(buffer_bp).max(1);
        let end_pos = pos.saturating_add(buffer_bp);
        let mut members = Vec::new();
        for (idx, c) in candidates.iter().enumerate() {
            if !claimed[idx] && c.position >= start_pos && c.position <= end_pos {
                claimed[idx] = true;
                members.push(idx);
            }
        }
        let floor = span(start_pos, end_pos);
        windows.push(Window {
            start_pos,
            end_pos,
            members,
            floor_span_bp: floor,
            grown_span_bp: floor,
            extension_steps: 0,
        });
    }
    windows
}

/// Adaptive windows: start from the fixed floor, then extend each boundary
/// outward while a significant variant lies within `extend_gap_bp` of it,
/// capped by `max_locus_span_bp`. Claims every significant variant inside the
/// grown window. Broad peaks become single large loci.
pub(super) fn adaptive_windows(
    candidates: &[LeadCandidate],
    params: &DiscoveryParams,
) -> Vec<Window> {
    // Positions sorted ascending for boundary-neighbor lookups.
    let mut pos_sorted: Vec<usize> = (0..candidates.len()).collect();
    pos_sorted.sort_by_key(|&i| candidates[i].position);

    let order = ascending_p_order(candidates);
    let mut claimed = vec![false; candidates.len()];
    let mut windows: Vec<Window> = Vec::new();

    for &lead in &order {
        if claimed[lead] {
            continue;
        }
        let pos = candidates[lead].position;
        let mut start_pos = pos.saturating_sub(params.buffer_bp).max(1);
        let mut end_pos = pos.saturating_add(params.buffer_bp);
        let floor_span_bp = span(start_pos, end_pos);
        let mut extension_steps = 0usize;

        // Grow outward while an unclaimed significant variant lies within the
        // extend gap of a boundary, until neither boundary grows or the span
        // cap is hit.
        loop {
            if span(start_pos, end_pos) >= params.max_locus_span_bp {
                break;
            }
            let mut grew = false;

            // Nearest unclaimed variant just below the low boundary.
            if let Some(new_start) = nearest_below(
                candidates,
                &pos_sorted,
                &claimed,
                start_pos,
                params.extend_gap_bp,
            ) {
                let candidate_start = new_start.saturating_sub(params.buffer_bp).max(1);
                if candidate_start < start_pos {
                    start_pos = clamp_span_low(candidate_start, end_pos, params.max_locus_span_bp);
                    grew = true;
                }
            }
            // Nearest unclaimed variant just above the high boundary.
            if let Some(new_end) = nearest_above(
                candidates,
                &pos_sorted,
                &claimed,
                end_pos,
                params.extend_gap_bp,
            ) {
                let candidate_end = new_end.saturating_add(params.buffer_bp);
                if candidate_end > end_pos {
                    end_pos = clamp_span_high(start_pos, candidate_end, params.max_locus_span_bp);
                    grew = true;
                }
            }
            if !grew {
                break;
            }
            extension_steps += 1;
        }

        let mut members = Vec::new();
        for (idx, c) in candidates.iter().enumerate() {
            if !claimed[idx] && c.position >= start_pos && c.position <= end_pos {
                claimed[idx] = true;
                members.push(idx);
            }
        }
        windows.push(Window {
            start_pos,
            end_pos,
            members,
            floor_span_bp,
            grown_span_bp: span(start_pos, end_pos),
            extension_steps,
        });
    }
    windows
}

fn span(start: u32, end: u32) -> u32 {
    end.saturating_sub(start)
}

/// Clamp a proposed low boundary so the span does not exceed the cap.
fn clamp_span_low(candidate_start: u32, end_pos: u32, max_span: u32) -> u32 {
    let floor = end_pos.saturating_sub(max_span).max(1);
    candidate_start.max(floor)
}

/// Clamp a proposed high boundary so the span does not exceed the cap.
fn clamp_span_high(start_pos: u32, candidate_end: u32, max_span: u32) -> u32 {
    let ceil = start_pos.saturating_add(max_span);
    candidate_end.min(ceil)
}

/// Nearest unclaimed variant strictly below `boundary` and within `gap`.
/// Returns its position.
fn nearest_below(
    candidates: &[LeadCandidate],
    pos_sorted: &[usize],
    claimed: &[bool],
    boundary: u32,
    gap: u32,
) -> Option<u32> {
    let low = boundary.saturating_sub(gap);
    // Walk descending positions; first unclaimed variant in [low, boundary).
    let mut best: Option<u32> = None;
    for &idx in pos_sorted.iter().rev() {
        let p = candidates[idx].position;
        if p >= boundary {
            continue;
        }
        if p < low {
            break;
        }
        if !claimed[idx] {
            best = Some(p);
            break;
        }
    }
    best
}

/// Nearest unclaimed variant strictly above `boundary` and within `gap`.
fn nearest_above(
    candidates: &[LeadCandidate],
    pos_sorted: &[usize],
    claimed: &[bool],
    boundary: u32,
    gap: u32,
) -> Option<u32> {
    let high = boundary.saturating_add(gap);
    for &idx in pos_sorted.iter() {
        let p = candidates[idx].position;
        if p <= boundary {
            continue;
        }
        if p > high {
            break;
        }
        if !claimed[idx] {
            return Some(p);
        }
    }
    None
}

/// Indices of `candidates` sorted by ascending p-value; ties broken by
/// ascending position for determinism (the reference sketch broke ties
/// randomly, but a stable order is preferable for reproducibility).
fn ascending_p_order(candidates: &[LeadCandidate]) -> Vec<usize> {
    let mut order: Vec<usize> = (0..candidates.len()).collect();
    order.sort_by(|&a, &b| {
        candidates[a]
            .p_value
            .partial_cmp(&candidates[b].p_value)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| candidates[a].position.cmp(&candidates[b].position))
            .then_with(|| candidates[a].variant_id.cmp(&candidates[b].variant_id))
    });
    order
}

/// A merged locus window plus the discovery-shape accounting aggregated across
/// the pre-merge windows that collapsed into it.
#[derive(Debug, Clone)]
pub(super) struct MergedWindow {
    start_pos: u32,
    end_pos: u32,
    members: Vec<usize>,
    /// Floor span of the seed lead of the FIRST (lowest-start) source window.
    floor_span_bp: u32,
    /// Largest grown span among the source windows (pre-merge). Reflects how
    /// far adaptive grew a single seed before overlaps were collapsed.
    grown_span_bp: u32,
    /// Sum of adaptive extension steps across all source windows.
    extension_steps: usize,
    /// Number of source windows collapsed into this locus (1 = no overlap
    /// merge occurred).
    merged_window_count: usize,
}

/// Second pass: interval-merge any overlapping windows on one chromosome. This
/// mirrors the reference sketch's collapsing pass, needed because two
/// separately-opened windows can still overlap after the first pass. Shape
/// accounting is aggregated so the caller can report per-locus how the interval
/// was formed.
pub(super) fn merge_windows(mut windows: Vec<Window>) -> Vec<MergedWindow> {
    if windows.is_empty() {
        return Vec::new();
    }
    windows.sort_by_key(|w| (w.start_pos, w.end_pos));
    let mut merged: Vec<MergedWindow> = Vec::with_capacity(windows.len());
    for w in windows {
        match merged.last_mut() {
            Some(last) if w.start_pos <= last.end_pos => {
                last.end_pos = last.end_pos.max(w.end_pos);
                last.members.extend(w.members);
                last.grown_span_bp = last.grown_span_bp.max(w.grown_span_bp);
                last.extension_steps += w.extension_steps;
                last.merged_window_count += 1;
            }
            _ => merged.push(MergedWindow {
                start_pos: w.start_pos,
                end_pos: w.end_pos,
                members: w.members,
                floor_span_bp: w.floor_span_bp,
                grown_span_bp: w.grown_span_bp,
                extension_steps: w.extension_steps,
                merged_window_count: 1,
            }),
        }
    }
    merged
}

/// Resolve a merged window (member indices into `candidates`) into a
/// `LocusRegion`: pick the best-p member as the lead, record the rest as
/// others, and mint a stable locus id.
pub(super) fn resolve_locus(
    chrom: &str,
    candidates: &[LeadCandidate],
    window: &MergedWindow,
    region_label: Option<&str>,
) -> LocusRegion {
    // Best-p member is the lead; ties broken by position then id (same order
    // as `ascending_p_order`).
    let mut members = window.members.clone();
    members.sort_by(|&a, &b| {
        candidates[a]
            .p_value
            .partial_cmp(&candidates[b].p_value)
            .unwrap_or(std::cmp::Ordering::Equal)
            .then_with(|| candidates[a].position.cmp(&candidates[b].position))
            .then_with(|| candidates[a].variant_id.cmp(&candidates[b].variant_id))
    });
    let lead_idx = members[0];
    let lead = &candidates[lead_idx];
    let other_variant_ids: Vec<String> = members[1..]
        .iter()
        .map(|&i| candidates[i].variant_id.clone())
        .collect();
    let other_variant_pvalues: Vec<f64> = members[1..]
        .iter()
        .map(|&i| candidates[i].p_value)
        .collect();

    let interval = RegionalInterval {
        chromosome: chrom.to_string(),
        start_pos: window.start_pos,
        end_pos: window.end_pos,
    };
    let locus_id = locus_id(&interval, region_label);
    debug!(
        "locus {} spans {}:{}-{} ({} significant, lead {} p={:.3e})",
        locus_id,
        interval.chromosome,
        interval.start_pos,
        interval.end_pos,
        members.len(),
        lead.variant_id,
        lead.p_value
    );
    LocusRegion {
        locus_id,
        interval,
        lead_variant: lead.variant_id.clone(),
        lead_p_value: lead.p_value,
        other_variant_ids,
        other_variant_pvalues,
        n_significant: members.len(),
        shape: LocusShape {
            floor_span_bp: window.floor_span_bp,
            grown_span_bp: window.grown_span_bp,
            extension_steps: window.extension_steps,
            merged_window_count: window.merged_window_count,
        },
    }
}

/// Build a stable, per-run-unique locus id from an interval (and optional
/// label). Reuses the `label_chrom_start_end` convention from the conditional
/// runner's `region_key`.
fn locus_id(interval: &RegionalInterval, region_label: Option<&str>) -> String {
    match region_label {
        Some(label) => format!(
            "{}_{}_{}_{}",
            label, interval.chromosome, interval.start_pos, interval.end_pos
        ),
        None => format!(
            "{}_{}_{}",
            interval.chromosome, interval.start_pos, interval.end_pos
        ),
    }
}

#[cfg(test)]
mod tests {
    use super::super::{discover_from_candidates, DiscoveryParams, LeadCandidate, LocusStrategy};

    fn candidate(variant_id: &str, chrom: &str, position: u32, p_value: f64) -> LeadCandidate {
        LeadCandidate {
            variant_id: variant_id.to_string(),
            chrom: chrom.to_string(),
            position,
            p_value,
        }
    }

    fn params(strategy: LocusStrategy, buffer: u32) -> DiscoveryParams {
        DiscoveryParams {
            strategy,
            buffer_bp: buffer,
            extend_gap_bp: buffer,
            max_locus_span_bp: 10_000_000,
            locus_p_threshold: 5e-8,
            region_label: None,
        }
    }

    #[test]
    fn fixed_merge_collapses_overlapping_windows() {
        // Two hits 300kb apart with a 500kb buffer -> overlapping windows that
        // must collapse to a single locus; the stronger hit is the lead.
        let candidates = vec![
            candidate("chr1:1000000:A:G", "chr1", 1_000_000, 1e-12),
            candidate("chr1:1300000:C:T", "chr1", 1_300_000, 1e-9),
        ];
        let loci =
            discover_from_candidates(candidates, &params(LocusStrategy::FixedMerge, 500_000));
        assert_eq!(loci.len(), 1, "overlapping windows collapse to one locus");
        let locus = &loci[0];
        assert_eq!(locus.lead_variant, "chr1:1000000:A:G");
        assert_eq!(
            locus.other_variant_ids,
            vec!["chr1:1300000:C:T".to_string()]
        );
        assert_eq!(locus.n_significant, 2);
        // The best-p hit at 1.0M opens [500k, 1.5M] and claims the 1.3M hit in
        // the same greedy pass, so the locus is that single window.
        assert_eq!(locus.interval.start_pos, 500_000);
        assert_eq!(locus.interval.end_pos, 1_500_000);
    }

    #[test]
    fn fixed_merge_second_pass_merges_overlapping_windows() {
        // Best hit at 1.0M opens [500k, 1.5M] and claims only itself; the 1.9M
        // hit opens [1.4M, 2.4M]. The two windows overlap (1.4-1.5M) and must
        // collapse in the second pass into one [500k, 2.4M] locus.
        let candidates = vec![
            candidate("chr1:1000000:A:G", "chr1", 1_000_000, 1e-12),
            candidate("chr1:1900000:C:T", "chr1", 1_900_000, 1e-9),
        ];
        let loci =
            discover_from_candidates(candidates, &params(LocusStrategy::FixedMerge, 500_000));
        assert_eq!(
            loci.len(),
            1,
            "overlapping windows merge in the second pass"
        );
        let locus = &loci[0];
        assert_eq!(locus.interval.start_pos, 500_000);
        assert_eq!(locus.interval.end_pos, 2_400_000);
        assert_eq!(locus.lead_variant, "chr1:1000000:A:G");
        assert_eq!(locus.n_significant, 2);
        // Two disjoint fixed windows collapsed via the overlap-merge pass, with
        // no adaptive growth (fixed-merge strategy).
        assert_eq!(locus.shape.merged_window_count, 2);
        assert_eq!(locus.shape.extension_steps, 0);
        assert_eq!(locus.shape.floor_span_bp, locus.shape.grown_span_bp);
        assert!(!locus.shape.adaptively_grew());
    }

    #[test]
    fn fixed_merge_separates_distant_hits() {
        // Hits 2Mb apart with a 500kb buffer -> two disjoint loci.
        let candidates = vec![
            candidate("chr2:1000000:A:G", "chr2", 1_000_000, 1e-12),
            candidate("chr2:3000000:C:T", "chr2", 3_000_000, 1e-10),
        ];
        let loci =
            discover_from_candidates(candidates, &params(LocusStrategy::FixedMerge, 500_000));
        assert_eq!(loci.len(), 2, "distant hits stay separate");
    }

    #[test]
    fn loci_never_cross_chromosomes() {
        let candidates = vec![
            candidate("chr1:1000000:A:G", "chr1", 1_000_000, 1e-12),
            candidate("chr2:1000000:C:T", "chr2", 1_000_000, 1e-10),
        ];
        let loci =
            discover_from_candidates(candidates, &params(LocusStrategy::FixedMerge, 500_000));
        assert_eq!(loci.len(), 2);
        assert!(loci.iter().any(|l| l.interval.chromosome == "chr1"));
        assert!(loci.iter().any(|l| l.interval.chromosome == "chr2"));
    }

    #[test]
    fn adaptive_grows_broad_peak_beyond_fixed_window() {
        // A dense run of significant variants every 200kb from 1Mb to 5Mb. With
        // a 500kb buffer and 500kb extend gap, adaptive grows into one broad
        // locus while fixed-merge (buffer only, no chaining across >buffer
        // gaps within a single greedy claim) still merges via overlap here, so
        // to make the contrast sharp we space the variants just over 2*buffer
        // apart so fixed windows do NOT overlap but adaptive chaining does.
        let mut candidates = Vec::new();
        // Spacing 900kb: fixed 500kb windows (span 1Mb each) do not overlap
        // (gap 900kb < window but centers 900kb apart -> windows overlap).
        // Use 1.1Mb spacing so fixed windows are disjoint (each spans +/-500kb
        // = 1Mb, centers 1.1Mb apart -> 100kb gap, disjoint), while adaptive
        // with a 700kb extend gap chains them.
        let positions = [1_000_000u32, 2_100_000, 3_200_000, 4_300_000];
        for (i, &pos) in positions.iter().enumerate() {
            candidates.push(candidate(
                &format!("chr3:{pos}:A:G"),
                "chr3",
                pos,
                1e-9 - (i as f64) * 1e-11,
            ));
        }

        let fixed = discover_from_candidates(
            candidates.clone(),
            &params(LocusStrategy::FixedMerge, 500_000),
        );
        assert_eq!(
            fixed.len(),
            4,
            "fixed windows are disjoint at 1.1Mb spacing"
        );

        let mut adaptive_params = params(LocusStrategy::Adaptive, 500_000);
        adaptive_params.extend_gap_bp = 700_000;
        let adaptive = discover_from_candidates(candidates, &adaptive_params);
        assert_eq!(
            adaptive.len(),
            1,
            "adaptive chains the broad peak into one locus"
        );
        let locus = &adaptive[0];
        assert_eq!(locus.n_significant, 4);
        assert!(
            locus.interval.end_pos - locus.interval.start_pos > 2 * 500_000,
            "adaptive locus spans well beyond a single fixed window"
        );
        // The seed grew from its 1Mb floor by chaining the three neighbors;
        // record that growth so the report can attribute it to adaptation.
        assert!(locus.shape.adaptively_grew());
        assert_eq!(locus.shape.floor_span_bp, 1_000_000);
        assert!(locus.shape.grown_span_bp > locus.shape.floor_span_bp);
        assert!(
            locus.shape.extension_steps >= 3,
            "one extension step per chained neighbor (got {})",
            locus.shape.extension_steps
        );
    }

    #[test]
    fn adaptive_respects_max_span_cap() {
        let positions = [1_000_000u32, 2_100_000, 3_200_000, 4_300_000, 5_400_000];
        let candidates: Vec<LeadCandidate> = positions
            .iter()
            .enumerate()
            .map(|(i, &pos)| {
                candidate(
                    &format!("chr4:{pos}:A:G"),
                    "chr4",
                    pos,
                    1e-9 - (i as f64) * 1e-11,
                )
            })
            .collect();
        let mut adaptive_params = params(LocusStrategy::Adaptive, 500_000);
        adaptive_params.extend_gap_bp = 700_000;
        adaptive_params.max_locus_span_bp = 2_000_000;
        let adaptive = discover_from_candidates(candidates, &adaptive_params);
        for locus in &adaptive {
            assert!(
                locus.interval.end_pos - locus.interval.start_pos <= 2_000_000,
                "no locus exceeds the span cap"
            );
        }
    }

    #[test]
    fn duplicate_variant_ids_are_deduped_keeping_best_p() {
        // The same variant appears three times (as it would across part files),
        // with differing p-values. Discovery must count it once, keep the
        // strongest p as the lead, and not inflate n_significant.
        let candidates = vec![
            candidate("chr1:1000000:A:G", "chr1", 1_000_000, 1e-9),
            candidate("chr1:1000000:A:G", "chr1", 1_000_000, 1e-12),
            candidate("chr1:1000000:A:G", "chr1", 1_000_000, 1e-10),
        ];
        let loci =
            discover_from_candidates(candidates, &params(LocusStrategy::FixedMerge, 500_000));
        assert_eq!(loci.len(), 1, "duplicates collapse to one locus");
        let locus = &loci[0];
        assert_eq!(locus.n_significant, 1, "duplicate is counted once");
        assert_eq!(locus.lead_variant, "chr1:1000000:A:G");
        assert!(
            (locus.lead_p_value - 1e-12).abs() < 1e-24,
            "the strongest p-value survives dedup"
        );
        assert!(locus.other_variant_ids.is_empty());
    }

    #[test]
    fn dedup_preserves_distinct_variants_at_same_position() {
        // Two genuinely different variants at the same position (e.g. multi-
        // allelic) must both survive: dedup keys on variant id, not position.
        let candidates = vec![
            candidate("chr1:1000000:A:G", "chr1", 1_000_000, 1e-9),
            candidate("chr1:1000000:A:T", "chr1", 1_000_000, 1e-10),
        ];
        let loci =
            discover_from_candidates(candidates, &params(LocusStrategy::FixedMerge, 500_000));
        assert_eq!(loci.len(), 1);
        assert_eq!(
            loci[0].n_significant, 2,
            "distinct variant ids at one position both count"
        );
    }

    #[test]
    fn locus_ids_are_unique_and_labeled() {
        let candidates = vec![
            candidate("chr1:1000000:A:G", "chr1", 1_000_000, 1e-12),
            candidate("chr1:3000000:C:T", "chr1", 3_000_000, 1e-10),
        ];
        let mut p = params(LocusStrategy::FixedMerge, 500_000);
        p.region_label = Some("APOE".to_string());
        let loci = discover_from_candidates(candidates, &p);
        let ids: std::collections::HashSet<&str> =
            loci.iter().map(|l| l.locus_id.as_str()).collect();
        assert_eq!(ids.len(), loci.len(), "locus ids are unique");
        assert!(loci.iter().all(|l| l.locus_id.starts_with("APOE_")));
    }
}
