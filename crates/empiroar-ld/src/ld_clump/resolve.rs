//! Shared post-lead-selection passes: assign every working-set variant to
//! exactly one clump, tally PLINK reporting bins, and materialise the
//! per-chromosome clump records.
//!
//! Both strategies feed their lead set through this single resolver, so
//! `greedy` and `parallel` produce byte-identical clumps: a non-lead
//! variant joins the clump of its **lowest-p adjacent lead** (highest
//! priority), matching PLINK's "first index in p-order claims it" rule and
//! its single-claim (`!allow_overlap`) default. Members are listed only
//! when `p < clump_p2`; the index variant itself is never a member of its
//! own clump.

use rayon::prelude::*;

use super::model::ChromClumpContext;

/// `.clumped` significance histogram (`NSIG S05 S01 S001 S0001`).
/// Bin edges are the public reporting thresholds
/// `0.05 / 0.01 / 0.001 / 0.0001`.
#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
pub struct ClumpBins {
    /// `p >= 0.05`.
    pub nsig: u64,
    /// `0.01 <= p < 0.05`.
    pub s05: u64,
    /// `0.001 <= p < 0.01`.
    pub s01: u64,
    /// `0.0001 <= p < 0.001`.
    pub s001: u64,
    /// `p < 0.0001`.
    pub s0001: u64,
}

impl ClumpBins {
    #[inline]
    fn add(&mut self, p: f64) {
        if p < 0.001 {
            if p < 0.0001 {
                self.s0001 += 1;
            } else {
                self.s001 += 1;
            }
        } else if p < 0.01 {
            self.s01 += 1;
        } else if p < 0.05 {
            self.s05 += 1;
        } else {
            self.nsig += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::ClumpBins;

    /// Each assigned member lands in exactly one half-open band. The edges
    /// are inclusive on the low side of `s05`/`s01`/`s001` and exclusive on
    /// the high side, so a cumulative `p <= 0.05` reading of `s05` is wrong.
    #[test]
    fn histogram_add_uses_exclusive_half_open_bands() {
        let samples = [
            (0.05, "nsig"),
            (1.0, "nsig"),
            (0.049999, "s05"),
            (0.01, "s05"),
            (0.009999, "s01"),
            (0.001, "s01"),
            (0.000999, "s001"),
            (0.0001, "s001"),
            (0.0000999, "s0001"),
            (0.0, "s0001"),
        ];
        for (p, expected) in samples {
            let mut bins = ClumpBins::default();
            bins.add(p);
            let got = match expected {
                "nsig" => bins.nsig,
                "s05" => bins.s05,
                "s01" => bins.s01,
                "s001" => bins.s001,
                "s0001" => bins.s0001,
                _ => unreachable!(),
            };
            assert_eq!(got, 1, "p={p} expected {expected}");
            let total = bins.nsig + bins.s05 + bins.s01 + bins.s001 + bins.s0001;
            assert_eq!(total, 1, "p={p} counted in more than one band");
        }
    }
}

/// One member of a clump (a variant claimed by the clump's lead).
#[derive(Debug, Clone)]
pub struct ClumpMember {
    pub variant_id: String,
    pub position: u64,
    pub p_value: f64,
    /// Genotypic r² between this member and the clump lead.
    pub r2: f64,
}

/// One clump: a lead (index) variant plus the variants it claimed.
#[derive(Debug, Clone)]
pub struct Clump {
    pub chrom: String,
    pub lead_variant_id: String,
    pub lead_position: u64,
    pub lead_p_value: f64,
    /// Optional effect size (beta/OR) of the lead variant, carried through
    /// from the p-value source. `None` when the source has no effect column.
    pub lead_effect_size: Option<f64>,
    /// Other working-set variants (`p <= clump_p2`) within `clump_kb` of the
    /// lead: the candidates this lead evaluated for membership before the r²
    /// test. This is **not** PLINK's `TOTAL` column, which counts every
    /// r²-correlated variant in the window regardless of p-value; empiroar
    /// only decodes the `p <= clump_p2` working set, so the non-significant
    /// neighbours PLINK tallies are never loaded.
    pub in_window_candidates: u32,
    /// Members ordered by `(p, position, variant_id)`. Count equals PLINK's
    /// `SP2` membership for the same lead.
    pub members: Vec<ClumpMember>,
    pub bins: ClumpBins,
}

impl Clump {
    /// Number of clumped members (variants absorbed into this clump). Equals
    /// the size of PLINK's `SP2` list for the same lead.
    pub fn n_clumped(&self) -> usize {
        self.members.len()
    }
}

/// Member assignment + reporting result for one chromosome.
pub(crate) struct ChromClumpResolve {
    pub clumps: Vec<Clump>,
    /// Exact r² evaluations performed during member assignment.
    pub comparisons: u64,
    /// Number of working-set variants assigned to some clump (members).
    pub assigned_members: usize,
    /// Number of working-set variants left unassigned (`p < p2` but in no
    /// lead's window with r² above threshold).
    pub unassigned: usize,
}

/// Assign each non-lead working-set variant to the clump of its lowest-p
/// adjacent lead and build the per-chromosome clump records.
pub(crate) fn assign_clumps(
    ctx: &ChromClumpContext<'_>,
    is_lead: &[bool],
    clump_p2: f64,
) -> ChromClumpResolve {
    let n = ctx.variants.len();

    // For each non-lead variant eligible to be a member (p < p2), find the
    // highest-priority (lowest p, then lowest seq) adjacent lead with
    // r² > threshold. Parallel over candidate members; r² is the cost.
    let assignments: Vec<Option<(usize, f64)>> = (0..n)
        .into_par_iter()
        .map(|v| {
            if is_lead[v] || ctx.p_by_seq[v] >= clump_p2 {
                return None;
            }
            let (lo, hi) = ctx.window_bounds(v);
            // best = (lead p, lead seq, r2); minimise (p, seq).
            let mut best: Option<(f64, usize, f64)> = None;
            let mut l = lo;
            while l <= hi {
                if l != v && is_lead[l] && !ctx.r2_bound_skips(v, l) {
                    let r2 = ctx.pair_r2(v, l);
                    if ctx.is_edge(r2) {
                        let cand = (ctx.p_by_seq[l], l, r2);
                        best = Some(match best {
                            Some(cur) if (cur.0, cur.1) <= (cand.0, cand.1) => cur,
                            _ => cand,
                        });
                    }
                }
                l += 1;
            }
            best.map(|(_, lead_seq, r2)| (lead_seq, r2))
        })
        .collect();

    // Count r² work (member candidates × in-window leads) for the summary.
    let comparisons: u64 = (0..n)
        .into_par_iter()
        .map(|v| {
            if is_lead[v] || ctx.p_by_seq[v] >= clump_p2 {
                return 0u64;
            }
            let (lo, hi) = ctx.window_bounds(v);
            let mut c = 0u64;
            let mut l = lo;
            while l <= hi {
                if l != v && is_lead[l] && !ctx.r2_bound_skips(v, l) {
                    c += 1;
                }
                l += 1;
            }
            c
        })
        .sum();

    // Group members under their assigned lead.
    let mut clumps: Vec<Clump> = Vec::new();
    let mut clump_index_of: Vec<usize> = vec![usize::MAX; n];
    for (seq, &lead) in is_lead.iter().enumerate() {
        if lead {
            let (lo, hi) = ctx.window_bounds(seq);
            // Window [lo, hi] is inclusive and contains the lead itself, so
            // excluding the lead leaves (hi - lo) other in-window candidates.
            let in_window_candidates = (hi - lo) as u32;

            clump_index_of[seq] = clumps.len();
            clumps.push(Clump {
                chrom: ctx.chrom.to_string(),
                lead_variant_id: ctx.variants[seq].genotype.variant_id.clone(),
                lead_position: ctx.variants[seq].position,
                lead_p_value: ctx.p_by_seq[seq],
                lead_effect_size: ctx.effect_by_seq[seq],
                in_window_candidates,
                members: Vec::new(),
                bins: ClumpBins::default(),
            });
        }
    }

    let mut assigned_members = 0usize;
    let mut unassigned = 0usize;
    for (v, assignment) in assignments.iter().enumerate() {
        if is_lead[v] || ctx.p_by_seq[v] >= clump_p2 {
            continue;
        }
        match assignment {
            Some((lead_seq, r2)) => {
                assigned_members += 1;
                let ci = clump_index_of[*lead_seq];
                let clump = &mut clumps[ci];
                clump.bins.add(ctx.p_by_seq[v]);
                clump.members.push(ClumpMember {
                    variant_id: ctx.variants[v].genotype.variant_id.clone(),
                    position: ctx.variants[v].position,
                    p_value: ctx.p_by_seq[v],
                    r2: *r2,
                });
            }
            None => unassigned += 1,
        }
    }

    for clump in &mut clumps {
        clump.members.sort_by(|a, b| {
            a.p_value
                .partial_cmp(&b.p_value)
                .unwrap_or(std::cmp::Ordering::Equal)
                .then(a.position.cmp(&b.position))
                .then(a.variant_id.cmp(&b.variant_id))
        });
    }

    ChromClumpResolve {
        clumps,
        comparisons,
        assigned_members,
        unassigned,
    }
}
