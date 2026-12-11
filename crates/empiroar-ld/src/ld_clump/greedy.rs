//! Documented `--clump` lead selection (and the equivalent
//! `plink2 --clump`): walk lead-eligible variants in `(p, seq)` order;
//! the first not-yet-claimed one becomes a clump lead and claims every
//! in-window lead-eligible neighbour with `r2 > clump_r2`. Claimed
//! variants can never become leads, so the surviving lead set is the
//! lexicographically-first maximal independent set of the conflict
//! graph — identical to [`super::priority_mis`].
//!
//! This pass decides leads only. Member assignment over the full
//! `p <= clump_p2` working set (including the claimed lead-eligible
//! variants) is the shared pass in [`super::resolve`].

use super::model::{priority_higher, ChromClumpContext, ChromosomeClumper, LeadSelection};

/// Zero-sized dispatch tag for the greedy strategy.
#[derive(Debug, Default, Clone, Copy)]
pub(crate) struct GreedyClumper;

impl ChromosomeClumper for GreedyClumper {
    fn select_leads(&self, ctx: &ChromClumpContext<'_>) -> LeadSelection {
        let n = ctx.variants.len();
        let mut is_lead = vec![false; n];
        let mut claimed = vec![false; n];
        let mut comparisons: u64 = 0;
        let mut r2_bound_skipped: u64 = 0;

        // Lead-eligible variants in strict priority order (p asc, seq asc).
        let mut order: Vec<usize> = (0..n).filter(|&i| ctx.lead_eligible[i]).collect();
        order.sort_by(|&a, &b| {
            if priority_higher(a, ctx.p_by_seq[a], b, ctx.p_by_seq[b]) {
                std::cmp::Ordering::Less
            } else {
                std::cmp::Ordering::Greater
            }
        });

        for &lead in &order {
            if claimed[lead] {
                continue;
            }
            is_lead[lead] = true;
            let (lo, hi) = ctx.window_bounds(lead);
            for m in lo..=hi {
                if m == lead || !ctx.lead_eligible[m] || claimed[m] || is_lead[m] {
                    continue;
                }
                if ctx.r2_bound_skips(lead, m) {
                    r2_bound_skipped += 1;
                    continue;
                }
                let r2 = ctx.pair_r2(lead, m);
                comparisons += 1;
                if ctx.is_edge(r2) {
                    claimed[m] = true;
                }
            }
        }

        LeadSelection {
            is_lead,
            comparisons,
            r2_bound_skipped,
        }
    }
}
