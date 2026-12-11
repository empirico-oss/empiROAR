//! Pure-Rust Hilbert curve index computation.
//!
//! Implements Skilling's "Programming the Hilbert Curve" (2004) algorithm
//! for mapping K-dimensional integer coordinates to a 1-D index that
//! preserves multi-dimensional locality. Used by
//! [`crate::optimize_layout::ordering_strategy::HilbertCurveStrategy`] to
//! sort samples by covariate similarity within a group.
//!
//! Invariants:
//! - Each coordinate must be in `[0, 2^bits)`. Caller is responsible for
//!   quantization (typically min/max-normalize covariates then round).
//! - Output index has up to `coords.len() * bits` significant bits; for
//!   default `K=4, bits=16` that fits in a `u64` (we widen to `u128` for
//!   headroom when `K` is larger).

/// Compute the Hilbert curve index for a K-dimensional integer point.
///
/// `coords[i]` must be in `[0, 2^bits)`. Returns a `u128` index whose
/// natural ordering preserves spatial locality on the Hilbert curve.
///
/// Cost: O(coords.len() * bits) bit operations; no allocation beyond the
/// scratch buffer (a small `Vec<u32>` whose length equals K). For K=4 and
/// 500k samples this is well under a second of CPU.
pub fn hilbert_index(coords: &[u32], bits: u32) -> u128 {
    assert!(bits > 0 && bits <= 32, "bits must be in 1..=32");
    if coords.is_empty() {
        return 0;
    }
    debug_assert!(
        coords.iter().all(|&c| (c as u64) < (1u64 << bits)),
        "coordinate exceeds 2^bits range"
    );

    let n = coords.len();
    let mut x: Vec<u32> = coords.to_vec();

    // Skilling Step 1: inverse undo of the state.
    let mut q: u32 = 1u32 << (bits - 1);
    while q > 1 {
        let p = q - 1;
        for i in 0..n {
            if (x[i] & q) != 0 {
                x[0] ^= p;
            } else {
                let t = (x[0] ^ x[i]) & p;
                x[0] ^= t;
                x[i] ^= t;
            }
        }
        q >>= 1;
    }

    // Step 2: Gray encode.
    for i in 1..n {
        x[i] ^= x[i - 1];
    }
    let mut t = 0u32;
    let mut q = 1u32 << (bits - 1);
    while q > 1 {
        if (x[n - 1] & q) != 0 {
            t ^= q - 1;
        }
        q >>= 1;
    }
    for v in x.iter_mut() {
        *v ^= t;
    }

    // Step 3: concatenate per-coordinate bit columns into the final index.
    let mut h: u128 = 0;
    for b in (0..bits).rev() {
        for v in x.iter() {
            let bit = ((*v >> b) & 1) as u128;
            h = (h << 1) | bit;
        }
    }
    h
}

/// Quantize a real-valued K-dimensional coordinate to `bits` bits per
/// dimension. `mins[i]` and `maxs[i]` describe the bounding box of the
/// containing set. Out-of-range inputs are clamped to the box.
///
/// When `max == min` for a dimension that dimension is encoded as zero
/// (constant covariate; no information to preserve).
pub fn quantize(coords: &[f64], mins: &[f64], maxs: &[f64], bits: u32) -> Vec<u32> {
    debug_assert_eq!(coords.len(), mins.len());
    debug_assert_eq!(coords.len(), maxs.len());
    let scale = ((1u64 << bits) - 1) as f64;
    coords
        .iter()
        .zip(mins.iter())
        .zip(maxs.iter())
        .map(|((&v, &lo), &hi)| {
            let span = hi - lo;
            if span <= 0.0 || !span.is_finite() || !v.is_finite() {
                return 0;
            }
            let clamped = v.clamp(lo, hi);
            let norm = (clamped - lo) / span;
            (norm * scale).round() as u32
        })
        .collect()
}

#[cfg(test)]
mod tests {
    use super::*;

    fn manhattan(a: &[u32], b: &[u32]) -> u32 {
        a.iter()
            .zip(b.iter())
            .map(|(x, y)| if x > y { x - y } else { y - x })
            .sum()
    }

    #[test]
    fn monotonic_on_one_dimensional_ramp() {
        let bits = 4u32;
        let mut prev = hilbert_index(&[0], bits);
        for x in 1..(1u32 << bits) {
            let cur = hilbert_index(&[x], bits);
            assert!(
                cur > prev,
                "1-D Hilbert index must be monotonic: x={x} prev={prev} cur={cur}"
            );
            prev = cur;
        }
    }

    #[test]
    fn distinct_two_dimensional_points_produce_distinct_indices() {
        let bits = 3u32;
        let side = 1u32 << bits;
        let mut seen = std::collections::HashSet::new();
        for y in 0..side {
            for x in 0..side {
                let h = hilbert_index(&[x, y], bits);
                assert!(seen.insert(h), "duplicate Hilbert index at ({x},{y}): {h}");
            }
        }
        // All 2^(2*bits) cells must be hit exactly once.
        assert_eq!(seen.len(), (side * side) as usize);
    }

    /// Locality-preservation invariant: in 2-D, points that are close in
    /// space are typically close in Hilbert index. We assert a statistical
    /// version — over many random pairs, near pairs (manhattan distance ≤
    /// 2) have a strictly smaller MEDIAN gap in Hilbert index than far
    /// pairs (manhattan distance ≥ 8). The exact ordering can be violated
    /// at curve boundaries, so we test the population, not individual pairs.
    #[test]
    fn locality_preservation_in_two_dimensions() {
        let bits = 4u32;
        let side = 1u32 << bits;
        let mut near_gaps: Vec<u128> = Vec::new();
        let mut far_gaps: Vec<u128> = Vec::new();
        for y1 in 0..side {
            for x1 in 0..side {
                for y2 in 0..side {
                    for x2 in 0..side {
                        let a = [x1, y1];
                        let b = [x2, y2];
                        if a == b {
                            continue;
                        }
                        let h1 = hilbert_index(&a, bits);
                        let h2 = hilbert_index(&b, bits);
                        let gap = if h1 > h2 { h1 - h2 } else { h2 - h1 };
                        let d = manhattan(&a, &b);
                        if d <= 2 {
                            near_gaps.push(gap);
                        } else if d >= 8 {
                            far_gaps.push(gap);
                        }
                    }
                }
            }
        }
        near_gaps.sort();
        far_gaps.sort();
        let near_median = near_gaps[near_gaps.len() / 2];
        let far_median = far_gaps[far_gaps.len() / 2];
        assert!(
            near_median < far_median,
            "near-pair median gap {near_median} should be less than far-pair median gap {far_median}"
        );
    }

    #[test]
    fn quantize_handles_constant_dimension() {
        let coords = [1.0, 5.0, 3.0];
        let mins = [0.0, 5.0, 0.0];
        let maxs = [10.0, 5.0, 10.0];
        let q = quantize(&coords, &mins, &maxs, 8);
        assert_eq!(q.len(), 3);
        assert_eq!(q[1], 0, "constant dimension must quantize to 0");
    }

    #[test]
    fn quantize_clamps_out_of_range() {
        let q = quantize(&[-5.0, 15.0], &[0.0, 0.0], &[10.0, 10.0], 8);
        assert_eq!(q[0], 0, "below-range must clamp to 0");
        assert_eq!(q[1], 255, "above-range must clamp to max");
    }
}
