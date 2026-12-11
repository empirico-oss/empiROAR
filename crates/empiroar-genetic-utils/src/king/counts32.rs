//! Five bilinear moments for a sample pair, accumulated modulo 2^32.
//!
//! Left is the **higher** sample index (sample 2 in the output). For called,
//! heterozygous, reference-homozygous and alternate-homozygous indicators
//! `C, H, R, A`, respectively, the moments are `Cl Cr`, `Hl Cr`, `Cl Hr`,
//! `Hl Hr`, and `Rl Ar + Al Rr`. Dense counts and signed sparse corrections
//! can therefore share a record. Only a *restored* moment is a count: it is
//! at most the number of input sites and so is exact through `u32::MAX`.

use empiroar_core::king_counts::KingCounts;

#[derive(Debug, Default, Clone, Copy, PartialEq, Eq)]
#[repr(C)]
pub struct KingCountsU32 {
    pub(super) joint_calls: u32,
    pub(super) left_het_called: u32,
    pub(super) right_het_called: u32,
    pub(super) shared_het: u32,
    pub(super) opposite_homs: u32,
}

/// Bytes reserved by the stripe planner for one pair.
pub const KING_COUNTS_U32_BYTES: usize = size_of::<KingCountsU32>();
const _: () = assert!(KING_COUNTS_U32_BYTES == 20);

impl KingCountsU32 {
    /// The dense kernel counts opposite homozygotes in `add_homhom` as well.
    #[inline]
    pub fn add_ibs0(&mut self, n: u32) {
        self.opposite_homs = self.opposite_homs.wrapping_add(n);
    }

    #[inline]
    pub fn add_hethet(&mut self, n: u32) {
        self.joint_calls = self.joint_calls.wrapping_add(n);
        self.left_het_called = self.left_het_called.wrapping_add(n);
        self.right_het_called = self.right_het_called.wrapping_add(n);
        self.shared_het = self.shared_het.wrapping_add(n);
    }

    #[inline]
    pub fn add_het_hi(&mut self, n: u32) {
        self.joint_calls = self.joint_calls.wrapping_add(n);
        self.left_het_called = self.left_het_called.wrapping_add(n);
    }

    #[inline]
    pub fn add_het_lo(&mut self, n: u32) {
        self.joint_calls = self.joint_calls.wrapping_add(n);
        self.right_het_called = self.right_het_called.wrapping_add(n);
    }

    #[inline]
    pub fn add_homhom(&mut self, n: u32) {
        self.joint_calls = self.joint_calls.wrapping_add(n);
    }

    #[inline]
    pub(super) fn plus(self, rhs: Self) -> Self {
        Self {
            joint_calls: self.joint_calls.wrapping_add(rhs.joint_calls),
            left_het_called: self.left_het_called.wrapping_add(rhs.left_het_called),
            right_het_called: self.right_het_called.wrapping_add(rhs.right_het_called),
            shared_het: self.shared_het.wrapping_add(rhs.shared_het),
            opposite_homs: self.opposite_homs.wrapping_add(rhs.opposite_homs),
        }
    }

    #[inline]
    pub(super) fn transposed(self) -> Self {
        Self {
            left_het_called: self.right_het_called,
            right_het_called: self.left_het_called,
            ..self
        }
    }

    /// Convert complete moments to published counts. A homozygote's indicator
    /// is `C - H`, so both-homozygous is `(Cl - Hl)(Cr - Hr)`. Sparse terms
    /// must be restored before this conversion or any widening.
    #[inline]
    pub fn as_dense_counts(&self) -> KingCounts {
        let het_hi = self.left_het_called.wrapping_sub(self.shared_het);
        let het_lo = self.right_het_called.wrapping_sub(self.shared_het);
        let homhom = self
            .joint_calls
            .wrapping_sub(self.left_het_called)
            .wrapping_sub(het_lo);
        KingCounts {
            ibs0: self.opposite_homs.into(),
            hethet: self.shared_het.into(),
            het1_hom2: het_lo.into(),
            het2_hom1: het_hi.into(),
            homhom: homhom.into(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn dense_additions_keep_orientation_and_cover_u32_max_joint_calls() {
        let mut packed = KingCountsU32::default();
        packed.add_ibs0(3);
        packed.add_hethet(u32::MAX - 18);
        packed.add_het_hi(5);
        packed.add_het_lo(6);
        packed.add_homhom(7);
        let counts = packed.as_dense_counts();
        assert_eq!(KING_COUNTS_U32_BYTES, 20);
        assert_eq!(counts.nsnp(), u64::from(u32::MAX));
        assert_eq!(
            counts,
            KingCounts {
                ibs0: 3,
                hethet: u64::from(u32::MAX - 18),
                het1_hom2: 6,
                het2_hom1: 5,
                homhom: 7,
            }
        );
    }
}
