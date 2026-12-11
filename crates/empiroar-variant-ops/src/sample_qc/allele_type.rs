//! Allele classes with the meaning `hl.sample_qc` gives its `n_snp`,
//! `n_insertion`, `n_deletion`, `n_transition`, `n_transversion`, and `n_star`
//! fields.
//!
//! Base matching is case-sensitive over `ACGTNM`: a lowercase allele is
//! unclassified and lands in [`AlleleBucket::Other`].

/// Allele-type bucket a biallelic row contributes to.
///
/// `Other` collects Hail's MNP, complex, symbolic, and unknown types, which
/// `sample_qc` counts in no named field.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[repr(u8)]
pub enum AlleleBucket {
    Transition = 0,
    Transversion = 1,
    Insertion = 2,
    Deletion = 3,
    Star = 4,
    Other = 5,
}

impl AlleleBucket {
    pub const COUNT: usize = 6;

    pub const ALL: [AlleleBucket; Self::COUNT] = [
        AlleleBucket::Transition,
        AlleleBucket::Transversion,
        AlleleBucket::Insertion,
        AlleleBucket::Deletion,
        AlleleBucket::Star,
        AlleleBucket::Other,
    ];

    #[inline]
    pub fn index(self) -> usize {
        self as usize
    }

    /// Classify one `ref`/`alt` pair.
    pub fn classify(reference: &str, alternate: &str) -> Self {
        let r = reference.as_bytes();
        let a = alternate.as_bytes();
        if !is_bases(r) {
            return AlleleBucket::Other;
        }
        if !is_bases(a) {
            return if a == b"*" {
                AlleleBucket::Star
            } else {
                AlleleBucket::Other
            };
        }
        if r.len() == a.len() {
            let mismatches = r.iter().zip(a).filter(|(x, y)| x != y).count();
            return if mismatches == 1 {
                if is_snp_transition(r, a) {
                    AlleleBucket::Transition
                } else {
                    AlleleBucket::Transversion
                }
            } else {
                // Zero mismatches is Hail's Unknown; more than one is MNP.
                AlleleBucket::Other
            };
        }
        if r.len() < a.len() && r[0] == a[0] && a.ends_with(&r[1..]) {
            return AlleleBucket::Insertion;
        }
        if r[0] == a[0] && r.ends_with(&a[1..]) {
            return AlleleBucket::Deletion;
        }
        AlleleBucket::Other
    }
}

#[inline]
fn is_bases(allele: &[u8]) -> bool {
    !allele.is_empty()
        && allele
            .iter()
            .all(|b| matches!(b, b'A' | b'C' | b'G' | b'T' | b'N' | b'M'))
}

#[inline]
fn is_snp_transition(r: &[u8], a: &[u8]) -> bool {
    r.iter().zip(a).any(|(x, y)| {
        matches!(
            (x, y),
            (b'A', b'G') | (b'G', b'A') | (b'C', b'T') | (b'T', b'C')
        )
    })
}

#[cfg(test)]
mod tests {
    use super::AlleleBucket::{self, *};

    /// Expected values follow `hl.numeric_allele_type` and `hl.is_transition`,
    /// including the docstring examples (`AAA`/`AGA` is a transition SNP,
    /// `AA`/`GT` is an MNP).
    #[test]
    fn matches_hail_allele_types() {
        let cases: &[(&str, &str, AlleleBucket)] = &[
            ("A", "G", Transition),
            ("G", "A", Transition),
            ("C", "T", Transition),
            ("T", "C", Transition),
            ("A", "T", Transversion),
            ("A", "C", Transversion),
            ("G", "C", Transversion),
            ("G", "T", Transversion),
            ("AAA", "AGA", Transition),
            ("ACA", "AAA", Transversion),
            ("AA", "GT", Other),
            ("A", "A", Other),
            ("A", "AT", Insertion),
            ("AC", "ATTC", Insertion),
            ("AT", "A", Deletion),
            ("ATTC", "AC", Deletion),
            ("A", "*", Star),
            ("A", "<DEL>", Other),
            ("A", "A.", Other),
            ("A", "]chr1:100]A", Other),
            ("AC", "GTT", Other),
            ("a", "g", Other),
            ("A", "N", Transversion),
            ("N", "A", Transversion),
            ("", "A", Other),
            ("A", "", Other),
        ];
        for &(r, a, expected) in cases {
            assert_eq!(AlleleBucket::classify(r, a), expected, "{r}/{a}");
        }
    }

    #[test]
    fn index_is_the_declaration_order() {
        for (i, bucket) in AlleleBucket::ALL.iter().enumerate() {
            assert_eq!(bucket.index(), i);
        }
    }
}
