//! The ALT-allele counts a term accepts.

use std::fmt;

/// Non-empty subset of {0, 1, 2}, one bit per ALT-allele count. The spec
/// refuses the full set, so a term built from it always constrains.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
pub(crate) struct CallSet(u8);

impl CallSet {
    /// `None` when `calls` is empty or holds a count above 2.
    pub(crate) fn from_calls(calls: impl IntoIterator<Item = u8>) -> Option<Self> {
        let mut bits = 0u8;
        for call in calls {
            if call > 2 {
                return None;
            }
            bits |= 1 << call;
        }
        (bits != 0).then_some(Self(bits))
    }

    pub(crate) fn is_full(self) -> bool {
        self.0 == 0b111
    }

    pub(crate) fn contains(self, call: u8) -> bool {
        call <= 2 && self.0 & (1 << call) != 0
    }

    /// `None` when the two sets are disjoint.
    pub(crate) fn intersect(self, other: Self) -> Option<Self> {
        let bits = self.0 & other.0;
        (bits != 0).then_some(Self(bits))
    }

    pub(crate) fn is_subset_of(self, other: Self) -> bool {
        self.0 & !other.0 == 0
    }

    /// The same set read against the swapped REF/ALT orientation: k -> 2 - k.
    pub(crate) fn mirrored(self) -> Self {
        let zero = self.0 & 0b001;
        let one = self.0 & 0b010;
        let two = self.0 & 0b100;
        Self((zero << 2) | one | (two >> 2))
    }

    fn calls(self) -> impl Iterator<Item = u8> {
        (0..=2).filter(move |&call| self.contains(call))
    }
}

impl fmt::Display for CallSet {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        let calls: Vec<String> = self.calls().map(|c| c.to_string()).collect();
        match calls.as_slice() {
            [one] => f.write_str(one),
            many => write!(f, "[{}]", many.join(", ")),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    fn set(calls: &[u8]) -> CallSet {
        CallSet::from_calls(calls.iter().copied()).unwrap()
    }

    #[test]
    fn rejects_empty_and_out_of_range() {
        assert_eq!(CallSet::from_calls([]), None);
        assert_eq!(CallSet::from_calls([1, 3]), None);
    }

    #[test]
    fn mirrors_zero_and_two_and_keeps_one() {
        assert_eq!(set(&[0]).mirrored(), set(&[2]));
        assert_eq!(set(&[1]).mirrored(), set(&[1]));
        assert_eq!(set(&[0, 1]).mirrored(), set(&[1, 2]));
    }

    #[test]
    fn set_algebra() {
        assert_eq!(set(&[1]).intersect(set(&[2])), None);
        assert_eq!(set(&[1, 2]).intersect(set(&[0, 1])), Some(set(&[1])));
        assert!(set(&[1]).is_subset_of(set(&[1, 2])));
        assert!(!set(&[0, 1]).is_subset_of(set(&[1, 2])));
    }

    #[test]
    fn displays_like_the_spec() {
        assert_eq!(set(&[1]).to_string(), "1");
        assert_eq!(set(&[1, 2]).to_string(), "[1, 2]");
    }
}
