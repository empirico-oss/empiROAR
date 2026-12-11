//! Bit-sliced per-sample counters for rows dense enough that visiting every
//! carrier costs more than touching every word.
//!
//! Each counter keeps `LEVELS` bit-planes interleaved per 64-sample word, so
//! adding a whole bitmap is a ripple-carry over `ceil(n / 64)` words. After
//! `CAPACITY` additions the planes are drained into the flat `u32`/`i32`
//! counters of the accumulator.

const LEVELS: usize = 8;
const CAPACITY: u32 = (1 << LEVELS) - 1;

#[derive(Debug, Clone)]
pub(crate) struct SlicedCounter {
    /// `word * LEVELS + level`.
    planes: Vec<u64>,
    words: usize,
    /// Bits of the last word that are real samples.
    tail_mask: u64,
    pending: u32,
}

impl SlicedCounter {
    pub(crate) const BYTES_PER_SAMPLE: usize = LEVELS / 8;

    pub(crate) fn new(n: usize) -> Self {
        let words = n.div_ceil(64);
        let tail = n % 64;
        Self {
            planes: vec![0; words * LEVELS],
            words,
            tail_mask: if tail == 0 {
                u64::MAX
            } else {
                (1u64 << tail) - 1
            },
            pending: 0,
        }
    }

    #[inline]
    pub(super) fn pending_full(&self) -> bool {
        self.pending == CAPACITY
    }

    /// Add one to every sample `< n` whose bit is set in `bits`; `drain` is
    /// called first when the planes are full.
    #[inline]
    pub(crate) fn add(&mut self, bits: &[u64], drain: impl FnMut(usize, u32)) {
        if self.pending_full() {
            self.drain(drain);
        }
        self.write_bits(bits);
    }

    /// Add one to every sample `< n` whose bit is set in `bits`.
    ///
    /// The caller drains first when [`pending_full`][Self::pending_full].
    #[inline]
    pub(super) fn add_drained(&mut self, bits: &[u64]) {
        debug_assert!(!self.pending_full());
        self.write_bits(bits);
    }

    #[inline]
    fn write_bits(&mut self, bits: &[u64]) {
        let last = self.words.saturating_sub(1);
        for (word, &x) in bits.iter().take(self.words).enumerate() {
            let planes = &mut self.planes[word * LEVELS..(word + 1) * LEVELS];
            let mut carry = if word == last { x & self.tail_mask } else { x };
            for plane in planes.iter_mut() {
                if carry == 0 {
                    break;
                }
                let next = *plane & carry;
                *plane ^= carry;
                carry = next;
            }
        }
        self.pending += 1;
    }

    /// Call `f(sample, count)` for every sample with a non-zero count, then
    /// clear the planes.
    pub(crate) fn drain(&mut self, mut f: impl FnMut(usize, u32)) {
        if self.pending == 0 {
            return;
        }
        for word in 0..self.words {
            let planes = &mut self.planes[word * LEVELS..(word + 1) * LEVELS];
            for (level, plane) in planes.iter_mut().enumerate() {
                let mut x = std::mem::take(plane);
                while x != 0 {
                    let bit = x.trailing_zeros() as usize;
                    f(word * 64 + bit, 1 << level);
                    x &= x - 1;
                }
            }
        }
        self.pending = 0;
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn counts_survive_many_drains() {
        let n = 130;
        let mut counter = SlicedCounter::new(n);
        let mut totals = vec![0u32; n];
        let mut expected = vec![0u32; n];
        let words = n.div_ceil(64);
        for round in 0..1000u32 {
            let mut bits = vec![0u64; words];
            for sample in 0..n {
                if (sample as u32 * 7 + round).is_multiple_of(3) {
                    bits[sample / 64] |= 1 << (sample % 64);
                    expected[sample] += 1;
                }
            }
            counter.add(&bits, |s, c| totals[s] += c);
        }
        counter.drain(|s, c| totals[s] += c);
        assert_eq!(totals, expected);
    }

    #[test]
    fn bits_beyond_the_counter_are_ignored() {
        let mut counter = SlicedCounter::new(64);
        counter.add(&[1, u64::MAX], |_, _| unreachable!());
        let mut seen = Vec::new();
        counter.drain(|s, c| seen.push((s, c)));
        assert_eq!(seen, vec![(0, 1)]);

        let mut partial = SlicedCounter::new(3);
        partial.add(&[0b1101], |_, _| unreachable!());
        let mut seen = Vec::new();
        partial.drain(|s, c| seen.push((s, c)));
        assert_eq!(seen, vec![(0, 1), (2, 1)]);
    }
}
