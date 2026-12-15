//! Digest-to-slot index for builds without slot advice.
//!
//! Open addressing on the first digest limb: its low bits pick the bucket,
//! and a bucket holds the limb's high 32 bits beside `slot + 1`, so a probe is
//! one load and one compare. The witness is prover-chosen, so its digests can
//! be ground to share low bits. Probing therefore stops after [`WINDOW`]
//! buckets, and an entry whose window is full goes to a sorted overflow list:
//! a lookup costs at most [`WINDOW`] probes and one binary search.

use super::words_eq;
use alloc::vec::Vec;

const WINDOW: usize = 8;
const TAG: u64 = !0 << 32;
const HINT: u64 = !TAG;

#[derive(Debug, Clone)]
pub(super) struct DigestIndex {
    buckets: Vec<u64>,
    overflow: Vec<(u64, u32)>,
}

impl DigestIndex {
    /// Index `digests` by position. A digest that occurs twice resolves to
    /// its last slot.
    pub(super) fn new(digests: &[[u64; 4]]) -> Self {
        let mut buckets = alloc::vec![0u64; (2 * digests.len()).next_power_of_two().max(WINDOW)];
        let mut overflow = Vec::new();
        'insert: for (slot, digest) in (0u32..).zip(digests) {
            let entry = (digest[0] & TAG) | (u64::from(slot) + 1);
            for bucket in Self::window(buckets.len(), digest[0]) {
                let held = buckets[bucket];
                if held == 0 || Self::holds(held, digest, digests) {
                    buckets[bucket] = entry;
                    continue 'insert;
                }
            }
            overflow.push((digest[0], slot));
        }
        overflow.sort_unstable();
        Self { buckets, overflow }
    }

    /// `slot + 1` of `want` in `digests` (the slice the index was built
    /// from), or 0 when it is absent.
    #[inline]
    pub(super) fn hint(&self, want: &[u64; 4], digests: &[[u64; 4]]) -> u64 {
        for bucket in Self::window(self.buckets.len(), want[0]) {
            let held = self.buckets[bucket];
            if held == 0 {
                return 0;
            }
            if Self::holds(held, want, digests) {
                return held & HINT;
            }
        }
        self.overflow_hint(want, digests)
    }

    #[cold]
    #[inline(never)]
    fn overflow_hint(&self, want: &[u64; 4], digests: &[[u64; 4]]) -> u64 {
        let start = self.overflow.partition_point(|&(key, _)| key < want[0]);
        let mut hint = 0;
        for &(key, slot) in &self.overflow[start..] {
            if key != want[0] {
                break;
            }
            if words_eq(&digests[slot as usize], want) {
                hint = u64::from(slot) + 1;
            }
        }
        hint
    }

    #[inline(always)]
    fn window(len: usize, limb: u64) -> impl Iterator<Item = usize> {
        #[expect(
            clippy::cast_possible_truncation,
            reason = "Only the low bits select a bucket."
        )]
        let start = limb as usize & (len - 1);
        (start..start + WINDOW).map(move |bucket| bucket & (len - 1))
    }

    #[inline(always)]
    fn holds(held: u64, want: &[u64; 4], digests: &[[u64; 4]]) -> bool {
        held & TAG == want[0] & TAG && words_eq(&digests[(held & HINT) as usize - 1], want)
    }
}

#[cfg(test)]
mod tests {
    use super::{DigestIndex, WINDOW};
    use alloc::vec::Vec;

    #[test]
    fn colliding_digests_overflow_and_still_resolve() {
        let mut digests: Vec<[u64; 4]> = (0..3 * WINDOW as u64)
            .map(|i| [i << 32 | 5 | !0 << 60, i, 0, 0])
            .collect();
        digests.push(digests[1]);
        digests.push(digests[2 * WINDOW]);
        let index = DigestIndex::new(&digests);
        assert!(!index.overflow.is_empty());
        for (slot, digest) in digests.iter().enumerate().take(3 * WINDOW) {
            let last = match slot {
                1 => 3 * WINDOW + 1,
                s if s == 2 * WINDOW => 3 * WINDOW + 2,
                s => s + 1,
            };
            assert_eq!(index.hint(digest, &digests), last as u64);
        }
        assert_eq!(index.hint(&[5, 0, 0, 1], &digests), 0);
        assert_eq!(index.hint(&[6, 0, 0, 0], &digests), 0);
    }
}
