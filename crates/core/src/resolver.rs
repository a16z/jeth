//! Lazy witness authentication and slot-indexed trie traversal.
//!
//! When the JEF container carries a pre-indexed child-slot table
//! (`FLAG_TRIE_INDEX`), slot lookups index directly into that table without
//! hashing unvisited nodes or building a digest map. Legacy containers fall
//! back to [`DigestIndex`] (or the untrusted advice tape on Jolt). In both
//! modes every visited slot is Keccak-verified against the authenticated parent
//! digest and parsed once; plain branch nodes and leaves live inline in
//! `node_info: Vec<u64>` with no per-node heap struct.

#![expect(
    clippy::inline_always,
    reason = "Guest digest and slot-cache lookups avoid call overhead."
)]

use crate::advice::{advice_assert_eq, advice_u64};
use crate::container::{
    self, popcnt16, popcnt16_sparse, TrieIndex, META_KIND_BRANCH, META_KIND_SHIFT,
};
use crate::keccak_memo::AlignedB256;
use crate::walk::{
    self, InlineStep, ParsedBranch, ParsedEntry, ParsedExt, TAG_EMPTY, TAG_INLINE_FLAG,
    TAG_SLOT_BASE, TAG_UNVERIFIED_DIGEST,
};
use alloc::vec::Vec;
use alloy_primitives::{keccak256, Bytes, B256, U256};
use alloy_trie::EMPTY_ROOT_HASH;
use core::ops::Range;
use tries::StatelessTrieError;

pub(crate) mod post_root;

#[cfg(any(
    feature = "portable",
    not(feature = "advice-tape"),
    feature = "compute_advice",
    not(target_arch = "riscv64")
))]
mod index;
#[cfg(any(
    feature = "portable",
    not(feature = "advice-tape"),
    feature = "compute_advice",
    not(target_arch = "riscv64")
))]
use index::DigestIndex;

pub(crate) const KIND_SHIFT: u32 = 62;
pub(crate) const KIND_PLAIN_BRANCH: u64 = 1;
pub(crate) const KIND_LEAF: u64 = 2;
pub(crate) const KIND_SLOW: u64 = 3;
pub(crate) const SLOW_INLINE_BRANCH_BIT: u64 = 1u64 << 61;
pub(crate) const PLAIN_OFF3_BIT: u64 = 1u64 << 61;
pub(crate) const HASH_VALID_BIT: u64 = 1u64 << 60;
pub(crate) const PLAIN_EDGE_EXACT_BIT: u64 = 1u64 << 59;
pub(crate) const PLAIN_SINGLE_CHILD_BIT: u64 = 1u64 << 58;
pub(crate) const PLAIN_CACHED_INDEX_MASK: u64 = (1u64 << 26) - 1;

#[inline(always)]
fn is_branch_info(info: u64) -> bool {
    let kind = info >> KIND_SHIFT;
    kind == KIND_PLAIN_BRANCH || (kind == KIND_SLOW && (info & SLOW_INLINE_BRANCH_BIT) != 0)
}

#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum AccountRoot {
    Empty,
    Unresolved(B256),
    Resolved(usize),
}

/// Word-wise equality: derived `[u64; N] == [u64; N]` lowers to `memcmp` on
/// riscv64imac, whereas XOR-folding stays in registers.
#[inline(always)]
pub(crate) fn words_eq<const N: usize>(a: &[u64; N], b: &[u64; N]) -> bool {
    let mut diff = 0;
    for i in 0..N {
        diff |= a[i] ^ b[i];
    }
    diff == 0
}

#[inline(always)]
fn assert_digest_eq(have: &[u64; 4], expected: &[u64; 4]) {
    let diff = (have[0] ^ expected[0])
        | (have[1] ^ expected[1])
        | (have[2] ^ expected[2])
        | (have[3] ^ expected[3]);
    advice_assert_eq!(diff, 0);
}

#[inline(always)]
pub(crate) fn b256_from_le_words(words: [u64; 4]) -> B256 {
    let mut bytes = [0u8; 32];
    bytes[0..8].copy_from_slice(&words[0].to_le_bytes());
    bytes[8..16].copy_from_slice(&words[1].to_le_bytes());
    bytes[16..24].copy_from_slice(&words[2].to_le_bytes());
    bytes[24..32].copy_from_slice(&words[3].to_le_bytes());
    B256::new(bytes)
}

/// Keccak-256 returning 4 little-endian words via an 8-aligned stack slot so
/// extracting limbs is 4 aligned loads instead of an unaligned gather.
#[inline(always)]
pub(crate) fn keccak256_words(bytes: &[u8]) -> [u64; 4] {
    AlignedB256(keccak256(bytes)).words()
}

const fn le_words_const(bytes: [u8; 32]) -> [u64; 4] {
    let mut words = [0u64; 4];
    let mut i = 0;
    while i < 4 {
        let mut chunk = [0u8; 8];
        let mut j = 0;
        while j < 8 {
            chunk[j] = bytes[8 * i + j];
            j += 1;
        }
        words[i] = u64::from_le_bytes(chunk);
        i += 1;
    }
    words
}

pub(crate) const EMPTY_ROOT_WORDS: [u64; 4] = le_words_const(EMPTY_ROOT_HASH.0);

#[inline(always)]
pub(crate) fn plain_branch_payload_off(info: u64) -> usize {
    2 + (((info >> 61) & 1) as usize)
}

#[inline(always)]
pub(crate) fn plain_branch_present_mask(info: u64) -> u16 {
    ((info >> 16) & 0xffff) as u16
}

#[inline(always)]
pub(crate) fn plain_branch_child_off(info: u64, nib: usize) -> usize {
    let present_mask = plain_branch_present_mask(info);
    if present_mask == 0xffff {
        return 3 + nib + (nib << 5);
    }
    let payload_off = plain_branch_payload_off(info);
    let rank = popcnt16(present_mask & ((1u16 << nib) - 1));
    payload_off + nib + (rank << 5)
}

#[inline(always)]
fn encode_leaf_info(path_off: u8, path_len: u8, val_off: u16) -> u64 {
    (KIND_LEAF << KIND_SHIFT)
        | HASH_VALID_BIT
        | (u64::from(path_off) << 24)
        | (u64::from(path_len) << 16)
        | u64::from(val_off)
}

#[derive(Debug, Clone)]
enum SlotLookup {
    PreIndexed(TrieIndex),
    Legacy {
        #[cfg(any(
            feature = "portable",
            not(feature = "advice-tape"),
            feature = "compute_advice",
            not(target_arch = "riscv64")
        ))]
        index: DigestIndex,
    },
}

/// Mutable authentication and parsed-node state, separated from `witness` so
/// walks and post-root computation can borrow witness slices immutably while
/// mutating cached descriptors.
#[derive(Debug, Clone)]
pub(crate) struct ResolverState {
    verified: Vec<[u64; 4]>,
    /// Per-slot descriptor (`0` = unhashed & unparsed; bit 60 = `HASH_VALID_BIT`):
    /// - `KIND_PLAIN_BRANCH`: bit 61 = `payload_off - 2`,
    ///   bit 59 = `PLAIN_EDGE_EXACT_BIT` (`bits 32..58` hold `edge_offset`),
    ///   bit 58 = `PLAIN_SINGLE_CHILD_BIT` (`bits 32..58` hold the sole `child_slot`),
    ///   bits 16..32 = `present_mask`, bits 0..16 = `verified_mask` (pre-indexed mode only)
    /// - `KIND_LEAF`: bits 24..30 = `path_off`, bits 16..24 = `path_len`, bits 0..16 = `val_off`
    /// - `KIND_SLOW`: bit 61 = `0` (`exts[idx]`) or `1` (`inline_branches[idx]`), bits 0..32 = `idx`
    pub(crate) node_info: Vec<u64>,
    pub(crate) inline_branches: Vec<ParsedBranch>,
    pub(crate) exts: Vec<ParsedExt>,
    /// Hashed child digests of authenticated extensions whose child slot was
    /// unresolved when the extension was parsed. Any witness node subsequently
    /// parsed as a non-branch (or `< 32`-byte node) with a matching digest is rejected.
    unresolved_ext_children: Vec<[u64; 4]>,
    lookup: SlotLookup,
    /// Preserves the exact `alloy_rlp::Error` across raw `u64`-returning auth
    /// calls so the hot path returns `node_info` in a single register.
    last_err: Option<alloy_rlp::Error>,
}

impl ResolverState {
    #[cold]
    #[inline(never)]
    fn take_last_err(&mut self) -> alloy_rlp::Error {
        self.last_err
            .take()
            .unwrap_or(alloy_rlp::Error::UnexpectedLength)
    }

    #[inline(always)]
    pub(crate) fn verified_digest(&self, slot: usize) -> [u64; 4] {
        assert!(
            (self.node_info[slot] & HASH_VALID_BIT) != 0,
            "verified digest requested before check"
        );
        self.verified[slot]
    }

    #[inline(never)]
    pub(crate) fn preindexed_branch_child_verified_non_single(
        &self,
        parent_slot: usize,
        info: u64,
        nib: usize,
    ) -> usize {
        let SlotLookup::PreIndexed(idx) = &self.lookup else {
            unreachable!("verified_mask bit is only set in pre-indexed mode");
        };
        if (info & PLAIN_EDGE_EXACT_BIT) != 0 {
            let offset = ((info >> 32) & PLAIN_CACHED_INDEX_MASK) as usize;
            let present_mask = plain_branch_present_mask(info);
            let rank = if present_mask == 0xffff {
                nib
            } else {
                popcnt16(present_mask & ((1u16 << nib) - 1))
            };
            return (idx.edges[offset + rank] - 1) as usize;
        }
        idx.branch_child_verified(parent_slot, nib)
    }

    #[inline(always)]
    pub(crate) fn preindexed_branch_child_verified_info(
        &self,
        parent_slot: usize,
        info: u64,
        nib: usize,
    ) -> usize {
        if (info & PLAIN_EDGE_EXACT_BIT) != 0 {
            let SlotLookup::PreIndexed(idx) = &self.lookup else {
                unreachable!("verified_mask bit is only set in pre-indexed mode");
            };
            let offset = ((info >> 32) & PLAIN_CACHED_INDEX_MASK) as usize;
            let present_mask = plain_branch_present_mask(info);
            let rank = if present_mask == 0xffff {
                nib
            } else {
                popcnt16(present_mask & ((1u16 << nib) - 1))
            };
            return (idx.edges[offset + rank] - 1) as usize;
        }
        if (info & PLAIN_SINGLE_CHILD_BIT) != 0 {
            return ((info >> 32) & PLAIN_CACHED_INDEX_MASK) as usize;
        }
        match &self.lookup {
            SlotLookup::PreIndexed(idx) => idx.branch_child_verified(parent_slot, nib),
            SlotLookup::Legacy { .. } => {
                unreachable!("verified_mask bit is only set in pre-indexed mode")
            }
        }
    }

    #[inline(always)]
    fn digest_of(&mut self, witness: &[Bytes], slot: usize) -> [u64; 4] {
        let info = self.node_info[slot];
        if (info & HASH_VALID_BIT) != 0 {
            self.verified[slot]
        } else {
            let words = keccak256_words(&witness[slot]);
            self.verified[slot] = words;
            self.node_info[slot] = info | HASH_VALID_BIT;
            words
        }
    }

    #[cfg(any(
        feature = "portable",
        not(feature = "advice-tape"),
        feature = "compute_advice",
        not(target_arch = "riscv64")
    ))]
    #[inline]
    fn legacy_hint(&self, digest: [u64; 4]) -> u64 {
        match &self.lookup {
            SlotLookup::Legacy { index } => index.hint(&digest, &self.verified),
            SlotLookup::PreIndexed(_) => unreachable!("legacy_hint called on pre-indexed lookup"),
        }
    }

    #[cold]
    #[inline(never)]
    fn reject_if_unresolved_ext_child(&self, slot: usize) -> alloy_rlp::Result<()> {
        let have = self.verified[slot];
        if self
            .unresolved_ext_children
            .iter()
            .any(|d| words_eq(d, &have))
        {
            return Err(alloy_rlp::Error::Custom(
                "extension node with invalid child",
            ));
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn record_unresolved_ext_child(
        &mut self,
        witness: &[Bytes],
        digest: [u64; 4],
    ) -> alloy_rlp::Result<()> {
        for (s, &info) in self.node_info.iter().enumerate() {
            if (info >> KIND_SHIFT) == 0 {
                continue;
            }
            if words_eq(&self.verified[s], &digest) {
                if !is_branch_info(info) || witness[s].len() < 32 {
                    return Err(alloy_rlp::Error::Custom(
                        "extension node with invalid child",
                    ));
                }
                return Ok(());
            }
        }
        if !self
            .unresolved_ext_children
            .iter()
            .any(|d| words_eq(d, &digest))
        {
            self.unresolved_ext_children.push(digest);
        }
        Ok(())
    }

    #[cold]
    #[inline(never)]
    fn validate_ext_child_digest(
        &mut self,
        witness: &[Bytes],
        slot: usize,
        e_idx: usize,
        digest: [u64; 4],
    ) -> alloy_rlp::Result<()> {
        let hint = match &self.lookup {
            SlotLookup::PreIndexed(idx) => u64::from(idx.ext_child(slot)),
            SlotLookup::Legacy { .. } => advice_u64!(self.legacy_hint(digest)),
        };
        if hint == 0 {
            return self.record_unresolved_ext_child(witness, digest);
        }
        let child_slot = (hint - 1) as usize;
        let inserted = !self
            .unresolved_ext_children
            .iter()
            .any(|d| words_eq(d, &digest));
        if inserted {
            self.unresolved_ext_children.push(digest);
        }
        let auth = self.authenticate_child_words(witness, child_slot, &digest);
        if inserted {
            if let Some(pos) = self
                .unresolved_ext_children
                .iter()
                .position(|d| words_eq(d, &digest))
            {
                self.unresolved_ext_children.swap_remove(pos);
            }
        }
        let child_info = auth?;
        if !is_branch_info(child_info) {
            return Err(alloy_rlp::Error::Custom(
                "extension node with invalid child",
            ));
        }
        self.exts[e_idx].child_tag = TAG_SLOT_BASE + child_slot as u32;
        Ok(())
    }

    #[inline(always)]
    fn parse_and_store_info_raw(&mut self, witness: &[Bytes], slot: usize, entry: &[u8]) -> u64 {
        let info = walk::parse_plain_branch_info(entry);
        if info != 0 {
            self.node_info[slot] = info;
            return info;
        }
        let info = walk::parse_leaf_info(entry);
        if info != 0 {
            if !self.unresolved_ext_children.is_empty() {
                if let Err(err) = self.reject_if_unresolved_ext_child(slot) {
                    self.last_err = Some(err);
                    return 0;
                }
            }
            self.node_info[slot] = info;
            return info;
        }
        self.parse_slow_and_store_raw(witness, slot)
    }

    #[inline]
    fn parse_and_store_info(&mut self, witness: &[Bytes], slot: usize) -> alloy_rlp::Result<u64> {
        let info = self.parse_and_store_info_raw(witness, slot, &witness[slot]);
        if info == 0 {
            Err(self.take_last_err())
        } else {
            Ok(info)
        }
    }

    #[cold]
    #[inline(never)]
    fn parse_slow_and_store_raw(&mut self, witness: &[Bytes], slot: usize) -> u64 {
        match self.parse_slow_and_store(witness, slot) {
            Ok(info) => info,
            Err(err) => {
                self.last_err = Some(err);
                0
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn parse_slow_and_store(&mut self, witness: &[Bytes], slot: usize) -> alloy_rlp::Result<u64> {
        match walk::parse_entry_slow(&witness[slot])? {
            ParsedEntry::Leaf(leaf) => {
                if leaf.path_off >= 64 || leaf.path_len > 33 {
                    return Err(alloy_rlp::Error::UnexpectedLength);
                }
                if !self.unresolved_ext_children.is_empty() {
                    self.reject_if_unresolved_ext_child(slot)?;
                }
                let info = encode_leaf_info(leaf.path_off as u8, leaf.path_len as u8, leaf.val_off);
                self.node_info[slot] = info;
                Ok(info)
            }
            ParsedEntry::Extension(ext) => {
                if !self.unresolved_ext_children.is_empty() {
                    self.reject_if_unresolved_ext_child(slot)?;
                }
                let idx = u32::try_from(self.exts.len())
                    .map_err(|_| alloy_rlp::Error::Custom("too many extension nodes"))?;
                let child_tag = ext.child_tag;
                let child_off = ext.child_off as usize;
                self.exts.push(ext);
                let info = (KIND_SLOW << KIND_SHIFT) | HASH_VALID_BIT | u64::from(idx);
                self.node_info[slot] = info;
                if child_tag == TAG_UNVERIFIED_DIGEST {
                    let digest = walk::read_le_words_32(&witness[slot][child_off + 1..]);
                    if let Err(err) =
                        self.validate_ext_child_digest(witness, slot, idx as usize, digest)
                    {
                        self.node_info[slot] = HASH_VALID_BIT;
                        return Err(err);
                    }
                }
                Ok(info)
            }
            ParsedEntry::Branch(branch) => {
                if !self.unresolved_ext_children.is_empty() && witness[slot].len() < 32 {
                    self.reject_if_unresolved_ext_child(slot)?;
                }
                let idx = u32::try_from(self.inline_branches.len())
                    .map_err(|_| alloy_rlp::Error::Custom("too many inline branch nodes"))?;
                self.inline_branches.push(branch);
                let info = (KIND_SLOW << KIND_SHIFT)
                    | SLOW_INLINE_BRANCH_BIT
                    | HASH_VALID_BIT
                    | u64::from(idx);
                self.node_info[slot] = info;
                Ok(info)
            }
        }
    }

    #[inline(never)]
    fn authenticate_slot_words_raw(
        &mut self,
        witness: &[Bytes],
        slot: usize,
        expected: &[u64; 4],
    ) -> u64 {
        assert!(slot < witness.len(), "MPT: witness slot out of bounds");
        let info = self.node_info[slot];
        if info == 0 {
            let entry = &witness[slot];
            let have = keccak256_words(entry);
            assert_digest_eq(&have, expected);
            self.verified[slot] = have;
            return self.parse_and_store_info_raw(witness, slot, entry);
        }
        self.authenticate_slot_warm_raw(witness, slot, expected)
    }

    #[inline(always)]
    fn authenticate_child_words(
        &mut self,
        witness: &[Bytes],
        slot: usize,
        expected: &[u64; 4],
    ) -> alloy_rlp::Result<u64> {
        assert!(slot < witness.len(), "MPT: witness slot out of bounds");
        if witness[slot].len() < 32 {
            return Err(alloy_rlp::Error::UnexpectedLength);
        }
        let info = self.authenticate_slot_words_raw(witness, slot, expected);
        if info == 0 {
            Err(self.take_last_err())
        } else {
            Ok(info)
        }
    }

    #[cold]
    #[inline(never)]
    fn authenticate_slot_warm_raw(
        &mut self,
        witness: &[Bytes],
        slot: usize,
        expected: &[u64; 4],
    ) -> u64 {
        let info = self.node_info[slot];
        let have = self.verified[slot];
        assert_digest_eq(&have, expected);
        if (info >> KIND_SHIFT) != 0 {
            return info;
        }
        self.parse_and_store_info_raw(witness, slot, &witness[slot])
    }

    #[cold]
    #[inline(never)]
    fn resolve_legacy_child(
        &mut self,
        witness: &[Bytes],
        digest: &[u64; 4],
    ) -> alloy_rlp::Result<(usize, u64)> {
        let hint = advice_u64!(self.legacy_hint(*digest));
        assert!(hint != 0, "MPT: unresolved node access");
        let child_slot = (hint - 1) as usize;
        let child_info = self.authenticate_child_words(witness, child_slot, digest)?;
        Ok((child_slot, child_info))
    }

    /// Resolve and authenticate an unverified child edge of an authenticated
    /// plain branch in pre-indexed mode. Enforces `entry.len() >= 32` (Yellow
    /// Paper Appendix D) and returns `(child_slot, child_info)` in registers
    /// (`child_info == 0` with `self.last_err` populated on error).
    #[inline(never)]
    fn resolve_plain_child_preindexed_raw(
        &mut self,
        witness: &[Bytes],
        parent_slot: usize,
        info: u64,
        nib: usize,
    ) -> (usize, u64) {
        let present_mask = plain_branch_present_mask(info);
        let bit = 1u64 << nib;
        let (rlp_rank, off) = if present_mask == 0xffff {
            (nib, 3 + nib + (nib << 5))
        } else {
            let r = popcnt16(present_mask & ((1u16 << nib) - 1));
            (r, plain_branch_payload_off(info) + nib + (r << 5))
        };
        let SlotLookup::PreIndexed(idx) = &self.lookup else {
            unreachable!("checked PreIndexed in caller");
        };
        let (hint, extra_bits) = if (info & PLAIN_EDGE_EXACT_BIT) == 0 {
            let meta = idx.node_meta[parent_slot];
            assert!(
                (meta >> META_KIND_SHIFT) == META_KIND_BRANCH,
                "MPT: unresolved node access"
            );
            let meta_mask = meta & 0xffff;
            assert!((meta_mask & bit) != 0, "MPT: unresolved node access");
            let offset = ((meta >> 16) & 0xffff_ffff) as usize;
            if meta_mask == bit {
                let h = idx.edges[offset];
                let c = h.wrapping_sub(1) as usize;
                let extra = if h != 0 && c <= PLAIN_CACHED_INDEX_MASK as usize {
                    PLAIN_SINGLE_CHILD_BIT | ((c as u64) << 32)
                } else {
                    0
                };
                (h, extra)
            } else if meta_mask == u64::from(present_mask) {
                let extra = if offset <= PLAIN_CACHED_INDEX_MASK as usize {
                    PLAIN_EDGE_EXACT_BIT | ((offset as u64) << 32)
                } else {
                    0
                };
                (idx.edges[offset + rlp_rank], extra)
            } else {
                let rank = popcnt16_sparse((meta_mask as u16) & ((1u16 << nib) - 1));
                (idx.edges[offset + rank], 0)
            }
        } else {
            let offset = ((info >> 32) & PLAIN_CACHED_INDEX_MASK) as usize;
            (idx.edges[offset + rlp_rank], 0u64)
        };
        assert!(hint != 0, "MPT: unresolved node access");
        let c = (hint - 1) as usize;
        assert!(c < witness.len(), "MPT: witness slot out of bounds");
        let entry = &witness[c];
        if entry.len() < 32 {
            self.last_err = Some(alloy_rlp::Error::UnexpectedLength);
            return (0, 0);
        }
        let Some(expected) = witness[parent_slot]
            .get(off + 1..off + 33)
            .and_then(<[u8]>::first_chunk::<32>)
        else {
            unreachable!("authenticated plain branch child digest in bounds");
        };
        let updated_parent_info = info | bit | extra_bits;
        let child_info = self.node_info[c];
        let ci = if child_info == 0 {
            let have = keccak256_words(entry);
            let want = walk::read_le_words_32_array(expected);
            assert_digest_eq(&have, &want);
            self.verified[c] = have;
            self.parse_and_store_info_raw(witness, c, entry)
        } else {
            let want = walk::read_le_words_32_array(expected);
            self.authenticate_slot_warm_raw(witness, c, &want)
        };
        if ci == 0 {
            return (0, 0);
        }
        self.node_info[parent_slot] = updated_parent_info;
        (c, ci)
    }

    #[cold]
    #[inline(never)]
    pub(crate) fn resolve_plain_branch_child(
        &mut self,
        witness: &[Bytes],
        parent_slot: usize,
        info: u64,
        nib: usize,
    ) -> alloy_rlp::Result<usize> {
        if matches!(self.lookup, SlotLookup::PreIndexed(_)) {
            let (c, ci) = self.resolve_plain_child_preindexed_raw(witness, parent_slot, info, nib);
            if ci == 0 {
                return Err(self.take_last_err());
            }
            return Ok(c);
        }
        let off = plain_branch_child_off(info, nib);
        let digest = walk::read_le_words_32(&witness[parent_slot][off + 1..]);
        let (c, _) = self.resolve_legacy_child(witness, &digest)?;
        Ok(c)
    }

    #[inline]
    pub(crate) fn resolve_branch_child(
        &mut self,
        witness: &[Bytes],
        parent_slot: usize,
        nib: usize,
        digest: [u64; 4],
    ) -> alloy_rlp::Result<(usize, bool)> {
        let (hint, is_preindexed) = match &self.lookup {
            SlotLookup::PreIndexed(idx) => (u64::from(idx.branch_child(parent_slot, nib)), true),
            SlotLookup::Legacy { .. } => (advice_u64!(self.legacy_hint(digest)), false),
        };
        assert!(hint != 0, "MPT: unresolved node access");
        let child_slot = (hint - 1) as usize;
        self.authenticate_child_words(witness, child_slot, &digest)?;
        Ok((child_slot, is_preindexed))
    }

    #[inline]
    pub(crate) fn resolve_ext_child(
        &mut self,
        witness: &[Bytes],
        parent_slot: usize,
        digest: [u64; 4],
    ) -> alloy_rlp::Result<usize> {
        let hint = match &self.lookup {
            SlotLookup::PreIndexed(idx) => u64::from(idx.ext_child(parent_slot)),
            SlotLookup::Legacy { .. } => advice_u64!(self.legacy_hint(digest)),
        };
        assert!(hint != 0, "MPT: unresolved node access");
        let child_slot = (hint - 1) as usize;
        let child_info = self.authenticate_child_words(witness, child_slot, &digest)?;
        if !is_branch_info(child_info) {
            return Err(alloy_rlp::Error::Custom(
                "extension node with invalid child",
            ));
        }
        Ok(child_slot)
    }

    #[inline]
    pub(crate) fn resolve_storage_root(
        &mut self,
        witness: &[Bytes],
        hint_slot: u32,
        digest: [u64; 4],
    ) -> alloy_rlp::Result<usize> {
        let hint = match &self.lookup {
            SlotLookup::PreIndexed(_) => u64::from(hint_slot),
            SlotLookup::Legacy { .. } => advice_u64!(self.legacy_hint(digest)),
        };
        assert!(hint != 0, "MPT: unresolved node access");
        let child_slot = (hint - 1) as usize;
        let info = self.authenticate_slot_words_raw(witness, child_slot, &digest);
        if info == 0 {
            return Err(self.take_last_err());
        }
        Ok(child_slot)
    }
}

enum SlowStep {
    Continue(usize, u64, usize),
    Done(Option<(usize, Range<usize>)>),
}

#[derive(Debug, Clone)]
pub struct WitnessResolver {
    witness: Vec<Bytes>,
    state: ResolverState,
}

impl WitnessResolver {
    /// `trusted_digests`: pre-computed witness-node keccaks delivered as Jolt
    /// trusted advice. Seeds the digest memo up front; otherwise every visited
    /// node is hashed on first authentication.
    pub fn new(witness_state: &[Bytes], trusted_digests: Option<&[[u8; 32]]>) -> Self {
        let n = witness_state.len();
        let (mut verified, mut node_info, all_init) = match trusted_digests {
            Some(digests) => {
                assert_eq!(digests.len(), n, "trusted digest count");
                let mut words = Vec::with_capacity(n);
                for d in digests {
                    words.push(walk::read_le_words_32_array(d));
                }
                (words, alloc::vec![HASH_VALID_BIT; n], true)
            }
            None => (alloc::vec![[0u64; 4]; n], alloc::vec![0u64; n], n == 0),
        };

        let trie_index =
            container::take_trie_index(witness_state).filter(|idx| idx.node_count() == n);
        let lookup = match trie_index {
            Some(idx) => SlotLookup::PreIndexed(idx),
            None => {
                Self::build_legacy_lookup(witness_state, &mut verified, &mut node_info, all_init)
            }
        };

        Self {
            witness: witness_state.to_vec(),
            state: ResolverState {
                verified,
                node_info,
                inline_branches: Vec::new(),
                exts: Vec::new(),
                unresolved_ext_children: Vec::new(),
                lookup,
                last_err: None,
            },
        }
    }

    fn build_legacy_lookup(
        witness_state: &[Bytes],
        verified: &mut [[u64; 4]],
        node_info: &mut [u64],
        all_init: bool,
    ) -> SlotLookup {
        #[cfg(any(
            feature = "portable",
            not(feature = "advice-tape"),
            feature = "compute_advice",
            not(target_arch = "riscv64")
        ))]
        {
            if !all_init {
                for ((slot, info), rlp) in verified
                    .iter_mut()
                    .zip(node_info.iter_mut())
                    .zip(witness_state)
                {
                    *slot = keccak256_words(rlp);
                    *info |= HASH_VALID_BIT;
                }
            }
            SlotLookup::Legacy {
                index: DigestIndex::new(verified),
            }
        }
        #[cfg(not(any(
            feature = "portable",
            not(feature = "advice-tape"),
            feature = "compute_advice",
            not(target_arch = "riscv64")
        )))]
        {
            let _ = (witness_state, verified, node_info, all_init);
            SlotLookup::Legacy {}
        }
    }

    #[cfg(test)]
    pub(crate) fn new_with_index(witness_state: &[Bytes], index: container::TrieIndex) -> Self {
        let n = witness_state.len();
        assert_eq!(index.node_count(), n);
        Self {
            witness: witness_state.to_vec(),
            state: ResolverState {
                verified: alloc::vec![[0u64; 4]; n],
                node_info: alloc::vec![0u64; n],
                inline_branches: Vec::new(),
                exts: Vec::new(),
                unresolved_ext_children: Vec::new(),
                lookup: SlotLookup::PreIndexed(index),
                last_err: None,
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn touched_witness_nodes(&self) -> Vec<Bytes> {
        self.witness
            .iter()
            .enumerate()
            .filter(|&(i, _)| (self.state.node_info[i] >> KIND_SHIFT) != 0)
            .map(|(_, b)| b.clone())
            .collect()
    }

    #[inline(always)]
    pub(crate) fn entry(&self, slot: usize) -> &[u8] {
        &self.witness[slot]
    }

    #[inline(always)]
    pub(crate) fn leaf_storage_root_hint(&self, leaf_slot: usize) -> u32 {
        match &self.state.lookup {
            SlotLookup::PreIndexed(idx) => idx.leaf_storage_root(leaf_slot),
            SlotLookup::Legacy { .. } => 0,
        }
    }

    pub(crate) fn authenticate_account_root(
        &mut self,
        pre_state_root: B256,
    ) -> Result<AccountRoot, StatelessTrieError> {
        let root_words = walk::read_le_words_32_array(&pre_state_root.0);
        if words_eq(&root_words, &EMPTY_ROOT_WORDS) {
            if matches!(
                self.state.lookup,
                SlotLookup::PreIndexed(ref idx) if idx.account_root_slot != 0
            ) {
                return Err(StatelessTrieError::WitnessRevealFailed { pre_state_root });
            }
            return Ok(AccountRoot::Empty);
        }
        let hint = match &self.state.lookup {
            SlotLookup::PreIndexed(idx) => u64::from(idx.account_root_slot),
            SlotLookup::Legacy { .. } => advice_u64!(self.state.legacy_hint(root_words)),
        };
        if hint == 0 {
            return Ok(AccountRoot::Unresolved(pre_state_root));
        }
        let slot = (hint - 1) as usize;
        if slot >= self.witness.len() {
            return Err(StatelessTrieError::WitnessRevealFailed { pre_state_root });
        }
        let have = self.state.digest_of(&self.witness, slot);
        if !words_eq(&have, &root_words) {
            return Err(StatelessTrieError::WitnessRevealFailed { pre_state_root });
        }
        if (self.state.node_info[slot] >> KIND_SHIFT) == 0 {
            self.state
                .parse_and_store_info(&self.witness, slot)
                .map_err(|_| StatelessTrieError::WitnessRevealFailed { pre_state_root })?;
        }
        Ok(AccountRoot::Resolved(slot))
    }

    #[inline]
    pub(crate) fn resolve_storage_root(
        &mut self,
        hint_slot: u32,
        digest: [u64; 4],
    ) -> alloy_rlp::Result<usize> {
        self.state
            .resolve_storage_root(&self.witness, hint_slot, digest)
    }

    /// Walk an authenticated trie rooted at `start_slot` for `key`.
    /// Returns `(witness_slot, value_range)` on a hit, `Ok(None)` on
    /// authenticated absence.
    #[inline(always)]
    pub(crate) fn walk_from_slot(
        &mut self,
        start_slot: usize,
        key: &B256,
    ) -> alloy_rlp::Result<Option<(usize, Range<usize>)>> {
        self.walk_from_slot_at(start_slot, key, 0)
    }

    #[cold]
    #[inline(never)]
    fn walk_inline_from_span(
        &self,
        parent_slot: usize,
        off: usize,
        len: usize,
        key: &B256,
        mut depth: usize,
    ) -> alloy_rlp::Result<Option<(usize, Range<usize>)>> {
        match walk::walk_inline(&self.witness[parent_slot][off..off + len], key, &mut depth)? {
            InlineStep::Absent => Ok(None),
            InlineStep::Value(rel) => Ok(Some((parent_slot, (off + rel.start)..(off + rel.end)))),
        }
    }

    #[cold]
    #[inline(never)]
    fn walk_slow_step(
        &mut self,
        slot: usize,
        info: u64,
        key: &B256,
        mut depth: usize,
    ) -> alloy_rlp::Result<SlowStep> {
        let idx = (info & 0xffff_ffff) as usize;
        if (info & SLOW_INLINE_BRANCH_BIT) != 0 {
            if depth >= 64 {
                return Ok(SlowStep::Done(None));
            }
            let nib = walk::key_nibble(key, depth) as usize;
            depth += 1;
            let tag = self.state.inline_branches[idx].tags[nib];
            if tag == TAG_EMPTY {
                Ok(SlowStep::Done(None))
            } else if (TAG_SLOT_BASE..TAG_INLINE_FLAG).contains(&tag) {
                let next_slot = (tag - TAG_SLOT_BASE) as usize;
                let next_info = self.state.node_info[next_slot];
                Ok(SlowStep::Continue(next_slot, next_info, depth))
            } else if tag == TAG_UNVERIFIED_DIGEST {
                let off = self.state.inline_branches[idx].offsets[nib] as usize;
                let digest = walk::read_le_words_32(&self.witness[slot][off + 1..]);
                let (child_slot, _) =
                    self.state
                        .resolve_branch_child(&self.witness, slot, nib, digest)?;
                self.state.inline_branches[idx].tags[nib] = TAG_SLOT_BASE + child_slot as u32;
                let next_info = self.state.node_info[child_slot];
                Ok(SlowStep::Continue(child_slot, next_info, depth))
            } else {
                let off = self.state.inline_branches[idx].offsets[nib] as usize;
                let len = (tag & !TAG_INLINE_FLAG) as usize;
                Ok(SlowStep::Done(
                    self.walk_inline_from_span(slot, off, len, key, depth)?,
                ))
            }
        } else {
            let ext = self.state.exts[idx];
            let compact =
                &self.witness[slot][ext.path_off as usize..(ext.path_off + ext.path_len) as usize];
            let Some(matched) = walk::match_path(compact, key, depth, false) else {
                return Ok(SlowStep::Done(None));
            };
            depth += matched;
            let tag = ext.child_tag;
            if (TAG_SLOT_BASE..TAG_INLINE_FLAG).contains(&tag) {
                let next_slot = (tag - TAG_SLOT_BASE) as usize;
                let next_info = self.state.node_info[next_slot];
                Ok(SlowStep::Continue(next_slot, next_info, depth))
            } else if tag == TAG_UNVERIFIED_DIGEST {
                let off = ext.child_off as usize;
                let digest = walk::read_le_words_32(&self.witness[slot][off + 1..]);
                let child_slot = self.state.resolve_ext_child(&self.witness, slot, digest)?;
                self.state.exts[idx].child_tag = TAG_SLOT_BASE + child_slot as u32;
                let next_info = self.state.node_info[child_slot];
                Ok(SlowStep::Continue(child_slot, next_info, depth))
            } else {
                let off = ext.child_off as usize;
                let len = (tag & !TAG_INLINE_FLAG) as usize;
                Ok(SlowStep::Done(
                    self.walk_inline_from_span(slot, off, len, key, depth)?,
                ))
            }
        }
    }

    #[cold]
    #[inline(never)]
    fn walk_legacy_at(
        &mut self,
        start_slot: usize,
        key: &B256,
        mut depth: usize,
    ) -> alloy_rlp::Result<Option<(usize, Range<usize>)>> {
        let mut slot = start_slot;
        let mut info = self.state.node_info[slot];
        loop {
            let kind = info >> KIND_SHIFT;
            if kind == KIND_PLAIN_BRANCH {
                if depth >= 64 {
                    return Ok(None);
                }
                let nib = walk::key_nibble(key, depth) as usize;
                depth += 1;
                let bit = 1u64 << nib;
                let present_mask = plain_branch_present_mask(info);
                if (u64::from(present_mask) & bit) == 0 {
                    return Ok(None);
                }
                let off = plain_branch_child_off(info, nib);
                let digest = walk::read_le_words_32(&self.witness[slot][off + 1..]);
                let (child_slot, child_info) =
                    self.state.resolve_legacy_child(&self.witness, &digest)?;
                slot = child_slot;
                info = child_info;
            } else if kind == KIND_LEAF {
                let path_off = ((info >> 24) & 0x3f) as usize;
                let path_len = ((info >> 16) & 0xff) as usize;
                let val_off = (info & 0xffff) as usize;
                let entry = &self.witness[slot];
                if walk::match_leaf_path(&entry[path_off..path_off + path_len], key, depth) {
                    return Ok(Some((slot, val_off..entry.len())));
                }
                return Ok(None);
            } else if kind == KIND_SLOW {
                match self.walk_slow_step(slot, info, key, depth)? {
                    SlowStep::Continue(s, i, d) => {
                        slot = s;
                        info = i;
                        depth = d;
                    }
                    SlowStep::Done(res) => return Ok(res),
                }
            } else {
                unreachable!("walk_from_slot_at requires a verified slot");
            }
        }
    }

    fn walk_from_slot_at(
        &mut self,
        start_slot: usize,
        key: &B256,
        mut depth: usize,
    ) -> alloy_rlp::Result<Option<(usize, Range<usize>)>> {
        if !matches!(self.state.lookup, SlotLookup::PreIndexed(_)) {
            return self.walk_legacy_at(start_slot, key, depth);
        }
        let key_w0 = u64::from_le_bytes(key.0.as_chunks::<8>().0[0]);
        let mut slot = start_slot;
        let mut info = self.state.node_info[slot];
        loop {
            let kind = info >> KIND_SHIFT;
            if kind == KIND_PLAIN_BRANCH {
                let nib = if depth < 16 {
                    ((key_w0 >> ((depth ^ 1) << 2)) & 0xf) as usize
                } else {
                    if depth >= 64 {
                        return Ok(None);
                    }
                    walk::key_nibble(key, depth) as usize
                };
                depth += 1;
                let bit = 1u64 << nib;
                let present_mask = plain_branch_present_mask(info);
                if (u64::from(present_mask) & bit) == 0 {
                    return Ok(None);
                }
                if (info & bit) != 0 {
                    slot = self
                        .state
                        .preindexed_branch_child_verified_info(slot, info, nib);
                    info = self.state.node_info[slot];
                } else {
                    let (c, ci) = self.state.resolve_plain_child_preindexed_raw(
                        &self.witness,
                        slot,
                        info,
                        nib,
                    );
                    if ci == 0 {
                        return Err(self.state.take_last_err());
                    }
                    slot = c;
                    info = ci;
                }
            } else if kind == KIND_LEAF {
                let path_off = ((info >> 24) & 0x3f) as usize;
                let path_len = ((info >> 16) & 0xff) as usize;
                let val_off = (info & 0xffff) as usize;
                let entry = &self.witness[slot];
                if walk::match_leaf_path(&entry[path_off..path_off + path_len], key, depth) {
                    return Ok(Some((slot, val_off..entry.len())));
                }
                return Ok(None);
            } else if kind == KIND_SLOW {
                match self.walk_slow_step(slot, info, key, depth)? {
                    SlowStep::Continue(s, i, d) => {
                        slot = s;
                        info = i;
                        depth = d;
                    }
                    SlowStep::Done(res) => return Ok(res),
                }
            } else {
                unreachable!("walk_from_slot_at requires a verified slot");
            }
        }
    }

    pub(crate) fn walk_storage_from_slot(
        &mut self,
        root_slot: usize,
        key: &B256,
    ) -> alloy_rlp::Result<Option<U256>> {
        match self.walk_from_slot(root_slot, key)? {
            None => Ok(None),
            Some((slot, range)) => decode_u256_fast(&self.witness[slot][range]).map(Some),
        }
    }

    pub(crate) fn compute_post_root(
        &mut self,
        root_slot: Option<usize>,
        updates: &[post_root::Update],
        value_buf: &[u8],
        scratch: &mut post_root::AlignedBuf,
    ) -> alloy_rlp::Result<B256> {
        post_root::compute_post_root(
            &self.witness,
            &mut self.state,
            root_slot,
            updates,
            value_buf,
            scratch,
        )
    }
}

#[inline(always)]
fn read_be_u64_short(bytes: &[u8]) -> u64 {
    let mut v = 0u64;
    for &b in bytes {
        v = (v << 8) | u64::from(b);
    }
    v
}

#[inline]
pub(crate) fn decode_u256_fast_inner(bytes: &[u8]) -> Option<U256> {
    let (&b0, rest) = bytes.split_first()?;
    if rest.is_empty() {
        if b0 == 0x80 {
            return Some(U256::ZERO);
        }
        if b0 > 0 && b0 < 0x80 {
            return Some(U256::from_limbs([u64::from(b0), 0, 0, 0]));
        }
        return None;
    }
    let len = rest.len();
    if len > 32 || b0 != 0x80u8.wrapping_add(len as u8) {
        return None;
    }
    let first = rest[0];
    if first == 0 || (len == 1 && first < 0x80) {
        return None;
    }
    if len <= 8 {
        let lo = match rest.first_chunk::<8>() {
            Some(arr) => u64::from_be_bytes(*arr),
            None => read_be_u64_short(rest),
        };
        return Some(U256::from_limbs([lo, 0, 0, 0]));
    }
    if len <= 16 {
        let (hi, lo) = rest.split_at(len - 8);
        let Some(lo_arr) = lo.first_chunk::<8>() else {
            unreachable!("lo has 8 bytes");
        };
        return Some(U256::from_limbs([
            u64::from_be_bytes(*lo_arr),
            read_be_u64_short(hi),
            0,
            0,
        ]));
    }
    if len <= 24 {
        let (hi, lo16) = rest.split_at(len - 16);
        let Some(lo_arr) = lo16.first_chunk::<16>() else {
            unreachable!("lo16 has 16 bytes");
        };
        let chunks = lo_arr.as_chunks::<8>().0;
        return Some(U256::from_limbs([
            u64::from_be_bytes(chunks[1]),
            u64::from_be_bytes(chunks[0]),
            read_be_u64_short(hi),
            0,
        ]));
    }
    if let Some(arr) = rest.first_chunk::<32>() {
        let chunks = arr.as_chunks::<8>().0;
        return Some(U256::from_limbs([
            u64::from_be_bytes(chunks[3]),
            u64::from_be_bytes(chunks[2]),
            u64::from_be_bytes(chunks[1]),
            u64::from_be_bytes(chunks[0]),
        ]));
    }
    let (hi, lo24) = rest.split_at(len - 24);
    let Some(lo_arr) = lo24.first_chunk::<24>() else {
        unreachable!("lo24 has 24 bytes");
    };
    let chunks = lo_arr.as_chunks::<8>().0;
    Some(U256::from_limbs([
        u64::from_be_bytes(chunks[2]),
        u64::from_be_bytes(chunks[1]),
        u64::from_be_bytes(chunks[0]),
        read_be_u64_short(hi),
    ]))
}

#[cold]
#[inline(never)]
fn decode_u256_slow(bytes: &[u8]) -> alloy_rlp::Result<U256> {
    alloy_rlp::decode_exact(bytes)
}

#[inline]
pub(crate) fn decode_u256_fast(bytes: &[u8]) -> alloy_rlp::Result<U256> {
    match decode_u256_fast_inner(bytes) {
        Some(v) => Ok(v),
        None => decode_u256_slow(bytes),
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use crate::container::{
        validate_trie_index, TrieIndex, META_KIND_BRANCH, META_KIND_EXT, META_KIND_LEAF,
        META_KIND_SHIFT,
    };
    use crate::walk::{parse_entry_for_index, IndexedEntry};
    use crate::zeth_trie::SparseState;
    use alloc::{
        collections::{BTreeMap, VecDeque},
        vec,
    };
    use alloy_primitives::{map::B256Map, Address, KECCAK256_EMPTY};
    use alloy_rlp::{Encodable, Header, EMPTY_STRING_CODE};
    use alloy_rpc_types_debug::ExecutionWitness;
    use alloy_trie::{HashBuilder, Nibbles, TrieAccount};
    use reth_primitives_traits::Account;
    use reth_trie_common::HashedPostState;
    use tries::StatelessTrie;
    use zeth_mpt::{CachedTrie, DigestResolver};

    struct MapResolver(B256Map<Bytes>);

    impl MapResolver {
        fn from_witness(witness: &[Bytes]) -> Self {
            let mut map = B256Map::with_capacity_and_hasher(witness.len(), Default::default());
            for node in witness {
                map.insert(keccak256(node), node.clone());
            }
            Self(map)
        }
    }

    impl DigestResolver for MapResolver {
        fn resolve(&mut self, digest: &B256) -> Option<&Bytes> {
            self.0.get(digest)
        }
    }

    fn rlp_str(bytes: &[u8]) -> Vec<u8> {
        alloy_rlp::encode(bytes)
    }

    fn rlp_list(items: &[Vec<u8>]) -> Vec<u8> {
        let payload: Vec<u8> = items.concat();
        let mut out = Vec::new();
        Header {
            list: true,
            payload_length: payload.len(),
        }
        .encode(&mut out);
        out.extend_from_slice(&payload);
        out
    }

    fn encode_hp(nibbles: &[u8], is_leaf: bool) -> Vec<u8> {
        let odd = nibbles.len() & 1 == 1;
        let flag = (if is_leaf { 2 } else { 0 }) | u8::from(odd);
        let mut out = Vec::with_capacity(nibbles.len() / 2 + 1);
        if odd {
            out.push((flag << 4) | (nibbles[0] & 0xf));
            for chunk in nibbles[1..].chunks_exact(2) {
                out.push((chunk[0] << 4) | (chunk[1] & 0xf));
            }
        } else {
            out.push(flag << 4);
            for chunk in nibbles.chunks_exact(2) {
                out.push((chunk[0] << 4) | (chunk[1] & 0xf));
            }
        }
        out
    }

    fn key_nibbles_vec(key: &B256, start: usize, end: usize) -> Vec<u8> {
        (start..end).map(|d| walk::key_nibble(key, d)).collect()
    }

    fn build_trie(entries: &BTreeMap<B256, Vec<u8>>) -> (B256, Vec<Bytes>) {
        if entries.is_empty() {
            return (EMPTY_ROOT_HASH, Vec::new());
        }
        let mut trie = CachedTrie::default();
        for (k, v) in entries {
            trie.insert(k, Bytes::copy_from_slice(v));
        }
        (trie.hash(), trie.rlp_nodes())
    }

    fn alloy_root(entries: &BTreeMap<B256, Vec<u8>>) -> B256 {
        let mut hb = HashBuilder::default();
        for (k, v) in entries {
            hb.add_leaf(Nibbles::unpack(k), v);
        }
        hb.root()
    }

    fn build_bfs_trie_index(root: B256, witness: &[Bytes]) -> (Vec<Bytes>, TrieIndex) {
        if root == EMPTY_ROOT_HASH || witness.is_empty() {
            return (
                Vec::new(),
                TrieIndex {
                    account_root_slot: 0,
                    node_meta: Vec::new(),
                    edges: Vec::new(),
                },
            );
        }
        let by_digest: BTreeMap<B256, Bytes> =
            witness.iter().map(|b| (keccak256(b), b.clone())).collect();
        let Some(root_bytes) = by_digest.get(&root) else {
            return (
                Vec::new(),
                TrieIndex {
                    account_root_slot: 0,
                    node_meta: Vec::new(),
                    edges: Vec::new(),
                },
            );
        };
        let mut ordered = vec![root_bytes.clone()];
        let mut slots = BTreeMap::from([(root, 0usize)]);
        let mut queue = VecDeque::from([0usize]);
        let mut parsed = Vec::new();
        while let Some(slot) = queue.pop_front() {
            let entry = parse_entry_for_index(&ordered[slot]).expect("parse_entry_for_index");
            match &entry {
                IndexedEntry::Branch { child_digests } => {
                    for d in child_digests.iter().flatten() {
                        if let Some(child_bytes) = by_digest.get(d) {
                            if !slots.contains_key(d) {
                                let ns = ordered.len();
                                slots.insert(*d, ns);
                                ordered.push(child_bytes.clone());
                                queue.push_back(ns);
                            }
                        }
                    }
                }
                IndexedEntry::Extension {
                    child_digest: Some(d),
                } => {
                    if let Some(child_bytes) = by_digest.get(d) {
                        if !slots.contains_key(d) {
                            let ns = ordered.len();
                            slots.insert(*d, ns);
                            ordered.push(child_bytes.clone());
                            queue.push_back(ns);
                        }
                    }
                }
                IndexedEntry::Extension { child_digest: None } | IndexedEntry::Leaf { .. } => {}
            }
            parsed.push(entry);
        }
        let mut node_meta = Vec::with_capacity(ordered.len());
        let mut edges = Vec::new();
        for entry in parsed {
            match entry {
                IndexedEntry::Branch { child_digests } => {
                    let base = edges.len() as u64;
                    let mut mask = 0u16;
                    for (nib, child) in child_digests.iter().enumerate() {
                        if let Some(d) = child {
                            if let Some(&cs) = slots.get(d) {
                                mask |= 1u16 << nib;
                                edges.push(cs as u32 + 1);
                            }
                        }
                    }
                    node_meta.push(
                        (META_KIND_BRANCH << META_KIND_SHIFT) | (base << 16) | u64::from(mask),
                    );
                }
                IndexedEntry::Extension { child_digest } => {
                    let hint = child_digest
                        .and_then(|d| slots.get(&d).copied())
                        .map_or(0u64, |s| s as u64 + 1);
                    node_meta.push((META_KIND_EXT << META_KIND_SHIFT) | hint);
                }
                IndexedEntry::Leaf { .. } => {
                    node_meta.push(META_KIND_LEAF << META_KIND_SHIFT);
                }
            }
        }
        let idx = TrieIndex {
            account_root_slot: 1,
            node_meta,
            edges,
        };
        assert!(validate_trie_index(idx.account_root_slot, &idx.node_meta, &idx.edges).is_ok());
        (ordered, idx)
    }

    fn run_old_reads(
        root: B256,
        witness: &[Bytes],
        reads: &[B256],
    ) -> Result<Vec<Option<Vec<u8>>>, ()> {
        let mut resolver = MapResolver::from_witness(witness);
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let trie = CachedTrie::from_resolver_zc(root, &mut resolver).map_err(|_| ())?;
            let mut out = Vec::with_capacity(reads.len());
            for k in reads {
                out.push(trie.get(k).map(|v| v.to_vec()));
            }
            Ok(out)
        }));
        match res {
            Ok(inner) => inner,
            Err(_) => Err(()),
        }
    }

    type ReadsWithTouched = Result<(Vec<Option<Vec<u8>>>, Vec<Bytes>), ()>;

    fn run_new_reads_with_touched(
        root: B256,
        witness: &[Bytes],
        index: Option<TrieIndex>,
        reads: &[B256],
    ) -> ReadsWithTouched {
        let mut resolver = match index {
            Some(idx) => WitnessResolver::new_with_index(witness, idx),
            None => WitnessResolver::new(witness, None),
        };
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let root_slot = match resolver.authenticate_account_root(root).map_err(|_| ())? {
                AccountRoot::Empty => None,
                AccountRoot::Unresolved(_) => {
                    if !reads.is_empty() {
                        return Err(());
                    }
                    return Ok((Vec::new(), resolver.touched_witness_nodes()));
                }
                AccountRoot::Resolved(slot) => Some(slot),
            };
            let mut out = Vec::with_capacity(reads.len());
            for k in reads {
                let got = match root_slot {
                    None => None,
                    Some(slot) => resolver
                        .walk_from_slot(slot, k)
                        .map_err(|_| ())?
                        .map(|(s, r)| resolver.entry(s)[r].to_vec()),
                };
                out.push(got);
            }
            Ok((out, resolver.touched_witness_nodes()))
        }));
        match res {
            Ok(inner) => inner,
            Err(_) => Err(()),
        }
    }

    fn run_new_reads(
        root: B256,
        witness: &[Bytes],
        index: Option<TrieIndex>,
        reads: &[B256],
    ) -> Result<Vec<Option<Vec<u8>>>, ()> {
        run_new_reads_with_touched(root, witness, index, reads).map(|(vals, _)| vals)
    }

    #[test]
    fn malformed_storage_witness_returns_an_error() {
        let node = Bytes::from_static(&[0xc1]);
        let root = le_words_const(keccak256(&node).0);
        let mut resolver = WitnessResolver::new(&[node], None);
        assert!(resolver.resolve_storage_root(0, root).is_err());
    }

    #[test]
    fn rejects_short_non_root_hashed_child() {
        let short_leaf = Bytes::from(rlp_list(&[rlp_str(&[0x31]), rlp_str(&[0x01])]));
        assert!(short_leaf.len() < 32);
        let short_leaf_hash = keccak256(&short_leaf);

        let valid_leaf = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&[0x2; 63], true)),
            rlp_str(&[0xaa; 40]),
        ]));
        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
        br[0] = rlp_str(short_leaf_hash.as_slice());
        br[1] = rlp_str(keccak256(&valid_leaf).as_slice());
        let root_branch = Bytes::from(rlp_list(&br));
        let root = keccak256(&root_branch);
        let witness = vec![root_branch, short_leaf.clone(), valid_leaf];
        let (ordered, idx) = build_bfs_trie_index(root, &witness);

        let key = B256::repeat_byte(0x01);
        assert!(run_new_reads(root, &witness, None, &[key]).is_err());
        assert!(run_new_reads(root, &ordered, Some(idx), &[key]).is_err());

        // A `< 32`-byte root node itself remains authenticable as a root.
        let mut root_only = WitnessResolver::new(&[short_leaf], None);
        assert!(matches!(
            root_only.authenticate_account_root(short_leaf_hash),
            Ok(AccountRoot::Resolved(0))
        ));
    }

    #[test]
    fn rejects_inline_extension_with_hashed_leaf_in_branch_arm() {
        let mut k_arm2 = B256::repeat_byte(0x22);
        k_arm2.0[0] = 0x20;
        let leaf_l = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&k_arm2, 1, 64), true)),
            rlp_str(&[0xaa; 40]),
        ]));
        let leaf_l_hash = keccak256(&leaf_l);
        let inline_ext = rlp_list(&[rlp_str(&[0x18]), rlp_str(leaf_l_hash.as_slice())]);
        assert!(inline_ext.len() >= 32);

        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
        br[2] = rlp_str(leaf_l_hash.as_slice());
        br[3] = inline_ext;
        let branch = Bytes::from(rlp_list(&br));
        let branch_hash = keccak256(&branch);

        let witness_root = vec![branch.clone(), leaf_l.clone()];
        let idx_root = TrieIndex {
            account_root_slot: 1,
            node_meta: vec![
                (META_KIND_BRANCH << META_KIND_SHIFT) | (1u64 << 2),
                META_KIND_LEAF << META_KIND_SHIFT,
            ],
            edges: vec![2],
        };
        assert!(validate_trie_index(
            idx_root.account_root_slot,
            &idx_root.node_meta,
            &idx_root.edges,
        )
        .is_ok());
        assert!(WitnessResolver::new(&witness_root, None)
            .authenticate_account_root(branch_hash)
            .is_err());
        assert!(WitnessResolver::new_with_index(&witness_root, idx_root)
            .authenticate_account_root(branch_hash)
            .is_err());

        let parent_ext = Bytes::from(rlp_list(&[
            rlp_str(&[0x1a]),
            rlp_str(branch_hash.as_slice()),
        ]));
        let parent_root = keccak256(&parent_ext);
        let witness_ext = vec![parent_ext, branch, leaf_l];
        let idx_ext = TrieIndex {
            account_root_slot: 1,
            node_meta: vec![
                (META_KIND_EXT << META_KIND_SHIFT) | 2,
                (META_KIND_BRANCH << META_KIND_SHIFT) | (1u64 << 2),
                META_KIND_LEAF << META_KIND_SHIFT,
            ],
            edges: vec![3],
        };
        assert!(validate_trie_index(
            idx_ext.account_root_slot,
            &idx_ext.node_meta,
            &idx_ext.edges
        )
        .is_ok());
        assert!(WitnessResolver::new(&witness_ext, None)
            .authenticate_account_root(parent_root)
            .is_err());
        assert!(WitnessResolver::new_with_index(&witness_ext, idx_ext)
            .authenticate_account_root(parent_root)
            .is_err());
    }

    #[test]
    fn rejects_non_branch_extension_child() {
        let key = B256::repeat_byte(0x11);
        let leaf = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&key, 2, 64), true)),
            rlp_str(&[0xaa; 40]),
        ]));
        let leaf_hash = keccak256(&leaf);
        let ext_to_leaf = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&[0x1, 0x1], false)),
            rlp_str(leaf_hash.as_slice()),
        ]));
        let ext_root = keccak256(&ext_to_leaf);
        let witness = vec![ext_to_leaf.clone(), leaf.clone()];
        let (ordered, idx) = build_bfs_trie_index(ext_root, &witness);

        let mut legacy = WitnessResolver::new(&witness, None);
        assert!(legacy.authenticate_account_root(ext_root).is_err());
        let mut indexed = WitnessResolver::new_with_index(&ordered, idx);
        assert!(indexed.authenticate_account_root(ext_root).is_err());

        let ext_to_ext = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&[0x1], false)),
            rlp_str(ext_root.as_slice()),
        ]));
        let ext2_root = keccak256(&ext_to_ext);
        let ext2_witness = vec![ext_to_ext, ext_to_leaf, leaf];
        let (ext2_ordered, ext2_idx) = build_bfs_trie_index(ext2_root, &ext2_witness);
        assert!(WitnessResolver::new(&ext2_witness, None)
            .authenticate_account_root(ext2_root)
            .is_err());
        assert!(WitnessResolver::new_with_index(&ext2_ordered, ext2_idx)
            .authenticate_account_root(ext2_root)
            .is_err());

        let tiny_leaf = rlp_list(&[rlp_str(&encode_hp(&[0x3], true)), rlp_str(&[0x01])]);
        assert!(tiny_leaf.len() < 32);
        let inline_ext_to_leaf =
            Bytes::from(rlp_list(&[rlp_str(&encode_hp(&[0x1], false)), tiny_leaf]));
        let inline_root = keccak256(&inline_ext_to_leaf);
        assert!(WitnessResolver::new(&[inline_ext_to_leaf], None)
            .authenticate_account_root(inline_root)
            .is_err());

        // Extension diverged on read while its non-branch child leaf is authenticated
        // elsewhere (including when an attacker sets `ext_child = 0` in the index).
        let k1 = keccak256(Address::repeat_byte(0x22));
        let k2 = keccak256(Address::repeat_byte(0x33));
        assert_eq!(k1.0[0], 0x2a);
        assert_eq!(k2.0[0], 0x37);
        let leaf_l = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&k1, 2, 64), true)),
            rlp_str(&[0xaa; 40]),
        ]));
        let mut k_other = k1;
        k_other.0[0] = 0x20;
        let leaf_other = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&k_other, 2, 64), true)),
            rlp_str(&[0xbb; 40]),
        ]));
        let leaf_l_hash = keccak256(&leaf_l);
        let mut sub_br = vec![vec![EMPTY_STRING_CODE]; 17];
        sub_br[0] = rlp_str(keccak256(&leaf_other).as_slice());
        sub_br[0xa] = rlp_str(leaf_l_hash.as_slice());
        let sub_branch = Bytes::from(rlp_list(&sub_br));
        let bad_ext = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&[0x8], false)),
            rlp_str(leaf_l_hash.as_slice()),
        ]));
        let mut top = vec![vec![EMPTY_STRING_CODE]; 17];
        top[2] = rlp_str(keccak256(&sub_branch).as_slice());
        top[3] = rlp_str(keccak256(&bad_ext).as_slice());
        let root_branch = Bytes::from(rlp_list(&top));
        let pre_root = keccak256(&root_branch);
        let split_witness = vec![root_branch, sub_branch, bad_ext, leaf_other, leaf_l];
        let make_idx = |ext_child_hint: u64| {
            let idx = TrieIndex {
                account_root_slot: 1,
                node_meta: vec![
                    (META_KIND_BRANCH << META_KIND_SHIFT) | u64::from((1u16 << 2) | (1u16 << 3)),
                    (META_KIND_BRANCH << META_KIND_SHIFT)
                        | (2u64 << 16)
                        | u64::from((1u16 << 0) | (1u16 << 0xa)),
                    (META_KIND_EXT << META_KIND_SHIFT) | ext_child_hint,
                    META_KIND_LEAF << META_KIND_SHIFT,
                    META_KIND_LEAF << META_KIND_SHIFT,
                ],
                edges: vec![2, 3, 4, 5],
            };
            assert!(validate_trie_index(idx.account_root_slot, &idx.node_meta, &idx.edges).is_ok());
            idx
        };

        assert!(run_old_reads(pre_root, &split_witness, &[k1, k2]).is_err());
        assert!(run_new_reads(pre_root, &split_witness, None, &[k1, k2]).is_err());
        assert!(run_new_reads(pre_root, &split_witness, None, &[k2, k1]).is_err());
        assert!(run_new_reads(pre_root, &split_witness, Some(make_idx(5)), &[k2]).is_err());
        assert!(run_new_reads(pre_root, &split_witness, Some(make_idx(0)), &[k1, k2]).is_err());
        assert!(run_new_reads(pre_root, &split_witness, Some(make_idx(0)), &[k2, k1]).is_err());

        // Single-path reads that accept satisfy the soundness rule: stock zeth-mpt
        // accepts the witness trimmed to touched nodes with the exact same read outputs.
        for (idx, reads) in [
            (None, vec![k1]),
            (Some(make_idx(0)), vec![k1]),
            (Some(make_idx(0)), vec![k2]),
        ] {
            let (vals, trimmed) =
                run_new_reads_with_touched(pre_root, &split_witness, idx, &reads).unwrap();
            assert_eq!(run_old_reads(pre_root, &trimmed, &reads), Ok(vals));
        }
        assert!(run_new_reads(pre_root, &split_witness, None, &[k2]).is_err());
    }

    mod read_oracle {
        use super::*;

        struct Rng(u64);

        impl Rng {
            fn next_u64(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x << 13;
                x ^= x >> 7;
                x ^= x << 17;
                self.0 = x;
                x
            }

            fn range(&mut self, bound: usize) -> usize {
                (self.next_u64() as usize) % bound
            }

            fn b256(&mut self) -> B256 {
                let mut out = [0u8; 32];
                for chunk in out.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&self.next_u64().to_le_bytes());
                }
                B256::new(out)
            }

            fn bytes(&mut self, len: usize) -> Vec<u8> {
                let mut out = Vec::with_capacity(len);
                while out.len() < len {
                    let w = self.next_u64().to_le_bytes();
                    let take = (len - out.len()).min(8);
                    out.extend_from_slice(&w[..take]);
                }
                out
            }
        }

        fn key_with_prefix(rng: &mut Rng, prefix: &[u8]) -> B256 {
            let mut k = rng.b256();
            for (i, &nib) in prefix.iter().enumerate() {
                let b = &mut k.0[i / 2];
                if i % 2 == 0 {
                    *b = (nib << 4) | (*b & 0x0f);
                } else {
                    *b = (*b & 0xf0) | (nib & 0x0f);
                }
            }
            k
        }

        fn check_valid_general_reads(rng: &mut Rng, cases: usize) -> usize {
            for case_i in 0..cases {
                let mut map = BTreeMap::new();
                let count = 1 + rng.range(10);
                let shared_len = if rng.range(3) == 0 {
                    1 + rng.range(8)
                } else {
                    0
                };
                let mut prefix = Vec::with_capacity(shared_len);
                for _ in 0..shared_len {
                    prefix.push((rng.next_u64() & 0xf) as u8);
                }
                for _ in 0..count {
                    let k = if !prefix.is_empty() && rng.range(3) != 0 {
                        key_with_prefix(rng, &prefix)
                    } else {
                        rng.b256()
                    };
                    let vlen = 1 + rng.range(48);
                    map.insert(k, rng.bytes(vlen));
                }
                let (pre_root, full_witness) = build_trie(&map);
                assert_eq!(pre_root, alloy_root(&map));

                let mut reads: Vec<B256> = map.keys().copied().collect();
                reads.push(rng.b256());
                if !prefix.is_empty() {
                    reads.push(key_with_prefix(rng, &prefix));
                }

                let witness = if full_witness.len() > 2 && rng.range(2) == 0 {
                    let keep_key = reads[0];
                    let drop_key = *map.keys().next_back().unwrap();
                    if drop_key == keep_key {
                        full_witness.clone()
                    } else {
                        reads.retain(|k| *k != drop_key);
                        let drop_hash = full_witness
                            .iter()
                            .enumerate()
                            .skip(1)
                            .find(|(_, b)| {
                                let v = &map[&drop_key];
                                !v.is_empty() && b.windows(v.len()).any(|w| w == v.as_slice())
                            })
                            .map(|(i, _)| i);
                        if let Some(di) = drop_hash {
                            let mut partial = full_witness.clone();
                            partial.swap_remove(di);
                            partial
                        } else {
                            full_witness.clone()
                        }
                    }
                } else {
                    full_witness.clone()
                };

                let (ordered, idx) = build_bfs_trie_index(pre_root, &witness);
                let old = run_old_reads(pre_root, &witness, &reads);
                let new_legacy = run_new_reads(pre_root, &witness, None, &reads);
                let new_indexed = run_new_reads(pre_root, &ordered, Some(idx), &reads);
                assert_eq!(new_legacy, old, "legacy read mismatch at case {case_i}");
                assert_eq!(new_indexed, old, "indexed read mismatch at case {case_i}");

                if case_i % 8 == 0 {
                    let addrs: Vec<Address> = (0..3)
                        .map(|_| Address::from_slice(&rng.bytes(20)))
                        .collect();
                    let mut acct_map = BTreeMap::new();
                    let mut expected_accts = BTreeMap::new();
                    for &addr in &addrs {
                        let acct = TrieAccount {
                            nonce: rng.next_u64() & 0xff,
                            balance: U256::from(rng.next_u64()),
                            storage_root: EMPTY_ROOT_HASH,
                            code_hash: KECCAK256_EMPTY,
                        };
                        let mut enc = Vec::new();
                        acct.encode(&mut enc);
                        acct_map.insert(keccak256(addr), enc);
                        expected_accts.insert(addr, acct);
                    }
                    let (acct_root, acct_witness) = build_trie(&acct_map);
                    let w = ExecutionWitness {
                        state: acct_witness,
                        ..Default::default()
                    };
                    let (mut state, _) = SparseState::new(&w, acct_root).unwrap();
                    for (&addr, expected) in &expected_accts {
                        assert_eq!(state.account(addr).unwrap(), Some(*expected));
                    }
                    let mut post = HashedPostState::default();
                    let mut post_map = acct_map.clone();
                    let upd_addr = addrs[0];
                    let upd_acct = TrieAccount {
                        nonce: 99,
                        balance: U256::from(777u64),
                        storage_root: EMPTY_ROOT_HASH,
                        code_hash: KECCAK256_EMPTY,
                    };
                    post.accounts.insert(
                        keccak256(upd_addr),
                        Some(Account {
                            nonce: upd_acct.nonce,
                            balance: upd_acct.balance,
                            bytecode_hash: None,
                        }),
                    );
                    let mut enc = Vec::new();
                    upd_acct.encode(&mut enc);
                    post_map.insert(keccak256(upd_addr), enc);
                    if rng.range(2) == 0 {
                        post.accounts.insert(keccak256(addrs[1]), None);
                        post_map.remove(&keccak256(addrs[1]));
                    }
                    let got_root = state.calculate_state_root(post).unwrap();
                    assert_eq!(got_root, alloy_root(&post_map));
                }
            }
            cases
        }

        fn check_inline_reads(rng: &mut Rng, cases: usize) -> usize {
            for case_i in 0..cases {
                let shared_len = 56 + rng.range(7);
                let mut prefix = Vec::with_capacity(shared_len + 1);
                for _ in 0..shared_len {
                    prefix.push((rng.next_u64() & 0xf) as u8);
                }
                let mut map = BTreeMap::new();
                let count = 2 + rng.range(5);
                let first_nib = (rng.next_u64() & 0xf) as u8;
                let second_nib = (first_nib + 1 + (rng.range(15) as u8)) & 0xf;
                for i in 0..count {
                    let k = if i == 0 {
                        prefix.push(first_nib);
                        let k = key_with_prefix(rng, &prefix);
                        prefix.pop();
                        k
                    } else if i == 1 {
                        prefix.push(second_nib);
                        let k = key_with_prefix(rng, &prefix);
                        prefix.pop();
                        k
                    } else {
                        key_with_prefix(rng, &prefix)
                    };
                    let vlen = 1 + rng.range(8);
                    map.insert(k, rng.bytes(vlen));
                }
                let (pre_root, witness) = build_trie(&map);
                assert!(
                    witness.iter().any(|b| match walk::parse_entry_slow(b) {
                        Ok(ParsedEntry::Branch(br)) => {
                            br.tags.iter().any(|&t| (t & TAG_INLINE_FLAG) != 0)
                        }
                        Ok(ParsedEntry::Extension(ext)) => (ext.child_tag & TAG_INLINE_FLAG) != 0,
                        _ => false,
                    }),
                    "expected inline leaf under 32 bytes in case {case_i}"
                );
                let mut reads: Vec<B256> = map.keys().copied().collect();
                reads.push(key_with_prefix(rng, &prefix));
                reads.push(rng.b256());

                let (ordered, idx) = build_bfs_trie_index(pre_root, &witness);
                let old = run_old_reads(pre_root, &witness, &reads).unwrap();
                let new_legacy = run_new_reads(pre_root, &witness, None, &reads).unwrap();
                let new_indexed = run_new_reads(pre_root, &ordered, Some(idx), &reads).unwrap();
                assert_eq!(new_legacy, old, "inline legacy mismatch at case {case_i}");
                assert_eq!(new_indexed, old, "inline indexed mismatch at case {case_i}");
            }
            cases
        }

        fn check_empty_witnesses(rng: &mut Rng, cases: usize) -> usize {
            for case_i in 0..cases {
                let key = rng.b256();
                match case_i % 3 {
                    0 => {
                        let empty_idx = TrieIndex {
                            account_root_slot: 0,
                            node_meta: Vec::new(),
                            edges: Vec::new(),
                        };
                        assert_eq!(
                            run_new_reads(EMPTY_ROOT_HASH, &[], None, &[key]),
                            Ok(vec![None])
                        );
                        assert_eq!(
                            run_new_reads(EMPTY_ROOT_HASH, &[], Some(empty_idx), &[key]),
                            Ok(vec![None])
                        );
                    }
                    1 => {
                        let root = rng.b256();
                        if root == EMPTY_ROOT_HASH {
                            continue;
                        }
                        let w = ExecutionWitness::default();
                        let (mut state, _) = SparseState::new(&w, root).unwrap();
                        assert_eq!(
                            state
                                .calculate_state_root(HashedPostState::default())
                                .unwrap(),
                            root
                        );
                        assert!(state.account(Address::from_slice(&rng.bytes(20))).is_err());
                    }
                    _ => {
                        let root = rng.b256();
                        if root == EMPTY_ROOT_HASH {
                            continue;
                        }
                        let w = ExecutionWitness::default();
                        let (mut state, _) = SparseState::new(&w, root).unwrap();
                        let mut post = HashedPostState::default();
                        post.accounts.insert(
                            key,
                            Some(Account {
                                nonce: 1,
                                balance: U256::from(1u64),
                                bytecode_hash: None,
                            }),
                        );
                        assert!(state.calculate_state_root(post).is_err());
                    }
                }
            }
            cases
        }

        fn check_malformed_extensions(rng: &mut Rng, cases: usize) -> usize {
            for case_i in 0..cases {
                let k1 = rng.b256();
                let mut k2 = rng.b256();
                let n1 = (k1.0[0] >> 4) as usize;
                let n2 = (n1 + 1 + rng.range(15)) & 0xf;
                let sub_n = rng.range(16);
                let sub_other = (sub_n + 1 + rng.range(15)) & 0xf;
                let mut k1_adj = k1;
                k1_adj.0[0] = ((n1 as u8) << 4) | (sub_n as u8);
                let mut k_other = k1_adj;
                k_other.0[0] = ((n1 as u8) << 4) | (sub_other as u8);
                let ext_nib = rng.range(16) as u8;
                let div_nib = (ext_nib + 1 + (rng.range(15) as u8)) & 0xf;
                k2.0[0] = ((n2 as u8) << 4) | div_nib;

                match case_i % 3 {
                    0 => {
                        let leaf = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&key_nibbles_vec(&k1_adj, 2, 64), true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let bad_ext = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&[n1 as u8, sub_n as u8], false)),
                            rlp_str(keccak256(&leaf).as_slice()),
                        ]));
                        let root = keccak256(&bad_ext);
                        let witness = vec![bad_ext, leaf];
                        let (ordered, idx) = build_bfs_trie_index(root, &witness);
                        assert!(run_old_reads(root, &witness, &[k1_adj]).is_err());
                        assert!(run_new_reads(root, &witness, None, &[k1_adj]).is_err());
                        assert!(run_new_reads(root, &ordered, Some(idx), &[k1_adj]).is_err());
                    }
                    1 => {
                        let leaf_l = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&key_nibbles_vec(&k1_adj, 2, 64), true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let leaf_other = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&key_nibbles_vec(&k_other, 2, 64), true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let leaf_l_hash = keccak256(&leaf_l);
                        let mut sub_br = vec![vec![EMPTY_STRING_CODE]; 17];
                        sub_br[sub_n] = rlp_str(leaf_l_hash.as_slice());
                        sub_br[sub_other] = rlp_str(keccak256(&leaf_other).as_slice());
                        let sub_branch = Bytes::from(rlp_list(&sub_br));
                        let bad_ext = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&[ext_nib], false)),
                            rlp_str(leaf_l_hash.as_slice()),
                        ]));
                        let mut top = vec![vec![EMPTY_STRING_CODE]; 17];
                        top[n1] = rlp_str(keccak256(&sub_branch).as_slice());
                        top[n2] = rlp_str(keccak256(&bad_ext).as_slice());
                        let root_branch = Bytes::from(rlp_list(&top));
                        let pre_root = keccak256(&root_branch);
                        let witness = vec![root_branch, sub_branch, bad_ext, leaf_other, leaf_l];
                        let (e0, e1) = if n1 < n2 { (2, 3) } else { (3, 2) };
                        let (s0, s1) = if sub_other < sub_n { (4, 5) } else { (5, 4) };
                        let idx = TrieIndex {
                            account_root_slot: 1,
                            node_meta: vec![
                                (META_KIND_BRANCH << META_KIND_SHIFT)
                                    | u64::from((1u16 << n1) | (1u16 << n2)),
                                (META_KIND_BRANCH << META_KIND_SHIFT)
                                    | (2u64 << 16)
                                    | u64::from((1u16 << sub_n) | (1u16 << sub_other)),
                                META_KIND_EXT << META_KIND_SHIFT,
                                META_KIND_LEAF << META_KIND_SHIFT,
                                META_KIND_LEAF << META_KIND_SHIFT,
                            ],
                            edges: vec![e0, e1, s0, s1],
                        };
                        assert!(run_old_reads(pre_root, &witness, &[k1_adj, k2]).is_err());
                        assert!(run_new_reads(pre_root, &witness, None, &[k1_adj, k2]).is_err());
                        assert!(run_new_reads(
                            pre_root,
                            &witness,
                            Some(idx.clone()),
                            &[k1_adj, k2]
                        )
                        .is_err());
                        assert!(
                            run_new_reads(pre_root, &witness, Some(idx), &[k2, k1_adj]).is_err()
                        );
                    }
                    _ => {
                        let tiny_leaf =
                            rlp_list(&[rlp_str(&encode_hp(&[ext_nib], true)), rlp_str(&[1u8])]);
                        let bad_ext = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&[n1 as u8], false)),
                            tiny_leaf,
                        ]));
                        let root = keccak256(&bad_ext);
                        assert!(
                            run_old_reads(root, core::slice::from_ref(&bad_ext), &[k1_adj])
                                .is_err()
                        );
                        assert!(run_new_reads(root, &[bad_ext], None, &[k1_adj]).is_err());
                    }
                }
            }
            cases
        }

        fn check_malformed_rlp(rng: &mut Rng, cases: usize) -> usize {
            for case_i in 0..cases {
                let d1 = rng.b256();
                let d2 = rng.b256();
                let bad_node = Bytes::from(match case_i % 9 {
                    0 => rlp_str(&rng.bytes(32)),
                    1 => rlp_list(&[rlp_str(&[0x20]), rlp_str(&[0x01]), rlp_str(&[0x02])]),
                    2 => {
                        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                        br[0] = rlp_str(d1.as_slice());
                        br[1] = rlp_str(d2.as_slice());
                        br[16] = rlp_str(&[0x42]);
                        rlp_list(&br)
                    }
                    3 => {
                        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                        br[0] = rlp_str(d1.as_slice());
                        rlp_list(&br)
                    }
                    4 => {
                        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                        br[0] = rlp_str(&[0xaa; 31]);
                        br[1] = rlp_str(d2.as_slice());
                        rlp_list(&br)
                    }
                    5 => rlp_list(&[rlp_str(&[0x40, 0x11]), rlp_str(&[0x01])]),
                    6 => rlp_list(&[rlp_str(&[0x30; 33]), rlp_str(&[0x01])]),
                    7 => rlp_list(&[rlp_list(&[rlp_str(&[0x20])]), rlp_str(&[0x01])]),
                    _ => rlp_list(&[
                        rlp_str(&encode_hp(&[0x1, 0x2], true)),
                        rlp_list(&[rlp_str(&[0x01])]),
                    ]),
                });
                let root = keccak256(&bad_node);
                let key = rng.b256();
                assert!(run_old_reads(root, core::slice::from_ref(&bad_node), &[key]).is_err());
                assert!(run_new_reads(root, &[bad_node], None, &[key]).is_err());
            }
            cases
        }

        fn check_warm_slot_aliasing(rng: &mut Rng, cases: usize) -> usize {
            for case_i in 0..cases {
                let n1 = rng.range(16) as u8;
                let n2 = (n1 + 1 + (rng.range(15) as u8)) & 0xf;
                let k1 = key_with_prefix(rng, &[n1]);
                let k2 = key_with_prefix(rng, &[n2]);
                let mut map = BTreeMap::new();
                map.insert(k1, rng.bytes(40));
                map.insert(k2, rng.bytes(40));
                let (pre_root, witness) = build_trie(&map);
                let (ordered, valid_idx) = build_bfs_trie_index(pre_root, &witness);
                assert_eq!(ordered.len(), 3);
                let root_mask = (valid_idx.node_meta[0] & 0xffff) as u16;
                let alias_state = vec![ordered[0].clone(), ordered[1].clone()];
                let alias_idx = TrieIndex {
                    account_root_slot: 1,
                    node_meta: vec![
                        (META_KIND_BRANCH << META_KIND_SHIFT) | u64::from(root_mask),
                        META_KIND_LEAF << META_KIND_SHIFT,
                    ],
                    edges: vec![2, 2],
                };
                assert!(validate_trie_index(
                    alias_idx.account_root_slot,
                    &alias_idx.node_meta,
                    &alias_idx.edges,
                )
                .is_ok());

                if case_i % 5 < 3 {
                    let reads = if n1 < n2 { [k1, k2] } else { [k2, k1] };
                    assert!(
                        run_new_reads(pre_root, &alias_state, Some(alias_idx), &reads).is_err()
                    );
                } else {
                    let mut resolver = WitnessResolver::new_with_index(&alias_state, alias_idx);
                    let root_slot = match resolver.authenticate_account_root(pre_root).unwrap() {
                        AccountRoot::Resolved(slot) => slot,
                        _ => unreachable!(),
                    };
                    let warm_key = if n1 < n2 { k1 } else { k2 };
                    assert!(resolver.walk_from_slot(root_slot, &warm_key).is_ok());
                    let wrong_digest = walk::read_le_words_32(rng.b256().as_slice());
                    let storage_alias =
                        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                            resolver.resolve_storage_root(2, wrong_digest)
                        }));
                    assert!(matches!(storage_alias, Err(_) | Ok(Err(_))));
                }
            }
            cases
        }

        #[test]
        fn differential_oracle_reads_match_zeth_mpt_10k_cases() {
            let mut rng = Rng(0x5eed_cafe_1234_5678);
            let mut total = 0usize;
            total += check_valid_general_reads(&mut rng, 4_000);
            total += check_inline_reads(&mut rng, 1_500);
            total += check_empty_witnesses(&mut rng, 1_000);
            total += check_malformed_extensions(&mut rng, 1_000);
            total += check_malformed_rlp(&mut rng, 1_500);
            total += check_warm_slot_aliasing(&mut rng, 1_000);
            assert_eq!(total, 10_000);
        }

        #[test]
        fn decode_u256_fast_matches_alloy_rlp_boundaries() {
            let valid_vals = [
                U256::ZERO,
                U256::from(1u64),
                U256::from(0x7fu64),
                U256::from(0x80u64),
                U256::from(0xffu64),
                U256::from(u64::MAX),
                U256::from_limbs([0, 1, 0, 0]),
                U256::from_limbs([0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00, 0x1234, 0]),
                U256::MAX,
            ];
            for val in valid_vals {
                let enc = alloy_rlp::encode(val);
                assert_eq!(decode_u256_fast(&enc), Ok(val));
            }
            let invalid: &[&[u8]] = &[
                &[],
                &[0x00],
                &[0x81],
                &[0x81, 0x00],
                &[0x81, 0x7f],
                &[0x82, 0x00, 0x01],
                &[0x82, 0x01, 0x02, 0x03],
                &[0xc1, 0x01],
                &[0x80, 0x00],
                &[0x01, 0x02],
                &[
                    0xa1, 1, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0,
                    0, 0, 0, 0, 0, 0, 0, 0, 0,
                ],
            ];
            for &raw in invalid {
                let expected = alloy_rlp::decode_exact::<U256>(raw);
                assert!(expected.is_err());
                assert_eq!(decode_u256_fast(raw), expected);
            }
        }
    }
}
