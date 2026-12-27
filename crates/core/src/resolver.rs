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
use crate::container::{self, popcnt16, TrieIndex};
use crate::keccak_memo::AlignedB256;
use crate::walk::{
    self, InlineStep, ParsedBranch, ParsedEntry, ParsedExt, TAG_EMPTY, TAG_INLINE_FLAG,
    TAG_SLOT_BASE, TAG_UNVERIFIED_DIGEST,
};
use alloc::vec::Vec;
use alloy_primitives::{keccak256, Bytes, B256, U256};
use alloy_trie::EMPTY_ROOT_HASH;
use core::{fmt, mem::MaybeUninit, ops::Range};
use tries::StatelessTrieError;
use zeth_mpt::le_words_32;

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

pub(crate) fn b256_from_le_words(words: [u64; 4]) -> B256 {
    // SAFETY: `[[u8; 8]; 4]` and `[u8; 32]` have identical layout.
    B256::new(unsafe {
        core::mem::transmute::<[[u8; 8]; 4], [u8; 32]>(words.map(u64::to_le_bytes))
    })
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
fn encode_plain_branch_info(payload_off: u8, present_mask: u16) -> u64 {
    let off_bit = if payload_off == 3 { PLAIN_OFF3_BIT } else { 0 };
    (KIND_PLAIN_BRANCH << KIND_SHIFT) | off_bit | HASH_VALID_BIT | (u64::from(present_mask) << 16)
}

#[inline(always)]
fn encode_leaf_info(path_off: u8, path_len: u8, val_off: u16) -> u64 {
    (KIND_LEAF << KIND_SHIFT)
        | HASH_VALID_BIT
        | (u64::from(path_off) << 24)
        | (u64::from(path_len) << 16)
        | u64::from(val_off)
}

/// Lazily initialized 8-aligned `[u64; 4]` digest cache guarded by
/// `HASH_VALID_BIT` in `ResolverState::node_info`. Using `MaybeUninit` avoids
/// zero-filling 32 bytes per witness entry at startup.
struct VerifiedCache {
    digests: Vec<MaybeUninit<[u64; 4]>>,
    all_init: bool,
}

impl VerifiedCache {
    fn new_uninit(n: usize) -> Self {
        let mut digests: Vec<MaybeUninit<[u64; 4]>> = Vec::with_capacity(n);
        // SAFETY: `MaybeUninit<[u64; 4]>` requires no initialization; entries
        // are read only when `HASH_VALID_BIT` is set in `node_info[slot]`.
        unsafe {
            digests.set_len(n);
        }
        Self {
            digests,
            all_init: n == 0,
        }
    }

    fn new_trusted(trusted: &[[u8; 32]]) -> Self {
        let n = trusted.len();
        let mut digests: Vec<MaybeUninit<[u64; 4]>> = Vec::with_capacity(n);
        // SAFETY: both buffers hold `n * 32` bytes and cannot overlap;
        // little-endian `[u64; 4]` matches `le_words_32` on little-endian targets.
        #[cfg(target_endian = "little")]
        unsafe {
            core::ptr::copy_nonoverlapping(
                trusted.as_ptr().cast::<u8>(),
                digests.as_mut_ptr().cast::<u8>(),
                n * 32,
            );
            digests.set_len(n);
        }
        #[cfg(not(target_endian = "little"))]
        {
            for d in trusted {
                digests.push(MaybeUninit::new(le_words_32(d)));
            }
        }
        Self {
            digests,
            all_init: true,
        }
    }

    #[inline(always)]
    fn write(&mut self, i: usize, words: [u64; 4]) {
        self.digests[i].write(words);
    }

    /// SAFETY: caller must ensure `node_info[i] & HASH_VALID_BIT != 0`.
    #[inline(always)]
    unsafe fn read_assumed(&self, i: usize) -> [u64; 4] {
        // SAFETY: guaranteed by caller precondition (`HASH_VALID_BIT` set).
        unsafe { self.digests[i].assume_init() }
    }

    #[cfg(any(
        feature = "portable",
        not(feature = "advice-tape"),
        feature = "compute_advice",
        not(target_arch = "riscv64")
    ))]
    fn init_all(&mut self, witness: &[Bytes], node_info: &mut [u64]) -> &[[u64; 4]] {
        if !self.all_init {
            for ((slot, info), rlp) in self
                .digests
                .iter_mut()
                .zip(node_info.iter_mut())
                .zip(witness)
            {
                slot.write(keccak256_words(rlp));
                *info |= HASH_VALID_BIT;
            }
            self.all_init = true;
        }
        self.as_all_init_slice()
    }

    #[cfg(any(
        feature = "portable",
        not(feature = "advice-tape"),
        feature = "compute_advice",
        not(target_arch = "riscv64")
    ))]
    #[inline(always)]
    fn as_all_init_slice(&self) -> &[[u64; 4]] {
        assert!(
            self.all_init,
            "DigestIndex requires all digests initialized"
        );
        // SAFETY: `self.all_init` guarantees every element in `0..self.digests.len()`
        // is initialized, and `MaybeUninit<[u64; 4]>` has the same layout as `[u64; 4]`.
        unsafe {
            core::slice::from_raw_parts(
                self.digests.as_ptr().cast::<[u64; 4]>(),
                self.digests.len(),
            )
        }
    }
}

impl fmt::Debug for VerifiedCache {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("VerifiedCache")
            .field("len", &self.digests.len())
            .field("all_init", &self.all_init)
            .finish()
    }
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
#[derive(Debug)]
pub(crate) struct ResolverState {
    verified: VerifiedCache,
    /// Per-slot descriptor (`0` = unhashed & unparsed; bit 60 = `HASH_VALID_BIT`):
    /// - `KIND_PLAIN_BRANCH`: bit 61 = `payload_off - 2`, bits 16..32 = `present_mask`,
    ///   bits 0..16 = `verified_mask` (pre-indexed mode only)
    /// - `KIND_LEAF`: bits 24..30 = `path_off`, bits 16..24 = `path_len`, bits 0..16 = `val_off`
    /// - `KIND_SLOW`: bit 61 = `0` (`exts[idx]`) or `1` (`inline_branches[idx]`), bits 0..32 = `idx`
    pub(crate) node_info: Vec<u64>,
    pub(crate) inline_branches: Vec<ParsedBranch>,
    pub(crate) exts: Vec<ParsedExt>,
    /// Hashed child digests of authenticated extensions whose child slot was
    /// unresolved when the extension was parsed. Any witness node subsequently
    /// parsed as a non-branch with a matching digest is rejected.
    unresolved_ext_children: Vec<[u64; 4]>,
    lookup: SlotLookup,
}

impl Clone for ResolverState {
    fn clone(&self) -> Self {
        let n = self.node_info.len();
        let mut verified = VerifiedCache::new_uninit(n);
        for (i, &info) in self.node_info.iter().enumerate() {
            if (info & HASH_VALID_BIT) != 0 {
                // SAFETY: `HASH_VALID_BIT` guarantees `self.verified.digests[i]` is initialized.
                verified.write(i, unsafe { self.verified.read_assumed(i) });
            }
        }
        verified.all_init = self.verified.all_init;
        Self {
            verified,
            node_info: self.node_info.clone(),
            inline_branches: self.inline_branches.clone(),
            exts: self.exts.clone(),
            unresolved_ext_children: self.unresolved_ext_children.clone(),
            lookup: self.lookup.clone(),
        }
    }
}

impl ResolverState {
    #[inline(always)]
    pub(crate) fn verified_digest(&self, slot: usize) -> [u64; 4] {
        assert!(
            (self.node_info[slot] & HASH_VALID_BIT) != 0,
            "verified digest requested before check"
        );
        // SAFETY: `HASH_VALID_BIT` was asserted above.
        unsafe { self.verified.read_assumed(slot) }
    }

    #[inline(always)]
    pub(crate) fn preindexed_branch_child_verified(&self, parent_slot: usize, nib: usize) -> usize {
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
            // SAFETY: `HASH_VALID_BIT` guarantees `verified.digests[slot]` is initialized.
            unsafe { self.verified.read_assumed(slot) }
        } else {
            let words = keccak256_words(&witness[slot]);
            self.verified.write(slot, words);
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
            SlotLookup::Legacy { index } => index.hint(&digest, self.verified.as_all_init_slice()),
            SlotLookup::PreIndexed(_) => unreachable!("legacy_hint called on pre-indexed lookup"),
        }
    }

    #[cold]
    #[inline(never)]
    fn reject_if_unresolved_ext_child(&self, slot: usize) -> alloy_rlp::Result<()> {
        // SAFETY: callers only invoke this after writing `verified[slot]`.
        let have = unsafe { self.verified.read_assumed(slot) };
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
    fn record_unresolved_ext_child(&mut self, digest: [u64; 4]) -> alloy_rlp::Result<()> {
        for (s, &info) in self.node_info.iter().enumerate() {
            if (info >> KIND_SHIFT) == 0 {
                continue;
            }
            // SAFETY: a nonzero kind tag implies `HASH_VALID_BIT` is set.
            let have = unsafe { self.verified.read_assumed(s) };
            if words_eq(&have, &digest) {
                if !is_branch_info(info) {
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
        parent_ext: Option<(usize, usize)>,
        digest: [u64; 4],
    ) -> alloy_rlp::Result<()> {
        let hint = match (&self.lookup, parent_ext) {
            (SlotLookup::PreIndexed(idx), Some((slot, _))) => u64::from(idx.ext_child(slot)),
            (SlotLookup::PreIndexed(_), None) => 0,
            (SlotLookup::Legacy { .. }, _) => advice_u64!(self.legacy_hint(digest)),
        };
        if hint == 0 {
            return self.record_unresolved_ext_child(digest);
        }
        let child_slot = (hint - 1) as usize;
        let inserted = !self
            .unresolved_ext_children
            .iter()
            .any(|d| words_eq(d, &digest));
        if inserted {
            self.unresolved_ext_children.push(digest);
        }
        let auth = self.authenticate_slot(
            witness, child_slot, digest[0], digest[1], digest[2], digest[3],
        );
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
        if let Some((_, e_idx)) = parent_ext {
            self.exts[e_idx].child_tag = TAG_SLOT_BASE + child_slot as u32;
        }
        Ok(())
    }

    #[inline(always)]
    fn parse_and_store_info(&mut self, witness: &[Bytes], slot: usize) -> alloy_rlp::Result<u64> {
        let entry = &witness[slot];
        if let Some((payload_off, present_mask)) = walk::parse_plain_branch_fast(entry) {
            let new_info = encode_plain_branch_info(payload_off, present_mask);
            self.node_info[slot] = new_info;
            return Ok(new_info);
        }
        if let Some((path_off, path_len, val_off)) = walk::parse_leaf_fast(entry) {
            if !self.unresolved_ext_children.is_empty() {
                self.reject_if_unresolved_ext_child(slot)?;
            }
            let new_info = encode_leaf_info(path_off, path_len, val_off);
            self.node_info[slot] = new_info;
            return Ok(new_info);
        }
        self.parse_slow_and_store(witness, slot)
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
                let res = if child_tag == TAG_UNVERIFIED_DIGEST {
                    let digest = le_words_32(&witness[slot][child_off + 1..]);
                    self.validate_ext_child_digest(witness, Some((slot, idx as usize)), digest)
                } else {
                    let len = (child_tag & !TAG_INLINE_FLAG) as usize;
                    walk::visit_inline_ext_digests(
                        &witness[slot][child_off..child_off + len],
                        &mut |digest| self.validate_ext_child_digest(witness, None, digest),
                    )
                };
                if let Err(err) = res {
                    self.node_info[slot] = HASH_VALID_BIT;
                    return Err(err);
                }
                Ok(info)
            }
            ParsedEntry::Branch(branch) => {
                let idx = u32::try_from(self.inline_branches.len())
                    .map_err(|_| alloy_rlp::Error::Custom("too many inline branch nodes"))?;
                let tags = branch.tags;
                let offsets = branch.offsets;
                self.inline_branches.push(branch);
                let info = (KIND_SLOW << KIND_SHIFT)
                    | SLOW_INLINE_BRANCH_BIT
                    | HASH_VALID_BIT
                    | u64::from(idx);
                self.node_info[slot] = info;
                for (&tag, &off) in tags.iter().zip(offsets.iter()) {
                    if (tag & TAG_INLINE_FLAG) != 0 {
                        let off = off as usize;
                        let len = (tag & !TAG_INLINE_FLAG) as usize;
                        if let Err(err) = walk::visit_inline_ext_digests(
                            &witness[slot][off..off + len],
                            &mut |digest| self.validate_ext_child_digest(witness, None, digest),
                        ) {
                            self.node_info[slot] = HASH_VALID_BIT;
                            return Err(err);
                        }
                    }
                }
                Ok(info)
            }
        }
    }

    /// Authenticate `witness[slot]` against `(w0, w1, w2, w3)`, parse it if
    /// needed, and return its updated `node_info` descriptor. Keeping the four
    /// digest words as scalar parameters keeps them in `a4..a7` and returns
    /// `Result<u64>` in `a0..a1` with zero stack spills on riscv64.
    #[inline(never)]
    fn authenticate_slot(
        &mut self,
        witness: &[Bytes],
        slot: usize,
        w0: u64,
        w1: u64,
        w2: u64,
        w3: u64,
    ) -> alloy_rlp::Result<u64> {
        assert!(slot < witness.len(), "MPT: witness slot out of bounds");
        let info = self.node_info[slot];
        if info == 0 {
            let have = keccak256_words(&witness[slot]);
            advice_assert_eq!(have[0], w0);
            advice_assert_eq!(have[1], w1);
            advice_assert_eq!(have[2], w2);
            advice_assert_eq!(have[3], w3);
            self.verified.write(slot, have);
            return self.parse_and_store_info(witness, slot);
        }
        self.authenticate_slot_warm(witness, slot, w0, w1, w2, w3)
    }

    #[cold]
    #[inline(never)]
    fn authenticate_slot_warm(
        &mut self,
        witness: &[Bytes],
        slot: usize,
        w0: u64,
        w1: u64,
        w2: u64,
        w3: u64,
    ) -> alloy_rlp::Result<u64> {
        let info = self.node_info[slot];
        // SAFETY: `info != 0` implies `HASH_VALID_BIT` is set.
        let have = unsafe { self.verified.read_assumed(slot) };
        advice_assert_eq!(have[0], w0);
        advice_assert_eq!(have[1], w1);
        advice_assert_eq!(have[2], w2);
        advice_assert_eq!(have[3], w3);
        if (info >> KIND_SHIFT) != 0 {
            return Ok(info);
        }
        self.parse_and_store_info(witness, slot)
    }

    #[cold]
    #[inline(never)]
    fn resolve_legacy_child(
        &mut self,
        witness: &[Bytes],
        w0: u64,
        w1: u64,
        w2: u64,
        w3: u64,
    ) -> alloy_rlp::Result<(usize, u64)> {
        let hint = advice_u64!(self.legacy_hint([w0, w1, w2, w3]));
        assert!(hint != 0, "MPT: unresolved node access");
        let child_slot = (hint - 1) as usize;
        let child_info = self.authenticate_slot(witness, child_slot, w0, w1, w2, w3)?;
        Ok((child_slot, child_info))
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
        self.authenticate_slot(
            witness, child_slot, digest[0], digest[1], digest[2], digest[3],
        )?;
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
        let child_info = self.authenticate_slot(
            witness, child_slot, digest[0], digest[1], digest[2], digest[3],
        )?;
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
        self.authenticate_slot(
            witness, child_slot, digest[0], digest[1], digest[2], digest[3],
        )?;
        Ok(child_slot)
    }

    #[inline]
    pub(crate) fn resolve_by_digest(
        &mut self,
        witness: &[Bytes],
        digest: [u64; 4],
    ) -> alloy_rlp::Result<usize> {
        let hint = match &self.lookup {
            SlotLookup::PreIndexed(_) => 0,
            SlotLookup::Legacy { .. } => advice_u64!(self.legacy_hint(digest)),
        };
        assert!(hint != 0, "MPT: unresolved node access");
        let child_slot = (hint - 1) as usize;
        self.authenticate_slot(
            witness, child_slot, digest[0], digest[1], digest[2], digest[3],
        )?;
        Ok(child_slot)
    }

    #[inline]
    pub(crate) fn resolve_ext_by_digest(
        &mut self,
        witness: &[Bytes],
        digest: [u64; 4],
    ) -> alloy_rlp::Result<usize> {
        let hint = match &self.lookup {
            SlotLookup::PreIndexed(_) => 0,
            SlotLookup::Legacy { .. } => advice_u64!(self.legacy_hint(digest)),
        };
        assert!(hint != 0, "MPT: unresolved node access");
        let child_slot = (hint - 1) as usize;
        let child_info = self.authenticate_slot(
            witness, child_slot, digest[0], digest[1], digest[2], digest[3],
        )?;
        if !is_branch_info(child_info) {
            return Err(alloy_rlp::Error::Custom(
                "extension node with invalid child",
            ));
        }
        Ok(child_slot)
    }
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
        let (mut verified, mut node_info) = match trusted_digests {
            Some(digests) => {
                assert_eq!(digests.len(), n, "trusted digest count");
                (
                    VerifiedCache::new_trusted(digests),
                    alloc::vec![HASH_VALID_BIT; n],
                )
            }
            None => (VerifiedCache::new_uninit(n), alloc::vec![0u64; n]),
        };

        let trie_index =
            container::take_trie_index(witness_state).filter(|idx| idx.node_count() == n);
        let lookup = if let Some(idx) = trie_index {
            SlotLookup::PreIndexed(idx)
        } else {
            #[cfg(any(
                feature = "portable",
                not(feature = "advice-tape"),
                feature = "compute_advice",
                not(target_arch = "riscv64")
            ))]
            let index = DigestIndex::new(verified.init_all(witness_state, &mut node_info));
            SlotLookup::Legacy {
                #[cfg(any(
                    feature = "portable",
                    not(feature = "advice-tape"),
                    feature = "compute_advice",
                    not(target_arch = "riscv64")
                ))]
                index,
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
            },
        }
    }

    #[cfg(test)]
    pub(crate) fn new_with_index(witness_state: &[Bytes], index: container::TrieIndex) -> Self {
        let n = witness_state.len();
        assert_eq!(index.node_count(), n);
        Self {
            witness: witness_state.to_vec(),
            state: ResolverState {
                verified: VerifiedCache::new_uninit(n),
                node_info: alloc::vec![0u64; n],
                inline_branches: Vec::new(),
                exts: Vec::new(),
                unresolved_ext_children: Vec::new(),
                lookup: SlotLookup::PreIndexed(index),
            },
        }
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
        let root_words = le_words_32(pre_state_root.as_slice());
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
        &mut self,
        parent_slot: usize,
        off: usize,
        len: usize,
        key: &B256,
        mut depth: usize,
    ) -> alloy_rlp::Result<Option<(usize, Range<usize>)>> {
        match walk::walk_inline(&self.witness[parent_slot][off..off + len], key, &mut depth)? {
            InlineStep::Absent => Ok(None),
            InlineStep::Value(rel) => Ok(Some((parent_slot, (off + rel.start)..(off + rel.end)))),
            InlineStep::Digest(digest) => {
                let next_slot = self.state.resolve_by_digest(&self.witness, digest)?;
                self.walk_from_slot_at(next_slot, key, depth)
            }
            InlineStep::ExtDigest(digest) => {
                let next_slot = self.state.resolve_ext_by_digest(&self.witness, digest)?;
                self.walk_from_slot_at(next_slot, key, depth)
            }
        }
    }

    fn walk_from_slot_at(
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
                if (info & bit) != 0 {
                    slot = self.state.preindexed_branch_child_verified(slot, nib);
                    info = self.state.node_info[slot];
                } else {
                    let off = plain_branch_child_off(info, nib);
                    let [w0, w1, w2, w3] = le_words_32(&self.witness[slot][off + 1..]);
                    let (child_slot, child_info) = match &self.state.lookup {
                        SlotLookup::PreIndexed(idx) => {
                            let hint = idx.branch_child(slot, nib);
                            assert!(hint != 0, "MPT: unresolved node access");
                            let c = (hint - 1) as usize;
                            let ci =
                                self.state
                                    .authenticate_slot(&self.witness, c, w0, w1, w2, w3)?;
                            self.state.node_info[slot] = info | bit;
                            (c, ci)
                        }
                        SlotLookup::Legacy { .. } => {
                            self.state
                                .resolve_legacy_child(&self.witness, w0, w1, w2, w3)?
                        }
                    };
                    slot = child_slot;
                    info = child_info;
                }
            } else if kind == KIND_LEAF {
                let path_off = ((info >> 24) & 0x3f) as usize;
                let path_len = ((info >> 16) & 0xff) as usize;
                let val_off = (info & 0xffff) as usize;
                let entry = &self.witness[slot];
                if walk::match_path(&entry[path_off..path_off + path_len], key, depth, true)
                    .is_some()
                {
                    return Ok(Some((slot, val_off..entry.len())));
                }
                return Ok(None);
            } else if kind == KIND_SLOW {
                let idx = (info & 0xffff_ffff) as usize;
                if (info & SLOW_INLINE_BRANCH_BIT) != 0 {
                    if depth >= 64 {
                        return Ok(None);
                    }
                    let nib = walk::key_nibble(key, depth) as usize;
                    depth += 1;
                    let tag = self.state.inline_branches[idx].tags[nib];
                    if tag == TAG_EMPTY {
                        return Ok(None);
                    } else if (TAG_SLOT_BASE..TAG_INLINE_FLAG).contains(&tag) {
                        slot = (tag - TAG_SLOT_BASE) as usize;
                        info = self.state.node_info[slot];
                    } else if tag == TAG_UNVERIFIED_DIGEST {
                        let off = self.state.inline_branches[idx].offsets[nib] as usize;
                        let digest = le_words_32(&self.witness[slot][off + 1..]);
                        let (child_slot, _) =
                            self.state
                                .resolve_branch_child(&self.witness, slot, nib, digest)?;
                        self.state.inline_branches[idx].tags[nib] =
                            TAG_SLOT_BASE + child_slot as u32;
                        slot = child_slot;
                        info = self.state.node_info[slot];
                    } else {
                        let off = self.state.inline_branches[idx].offsets[nib] as usize;
                        let len = (tag & !TAG_INLINE_FLAG) as usize;
                        return self.walk_inline_from_span(slot, off, len, key, depth);
                    }
                } else {
                    let ext = self.state.exts[idx];
                    let compact = &self.witness[slot]
                        [ext.path_off as usize..(ext.path_off + ext.path_len) as usize];
                    let Some(matched) = walk::match_path(compact, key, depth, false) else {
                        return Ok(None);
                    };
                    depth += matched;
                    let tag = ext.child_tag;
                    if (TAG_SLOT_BASE..TAG_INLINE_FLAG).contains(&tag) {
                        slot = (tag - TAG_SLOT_BASE) as usize;
                        info = self.state.node_info[slot];
                    } else if tag == TAG_UNVERIFIED_DIGEST {
                        let off = ext.child_off as usize;
                        let digest = le_words_32(&self.witness[slot][off + 1..]);
                        let child_slot =
                            self.state.resolve_ext_child(&self.witness, slot, digest)?;
                        self.state.exts[idx].child_tag = TAG_SLOT_BASE + child_slot as u32;
                        slot = child_slot;
                        info = self.state.node_info[slot];
                    } else {
                        let off = ext.child_off as usize;
                        let len = (tag & !TAG_INLINE_FLAG) as usize;
                        return self.walk_inline_from_span(slot, off, len, key, depth);
                    }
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
            Some((slot, range)) => alloy_rlp::decode_exact(&self.witness[slot][range]).map(Some),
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

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn malformed_storage_witness_returns_an_error() {
        let node = Bytes::from_static(&[0xc1]);
        let root = le_words_const(keccak256(&node).0);
        let mut resolver = WitnessResolver::new(&[node], None);
        assert!(resolver.resolve_storage_root(0, root).is_err());
    }
}
