//! Vendored from paradigmxyz/stateless `crates/tries/src/zeth.rs` @ 6e55612
//! (sparse MPT; Copyright 2025 RISC Zero, Inc., Apache-2.0).
//!
//! jeth modifications:
//! - Lazy slot-indexed traversal and single-pass post-state root hashing over
//!   immutable witness slices (no eager `Node` graph materialization).
//! - `SparseState::new` can consume pre-computed node digests and code hashes
//!   delivered as Jolt trusted advice via [`set_trusted_digests`].
// Copyright 2025 RISC Zero, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

use crate::container::{StateFingerprint, TrieIndex};
use crate::keccak_memo::{
    address_words, hash_address, hash_address_words, hash_slot, hashed_post_state, AddressMemo,
    AlignedB256, LastRead, SlotMemo,
};
use crate::resolver::{
    b256_from_le_words, decode_u256_fast_inner, post_root, words_eq, AccountRoot, WitnessResolver,
    EMPTY_ROOT_WORDS,
};
use crate::walk::read_le_words_32_array;
use alloc::vec::Vec;
use alloy_primitives::{keccak256, map::B256IndexMap, Address, B256, KECCAK256_EMPTY, U256};
use alloy_rpc_types_debug::ExecutionWitness;
use alloy_trie::{TrieAccount, EMPTY_ROOT_HASH};
use core::cell::RefCell;
use reth_evm::revm::database::BundleAccount;
use reth_trie_common::HashedPostState;
use revm_bytecode::Bytecode;
use tries::{StatelessTrie, StatelessTrieError, WitnessDbError};

const VERIFIED_SLOT_BIT: u64 = 1u64 << 63;

/// Pre-computed digests: (state trie node keccaks, bytecode keccaks), in
/// witness order. Set by the guest from trusted advice before validation.
type TrustedDigests = (&'static [[u8; 32]], &'static [[u8; 32]]);

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
mod handoff {
    use super::{StateFingerprint, TrieIndex, TrustedDigests};

    struct GuestHandoff {
        trusted_digests: Option<TrustedDigests>,
        pending_trie_index: Option<(StateFingerprint, TrieIndex)>,
    }

    static mut GUEST_HANDOFF: GuestHandoff = GuestHandoff {
        trusted_digests: None,
        pending_trie_index: None,
    };

    fn with_handoff<R>(f: impl FnOnce(&mut GuestHandoff) -> R) -> R {
        // SAFETY: bare-metal riscv64 guests (`target_os = "none"`) are
        // single-hart with no interrupts, threads, or reentrant access.
        unsafe { f(&mut *core::ptr::addr_of_mut!(GUEST_HANDOFF)) }
    }

    pub(super) fn set_trusted_digests(digests: TrustedDigests) {
        with_handoff(|slot| slot.trusted_digests = Some(digests));
    }

    pub(super) fn take_trusted_digests() -> Option<TrustedDigests> {
        with_handoff(|slot| slot.trusted_digests.take())
    }

    pub(super) fn stash_trie_index(fp: StateFingerprint, index: TrieIndex) {
        with_handoff(|slot| slot.pending_trie_index = Some((fp, index)));
    }

    pub(super) fn clear_trie_index(fp: StateFingerprint) {
        with_handoff(|slot| {
            if matches!(slot.pending_trie_index, Some((stored, _)) if stored == fp) {
                slot.pending_trie_index = None;
            }
        });
    }

    pub(super) fn take_trie_index(fp: StateFingerprint) -> Option<TrieIndex> {
        with_handoff(|slot| match slot.pending_trie_index {
            Some((stored, _)) if stored == fp => {
                slot.pending_trie_index.take().map(|(_, index)| index)
            }
            _ => None,
        })
    }
}

#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
mod handoff {
    extern crate std;

    use super::{StateFingerprint, TrieIndex, TrustedDigests};
    use alloc::vec::Vec;
    use core::cell::Cell;
    use std::sync::{Mutex, PoisonError};

    const MAX_PENDING: usize = 32;

    std::thread_local! {
        static TRUSTED_DIGESTS: Cell<Option<TrustedDigests>> = const { Cell::new(None) };
    }

    static PENDING_TRIE_INDEX: Mutex<Vec<(StateFingerprint, TrieIndex)>> = Mutex::new(Vec::new());

    pub(super) fn set_trusted_digests(digests: TrustedDigests) {
        TRUSTED_DIGESTS.with(|slot| slot.set(Some(digests)));
    }

    pub(super) fn take_trusted_digests() -> Option<TrustedDigests> {
        TRUSTED_DIGESTS.with(Cell::take)
    }

    pub(super) fn stash_trie_index(fp: StateFingerprint, index: TrieIndex) {
        let mut entries = PENDING_TRIE_INDEX
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(existing) = entries.iter_mut().find(|(stored, _)| *stored == fp) {
            existing.1 = index;
            return;
        }
        if entries.len() >= MAX_PENDING {
            entries.remove(0);
        }
        entries.push((fp, index));
    }

    pub(super) fn clear_trie_index(fp: StateFingerprint) {
        let mut entries = PENDING_TRIE_INDEX
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        if let Some(pos) = entries.iter().rposition(|(stored, _)| *stored == fp) {
            entries.swap_remove(pos);
        }
    }

    pub(super) fn take_trie_index(fp: StateFingerprint) -> Option<TrieIndex> {
        let mut entries = PENDING_TRIE_INDEX
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        let pos = entries.iter().rposition(|(stored, _)| *stored == fp)?;
        Some(entries.swap_remove(pos).1)
    }
}

/// Install trusted digests for the next `SparseState::new`.
///
/// # Soundness
/// The supplied digests are NOT verified in-guest. A wrong digest either makes
/// the corresponding node unreachable (reveal/read failure => panic) or, if
/// adversarially crafted, substitutes node content, which is the trust granted
/// to Jolt trusted advice (verifier-attested input). The pre-state root
/// linkage still anchors the trie shape: only nodes whose claimed digest is
/// referenced from the root are reachable.
pub fn set_trusted_digests(state: &'static [[u8; 32]], codes: &'static [[u8; 32]]) {
    handoff::set_trusted_digests((state, codes));
}

fn take_trusted_digests() -> Option<TrustedDigests> {
    handoff::take_trusted_digests()
}

pub(crate) fn stash_trie_index(fp: StateFingerprint, index: TrieIndex) {
    handoff::stash_trie_index(fp, index);
}

pub(crate) fn clear_trie_index(fp: StateFingerprint) {
    handoff::clear_trie_index(fp);
}

pub(crate) fn take_trie_index(fp: StateFingerprint) -> Option<TrieIndex> {
    handoff::take_trie_index(fp)
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct StorageAnchor {
    live: u64,
    /// `0` = no hint, `1..VERIFIED_SLOT_BIT` = unverified 1-based slot hint,
    /// `VERIFIED_SLOT_BIT` = verified empty root,
    /// `(slot + 1) | VERIFIED_SLOT_BIT` = verified resolved slot.
    slot_state: u64,
    key: [u64; 4],
    root: [u64; 4],
}

impl StorageAnchor {
    const EMPTY: Self = Self {
        live: 0,
        slot_state: 0,
        key: [0; 4],
        root: [0; 4],
    };
}

#[derive(Debug, Clone)]
struct StorageAnchorMap {
    entries: Vec<StorageAnchor>,
    len: usize,
    shift: u32,
}

impl StorageAnchorMap {
    fn with_capacity(expected: usize) -> Self {
        Self::with_slots((expected + (expected >> 1)).next_power_of_two().max(64))
    }

    fn with_slots(slots: usize) -> Self {
        Self {
            entries: alloc::vec![StorageAnchor::EMPTY; slots],
            len: 0,
            shift: 64 - slots.trailing_zeros(),
        }
    }

    #[inline]
    fn bucket(&self, key: &[u64; 4]) -> usize {
        (key[0].wrapping_mul(0x9E37_79B9_7F4A_7C15) >> self.shift) as usize
    }

    #[inline]
    fn get(&self, key: &[u64; 4]) -> Option<([u64; 4], u64)> {
        let mask = self.entries.len() - 1;
        let mut i = self.bucket(key);
        loop {
            let entry = &self.entries[i];
            if entry.live == 0 {
                return None;
            }
            if words_eq(&entry.key, key) {
                return Some((entry.root, entry.slot_state));
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    fn insert(&mut self, key: [u64; 4], root: [u64; 4], init_slot_state: u64) -> u64 {
        let mask = self.entries.len() - 1;
        let mut i = self.bucket(&key);
        loop {
            let entry = &mut self.entries[i];
            if entry.live == 0 {
                *entry = StorageAnchor {
                    live: 1,
                    slot_state: init_slot_state,
                    key,
                    root,
                };
                self.len += 1;
                if 10 * self.len > 7 * self.entries.len() {
                    self.grow();
                }
                return init_slot_state;
            }
            if words_eq(&entry.key, &key) {
                if entry.slot_state & VERIFIED_SLOT_BIT == 0 && init_slot_state != 0 {
                    entry.slot_state = init_slot_state;
                }
                return entry.slot_state;
            }
            i = (i + 1) & mask;
        }
    }

    #[inline]
    fn set_verified_slot(&mut self, key: &[u64; 4], slot_state: u64) {
        let mask = self.entries.len() - 1;
        let mut i = self.bucket(key);
        loop {
            let entry = &mut self.entries[i];
            if entry.live == 0 {
                return;
            }
            if words_eq(&entry.key, key) {
                entry.slot_state = slot_state;
                return;
            }
            i = (i + 1) & mask;
        }
    }

    #[cold]
    #[inline(never)]
    fn grow(&mut self) {
        let mut grown = Self::with_slots(2 * self.entries.len());
        let mask = grown.entries.len() - 1;
        for entry in self.entries.iter().filter(|e| e.live != 0) {
            let mut i = grown.bucket(&entry.key);
            while grown.entries[i].live != 0 {
                i = (i + 1) & mask;
            }
            grown.entries[i] = *entry;
        }
        grown.len = self.len;
        *self = grown;
    }
}

/// Lazy stateless MPT state over immutable witness slices.
///
/// Neither the account trie nor storage tries are materialized as heap node
/// graphs. Execution reads walk cached slot descriptors lazily, and
/// `calculate_state_root` computes the post-state root in one pass over sorted
/// updates.
#[derive(Debug, Clone)]
pub struct SparseState {
    account_root: AccountRoot,
    storage_roots: RefCell<StorageAnchorMap>,
    resolver: RefCell<WitnessResolver>,
    address_hashes: RefCell<AddressMemo>,
    slot_hashes: RefCell<SlotMemo>,
    last_read: RefCell<LastRead>,
}

impl SparseState {
    fn from_witness(
        witness: &ExecutionWitness,
        pre_state_root: B256,
        trusted_state: Option<&[[u8; 32]]>,
    ) -> Result<Self, StatelessTrieError> {
        let mut resolver = WitnessResolver::new(&witness.state, trusted_state);
        let account_root = resolver.authenticate_account_root(pre_state_root)?;
        #[cfg(feature = "premeasure")]
        crate::premeasure::STATE_BUILD.record();

        let n = witness.state.len();
        Ok(Self {
            account_root,
            storage_roots: RefCell::new(StorageAnchorMap::with_capacity(n / 16)),
            resolver: RefCell::new(resolver),
            address_hashes: RefCell::new(AddressMemo::with_capacity(n / 8)),
            slot_hashes: RefCell::new(SlotMemo::with_capacity(n / 8)),
            last_read: RefCell::new(LastRead::NONE),
        })
    }

    /// `HashedPostState::from_bundle_state::<KeccakKeyHasher>` with the address
    /// and slot digests taken from the execution-time memos.
    pub fn hashed_post_state<'a>(
        &self,
        state: impl IntoIterator<Item = (&'a Address, &'a BundleAccount)>,
    ) -> HashedPostState {
        hashed_post_state(state, &self.address_hashes, &self.slot_hashes)
    }

    /// `keccak256(address)` through the `account()` memo.
    pub fn hashed_address(&self, address: Address) -> B256 {
        hash_address(&address, &self.address_hashes).0
    }

    /// Like [`StatelessTrie::new`] but returns a [`crate::validation::CodeMap`]
    /// instead of eagerly analyzed [`Bytecode`].
    pub fn new_with_codes(
        witness: &ExecutionWitness,
        pre_state_root: B256,
    ) -> Result<(Self, crate::validation::CodeMap), StatelessTrieError> {
        let trusted = take_trusted_digests().filter(|(state_digests, code_hashes)| {
            state_digests.len() == witness.state.len() && code_hashes.len() == witness.codes.len()
        });

        let state = Self::from_witness(witness, pre_state_root, trusted.map(|(s, _)| s))?;

        let codes = crate::validation::CodeMap::build(match trusted {
            Some((_, code_hashes)) => itertools_either::Either::Left(
                code_hashes
                    .iter()
                    .zip(witness.codes.iter())
                    .map(|(hash, code)| (B256::from(*hash), code)),
            ),
            None => itertools_either::Either::Right(
                witness.codes.iter().map(|code| (keccak256(code), code)),
            ),
        });

        Ok((state, codes))
    }
}

mod itertools_either {
    pub enum Either<L, R> {
        Left(L),
        Right(R),
    }
    impl<T, L: Iterator<Item = T>, R: Iterator<Item = T>> Iterator for Either<L, R> {
        type Item = T;
        fn next(&mut self) -> Option<T> {
            match self {
                Either::Left(l) => l.next(),
                Either::Right(r) => r.next(),
            }
        }
    }
}

#[inline]
fn decode_trie_account_fast_inner(bytes: &[u8]) -> Option<TrieAccount> {
    let n = bytes.len();
    if !(70..=110).contains(&n) || bytes[0] != 0xf8 || usize::from(bytes[1]) + 2 != n {
        return None;
    }
    let (head, tail) = bytes.split_at(n - 66);
    if tail[0] != 0xa0 || tail[33] != 0xa0 {
        return None;
    }
    let rem = &head[2..];
    let (&nb0, nrest) = rem.split_first()?;
    let (nonce, bal_bytes) = if nb0 == 0x80 {
        (0u64, nrest)
    } else if nb0 > 0 && nb0 < 0x80 {
        (u64::from(nb0), nrest)
    } else if (0x81..=0x88).contains(&nb0) {
        let nlen = (nb0 - 0x80) as usize;
        let (nb, after) = nrest.split_at_checked(nlen)?;
        let first = nb[0];
        if first == 0 || (nlen == 1 && first < 0x80) {
            return None;
        }
        let mut v = 0u64;
        for &b in nb {
            v = (v << 8) | u64::from(b);
        }
        (v, after)
    } else {
        return None;
    };
    let balance = decode_u256_fast_inner(bal_bytes)?;
    let storage_root = B256::new(*tail[1..33].first_chunk::<32>()?);
    let code_hash = B256::new(*tail[34..66].first_chunk::<32>()?);
    Some(TrieAccount {
        nonce,
        balance,
        storage_root,
        code_hash,
    })
}

#[inline]
fn decode_trie_account_fast(bytes: &[u8]) -> alloy_rlp::Result<TrieAccount> {
    decode_trie_account_fast_inner(bytes).ok_or(alloy_rlp::Error::Custom("invalid account rlp"))
}

#[inline]
fn write_u256_rlp(dst: &mut [u8], value: U256) -> usize {
    let limbs = *value.as_limbs();
    if (limbs[1] | limbs[2] | limbs[3]) == 0 {
        let v = limbs[0];
        if v == 0 {
            dst[0] = 0x80;
            return 1;
        }
        if v < 0x80 {
            dst[0] = v as u8;
            return 1;
        }
        let be = v.to_be_bytes();
        let skip = (v.leading_zeros() >> 3) as usize;
        let len = 8 - skip;
        dst[0] = 0x80 + len as u8;
        dst[1..=len].copy_from_slice(&be[skip..]);
        return 1 + len;
    }
    let be = value.to_be_bytes::<32>();
    let skip = value.leading_zeros() >> 3;
    let len = 32 - skip;
    dst[0] = 0x80 + len as u8;
    dst[1..=len].copy_from_slice(&be[skip..]);
    1 + len
}

#[inline]
fn encode_nonzero_u256(value: U256, out: &mut Vec<u8>) {
    let mut buf = [0u8; 33];
    let len = write_u256_rlp(&mut buf, value);
    out.extend_from_slice(&buf[..len]);
}

#[inline]
fn encode_trie_account(account: &TrieAccount, out: &mut Vec<u8>) {
    let mut buf = [0u8; 110];
    buf[0] = 0xf8;
    let mut pos = 2usize;
    let n = account.nonce;
    if n == 0 {
        buf[pos] = 0x80;
        pos += 1;
    } else if n < 0x80 {
        buf[pos] = n as u8;
        pos += 1;
    } else {
        let be = n.to_be_bytes();
        let skip = (n.leading_zeros() >> 3) as usize;
        let len = 8 - skip;
        buf[pos] = 0x80 + len as u8;
        buf[pos + 1..pos + 1 + len].copy_from_slice(&be[skip..]);
        pos += 1 + len;
    }
    pos += write_u256_rlp(&mut buf[pos..], account.balance);
    buf[pos] = 0xa0;
    buf[pos + 1..pos + 33].copy_from_slice(account.storage_root.as_slice());
    pos += 33;
    buf[pos] = 0xa0;
    buf[pos + 1..pos + 33].copy_from_slice(account.code_hash.as_slice());
    pos += 33;
    buf[1] = (pos - 2) as u8;
    out.extend_from_slice(&buf[..pos]);
}

#[inline]
fn key_sort_prefix(key: &B256) -> u64 {
    let Some(head) = key.0.first_chunk::<8>() else {
        unreachable!("B256 has 32 bytes");
    };
    u64::from_be_bytes(*head)
}

#[inline]
fn cmp_hashed_key<V>(a: &(u64, &B256, V), b: &(u64, &B256, V)) -> core::cmp::Ordering {
    a.0.cmp(&b.0).then_with(|| a.1.cmp(b.1))
}

#[inline]
fn insertion_sort_hashed<V: Copy>(slice: &mut [(u64, &B256, V)]) {
    for i in 1..slice.len() {
        let x = slice[i];
        let mut j = i;
        while j > 0 {
            let prev = slice[j - 1];
            if x.0 < prev.0 || (x.0 == prev.0 && x.1 < prev.1) {
                slice[j] = prev;
                j -= 1;
            } else {
                break;
            }
        }
        slice[j] = x;
    }
}

fn sort_hashed_radix<'a, const B: usize, const SHIFT: u32, V: Copy>(
    src: &mut Vec<(u64, &'a B256, V)>,
    tmp: &mut Vec<(u64, &'a B256, V)>,
) {
    let n = src.len();
    let mut counts = [0u32; B];
    for &(prefix, _, _) in src.iter() {
        counts[(prefix >> SHIFT) as usize] += 1;
    }
    let mut write_pos = [0u32; B];
    let mut sum = 0u32;
    for i in 0..B {
        write_pos[i] = sum;
        sum += counts[i];
    }
    if tmp.len() < n {
        tmp.resize(n, src[0]);
    } else {
        tmp.truncate(n);
    }
    for &item in src.iter() {
        let b = (item.0 >> SHIFT) as usize;
        let pos = write_pos[b] as usize;
        tmp[pos] = item;
        write_pos[b] = (pos + 1) as u32;
    }
    let mut start = 0usize;
    for &c in &counts {
        let cnt = c as usize;
        if cnt == 2 {
            let a = tmp[start];
            let b = tmp[start + 1];
            if b.0 < a.0 || (b.0 == a.0 && b.1 < a.1) {
                tmp[start] = b;
                tmp[start + 1] = a;
            }
        } else if cnt > 2 {
            let bucket = &mut tmp[start..start + cnt];
            if cnt <= 16 {
                insertion_sort_hashed(bucket);
            } else {
                bucket.sort_unstable_by(cmp_hashed_key);
            }
        }
        start += cnt;
    }
    core::mem::swap(src, tmp);
}

fn sort_hashed_entries<'a, V: Copy>(
    src: &mut Vec<(u64, &'a B256, V)>,
    tmp: &mut Vec<(u64, &'a B256, V)>,
) {
    let n = src.len();
    if n <= 1 {
        return;
    }
    if n == 2 {
        let a = src[0];
        let b = src[1];
        if b.0 < a.0 || (b.0 == a.0 && b.1 < a.1) {
            src[0] = b;
            src[1] = a;
        }
        return;
    }
    if n <= 16 {
        insertion_sort_hashed(src);
        return;
    }
    if n <= 80 {
        sort_hashed_radix::<64, 58, V>(src, tmp);
    } else if u32::try_from(n).is_ok() {
        sort_hashed_radix::<256, 56, V>(src, tmp);
    } else {
        src.sort_unstable_by(cmp_hashed_key);
    }
}

fn lookup_pre_storage_anchor(
    account_root_slot: Option<usize>,
    storage_roots: &StorageAnchorMap,
    resolver: &mut WitnessResolver,
    hashed_address: &B256,
) -> Result<([u64; 4], u64), StatelessTrieError> {
    let key_words = read_le_words_32_array(&hashed_address.0);
    if let Some(found) = storage_roots.get(&key_words) {
        return Ok(found);
    }
    let Some(root_slot) = account_root_slot else {
        return Ok((EMPTY_ROOT_WORDS, VERIFIED_SLOT_BIT));
    };
    let walked = resolver
        .walk_from_slot(root_slot, hashed_address)
        .map_err(|_| StatelessTrieError::StatelessStateRootCalculationFailed)?;
    let Some((leaf_slot, range)) = walked else {
        return Ok((EMPTY_ROOT_WORDS, VERIFIED_SLOT_BIT));
    };
    let account = decode_trie_account_fast(&resolver.entry(leaf_slot)[range])
        .map_err(|_| StatelessTrieError::StatelessStateRootCalculationFailed)?;
    let root = read_le_words_32_array(&account.storage_root.0);
    let hint = resolver.leaf_storage_root_hint(leaf_slot);
    if words_eq(&root, &EMPTY_ROOT_WORDS) {
        if hint != 0 {
            return Err(StatelessTrieError::StatelessStateRootCalculationFailed);
        }
        return Ok((root, VERIFIED_SLOT_BIT));
    }
    Ok((root, u64::from(hint)))
}

impl SparseState {
    #[cold]
    #[inline(never)]
    fn resolve_storage_root_slow(
        &self,
        address: Address,
        words: [u64; 3],
    ) -> Result<Option<usize>, WitnessDbError> {
        let (root, slot_state, hashed_words) = {
            let last = self.last_read.borrow();
            if words_eq(&last.address, &words) {
                (last.root, last.root_slot, last.hashed)
            } else {
                drop(last);
                let hashed = hash_address_words(words, &self.address_hashes);
                let hashed_words = hashed.words();
                let (root, slot_state) = self
                    .storage_roots
                    .borrow()
                    .get(&hashed_words)
                    .ok_or_else(|| {
                        WitnessDbError::TrieWitness(alloc::format!(
                            "storage anchor missing for {address}"
                        ))
                    })?;
                *self.last_read.borrow_mut() = LastRead {
                    root,
                    root_slot: slot_state,
                    hashed: hashed_words,
                    address: words,
                };
                (root, slot_state, hashed_words)
            }
        };

        if slot_state & VERIFIED_SLOT_BIT != 0 {
            let raw = (slot_state & !VERIFIED_SLOT_BIT) as usize;
            return Ok(if raw == 0 { None } else { Some(raw - 1) });
        }
        if words_eq(&root, &EMPTY_ROOT_WORDS) {
            self.storage_roots
                .borrow_mut()
                .set_verified_slot(&hashed_words, VERIFIED_SLOT_BIT);
            let mut last = self.last_read.borrow_mut();
            if words_eq(&last.address, &words) {
                last.root_slot = VERIFIED_SLOT_BIT;
            }
            return Ok(None);
        }
        let verified_slot = self
            .resolver
            .borrow_mut()
            .resolve_storage_root(slot_state as u32, root)?;
        let verified_state = (verified_slot as u64 + 1) | VERIFIED_SLOT_BIT;
        self.storage_roots
            .borrow_mut()
            .set_verified_slot(&hashed_words, verified_state);
        let mut last = self.last_read.borrow_mut();
        if words_eq(&last.address, &words) {
            last.root_slot = verified_state;
        }
        Ok(Some(verified_slot))
    }
}

impl StatelessTrie for SparseState {
    fn new(
        witness: &ExecutionWitness,
        pre_state_root: B256,
    ) -> Result<(Self, B256IndexMap<Bytecode>), StatelessTrieError> {
        let trusted = take_trusted_digests().filter(|(state_digests, code_hashes)| {
            state_digests.len() == witness.state.len() && code_hashes.len() == witness.codes.len()
        });

        let state = Self::from_witness(witness, pre_state_root, trusted.map(|(s, _)| s))?;

        let bytecode = match trusted {
            Some((_, code_hashes)) => code_hashes
                .iter()
                .zip(witness.codes.iter())
                .map(|(hash, code)| (B256::from(*hash), Bytecode::new_raw(code.clone())))
                .collect(),
            None => witness
                .codes
                .iter()
                .map(|code| (keccak256(code), Bytecode::new_raw(code.clone())))
                .collect(),
        };

        Ok((state, bytecode))
    }

    fn account(&self, address: Address) -> Result<Option<TrieAccount>, WitnessDbError> {
        let words = address_words(&address);
        let hashed_address = {
            let last = self.last_read.borrow();
            if words_eq(&last.address, &words) {
                AlignedB256::from_le_words(last.hashed)
            } else {
                hash_address_words(words, &self.address_hashes)
            }
        };
        let root_slot = match self.account_root {
            AccountRoot::Empty => return Ok(None),
            AccountRoot::Unresolved(root) => {
                return Err(WitnessDbError::TrieWitness(alloc::format!(
                    "account root {root} missing from witness"
                )));
            }
            AccountRoot::Resolved(slot) => slot,
        };
        let (account, hint_slot) = {
            let mut resolver = self.resolver.borrow_mut();
            match resolver.walk_from_slot(root_slot, &hashed_address.0)? {
                None => return Ok(None),
                Some((leaf_slot, range)) => {
                    let account = decode_trie_account_fast(&resolver.entry(leaf_slot)[range])?;
                    let hint = resolver.leaf_storage_root_hint(leaf_slot);
                    (account, hint)
                }
            }
        };
        let root = read_le_words_32_array(&account.storage_root.0);
        let init_slot_state = if words_eq(&root, &EMPTY_ROOT_WORDS) {
            if hint_slot != 0 {
                return Err(WitnessDbError::TrieWitness(alloc::format!(
                    "unexpected storage hint {hint_slot} for empty storage root"
                )));
            }
            VERIFIED_SLOT_BIT
        } else {
            u64::from(hint_slot)
        };
        let hashed_words = hashed_address.words();
        let slot_state =
            self.storage_roots
                .borrow_mut()
                .insert(hashed_words, root, init_slot_state);
        *self.last_read.borrow_mut() = LastRead {
            root,
            root_slot: slot_state,
            hashed: hashed_words,
            address: words,
        };
        Ok(Some(account))
    }

    fn storage(&self, address: Address, slot: U256) -> Result<U256, WitnessDbError> {
        let words = address_words(&address);
        let fast_state = {
            let last = self.last_read.borrow();
            if words_eq(&last.address, &words) {
                last.root_slot
            } else {
                0
            }
        };
        let root_slot = if fast_state & VERIFIED_SLOT_BIT != 0 {
            let raw = (fast_state & !VERIFIED_SLOT_BIT) as usize;
            if raw == 0 {
                return Ok(U256::ZERO);
            }
            raw - 1
        } else {
            let Some(slot) = self.resolve_storage_root_slow(address, words)? else {
                return Ok(U256::ZERO);
            };
            slot
        };

        let key = hash_slot(slot, &self.slot_hashes);
        Ok(self
            .resolver
            .borrow_mut()
            .walk_storage_from_slot(root_slot, &key.0)?
            .unwrap_or(U256::ZERO))
    }

    fn calculate_state_root(&mut self, state: HashedPostState) -> Result<B256, StatelessTrieError> {
        #[cfg(feature = "premeasure")]
        crate::premeasure::EXEC_END.record();

        let account_root_slot = match self.account_root {
            AccountRoot::Empty => None,
            AccountRoot::Unresolved(root) => {
                if state.accounts.is_empty() {
                    #[cfg(feature = "premeasure")]
                    crate::premeasure::PRE_STATE_HASH.record();
                    #[cfg(feature = "premeasure")]
                    crate::premeasure::POST_ROOT.record();
                    return Ok(root);
                }
                return Err(StatelessTrieError::WitnessRevealFailed {
                    pre_state_root: root,
                });
            }
            AccountRoot::Resolved(slot) => Some(slot),
        };
        let storage_roots = self.storage_roots.get_mut();
        let resolver = self.resolver.get_mut();

        let mut scratch = post_root::AlignedBuf::new();
        // `state.accounts` is a hash map: sorting keeps advice reads on legacy
        // inputs deterministic and provides the sorted order `compute_post_root` requires.
        let mut accounts: Vec<(u64, &B256, _)> = state
            .accounts
            .iter()
            .map(|(hashed_address, account)| {
                (key_sort_prefix(hashed_address), hashed_address, account)
            })
            .collect();
        let mut accounts_tmp = Vec::new();
        sort_hashed_entries(&mut accounts, &mut accounts_tmp);
        drop(accounts_tmp);

        let mut account_buf = Vec::with_capacity(accounts.len().saturating_mul(110));
        let mut account_updates = Vec::with_capacity(accounts.len());
        let mut slot_buf = Vec::new();
        let mut slot_updates = Vec::new();
        let mut slots_scratch: Vec<(u64, &B256, &U256)> = Vec::new();
        let mut slots_tmp: Vec<(u64, &B256, &U256)> = Vec::new();

        for (_, hashed_address, account) in accounts {
            let Some(account) = account else {
                account_updates.push(post_root::Update {
                    key: *hashed_address,
                    value: None,
                });
                continue;
            };

            let storage_root = match state.storages.get(hashed_address) {
                None => {
                    let (root_words, _) = lookup_pre_storage_anchor(
                        account_root_slot,
                        storage_roots,
                        resolver,
                        hashed_address,
                    )?;
                    b256_from_le_words(root_words)
                }
                Some(storage) => {
                    if storage.storage.is_empty() {
                        if storage.wiped {
                            EMPTY_ROOT_HASH
                        } else {
                            let (root_words, _) = lookup_pre_storage_anchor(
                                account_root_slot,
                                storage_roots,
                                resolver,
                                hashed_address,
                            )?;
                            b256_from_le_words(root_words)
                        }
                    } else {
                        let pre_slot = if storage.wiped {
                            None
                        } else {
                            let (root_words, slot_state) = lookup_pre_storage_anchor(
                                account_root_slot,
                                storage_roots,
                                resolver,
                                hashed_address,
                            )?;
                            if slot_state & VERIFIED_SLOT_BIT != 0 {
                                let raw = (slot_state & !VERIFIED_SLOT_BIT) as usize;
                                if raw == 0 {
                                    None
                                } else {
                                    Some(raw - 1)
                                }
                            } else if words_eq(&root_words, &EMPTY_ROOT_WORDS) {
                                None
                            } else {
                                Some(
                                    resolver
                                        .resolve_storage_root(slot_state as u32, root_words)
                                        .map_err(|_| {
                                            StatelessTrieError::StatelessStateRootCalculationFailed
                                        })?,
                                )
                            }
                        };

                        slots_scratch.clear();
                        slots_scratch.extend(
                            storage
                                .storage
                                .iter()
                                .map(|(k, v)| (key_sort_prefix(k), k, v)),
                        );
                        sort_hashed_entries(&mut slots_scratch, &mut slots_tmp);

                        slot_buf.clear();
                        slot_updates.clear();
                        slot_updates.reserve(slots_scratch.len());
                        slot_buf.reserve(slots_scratch.len().saturating_mul(33));

                        for &(_, hashed_key, value) in &slots_scratch {
                            if value.is_zero() {
                                slot_updates.push(post_root::Update {
                                    key: *hashed_key,
                                    value: None,
                                });
                            } else {
                                let start = slot_buf.len() as u32;
                                encode_nonzero_u256(*value, &mut slot_buf);
                                let end = slot_buf.len() as u32;
                                slot_updates.push(post_root::Update {
                                    key: *hashed_key,
                                    value: Some((start, end)),
                                });
                            }
                        }

                        resolver
                            .compute_post_root(pre_slot, &slot_updates, &slot_buf, &mut scratch)
                            .map_err(|_| StatelessTrieError::StatelessStateRootCalculationFailed)?
                    }
                }
            };

            let trie_account = TrieAccount {
                nonce: account.nonce,
                balance: account.balance,
                storage_root,
                code_hash: account.bytecode_hash.unwrap_or(KECCAK256_EMPTY),
            };
            let start = account_buf.len() as u32;
            encode_trie_account(&trie_account, &mut account_buf);
            let end = account_buf.len() as u32;
            account_updates.push(post_root::Update {
                key: *hashed_address,
                value: Some((start, end)),
            });
        }

        #[cfg(feature = "premeasure")]
        crate::premeasure::PRE_STATE_HASH.record();
        let root = resolver
            .compute_post_root(
                account_root_slot,
                &account_updates,
                &account_buf,
                &mut scratch,
            )
            .map_err(|_| StatelessTrieError::StatelessStateRootCalculationFailed)?;
        #[cfg(feature = "premeasure")]
        crate::premeasure::POST_ROOT.record();
        Ok(root)
    }
}

#[cfg(test)]
mod tests {
    extern crate std;

    use super::*;
    use crate::container::{
        validate_trie_index, TrieIndex, META_KIND_BRANCH, META_KIND_LEAF, META_KIND_SHIFT,
    };
    use alloc::collections::BTreeMap;
    use alloc::vec;
    use alloy_primitives::{map::B256Map, Bytes};
    use alloy_rlp::Encodable;
    use alloy_trie::{proof::ProofRetainer, HashBuilder, Nibbles};
    use reth_primitives_traits::Account;
    use reth_trie_common::HashedStorage;
    use zeth_mpt::{CachedTrie, DigestResolver};

    struct MapResolver(B256Map<Bytes>);

    impl MapResolver {
        fn from_witness(nodes: &[Bytes]) -> Self {
            let mut map = B256Map::with_capacity_and_hasher(nodes.len(), Default::default());
            for n in nodes {
                map.insert(keccak256(n), n.clone());
            }
            Self(map)
        }
    }

    impl DigestResolver for MapResolver {
        fn resolve(&mut self, digest: &B256) -> Option<&Bytes> {
            self.0.get(digest)
        }
    }

    fn rlp_leaf(key: &B256, value: &[u8]) -> Bytes {
        let mut hp = [0u8; 33];
        hp[0] = 0x20;
        hp[1..].copy_from_slice(key.as_slice());
        let p = alloy_rlp::encode(hp.as_slice());
        let v = alloy_rlp::encode(value);
        let mut out = Vec::new();
        alloy_rlp::Header {
            list: true,
            payload_length: p.len() + v.len(),
        }
        .encode(&mut out);
        out.extend_from_slice(&p);
        out.extend_from_slice(&v);
        Bytes::from(out)
    }

    fn build_trie(entries: &BTreeMap<B256, Vec<u8>>) -> (B256, Vec<Bytes>) {
        if entries.is_empty() {
            return (EMPTY_ROOT_HASH, Vec::new());
        }
        let targets: Vec<Nibbles> = entries.keys().map(Nibbles::unpack).collect();
        let mut hb = HashBuilder::default().with_proof_retainer(ProofRetainer::new(targets));
        for (k, v) in entries {
            hb.add_leaf(Nibbles::unpack(k), v);
        }
        let root = hb.root();
        let nodes = hb
            .take_proof_nodes()
            .into_nodes_sorted()
            .into_iter()
            .map(|(_, bytes)| bytes)
            .collect();
        (root, nodes)
    }

    fn encode_account(acct: &TrieAccount) -> Vec<u8> {
        let mut out = Vec::new();
        acct.encode(&mut out);
        out
    }

    fn encode_u256(v: U256) -> Vec<u8> {
        let mut out = Vec::new();
        v.encode(&mut out);
        out
    }

    fn zeth_mpt_post_root(
        pre_root: B256,
        witness: &[Bytes],
        post: &HashedPostState,
    ) -> Result<B256, ()> {
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let mut resolver = MapResolver::from_witness(witness);
            let mut acct_trie =
                CachedTrie::from_resolver_zc(pre_root, &mut resolver).map_err(|_| ())?;
            let mut accounts: Vec<_> = post.accounts.iter().collect();
            accounts.sort_unstable_by_key(|(k, _)| **k);
            let mut removed = Vec::new();
            for (hashed_addr, acct) in accounts {
                let Some(acct) = acct else {
                    removed.push(*hashed_addr);
                    continue;
                };
                let pre_storage_root = || -> Result<B256, ()> {
                    match acct_trie.get(hashed_addr) {
                        None => Ok(EMPTY_ROOT_HASH),
                        Some(raw) => {
                            let decoded: TrieAccount =
                                alloy_rlp::decode_exact(raw).map_err(|_| ())?;
                            Ok(decoded.storage_root)
                        }
                    }
                };
                let storage_root = match post.storages.get(hashed_addr) {
                    None => pre_storage_root()?,
                    Some(storage) => {
                        let mut st = if storage.wiped {
                            CachedTrie::default()
                        } else {
                            let anchor = pre_storage_root()?;
                            if anchor == EMPTY_ROOT_HASH {
                                CachedTrie::default()
                            } else {
                                CachedTrie::from_digest(anchor)
                            }
                        };
                        let mut slots: Vec<_> = storage.storage.iter().collect();
                        slots.sort_unstable_by_key(|(k, _)| **k);
                        for &(sk, sv) in &slots {
                            if !sv.is_zero() {
                                st.insert_with(sk, Bytes::from(encode_u256(*sv)), &mut resolver);
                            }
                        }
                        for &(sk, sv) in &slots {
                            if sv.is_zero() {
                                st.remove_with(sk, &mut resolver);
                            }
                        }
                        st.hash()
                    }
                };
                let trie_acct = TrieAccount {
                    nonce: acct.nonce,
                    balance: acct.balance,
                    storage_root,
                    code_hash: acct.bytecode_hash.unwrap_or(KECCAK256_EMPTY),
                };
                acct_trie.insert_with(
                    hashed_addr,
                    Bytes::from(encode_account(&trie_acct)),
                    &mut resolver,
                );
            }
            for hashed_addr in &removed {
                acct_trie.remove_with(hashed_addr, &mut resolver);
            }
            Ok(acct_trie.hash())
        }))
        .unwrap_or(Err(()))
    }

    #[test]
    fn empty_witness_with_nonempty_root_handles_noop_and_rejects_access() {
        let pre_state_root = B256::repeat_byte(0x42);
        let witness = ExecutionWitness::default();

        let (mut noop_state, _) =
            SparseState::new(&witness, pre_state_root).expect("unresolved root allowed");
        assert_eq!(
            noop_state
                .calculate_state_root(HashedPostState::default())
                .expect("empty post state returns parent root"),
            pre_state_root
        );

        let (mut read_state, _) =
            SparseState::new(&witness, pre_state_root).expect("unresolved root allowed");
        assert!(read_state.account(Address::repeat_byte(0x11)).is_err());

        let mut non_empty = HashedPostState::default();
        non_empty.accounts.insert(
            keccak256(Address::repeat_byte(0x11)),
            Some(Account {
                nonce: 1,
                balance: U256::from(1u64),
                bytecode_hash: None,
            }),
        );
        assert!(matches!(
            read_state.calculate_state_root(non_empty),
            Err(StatelessTrieError::WitnessRevealFailed {
                pre_state_root: r
            }) if r == pre_state_root
        ));
    }

    #[test]
    fn storage_trie_collapse_to_empty_and_destroy_recreate_match_zeth_mpt() {
        let addr_a = Address::repeat_byte(0x22);
        let addr_b = Address::repeat_byte(0x33);
        let ha = keccak256(addr_a);
        let hb = keccak256(addr_b);
        assert_ne!(ha[0] >> 4, hb[0] >> 4);

        let s1 = U256::from(1u64);
        let hs1 = keccak256(s1.to_be_bytes::<32>());
        let s2 = (2u64..1000)
            .map(U256::from)
            .find(|s| keccak256(s.to_be_bytes::<32>())[0] >> 4 != hs1[0] >> 4)
            .unwrap();
        let s3 = U256::from(3u64);
        let s_new = U256::from(9u64);
        let hs2 = keccak256(s2.to_be_bytes::<32>());
        let hs3 = keccak256(s3.to_be_bytes::<32>());
        let hs_new = keccak256(s_new.to_be_bytes::<32>());

        let stor_a_map = BTreeMap::from([
            (hs1, encode_u256(U256::from(11u64))),
            (hs2, encode_u256(U256::from(22u64))),
        ]);
        let (stor_a_root, stor_a_nodes) = build_trie(&stor_a_map);
        let stor_b_map = BTreeMap::from([(hs3, encode_u256(U256::from(33u64)))]);
        let (stor_b_root, stor_b_nodes) = build_trie(&stor_b_map);

        let acct_a = TrieAccount {
            nonce: 5,
            balance: U256::from(100u64),
            storage_root: stor_a_root,
            code_hash: KECCAK256_EMPTY,
        };
        let acct_b = TrieAccount {
            nonce: 2,
            balance: U256::from(50u64),
            storage_root: stor_b_root,
            code_hash: KECCAK256_EMPTY,
        };
        let acct_map =
            BTreeMap::from([(ha, encode_account(&acct_a)), (hb, encode_account(&acct_b))]);
        let (pre_root, acct_nodes) = build_trie(&acct_map);

        let mut all_nodes = acct_nodes.clone();
        all_nodes.extend(stor_a_nodes.iter().cloned());
        all_nodes.extend(stor_b_nodes.iter().cloned());
        let full_witness = ExecutionWitness {
            state: all_nodes.clone(),
            ..Default::default()
        };

        let (na, nb) = ((ha[0] >> 4) as usize, (hb[0] >> 4) as usize);
        let (ns1, ns2) = ((hs1[0] >> 4) as usize, (hs2[0] >> 4) as usize);
        let (acct_a_slot, acct_b_slot) = if na < nb { (1u32, 2u32) } else { (2u32, 1u32) };
        let mut node_meta = vec![0u64; all_nodes.len()];
        let mut edges = Vec::new();
        node_meta[0] =
            (META_KIND_BRANCH << META_KIND_SHIFT) | u64::from((1u16 << na) | (1u16 << nb));
        edges.push(2);
        edges.push(3);
        node_meta[acct_a_slot as usize] = (META_KIND_LEAF << META_KIND_SHIFT) | 4;
        node_meta[acct_b_slot as usize] = (META_KIND_LEAF << META_KIND_SHIFT) | 7;
        node_meta[3] = (META_KIND_BRANCH << META_KIND_SHIFT)
            | (2u64 << 16)
            | u64::from((1u16 << ns1) | (1u16 << ns2));
        edges.push(5);
        edges.push(6);
        node_meta[4] = META_KIND_LEAF << META_KIND_SHIFT;
        node_meta[5] = META_KIND_LEAF << META_KIND_SHIFT;
        node_meta[6] = META_KIND_LEAF << META_KIND_SHIFT;
        let valid_index = TrieIndex {
            account_root_slot: 1,
            node_meta,
            edges,
        };
        assert!(validate_trie_index(
            valid_index.account_root_slot,
            &valid_index.node_meta,
            &valid_index.edges
        )
        .is_ok());

        let run_both_modes = |witness: &ExecutionWitness,
                              idx: Option<&TrieIndex>,
                              do_reads: bool,
                              post: &HashedPostState| {
            let expected = zeth_mpt_post_root(pre_root, &witness.state, post).unwrap();
            let (mut legacy_state, _) = SparseState::new(witness, pre_root).unwrap();
            if do_reads {
                assert_eq!(legacy_state.account(addr_a).unwrap(), Some(acct_a));
                assert_eq!(legacy_state.storage(addr_a, s1).unwrap(), U256::from(11u64));
                assert_eq!(legacy_state.storage(addr_a, s2).unwrap(), U256::from(22u64));
            }
            assert_eq!(
                legacy_state.calculate_state_root(post.clone()).unwrap(),
                expected
            );
            if let Some(index) = idx {
                let fp = crate::container::StateFingerprint::of_bytes(&witness.state);
                stash_trie_index(fp, index.clone());
                let (mut idx_state, _) = SparseState::new(witness, pre_root).unwrap();
                if do_reads {
                    assert_eq!(idx_state.account(addr_a).unwrap(), Some(acct_a));
                    assert_eq!(idx_state.storage(addr_a, s1).unwrap(), U256::from(11u64));
                    assert_eq!(idx_state.storage(addr_a, s2).unwrap(), U256::from(22u64));
                }
                assert_eq!(
                    idx_state.calculate_state_root(post.clone()).unwrap(),
                    expected
                );
            }
            expected
        };

        let mut collapse_post = HashedPostState::default();
        collapse_post.accounts.insert(
            ha,
            Some(Account {
                nonce: 6,
                balance: U256::from(100u64),
                bytecode_hash: None,
            }),
        );
        collapse_post.accounts.insert(
            hb,
            Some(Account {
                nonce: 3,
                balance: U256::from(50u64),
                bytecode_hash: None,
            }),
        );
        let mut sa_del = HashedStorage::new(false);
        sa_del.storage.insert(hs1, U256::ZERO);
        sa_del.storage.insert(hs2, U256::ZERO);
        collapse_post.storages.insert(ha, sa_del);
        let mut sb_del = HashedStorage::new(false);
        sb_del.storage.insert(hs3, U256::ZERO);
        collapse_post.storages.insert(hb, sb_del);

        let expected_empty_stor_acct_map = BTreeMap::from([
            (
                ha,
                encode_account(&TrieAccount {
                    nonce: 6,
                    balance: U256::from(100u64),
                    storage_root: EMPTY_ROOT_HASH,
                    code_hash: KECCAK256_EMPTY,
                }),
            ),
            (
                hb,
                encode_account(&TrieAccount {
                    nonce: 3,
                    balance: U256::from(50u64),
                    storage_root: EMPTY_ROOT_HASH,
                    code_hash: KECCAK256_EMPTY,
                }),
            ),
        ]);
        let (expected_collapse_root, _) = build_trie(&expected_empty_stor_acct_map);
        assert_eq!(
            run_both_modes(&full_witness, Some(&valid_index), true, &collapse_post),
            expected_collapse_root
        );

        let mut missing_sibling_nodes = acct_nodes.clone();
        missing_sibling_nodes.push(stor_a_nodes[0].clone());
        let s1_leaf_idx = if ns1 < ns2 { 1 } else { 2 };
        missing_sibling_nodes.push(stor_a_nodes[s1_leaf_idx].clone());
        let missing_witness = ExecutionWitness {
            state: missing_sibling_nodes,
            ..Default::default()
        };
        let mut del_one_post = HashedPostState::default();
        del_one_post.accounts.insert(
            ha,
            Some(Account {
                nonce: 6,
                balance: U256::from(100u64),
                bytecode_hash: None,
            }),
        );
        let mut sa_del_one = HashedStorage::new(false);
        sa_del_one.storage.insert(hs1, U256::ZERO);
        del_one_post.storages.insert(ha, sa_del_one);
        assert!(zeth_mpt_post_root(pre_root, &missing_witness.state, &del_one_post).is_err());
        let res = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            let (mut s, _) = SparseState::new(&missing_witness, pre_root).unwrap();
            s.calculate_state_root(del_one_post)
        }));
        assert!(matches!(res, Err(_) | Ok(Err(_))));

        for zero_entry in [false, true] {
            let mut wipe_empty = HashedPostState::default();
            wipe_empty.accounts.insert(
                ha,
                Some(Account {
                    nonce: 1,
                    balance: U256::from(7u64),
                    bytecode_hash: None,
                }),
            );
            let mut wiped = HashedStorage::new(true);
            if zero_entry {
                wiped.storage.insert(hs1, U256::ZERO);
            }
            wipe_empty.storages.insert(ha, wiped);
            let expected_map = BTreeMap::from([
                (
                    ha,
                    encode_account(&TrieAccount {
                        nonce: 1,
                        balance: U256::from(7u64),
                        storage_root: EMPTY_ROOT_HASH,
                        code_hash: KECCAK256_EMPTY,
                    }),
                ),
                (hb, encode_account(&acct_b)),
            ]);
            let (expected_root, _) = build_trie(&expected_map);
            assert_eq!(
                run_both_modes(&full_witness, Some(&valid_index), true, &wipe_empty),
                expected_root
            );
        }

        let acct_only_witness = ExecutionWitness {
            state: acct_nodes,
            ..Default::default()
        };
        let acct_only_index = TrieIndex {
            account_root_slot: 1,
            node_meta: vec![
                (META_KIND_BRANCH << META_KIND_SHIFT) | u64::from((1u16 << na) | (1u16 << nb)),
                META_KIND_LEAF << META_KIND_SHIFT,
                META_KIND_LEAF << META_KIND_SHIFT,
            ],
            edges: vec![2, 3],
        };
        assert!(validate_trie_index(
            acct_only_index.account_root_slot,
            &acct_only_index.node_meta,
            &acct_only_index.edges
        )
        .is_ok());
        let mut wipe_recreate = HashedPostState::default();
        wipe_recreate.accounts.insert(
            ha,
            Some(Account {
                nonce: 1,
                balance: U256::from(9u64),
                bytecode_hash: None,
            }),
        );
        let mut new_stor = HashedStorage::new(true);
        new_stor.storage.insert(hs_new, U256::from(99u64));
        new_stor.storage.insert(hs1, U256::ZERO);
        wipe_recreate.storages.insert(ha, new_stor);
        let (new_stor_root, _) =
            build_trie(&BTreeMap::from([(hs_new, encode_u256(U256::from(99u64)))]));
        let (expected_recreate_root, _) = build_trie(&BTreeMap::from([
            (
                ha,
                encode_account(&TrieAccount {
                    nonce: 1,
                    balance: U256::from(9u64),
                    storage_root: new_stor_root,
                    code_hash: KECCAK256_EMPTY,
                }),
            ),
            (hb, encode_account(&acct_b)),
        ]));
        assert_eq!(
            run_both_modes(
                &acct_only_witness,
                Some(&acct_only_index),
                false,
                &wipe_recreate
            ),
            expected_recreate_root
        );

        let mut destroy_all = HashedPostState::default();
        destroy_all.accounts.insert(ha, None);
        destroy_all.accounts.insert(hb, None);
        assert_eq!(
            run_both_modes(&full_witness, Some(&valid_index), false, &destroy_all),
            EMPTY_ROOT_HASH
        );
    }

    #[test]
    fn rejects_malformed_leaf_values_and_missing_storage_anchor() {
        let addr = Address::repeat_byte(0x44);
        let hashed_addr = keccak256(addr);
        let empty_root_rlp = alloy_rlp::encode(EMPTY_ROOT_HASH.as_slice());
        let empty_code_rlp = alloy_rlp::encode(KECCAK256_EMPTY.as_slice());

        let rlp_list_raw = |items: &[Vec<u8>]| -> Vec<u8> {
            let plen: usize = items.iter().map(Vec::len).sum();
            let mut out = Vec::with_capacity(plen + 4);
            alloy_rlp::Header {
                list: true,
                payload_length: plen,
            }
            .encode(&mut out);
            for item in items {
                out.extend_from_slice(item);
            }
            out
        };

        let valid_acct = TrieAccount {
            nonce: 1,
            balance: U256::ZERO,
            storage_root: EMPTY_ROOT_HASH,
            code_hash: KECCAK256_EMPTY,
        };
        let valid_acct_bytes = encode_account(&valid_acct);
        assert_eq!(valid_acct_bytes[0], 0xf8);
        let mut trailing_acct = valid_acct_bytes.clone();
        trailing_acct.push(0x00);
        let mut leading_zero_hdr_acct = vec![
            0xf9,
            0x00,
            u8::try_from(valid_acct_bytes.len() - 2).unwrap(),
        ];
        leading_zero_hdr_acct.extend_from_slice(&valid_acct_bytes[2..]);

        let bad_accounts: [Vec<u8>; 8] = [
            vec![0xc1, 0x01],
            rlp_list_raw(&[
                vec![0x00],
                vec![0x80],
                empty_root_rlp.clone(),
                empty_code_rlp.clone(),
            ]),
            rlp_list_raw(&[
                vec![0x01],
                vec![0x82, 0x00, 0x01],
                empty_root_rlp.clone(),
                empty_code_rlp.clone(),
            ]),
            rlp_list_raw(&[vec![0x01], vec![0x80], empty_root_rlp.clone()]),
            rlp_list_raw(&[
                vec![0x01],
                vec![0x80],
                empty_root_rlp.clone(),
                empty_code_rlp.clone(),
                vec![0x80],
            ]),
            rlp_list_raw(&[
                vec![0x01],
                vec![0x80],
                alloy_rlp::encode(&EMPTY_ROOT_HASH.as_slice()[..31]),
                empty_code_rlp,
            ]),
            trailing_acct,
            leading_zero_hdr_acct,
        ];

        for bad_acct in &bad_accounts {
            assert!(alloy_rlp::decode_exact::<TrieAccount>(bad_acct).is_err());
            let bad_acct_leaf = rlp_leaf(&hashed_addr, bad_acct);
            let acct_root = keccak256(&bad_acct_leaf);
            let w = ExecutionWitness {
                state: vec![bad_acct_leaf],
                ..Default::default()
            };
            let (mut state, _) = SparseState::new(&w, acct_root).unwrap();
            assert!(state.account(addr).is_err());
            assert!(state.storage(addr, U256::from(1u64)).is_err());
            let mut post = HashedPostState::default();
            post.accounts.insert(
                hashed_addr,
                Some(Account {
                    nonce: 2,
                    balance: U256::from(1u64),
                    bytecode_hash: None,
                }),
            );
            assert!(zeth_mpt_post_root(acct_root, &w.state, &post).is_err());
            assert!(state.calculate_state_root(post).is_err());
        }

        let mut short_hp = [0u8; 33];
        short_hp[0] = 0x20;
        short_hp[1..].copy_from_slice(hashed_addr.as_slice());
        let p = alloy_rlp::encode(short_hp.as_slice());
        let non_canon_leaf = {
            let v = [0x81u8, 0x05];
            let mut out = Vec::new();
            alloy_rlp::Header {
                list: true,
                payload_length: p.len() + v.len(),
            }
            .encode(&mut out);
            out.extend_from_slice(&p);
            out.extend_from_slice(&v);
            Bytes::from(out)
        };
        let non_minimal_hdr_leaf = {
            let mut out = vec![0xf8, u8::try_from(p.len() + 1).unwrap()];
            out.extend_from_slice(&p);
            out.push(0x01);
            Bytes::from(out)
        };
        let mut trailing_leaf = rlp_leaf(&hashed_addr, &valid_acct_bytes).to_vec();
        trailing_leaf.push(0x00);
        for bad_node in [
            non_canon_leaf,
            non_minimal_hdr_leaf.clone(),
            Bytes::from(trailing_leaf),
        ] {
            let root = keccak256(&bad_node);
            let w = ExecutionWitness {
                state: vec![bad_node],
                ..Default::default()
            };
            let mut map_res = MapResolver::from_witness(&w.state);
            assert!(CachedTrie::from_resolver_zc(root, &mut map_res).is_err());
            assert!(SparseState::new(&w, root).is_err());
        }

        let bad_stor_root = keccak256(&non_minimal_hdr_leaf);
        let bad_stor_acct = TrieAccount {
            nonce: 1,
            balance: U256::ZERO,
            storage_root: bad_stor_root,
            code_hash: KECCAK256_EMPTY,
        };
        let bad_stor_acct_leaf = rlp_leaf(&hashed_addr, &encode_account(&bad_stor_acct));
        let bad_stor_state_root = keccak256(&bad_stor_acct_leaf);
        let w_bad_stor = ExecutionWitness {
            state: vec![bad_stor_acct_leaf, non_minimal_hdr_leaf],
            ..Default::default()
        };
        let (state_bad_stor, _) = SparseState::new(&w_bad_stor, bad_stor_state_root).unwrap();
        assert_eq!(state_bad_stor.account(addr).unwrap(), Some(bad_stor_acct));
        assert!(state_bad_stor.storage(addr, U256::from(1u64)).is_err());

        let slot = U256::from(7u64);
        let hashed_slot = keccak256(slot.to_be_bytes::<32>());
        let mut overlong_u256 = vec![0xa1];
        overlong_u256.extend_from_slice(&[1u8; 33]);
        let bad_slot_vals: [Vec<u8>; 6] = [
            vec![0x00],
            vec![0x81, 0x01],
            vec![0x82, 0x00, 0x01],
            vec![0x01, 0x02],
            vec![0xc1, 0x01],
            overlong_u256,
        ];
        for bad_val in &bad_slot_vals {
            assert!(alloy_rlp::decode_exact::<U256>(bad_val).is_err());
            let bad_slot_leaf = rlp_leaf(&hashed_slot, bad_val);
            let stor_root = keccak256(&bad_slot_leaf);
            let acct = TrieAccount {
                nonce: 1,
                balance: U256::ZERO,
                storage_root: stor_root,
                code_hash: KECCAK256_EMPTY,
            };
            let acct_leaf = rlp_leaf(&hashed_addr, &encode_account(&acct));
            let root = keccak256(&acct_leaf);
            let w2 = ExecutionWitness {
                state: vec![acct_leaf, bad_slot_leaf],
                ..Default::default()
            };
            let (state2, _) = SparseState::new(&w2, root).unwrap();
            assert_eq!(state2.account(addr).unwrap(), Some(acct));
            assert!(state2.storage(addr, slot).is_err());
        }
    }

    #[test]
    fn fast_account_and_u256_rlp_match_alloy() {
        let nonces = [0u64, 1, 0x7f, 0x80, 0xff, 0x100, u64::MAX];
        let balances = [
            U256::ZERO,
            U256::from(1u64),
            U256::from(0x7fu64),
            U256::from(0x80u64),
            U256::from(u64::MAX),
            U256::from_limbs([0, 1, 0, 0]),
            U256::MAX,
        ];
        for nonce in nonces {
            for balance in balances {
                if !balance.is_zero() {
                    let mut fast_u256 = Vec::new();
                    encode_nonzero_u256(balance, &mut fast_u256);
                    assert_eq!(fast_u256, alloy_rlp::encode(balance));
                }
                let acct = TrieAccount {
                    nonce,
                    balance,
                    storage_root: B256::repeat_byte(0xaa),
                    code_hash: B256::repeat_byte(0xbb),
                };
                let expected = encode_account(&acct);
                let mut fast_enc = Vec::new();
                encode_trie_account(&acct, &mut fast_enc);
                assert_eq!(fast_enc, expected);
                assert_eq!(decode_trie_account_fast(&expected), Ok(acct));
            }
        }
        let valid = encode_account(&TrieAccount {
            nonce: 1,
            balance: U256::from(2u64),
            storage_root: EMPTY_ROOT_HASH,
            code_hash: KECCAK256_EMPTY,
        });
        let with_nonce = |nonce_bytes: &[u8]| {
            let mut out = Vec::with_capacity(valid.len() - 1 + nonce_bytes.len());
            out.push(0xf8);
            out.push((valid.len() - 3 + nonce_bytes.len()) as u8);
            out.extend_from_slice(nonce_bytes);
            out.extend_from_slice(&valid[3..]);
            out
        };
        let mut non_canon_nonce = valid.clone();
        non_canon_nonce[2] = 0x00;
        let non_canon_short_nonce = with_nonce(&[0x81, 0x01]);
        let leading_zero_nonce = with_nonce(&[0x82, 0x00, 0x80]);
        let overlong_nonce = with_nonce(&[0x89, 0x01, 0, 0, 0, 0, 0, 0, 0, 0]);
        let mut non_canon_bal = valid.clone();
        non_canon_bal[3] = 0x00;
        let mut bad_storage_tag = valid.clone();
        bad_storage_tag[4] = 0x9f;
        let mut bad_code_tag = valid.clone();
        bad_code_tag[valid.len() - 33] = 0x9f;
        let mut trailing = valid.clone();
        trailing.push(0x00);
        for bad in [
            &non_canon_nonce,
            &non_canon_short_nonce,
            &leading_zero_nonce,
            &overlong_nonce,
            &non_canon_bal,
            &bad_storage_tag,
            &bad_code_tag,
            &trailing,
        ] {
            assert!(alloy_rlp::decode_exact::<TrieAccount>(bad).is_err());
            assert!(decode_trie_account_fast(bad).is_err());
        }
    }

    #[test]
    fn sort_hashed_entries_matches_std_sort_across_regimes() {
        let keys: Vec<B256> = (0..300usize)
            .map(|i| {
                let mut k = keccak256((i as u64).to_le_bytes());
                if i % 5 == 0 {
                    k.0[..8].copy_from_slice(&[0x42; 8]);
                }
                k
            })
            .collect();
        let mut tmp = Vec::new();
        for n in [0usize, 1, 2, 16, 17, 64, 80, 81, 300, 40, 200] {
            let mut got: Vec<(u64, &B256, usize)> = keys[..n]
                .iter()
                .enumerate()
                .map(|(i, k)| (key_sort_prefix(k), k, i))
                .collect();
            let mut want = got.clone();
            sort_hashed_entries(&mut got, &mut tmp);
            want.sort_unstable_by(|a, b| a.1.cmp(b.1));
            assert_eq!(got, want, "mismatch for n={n}");
        }
    }
}
