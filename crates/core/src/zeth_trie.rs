//! Vendored from paradigmxyz/stateless `crates/tries/src/zeth.rs` @ 6e55612
//! (zeth-backed sparse MPT; Copyright 2025 RISC Zero, Inc., Apache-2.0).
//!
//! jeth modifications:
//! - Execution reads (`account`, `storage`) walk pre-indexed flat witness slots
//!   lazily without eagerly materializing an account `CachedTrie`; post-state
//!   root hashing runs through `zeth-mpt::CachedTrie` on dirty paths only.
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

use crate::keccak_memo::{
    address_words, hash_address, hash_address_words, hash_slot, hashed_post_state, AddressMemo,
    AlignedB256, LastRead, SlotMemo,
};
use crate::resolver::{
    b256_from_le_words, words_eq, AccountRoot, WitnessResolver, EMPTY_ROOT_WORDS,
};
use alloc::vec::Vec;
use alloy_primitives::{keccak256, map::B256IndexMap, Address, B256, KECCAK256_EMPTY, U256};
use alloy_rpc_types_debug::ExecutionWitness;
use alloy_trie::TrieAccount;
use core::cell::RefCell;
use reth_evm::revm::database::BundleAccount;
use reth_trie_common::HashedPostState;
use revm_bytecode::Bytecode;
use tries::{StatelessTrie, StatelessTrieError, WitnessDbError};
use zeth_mpt::{le_words_32, CachedTrie};

const VERIFIED_SLOT_BIT: u64 = 1u64 << 63;

/// Pre-computed digests: (state trie node keccaks, bytecode keccaks), in
/// witness order. Set by the guest from trusted advice before validation.
type TrustedDigests = (&'static [[u8; 32]], &'static [[u8; 32]]);

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
mod trusted_digests {
    use super::TrustedDigests;

    static mut TRUSTED_DIGESTS: Option<TrustedDigests> = None;

    pub(super) fn set(digests: TrustedDigests) {
        // SAFETY: bare-metal riscv64 guests (`target_os = "none"`) are
        // single-hart with no interrupts or threads.
        unsafe {
            *core::ptr::addr_of_mut!(TRUSTED_DIGESTS) = Some(digests);
        }
    }

    pub(super) fn take() -> Option<TrustedDigests> {
        // SAFETY: bare-metal riscv64 guests (`target_os = "none"`) are
        // single-hart with no interrupts or threads.
        unsafe { core::ptr::replace(core::ptr::addr_of_mut!(TRUSTED_DIGESTS), None) }
    }
}

#[cfg(all(
    not(all(target_arch = "riscv64", target_os = "none")),
    any(feature = "std", test)
))]
mod trusted_digests {
    extern crate std;

    use super::TrustedDigests;
    use core::cell::Cell;

    std::thread_local! {
        static TRUSTED_DIGESTS: Cell<Option<TrustedDigests>> = const { Cell::new(None) };
    }

    pub(super) fn set(digests: TrustedDigests) {
        TRUSTED_DIGESTS.with(|slot| slot.set(Some(digests)));
    }

    pub(super) fn take() -> Option<TrustedDigests> {
        TRUSTED_DIGESTS.with(Cell::take)
    }
}

#[cfg(all(
    not(all(target_arch = "riscv64", target_os = "none")),
    not(any(feature = "std", test))
))]
mod trusted_digests {
    use super::TrustedDigests;
    use core::cell::UnsafeCell;
    use core::sync::atomic::{AtomicBool, Ordering};

    struct TrustedSlot {
        locked: AtomicBool,
        value: UnsafeCell<Option<TrustedDigests>>,
    }

    // SAFETY: all accesses to `value` happen while holding the `locked` spinlock.
    unsafe impl Sync for TrustedSlot {}

    static TRUSTED_DIGESTS: TrustedSlot = TrustedSlot {
        locked: AtomicBool::new(false),
        value: UnsafeCell::new(None),
    };

    fn with_slot<R>(f: impl FnOnce(&mut Option<TrustedDigests>) -> R) -> R {
        while TRUSTED_DIGESTS
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        // SAFETY: `locked` is held exclusively by the current thread.
        let result = f(unsafe { &mut *TRUSTED_DIGESTS.value.get() });
        TRUSTED_DIGESTS.locked.store(false, Ordering::Release);
        result
    }

    pub(super) fn set(digests: TrustedDigests) {
        with_slot(|slot| *slot = Some(digests));
    }

    pub(super) fn take() -> Option<TrustedDigests> {
        with_slot(Option::take)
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
    trusted_digests::set((state, codes));
}

fn take_trusted_digests() -> Option<TrustedDigests> {
    trusted_digests::take()
}

/// Freeze each completed encoding while retaining the unused slab tail.
/// BytesMut's split/freeze API owns the shared backing allocation; subsequent
/// writes cannot mutate the immutable Bytes already installed in trie leaves.
fn encode_trie_value<const MAX: usize>(
    value: &impl alloy_rlp::Encodable,
    slab: &mut alloy_primitives::bytes::BytesMut,
) -> alloy_primitives::Bytes {
    let old_len = slab.len();
    slab.reserve(MAX);
    let mut remaining = &mut slab.spare_capacity_mut()[..MAX];
    value.encode(&mut remaining);
    let written = MAX - remaining.len();
    // SAFETY: BufMut advances only over bytes initialized by the encoder.
    // reserve provided the whole bounded view, and the old prefix stays live.
    unsafe {
        slab.set_len(old_len + written);
    }
    slab.split().freeze().into()
}

#[derive(Debug, Clone, Copy)]
#[repr(C)]
struct StorageAnchor {
    live: u64,
    /// `0` = no hint, `1..VERIFIED_SLOT_BIT` = unverified 1-based slot hint,
    /// `>= VERIFIED_SLOT_BIT` = verified `(slot + 1) | VERIFIED_SLOT_BIT`.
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
        Self::with_slots(expected.next_power_of_two().max(64))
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
    fn insert(&mut self, key: [u64; 4], root: [u64; 4], hint_slot: u32) -> u64 {
        let mask = self.entries.len() - 1;
        let mut i = self.bucket(&key);
        loop {
            let entry = &mut self.entries[i];
            if entry.live == 0 {
                let slot_state = u64::from(hint_slot);
                *entry = StorageAnchor {
                    live: 1,
                    slot_state,
                    key,
                    root,
                };
                self.len += 1;
                if 10 * self.len > 7 * self.entries.len() {
                    self.grow();
                }
                return slot_state;
            }
            if words_eq(&entry.key, &key) {
                if entry.slot_state & VERIFIED_SLOT_BIT == 0 && hint_slot != 0 {
                    entry.slot_state = u64::from(hint_slot);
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
/// Execution reads walk pre-indexed slot descriptors without materializing an
/// account `CachedTrie`; `calculate_state_root` hashes dirty account and
/// storage paths through `zeth-mpt::CachedTrie`.
#[derive(Debug, Clone)]
pub struct SparseState {
    pre_state_root: B256,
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
            pre_state_root,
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

fn lookup_pre_storage_anchor(
    account_root_slot: Option<usize>,
    storage_roots: &StorageAnchorMap,
    resolver: &mut WitnessResolver,
    hashed_address: &B256,
) -> Result<[u64; 4], StatelessTrieError> {
    let key_words = le_words_32(hashed_address.as_slice());
    if let Some((root, _)) = storage_roots.get(&key_words) {
        return Ok(root);
    }
    let Some(root_slot) = account_root_slot else {
        return Ok(EMPTY_ROOT_WORDS);
    };
    let walked = resolver
        .walk_from_slot(root_slot, hashed_address)
        .map_err(|_| StatelessTrieError::StatelessStateRootCalculationFailed)?;
    let Some((leaf_slot, range)) = walked else {
        return Ok(EMPTY_ROOT_WORDS);
    };
    let account: TrieAccount = alloy_rlp::decode_exact(&resolver.entry(leaf_slot)[range])
        .map_err(|_| StatelessTrieError::StatelessStateRootCalculationFailed)?;
    let root = le_words_32(account.storage_root.as_slice());
    let hint = resolver.leaf_storage_root_hint(leaf_slot);
    if hint != 0 && words_eq(&root, &EMPTY_ROOT_WORDS) {
        return Err(StatelessTrieError::StatelessStateRootCalculationFailed);
    }
    Ok(root)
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
                    let account: TrieAccount =
                        alloy_rlp::decode_exact(&resolver.entry(leaf_slot)[range])?;
                    let hint = resolver.leaf_storage_root_hint(leaf_slot);
                    (account, hint)
                }
            }
        };
        let root = le_words_32(account.storage_root.as_slice());
        if hint_slot != 0 && words_eq(&root, &EMPTY_ROOT_WORDS) {
            return Err(WitnessDbError::TrieWitness(alloc::format!(
                "unexpected storage hint {hint_slot} for empty storage root"
            )));
        }
        let hashed_words = hashed_address.words();
        let slot_state = self
            .storage_roots
            .borrow_mut()
            .insert(hashed_words, root, hint_slot);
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
        let cached = {
            let last = self.last_read.borrow();
            words_eq(&last.address, &words).then_some((last.root, last.root_slot, last.hashed))
        };
        let (root, slot_state, hashed_words) = if let Some(cached) = cached {
            cached
        } else {
            let hashed = hash_address_words(words, &self.address_hashes);
            let hashed_words = hashed.words();
            let (root, slot_state) =
                self.storage_roots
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
        };

        let root_slot = if slot_state & VERIFIED_SLOT_BIT != 0 {
            (slot_state & !VERIFIED_SLOT_BIT) as usize - 1
        } else {
            if words_eq(&root, &EMPTY_ROOT_WORDS) {
                return Ok(U256::ZERO);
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
            verified_slot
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
        if state.accounts.is_empty() {
            #[cfg(feature = "premeasure")]
            crate::premeasure::PRE_STATE_HASH.record();
            #[cfg(feature = "premeasure")]
            crate::premeasure::POST_ROOT.record();
            return Ok(self.pre_state_root);
        }

        let storage_roots = self.storage_roots.get_mut();
        let resolver = self.resolver.get_mut();

        let slots = state
            .storages
            .values()
            .try_fold(0usize, |n, storage| n.checked_add(storage.storage.len()));
        let capacity = slots
            .and_then(|n| n.checked_mul(33))
            .and_then(|n| {
                state
                    .accounts
                    .len()
                    .checked_mul(110)
                    .and_then(|a| n.checked_add(a))
            })
            .unwrap_or(0);
        let mut encoded_values = alloy_primitives::bytes::BytesMut::with_capacity(capacity);
        let mut removed_accounts = Vec::new();
        // `state.accounts` is a foldhash HashMap: sort so advice reads in
        // `zeth-mpt` stay deterministic between pass 1 and the proven guest.
        let mut accounts: Vec<_> = state.accounts.iter().collect();
        accounts.sort_unstable_by_key(|(hashed_address, _)| **hashed_address);

        let mut state_trie = CachedTrie::from_digest(self.pre_state_root);
        for (hashed_address, account) in accounts {
            let Some(account) = account else {
                removed_accounts.push(*hashed_address);
                continue;
            };

            let storage_root = match state.storages.get(hashed_address) {
                None => {
                    let root_words = lookup_pre_storage_anchor(
                        account_root_slot,
                        storage_roots,
                        resolver,
                        hashed_address,
                    )?;
                    b256_from_le_words(root_words)
                }
                Some(storage) => {
                    let mut storage_trie = if storage.wiped {
                        CachedTrie::default()
                    } else {
                        let root_words = lookup_pre_storage_anchor(
                            account_root_slot,
                            storage_roots,
                            resolver,
                            hashed_address,
                        )?;
                        CachedTrie::from_digest(b256_from_le_words(root_words))
                    };

                    let mut slots: Vec<_> = storage.storage.iter().collect();
                    slots.sort_unstable_by_key(|(hashed_key, _)| *hashed_key);
                    for &(hashed_key, value) in &slots {
                        if !value.is_zero() {
                            storage_trie.insert_with(
                                hashed_key,
                                encode_trie_value::<33>(value, &mut encoded_values),
                                resolver,
                            );
                        }
                    }
                    // Removals run after insertions so unresolved siblings do not collapse early.
                    for &(hashed_key, value) in &slots {
                        if value.is_zero() {
                            storage_trie.remove_with(hashed_key, resolver);
                        }
                    }

                    storage_trie.hash()
                }
            };

            let account = TrieAccount {
                nonce: account.nonce,
                balance: account.balance,
                storage_root,
                code_hash: account.bytecode_hash.unwrap_or(KECCAK256_EMPTY),
            };
            state_trie.insert_with(
                *hashed_address,
                encode_trie_value::<110>(&account, &mut encoded_values),
                resolver,
            );
        }
        for hashed_address in &removed_accounts {
            state_trie.remove_with(hashed_address, resolver);
        }

        #[cfg(feature = "premeasure")]
        crate::premeasure::PRE_STATE_HASH.record();
        let root = state_trie.hash();
        #[cfg(feature = "premeasure")]
        crate::premeasure::POST_ROOT.record();
        Ok(root)
    }
}

#[cfg(test)]
mod encoding_slab_tests {
    use super::*;
    use alloy_primitives::{bytes::BytesMut, keccak256};

    #[test]
    fn shared_value_encodings_and_roots_match_independent_allocations() {
        let mut seed = 0x826e_c45b_710a_3df9u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        let mut slab = BytesMut::with_capacity(1);
        let mut retained = Vec::new();
        let mut actual = CachedTrie::default();
        let mut reference = CachedTrie::default();
        for i in 0..256u64 {
            let value =
                U256::from_limbs([random(), random(), random(), random()]) >> (i as usize % 256);
            let encoded = encode_trie_value::<33>(&value, &mut slab);
            let expected = alloy_rlp::encode(value);
            assert_eq!(encoded.as_ref(), expected.as_slice());
            assert_eq!(keccak256(&encoded), keccak256(&expected));
            let key = keccak256(i.to_be_bytes());
            actual.insert(key, encoded.clone());
            reference.insert(key, expected.clone());
            retained.push((encoded, expected));
            let account = TrieAccount {
                nonce: random(),
                balance: value,
                storage_root: B256::from(value.to_be_bytes::<32>()),
                code_hash: B256::from(
                    U256::from_limbs([random(), random(), random(), random()]).to_be_bytes::<32>(),
                ),
            };
            let encoded = encode_trie_value::<110>(&account, &mut slab);
            let expected = alloy_rlp::encode(account);
            assert_eq!(encoded.as_ref(), expected.as_slice());
            assert_eq!(keccak256(&encoded), keccak256(&expected));
            let key = keccak256((i + 256).to_be_bytes());
            actual.insert(key, encoded.clone());
            reference.insert(key, expected.clone());
            retained.push((encoded, expected));
        }
        drop(slab);
        for (encoded, expected) in retained {
            assert_eq!(encoded.as_ref(), expected.as_slice());
        }
        assert_eq!(actual.hash(), reference.hash());
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use reth_primitives_traits::Account;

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
}
