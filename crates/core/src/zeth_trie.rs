//! Vendored from paradigmxyz/stateless `crates/tries/src/zeth.rs` @ 6e55612
//! (zeth-backed sparse MPT; Copyright 2025 RISC Zero, Inc., Apache-2.0).
//!
//! jeth modification: `SparseState::new` can consume PRE-COMPUTED node digests
//! and code hashes (delivered as Jolt TRUSTED ADVICE) instead of keccak-hashing
//! every witness node in-guest. See `set_trusted_digests` for the soundness
//! contract: the digest map becomes verifier-trusted input, so this variant
//! proves "the block is valid GIVEN this digest map" — appropriate when the
//! verifier (or proving customer) independently possesses the witness.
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
use crate::advice::advice_u64;
use alloc::vec::Vec;
use core::{cell::RefCell, marker::PhantomData};

use tries::{StatelessTrie, StatelessTrieError, WitnessDbError};

/// Pre-computed digests: (state trie node keccaks, bytecode keccaks), in
/// witness order. Set by the guest from trusted advice before validation.
#[expect(
    clippy::type_complexity,
    reason = "The pair is the state-node and bytecode digest slices."
)]
static mut TRUSTED_DIGESTS: Option<(&'static [[u8; 32]], &'static [[u8; 32]])> = None;

/// Install trusted digests for the next `SparseState::new` (single-hart guest).
///
/// # Soundness
/// The supplied digests are NOT verified in-guest. A wrong digest either makes
/// the corresponding node unreachable (reveal/read failure ⇒ panic) or, if
/// adversarially crafted, substitutes node content — which is exactly the trust
/// granted to Jolt trusted advice (verifier-attested input). The pre-state root
/// linkage still anchors the trie shape: only nodes whose (claimed) digest is
/// referenced from the root are reachable.
pub fn set_trusted_digests(state: &'static [[u8; 32]], codes: &'static [[u8; 32]]) {
    // SAFETY: assumes single-hart guest use; this public API does not enforce that restriction.
    unsafe { TRUSTED_DIGESTS = Some((state, codes)) }
}

#[expect(
    clippy::type_complexity,
    reason = "The pair is the state-node and bytecode digest slices."
)]
fn take_trusted_digests() -> Option<(&'static [[u8; 32]], &'static [[u8; 32]])> {
    // SAFETY: assumes single-hart guest use; the public setter does not enforce that restriction.
    unsafe { core::ptr::replace(core::ptr::addr_of_mut!(TRUSTED_DIGESTS), None) }
}

use crate::keccak_memo::{
    address_words, hash_address, hash_address_words, hash_slot, hashed_post_state, AddressMemo,
    AlignedB256, LastRead, SlotMemo,
};
use crate::resolver::{b256_from_le_words, words_eq, WitnessResolver};
use alloy_primitives::{
    keccak256,
    map::{indexmap::map::Entry, B256IndexMap},
    Address, B256, KECCAK256_EMPTY, U256,
};
use alloy_rpc_types_debug::ExecutionWitness;
use alloy_trie::{TrieAccount, EMPTY_ROOT_HASH};
use reth_evm::revm::database::BundleAccount;
use reth_trie_common::HashedPostState;
use revm_bytecode::Bytecode;
use zeth_mpt::CachedTrie;

/// One step of the canonical-key permutation check. `lookup` is the trusted
/// map's full-key lookup, not an advised index or an absence claim.
#[inline]
fn checked_sorted_member<'a, V: 'a>(
    key: &B256,
    previous: Option<&B256>,
    lookup: impl FnOnce(&B256) -> Option<(&'a B256, &'a V)>,
) -> (&'a B256, &'a V) {
    if let Some(previous) = previous {
        assert!(
            previous < key,
            "root order: keys must be strictly increasing"
        );
    }
    lookup(key).expect("root order: advised key must be present")
}

/// Check the unique sorted permutation of an immutable map. `input` and
/// `lookup` must describe that same map, whose keys are unique. Exactly its
/// length distinct members are accepted, proving completeness as well as
/// order. Native sorting only produces hints; the guest checks each one.
#[inline]
fn checked_sorted_entries<'a, V: 'a>(
    input: impl ExactSizeIterator<Item = (&'a B256, &'a V)>,
    lookup: impl Fn(&B256) -> Option<(&'a B256, &'a V)>,
) -> Vec<(&'a B256, &'a V)> {
    let len = input.len();
    #[cfg(any(not(target_arch = "riscv64"), feature = "compute_advice"))]
    let sorted = {
        let mut entries: Vec<_> = input.collect();
        entries.sort_unstable_by_key(|(key, _)| **key);
        entries
    };
    let mut checked: Vec<(&B256, &V)> = Vec::with_capacity(len);
    for _i in 0..len {
        let words = [
            advice_u64!(zeth_mpt::le_words_32(sorted[_i].0.as_slice())[0]),
            advice_u64!(zeth_mpt::le_words_32(sorted[_i].0.as_slice())[1]),
            advice_u64!(zeth_mpt::le_words_32(sorted[_i].0.as_slice())[2]),
            advice_u64!(zeth_mpt::le_words_32(sorted[_i].0.as_slice())[3]),
        ];
        // Existing aligned representation avoids byte-wise materialization
        // of the four advised words before the trusted map lookup.
        let key = AlignedB256::from_le_words(words);
        let previous = checked.last().map(|(key, _)| *key);
        checked.push(checked_sorted_member(&key.0, previous, &lookup));
    }
    checked
}

#[derive(Debug, Clone, Default)]
#[repr(transparent)]
struct RlpTrie<T> {
    inner: CachedTrie,
    phantom: PhantomData<T>,
}

impl<T: alloy_rlp::Decodable + alloy_rlp::Encodable> RlpTrie<T> {
    fn new(inner: CachedTrie) -> Self {
        Self {
            inner,
            phantom: PhantomData,
        }
    }

    pub fn from_resolver(root: B256, resolver: &mut WitnessResolver) -> alloy_rlp::Result<Self> {
        Ok(Self::new(CachedTrie::from_resolver_zc(root, resolver)?))
    }

    pub fn from_digest_root(root: B256) -> Self {
        Self::new(CachedTrie::from_digest(root))
    }

    pub fn insert_with(&mut self, key: impl AsRef<[u8]>, value: T, r: &mut WitnessResolver) {
        self.inner.insert_with(key, alloy_rlp::encode(value), r);
    }

    pub fn remove_with(&mut self, key: impl AsRef<[u8]>, r: &mut WitnessResolver) -> bool {
        self.inner.remove_with(key, r)
    }

    pub fn get(&self, key: impl AsRef<[u8]>) -> alloy_rlp::Result<Option<T>> {
        self.inner.get(key).map(alloy_rlp::decode_exact).transpose()
    }

    pub fn insert(&mut self, key: impl AsRef<[u8]>, value: T) {
        self.inner.insert(key, alloy_rlp::encode(value));
    }

    pub fn remove(&mut self, key: impl AsRef<[u8]>) -> bool {
        self.inner.remove(key)
    }

    pub fn hash(&mut self) -> B256 {
        self.inner.hash()
    }
}

impl RlpTrie<TrieAccount> {
    /// `get` for account leaves, through `decode_account`.
    pub fn get_account(&self, key: impl AsRef<[u8]>) -> alloy_rlp::Result<Option<TrieAccount>> {
        self.inner.get(key).map(decode_account).transpose()
    }
}

/// Same result as `alloy_rlp::decode_exact::<TrieAccount>` on every input.
/// The usual leaf (a list of nonce, balance and two 32-byte strings, nothing
/// after it) has its two hashes moved by words; any other input goes to the
/// library decoder, which also produces every error.
fn decode_account(bytes: &[u8]) -> alloy_rlp::Result<TrieAccount> {
    match decode_account_words(bytes) {
        Some(account) => Ok(account),
        None => alloy_rlp::decode_exact(bytes),
    }
}

#[inline]
fn decode_account_words(bytes: &[u8]) -> Option<TrieAccount> {
    let mut payload = bytes;
    let header = alloy_rlp::Header::decode(&mut payload).ok()?;
    if !header.list || header.payload_length != payload.len() {
        return None;
    }
    let nonce = <u64 as alloy_rlp::Decodable>::decode(&mut payload).ok()?;
    let balance = <U256 as alloy_rlp::Decodable>::decode(&mut payload).ok()?;
    // Two strings of exactly 32 bytes, each behind the one-byte prefix 0xa0.
    if payload.len() != 66 {
        return None;
    }
    let (first, second) = payload.split_at(33);
    let (Some((&0xa0, storage_root)), Some((&0xa0, code_hash))) =
        (first.split_first(), second.split_first())
    else {
        return None;
    };
    let storage_root = zeth_mpt::le_words_32(storage_root);
    let code_hash = zeth_mpt::le_words_32(code_hash);
    let mut out = core::mem::MaybeUninit::<TrieAccount>::uninit();
    let place = out.as_mut_ptr();
    // SAFETY: every field of `TrieAccount` is written exactly once before
    // `assume_init`; the pointers come from `addr_of_mut!` on the one live
    // allocation, and `write_hash` writes the 32 bytes of a `B256` field.
    unsafe {
        core::ptr::addr_of_mut!((*place).nonce).write(nonce);
        core::ptr::addr_of_mut!((*place).balance).write(balance);
        write_hash::<{ core::mem::offset_of!(TrieAccount, storage_root) % 8 == 0 }>(
            core::ptr::addr_of_mut!((*place).storage_root),
            storage_root,
        );
        write_hash::<{ core::mem::offset_of!(TrieAccount, code_hash) % 8 == 0 }>(
            core::ptr::addr_of_mut!((*place).code_hash),
            code_hash,
        );
        let account = out.assume_init();
        // No `..`: a field added to `TrieAccount` fails the build here.
        let TrieAccount {
            nonce: _,
            balance: _,
            storage_root: _,
            code_hash: _,
        } = &account;
        Some(account)
    }
}

/// Write a hash given as four little-endian words. `ALIGNED` says the field
/// sits at a multiple of 8 inside a struct aligned to 8, so four word stores
/// are valid; otherwise the write is left to the compiler as unaligned.
///
/// # Safety
/// `place` must be valid for a write of 32 bytes, and 8-aligned when
/// `ALIGNED` is true.
#[expect(
    clippy::inline_always,
    reason = "The constant selects one store sequence at each of the two call sites."
)]
#[expect(
    clippy::cast_ptr_alignment,
    reason = "The aligned write runs only when `ALIGNED` says the place is 8-aligned."
)]
#[inline(always)]
unsafe fn write_hash<const ALIGNED: bool>(place: *mut B256, words: [u64; 4]) {
    const { assert!(core::mem::align_of::<TrieAccount>() >= 8) };
    let words = words.map(u64::to_le);
    if ALIGNED {
        // SAFETY: the caller gives a place valid for 32 bytes and, with
        // `ALIGNED` true, 8-aligned.
        unsafe { place.cast::<[u64; 4]>().write(words) };
    } else {
        // SAFETY: the caller gives a place valid for 32 bytes; the write
        // needs no alignment.
        unsafe { place.cast::<[u64; 4]>().write_unaligned(words) };
    }
}

/// Freeze each completed encoding while retaining the unused slab tail.
/// BytesMut's split/freeze API owns the shared backing allocation; subsequent
/// writes cannot mutate the immutable Bytes already installed in trie leaves.
fn encode_trie_value<const MAX: usize>(
    value: &impl alloy_rlp::Encodable,
    slab: &mut alloy_primitives::bytes::BytesMut,
) -> alloy_primitives::Bytes {
    // The two private instantiations use the protocol maxima for U256 and
    // TrieAccount. The existing BufMut implementation for MaybeUninit slices
    // writes each byte before advancing; no initialized byte slice is forged.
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

/// Storage tries are never materialized for reads —
/// `storage()` byte-walks raw witness RLP anchored at the account's
/// `storage_root` (recorded by `account()`); tries exist only for WRITTEN
/// accounts, created at post-root and hydrated on demand along dirty paths.
#[derive(Debug, Clone)]
pub struct SparseState {
    state: RlpTrie<TrieAccount>,
    storages: B256IndexMap<RlpTrie<U256>>,
    /// hashed_address → storage_root (as words), recorded on every successful
    /// `account()` (pre-state leaves are immutable during execution, so
    /// re-records agree)
    storage_roots: RefCell<B256IndexMap<[u64; 4]>>,
    resolver: RefCell<WitnessResolver>,
    address_hashes: RefCell<AddressMemo>,
    slot_hashes: RefCell<SlotMemo>,
    last_read: RefCell<LastRead>,
}

impl SparseState {
    fn remove_account(&mut self, hashed_address: &B256) {
        self.state.remove(hashed_address);
        self.storages.swap_remove(hashed_address);
    }

    /// `HashedPostState::from_bundle_state::<KeccakKeyHasher>` with the address
    /// and slot digests taken from the execution-time memos: every changed
    /// account went through `account()` and every SSTORE'd slot was first
    /// read by SLOAD through `storage()`. Memo misses (slots of created accounts,
    /// never read) fall back to keccak.
    pub fn hashed_post_state<'a>(
        &self,
        state: impl IntoIterator<Item = (&'a Address, &'a BundleAccount)>,
    ) -> HashedPostState {
        hashed_post_state(state, &self.address_hashes, &self.slot_hashes)
    }

    /// `keccak256(address)` through the `account()` memo (log emitters were
    /// all loaded during execution).
    pub fn hashed_address(&self, address: Address) -> B256 {
        hash_address(&address, &self.address_hashes).0
    }
}

impl SparseState {
    /// Like [`StatelessTrie::new`] but returns a [`crate::validation::CodeMap`]
    /// (raw bytes when `lazy-analysis` is enabled) instead of eagerly analyzed
    /// [`Bytecode`] — used by the vendored per-tx validation path.
    pub fn new_with_codes(
        witness: &ExecutionWitness,
        pre_state_root: B256,
    ) -> Result<(Self, crate::validation::CodeMap), StatelessTrieError> {
        let trusted = take_trusted_digests().filter(|(state_digests, code_hashes)| {
            state_digests.len() == witness.state.len() && code_hashes.len() == witness.codes.len()
        });

        let mut resolver = WitnessResolver::new(&witness.state, trusted.map(|(s, _)| s));

        let state = RlpTrie::from_resolver(pre_state_root, &mut resolver)
            .map_err(|_| StatelessTrieError::WitnessRevealFailed { pre_state_root })?;
        #[cfg(feature = "premeasure")]
        crate::premeasure::STATE_BUILD.record();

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

        Ok((
            Self {
                state,
                // Bounded hint; ordinary growth remains beyond it.
                storages: B256IndexMap::with_capacity_and_hasher(
                    witness.state.len().min(1024),
                    Default::default(),
                ),
                // one entry per loaded account <= state-trie leaves <= witness nodes
                storage_roots: RefCell::new(B256IndexMap::with_capacity_and_hasher(
                    witness.state.len(),
                    Default::default(),
                )),
                resolver: RefCell::new(resolver),
                address_hashes: RefCell::new(AddressMemo::with_capacity(witness.state.len() / 8)),
                // Sizing hint only: a memo regrows once it is 70% full, and one
                // regrowth costs more than the larger table does to clear.
                slot_hashes: RefCell::new(SlotMemo::with_capacity(witness.state.len() / 4)),
                last_read: RefCell::new(LastRead::NONE),
            },
            codes,
        ))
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

impl StatelessTrie for SparseState {
    fn new(
        witness: &ExecutionWitness,
        pre_state_root: B256,
    ) -> Result<(Self, B256IndexMap<Bytecode>), StatelessTrieError> {
        let trusted = take_trusted_digests().filter(|(state_digests, code_hashes)| {
            state_digests.len() == witness.state.len() && code_hashes.len() == witness.codes.len()
        });

        let mut resolver = WitnessResolver::new(&witness.state, trusted.map(|(s, _)| s));

        let state = RlpTrie::from_resolver(pre_state_root, &mut resolver)
            .map_err(|_| StatelessTrieError::WitnessRevealFailed { pre_state_root })?;
        #[cfg(feature = "premeasure")]
        crate::premeasure::STATE_BUILD.record();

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

        Ok((
            Self {
                state,
                // Bounded hint; ordinary growth remains beyond it.
                storages: B256IndexMap::with_capacity_and_hasher(
                    witness.state.len().min(1024),
                    Default::default(),
                ),
                // one entry per loaded account <= state-trie leaves <= witness nodes
                storage_roots: RefCell::new(B256IndexMap::with_capacity_and_hasher(
                    witness.state.len(),
                    Default::default(),
                )),
                resolver: RefCell::new(resolver),
                address_hashes: RefCell::new(AddressMemo::with_capacity(witness.state.len() / 8)),
                // Sizing hint only: a memo regrows once it is 70% full, and one
                // regrowth costs more than the larger table does to clear.
                slot_hashes: RefCell::new(SlotMemo::with_capacity(witness.state.len() / 4)),
                last_read: RefCell::new(LastRead::NONE),
            },
            bytecode,
        ))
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
        match self.state.get_account(hashed_address.0)? {
            None => Ok(None),
            Some(account) => {
                // record the storage anchor for byte-walk reads; no
                // materialization (the account leaf is authenticated chain to
                // pre_state_root, so the root is authenticated too)
                let root = zeth_mpt::le_words_32(account.storage_root.as_slice());
                self.storage_roots
                    .borrow_mut()
                    .insert(hashed_address.0, root);
                *self.last_read.borrow_mut() = LastRead {
                    root,
                    hashed: hashed_address.words(),
                    address: words,
                };
                Ok(Some(account))
            }
        }
    }

    fn storage(&self, address: Address, slot: U256) -> Result<U256, WitnessDbError> {
        // storage() is always called after account(), so the anchor must exist
        // (same revm-enforced invariant as the old trie-must-exist unwrap)
        let words = address_words(&address);
        let memo = {
            let last = self.last_read.borrow();
            words_eq(&last.address, &words).then_some(last.root)
        };
        let root = if let Some(root) = memo {
            root
        } else {
            let hashed = hash_address_words(words, &self.address_hashes);
            let root = *self.storage_roots.borrow().get(&hashed.0).ok_or_else(|| {
                WitnessDbError::TrieWitness(alloc::format!("storage anchor missing for {address}"))
            })?;
            *self.last_read.borrow_mut() = LastRead {
                root,
                hashed: hashed.words(),
                address: words,
            };
            root
        };
        let key = hash_slot(slot, &self.slot_hashes);
        Ok(self
            .resolver
            .borrow_mut()
            .walk_storage(root, &key.0)?
            .unwrap_or(U256::ZERO))
    }

    fn calculate_state_root(&mut self, state: HashedPostState) -> Result<B256, StatelessTrieError> {
        #[cfg(feature = "premeasure")]
        crate::premeasure::EXEC_END.record();
        let Self {
            state: state_trie,
            storages,
            storage_roots,
            resolver,
            ..
        } = self;
        let storage_roots = storage_roots.get_mut();
        let resolver = resolver.get_mut();

        // Each storage integer uses at most 33 RLP bytes; an account uses
        // at most 110. Counting map lengths neither hashes nor reads advice.
        // On a theoretical size overflow, normal BytesMut growth remains valid.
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
        // `state.accounts` is a foldhash HashMap — advice calls
        // (on-demand dirty-path resolution) must never be sequenced under
        // unsorted map iteration. Sorting also pins the perm order.
        // Checked sorted references keep large account records in the map.
        // The immutable borrow lasts through the loop; trie mutations affect
        // self only. Canonical ordering and insert-before-remove are unchanged.
        let accounts = checked_sorted_entries(state.accounts.iter(), |key| {
            state.accounts.get_key_value(key)
        });
        for (hashed_address, account) in accounts {
            let Some(account) = account else {
                removed_accounts.push(*hashed_address);
                continue;
            };

            let storage_root = match state.storages.get(hashed_address) {
                None => match storage_roots.get(hashed_address) {
                    Some(root) => b256_from_le_words(*root),
                    None => state_trie
                        .get(*hashed_address)
                        .map_err(|_| StatelessTrieError::StatelessStateRootCalculationFailed)?
                        .map_or(EMPTY_ROOT_HASH, |a| a.storage_root),
                },
                Some(storage) => {
                    let storage_trie = if storage.wiped {
                        // fresh empty trie, discard the pre-root: merging
                        // against the pre-trie would demand witness paths that
                        // legitimately don't exist (selfdestruct/recreate)
                        storages
                            .entry(*hashed_address)
                            .insert_entry(RlpTrie::default())
                            .into_mut()
                    } else {
                        match storages.entry(*hashed_address) {
                            Entry::Occupied(entry) => entry.into_mut(),
                            Entry::Vacant(entry) => {
                                let anchor = match storage_roots.get(hashed_address) {
                                    Some(root) => b256_from_le_words(*root),
                                    None => state_trie
                                        .get(*hashed_address)
                                        .map_err(|_| {
                                            StatelessTrieError::StatelessStateRootCalculationFailed
                                        })?
                                        .map_or(EMPTY_ROOT_HASH, |a| a.storage_root),
                                };
                                entry.insert(RlpTrie::from_digest_root(anchor))
                            }
                        }
                    };

                    // Small per-account storage maps retain their original
                    // reference sort; canonical account ordering is advised.
                    let mut slots: Vec<_> = storage.storage.iter().collect();
                    slots.sort_unstable_by_key(|(hashed_key, _)| *hashed_key);
                    for &(hashed_key, value) in &slots {
                        if !value.is_zero() {
                            storage_trie.inner.insert_with(
                                hashed_key,
                                encode_trie_value::<33>(value, &mut encoded_values),
                                resolver,
                            );
                        }
                    }
                    // removals must happen last, otherwise unresolved orphans might still exist
                    // (insert-before-remove preserved)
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
            state_trie.inner.insert(
                *hashed_address,
                encode_trie_value::<110>(&account, &mut encoded_values),
            );
        }
        for hashed_address in &removed_accounts {
            self.remove_account(hashed_address);
        }

        #[cfg(feature = "premeasure")]
        crate::premeasure::PRE_STATE_HASH.record();
        let root = self.state.hash();
        #[cfg(feature = "premeasure")]
        crate::premeasure::POST_ROOT.record();
        Ok(root)
    }
}

#[cfg(test)]
mod account_decode_tests {
    use super::*;

    fn next(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn same(bytes: &[u8]) {
        let want = alloy_rlp::decode_exact::<TrieAccount>(bytes);
        let got = decode_account(bytes);
        assert_eq!(got, want, "input {bytes:02x?}");
    }

    #[test]
    fn account_decode_matches_library_decoder() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let nonces = [0u64, 1, 127, 128, 255, 256, u64::MAX];
        for round in 0..2000u32 {
            let nonce = match round % 9 {
                n @ 0..=6 => nonces[n as usize],
                _ => next(&mut seed) >> (next(&mut seed) % 64),
            };
            let balance = match round % 5 {
                0 => U256::ZERO,
                1 => U256::MAX,
                2 => U256::from(next(&mut seed) & 0xff),
                _ => {
                    U256::from_limbs([
                        next(&mut seed),
                        next(&mut seed),
                        next(&mut seed),
                        next(&mut seed),
                    ]) >> (next(&mut seed) % 256) as usize
                }
            };
            let hash = |seed: &mut u64| {
                B256::from(U256::from_limbs([
                    next(seed),
                    next(seed),
                    next(seed),
                    next(seed),
                ]))
            };
            let account = TrieAccount {
                nonce,
                balance,
                storage_root: if round % 7 == 0 {
                    EMPTY_ROOT_HASH
                } else {
                    hash(&mut seed)
                },
                code_hash: if round % 3 == 0 {
                    KECCAK256_EMPTY
                } else {
                    hash(&mut seed)
                },
            };
            let good = alloy_rlp::encode(account);
            assert_eq!(decode_account(&good).as_ref(), Ok(&account));
            assert_eq!(decode_account_words(&good).as_ref(), Some(&account));
            same(&good);

            // Every prefix, one extra byte, and one changed byte at each place.
            for cut in 0..good.len() {
                same(&good[..cut]);
            }
            let mut long = good.clone();
            long.push(next(&mut seed) as u8);
            same(&long);
            for at in 0..good.len() {
                let mut bad = good.clone();
                bad[at] ^= 1 << (next(&mut seed) % 8);
                same(&bad);
                bad[at] = next(&mut seed) as u8;
                same(&bad);
            }
            // The same bytes at each address modulo 8.
            for shift in 1..8usize {
                let mut moved = alloc::vec![0u8; shift];
                moved.extend_from_slice(&good);
                assert_eq!(decode_account(&moved[shift..]).as_ref(), Ok(&account));
            }
        }
    }

    #[test]
    fn account_decode_rejects_what_the_library_rejects() {
        for bytes in [
            &[][..],
            &[0x80][..],
            &[0xc0][..],
            &[0xc2, 0x80, 0x80][..],
            &[0xf8, 0x44, 0x80, 0x80][..],
        ] {
            same(bytes);
            assert!(decode_account(bytes).is_err());
        }
    }
}

#[cfg(test)]
mod encoding_slab_tests {
    use super::*;
    use alloy_primitives::{bytes::BytesMut, keccak256};

    #[test]
    fn checked_root_sort_matches_canonical_sort_for_random_maps() {
        let mut seed = 0xa1b2_c3d4_e5f6_7829u64;
        for size in [0, 1, 2, 7, 16, 31, 32, 127, 256] {
            for _ in 0..8 {
                let mut map: alloy_primitives::map::HashMap<B256, u64> = Default::default();
                for value in 0..size {
                    let mut next = || {
                        seed ^= seed << 13;
                        seed ^= seed >> 7;
                        seed ^= seed << 17;
                        seed
                    };
                    let key = match value {
                        0 => B256::ZERO,
                        1 => B256::repeat_byte(255),
                        _ => B256::from(U256::from_limbs([next(), next(), next(), next()])),
                    };
                    map.insert(key, value);
                }
                let mut expected: Vec<_> = map.iter().collect();
                expected.sort_unstable_by_key(|(key, _)| **key);
                let actual = checked_sorted_entries(map.iter(), |key| map.get_key_value(key));
                assert_eq!(actual, expected);
            }
        }
    }

    #[test]
    fn checked_root_sort_rejects_wrong_advice_and_non_permutations() {
        extern crate std;
        use std::panic::{catch_unwind, AssertUnwindSafe};
        let mut map: alloy_primitives::map::HashMap<B256, u64> = Default::default();
        for value in [0u64, 1, 2, 17, 255, 65535, u64::MAX] {
            map.insert(B256::from(U256::from(value)), value);
        }
        let mut keys: Vec<_> = map.keys().copied().collect();
        keys.sort_unstable();
        let verify = |advised: &[B256]| {
            // The production loop reads exactly the trusted map length.
            assert_eq!(advised.len(), map.len());
            let mut previous = None;
            for key in advised {
                let (member, _) = checked_sorted_member(key, previous, |k| map.get_key_value(k));
                previous = Some(member);
            }
        };
        verify(&keys);
        let rejects =
            |bad: &[B256]| assert!(catch_unwind(AssertUnwindSafe(|| verify(bad))).is_err());
        rejects(&keys[..keys.len() - 1]);
        let mut extra = keys.clone();
        extra.push(keys[0]);
        rejects(&extra);
        let mut reversed = keys.clone();
        reversed.reverse();
        rejects(&reversed);
        for index in 0..keys.len() {
            for byte in 0..32 {
                for bit in 0..8 {
                    let mut bad = keys.clone();
                    bad[index][byte] ^= 1 << bit;
                    rejects(&bad);
                }
            }
            let mut duplicate = keys.clone();
            duplicate[index] = keys[(index + 1) % keys.len()];
            rejects(&duplicate);
        }
    }

    #[cfg(feature = "native-advice")]
    #[test]
    fn checked_root_sort_tape_is_independent_of_map_insertion_order() {
        let mut forward: alloy_primitives::map::HashMap<B256, u64> = Default::default();
        let mut reverse: alloy_primitives::map::HashMap<B256, u64> = Default::default();
        for value in 0..128u64 {
            forward.insert(B256::from(U256::from(value * 7919)), value);
        }
        for value in (0..128u64).rev() {
            reverse.insert(B256::from(U256::from(value * 7919)), value);
        }
        let (a, tape_a) = crate::advice::native::record(|| {
            checked_sorted_entries(forward.iter(), |key| forward.get_key_value(key))
        })
        .unwrap();
        let (b, tape_b) = crate::advice::native::record(|| {
            checked_sorted_entries(reverse.iter(), |key| reverse.get_key_value(key))
        })
        .unwrap();
        assert_eq!(a, b);
        assert_eq!(tape_a, tape_b);
        assert_eq!(tape_a.len(), 32 * forward.len());
        let expected: Vec<u8> = a
            .iter()
            .flat_map(|(key, _)| key.as_slice().iter().copied())
            .collect();
        assert_eq!(tape_a, expected);
    }

    #[test]
    fn shared_value_encodings_and_roots_match_independent_allocations() {
        let mut seed = 0x826e_c45b_710a_3df9u64;
        let mut random = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };
        // Deliberately force growth while older immutable slices remain live.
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
