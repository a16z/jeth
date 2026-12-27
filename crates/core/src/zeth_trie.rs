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

use crate::keccak_memo::{
    address_words, hash_address, hash_address_words, hash_slot, hashed_post_state, AddressMemo,
    AlignedB256, LastRead, SlotMemo,
};
use crate::resolver::{
    b256_from_le_words, post_root, words_eq, AccountRoot, WitnessResolver, EMPTY_ROOT_WORDS,
};
use alloc::vec::Vec;
use alloy_primitives::{keccak256, map::B256IndexMap, Address, B256, KECCAK256_EMPTY, U256};
use alloy_rlp::Encodable;
use alloy_rpc_types_debug::ExecutionWitness;
use alloy_trie::{TrieAccount, EMPTY_ROOT_HASH};
use core::cell::RefCell;
use reth_evm::revm::database::BundleAccount;
use reth_trie_common::HashedPostState;
use revm_bytecode::Bytecode;
use tries::{StatelessTrie, StatelessTrieError, WitnessDbError};
use zeth_mpt::le_words_32;

const VERIFIED_SLOT_BIT: u64 = 1u64 << 63;

/// Pre-computed digests: (state trie node keccaks, bytecode keccaks), in
/// witness order. Set by the guest from trusted advice before validation.
#[expect(
    clippy::type_complexity,
    reason = "The pair is the state-node and bytecode digest slices."
)]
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
    #[cfg(not(feature = "std"))]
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

fn lookup_pre_storage_anchor(
    account_root_slot: Option<usize>,
    storage_roots: &StorageAnchorMap,
    resolver: &mut WitnessResolver,
    hashed_address: &B256,
) -> Result<([u64; 4], u64), StatelessTrieError> {
    let key_words = le_words_32(hashed_address.as_slice());
    if let Some(found) = storage_roots.get(&key_words) {
        return Ok(found);
    }
    let Some(root_slot) = account_root_slot else {
        return Ok((EMPTY_ROOT_WORDS, 0));
    };
    let walked = resolver
        .walk_from_slot(root_slot, hashed_address)
        .map_err(|_| StatelessTrieError::StatelessStateRootCalculationFailed)?;
    let Some((leaf_slot, range)) = walked else {
        return Ok((EMPTY_ROOT_WORDS, 0));
    };
    let account: TrieAccount = alloy_rlp::decode_exact(&resolver.entry(leaf_slot)[range])
        .map_err(|_| StatelessTrieError::StatelessStateRootCalculationFailed)?;
    let root = le_words_32(account.storage_root.as_slice());
    let hint = resolver.leaf_storage_root_hint(leaf_slot);
    if hint != 0 && words_eq(&root, &EMPTY_ROOT_WORDS) {
        return Err(StatelessTrieError::StatelessStateRootCalculationFailed);
    }
    Ok((root, u64::from(hint)))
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
        let storage_roots = self.storage_roots.get_mut();
        let resolver = self.resolver.get_mut();

        let mut scratch = post_root::AlignedBuf::new();
        // `state.accounts` is a hash map: sorting keeps advice reads on legacy
        // inputs deterministic and provides the sorted order `compute_post_root` requires.
        let mut accounts: Vec<_> = state.accounts.iter().collect();
        accounts.sort_unstable_by_key(|(hashed_address, _)| **hashed_address);

        let mut account_buf = Vec::with_capacity(accounts.len().saturating_mul(110));
        let mut account_updates = Vec::with_capacity(accounts.len());
        let mut slot_buf = Vec::new();
        let mut slot_updates = Vec::new();
        let mut slots_scratch = Vec::new();

        for (hashed_address, account) in accounts {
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
                                Some((slot_state & !VERIFIED_SLOT_BIT) as usize - 1)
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
                        slots_scratch.extend(storage.storage.iter().map(|(&k, &v)| (k, v)));
                        if slots_scratch.len() > 1 {
                            slots_scratch.sort_unstable_by_key(|(k, _)| *k);
                        }

                        slot_buf.clear();
                        slot_updates.clear();
                        slot_updates.reserve(slots_scratch.len());
                        slot_buf.reserve(slots_scratch.len().saturating_mul(33));

                        for &(hashed_key, value) in &slots_scratch {
                            if value.is_zero() {
                                slot_updates.push(post_root::Update {
                                    key: hashed_key,
                                    value: None,
                                });
                            } else {
                                let start = slot_buf.len() as u32;
                                value.encode(&mut slot_buf);
                                let end = slot_buf.len() as u32;
                                slot_updates.push(post_root::Update {
                                    key: hashed_key,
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
            trie_account.encode(&mut account_buf);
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
