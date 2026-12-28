//! This module contains [`JournaledAccount`] struct a wrapper around account and journal entries that
//! allow updates to the account and journal entries.
//!
//! Useful to encapsulate account and journal entries together. So when account gets changed, we can add a journal entry for it.

use crate::{
    context::{SStoreResult, StateLoad},
    journaled_state::{entry::JournalEntry, JournalLoadErasedError, JournalLoadError},
    ErasedError,
};

use super::entry::JournalEntryTr;
use auto_impl::auto_impl;
use database_interface::Database;
use primitives::{
    hash_map::Entry, Address, AddressMap, HashMap, HashSet, StorageKey, StorageValue, B256,
    KECCAK_EMPTY, U256,
};
use state::{Account, Bytecode, EvmStorageSlot};
use std::vec::Vec;

/// Fallback map lookup/insertion used when `primitives::HashMap` is `std::collections::HashMap`;
/// shadowed by `hashbrown::HashMap`'s inherent cached methods when `hashbrown` backs the map.
#[doc(hidden)]
pub trait MapCacheFallback<K, V> {
    /// Looks up `key`, ignoring `hint` when the underlying map lacks bucket-hint probing.
    fn get_mut_cached(&mut self, hint: &mut usize, key: &K) -> Option<&mut V>;

    /// Inserts or replaces `(key, value)`, ignoring `hint` when bucket-hint probing is unavailable.
    fn insert_cached(&mut self, hint: &mut usize, key: K, value: V) -> &mut V;
}

impl<K, V, S> MapCacheFallback<K, V> for HashMap<K, V, S>
where
    K: core::hash::Hash + Eq,
    S: core::hash::BuildHasher,
{
    #[inline(always)]
    fn get_mut_cached(&mut self, _hint: &mut usize, key: &K) -> Option<&mut V> {
        self.get_mut(key)
    }

    #[inline(always)]
    fn insert_cached(&mut self, _hint: &mut usize, key: K, value: V) -> &mut V {
        match self.entry(key) {
            Entry::Occupied(occ) => {
                let slot = occ.into_mut();
                *slot = value;
                slot
            }
            Entry::Vacant(vac) => vac.insert(value),
        }
    }
}

/// Looks up `key` in `map`. Callers may pass any stale `hint` (including `usize::MAX`).
#[doc(hidden)]
#[inline(always)]
pub fn map_get_mut_cached<'a, K, V, S>(
    map: &'a mut HashMap<K, V, S>,
    hint: &mut usize,
    key: &K,
) -> Option<&'a mut V>
where
    K: core::hash::Hash + Eq,
    S: core::hash::BuildHasher,
{
    map.get_mut_cached(hint, key)
}

/// Inserts or replaces `(key, value)` in `map` and updates `hint` when supported.
/// Callers may pass any stale `hint` (including `usize::MAX`).
#[doc(hidden)]
#[inline(always)]
pub fn map_insert_cached<'a, K, V, S>(
    map: &'a mut HashMap<K, V, S>,
    hint: &mut usize,
    key: K,
    value: V,
) -> &'a mut V
where
    K: core::hash::Hash + Eq,
    S: core::hash::BuildHasher,
{
    map.insert_cached(hint, key, value)
}

/// Borrowed journal state shared by storage slot loaders.
#[doc(hidden)]
pub struct SlotLoadCtx<'a, DB, ENTRY> {
    db: &'a mut DB,
    access_list: &'a AddressMap<HashSet<StorageKey>>,
    journal_entries: &'a mut Vec<ENTRY>,
    transaction_id: usize,
}

impl<DB, ENTRY> core::fmt::Debug for SlotLoadCtx<'_, DB, ENTRY> {
    fn fmt(&self, f: &mut core::fmt::Formatter<'_>) -> core::fmt::Result {
        f.debug_struct("SlotLoadCtx")
            .field("transaction_id", &self.transaction_id)
            .finish_non_exhaustive()
    }
}

impl<'a, DB, ENTRY> SlotLoadCtx<'a, DB, ENTRY> {
    /// Creates a borrowed slot-loading context from disjoint journal fields.
    #[inline(always)]
    pub fn new(
        db: &'a mut DB,
        access_list: &'a AddressMap<HashSet<StorageKey>>,
        journal_entries: &'a mut Vec<ENTRY>,
        transaction_id: usize,
    ) -> Self {
        Self {
            db,
            access_list,
            journal_entries,
            transaction_id,
        }
    }
}

/// Trait that contains database and journal of all changes that were made to the account.
#[auto_impl(&mut, Box)]
pub trait JournaledAccountTr {
    /// Returns the account.
    fn account(&self) -> &Account;

    /// Sloads the storage slot and returns its mutable reference
    fn sload(
        &mut self,
        key: StorageKey,
        skip_cold_load: bool,
    ) -> Result<StateLoad<&mut EvmStorageSlot>, JournalLoadErasedError>;

    /// Loads the storage slot and stores the new value
    fn sstore(
        &mut self,
        key: StorageKey,
        new: StorageValue,
        skip_cold_load: bool,
    ) -> Result<StateLoad<SStoreResult>, JournalLoadErasedError>;

    /// Loads the code of the account. and returns it as reference.
    fn load_code(&mut self) -> Result<&Bytecode, JournalLoadErasedError>;

    /// Returns the balance of the account.
    fn balance(&self) -> &U256;

    /// Returns the nonce of the account.
    fn nonce(&self) -> u64;

    /// Returns the code hash of the account.
    fn code_hash(&self) -> &B256;

    /// Returns the code of the account.
    fn code(&self) -> Option<&Bytecode>;

    /// Touches the account.
    fn touch(&mut self);

    /// Marks the account as cold without making a journal entry.
    ///
    /// Changing account without journal entry can be a footgun as reverting of the state change
    /// would not happen without entry. It is the reason why this function has an `unsafe` prefix.
    ///
    /// If account is in access list, it would still be marked as warm if account get accessed again.
    fn unsafe_mark_cold(&mut self);

    /// Sets the balance of the account.
    ///
    /// If balance is the same, we don't add a journal entry.
    ///
    /// Touches the account in all cases.
    fn set_balance(&mut self, balance: U256);

    /// Increments the balance of the account.
    ///
    /// Touches the account in all cases.
    fn incr_balance(&mut self, balance: U256) -> bool;

    /// Decrements the balance of the account.
    ///
    /// Touches the account in all cases.
    fn decr_balance(&mut self, balance: U256) -> bool;

    /// Bumps the nonce of the account.
    ///
    /// Touches the account in all cases.
    ///
    /// Returns true if nonce was bumped, false if nonce is at the max value.
    fn bump_nonce(&mut self) -> bool;

    /// Set the nonce of the account and create a journal entry.
    ///
    /// Touches the account in all cases.
    fn set_nonce(&mut self, nonce: u64);

    /// Set the nonce of the account without creating a journal entry.
    ///
    /// Changing account without journal entry can be a footgun as reverting of the state change
    /// would not happen without entry. It is the reason why this function has an `unsafe` prefix.
    fn unsafe_set_nonce(&mut self, nonce: u64);

    /// Sets the code of the account.
    ///
    /// Touches the account in all cases.
    fn set_code(&mut self, code_hash: B256, code: Bytecode);

    /// Sets the code of the account. Calculates hash of the code.
    ///
    /// Touches the account in all cases.
    fn set_code_and_hash_slow(&mut self, code: Bytecode);

    /// Delegates the account to another address (EIP-7702).
    ///
    /// This touches the account, sets the code to the delegation designation,
    /// and bumps the nonce.
    fn delegate(&mut self, address: Address);
}

/// Journaled account contains both mutable account and journal entries.
///
/// Useful to encapsulate account and journal entries together. So when account gets changed, we can add a journal entry for it.
#[derive(Debug, PartialEq, Eq)]
pub struct JournaledAccount<'a, DB, ENTRY: JournalEntryTr = JournalEntry> {
    /// Address of the account.
    address: Address,
    /// Mutable account.
    account: &'a mut Account,
    /// Journal entries.
    journal_entries: &'a mut Vec<ENTRY>,
    /// Access list.
    access_list: &'a AddressMap<HashSet<StorageKey>>,
    /// Transaction ID.
    transaction_id: usize,
    /// Database used to load storage.
    db: &'a mut DB,
}

impl<'a, DB: Database, ENTRY: JournalEntryTr> JournaledAccount<'a, DB, ENTRY> {
    /// Creates new JournaledAccount
    #[inline]
    pub fn new(
        address: Address,
        account: &'a mut Account,
        journal_entries: &'a mut Vec<ENTRY>,
        db: &'a mut DB,
        access_list: &'a AddressMap<HashSet<StorageKey>>,
        transaction_id: usize,
    ) -> Self {
        Self {
            address,
            account,
            journal_entries,
            access_list,
            transaction_id,
            db,
        }
    }

    /// Loads the storage slot.
    ///
    /// If storage is cold and skip_cold_load is true, it will return [`JournalLoadError::ColdLoadSkipped`] error.
    ///
    /// Does not erase the db error.
    #[inline]
    pub fn sload_concrete_error(
        &mut self,
        key: StorageKey,
        skip_cold_load: bool,
    ) -> Result<StateLoad<&mut EvmStorageSlot>, JournalLoadError<DB::Error>> {
        let mut hint = usize::MAX;
        self.sload_concrete_error_cached(key, skip_cold_load, &mut hint)
    }

    /// Returns [`JournalLoadError::ColdLoadSkipped`] when the slot is cold and `skip_cold_load` is
    /// true. Callers may pass a stale `storage_hint` bucket index (including `usize::MAX`).
    #[doc(hidden)]
    #[inline(always)]
    pub fn sload_concrete_error_cached(
        &mut self,
        key: StorageKey,
        skip_cold_load: bool,
        storage_hint: &mut usize,
    ) -> Result<StateLoad<&mut EvmStorageSlot>, JournalLoadError<DB::Error>> {
        let mut ctx = SlotLoadCtx::new(
            self.db,
            self.access_list,
            self.journal_entries,
            self.transaction_id,
        );
        Self::sload_parts_cached(
            self.account,
            &mut ctx,
            self.address,
            key,
            skip_cold_load,
            storage_hint,
        )
    }

    /// Returns [`JournalLoadError::ColdLoadSkipped`] when the slot is cold and `skip_cold_load` is
    /// true. Callers may pass a stale `storage_hint` bucket index (including `usize::MAX`).
    #[doc(hidden)]
    #[inline(always)]
    pub fn sload_parts_cached<'acc>(
        account: &'acc mut Account,
        ctx: &mut SlotLoadCtx<'_, DB, ENTRY>,
        address: Address,
        key: StorageKey,
        skip_cold_load: bool,
        storage_hint: &mut usize,
    ) -> Result<StateLoad<&'acc mut EvmStorageSlot>, JournalLoadError<DB::Error>> {
        let storage_ptr: *mut _ = &mut account.storage;
        // SAFETY: `storage_ptr` derives from `&mut account.storage`. On `Some`,
        // we return immediately without touching `account` again; on `None`, no
        // borrow survives into `sload_vacant_parts`.
        if let Some(slot) = unsafe { map_get_mut_cached(&mut *storage_ptr, storage_hint, &key) } {
            let is_cold = if slot.is_cold_transaction_id(ctx.transaction_id) {
                Self::sload_warm_existing(slot, ctx, address, key, skip_cold_load)?
            } else {
                false
            };
            return Ok(StateLoad::new(slot, is_cold));
        }
        Self::sload_vacant_parts(account, ctx, address, key, skip_cold_load, storage_hint)
    }

    #[cold]
    #[inline(never)]
    fn sload_warm_existing(
        slot: &mut EvmStorageSlot,
        ctx: &mut SlotLoadCtx<'_, DB, ENTRY>,
        address: Address,
        key: StorageKey,
        skip_cold_load: bool,
    ) -> Result<bool, JournalLoadError<DB::Error>> {
        let is_cold = ctx
            .access_list
            .get(&address)
            .and_then(|v| v.get(&key))
            .is_none();
        if is_cold && skip_cold_load {
            return Err(JournalLoadError::ColdLoadSkipped);
        }
        slot.mark_warm_with_transaction_id(ctx.transaction_id);
        if is_cold {
            ctx.journal_entries.push(ENTRY::storage_warmed(address, key));
        }
        Ok(is_cold)
    }

    #[cold]
    #[inline(never)]
    fn sload_vacant_parts<'acc>(
        account: &'acc mut Account,
        ctx: &mut SlotLoadCtx<'_, DB, ENTRY>,
        address: Address,
        key: StorageKey,
        skip_cold_load: bool,
        storage_hint: &mut usize,
    ) -> Result<StateLoad<&'acc mut EvmStorageSlot>, JournalLoadError<DB::Error>> {
        let is_cold = ctx
            .access_list
            .get(&address)
            .and_then(|v| v.get(&key))
            .is_none();
        if is_cold && skip_cold_load {
            return Err(JournalLoadError::ColdLoadSkipped);
        }
        let value = if account.is_created() {
            StorageValue::ZERO
        } else {
            ctx.db.storage(address, key)?
        };
        if account.storage.capacity() == 0 {
            account.storage.reserve(8);
        }
        let slot = map_insert_cached(
            &mut account.storage,
            storage_hint,
            key,
            EvmStorageSlot::new(value, ctx.transaction_id),
        );
        if is_cold {
            ctx.journal_entries.push(ENTRY::storage_warmed(address, key));
        }
        Ok(StateLoad::new(slot, is_cold))
    }

    /// Stores the storage slot.
    ///
    /// If storage is cold and skip_cold_load is true, it will return [`JournalLoadError::ColdLoadSkipped`] error.
    ///
    /// Does not erase the db error.
    #[inline]
    pub fn sstore_concrete_error(
        &mut self,
        key: StorageKey,
        new: StorageValue,
        skip_cold_load: bool,
    ) -> Result<StateLoad<SStoreResult>, JournalLoadError<DB::Error>> {
        let mut hint = usize::MAX;
        self.sstore_concrete_error_cached(key, new, skip_cold_load, &mut hint)
    }

    /// Returns [`JournalLoadError::ColdLoadSkipped`] when the slot is cold and `skip_cold_load` is
    /// true. Callers may pass a stale `storage_hint` bucket index (including `usize::MAX`).
    #[doc(hidden)]
    #[inline(always)]
    pub fn sstore_concrete_error_cached(
        &mut self,
        key: StorageKey,
        new: StorageValue,
        skip_cold_load: bool,
        storage_hint: &mut usize,
    ) -> Result<StateLoad<SStoreResult>, JournalLoadError<DB::Error>> {
        // touch the account so changes are tracked.
        self.touch();

        // assume that acc exists and load the slot.
        let slot = self.sload_concrete_error_cached(key, skip_cold_load, storage_hint)?;
        let is_cold = slot.is_cold;
        let original_value = slot.data.original_value;
        let present_value = slot.data.present_value;

        // when new value is different from present, we need to add a journal entry and make a change.
        if present_value != new {
            slot.data.present_value = new;
            self.journal_entries
                .push(ENTRY::storage_changed(self.address, key, present_value));
        }

        Ok(StateLoad::new(
            SStoreResult {
                original_value,
                present_value,
                new_value: new,
            },
            is_cold,
        ))
    }

    #[cold]
    #[inline(never)]
    fn touch_cold(&mut self) {
        self.account.mark_touch();
        self.journal_entries
            .push(ENTRY::account_touched(self.address));
    }

    /// Loads the code of the account. and returns it as reference.
    ///
    /// Does not erase the db error.
    #[inline]
    pub fn load_code_preserve_error(&mut self) -> Result<&Bytecode, JournalLoadError<DB::Error>> {
        if self.account.info.code.is_none() {
            let hash = *self.code_hash();
            let code = if hash == KECCAK_EMPTY {
                Bytecode::default()
            } else {
                self.db.code_by_hash(hash)?
            };
            self.account.info.code = Some(code);
        }

        Ok(self.account.info.code.as_ref().unwrap())
    }

    /// Consumes the journaled account and returns the account.
    #[inline]
    pub fn into_account(self) -> &'a Account {
        self.account
    }
}

impl<'a, DB: Database, ENTRY: JournalEntryTr> JournaledAccountTr
    for JournaledAccount<'a, DB, ENTRY>
{
    /// Returns the account.
    fn account(&self) -> &Account {
        self.account
    }

    /// Returns the balance of the account.
    #[inline]
    fn balance(&self) -> &U256 {
        &self.account.info.balance
    }

    /// Returns the nonce of the account.
    #[inline]
    fn nonce(&self) -> u64 {
        self.account.info.nonce
    }

    /// Returns the code hash of the account.
    #[inline]
    fn code_hash(&self) -> &B256 {
        &self.account.info.code_hash
    }

    /// Returns the code of the account.
    #[inline]
    fn code(&self) -> Option<&Bytecode> {
        self.account.info.code.as_ref()
    }

    /// Touches the account.
    #[inline(always)]
    fn touch(&mut self) {
        if !self.account.status.is_touched() {
            self.touch_cold();
        }
    }

    /// Marks the account as cold without making a journal entry.
    ///
    /// Changing account without journal entry can be a footgun as reverting of the state change
    /// would not happen without entry. It is the reason why this function has an `unsafe` prefix.
    ///
    /// If account is in access list, it would still be marked as warm if account get accessed again.
    #[inline]
    fn unsafe_mark_cold(&mut self) {
        self.account.mark_cold();
    }

    /// Sets the balance of the account.
    ///
    /// If balance is the same, we don't add a journal entry.
    ///
    /// Touches the account in all cases.
    #[inline]
    fn set_balance(&mut self, balance: U256) {
        self.touch();
        if self.account.info.balance != balance {
            self.journal_entries.push(ENTRY::balance_changed(
                self.address,
                self.account.info.balance,
            ));
            self.account.info.set_balance(balance);
        }
    }

    /// Increments the balance of the account.
    ///
    /// Touches the account in all cases.
    #[inline]
    fn incr_balance(&mut self, balance: U256) -> bool {
        self.touch();
        let Some(balance) = self.account.info.balance.checked_add(balance) else {
            return false;
        };
        self.set_balance(balance);
        true
    }

    /// Decrements the balance of the account.
    ///
    /// Touches the account in all cases.
    #[inline]
    fn decr_balance(&mut self, balance: U256) -> bool {
        self.touch();
        let Some(balance) = self.account.info.balance.checked_sub(balance) else {
            return false;
        };
        self.set_balance(balance);
        true
    }

    /// Bumps the nonce of the account.
    ///
    /// Touches the account in all cases.
    ///
    /// Returns true if nonce was bumped, false if nonce is at the max value.
    #[inline]
    fn bump_nonce(&mut self) -> bool {
        self.touch();
        let Some(nonce) = self.account.info.nonce.checked_add(1) else {
            return false;
        };
        self.account.info.set_nonce(nonce);
        self.journal_entries.push(ENTRY::nonce_bumped(self.address));
        true
    }

    /// Set the nonce of the account and create a journal entry.
    ///
    /// Touches the account in all cases.
    #[inline]
    fn set_nonce(&mut self, nonce: u64) {
        self.touch();
        let previous_nonce = self.account.info.nonce;
        self.account.info.set_nonce(nonce);
        self.journal_entries
            .push(ENTRY::nonce_changed(self.address, previous_nonce));
    }

    /// Set the nonce of the account without creating a journal entry.
    ///
    /// Changing account without journal entry can be a footgun as reverting of the state change
    /// would not happen without entry. It is the reason why this function has an `unsafe` prefix.
    #[inline]
    fn unsafe_set_nonce(&mut self, nonce: u64) {
        self.account.info.set_nonce(nonce);
    }

    /// Sets the code of the account.
    ///
    /// Touches the account in all cases.
    #[inline]
    fn set_code(&mut self, code_hash: B256, code: Bytecode) {
        self.touch();
        self.account.info.set_code_and_hash(code, code_hash);
        self.journal_entries.push(ENTRY::code_changed(self.address));
    }

    /// Sets the code of the account. Calculates hash of the code.
    ///
    /// Touches the account in all cases.
    #[inline]
    fn set_code_and_hash_slow(&mut self, code: Bytecode) {
        let code_hash = code.hash_slow();
        self.set_code(code_hash, code);
    }

    /// Delegates the account to another address (EIP-7702).
    ///
    /// This touches the account, sets the code to the delegation designation,
    /// and bumps the nonce.
    #[inline]
    fn delegate(&mut self, address: Address) {
        let (bytecode, hash) = if address.is_zero() {
            (Bytecode::default(), KECCAK_EMPTY)
        } else {
            let bytecode = Bytecode::new_eip7702(address);
            let hash = bytecode.hash_slow();
            (bytecode, hash)
        };
        self.touch();
        self.set_code(hash, bytecode);
        self.bump_nonce();
    }

    /// Loads the storage slot.
    #[inline]
    fn sload(
        &mut self,
        key: StorageKey,
        skip_cold_load: bool,
    ) -> Result<StateLoad<&mut EvmStorageSlot>, JournalLoadErasedError> {
        self.sload_concrete_error(key, skip_cold_load)
            .map_err(|i| i.map(ErasedError::new))
    }

    /// Stores the storage slot.
    #[inline]
    fn sstore(
        &mut self,
        key: StorageKey,
        new: StorageValue,
        skip_cold_load: bool,
    ) -> Result<StateLoad<SStoreResult>, JournalLoadErasedError> {
        self.sstore_concrete_error(key, new, skip_cold_load)
            .map_err(|i| i.map(ErasedError::new))
    }

    /// Loads the code of the account. and returns it as reference.
    #[inline]
    fn load_code(&mut self) -> Result<&Bytecode, JournalLoadErasedError> {
        self.load_code_preserve_error()
            .map_err(|i| i.map(ErasedError::new))
    }
}
