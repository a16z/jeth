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
    hash_map::EntryRef, Address, AddressMap, HashSet, StorageKey, StorageValue, B256, KECCAK_EMPTY,
    U256,
};
use state::{Account, Bytecode, EvmStorageSlot};
use std::vec::Vec;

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

/// Copies `len` bytes of a fixed-size value through the library copy.
///
/// The length is hidden from the compiler so that a 20-byte or 32-byte value
/// with alignment 1 is moved by one call that works in words, not expanded in
/// place into single-byte loads and stores. The bytes copied are the same.
///
/// # Safety
///
/// `src` must be readable and `dst` writable for `len` bytes, and the two
/// ranges must not overlap.
#[inline(always)]
unsafe fn copy_fixed(src: *const u8, dst: *mut u8, len: usize) {
    // SAFETY: forwarded from the caller; `black_box` returns its argument.
    unsafe { core::ptr::copy_nonoverlapping(src, dst, core::hint::black_box(len)) }
}

/// Copies the 20 bytes of an address.
///
/// The bytes copied are those of [`copy_fixed`] with length 20. Two
/// placements are moved here by aligned reads and writes that stay inside the
/// 20 bytes: both pointers on an 8-byte boundary, and the source four bytes
/// past one with the destination on one. Every other placement goes through
/// the library copy as before.
///
/// # Safety
///
/// `src` must be readable and `dst` writable for 20 bytes, and the two ranges
/// must not overlap.
#[inline(always)]
#[allow(clippy::cast_ptr_alignment, clippy::cast_possible_truncation)]
unsafe fn copy_address(src: *const u8, dst: *mut u8) {
    let from = src as usize & 7;
    if dst as usize & 7 != 0 || from & 3 != 0 {
        // SAFETY: forwarded from the caller.
        unsafe { copy_fixed(src, dst, Address::len_bytes()) };
        return;
    }
    // SAFETY: the caller gives 20 readable bytes at `src` and 20 writable
    // bytes at `dst`. The destination is 8-aligned, so its two doublewords at
    // offsets 0 and 8 and its word at offset 16 are aligned and cover exactly
    // bytes 0..20. With `from == 0` the source is read the same way. With
    // `from == 4` the source word at offset 0 is 4-aligned and the two
    // doublewords at offsets 4 and 12 are 8-aligned; together they cover
    // exactly bytes 0..20. The values are taken as little-endian byte strings,
    // so each destination byte `i` receives source byte `i`: `low` holds
    // bytes 0..4, `middle` bytes 4..12 and `high` bytes 12..20.
    unsafe {
        if from == 0 {
            dst.cast::<u64>().write(src.cast::<u64>().read());
            dst.add(8).cast::<u64>().write(src.add(8).cast::<u64>().read());
            dst.add(16).cast::<u32>().write(src.add(16).cast::<u32>().read());
        } else {
            let low = u64::from(u32::from_le(src.cast::<u32>().read()));
            let middle = u64::from_le(src.add(4).cast::<u64>().read());
            let high = u64::from_le(src.add(12).cast::<u64>().read());
            dst.cast::<u64>().write((low | (middle << 32)).to_le());
            dst.add(8).cast::<u64>().write(((middle >> 32) | (high << 32)).to_le());
            // The shifted value is below 2^32, so the cast keeps all of it.
            dst.add(16).cast::<u32>().write(((high >> 32) as u32).to_le());
        }
    }
}

/// Slot lookup shared by the account handle and by the lookup that borrows
/// the address. The address is read only when the slot is cold or absent.
#[allow(clippy::too_many_arguments)]
#[inline(always)]
fn sload_slot<'s, DB: Database, ENTRY: JournalEntryTr>(
    address: &Address,
    account: &'s mut Account,
    journal_entries: &mut Vec<ENTRY>,
    access_list: &AddressMap<HashSet<StorageKey>>,
    transaction_id: usize,
    db: &mut DB,
    key: &StorageKey,
    skip_cold_load: bool,
) -> Result<StateLoad<&'s mut EvmStorageSlot>, JournalLoadError<DB::Error>> {
    // A retained account's slot table is rehashed at every doubling. When
    // it is full, grow it by about four instead. Only capacity changes:
    // keys, values, warmth and journal entries are those of the lookup below.
    let storage = &mut account.storage;
    if storage.len() == storage.capacity() {
        storage.reserve(3 * storage.len() + 16);
    }
    let (slot, is_cold) = match account.storage.entry_ref(key) {
        EntryRef::Occupied(occ) => {
            let slot = occ.into_mut();
            // skip load if account is cold.
            let mut is_cold = false;
            if slot.is_cold_transaction_id(transaction_id) {
                // is storage cold
                is_cold = access_list
                    .get(address)
                    .and_then(|v| v.get(key))
                    .is_none();

                if is_cold && skip_cold_load {
                    return Err(JournalLoadError::ColdLoadSkipped);
                }
                // A warm slot already has this transaction id and a clear
                // cold flag. Only cold slots need rebasing and marking.
                slot.mark_warm_with_transaction_id(transaction_id);
            }
            (slot, is_cold)
        }
        EntryRef::Vacant(vac) => {
            // is storage cold
            let is_cold = access_list
                .get(address)
                .and_then(|v| v.get(key))
                .is_none();

            if is_cold && skip_cold_load {
                return Err(JournalLoadError::ColdLoadSkipped);
            }
            // if storage was cleared, we don't need to ping db.
            let value = if account.status.contains(state::AccountStatus::Created) {
                StorageValue::ZERO
            } else {
                db.storage(*address, *key)?
            };

            let slot = vac.insert(EvmStorageSlot::new(value, transaction_id));
            (slot, is_cold)
        }
    };

    if is_cold {
        // add it to journal as cold loaded.
        journal_entries.push(ENTRY::storage_warmed(*address, *key));
    }

    Ok(StateLoad::new(slot, is_cold))
}

/// Loads a storage slot of an account that is already in the state, with the
/// address and the key borrowed.
///
/// Same lookup, warmth rule, database read and journal entry as
/// [`JournaledAccount::sload_concrete_error`] on a handle built for `address`
/// from the same parts. No handle is built, so the address is not copied.
#[allow(clippy::too_many_arguments)]
#[inline(never)]
pub fn sload_present_account<'s, DB: Database, ENTRY: JournalEntryTr>(
    address: &Address,
    account: &'s mut Account,
    journal_entries: &mut Vec<ENTRY>,
    access_list: &AddressMap<HashSet<StorageKey>>,
    transaction_id: usize,
    db: &mut DB,
    key: &StorageKey,
    skip_cold_load: bool,
) -> Result<StateLoad<&'s mut EvmStorageSlot>, JournalLoadError<DB::Error>> {
    sload_slot(
        address,
        account,
        journal_entries,
        access_list,
        transaction_id,
        db,
        key,
        skip_cold_load,
    )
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

    /// Creates new JournaledAccount from a borrowed address.
    ///
    /// Same value as [`Self::new`]. The 20 address bytes go into the handle
    /// by aligned words or through the library copy, not one byte at a time.
    #[inline]
    pub fn new_at(
        address: &Address,
        account: &'a mut Account,
        journal_entries: &'a mut Vec<ENTRY>,
        db: &'a mut DB,
        access_list: &'a AddressMap<HashSet<StorageKey>>,
        transaction_id: usize,
    ) -> Self {
        let mut out = core::mem::MaybeUninit::<Self>::uninit();
        let place = out.as_mut_ptr();
        // SAFETY: `place` points to storage for one `Self`. Each of the six
        // fields is written exactly once below and none is read before
        // `assume_init`. The address field is 20 bytes with alignment 1 and is
        // filled from a live reference to 20 bytes that cannot overlap the new
        // local. No field is dropped or overwritten.
        unsafe {
            copy_address(
                address.as_slice().as_ptr(),
                core::ptr::addr_of_mut!((*place).address).cast::<u8>(),
            );
            core::ptr::addr_of_mut!((*place).account).write(account);
            core::ptr::addr_of_mut!((*place).journal_entries).write(journal_entries);
            core::ptr::addr_of_mut!((*place).access_list).write(access_list);
            core::ptr::addr_of_mut!((*place).transaction_id).write(transaction_id);
            core::ptr::addr_of_mut!((*place).db).write(db);
            out.assume_init()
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
        self.sload_concrete_error_borrowed(&key, skip_cold_load)
    }

    /// Retain the caller's key storage across the out-of-line lookup. The key
    /// is copied only when an owning database or journal operation needs it.
    #[inline(never)]
    fn sload_concrete_error_borrowed(
        &mut self,
        key: &StorageKey,
        skip_cold_load: bool,
    ) -> Result<StateLoad<&mut EvmStorageSlot>, JournalLoadError<DB::Error>> {
        sload_slot(
            &self.address,
            &mut *self.account,
            &mut *self.journal_entries,
            self.access_list,
            self.transaction_id,
            &mut *self.db,
            key,
            skip_cold_load,
        )
    }

    #[cfg(test)]
    fn sload_control_reference(
        &mut self,
        key: StorageKey,
        skip_cold_load: bool,
    ) -> Result<StateLoad<&mut EvmStorageSlot>, JournalLoadError<DB::Error>> {
        let is_newly_created = self.account.is_created();
        let (slot, is_cold) = match self.account.storage.entry_ref(&key) {
            EntryRef::Occupied(occ) => {
                let slot = occ.into_mut();
                // skip load if account is cold.
                let mut is_cold = false;
                if slot.is_cold_transaction_id(self.transaction_id) {
                    // is storage cold
                    is_cold = self
                        .access_list
                        .get(&self.address)
                        .and_then(|v| v.get(&key))
                        .is_none();

                    if is_cold && skip_cold_load {
                        return Err(JournalLoadError::ColdLoadSkipped);
                    }
                    // A warm slot already has this transaction id and a clear
                    // cold flag. Only cold slots need rebasing and marking.
                    slot.mark_warm_with_transaction_id(self.transaction_id);
                }
                (slot, is_cold)
            }
            EntryRef::Vacant(vac) => {
                // is storage cold
                let is_cold = self
                    .access_list
                    .get(&self.address)
                    .and_then(|v| v.get(&key))
                    .is_none();

                if is_cold && skip_cold_load {
                    return Err(JournalLoadError::ColdLoadSkipped);
                }
                // if storage was cleared, we don't need to ping db.
                let value = if is_newly_created {
                    StorageValue::ZERO
                } else {
                    self.db.storage(self.address, key)?
                };

                let slot = vac.insert(EvmStorageSlot::new(value, self.transaction_id));
                (slot, is_cold)
            }
        };

        if is_cold {
            // add it to journal as cold loaded.
            self.journal_entries
                .push(ENTRY::storage_warmed(self.address, key));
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
        // touch the account so changes are tracked.
        self.touch();

        // assume that acc exists and load the slot.
        let slot = self.sload_concrete_error(key, skip_cold_load)?;

        let ret = Ok(StateLoad::new(
            SStoreResult {
                original_value: slot.original_value(),
                present_value: slot.present_value(),
                new_value: new,
            },
            slot.is_cold,
        ));

        // when new value is different from present, we need to add a journal entry and make a change.
        if slot.present_value != new {
            let previous_value = slot.present_value;
            // insert value into present state.
            slot.data.present_value = new;

            // add journal entry.
            self.journal_entries
                .push(ENTRY::storage_changed(self.address, key, previous_value));
        }

        ret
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
    #[inline]
    fn touch(&mut self) {
        if !self.account.status.is_touched() {
            self.account.mark_touch();
            self.journal_entries
                .push(ENTRY::account_touched(self.address));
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

#[cfg(test)]
mod tests {
    use super::*;
    use database_interface::EmptyDB;

    #[test]
    fn new_at_builds_the_same_handle_as_new() {
        for seed in 0u8..=255 {
            let mut bytes = [0u8; 20];
            for (i, byte) in bytes.iter_mut().enumerate() {
                *byte = seed.wrapping_mul(31).wrapping_add((i as u8).wrapping_mul(17));
            }
            let address = Address::from(bytes);
            let transaction_id = usize::from(seed) * 3 + 1;
            let access_list = AddressMap::default();
            let mut account = Account::default();
            account.info.nonce = u64::from(seed);
            let mut entries: Vec<JournalEntry> = Vec::new();
            let mut db = EmptyDB::default();
            let handle = JournaledAccount::new_at(
                &address,
                &mut account,
                &mut entries,
                &mut db,
                &access_list,
                transaction_id,
            );
            assert_eq!(handle.address, address);
            assert_eq!(handle.transaction_id, transaction_id);
            assert_eq!(handle.account.info.nonce, u64::from(seed));
            assert!(handle.journal_entries.is_empty());
            assert!(core::ptr::eq(handle.access_list, &access_list));
        }
    }

    #[test]
    fn copy_address_matches_a_slice_copy_at_every_placement() {
        #[repr(align(8))]
        struct Words([u8; 40]);

        for from in 0..8 {
            for to in 0..8 {
                for seed in [0u8, 1, 0x5a, 0xff] {
                    let mut source = Words([0; 40]);
                    for (i, byte) in source.0.iter_mut().enumerate() {
                        *byte = seed ^ (i as u8).wrapping_mul(29).wrapping_add(7);
                    }
                    let mut copied = Words([!seed; 40]);
                    let mut expected = [!seed; 40];
                    expected[to..to + 20].copy_from_slice(&source.0[from..from + 20]);
                    // SAFETY: both ranges are 20 bytes inside separate
                    // 40-byte arrays.
                    unsafe {
                        copy_address(source.0.as_ptr().add(from), copied.0.as_mut_ptr().add(to));
                    }
                    assert_eq!(copied.0, expected, "from {from} to {to} seed {seed}");
                }
            }
        }
    }

    #[test]
    fn borrowed_key_matches_control_warmth_and_gas_inputs() {
        let address = Address::from([0x47; 20]);
        let key = U256::MAX;
        for created in [false, true] {
            for initial in 0..4 {
                for prewarmed in [false, true] {
                    for skip in [false, true] {
                        for transaction_id in [1, 2] {
                            let mut reference_account = Account::default();
                            if created {
                                reference_account.mark_created();
                            }
                            if initial != 0 {
                                let mut slot = EvmStorageSlot::new(U256::from(13), 1);
                                slot.present_value = U256::from(19);
                                if initial == 2 {
                                    slot.mark_cold();
                                }
                                if initial == 3 {
                                    slot.transaction_id = 0;
                                }
                                reference_account.storage.insert(key, slot);
                            }
                            let mut actual_account = reference_account.clone();
                            let mut access_list = AddressMap::default();
                            if prewarmed {
                                access_list.insert(address, HashSet::from_iter([key]));
                            }
                            let mut reference_entries: Vec<JournalEntry> = Vec::new();
                            let mut actual_entries: Vec<JournalEntry> = Vec::new();
                            let mut reference_db = EmptyDB::default();
                            let mut actual_db = EmptyDB::default();
                            // The second access checks both repeat warmth and the state
                            // left behind by ColdLoadSkipped on the first access.
                            for skip_cold_load in [skip, false, true] {
                                let expected = JournaledAccount::new(
                                    address,
                                    &mut reference_account,
                                    &mut reference_entries,
                                    &mut reference_db,
                                    &access_list,
                                    transaction_id,
                                )
                                .sload_control_reference(key, skip_cold_load)
                                .map(|value| (value.is_cold, value.data.clone()))
                                .map_err(|error| {
                                    matches!(error, JournalLoadError::ColdLoadSkipped)
                                });
                                let actual = JournaledAccount::new(
                                    address,
                                    &mut actual_account,
                                    &mut actual_entries,
                                    &mut actual_db,
                                    &access_list,
                                    transaction_id,
                                )
                                .sload_concrete_error(key, skip_cold_load)
                                .map(|value| (value.is_cold, value.data.clone()))
                                .map_err(|error| {
                                    matches!(error, JournalLoadError::ColdLoadSkipped)
                                });
                                assert_eq!(actual, expected);
                                assert_eq!(actual_account, reference_account);
                                assert_eq!(actual_entries, reference_entries);
                            }
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn borrowed_slot_entry_preserves_miss_skip_and_original_values() {
        let mut seed = 0xcafe_babe_dead_beefu64;
        for i in 0..64 {
            let key = match i {
                0 => U256::ZERO,
                1 => U256::MAX,
                2 => U256::from(1) << 128,
                _ => U256::from_limbs(core::array::from_fn(|_| {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    seed
                })),
            };
            let mut account = Account::default();
            let mut entries: Vec<JournalEntry> = Vec::new();
            let access_list = AddressMap::default();
            let mut db = EmptyDB::default();
            let mut journal = JournaledAccount::new(
                Address::ZERO,
                &mut account,
                &mut entries,
                &mut db,
                &access_list,
                1,
            );
            assert!(matches!(
                journal.sload_concrete_error(key, true),
                Err(JournalLoadError::ColdLoadSkipped)
            ));
            assert!(journal.account.storage.is_empty());
            assert!(journal.journal_entries.is_empty());
            {
                let value = journal.sload_concrete_error(key, false).unwrap();
                assert!(value.is_cold);
                assert_eq!(value.original_value(), U256::ZERO);
                assert_eq!(value.present_value(), U256::ZERO);
            }
            assert_eq!(journal.journal_entries.len(), 1);
            let first = journal
                .sstore_concrete_error(key, U256::from(7), false)
                .unwrap();
            assert!(!first.is_cold);
            assert_eq!(first.original_value, U256::ZERO);
            assert_eq!(first.present_value, U256::ZERO);
            assert_eq!(first.new_value, U256::from(7));
            let second = journal
                .sstore_concrete_error(key, U256::ZERO, false)
                .unwrap();
            assert!(!second.is_cold);
            assert_eq!(second.original_value, U256::ZERO);
            assert_eq!(second.present_value, U256::from(7));
            assert_eq!(second.new_value, U256::ZERO);
            assert_eq!(journal.account.storage.len(), 1);
            assert_eq!(journal.account.storage[&key].original_value(), U256::ZERO);
            assert_eq!(journal.account.storage[&key].present_value(), U256::ZERO);
        }
    }

    #[test]
    fn warm_slot_skips_writes_but_cold_slots_still_rebase() {
        let address = Address::ZERO;
        let key = U256::from(1);
        let mut account = Account::default();
        let mut slot = EvmStorageSlot::new(U256::from(3), 1);
        slot.present_value = U256::from(5);
        account.storage.insert(key, slot);
        let mut entries: Vec<JournalEntry> = Vec::new();
        let access_list = AddressMap::default();
        let mut db = EmptyDB::default();
        {
            let mut journal = JournaledAccount::new(
                address,
                &mut account,
                &mut entries,
                &mut db,
                &access_list,
                1,
            );
            let loaded = journal.sload_concrete_error(key, true).unwrap();
            assert!(!loaded.is_cold);
            assert_eq!(loaded.original_value(), U256::from(3));
            assert_eq!(loaded.present_value(), U256::from(5));
        }
        assert!(entries.is_empty());
        {
            let mut journal = JournaledAccount::new(
                address,
                &mut account,
                &mut entries,
                &mut db,
                &access_list,
                2,
            );
            assert!(matches!(
                journal.sload_concrete_error(key, true),
                Err(JournalLoadError::ColdLoadSkipped)
            ));
            assert_eq!(
                journal.account.storage[&key].original_value(),
                U256::from(3)
            );
            let loaded = journal.sload_concrete_error(key, false).unwrap();
            assert!(loaded.is_cold);
            assert_eq!(loaded.original_value(), U256::from(5));
            assert_eq!(loaded.transaction_id, 2);
            assert!(!loaded.is_cold_transaction_id(2));
        }
        assert_eq!(entries, vec![JournalEntry::StorageWarmed { address, key }]);
        account.storage.get_mut(&key).unwrap().mark_cold();
        let mut access_list = AddressMap::default();
        access_list.insert(address, HashSet::from_iter([key]));
        let mut journal = JournaledAccount::new(
            address,
            &mut account,
            &mut entries,
            &mut db,
            &access_list,
            2,
        );
        let loaded = journal.sload_concrete_error(key, true).unwrap();
        assert!(!loaded.is_cold);
        assert!(!loaded.is_cold_transaction_id(2));
        assert_eq!(entries.len(), 1);
    }

    #[test]
    fn storage_growth_hint_preserves_slots_warmth_and_entries() {
        let address = Address::ZERO;
        let mut account = Account::default();
        let mut entries: Vec<JournalEntry> = Vec::new();
        let access_list = AddressMap::default();
        let mut db = EmptyDB::default();
        let mut journal = JournaledAccount::new(
            address,
            &mut account,
            &mut entries,
            &mut db,
            &access_list,
            1,
        );
        for i in 0..300u64 {
            let key = U256::from(i);
            assert!(matches!(
                journal.sload_concrete_error(key, true),
                Err(JournalLoadError::ColdLoadSkipped)
            ));
            assert_eq!(journal.account.storage.len(), i as usize);
            {
                let loaded = journal.sload_concrete_error(key, false).unwrap();
                assert!(loaded.is_cold);
                assert_eq!(loaded.original_value(), U256::ZERO);
                assert_eq!(loaded.present_value(), U256::ZERO);
            }
            {
                let again = journal.sload_concrete_error(key, true).unwrap();
                assert!(!again.is_cold);
            }
            let stored = journal
                .sstore_concrete_error(key, U256::from(i + 1), false)
                .unwrap();
            assert!(!stored.is_cold);
            assert_eq!(stored.new_value, U256::from(i + 1));
            assert_eq!(journal.account.storage.len(), i as usize + 1);
            assert!(journal.account.storage.capacity() >= journal.account.storage.len());
        }
        for i in 0..300u64 {
            let slot = &journal.account.storage[&U256::from(i)];
            assert_eq!(slot.original_value(), U256::ZERO);
            assert_eq!(slot.present_value(), U256::from(i + 1));
        }
        let warmed = journal
            .journal_entries
            .iter()
            .filter(|entry| matches!(entry, JournalEntry::StorageWarmed { .. }))
            .count();
        assert_eq!(warmed, 300);
    }
}
