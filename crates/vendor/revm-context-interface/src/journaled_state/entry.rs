//! Contains the journal entry trait and implementations.
//!
//! Journal entries are used to track changes to the state and are used to revert it.
//!
//! They are created when there is change to the state from loading (making it warm), changes to the balance,
//! or removal of the storage slot. Check [`JournalEntryTr`] for more details.

use primitives::{Address, StorageKey, StorageValue, KECCAK_EMPTY, PRECOMPILE3, U256};
use state::{Account, EvmState, EvmStorageSlot, TransientStorage};
use std::vec::Vec;

/// Trait for tracking and reverting state changes in the EVM.
/// Journal entry contains information about state changes that can be reverted.
pub trait JournalEntryTr {
    /// Creates a journal entry for when an account is accessed and marked as "warm" for gas metering
    fn account_warmed(address: Address) -> Self;

    /// Creates a journal entry for when an account is destroyed via SELFDESTRUCT
    /// Records the target address that received the destroyed account's balance,
    /// whether the account was already destroyed, and its balance before destruction
    /// on revert, the balance is transferred back to the original account
    fn account_destroyed(
        address: Address,
        target: Address,
        destroyed_status: SelfdestructionRevertStatus,
        had_balance: U256,
    ) -> Self;

    /// Creates a journal entry for when an account is "touched" - accessed in a way that may require saving it.
    /// If account is empty and touch it will be removed from the state (EIP-161 state clear EIP)
    fn account_touched(address: Address) -> Self;

    /// Creates a journal entry for a balance transfer between accounts
    fn balance_transfer(from: Address, to: Address, balance: U256) -> Self;

    /// Creates a journal entry for when an account's balance is changed.
    fn balance_changed(address: Address, old_balance: U256) -> Self;

    /// Creates a journal entry for when an account's nonce is changed.
    fn nonce_changed(address: Address, previous_nonce: u64) -> Self;

    /// Creates a journal entry for when an account's nonce is bumped.
    fn nonce_bumped(address: Address) -> Self;

    /// Creates a journal entry for when a new account is created
    fn account_created(address: Address, is_created_globally: bool) -> Self;

    /// Creates a journal entry for when a storage slot is modified
    /// Records the previous value for reverting
    fn storage_changed(address: Address, key: StorageKey, had_value: StorageValue) -> Self;

    /// Creates a journal entry for when a storage slot is accessed and marked as "warm" for gas metering
    /// This is called with SLOAD opcode.
    fn storage_warmed(address: Address, key: StorageKey) -> Self;

    /// Creates a journal entry for when a transient storage slot is modified (EIP-1153)
    /// Records the previous value for reverting
    fn transient_storage_changed(
        address: Address,
        key: StorageKey,
        had_value: StorageValue,
    ) -> Self;

    /// Creates a journal entry for when an account's code is modified
    fn code_changed(address: Address) -> Self;

    /// Reverts the state change recorded by this journal entry
    ///
    /// More information on what is reverted can be found in [`JournalEntry`] enum.
    ///
    /// If transient storage is not provided, revert on transient storage will not be performed.
    /// This is used when we revert whole transaction and know that transient storage is empty.
    ///
    /// # Notes
    ///
    /// The spurious dragon flag is used to skip revertion 0x000..0003 precompile. This
    /// Behaviour is special and it caused by bug in Geth and Parity that is explained in [PR#716](https://github.com/ethereum/EIPs/issues/716).
    ///
    /// From yellow paper:
    /// ```text
    /// K.1. Deletion of an Account Despite Out-of-gas. At block 2675119, in the transaction 0xcf416c536ec1a19ed1fb89e
    /// 4ec7ffb3cf73aa413b3aa9b77d60e4fd81a4296ba, an account at address 0x03 was called and an out-of-gas occurred during
    /// the call. Against the equation (209), this added 0x03 in the set of touched addresses, and this transaction turned σ[0x03]
    /// into ∅.
    /// ```
    fn revert(
        self,
        state: &mut EvmState,
        transient_storage: Option<&mut TransientStorage>,
        is_spurious_dragon_enabled: bool,
    );

    /// Returns true if this entry already records a `StorageChanged` revert for `(address, key)`.
    #[doc(hidden)]
    #[inline(always)]
    fn is_storage_changed_for(&self, _address: &Address, _key: &StorageKey) -> bool {
        false
    }

    /// Reverts all entries in `entries[start..]` in reverse order and truncates `entries` to `start`.
    fn revert_slice(
        entries: &mut Vec<Self>,
        start: usize,
        state: &mut EvmState,
        mut transient_storage: Option<&mut TransientStorage>,
        is_spurious_dragon_enabled: bool,
    ) where
        Self: Sized,
    {
        for entry in entries.drain(start..).rev() {
            entry.revert(
                state,
                transient_storage.as_deref_mut(),
                is_spurious_dragon_enabled,
            );
        }
    }
}

/// Status of selfdestruction revert.
///
/// Global selfdestruction means that selfdestruct is called for first time in global scope.
///
/// Locally selfdesturction that selfdestruct is called for first time in one transaction scope.
///
/// Repeated selfdestruction means local selfdesturction was already called in one transaction scope.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub enum SelfdestructionRevertStatus {
    /// Selfdestruct is called for first time in global scope.
    GloballySelfdestroyed,
    /// Selfdestruct is called for first time in one transaction scope.
    LocallySelfdestroyed,
    /// Selfdestruct is called again in one transaction scope.
    RepeatedSelfdestruction,
}

/// Journal entries that are used to track changes to the state and are used to revert it.
#[derive(Debug, Clone, PartialEq, Eq, Hash)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
// Jolt expands sub-word loads/stores into multiple rows. Keep the tag
// and variant payloads word-aligned; serialized encodings are unchanged.
#[repr(u64)]
pub enum JournalEntry {
    /// Used to mark account that is warm inside EVM in regard to EIP-2929 AccessList.
    /// Action: We will add Account to state.
    /// Revert: we will remove account from state.
    AccountWarmed {
        /// Address of warmed account.
        address: Address,
    },
    /// Mark account to be destroyed and journal balance to be reverted
    /// Action: Mark account and transfer the balance
    /// Revert: Unmark the account and transfer balance back
    AccountDestroyed {
        /// Balance of account got transferred to target.
        had_balance: U256,
        /// Address of account to be destroyed.
        address: Address,
        /// Address of account that received the balance.
        target: Address,
        /// Status of selfdestruction revert.
        destroyed_status: SelfdestructionRevertStatus,
    },
    /// Loading account does not mean that account will need to be added to MerkleTree (touched).
    /// Only when account is called (to execute contract or transfer balance) only then account is made touched.
    /// Action: Mark account touched
    /// Revert: Unmark account touched
    AccountTouched {
        /// Address of account that is touched.
        address: Address,
    },
    /// Balance changed
    /// Action: Balance changed
    /// Revert: Revert to previous balance
    BalanceChange {
        /// New balance of account.
        old_balance: U256,
        /// Address of account that had its balance changed.
        address: Address,
    },
    /// Transfer balance between two accounts
    /// Action: Transfer balance
    /// Revert: Transfer balance back
    BalanceTransfer {
        /// Balance that is transferred.
        balance: U256,
        /// Address of account that sent the balance.
        from: Address,
        /// Address of account that received the balance.
        to: Address,
    },
    /// Increment nonce
    /// Action: Set nonce
    /// Revert: Revert to previous nonce
    NonceChange {
        /// Address of account that had its nonce changed.
        /// Nonce is incremented by one.
        address: Address,
        /// Previous nonce of account.
        previous_nonce: u64,
    },
    /// Increment nonce
    /// Action: Increment nonce by one
    /// Revert: Decrement nonce by one
    NonceBump {
        /// Address of account that had its nonce changed.
        /// Nonce is incremented by one.
        address: Address,
    },
    /// Create account:
    /// Actions: Mark account as created
    /// Revert: Unmark account as created and reset nonce to zero.
    AccountCreated {
        /// Address of account that is created.
        /// On revert, this account will be set to empty.
        address: Address,
        /// If account is created globally for first time.
        is_created_globally: bool,
    },
    /// Entry used to track storage changes
    /// Action: Storage change
    /// Revert: Revert to previous value
    StorageChanged {
        /// Key of storage slot that is changed.
        key: StorageKey,
        /// Previous value of storage slot.
        had_value: StorageValue,
        /// Address of account that had its storage changed.
        address: Address,
    },
    /// Entry used to track storage warming introduced by EIP-2929.
    /// Action: Storage warmed
    /// Revert: Revert to cold state
    StorageWarmed {
        /// Key of storage slot that is warmed.
        key: StorageKey,
        /// Address of account that had its storage warmed. By SLOAD or SSTORE opcode.
        address: Address,
    },
    /// It is used to track an EIP-1153 transient storage change.
    /// Action: Transient storage changed.
    /// Revert: Revert to previous value.
    TransientStorageChange {
        /// Key of transient storage slot that is changed.
        key: StorageKey,
        /// Previous value of transient storage slot.
        had_value: StorageValue,
        /// Address of account that had its transient storage changed.
        address: Address,
    },
    /// Code changed
    /// Action: Account code changed
    /// Revert: Revert to previous bytecode.
    CodeChange {
        /// Address of account that had its code changed.
        address: Address,
    },
}
impl JournalEntryTr for JournalEntry {
    #[inline(always)]
    fn account_warmed(address: Address) -> Self {
        JournalEntry::AccountWarmed { address }
    }

    #[inline(always)]
    fn account_destroyed(
        address: Address,
        target: Address,
        destroyed_status: SelfdestructionRevertStatus,
        had_balance: StorageValue,
    ) -> Self {
        JournalEntry::AccountDestroyed {
            address,
            target,
            destroyed_status,
            had_balance,
        }
    }

    #[inline(always)]
    fn account_touched(address: Address) -> Self {
        JournalEntry::AccountTouched { address }
    }

    #[inline(always)]
    fn balance_changed(address: Address, old_balance: U256) -> Self {
        JournalEntry::BalanceChange {
            address,
            old_balance,
        }
    }

    #[inline(always)]
    fn balance_transfer(from: Address, to: Address, balance: U256) -> Self {
        JournalEntry::BalanceTransfer { from, to, balance }
    }

    #[inline(always)]
    fn account_created(address: Address, is_created_globally: bool) -> Self {
        JournalEntry::AccountCreated {
            address,
            is_created_globally,
        }
    }

    #[inline(always)]
    fn storage_changed(address: Address, key: StorageKey, had_value: StorageValue) -> Self {
        JournalEntry::StorageChanged {
            address,
            key,
            had_value,
        }
    }

    #[inline(always)]
    fn nonce_changed(address: Address, previous_nonce: u64) -> Self {
        JournalEntry::NonceChange {
            address,
            previous_nonce,
        }
    }

    #[inline(always)]
    fn nonce_bumped(address: Address) -> Self {
        JournalEntry::NonceBump { address }
    }

    #[inline(always)]
    fn storage_warmed(address: Address, key: StorageKey) -> Self {
        JournalEntry::StorageWarmed { address, key }
    }

    #[inline(always)]
    fn transient_storage_changed(
        address: Address,
        key: StorageKey,
        had_value: StorageValue,
    ) -> Self {
        JournalEntry::TransientStorageChange {
            address,
            key,
            had_value,
        }
    }

    #[inline(always)]
    fn code_changed(address: Address) -> Self {
        JournalEntry::CodeChange { address }
    }

    fn revert(
        self,
        state: &mut EvmState,
        transient_storage: Option<&mut TransientStorage>,
        is_spurious_dragon_enabled: bool,
    ) {
        match self {
            JournalEntry::AccountWarmed { address } => {
                state.get_mut(&address).unwrap().mark_cold();
            }
            JournalEntry::AccountTouched { address } => {
                if is_spurious_dragon_enabled && address == PRECOMPILE3 {
                    return;
                }
                // remove touched status
                state.get_mut(&address).unwrap().unmark_touch();
            }
            JournalEntry::AccountDestroyed {
                address,
                target,
                destroyed_status,
                had_balance,
            } => {
                let account = state.get_mut(&address).unwrap();
                // set previous state of selfdestructed flag, as there could be multiple
                // selfdestructs in one transaction.
                match destroyed_status {
                    SelfdestructionRevertStatus::GloballySelfdestroyed => {
                        account.unmark_selfdestruct();
                        account.unmark_selfdestructed_locally();
                    }
                    SelfdestructionRevertStatus::LocallySelfdestroyed => {
                        account.unmark_selfdestructed_locally();
                    }
                    // do nothing on repeated selfdestruction
                    SelfdestructionRevertStatus::RepeatedSelfdestruction => (),
                }

                account.info.balance += had_balance;

                if address != target {
                    let target = state.get_mut(&target).unwrap();
                    target.info.balance -= had_balance;
                }
            }
            JournalEntry::BalanceChange {
                address,
                old_balance,
            } => {
                let account = state.get_mut(&address).unwrap();
                account.info.balance = old_balance;
            }
            JournalEntry::BalanceTransfer { from, to, balance } => {
                // we don't need to check overflow and underflow when adding and subtracting the balance.
                let from = state.get_mut(&from).unwrap();
                from.info.balance += balance;
                let to = state.get_mut(&to).unwrap();
                to.info.balance -= balance;
            }
            JournalEntry::NonceChange {
                address,
                previous_nonce,
            } => {
                state.get_mut(&address).unwrap().info.nonce = previous_nonce;
            }
            JournalEntry::NonceBump { address } => {
                let nonce = &mut state.get_mut(&address).unwrap().info.nonce;
                *nonce = nonce.saturating_sub(1);
            }
            JournalEntry::AccountCreated {
                address,
                is_created_globally,
            } => {
                let account = &mut state.get_mut(&address).unwrap();
                account.unmark_created_locally();
                if is_created_globally {
                    account.unmark_created();
                }
                // only account that have nonce == 0 can be created so it is safe to set it to 0.
                account.info.nonce = 0;
            }
            JournalEntry::StorageWarmed { address, key } => {
                state
                    .get_mut(&address)
                    .unwrap()
                    .storage
                    .get_mut(&key)
                    .unwrap()
                    .mark_cold();
            }
            JournalEntry::StorageChanged {
                address,
                key,
                had_value,
            } => {
                state
                    .get_mut(&address)
                    .unwrap()
                    .storage
                    .get_mut(&key)
                    .unwrap()
                    .present_value = had_value;
            }
            JournalEntry::TransientStorageChange {
                address,
                key,
                had_value,
            } => {
                let Some(transient_storage) = transient_storage else {
                    return;
                };
                let tkey = (address, key);
                if had_value.is_zero() {
                    // if previous value is zero, remove it
                    transient_storage.remove(&tkey);
                } else {
                    // if not zero, reinsert old value to transient storage.
                    transient_storage.insert(tkey, had_value);
                }
            }
            JournalEntry::CodeChange { address } => {
                let acc = state.get_mut(&address).unwrap();
                acc.info.code_hash = KECCAK_EMPTY;
                acc.info.code = None;
            }
        }
    }

    #[inline(always)]
    fn is_storage_changed_for(&self, addr: &Address, k: &StorageKey) -> bool {
        matches!(
            self,
            JournalEntry::StorageChanged { address, key, .. } if address == addr && key == k
        )
    }

    fn revert_slice(
        entries: &mut Vec<Self>,
        start: usize,
        state: &mut EvmState,
        mut transient_storage: Option<&mut TransientStorage>,
        is_spurious_dragon_enabled: bool,
    ) {
        // No revert arm inserts into or removes from `state` or `account.storage`,
        // so cached raw pointers stay valid until replaced or cleared before a new map lookup.
        struct RevertCache {
            addr: Option<Address>,
            acc: *mut Account,
            slot_key: StorageKey,
            slot: *mut EvmStorageSlot,
        }

        impl RevertCache {
            #[inline(always)]
            fn clear(&mut self) {
                self.addr = None;
                self.acc = core::ptr::null_mut();
                self.slot = core::ptr::null_mut();
            }

            #[inline(always)]
            fn account<'a>(&mut self, state: &'a mut EvmState, addr: &Address) -> &'a mut Account {
                self.slot = core::ptr::null_mut();
                if self.addr.as_ref() == Some(addr) {
                    // SAFETY: `self.acc` points to `state[addr]`, no structural mutation occurred,
                    // and no other reference into `state` is active.
                    unsafe { &mut *self.acc }
                } else {
                    self.account_miss(state, addr)
                }
            }

            #[cold]
            #[inline(never)]
            fn account_miss<'a>(
                &mut self,
                state: &'a mut EvmState,
                addr: &Address,
            ) -> &'a mut Account {
                let acc = state.get_mut(addr).unwrap();
                self.addr = Some(*addr);
                self.acc = acc as *mut Account;
                // SAFETY: derived from `self.acc` with exclusive access to `state`.
                unsafe { &mut *self.acc }
            }

            #[inline(always)]
            fn storage_slot<'a>(
                &mut self,
                state: &'a mut EvmState,
                addr: &Address,
                key: &StorageKey,
            ) -> &'a mut EvmStorageSlot {
                if !self.slot.is_null() && self.slot_key == *key && self.addr.as_ref() == Some(addr)
                {
                    // SAFETY: `self.slot` points to `state[addr].storage[key]` and no
                    // structural mutation or conflicting borrow occurred.
                    return unsafe { &mut *self.slot };
                }
                self.storage_slot_miss(state, addr, key)
            }

            #[cold]
            #[inline(never)]
            fn storage_slot_miss<'a>(
                &mut self,
                state: &'a mut EvmState,
                addr: &Address,
                key: &StorageKey,
            ) -> &'a mut EvmStorageSlot {
                let acc = self.account(state, addr);
                let slot = acc.storage.get_mut(key).unwrap();
                self.slot_key = *key;
                self.slot = slot as *mut EvmStorageSlot;
                // SAFETY: derived from `self.slot` with exclusive access to `state`.
                unsafe { &mut *self.slot }
            }
        }

        let mut cache = RevertCache {
            addr: None,
            acc: core::ptr::null_mut(),
            slot_key: StorageKey::ZERO,
            slot: core::ptr::null_mut(),
        };

        for entry in entries[start..].iter().rev() {
            match entry {
                JournalEntry::StorageChanged {
                    address,
                    key,
                    had_value,
                } => {
                    cache.storage_slot(state, address, key).present_value = *had_value;
                }
                JournalEntry::StorageWarmed { address, key } => {
                    cache.storage_slot(state, address, key).mark_cold();
                }
                JournalEntry::AccountWarmed { address } => {
                    cache.account(state, address).mark_cold();
                }
                JournalEntry::AccountTouched { address } => {
                    if is_spurious_dragon_enabled && *address == PRECOMPILE3 {
                        continue;
                    }
                    cache.account(state, address).unmark_touch();
                }
                JournalEntry::AccountDestroyed {
                    address,
                    target,
                    destroyed_status,
                    had_balance,
                } => {
                    cache.clear();
                    let account = state.get_mut(address).unwrap();
                    match destroyed_status {
                        SelfdestructionRevertStatus::GloballySelfdestroyed => {
                            account.unmark_selfdestruct();
                            account.unmark_selfdestructed_locally();
                        }
                        SelfdestructionRevertStatus::LocallySelfdestroyed => {
                            account.unmark_selfdestructed_locally();
                        }
                        SelfdestructionRevertStatus::RepeatedSelfdestruction => (),
                    }
                    account.info.balance += *had_balance;
                    if address != target {
                        let target_acc = state.get_mut(target).unwrap();
                        target_acc.info.balance -= *had_balance;
                    }
                }
                JournalEntry::BalanceChange {
                    address,
                    old_balance,
                } => {
                    cache.account(state, address).info.balance = *old_balance;
                }
                JournalEntry::BalanceTransfer { from, to, balance } => {
                    cache.clear();
                    let from_acc = state.get_mut(from).unwrap();
                    from_acc.info.balance += *balance;
                    let to_acc = state.get_mut(to).unwrap();
                    to_acc.info.balance -= *balance;
                }
                JournalEntry::NonceChange {
                    address,
                    previous_nonce,
                } => {
                    cache.account(state, address).info.nonce = *previous_nonce;
                }
                JournalEntry::NonceBump { address } => {
                    let nonce = &mut cache.account(state, address).info.nonce;
                    *nonce = nonce.saturating_sub(1);
                }
                JournalEntry::AccountCreated {
                    address,
                    is_created_globally,
                } => {
                    let account = cache.account(state, address);
                    account.unmark_created_locally();
                    if *is_created_globally {
                        account.unmark_created();
                    }
                    account.info.nonce = 0;
                }
                JournalEntry::TransientStorageChange {
                    address,
                    key,
                    had_value,
                } => {
                    let Some(ts) = transient_storage.as_deref_mut() else {
                        continue;
                    };
                    let tkey = (*address, *key);
                    if had_value.is_zero() {
                        ts.remove(&tkey);
                    } else {
                        ts.insert(tkey, *had_value);
                    }
                }
                JournalEntry::CodeChange { address } => {
                    let acc = cache.account(state, address);
                    acc.info.code_hash = KECCAK_EMPTY;
                    acc.info.code = None;
                }
            }
        }
        entries.truncate(start);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use primitives::{address, B256};
    use state::{bytecode::Bytecode, Account, AccountInfo, AccountStatus, EvmStorageSlot};

    #[test]
    fn revert_slice_restores_all_variants_and_spurious_dragon_precompile3() {
        let a = address!("00000000000000000000000000000000000000a1");
        let b = address!("00000000000000000000000000000000000000b2");
        let k1 = StorageKey::from(1);
        let k2 = StorageKey::from(2);

        let mut acc_a = Account::from(AccountInfo {
            balance: U256::from(500),
            nonce: 5,
            code_hash: B256::repeat_byte(0x11),
            code: Some(Bytecode::new_legacy([0x00].into())),
            account_id: None,
        });
        acc_a.status = AccountStatus::Touched
            | AccountStatus::Created
            | AccountStatus::CreatedLocal
            | AccountStatus::SelfDestructed
            | AccountStatus::SelfDestructedLocal;
        acc_a.transaction_id = 1;
        acc_a
            .storage
            .insert(k1, EvmStorageSlot::new_changed(U256::from(10), U256::from(30), 1));
        acc_a
            .storage
            .insert(k2, EvmStorageSlot::new(U256::from(7), 1));

        let mut acc_b = Account::from(AccountInfo {
            balance: U256::from(900),
            nonce: 3,
            code_hash: KECCAK_EMPTY,
            code: None,
            account_id: None,
        });
        acc_b.status = AccountStatus::Touched;
        acc_b.transaction_id = 1;

        let mut pre3 = Account::from(AccountInfo::default());
        pre3.status = AccountStatus::Touched;
        pre3.transaction_id = 1;

        let mut state: EvmState = EvmState::default();
        state.insert(a, acc_a);
        state.insert(b, acc_b);
        state.insert(PRECOMPILE3, pre3);

        let mut transient = TransientStorage::default();
        transient.insert((a, k1), U256::from(99));
        transient.insert((a, k2), U256::from(88));

        let sentinel = JournalEntry::AccountWarmed { address: b };
        let mut entries = std::vec![
            sentinel.clone(),
            JournalEntry::AccountWarmed { address: a },
            JournalEntry::AccountTouched { address: b },
            JournalEntry::AccountTouched {
                address: PRECOMPILE3,
            },
            JournalEntry::StorageWarmed {
                address: a,
                key: k2,
            },
            JournalEntry::StorageChanged {
                address: a,
                key: k1,
                had_value: U256::from(10),
            },
            JournalEntry::StorageChanged {
                address: a,
                key: k1,
                had_value: U256::from(20),
            },
            JournalEntry::BalanceChange {
                address: a,
                old_balance: U256::from(400),
            },
            JournalEntry::BalanceTransfer {
                from: a,
                to: b,
                balance: U256::from(50),
            },
            JournalEntry::AccountDestroyed {
                address: a,
                target: b,
                destroyed_status: SelfdestructionRevertStatus::GloballySelfdestroyed,
                had_balance: U256::from(25),
            },
            JournalEntry::NonceChange {
                address: a,
                previous_nonce: 2,
            },
            JournalEntry::NonceBump { address: b },
            JournalEntry::AccountCreated {
                address: a,
                is_created_globally: true,
            },
            JournalEntry::TransientStorageChange {
                address: a,
                key: k1,
                had_value: U256::ZERO,
            },
            JournalEntry::TransientStorageChange {
                address: a,
                key: k2,
                had_value: U256::from(42),
            },
            JournalEntry::CodeChange { address: a },
        ];

        JournalEntry::revert_slice(&mut entries, 1, &mut state, Some(&mut transient), true);
        assert_eq!(entries, std::vec![sentinel]);

        let ra = &state[&a];
        assert!(ra.is_cold_transaction_id(1));
        assert!(!ra.is_created());
        assert!(!ra.is_created_locally());
        assert!(!ra.is_selfdestructed());
        assert!(!ra.is_selfdestructed_locally());
        assert_eq!(ra.info.nonce, 2);
        // BalanceChange(400) applied after BalanceTransfer(+50) and AccountDestroyed(+25) in reverse.
        assert_eq!(ra.info.balance, U256::from(400));
        assert_eq!(ra.info.code_hash, KECCAK_EMPTY);
        assert!(ra.info.code.is_none());
        assert_eq!(ra.storage[&k1].present_value, U256::from(10));
        assert!(ra.storage[&k2].is_cold_transaction_id(1));

        let rb = &state[&b];
        assert!(!rb.is_touched());
        assert_eq!(rb.info.nonce, 2);
        assert_eq!(rb.info.balance, U256::from(900 - 25 - 50));

        // Spurious Dragon preserves touched status on PRECOMPILE3 (0x03).
        assert!(state[&PRECOMPILE3].is_touched());
        let mut pre3_entries = std::vec![JournalEntry::AccountTouched {
            address: PRECOMPILE3,
        }];
        JournalEntry::revert_slice(&mut pre3_entries, 0, &mut state, None, false);
        assert!(!state[&PRECOMPILE3].is_touched());

        assert_eq!(transient.get(&(a, k1)), None);
        assert_eq!(transient.get(&(a, k2)), Some(&U256::from(42)));
    }
}
