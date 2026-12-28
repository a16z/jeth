//! Module containing the [`JournalInner`] that is part of [`crate::Journal`].
use super::warm_addresses::WarmAddresses;
use bytecode::Bytecode;
use context_interface::{
    context::{SStoreResult, StateLoad, SelfDestructResult},
    journaled_state::{
        account::{
            map_get_mut_cached, map_insert_cached, JournaledAccount, JournaledAccountTr,
            SlotLoadCtx,
        },
        entry::{JournalEntryTr, SelfdestructionRevertStatus},
        AccountLoad, JournalCheckpoint, JournalLoadError, TransferError,
    },
};
use core::mem;
use database_interface::Database;
use primitives::{
    eip7708::{BURN_LOG_TOPIC, ETH_TRANSFER_LOG_ADDRESS, ETH_TRANSFER_LOG_TOPIC},
    hardfork::SpecId::{self, *},
    hints_util::unlikely,
    Address, Bytes, HashMap, Log, LogData, StorageKey, StorageValue, B256, KECCAK_EMPTY, U256,
};
use state::{Account, EvmState, TransientStorage};
use std::vec::Vec;

/// Configuration for the journal that affects EVM execution behavior.
///
/// This struct bundles the spec ID and EIP-7708 configuration flags.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JournalCfg {
    /// The spec ID for the EVM. Spec is required for some journal entries and needs to be set for
    /// JournalInner to be functional.
    ///
    /// If spec is set it assumed that precompile addresses are set as well for this particular spec.
    ///
    /// This spec is used for two things:
    ///
    /// - [EIP-161]: Prior to this EIP, Ethereum had separate definitions for empty and non-existing accounts.
    /// - [EIP-6780]: `SELFDESTRUCT` only in same transaction
    ///
    /// [EIP-161]: https://eips.ethereum.org/EIPS/eip-161
    /// [EIP-6780]: https://eips.ethereum.org/EIPS/eip-6780
    pub spec: SpecId,
    /// Whether EIP-7708 (ETH transfers emit logs) is disabled.
    pub eip7708_disabled: bool,
    /// Whether EIP-7708 delayed burn logging is disabled.
    ///
    /// When enabled, revm tracks all self-destructed addresses and emits logs for
    /// accounts that still have remaining balance at the end of the transaction.
    /// This can be disabled for performance reasons as it requires storing and
    /// iterating over all self-destructed accounts. When disabled, the logging
    /// can be done outside of revm when applying accounts to database state.
    pub eip7708_delayed_burn_disabled: bool,
}
#[derive(Debug, Clone, Copy)]
struct HotSlotCache {
    account_bucket: usize,
    storage_bucket: usize,
    /// Upper bound on `cp.journal_i` for every active checkpoint; entries at or above this index
    /// have no intervening checkpoint, so back-to-back `StorageChanged` on the same slot can coalesce.
    last_checkpoint_journal_i: usize,
}

impl Default for HotSlotCache {
    #[inline]
    fn default() -> Self {
        Self {
            account_bucket: usize::MAX,
            storage_bucket: usize::MAX,
            // Conservative default for deserialized mid-transaction state so coalescing stays off.
            last_checkpoint_journal_i: usize::MAX,
        }
    }
}

impl PartialEq for HotSlotCache {
    #[inline]
    fn eq(&self, _other: &Self) -> bool {
        true
    }
}

impl Eq for HotSlotCache {}

impl HotSlotCache {
    #[inline]
    fn new() -> Self {
        Self {
            account_bucket: usize::MAX,
            storage_bucket: usize::MAX,
            last_checkpoint_journal_i: 0,
        }
    }

    #[inline]
    fn reset_tx(&mut self) {
        self.account_bucket = usize::MAX;
        self.storage_bucket = usize::MAX;
        self.last_checkpoint_journal_i = 0;
    }

    #[inline]
    fn reset_revert(&mut self, journal_len: usize) {
        self.account_bucket = usize::MAX;
        self.storage_bucket = usize::MAX;
        self.last_checkpoint_journal_i = journal_len;
    }
}

/// Inner journal state that contains journal and state changes.
///
/// Spec Id is a essential information for the Journal.
#[derive(Debug, Clone, PartialEq, Eq)]
#[cfg_attr(feature = "serde", derive(serde::Serialize, serde::Deserialize))]
pub struct JournalInner<ENTRY> {
    /// The current state
    pub state: EvmState,
    /// Transient storage that is discarded after every transaction.
    ///
    /// See [EIP-1153](https://eips.ethereum.org/EIPS/eip-1153).
    pub transient_storage: TransientStorage,
    /// Emitted logs
    pub logs: Vec<Log>,
    /// The current call stack depth
    pub depth: usize,
    /// The journal of state changes, one for each transaction
    pub journal: Vec<ENTRY>,
    /// Global transaction id that represent number of transactions executed (Including reverted ones).
    /// It can be different from number of `journal_history` as some transaction could be
    /// reverted or had a error on execution.
    ///
    /// This ID is used in `Self::state` to determine if account/storage is touched/warm/cold.
    pub transaction_id: usize,
    /// Journal configuration containing spec ID and EIP-7708 flags.
    pub cfg: JournalCfg,
    /// Warm addresses containing both coinbase and current precompiles.
    pub warm_addresses: WarmAddresses,
    /// Addresses that were self-destructed for the first time in this transaction.
    ///
    /// This is used by [EIP-7708] to emit logs for self-destructed accounts that still
    /// have balance at the end of the transaction.
    ///
    /// The vec is indexed by checkpoint - on revert, entries added after the checkpoint
    /// are removed.
    ///
    /// [EIP-7708]: https://eips.ethereum.org/EIPS/eip-7708
    pub selfdestructed_addresses: Vec<Address>,
    /// Verified bucket hints for the last accessed account and storage slot (ignored by Eq/serde).
    #[cfg_attr(feature = "serde", serde(skip))]
    hot_cache: HotSlotCache,
}

impl<ENTRY: JournalEntryTr> Default for JournalInner<ENTRY> {
    fn default() -> Self {
        Self::new()
    }
}

impl<ENTRY: JournalEntryTr> JournalInner<ENTRY> {
    /// Creates new [`JournalInner`].
    ///
    /// `warm_preloaded_addresses` is used to determine if address is considered warm loaded.
    /// In ordinary case this is precompile or beneficiary.
    pub fn new() -> JournalInner<ENTRY> {
        Self {
            state: HashMap::with_capacity_and_hasher(16, Default::default()),
            transient_storage: TransientStorage::default(),
            logs: Vec::new(),
            journal: Vec::with_capacity(64),
            transaction_id: 0,
            depth: 0,
            cfg: JournalCfg::default(),
            warm_addresses: WarmAddresses::new(),
            selfdestructed_addresses: Vec::new(),
            hot_cache: HotSlotCache::new(),
        }
    }

    /// Returns the logs.
    ///
    /// Before returning, this function emits EIP-7708 logs for any self-destructed
    /// accounts that still have a non-zero balance.
    #[inline]
    pub fn take_logs(&mut self) -> Vec<Log> {
        // EIP-7708: Emit logs for self-destructed accounts with remaining balance
        self.eip7708_emit_burn_remaining_balance_logs();
        mem::take(&mut self.logs)
    }

    /// Prepare for next transaction, by committing the current journal to history, incrementing the transaction id
    /// and returning the logs.
    ///
    /// This function is used to prepare for next transaction. It will save the current journal
    /// and clear the journal for the next transaction.
    ///
    /// `commit_tx` is used even for discarding transactions so transaction_id will be incremented.
    pub fn commit_tx(&mut self) {
        // Clears all field from JournalInner. Doing it this way to avoid
        // missing any field.
        let Self {
            state,
            transient_storage,
            logs,
            depth,
            journal,
            transaction_id,
            cfg,
            warm_addresses,
            selfdestructed_addresses,
            hot_cache,
        } = self;
        // Cfg and state are not changed. They are always set again before execution.
        let _ = cfg;
        let _ = state;
        hot_cache.reset_tx();
        transient_storage.clear();
        *depth = 0;

        // Do nothing with journal history so we can skip cloning present journal.
        journal.clear();

        // Clear coinbase address warming for next tx
        warm_addresses.clear_coinbase_and_access_list();
        // increment transaction id.
        *transaction_id += 1;

        logs.clear();
        selfdestructed_addresses.clear();
    }

    /// Discard the current transaction, by reverting the journal entries and incrementing the transaction id.
    pub fn discard_tx(&mut self) {
        // if there is no journal entries, there has not been any changes.
        let Self {
            state,
            transient_storage,
            logs,
            depth,
            journal,
            transaction_id,
            cfg,
            warm_addresses,
            selfdestructed_addresses,
            hot_cache,
        } = self;
        hot_cache.reset_tx();
        let is_spurious_dragon_enabled = cfg.spec.is_enabled_in(SPURIOUS_DRAGON);
        // iterate over all journals entries and revert our global state
        if !journal.is_empty() {
            ENTRY::revert_slice(journal, 0, state, None, is_spurious_dragon_enabled);
        }
        transient_storage.clear();
        *depth = 0;
        logs.clear();
        selfdestructed_addresses.clear();
        *transaction_id += 1;

        // Clear coinbase address warming for next tx
        warm_addresses.clear_coinbase_and_access_list();
    }

    /// Take the [`EvmState`] and clears the journal by resetting it to initial state.
    ///
    /// Note: Precompile addresses and spec are preserved and initial state of
    /// warm_preloaded_addresses will contain precompiles addresses.
    #[inline]
    pub fn finalize(&mut self) -> EvmState {
        // Clears all field from JournalInner. Doing it this way to avoid
        // missing any field.
        let Self {
            state,
            transient_storage,
            logs,
            depth,
            journal,
            transaction_id,
            cfg,
            warm_addresses,
            selfdestructed_addresses,
            hot_cache,
        } = self;
        hot_cache.reset_tx();
        // Clear coinbase address warming for next tx
        warm_addresses.clear_coinbase_and_access_list();
        selfdestructed_addresses.clear();

        let mut state = if state.is_empty() {
            mem::take(state)
        } else {
            mem::replace(
                state,
                HashMap::with_capacity_and_hasher(16, Default::default()),
            )
        };

        // Pre-EIP-161 normalization: adjust empty touched accounts so the database
        // layer can always apply post-EIP-161 commit semantics (destroy empty touched
        // accounts). For pre-Spurious Dragon blocks, we prevent destruction by either
        // marking the account as created (materialized) or clearing the touched flag.
        if !cfg.spec.is_enabled_in(SPURIOUS_DRAGON) {
            for acc in state.values_mut() {
                if acc.is_touched()
                    && acc.is_empty()
                    && !acc.is_selfdestructed()
                    && !acc.is_created()
                {
                    if acc.is_loaded_as_not_existing() {
                        // Materialize empty account that didn't exist before.
                        acc.mark_created();
                    } else {
                        // Preserve existing empty account, don't let the DB layer destroy it.
                        acc.unmark_touch();
                    }
                }
            }
        }

        logs.clear();
        transient_storage.clear();

        // clear journal and journal history.
        journal.clear();
        *depth = 0;
        // reset transaction id.
        *transaction_id = 0;

        state
    }

    /// Emit EIP-7708 logs for self-destructed accounts that still have balance.
    ///
    /// This should be called before `take_logs()` at the end of transaction execution.
    /// It checks all accounts that were self-destructed in this transaction and emits
    /// a `Burn` log for any that still have a non-zero balance.
    ///
    /// This can happen when an account receives ETH after being self-destructed
    /// in the same transaction.
    ///
    /// Logs are emitted sorted by address in ascending order.
    ///
    /// [EIP-7708](https://eips.ethereum.org/EIPS/eip-7708)
    #[inline]
    pub fn eip7708_emit_burn_remaining_balance_logs(&mut self) {
        if !self.cfg.spec.is_enabled_in(AMSTERDAM)
            || self.cfg.eip7708_disabled
            || self.cfg.eip7708_delayed_burn_disabled
        {
            return;
        }

        // Collect addresses with non-zero balance and sort by address
        let mut addresses_with_balance: Vec<(Address, U256)> = self
            .selfdestructed_addresses
            .iter()
            .filter_map(|address| {
                self.state
                    .get(address)
                    .filter(|account| !account.info.balance.is_zero())
                    .map(|account| (*address, account.info.balance))
            })
            .collect();

        // Sort by address (ascending)
        addresses_with_balance.sort_by_key(|(addr, _)| *addr);

        // Emit logs in sorted order
        for (address, balance) in addresses_with_balance {
            self.eip7708_burn_log(address, balance);
        }
    }

    /// Return reference to state.
    #[inline]
    pub fn state(&mut self) -> &mut EvmState {
        &mut self.state
    }

    /// Sets SpecId.
    #[inline]
    pub fn set_spec_id(&mut self, spec: SpecId) {
        self.cfg.spec = spec;
    }

    /// Sets EIP-7708 configuration flags.
    #[inline]
    pub fn set_eip7708_config(&mut self, disabled: bool, delayed_burn_disabled: bool) {
        self.cfg.eip7708_disabled = disabled;
        self.cfg.eip7708_delayed_burn_disabled = delayed_burn_disabled;
    }

    #[inline]
    fn get_state_account_mut(&mut self, address: &Address) -> Option<&mut Account> {
        map_get_mut_cached(&mut self.state, &mut self.hot_cache.account_bucket, address)
    }

    /// Mark account as touched as only touched accounts will be added to state.
    /// This is especially important for state clear where touched empty accounts needs to
    /// be removed from state.
    #[inline]
    pub fn touch(&mut self, address: Address) {
        let Self {
            state,
            journal,
            hot_cache,
            ..
        } = self;
        if let Some(account) = map_get_mut_cached(state, &mut hot_cache.account_bucket, &address) {
            Self::touch_account(journal, address, account);
        }
    }

    /// Mark account as touched.
    #[inline]
    fn touch_account(journal: &mut Vec<ENTRY>, address: Address, account: &mut Account) {
        if !account.is_touched() {
            journal.push(ENTRY::account_touched(address));
            account.mark_touch();
        }
    }

    /// Returns the _loaded_ [Account] for the given address.
    ///
    /// This assumes that the account has already been loaded.
    ///
    /// # Panics
    ///
    /// Panics if the account has not been loaded and is missing from the state set.
    #[inline]
    pub fn account(&self, address: Address) -> &Account {
        self.state
            .get(&address)
            .expect("Account expected to be loaded") // Always assume that acc is already loaded
    }

    /// Set code and its hash to the account.
    ///
    /// Note: Assume account is warm and that hash is calculated from code.
    #[inline]
    pub fn set_code_with_hash(&mut self, address: Address, code: Bytecode, hash: B256) {
        let account = self.state.get_mut(&address).unwrap();
        Self::touch_account(&mut self.journal, address, account);

        self.journal.push(ENTRY::code_changed(address));

        account.info.code_hash = hash;
        account.info.code = Some(code);
    }

    /// Use it only if you know that acc is warm.
    ///
    /// Assume account is warm.
    ///
    /// In case of EIP-7702 code with zero address, the bytecode will be erased.
    #[inline]
    pub fn set_code(&mut self, address: Address, code: Bytecode) {
        if let Some(eip7702_address) = code.eip7702_address() {
            if eip7702_address.is_zero() {
                self.set_code_with_hash(address, Bytecode::default(), KECCAK_EMPTY);
                return;
            }
        }

        let hash = code.hash_slow();
        self.set_code_with_hash(address, code, hash)
    }

    /// Add journal entry for caller accounting.
    #[inline]
    #[deprecated]
    pub fn caller_accounting_journal_entry(
        &mut self,
        address: Address,
        old_balance: U256,
        bump_nonce: bool,
    ) {
        // account balance changed.
        self.journal
            .push(ENTRY::balance_changed(address, old_balance));
        // account is touched.
        self.journal.push(ENTRY::account_touched(address));

        if bump_nonce {
            // nonce changed.
            self.journal.push(ENTRY::nonce_bumped(address));
        }
    }

    /// Increments the balance of the account.
    ///
    /// Mark account as touched.
    #[inline]
    pub fn balance_incr<DB: Database>(
        &mut self,
        db: &mut DB,
        address: Address,
        balance: U256,
    ) -> Result<(), DB::Error> {
        let mut account = self.load_account_mut(db, address)?.data;
        account.incr_balance(balance);
        Ok(())
    }

    /// Increments the nonce of the account.
    #[inline]
    #[deprecated]
    pub fn nonce_bump_journal_entry(&mut self, address: Address) {
        self.journal.push(ENTRY::nonce_bumped(address));
    }

    /// Transfers balance from two accounts. Returns error if sender balance is not enough.
    ///
    /// # Panics
    ///
    /// Panics if from or to are not loaded.
    #[inline]
    pub fn transfer_loaded(
        &mut self,
        from: Address,
        to: Address,
        balance: U256,
    ) -> Option<TransferError> {
        if from == to {
            let from_balance = self.get_state_account_mut(&to).unwrap().info.balance;
            // Check if from balance is enough to transfer the balance.
            if balance > from_balance {
                return Some(TransferError::OutOfFunds);
            }
            return None;
        }

        if balance.is_zero() {
            let Self {
                state,
                journal,
                hot_cache,
                ..
            } = self;
            let to_account =
                map_get_mut_cached(state, &mut hot_cache.account_bucket, &to).unwrap();
            Self::touch_account(journal, to, to_account);
            return None;
        }

        // sub balance from
        let from_account = self.state.get_mut(&from).unwrap();
        Self::touch_account(&mut self.journal, from, from_account);
        let from_balance = &mut from_account.info.balance;
        let Some(from_balance_decr) = from_balance.checked_sub(balance) else {
            return Some(TransferError::OutOfFunds);
        };
        *from_balance = from_balance_decr;

        // add balance to
        let to_account = self.state.get_mut(&to).unwrap();
        Self::touch_account(&mut self.journal, to, to_account);
        let to_balance = &mut to_account.info.balance;
        let Some(to_balance_incr) = to_balance.checked_add(balance) else {
            // Overflow of U256 balance is not possible to happen on mainnet. We don't bother to return funds from from_acc.
            return Some(TransferError::OverflowPayment);
        };
        *to_balance = to_balance_incr;

        // add journal entry
        self.journal
            .push(ENTRY::balance_transfer(from, to, balance));

        // EIP-7708: emit ETH transfer log
        self.eip7708_transfer_log(from, to, balance);

        None
    }

    /// Transfers balance from two accounts. Returns error if sender balance is not enough.
    #[inline]
    pub fn transfer<DB: Database>(
        &mut self,
        db: &mut DB,
        from: Address,
        to: Address,
        balance: U256,
    ) -> Result<Option<TransferError>, DB::Error> {
        self.load_account(db, from)?;
        self.load_account(db, to)?;
        Ok(self.transfer_loaded(from, to, balance))
    }

    /// Creates account or returns false if collision is detected.
    ///
    /// There are few steps done:
    /// 1. Make created account warm loaded (AccessList) and this should
    ///    be done before subroutine checkpoint is created.
    /// 2. Check if there is collision of newly created account with existing one.
    /// 3. Mark created account as created.
    /// 4. Add fund to created account
    /// 5. Increment nonce of created account if SpuriousDragon is active
    /// 6. Decrease balance of caller account.
    ///
    /// # Panics
    ///
    /// Panics if the caller is not loaded inside the EVM state.
    /// This should have been done inside `create_inner`.
    #[inline]
    pub fn create_account_checkpoint(
        &mut self,
        caller: Address,
        target_address: Address,
        balance: U256,
        spec_id: SpecId,
    ) -> Result<JournalCheckpoint, TransferError> {
        // Enter subroutine
        let checkpoint = self.checkpoint();

        // Newly created account is present, as we just loaded it.
        let target_acc = self.state.get_mut(&target_address).unwrap();
        let last_journal = &mut self.journal;

        // New account can be created if:
        // Bytecode is not empty.
        // Nonce is not zero
        // Account is not precompile.
        if target_acc.info.code_hash != KECCAK_EMPTY || target_acc.info.nonce != 0 {
            self.checkpoint_revert(checkpoint);
            return Err(TransferError::CreateCollision);
        }

        // set account status to create.
        let is_created_globally = target_acc.mark_created_locally();

        // this entry will revert set nonce.
        last_journal.push(ENTRY::account_created(target_address, is_created_globally));
        target_acc.info.code = None;
        // EIP-161: State trie clearing (invariant-preserving alternative)
        if spec_id.is_enabled_in(SPURIOUS_DRAGON) {
            // nonce is going to be reset to zero in AccountCreated journal entry.
            target_acc.info.nonce = 1;
        }

        // touch account. This is important as for pre SpuriousDragon account could be
        // saved even empty.
        Self::touch_account(last_journal, target_address, target_acc);

        // If balance is zero, we don't need to add any journal entries or emit any logs.
        if balance.is_zero() {
            return Ok(checkpoint);
        }

        // Add balance to created account, as we already have target here.
        let Some(new_balance) = target_acc.info.balance.checked_add(balance) else {
            self.checkpoint_revert(checkpoint);
            return Err(TransferError::OverflowPayment);
        };
        target_acc.info.balance = new_balance;

        // safe to decrement for the caller as balance check is already done.
        let caller_account = self.state.get_mut(&caller).unwrap();
        caller_account.info.balance -= balance;

        // add journal entry of transferred balance
        last_journal.push(ENTRY::balance_transfer(caller, target_address, balance));

        // EIP-7708: emit ETH transfer log
        self.eip7708_transfer_log(caller, target_address, balance);

        Ok(checkpoint)
    }

    /// Makes a checkpoint that in case of Revert can bring back state to this point.
    #[inline]
    pub fn checkpoint(&mut self) -> JournalCheckpoint {
        let journal_i = self.journal.len();
        self.hot_cache.last_checkpoint_journal_i = journal_i;
        let checkpoint = JournalCheckpoint {
            log_i: self.logs.len(),
            journal_i,
            selfdestructed_i: self.selfdestructed_addresses.len(),
        };
        self.depth += 1;
        checkpoint
    }

    /// Commits the checkpoint.
    #[inline]
    pub fn checkpoint_commit(&mut self) {
        self.depth = self.depth.saturating_sub(1);
    }

    /// Reverts all changes to state until given checkpoint.
    #[inline]
    pub fn checkpoint_revert(&mut self, checkpoint: JournalCheckpoint) {
        let is_spurious_dragon_enabled = self.cfg.spec.is_enabled_in(SPURIOUS_DRAGON);
        let state = &mut self.state;
        let transient_storage = &mut self.transient_storage;
        self.depth = self.depth.saturating_sub(1);
        self.logs.truncate(checkpoint.log_i);
        // EIP-7708: Remove selfdestructed addresses added after checkpoint
        self.selfdestructed_addresses
            .truncate(checkpoint.selfdestructed_i);

        // iterate over last N journals sets and revert our global state
        if checkpoint.journal_i < self.journal.len() {
            ENTRY::revert_slice(
                &mut self.journal,
                checkpoint.journal_i,
                state,
                Some(transient_storage),
                is_spurious_dragon_enabled,
            );
        }
        self.hot_cache.reset_revert(self.journal.len());
    }

    /// Performs selfdestruct action.
    /// Transfers balance from address to target. Check if target exist/is_cold
    ///
    /// Note: Balance will be lost if address and target are the same BUT when
    /// current spec enables Cancun, this happens only when the account associated to address
    /// is created in the same tx
    ///
    /// # References:
    ///  * <https://github.com/ethereum/go-ethereum/blob/141cd425310b503c5678e674a8c3872cf46b7086/core/vm/instructions.go#L832-L833>
    ///  * <https://github.com/ethereum/go-ethereum/blob/141cd425310b503c5678e674a8c3872cf46b7086/core/state/statedb.go#L449>
    ///  * <https://eips.ethereum.org/EIPS/eip-6780>
    #[inline]
    pub fn selfdestruct<DB: Database>(
        &mut self,
        db: &mut DB,
        address: Address,
        target: Address,
        skip_cold_load: bool,
    ) -> Result<StateLoad<SelfDestructResult>, JournalLoadError<DB::Error>> {
        let spec = self.cfg.spec;
        let account_load = self.load_account_optional(db, target, false, skip_cold_load)?;
        let is_cold = account_load.is_cold;
        let is_empty = account_load.state_clear_aware_is_empty(spec);

        if address != target {
            // Both accounts are loaded before this point, `address` as we execute its contract.
            // and `target` at the beginning of the function.
            let acc_balance = self.state.get(&address).unwrap().info.balance;

            let target_account = self.state.get_mut(&target).unwrap();
            Self::touch_account(&mut self.journal, target, target_account);
            target_account.info.balance += acc_balance;
        }

        let acc = self.state.get_mut(&address).unwrap();
        let balance = acc.info.balance;

        let destroyed_status = if !acc.is_selfdestructed() {
            SelfdestructionRevertStatus::GloballySelfdestroyed
        } else if !acc.is_selfdestructed_locally() {
            SelfdestructionRevertStatus::LocallySelfdestroyed
        } else {
            SelfdestructionRevertStatus::RepeatedSelfdestruction
        };

        let is_cancun_enabled = spec.is_enabled_in(CANCUN);

        // EIP-6780 (Cancun hard-fork): selfdestruct only if contract is created in the same tx
        let journal_entry = if acc.is_created_locally() || !is_cancun_enabled {
            // EIP-7708: Track first self-destruction for remaining balance log.
            // Only track when account is actually destroyed and delayed burn is not disabled.
            if destroyed_status == SelfdestructionRevertStatus::GloballySelfdestroyed
                && !self.cfg.eip7708_delayed_burn_disabled
            {
                self.selfdestructed_addresses.push(address);
            }

            acc.mark_selfdestructed_locally();
            acc.info.balance = U256::ZERO;

            // EIP-7708: emit appropriate log for selfdestruct
            if target != address {
                // Transfer log for balance transferred to different address
                self.eip7708_transfer_log(address, target, balance);
            } else {
                // Burn log for selfdestruct to self
                self.eip7708_burn_log(address, balance);
            }
            Some(ENTRY::account_destroyed(
                address,
                target,
                destroyed_status,
                balance,
            ))
        } else if address != target {
            acc.info.balance = U256::ZERO;
            // EIP-7708: emit appropriate log for selfdestruct
            // Transfer log for balance transferred to different address
            self.eip7708_transfer_log(address, target, balance);
            Some(ENTRY::balance_transfer(address, target, balance))
        } else {
            // State is not changed:
            // * if we are after Cancun upgrade and
            // * Selfdestruct account that is created in the same transaction and
            // * Specify the target is same as selfdestructed account. The balance stays unchanged.
            None
        };

        if let Some(entry) = journal_entry {
            self.journal.push(entry);
        };

        Ok(StateLoad {
            data: SelfDestructResult {
                had_value: !balance.is_zero(),
                target_exists: !is_empty,
                previously_destroyed: destroyed_status
                    == SelfdestructionRevertStatus::RepeatedSelfdestruction,
            },
            is_cold,
        })
    }

    /// Loads account into memory. return if it is cold or warm accessed
    #[inline]
    pub fn load_account<'a, 'db, DB: Database>(
        &'a mut self,
        db: &'db mut DB,
        address: Address,
    ) -> Result<StateLoad<&'a Account>, DB::Error>
    where
        'db: 'a,
    {
        self.load_account_optional(db, address, false, false)
            .map_err(JournalLoadError::unwrap_db_error)
    }

    /// Loads account into memory. If account is EIP-7702 type it will additionally
    /// load delegated account.
    ///
    /// It will mark both this and delegated account as warm loaded.
    ///
    /// Returns information about the account (If it is empty or cold loaded) and if present the information
    /// about the delegated account (If it is cold loaded).
    #[inline]
    pub fn load_account_delegated<DB: Database>(
        &mut self,
        db: &mut DB,
        address: Address,
    ) -> Result<StateLoad<AccountLoad>, DB::Error> {
        let spec = self.cfg.spec;
        let is_eip7702_enabled = spec.is_enabled_in(SpecId::PRAGUE);
        let account = self
            .load_account_optional(db, address, is_eip7702_enabled, false)
            .map_err(JournalLoadError::unwrap_db_error)?;
        let is_empty = account.state_clear_aware_is_empty(spec);

        let mut account_load = StateLoad::new(
            AccountLoad {
                is_delegate_account_cold: None,
                is_empty,
            },
            account.is_cold,
        );

        // load delegate code if account is EIP-7702
        if let Some(address) = account
            .info
            .code
            .as_ref()
            .and_then(Bytecode::eip7702_address)
        {
            let delegate_account = self
                .load_account_optional(db, address, true, false)
                .map_err(JournalLoadError::unwrap_db_error)?;
            account_load.data.is_delegate_account_cold = Some(delegate_account.is_cold);
        }

        Ok(account_load)
    }

    /// Loads account and its code. If account is already loaded it will load its code.
    ///
    /// It will mark account as warm loaded. If not existing Database will be queried for data.
    ///
    /// In case of EIP-7702 delegated account will not be loaded,
    /// [`Self::load_account_delegated`] should be used instead.
    #[inline]
    pub fn load_code<'a, 'db, DB: Database>(
        &'a mut self,
        db: &'db mut DB,
        address: Address,
    ) -> Result<StateLoad<&'a Account>, DB::Error>
    where
        'db: 'a,
    {
        self.load_account_optional(db, address, true, false)
            .map_err(JournalLoadError::unwrap_db_error)
    }

    /// Loads account into memory. If account is already loaded it will be marked as warm.
    #[inline]
    pub fn load_account_optional<'a, 'db, DB: Database>(
        &'a mut self,
        db: &'db mut DB,
        address: Address,
        load_code: bool,
        skip_cold_load: bool,
    ) -> Result<StateLoad<&'a Account>, JournalLoadError<DB::Error>>
    where
        'db: 'a,
    {
        let mut load = self.load_account_mut_optional(db, address, skip_cold_load)?;
        if load_code {
            load.data.load_code_preserve_error()?;
        }
        Ok(load.map(|i| i.into_account()))
    }

    /// Loads account into memory. If account is already loaded it will be marked as warm.
    #[inline]
    pub fn load_account_mut<'a, 'db, DB: Database>(
        &'a mut self,
        db: &'db mut DB,
        address: Address,
    ) -> Result<StateLoad<JournaledAccount<'a, DB, ENTRY>>, DB::Error>
    where
        'db: 'a,
    {
        self.load_account_mut_optional(db, address, false)
            .map_err(JournalLoadError::unwrap_db_error)
    }

    /// Loads account. If account is already loaded it will be marked as warm.
    #[inline]
    pub fn load_account_mut_optional_code<'a, 'db, DB: Database>(
        &'a mut self,
        db: &'db mut DB,
        address: Address,
        load_code: bool,
        skip_cold_load: bool,
    ) -> Result<StateLoad<JournaledAccount<'a, DB, ENTRY>>, JournalLoadError<DB::Error>>
    where
        'db: 'a,
    {
        let mut load = self.load_account_mut_optional(db, address, skip_cold_load)?;
        if load_code {
            load.data.load_code_preserve_error()?;
        }
        Ok(load)
    }

    /// Gets the account mut reference.
    ///
    /// # Load Unsafe
    ///
    /// Use this function only if you know what you are doing. It will not mark the account as warm or cold.
    /// It will not bump transition_id or return if it is cold or warm loaded. This function is useful
    /// when we know account is warm, touched and already loaded.
    ///
    /// It is useful when we want to access storage from account that is currently being executed.
    #[inline]
    pub fn get_account_mut<'a, 'db, DB: Database>(
        &'a mut self,
        db: &'db mut DB,
        address: Address,
    ) -> Option<JournaledAccount<'a, DB, ENTRY>>
    where
        'db: 'a,
    {
        let Self {
            state,
            journal,
            warm_addresses,
            transaction_id,
            hot_cache,
            ..
        } = self;
        let account = map_get_mut_cached(state, &mut hot_cache.account_bucket, &address)?;
        Some(JournaledAccount::new(
            address,
            account,
            journal,
            db,
            warm_addresses.access_list(),
            *transaction_id,
        ))
    }

    #[cold]
    #[inline(never)]
    fn warm_cold_loaded_account<DBError>(
        account: &mut Account,
        warm_addresses: &WarmAddresses,
        journal: &mut Vec<ENTRY>,
        transaction_id: usize,
        address: Address,
        skip_cold_load: bool,
    ) -> Result<bool, JournalLoadError<DBError>> {
        let is_cold = warm_addresses.check_is_cold(&address, skip_cold_load)?;

        account.mark_warm_with_transaction_id(transaction_id);

        if account.is_selfdestructed_locally() {
            account.selfdestruct();
            account.unmark_selfdestructed_locally();
        }
        *account.original_info = account.info.copy_without_code();
        account.unmark_created_locally();
        journal.push(ENTRY::account_warmed(address));
        Ok(is_cold)
    }

    #[cold]
    #[inline(never)]
    fn load_account_mut_vacant<'a, 'db, DB: Database>(
        &'a mut self,
        db: &'db mut DB,
        address: Address,
        skip_cold_load: bool,
    ) -> Result<StateLoad<JournaledAccount<'a, DB, ENTRY>>, JournalLoadError<DB::Error>>
    where
        'db: 'a,
    {
        let is_cold = self
            .warm_addresses
            .check_is_cold(&address, skip_cold_load)?;

        let account = if let Some(account) = db.basic(address)? {
            let mut account: Account = account.into();
            account.transaction_id = self.transaction_id;
            account
        } else {
            Account::new_not_existing(self.transaction_id)
        };

        if is_cold {
            self.journal.push(ENTRY::account_warmed(address));
        }

        let account = map_insert_cached(
            &mut self.state,
            &mut self.hot_cache.account_bucket,
            address,
            account,
        );

        Ok(StateLoad::new(
            JournaledAccount::new(
                address,
                account,
                &mut self.journal,
                db,
                self.warm_addresses.access_list(),
                self.transaction_id,
            ),
            is_cold,
        ))
    }

    /// Loads an account and marks it warm, returning [`JournalLoadError::ColdLoadSkipped`] when
    /// the account is cold and `skip_cold_load` is true.
    #[inline]
    pub fn load_account_mut_optional<'a, 'db, DB: Database>(
        &'a mut self,
        db: &'db mut DB,
        address: Address,
        skip_cold_load: bool,
    ) -> Result<StateLoad<JournaledAccount<'a, DB, ENTRY>>, JournalLoadError<DB::Error>>
    where
        'db: 'a,
    {
        let state_ptr: *mut _ = &mut self.state;
        // SAFETY: `state_ptr` derives from `&mut self.state`. On `Some`, we only touch
        // disjoint fields of `self` and return immediately; on `None`, no borrow
        // survives into `self.load_account_mut_vacant`.
        if let Some(account) =
            unsafe { map_get_mut_cached(&mut *state_ptr, &mut self.hot_cache.account_bucket, &address) }
        {
            let is_cold = if unlikely(account.is_cold_transaction_id(self.transaction_id)) {
                Self::warm_cold_loaded_account(
                    account,
                    &self.warm_addresses,
                    &mut self.journal,
                    self.transaction_id,
                    address,
                    skip_cold_load,
                )?
            } else {
                false
            };
            return Ok(StateLoad::new(
                JournaledAccount::new(
                    address,
                    account,
                    &mut self.journal,
                    db,
                    self.warm_addresses.access_list(),
                    self.transaction_id,
                ),
                is_cold,
            ));
        }
        self.load_account_mut_vacant(db, address, skip_cold_load)
    }

    /// Loads storage slot.
    #[inline]
    pub fn sload<DB: Database>(
        &mut self,
        db: &mut DB,
        address: Address,
        key: StorageKey,
        skip_cold_load: bool,
    ) -> Result<StateLoad<StorageValue>, JournalLoadError<DB::Error>> {
        self.load_account_mut(db, address)?
            .sload_concrete_error(key, skip_cold_load)
            .map(|s| s.map(|s| s.present_value))
    }

    #[cold]
    #[inline(never)]
    fn touch_account_cold(journal: &mut Vec<ENTRY>, address: Address, account: &mut Account) {
        account.mark_touch();
        journal.push(ENTRY::account_touched(address));
    }

    /// Loads storage slot.
    ///
    /// If account is not present it will return [`JournalLoadError::ColdLoadSkipped`] error.
    #[inline]
    pub fn sload_assume_account_present<DB: Database>(
        &mut self,
        db: &mut DB,
        address: Address,
        key: StorageKey,
        skip_cold_load: bool,
    ) -> Result<StateLoad<StorageValue>, JournalLoadError<DB::Error>> {
        let Self {
            state,
            journal,
            warm_addresses,
            transaction_id,
            hot_cache,
            ..
        } = self;
        let Some(account) = map_get_mut_cached(state, &mut hot_cache.account_bucket, &address)
        else {
            return Err(JournalLoadError::ColdLoadSkipped);
        };

        let mut load_ctx = SlotLoadCtx::new(
            db,
            warm_addresses.access_list(),
            journal,
            *transaction_id,
        );
        JournaledAccount::sload_parts_cached(
            account,
            &mut load_ctx,
            address,
            key,
            skip_cold_load,
            &mut hot_cache.storage_bucket,
        )
        .map(|s| StateLoad::new(s.data.present_value, s.is_cold))
    }

    /// Stores storage slot.
    ///
    /// If account is not present it will load from database
    #[inline]
    pub fn sstore<DB: Database>(
        &mut self,
        db: &mut DB,
        address: Address,
        key: StorageKey,
        new: StorageValue,
        skip_cold_load: bool,
    ) -> Result<StateLoad<SStoreResult>, JournalLoadError<DB::Error>> {
        self.load_account_mut(db, address)?
            .sstore_concrete_error(key, new, skip_cold_load)
    }

    /// Stores storage slot.
    ///
    /// And returns (original,present,new) slot value.
    ///
    /// **Note**: Account should already be present in our state.
    #[inline]
    pub fn sstore_assume_account_present<DB: Database>(
        &mut self,
        db: &mut DB,
        address: Address,
        key: StorageKey,
        new: StorageValue,
        skip_cold_load: bool,
    ) -> Result<StateLoad<SStoreResult>, JournalLoadError<DB::Error>> {
        let Self {
            state,
            journal,
            warm_addresses,
            transaction_id,
            hot_cache,
            ..
        } = self;
        let Some(account) = map_get_mut_cached(state, &mut hot_cache.account_bucket, &address)
        else {
            return Err(JournalLoadError::ColdLoadSkipped);
        };

        if unlikely(!account.is_touched()) {
            Self::touch_account_cold(journal, address, account);
        }

        let slot = {
            let mut load_ctx = SlotLoadCtx::new(
                db,
                warm_addresses.access_list(),
                journal,
                *transaction_id,
            );
            JournaledAccount::sload_parts_cached(
                account,
                &mut load_ctx,
                address,
                key,
                skip_cold_load,
                &mut hot_cache.storage_bucket,
            )?
        };
        let is_cold = slot.is_cold;
        let original_value = slot.data.original_value;
        let present_value = slot.data.present_value;
        if present_value != new {
            slot.data.present_value = new;
            if !(journal.len() > hot_cache.last_checkpoint_journal_i
                && journal
                    .last()
                    .is_some_and(|e| e.is_storage_changed_for(&address, &key)))
            {
                journal.push(ENTRY::storage_changed(address, key, present_value));
            }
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

    /// Read transient storage tied to the account.
    ///
    /// EIP-1153: Transient storage opcodes
    #[inline]
    pub fn tload(&mut self, address: Address, key: StorageKey) -> StorageValue {
        self.transient_storage
            .get(&(address, key))
            .copied()
            .unwrap_or_default()
    }

    /// Store transient storage tied to the account.
    ///
    /// If values is different add entry to the journal
    /// so that old state can be reverted if that action is needed.
    ///
    /// EIP-1153: Transient storage opcodes
    #[inline]
    pub fn tstore(&mut self, address: Address, key: StorageKey, new: StorageValue) {
        let had_value = if new.is_zero() {
            // if new values is zero, remove entry from transient storage.
            // if previous values was some insert it inside journal.
            // If it is none nothing should be inserted.
            self.transient_storage.remove(&(address, key))
        } else {
            // insert values
            let previous_value = self
                .transient_storage
                .insert((address, key), new)
                .unwrap_or_default();

            // check if previous value is same
            if previous_value != new {
                // if it is different, insert previous values inside journal.
                Some(previous_value)
            } else {
                None
            }
        };

        if let Some(had_value) = had_value {
            // insert in journal only if value was changed.
            self.journal
                .push(ENTRY::transient_storage_changed(address, key, had_value));
        }
    }

    /// Pushes log into subroutine.
    #[inline]
    pub fn log(&mut self, log: Log) {
        self.logs.push(log);
    }

    /// Creates and pushes an EIP-7708 ETH transfer log.
    ///
    /// This emits a LOG3 with the Transfer event signature, matching ERC-20 transfer events.
    /// Only emitted if EIP-7708 is enabled (Amsterdam and later) and balance is non-zero.
    ///
    /// [EIP-7708](https://eips.ethereum.org/EIPS/eip-7708)
    #[inline]
    pub fn eip7708_transfer_log(&mut self, from: Address, to: Address, balance: U256) {
        // Only emit log if EIP-7708 is enabled and balance is non-zero
        if !self.cfg.spec.is_enabled_in(AMSTERDAM) || self.cfg.eip7708_disabled || balance.is_zero()
        {
            return;
        }

        // Create LOG3 with Transfer(address,address,uint256) event signature
        // Topic[0]: Transfer event signature
        // Topic[1]: from address (zero-padded to 32 bytes)
        // Topic[2]: to address (zero-padded to 32 bytes)
        // Data: amount in wei (big-endian uint256)
        let topics = std::vec![
            ETH_TRANSFER_LOG_TOPIC,
            B256::left_padding_from(from.as_slice()),
            B256::left_padding_from(to.as_slice()),
        ];
        let data = Bytes::copy_from_slice(&balance.to_be_bytes::<32>());

        self.logs.push(Log {
            address: ETH_TRANSFER_LOG_ADDRESS,
            data: LogData::new(topics, data).expect("3 topics is valid"),
        });
    }

    /// Creates and pushes an EIP-7708 burn log.
    ///
    /// This emits a LOG2 when a contract self-destructs to itself or when a
    /// self-destructed account still has remaining balance at end of transaction.
    /// Only emitted if EIP-7708 is enabled (Amsterdam and later) and balance is non-zero.
    ///
    /// [EIP-7708](https://eips.ethereum.org/EIPS/eip-7708)
    #[inline]
    pub fn eip7708_burn_log(&mut self, address: Address, balance: U256) {
        // Only emit log if EIP-7708 is enabled and balance is non-zero
        if !self.cfg.spec.is_enabled_in(AMSTERDAM) || self.cfg.eip7708_disabled || balance.is_zero()
        {
            return;
        }

        // Create LOG2 with Burn(address,uint256) event signature
        // Topic[0]: Burn event signature
        // Topic[1]: account address (zero-padded to 32 bytes)
        // Data: amount in wei (big-endian uint256)
        let topics = std::vec![BURN_LOG_TOPIC, B256::left_padding_from(address.as_slice()),];
        let data = Bytes::copy_from_slice(&balance.to_be_bytes::<32>());

        self.logs.push(Log {
            address: ETH_TRANSFER_LOG_ADDRESS,
            data: LogData::new(topics, data).expect("2 topics is valid"),
        });
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use context_interface::journaled_state::entry::JournalEntry;
    use database_interface::EmptyDB;
    use primitives::{address, HashSet, U256};
    use state::AccountInfo;

    #[test]
    fn test_sload_skip_cold_load() {
        let mut journal = JournalInner::<JournalEntry>::new();
        let test_address = address!("1000000000000000000000000000000000000000");
        let test_key = U256::from(1);

        // Insert account into state
        let account_info = AccountInfo {
            balance: U256::from(1000),
            nonce: 1,
            code_hash: KECCAK_EMPTY,
            code: Some(Bytecode::default()),
            account_id: None,
        };
        journal
            .state
            .insert(test_address, Account::from(account_info));

        // Add storage slot to access list (make it warm)
        let mut access_list = HashMap::default();
        let mut storage_keys = HashSet::default();
        storage_keys.insert(test_key);
        access_list.insert(test_address, storage_keys);
        journal.warm_addresses.set_access_list(access_list);

        // Try to sload with skip_cold_load=true - should succeed because slot is in access list
        let mut db = EmptyDB::new();
        let result = journal.sload_assume_account_present(&mut db, test_address, test_key, true);

        // Should succeed and return as warm
        assert!(result.is_ok());
        let state_load = result.unwrap();
        assert!(!state_load.is_cold); // Should be warm
        assert_eq!(state_load.data, U256::ZERO); // Empty slot
    }

    #[test]
    fn hot_cache_coalescing_and_invalidation_across_call_revert_selfdestruct() {
        let mut journal = JournalInner::<JournalEntry>::new();
        journal.cfg.spec = SpecId::CANCUN;
        let mut db = EmptyDB::new();

        let caller = address!("1000000000000000000000000000000000000001");
        let target = address!("1000000000000000000000000000000000000002");
        let beneficiary = address!("1000000000000000000000000000000000000003");
        let slot0 = U256::from(7);

        journal.state.insert(
            caller,
            Account::from(AccountInfo {
                balance: U256::from(1000),
                nonce: 1,
                ..Default::default()
            }),
        );
        journal.state.insert(
            target,
            Account::from(AccountInfo {
                balance: U256::from(500),
                nonce: 1,
                ..Default::default()
            }),
        );

        let cp_outer = journal.checkpoint();
        journal
            .sstore_assume_account_present(&mut db, target, slot0, U256::from(1), false)
            .unwrap();
        journal
            .sstore_assume_account_present(&mut db, target, slot0, U256::from(2), false)
            .unwrap();
        journal
            .sstore_assume_account_present(&mut db, target, slot0, U256::from(3), false)
            .unwrap();

        let cp_inner = journal.checkpoint();
        journal
            .sstore_assume_account_present(&mut db, target, slot0, U256::from(10), false)
            .unwrap();
        journal
            .sstore_assume_account_present(&mut db, target, slot0, U256::from(11), false)
            .unwrap();
        journal.checkpoint_revert(cp_inner);
        assert_eq!(
            journal
                .sload_assume_account_present(&mut db, target, slot0, false)
                .unwrap()
                .data,
            U256::from(3)
        );

        let cp_commit = journal.checkpoint();
        journal
            .sstore_assume_account_present(&mut db, target, slot0, U256::from(20), false)
            .unwrap();
        journal.checkpoint_commit();
        let _ = cp_commit;
        journal
            .sstore_assume_account_present(&mut db, target, slot0, U256::from(21), false)
            .unwrap();

        for i in 10u64..140 {
            let mut bytes = [0u8; 20];
            bytes[12..20].copy_from_slice(&i.to_be_bytes());
            journal
                .state
                .insert(Address::from(bytes), Account::new_not_existing(0));
            journal
                .sstore_assume_account_present(&mut db, target, U256::from(i), U256::from(i), false)
                .unwrap();
        }
        assert_eq!(
            journal
                .sload_assume_account_present(&mut db, target, slot0, false)
                .unwrap()
                .data,
            U256::from(21)
        );

        journal.checkpoint_revert(cp_outer);
        assert_eq!(
            journal
                .sload_assume_account_present(&mut db, target, slot0, false)
                .unwrap()
                .data,
            U256::ZERO
        );

        let created = address!("1000000000000000000000000000000000000004");
        journal.load_account(&mut db, created).unwrap();
        let cp_create = journal
            .create_account_checkpoint(caller, created, U256::from(250), SpecId::CANCUN)
            .unwrap();
        journal
            .sstore_assume_account_present(&mut db, created, slot0, U256::from(99), false)
            .unwrap();

        let cp_sd = journal.checkpoint();
        journal
            .selfdestruct(&mut db, created, beneficiary, false)
            .unwrap();
        assert_eq!(journal.state[&created].info.balance, U256::ZERO);
        journal.checkpoint_revert(cp_sd);
        assert_eq!(journal.state[&created].info.balance, U256::from(250));
        assert!(!journal.state[&created].is_selfdestructed());

        journal
            .selfdestruct(&mut db, created, beneficiary, false)
            .unwrap();
        journal.checkpoint_commit();
        let _ = cp_create;
        journal.commit_tx();

        let reloaded = journal
            .load_account_mut_optional(&mut db, created, false)
            .unwrap();
        assert!(reloaded.is_cold);
        assert_eq!(reloaded.account().info.balance, U256::ZERO);
        assert!(reloaded.account().storage.is_empty());
    }

    #[derive(Default)]
    struct MapDb {
        accounts: HashMap<Address, AccountInfo>,
        storage: HashMap<(Address, StorageKey), StorageValue>,
    }

    impl Database for MapDb {
        type Error = core::convert::Infallible;

        fn basic(&mut self, address: Address) -> Result<Option<AccountInfo>, Self::Error> {
            Ok(self.accounts.get(&address).cloned())
        }

        fn code_by_hash(&mut self, _code_hash: B256) -> Result<Bytecode, Self::Error> {
            Ok(Bytecode::default())
        }

        fn storage(
            &mut self,
            address: Address,
            index: StorageKey,
        ) -> Result<StorageValue, Self::Error> {
            Ok(self
                .storage
                .get(&(address, index))
                .copied()
                .unwrap_or_default())
        }

        fn block_hash(&mut self, _number: u64) -> Result<B256, Self::Error> {
            Ok(B256::ZERO)
        }
    }

    #[test]
    fn skip_cold_load_rejects_unlisted_and_reverted_entries() {
        let mut journal = JournalInner::<JournalEntry>::new();
        journal.cfg.spec = SpecId::CANCUN;

        let loaded_acc = address!("1000000000000000000000000000000000000010");
        let unlisted_acc = address!("1000000000000000000000000000000000000020");
        let unlisted_slot = U256::from(42);

        let mut db = MapDb::default();
        db.accounts.insert(
            loaded_acc,
            AccountInfo {
                balance: U256::from(100),
                nonce: 1,
                ..Default::default()
            },
        );
        db.accounts.insert(
            unlisted_acc,
            AccountInfo {
                balance: U256::from(500),
                nonce: 2,
                ..Default::default()
            },
        );
        db.storage
            .insert((loaded_acc, unlisted_slot), U256::from(77));

        journal
            .load_account_mut_optional(&mut db, loaded_acc, false)
            .unwrap();

        assert!(matches!(
            journal.load_account_mut_optional(&mut db, unlisted_acc, true),
            Err(JournalLoadError::ColdLoadSkipped)
        ));
        assert!(matches!(
            journal.sload_assume_account_present(&mut db, loaded_acc, unlisted_slot, true),
            Err(JournalLoadError::ColdLoadSkipped)
        ));

        let cp = journal.checkpoint();
        let acc_first = journal
            .load_account_mut_optional(&mut db, unlisted_acc, false)
            .unwrap();
        assert!(acc_first.is_cold);
        assert_eq!(acc_first.data.account().info.balance, U256::from(500));

        let slot_first = journal
            .sload_assume_account_present(&mut db, loaded_acc, unlisted_slot, false)
            .unwrap();
        assert!(slot_first.is_cold);
        assert_eq!(slot_first.data, U256::from(77));
        #[cfg(not(feature = "std"))]
        {
            assert_ne!(journal.hot_cache.account_bucket, usize::MAX);
            assert_ne!(journal.hot_cache.storage_bucket, usize::MAX);
        }

        journal.checkpoint_revert(cp);

        assert!(matches!(
            journal.load_account_mut_optional(&mut db, unlisted_acc, true),
            Err(JournalLoadError::ColdLoadSkipped)
        ));
        assert!(matches!(
            journal.sload_assume_account_present(&mut db, loaded_acc, unlisted_slot, true),
            Err(JournalLoadError::ColdLoadSkipped)
        ));

        let acc_cold = journal
            .load_account_mut_optional(&mut db, unlisted_acc, false)
            .unwrap();
        assert!(acc_cold.is_cold);
        assert_eq!(acc_cold.data.account().info.balance, U256::from(500));
        let acc_warm = journal
            .load_account_mut_optional(&mut db, unlisted_acc, false)
            .unwrap();
        assert!(!acc_warm.is_cold);

        let slot_cold = journal
            .sload_assume_account_present(&mut db, loaded_acc, unlisted_slot, false)
            .unwrap();
        assert!(slot_cold.is_cold);
        assert_eq!(slot_cold.data, U256::from(77));
        let slot_warm = journal
            .sload_assume_account_present(&mut db, loaded_acc, unlisted_slot, false)
            .unwrap();
        assert!(!slot_warm.is_cold);
        assert_eq!(slot_warm.data, U256::from(77));
        #[cfg(not(feature = "std"))]
        {
            assert_ne!(journal.hot_cache.account_bucket, usize::MAX);
            assert_ne!(journal.hot_cache.storage_bucket, usize::MAX);
        }
    }

    #[test]
    fn adjacent_sstore_writes_across_keys_and_addresses_do_not_coalesce() {
        let mut journal = JournalInner::<JournalEntry>::new();
        journal.cfg.spec = SpecId::CANCUN;

        let addr_a = address!("10000000000000000000000000000000000000a1");
        let addr_b = address!("10000000000000000000000000000000000000b2");
        let key1 = U256::from(1);
        let key2 = U256::from(2);

        let mut db = MapDb::default();
        for addr in [addr_a, addr_b] {
            db.accounts.insert(
                addr,
                AccountInfo {
                    balance: U256::from(100),
                    nonce: 1,
                    ..Default::default()
                },
            );
        }
        db.storage.insert((addr_a, key1), U256::from(11));
        db.storage.insert((addr_a, key2), U256::from(22));
        db.storage.insert((addr_b, key2), U256::from(33));

        journal
            .load_account_mut_optional(&mut db, addr_a, false)
            .unwrap();
        journal.touch(addr_a);
        journal
            .load_account_mut_optional(&mut db, addr_b, false)
            .unwrap();
        journal.touch(addr_b);

        assert_eq!(
            journal
                .sload_assume_account_present(&mut db, addr_a, key1, false)
                .unwrap()
                .data,
            U256::from(11)
        );
        assert_eq!(
            journal
                .sload_assume_account_present(&mut db, addr_a, key2, false)
                .unwrap()
                .data,
            U256::from(22)
        );
        assert_eq!(
            journal
                .sload_assume_account_present(&mut db, addr_b, key2, false)
                .unwrap()
                .data,
            U256::from(33)
        );

        let cp = journal.checkpoint();
        assert!(
            !journal
                .sstore_assume_account_present(&mut db, addr_a, key1, U256::from(111), false)
                .unwrap()
                .is_cold
        );
        assert!(
            !journal
                .sstore_assume_account_present(&mut db, addr_a, key2, U256::from(222), false)
                .unwrap()
                .is_cold
        );
        assert!(
            !journal
                .sstore_assume_account_present(&mut db, addr_b, key2, U256::from(333), false)
                .unwrap()
                .is_cold
        );

        journal.checkpoint_revert(cp);

        let a1 = journal
            .sload_assume_account_present(&mut db, addr_a, key1, false)
            .unwrap();
        assert!(!a1.is_cold);
        assert_eq!(a1.data, U256::from(11));

        let a2 = journal
            .sload_assume_account_present(&mut db, addr_a, key2, false)
            .unwrap();
        assert!(!a2.is_cold);
        assert_eq!(a2.data, U256::from(22));

        let b2 = journal
            .sload_assume_account_present(&mut db, addr_b, key2, false)
            .unwrap();
        assert!(!b2.is_cold);
        assert_eq!(b2.data, U256::from(33));
    }
}
