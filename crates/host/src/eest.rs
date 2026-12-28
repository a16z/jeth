use alloy_consensus::Header;
use alloy_primitives::{keccak256, Address, Bytes, B256, KECCAK256_EMPTY, U256};
use alloy_rlp::Encodable;
use anyhow::{anyhow, bail, ensure, Context, Result};
use jeth_core::{ChainSpec, EthEvmConfig, ExecutionWitness, UncompressedPublicKey};
use reth_ethereum_primitives::Block;
use reth_evm::{
    execute::BlockExecutor,
    revm::{
        database::{states::bundle_state::BundleRetention, BundleState, Database, State},
        state::AccountInfo,
    },
    ConfigureEvm,
};
use reth_primitives_traits::{RecoveredBlock, SealedHeader};
use revm_bytecode::Bytecode;
use serde::de::{self, Deserializer, IgnoredAny, MapAccess, Visitor};
use serde::Deserialize;
use serde_json::{json, Value};
use std::cell::RefCell;
use std::collections::{BTreeMap, BTreeSet};
use std::fmt;
use std::fs::File;
use std::io::BufReader;
use std::path::{Path, PathBuf};
use std::sync::Arc;
use zeth_mpt::{CachedTrie, DigestResolver, EMPTY_ROOT_HASH};

/// Maximum ancestor headers retained by `jeth_core::validation::validate_recovered_pertx`.
const BLOCKHASH_ANCESTOR_LIMIT: usize = 256;

/// Convert one EEST `blockchain_test` fixture block into a cached jeth block folder
/// (`block.rlp`, `witness.json`, `meta.json`, `input.bin`) and validate it natively
/// under Osaka-from-genesis rules.
pub fn run(
    fixture_path: &str,
    case_name: Option<&str>,
    block_index: Option<usize>,
    out_dir: &str,
    library_manifest: Option<&str>,
) -> Result<PathBuf> {
    let (selected_case, fixture) = load_fixture_case(Path::new(fixture_path), case_name)?;
    let converted = convert_fixture(&selected_case, &fixture, block_index)?;
    let provenance = FixtureProvenance {
        fixture_path,
        case_name: &selected_case,
        network: &fixture.network,
    };
    write_block_dir(Path::new(out_dir), provenance, &converted, library_manifest)
}

/// Validates a block natively under Osaka-from-genesis rules via `jeth-core`,
/// which enforces EIP-2 low-s and finishes any deferred `secp-inline` batch.
pub(crate) fn validate_osaka(
    block: Block,
    signers: Vec<UncompressedPublicKey>,
    witness: ExecutionWitness,
) -> Result<jeth_core::ValidationResult> {
    ChainSpec::osaka_from_genesis()
        .validate_block(block, signers, witness)
        .map_err(|error| anyhow::Error::from(error).context("stateless validation FAILED"))
}

struct ConvertedBlock {
    block_index: usize,
    block: Block,
    block_rlp: Bytes,
    signers: Vec<UncompressedPublicKey>,
    witness: ExecutionWitness,
    block_hash: B256,
    gas_used: u64,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FixtureCase {
    network: String,
    #[serde(default)]
    config: Option<FixtureConfig>,
    genesis_block_header: FixtureHeader,
    #[serde(default, rename = "genesisRLP")]
    genesis_rlp: Option<Bytes>,
    pre: BTreeMap<Address, FixtureAccount>,
    #[serde(default)]
    post_state: Option<BTreeMap<Address, FixtureAccount>>,
    #[serde(default)]
    post_state_hash: Option<B256>,
    #[serde(default)]
    lastblockhash: Option<B256>,
    blocks: Vec<FixtureBlock>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FixtureConfig {
    #[serde(default, deserialize_with = "deserialize_opt_u256")]
    chainid: Option<U256>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FixtureHeader {
    #[serde(default)]
    hash: Option<B256>,
    #[serde(default)]
    state_root: Option<B256>,
}

#[derive(Deserialize)]
struct FixtureAccount {
    #[serde(default, deserialize_with = "deserialize_u256")]
    balance: U256,
    #[serde(default, deserialize_with = "deserialize_u64")]
    nonce: u64,
    #[serde(default)]
    code: Bytes,
    #[serde(default, deserialize_with = "deserialize_storage")]
    storage: BTreeMap<U256, U256>,
}

#[derive(Deserialize)]
#[serde(rename_all = "camelCase")]
struct FixtureBlock {
    rlp: Bytes,
    #[serde(default)]
    block_header: Option<FixtureHeader>,
    #[serde(default)]
    expect_exception: Option<String>,
}

fn load_fixture_case(path: &Path, wanted: Option<&str>) -> Result<(String, FixtureCase)> {
    let file = File::open(path).with_context(|| format!("opening fixture {}", path.display()))?;
    let mut deserializer = serde_json::Deserializer::from_reader(BufReader::new(file));
    let visitor = CaseMapVisitor { wanted };
    let outcome = deserializer
        .deserialize_map(visitor)
        .with_context(|| format!("parsing fixture JSON {}", path.display()))?;
    match outcome {
        CaseLookup::Found(name, case) => Ok((name, *case)),
        CaseLookup::Missing { total, sample } => {
            let wanted = wanted.unwrap_or("<none>");
            bail!(
                "case {wanted:?} not found in {} ({total} cases; sample: {})",
                path.display(),
                sample.join(", ")
            );
        }
        CaseLookup::Ambiguous { total, sample } => {
            bail!(
                "{} contains {total} cases; pass --case (sample: {})",
                path.display(),
                sample.join(", ")
            );
        }
        CaseLookup::Empty => bail!("{} contains no test cases", path.display()),
    }
}

enum CaseLookup {
    Found(String, Box<FixtureCase>),
    Missing { total: usize, sample: Vec<String> },
    Ambiguous { total: usize, sample: Vec<String> },
    Empty,
}

struct CaseMapVisitor<'a> {
    wanted: Option<&'a str>,
}

impl<'de> Visitor<'de> for CaseMapVisitor<'_> {
    type Value = CaseLookup;

    fn expecting(&self, formatter: &mut fmt::Formatter<'_>) -> fmt::Result {
        formatter.write_str("a JSON object mapping EEST test case names to fixtures")
    }

    fn visit_map<A>(self, mut map: A) -> Result<Self::Value, A::Error>
    where
        A: MapAccess<'de>,
    {
        let mut found: Option<(String, Box<FixtureCase>)> = None;
        let mut total = 0usize;
        let mut sample = Vec::new();

        while let Some(key) = map.next_key::<String>()? {
            total += 1;
            if sample.len() < 5 {
                sample.push(key.clone());
            }
            match self.wanted {
                Some(wanted) if key == wanted && found.is_none() => {
                    let case = map.next_value::<FixtureCase>()?;
                    found = Some((key, Box::new(case)));
                }
                None if total == 1 => {
                    let case = map.next_value::<FixtureCase>()?;
                    found = Some((key, Box::new(case)));
                }
                _ => {
                    let _ = map.next_value::<IgnoredAny>()?;
                }
            }
        }

        if total == 0 {
            return Ok(CaseLookup::Empty);
        }
        if self.wanted.is_none() && total > 1 {
            return Ok(CaseLookup::Ambiguous { total, sample });
        }
        match found {
            Some((name, case)) => Ok(CaseLookup::Found(name, case)),
            None => Ok(CaseLookup::Missing { total, sample }),
        }
    }
}

fn convert_fixture(
    case_name: &str,
    fixture: &FixtureCase,
    block_index: Option<usize>,
) -> Result<ConvertedBlock> {
    ensure!(
        fixture.network == "Osaka",
        "unsupported fixture fork {:?} in {case_name}; only Osaka is supported",
        fixture.network
    );
    if let Some(chain_id) = fixture.config.as_ref().and_then(|c| c.chainid) {
        ensure!(
            chain_id == U256::from(1),
            "unsupported chain id {chain_id} in {case_name}; expected 1"
        );
    }
    ensure!(
        !fixture.blocks.is_empty(),
        "fixture {case_name} has no blocks"
    );

    let target_index = block_index.unwrap_or(fixture.blocks.len() - 1);
    ensure!(
        target_index < fixture.blocks.len(),
        "block index {target_index} out of range for fixture with {} blocks",
        fixture.blocks.len()
    );

    let genesis_rlp = fixture
        .genesis_rlp
        .as_ref()
        .with_context(|| format!("fixture {case_name} is missing genesisRLP"))?;
    let genesis_block: Block = alloy_rlp::decode_exact(genesis_rlp.as_ref())
        .map_err(|error| anyhow!("decoding genesisRLP: {error}"))?;
    let genesis_header = genesis_block.header;
    let genesis_hash = genesis_header.hash_slow();
    if let Some(expected_hash) = fixture.genesis_block_header.hash {
        ensure!(
            genesis_hash == expected_hash,
            "genesis hash mismatch: got {genesis_hash}, expected {expected_hash}"
        );
    }
    if let Some(expected_root) = fixture.genesis_block_header.state_root {
        ensure!(
            genesis_header.state_root == expected_root,
            "genesis state root mismatch: got {}, expected {expected_root}",
            genesis_header.state_root
        );
    }

    let mut state = PreState::from_fixture(&fixture.pre);
    let genesis_root = state.state_root();
    ensure!(
        genesis_root == genesis_header.state_root,
        "computed pre-state root {genesis_root} does not match genesis stateRoot {}",
        genesis_header.state_root
    );

    let chain_spec = Arc::new(ChainSpec::osaka_from_genesis());
    let mut ancestor_headers = vec![genesis_header];
    let mut block_hashes = BTreeMap::from([(ancestor_headers[0].number, genesis_hash)]);

    for (index, fixture_block) in fixture.blocks[..target_index].iter().enumerate() {
        ensure!(
            fixture_block.expect_exception.is_none(),
            "setup block #{index} expects exception {:?}",
            fixture_block.expect_exception
        );
        let setup_block = decode_fixture_block(fixture_block, index)?;
        let (bundle, _) =
            execute_on_mem_db(&setup_block, &state, &block_hashes, chain_spec.clone())
                .with_context(|| format!("replaying setup block #{index}"))?;
        state.apply_bundle(bundle);
        let root = state.state_root();
        ensure!(
            root == setup_block.header.state_root,
            "setup block #{index} post-state root mismatch: got {root}, expected {}",
            setup_block.header.state_root
        );
        let hash = setup_block.header.hash_slow();
        block_hashes.insert(setup_block.header.number, hash);
        ancestor_headers.push(setup_block.header);
    }

    let target_fixture_block = &fixture.blocks[target_index];
    ensure!(
        target_fixture_block.expect_exception.is_none(),
        "target block #{target_index} expects exception {:?}",
        target_fixture_block.expect_exception
    );
    let target_rlp = target_fixture_block.rlp.clone();
    let target_block = decode_fixture_block(target_fixture_block, target_index)?;
    let parent_header = ancestor_headers.last().context("missing parent header")?;
    ensure!(
        target_block.header.parent_hash == parent_header.hash_slow(),
        "target block parent_hash mismatch"
    );

    let (bundle, access) =
        execute_on_mem_db(&target_block, &state, &block_hashes, chain_spec.clone())
            .with_context(|| format!("tracing target block #{target_index} state accesses"))?;

    let witness = build_minimal_witness(
        &state,
        parent_header.state_root,
        &ancestor_headers,
        &bundle,
        &access,
    )?;

    let signers = crate::fetch::recover_signers(&target_block.body.transactions)?;
    let validated = validate_osaka(target_block.clone(), signers.clone(), witness.clone())
        .with_context(|| format!("native Osaka validation failed for {case_name}"))?;
    let block_hash = B256::from(validated.block_hash);

    let is_last = target_index + 1 == fixture.blocks.len();
    if is_last {
        if let Some(expected_hash) = fixture.lastblockhash {
            ensure!(
                block_hash == expected_hash,
                "lastblockhash mismatch: got {block_hash}, expected {expected_hash}",
            );
        }
        if let Some(expected_post_root) = fixture.post_state_hash {
            ensure!(
                target_block.header.state_root == expected_post_root,
                "postStateHash mismatch: header {}, fixture {expected_post_root}",
                target_block.header.state_root
            );
        }
        if let Some(post_state) = &fixture.post_state {
            let expected_post_root = PreState::from_fixture(post_state).state_root();
            ensure!(
                target_block.header.state_root == expected_post_root,
                "postState root mismatch: header {}, fixture postState {expected_post_root}",
                target_block.header.state_root
            );
        }
    }

    Ok(ConvertedBlock {
        block_index: target_index,
        block: target_block,
        block_rlp: target_rlp,
        signers,
        witness,
        block_hash,
        gas_used: validated.gas_used,
    })
}

fn decode_fixture_block(fixture_block: &FixtureBlock, index: usize) -> Result<Block> {
    let block: Block = alloy_rlp::decode_exact(fixture_block.rlp.as_ref())
        .map_err(|error| anyhow!("decoding block #{index} RLP: {error}"))?;
    if let Some(expected_hash) = fixture_block.block_header.as_ref().and_then(|h| h.hash) {
        let actual = block.header.hash_slow();
        ensure!(
            actual == expected_hash,
            "block #{index} hash mismatch: got {actual}, expected {expected_hash}"
        );
    }
    Ok(block)
}

#[derive(Clone, Debug)]
struct PreAccount {
    nonce: u64,
    balance: U256,
    code_hash: B256,
    storage: BTreeMap<U256, U256>,
}

#[derive(Debug)]
struct PreState {
    accounts: BTreeMap<Address, PreAccount>,
    codes: BTreeMap<B256, Bytes>,
}

impl PreState {
    fn from_fixture(map: &BTreeMap<Address, FixtureAccount>) -> Self {
        let mut accounts = BTreeMap::new();
        let mut codes = BTreeMap::new();
        for (&address, account) in map {
            let code_hash = if account.code.is_empty() {
                KECCAK256_EMPTY
            } else {
                let hash = keccak256(&account.code);
                codes.entry(hash).or_insert_with(|| account.code.clone());
                hash
            };
            let storage = account
                .storage
                .iter()
                .filter(|(_, value)| !value.is_zero())
                .map(|(&slot, &value)| (slot, value))
                .collect();
            accounts.insert(
                address,
                PreAccount {
                    nonce: account.nonce,
                    balance: account.balance,
                    code_hash,
                    storage,
                },
            );
        }
        Self { accounts, codes }
    }

    fn apply_bundle(&mut self, bundle: BundleState) {
        for (address, account) in bundle.state {
            let Some(info) = account.info else {
                self.accounts.remove(&address);
                continue;
            };
            if let Some(code) = info.code {
                let raw = code.original_bytes();
                if !raw.is_empty() {
                    self.codes.entry(info.code_hash).or_insert(raw);
                }
            }
            let entry = self.accounts.entry(address).or_insert_with(|| PreAccount {
                nonce: 0,
                balance: U256::ZERO,
                code_hash: KECCAK256_EMPTY,
                storage: BTreeMap::new(),
            });
            if account.status.was_destroyed() {
                entry.storage.clear();
            }
            entry.nonce = info.nonce;
            entry.balance = info.balance;
            entry.code_hash = info.code_hash;
            for (slot, slot_value) in account.storage {
                if slot_value.present_value.is_zero() {
                    entry.storage.remove(&slot);
                } else {
                    entry.storage.insert(slot, slot_value.present_value);
                }
            }
        }
    }

    fn state_root(&self) -> B256 {
        let mut state_trie = CachedTrie::default();
        for (&address, account) in &self.accounts {
            let storage_root = storage_root_of(&account.storage);
            state_trie.insert(
                keccak256(address),
                rlp_account(
                    account.nonce,
                    account.balance,
                    storage_root,
                    account.code_hash,
                ),
            );
        }
        state_trie.hash()
    }
}

fn storage_trie_of(storage: &BTreeMap<U256, U256>) -> CachedTrie {
    let mut trie = CachedTrie::default();
    for (&slot, &value) in storage {
        if !value.is_zero() {
            trie.insert(
                keccak256(slot.to_be_bytes::<32>()),
                alloy_rlp::encode(value),
            );
        }
    }
    trie
}

fn storage_root_of(storage: &BTreeMap<U256, U256>) -> B256 {
    if storage.is_empty() {
        EMPTY_ROOT_HASH
    } else {
        storage_trie_of(storage).hash()
    }
}

fn rlp_account(nonce: u64, balance: U256, storage_root: B256, code_hash: B256) -> Vec<u8> {
    let payload = nonce.length() + balance.length() + storage_root.length() + code_hash.length();
    let mut out = Vec::with_capacity(payload + 3);
    alloy_rlp::Header {
        list: true,
        payload_length: payload,
    }
    .encode(&mut out);
    nonce.encode(&mut out);
    balance.encode(&mut out);
    storage_root.encode(&mut out);
    code_hash.encode(&mut out);
    out
}

#[derive(Debug, Default)]
struct AccessRecord {
    accounts: BTreeSet<Address>,
    storage: BTreeMap<Address, BTreeSet<U256>>,
    codes: BTreeSet<B256>,
}

#[derive(Debug)]
struct TrackingMemDb<'a> {
    state: &'a PreState,
    block_hashes: &'a BTreeMap<u64, B256>,
    access: RefCell<AccessRecord>,
}

#[derive(Debug)]
struct MemDbError(String);

impl fmt::Display for MemDbError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for MemDbError {}

impl reth_evm::revm::database_interface::DBErrorMarker for MemDbError {}

impl Database for TrackingMemDb<'_> {
    type Error = MemDbError;

    fn basic(&mut self, address: Address) -> Result<Option<AccountInfo>, Self::Error> {
        self.access.borrow_mut().accounts.insert(address);
        Ok(self
            .state
            .accounts
            .get(&address)
            .map(|account| AccountInfo {
                balance: account.balance,
                nonce: account.nonce,
                code_hash: account.code_hash,
                code: None,
                account_id: None,
            }))
    }

    fn code_by_hash(&mut self, code_hash: B256) -> Result<Bytecode, Self::Error> {
        if code_hash == KECCAK256_EMPTY {
            return Ok(Bytecode::default());
        }
        self.access.borrow_mut().codes.insert(code_hash);
        self.state
            .codes
            .get(&code_hash)
            .map(|bytes| Bytecode::new_raw(bytes.clone()))
            .ok_or_else(|| MemDbError(format!("missing bytecode for {code_hash}")))
    }

    fn storage(&mut self, address: Address, index: U256) -> Result<U256, Self::Error> {
        self.access
            .borrow_mut()
            .storage
            .entry(address)
            .or_default()
            .insert(index);
        Ok(self
            .state
            .accounts
            .get(&address)
            .and_then(|account| account.storage.get(&index))
            .copied()
            .unwrap_or(U256::ZERO))
    }

    fn block_hash(&mut self, number: u64) -> Result<B256, Self::Error> {
        self.block_hashes
            .get(&number)
            .copied()
            .ok_or_else(|| MemDbError(format!("missing ancestor block hash #{number}")))
    }
}

fn execute_on_mem_db(
    block: &Block,
    pre_state: &PreState,
    block_hashes: &BTreeMap<u64, B256>,
    chain_spec: Arc<ChainSpec>,
) -> Result<(BundleState, AccessRecord)> {
    let signers = crate::fetch::recover_signers(&block.body.transactions)?;
    let senders: Vec<Address> = signers
        .iter()
        .map(|key| Address::from_raw_public_key(&key.0[1..]))
        .collect();
    let block_hash = block.header.hash_slow();
    let recovered = RecoveredBlock::new(block.clone(), senders, block_hash);

    let db = TrackingMemDb {
        state: pre_state,
        block_hashes,
        access: RefCell::new(AccessRecord::default()),
    };
    let mut state = State::builder()
        .with_database(db)
        .with_bundle_update()
        .build();
    let evm_config = EthEvmConfig::new(chain_spec);
    let mut executor = evm_config
        .executor_for_block(&mut state, recovered.sealed_block())
        .map_err(|error| anyhow!("creating block executor: {error}"))?;
    executor
        .apply_pre_execution_changes()
        .map_err(|error| anyhow!("pre-execution changes: {error}"))?;
    for tx in recovered.transactions_recovered() {
        executor
            .execute_transaction(tx)
            .map_err(|error| anyhow!("executing transaction: {error}"))?;
    }
    let _ = executor
        .apply_post_execution_changes()
        .map_err(|error| anyhow!("post-execution changes: {error}"))?;
    state.merge_transitions(BundleRetention::PlainState);
    let bundle = state.take_bundle();
    let access = state.database.access.into_inner();
    Ok((bundle, access))
}

struct RecordingResolver<'a> {
    all: &'a BTreeMap<B256, Bytes>,
    kept: BTreeSet<B256>,
}

impl DigestResolver for RecordingResolver<'_> {
    fn resolve(&mut self, digest: &B256) -> Option<&Bytes> {
        let bytes = self.all.get(digest)?;
        self.kept.insert(*digest);
        Some(bytes)
    }
}

fn build_minimal_witness(
    pre_state: &PreState,
    pre_state_root: B256,
    ancestor_headers: &[Header],
    bundle: &BundleState,
    access: &AccessRecord,
) -> Result<ExecutionWitness> {
    let mut touched_accounts: BTreeSet<Address> = access.accounts.clone();
    touched_accounts.extend(bundle.state.keys().copied());

    let mut state_trie = CachedTrie::default();
    let mut storage_roots = BTreeMap::<Address, B256>::new();
    let mut all_nodes = BTreeMap::<B256, Bytes>::new();

    for (&address, account) in &pre_state.accounts {
        let storage_root = if account.storage.is_empty() {
            EMPTY_ROOT_HASH
        } else {
            let mut storage_trie = storage_trie_of(&account.storage);
            let root = storage_trie.hash();
            if touched_accounts.contains(&address) {
                for node in storage_trie.rlp_nodes() {
                    all_nodes.insert(keccak256(&node), node);
                }
            }
            root
        };
        if touched_accounts.contains(&address) {
            storage_roots.insert(address, storage_root);
        }
        state_trie.insert(
            keccak256(address),
            rlp_account(
                account.nonce,
                account.balance,
                storage_root,
                account.code_hash,
            ),
        );
    }

    let computed_root = state_trie.hash();
    ensure!(
        computed_root == pre_state_root,
        "pre-state trie root {computed_root} != parent state_root {pre_state_root}"
    );
    for node in state_trie.rlp_nodes() {
        all_nodes.insert(keccak256(&node), node);
    }

    let mut resolver = RecordingResolver {
        all: &all_nodes,
        kept: BTreeSet::new(),
    };

    if pre_state_root != EMPTY_ROOT_HASH {
        let _ = resolver.resolve(&pre_state_root);
    }
    for &address in &touched_accounts {
        record_mpt_path(pre_state_root, keccak256(address), &mut resolver)?;
    }

    // Replay post-state mutations on a digest-rooted trie so deletions record
    // any sibling node required to collapse a 2-child branch.
    let mut state_scratch = CachedTrie::from_digest(pre_state_root);
    let mut removed_accounts = Vec::new();
    for (&address, account) in &bundle.state {
        let hashed = keccak256(address);
        if let Some(info) = &account.info {
            let storage_root = if account.status.was_destroyed() {
                EMPTY_ROOT_HASH
            } else {
                storage_roots
                    .get(&address)
                    .copied()
                    .unwrap_or(EMPTY_ROOT_HASH)
            };
            state_scratch.insert_with(
                hashed,
                rlp_account(info.nonce, info.balance, storage_root, info.code_hash),
                &mut resolver,
            );
        } else {
            removed_accounts.push(hashed);
        }
    }
    for hashed in removed_accounts {
        state_scratch.remove_with(hashed, &mut resolver);
    }

    for &address in &touched_accounts {
        let storage_root = storage_roots
            .get(&address)
            .copied()
            .unwrap_or(EMPTY_ROOT_HASH);
        if storage_root == EMPTY_ROOT_HASH {
            continue;
        }
        let mut slots = access.storage.get(&address).cloned().unwrap_or_default();
        let post_account = bundle.state.get(&address);
        let wiped = post_account.is_some_and(|a| a.status.was_destroyed());
        if !wiped {
            if let Some(post) = post_account {
                slots.extend(post.storage.keys().copied());
            }
        }
        for slot in &slots {
            record_mpt_path(
                storage_root,
                keccak256(slot.to_be_bytes::<32>()),
                &mut resolver,
            )?;
        }
        if !wiped {
            if let Some(post) = post_account.filter(|a| a.info.is_some()) {
                let mut storage_scratch = CachedTrie::from_digest(storage_root);
                let mut removed_slots = Vec::new();
                for (&slot, slot_value) in &post.storage {
                    let hashed_slot = keccak256(slot.to_be_bytes::<32>());
                    if slot_value.present_value.is_zero() {
                        removed_slots.push(hashed_slot);
                    } else {
                        storage_scratch.insert_with(
                            hashed_slot,
                            alloy_rlp::encode(slot_value.present_value),
                            &mut resolver,
                        );
                    }
                }
                for hashed_slot in removed_slots {
                    storage_scratch.remove_with(hashed_slot, &mut resolver);
                }
            }
        }
    }

    let state = resolver
        .kept
        .into_iter()
        .filter_map(|digest| all_nodes.get(&digest).cloned())
        .collect();
    let codes = access
        .codes
        .iter()
        .filter(|&&hash| hash != KECCAK256_EMPTY)
        .map(|hash| {
            pre_state
                .codes
                .get(hash)
                .cloned()
                .ok_or_else(|| anyhow!("missing pre-state code for {hash}"))
        })
        .collect::<Result<Vec<_>>>()?;
    let start = ancestor_headers
        .len()
        .saturating_sub(BLOCKHASH_ANCESTOR_LIMIT);
    let headers = ancestor_headers[start..]
        .iter()
        .map(|header| Bytes::from(alloy_rlp::encode(header)))
        .collect();

    Ok(ExecutionWitness {
        state,
        codes,
        keys: Vec::new(),
        headers,
    })
}

fn record_mpt_path(root: B256, key: B256, resolver: &mut RecordingResolver<'_>) -> Result<()> {
    if root == EMPTY_ROOT_HASH {
        return Ok(());
    }
    let Some(root_rlp) = resolver.resolve(&root).cloned() else {
        bail!("missing MPT root node {root}");
    };
    let nibbles = to_nibbles(&key.0);
    walk_rlp_node(&root_rlp, &nibbles, 0, resolver)
}

fn to_nibbles(bytes: &[u8; 32]) -> [u8; 64] {
    let mut out = [0u8; 64];
    for (i, &byte) in bytes.iter().enumerate() {
        out[2 * i] = byte >> 4;
        out[2 * i + 1] = byte & 0x0f;
    }
    out
}

fn walk_rlp_node(
    node_rlp: &[u8],
    nibbles: &[u8; 64],
    pos: usize,
    resolver: &mut RecordingResolver<'_>,
) -> Result<()> {
    let mut buf = node_rlp;
    let list_hdr =
        alloy_rlp::Header::decode(&mut buf).map_err(|error| anyhow!("MPT node RLP: {error}"))?;
    ensure!(
        list_hdr.list && buf.len() == list_hdr.payload_length,
        "MPT node is not a complete RLP list"
    );

    let mut items: Vec<(bool, &[u8], &[u8])> = Vec::with_capacity(17);
    while !buf.is_empty() {
        let item_start = buf;
        let hdr = alloy_rlp::Header::decode(&mut buf)
            .map_err(|error| anyhow!("MPT item RLP: {error}"))?;
        let payload = buf
            .get(..hdr.payload_length)
            .ok_or_else(|| anyhow!("truncated MPT item"))?;
        let raw_len = item_start.len() - buf.len() + hdr.payload_length;
        let raw = &item_start[..raw_len];
        buf = &buf[hdr.payload_length..];
        items.push((hdr.list, raw, payload));
    }

    match items.len() {
        2 => {
            ensure!(!items[0].0, "MPT compact path must be a byte string");
            let path = items[0].2;
            let Some(&first) = path.first() else {
                bail!("empty MPT compact path");
            };
            let flag = first >> 4;
            if flag == 2 || flag == 3 {
                return Ok(());
            }
            ensure!(
                flag == 0 || flag == 1,
                "invalid MPT compact path flag {flag}"
            );
            let mut ext = Vec::with_capacity(path.len() * 2);
            if flag == 1 {
                ext.push(first & 0x0f);
            }
            for &byte in &path[1..] {
                ext.push(byte >> 4);
                ext.push(byte & 0x0f);
            }
            if pos + ext.len() > nibbles.len() || nibbles[pos..pos + ext.len()] != ext[..] {
                return Ok(());
            }
            follow_mpt_child(items[1], nibbles, pos + ext.len(), resolver)
        }
        17 => {
            if pos >= nibbles.len() {
                return Ok(());
            }
            let slot = usize::from(nibbles[pos]);
            follow_mpt_child(items[slot], nibbles, pos + 1, resolver)
        }
        n => bail!("unexpected MPT node item count {n}"),
    }
}

fn follow_mpt_child(
    child: (bool, &[u8], &[u8]),
    nibbles: &[u8; 64],
    next_pos: usize,
    resolver: &mut RecordingResolver<'_>,
) -> Result<()> {
    let (is_list, raw, payload) = child;
    if is_list {
        return walk_rlp_node(raw, nibbles, next_pos, resolver);
    }
    if payload.is_empty() {
        return Ok(());
    }
    if payload.len() == 32 {
        let digest = B256::from_slice(payload);
        if let Some(child_rlp) = resolver.resolve(&digest).cloned() {
            return walk_rlp_node(&child_rlp, nibbles, next_pos, resolver);
        }
    }
    Ok(())
}

#[derive(Clone, Copy)]
struct FixtureProvenance<'a> {
    fixture_path: &'a str,
    case_name: &'a str,
    network: &'a str,
}

fn write_block_dir(
    out_dir: &Path,
    provenance: FixtureProvenance<'_>,
    converted: &ConvertedBlock,
    library_manifest: Option<&str>,
) -> Result<PathBuf> {
    let raw_witness = &converted.witness;
    let osaka = ChainSpec::osaka_from_genesis();
    let kzg_witnesses = jeth_core::advice::kzg_witnesses::compute_for_block_with_spec(
        &converted.block,
        &converted.signers,
        raw_witness,
        &osaka,
    )
    .context("computing KZG pairing witnesses")?;
    let secp_hints = jeth_core::container::secp_hints::compute_for_block(
        &converted.block,
        &converted.signers,
        raw_witness,
        &osaka,
    )
    .context("computing secp256k1 hints")?;
    let div_hints = jeth_core::advice::div_hints::compute_for_block(
        &converted.block,
        &converted.signers,
        raw_witness,
        &osaka,
    )
    .context("computing division hints")?;
    let bls_hints = jeth_core::advice::bls_hints::compute_for_block(
        &converted.block,
        &converted.signers,
        raw_witness,
        &osaka,
    )
    .context("computing BLS12-381 hints")?;
    let mut filtered_witness = raw_witness.clone();
    let (library_id, coverage) = match library_manifest.filter(|path| !path.is_empty()) {
        Some(manifest) => {
            let (id, coverage) = crate::library::filter_witness(&mut filtered_witness, manifest)?;
            (id, Some((manifest, coverage)))
        }
        None => ([0u8; 32], None),
    };
    let input_bytes = jeth_core::container::ContainerWriter::write_with_hints(
        converted.block_rlp.as_ref(),
        &converted.signers,
        &filtered_witness,
        crate::trace::stream_start(crate::trace::Variant::Input),
        u64::from_le_bytes(library_id.as_chunks::<8>().0[0]),
        jeth_core::container::BlockHints {
            kzg_witnesses: &kzg_witnesses,
            secp_hints: Some(&secp_hints),
            div_hints: &div_hints,
            bls_hints: &bls_hints,
        },
    )
    .map_err(anyhow::Error::msg)?;

    std::fs::create_dir_all(out_dir)?;
    std::fs::write(out_dir.join("block.rlp"), converted.block_rlp.as_ref())?;
    std::fs::write(
        out_dir.join("witness.json"),
        serde_json::to_vec(raw_witness)?,
    )?;
    std::fs::write(out_dir.join("input.bin"), &input_bytes)?;

    let meta = build_meta(provenance, converted, &input_bytes, &library_id, coverage);
    std::fs::write(
        out_dir.join("meta.json"),
        serde_json::to_string_pretty(&meta)?,
    )?;

    let input_path = out_dir.join("input.bin");
    println!(
        "converted {} (block #{}, {} txs, {} gas, {} state nodes, {} codes) → {} ({:.2} MB)",
        provenance.case_name,
        converted.block.header.number,
        converted.block.body.transactions.len(),
        converted.gas_used,
        raw_witness.state.len(),
        raw_witness.codes.len(),
        out_dir.display(),
        input_bytes.len() as f64 / 1e6,
    );
    Ok(input_path)
}

fn build_meta(
    provenance: FixtureProvenance<'_>,
    converted: &ConvertedBlock,
    input_bytes: &[u8],
    library_id: &[u8; 32],
    coverage: Option<(&str, crate::library::Coverage)>,
) -> Value {
    let mut tx_type_counts = BTreeMap::<u8, usize>::new();
    for tx in &converted.block.body.transactions {
        *tx_type_counts.entry(tx.tx_type() as u8).or_default() += 1;
    }
    let state_bytes: usize = converted.witness.state.iter().map(|b| b.len()).sum();
    let code_bytes: usize = converted.witness.codes.iter().map(|b| b.len()).sum();
    let sealed = SealedHeader::new(converted.block.header.clone(), converted.block_hash);
    let code_library = coverage.map_or_else(
        || {
            json!({
                "manifest": Value::Null,
                "library_id": format!("0x{}", alloy_primitives::hex::encode(library_id)),
                "coverage": Value::Null,
            })
        },
        |(manifest, coverage)| {
            json!({
                "manifest": manifest,
                "library_id": format!("0x{}", alloy_primitives::hex::encode(library_id)),
                "coverage": coverage,
            })
        },
    );
    json!({
        "format": 2,
        "block_number": sealed.number,
        "timestamp": sealed.timestamp,
        "gas_used": converted.gas_used,
        "gas_limit": sealed.gas_limit,
        "tx_count": converted.block.body.transactions.len(),
        "tx_type_counts": tx_type_counts,
        "withdrawals": converted.block.body.withdrawals.as_ref().map(|w| w.len()),
        "block_rlp_bytes": converted.block_rlp.len(),
        "input_bin_bytes": input_bytes.len(),
        "witness": {
            "state_nodes": converted.witness.state.len(),
            "state_bytes": state_bytes,
            "codes": converted.witness.codes.len(),
            "code_bytes": code_bytes,
            "headers": converted.witness.headers.len(),
            "keys": converted.witness.keys.len(),
        },
        "eest": {
            "fixture": provenance.fixture_path,
            "case": provenance.case_name,
            "network": provenance.network,
            "block_index": converted.block_index,
            "block_hash": format!("{}", sealed.hash()),
            "post_state_root": format!("{}", sealed.state_root),
        },
        "code_library": code_library,
    })
}

fn parse_hex_u256(raw: &str) -> Result<U256> {
    let trimmed = raw.trim();
    if let Some(hex) = trimmed
        .strip_prefix("0x")
        .or_else(|| trimmed.strip_prefix("0X"))
    {
        if hex.is_empty() {
            return Ok(U256::ZERO);
        }
        return U256::from_str_radix(hex, 16)
            .map_err(|error| anyhow!("invalid hex U256 {raw:?}: {error}"));
    }
    U256::from_str_radix(trimmed, 10)
        .map_err(|error| anyhow!("invalid decimal U256 {raw:?}: {error}"))
}

fn parse_hex_u64(raw: &str) -> Result<u64> {
    let value = parse_hex_u256(raw)?;
    u64::try_from(value).map_err(|_| anyhow!("u64 overflow for {raw:?}"))
}

fn deserialize_u256<'de, D>(deserializer: D) -> Result<U256, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    parse_hex_u256(&raw).map_err(de::Error::custom)
}

fn deserialize_opt_u256<'de, D>(deserializer: D) -> Result<Option<U256>, D::Error>
where
    D: Deserializer<'de>,
{
    Option::<String>::deserialize(deserializer)?
        .map(|raw| parse_hex_u256(&raw).map_err(de::Error::custom))
        .transpose()
}

fn deserialize_u64<'de, D>(deserializer: D) -> Result<u64, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = String::deserialize(deserializer)?;
    parse_hex_u64(&raw).map_err(de::Error::custom)
}

fn deserialize_storage<'de, D>(deserializer: D) -> Result<BTreeMap<U256, U256>, D::Error>
where
    D: Deserializer<'de>,
{
    let raw = BTreeMap::<String, String>::deserialize(deserializer)?;
    raw.into_iter()
        .map(|(k, v)| {
            let key = parse_hex_u256(&k).map_err(de::Error::custom)?;
            let value = parse_hex_u256(&v).map_err(de::Error::custom)?;
            Ok((key, value))
        })
        .collect()
}

#[cfg(test)]
mod tests;
