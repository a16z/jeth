//! Minimal mainnet chain spec for guest use.
//!
//! `reth_chainspec::MAINNET` parses the full mainnet genesis JSON (~2 MB, incl. the
//! genesis allocation) at first use — dead weight inside a zkVM guest. This is a
//! no_std adaptation of zeth 0.3's `zeth-chainspec` (Apache-2.0, RISC Zero Inc.):
//! chain id + hardfork schedule + deposit contract + base-fee/blob params only.
//! Verified equivalent to reth's `MAINNET` for validation purposes by zeth's tests.

use alloc::{boxed::Box, collections::BTreeMap, string::String, vec::Vec};
use alloy_consensus::constants::MAINNET_GENESIS_HASH;
use alloy_eips::{
    eip2124::{ForkFilter, ForkId, Head},
    eip7840::BlobParams,
    BlobScheduleBlobParams,
};
use alloy_genesis::Genesis;
use alloy_primitives::{address, b256, Address, B256, U256};
use core::any::Any;
use core::fmt::{self, Debug, Display};
use reth_chainspec::{BaseFeeParams, Chain, DepositContract, EthChainSpec, Hardforks, NamedChain};
use reth_ethereum_forks::{mainnet, EthereumHardfork, EthereumHardforks, ForkCondition, Hardfork};
use reth_evm::eth::spec::EthExecutorSpec;
use reth_primitives_traits::Header;

const MAINNET_DEPOSIT_CONTRACT_ADDRESS: Address =
    address!("0x00000000219ab540356cbb839cbe05303d7705fa");
const MAINNET_DEPOSIT_CONTRACT: DepositContract = DepositContract::new(
    MAINNET_DEPOSIT_CONTRACT_ADDRESS,
    11_052_984,
    b256!("649bbc62d0e31342afea4e5cd82d4049e7e1ee912fc0889aa790803be39038c5"),
);

#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const fn is_osaka_env(value: Option<&str>) -> bool {
    match value {
        Some(fork) => matches!(fork.as_bytes(), [b'o', b's', b'a', b'k', b'a']),
        None => false,
    }
}

/// Build-time fork override for bare-metal RV64 EEST fixture ELFs (`JETH_EEST_FORK=osaka`).
/// Always false on host targets and unset in production guest builds, so LLVM folds
/// `mainnet_spec()` to the mainnet schedule.
#[cfg(all(target_arch = "riscv64", target_os = "none"))]
const EEST_OSAKA_FROM_GENESIS: bool = is_osaka_env(option_env!("JETH_EEST_FORK"));
#[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
const EEST_OSAKA_FROM_GENESIS: bool = false;

/// Ethereum mainnet specification (Fusaka-era: Osaka + BPO1/BPO2 blob schedules).
pub fn mainnet_spec() -> ChainSpec {
    if EEST_OSAKA_FROM_GENESIS {
        ChainSpec::osaka_from_genesis()
    } else {
        ChainSpec::mainnet()
    }
}

impl ChainSpec {
    pub fn mainnet() -> Self {
        Self::with_forks(
            EthereumHardfork::mainnet().into(),
            BlobScheduleBlobParams::default().with_scheduled([
                (mainnet::MAINNET_BPO1_TIMESTAMP, BlobParams::bpo1()),
                (mainnet::MAINNET_BPO2_TIMESTAMP, BlobParams::bpo2()),
            ]),
        )
    }

    /// Mainnet chain parameters with every hardfork through Osaka active from genesis
    /// (block 0 / timestamp 0) and no post-Osaka BPO blob schedules, matching EEST
    /// `Osaka` benchmark fixtures (`chainid = 1`).
    pub fn osaka_from_genesis() -> Self {
        Self::with_forks(
            BTreeMap::from([
                (EthereumHardfork::Frontier, ForkCondition::Block(0)),
                (EthereumHardfork::Homestead, ForkCondition::Block(0)),
                (EthereumHardfork::Tangerine, ForkCondition::Block(0)),
                (EthereumHardfork::SpuriousDragon, ForkCondition::Block(0)),
                (EthereumHardfork::Byzantium, ForkCondition::Block(0)),
                (EthereumHardfork::Constantinople, ForkCondition::Block(0)),
                (EthereumHardfork::Petersburg, ForkCondition::Block(0)),
                (EthereumHardfork::Istanbul, ForkCondition::Block(0)),
                (EthereumHardfork::Berlin, ForkCondition::Block(0)),
                (EthereumHardfork::London, ForkCondition::Block(0)),
                (
                    EthereumHardfork::Paris,
                    ForkCondition::TTD {
                        activation_block_number: 0,
                        fork_block: None,
                        total_difficulty: U256::ZERO,
                    },
                ),
                (EthereumHardfork::Shanghai, ForkCondition::Timestamp(0)),
                (EthereumHardfork::Cancun, ForkCondition::Timestamp(0)),
                (EthereumHardfork::Prague, ForkCondition::Timestamp(0)),
                (EthereumHardfork::Osaka, ForkCondition::Timestamp(0)),
            ]),
            BlobScheduleBlobParams::default(),
        )
    }

    /// Statelessly validate a block against `self`'s fork schedule on host targets.
    /// Enforces EIP-2 low-s whenever Homestead is active in `self` and finishes
    /// `recovery_batch::verify()` whenever `jeth-core` enables `secp-inline`.
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    pub fn validate_block(
        self,
        block: reth_ethereum_primitives::Block,
        signers: Vec<crate::UncompressedPublicKey>,
        witness: crate::ExecutionWitness,
    ) -> Result<crate::ValidationResult, crate::StatelessValidationError> {
        if self.is_homestead_active_at_block(block.header.number) {
            for tx in &block.body.transactions {
                if tx.signature().s() > alloy_consensus::crypto::SECP256K1N_HALF {
                    return Err(crate::StatelessValidationError::HomesteadSignatureNotNormalized);
                }
            }
        }
        let recovered = crate::recover_block(block, signers)?;
        let chain_spec = alloc::sync::Arc::new(self);
        let evm_config = crate::EthEvmConfig::new(chain_spec.clone());
        let output = crate::validation::validate_recovered_pertx(
            recovered, witness, chain_spec, evm_config,
        )?;

        #[cfg(feature = "secp-inline")]
        crate::recovery_batch::verify();

        Ok(crate::ValidationResult {
            block_hash: output.block_hash.0,
            gas_used: output.gas_used,
        })
    }

    fn with_forks(
        forks: BTreeMap<EthereumHardfork, ForkCondition>,
        blob_params: BlobScheduleBlobParams,
    ) -> Self {
        Self {
            chain: NamedChain::Mainnet.into(),
            forks,
            deposit_contract_address: Some(MAINNET_DEPOSIT_CONTRACT_ADDRESS),
            base_fee_params: BaseFeeParams::ethereum(),
            blob_params,
        }
    }
}

/// Minimal chain spec carrying only what stateless validation needs.
#[derive(Clone, Debug)]
pub struct ChainSpec {
    chain: Chain,
    forks: BTreeMap<EthereumHardfork, ForkCondition>,
    deposit_contract_address: Option<Address>,
    base_fee_params: BaseFeeParams,
    blob_params: BlobScheduleBlobParams,
}

impl Display for ChainSpec {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(f, "{}", self.chain)
    }
}

impl EthereumHardforks for ChainSpec {
    fn ethereum_fork_activation(&self, fork: EthereumHardfork) -> ForkCondition {
        self.forks.get(&fork).copied().unwrap_or_default()
    }
}

impl EthExecutorSpec for ChainSpec {
    fn deposit_contract_address(&self) -> Option<Address> {
        self.deposit_contract_address
    }
}

impl Hardforks for ChainSpec {
    fn fork<H: Hardfork>(&self, fork: H) -> ForkCondition {
        if let Some(eth_fork) = (&fork as &dyn Any).downcast_ref::<EthereumHardfork>() {
            self.ethereum_fork_activation(*eth_fork)
        } else {
            ForkCondition::Never
        }
    }

    fn forks_iter(&self) -> impl Iterator<Item = (&dyn Hardfork, ForkCondition)> {
        self.forks
            .iter()
            .map(|(eth_fork, condition)| (eth_fork as &dyn Hardfork, *condition))
    }

    fn fork_id(&self, _: &Head) -> ForkId {
        unreachable!("fork_id: not consulted by stateless validation")
    }

    fn latest_fork_id(&self) -> ForkId {
        unreachable!("latest_fork_id: not consulted by stateless validation")
    }

    fn fork_filter(&self, _: Head) -> ForkFilter {
        unreachable!("fork_filter: not consulted by stateless validation")
    }
}

impl EthChainSpec for ChainSpec {
    type Header = Header;

    fn chain(&self) -> Chain {
        self.chain
    }

    fn base_fee_params_at_timestamp(&self, _: u64) -> BaseFeeParams {
        self.base_fee_params
    }

    fn blob_params_at_timestamp(&self, timestamp: u64) -> Option<BlobParams> {
        if let Some(blob_param) = self
            .blob_params
            .active_scheduled_params_at_timestamp(timestamp)
        {
            Some(*blob_param)
        } else if self.is_osaka_active_at_timestamp(timestamp) {
            Some(self.blob_params.osaka)
        } else if self.is_prague_active_at_timestamp(timestamp) {
            Some(self.blob_params.prague)
        } else if self.is_cancun_active_at_timestamp(timestamp) {
            Some(self.blob_params.cancun)
        } else {
            None
        }
    }

    fn deposit_contract(&self) -> Option<&DepositContract> {
        Some(&MAINNET_DEPOSIT_CONTRACT)
    }

    fn genesis_hash(&self) -> B256 {
        MAINNET_GENESIS_HASH
    }

    fn prune_delete_limit(&self) -> usize {
        20_000
    }

    fn display_hardforks(&self) -> Box<dyn Display> {
        Box::new(String::from("jeth mainnet"))
    }

    fn genesis_header(&self) -> &Self::Header {
        unreachable!("genesis_header: not consulted by stateless validation")
    }

    fn genesis(&self) -> &Genesis {
        unreachable!("genesis: not consulted by stateless validation")
    }

    fn bootnodes(&self) -> Option<Vec<reth_network_peers::NodeRecord>> {
        None
    }

    fn final_paris_total_difficulty(&self) -> Option<U256> {
        if let ForkCondition::TTD {
            total_difficulty, ..
        } = self.ethereum_fork_activation(EthereumHardfork::Paris)
        {
            Some(total_difficulty)
        } else {
            None
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn osaka_from_genesis_activates_all_forks_at_zero_with_mainnet_params() {
        let spec = ChainSpec::osaka_from_genesis();
        assert_eq!(spec.chain(), Chain::mainnet());
        assert!(spec.is_homestead_active_at_block(0));
        assert!(spec.is_london_active_at_block(0));
        assert!(spec.is_paris_active_at_block(0));
        assert!(spec.is_shanghai_active_at_timestamp(0));
        assert!(spec.is_cancun_active_at_timestamp(0));
        assert!(spec.is_prague_active_at_timestamp(0));
        assert!(spec.is_osaka_active_at_timestamp(0));
        assert_eq!(spec.blob_params_at_timestamp(12), Some(BlobParams::osaka()));
        assert_eq!(
            spec.blob_params_at_timestamp(mainnet::MAINNET_BPO1_TIMESTAMP),
            Some(BlobParams::osaka())
        );

        let mainnet = ChainSpec::mainnet();
        assert!(!mainnet.is_homestead_active_at_block(1));
        assert!(!mainnet.is_osaka_active_at_timestamp(12));
        assert_eq!(
            mainnet.blob_params_at_timestamp(mainnet::MAINNET_BPO1_TIMESTAMP),
            Some(BlobParams::bpo1())
        );

        let host_default = mainnet_spec();
        assert!(!host_default.is_homestead_active_at_block(1));
        assert!(!host_default.is_osaka_active_at_timestamp(12));
    }
}
