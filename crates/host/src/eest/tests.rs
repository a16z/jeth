use super::*;
use alloy_consensus::{
    proofs::calculate_transaction_root, EthereumTxEnvelope, SignableTransaction,
};
use alloy_primitives::{b256, Signature};
use reth_ethereum_primitives::TransactionSigned;
use std::time::{SystemTime, UNIX_EPOCH};

const SAMPLE_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/eest/sample_storage_cold_1m.json"
);

// Pinned from `sample_storage_cold_1m.json` (`blocks[1].blockHeader.stateRoot`).
const SAMPLE_BLOCK2_STATE_ROOT: B256 =
    b256!("b0dd70d9f542ac512fe17996c6c5a17ce68e880c28688dfe82e2cc03f095c76e");

const SECP256K1_N: U256 = U256::from_be_bytes([
    0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xfe,
    0xba, 0xae, 0xdc, 0xe6, 0xaf, 0x48, 0xa0, 0x3b, 0xbf, 0xd2, 0x5e, 0x8c, 0xd0, 0x36, 0x41, 0x41,
]);

fn test_library_manifest() -> Option<&'static str> {
    #[cfg(feature = "code-library")]
    {
        Some(crate::library::DEFAULT_MANIFEST)
    }
    #[cfg(not(feature = "code-library"))]
    {
        None
    }
}

fn temp_out_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "jeth-eest-test-{label}-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

fn decode_sample_block2(label: &str) -> jeth_core::BlockInput {
    let out = temp_out_dir(label);
    let input_path = run(
        SAMPLE_FIXTURE,
        None,
        None,
        out.to_str().unwrap(),
        test_library_manifest(),
    )
    .unwrap();
    let bytes = std::fs::read(&input_path).unwrap();
    let decoded = crate::trace::decode_input(&bytes).unwrap();
    let _ = std::fs::remove_dir_all(&out);
    decoded
}

fn resign_tx(tx: &TransactionSigned, sig: Signature) -> TransactionSigned {
    match tx {
        EthereumTxEnvelope::Legacy(s) => {
            EthereumTxEnvelope::Legacy(s.tx().clone().into_signed(sig))
        }
        EthereumTxEnvelope::Eip2930(s) => {
            EthereumTxEnvelope::Eip2930(s.tx().clone().into_signed(sig))
        }
        EthereumTxEnvelope::Eip1559(s) => {
            EthereumTxEnvelope::Eip1559(s.tx().clone().into_signed(sig))
        }
        EthereumTxEnvelope::Eip4844(s) => {
            EthereumTxEnvelope::Eip4844(s.tx().clone().into_signed(sig))
        }
        EthereumTxEnvelope::Eip7702(s) => {
            EthereumTxEnvelope::Eip7702(s.tx().clone().into_signed(sig))
        }
    }
}

#[test]
fn converts_multiblock_eest_fixture_and_reproduces_post_state_root() {
    let out = temp_out_dir("multiblock");
    let input_path = run(
        SAMPLE_FIXTURE,
        None,
        None,
        out.to_str().unwrap(),
        test_library_manifest(),
    )
    .unwrap();

    for name in ["block.rlp", "witness.json", "meta.json", "input.bin"] {
        assert!(out.join(name).is_file(), "missing {name}");
    }

    let bytes = std::fs::read(&input_path).unwrap();
    let decoded = crate::trace::decode_input(&bytes).unwrap();
    let meta: Value =
        serde_json::from_slice(&std::fs::read(out.join("meta.json")).unwrap()).unwrap();
    let meta_post_root: B256 = meta["eest"]["post_state_root"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(decoded.block.header.number, 2);
    assert_eq!(decoded.block.header.state_root, SAMPLE_BLOCK2_STATE_ROOT);
    assert_eq!(meta_post_root, SAMPLE_BLOCK2_STATE_ROOT);

    let validated = validate_osaka(
        decoded.block.clone(),
        decoded.signers.clone(),
        decoded.witness.clone(),
    )
    .unwrap();
    assert_eq!(validated.gas_used, decoded.block.header.gas_used);

    let raw_block: Block =
        alloy_rlp::decode_exact(std::fs::read(out.join("block.rlp")).unwrap()).unwrap();
    let raw_witness: ExecutionWitness =
        serde_json::from_slice(&std::fs::read(out.join("witness.json")).unwrap()).unwrap();
    let raw_signers = crate::fetch::recover_signers(&raw_block.body.transactions).unwrap();
    assert_eq!(raw_block.header.state_root, SAMPLE_BLOCK2_STATE_ROOT);
    assert!(raw_witness.codes.len() >= decoded.witness.codes.len());
    validate_osaka(raw_block, raw_signers, raw_witness).unwrap();

    // Run negative checks in isolated threads so deferred secp-inline batches cannot leak.
    let mainnet_input = decoded.clone();
    assert!(
        std::thread::spawn(move || jeth_core::validate_mainnet(mainnet_input).is_err())
            .join()
            .unwrap()
    );

    let mut bad_block = decoded.block;
    bad_block.header.state_root.0[0] ^= 1;
    let signers = decoded.signers;
    let witness = decoded.witness;
    assert!(
        std::thread::spawn(move || validate_osaka(bad_block, signers, witness).is_err())
            .join()
            .unwrap()
    );

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn converts_single_block_from_genesis_prestate() {
    let out = temp_out_dir("block0");
    let input_path = run(
        SAMPLE_FIXTURE,
        None,
        Some(0),
        out.to_str().unwrap(),
        test_library_manifest(),
    )
    .unwrap();

    let decoded = crate::trace::decode_input(&std::fs::read(&input_path).unwrap()).unwrap();
    assert_eq!(decoded.block.header.number, 1);
    assert_eq!(decoded.witness.headers.len(), 1);
    validate_osaka(decoded.block, decoded.signers, decoded.witness).unwrap();

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn osaka_rejects_high_s_transaction_at_low_height() {
    let decoded = decode_sample_block2("high-s");
    let mut high_s_block = decoded.block;
    let orig_tx = high_s_block.body.transactions[0].clone();
    let orig_sig = *orig_tx.signature();
    let malleable = Signature::new(orig_sig.r(), SECP256K1_N - orig_sig.s(), !orig_sig.v());
    assert!(malleable.s() > alloy_consensus::crypto::SECP256K1N_HALF);

    high_s_block.body.transactions[0] = resign_tx(&orig_tx, malleable);
    high_s_block.header.transactions_root =
        calculate_transaction_root(&high_s_block.body.transactions);

    let b = high_s_block.clone();
    let s = decoded.signers.clone();
    let w = decoded.witness.clone();
    assert!(std::thread::spawn(move || {
        let recovered = jeth_core::recover_block(b, s).unwrap();
        let chain_spec = Arc::new(ChainSpec::osaka_from_genesis());
        let evm_config = EthEvmConfig::new(chain_spec.clone());
        jeth_core::validation::validate_recovered_pertx(recovered, w, chain_spec, evm_config)
            .unwrap();
        #[cfg(feature = "secp-inline")]
        jeth_core::recovery_batch::verify();
        true
    })
    .join()
    .unwrap());

    let err = validate_osaka(high_s_block, decoded.signers, decoded.witness)
        .expect_err("validate_osaka must reject high-s tx at height 2");
    assert!(
        matches!(
            err.downcast_ref::<jeth_core::StatelessValidationError>(),
            Some(jeth_core::StatelessValidationError::HomesteadSignatureNotNormalized)
        ),
        "{err:#}"
    );
}

#[test]
fn osaka_rejects_mismatched_signer_on_otherwise_consistent_block() {
    use k256::ecdsa::SigningKey;

    let decoded = decode_sample_block2("bad-signer");
    let mut block = decoded.block;
    let orig_tx = block.body.transactions[0].clone();
    let wrong_key = SigningKey::from_bytes(&[7u8; 32].into()).unwrap();
    let wrong_pub = wrong_key.verifying_key().to_sec1_point(false);
    assert_ne!(
        Address::from_raw_public_key(&wrong_pub.as_bytes()[1..]),
        Address::from_raw_public_key(&decoded.signers[0].0[1..])
    );

    let (sig, recid) = wrong_key.sign_prehash_recoverable(orig_tx.signature_hash().as_slice());
    let r = U256::from_be_slice(&sig.r().to_bytes());
    let s = U256::from_be_slice(&sig.s().to_bytes());
    let wrong_sig = if s > alloy_consensus::crypto::SECP256K1N_HALF {
        Signature::new(r, SECP256K1_N - s, !recid.is_y_odd())
    } else {
        Signature::new(r, s, recid.is_y_odd())
    };
    assert!(wrong_sig.s() <= alloy_consensus::crypto::SECP256K1N_HALF);

    block.body.transactions[0] = resign_tx(&orig_tx, wrong_sig);
    block.header.transactions_root = calculate_transaction_root(&block.body.transactions);

    // Isolate each check in a thread so an unverified or failed batch cannot leak.
    let b = block.clone();
    let s = decoded.signers.clone();
    let w = decoded.witness.clone();
    let deferred_execution_ok = std::thread::spawn(move || {
        let Ok(recovered) = jeth_core::recover_block(b, s) else {
            return false;
        };
        let chain_spec = Arc::new(ChainSpec::osaka_from_genesis());
        let evm_config = EthEvmConfig::new(chain_spec.clone());
        jeth_core::validation::validate_recovered_pertx(recovered, w, chain_spec, evm_config)
            .is_ok()
    })
    .join()
    .unwrap();
    #[cfg(feature = "secp-inline")]
    assert!(
        deferred_execution_ok,
        "secp-inline must defer recovery past validate_recovered_pertx"
    );

    let outcome =
        std::thread::spawn(move || validate_osaka(block, decoded.signers, decoded.witness)).join();

    if deferred_execution_ok {
        let panic = outcome
            .expect_err("validate_osaka must fail recovery_batch::verify on mismatched signer");
        let msg = panic
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| panic.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(
            msg.contains("invalid recovery batch"),
            "unexpected panic message: {msg}"
        );
    } else {
        let err = outcome
            .expect("non-deferred validate_osaka should return Err, not panic")
            .expect_err("validate_osaka must reject mismatched signer");
        assert!(
            matches!(
                err.downcast_ref::<jeth_core::StatelessValidationError>(),
                Some(jeth_core::StatelessValidationError::SignerRecovery)
            ),
            "{err:#}"
        );
    }
}
