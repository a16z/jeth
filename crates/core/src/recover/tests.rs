use super::{is_homestead_block, prepare_tx_batch, recover_block, verify_and_compute_sender};
use crate::{StatelessValidationError, UncompressedPublicKey};
use alloc::{vec, vec::Vec};
use alloy_eips::eip2718::Decodable2718;
use alloy_primitives::{address, hex, Address, Signature, U256};
use reth_ethereum_primitives::{Block, TransactionSigned, TxType};

struct SenderVector {
    tx: &'static [u8],
    key: [u8; 65],
    sender: Address,
}

// The transaction bytes come from the sources below. The expected senders and
// SEC1 keys were checked independently with libsecp256k1 (coincurve), using RLP
// encoding and Keccak-256 outside Alloy. The EIP-155 key also derives from the
// example's published private key.

// https://eips.ethereum.org/EIPS/eip-155#example
const EIP155: SenderVector = SenderVector {
    tx: &hex!(
        "f86c098504a817c80082520894"
        "3535353535353535353535353535353535353535"
        "880de0b6b3a76400008025"
        "a028ef61340bd939bc2195fe537567866003e1a15d3c71ff63e1590620aa636276"
        "a067cbe9d8997f761aecb703304b3800ccf555c9f3dc64214b297fb1966a3b6d83"
    ),
    key: hex!(
        "04"
        "4bc2a31265153f07e70e0bab08724e6b85e217f8cd628ceb62974247bb493382"
        "ce28cab79ad7119ee1ad3ebcdb98a16805211530ecc6cfefa1b88e6dff99232a"
    ),
    sender: address!("9d8a62f656a8d1615c1294fd71e9cfb3e4855a4f"),
};

// https://github.com/ethereum/tests/blob/c67e485ff8b5be9abc8ad15345ec21aa22e290d9/TransactionTests/ttSignature/RightVRSTest.json
const RIGHT_VRS: SenderVector = SenderVector {
    tx: &hex!(
        "f85f030182520894b94f5374fce5edbc8e2a8697c15331677e6ebf0b0a801c"
        "a098ff921201554726367d2be8c804a7ff89ccf285ebc57dff8ae4c44b9c19ac4a"
        "a01887321be575c8095f789dd4c743dfe42c1820f9231f98a962b210e3ac2452a3"
    ),
    key: hex!(
        "04"
        "fe3df2bdad1047c8dce55519747e0915aef2b64b7d16feb4c511f93dc9894d8f"
        "1238d3bb87d982b9347f07ef77553320e68738d09d63541ef5ff56c36fdaed16"
    ),
    sender: address!("58d79230fc81a042315da7d243272798e27cb40c"),
};

// https://github.com/paradigmxyz/reth/blob/d58c6e3d0723a28f655e89da83c3738e47dcc364/crates/transaction-pool/src/maintain.rs#L883
const EIP1559: SenderVector = SenderVector {
    tx: &hex!(
        "02f87201830655c2808505ef61f08482565f94388c818ca8b9251b393131c08a736a67cc"
        "b192978801049e39c4b5b1f580c001a01764ace353514e8abdfb92446de356b260e3c122"
        "5b73fc4c8876a6258d12a129a04f02294aa61ca7676061cd99f29275491218b4754b46a0"
        "248e5e42bc5091f507"
    ),
    key: hex!(
        "04"
        "f5d7460d08b801b763d508563925bdcb3243459d0e555737077623388825a357"
        "00d0ad10eeba5f77ec28f41f558edb7f0595c13f817eec121113e6a2ee0b21b2"
    ),
    sender: address!("1f9090aae28b8a3dceadf281b0f12828e676c326"),
};

// https://github.com/ethereum/tests/blob/c67e485ff8b5be9abc8ad15345ec21aa22e290d9/TransactionTests/ttRSValue/TransactionWithSvalueHigh.json
const HIGH_S: SenderVector = SenderVector {
    tx: &hex!(
        "f85f800182520894095e7baea6a6c7c4c2dfeb977efac326af552d870b801b"
        "a048b55bfa915ac795c431978d8a6a992b628d557da5ff759b307d495a36649353"
        "a0fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364140"
    ),
    key: hex!(
        "04"
        "c41492b57bf3bcc57b5e43333dcd91134ba573634ac74ac34d297aae332fa7e3"
        "b1ef7a937672fb41e5174e89ccb08426e389e2909dd8fa07253854d4ca197200"
    ),
    sender: address!("474869ba435affa1f45aaada48520880921c0887"),
};

const HOMESTEAD_BLOCK: u64 = 1_150_000;

impl SenderVector {
    fn transaction(&self) -> TransactionSigned {
        TransactionSigned::decode_2718_exact(self.tx).unwrap()
    }

    fn signer(&self) -> UncompressedPublicKey {
        UncompressedPublicKey(self.key)
    }
}

fn block(number: u64, transactions: Vec<TransactionSigned>) -> Block {
    let mut block = Block::default();
    block.header.number = number;
    block.body.transactions = transactions;
    block
}

#[test]
fn tx_sender_matches_signed_parity() {
    let eip155 = EIP155.transaction();
    let right_vrs = RIGHT_VRS.transaction();
    let eip1559 = EIP1559.transaction();
    assert!(!eip155.signature().v());
    assert!(right_vrs.signature().v());
    assert!(eip1559.signature().v());
    assert_eq!(eip155.tx_type(), TxType::Legacy);
    assert_eq!(right_vrs.tx_type(), TxType::Legacy);
    assert_eq!(eip1559.tx_type(), TxType::Eip1559);

    let block = block(12_965_000, vec![eip155, right_vrs, eip1559]);
    let recovered = recover_block(
        block,
        vec![EIP155.signer(), RIGHT_VRS.signer(), EIP1559.signer()],
    )
    .unwrap();
    assert_eq!(
        recovered.senders(),
        [EIP155.sender, RIGHT_VRS.sender, EIP1559.sender]
    );
}

#[test]
fn tx_sender_enforces_homestead_boundary() {
    let tx = HIGH_S.transaction();
    assert!(tx.signature().normalize_s().is_some());

    let recovered = recover_block(
        block(HOMESTEAD_BLOCK - 1, vec![tx.clone()]),
        vec![HIGH_S.signer()],
    )
    .unwrap();
    assert_eq!(recovered.senders(), [HIGH_S.sender]);
    assert!(matches!(
        recover_block(
            block(HOMESTEAD_BLOCK, vec![tx.clone()]),
            vec![HIGH_S.signer()]
        ),
        Err(StatelessValidationError::HomesteadSignatureNotNormalized)
    ));

    let (items, senders) = prepare_tx_batch(
        &[HIGH_S.signer()],
        core::slice::from_ref(&tx),
        is_homestead_block(HOMESTEAD_BLOCK - 1),
    )
    .unwrap();
    assert_eq!(senders, [HIGH_S.sender]);
    assert_eq!(items.len(), 1);
    assert_eq!(items[0].r, *tx.signature().r().as_limbs());
    assert_eq!(items[0].s, *tx.signature().s().as_limbs());
    assert_eq!(items[0].msg, tx.signature_hash().0);
    assert_eq!(items[0].key, HIGH_S.key);
    assert_eq!(items[0].recid, u8::from(tx.signature().v()));
    assert!(matches!(
        prepare_tx_batch(
            &[HIGH_S.signer()],
            &[tx],
            is_homestead_block(HOMESTEAD_BLOCK),
        ),
        Err(StatelessValidationError::HomesteadSignatureNotNormalized)
    ));
}

#[test]
fn tx_sender_rejects_malformed_signature_scalars() {
    const ORDER: U256 = U256::from_be_bytes(hex!(
        "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141"
    ));

    let signed = EIP155.transaction().into_signed();
    let signature = signed.signature();

    for (r, s) in [
        (U256::ZERO, signature.s()),
        (signature.r(), U256::ZERO),
        (ORDER, signature.s()),
        (signature.r(), ORDER),
    ] {
        let tx = TransactionSigned::new_unhashed(
            signed.tx().clone(),
            Signature::new(r, s, signature.v()),
        );
        assert!(matches!(
            verify_and_compute_sender(&EIP155.signer(), &tx, false),
            Err(StatelessValidationError::SignerRecovery)
        ));
    }
}

#[test]
fn tx_sender_rejects_malformed_key_tag() {
    let tx = EIP155.transaction();
    for tag in [0x00, 0x02, 0x03, 0x06] {
        let mut key = EIP155.signer();
        key.0[0] = tag;
        assert!(matches!(
            verify_and_compute_sender(&key, &tx, true),
            Err(StatelessValidationError::SignerRecovery)
        ));
    }
}

#[test]
fn tx_sender_rejects_unrelated_advice() {
    assert!(matches!(
        verify_and_compute_sender(&RIGHT_VRS.signer(), &EIP155.transaction(), true),
        Err(StatelessValidationError::SignerRecovery)
    ));
}

#[test]
fn tx_sender_rejects_wrong_key_count() {
    let block = block(HOMESTEAD_BLOCK, vec![EIP155.transaction()]);
    for keys in [vec![], vec![EIP155.signer(), EIP155.signer()]] {
        assert!(matches!(
            recover_block(block.clone(), keys),
            Err(StatelessValidationError::Custom(
                "Number of public keys must match number of transactions"
            ))
        ));
    }
}

/// Both recovery-id candidates verify the compact signature, so only the signed
/// parity selects the sender. The other candidate is derived here from the same
/// signature and digest; the corrected check must reject it as signer advice.
fn check_compact_valid_wrong_keys(check: impl Fn(TransactionSigned, UncompressedPublicKey)) {
    use k256::ecdsa::{
        signature::hazmat::PrehashVerifier, RecoveryId, Signature as EcdsaSignature, VerifyingKey,
    };

    for vector in [&EIP155, &RIGHT_VRS, &EIP1559] {
        let tx = vector.transaction();
        let signature = tx.signature();
        let digest = tx.signature_hash();
        let compact = EcdsaSignature::from_scalars(
            signature.r().to_be_bytes::<32>(),
            signature.s().to_be_bytes::<32>(),
        )
        .unwrap();

        let other = VerifyingKey::recover_from_prehash(
            digest.as_slice(),
            &compact,
            RecoveryId::new(!signature.v(), false),
        )
        .unwrap();
        let other_key: [u8; 65] = other.to_sec1_point(false).as_bytes().try_into().unwrap();
        assert_ne!(other_key, vector.key);
        other.verify_prehash(digest.as_slice(), &compact).unwrap();

        assert_eq!(
            verify_and_compute_sender(&vector.signer(), &tx, true).unwrap(),
            vector.sender
        );
        check(tx, UncompressedPublicKey(other_key));
    }
}

#[test]
fn tx_sender_rejects_compact_valid_wrong_key() {
    check_compact_valid_wrong_keys(|tx, key| {
        assert!(matches!(
            verify_and_compute_sender(&key, &tx, true),
            Err(StatelessValidationError::SignerRecovery)
        ));
    });
}

#[test]
fn tx_sender_rejects_signature_for_another_message_and_point_at_infinity() {
    const ORDER: U256 = U256::from_be_bytes(hex!(
        "fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd0364141"
    ));
    const G_X: U256 = U256::from_be_bytes(hex!(
        "79be667ef9dcbbac55a06295ce870b07029bfcdb2dce28d959f2815b16f81798"
    ));

    let eip155_sig = *EIP155.transaction().signature();
    let wrong_msg_tx = TransactionSigned::new_unhashed(
        RIGHT_VRS.transaction().into_signed().tx().clone(),
        eip155_sig,
    );
    assert!(matches!(
        recover_block(
            block(HOMESTEAD_BLOCK, vec![wrong_msg_tx]),
            vec![EIP155.signer()]
        ),
        Err(StatelessValidationError::SignerRecovery)
    ));

    // Choose R = ±G with low s so that s·R − z·G = ∞.
    let signed = EIP155.transaction().into_signed();
    let z = U256::from_be_bytes(EIP155.transaction().signature_hash().0) % ORDER;
    let (s, parity) = if z > alloy_consensus::crypto::SECP256K1N_HALF {
        (ORDER - z, true)
    } else {
        (z, false)
    };
    let inf_tx =
        TransactionSigned::new_unhashed(signed.tx().clone(), Signature::new(G_X, s, parity));
    assert!(matches!(
        recover_block(block(HOMESTEAD_BLOCK, vec![inf_tx]), vec![EIP155.signer()]),
        Err(StatelessValidationError::SignerRecovery)
    ));
}

#[test]
fn native_validation_rejects_compact_valid_wrong_key() {
    check_compact_valid_wrong_keys(|tx, key| {
        let input = crate::BlockInput {
            block: block(12_965_000, vec![tx]),
            signers: vec![key],
            witness: Default::default(),
        };
        assert!(matches!(
            crate::validate_mainnet(input),
            Err(StatelessValidationError::SignerRecovery)
        ));
    });
}
