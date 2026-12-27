use crate::UncompressedPublicKey;
use alloc::vec::Vec;
use alloy_primitives::Address;
use reth_chainspec::EthereumHardforks;
use reth_ethereum_primitives::{Block, TransactionSigned};
use reth_primitives_traits::{Block as _, RecoveredBlock};
use stateless::validation::StatelessValidationError;

/// Verifies all transactions against the supplied public keys; returns a
/// [`RecoveredBlock`] with the derived senders.
pub fn recover_block(
    block: Block,
    public_keys: Vec<UncompressedPublicKey>,
) -> Result<RecoveredBlock<Block>, StatelessValidationError> {
    if block.body().transactions.len() != public_keys.len() {
        return Err(StatelessValidationError::Custom(
            "Number of public keys must match number of transactions",
        ));
    }

    let is_homestead = is_homestead_block(block.header.number);

    #[cfg(all(
        target_arch = "riscv64",
        feature = "portable",
        feature = "guest-instrument",
        not(feature = "secp-inline")
    ))]
    let senders = verify_tx_batch(&public_keys, &block.body().transactions, is_homestead)?;
    #[cfg(not(all(
        target_arch = "riscv64",
        feature = "portable",
        feature = "guest-instrument",
        not(feature = "secp-inline")
    )))]
    let senders = public_keys
        .iter()
        .zip(block.body().transactions())
        .map(|(vk, tx)| verify_and_compute_sender(vk, tx, is_homestead))
        .collect::<Result<Vec<_>, _>>()?;

    let block_hash = block.hash_slow();
    Ok(RecoveredBlock::new(block, senders, block_hash))
}

fn is_homestead_block(block_number: u64) -> bool {
    crate::mainnet_spec().is_homestead_active_at_block(block_number)
}

fn check_homestead_s(
    sig: &alloy_primitives::Signature,
    is_homestead: bool,
) -> Result<(), StatelessValidationError> {
    // EIP-2: non-normalized (high-s) signatures are only valid pre-homestead.
    if is_homestead && sig.s() > alloy_consensus::crypto::SECP256K1N_HALF {
        return Err(StatelessValidationError::HomesteadSignatureNotNormalized);
    }
    Ok(())
}

/// Layout mirrored by `crates/rv64-guest/src/crypto.rs` for `jeth_verify_tx_batch`.
#[cfg(any(
    all(test, not(feature = "secp-inline")),
    all(
        target_arch = "riscv64",
        feature = "portable",
        feature = "guest-instrument",
        not(feature = "secp-inline")
    )
))]
#[repr(C)]
struct TxSignature {
    r: [u64; 4],
    s: [u64; 4],
    msg: [u8; 32],
    key: [u8; 65],
    recid: u8,
    _pad: [u8; 6],
}

#[cfg(any(
    all(test, not(feature = "secp-inline")),
    all(
        target_arch = "riscv64",
        feature = "portable",
        feature = "guest-instrument",
        not(feature = "secp-inline")
    )
))]
const _: () = assert!(
    core::mem::size_of::<TxSignature>() == 168 && core::mem::align_of::<TxSignature>() == 8
);

#[cfg(any(
    all(test, not(feature = "secp-inline")),
    all(
        target_arch = "riscv64",
        feature = "portable",
        feature = "guest-instrument",
        not(feature = "secp-inline")
    )
))]
fn prepare_tx_batch(
    public_keys: &[UncompressedPublicKey],
    transactions: &[TransactionSigned],
    is_homestead: bool,
) -> Result<(Vec<TxSignature>, Vec<Address>), StatelessValidationError> {
    let mut items = Vec::with_capacity(transactions.len());
    let mut senders = Vec::with_capacity(transactions.len());
    for (vk, tx) in public_keys.iter().zip(transactions) {
        let sig = tx.signature();
        check_homestead_s(sig, is_homestead)?;
        if vk.0[0] != 0x04 {
            return Err(StatelessValidationError::SignerRecovery);
        }
        items.push(TxSignature {
            r: *sig.r().as_limbs(),
            s: *sig.s().as_limbs(),
            msg: tx.signature_hash().0,
            key: vk.0,
            recid: u8::from(sig.v()),
            _pad: [0; 6],
        });
        senders.push(Address::from_word(alloy_primitives::keccak256(&vk.0[1..])));
    }
    Ok((items, senders))
}

#[cfg(all(
    target_arch = "riscv64",
    feature = "portable",
    feature = "guest-instrument",
    not(feature = "secp-inline")
))]
extern "C" {
    fn jeth_verify_tx_batch(items: *const TxSignature, len: usize) -> u8;
}

#[cfg(all(
    target_arch = "riscv64",
    feature = "portable",
    feature = "guest-instrument",
    not(feature = "secp-inline")
))]
fn verify_tx_batch(
    public_keys: &[UncompressedPublicKey],
    transactions: &[TransactionSigned],
    is_homestead: bool,
) -> Result<Vec<Address>, StatelessValidationError> {
    if transactions.is_empty() {
        return Ok(Vec::new());
    }
    let (items, senders) = prepare_tx_batch(public_keys, transactions, is_homestead)?;
    // SAFETY: `jeth_verify_tx_batch` is exported by `crates/rv64-guest/src/crypto.rs`
    // with the identical `TxSignature` layout; `items` is live for `items.len()`.
    let ok = unsafe { jeth_verify_tx_batch(items.as_ptr(), items.len()) };
    if ok == 0 {
        return Err(StatelessValidationError::SignerRecovery);
    }
    Ok(senders)
}

#[cfg(not(all(
    target_arch = "riscv64",
    feature = "portable",
    feature = "guest-instrument",
    not(feature = "secp-inline")
)))]
pub(crate) fn verify_and_compute_sender(
    vk: &UncompressedPublicKey,
    tx: &TransactionSigned,
    is_homestead: bool,
) -> Result<Address, StatelessValidationError> {
    let sig = tx.signature();
    check_homestead_s(sig, is_homestead)?;
    let sig_hash = tx.signature_hash();

    #[cfg(feature = "secp-inline")]
    {
        crate::recovery_batch::verify_pubkey(&vk.0, sig, sig_hash)
            .ok_or(StatelessValidationError::SignerRecovery)
    }
    #[cfg(not(feature = "secp-inline"))]
    {
        if vk.0[0] != 0x04 {
            return Err(StatelessValidationError::SignerRecovery);
        }
        let sender = alloy_consensus::crypto::secp256k1::recover_signer_unchecked(sig, sig_hash)
            .map_err(|_| StatelessValidationError::SignerRecovery)?;
        if Address::from_raw_public_key(&vk.0[1..]) != sender {
            return Err(StatelessValidationError::SignerRecovery);
        }
        Ok(sender)
    }
}

/// ECDSA verification via the Jolt secp256k1 inline.
///
/// `ecdsa_verify` validates everything internally: r/s/z canonical and nonzero,
/// pubkey coordinates canonical, point on curve and not at infinity, then checks
/// `r == x(u1·G + u2·Q) mod n`. Any failure → `SignerRecovery` (guest panics).
#[cfg(feature = "secp-inline")]
pub(crate) fn inline_verify_pubkey(
    vk: &[u8; 65],
    sig: &alloy_primitives::Signature,
    sig_hash: alloy_primitives::B256,
) -> Result<Address, StatelessValidationError> {
    use alloy_primitives::{keccak256, U256};
    use jolt_inlines_secp256k1::{Secp256k1Fr, Secp256k1Point};

    const SECP256K1_ORDER: U256 = U256::from_be_bytes([
        0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff, 0xff,
        0xfe, 0xba, 0xae, 0xdc, 0xe6, 0xaf, 0x48, 0xa0, 0x3b, 0xbf, 0xd2, 0x5e, 0x8c, 0xd0, 0x36,
        0x41, 0x41,
    ]);

    if vk[0] != 0x04 {
        return Err(StatelessValidationError::SignerRecovery);
    }

    // Point limbs: [x0..x3, y0..y3], little-endian u64 limbs.
    let mut q_limbs = [0u64; 8];
    q_limbs[..4].copy_from_slice(U256::from_be_slice(&vk[1..33]).as_limbs());
    q_limbs[4..].copy_from_slice(U256::from_be_slice(&vk[33..65]).as_limbs());
    let q = Secp256k1Point::from_u64_arr(&q_limbs)
        .map_err(|_| StatelessValidationError::SignerRecovery)?;

    // z = sighash as integer, reduced mod n (n < 2^256 < 2n → one subtraction).
    let mut z = U256::from_be_bytes(sig_hash.0);
    if z >= SECP256K1_ORDER {
        z -= SECP256K1_ORDER;
    }
    let z = Secp256k1Fr::from_u64_arr(z.as_limbs())
        .map_err(|_| StatelessValidationError::SignerRecovery)?;
    let r = Secp256k1Fr::from_u64_arr(sig.r().as_limbs())
        .map_err(|_| StatelessValidationError::SignerRecovery)?;
    let s = Secp256k1Fr::from_u64_arr(sig.s().as_limbs())
        .map_err(|_| StatelessValidationError::SignerRecovery)?;

    jolt_inlines_secp256k1::ecdsa_verify(z, r, s, q)
        .map_err(|_| StatelessValidationError::SignerRecovery)?;

    let digest = keccak256(&vk[1..]);
    Ok(Address::from_slice(&digest[12..]))
}

#[cfg(all(test, not(feature = "secp-inline")))]
mod tests;
