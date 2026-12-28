//! The guest's REVM and Alloy crypto provider. Every build checks KZG point
//! evaluation in [`kzg`], runs the EIP-2537 BLS12-381 precompiles in
//! [`bls12_381`], runs BLAKE2F in [`blake2f`], and runs MODEXP in
//! [`jeth_core::modexp`]. With the `xbigint` feature, secp256k1, P-256 and
//! BN254 run on the Xbigint instructions; otherwise secp256k1 runs on
//! libsecp256k1 and the rest on REVM's defaults.

#[cfg(target_arch = "riscv64")]
use alloc::sync::Arc;
#[cfg(target_arch = "riscv64")]
use alloc::vec::Vec;
#[cfg(target_arch = "riscv64")]
use alloy_consensus::crypto::install_default_provider;
use alloy_consensus::crypto::{CryptoProvider, RecoveryError};
use alloy_primitives::{keccak256, Address, B256};
#[cfg(target_arch = "riscv64")]
use revm_precompile::install_crypto;
use revm_precompile::{
    bls12_381::{G1Point, G1PointScalar, G2Point, G2PointScalar},
    Crypto, PrecompileHalt,
};

mod blake2f;
mod bls12_381;
#[cfg(feature = "xbigint")]
mod bn254;
mod kzg;
#[cfg(feature = "xbigint")]
mod p256;
mod secp256k1;

#[derive(Debug)]
pub(crate) struct GuestCrypto;

#[cfg(target_arch = "riscv64")]
pub(crate) fn install() {
    install_default_provider(Arc::new(GuestCrypto)).expect("install Alloy crypto provider");
    assert!(install_crypto(GuestCrypto), "install REVM crypto provider");
}

impl CryptoProvider for GuestCrypto {
    fn recover_signer_unchecked(
        &self,
        signature: &[u8; 65],
        msg: &[u8; 32],
    ) -> Result<Address, RecoveryError> {
        let (recid, compact) = signature.split_last().ok_or_else(RecoveryError::new)?;
        let compact: &[u8; 64] = compact.try_into().map_err(|_| RecoveryError::new())?;
        #[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
        {
            let padded =
                ecrecover_hinted(compact, *recid, msg).map_err(|_| RecoveryError::new())?;
            Ok(Address::from_slice(&padded[12..]))
        }
        #[cfg(not(all(target_arch = "riscv64", feature = "xbigint")))]
        {
            let key = secp256k1::recover(compact, msg, *recid).ok_or_else(RecoveryError::new)?;
            Ok(Address::from_word(hash_key(&key)))
        }
    }

    fn verify_and_compute_signer_unchecked(
        &self,
        key: &[u8; 65],
        signature: &[u8; 64],
        msg: &[u8; 32],
    ) -> Result<Address, RecoveryError> {
        if !secp256k1::verify(key, signature, msg) {
            return Err(RecoveryError::new());
        }
        Ok(Address::from_word(hash_key(key)))
    }
}

impl Crypto for GuestCrypto {
    fn secp256k1_ecrecover(
        &self,
        signature: &[u8; 64],
        recid: u8,
        msg: &[u8; 32],
    ) -> Result<[u8; 32], PrecompileHalt> {
        #[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
        {
            ecrecover_hinted(signature, recid, msg)
        }
        #[cfg(not(all(target_arch = "riscv64", feature = "xbigint")))]
        {
            #[cfg(all(test, feature = "xbigint"))]
            if USE_HINTED_ECRECOVER.get() {
                return ecrecover_hinted(signature, recid, msg);
            }
            let key = secp256k1::recover(signature, msg, recid)
                .ok_or(PrecompileHalt::Secp256k1RecoverFailed)?;
            let mut hash = hash_key(&key);
            hash[..12].fill(0);
            Ok(hash.0)
        }
    }

    fn blake2_compress(&self, rounds: u32, h: &mut [u64; 8], m: &[u64; 16], t: &[u64; 2], f: bool) {
        blake2f::compress(rounds, h, m, t, f);
    }

    #[cfg(feature = "xbigint")]
    fn secp256r1_verify_signature(&self, msg: &[u8; 32], sig: &[u8; 64], pk: &[u8; 64]) -> bool {
        p256::verify_signature(msg, sig, pk)
    }

    #[cfg(feature = "xbigint")]
    fn bn254_g1_add(&self, p1: &[u8], p2: &[u8]) -> Result<[u8; 64], PrecompileHalt> {
        bn254::g1::add(p1, p2)
    }

    #[cfg(feature = "xbigint")]
    fn bn254_g1_mul(&self, point: &[u8], scalar: &[u8]) -> Result<[u8; 64], PrecompileHalt> {
        bn254::g1::mul(point, scalar)
    }

    #[cfg(feature = "xbigint")]
    fn bn254_pairing_check(&self, pairs: &[(&[u8], &[u8])]) -> Result<bool, PrecompileHalt> {
        bn254::pairing::check(pairs)
    }

    fn verify_kzg_proof(
        &self,
        z: &[u8; 32],
        y: &[u8; 32],
        commitment: &[u8; 48],
        proof: &[u8; 48],
    ) -> Result<(), PrecompileHalt> {
        kzg::verify(z, y, commitment, proof)
    }

    fn bls12_381_g1_add(&self, a: G1Point, b: G1Point) -> Result<[u8; 96], PrecompileHalt> {
        bls12_381::g1_add(a, b)
    }

    fn bls12_381_g1_msm(
        &self,
        pairs: &mut dyn Iterator<Item = Result<G1PointScalar, PrecompileHalt>>,
    ) -> Result<[u8; 96], PrecompileHalt> {
        bls12_381::g1_msm(pairs)
    }

    fn bls12_381_g2_add(&self, a: G2Point, b: G2Point) -> Result<[u8; 192], PrecompileHalt> {
        bls12_381::g2_add(a, b)
    }

    fn bls12_381_g2_msm(
        &self,
        pairs: &mut dyn Iterator<Item = Result<G2PointScalar, PrecompileHalt>>,
    ) -> Result<[u8; 192], PrecompileHalt> {
        bls12_381::g2_msm(pairs)
    }

    fn bls12_381_pairing_check(
        &self,
        pairs: &[(G1Point, G2Point)],
    ) -> Result<bool, PrecompileHalt> {
        bls12_381::pairing_check(pairs)
    }

    fn bls12_381_fp_to_g1(&self, fp: &[u8; 48]) -> Result<[u8; 96], PrecompileHalt> {
        bls12_381::map_fp_to_g1(fp)
    }

    fn bls12_381_fp2_to_g2(&self, fp2: ([u8; 48], [u8; 48])) -> Result<[u8; 192], PrecompileHalt> {
        bls12_381::map_fp2_to_g2(fp2)
    }

    fn modexp(&self, base: &[u8], exp: &[u8], modulus: &[u8]) -> Result<Vec<u8>, PrecompileHalt> {
        Ok(jeth_core::modexp::modexp(base, exp, modulus))
    }
}

fn hash_key(key: &[u8; 65]) -> B256 {
    keccak256(&key[1..])
}

// The vendored EIP-7702 hook expects the same padded address as ECRECOVER.
#[cfg(any(target_arch = "riscv64", all(test, feature = "xbigint")))]
#[cfg_attr(target_arch = "riscv64", no_mangle)]
unsafe extern "C" fn jeth_ecrecover_prehash(
    sig: *const [u8; 64],
    recid: u8,
    msg: *const [u8; 32],
    out: *mut [u8; 32],
) -> u8 {
    // SAFETY: the only caller constructs separate, live arrays of these lengths.
    match GuestCrypto.secp256k1_ecrecover(unsafe { &*sig }, recid, unsafe { &*msg }) {
        Ok(address) => {
            // SAFETY: the caller supplies a writable 32-byte output array.
            unsafe { out.write(address) };
            1
        }
        Err(_) => 0,
    }
}

/// Layout mirrored by `crates/core/src/recover.rs` for `jeth_verify_tx_batch`.
#[cfg(any(target_arch = "riscv64", test))]
#[repr(C)]
#[derive(Clone, Copy)]
struct TxSignature {
    r: [u64; 4],
    s: [u64; 4],
    msg: [u8; 32],
    key: [u8; 65],
    recid: u8,
    _pad: [u8; 6],
}

#[cfg(any(target_arch = "riscv64", test))]
const _: () = assert!(
    core::mem::size_of::<TxSignature>() == 168 && core::mem::align_of::<TxSignature>() == 8
);

#[cfg(all(target_arch = "riscv64", target_os = "none", feature = "xbigint"))]
static mut SECP_BATCH: Vec<secp256k1_xbigint::VerifiedBatchItem> = Vec::new();

#[cfg(all(
    not(all(target_arch = "riscv64", target_os = "none")),
    test,
    feature = "xbigint"
))]
std::thread_local! {
    static SECP_BATCH: core::cell::RefCell<Vec<secp256k1_xbigint::VerifiedBatchItem>> =
        const { core::cell::RefCell::new(Vec::new()) };
}

#[cfg(all(not(target_arch = "riscv64"), test, feature = "xbigint"))]
std::thread_local! {
    static USE_HINTED_ECRECOVER: core::cell::Cell<bool> = const { core::cell::Cell::new(false) };
}

#[cfg(all(any(target_arch = "riscv64", test), feature = "xbigint"))]
fn with_secp_batch<T>(f: impl FnOnce(&mut Vec<secp256k1_xbigint::VerifiedBatchItem>) -> T) -> T {
    #[cfg(all(target_arch = "riscv64", target_os = "none"))]
    // SAFETY: the bare-metal guest has one hart, no interrupts, and no reentrant access.
    unsafe {
        f(&mut *core::ptr::addr_of_mut!(SECP_BATCH))
    }
    #[cfg(not(all(target_arch = "riscv64", target_os = "none")))]
    {
        SECP_BATCH.with_borrow_mut(f)
    }
}

/// Provisional recovery using one `EcrecoverHint`. Missing hints, bad
/// `NonResidue` witnesses, and non-canonical or off-curve coordinates panic
/// immediately; false `Infinity` claims and wrong on-curve keys fail only when
/// [`finish_secp_batch`] finalizes the batch, so callers must finalize before
/// trusting any result.
#[cfg(all(any(target_arch = "riscv64", test), feature = "xbigint"))]
fn ecrecover_hinted(
    signature: &[u8; 64],
    recid: u8,
    msg: &[u8; 32],
) -> Result<[u8; 32], PrecompileHalt> {
    let Ok(r_bytes): Result<&[u8; 32], _> = signature[..32].try_into() else {
        return Err(PrecompileHalt::Secp256k1RecoverFailed);
    };
    let Ok(s_bytes): Result<&[u8; 32], _> = signature[32..].try_into() else {
        return Err(PrecompileHalt::Secp256k1RecoverFailed);
    };
    let r = secp256k1_xbigint::U256::from_be_bytes(r_bytes);
    let s = secp256k1_xbigint::U256::from_be_bytes(s_bytes);
    let Some(x) = secp256k1_xbigint::check_recovery_range(&r, &s, recid) else {
        return Err(PrecompileHalt::Secp256k1RecoverFailed);
    };

    let hint = jeth_core::container::secp_hints::next_ecrecover()
        .expect("missing secp256k1 ecrecover hint");
    let mut backend = secp256k1_xbigint::Native::default();
    match hint {
        jeth_core::container::secp_hints::EcrecoverHint::NonResidue(root_y) => {
            let root_y = secp256k1_xbigint::U256(root_y);
            assert!(
                secp256k1_xbigint::check_non_residue(&mut backend, &x, &root_y),
                "invalid secp256k1 non-residue hint"
            );
            Err(PrecompileHalt::Secp256k1RecoverFailed)
        }
        jeth_core::container::secp_hints::EcrecoverHint::Infinity(r_y) => {
            let item = secp256k1_xbigint::BatchItem {
                z: secp256k1_xbigint::U256::from_be_bytes(msg),
                r,
                s,
                v: recid,
                r_y: secp256k1_xbigint::U256(r_y),
                key: None,
            };
            let verified = secp256k1_xbigint::VerifiedBatchItem::new(&mut backend, &item)
                .expect("invalid secp256k1 infinity hint");
            with_secp_batch(|batch| batch.push(verified));
            Err(PrecompileHalt::Secp256k1RecoverFailed)
        }
        jeth_core::container::secp_hints::EcrecoverHint::Valid { r_y, q_x, q_y } => {
            let q_x = secp256k1_xbigint::U256(q_x);
            let q_y = secp256k1_xbigint::U256(q_y);
            let item = secp256k1_xbigint::BatchItem {
                z: secp256k1_xbigint::U256::from_be_bytes(msg),
                r,
                s,
                v: recid,
                r_y: secp256k1_xbigint::U256(r_y),
                key: Some([q_x, q_y]),
            };
            let verified = secp256k1_xbigint::VerifiedBatchItem::new(&mut backend, &item)
                .expect("invalid secp256k1 valid hint");
            with_secp_batch(|batch| batch.push(verified));
            let mut pubkey = [0u8; 64];
            pubkey[..32].copy_from_slice(&q_x.to_be_bytes());
            pubkey[32..].copy_from_slice(&q_y.to_be_bytes());
            let mut hash = keccak256(&pubkey);
            hash[..12].fill(0);
            Ok(hash.0)
        }
    }
}

#[cfg(all(any(target_arch = "riscv64", test), feature = "xbigint"))]
fn verify_tx_batch(items: &[TxSignature]) -> bool {
    let Some(r_ys) = jeth_core::container::secp_hints::take_tx_r_y(items.len()) else {
        return false;
    };
    let mut backend = secp256k1_xbigint::Native::default();
    let mut checked = Vec::with_capacity(items.len());
    for (item, r_y) in items.iter().zip(r_ys) {
        if item.key[0] != 0x04 {
            return false;
        }
        let Ok(x): Result<&[u8; 32], _> = item.key[1..33].try_into() else {
            return false;
        };
        let Ok(y): Result<&[u8; 32], _> = item.key[33..65].try_into() else {
            return false;
        };
        let batch_item = secp256k1_xbigint::BatchItem {
            z: secp256k1_xbigint::U256::from_be_bytes(&item.msg),
            r: secp256k1_xbigint::U256(item.r),
            s: secp256k1_xbigint::U256(item.s),
            v: item.recid,
            r_y: secp256k1_xbigint::U256(r_y),
            // Transaction signatures never permit key = None (infinity).
            key: Some([
                secp256k1_xbigint::U256::from_be_bytes(x),
                secp256k1_xbigint::U256::from_be_bytes(y),
            ]),
        };
        let Some(verified) = secp256k1_xbigint::VerifiedBatchItem::new(&mut backend, &batch_item)
        else {
            return false;
        };
        checked.push(verified);
    }
    with_secp_batch(|batch| batch.extend(checked));
    true
}

#[cfg(all(any(target_arch = "riscv64", test), not(feature = "xbigint")))]
fn verify_tx_batch(items: &[TxSignature]) -> bool {
    for item in items {
        if item.key[0] != 0x04 {
            return false;
        }
        let mut compact = [0u8; 64];
        for (i, limb) in item.r.iter().enumerate() {
            compact[24 - 8 * i..32 - 8 * i].copy_from_slice(&limb.to_be_bytes());
        }
        for (i, limb) in item.s.iter().enumerate() {
            compact[56 - 8 * i..64 - 8 * i].copy_from_slice(&limb.to_be_bytes());
        }
        let Some(recovered) = secp256k1::recover(&compact, &item.msg, item.recid) else {
            return false;
        };
        if recovered != item.key {
            return false;
        }
    }
    true
}

/// Asserts that all queued secp256k1 hints were consumed and verifies the
/// unified block-wide batch (transactions, EIP-7702 authorizations, and `0x01`
/// precompile calls) before the guest writes `OUTPUT_START` or `jolt.success`.
#[cfg(all(any(target_arch = "riscv64", test), feature = "xbigint"))]
pub(crate) fn finish_secp_batch() {
    let batch = with_secp_batch(core::mem::take);
    assert!(
        jeth_core::container::secp_hints::is_exhausted(),
        "unconsumed secp256k1 hints remain"
    );
    assert!(
        secp256k1_xbigint::verify_checked_batch(
            &mut secp256k1_xbigint::Native::default(),
            &batch,
            |bytes| keccak256(bytes).0,
        ),
        "secp256k1 batch verification failed"
    );
}

#[cfg(all(target_arch = "riscv64", not(feature = "xbigint")))]
pub(crate) fn finish_secp_batch() {}

#[cfg(target_arch = "riscv64")]
#[no_mangle]
unsafe extern "C" fn jeth_verify_tx_batch(items: *const TxSignature, len: usize) -> u8 {
    // SAFETY: `jeth-core::recover_block` passes a live `Vec<TxSignature>` buffer of length `len`
    // (or a non-null dangling pointer when `len == 0`).
    let slice = unsafe { core::slice::from_raw_parts(items, len) };
    u8::from(verify_tx_batch(slice))
}

#[cfg(test)]
mod tests;

#[cfg(test)]
mod batch_tests {
    use super::{verify_tx_batch, TxSignature};
    use alloy_primitives::U256;
    use k256::ecdsa::{RecoveryId, SigningKey, VerifyingKey};
    use k256::elliptic_curve::PrimeField;

    fn be_to_limbs(bytes: [u8; 32]) -> [u64; 4] {
        *U256::from_be_bytes(bytes).as_limbs()
    }

    fn sign_item(seed: u8, msg: [u8; 32]) -> TxSignature {
        let mut secret = [0u8; 32];
        secret[31] = seed;
        let signer = SigningKey::from_slice(&secret).unwrap();
        let key: [u8; 65] = signer
            .verifying_key()
            .to_encoded_point(false)
            .as_bytes()
            .try_into()
            .unwrap();
        let (sig, id) = signer.sign_prehash_recoverable(&msg).unwrap();
        let (r, s) = sig.split_scalars();
        TxSignature {
            r: be_to_limbs(r.to_repr().into()),
            s: be_to_limbs(s.to_repr().into()),
            msg,
            key,
            recid: id.to_byte(),
            _pad: [0; 6],
        }
    }

    #[cfg(feature = "xbigint")]
    fn reset_secp_state(hints: jeth_core::container::secp_hints::SecpHints) {
        super::with_secp_batch(Vec::clear);
        jeth_core::container::secp_hints::load(hints);
    }

    #[cfg(feature = "xbigint")]
    fn run_tx_batch(items: &[TxSignature]) -> bool {
        use jeth_core::container::secp_hints::{compute_nonce_y, SecpHints};

        let tx_r_y: Vec<[u64; 4]> = items
            .iter()
            .map(|item| compute_nonce_y(U256::from_limbs(item.r), item.recid).unwrap_or([0; 4]))
            .collect();
        reset_secp_state(SecpHints {
            tx_r_y,
            ecrecover: Vec::new(),
        });
        if !verify_tx_batch(items) {
            super::with_secp_batch(Vec::clear);
            return false;
        }
        std::panic::catch_unwind(super::finish_secp_batch).is_ok()
    }

    #[cfg(not(feature = "xbigint"))]
    fn run_tx_batch(items: &[TxSignature]) -> bool {
        verify_tx_batch(items)
    }

    #[test]
    fn tx_batch_accepts_valid_and_repeated_senders() {
        assert!(run_tx_batch(&[]));
        let a = sign_item(7, [0x11; 32]);
        let b = sign_item(7, [0x22; 32]);
        let c = sign_item(13, [0x33; 32]);
        assert!(run_tx_batch(&[a]));
        assert!(run_tx_batch(&[a, b, c]));
        let mut large = vec![a, b, c];
        for i in 0..8u8 {
            large.push(sign_item(20 + i, [0x40 + i; 32]));
        }
        assert!(run_tx_batch(&large));
    }

    #[test]
    fn tx_batch_rejects_all_invalid_classes() {
        const ORDER: [u64; 4] = [
            0xbfd2_5e8c_d036_4141,
            0xbaae_dce6_af48_a03b,
            0xffff_ffff_ffff_fffe,
            0xffff_ffff_ffff_ffff,
        ];
        const G_X: [u64; 4] = [
            0x59f2_815b_16f8_1798,
            0x029b_fcdb_2dce_28d9,
            0x55a0_6295_ce87_0b07,
            0x79be_667e_f9dc_bbac,
        ];

        let valid0 = sign_item(5, [0x42; 32]);
        let filler: Vec<TxSignature> = (0..9u8)
            .map(|i| sign_item(10 + i, [0x90 + i; 32]))
            .collect();

        let assert_rejected = |bad: TxSignature, label: &str| {
            assert!(!run_tx_batch(&[bad]), "single: {label}");
            let mut batch = vec![valid0, bad];
            batch.extend_from_slice(&filler);
            assert!(!run_tx_batch(&batch), "batch: {label}");
        };

        let mut wrong_recid = valid0;
        wrong_recid.recid ^= 1;
        assert_rejected(wrong_recid, "wrong recid");

        let mut compact = [0u8; 64];
        compact[..32].copy_from_slice(&U256::from_limbs(valid0.r).to_be_bytes::<32>());
        compact[32..].copy_from_slice(&U256::from_limbs(valid0.s).to_be_bytes::<32>());
        let k256_sig = k256::ecdsa::Signature::from_slice(&compact).unwrap();
        let alt_key: [u8; 65] = VerifyingKey::recover_from_prehash(
            &valid0.msg,
            &k256_sig,
            RecoveryId::try_from(valid0.recid ^ 1).unwrap(),
        )
        .unwrap()
        .to_encoded_point(false)
        .as_bytes()
        .try_into()
        .unwrap();
        let mut alt = valid0;
        alt.key = alt_key;
        assert_rejected(alt, "compact-valid alternate key");

        let mut bad_recid = valid0;
        bad_recid.recid = 4;
        assert_rejected(bad_recid, "recid >= 4");
        for bad_scalar in [[0; 4], ORDER] {
            let mut bad_r = valid0;
            bad_r.r = bad_scalar;
            assert_rejected(bad_r, "r out of range");
            let mut bad_s = valid0;
            bad_s.s = bad_scalar;
            assert_rejected(bad_s, "s out of range");
        }

        // R = G, s = 1, z = 1 => s·R − z·G = ∞ (rejected for transaction signatures).
        let mut one_be = [0u8; 32];
        one_be[31] = 1;
        let inf = TxSignature {
            r: G_X,
            s: [1, 0, 0, 0],
            msg: one_be,
            key: valid0.key,
            recid: 0,
            _pad: [0; 6],
        };
        assert_rejected(inf, "point at infinity");

        let mut other_msg = valid0;
        other_msg.msg[0] ^= 0xff;
        assert_rejected(other_msg, "wrong message");

        let mut bad_tag = valid0;
        bad_tag.key[0] = 0x02;
        assert_rejected(bad_tag, "compressed tag");
        let mut off_curve = valid0;
        off_curve.key[64] ^= 1;
        assert_rejected(off_curve, "off-curve key");
    }

    #[test]
    fn tx_batch_rejects_cancelling_message_errors() {
        let valid = sign_item(5, [0x42; 32]);
        let mut plus = valid;
        plus.msg[31] += 1;
        let mut minus = valid;
        minus.msg[31] -= 1;
        assert!(!run_tx_batch(&[plus, minus]));
    }

    #[cfg(feature = "xbigint")]
    mod hinted_tests {
        use super::super::{
            ecrecover_hinted, finish_secp_batch, jeth_ecrecover_prehash, verify_tx_batch,
            GuestCrypto, TxSignature, USE_HINTED_ECRECOVER,
        };
        use super::{reset_secp_state, sign_item};
        use alloy_eip7702::{Authorization, SignedAuthorization};
        use alloy_primitives::{keccak256, Address, U256};
        use jeth_core::container::secp_hints::{
            compute_ecrecover_hint, compute_nonce_y, EcrecoverHint, SecpHints,
        };
        use k256::ecdsa::{RecoveryId, Signature as K256Sig, SigningKey, VerifyingKey};
        use k256::elliptic_curve::PrimeField;
        use revm_precompile::{Crypto, PrecompileHalt};

        const SECP_P: U256 = U256::from_limbs([
            0xffff_fffe_ffff_fc2f,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
            0xffff_ffff_ffff_ffff,
        ]);
        const SECP_N: U256 = U256::from_limbs([
            0xbfd2_5e8c_d036_4141,
            0xbaae_dce6_af48_a03b,
            0xffff_ffff_ffff_fffe,
            0xffff_ffff_ffff_ffff,
        ]);
        const G_X: U256 = U256::from_limbs([
            0x59f2_815b_16f8_1798,
            0x029b_fcdb_2dce_28d9,
            0x55a0_6295_ce87_0b07,
            0x79be_667e_f9dc_bbac,
        ]);
        const G_Y: U256 = U256::from_limbs([
            0x9c47_d08f_fb10_d4b8,
            0xfd17_b448_a685_5419,
            0x5da4_fbfc_0e11_08a8,
            0x483a_da77_26a3_c465,
        ]);

        fn compact_of(r: U256, s: U256) -> [u8; 64] {
            let mut out = [0u8; 64];
            out[..32].copy_from_slice(&r.to_be_bytes::<32>());
            out[32..].copy_from_slice(&s.to_be_bytes::<32>());
            out
        }

        fn padded_address(key: &[u8; 65]) -> [u8; 32] {
            let mut hash = keccak256(&key[1..]);
            hash[..12].fill(0);
            hash.0
        }

        fn tx_compact(tx: &TxSignature) -> [u8; 64] {
            compact_of(U256::from_limbs(tx.r), U256::from_limbs(tx.s))
        }

        fn k256_recover_padded(sig: &[u8; 64], mut v: u8, msg: &[u8; 32]) -> Option<[u8; 32]> {
            let mut k256_sig = K256Sig::from_slice(sig).ok()?;
            if let Some(norm) = k256_sig.normalize_s() {
                k256_sig = norm;
                v ^= 1;
            }
            let id = RecoveryId::try_from(v).ok()?;
            let vk = VerifyingKey::recover_from_prehash(msg, &k256_sig, id).ok()?;
            let key: [u8; 65] = vk.to_encoded_point(false).as_bytes().try_into().ok()?;
            Some(padded_address(&key))
        }

        #[test]
        fn tx_batch_rejects_bad_r_y_and_queue_mismatches() {
            let tx = sign_item(7, [0x21; 32]);
            let good_r_y = compute_nonce_y(U256::from_limbs(tx.r), tx.recid).unwrap();

            reset_secp_state(SecpHints::default());
            assert!(!verify_tx_batch(&[tx]));

            reset_secp_state(SecpHints {
                tx_r_y: vec![good_r_y],
                ecrecover: Vec::new(),
            });
            assert!(!verify_tx_batch(&[]));
            reset_secp_state(SecpHints {
                tx_r_y: vec![good_r_y, good_r_y],
                ecrecover: Vec::new(),
            });
            assert!(!verify_tx_batch(&[tx]));

            let negated = *(SECP_P - U256::from_limbs(good_r_y)).as_limbs();
            let mut off_curve = good_r_y;
            off_curve[0] ^= 2;
            let above_p = *(SECP_P + U256::from(1u64)).as_limbs();
            for bad_r_y in [negated, off_curve, *SECP_P.as_limbs(), above_p, [0; 4]] {
                reset_secp_state(SecpHints {
                    tx_r_y: vec![bad_r_y],
                    ecrecover: Vec::new(),
                });
                assert!(!verify_tx_batch(&[tx]), "bad tx r_y={bad_r_y:?}");
            }
        }

        #[test]
        fn ecrecover_hinted_rejects_all_wrong_hint_classes() {
            let tx = sign_item(9, [0x33; 32]);
            let sig = tx_compact(&tx);
            let good_hint = compute_ecrecover_hint(
                &tx.msg,
                U256::from_limbs(tx.r),
                U256::from_limbs(tx.s),
                tx.recid,
            )
            .unwrap();
            let EcrecoverHint::Valid { r_y, q_x, q_y } = good_hint else {
                panic!("expected Valid hint");
            };

            reset_secp_state(SecpHints::default());
            assert!(
                std::panic::catch_unwind(|| ecrecover_hinted(&sig, tx.recid, &tx.msg)).is_err()
            );

            let negated_r_y = *(SECP_P - U256::from_limbs(r_y)).as_limbs();
            let mut off_r_y = r_y;
            off_r_y[0] ^= 2;
            let above_p = *(SECP_P + U256::from(1u64)).as_limbs();
            for bad_r_y in [negated_r_y, off_r_y, *SECP_P.as_limbs(), above_p, [0; 4]] {
                for hint in [
                    EcrecoverHint::Valid {
                        r_y: bad_r_y,
                        q_x,
                        q_y,
                    },
                    EcrecoverHint::Infinity(bad_r_y),
                ] {
                    reset_secp_state(SecpHints {
                        tx_r_y: Vec::new(),
                        ecrecover: vec![hint],
                    });
                    assert!(
                        std::panic::catch_unwind(|| ecrecover_hinted(&sig, tx.recid, &tx.msg))
                            .is_err(),
                        "expected panic for {hint:?}"
                    );
                }
            }

            let nr_sig = compact_of(U256::from(5u64), U256::from(1u64));
            let EcrecoverHint::NonResidue(good_nr_root) =
                compute_ecrecover_hint(&[0; 32], U256::from(5u64), U256::from(1u64), 0).unwrap()
            else {
                panic!("expected NonResidue");
            };
            let mut wrong_nr_root = good_nr_root;
            wrong_nr_root[0] ^= 1;
            for (call_sig, call_recid, call_msg, hint) in [
                (sig, tx.recid, tx.msg, EcrecoverHint::NonResidue(r_y)),
                (
                    sig,
                    tx.recid,
                    tx.msg,
                    EcrecoverHint::NonResidue(good_nr_root),
                ),
                (nr_sig, 0, [0; 32], EcrecoverHint::NonResidue([0; 4])),
                (
                    nr_sig,
                    0,
                    [0; 32],
                    EcrecoverHint::NonResidue(*SECP_P.as_limbs()),
                ),
                (nr_sig, 0, [0; 32], EcrecoverHint::NonResidue(above_p)),
                (nr_sig, 0, [0; 32], EcrecoverHint::NonResidue(wrong_nr_root)),
            ] {
                reset_secp_state(SecpHints {
                    tx_r_y: Vec::new(),
                    ecrecover: vec![hint],
                });
                assert!(
                    std::panic::catch_unwind(|| ecrecover_hinted(&call_sig, call_recid, &call_msg))
                        .is_err(),
                    "expected NonResidue panic for {hint:?}"
                );
            }

            reset_secp_state(SecpHints {
                tx_r_y: Vec::new(),
                ecrecover: vec![EcrecoverHint::Infinity(r_y)],
            });
            assert_eq!(
                ecrecover_hinted(&sig, tx.recid, &tx.msg),
                Err(PrecompileHalt::Secp256k1RecoverFailed)
            );
            assert!(std::panic::catch_unwind(finish_secp_batch).is_err());

            let mut one_msg = [0u8; 32];
            one_msg[31] = 1;
            let inf_sig = compact_of(G_X, U256::from(1u64));
            let inf_recid = (G_Y.as_limbs()[0] & 1) as u8;
            reset_secp_state(SecpHints {
                tx_r_y: Vec::new(),
                ecrecover: vec![EcrecoverHint::Infinity(*G_Y.as_limbs())],
            });
            assert_eq!(
                ecrecover_hinted(&inf_sig, inf_recid, &one_msg),
                Err(PrecompileHalt::Secp256k1RecoverFailed)
            );
            finish_secp_batch();

            let inf_tx = TxSignature {
                r: *G_X.as_limbs(),
                s: [1, 0, 0, 0],
                msg: one_msg,
                key: tx.key,
                recid: inf_recid,
                _pad: [0; 6],
            };
            reset_secp_state(SecpHints {
                tx_r_y: vec![*G_Y.as_limbs()],
                ecrecover: Vec::new(),
            });
            assert!(verify_tx_batch(&[inf_tx]));
            assert!(std::panic::catch_unwind(finish_secp_batch).is_err());

            let mut off_q_y = q_y;
            off_q_y[0] ^= 1;
            for (bad_qx, bad_qy) in [
                (q_x, off_q_y),
                (*SECP_P.as_limbs(), q_y),
                (q_x, *SECP_P.as_limbs()),
                ([0; 4], [0; 4]),
            ] {
                reset_secp_state(SecpHints {
                    tx_r_y: Vec::new(),
                    ecrecover: vec![EcrecoverHint::Valid {
                        r_y,
                        q_x: bad_qx,
                        q_y: bad_qy,
                    }],
                });
                assert!(
                    std::panic::catch_unwind(|| ecrecover_hinted(&sig, tx.recid, &tx.msg)).is_err()
                );
            }

            let wrong_q_y = *(SECP_P - U256::from_limbs(q_y)).as_limbs();
            reset_secp_state(SecpHints {
                tx_r_y: Vec::new(),
                ecrecover: vec![EcrecoverHint::Valid {
                    r_y,
                    q_x,
                    q_y: wrong_q_y,
                }],
            });
            assert!(ecrecover_hinted(&sig, tx.recid, &tx.msg).is_ok());
            assert!(std::panic::catch_unwind(finish_secp_batch).is_err());

            reset_secp_state(SecpHints {
                tx_r_y: Vec::new(),
                ecrecover: vec![good_hint, good_hint],
            });
            assert_eq!(
                ecrecover_hinted(&sig, tx.recid, &tx.msg).unwrap(),
                padded_address(&tx.key)
            );
            assert!(std::panic::catch_unwind(finish_secp_batch).is_err());
        }

        struct HintedDispatchGuard(bool);

        impl HintedDispatchGuard {
            fn enable() -> Self {
                Self(USE_HINTED_ECRECOVER.replace(true))
            }
        }

        impl Drop for HintedDispatchGuard {
            fn drop(&mut self) {
                USE_HINTED_ECRECOVER.set(self.0);
            }
        }

        fn call_eip7702_hook(sig: &[u8; 64], recid: u8, msg: &[u8; 32]) -> Option<[u8; 32]> {
            let mut out = [0u8; 32];
            // SAFETY: `sig`, `msg`, and `out` are distinct live stack arrays of the exact sizes.
            let ok = unsafe { jeth_ecrecover_prehash(sig, recid, msg, &mut out) };
            (ok == 1).then_some(out)
        }

        #[test]
        fn unified_batch_exercises_eip7702_hook_forged_key_and_cancelling_errors() {
            let tx = sign_item(11, [0x55; 32]);
            let precompile = sign_item(17, [0x66; 32]);
            let alt_key = sign_item(29, [0x77; 32]);

            let auth = (0u64..)
                .map(|nonce| Authorization {
                    chain_id: U256::from(1u64),
                    address: Address::repeat_byte(0x42),
                    nonce,
                })
                .find(|candidate| (1..=254).contains(&candidate.signature_hash().0[31]))
                .unwrap();
            let auth_msg = auth.signature_hash().0;
            let auth_item = sign_item(13, auth_msg);
            let signed_auth = SignedAuthorization::new_unchecked(
                auth,
                auth_item.recid,
                U256::from_limbs(auth_item.r),
                U256::from_limbs(auth_item.s),
            );
            let auth_sig = compact_of(signed_auth.r(), signed_auth.s());
            let pc_sig = tx_compact(&precompile);

            let tx_r_y = compute_nonce_y(U256::from_limbs(tx.r), tx.recid).unwrap();
            let auth_hint = compute_ecrecover_hint(
                &auth_msg,
                signed_auth.r(),
                signed_auth.s(),
                signed_auth.y_parity(),
            )
            .unwrap();
            let pc_hint = compute_ecrecover_hint(
                &precompile.msg,
                U256::from_limbs(precompile.r),
                U256::from_limbs(precompile.s),
                precompile.recid,
            )
            .unwrap();

            let _guard = HintedDispatchGuard::enable();

            reset_secp_state(SecpHints {
                tx_r_y: vec![tx_r_y],
                ecrecover: vec![auth_hint, pc_hint],
            });
            assert!(verify_tx_batch(&[tx]));
            assert_eq!(
                call_eip7702_hook(&auth_sig, signed_auth.y_parity(), &auth_msg),
                Some(padded_address(&auth_item.key))
            );
            assert_eq!(
                GuestCrypto.secp256k1_ecrecover(&pc_sig, precompile.recid, &precompile.msg),
                Ok(padded_address(&precompile.key))
            );
            assert!(jeth_core::container::secp_hints::is_exhausted());
            finish_secp_batch();

            let EcrecoverHint::Valid { r_y: auth_r_y, .. } = auth_hint else {
                panic!("expected Valid authorization hint");
            };
            let forged_auth_hint = EcrecoverHint::Valid {
                r_y: auth_r_y,
                q_x: *U256::from_be_slice(&alt_key.key[1..33]).as_limbs(),
                q_y: *U256::from_be_slice(&alt_key.key[33..65]).as_limbs(),
            };
            reset_secp_state(SecpHints {
                tx_r_y: vec![tx_r_y],
                ecrecover: vec![forged_auth_hint, pc_hint],
            });
            assert!(verify_tx_batch(&[tx]));
            assert_eq!(
                call_eip7702_hook(&auth_sig, signed_auth.y_parity(), &auth_msg),
                Some(padded_address(&alt_key.key))
            );
            assert_eq!(
                GuestCrypto.secp256k1_ecrecover(&pc_sig, precompile.recid, &precompile.msg),
                Ok(padded_address(&precompile.key))
            );
            assert!(jeth_core::container::secp_hints::is_exhausted());
            assert!(std::panic::catch_unwind(finish_secp_batch).is_err());

            let mut tx_plus = auth_item;
            tx_plus.msg[31] += 1;
            let mut auth_minus_msg = auth_msg;
            auth_minus_msg[31] -= 1;

            reset_secp_state(SecpHints {
                tx_r_y: vec![auth_r_y],
                ecrecover: vec![auth_hint, pc_hint],
            });
            assert!(verify_tx_batch(&[tx_plus]));
            assert_eq!(
                call_eip7702_hook(&auth_sig, signed_auth.y_parity(), &auth_minus_msg),
                Some(padded_address(&auth_item.key))
            );
            assert_eq!(
                GuestCrypto.secp256k1_ecrecover(&pc_sig, precompile.recid, &precompile.msg),
                Ok(padded_address(&precompile.key))
            );
            assert!(jeth_core::container::secp_hints::is_exhausted());
            assert!(std::panic::catch_unwind(finish_secp_batch).is_err());
        }

        #[test]
        fn ecrecover_hinted_out_of_range_consumes_zero_hints_and_high_s_preserves_parity() {
            let tx = sign_item(19, [0x77; 32]);
            let r = U256::from_limbs(tx.r);
            let s = U256::from_limbs(tx.s);
            let high_s = SECP_N - s;
            let high_sig = compact_of(r, high_s);
            let high_hint = compute_ecrecover_hint(&tx.msg, r, high_s, tx.recid).unwrap();

            reset_secp_state(SecpHints {
                tx_r_y: Vec::new(),
                ecrecover: vec![high_hint],
            });

            for (bad_sig, bad_recid) in [
                (compact_of(U256::ZERO, s), 0),
                (compact_of(r, U256::ZERO), 0),
                (compact_of(SECP_N, s), 0),
                (compact_of(r, SECP_N), 0),
                (compact_of(r, s), 4),
                (compact_of(r, s), 255),
                (compact_of(SECP_P - SECP_N, s), 2),
                (compact_of(SECP_P - SECP_N, s), 3),
            ] {
                assert_eq!(
                    ecrecover_hinted(&bad_sig, bad_recid, &tx.msg),
                    Err(PrecompileHalt::Secp256k1RecoverFailed)
                );
            }

            let EcrecoverHint::Valid { r_y, .. } = high_hint else {
                panic!("expected Valid hint for high-s");
            };
            assert_eq!(r_y[0] & 1, u64::from(tx.recid & 1));
            let got = ecrecover_hinted(&high_sig, tx.recid, &tx.msg).unwrap();
            assert_eq!(
                got,
                k256_recover_padded(&high_sig, tx.recid, &tx.msg).unwrap()
            );
            finish_secp_batch();
        }

        #[test]
        fn hinted_batch_differential_against_k256_and_recover_sec1() {
            let mut rng = 0x243f_6a88_85a3_08d3_u64;
            let mut next_u64 = || {
                rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
                let mut z = rng;
                z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
                z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
                z ^ (z >> 31)
            };
            let mut next_bytes = || -> [u8; 32] {
                let mut out = [0u8; 32];
                for chunk in out.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&next_u64().to_be_bytes());
                }
                out
            };

            let txs = vec![
                sign_item(3, [0x01; 32]),
                sign_item(3, [0x02; 32]),
                sign_item(23, [0x03; 32]),
            ];
            let tx_r_y: Vec<[u64; 4]> = txs
                .iter()
                .map(|tx| compute_nonce_y(U256::from_limbs(tx.r), tx.recid).unwrap())
                .collect();

            let mut vectors: Vec<([u8; 64], u8, [u8; 32])> = Vec::new();
            for _ in 0..24 {
                let Ok(signer) = SigningKey::from_slice(&next_bytes()) else {
                    continue;
                };
                let msg = next_bytes();
                let (sig, id) = signer.sign_prehash_recoverable(&msg).unwrap();
                let (r_sc, s_sc) = sig.split_scalars();
                let r = U256::from_be_bytes::<32>(r_sc.to_repr().into());
                let s = U256::from_be_bytes::<32>(s_sc.to_repr().into());
                let v = id.to_byte();
                vectors.push((compact_of(r, s), v, msg));
                vectors.push((compact_of(r, SECP_N - s), v, msg));
            }
            let mut one_msg = [0u8; 32];
            one_msg[31] = 1;
            vectors.extend([
                (compact_of(U256::from(2u64), U256::from(2u64)), 2, [0; 32]),
                (
                    compact_of(U256::from(2u64), U256::from(2u64)),
                    3,
                    [0xff; 32],
                ),
                (compact_of(U256::from(5u64), U256::from(1u64)), 0, one_msg),
                (compact_of(U256::from(1u64), U256::from(1u64)), 2, one_msg),
                (
                    compact_of(G_X, U256::from(1u64)),
                    (G_Y.as_limbs()[0] & 1) as u8,
                    one_msg,
                ),
                (compact_of(U256::ZERO, U256::from(1u64)), 0, one_msg),
                (compact_of(SECP_N, U256::from(1u64)), 0, one_msg),
                (compact_of(SECP_P - SECP_N, U256::from(1u64)), 2, one_msg),
                (compact_of(G_X, U256::from(1u64)), 4, one_msg),
            ]);

            let ec_hints: Vec<EcrecoverHint> = vectors
                .iter()
                .filter_map(|(sig, v, msg)| {
                    let r = U256::from_be_slice(&sig[..32]);
                    let s = U256::from_be_slice(&sig[32..]);
                    compute_ecrecover_hint(msg, r, s, *v)
                })
                .collect();

            reset_secp_state(SecpHints {
                tx_r_y,
                ecrecover: ec_hints,
            });
            assert!(verify_tx_batch(&txs));

            let mut ref_backend = secp256k1_xbigint::Native::default();
            for (sig, v, msg) in &vectors {
                let got = ecrecover_hinted(sig, *v, msg).ok();
                let expected_sec1 = secp256k1_xbigint::recover_sec1(&mut ref_backend, sig, msg, *v)
                    .map(|key| padded_address(&key));
                assert_eq!(got, expected_sec1, "mismatch vs recover_sec1 for v={v}");

                let expected_k256 = k256_recover_padded(sig, *v, msg);
                assert_eq!(got, expected_k256, "mismatch vs k256 for v={v}");
            }

            finish_secp_batch();
        }
    }
}
