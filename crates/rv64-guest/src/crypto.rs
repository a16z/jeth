//! The guest's REVM and Alloy crypto provider. Every build checks KZG point
//! evaluation in [`kzg`] and runs the EIP-2537 BLS12-381 precompiles in
//! [`bls12_381`]. With the `xbigint` feature, secp256k1, P-256 and BN254 run
//! on the Xbigint instructions; otherwise secp256k1 runs on libsecp256k1 and
//! the rest on REVM's defaults.

#[cfg(target_arch = "riscv64")]
use alloc::sync::Arc;
#[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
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
        let key = secp256k1::recover(compact, msg, *recid).ok_or_else(RecoveryError::new)?;
        Ok(Address::from_word(hash_key(&key)))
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
        let key = secp256k1::recover(signature, msg, recid)
            .ok_or(PrecompileHalt::Secp256k1RecoverFailed)?;
        let mut hash = hash_key(&key);
        hash[..12].fill(0);
        Ok(hash.0)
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
}

fn hash_key(key: &[u8; 65]) -> B256 {
    keccak256(&key[1..])
}

// The vendored EIP-7702 hook expects the same padded address as ECRECOVER.
#[cfg(target_arch = "riscv64")]
#[no_mangle]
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

#[cfg(all(any(target_arch = "riscv64", test), feature = "xbigint"))]
fn verify_tx_batch(items: &[TxSignature]) -> bool {
    let mut batch = Vec::with_capacity(items.len());
    for item in items {
        if item.key[0] != 0x04 {
            return false;
        }
        let Ok(x): Result<&[u8; 32], _> = item.key[1..33].try_into() else {
            return false;
        };
        let Ok(y): Result<&[u8; 32], _> = item.key[33..65].try_into() else {
            return false;
        };
        batch.push(secp256k1_xbigint::BatchItem {
            z: secp256k1_xbigint::U256::from_be_bytes(&item.msg),
            r: secp256k1_xbigint::U256(item.r),
            s: secp256k1_xbigint::U256(item.s),
            v: item.recid,
            key: [
                secp256k1_xbigint::U256::from_be_bytes(x),
                secp256k1_xbigint::U256::from_be_bytes(y),
            ],
        });
    }
    secp256k1_xbigint::verify_batch(&mut secp256k1_xbigint::Native::default(), &batch, |bytes| {
        keccak256(bytes).0
    })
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

#[cfg(target_arch = "riscv64")]
#[no_mangle]
unsafe extern "C" fn jeth_verify_tx_batch(items: *const TxSignature, len: usize) -> u8 {
    if len == 0 {
        return 1;
    }
    // SAFETY: `jeth-core::recover_block` passes a live `Vec<TxSignature>` buffer of length `len`.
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

    #[test]
    fn tx_batch_accepts_valid_and_repeated_senders() {
        assert!(verify_tx_batch(&[]));
        let a = sign_item(7, [0x11; 32]);
        let b = sign_item(7, [0x22; 32]);
        let c = sign_item(13, [0x33; 32]);
        assert!(verify_tx_batch(&[a]));
        assert!(verify_tx_batch(&[a, b, c]));
        let mut large = vec![a, b, c];
        for i in 0..8u8 {
            large.push(sign_item(20 + i, [0x40 + i; 32]));
        }
        assert!(verify_tx_batch(&large));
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
            assert!(!verify_tx_batch(&[bad]), "single: {label}");
            let mut batch = vec![valid0, bad];
            batch.extend_from_slice(&filler);
            assert!(!verify_tx_batch(&batch), "batch: {label}");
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

        // R = G, s = 1, z = 1 => s·R − z·G = ∞.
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
        assert!(!verify_tx_batch(&[plus, minus]));
    }
}
