//! The guest's REVM and Alloy crypto provider. Every build checks KZG point
//! evaluation in [`kzg`]. With the `xbigint` feature, secp256k1, P-256 and
//! BN254 run on the Xbigint instructions; otherwise secp256k1 runs on
//! libsecp256k1 and the rest on REVM's defaults.

#[cfg(target_arch = "riscv64")]
use alloc::sync::Arc;
#[cfg(target_arch = "riscv64")]
use alloy_consensus::crypto::install_default_provider;
use alloy_consensus::crypto::{CryptoProvider, RecoveryError};
use alloy_primitives::{keccak256, Address, B256};
#[cfg(target_arch = "riscv64")]
use revm_precompile::install_crypto;
use revm_precompile::{Crypto, PrecompileHalt};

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

#[cfg(test)]
mod tests;
