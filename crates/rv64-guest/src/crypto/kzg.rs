//! EIP-4844 point evaluation with both pairing arguments in G2 fixed.
//!
//! REVM checks `e(C − [y]G₁, −G₂) · e(π, [τ]G₂ − [z]G₂) = 1`, which costs a
//! G2 scalar multiplication and prepares two fresh G2 points per call. By
//! bilinearity the same equation is
//!
//! `e(C − [y]G₁ + [z]π, −G₂) · e(π, [τ]G₂) = 1`,
//!
//! whose G2 arguments are constants: their Miller-loop line coefficients are
//! prepared once per run, and the per-call work is two G1 GLV products, one
//! Miller loop and one final exponentiation. Parsing matches REVM's Arkworks
//! backend: compressed G1 points with subgroup checks, canonical `z` and `y`,
//! and every failure reported as `BlobVerifyKzgProofFailed`.

use ark_bls12_381::{g1, Bls12_381, Fr, G1Affine, G1Projective, G2Affine};
use ark_ec::{
    bls12::G2Prepared, pairing::Pairing, scalar_mul::glv::GLVConfig, AffineRepr, CurveGroup,
    PrimeGroup,
};
use ark_ff::{BigInt, One, PrimeField};
use ark_serialize::CanonicalDeserialize;
use revm_precompile::{
    bls12_381_const::TRUSTED_SETUP_TAU_G2_BYTES, primitives::OnceLock, PrecompileHalt,
};

type Prepared = G2Prepared<ark_bls12_381::Config>;

/// The prepared `−G₂` and `[τ]G₂`.
fn prepared() -> &'static [Prepared; 2] {
    static PREPARED: OnceLock<[Prepared; 2]> = OnceLock::new();
    PREPARED.get_or_init(|| {
        // The ceremony point is trusted, as in REVM.
        let tau = G2Affine::deserialize_compressed_unchecked(&TRUSTED_SETUP_TAU_G2_BYTES[..])
            .expect("trusted setup G2 point");
        [(-G2Affine::generator()).into(), tau.into()]
    })
}

pub(crate) fn verify(
    z: &[u8; 32],
    y: &[u8; 32],
    commitment: &[u8; 48],
    proof: &[u8; 48],
) -> Result<(), PrecompileHalt> {
    if verify_bool(z, y, commitment, proof) {
        Ok(())
    } else {
        Err(PrecompileHalt::BlobVerifyKzgProofFailed)
    }
}

fn verify_bool(z: &[u8; 32], y: &[u8; 32], commitment: &[u8; 48], proof: &[u8; 48]) -> bool {
    let Ok(commitment) = G1Affine::deserialize_compressed(&commitment[..]) else {
        return false;
    };
    let Ok(proof) = G1Affine::deserialize_compressed(&proof[..]) else {
        return false;
    };
    let (Some(z), Some(y)) = (canonical(z), canonical(y)) else {
        return false;
    };
    // Both points passed the subgroup check, which the GLV products need.
    let lhs = commitment.into_group() + g1::Config::glv_mul_affine(proof, z)
        - g1::Config::glv_mul_projective(G1Projective::generator(), y);
    let [neg_g2, tau_g2] = prepared();
    let f =
        Bls12_381::multi_miller_loop([lhs.into_affine(), proof], [neg_g2.clone(), tau_g2.clone()]);
    Bls12_381::final_exponentiation(f).is_some_and(|out| out.0.is_one())
}

/// A big-endian scalar below `r`. REVM reduces it and compares the round trip
/// with the input, which accepts exactly these values.
fn canonical(bytes: &[u8; 32]) -> Option<Fr> {
    let limbs = core::array::from_fn(|i| {
        let start = 24 - 8 * i;
        u64::from_be_bytes(bytes[start..start + 8].try_into().unwrap())
    });
    Fr::from_bigint(BigInt::new(limbs))
}

#[cfg(test)]
mod tests;
