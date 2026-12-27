//! Check the final-exponentiation identity with a locally verified root witness.
//!
//! Write M = p^4 - p^2 + 1 and k = M/r. For nonzero Miller output f, its easy
//! exponentiation g = f^((p^6 - 1)(p^2 + 1)) belongs to the order-M subgroup H.
//! The pairing is one iff g^k = 1. For BLS12-381, lambda = p - x satisfies
//! gcd(lambda, M) = r, so the image of w -> w^lambda on H is exactly the
//! order-k subgroup. Thus g^k = 1 iff some w in H satisfies w^lambda = g.
//!
//! Check membership before using cyclotomic formulas. With h = f^(p^2 + 1),
//! check w^lambda * h = h^(p^6), avoiding an inverse in the guest. The native
//! advice pass finds w with an exponent inverse modulo k. The interpreted
//! compute-advice pass omits this costly generation and selects the original
//! final exponentiation instead. If no witness is supplied, advice cannot
//! assert a negative result. Point and scalar validation remain in `verify`.
use crate::advice::advice_u64;
use crate::advice::kzg_witnesses::check_witness;
#[cfg(not(target_arch = "riscv64"))]
use crate::advice::kzg_witnesses::{compute_root as witness, to_limbs as limbs};
#[cfg(test)]
use crate::advice::kzg_witnesses::{ABS_X, ROOT_EXP};
use ark_bls12_381::{Bls12_381, Fq, Fq12};
use ark_ec::pairing::{MillerLoopOutput, Pairing};
#[cfg(test)]
use ark_ff::Zero;
use ark_ff::{BigInt, Field, One, PrimeField};

/// Advice that fails a check aborts the guest: returning `false` instead would let the
/// prover turn a valid proof into a failed precompile call.
fn check_supplied(f: &Fq12, available: u64, read_limbs: impl FnOnce() -> [[u64; 6]; 12]) -> bool {
    assert!(available <= 1, "pairing witness flag");
    if available == 0 {
        return Bls12_381::final_exponentiation(MillerLoopOutput(*f))
            .is_some_and(|value| value.0.is_one());
    }
    let mut canonical = true;
    let coefficients = read_limbs().map(|words| {
        let coefficient = Fq::from_bigint(BigInt(words));
        canonical &= coefficient.is_some();
        coefficient.unwrap_or_default()
    });
    assert!(canonical, "canonical pairing witness coefficient");
    let w = Fq12::from_base_prime_field_elems(coefficients);
    assert!(
        w.is_some_and(|w| check_witness(f, &w)),
        "invalid pairing residue witness"
    );
    true
}

pub(super) fn check(f: &Fq12) -> bool {
    #[cfg(not(target_arch = "riscv64"))]
    let supplied = witness(f).as_ref().map(limbs);
    #[cfg(all(target_arch = "riscv64", feature = "compute_advice"))]
    let supplied: Option<[[u64; 6]; 12]> = None;
    let available = advice_u64!(u64::from(supplied.is_some()));
    check_supplied(f, available, || {
        #[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
        let supplied = supplied.unwrap_or_default();
        core::array::from_fn(|_i| core::array::from_fn(|_j| advice_u64!(supplied[_i][_j])))
    })
}

#[cfg(test)]
#[path = "residue_tests.rs"]
mod tests;
