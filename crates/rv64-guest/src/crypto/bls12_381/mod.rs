//! Software BLS12-381 precompiles (EIP-2537, addresses `0x0b`..=`0x11`).
//!
//! All `Fq`/`Fq2` inversions and square roots route through single `#[inline(never)]`
//! hooks (`ark_ff::bls12_381_sw::{fq_inv_mont, fq2_inv, fq_sqrt, fq2_sqrt}` and
//! `map::{fq_sqrt_ratio_swu, fq2_sqrt_ratio_swu}`).

mod add;
mod codec;
mod map;
pub(crate) mod msm;
pub(crate) mod pairing;
pub(crate) mod subgroup;

#[cfg(test)]
mod tests;

pub(crate) use add::{g1_add, g2_add};
pub(crate) use map::{map_fp2_to_g2, map_fp_to_g1};
pub(crate) use msm::{g1_msm, g2_msm};
pub(crate) use pairing::pairing_check;
