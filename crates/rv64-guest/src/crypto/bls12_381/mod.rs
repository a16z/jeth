//! Software BLS12-381 precompiles (EIP-2537, addresses `0x0b`..=`0x11`).
//!
//! Field inversions, square roots, SWU square-root ratios, Jacobian-to-affine
//! normalizations, G1 subgroup membership, and pairing residues route through
//! `hints` (verified against `FLAG_BLS_HINTS` on `riscv64`).

mod add;
pub(crate) mod codec;
pub(crate) mod hints;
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
