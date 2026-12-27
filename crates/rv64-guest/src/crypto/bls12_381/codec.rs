use ark_bls12_381::{g1, g2, Fq, Fq2, Fr, G1Affine, G2Affine};
use ark_ec::{short_weierstrass::SWCurveConfig, AffineRepr};
use ark_ff::{AdditiveGroup, BigInt, Field, PrimeField, Zero};
use revm_precompile::PrecompileHalt;

use super::subgroup::{is_in_g1_subgroup, is_in_g2_subgroup};

const FR_MODULUS: [u64; 4] = Fr::MODULUS.0;

#[inline]
pub(crate) fn is_zero_48(bytes: &[u8; 48]) -> bool {
    let mut acc = 0u64;
    for chunk in bytes.as_chunks::<8>().0 {
        acc |= u64::from_ne_bytes(*chunk);
    }
    acc == 0
}

#[inline]
pub(crate) fn read_fq(bytes: &[u8; 48]) -> Result<Fq, PrecompileHalt> {
    let chunks = bytes.as_chunks::<8>().0;
    let limbs = core::array::from_fn(|i| u64::from_be_bytes(chunks[5 - i]));
    if (limbs[0] | limbs[1] | limbs[2] | limbs[3] | limbs[4] | limbs[5]) == 0 {
        return Ok(Fq::ZERO);
    }
    Fq::from_bigint(BigInt(limbs)).ok_or(PrecompileHalt::NonCanonicalFp)
}

#[inline]
pub(crate) fn encode_fq_into(x: &Fq, out: &mut [u8]) {
    if x.is_zero() {
        out[..48].fill(0);
        return;
    }
    let limbs = x.into_bigint().0;
    for i in 0..6 {
        out[8 * i..8 * i + 8].copy_from_slice(&limbs[5 - i].to_be_bytes());
    }
}

#[cfg(test)]
#[inline]
pub(crate) fn encode_fq(x: &Fq) -> [u8; 48] {
    let mut out = [0u8; 48];
    encode_fq_into(x, &mut out);
    out
}

#[inline]
pub(crate) fn read_fq2(c0: &[u8; 48], c1: &[u8; 48]) -> Result<Fq2, PrecompileHalt> {
    Ok(Fq2::new(read_fq(c0)?, read_fq(c1)?))
}

#[inline]
pub(crate) fn read_g1_no_subgroup(x: &[u8; 48], y: &[u8; 48]) -> Result<G1Affine, PrecompileHalt> {
    let px = read_fq(x)?;
    let py = read_fq(y)?;
    if px.is_zero() && py.is_zero() {
        return Ok(G1Affine::zero());
    }
    if py.square() != px.square() * px + g1::Config::COEFF_B {
        return Err(PrecompileHalt::Bls12381G1NotOnCurve);
    }
    Ok(G1Affine::new_unchecked(px, py))
}

#[inline]
pub(crate) fn read_g1(x: &[u8; 48], y: &[u8; 48]) -> Result<G1Affine, PrecompileHalt> {
    let point = read_g1_no_subgroup(x, y)?;
    if !point.infinity && !is_in_g1_subgroup(&point) {
        return Err(PrecompileHalt::Bls12381G1NotInSubgroup);
    }
    Ok(point)
}

#[inline]
pub(crate) fn read_g2_no_subgroup(
    x0: &[u8; 48],
    x1: &[u8; 48],
    y0: &[u8; 48],
    y1: &[u8; 48],
) -> Result<G2Affine, PrecompileHalt> {
    let x = read_fq2(x0, x1)?;
    let y = read_fq2(y0, y1)?;
    if x.is_zero() && y.is_zero() {
        return Ok(G2Affine::zero());
    }
    if y.square() != x.square() * x + g2::Config::COEFF_B {
        return Err(PrecompileHalt::Bls12381G2NotOnCurve);
    }
    Ok(G2Affine::new_unchecked(x, y))
}

#[inline]
pub(crate) fn read_g2(
    x0: &[u8; 48],
    x1: &[u8; 48],
    y0: &[u8; 48],
    y1: &[u8; 48],
) -> Result<G2Affine, PrecompileHalt> {
    let point = read_g2_no_subgroup(x0, x1, y0, y1)?;
    if !point.infinity && !is_in_g2_subgroup(&point) {
        return Err(PrecompileHalt::Bls12381G2NotInSubgroup);
    }
    Ok(point)
}

#[inline]
pub(crate) fn encode_g1(p: &G1Affine) -> [u8; 96] {
    let mut out = [0u8; 96];
    if !p.infinity {
        encode_fq_into(&p.x, &mut out[..48]);
        encode_fq_into(&p.y, &mut out[48..96]);
    }
    out
}

#[inline]
pub(crate) fn encode_g2(p: &G2Affine) -> [u8; 192] {
    let mut out = [0u8; 192];
    if !p.infinity {
        encode_fq_into(&p.x.c0, &mut out[..48]);
        encode_fq_into(&p.x.c1, &mut out[48..96]);
        encode_fq_into(&p.y.c0, &mut out[96..144]);
        encode_fq_into(&p.y.c1, &mut out[144..192]);
    }
    out
}

/// Parses a 32-byte big-endian unsigned integer and reduces it modulo `r`
/// (EIP-2537 allows scalars `>= r`). Since `2r < 2^256 < 3r`, at most two
/// subtractions of `r` are needed.
#[inline]
pub(crate) fn read_scalar_mod_r(bytes: &[u8; 32]) -> [u64; 4] {
    let chunks = bytes.as_chunks::<8>().0;
    let mut k = core::array::from_fn(|i| u64::from_be_bytes(chunks[3 - i]));
    for _ in 0..2 {
        if ge_u256(&k, &FR_MODULUS) {
            sub_u256_in_place(&mut k, &FR_MODULUS);
        } else {
            break;
        }
    }
    k
}

#[inline]
fn ge_u256(a: &[u64; 4], b: &[u64; 4]) -> bool {
    let mut i = 4;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

#[inline]
fn sub_u256_in_place(a: &mut [u64; 4], b: &[u64; 4]) {
    let mut borrow = 0u64;
    for i in 0..4 {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        a[i] = d2;
        borrow = u64::from(b1) + u64::from(b2);
    }
}
