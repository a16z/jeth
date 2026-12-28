use ark_bls12_381::{G1Affine, G2Affine};
use ark_ec::AffineRepr;
use ark_ff::{AdditiveGroup, Field, Zero};
use revm_precompile::{
    bls12_381::{G1Point, G2Point},
    PrecompileHalt,
};

use super::codec::{encode_g1, encode_g2, read_g1_no_subgroup, read_g2_no_subgroup};

/// Direct affine chord addition in G1 (1 `Fq` inverse, 2 muls, 1-2 squares).
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 48-byte by-value Fq copies across RV64 field asm calls"
)]
fn add_g1_affine(p1: G1Affine, p2: G1Affine) -> G1Affine {
    if p1.infinity {
        return p2;
    }
    if p2.infinity {
        return p1;
    }
    let lambda = if p1.x == p2.x {
        if p1.y != p2.y || p1.y.is_zero() {
            return G1Affine::zero();
        }
        let x2 = p1.x.square();
        let mut num = x2.double();
        num += &x2;
        let den = p1.y.double();
        let Some(inv) = den.inverse() else {
            return G1Affine::zero();
        };
        num *= &inv;
        num
    } else {
        let dx = &p2.x - &p1.x;
        let Some(inv) = dx.inverse() else {
            return G1Affine::zero();
        };
        let mut dy = &p2.y - &p1.y;
        dy *= &inv;
        dy
    };
    let mut x3 = lambda.square();
    x3 -= &p1.x;
    x3 -= &p2.x;
    let mut y3 = &p1.x - &x3;
    y3 *= &lambda;
    y3 -= &p1.y;
    G1Affine::new_unchecked(x3, y3)
}

/// Direct affine chord addition in G2 (1 `Fq2` inverse, 2 muls, 1-2 squares).
#[inline]
#[expect(
    clippy::op_ref,
    reason = "avoid 96-byte by-value Fq2 copies across RV64 field asm calls"
)]
fn add_g2_affine(p1: G2Affine, p2: G2Affine) -> G2Affine {
    if p1.infinity {
        return p2;
    }
    if p2.infinity {
        return p1;
    }
    let lambda = if p1.x == p2.x {
        if p1.y != p2.y || p1.y.is_zero() {
            return G2Affine::zero();
        }
        let x2 = p1.x.square();
        let mut num = x2.double();
        num += &x2;
        let den = p1.y.double();
        let Some(inv) = den.inverse() else {
            return G2Affine::zero();
        };
        num *= &inv;
        num
    } else {
        let dx = &p2.x - &p1.x;
        let Some(inv) = dx.inverse() else {
            return G2Affine::zero();
        };
        let mut dy = &p2.y - &p1.y;
        dy *= &inv;
        dy
    };
    let mut x3 = lambda.square();
    x3 -= &p1.x;
    x3 -= &p2.x;
    let mut y3 = &p1.x - &x3;
    y3 *= &lambda;
    y3 -= &p1.y;
    G2Affine::new_unchecked(x3, y3)
}

pub(crate) fn g1_add(a: G1Point, b: G1Point) -> Result<[u8; 96], PrecompileHalt> {
    let p1 = read_g1_no_subgroup(&a.0, &a.1)?;
    let p2 = read_g1_no_subgroup(&b.0, &b.1)?;
    Ok(encode_g1(&add_g1_affine(p1, p2)))
}

pub(crate) fn g2_add(a: G2Point, b: G2Point) -> Result<[u8; 192], PrecompileHalt> {
    let p1 = read_g2_no_subgroup(&a.0, &a.1, &a.2, &a.3)?;
    let p2 = read_g2_no_subgroup(&b.0, &b.1, &b.2, &b.3)?;
    Ok(encode_g2(&add_g2_affine(p1, p2)))
}
