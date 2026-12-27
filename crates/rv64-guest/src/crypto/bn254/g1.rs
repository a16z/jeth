//! BN254 G1 addition and scalar multiplication (EIP-196) on Xbigint slot 4.
//!
//! Points stay affine because `INVMOD` costs one instruction, like `MULMOD`:
//! a doubling costs one inverse and five products, an addition one inverse and
//! three. Scalar multiplication splits the scalar with the GLV endomorphism
//! `λ·(x, y) = (β·x, y)` and runs one width-5 wNAF ladder over both halves.
//!
//! Parsing follows REVM's Arkworks backend exactly: each coordinate must be
//! below `q` (`Bn254FieldPointNotAMember`), `(0, 0)` is the point at infinity,
//! and any other point must satisfy `y² = x³ + 3` (`Bn254AffineGFailedToCreate`).
//! G1 has prime order `r`, so every curve point is in the subgroup and `y ≠ 0`
//! for every finite point. The first point is checked in full before the
//! second, and the scalar is taken mod `r`.

use super::fq::{
    add_q_out, invmod_out, lt, mulmod, mulmod_out, read_fq, read_words, sub4, sub_q_out,
    sub_q_rev_assign, write_words, BETA, Q_MINUS_1, R, THREE_HALVES, TWO, U256, ZERO,
};
use core::mem::MaybeUninit;
use revm_precompile::PrecompileHalt;

/// The curve constant `b` of `y² = x³ + b`.
static B: U256 = U256([3, 0, 0, 0]);

// A reduced basis `(a1, b1)`, `(a2, b2)` of the lattice `{(u, v) : u + v·λ ≡ 0
// mod r}`, with `a1·b2 − a2·b1 = r`, `b1 = −a2` and `|a1|, |b2| < 2^127`.
const A1: u128 = 0x6f4d_8248_eeb8_59fc_8211_bbeb_7d4f_1128;
const A2: u128 = 0x89d3_2568_94d2_13e3;
const MINUS_B1: u128 = A2;
const B2: u128 = 0x6f4d_8248_eeb8_59fd_0be4_e154_1221_250b;
/// `round(2^382·b2/r)`.
const G1: U256 = U256([
    0x058e_d210_f2d2_e698,
    0x4527_5503_f579_2573,
    0x94e6_3f40_c03f_d959,
    0x9333_bc05_29dc_f4b4,
]);
/// `round(2^382·(−b1)/r)`.
const G2: U256 = U256([
    0xa3e9_f4cb_4beb_ee99,
    0xdbae_71c5_1dce_9bbc,
    0xb647_48cb_b1f8_2cf5,
    0,
]);

/// wNAF window width. Digits are odd and below `2^(W−1)` in magnitude.
const W: usize = 5;
/// Odd multiples `1, 3, …, 2^(W−1) − 1` per table.
const TABLE: usize = 1 << (W - 2);
/// Digits of a GLV half below `2^126`, with room for the final carry.
const DIGITS: usize = 128;

/// A finite point with canonical coordinates (`y ≠ 0`). `None` stands for infinity.
#[derive(Clone, Copy)]
pub(super) struct Affine {
    pub(super) x: U256,
    pub(super) y: U256,
}

/// EIP-196 `ecAdd` on two 64-byte encodings.
pub(crate) fn add(p1: &[u8], p2: &[u8]) -> Result<[u8; 64], PrecompileHalt> {
    let p1 = read_point(p1)?;
    let p2 = read_point(p2)?;
    let sum = match (p1, p2) {
        (None, q) | (q, None) => q,
        (Some(mut p), Some(q)) => add_assign(&mut p, &q.x, &q.y).then_some(p),
    };
    Ok(encode(sum))
}

/// EIP-196 `ecMul` on a 64-byte encoding and a 32-byte big-endian scalar.
pub(crate) fn mul(point: &[u8], scalar: &[u8]) -> Result<[u8; 64], PrecompileHalt> {
    let point = read_point(point)?;
    let mut k = read_words(&scalar[..32]);
    while !lt(&k, &R) {
        k = sub4(&k, &R).0;
    }
    Ok(encode(point.and_then(|p| scalar_mul(&p, &k))))
}

/// `k·point` for `k < r`.
fn scalar_mul(point: &Affine, k: &U256) -> Option<Affine> {
    if k.is_zero() {
        return None;
    }
    let [k1, k2] = split(k);
    let table = odd_multiples(point);
    let lambda_x: [U256; TABLE] = core::array::from_fn(|i| mulmod(&BETA, &table[i].x));
    let mut d1 = [0i8; DIGITS];
    let mut d2 = [0i8; DIGITS];
    wnaf(k1, &mut d1);
    wnaf(k2, &mut d2);
    // Update the accumulator in place so LLVM avoids `Option<Affine>` `memcpy`s.
    let mut q = Affine { x: ZERO, y: ZERO };
    let mut finite = false;
    let mut neg_y = MaybeUninit::uninit();
    for i in (0..DIGITS).rev() {
        if finite {
            double(&mut q);
        }
        let digit1 = d1[i];
        if digit1 != 0 {
            let index = (digit1.unsigned_abs() >> 1) as usize;
            let x = &table[index].x;
            let y = if digit1 < 0 {
                mulmod_out(&table[index].y, &Q_MINUS_1, &mut neg_y)
            } else {
                &table[index].y
            };
            if finite {
                finite = add_assign(&mut q, x, y);
            } else {
                q = Affine { x: *x, y: *y };
                finite = true;
            }
        }
        let digit2 = d2[i];
        if digit2 != 0 {
            let index = (digit2.unsigned_abs() >> 1) as usize;
            let x = &lambda_x[index];
            let y = if digit2 < 0 {
                mulmod_out(&table[index].y, &Q_MINUS_1, &mut neg_y)
            } else {
                &table[index].y
            };
            if finite {
                finite = add_assign(&mut q, x, y);
            } else {
                q = Affine { x: *x, y: *y };
                finite = true;
            }
        }
    }
    finite.then_some(q)
}

/// `(2i + 1)·point` for `i < TABLE`. Prime order `r > 15` ensures every
/// multiple is finite and distinct from `±2·point`.
fn odd_multiples(point: &Affine) -> [Affine; TABLE] {
    let mut twice = *point;
    double(&mut twice);
    let mut table = [*point; TABLE];
    for i in 1..TABLE {
        table[i] = table[i - 1];
        add_assign(&mut table[i], &twice.x, &twice.y);
    }
    table
}

/// Replaces `p` by `2·p`, with slope `(3/2)·x²/y`. Because `r` is odd, no
/// finite G1 point has `y = 0`.
#[inline(always)]
fn double(p: &mut Affine) {
    let mut s0 = MaybeUninit::uninit();
    let mut s1 = MaybeUninit::uninit();
    let mut slope_slot = MaybeUninit::uninit();
    let mut slope2_slot = MaybeUninit::uninit();
    let xx = mulmod_out(&p.x, &p.x, &mut s0);
    let numerator = mulmod_out(xx, &THREE_HALVES, &mut s1);
    let y_inv = invmod_out(&p.y, &mut s0);
    let slope = mulmod_out(numerator, y_inv, &mut slope_slot);
    let slope2 = mulmod_out(slope, slope, &mut slope2_slot);
    let two_x = mulmod_out(&p.x, &TWO, &mut s1);
    let x = sub_q_out(slope2, two_x, &mut s0);
    let dx = sub_q_out(&p.x, x, &mut s1);
    let t = mulmod_out(slope, dx, &mut slope2_slot);
    sub_q_rev_assign(t, &mut p.y);
    p.x = *x;
}

/// Replaces `p` by `p + (x, y)`. Equal abscissae give the doubling or the
/// point at infinity (`false`), so `invmod` never sees zero.
#[inline(always)]
fn add_assign(p: &mut Affine, x: &U256, y: &U256) -> bool {
    let mut dx_slot = MaybeUninit::uninit();
    let mut dy_slot = MaybeUninit::uninit();
    let dx = sub_q_out(x, &p.x, &mut dx_slot);
    let dy = sub_q_out(y, &p.y, &mut dy_slot);
    if dx.is_zero() {
        if dy.is_zero() {
            double(p);
            return true;
        }
        return false;
    }
    let mut s0 = MaybeUninit::uninit();
    let mut s1 = MaybeUninit::uninit();
    let dx_inv = invmod_out(dx, &mut s0);
    let slope = mulmod_out(dy, dx_inv, &mut s1);
    let slope2 = mulmod_out(slope, slope, &mut s0);
    let x_tmp = sub_q_out(slope2, &p.x, &mut dx_slot);
    let x3 = sub_q_out(x_tmp, x, &mut dy_slot);
    let diff = sub_q_out(&p.x, x3, &mut dx_slot);
    let t = mulmod_out(slope, diff, &mut s0);
    sub_q_rev_assign(t, &mut p.y);
    p.x = *x3;
    true
}

/// The GLV halves `(k1, k2)` with `k1 + k2·λ ≡ k mod r`, by Babai rounding
/// against the basis above. Both halves are below `0.87·2^126` in magnitude,
/// so the low 128 bits recover the exact signed values.
fn split(k: &U256) -> [i128; 2] {
    let c1 = mul_shift_382(k, &G1);
    let c2 = mul_shift_382(k, &G2);
    let low = u128::from(k.0[0]) | u128::from(k.0[1]) << 64;
    let k1 = low
        .wrapping_sub(c1.wrapping_mul(A1))
        .wrapping_sub(c2.wrapping_mul(A2));
    let k2 = c1.wrapping_mul(MINUS_B1).wrapping_sub(c2.wrapping_mul(B2));
    [k1 as i128, k2 as i128]
}

/// `round(k·g / 2^382)` for `k < r`, which is below `2^128`.
fn mul_shift_382(k: &U256, g: &U256) -> u128 {
    let mut product = [0u64; 8];
    for i in 0..4 {
        let mut carry = 0;
        for j in 0..4 {
            let t = u128::from(k.0[i]) * u128::from(g.0[j])
                + u128::from(product[i + j])
                + u128::from(carry);
            product[i + j] = t as u64;
            carry = (t >> 64) as u64;
        }
        product[i + 4] = carry;
    }
    let high = u128::from(product[6]) | u128::from(product[7]) << 64;
    ((high << 2) | u128::from(product[5] >> 62)) + u128::from((product[5] >> 61) & 1)
}

/// Writes the width-`W` NAF of a signed half into `digits` (LSB first).
fn wnaf(half: i128, digits: &mut [i8; DIGITS]) {
    let k = half.unsigned_abs();
    let bits = |position: usize, count: usize| -> i32 {
        if position >= 128 {
            0
        } else {
            ((k >> position) & ((1 << count) - 1)) as i32
        }
    };
    let mut carry = 0;
    let mut bit = 0;
    while bit < DIGITS {
        if bits(bit, 1) == carry {
            bit += 1;
            continue;
        }
        let now = W.min(DIGITS - bit);
        let mut word = bits(bit, now) + carry;
        carry = (word >> (W - 1)) & 1;
        word -= carry << W;
        digits[bit] = (if half < 0 { -word } else { word }) as i8;
        bit += now;
    }
}

/// Parses a 64-byte G1 encoding with REVM's checks, in REVM's order.
pub(super) fn read_point(bytes: &[u8]) -> Result<Option<Affine>, PrecompileHalt> {
    let x = read_fq(&bytes[..32])?;
    let y = read_fq(&bytes[32..64])?;
    if x.is_zero() && y.is_zero() {
        return Ok(None);
    }
    let mut s0 = MaybeUninit::uninit();
    let mut s1 = MaybeUninit::uninit();
    let mut rhs = MaybeUninit::uninit();
    let xx = mulmod_out(&x, &x, &mut s0);
    let x3 = mulmod_out(xx, &x, &mut s1);
    let rhs = add_q_out(x3, &B, &mut rhs);
    let yy = mulmod_out(&y, &y, &mut s0);
    if yy != rhs {
        return Err(PrecompileHalt::Bn254AffineGFailedToCreate);
    }
    Ok(Some(Affine { x, y }))
}

fn encode(point: Option<Affine>) -> [u8; 64] {
    let mut out = [0; 64];
    if let Some(p) = point {
        write_words(&p.x, &mut out[..32]);
        write_words(&p.y, &mut out[32..]);
    }
    out
}

#[cfg(test)]
mod tests;
