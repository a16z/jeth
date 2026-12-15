//! BN254 G1 addition and scalar multiplication (EIP-196) on the Xbigint base-field words.
//!
//! Points stay affine because `INVMOD` costs one instruction, like `MULMOD`:
//! a doubling costs one inverse and five products, an addition one inverse and
//! three. Scalar multiplication splits the scalar with the GLV endomorphism
//! `λ·(x, y) = (β·x, y)` and runs one width-5 wNAF ladder over both halves.
//!
//! Parsing follows REVM's Arkworks backend exactly: each coordinate must be
//! below `q` (`Bn254FieldPointNotAMember`), `(0, 0)` is the point at infinity,
//! and any other point must satisfy `y² = x³ + 3` (`Bn254AffineGFailedToCreate`).
//! G1 has prime order `r`, so every curve point is in the subgroup. The first
//! point is checked in full before the second, and the scalar is taken mod `r`.

use revm_precompile::PrecompileHalt;
use secp256k1_xbigint::U256;

const ZERO: U256 = U256([0; 4]);
/// The base field prime `q`.
const Q: U256 = U256([
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
]);
/// The group order `r`.
const R: U256 = U256([
    0x43e1_f593_f000_0001,
    0x2833_e848_79b9_7091,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
]);
/// The curve constant `b` of `y² = x³ + b`.
const B: U256 = U256([3, 0, 0, 0]);
/// `3/2 mod q`, so that a doubling's slope `3x²/(2y)` costs products only.
const THREE_HALVES: U256 = U256([
    0x9e10_460b_6c3e_7ea5,
    0xcbc0_b548_b438_e546,
    0xdc28_22db_40c0_ac2e,
    0x1832_2739_7098_d014,
]);
/// A cube root of unity mod `q` with `λ·(x, y) = (β·x, y)` on G1, where
/// `λ = 0x30644e72e131a029048b6e193fd84104cc37a73fec2bc5e9b8ca0b2d36636f23`.
const BETA: U256 = U256([
    0xe4bd_44e5_607c_fd48,
    0xc28f_069f_bb96_6e3d,
    0x5e6d_d9e7_e0ac_ccb0,
    0x3064_4e72_e131_a029,
]);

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

/// A finite point with canonical coordinates. `None` stands for infinity.
#[derive(Clone, Copy)]
struct Affine {
    x: U256,
    y: U256,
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
    let [k1, k2] = split(k);
    // `(2i + 1)·point` is never the point at infinity: `r` is a prime above 15.
    let table = odd_multiples(point)?;
    let lambda_x: [U256; TABLE] = core::array::from_fn(|i| mulmod(&BETA, &table[i].x));
    let digits = [wnaf(k1), wnaf(k2)];
    // The accumulator is updated in place: moving an `Option<Affine>` compiles
    // to a `memcpy` call.
    let mut q = Affine { x: ZERO, y: ZERO };
    let mut finite = false;
    for i in (0..DIGITS).rev() {
        if finite {
            finite = double(&mut q);
        }
        for (j, expansion) in digits.iter().enumerate() {
            let d = expansion[i];
            if d == 0 {
                continue;
            }
            let index = (d.unsigned_abs() >> 1) as usize;
            let x = if j == 0 {
                &table[index].x
            } else {
                &lambda_x[index]
            };
            let y = if d < 0 {
                sub_q(&ZERO, &table[index].y)
            } else {
                table[index].y
            };
            if finite {
                finite = add_assign(&mut q, x, &y);
            } else {
                q = Affine { x: *x, y };
                finite = true;
            }
        }
    }
    finite.then_some(q)
}

/// `(2i + 1)·point` for `i < TABLE`, or `None` if a multiple is infinite.
fn odd_multiples(point: &Affine) -> Option<[Affine; TABLE]> {
    let mut twice = *point;
    if !double(&mut twice) {
        return None;
    }
    let mut table = [*point; TABLE];
    for i in 1..TABLE {
        table[i] = table[i - 1];
        if !add_assign(&mut table[i], &twice.x, &twice.y) {
            return None;
        }
    }
    Some(table)
}

/// Replaces `p` by `2·p`, with slope `(3/2)·x²/y`. Returns `false` for the
/// point at infinity at `y = 0`, which keeps zero away from the inverse.
fn double(p: &mut Affine) -> bool {
    if p.y == ZERO {
        return false;
    }
    let xx = mulmod(&p.x, &p.x);
    let numerator = mulmod(&xx, &THREE_HALVES);
    let y_inv = invmod(&p.y);
    let slope = mulmod(&numerator, &y_inv);
    let x_other = p.x;
    chord_end(&slope, p, &x_other);
    true
}

/// Replaces `p` by `p + (x, y)`. Equal abscissae give the doubling or the
/// point at infinity (`false`), so the inverse never sees zero.
fn add_assign(p: &mut Affine, x: &U256, y: &U256) -> bool {
    let dx = sub_q(x, &p.x);
    let dy = sub_q(y, &p.y);
    if dx == ZERO {
        return dy == ZERO && double(p);
    }
    let dx_inv = invmod(&dx);
    let slope = mulmod(&dy, &dx_inv);
    chord_end(&slope, p, x);
    true
}

/// Replaces `p` by the third intersection, negated, of the line through `p`
/// with slope `λ`, where `x_other` is the abscissa of the second point on the
/// line: `x₃ = λ² − x_p − x_other`, `y₃ = λ·(x_p − x₃) − y_p`.
fn chord_end(slope: &U256, p: &mut Affine, x_other: &U256) {
    let slope2 = mulmod(slope, slope);
    let x = sub_q(&sub_q(&slope2, &p.x), x_other);
    let t = mulmod(slope, &sub_q(&p.x, &x));
    p.y = sub_q(&t, &p.y);
    p.x = x;
}

/// The GLV halves `(k1, k2)` with `k1 + k2·λ ≡ k mod r`, by Babai rounding
/// against the basis above. The rounding error is at most `1/2 + 2^-129` per
/// basis vector, so `|k1| ≤ (1/2 + 2^-129)·(a1 + a2)` and `|k2| ≤ (1/2 +
/// 2^-129)·(−b1 + b2)`, both below `0.87·2^126`. The halves are therefore
/// exact as `i128` even though the products below wrap mod `2^128`.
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

/// The width-`W` NAF of a signed half, least significant digit first.
fn wnaf(half: i128) -> [i8; DIGITS] {
    let k = half.unsigned_abs();
    let bits = |position: usize, count: usize| -> i32 {
        if position >= 128 {
            0
        } else {
            ((k >> position) & ((1 << count) - 1)) as i32
        }
    };
    let mut digits = [0; DIGITS];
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
    digits
}

/// Parses a 64-byte encoding with REVM's checks, in REVM's order.
fn read_point(bytes: &[u8]) -> Result<Option<Affine>, PrecompileHalt> {
    let x = read_words(&bytes[..32]);
    let y = read_words(&bytes[32..64]);
    if !lt(&x, &Q) || !lt(&y, &Q) {
        return Err(PrecompileHalt::Bn254FieldPointNotAMember);
    }
    if x == ZERO && y == ZERO {
        return Ok(None);
    }
    let xx = mulmod(&x, &x);
    let rhs = add_q(&mulmod(&xx, &x), &B);
    if mulmod(&y, &y) != rhs {
        return Err(PrecompileHalt::Bn254AffineGFailedToCreate);
    }
    Ok(Some(Affine { x, y }))
}

fn read_words(bytes: &[u8]) -> U256 {
    U256(core::array::from_fn(|i| {
        let start = 24 - 8 * i;
        u64::from_be_bytes(bytes[start..start + 8].try_into().unwrap())
    }))
}

fn encode(point: Option<Affine>) -> [u8; 64] {
    let mut out = [0; 64];
    if let Some(p) = point {
        for i in 0..4 {
            out[24 - 8 * i..32 - 8 * i].copy_from_slice(&p.x.0[i].to_be_bytes());
            out[56 - 8 * i..64 - 8 * i].copy_from_slice(&p.y.0[i].to_be_bytes());
        }
    }
    out
}

/// `a < b`, limb by limb from the top.
fn lt(a: &U256, b: &U256) -> bool {
    for i in (0..4).rev() {
        if a.0[i] != b.0[i] {
            return a.0[i] < b.0[i];
        }
    }
    false
}

fn add4(a: &U256, b: &U256) -> U256 {
    let mut sum = ZERO;
    let mut carry = false;
    for i in 0..4 {
        let (s, c1) = a.0[i].overflowing_add(b.0[i]);
        let (s, c2) = s.overflowing_add(u64::from(carry));
        sum.0[i] = s;
        carry = c1 | c2;
    }
    sum
}

fn sub4(a: &U256, b: &U256) -> (U256, bool) {
    let mut difference = ZERO;
    let mut borrow = false;
    for i in 0..4 {
        let (d, b1) = a.0[i].overflowing_sub(b.0[i]);
        let (d, b2) = d.overflowing_sub(u64::from(borrow));
        difference.0[i] = d;
        borrow = b1 | b2;
    }
    (difference, borrow)
}

/// `a − b mod q` for `a, b < q`.
#[inline(always)]
fn sub_q(a: &U256, b: &U256) -> U256 {
    let (difference, borrow) = sub4(a, b);
    if borrow {
        add4(&difference, &Q)
    } else {
        difference
    }
}

/// `a + b mod q` for `a, b < q`; the sum fits since `2q < 2^256`.
fn add_q(a: &U256, b: &U256) -> U256 {
    let sum = add4(a, b);
    if lt(&sum, &Q) {
        sum
    } else {
        sub4(&sum, &Q).0
    }
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn mulmod(a: &U256, b: &U256) -> U256 {
    let mut result = core::mem::MaybeUninit::<U256>::uninit();
    // SAFETY: MULMOD modulo q reads the two aligned inputs and writes every
    // limb of the aligned result.
    unsafe {
        core::arch::asm!(
            ".word 0xc600000b",
            in("a0") a,
            in("a1") b,
            in("a2") result.as_mut_ptr(),
            options(nostack),
        );
        result.assume_init()
    }
}

/// Callers never pass zero: INVMOD modulo q stops the trace on a zero divisor.
#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn invmod(b: &U256) -> U256 {
    let mut result = core::mem::MaybeUninit::<U256>::uninit();
    // SAFETY: INVMOD modulo q reads the nonzero aligned input and writes every
    // limb of the aligned result.
    unsafe {
        core::arch::asm!(
            ".word 0xc600100b",
            in("a0") b,
            in("a1") result.as_mut_ptr(),
            options(nostack),
        );
        result.assume_init()
    }
}

#[cfg(not(target_arch = "riscv64"))]
fn mulmod(a: &U256, b: &U256) -> U256 {
    use alloy_primitives::U256 as Wide;
    let q = Wide::from_limbs(Q.0);
    U256(
        *Wide::from_limbs(a.0)
            .mul_mod(Wide::from_limbs(b.0), q)
            .as_limbs(),
    )
}

#[cfg(not(target_arch = "riscv64"))]
fn invmod(b: &U256) -> U256 {
    use alloy_primitives::U256 as Wide;
    let q = Wide::from_limbs(Q.0);
    let inverse = Wide::from_limbs(b.0).inv_mod(q).expect("nonzero divisor");
    U256(*inverse.as_limbs())
}

#[cfg(test)]
mod tests;
