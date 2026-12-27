//! The secp256k1 group: affine arithmetic, GLV splitting, wNAF expansion and
//! the interleaved double-scalar ladder shared by recovery and verification.
//!
//! Points stay affine because the Xbigint `INVMOD` costs one instruction, the
//! same as `MULMOD`: a doubling costs one inverse and five products and an
//! addition one inverse and three, against seven and eleven to sixteen
//! products in Jacobian coordinates.

use crate::arithmetic::{
    add_mod, add_p, mul_shift_384, neg_nonzero_p, sub4, sub_c, sub_mod, sub_p,
};
use crate::{chain, square_times_into, Backend, Event, Modulus, Phase, N, U256, ZERO};
use core::mem::MaybeUninit;

/// A cube root of unity mod `P`: `λ·(x, y) = (β·x, y)` for every point.
pub(crate) const BETA: U256 = U256([
    0xc139_6c28_7195_01ee,
    0x9cf0_4975_12f5_8995,
    0x6e64_479e_ac34_34e9,
    0x7ae9_6a2b_657c_0710,
]);
/// The cube root of unity mod `N` that acts as `β` on the curve.
const LAMBDA: U256 = U256([
    0xdf02_967c_1b23_bd72,
    0x122e_22ea_2081_6678,
    0xa526_1c02_8812_645a,
    0x5363_ad4c_c05c_30e0,
]);
// The lattice basis and rounding constants of libsecp256k1's
// `secp256k1_scalar_split_lambda`: `g1 = round(2^384·b2/N)`,
// `g2 = round(2^384·(−b1)/N)`.
const MINUS_B1: U256 = U256([0x6f54_7fa9_0abf_e4c3, 0xe443_7ed6_010e_8828, 0, 0]);
const MINUS_B2: U256 = U256([
    0xd765_cda8_3db1_562c,
    0x8a28_0ac5_0774_346d,
    0xffff_ffff_ffff_fffe,
    0xffff_ffff_ffff_ffff,
]);
const G1: U256 = U256([
    0xe893_209a_45db_b031,
    0x3daa_8a14_71e8_ca7f,
    0xe86c_90e4_9284_eb15,
    0x3086_d221_a7d4_6bcd,
]);
const G2: U256 = U256([
    0x1571_b4ae_8ac4_7f71,
    0x2212_08ac_9df5_06c6,
    0x6f54_7fa9_0abf_e4c4,
    0xe443_7ed6_010e_8828,
]);

/// `3/2 mod P`, so that a doubling's slope `3x²/(2y)` costs products only.
const THREE_HALVES: U256 = U256([
    0xffff_ffff_7fff_fe19,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_ffff_ffff,
    0x7fff_ffff_ffff_ffff,
]);
/// The curve constant `b` of `y² = x³ + b`.
const B: U256 = U256([7, 0, 0, 0]);

/// wNAF window width. Digits are odd and below `2^(W−1)` in magnitude.
const W: usize = 5;
/// Odd multiples `1, 3, …, 2^(W−1) − 1` per table.
const TABLE: usize = 1 << (W - 2);
/// Digits of a GLV half below `2^128`.
const DIGITS: usize = 129;

/// `(2i + 1)·G` in affine coordinates.
pub(crate) const G_ODD: [Affine; TABLE] = [
    affine(
        [
            0x59f2_815b_16f8_1798,
            0x029b_fcdb_2dce_28d9,
            0x55a0_6295_ce87_0b07,
            0x79be_667e_f9dc_bbac,
        ],
        [
            0x9c47_d08f_fb10_d4b8,
            0xfd17_b448_a685_5419,
            0x5da4_fbfc_0e11_08a8,
            0x483a_da77_26a3_c465,
        ],
    ),
    affine(
        [
            0x8601_f113_bce0_36f9,
            0xb531_c845_836f_99b0,
            0x4934_4f85_f89d_5229,
            0xf930_8a01_9258_c310,
        ],
        [
            0x6cb9_fd75_84b8_e672,
            0x6500_a999_34c2_231b,
            0x0fe3_37e6_2a37_f356,
            0x388f_7b0f_632d_e814,
        ],
    ),
    affine(
        [
            0xcba8_d569_b240_efe4,
            0xe88b_84bd_dc61_9ab7,
            0x55b4_a725_0a5c_5128,
            0x2f8b_de4d_1a07_2093,
        ],
        [
            0xdca8_7d3a_a6ac_62d6,
            0xf788_271b_ab0d_6840,
            0xd4db_a9dd_a6c9_c426,
            0xd8ac_2226_36e5_e3d6,
        ],
    ),
    affine(
        [
            0xe92b_dded_cac4_f9bc,
            0x3d41_9b7e_0330_e39c,
            0xa398_f365_f2ea_7a0e,
            0x5cbd_f064_6e5d_b4ea,
        ],
        [
            0xa508_2628_0872_64da,
            0xa813_d0b8_13fd_e7b5,
            0xa317_8d6d_861a_54db,
            0x6aeb_ca40_ba25_5960,
        ],
    ),
    affine(
        [
            0xc35f_110d_fc27_ccbe,
            0xe097_9697_4c57_e714,
            0x09ad_178a_9f55_9abd,
            0xacd4_84e2_f0c7_f653,
        ],
        [
            0x05cc_262a_c64f_9c37,
            0xadd8_88a4_375f_8e0f,
            0x6438_0971_763b_61e9,
            0xcc33_8921_b0a7_d9fd,
        ],
    ),
    affine(
        [
            0xbbec_1789_5da0_08cb,
            0x5649_980b_e5c1_7891,
            0x5ef4_246b_70c6_5aac,
            0x774a_e7f8_58a9_411e,
        ],
        [
            0x301d_74c9_c953_c61b,
            0x372d_b1e2_dff9_d6a8,
            0x0243_dd56_d7b7_b365,
            0xd984_a032_eb6b_5e19,
        ],
    ),
    affine(
        [
            0xdeed_df8f_1940_5aa8,
            0xb075_fbc6_610e_58cd,
            0xc7d1_d205_c374_8651,
            0xf287_73c2_d975_288b,
        ],
        [
            0x29b5_cb52_db03_ed81,
            0x3a1a_06da_521f_a91f,
            0x7582_12eb_65cd_af47,
            0x0ab0_902e_8d88_0a89,
        ],
    ),
    affine(
        [
            0x44ad_bcf8_e27e_080e,
            0x31e5_946f_3c85_f79e,
            0x5a46_5ae3_095f_f411,
            0xd792_4d4f_7d43_ea96,
        ],
        [
            0xc504_dc9f_f6a2_6b58,
            0xea40_af2b_d896_d3a5,
            0x8384_2ec2_28cc_6def,
            0x581e_2872_a86c_72a6,
        ],
    ),
];

/// `β·G_ODD[i].x mod P`, the abscissae of `(2i + 1)·λ·G`.
pub(crate) const G_LAMBDA_X: [U256; TABLE] = [
    U256([
        0xa7bb_a044_00b8_8fcb,
        0x8728_4406_7f15_e98d,
        0xab01_02b6_9690_2325,
        0xbcac_e2e9_9da0_1887,
    ]),
    U256([
        0xf7f0_728c_7720_6b2f,
        0x8af1_e022_c6dc_8e1c,
        0x8dcd_8dcf_2a28_fa2f,
        0xdf6e_df03_731f_9b4b,
    ]),
    U256([
        0x138c_6946_95a8_3668,
        0xa045_693e_e0d0_97cc,
        0xf79f_54fb_ccb9_4671,
        0x337b_52e3_acda_49df,
    ]),
    U256([
        0x3bc4_686e_4e53_bc94,
        0x0d3b_20e2_0faf_7aaa,
        0xa4fe_c4d1_c095_c06e,
        0x13f2_6e75_4bea_0b77,
    ]),
    U256([
        0x20cd_912e_6595_3a52,
        0xb565_cdf5_ef6d_44e1,
        0x7b65_58af_ec58_ab20,
        0x87b4_0403_7e44_e819,
    ]),
    U256([
        0xc5ff_4334_bb20_9ce7,
        0x7985_9bb7_0b5f_f620,
        0x8d89_7c41_bebf_1a26,
        0x51f4_d3d1_171d_ac1d,
    ]),
    U256([
        0x60aa_ee6a_475f_b678,
        0x3290_7ed7_4a3d_0562,
        0x0704_6c45_78fc_783b,
        0xf14d_5837_4bb8_90a2,
    ]),
    U256([
        0x3ac0_a40c_71b1_b3b4,
        0x05cc_3bc9_c1c0_a639,
        0x0e1b_4825_512b_6948,
        0x805f_1105_f5f9_454a,
    ]),
];

/// A finite point. `None` stands for the point at infinity.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Affine {
    pub(crate) x: U256,
    pub(crate) y: U256,
}

const fn affine(x: [u64; 4], y: [u64; 4]) -> Affine {
    Affine {
        x: U256(x),
        y: U256(y),
    }
}

/// A GLV half `±magnitude` with `magnitude < 2^128`.
#[derive(Clone, Copy, Debug)]
pub(crate) struct Half {
    pub(crate) magnitude: u128,
    pub(crate) negative: bool,
}

/// Field and scalar operations on canonical values (below their modulus).
/// Products and inverses go to the backend; additions and subtractions are
/// software and reported as events.
pub(crate) struct Ctx<'a, B: Backend> {
    pub(crate) backend: &'a mut B,
}

impl<B: Backend> Ctx<'_, B> {
    /// `k_g·G + k_p·point` by an interleaved wNAF ladder over the GLV halves
    /// of both scalars. The outer `None` means a split left the half range,
    /// the inner one the point at infinity. Reports the `Tables` and `Ladder`
    /// phases; the caller reports `Split`.
    pub(crate) fn double_mul(
        &mut self,
        k_g: &U256,
        k_p: &U256,
        point: &Affine,
    ) -> Option<Option<Affine>> {
        let [k1, k2] = self.split(k_g)?;
        let [m1, m2] = self.split(k_p)?;

        self.phase(Phase::Tables);
        // `λ·(x, y) = (β·x, y)`, so the endomorphism tables hold only `x`.
        let Some(r_odd) = self.odd_multiples(point) else {
            // `2·point = ∞` has no solution on a curve of odd order.
            return Some(None);
        };
        let r_lambda_x: [U256; TABLE] = core::array::from_fn(|i| self.fmul(&BETA, &r_odd[i].x));

        self.phase(Phase::Ladder);
        let mut digits = [[0i8; 4]; DIGITS];
        wnaf_col(k1, &mut digits, 0);
        wnaf_col(k2, &mut digits, 1);
        wnaf_col(m1, &mut digits, 2);
        wnaf_col(m2, &mut digits, 3);
        // The accumulator is updated in place: moving a 96-byte `Option<Affine>`
        // compiles to a `memcpy` call.
        let mut q = Affine { x: ZERO, y: ZERO };
        let mut finite = false;
        for row in digits.iter().rev() {
            if finite {
                self.double(&mut q);
            }
            if u32::from_ne_bytes(row.map(|d| d as u8)) == 0 {
                continue;
            }
            self.ladder_step(&mut q, &mut finite, row[0], |i| (&G_ODD[i].x, &G_ODD[i].y));
            self.ladder_step(&mut q, &mut finite, row[1], |i| {
                (&G_LAMBDA_X[i], &G_ODD[i].y)
            });
            self.ladder_step(&mut q, &mut finite, row[2], |i| (&r_odd[i].x, &r_odd[i].y));
            self.ladder_step(&mut q, &mut finite, row[3], |i| {
                (&r_lambda_x[i], &r_odd[i].y)
            });
        }
        Some(finite.then_some(q))
    }

    #[inline(always)]
    fn ladder_step<'a>(
        &mut self,
        q: &mut Affine,
        finite: &mut bool,
        d: i8,
        lookup: impl FnOnce(usize) -> (&'a U256, &'a U256),
    ) {
        if d == 0 {
            return;
        }
        let index = (d.unsigned_abs() >> 1) as usize;
        let (x, y) = lookup(index);
        let negated;
        let y = if d < 0 {
            negated = self.fneg_nonzero(y);
            &negated
        } else {
            y
        };
        if *finite {
            *finite = self.add(q, x, y);
        } else {
            q.x = *x;
            q.y = *y;
            *finite = true;
        }
    }

    pub(crate) fn phase(&mut self, phase: Phase) {
        self.backend.observe(Event::Phase(phase));
    }

    pub(crate) fn fmul(&mut self, a: &U256, b: &U256) -> U256 {
        self.backend.mul(Modulus::Base, a, b)
    }

    fn fadd(&mut self, a: &U256, b: &U256) -> U256 {
        self.backend.observe(Event::Add(Modulus::Base));
        add_p(a, b)
    }

    fn fsub(&mut self, a: &U256, b: &U256) -> U256 {
        self.backend.observe(Event::Sub(Modulus::Base));
        sub_p(a, b)
    }

    pub(crate) fn fneg_nonzero(&mut self, a: &U256) -> U256 {
        self.backend.observe(Event::Sub(Modulus::Base));
        neg_nonzero_p(a)
    }

    /// `x³ + 7`.
    pub(crate) fn curve_rhs(&mut self, x: &U256) -> U256 {
        let mut x2 = MaybeUninit::<U256>::uninit();
        let mut x3 = MaybeUninit::<U256>::uninit();
        let x2 = self.backend.mul_into(Modulus::Base, x, x, &mut x2);
        let x3 = self.backend.mul_into(Modulus::Base, x2, x, &mut x3);
        self.fadd(x3, &B)
    }

    /// The square root `a^((P+1)/4)`, or `None` when `a` is not a square.
    pub(crate) fn fsqrt(&mut self, a: &U256) -> Option<U256> {
        let [x2, x22, x223] = chain(self.backend, a);
        let mut t0 = MaybeUninit::<U256>::uninit();
        let mut t1 = MaybeUninit::<U256>::uninit();
        let t = square_times_into(self.backend, &x223, 23, &x22, &mut t0);
        let t = square_times_into(self.backend, t, 6, &x2, &mut t1);
        let sq = self.backend.mul_into(Modulus::Base, t, t, &mut t0);
        let root = self.backend.mul_into(Modulus::Base, sq, sq, &mut t1);
        let check = self.backend.mul_into(Modulus::Base, root, root, &mut t0);
        (*check == *a).then_some(*root)
    }

    /// Writes `k = k1 + k2·λ mod N` with `|k1|, |k2| < 2^128`
    /// (libsecp256k1 `secp256k1_scalar_split_lambda`).
    pub(crate) fn split(&mut self, k: &U256) -> Option<[Half; 2]> {
        let c1 = mul_shift_384(k, &G1);
        let c2 = mul_shift_384(k, &G2);
        let mut t0 = MaybeUninit::<U256>::uninit();
        let mut t1 = MaybeUninit::<U256>::uninit();
        let p1 = self
            .backend
            .mul_into(Modulus::Order, &c1, &MINUS_B1, &mut t0);
        let p2 = self
            .backend
            .mul_into(Modulus::Order, &c2, &MINUS_B2, &mut t1);
        let k2 = add_mod(p1, p2, &N);
        let k2_lambda = self.backend.mul_into(Modulus::Order, &k2, &LAMBDA, &mut t0);
        // `k < N`, so it is already canonical.
        let k1 = sub_mod(k, k2_lambda, &N);
        Some([half(&k1)?, half(&k2)?])
    }

    /// `(2i + 1)·point` for `i < TABLE`, or `None` when a multiple is the
    /// point at infinity, which needs an even-order point.
    fn odd_multiples(&mut self, point: &Affine) -> Option<[Affine; TABLE]> {
        let mut double = *point;
        self.double(&mut double);
        let mut table = [*point; TABLE];
        for i in 1..TABLE {
            table[i] = table[i - 1];
            if !self.add(&mut table[i], &double.x, &double.y) {
                return None;
            }
        }
        Some(table)
    }

    /// Replaces `p` by `2·p`, with slope `λ = (3/2)·x²/y`: one inverse and
    /// five products. Every finite point on secp256k1 has `y ≠ 0` because the
    /// curve has odd prime order (no 2-torsion), so `p.y` is never zero.
    #[inline(never)]
    pub(crate) fn double(&mut self, p: &mut Affine) {
        debug_assert!(!p.y.is_zero());
        let mut tmp0 = MaybeUninit::<U256>::uninit();
        let mut tmp1 = MaybeUninit::<U256>::uninit();
        let mut slope = MaybeUninit::<U256>::uninit();
        let xx = self.backend.mul_into(Modulus::Base, &p.x, &p.x, &mut tmp0);
        let numerator = self
            .backend
            .mul_into(Modulus::Base, xx, &THREE_HALVES, &mut tmp1);
        let y_inv = self.backend.inv_into(Modulus::Base, &p.y, &mut tmp0);
        let slope = self
            .backend
            .mul_into(Modulus::Base, numerator, y_inv, &mut slope);
        let slope2 = self
            .backend
            .mul_into(Modulus::Base, slope, slope, &mut tmp0);
        let t = self.fsub(slope2, &p.x);
        let x3 = self.fsub(&t, &p.x);
        let dx = self.fsub(&p.x, &x3);
        p.x = x3;
        let prod = self.backend.mul_into(Modulus::Base, slope, &dx, &mut tmp1);
        p.y = self.fsub(prod, &p.y);
    }

    #[cold]
    #[inline(never)]
    fn add_same_x(&mut self, p: &mut Affine, y: &U256) -> bool {
        if *y == p.y {
            self.double(p);
            true
        } else {
            false
        }
    }

    /// Replaces `p` by `p + (x, y)`, with slope `λ = (y − y_p)/(x − x_p)`:
    /// one inverse and three products. Equal abscissae give the doubling or
    /// the point at infinity (`false`), so the inverse never sees zero.
    #[inline(never)]
    pub(crate) fn add(&mut self, p: &mut Affine, x: &U256, y: &U256) -> bool {
        self.backend.observe(Event::Sub(Modulus::Base));
        let (mut dx, borrow) = sub4(x, &p.x);
        if borrow {
            sub_c(&mut dx);
        } else if dx.is_zero() {
            return self.add_same_x(p, y);
        }
        let mut inv = MaybeUninit::<U256>::uninit();
        let mut slope = MaybeUninit::<U256>::uninit();
        let mut tmp = MaybeUninit::<U256>::uninit();
        let dx_inv = self.backend.inv_into(Modulus::Base, &dx, &mut inv);
        let dy = self.fsub(y, &p.y);
        let slope = self
            .backend
            .mul_into(Modulus::Base, &dy, dx_inv, &mut slope);
        let slope2 = self.backend.mul_into(Modulus::Base, slope, slope, &mut tmp);
        let t = self.fsub(slope2, &p.x);
        let x3 = self.fsub(&t, x);
        let d = self.fsub(&p.x, &x3);
        p.x = x3;
        let prod = self.backend.mul_into(Modulus::Base, slope, &d, &mut tmp);
        p.y = self.fsub(prod, &p.y);
        true
    }
}

fn half(k: &U256) -> Option<Half> {
    let (magnitude, negative) = if k[2] == 0 && k[3] == 0 {
        (*k, false)
    } else {
        (sub4(&N, k).0, true)
    };
    (magnitude[2] == 0 && magnitude[3] == 0).then(|| Half {
        magnitude: u128::from(magnitude[0]) | u128::from(magnitude[1]) << 64,
        negative,
    })
}

/// Writes the width-`W` NAF of a GLV half, with its sign folded into the
/// digits (libsecp256k1 `secp256k1_ecmult_wnaf`), into column `col` of a zeroed
/// row-major buffer.
fn wnaf_col(half: Half, digits: &mut [[i8; 4]; DIGITS], col: usize) {
    let k = half.magnitude;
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
        digits[bit][col] = (if half.negative { -word } else { word }) as i8;
        bit += now;
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::Software;

    #[test]
    fn precomputed_g_lambda_x_matches_endomorphism() {
        let mut backend = Software;
        for i in 0..TABLE {
            assert_eq!(
                G_LAMBDA_X[i],
                backend.mul(Modulus::Base, &BETA, &G_ODD[i].x)
            );
        }
    }
}
