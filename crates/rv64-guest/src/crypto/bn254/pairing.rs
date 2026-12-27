//! BN254 optimal Ate pairing check (EIP-197) on Xbigint slot 4.
//!
//! Uses canonical (non-Montgomery) `Fp` on slot 4, affine two-coefficient
//! `(λ, μ)` line functions (normalized by `1 / y_P` so the `c0` slot is `1`),
//! the 62-bit Frobenius subgroup test of Dai et al. (ePrint 2022/348 §4.1), a
//! precomputed `±G2` generator table, a bounded `±Q` prepared-G2 cache, an
//! unchunked multi-Miller loop, and Fuentes-Castañeda final exponentiation
//! with Granger-Scott cyclotomic squaring and width-4 wNAF for `x`.

#[cfg(target_arch = "riscv64")]
use alloc::vec::Vec;

use super::fq::{
    add_q, add_q_out, double_q, invmod_out, mul_by_3, mulmod, mulmod_out, neg_q, read_fq, sub_q,
    write_words, BETA, NINE, ONE, Q_MINUS_1, TWO, U256, ZERO,
};
use super::g1;
use super::pairing_generator;
use core::mem::MaybeUninit;
use revm_precompile::PrecompileHalt;

/// `6x + 2` in signed binary (LSB first), matching `ark-bn254`.
const ATE_LOOP_COUNT: [i8; 65] = [
    0, 0, 0, 1, 0, 1, 0, -1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, -1, 0, 0, 0, 1, 0, -1, 0, 0, 0, 0,
    -1, 0, 0, 1, 0, -1, 0, 0, 1, 0, 0, 0, 0, 0, -1, 0, 0, -1, 0, 1, 0, -1, 0, 0, 0, -1, 0, -1, 0,
    0, 0, 1, 0, 1, 1,
];

/// Width-4 wNAF of `x = 4965661367192848881` (LSB first; 14 nonzero digits).
const X_WNAF4: [i8; 63] = [
    1, 0, 0, 0, -1, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0, 0, -7, 0, 0, 0, 7, 0, 0, 0, 0, 5, 0, 0, 0, 0, 1,
    0, 0, 0, -3, 0, 0, 0, -5, 0, 0, 0, 5, 0, 0, 0, 0, 3, 0, 0, 0, -3, 0, 0, 0, 0, 5, 0, 0, 0, 0, 0,
    1,
];

/// Total line evaluations per prepared G2 point: 64 doublings + 21 loop adds + 2 Frobenius adds.
pub(super) const NUM_LINES: usize = 87;

/// Bounded FIFO cache of prepared G2 points (`12 × ~11.3 KiB ≈ 136 KiB`).
const CACHE_CAPACITY: usize = 12;

/// Element of `Fq2 = Fq[u] / (u² + 1)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct Fq2 {
    pub(super) c0: U256,
    pub(super) c1: U256,
}

impl Fq2 {
    const ZERO: Self = Self { c0: ZERO, c1: ZERO };
    const ONE: Self = Self { c0: ONE, c1: ZERO };

    #[inline(always)]
    const fn is_zero(&self) -> bool {
        self.c0.is_zero() && self.c1.is_zero()
    }

    #[inline(always)]
    fn add(&self, rhs: &Self) -> Self {
        Self {
            c0: add_q(&self.c0, &rhs.c0),
            c1: add_q(&self.c1, &rhs.c1),
        }
    }

    #[inline(always)]
    fn sub(&self, rhs: &Self) -> Self {
        Self {
            c0: sub_q(&self.c0, &rhs.c0),
            c1: sub_q(&self.c1, &rhs.c1),
        }
    }

    #[inline(always)]
    fn double(&self) -> Self {
        Self {
            c0: double_q(&self.c0),
            c1: double_q(&self.c1),
        }
    }

    #[inline(always)]
    fn mul_by_3(&self) -> Self {
        Self {
            c0: mul_by_3(&self.c0),
            c1: mul_by_3(&self.c1),
        }
    }

    #[inline(always)]
    fn neg(&self) -> Self {
        Self {
            c0: neg_q(&self.c0),
            c1: neg_q(&self.c1),
        }
    }

    #[inline(always)]
    fn conjugate(&self) -> Self {
        Self {
            c0: self.c0,
            c1: neg_q(&self.c1),
        }
    }

    #[inline(always)]
    fn mul_fp(&self, s: &U256) -> Self {
        Self {
            c0: mulmod(&self.c0, s),
            c1: mulmod(&self.c1, s),
        }
    }

    /// Schoolbook multiplication in `Fq2` (4 1-row `MULMOD`s, 2 `Fq` add/sub).
    /// Outperforms Karatsuba because software `add_q`/`sub_q` costs ~40× `MULMOD`.
    #[inline]
    fn mul(&self, rhs: &Self) -> Self {
        let mut t0 = MaybeUninit::uninit();
        let mut t1 = MaybeUninit::uninit();
        let p0 = mulmod_out(&self.c0, &rhs.c0, &mut t0);
        let p1 = mulmod_out(&self.c1, &rhs.c1, &mut t1);
        let c0 = sub_q(p0, p1);
        let p2 = mulmod_out(&self.c0, &rhs.c1, &mut t0);
        let p3 = mulmod_out(&self.c1, &rhs.c0, &mut t1);
        let c1 = add_q(p2, p3);
        Self { c0, c1 }
    }

    /// Direct squaring in `Fq2` (4 1-row `MULMOD`s, 1 `Fq` sub).
    #[inline]
    fn square(&self) -> Self {
        let mut t0 = MaybeUninit::uninit();
        let mut t1 = MaybeUninit::uninit();
        let p0 = mulmod_out(&self.c0, &self.c0, &mut t0);
        let p1 = mulmod_out(&self.c1, &self.c1, &mut t1);
        let c0 = sub_q(p0, p1);
        let ab = mulmod_out(&self.c0, &self.c1, &mut t0);
        let c1 = mulmod(ab, &TWO);
        Self { c0, c1 }
    }

    /// Multiply by `ξ = 9 + u` using 1-row `MULMOD(&NINE)`.
    #[inline]
    fn mul_by_nonresidue(&self) -> Self {
        let mut t0 = MaybeUninit::uninit();
        let a0_9 = mulmod_out(&self.c0, &NINE, &mut t0);
        let c0 = sub_q(a0_9, &self.c1);
        let a1_9 = mulmod_out(&self.c1, &NINE, &mut t0);
        let c1 = add_q(a1_9, &self.c0);
        Self { c0, c1 }
    }

    /// Inverse in `Fq2` (1 `INVMOD` + 5 `MULMOD`s), or `None` for zero.
    #[inline]
    fn inv(&self) -> Option<Self> {
        let mut t0 = MaybeUninit::uninit();
        let mut t1 = MaybeUninit::uninit();
        let mut norm_slot = MaybeUninit::uninit();
        let c0_sq = mulmod_out(&self.c0, &self.c0, &mut t0);
        let c1_sq = mulmod_out(&self.c1, &self.c1, &mut t1);
        let norm = add_q_out(c0_sq, c1_sq, &mut norm_slot);
        if norm.is_zero() {
            return None;
        }
        let inv_n = invmod_out(norm, &mut t0);
        let neg_c1 = mulmod_out(&self.c1, &Q_MINUS_1, &mut t1);
        Some(Self {
            c0: mulmod(&self.c0, inv_n),
            c1: mulmod(neg_c1, inv_n),
        })
    }
}

/// Element of `Fq6 = Fq2[v] / (v³ - (9 + u))`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fq6 {
    c0: Fq2,
    c1: Fq2,
    c2: Fq2,
}

impl Fq6 {
    const ZERO: Self = Self {
        c0: Fq2::ZERO,
        c1: Fq2::ZERO,
        c2: Fq2::ZERO,
    };
    const ONE: Self = Self {
        c0: Fq2::ONE,
        c1: Fq2::ZERO,
        c2: Fq2::ZERO,
    };

    #[inline(always)]
    fn add(&self, rhs: &Self) -> Self {
        Self {
            c0: self.c0.add(&rhs.c0),
            c1: self.c1.add(&rhs.c1),
            c2: self.c2.add(&rhs.c2),
        }
    }

    #[inline(always)]
    fn sub(&self, rhs: &Self) -> Self {
        Self {
            c0: self.c0.sub(&rhs.c0),
            c1: self.c1.sub(&rhs.c1),
            c2: self.c2.sub(&rhs.c2),
        }
    }

    #[inline(always)]
    fn double(&self) -> Self {
        Self {
            c0: self.c0.double(),
            c1: self.c1.double(),
            c2: self.c2.double(),
        }
    }

    #[inline(always)]
    fn neg(&self) -> Self {
        Self {
            c0: self.c0.neg(),
            c1: self.c1.neg(),
            c2: self.c2.neg(),
        }
    }

    #[inline(always)]
    fn mul_by_v(&self) -> Self {
        Self {
            c0: self.c2.mul_by_nonresidue(),
            c1: self.c0,
            c2: self.c1,
        }
    }

    /// Schoolbook multiplication in `Fq6` (minimizes `Fq` add/sub count).
    fn mul(&self, rhs: &Self) -> Self {
        let c0 = self
            .c1
            .mul(&rhs.c2)
            .add(&self.c2.mul(&rhs.c1))
            .mul_by_nonresidue()
            .add(&self.c0.mul(&rhs.c0));
        let c1 = self
            .c0
            .mul(&rhs.c1)
            .add(&self.c1.mul(&rhs.c0))
            .add(&self.c2.mul(&rhs.c2).mul_by_nonresidue());
        let c2 = self
            .c0
            .mul(&rhs.c2)
            .add(&self.c1.mul(&rhs.c1))
            .add(&self.c2.mul(&rhs.c0));
        Self { c0, c1, c2 }
    }

    /// Direct squaring in `Fq6` (19 `Fq` add/sub).
    fn square(&self) -> Self {
        let c0 = self
            .c1
            .mul(&self.c2)
            .double()
            .mul_by_nonresidue()
            .add(&self.c0.square());
        let c1 = self
            .c0
            .mul(&self.c1)
            .double()
            .add(&self.c2.square().mul_by_nonresidue());
        let c2 = self.c0.mul(&self.c2).double().add(&self.c1.square());
        Self { c0, c1, c2 }
    }

    /// Schoolbook multiplication by `d0 + d1·v` (20 `Fq` add/sub).
    fn mul_by_01(&self, d0: &Fq2, d1: &Fq2) -> Self {
        let c0 = self.c2.mul(d1).mul_by_nonresidue().add(&self.c0.mul(d0));
        let c1 = self.c0.mul(d1).add(&self.c1.mul(d0));
        let c2 = self.c1.mul(d1).add(&self.c2.mul(d0));
        Self { c0, c1, c2 }
    }

    fn inverse(&self) -> Option<Self> {
        let c0 = self
            .c0
            .square()
            .sub(&self.c1.mul(&self.c2).mul_by_nonresidue());
        let c1 = self
            .c2
            .square()
            .mul_by_nonresidue()
            .sub(&self.c0.mul(&self.c1));
        let c2 = self.c1.square().sub(&self.c0.mul(&self.c2));
        let norm = self
            .c2
            .mul(&c1)
            .add(&self.c1.mul(&c2))
            .mul_by_nonresidue()
            .add(&self.c0.mul(&c0));
        let t = norm.inv()?;
        Some(Self {
            c0: c0.mul(&t),
            c1: c1.mul(&t),
            c2: c2.mul(&t),
        })
    }

    fn frobenius_map_1(&self) -> Self {
        Self {
            c0: self.c0.conjugate(),
            c1: self.c1.conjugate().mul(&FP6_C1_1),
            c2: self.c2.conjugate().mul(&FP6_C2_1),
        }
    }

    fn frobenius_map_2(&self) -> Self {
        Self {
            c0: self.c0,
            c1: self.c1.mul_fp(&BETA),
            c2: self.c2.mul_fp(&FP6_C2_2),
        }
    }

    fn frobenius_map_3(&self) -> Self {
        Self {
            c0: self.c0.conjugate(),
            c1: self.c1.conjugate().mul(&FP6_C1_3),
            c2: self.c2.conjugate().mul(&FP6_C2_3),
        }
    }
}

/// Element of `Fq12 = Fq6[w] / (w² - v)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
struct Fq12 {
    c0: Fq6,
    c1: Fq6,
}

impl Fq12 {
    const ONE: Self = Self {
        c0: Fq6::ONE,
        c1: Fq6::ZERO,
    };

    #[inline(always)]
    fn conjugate(&self) -> Self {
        Self {
            c0: self.c0,
            c1: self.c1.neg(),
        }
    }

    fn mul(&self, rhs: &Self) -> Self {
        let v0 = self.c0.mul(&rhs.c0);
        let v1 = self.c1.mul(&rhs.c1);
        let c0 = v0.add(&v1.mul_by_v());
        let c1 = self
            .c0
            .add(&self.c1)
            .mul(&rhs.c0.add(&rhs.c1))
            .sub(&v0)
            .sub(&v1);
        Self { c0, c1 }
    }

    /// Direct squaring in `Fq12` (`2 Fq6::square + 1 Fq6::mul`, 80 `Fq` add/sub).
    fn square(&self) -> Self {
        let c0 = self.c0.square().add(&self.c1.square().mul_by_v());
        let c1 = self.c0.mul(&self.c1).double();
        Self { c0, c1 }
    }

    /// Granger-Scott cyclotomic squaring tuned for 1-row `MULMOD` (32 `Fq` add/sub).
    /// Callers must only invoke on elements in the cyclotomic subgroup `G_{Φ₆}`.
    fn cyclotomic_square(&self) -> Self {
        #[inline(always)]
        fn fp4_square(a: &Fq2, b: &Fq2) -> (Fq2, Fq2) {
            let c0 = b.square().mul_by_nonresidue().add(&a.square());
            let c1 = a.mul(b).double();
            (c0, c1)
        }

        let r0 = &self.c0.c0;
        let r4 = &self.c0.c1;
        let r3 = &self.c0.c2;
        let r2 = &self.c1.c0;
        let r1 = &self.c1.c1;
        let r5 = &self.c1.c2;

        let (t0, t1) = fp4_square(r0, r1);
        let (t2, t3) = fp4_square(r2, r3);
        let (t4, t5) = fp4_square(r4, r5);

        let z0 = t0.mul_by_3().sub(&r0.double());
        let z1 = t1.mul_by_3().add(&r1.double());
        let z2 = t5.mul_by_nonresidue().mul_by_3().add(&r2.double());
        let z3 = t4.mul_by_3().sub(&r3.double());
        let z4 = t2.mul_by_3().sub(&r4.double());
        let z5 = t3.mul_by_3().add(&r5.double());

        Self {
            c0: Fq6 {
                c0: z0,
                c1: z4,
                c2: z3,
            },
            c1: Fq6 {
                c0: z2,
                c1: z1,
                c2: z5,
            },
        }
    }

    /// Multiply in place by the normalized D-type line `1 + (d3 + d4·v)·w`.
    fn mul_by_134_assign(&mut self, d3: &Fq2, d4: &Fq2) {
        let a_g1 = self.c0.mul_by_01(d3, d4);
        let b_g1 = self.c1.mul_by_01(d3, d4);
        let b_v = b_g1.mul_by_v();
        self.c0 = self.c0.add(&b_v);
        self.c1 = self.c1.add(&a_g1);
    }

    fn inverse(&self) -> Option<Self> {
        let v0 = self.c0.square();
        let v1 = self.c1.square();
        let t = v0.sub(&v1.mul_by_v()).inverse()?;
        Some(Self {
            c0: self.c0.mul(&t),
            c1: self.c1.mul(&t).neg(),
        })
    }

    fn frobenius_map_1(&self) -> Self {
        let c1 = self.c1.frobenius_map_1();
        Self {
            c0: self.c0.frobenius_map_1(),
            c1: Fq6 {
                c0: c1.c0.mul(&FP12_C1_1),
                c1: c1.c1.mul(&FP12_C1_1),
                c2: c1.c2.mul(&FP12_C1_1),
            },
        }
    }

    fn frobenius_map_2(&self) -> Self {
        let c1 = self.c1.frobenius_map_2();
        Self {
            c0: self.c0.frobenius_map_2(),
            c1: Fq6 {
                c0: c1.c0.mul_fp(&FP12_C1_2),
                c1: c1.c1.mul_fp(&FP12_C1_2),
                c2: c1.c2.mul_fp(&FP12_C1_2),
            },
        }
    }

    fn frobenius_map_3(&self) -> Self {
        let c1 = self.c1.frobenius_map_3();
        Self {
            c0: self.c0.frobenius_map_3(),
            c1: Fq6 {
                c0: c1.c0.mul(&FP12_C1_3),
                c1: c1.c1.mul(&FP12_C1_3),
                c2: c1.c2.mul(&FP12_C1_3),
            },
        }
    }
}

/// Twist curve constant `B' = 3 / (9 + u)`.
const B_G2: Fq2 = Fq2 {
    c0: U256([
        0x3267_e6dc_24a1_38e5,
        0xb5b4_c5e5_59db_efa3,
        0x81be_1899_1be0_6ac3,
        0x2b14_9d40_ceb8_aaae,
    ]),
    c1: U256([
        0xe4a2_bd06_85c3_15d2,
        0xa74f_a084_e52d_1852,
        0xcd2c_afad_eed8_fdf4,
        0x0097_13b0_3af0_fed4,
    ]),
};

/// `(9 + u)^((q - 1) / 3)`, used for both `ψ(Q).x` and `Fq6` Frobenius `p`.
const FP6_C1_1: Fq2 = Fq2 {
    c0: U256([
        0x99e3_9557_176f_553d,
        0xb78c_c310_c2c3_330c,
        0x4c0b_ec3c_f559_b143,
        0x2fb3_4798_4f79_11f7,
    ]),
    c1: U256([
        0x1665_d51c_640f_cba2,
        0x32ae_2a1d_0b7c_9dce,
        0x4ba4_cc8b_d75a_0794,
        0x16c9_e550_61eb_ae20,
    ]),
};

/// `(9 + u)^((q - 1) / 2)`, used for `ψ(Q).y`.
const PSI_Y: Fq2 = Fq2 {
    c0: U256([
        0xdc54_0146_71a0_135a,
        0xdbaa_e0ed_a9c9_5998,
        0xdc5e_c698_b6e2_f9b9,
        0x063c_f305_489a_f5dc,
    ]),
    c1: U256([
        0x82d3_7f63_2623_b0e3,
        0x2180_7dc9_8fa2_5bd2,
        0x0704_b5a7_ec79_6f2b,
        0x07c0_3cbc_ac41_049a,
    ]),
};

const FP6_C1_3: Fq2 = Fq2 {
    c0: U256([
        0x7b74_6ee8_7bdc_fb6d,
        0x805f_fd3d_5d69_42d3,
        0xbaff_1c77_959f_25ac,
        0x0856_e078_b755_ef0a,
    ]),
    c1: U256([
        0x380c_ab2b_aaa5_86de,
        0x0fdf_31bf_98ff_2631,
        0xa9f3_0e6d_ec26_094f,
        0x04f1_de41_b3d1_766f,
    ]),
};

const FP6_C2_1: Fq2 = Fq2 {
    c0: U256([
        0x848a_1f55_921e_a762,
        0xd333_65f7_be94_ec72,
        0x80f3_c0b7_5a18_1e84,
        0x05b5_4f5e_64ee_a801,
    ]),
    c1: U256([
        0xc13b_4711_cd2b_8126,
        0x3685_d2ea_1bde_c763,
        0x9f3a_80b0_3b0b_1c92,
        0x2c14_5edb_e7fd_8aee,
    ]),
};

const FP6_C2_2: U256 = U256([
    0x5763_4731_77ff_fffe,
    0xd4f2_63f1_acdb_5c4f,
    0x59e2_6bce_a0d4_8bac,
    0x0000_0000_0000_0000,
]);

const FP6_C2_3: Fq2 = Fq2 {
    c0: U256([
        0x0e1a_92bc_3ccb_f066,
        0xe633_0945_75b0_6bcb,
        0x19be_e0f7_b5b2_444e,
        0x0bc5_8c66_11c0_8dab,
    ]),
    c1: U256([
        0x5fe3_ed9d_730c_239f,
        0xa44a_9e08_737f_96e5,
        0xfeb0_f6ef_0cd2_1d04,
        0x23d5_e999_e191_0a12,
    ]),
};

const FP12_C1_1: Fq2 = Fq2 {
    c0: U256([
        0xd60b_35da_dcc9_e470,
        0x5c52_1e08_292f_2176,
        0xe8b9_9fdd_76e6_8b60,
        0x1284_b71c_2865_a7df,
    ]),
    c1: U256([
        0xca5c_f05f_80f3_62ac,
        0x7479_9277_8eee_c7e5,
        0xa632_7cfe_1215_0b8e,
        0x2469_96f3_b4fa_e7e6,
    ]),
};

const FP12_C1_2: U256 = U256([
    0xe4bd_44e5_607c_fd49,
    0xc28f_069f_bb96_6e3d,
    0x5e6d_d9e7_e0ac_ccb0,
    0x3064_4e72_e131_a029,
]);

const FP12_C1_3: Fq2 = Fq2 {
    c0: U256([
        0xe86f_7d39_1ed4_a67f,
        0x894c_b38d_be55_d24a,
        0xefe9_608c_d0ac_aa90,
        0x19dc_81cf_cc82_e4bb,
    ]),
    c1: U256([
        0x7694_aa2b_f4c0_c101,
        0x7f03_a5e3_97d4_39ec,
        0x06cb_eee3_3576_139d,
        0x00ab_f8b6_0be7_7d73,
    ]),
};

/// Finite affine point on `E'(Fq2): y² = x³ + 3 / (9 + u)`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct G2Affine {
    pub(super) x: Fq2,
    pub(super) y: Fq2,
}

/// Affine Miller-loop line `(λ, μ = λ·x - y)` for a D-type twist.
/// Evaluated at `P = (x_P, y_P)` as `1 + ((-x_P/y_P)·λ + (1/y_P)·μ·v)·w`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(super) struct EllCoeff {
    pub(super) lam: Fq2,
    pub(super) mu: Fq2,
}

#[inline]
fn psi(q: G2Affine) -> G2Affine {
    G2Affine {
        x: q.x.conjugate().mul(&FP6_C1_1),
        y: q.y.conjugate().mul(&PSI_Y),
    }
}

/// `ψ²(x, y) = (β·x, −y)` on `E'(Fq2)`, since `PSI_X·conj(PSI_X) = β` and
/// `PSI_Y·conj(PSI_Y) = −1`.
#[inline]
fn psi2(q: G2Affine) -> G2Affine {
    G2Affine {
        x: q.x.mul_fp(&BETA),
        y: q.y.neg(),
    }
}

#[inline]
fn psi3(q: G2Affine) -> G2Affine {
    psi(psi2(q))
}

#[inline]
fn g2_neg(q: G2Affine) -> G2Affine {
    G2Affine {
        x: q.x,
        y: q.y.neg(),
    }
}

fn g2_double_checked(p: G2Affine) -> Option<G2Affine> {
    let inv = p.y.double().inv()?;
    let lam = p.x.square().mul_by_3().mul(&inv);
    let x3 = lam.square().sub(&p.x.double());
    let y3 = lam.mul(&p.x.sub(&x3)).sub(&p.y);
    Some(G2Affine { x: x3, y: y3 })
}

fn g2_add_checked(a: Option<G2Affine>, b: Option<G2Affine>) -> Option<G2Affine> {
    let (Some(p), Some(q)) = (a, b) else {
        return a.or(b);
    };
    let dx = q.x.sub(&p.x);
    let dy = q.y.sub(&p.y);
    if dx.is_zero() {
        return if dy.is_zero() {
            g2_double_checked(p)
        } else {
            None
        };
    }
    let inv = dx.inv()?;
    let lam = dy.mul(&inv);
    let x3 = lam.square().sub(&p.x).sub(&q.x);
    let y3 = lam.mul(&p.x.sub(&x3)).sub(&p.y);
    Some(G2Affine { x: x3, y: y3 })
}

/// `[x]Q` on `E'(Fq2)` using width-4 wNAF. Handles untrusted cofactor points
/// whose small odd multiples may hit infinity.
fn g2_mul_x(q: G2Affine) -> Option<G2Affine> {
    let twice = g2_double_checked(q);
    let mut odd = [None; 4];
    odd[0] = Some(q);
    for i in 1..4 {
        odd[i] = g2_add_checked(odd[i - 1], twice);
    }
    let mut acc = odd[0];
    for &digit in X_WNAF4[..62].iter().rev() {
        acc = acc.and_then(g2_double_checked);
        if digit != 0 {
            let idx = (digit.unsigned_abs() >> 1) as usize;
            let term = if digit < 0 {
                odd[idx].map(g2_neg)
            } else {
                odd[idx]
            };
            acc = g2_add_checked(acc, term);
        }
    }
    acc
}

/// Checks `[x + 1]Q + ψ([x]Q) + ψ²([x]Q) == ψ³([2x]Q)` on `E'(Fq2)`
/// (Dai et al., ePrint 2022/348 §4.1).
///
/// Soundness: `ψ² - t·ψ + q = 0` holds on all of `E'(Fq2)`. Reducing
/// `E(ψ) = (x + 1) + x·ψ + x·ψ² - 2x·ψ³` mod `(ψ² - t·ψ + q)` gives an
/// endomorphism whose norm satisfies `r | N(E)` and `gcd(N(E), h_2) = 1`
/// (so `gcd(N(E), r·h_2) = r`), and `E(q) ≡ 0 (mod r)` on `G2`. Thus
/// `ker(E) ∩ E'(Fq2) = G2`.
fn is_in_g2_subgroup(q: G2Affine) -> bool {
    let xq = g2_mul_x(q);
    let lhs = g2_add_checked(
        g2_add_checked(g2_add_checked(xq, Some(q)), xq.map(psi)),
        xq.map(psi2),
    );
    let rhs = xq.and_then(g2_double_checked).map(psi3);
    lhs == rhs
}

/// Parses a 128-byte EIP-197 G2 encoding with REVM's checks and error order.
fn read_g2(bytes: &[u8; 128]) -> Result<Option<G2Affine>, PrecompileHalt> {
    // EIP-197 puts each Fq2 imaginary component before its real component.
    let xi = read_fq(&bytes[..32])?;
    let xr = read_fq(&bytes[32..64])?;
    let yi = read_fq(&bytes[64..96])?;
    let yr = read_fq(&bytes[96..128])?;
    let x = Fq2 { c0: xr, c1: xi };
    let y = Fq2 { c0: yr, c1: yi };
    if x.is_zero() && y.is_zero() {
        return Ok(None);
    }
    let rhs = x.square().mul(&x).add(&B_G2);
    if y.square() != rhs {
        return Err(PrecompileHalt::Bn254AffineGFailedToCreate);
    }
    let point = G2Affine { x, y };
    if !is_in_g2_subgroup(point) {
        return Err(PrecompileHalt::Bn254AffineGFailedToCreate);
    }
    Ok(Some(point))
}

/// Computes the 87 affine `(λ, μ)` line coefficients for a prime-order `Q ∈ G2 \ {O}`.
///
/// Every intermediate multiple `[k]Q` has `1 ≤ k ≤ 6x + 2 < r/2`, and the two
/// Frobenius points are `[6x²]Q` and `[36x³ + 18x² + 6x + 1]Q`, so no tangent
/// or chord denominator vanishes.
pub(super) fn prepare_g2(q: G2Affine) -> Vec<EllCoeff> {
    let mut coeffs = Vec::with_capacity(NUM_LINES);
    let mut t = q;
    let neg_q = g2_neg(q);

    #[inline]
    fn double_step(t: &mut G2Affine) -> EllCoeff {
        let inv = t.y.double().inv().unwrap_or(Fq2::ZERO);
        let lam = t.x.square().mul_by_3().mul(&inv);
        let mu = lam.mul(&t.x).sub(&t.y);
        let x3 = lam.square().sub(&t.x.double());
        let y3 = lam.mul(&t.x.sub(&x3)).sub(&t.y);
        *t = G2Affine { x: x3, y: y3 };
        EllCoeff { lam, mu }
    }

    #[inline]
    fn add_step(t: &mut G2Affine, r: G2Affine, update: bool) -> EllCoeff {
        let inv = t.x.sub(&r.x).inv().unwrap_or(Fq2::ZERO);
        let lam = t.y.sub(&r.y).mul(&inv);
        let mu = lam.mul(&r.x).sub(&r.y);
        if update {
            let x3 = lam.square().sub(&t.x).sub(&r.x);
            let y3 = lam.mul(&t.x.sub(&x3)).sub(&t.y);
            *t = G2Affine { x: x3, y: y3 };
        }
        EllCoeff { lam, mu }
    }

    for &bit in ATE_LOOP_COUNT[..64].iter().rev() {
        coeffs.push(double_step(&mut t));
        match bit {
            1 => coeffs.push(add_step(&mut t, q, true)),
            -1 => coeffs.push(add_step(&mut t, neg_q, true)),
            _ => {}
        }
    }

    let q1 = psi(q);
    // `-ψ²(Q) = (β·Q.x, Q.y)` since `ψ²(Q) = (β·Q.x, −Q.y)`.
    let q2 = G2Affine {
        x: q.x.mul_fp(&BETA),
        y: q.y,
    };
    coeffs.push(add_step(&mut t, q1, true));
    coeffs.push(add_step(&mut t, q2, false));
    debug_assert_eq!(coeffs.len(), NUM_LINES);
    coeffs
}

struct G1Prepared {
    xp: U256,
    yp: U256,
}

impl G1Prepared {
    /// Precomputes `(-x / y, 1 / y)` for a finite G1 point (where `y ≠ 0`),
    /// optionally negating `y` when paired with a negated cached G2 point
    /// (`e(P, -Q) = e(-P, Q)`).
    #[inline]
    fn from_g1(p: g1::Affine, negate: bool) -> Self {
        let mut s0 = MaybeUninit::uninit();
        let mut s1 = MaybeUninit::uninit();
        let y = if negate {
            mulmod_out(&p.y, &Q_MINUS_1, &mut s0)
        } else {
            &p.y
        };
        let y_inv = invmod_out(y, &mut s1);
        let neg_x = mulmod_out(&p.x, &Q_MINUS_1, &mut s0);
        Self {
            xp: mulmod(neg_x, y_inv),
            yp: *y_inv,
        }
    }
}

fn multi_miller_loop(pairs: &[(G1Prepared, &[EllCoeff])]) -> Fq12 {
    let (first_p, first_coeffs) = &pairs[0];
    let c0 = &first_coeffs[0];
    let mut f = Fq12 {
        c0: Fq6::ONE,
        c1: Fq6 {
            c0: c0.lam.mul_fp(&first_p.xp),
            c1: c0.mu.mul_fp(&first_p.yp),
            c2: Fq2::ZERO,
        },
    };
    for (p, coeffs) in &pairs[1..] {
        let c = &coeffs[0];
        let d3 = c.lam.mul_fp(&p.xp);
        let d4 = c.mu.mul_fp(&p.yp);
        f.mul_by_134_assign(&d3, &d4);
    }
    // `ATE_LOOP_COUNT[63] == 1`, so iteration 64 always executes an add step.
    for (p, coeffs) in pairs {
        let c = &coeffs[1];
        let d3 = c.lam.mul_fp(&p.xp);
        let d4 = c.mu.mul_fp(&p.yp);
        f.mul_by_134_assign(&d3, &d4);
    }

    let mut idx = 2usize;
    for i in (1..ATE_LOOP_COUNT.len() - 1).rev() {
        f = f.square();
        for (p, coeffs) in pairs {
            let c = &coeffs[idx];
            let d3 = c.lam.mul_fp(&p.xp);
            let d4 = c.mu.mul_fp(&p.yp);
            f.mul_by_134_assign(&d3, &d4);
        }
        idx += 1;

        if ATE_LOOP_COUNT[i - 1] != 0 {
            for (p, coeffs) in pairs {
                let c = &coeffs[idx];
                let d3 = c.lam.mul_fp(&p.xp);
                let d4 = c.mu.mul_fp(&p.yp);
                f.mul_by_134_assign(&d3, &d4);
            }
            idx += 1;
        }
    }

    for _ in 0..2 {
        for (p, coeffs) in pairs {
            let c = &coeffs[idx];
            let d3 = c.lam.mul_fp(&p.xp);
            let d4 = c.mu.mul_fp(&p.yp);
            f.mul_by_134_assign(&d3, &d4);
        }
        idx += 1;
    }

    debug_assert_eq!(idx, NUM_LINES);
    f
}

/// Computes `f^(-x)` for `f` in the cyclotomic subgroup using width-4 wNAF.
fn exp_by_neg_x(f: &Fq12) -> Fq12 {
    let a = f.conjugate();
    let a2 = a.cyclotomic_square();
    let a3 = a2.mul(&a);
    let a5 = a3.mul(&a2);
    let a7 = a5.mul(&a2);
    let odd = [a, a3, a5, a7];

    let mut res = odd[0];
    for &digit in X_WNAF4[..62].iter().rev() {
        res = res.cyclotomic_square();
        if digit != 0 {
            let idx = (digit.unsigned_abs() >> 1) as usize;
            res = if digit < 0 {
                let c = odd[idx].conjugate();
                res.mul(&c)
            } else {
                res.mul(&odd[idx])
            };
        }
    }
    res
}

/// Easy part `(q⁶ − 1)(q² + 1)` followed by Fuentes-Castañeda hard part.
fn final_exponentiation_is_one(f: &Fq12) -> bool {
    let Some(f_inv) = f.inverse() else {
        return false;
    };
    let mut r = f.conjugate().mul(&f_inv);
    r = r.frobenius_map_2().mul(&r);

    let y0 = exp_by_neg_x(&r);
    let y1 = y0.cyclotomic_square();
    let y2 = y1.cyclotomic_square();
    let y3 = y2.mul(&y1);
    let y4 = exp_by_neg_x(&y3);
    let y5 = y4.cyclotomic_square();
    let y6 = exp_by_neg_x(&y5);
    let y3_inv = y3.conjugate();
    let y6_inv = y6.conjugate();
    let y7 = y6_inv.mul(&y4);
    let y8 = y7.mul(&y3_inv);
    let y9 = y8.mul(&y1);
    let y10 = y8.mul(&y4);
    let y11 = y10.mul(&r);
    let y12 = y9.frobenius_map_1();
    let y13 = y12.mul(&y11);
    let y14 = y8.frobenius_map_2().mul(&y13);
    let y15 = r.conjugate().mul(&y9).frobenius_map_3();
    let y16 = y15.mul(&y14);

    y16 == Fq12::ONE
}

struct Entry {
    x_bytes: [u8; 64],
    y_bytes: [u8; 64],
    neg_y_bytes: [u8; 64],
    prepared: Vec<EllCoeff>,
}

#[derive(Clone, Copy)]
enum G2Source {
    Generator,
    Cached(usize),
    Extra(usize),
}

#[derive(Default)]
struct Cache {
    entries: Vec<Entry>,
    next: usize,
}

impl Cache {
    fn check(&mut self, pairs: &[(&[u8], &[u8])]) -> Result<bool, PrecompileHalt> {
        let mut prepared_pairs: Vec<(G1Prepared, G2Source)> = Vec::with_capacity(pairs.len());
        let mut extra: Vec<Vec<EllCoeff>> = Vec::new();
        let mut pinned: u16 = 0;

        for (a, b) in pairs {
            let p1 = g1::read_point(a)?;
            let b_arr: &[u8; 128] = &b.as_chunks::<128>().0[0];
            let x_slice = &b_arr[..64];
            let y_slice = &b_arr[64..];

            if let Some((source, negate)) = self.lookup(x_slice, y_slice) {
                if let Some(p) = p1 {
                    if let G2Source::Cached(idx) = source {
                        pinned |= 1u16 << idx;
                    }
                    prepared_pairs.push((G1Prepared::from_g1(p, negate), source));
                }
                continue;
            }

            // Always validate G2 even when G1 is infinity.
            let p2 = read_g2(b_arr)?;
            let (Some(p), Some(q)) = (p1, p2) else {
                continue;
            };
            let coeffs = prepare_g2(q);
            let source = self.insert(x_slice, y_slice, q.y, coeffs, &mut pinned, &mut extra);
            prepared_pairs.push((G1Prepared::from_g1(p, false), source));
        }

        if prepared_pairs.is_empty() {
            return Ok(true);
        }

        let refs: Vec<(G1Prepared, &[EllCoeff])> = prepared_pairs
            .into_iter()
            .map(|(p, src)| {
                let slice: &[EllCoeff] = match src {
                    G2Source::Generator => &pairing_generator::COEFFS,
                    G2Source::Cached(i) => &self.entries[i].prepared,
                    G2Source::Extra(i) => &extra[i],
                };
                (p, slice)
            })
            .collect();

        let miller = multi_miller_loop(&refs);
        Ok(final_exponentiation_is_one(&miller))
    }

    fn lookup(&self, x_slice: &[u8], y_slice: &[u8]) -> Option<(G2Source, bool)> {
        if x_slice == pairing_generator::X_BYTES {
            if y_slice == pairing_generator::Y_BYTES {
                return Some((G2Source::Generator, false));
            }
            if y_slice == pairing_generator::NEG_Y_BYTES {
                return Some((G2Source::Generator, true));
            }
        }
        for (i, entry) in self.entries.iter().enumerate() {
            if x_slice == entry.x_bytes {
                if y_slice == entry.y_bytes {
                    return Some((G2Source::Cached(i), false));
                }
                if y_slice == entry.neg_y_bytes {
                    return Some((G2Source::Cached(i), true));
                }
            }
        }
        None
    }

    fn insert(
        &mut self,
        x_slice: &[u8],
        y_slice: &[u8],
        y: Fq2,
        prepared: Vec<EllCoeff>,
        pinned: &mut u16,
        extra: &mut Vec<Vec<EllCoeff>>,
    ) -> G2Source {
        let mut x_bytes = [0u8; 64];
        x_bytes.copy_from_slice(x_slice);
        let mut y_bytes = [0u8; 64];
        y_bytes.copy_from_slice(y_slice);
        let neg_y = y.neg();
        let mut neg_y_bytes = [0u8; 64];
        write_words(&neg_y.c1, &mut neg_y_bytes[..32]);
        write_words(&neg_y.c0, &mut neg_y_bytes[32..]);

        if self.entries.len() < CACHE_CAPACITY {
            let idx = self.entries.len();
            self.entries.push(Entry {
                x_bytes,
                y_bytes,
                neg_y_bytes,
                prepared,
            });
            *pinned |= 1u16 << idx;
            return G2Source::Cached(idx);
        }

        for offset in 0..CACHE_CAPACITY {
            let slot = (self.next + offset) % CACHE_CAPACITY;
            if (*pinned & (1u16 << slot)) == 0 {
                self.entries[slot] = Entry {
                    x_bytes,
                    y_bytes,
                    neg_y_bytes,
                    prepared,
                };
                self.next = (slot + 1) % CACHE_CAPACITY;
                *pinned |= 1u16 << slot;
                return G2Source::Cached(slot);
            }
        }

        let idx = extra.len();
        extra.push(prepared);
        G2Source::Extra(idx)
    }
}

#[cfg(not(target_arch = "riscv64"))]
std::thread_local! {
    static CACHE: core::cell::RefCell<Cache> = core::cell::RefCell::default();
}

#[cfg(target_arch = "riscv64")]
static mut CACHE: Cache = Cache {
    entries: Vec::new(),
    next: 0,
};

fn with_cache<T>(f: impl FnOnce(&mut Cache) -> T) -> T {
    #[cfg(not(target_arch = "riscv64"))]
    {
        CACHE.with_borrow_mut(f)
    }
    #[cfg(target_arch = "riscv64")]
    // SAFETY: the guest has one hart, no interrupts, and no reentrant pairing calls.
    unsafe {
        f(&mut *core::ptr::addr_of_mut!(CACHE))
    }
}

/// EIP-197 `ecPairing` on `(G1, G2)` 64-byte / 128-byte slice pairs.
pub(crate) fn check(pairs: &[(&[u8], &[u8])]) -> Result<bool, PrecompileHalt> {
    with_cache(|cache| cache.check(pairs))
}

#[cfg(test)]
mod tests;
