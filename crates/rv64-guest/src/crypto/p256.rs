use alloy_primitives::U256;
#[cfg(target_arch = "riscv64")]
use core::{arch::asm, mem::MaybeUninit};
#[cfg(target_arch = "riscv64")]
use secp256k1_xbigint::U256 as AlignedWords;

const BASE: u32 = 2;
const ORDER: u32 = 3;

// Xbigint slots 2 and 3, in little-endian limbs.
const P: U256 = U256::from_limbs([
    0xffff_ffff_ffff_ffff,
    0x0000_0000_ffff_ffff,
    0,
    0xffff_ffff_0000_0001,
]);
const N: U256 = U256::from_limbs([
    0xf3b9_cac2_fc63_2551,
    0xbce6_faad_a717_9e84,
    0xffff_ffff_ffff_ffff,
    0xffff_ffff_0000_0000,
]);

#[cfg(target_arch = "riscv64")]
const fn word(slot: u32, inverse: bool) -> u32 {
    let index = 2 * slot + inverse as u32;
    ((0x62 + index / 8) << 25) | ((index % 8) << 12) | 0x0b
}

#[cfg(not(target_arch = "riscv64"))]
fn modulus(slot: u32) -> U256 {
    match slot {
        BASE => P,
        ORDER => N,
        _ => unreachable!("P-256 uses only Xbigint slots 2 and 3"),
    }
}

#[inline]
fn mul_mod<const SLOT: u32>(a: U256, b: U256) -> U256 {
    #[cfg(target_arch = "riscv64")]
    {
        let lhs = AlignedWords(*a.as_limbs());
        let rhs = AlignedWords(*b.as_limbs());
        let mut out = MaybeUninit::<AlignedWords>::uninit();
        // SAFETY: Xbigint reads the two aligned operands and writes all four output words.
        unsafe {
            asm!(
                ".word {word}",
                word = const word(SLOT, false),
                in("a0") &lhs,
                in("a1") &rhs,
                in("a2") out.as_mut_ptr(),
                options(nostack),
            );
            U256::from_limbs(out.assume_init().0)
        }
    }
    #[cfg(not(target_arch = "riscv64"))]
    a.mul_mod(b, modulus(SLOT))
}

// Callers check that the input is nonzero and below the slot's prime.
#[inline]
fn inv_mod<const SLOT: u32>(value: U256) -> U256 {
    debug_assert!(!value.is_zero());
    #[cfg(target_arch = "riscv64")]
    {
        let operand = AlignedWords(*value.as_limbs());
        let mut out = MaybeUninit::<AlignedWords>::uninit();
        // SAFETY: Xbigint reads a nonzero aligned operand and writes all four output words.
        unsafe {
            asm!(
                ".word {word}",
                word = const word(SLOT, true),
                in("a0") &operand,
                in("a1") out.as_mut_ptr(),
                options(nostack),
            );
            U256::from_limbs(out.assume_init().0)
        }
    }
    #[cfg(not(target_arch = "riscv64"))]
    value
        .inv_mod(modulus(SLOT))
        .expect("nonzero prime-field element")
}

/// A canonical element of the P-256 base field.
#[derive(Clone, Copy)]
struct Fp(U256);

impl Fp {
    const ZERO: Self = Self(U256::ZERO);
    const ONE: Self = Self(U256::ONE);
    const B: Self = Self(U256::from_limbs([
        0x3bce_3c3e_27d2_604b,
        0x651d_06b0_cc53_b0f6,
        0xb3eb_bd55_7698_86bc,
        0x5ac6_35d8_aa3a_93e7,
    ]));

    #[inline]
    fn is_zero(self) -> bool {
        self.0.is_zero()
    }

    #[inline]
    fn add(self, rhs: Self) -> Self {
        let (sum, carry) = self.0.overflowing_add(rhs.0);
        let (reduced, borrow) = sum.overflowing_sub(P);
        Self(if carry || !borrow { reduced } else { sum })
    }

    #[inline]
    fn sub(self, rhs: Self) -> Self {
        let (diff, borrow) = self.0.overflowing_sub(rhs.0);
        Self(if borrow { diff.wrapping_add(P) } else { diff })
    }

    #[inline]
    fn mul(self, rhs: Self) -> Self {
        Self(mul_mod::<BASE>(self.0, rhs.0))
    }

    #[inline]
    fn square(self) -> Self {
        self.mul(self)
    }

    #[inline]
    fn double(self) -> Self {
        self.add(self)
    }

    #[inline]
    fn triple(self) -> Self {
        self.double().add(self)
    }

    #[inline]
    fn quadruple(self) -> Self {
        self.double().double()
    }
}

#[derive(Clone, Copy)]
struct Affine {
    x: Fp,
    y: Fp,
}

impl Affine {
    const GENERATOR: Self = Self {
        x: Fp(U256::from_limbs([
            0xf4a1_3945_d898_c296,
            0x7703_7d81_2deb_33a0,
            0xf8bc_e6e5_63a4_40f2,
            0x6b17_d1f2_e12c_4247,
        ])),
        y: Fp(U256::from_limbs([
            0xcbb6_4068_37bf_51f5,
            0x2bce_3357_6b31_5ece,
            0x8ee7_eb4a_7c0f_9e16,
            0x4fe3_42e2_fe1a_7f9b,
        ])),
    };

    fn from_bytes(bytes: &[u8; 64]) -> Option<Self> {
        let (x, y) = read_pair(bytes);
        if x >= P || y >= P {
            return None;
        }
        let (x, y) = (Fp(x), Fp(y));
        // P-256 has cofactor one. The curve equation excludes the (0, 0)
        // encoding of infinity and suffices to check subgroup membership.
        let rhs = x.square().mul(x).sub(x.triple()).add(Fp::B);
        (y.square().0 == rhs.0).then_some(Self { x, y })
    }
}

#[derive(Clone, Copy)]
struct Jacobian {
    x: Fp,
    y: Fp,
    z: Fp,
}

impl Jacobian {
    const INFINITY: Self = Self {
        x: Fp::ONE,
        y: Fp::ONE,
        z: Fp::ZERO,
    };

    fn from_affine(point: Affine) -> Self {
        Self {
            x: point.x,
            y: point.y,
            z: Fp::ONE,
        }
    }

    fn double(self) -> Self {
        if self.z.is_zero() {
            return self;
        }
        // Jacobian doubling for the curve coefficient a = -3.
        // alpha = 3X² - 3Z⁴ is the tangent numerator.
        let delta = self.z.square();
        let gamma = self.y.square();
        let beta = self.x.mul(gamma);
        let alpha = self.x.sub(delta).mul(self.x.add(delta)).triple();
        let four_beta = beta.quadruple();
        let x = alpha.square().sub(four_beta.double());
        let y = alpha
            .mul(four_beta.sub(x))
            .sub(gamma.square().quadruple().double());
        let z = self.y.add(self.z).square().sub(gamma).sub(delta);
        Self { x, y, z }
    }

    fn add_affine(self, rhs: Affine) -> Self {
        if self.z.is_zero() {
            return Self::from_affine(rhs);
        }
        // Express the affine point with the same Z as self. h and r
        // are the denominator and numerator of the secant at that scale.
        let z2 = self.z.square();
        let h = rhs.x.mul(z2).sub(self.x);
        let r = rhs.y.mul(z2).mul(self.z).sub(self.y);
        if h.is_zero() {
            return if r.is_zero() {
                self.double()
            } else {
                Self::INFINITY
            };
        }
        let h2 = h.square();
        let h3 = h2.mul(h);
        let v = self.x.mul(h2);
        let x = r.square().sub(h3).sub(v.double());
        let y = r.mul(v.sub(x)).sub(self.y.mul(h3));
        let z = self.z.mul(h);
        Self { x, y, z }
    }

    fn z_inverse(self) -> Option<Fp> {
        if self.z.is_zero() {
            None
        } else if self.z.0 == U256::ONE {
            Some(Fp::ONE)
        } else {
            Some(Fp(inv_mod::<BASE>(self.z.0)))
        }
    }

    fn to_affine(self) -> Option<Affine> {
        let z_inv = self.z_inverse()?;
        let z_inv2 = z_inv.square();
        Some(Affine {
            x: self.x.mul(z_inv2),
            y: self.y.mul(z_inv2).mul(z_inv),
        })
    }

    fn affine_x(self) -> Option<Fp> {
        Some(self.x.mul(self.z_inverse()?.square()))
    }
}

fn read_pair(bytes: &[u8; 64]) -> (U256, U256) {
    let (first, second) = bytes.split_at(32);
    (
        U256::from_be_bytes(<[u8; 32]>::try_from(first).unwrap()),
        U256::from_be_bytes(<[u8; 32]>::try_from(second).unwrap()),
    )
}

// Interleave the two scalar multiplications, using G + Q when both bits
// are set. The inputs are public, so the ladder may branch on their bits.
fn linear_combination(u1: U256, u2: U256, q: Affine) -> Jacobian {
    let generator = Affine::GENERATOR;
    let both = Jacobian::from_affine(generator).add_affine(q).to_affine();
    let mut result = Jacobian::INFINITY;
    for bit in (0..256).rev() {
        result = result.double();
        let next = match (u1.bit(bit), u2.bit(bit)) {
            (false, false) => None,
            (true, false) => Some(generator),
            (false, true) => Some(q),
            (true, true) => both,
        };
        if let Some(point) = next {
            result = result.add_affine(point);
        }
    }
    result
}

pub(crate) fn verify_signature(msg: &[u8; 32], sig: &[u8; 64], pk: &[u8; 64]) -> bool {
    let (r, s) = read_pair(sig);
    if r.is_zero() || r >= N || s.is_zero() || s >= N {
        return false;
    }
    let Some(q) = Affine::from_bytes(pk) else {
        return false;
    };

    // Either half of the scalar range is valid for s. MULMOD also reduces
    // the 256-bit message integer, which may exceed the group order.
    let s_inv = inv_mod::<ORDER>(s);
    let u1 = mul_mod::<ORDER>(U256::from_be_bytes(*msg), s_inv);
    let u2 = mul_mod::<ORDER>(r, s_inv);
    let Some(x) = linear_combination(u1, u2, q).affine_x() else {
        return false;
    };
    // Compare r to x mod n. Since p < 2n, one subtraction suffices.
    let x = x.0;
    let reduced_x = if x >= N { x.wrapping_sub(N) } else { x };
    r == reduced_x
}

#[cfg(test)]
mod tests;
