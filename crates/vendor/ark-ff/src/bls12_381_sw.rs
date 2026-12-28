//! Software BLS12-381 Fq and Fq2 acceleration:
//! - Hand-written RV64IM assembly (`rv64_bls12_381.S`) on `riscv64` for Fq
//!   add/sub/double/neg/mul/square/sum_of_products::<2>/from_mont/inverse and Fq2 mul/square.
//! - Shared `#[inline(never)]` inversion and square-root hooks (`fq_inv_mont`, `fq2_inv`,
//!   `fq_sqrt`, `fq2_sqrt`) using Pornin 62-bit binary GCD and a 5-bit sliding-window
//!   `(p - 3) / 4` chain.

use crate::fields::models::fp::{Fp, FpConfig};
use crate::fields::models::quadratic_extension::{QuadExtConfig, QuadExtField};
use crate::{AdditiveGroup, BigInt, Field, PrimeField, Zero};
use core::marker::PhantomData;

pub(crate) const LIMBS: usize = 6;

pub(crate) const MODULUS: [u64; LIMBS] = [
    0xb9fe_ffff_ffff_aaab,
    0x1eab_fffe_b153_ffff,
    0x6730_d2a0_f6b0_f624,
    0x6477_4b84_f385_12bf,
    0x4b1b_a7b6_434b_acd7,
    0x1a01_11ea_397f_e69a,
];

/// `-p^{-1} mod 2^64`.
#[cfg(not(target_arch = "riscv64"))]
const INV: u64 = 0x89f3_fffc_fffc_fffd;

/// `R^2 mod p = 2^768 mod p`.
#[cfg(not(target_arch = "riscv64"))]
const R2: [u64; LIMBS] = [
    0xf4df_1f34_1c34_1746,
    0x0a76_e6a6_09d1_04f1,
    0x8de5_476c_4c95_b6d5,
    0x67eb_88a9_939d_83c0,
    0x9a79_3e85_b519_952d,
    0x1198_8fe5_92ca_e3aa,
];

/// `-1` in Montgomery form (`(p - R) mod p`).
const MINUS_ONE: [u64; LIMBS] = [
    0x43f5_ffff_fffc_aaae,
    0x32b7_fff2_ed47_fffd,
    0x07e8_3a49_a2e9_9d69,
    0xeca8_f331_8332_bb7a,
    0xef14_8d1e_a0f4_c069,
    0x040a_b326_3eff_0206,
];

/// `(p + 1) / 2` in canonical integer form, i.e., `2^{-1} mod p`.
const TWO_INV_CANON: [u64; LIMBS] = [
    0xdcff_7fff_ffff_d556,
    0x0f55_ffff_58a9_ffff,
    0xb398_6950_7b58_7b12,
    0xb23b_a5c2_79c2_895f,
    0x258d_d3db_21a5_d66b,
    0x0d00_88f5_1cbf_f34d,
];

pub(crate) const fn is_modulus(limbs: &[u64]) -> bool {
    if limbs.len() != LIMBS {
        return false;
    }
    let mut i = 0;
    while i < LIMBS {
        if limbs[i] != MODULUS[i] {
            return false;
        }
        i += 1;
    }
    true
}

pub(crate) const fn is_minus_one(limbs: &[u64]) -> bool {
    if limbs.len() != LIMBS {
        return false;
    }
    let mut i = 0;
    while i < LIMBS {
        if limbs[i] != MINUS_ONE[i] {
            return false;
        }
        i += 1;
    }
    true
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn limbs6<const N: usize>(limbs: &[u64; N]) -> Option<&[u64; LIMBS]> {
    limbs.as_slice().try_into().ok()
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
fn limbs6_mut<const N: usize>(limbs: &mut [u64; N]) -> Option<&mut [u64; LIMBS]> {
    limbs.as_mut_slice().try_into().ok()
}

#[inline(always)]
fn bigint_from_limbs6<const N: usize>(limbs: [u64; LIMBS]) -> BigInt<N> {
    let mut out = [0u64; N];
    if let Some(dst) = out.get_mut(..LIMBS) {
        dst.copy_from_slice(&limbs);
    }
    BigInt(out)
}

#[cfg(target_arch = "riscv64")]
pub mod rv64 {
    use core::mem::MaybeUninit;

    #[expect(
        unsafe_code,
        reason = "embed RV64IM BLS12-381 Fq and Fq2 assembly kernels"
    )]
    mod asm {
        core::arch::global_asm!(include_str!("rv64_bls12_381.S"));
    }

    extern "C" {
        fn jeth_bls12_381_fq_add(out: *mut u64, a: *const u64, b: *const u64);
        fn jeth_bls12_381_fq_sub(out: *mut u64, a: *const u64, b: *const u64);
        fn jeth_bls12_381_fq_double(out: *mut u64, a: *const u64);
        fn jeth_bls12_381_fq_neg(out: *mut u64, a: *const u64);
        fn jeth_bls12_381_fq_mul(out: *mut u64, a: *const u64, b: *const u64);
        fn jeth_bls12_381_fq_square(out: *mut u64, a: *const u64);
        fn jeth_bls12_381_fq_from_mont(out: *mut u64, a: *const u64);
        fn jeth_bls12_381_fq_sop2(
            out: *mut u64,
            a0: *const u64,
            a1: *const u64,
            b0: *const u64,
            b1: *const u64,
        );
        fn jeth_bls12_381_fq2_mul(
            out_c0: *mut u64,
            out_c1: *mut u64,
            a0: *const u64,
            a1: *const u64,
            b0: *const u64,
            b1: *const u64,
        );
        fn jeth_bls12_381_fq2_square(
            out_c0: *mut u64,
            out_c1: *mut u64,
            a0: *const u64,
            a1: *const u64,
        );
        fn jeth_bls12_381_fq6_mul(
            out: *const *mut u64,
            a: *const *const u64,
            b: *const *const u64,
        );
        fn jeth_bls12_381_fq6_mul_by_12(
            out: *const *mut u64,
            a: *const *const u64,
            b12: *const *const u64,
        );
        fn jeth_bls12_381_fq6_mul_by_01(
            out: *const *mut u64,
            a: *const *const u64,
            b01: *const *const u64,
        );
        fn jeth_bls12_381_fq_inv_mont(out: *mut u64, a: *const u64) -> u64;
    }

    #[inline(always)]
    pub fn fq_add_assign(a: &mut [u64; 6], b: &[u64; 6]) {
        let out = a.as_mut_ptr();
        // SAFETY: `a` and `b` are 6-limb arrays; kernel reads both before writing `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq add kernel")]
        unsafe {
            jeth_bls12_381_fq_add(out, out, b.as_ptr());
        }
    }

    #[inline(always)]
    pub fn fq_add(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
        let mut out = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: `a` and `b` are 6-limb arrays; kernel initializes all 6 limbs of `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq add kernel")]
        let res = unsafe {
            jeth_bls12_381_fq_add(out.as_mut_ptr().cast(), a.as_ptr(), b.as_ptr());
            out.assume_init()
        };
        res
    }

    #[inline(always)]
    pub fn fq_sub_assign(a: &mut [u64; 6], b: &[u64; 6]) {
        let out = a.as_mut_ptr();
        // SAFETY: `a` and `b` are 6-limb arrays; kernel reads both before writing `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq sub kernel")]
        unsafe {
            jeth_bls12_381_fq_sub(out, out, b.as_ptr());
        }
    }

    #[inline(always)]
    pub fn fq_sub(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
        let mut out = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: `a` and `b` are 6-limb arrays; kernel initializes all 6 limbs of `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq sub kernel")]
        let res = unsafe {
            jeth_bls12_381_fq_sub(out.as_mut_ptr().cast(), a.as_ptr(), b.as_ptr());
            out.assume_init()
        };
        res
    }

    #[inline(always)]
    pub fn fq_double_in_place(a: &mut [u64; 6]) {
        let out = a.as_mut_ptr();
        // SAFETY: `a` is a 6-limb array; kernel reads `a` completely before writing `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq double kernel")]
        unsafe {
            jeth_bls12_381_fq_double(out, out);
        }
    }

    #[inline(always)]
    pub fn fq_double(a: &[u64; 6]) -> [u64; 6] {
        let mut out = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: `a` is a 6-limb array; kernel initializes all 6 limbs of `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq double kernel")]
        let res = unsafe {
            jeth_bls12_381_fq_double(out.as_mut_ptr().cast(), a.as_ptr());
            out.assume_init()
        };
        res
    }

    #[inline(always)]
    pub fn fq_neg_in_place(a: &mut [u64; 6]) {
        let out = a.as_mut_ptr();
        // SAFETY: `a` is a 6-limb array; kernel reads `a` completely before writing `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq neg kernel")]
        unsafe {
            jeth_bls12_381_fq_neg(out, out);
        }
    }

    #[inline(always)]
    pub fn fq_neg(a: &[u64; 6]) -> [u64; 6] {
        let mut out = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: `a` is a 6-limb array; kernel initializes all 6 limbs of `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq neg kernel")]
        let res = unsafe {
            jeth_bls12_381_fq_neg(out.as_mut_ptr().cast(), a.as_ptr());
            out.assume_init()
        };
        res
    }

    #[inline(always)]
    pub fn fq_mul_assign(a: &mut [u64; 6], b: &[u64; 6]) {
        let out = a.as_mut_ptr();
        // SAFETY: `a` and `b` are 6-limb arrays; kernel reads both before writing `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq mul kernel")]
        unsafe {
            jeth_bls12_381_fq_mul(out, out, b.as_ptr());
        }
    }

    #[inline(always)]
    pub fn fq_mul(a: &[u64; 6], b: &[u64; 6]) -> [u64; 6] {
        let mut out = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: `a` and `b` are 6-limb arrays; kernel initializes all 6 limbs of `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq mul kernel")]
        let res = unsafe {
            jeth_bls12_381_fq_mul(out.as_mut_ptr().cast(), a.as_ptr(), b.as_ptr());
            out.assume_init()
        };
        res
    }

    #[inline(always)]
    pub fn fq_square_in_place(a: &mut [u64; 6]) {
        let out = a.as_mut_ptr();
        // SAFETY: `a` is a 6-limb array; kernel reads `a` completely before writing `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq square kernel")]
        unsafe {
            jeth_bls12_381_fq_square(out, out);
        }
    }

    #[inline(always)]
    pub fn fq_square(a: &[u64; 6]) -> [u64; 6] {
        let mut out = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: `a` is a 6-limb array; kernel initializes all 6 limbs of `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq square kernel")]
        let res = unsafe {
            jeth_bls12_381_fq_square(out.as_mut_ptr().cast(), a.as_ptr());
            out.assume_init()
        };
        res
    }

    #[inline(always)]
    pub fn fq_from_mont(a: &[u64; 6]) -> [u64; 6] {
        let mut out = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: `a` is a 6-limb array; kernel initializes all 6 limbs of `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq from_mont kernel")]
        let res = unsafe {
            jeth_bls12_381_fq_from_mont(out.as_mut_ptr().cast(), a.as_ptr());
            out.assume_init()
        };
        res
    }

    #[inline(always)]
    pub fn fq_sop2(a0: &[u64; 6], a1: &[u64; 6], b0: &[u64; 6], b1: &[u64; 6]) -> [u64; 6] {
        let mut out = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: all four inputs are 6-limb arrays; kernel initializes all 6 limbs of `out`.
        #[expect(unsafe_code, reason = "call RV64IM Fq sum-of-products kernel")]
        let res = unsafe {
            jeth_bls12_381_fq_sop2(
                out.as_mut_ptr().cast(),
                a0.as_ptr(),
                a1.as_ptr(),
                b0.as_ptr(),
                b1.as_ptr(),
            );
            out.assume_init()
        };
        res
    }

    #[inline(always)]
    pub fn fq2_mul_assign(a0: &mut [u64; 6], a1: &mut [u64; 6], b0: &[u64; 6], b1: &[u64; 6]) {
        let p0 = a0.as_mut_ptr();
        let p1 = a1.as_mut_ptr();
        // SAFETY: `a0`/`a1` are disjoint 6-limb arrays; kernel reads all inputs before writing.
        #[expect(unsafe_code, reason = "call RV64IM Fq2 mul kernel")]
        unsafe {
            jeth_bls12_381_fq2_mul(p0, p1, p0, p1, b0.as_ptr(), b1.as_ptr());
        }
    }

    #[inline(always)]
    pub fn fq2_mul(
        a0: &[u64; 6],
        a1: &[u64; 6],
        b0: &[u64; 6],
        b1: &[u64; 6],
    ) -> ([u64; 6], [u64; 6]) {
        let mut out_c0 = MaybeUninit::<[u64; 6]>::uninit();
        let mut out_c1 = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: all four inputs are 6-limb arrays; kernel initializes both 6-limb outputs.
        #[expect(unsafe_code, reason = "call RV64IM Fq2 mul kernel")]
        let res = unsafe {
            jeth_bls12_381_fq2_mul(
                out_c0.as_mut_ptr().cast(),
                out_c1.as_mut_ptr().cast(),
                a0.as_ptr(),
                a1.as_ptr(),
                b0.as_ptr(),
                b1.as_ptr(),
            );
            (out_c0.assume_init(), out_c1.assume_init())
        };
        res
    }

    #[inline(always)]
    pub fn fq2_square_in_place(a0: &mut [u64; 6], a1: &mut [u64; 6]) {
        let p0 = a0.as_mut_ptr();
        let p1 = a1.as_mut_ptr();
        // SAFETY: `a0`/`a1` are disjoint 6-limb arrays; kernel reads both before writing.
        #[expect(unsafe_code, reason = "call RV64IM Fq2 square kernel")]
        unsafe {
            jeth_bls12_381_fq2_square(p0, p1, p0, p1);
        }
    }

    #[inline(always)]
    pub fn fq2_square(a0: &[u64; 6], a1: &[u64; 6]) -> ([u64; 6], [u64; 6]) {
        let mut out_c0 = MaybeUninit::<[u64; 6]>::uninit();
        let mut out_c1 = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: `a0` and `a1` are 6-limb arrays; kernel initializes both 6-limb outputs.
        #[expect(unsafe_code, reason = "call RV64IM Fq2 square kernel")]
        let res = unsafe {
            jeth_bls12_381_fq2_square(
                out_c0.as_mut_ptr().cast(),
                out_c1.as_mut_ptr().cast(),
                a0.as_ptr(),
                a1.as_ptr(),
            );
            (out_c0.assume_init(), out_c1.assume_init())
        };
        res
    }

    #[inline(always)]
    pub fn fq6_mul(out: [&mut [u64; 6]; 6], a: [&[u64; 6]; 6], b: [&[u64; 6]; 6]) {
        let out_ptrs = [
            out[0].as_mut_ptr(),
            out[1].as_mut_ptr(),
            out[2].as_mut_ptr(),
            out[3].as_mut_ptr(),
            out[4].as_mut_ptr(),
            out[5].as_mut_ptr(),
        ];
        let a_ptrs = [
            a[0].as_ptr(),
            a[1].as_ptr(),
            a[2].as_ptr(),
            a[3].as_ptr(),
            a[4].as_ptr(),
            a[5].as_ptr(),
        ];
        let b_ptrs = [
            b[0].as_ptr(),
            b[1].as_ptr(),
            b[2].as_ptr(),
            b[3].as_ptr(),
            b[4].as_ptr(),
            b[5].as_ptr(),
        ];
        // SAFETY: `out`, `a`, and `b` hold valid 6-limb references (`out` entries are
        // mutually exclusive `&mut [u64; 6]`), and the kernel reads all inputs before writing `out`.
        #[expect(unsafe_code, reason = "call RV64IM lazy Fq6 mul kernel")]
        unsafe {
            jeth_bls12_381_fq6_mul(out_ptrs.as_ptr(), a_ptrs.as_ptr(), b_ptrs.as_ptr());
        }
    }

    #[inline(always)]
    pub fn fq6_mul_by_12(out: [&mut [u64; 6]; 6], a: [&[u64; 6]; 6], b12: [&[u64; 6]; 4]) {
        let out_ptrs = [
            out[0].as_mut_ptr(),
            out[1].as_mut_ptr(),
            out[2].as_mut_ptr(),
            out[3].as_mut_ptr(),
            out[4].as_mut_ptr(),
            out[5].as_mut_ptr(),
        ];
        let a_ptrs = [
            a[0].as_ptr(),
            a[1].as_ptr(),
            a[2].as_ptr(),
            a[3].as_ptr(),
            a[4].as_ptr(),
            a[5].as_ptr(),
        ];
        let b12_ptrs = [
            b12[0].as_ptr(),
            b12[1].as_ptr(),
            b12[2].as_ptr(),
            b12[3].as_ptr(),
        ];
        // SAFETY: `out`, `a`, and `b12` hold valid 6-limb references (`out` entries are
        // mutually exclusive `&mut [u64; 6]`), and the kernel reads all inputs before writing `out`.
        #[expect(unsafe_code, reason = "call RV64IM lazy Fq6 mul_by_12 kernel")]
        unsafe {
            jeth_bls12_381_fq6_mul_by_12(out_ptrs.as_ptr(), a_ptrs.as_ptr(), b12_ptrs.as_ptr());
        }
    }

    #[inline(always)]
    pub fn fq6_mul_by_01(out: [&mut [u64; 6]; 6], a: [&[u64; 6]; 6], b01: [&[u64; 6]; 4]) {
        let out_ptrs = [
            out[0].as_mut_ptr(),
            out[1].as_mut_ptr(),
            out[2].as_mut_ptr(),
            out[3].as_mut_ptr(),
            out[4].as_mut_ptr(),
            out[5].as_mut_ptr(),
        ];
        let a_ptrs = [
            a[0].as_ptr(),
            a[1].as_ptr(),
            a[2].as_ptr(),
            a[3].as_ptr(),
            a[4].as_ptr(),
            a[5].as_ptr(),
        ];
        let b01_ptrs = [
            b01[0].as_ptr(),
            b01[1].as_ptr(),
            b01[2].as_ptr(),
            b01[3].as_ptr(),
        ];
        // SAFETY: `out`, `a`, and `b01` hold valid 6-limb references (`out` entries are
        // mutually exclusive `&mut [u64; 6]`), and the kernel reads all inputs before writing `out`.
        #[expect(unsafe_code, reason = "call RV64IM lazy Fq6 mul_by_01 kernel")]
        unsafe {
            jeth_bls12_381_fq6_mul_by_01(out_ptrs.as_ptr(), a_ptrs.as_ptr(), b01_ptrs.as_ptr());
        }
    }

    #[inline(always)]
    pub fn fq_inv_mont(a: &[u64; 6]) -> Option<[u64; 6]> {
        let mut out = MaybeUninit::<[u64; 6]>::uninit();
        // SAFETY: `a` is a 6-limb array; kernel initializes `out` whenever it returns nonzero.
        #[expect(unsafe_code, reason = "call RV64IM Fq inverse kernel")]
        let res = unsafe {
            if jeth_bls12_381_fq_inv_mont(out.as_mut_ptr().cast(), a.as_ptr()) != 0 {
                Some(out.assume_init())
            } else {
                None
            }
        };
        res
    }
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_add_assign<P: FpConfig<N>, const N: usize>(
    a: &mut Fp<P, N>,
    b: &Fp<P, N>,
) -> bool {
    let (Some(a6), Some(b6)) = (limbs6_mut(&mut a.0 .0), limbs6(&b.0 .0)) else {
        return false;
    };
    rv64::fq_add_assign(a6, b6);
    true
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_add<P: FpConfig<N>, const N: usize>(
    a: &Fp<P, N>,
    b: &Fp<P, N>,
) -> Option<Fp<P, N>> {
    let res = rv64::fq_add(limbs6(&a.0 .0)?, limbs6(&b.0 .0)?);
    Some(Fp(bigint_from_limbs6(res), PhantomData))
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_sub_assign<P: FpConfig<N>, const N: usize>(
    a: &mut Fp<P, N>,
    b: &Fp<P, N>,
) -> bool {
    let (Some(a6), Some(b6)) = (limbs6_mut(&mut a.0 .0), limbs6(&b.0 .0)) else {
        return false;
    };
    rv64::fq_sub_assign(a6, b6);
    true
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_sub<P: FpConfig<N>, const N: usize>(
    a: &Fp<P, N>,
    b: &Fp<P, N>,
) -> Option<Fp<P, N>> {
    let res = rv64::fq_sub(limbs6(&a.0 .0)?, limbs6(&b.0 .0)?);
    Some(Fp(bigint_from_limbs6(res), PhantomData))
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_double_in_place<P: FpConfig<N>, const N: usize>(a: &mut Fp<P, N>) -> bool {
    let Some(a6) = limbs6_mut(&mut a.0 .0) else {
        return false;
    };
    rv64::fq_double_in_place(a6);
    true
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_double<P: FpConfig<N>, const N: usize>(a: &Fp<P, N>) -> Option<Fp<P, N>> {
    let res = rv64::fq_double(limbs6(&a.0 .0)?);
    Some(Fp(bigint_from_limbs6(res), PhantomData))
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_neg_in_place<P: FpConfig<N>, const N: usize>(a: &mut Fp<P, N>) -> bool {
    let Some(a6) = limbs6_mut(&mut a.0 .0) else {
        return false;
    };
    rv64::fq_neg_in_place(a6);
    true
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_mul_assign<P: FpConfig<N>, const N: usize>(
    a: &mut Fp<P, N>,
    b: &Fp<P, N>,
) -> bool {
    let (Some(a6), Some(b6)) = (limbs6_mut(&mut a.0 .0), limbs6(&b.0 .0)) else {
        return false;
    };
    rv64::fq_mul_assign(a6, b6);
    true
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_mul<P: FpConfig<N>, const N: usize>(
    a: &Fp<P, N>,
    b: &Fp<P, N>,
) -> Option<Fp<P, N>> {
    let res = rv64::fq_mul(limbs6(&a.0 .0)?, limbs6(&b.0 .0)?);
    Some(Fp(bigint_from_limbs6(res), PhantomData))
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_square_in_place<P: FpConfig<N>, const N: usize>(a: &mut Fp<P, N>) -> bool {
    let Some(a6) = limbs6_mut(&mut a.0 .0) else {
        return false;
    };
    rv64::fq_square_in_place(a6);
    true
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_square<P: FpConfig<N>, const N: usize>(a: &Fp<P, N>) -> Option<Fp<P, N>> {
    let res = rv64::fq_square(limbs6(&a.0 .0)?);
    Some(Fp(bigint_from_limbs6(res), PhantomData))
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_into_bigint<P: FpConfig<N>, const N: usize>(a: Fp<P, N>) -> Option<BigInt<N>> {
    let res = rv64::fq_from_mont(limbs6(&a.0 .0)?);
    Some(bigint_from_limbs6(res))
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_sum_of_products_2<P: FpConfig<N>, const N: usize, const M: usize>(
    a: &[Fp<P, N>; M],
    b: &[Fp<P, N>; M],
) -> Option<Fp<P, N>> {
    if M != 2 {
        return None;
    }
    let res = rv64::fq_sop2(
        limbs6(&a[0].0 .0)?,
        limbs6(&a[1].0 .0)?,
        limbs6(&b[0].0 .0)?,
        limbs6(&b[1].0 .0)?,
    );
    Some(Fp(bigint_from_limbs6(res), PhantomData))
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_fq2_mul_assign<P: FpConfig<N>, const N: usize>(
    a: (&mut Fp<P, N>, &mut Fp<P, N>),
    b: (&Fp<P, N>, &Fp<P, N>),
) -> bool {
    let (Some(a0), Some(a1), Some(b0), Some(b1)) = (
        limbs6_mut(&mut a.0 .0 .0),
        limbs6_mut(&mut a.1 .0 .0),
        limbs6(&b.0 .0 .0),
        limbs6(&b.1 .0 .0),
    ) else {
        return false;
    };
    rv64::fq2_mul_assign(a0, a1, b0, b1);
    true
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_fq2_mul<P: FpConfig<N>, const N: usize>(
    a: (&Fp<P, N>, &Fp<P, N>),
    b: (&Fp<P, N>, &Fp<P, N>),
) -> Option<(Fp<P, N>, Fp<P, N>)> {
    let (c0, c1) = rv64::fq2_mul(
        limbs6(&a.0 .0 .0)?,
        limbs6(&a.1 .0 .0)?,
        limbs6(&b.0 .0 .0)?,
        limbs6(&b.1 .0 .0)?,
    );
    Some((
        Fp(bigint_from_limbs6(c0), PhantomData),
        Fp(bigint_from_limbs6(c1), PhantomData),
    ))
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_fq2_square_in_place<P: FpConfig<N>, const N: usize>(
    a: (&mut Fp<P, N>, &mut Fp<P, N>),
) -> bool {
    let (Some(a0), Some(a1)) = (limbs6_mut(&mut a.0 .0 .0), limbs6_mut(&mut a.1 .0 .0)) else {
        return false;
    };
    rv64::fq2_square_in_place(a0, a1);
    true
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn fp_fq2_square<P: FpConfig<N>, const N: usize>(
    a: (&Fp<P, N>, &Fp<P, N>),
) -> Option<(Fp<P, N>, Fp<P, N>)> {
    let (c0, c1) = rv64::fq2_square(limbs6(&a.0 .0 .0)?, limbs6(&a.1 .0 .0)?);
    Some((
        Fp(bigint_from_limbs6(c0), PhantomData),
        Fp(bigint_from_limbs6(c1), PhantomData),
    ))
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn bit_len(a: &[u64; LIMBS]) -> usize {
    let mut i = LIMBS;
    while i > 0 {
        i -= 1;
        if a[i] != 0 {
            return i * 64 + (64 - a[i].leading_zeros() as usize);
        }
    }
    0
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn extract_top64(a: &[u64; LIMBS], shift: usize) -> u64 {
    let word = shift / 64;
    let bit = shift % 64;
    if bit == 0 {
        if word < LIMBS { a[word] } else { 0 }
    } else {
        let lo = if word < LIMBS { a[word] >> bit } else { 0 };
        let hi = if word + 1 < LIMBS {
            a[word + 1] << (64 - bit)
        } else {
            0
        };
        lo | hi
    }
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn mul_6x1(a: &[u64; LIMBS], k: u64, active: usize) -> [u64; 7] {
    let mut out = [0u64; 7];
    let mut carry = 0u128;
    let k128 = k as u128;
    let mut i = 0;
    while i < active {
        let prod = (a[i] as u128) * k128 + carry;
        out[i] = prod as u64;
        carry = prod >> 64;
        i += 1;
    }
    out[active] = carry as u64;
    out
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn ge_7(a: &[u64; 7], b: &[u64; 7], len: usize) -> bool {
    let mut i = len;
    while i > 0 {
        i -= 1;
        if a[i] != b[i] {
            return a[i] > b[i];
        }
    }
    true
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn sub_7(a: &[u64; 7], b: &[u64; 7], len: usize) -> [u64; 7] {
    let mut out = [0u64; 7];
    let mut borrow = 0u64;
    let mut i = 0;
    while i < len {
        let (d1, b1) = a[i].overflowing_sub(b[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = u64::from(b1) + u64::from(b2);
        i += 1;
    }
    out
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn shr_7_to_6(a: &[u64; 7], steps: u32) -> [u64; LIMBS] {
    let inv_steps = 64 - steps;
    let mut out = [0u64; LIMBS];
    let mut i = 0;
    while i < LIMBS {
        out[i] = (a[i] >> steps) | (a[i + 1] << inv_steps);
        i += 1;
    }
    out
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn ge_p(a: &[u64; LIMBS]) -> bool {
    let mut i = LIMBS;
    while i > 0 {
        i -= 1;
        if a[i] != MODULUS[i] {
            return a[i] > MODULUS[i];
        }
    }
    true
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn sub_p(a: &mut [u64; LIMBS]) {
    let mut borrow = 0u64;
    let mut i = 0;
    while i < LIMBS {
        let (d1, b1) = a[i].overflowing_sub(MODULUS[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        a[i] = d2;
        borrow = u64::from(b1) + u64::from(b2);
        i += 1;
    }
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn neg_mod_p(a: &[u64; LIMBS]) -> [u64; LIMBS] {
    if (a[0] | a[1] | a[2] | a[3] | a[4] | a[5]) == 0 {
        return [0; LIMBS];
    }
    let mut out = [0u64; LIMBS];
    let mut borrow = 0u64;
    let mut i = 0;
    while i < LIMBS {
        let (d1, b1) = MODULUS[i].overflowing_sub(a[i]);
        let (d2, b2) = d1.overflowing_sub(borrow);
        out[i] = d2;
        borrow = u64::from(b1) + u64::from(b2);
        i += 1;
    }
    out
}

/// Computes `|c_pos * a - c_neg * b| >> steps` and whether `c_pos * a < c_neg * b`.
#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn lincomb_ab_shr(
    c_pos: u64,
    a: &[u64; LIMBS],
    c_neg: u64,
    b: &[u64; LIMBS],
    active: usize,
    steps: u32,
) -> ([u64; LIMBS], bool) {
    let len = active + 1;
    let (diff, neg) = if c_neg == 0 {
        (mul_6x1(a, c_pos, active), false)
    } else if c_pos == 0 {
        (mul_6x1(b, c_neg, active), true)
    } else {
        let pa = mul_6x1(a, c_pos, active);
        let pb = mul_6x1(b, c_neg, active);
        if ge_7(&pa, &pb, len) {
            (sub_7(&pa, &pb, len), false)
        } else {
            (sub_7(&pb, &pa, len), true)
        }
    };
    (shr_7_to_6(&diff, steps), neg)
}

/// Computes `(c_pos * x - c_neg * y) / 2^steps mod p` in `[0, p)`, where
/// `x, y < p` and `c_pos + c_neg <= 2^steps` with `1 <= steps <= 62`.
#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
fn mod_lincomb_div2k(
    c_pos: u64,
    x: &[u64; LIMBS],
    c_neg: u64,
    y: &[u64; LIMBS],
    steps: u32,
) -> [u64; LIMBS] {
    let (mut d, neg) = if c_neg == 0 {
        (mul_6x1(x, c_pos, LIMBS), false)
    } else if c_pos == 0 {
        (mul_6x1(y, c_neg, LIMBS), true)
    } else {
        let px = mul_6x1(x, c_pos, LIMBS);
        let py = mul_6x1(y, c_neg, LIMBS);
        if ge_7(&px, &py, 7) {
            (sub_7(&px, &py, 7), false)
        } else {
            (sub_7(&py, &px, 7), true)
        }
    };

    // d + m * p is divisible by 2^steps and < 2 * p * 2^steps < 2^444 (fits in 7 limbs).
    let mask = (1u64 << steps) - 1;
    let m = d[0].wrapping_mul(INV) & mask;
    if m != 0 {
        let m128 = m as u128;
        let mut carry = 0u128;
        let mut i = 0;
        while i < LIMBS {
            let sum = (d[i] as u128) + (MODULUS[i] as u128) * m128 + carry;
            d[i] = sum as u64;
            carry = sum >> 64;
            i += 1;
        }
        d[LIMBS] = d[LIMBS].wrapping_add(carry as u64);
    }

    let mut res = shr_7_to_6(&d, steps);
    if ge_p(&res) {
        sub_p(&mut res);
    }
    if neg {
        neg_mod_p(&res)
    } else {
        res
    }
}

/// Pornin 62-bit binary GCD modular inversion for BLS12-381 Fq in Montgomery form
/// (ePrint 2020/972). Given `a_mont = x * R mod p`, returns `x^{-1} * R mod p`.
#[inline(never)]
pub fn fq_inv_mont(a_mont: &[u64; LIMBS]) -> Option<[u64; LIMBS]> {
    #[cfg(target_arch = "riscv64")]
    {
        return rv64::fq_inv_mont(a_mont);
    }
    #[cfg(not(target_arch = "riscv64"))]
    fq_inv_mont_portable(a_mont)
}

#[cfg(not(target_arch = "riscv64"))]
fn fq_inv_mont_portable(a_mont: &[u64; LIMBS]) -> Option<[u64; LIMBS]> {
    if (a_mont[0] | a_mont[1] | a_mont[2] | a_mont[3] | a_mont[4] | a_mont[5]) == 0 {
        return None;
    }

    let mut a = *a_mont;
    let mut b = MODULUS;
    let mut u = R2;
    let mut v = [0u64; LIMBS];

    loop {
        let na = bit_len(&a);
        if na == 0 {
            return Some(v);
        }
        let nb = bit_len(&b);
        if nb == 0 {
            return Some(u);
        }

        let n = if na > nb { na } else { nb };
        let active = (n + 63) / 64;
        let (mut a_hi, mut b_hi, mut a_lo, mut b_lo, exact) = if n <= 64 {
            (a[0], b[0], a[0], b[0], true)
        } else {
            let shift = n - 64;
            (
                extract_top64(&a, shift),
                extract_top64(&b, shift),
                a[0],
                b[0],
                false,
            )
        };

        // Signs are invariant: f0 = +uf0, g0 = -ug0, f1 = -uf1, g1 = +ug1.
        let mut uf0 = 1u64;
        let mut ug0 = 0u64;
        let mut uf1 = 0u64;
        let mut ug1 = 1u64;
        let mut steps = 0u32;

        while steps < 62 {
            if exact && (a_lo == 0 || b_lo == 0) {
                break;
            }
            if (a_lo & 1) == 0 {
                a_lo >>= 1;
                a_hi >>= 1;
                uf1 <<= 1;
                ug1 <<= 1;
            } else if (b_lo & 1) == 0 {
                b_lo >>= 1;
                b_hi >>= 1;
                uf0 <<= 1;
                ug0 <<= 1;
            } else if a_hi >= b_hi {
                a_lo = a_lo.wrapping_sub(b_lo) >> 1;
                a_hi = (a_hi - b_hi) >> 1;
                uf0 += uf1;
                ug0 += ug1;
                uf1 <<= 1;
                ug1 <<= 1;
            } else {
                b_lo = b_lo.wrapping_sub(a_lo) >> 1;
                b_hi = (b_hi - a_hi) >> 1;
                uf1 += uf0;
                ug1 += ug0;
                uf0 <<= 1;
                ug0 <<= 1;
            }
            steps += 1;
        }

        if exact {
            // a and b fit in u64; finish in one final (u, v) update if one reached 0.
            if a_lo == 0 {
                return Some(mod_lincomb_div2k(ug1, &v, uf1, &u, steps));
            }
            if b_lo == 0 {
                return Some(mod_lincomb_div2k(uf0, &u, ug0, &v, steps));
            }
            let nu = mod_lincomb_div2k(uf0, &u, ug0, &v, steps);
            let nv = mod_lincomb_div2k(ug1, &v, uf1, &u, steps);
            a = [a_lo, 0, 0, 0, 0, 0];
            b = [b_lo, 0, 0, 0, 0, 0];
            u = nu;
            v = nv;
            continue;
        }

        let (na_val, neg_a) = lincomb_ab_shr(uf0, &a, ug0, &b, active, steps);
        let (nb_val, neg_b) = lincomb_ab_shr(ug1, &b, uf1, &a, active, steps);
        let nu = if neg_a {
            mod_lincomb_div2k(ug0, &v, uf0, &u, steps)
        } else {
            mod_lincomb_div2k(uf0, &u, ug0, &v, steps)
        };
        let nv = if neg_b {
            mod_lincomb_div2k(uf1, &u, ug1, &v, steps)
        } else {
            mod_lincomb_div2k(ug1, &v, uf1, &u, steps)
        };

        a = na_val;
        b = nb_val;
        u = nu;
        v = nv;
    }
}

#[inline]
pub(crate) fn inverse<P: FpConfig<N>, const N: usize>(a: &Fp<P, N>) -> Option<Fp<P, N>> {
    let limbs: &[u64; LIMBS] = a.0 .0.as_slice().try_into().ok()?;
    let inv = fq_inv_mont(limbs)?;
    Some(Fp(bigint_from_limbs6(inv), PhantomData))
}

/// Inversion in BLS12-381 Fq2 (`Fq[u]/(u^2 + 1)`).
#[inline(never)]
pub fn fq2_inv<P: QuadExtConfig>(a: &QuadExtField<P>) -> Option<QuadExtField<P>> {
    if a.is_zero() {
        return None;
    }
    let norm = a.c0.square() + a.c1.square();
    let inv_norm = norm.inverse()?;
    Some(QuadExtField::new(a.c0 * inv_norm, -(a.c1 * inv_norm)))
}

/// 5-bit sliding-window schedule for `(p - 3) / 4` (376 squarings, 81 multiplies,
/// starting from `table[6] = a^13`, followed by 1 trailing squaring).
const POW_PM3D4_FIRST: usize = 6;
const POW_PM3D4_STEPS: [(u8, u8); 66] = [
    (13, 8),
    (7, 7),
    (4, 2),
    (6, 3),
    (7, 11),
    (5, 15),
    (5, 12),
    (3, 2),
    (6, 6),
    (6, 4),
    (3, 1),
    (8, 13),
    (3, 2),
    (6, 7),
    (6, 13),
    (3, 0),
    (8, 6),
    (7, 11),
    (5, 5),
    (6, 6),
    (6, 14),
    (4, 4),
    (8, 14),
    (4, 6),
    (7, 11),
    (9, 9),
    (5, 12),
    (2, 1),
    (7, 2),
    (7, 4),
    (6, 11),
    (5, 14),
    (5, 9),
    (5, 9),
    (8, 6),
    (7, 10),
    (9, 7),
    (5, 6),
    (3, 1),
    (8, 7),
    (3, 1),
    (7, 4),
    (9, 7),
    (6, 10),
    (6, 15),
    (5, 15),
    (5, 15),
    (4, 6),
    (3, 1),
    (8, 10),
    (7, 15),
    (5, 15),
    (5, 15),
    (4, 7),
    (4, 3),
    (7, 15),
    (5, 14),
    (5, 15),
    (5, 15),
    (5, 15),
    (5, 15),
    (5, 15),
    (5, 15),
    (4, 6),
    (6, 10),
    (4, 2),
];

/// Computes `a^((p - 3) / 4)` for BLS12-381 Fq using a 5-bit sliding window
/// (376 squarings + 81 multiplications, vs 378 sq + 228 mul for binary `pow`).
#[inline(never)]
pub fn fq_pow_p_minus_3_div_4<F: Field>(a: &F) -> F {
    if a.is_zero() {
        return F::ZERO;
    }
    let a2 = a.square();
    let mut table = [*a; 16];
    let mut i = 1;
    while i < 16 {
        let mut next = table[i - 1];
        next *= &a2;
        table[i] = next;
        i += 1;
    }
    let mut acc = table[POW_PM3D4_FIRST];
    for &(sqs, idx) in &POW_PM3D4_STEPS {
        for _ in 0..sqs {
            acc.square_in_place();
        }
        acc *= &table[idx as usize];
    }
    acc.square_in_place();
    acc
}

/// Square root in BLS12-381 Fq (`p = 3 mod 4`).
#[inline(never)]
pub fn fq_sqrt<F: Field>(a: &F) -> Option<F> {
    if a.is_zero() {
        return Some(*a);
    }
    let y = fq_pow_p_minus_3_div_4(a) * *a;
    (y.square() == *a).then_some(y)
}

/// Square root in BLS12-381 Fq2 (`Fq[u]/(u^2 + 1)`, `p = 3 mod 4`) in at most
/// two Fq `(p - 3) / 4` exponentiations and one Fq inverse (no Legendre symbol calls).
#[inline(never)]
pub fn fq2_sqrt<P: QuadExtConfig>(a: &QuadExtField<P>) -> Option<QuadExtField<P>> {
    if a.c1.is_zero() {
        if a.c0.is_zero() {
            return Some(*a);
        }
        // In Fq2 = Fq[u]/(u^2 + 1) with p = 3 mod 4, every element of Fq is a square:
        // s = c0^((p+1)/4) satisfies either s^2 = c0 or s^2 = -c0 = (s*u)^2.
        let s = fq_pow_p_minus_3_div_4(&a.c0) * a.c0;
        return if s.square() == a.c0 {
            Some(QuadExtField::new(s, P::BaseField::ZERO))
        } else {
            Some(QuadExtField::new(P::BaseField::ZERO, s))
        };
    }

    let alpha = a.c0.square() + a.c1.square();
    let s = fq_sqrt(&alpha)?;

    let mut two_inv_bi = <<P::BaseField as Field>::BasePrimeField as PrimeField>::BigInt::default();
    let dst = two_inv_bi.as_mut();
    if dst.len() == LIMBS {
        dst.copy_from_slice(&TWO_INV_CANON);
    }
    let two_inv = P::BaseField::from_base_prime_field(
        <P::BaseField as Field>::BasePrimeField::from(two_inv_bi),
    );

    let delta = (a.c0 + s) * two_inv;
    let c0 = fq_pow_p_minus_3_div_4(&delta) * delta;
    let other = a.c1 * c0.double().inverse()?;

    // Since delta * ((a.c0 - s) / 2) = -(a.c1 / 2)^2 and p = 3 mod 4,
    // either c0^2 = delta (giving (c0, other)) or c0^2 = -delta (giving (other, c0)).
    if c0.square() == delta {
        Some(QuadExtField::new(c0, other))
    } else {
        Some(QuadExtField::new(other, c0))
    }
}
