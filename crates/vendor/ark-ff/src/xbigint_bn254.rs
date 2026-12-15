//! BN254 Fq arithmetic on the fixed-prime Xbigint slot. Arkworks keeps its
//! Montgomery representation at the boundary of each field operation.

use crate::{BigInt, BigInteger, Fp, FpConfig};

type Words = [u64; 4];

const MODULUS: BigInt<4> = BigInt([
    0x3c20_8c16_d87c_fd47,
    0x9781_6a91_6871_ca8d,
    0xb850_45b6_8181_585d,
    0x3064_4e72_e131_a029,
]);
// (2^256)^(-1) mod q, in canonical form.
const R_INV: Words = [
    0xed84_884a_014a_fa37,
    0xeb20_2285_0278_edf8,
    0xcf63_e9cf_b744_92d9,
    0x2e67_1571_59e5_c639,
];

pub(crate) const fn is_modulus(limbs: &[u64]) -> bool {
    if limbs.len() != MODULUS.0.len() {
        return false;
    }
    let mut i = 0;
    while i < limbs.len() {
        if limbs[i] != MODULUS.0[i] {
            return false;
        }
        i += 1;
    }
    true
}

// MontBackend checks the exact modulus and limb count before calling this module.
#[inline(always)]
fn words<const N: usize>(a: &BigInt<N>) -> &Words {
    a.0.as_slice().try_into().expect("BN254 Fq has four limbs")
}

#[inline(always)]
fn bigint<const N: usize>(a: Words) -> BigInt<N> {
    let mut result = BigInt([0; N]);
    result.0.copy_from_slice(&a);
    result
}

#[inline(always)]
pub(crate) fn mont_mul<const N: usize>(a: &BigInt<N>, b: &BigInt<N>) -> BigInt<N> {
    // (aR)(bR) gives abR². Multiply by R⁻¹ to return abR.
    bigint(mulmod(&mulmod(words(a), words(b)), &R_INV))
}

pub(crate) fn sum_of_products<P: FpConfig<N>, const N: usize, const M: usize>(
    a: &[Fp<P, N>; M],
    b: &[Fp<P, N>; M],
) -> Fp<P, N> {
    let mut pairs = a.iter().zip(b);
    let Some((a, b)) = pairs.next() else {
        return P::ZERO;
    };
    let mut sum = BigInt(mulmod(words(&a.0), words(&b.0)));
    for (a, b) in pairs {
        let product = BigInt(mulmod(words(&a.0), words(&b.0)));
        // Both terms are reduced, and 2q fits in four limbs.
        sum.add_with_carry(&product);
        if sum >= MODULUS {
            sum.sub_with_borrow(&MODULUS);
        }
    }
    // Every summand has the same R² factor. Correct once after summing.
    Fp(bigint(mulmod(&sum.0, &R_INV)), core::marker::PhantomData)
}

pub(crate) fn mont_inverse<const N: usize>(a: &BigInt<N>, r2: &BigInt<N>) -> Option<BigInt<N>> {
    if a.is_zero() {
        return None;
    }
    // (aR)⁻¹ = a⁻¹R⁻¹. Multiply by R² to return a⁻¹R.
    Some(bigint(mulmod(&invmod(words(a)), words(r2))))
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
pub(crate) fn enabled() -> bool {
    true
}

#[cfg(target_arch = "riscv64")]
mod native {
    // Xbigint slot 4: custom-0 words with funct7 0x63, MULMOD (funct3 0) and
    // INVMOD (funct3 1) modulo the BN254 base prime.
    #![allow(unsafe_code)]

    use super::Words;
    use core::{arch::asm, mem::MaybeUninit};

    #[inline(always)]
    pub(super) fn mulmod(a: &Words, b: &Words) -> Words {
        let mut result = MaybeUninit::<Words>::uninit();
        // SAFETY: the instruction reads two live 8-byte-aligned inputs and
        // writes all four limbs of the aligned result.
        unsafe {
            asm!(
                ".word 0xc600000b",
                in("a0") a,
                in("a1") b,
                in("a2") result.as_mut_ptr(),
                options(nostack),
            );
            result.assume_init()
        }
    }

    #[inline(always)]
    pub(super) fn invmod(a: &Words) -> Words {
        let mut result = MaybeUninit::<Words>::uninit();
        // SAFETY: the caller excludes zero, and the instruction reads an
        // aligned input and writes all four limbs of the aligned result.
        unsafe {
            asm!(
                ".word 0xc600100b",
                in("a0") a,
                in("a1") result.as_mut_ptr(),
                options(nostack),
            );
            result.assume_init()
        }
    }
}

#[cfg(target_arch = "riscv64")]
use native::{invmod, mulmod};

#[cfg(not(target_arch = "riscv64"))]
mod model {
    use super::{Words, MODULUS};
    use crate::BigInt;
    use num_bigint::BigUint;
    use std::cell::Cell;

    /// Model calls made on the current thread during one scoped test.
    #[derive(Clone, Copy, Default)]
    pub struct XbigintBn254Counts {
        pub mulmod: usize,
        pub invmod: usize,
    }

    std::thread_local! {
        static COUNTS: Cell<Option<XbigintBn254Counts>> = const { Cell::new(None) };
        static PRIME: BigUint = MODULUS.into();
    }

    /// Use the instruction model for BN254 field operations in `f` and count
    /// its calls. Other threads and operations outside `f` use Arkworks.
    pub fn with_xbigint_bn254_model<T>(f: impl FnOnce() -> T) -> (T, XbigintBn254Counts) {
        struct Restore(Option<XbigintBn254Counts>);
        impl Drop for Restore {
            fn drop(&mut self) {
                COUNTS.set(self.0);
            }
        }
        let _restore = Restore(COUNTS.replace(Some(XbigintBn254Counts::default())));
        let result = f();
        (result, COUNTS.get().expect("active BN254 model"))
    }

    pub(crate) fn enabled() -> bool {
        COUNTS.get().is_some()
    }

    fn record(inverse: bool) {
        let mut counts = COUNTS.get().expect("active BN254 model");
        if inverse {
            counts.invmod += 1;
        } else {
            counts.mulmod += 1;
        }
        COUNTS.set(Some(counts));
    }

    pub(super) fn mulmod(a: &Words, b: &Words) -> Words {
        record(false);
        let a: BigUint = BigInt(*a).into();
        let b: BigUint = BigInt(*b).into();
        let result = PRIME.with(|p| (a * b) % p);
        BigInt::try_from(result).expect("reduced MULMOD result").0
    }

    pub(super) fn invmod(a: &Words) -> Words {
        record(true);
        let a: BigUint = BigInt(*a).into();
        let result = PRIME.with(|p| a.modinv(p).expect("invertible INVMOD input"));
        BigInt::try_from(result).expect("reduced INVMOD result").0
    }
}

#[cfg(not(target_arch = "riscv64"))]
pub(crate) use model::enabled;
#[cfg(not(target_arch = "riscv64"))]
use model::{invmod, mulmod};
#[cfg(not(target_arch = "riscv64"))]
pub use model::{with_xbigint_bn254_model, XbigintBn254Counts};
