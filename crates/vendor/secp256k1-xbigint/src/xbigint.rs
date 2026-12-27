use crate::words::{INVMOD_N, INVMOD_P, MULMOD_N, MULMOD_P};
use crate::{Backend, Modulus, U256};
use core::{arch::asm, mem::MaybeUninit};

/// `mul` and `inv` on the Xbigint instructions.
#[derive(Clone, Copy, Debug, Default)]
pub struct Precompile;

impl Backend for Precompile {
    #[inline(always)]
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        match modulus {
            Modulus::Base => mulmod_p(a, b),
            Modulus::Order => mulmod_n(a, b),
        }
    }

    #[inline(always)]
    fn mul_into<'a>(
        &mut self,
        modulus: Modulus,
        a: &U256,
        b: &U256,
        out: &'a mut MaybeUninit<U256>,
    ) -> &'a mut U256 {
        match modulus {
            Modulus::Base => mulmod_into::<MULMOD_P>(a, b, out),
            Modulus::Order => mulmod_into::<MULMOD_N>(a, b, out),
        }
    }

    #[inline(always)]
    fn mul_into_slot(&mut self, modulus: Modulus, a: &U256, b: &U256, out: &mut U256) {
        match modulus {
            Modulus::Base => mulmod_into_slot::<MULMOD_P>(a, b, out),
            Modulus::Order => mulmod_into_slot::<MULMOD_N>(a, b, out),
        }
    }

    #[inline(always)]
    fn inv(&mut self, modulus: Modulus, b: &U256) -> U256 {
        match modulus {
            Modulus::Base => invmod_p(b),
            Modulus::Order => invmod_n(b),
        }
    }

    #[inline(always)]
    fn inv_into<'a>(
        &mut self,
        modulus: Modulus,
        b: &U256,
        out: &'a mut MaybeUninit<U256>,
    ) -> &'a mut U256 {
        match modulus {
            Modulus::Base => invmod_into::<INVMOD_P>(b, out),
            Modulus::Order => invmod_into::<INVMOD_N>(b, out),
        }
    }
}

/// `a·b mod P` for any `a, b < 2^256`.
#[inline(always)]
pub fn mulmod_p(a: &U256, b: &U256) -> U256 {
    mulmod::<MULMOD_P>(a, b)
}

/// `a·b mod N` for any `a, b < 2^256`.
#[inline(always)]
pub fn mulmod_n(a: &U256, b: &U256) -> U256 {
    mulmod::<MULMOD_N>(a, b)
}

/// `b⁻¹ mod P`. The tracer aborts the trace when `b ≡ 0 mod P`.
#[inline(always)]
pub fn invmod_p(b: &U256) -> U256 {
    invmod::<INVMOD_P>(b)
}

/// `b⁻¹ mod N`. The tracer aborts the trace when `b ≡ 0 mod N`.
#[inline(always)]
pub fn invmod_n(b: &U256) -> U256 {
    invmod::<INVMOD_N>(b)
}

#[inline(always)]
fn mulmod<const WORD: u32>(a: &U256, b: &U256) -> U256 {
    let mut result = MaybeUninit::uninit();
    *mulmod_into::<WORD>(a, b, &mut result)
}

#[inline(always)]
fn mulmod_into<'a, const WORD: u32>(
    a: &U256,
    b: &U256,
    out: &'a mut MaybeUninit<U256>,
) -> &'a mut U256 {
    // SAFETY: MULMOD reads the two 8-byte-aligned inputs and writes every limb of out.
    unsafe {
        asm!(
            ".word {word}",
            word = const WORD,
            in("a0") a,
            in("a1") b,
            in("a2") out.as_mut_ptr(),
            options(nostack),
        );
        out.assume_init_mut()
    }
}

#[inline(always)]
fn mulmod_into_slot<const WORD: u32>(a: &U256, b: &U256, out: &mut U256) {
    // SAFETY: MULMOD reads the two 8-byte-aligned inputs and writes every limb of out.
    unsafe {
        asm!(
            ".word {word}",
            word = const WORD,
            in("a0") a,
            in("a1") b,
            in("a2") core::ptr::from_mut(out),
            options(nostack),
        );
    }
}

#[inline(always)]
fn invmod<const WORD: u32>(b: &U256) -> U256 {
    let mut result = MaybeUninit::uninit();
    *invmod_into::<WORD>(b, &mut result)
}

#[inline(always)]
fn invmod_into<'a, const WORD: u32>(b: &U256, out: &'a mut MaybeUninit<U256>) -> &'a mut U256 {
    // SAFETY: INVMOD reads the 8-byte-aligned input and writes every limb of out.
    // A zero divisor stops the trace before the result is read.
    unsafe {
        asm!(
            ".word {word}",
            word = const WORD,
            in("a0") b,
            in("a1") out.as_mut_ptr(),
            options(nostack),
        );
        out.assume_init_mut()
    }
}
