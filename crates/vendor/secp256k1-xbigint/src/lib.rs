#![cfg_attr(not(test), no_std)]
//! secp256k1 ECDSA public-key recovery and verification for RISC-V guests.
//!
//! The double-scalar product uses a GLV split and four width-5 wNAF expansions
//! over affine points; batch verification uses a randomized linear combination
//! and a signed-window Pippenger MSM. `Backend` exposes the modular operations:
//! the Xbigint `MULMOD` and `INVMOD` instructions ([`Native`] on RISC-V with
//! the `xbigint` feature), or the host reference arithmetic ([`Software`]).
//! The instruction encoding is not a stable ABI; guests call this library.

extern crate alloc;

mod arithmetic;
mod batch;
mod curve;
mod sec1;
mod verify;
#[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
mod xbigint;

use arithmetic::{add4, lt_n, lt_p, mul_wide, reduce, sub_mod, N_COMPLEMENT, P_COMPLEMENT};
pub use arithmetic::{N, ONE, P, U256, ZERO};
pub use batch::{
    check_non_residue, check_recovery_range, verify_batch, verify_checked_batch, BatchItem,
    VerifiedBatchItem,
};
use core::mem::MaybeUninit;
use curve::{Affine, Ctx};
pub use sec1::{recover_sec1, verify_sec1};
pub use verify::verify;
#[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
pub use xbigint::{invmod_n, invmod_p, mulmod_n, mulmod_p, Precompile};

/// The modular backend of this build: the Xbigint instructions on RISC-V with
/// the `xbigint` feature.
#[cfg(all(target_arch = "riscv64", feature = "xbigint"))]
pub type Native = Precompile;
/// The modular backend of this build: RV64IM software arithmetic, since the
/// `xbigint` feature is off or the target is not RISC-V.
#[cfg(not(all(target_arch = "riscv64", feature = "xbigint")))]
pub type Native = Software;

/// The Xbigint source words for the secp256k1 moduli (prime slots 0 and 1).
/// `MULMOD` takes operand pointers in `a0` and `a1` and the result pointer in
/// `a2`; `INVMOD` takes the operand pointer in `a0` and the result pointer in
/// `a1`. Every pointer is 8-byte aligned.
pub mod words {
    /// `MULMOD` modulo [`P`](crate::P).
    pub const MULMOD_P: u32 = 0xc400_000b;
    /// `INVMOD` modulo [`P`](crate::P).
    pub const INVMOD_P: u32 = 0xc400_100b;
    /// `MULMOD` modulo [`N`](crate::N).
    pub const MULMOD_N: u32 = 0xc400_200b;
    /// `INVMOD` modulo [`N`](crate::N).
    pub const INVMOD_N: u32 = 0xc400_300b;
}

const N_MINUS_2: U256 = U256([N.0[0] - 2, N.0[1], N.0[2], N.0[3]]);

/// The modulus of an operation: the `xbigint` moduli `m = 0` and `m = 1`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Modulus {
    /// The base field prime [`P`].
    Base,
    /// The group order [`N`].
    Order,
}

/// The two modular operations. Every result is below the modulus and every
/// input may be any value below `2^256`.
///
/// The curve code is written for the Xbigint cost model, where `inv` costs the
/// same one instruction as `mul`: points stay affine and every group operation
/// inverts once. [`Software`] inverts by exponentiation and serves as the host
/// reference, not as a fast RV64IM backend.
pub trait Backend {
    /// `a·b mod m`.
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256;

    /// Writes `a·b mod m` directly into `out`.
    #[inline(always)]
    fn mul_into<'a>(
        &mut self,
        modulus: Modulus,
        a: &U256,
        b: &U256,
        out: &'a mut MaybeUninit<U256>,
    ) -> &'a mut U256 {
        out.write(self.mul(modulus, a, b))
    }

    /// Overwrites `out` with `a·b mod m`.
    #[inline(always)]
    fn mul_into_slot(&mut self, modulus: Modulus, a: &U256, b: &U256, out: &mut U256) {
        *out = self.mul(modulus, a, b);
    }

    /// `b⁻¹ mod m` for `b ≢ 0 mod m`, as `b^(m−2)`. Callers never pass zero:
    /// the Xbigint `INVMOD` stops the trace on a zero divisor.
    #[inline(never)]
    fn inv(&mut self, modulus: Modulus, b: &U256) -> U256 {
        match modulus {
            Modulus::Base => base_inverse(self, b),
            Modulus::Order => power(self, Modulus::Order, b, &N_MINUS_2),
        }
    }

    /// Writes `b⁻¹ mod m` directly into `out`.
    #[inline(always)]
    fn inv_into<'a>(
        &mut self,
        modulus: Modulus,
        b: &U256,
        out: &'a mut MaybeUninit<U256>,
    ) -> &'a mut U256 {
        out.write(self.inv(modulus, b))
    }

    /// Measurement hook for every software operation and phase change.
    /// Guests keep the empty default, which compiles to nothing.
    #[inline(always)]
    fn observe(&mut self, _event: Event) {}
}

/// A software operation or the start of a phase, reported to [`Backend::observe`].
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Event {
    Add(Modulus),
    /// A subtraction or a negation.
    Sub(Modulus),
    Phase(Phase),
}

/// The phases of one recovery or verification, in order. Verification has
/// no `Lift` or `Sqrt`.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Phase {
    /// `x³ + 7` from `r`.
    Lift,
    /// The square root `(x³ + 7)^((P+1)/4)` and its check.
    Sqrt,
    /// The scalar inverse: `r⁻¹ mod N` in recovery, `s⁻¹ mod N` in
    /// verification.
    ScalarInverse,
    /// The scalars and their GLV splits: `u1 = −z/r`, `u2 = s/r` in
    /// recovery, `u1 = z/s`, `u2 = r/s` in verification.
    Split,
    /// The odd multiples of the second point (`R` in recovery, the public
    /// key `Q` in verification) and the endomorphism images of both tables.
    Tables,
    /// The interleaved doublings and additions.
    Ladder,
}

/// Schoolbook 4×4 limb products with a folding reduction specialised to each
/// modulus `2^256 − c`. Not inlined, so that a trace can attribute its cycles.
#[derive(Clone, Copy, Debug, Default)]
pub struct Software;

impl Backend for Software {
    #[inline(never)]
    fn mul(&mut self, modulus: Modulus, a: &U256, b: &U256) -> U256 {
        let wide = mul_wide(a, b);
        match modulus {
            Modulus::Base => reduce(wide, &P_COMPLEMENT, &P),
            Modulus::Order => reduce(wide, &N_COMPLEMENT, &N),
        }
    }
}

/// `a^(2^count)·b mod P` for `count ≥ 1`, written into `out`.
#[inline(never)]
pub(crate) fn square_times_into<'a, B: Backend + ?Sized>(
    backend: &mut B,
    a: &U256,
    count: usize,
    b: &U256,
    out: &'a mut MaybeUninit<U256>,
) -> &'a mut U256 {
    debug_assert!(count >= 1);
    let mut buf0 = MaybeUninit::<U256>::uninit();
    let mut buf1 = MaybeUninit::<U256>::uninit();
    let s0 = backend.mul_into(Modulus::Base, a, a, &mut buf0);
    if count == 1 {
        return backend.mul_into(Modulus::Base, s0, b, out);
    }
    let s1 = backend.mul_into(Modulus::Base, s0, s0, &mut buf1);
    let mut rem = count - 2;
    while rem >= 4 {
        backend.mul_into_slot(Modulus::Base, s1, s1, s0);
        backend.mul_into_slot(Modulus::Base, s0, s0, s1);
        backend.mul_into_slot(Modulus::Base, s1, s1, s0);
        backend.mul_into_slot(Modulus::Base, s0, s0, s1);
        rem -= 4;
    }
    let final_sq: &U256 = match rem {
        0 => s1,
        1 => {
            backend.mul_into_slot(Modulus::Base, s1, s1, s0);
            s0
        }
        2 => {
            backend.mul_into_slot(Modulus::Base, s1, s1, s0);
            backend.mul_into_slot(Modulus::Base, s0, s0, s1);
            s1
        }
        _ => {
            backend.mul_into_slot(Modulus::Base, s1, s1, s0);
            backend.mul_into_slot(Modulus::Base, s0, s0, s1);
            backend.mul_into_slot(Modulus::Base, s1, s1, s0);
            s0
        }
    };
    backend.mul_into(Modulus::Base, final_sq, b, out)
}

/// libsecp256k1's addition chain to `a^(2^2−1)`, `a^(2^22−1)` and
/// `a^(2^223−1)`, the blocks of ones in `P − 2` and `(P + 1)/4`.
#[inline(always)]
pub(crate) fn chain<B: Backend + ?Sized>(backend: &mut B, a: &U256) -> [U256; 3] {
    let mut x2 = MaybeUninit::<U256>::uninit();
    let mut x3 = MaybeUninit::<U256>::uninit();
    let mut x22 = MaybeUninit::<U256>::uninit();
    let mut x44 = MaybeUninit::<U256>::uninit();
    let mut x223 = MaybeUninit::<U256>::uninit();
    let mut t0 = MaybeUninit::<U256>::uninit();
    let mut t1 = MaybeUninit::<U256>::uninit();
    let x2 = square_times_into(backend, a, 1, a, &mut x2);
    let x3 = square_times_into(backend, x2, 1, a, &mut x3);
    let x6 = square_times_into(backend, x3, 3, x3, &mut t0);
    let x9 = square_times_into(backend, x6, 3, x3, &mut t1);
    let x11 = square_times_into(backend, x9, 2, x2, &mut t0);
    let x22 = square_times_into(backend, x11, 11, x11, &mut x22);
    let x44 = square_times_into(backend, x22, 22, x22, &mut x44);
    let x88 = square_times_into(backend, x44, 44, x44, &mut t0);
    let x176 = square_times_into(backend, x88, 88, x88, &mut t1);
    let x220 = square_times_into(backend, x176, 44, x44, &mut t0);
    let x223 = square_times_into(backend, x220, 3, x3, &mut x223);
    [*x2, *x22, *x223]
}

/// `a^(P−2) mod P`, which is `a⁻¹` for `a ≢ 0`.
fn base_inverse<B: Backend + ?Sized>(backend: &mut B, a: &U256) -> U256 {
    let [x2, x22, x223] = chain(backend, a);
    let mut t0 = MaybeUninit::<U256>::uninit();
    let mut t1 = MaybeUninit::<U256>::uninit();
    let t = square_times_into(backend, &x223, 23, &x22, &mut t0);
    let t = square_times_into(backend, t, 5, a, &mut t1);
    let t = square_times_into(backend, t, 3, &x2, &mut t0);
    *square_times_into(backend, t, 2, a, &mut t1)
}

/// `a^e mod m` with a fixed 4-bit window.
fn power<B: Backend + ?Sized>(backend: &mut B, modulus: Modulus, a: &U256, e: &U256) -> U256 {
    let mut table = [ONE; 16];
    table[1] = *a;
    for i in 2..16 {
        table[i] = backend.mul(modulus, &table[i - 1], a);
    }
    let mut result = ONE;
    let mut started = false;
    for nibble in (0..64).rev() {
        if started {
            for _ in 0..4 {
                result = backend.mul(modulus, &result, &result);
            }
        }
        let window = ((e[nibble / 16] >> (4 * (nibble % 16))) & 15) as usize;
        if window != 0 {
            result = if started {
                backend.mul(modulus, &result, &table[window])
            } else {
                table[window]
            };
            started = true;
        }
    }
    result
}

/// An ECDSA signature over a 32-byte message hash, as integers.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Signature {
    /// The message hash, read as a big-endian integer; it may exceed `N`.
    pub z: U256,
    pub r: U256,
    pub s: U256,
    /// The recovery id: bit 0 is the parity of `R.y`, bit 1 selects `R.x = r + N`.
    pub v: u64,
}

/// Recovers the public key `(x, y)` of a signature, or `None` when `r` or `s`
/// is outside `[1, N)`, `v > 3`, `R.x` is not a curve abscissa, or the key is
/// the point at infinity. High `s` is accepted, as by Ethereum's `ecrecover`
/// precompile before its own `s` bound; the key is `r⁻¹·(s·R − z·G)`. The
/// scalar inverse has `r ∈ [1, N)`, and the curve code never inverts zero.
pub fn recover<B: Backend>(backend: &mut B, signature: &Signature) -> Option<[U256; 2]> {
    let Signature { z, r, s, v } = *signature;
    if v > 3 || r.is_zero() || !lt_n(&r) || s.is_zero() || !lt_n(&s) {
        return None;
    }
    let mut f = Ctx { backend };

    f.phase(Phase::Lift);
    let x = if v >= 2 {
        let (x, carry) = add4(&r, &N);
        if carry || !lt_p(&x) {
            return None;
        }
        x
    } else {
        r
    };
    let alpha = f.curve_rhs(&x);
    f.phase(Phase::Sqrt);
    let mut y = f.fsqrt(&alpha)?;
    if y[0] & 1 != v & 1 {
        y = f.fneg_nonzero(&y);
    }
    let point_r = Affine { x, y };

    f.phase(Phase::ScalarInverse);
    let r_inv = f.backend.inv(Modulus::Order, &r);
    f.phase(Phase::Split);
    let zr = f.backend.mul(Modulus::Order, &z, &r_inv);
    let u1 = sub_mod(&ZERO, &zr, &N);
    let u2 = f.backend.mul(Modulus::Order, &s, &r_inv);
    let q = f.double_mul(&u1, &u2, &point_r)??;
    Some([q.x, q.y])
}
