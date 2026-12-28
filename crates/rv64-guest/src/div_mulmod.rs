//! Verified RV64 guest hooks for the six EVM division-family opcodes (`DIV`,
//! `SDIV`, `MOD`, `SMOD`, `ADDMOD`, `MULMOD`).
//!
//! Every hinted word comes from `jeth_core::advice::div_hints` and is verified
//! locally with zero silent fallback. `MULMOD` proves exact integer equality
//! `a' * b == q * m + r` via CRT modulo the pairwise-coprime moduli `P`, `N`,
//! and `2`, whose product `2 * P * N > 2^512 > max(a' * b, q * m + r)`.

use core::mem::MaybeUninit;
use jeth_core::advice::div_hints::{
    add4, addmod_fast, assert_exhausted, div_rem_fast, eq_limbs, lt_limbs, mul_3x2, mul_4x1,
    mulmod_fast, sub4, top_limb, with_popped_slice, AddModFast,
};
use secp256k1_xbigint::{Backend, Modulus, Native, N, P, U256 as XbigU256};

/// `2^256 - P` for secp256k1 base prime `P`.
const P_C: u64 = 0x1_0000_03d1;

pub(crate) fn assert_hints_exhausted() {
    assert_exhausted();
}

#[inline(always)]
fn as_xbig(limbs: &[u64; 4]) -> &XbigU256 {
    const {
        assert!(core::mem::size_of::<XbigU256>() == core::mem::size_of::<[u64; 4]>());
        assert!(core::mem::align_of::<XbigU256>() == core::mem::align_of::<[u64; 4]>());
    }
    // SAFETY: `XbigU256` is `#[repr(C, align(8))] struct U256([u64; 4])`, layout-identical
    // to `[u64; 4]` (checked by the const assertions above).
    unsafe { &*core::ptr::from_ref(limbs).cast::<XbigU256>() }
}

#[inline(always)]
fn verify_div_rem_in_place<const RETURN_Q: bool>(a: &[u64; 4], b: &mut [u64; 4]) {
    let k = top_limb(b);
    let (q, p, p4) = match k {
        0 => with_popped_slice::<4, _>(4, |w| {
            let q = [w[0], w[1], w[2], w[3]];
            let (p, p4) = mul_4x1(&q, b[0]);
            (q, p, p4)
        }),
        1 => with_popped_slice::<3, _>(3, |w| {
            let q = [w[0], w[1], w[2], 0];
            let (p, p4) = mul_3x2([q[0], q[1], q[2]], [b[0], b[1]]);
            (q, p, p4)
        }),
        2 => with_popped_slice::<2, _>(2, |w| {
            let q = [w[0], w[1], 0, 0];
            let (p, p4) = mul_3x2([b[0], b[1], b[2]], [q[0], q[1]]);
            (q, p, p4)
        }),
        _ => with_popped_slice::<1, _>(1, |w| {
            let q = [w[0], 0, 0, 0];
            let (p, p4) = mul_4x1(b, q[0]);
            (q, p, p4)
        }),
    };
    assert!(p4 == 0, "div hint overflow");
    let (r, borrow) = sub4(a, &p);
    assert!(!borrow && lt_limbs(&r, b), "invalid div hint");
    *b = if RETURN_Q { q } else { r };
}

#[inline(always)]
pub(crate) fn div_in_place(a: &[u64; 4], b: &mut [u64; 4]) {
    if let Some((q, _)) = div_rem_fast(a, b) {
        *b = q;
        return;
    }
    verify_div_rem_in_place::<true>(a, b);
}

#[inline(always)]
pub(crate) fn rem_in_place(a: &[u64; 4], b: &mut [u64; 4]) {
    if let Some((_, r)) = div_rem_fast(a, b) {
        *b = r;
        return;
    }
    verify_div_rem_in_place::<false>(a, b);
}

#[inline(always)]
pub(crate) fn add_mod_in_place(a: &[u64; 4], b: &[u64; 4], m: &mut [u64; 4]) {
    let (sum, c_ab) = match addmod_fast(a, b, m) {
        AddModFast::Done(r) => {
            *m = r;
            return;
        }
        AddModFast::Hinted { sum, carry } => (sum, carry),
    };
    let k = top_limb(m);
    let count = if k == 0 { 4 } else { 5 - k };
    with_popped_slice::<4, ()>(count, |w| {
        let wp = w.as_ptr();
        // SAFETY: `count` is `4` (`k == 0`) or `5 - k` (`k in 1..=3`), matching each arm's reads.
        let (p_lo, p4) = unsafe {
            match k {
                0 => {
                    let (p, p4) = mul_4x1(&[*wp, *wp.add(1), *wp.add(2), *wp.add(3)], m[0]);
                    (p, u128::from(p4))
                }
                1 => {
                    let q_top = *wp.add(3);
                    assert!(q_top <= 1, "addmod hint q_top > 1");
                    let (mut p, p4_base) = mul_3x2([*wp, *wp.add(1), *wp.add(2)], [m[0], m[1]]);
                    let mut p4 = u128::from(p4_base);
                    if q_top != 0 {
                        let (l3, c3) = p[3].overflowing_add(m[0]);
                        p[3] = l3;
                        p4 += u128::from(m[1]) + u128::from(c3);
                    }
                    (p, p4)
                }
                2 => {
                    let q_top = *wp.add(2);
                    assert!(q_top <= 1, "addmod hint q_top > 1");
                    let (mut p, p4_base) = mul_3x2([m[0], m[1], m[2]], [*wp, *wp.add(1)]);
                    let mut p4 = u128::from(p4_base);
                    if q_top != 0 {
                        let (l2, c2) = p[2].overflowing_add(m[0]);
                        let (t3, c3a) = p[3].overflowing_add(m[1]);
                        let (l3, c3b) = t3.overflowing_add(u64::from(c2));
                        p[2] = l2;
                        p[3] = l3;
                        p4 += u128::from(m[2]) + u128::from(c3a | c3b);
                    }
                    (p, p4)
                }
                _ => {
                    let q_top = *wp.add(1);
                    assert!(q_top <= 1, "addmod hint q_top > 1");
                    let (mut p, p4_base) = mul_4x1(m, *wp);
                    let mut p4 = u128::from(p4_base);
                    if q_top != 0 {
                        let (l1, c1) = p[1].overflowing_add(m[0]);
                        let (t2, c2a) = p[2].overflowing_add(m[1]);
                        let (l2, c2b) = t2.overflowing_add(u64::from(c1));
                        let c2 = c2a | c2b;
                        let (t3, c3a) = p[3].overflowing_add(m[2]);
                        let (l3, c3b) = t3.overflowing_add(u64::from(c2));
                        p[1] = l1;
                        p[2] = l2;
                        p[3] = l3;
                        p4 += u128::from(m[3]) + u128::from(c3a | c3b);
                    }
                    (p, p4)
                }
            }
        };
        let (r, borrow) = sub4(&sum, &p_lo);
        assert!(
            p4 + u128::from(borrow) == u128::from(c_ab) && lt_limbs(&r, m),
            "invalid addmod hint"
        );
        *m = r;
    });
}

#[cfg(test)]
pub(crate) fn div_u256(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut out = *b;
    div_in_place(a, &mut out);
    out
}

#[cfg(test)]
pub(crate) fn rem_u256(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let mut out = *b;
    rem_in_place(a, &mut out);
    out
}

#[cfg(test)]
pub(crate) fn add_mod_u256(a: &[u64; 4], b: &[u64; 4], m: &[u64; 4]) -> [u64; 4] {
    let mut out = *m;
    add_mod_in_place(a, b, &mut out);
    out
}

#[inline(always)]
fn canonical_p(a: &[u64; 4]) -> [u64; 4] {
    if a[3] == u64::MAX && a[2] == u64::MAX && a[1] == u64::MAX && a[0] >= P.0[0] {
        [a[0] - P.0[0], 0, 0, 0]
    } else {
        *a
    }
}

#[inline(always)]
fn add_mod_p(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (mut sum, carry) = add4(a, b);
    if carry {
        let (l0, c0) = sum[0].overflowing_add(P_C);
        sum[0] = l0;
        if c0 {
            let (l1, c1) = sum[1].overflowing_add(1);
            sum[1] = l1;
            if c1 {
                let (l2, c2) = sum[2].overflowing_add(1);
                sum[2] = l2;
                if c2 {
                    sum[3] = sum[3].wrapping_add(1);
                }
            }
        }
        sum
    } else {
        canonical_p(&sum)
    }
}

#[inline(always)]
fn canonical_n(a: &[u64; 4]) -> [u64; 4] {
    if a[3] == u64::MAX && !lt_limbs(a, &N.0) {
        sub4(a, &N.0).0
    } else {
        *a
    }
}

#[inline(always)]
fn add_mod_n(a: &[u64; 4], b: &[u64; 4]) -> [u64; 4] {
    let (sum, carry) = add4(a, b);
    if carry {
        sub4(&sum, &N.0).0
    } else {
        canonical_n(&sum)
    }
}

#[cold]
#[inline(never)]
fn verify_mod_slow<const IS_P: bool>(
    lhs: &[u64; 4],
    qm: &[u64; 4],
    r0: u64,
    r1: u64,
    r2: u64,
    r3: u64,
) {
    let r = [r0, r1, r2, r3];
    if IS_P {
        let r_p = canonical_p(&r);
        let rhs_p = add_mod_p(qm, &r_p);
        assert!(eq_limbs(lhs, &rhs_p), "mulmod hint mod P mismatch");
    } else {
        let r_n = canonical_n(&r);
        let rhs_n = add_mod_n(qm, &r_n);
        assert!(eq_limbs(lhs, &rhs_n), "mulmod hint mod N mismatch");
    }
}

/// Assert `lhs == (qm + [r0, r1, r2, 0]) mod M` (`M = P` or `N`) for canonical `qm < M`.
/// Because `M[3] == u64::MAX`, any `qm[3] <= u64::MAX - 2` guarantees
/// `qm[3] + carry <= u64::MAX - 1 < M[3]`, avoiding both carry-out and reduction.
#[inline(always)]
fn verify_mod_short_r<const IS_P: bool>(lhs: &[u64; 4], qm: &[u64; 4], r0: u64, r1: u64, r2: u64) {
    let qm3 = qm[3];
    if qm3.wrapping_add(2) >= 2 {
        let (s0, c0) = qm[0].overflowing_add(r0);
        let (t1, c1a) = qm[1].overflowing_add(r1);
        let (s1, c1b) = t1.overflowing_add(u64::from(c0));
        let c1 = c1a | c1b;
        let (t2, c2a) = qm[2].overflowing_add(r2);
        let (s2, c2b) = t2.overflowing_add(u64::from(c1));
        let c2 = c2a | c2b;
        let s3 = qm3 + u64::from(c2);
        assert!(
            lhs[0] == s0 && lhs[1] == s1 && lhs[2] == s2 && lhs[3] == s3,
            "mulmod hint CRT mismatch"
        );
    } else {
        verify_mod_slow::<IS_P>(lhs, qm, r0, r1, r2, 0);
    }
}

/// Assert `lhs == (qm + [r0, r1, r2, r3]) mod M` (`M = P` or `N`) for canonical `qm < M`
/// and `r < 2^256`, keeping the common `r3 != u64::MAX` path in registers without stack copies.
#[inline(always)]
fn verify_mod_full_r<const IS_P: bool>(
    lhs: &[u64; 4],
    qm: &[u64; 4],
    r0: u64,
    r1: u64,
    r2: u64,
    r3: u64,
) {
    if r3 == u64::MAX {
        verify_mod_slow::<IS_P>(lhs, qm, r0, r1, r2, r3);
        return;
    }
    let ([mut s0, mut s1, mut s2, mut s3], carry) = add4(qm, &[r0, r1, r2, r3]);
    if carry {
        if IS_P {
            let (l0, c0) = s0.overflowing_add(P_C);
            s0 = l0;
            if c0 {
                let (l1, c1) = s1.overflowing_add(1);
                s1 = l1;
                if c1 {
                    let (l2, c2) = s2.overflowing_add(1);
                    s2 = l2;
                    if c2 {
                        s3 = s3.wrapping_add(1);
                    }
                }
            }
        } else {
            [s0, s1, s2, s3] = sub4(&[s0, s1, s2, s3], &N.0).0;
        }
    } else if s3 == u64::MAX {
        verify_mod_slow::<IS_P>(lhs, qm, r0, r1, r2, r3);
        return;
    }
    assert!(
        lhs[0] == s0 && lhs[1] == s1 && lhs[2] == s2 && lhs[3] == s3,
        "mulmod hint CRT mismatch"
    );
}

#[inline(always)]
fn lt3(a0: u64, a1: u64, a2: u64, b: &[u64; 4]) -> bool {
    if a2 != b[2] {
        return a2 < b[2];
    }
    if a1 != b[1] {
        return a1 < b[1];
    }
    a0 < b[0]
}

#[inline(always)]
fn verify_mul_mod_crt(
    a_eff: &[u64; 4],
    b: &[u64; 4],
    m: &mut [u64; 4],
    k: usize,
    q_limbs: &[u64; 4],
    r_slice: &[u64],
) {
    // P, N, and 2 are pairwise coprime and 2 * P * N > 2^512 > max(a_eff * b, q * m + r),
    // so congruence modulo 2, P, and N forces a_eff * b == q * m + r in Z.
    let mut backend = Native::default();
    let a_x = as_xbig(a_eff);
    let b_x = as_xbig(b);
    let q_x = as_xbig(q_limbs);
    let m_x = as_xbig(m);
    let mut lhs_slot = MaybeUninit::<XbigU256>::uninit();
    let mut qm_slot = MaybeUninit::<XbigU256>::uninit();
    let rp = r_slice.as_ptr();

    if k <= 2 {
        // SAFETY: callers pass `r_slice` of length `k + 1`.
        let (r0, r1, r2) = unsafe {
            match k {
                0 => (*rp, 0, 0),
                1 => (*rp, *rp.add(1), 0),
                _ => (*rp, *rp.add(1), *rp.add(2)),
            }
        };
        assert!(lt3(r0, r1, r2, m), "mulmod hint r >= m");
        assert!(
            (((a_eff[0] & b[0]) ^ (q_limbs[0] & m[0]) ^ r0) & 1) == 0,
            "mulmod hint parity mismatch"
        );

        let lhs_p = backend.mul_into(Modulus::Base, a_x, b_x, &mut lhs_slot);
        let qm_p = backend.mul_into(Modulus::Base, q_x, m_x, &mut qm_slot);
        verify_mod_short_r::<true>(&lhs_p.0, &qm_p.0, r0, r1, r2);

        backend.mul_into_slot(Modulus::Order, a_x, b_x, lhs_p);
        backend.mul_into_slot(Modulus::Order, q_x, m_x, qm_p);
        verify_mod_short_r::<false>(&lhs_p.0, &qm_p.0, r0, r1, r2);

        m[0] = r0;
        m[1] = r1;
        m[2] = r2;
        m[3] = 0;
    } else {
        // SAFETY: callers pass `r_slice` of length 4 when `k == 3`.
        let (r0, r1, r2, r3) = unsafe { (*rp, *rp.add(1), *rp.add(2), *rp.add(3)) };
        assert!(lt_limbs(&[r0, r1, r2, r3], m), "mulmod hint r >= m");
        assert!(
            (((a_eff[0] & b[0]) ^ (q_limbs[0] & m[0]) ^ r0) & 1) == 0,
            "mulmod hint parity mismatch"
        );

        let lhs_p = backend.mul_into(Modulus::Base, a_x, b_x, &mut lhs_slot);
        let qm_p = backend.mul_into(Modulus::Base, q_x, m_x, &mut qm_slot);
        verify_mod_full_r::<true>(&lhs_p.0, &qm_p.0, r0, r1, r2, r3);

        backend.mul_into_slot(Modulus::Order, a_x, b_x, lhs_p);
        backend.mul_into_slot(Modulus::Order, q_x, m_x, qm_p);
        verify_mod_full_r::<false>(&lhs_p.0, &qm_p.0, r0, r1, r2, r3);

        m[0] = r0;
        m[1] = r1;
        m[2] = r2;
        m[3] = r3;
    }
}

#[inline(always)]
pub(crate) fn mul_mod_in_place(a: &[u64; 4], b: &[u64; 4], m: &mut [u64; 4]) {
    if let Some(r) = mulmod_fast(a, b, m) {
        *m = r;
        return;
    }
    let k = top_limb(m);
    if !lt_limbs(a, m) && !lt_limbs(b, m) {
        with_popped_slice::<9, ()>(9, |w| {
            let wp = w.as_ptr();
            // SAFETY: `w.len() == 9` and `4 - k <= 4 < 9` for all `k in 0..=3`.
            let (p, p4) = unsafe {
                match k {
                    0 => mul_4x1(&[*wp, *wp.add(1), *wp.add(2), *wp.add(3)], m[0]),
                    1 => mul_3x2([*wp, *wp.add(1), *wp.add(2)], [m[0], m[1]]),
                    2 => mul_3x2([m[0], m[1], m[2]], [*wp, *wp.add(1)]),
                    _ => mul_4x1(m, *wp),
                }
            };
            assert!(p4 == 0, "mulmod pre-reduce overflow");
            let (a_red, borrow) = sub4(a, &p);
            assert!(
                !borrow && lt_limbs(&a_red, m),
                "invalid mulmod pre-reduce hint"
            );
            let q_off = 4 - k;
            // SAFETY: `q_off + 4 + (k + 1) == 9 == w.len()`.
            let (q_limbs, r_slice) = unsafe {
                (
                    &*wp.add(q_off).cast::<[u64; 4]>(),
                    core::slice::from_raw_parts(wp.add(q_off + 4), k + 1),
                )
            };
            verify_mul_mod_crt(&a_red, b, m, k, q_limbs, r_slice);
        });
    } else {
        with_popped_slice::<8, ()>(5 + k, |w| {
            let wp = w.as_ptr();
            // SAFETY: `4 + (k + 1) == 5 + k == w.len()`.
            let (q_limbs, r_slice) = unsafe {
                (
                    &*wp.cast::<[u64; 4]>(),
                    core::slice::from_raw_parts(wp.add(4), k + 1),
                )
            };
            verify_mul_mod_crt(a, b, m, k, q_limbs, r_slice);
        });
    }
}

#[cfg(test)]
pub(crate) fn mul_mod_u256(a: &[u64; 4], b: &[u64; 4], m: &[u64; 4]) -> [u64; 4] {
    let mut out = *m;
    mul_mod_in_place(a, b, &mut out);
    out
}

#[cfg(target_arch = "riscv64")]
mod hooks {
    use super::{add_mod_in_place, div_in_place, mul_mod_in_place, rem_in_place};

    #[no_mangle]
    pub unsafe extern "C" fn jeth_div_u256(a: *const u64, b: *mut u64) {
        // SAFETY: `revm-interpreter` passes valid, 8-aligned `U256` limb pointers.
        unsafe {
            div_in_place(&*a.cast::<[u64; 4]>(), &mut *b.cast::<[u64; 4]>());
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn jeth_rem_u256(a: *const u64, b: *mut u64) {
        // SAFETY: `revm-interpreter` passes valid, 8-aligned `U256` limb pointers.
        unsafe {
            rem_in_place(&*a.cast::<[u64; 4]>(), &mut *b.cast::<[u64; 4]>());
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn jeth_add_mod_u256(a: *const u64, b: *const u64, m: *mut u64) {
        // SAFETY: `revm-interpreter` passes valid, 8-aligned `U256` limb pointers.
        unsafe {
            add_mod_in_place(
                &*a.cast::<[u64; 4]>(),
                &*b.cast::<[u64; 4]>(),
                &mut *m.cast::<[u64; 4]>(),
            );
        }
    }

    #[no_mangle]
    pub unsafe extern "C" fn jeth_mul_mod_u256(a: *const u64, b: *const u64, m: *mut u64) {
        // SAFETY: `revm-interpreter` passes valid, 8-aligned `U256` limb pointers.
        unsafe {
            mul_mod_in_place(
                &*a.cast::<[u64; 4]>(),
                &*b.cast::<[u64; 4]>(),
                &mut *m.cast::<[u64; 4]>(),
            );
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloy_primitives::{U256, U512};
    use jeth_core::advice::div_hints::{
        load, push_addmod_hints, push_div_rem_hints, push_mulmod_hints, push_sdiv_hints,
        push_smod_hints, MIN_NEGATIVE_LIMBS,
    };
    use revm_interpreter::instructions::i256::{i256_div, i256_mod, MIN_NEGATIVE_VALUE};
    use std::panic::{catch_unwind, AssertUnwindSafe};

    #[track_caller]
    fn assert_panics(f: impl FnOnce()) {
        assert!(catch_unwind(AssertUnwindSafe(f)).is_err());
    }

    fn hinted_sdiv(first: U256, second: U256) -> U256 {
        revm_interpreter::instructions::i256::i256_div_with(first, second, |a, b| {
            *b = U256::from_limbs(div_u256(a.as_limbs(), b.as_limbs()));
        })
    }

    fn hinted_smod(first: U256, second: U256) -> U256 {
        revm_interpreter::instructions::i256::i256_mod_with(first, second, |a, b| {
            *b = U256::from_limbs(rem_u256(a.as_limbs(), b.as_limbs()));
        })
    }

    fn u512_from_limbs(limbs: &[u64; 4]) -> U512 {
        U512::from(U256::from_limbs(*limbs))
    }

    #[test]
    fn div_rem_rejects_wrong_hints() {
        let cases: [([u64; 4], [u64; 4]); 4] = [
            ([17, 1, 2, 3], [5, 0, 0, 0]),
            ([9, 10, 11, 12], [7, 3, 0, 0]),
            ([1, 2, 3, 0x400], [9, 8, 7, 0]),
            ([5, 6, 7, 0x8000_0000_0000_0001], [3, 2, 1, 4]),
        ];
        for (a, b) in cases {
            let mut valid = Vec::new();
            push_div_rem_hints(&a, &b, &mut valid);
            assert!(!valid.is_empty());

            let mut q_plus = valid.clone();
            q_plus[0] = q_plus[0].wrapping_add(1);
            load(q_plus.clone());
            assert_panics(|| {
                let _ = div_u256(&a, &b);
            });
            load(q_plus);
            assert_panics(|| {
                let _ = rem_u256(&a, &b);
            });

            let mut q_minus = valid.clone();
            q_minus[0] = q_minus[0].wrapping_sub(1);
            load(q_minus.clone());
            assert_panics(|| {
                let _ = div_u256(&a, &b);
            });
            load(q_minus);
            assert_panics(|| {
                let _ = rem_u256(&a, &b);
            });

            let mut flipped = valid.clone();
            let last = flipped.len() - 1;
            flipped[last] ^= 1u64 << 37;
            load(flipped);
            assert_panics(|| {
                let _ = div_u256(&a, &b);
            });

            let overflow_q = vec![u64::MAX; valid.len()];
            load(overflow_q);
            assert_panics(|| {
                let _ = div_u256(&a, &b);
            });
        }

        let sa = U256::from_limbs([1, 2, 3, 0x9000_0000_0000_0000]);
        let sb = U256::from_limbs([7, 8, 9, 0]);
        let mut sdiv_hints = Vec::new();
        push_sdiv_hints(sa.as_limbs(), sb.as_limbs(), &mut sdiv_hints);
        sdiv_hints[0] ^= 1;
        load(sdiv_hints);
        assert_panics(|| {
            let _ = hinted_sdiv(sa, sb);
        });

        let mut smod_hints = Vec::new();
        push_smod_hints(sa.as_limbs(), sb.as_limbs(), &mut smod_hints);
        smod_hints[0] ^= 1;
        load(smod_hints);
        assert_panics(|| {
            let _ = hinted_smod(sa, sb);
        });

        // Isolates `p4 == 0`: `3 * (T/2) = T + T/2`, so low product equals `a` and `r = 0 < b`.
        let half_t = [0, 0, 0, 1u64 << 63];
        load(vec![3]);
        assert_panics(|| {
            let _ = div_u256(&half_t, &half_t);
        });
        load(vec![3]);
        assert_panics(|| {
            let _ = rem_u256(&half_t, &half_t);
        });
        load(vec![3]);
        assert_panics(|| {
            let _ = hinted_sdiv(MIN_NEGATIVE_VALUE, MIN_NEGATIVE_VALUE);
        });
        load(vec![3]);
        assert_panics(|| {
            let _ = hinted_smod(MIN_NEGATIVE_VALUE, MIN_NEGATIVE_VALUE);
        });
    }

    #[test]
    fn signed_fixed_evm_vectors() {
        let neg = |v: u64| U256::ZERO.wrapping_sub(U256::from(v));
        let big_neg = U256::ZERO.wrapping_sub(U256::from_limbs([7, 0, 3, 1]));
        let big_div = U256::from_limbs([0, 0, 1, 0]);
        let vectors: [(U256, U256, U256, U256); 9] = [
            (U256::from(7), U256::from(2), U256::from(3), U256::from(1)),
            (neg(7), U256::from(2), neg(3), neg(1)),
            (U256::from(7), neg(2), neg(3), U256::from(1)),
            (neg(7), neg(2), U256::from(3), neg(1)),
            (MIN_NEGATIVE_VALUE, neg(1), MIN_NEGATIVE_VALUE, U256::ZERO),
            (
                MIN_NEGATIVE_VALUE,
                U256::from(1),
                MIN_NEGATIVE_VALUE,
                U256::ZERO,
            ),
            (
                MIN_NEGATIVE_VALUE,
                MIN_NEGATIVE_VALUE,
                U256::from(1),
                U256::ZERO,
            ),
            (U256::from(99), U256::ZERO, U256::ZERO, U256::ZERO),
            (
                big_neg,
                big_div,
                U256::ZERO.wrapping_sub(U256::from_limbs([3, 1, 0, 0])),
                neg(7),
            ),
        ];
        for (a, b, want_sdiv, want_smod) in vectors {
            let mut h = Vec::new();
            push_sdiv_hints(a.as_limbs(), b.as_limbs(), &mut h);
            load(h);
            assert_eq!(hinted_sdiv(a, b), want_sdiv);
            assert_hints_exhausted();

            let mut h = Vec::new();
            push_smod_hints(a.as_limbs(), b.as_limbs(), &mut h);
            load(h);
            assert_eq!(hinted_smod(a, b), want_smod);
            assert_hints_exhausted();
        }
    }

    #[test]
    fn addmod_rejects_wrong_hints_and_p4_overflows() {
        let a_max = [u64::MAX; 4];
        let b_max = [u64::MAX; 4];
        let m_2_192 = [0, 0, 0, 1];
        let mut valid = Vec::new();
        push_addmod_hints(&a_max, &b_max, &m_2_192, &mut valid);
        assert_eq!(valid, vec![u64::MAX, 1]);
        load(valid);
        assert_eq!(
            add_mod_u256(&a_max, &b_max, &m_2_192),
            [u64::MAX - 1, u64::MAX, u64::MAX, 0]
        );
        assert_hints_exhausted();

        load(vec![u64::MAX, 2]);
        assert_panics(|| {
            let _ = add_mod_u256(&a_max, &b_max, &m_2_192);
        });

        load(vec![u64::MAX - 1, 1]);
        assert_panics(|| {
            let _ = add_mod_u256(&a_max, &b_max, &m_2_192);
        });
        load(vec![u64::MAX, 0]);
        assert_panics(|| {
            let _ = add_mod_u256(&a_max, &b_max, &m_2_192);
        });

        let b_one = [1, 0, 0, 0];
        load(vec![u64::MAX, 1]);
        assert_panics(|| {
            let _ = add_mod_u256(&a_max, &b_one, &m_2_192);
        });

        // `q = B + 3` gives `p4 = B + 1`, `borrow = 0`, and `r = 3*B^3 - 2 < m_hi`, so a
        // narrowed `u64` accumulator would wrap `p4` to `1 == c_ab`; `u128` catches it.
        let m_hi = [0, 0, 0, u64::MAX];
        load(vec![3, 1]);
        assert_panics(|| {
            let _ = add_mod_u256(&a_max, &b_max, &m_hi);
        });

        // Isolates high-limb mismatch with `c_ab = 0`: `6 * (T/4) = T + T/2` gives `r = 0 < m`.
        let quarter_t = [0, 0, 0, 1u64 << 62];
        load(vec![6, 0]);
        assert_panics(|| {
            let _ = add_mod_u256(&quarter_t, &quarter_t, &quarter_t);
        });

        let a_no_carry = [0, 0, 0, 0x7000_0000_0000_0000];
        let b_no_carry = [0, 0, 0, 0x7000_0000_0000_0000];
        let m_k2 = [0, 0, 1, 0];
        load(vec![0, 0, 1]);
        assert_panics(|| {
            let _ = add_mod_u256(&a_no_carry, &b_no_carry, &m_k2);
        });

        let m_k1 = [13, 5, 0, 0];
        let mut h_k1 = Vec::new();
        push_addmod_hints(&a_no_carry, &b_no_carry, &m_k1, &mut h_k1);
        h_k1[0] = h_k1[0].wrapping_sub(1);
        load(h_k1);
        assert_panics(|| {
            let _ = add_mod_u256(&a_no_carry, &b_no_carry, &m_k1);
        });
    }

    #[test]
    fn mulmod_rejects_wrong_hints_and_isolates_crt_moduli() {
        let a = [u64::MAX; 4];
        let b = [0x1234, 0x5678, 0x9abc, 0xdef0];
        let m191 = [
            0xdead_beef_cafe_babe,
            0x1122_3344_5566_7788,
            0x7fff_ffff_ffff_ffff,
            0,
        ];
        let mut valid = Vec::new();
        push_mulmod_hints(&a, &b, &m191, &mut valid);
        assert_eq!(valid.len(), 2 + 4 + 3);

        let mut bad_qa_plus = valid.clone();
        bad_qa_plus[0] = bad_qa_plus[0].wrapping_add(1);
        load(bad_qa_plus);
        assert_panics(|| {
            let _ = mul_mod_u256(&a, &b, &m191);
        });

        let mut bad_qa_minus = valid.clone();
        bad_qa_minus[0] = bad_qa_minus[0].wrapping_sub(1);
        load(bad_qa_minus);
        assert_panics(|| {
            let _ = mul_mod_u256(&a, &b, &m191);
        });

        let mut bad_qa_ovf = valid;
        bad_qa_ovf[0] = u64::MAX;
        bad_qa_ovf[1] = u64::MAX;
        load(bad_qa_ovf);
        assert_panics(|| {
            let _ = mul_mod_u256(&a, &b, &m191);
        });

        // Pre-reduction CRT-consistent forgeries: each passes downstream CRT and `r < m`
        // for the unchecked intermediate, isolating `p4 == 0` and `a' < m`.
        let m_half_plus_1 = [1, 0, 0, 1u64 << 63];
        let a_eq_m = m_half_plus_1;
        let b_m_plus_1 = [2, 0, 0, 1u64 << 63];
        let m_minus_2 = [u64::MAX, u64::MAX, u64::MAX, (1u64 << 63) - 1];
        let mut h_pre_ovf = vec![2];
        h_pre_ovf.extend_from_slice(&m_minus_2);
        h_pre_ovf.extend_from_slice(&m_minus_2);
        load(h_pre_ovf);
        assert_panics(|| {
            let _ = mul_mod_u256(&a_eq_m, &b_m_plus_1, &m_half_plus_1);
        });

        let mut h_pre_ge = vec![0];
        h_pre_ge.extend_from_slice(&b_m_plus_1);
        h_pre_ge.extend_from_slice(&[0; 4]);
        load(h_pre_ge);
        assert_panics(|| {
            let _ = mul_mod_u256(&a_eq_m, &b_m_plus_1, &m_half_plus_1);
        });

        let one = [1, 0, 0, 0];
        let m_max = [u64::MAX; 4];
        let m_512 = u512_from_limbs(&m_max);
        let p_512 = u512_from_limbs(&P.0);
        let n_512 = u512_from_limbs(&N.0);
        let prod_1 = U512::from(1u64);

        // Shift by `2*N` so mod 2 and mod N hold and only mod P rejects.
        let forged_only_p: U512 = prod_1 + (n_512 << 1usize);
        let (qp, rp) = forged_only_p.div_rem(m_512);
        assert_eq!(forged_only_p % n_512, prod_1 % n_512);
        assert_eq!(forged_only_p.as_limbs()[0] & 1, 1);
        assert_ne!(forged_only_p % p_512, prod_1 % p_512);
        let mut h = Vec::new();
        h.extend_from_slice(&qp.as_limbs()[..4]);
        h.extend_from_slice(&rp.as_limbs()[..4]);
        load(h);
        assert_panics(|| {
            let _ = mul_mod_u256(&one, &one, &m_max);
        });

        // Shift by `2*P` so mod 2 and mod P hold and only mod N rejects.
        let forged_only_n: U512 = prod_1 + (p_512 << 1usize);
        let (qn, rn) = forged_only_n.div_rem(m_512);
        assert_eq!(forged_only_n % p_512, prod_1 % p_512);
        assert_eq!(forged_only_n.as_limbs()[0] & 1, 1);
        assert_ne!(forged_only_n % n_512, prod_1 % n_512);
        let mut h = Vec::new();
        h.extend_from_slice(&qn.as_limbs()[..4]);
        h.extend_from_slice(&rn.as_limbs()[..4]);
        load(h);
        assert_panics(|| {
            let _ = mul_mod_u256(&one, &one, &m_max);
        });

        // Shift by `P*N` so mod P and mod N hold and only mod 2 rejects.
        let p_times_n = U256::from_limbs(P.0).widening_mul::<256, 4, 512, 8>(U256::from_limbs(N.0));
        let forged_only_2 = prod_1 + p_times_n;
        let (q2, r2) = forged_only_2.div_rem(m_512);
        assert_eq!(q2.as_limbs()[4..], [0; 4]);
        assert_eq!(forged_only_2 % p_512, prod_1 % p_512);
        assert_eq!(forged_only_2 % n_512, prod_1 % n_512);
        assert_ne!(forged_only_2.as_limbs()[0] & 1, 1);
        let mut h = Vec::new();
        h.extend_from_slice(&q2.as_limbs()[..4]);
        h.extend_from_slice(&r2.as_limbs()[..4]);
        load(h);
        assert_panics(|| {
            let _ = mul_mod_u256(&one, &one, &m_max);
        });

        // Forged `(q - 1, r + m)` satisfies `a*b == q*m + r` in Z with `r >= m`.
        let m_small3 = [5, 0, 0, 1u64 << 62];
        let a_r = [2, 0, 0, 0];
        let b_r = [7, 0, 0, 1u64 << 62];
        let mut h_rge = Vec::new();
        h_rge.extend_from_slice(&[1, 0, 0, 0]);
        h_rge.extend_from_slice(&[9, 0, 0, 1u64 << 62]);
        load(h_rge);
        assert_panics(|| {
            let _ = mul_mod_u256(&a_r, &b_r, &m_small3);
        });

        // Short-remainder (`k <= 2`) noncanonical `r >= m` isolating `lt3(r0, r1, r2, m)`.
        load(vec![1, 0, 0, 0, 2, 1]);
        assert_panics(|| {
            let _ = mul_mod_u256(&[2, 0, 0, 0], &[1, 1, 0, 0], &[0, 1, 0, 0]);
        });

        for target_r in [P.0, N.0, [u64::MAX - 1, u64::MAX, u64::MAX, u64::MAX]] {
            let mut h_ok = Vec::new();
            push_mulmod_hints(&target_r, &one, &m_max, &mut h_ok);
            load(h_ok);
            assert_eq!(mul_mod_u256(&target_r, &one, &m_max), target_r);
            assert_hints_exhausted();
        }

        let short_rs = [
            [0u64, 0, 0],
            [1, 0, 0],
            [u64::MAX, u64::MAX, u64::MAX],
            [0x1_0000_03d1, 0, 1],
        ];
        for (is_p, modulus) in [(true, P.0), (false, N.0)] {
            let mod_512 = u512_from_limbs(&modulus);
            let qms = [
                [0, 0, 0, u64::MAX - 2],
                [u64::MAX, u64::MAX, u64::MAX, u64::MAX - 2],
                [0, 0, 0, u64::MAX - 1],
                [u64::MAX, u64::MAX, u64::MAX, u64::MAX - 1],
                [modulus[0] - 1, modulus[1], modulus[2], modulus[3]],
                [0, 0, 0, u64::MAX],
            ];
            for qm in qms {
                for [r0, r1, r2] in short_rs {
                    let want = (u512_from_limbs(&qm) + u512_from_limbs(&[r0, r1, r2, 0])) % mod_512;
                    let lhs = [
                        want.as_limbs()[0],
                        want.as_limbs()[1],
                        want.as_limbs()[2],
                        want.as_limbs()[3],
                    ];
                    let wrong = [lhs[0] ^ 1, lhs[1], lhs[2], lhs[3]];
                    if is_p {
                        verify_mod_short_r::<true>(&lhs, &qm, r0, r1, r2);
                        assert_panics(|| verify_mod_short_r::<true>(&wrong, &qm, r0, r1, r2));
                    } else {
                        verify_mod_short_r::<false>(&lhs, &qm, r0, r1, r2);
                        assert_panics(|| verify_mod_short_r::<false>(&wrong, &qm, r0, r1, r2));
                    }
                    for r3 in [0u64, u64::MAX - 1, u64::MAX] {
                        let want_full =
                            (u512_from_limbs(&qm) + u512_from_limbs(&[r0, r1, r2, r3])) % mod_512;
                        let lhs_full = [
                            want_full.as_limbs()[0],
                            want_full.as_limbs()[1],
                            want_full.as_limbs()[2],
                            want_full.as_limbs()[3],
                        ];
                        let wrong_full = [lhs_full[0] ^ 1, lhs_full[1], lhs_full[2], lhs_full[3]];
                        if is_p {
                            verify_mod_full_r::<true>(&lhs_full, &qm, r0, r1, r2, r3);
                            assert_panics(|| {
                                verify_mod_full_r::<true>(&wrong_full, &qm, r0, r1, r2, r3);
                            });
                        } else {
                            verify_mod_full_r::<false>(&lhs_full, &qm, r0, r1, r2, r3);
                            assert_panics(|| {
                                verify_mod_full_r::<false>(&wrong_full, &qm, r0, r1, r2, r3);
                            });
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn stream_framing_rejects_eof_missing_and_trailing_words() {
        let a = [1, 2, 3, 4];
        let b = [5, 6, 0, 0];
        let m = [7, 8, 9, 0];

        load(Vec::new());
        assert_panics(|| {
            let _ = div_u256(&a, &b);
        });
        load(Vec::new());
        assert_panics(|| {
            let _ = add_mod_u256(&a, &a, &b);
        });
        load(Vec::new());
        assert_panics(|| {
            let _ = mul_mod_u256(&a, &b, &m);
        });

        let mut h = Vec::new();
        push_mulmod_hints(&a, &b, &m, &mut h);
        h.pop();
        load(h);
        assert_panics(|| {
            let _ = mul_mod_u256(&a, &b, &m);
        });

        let mut h_extra = Vec::new();
        push_div_rem_hints(&a, &b, &mut h_extra);
        h_extra.push(0);
        load(h_extra);
        let _ = div_u256(&a, &b);
        assert_panics(assert_hints_exhausted);
    }

    #[test]
    fn differential_fuzz_all_six_opcodes_against_ruint() {
        fn next_u64(rng: &mut u64) -> u64 {
            *rng = rng.wrapping_add(0x9e37_79b9_7f4a_7c15);
            let mut z = *rng;
            z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
            z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
            z ^ (z >> 31)
        }
        fn rand_with_top(rng: &mut u64, k: usize) -> [u64; 4] {
            let mut limbs = [0u64; 4];
            for slot in limbs.iter_mut().take(k) {
                *slot = next_u64(rng);
            }
            limbs[k] = next_u64(rng) | 1;
            limbs
        }
        let mut rng = 0x517c_c1b7_2722_0a95u64;

        let check_all = |a: U256, b: U256, m: U256, expect_fast_div: bool| {
            let mut hints = Vec::new();

            push_div_rem_hints(a.as_limbs(), b.as_limbs(), &mut hints);
            if expect_fast_div {
                assert!(hints.is_empty());
            }
            load(core::mem::take(&mut hints));
            let expected_div = if b.is_zero() {
                U256::ZERO
            } else {
                a.wrapping_div(b)
            };
            assert_eq!(
                U256::from_limbs(div_u256(a.as_limbs(), b.as_limbs())),
                expected_div
            );
            assert_hints_exhausted();

            push_div_rem_hints(a.as_limbs(), b.as_limbs(), &mut hints);
            load(core::mem::take(&mut hints));
            let expected_rem = if b.is_zero() {
                U256::ZERO
            } else {
                a.wrapping_rem(b)
            };
            assert_eq!(
                U256::from_limbs(rem_u256(a.as_limbs(), b.as_limbs())),
                expected_rem
            );
            assert_hints_exhausted();

            push_sdiv_hints(a.as_limbs(), b.as_limbs(), &mut hints);
            load(core::mem::take(&mut hints));
            assert_eq!(hinted_sdiv(a, b), i256_div(a, b));
            assert_hints_exhausted();

            push_smod_hints(a.as_limbs(), b.as_limbs(), &mut hints);
            load(core::mem::take(&mut hints));
            assert_eq!(hinted_smod(a, b), i256_mod(a, b));
            assert_hints_exhausted();

            push_addmod_hints(a.as_limbs(), b.as_limbs(), m.as_limbs(), &mut hints);
            load(core::mem::take(&mut hints));
            let expected_addmod = if m.is_zero() {
                U256::ZERO
            } else {
                a.add_mod(b, m)
            };
            assert_eq!(
                U256::from_limbs(add_mod_u256(a.as_limbs(), b.as_limbs(), m.as_limbs())),
                expected_addmod
            );
            assert_hints_exhausted();

            push_mulmod_hints(a.as_limbs(), b.as_limbs(), m.as_limbs(), &mut hints);
            load(core::mem::take(&mut hints));
            let expected_mulmod = if m.is_zero() {
                U256::ZERO
            } else {
                let prod: U512 = a.widening_mul(b);
                let rem = prod % U512::from(m);
                U256::from_limbs([
                    rem.as_limbs()[0],
                    rem.as_limbs()[1],
                    rem.as_limbs()[2],
                    rem.as_limbs()[3],
                ])
            };
            assert_eq!(
                U256::from_limbs(mul_mod_u256(a.as_limbs(), b.as_limbs(), m.as_limbs())),
                expected_mulmod
            );
            assert_hints_exhausted();
        };

        let edges = [
            U256::ZERO,
            U256::from(1u64),
            U256::from(2u64),
            U256::from(u64::MAX),
            U256::MAX,
            U256::from_limbs(MIN_NEGATIVE_LIMBS),
            U256::from_limbs(P.0),
            U256::from_limbs(N.0),
            U256::from_limbs([0, 0, 0, 1]),
            U256::from_limbs([u64::MAX, u64::MAX, 0x7fff_ffff_ffff_ffff, 0]),
            U256::from_limbs([0x1234_5678, 0x9abc_def0, 0x4000_0000_0000_0000, 0]),
        ];
        for &a in &edges {
            for &b in &edges {
                for &m in &[
                    U256::ZERO,
                    U256::from(1u64),
                    U256::from(2u64),
                    U256::MAX,
                    U256::from_limbs(P.0),
                    U256::from_limbs(N.0),
                    U256::from_limbs([0x1234, 0x5678, 0x7fff_ffff_ffff_ffff, 0]),
                ] {
                    check_all(a, b, m, false);
                }
            }
        }

        for &(a, b, m) in &[
            (U256::MAX, U256::ZERO, U256::ZERO),
            (U256::MAX, U256::from(1u64), U256::from(1u64)),
            (U256::from(12345u64), U256::from(67u64), U256::from(89u64)),
            (U256::ZERO, U256::from_limbs([0, 1, 0, 0]), U256::MAX),
        ] {
            let mut h = Vec::new();
            push_div_rem_hints(a.as_limbs(), b.as_limbs(), &mut h);
            push_addmod_hints(a.as_limbs(), b.as_limbs(), m.as_limbs(), &mut h);
            push_mulmod_hints(a.as_limbs(), b.as_limbs(), m.as_limbs(), &mut h);
            assert!(h.is_empty());
            check_all(a, b, m, true);
        }
        {
            let a = U256::from(100u64);
            let b = U256::from_limbs([0, 1, 0, 0]);
            let m = U256::MAX;
            let mut h = Vec::new();
            push_div_rem_hints(a.as_limbs(), b.as_limbs(), &mut h);
            push_addmod_hints(a.as_limbs(), b.as_limbs(), m.as_limbs(), &mut h);
            assert!(h.is_empty());
            check_all(a, b, m, true);
        }

        for i in 0..2_000usize {
            let k_b = i & 3;
            let k_m = (i >> 2) & 3;
            let a = U256::from_limbs(rand_with_top(&mut rng, (i >> 4) & 3));
            let b = U256::from_limbs(rand_with_top(&mut rng, k_b));
            let mut m_limbs = rand_with_top(&mut rng, k_m);
            if i % 5 == 0 {
                m_limbs = [
                    next_u64(&mut rng),
                    next_u64(&mut rng),
                    (next_u64(&mut rng) & 0x7fff_ffff_ffff_ffff) | (1u64 << 62),
                    0,
                ];
            } else if i % 7 == 0 {
                m_limbs[3] = 0;
                if (m_limbs[0] | m_limbs[1] | m_limbs[2]) == 0 {
                    m_limbs[2] = 1;
                }
            }
            let m = U256::from_limbs(m_limbs);
            check_all(a, b, m, false);
        }
    }
}
