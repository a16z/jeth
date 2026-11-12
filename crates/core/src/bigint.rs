//! U256 modular arithmetic and MODEXP.

#![expect(
    clippy::inline_always,
    reason = "Guest word operations must stay in the caller to avoid register spills."
)]
#![expect(
    clippy::many_single_char_names,
    reason = "Limb variables follow Montgomery multiplication notation."
)]
use alloc::vec::Vec;
use alloy_primitives::U256;
use jolt_inlines_bigint::bigint256_mul_inline;

/// Shared DIV/MOD hook, also used after signed magnitudes are computed.
///
/// # Safety
/// `a` reads four aligned limbs. `b` reads and writes four disjoint aligned limbs.
#[cfg(feature = "bigint-inline")]
#[no_mangle]
pub unsafe extern "C" fn jeth_div_rem(a: *const u64, b: *mut u64, remainder: u64) {
    // SAFETY: the caller provides initialized, aligned, disjoint U256 storage.
    unsafe {
        let (q, r) = div_rem(&*a.cast::<U256>(), &*b.cast::<U256>());
        *b.cast::<U256>() = if remainder == 0 { q } else { r };
    }
}

/// Exact unsigned quotient and remainder. Zero divisors have EVM's zero result.
#[expect(clippy::expect_used, reason = "Wrong advice must reject the execution")]
#[inline(always)]
pub fn div_rem(a: &U256, b: &U256) -> (U256, U256) {
    if b.is_zero() {
        return (U256::ZERO, U256::ZERO);
    }
    let x = a.as_limbs();
    let y = b.as_limbs();
    if (x[1] | x[2] | x[3] | y[1] | y[2] | y[3]) == 0 {
        return (U256::from(x[0] / y[0]), U256::from(x[0] % y[0]));
    }
    if a < b {
        return (U256::ZERO, *a);
    }
    if *b == U256::from(1) {
        return (*a, U256::ZERO);
    }
    #[cfg(any(not(target_arch = "riscv64"), feature = "compute_advice"))]
    let quotient = *a / *b;
    // b >= 2^192 implies floor(a/b) < 2^64; otherwise read all four limbs.
    let q = if y[3] != 0 {
        U256::from(crate::advice::advice_u64!(quotient.as_limbs()[0]))
    } else {
        U256::from_limbs(core::array::from_fn(|_i| {
            crate::advice::advice_u64!(quotient.as_limbs()[_i])
        }))
    };
    let r = checked_div_remainder(a, b, &q).expect("invalid division advice");
    (q, r)
}

/// Check a = q*b+r as an integer, not modulo 2^256, and 0 <= r < b.
/// All U256 encodings are canonical. High product limbs and subtraction borrow
/// reject overflow aliases. For b>0, b*(q-q')=r'-r and |r'-r|<b force q=q', r=r'.
/// b=0 cannot pass the range check; div_rem handles it without advice. Zero q
/// is valid exactly when a<b. Signed callers retain input-derived signs,
/// truncation toward zero, dividend-signed remainder and MIN/-1 overflow.
#[inline(always)]
fn checked_div_remainder(a: &U256, b: &U256, q: &U256) -> Option<U256> {
    let product = quotient_product(q, b);
    if product[4..].iter().any(|&x| x != 0) {
        return None;
    }
    let mut limbs = [0; 4];
    let mut borrow = false;
    for i in 0..4 {
        let (v, b0) = a.as_limbs()[i].overflowing_sub(product[i]);
        let (v, b1) = v.overflowing_sub(u64::from(borrow));
        limbs[i] = v;
        borrow = b0 | b1;
    }
    let r = U256::from_limbs(limbs);
    if borrow || r >= *b {
        None
    } else {
        Some(r)
    }
}

/// Either branch computes the same exact product. Choosing the cheaper branch
/// from advice does not authorize a result: the full equality is still checked.
#[inline(always)]
fn quotient_product(q: &U256, b: &U256) -> [u64; 8] {
    let limbs = q.as_limbs();
    let divisor = b.as_limbs();
    // Commutativity permits either operand to supply the single word.
    // Both choices still compute the exact 512-bit integer product; the
    // equality and range check remain necessary and force the same unique q.
    let (large, word) = if (limbs[1] | limbs[2] | limbs[3]) == 0 {
        (divisor, limbs[0])
    } else if (divisor[1] | divisor[2] | divisor[3]) == 0 {
        (limbs, divisor[0])
    } else {
        return full_product(q, b);
    };
    let mut product = [0; 8];
    let mut carry = 0u128;
    for i in 0..4 {
        // For word>0, carry<=word-1, so the sum fits u128; word=0 gives zero.
        let value = u128::from(large[i]) * u128::from(word) + carry;
        product[i] = value as u64;
        carry = value >> 64;
    }
    product[4] = carry as u64;
    product
}

/// Shared hook for revm's MULMOD in the guest and native advice generator.
///
/// # Safety
/// `a` and `b` point to four initialized, aligned limbs each. `m` points to
/// four initialized, writable aligned limbs and does not overlap either input.
#[cfg(feature = "bigint-inline")]
#[no_mangle]
pub unsafe extern "C" fn jeth_mul_mod(a: *const u64, b: *const u64, m: *mut u64) {
    // SAFETY: U256 is transparent over four u64 limbs; the caller guarantees
    // readable inputs and a disjoint writable output.
    unsafe {
        mul_mod(
            &*a.cast::<U256>(),
            &*b.cast::<U256>(),
            &mut *m.cast::<U256>(),
        );
    }
}

/// `(a * b) % modulus`, written over `modulus`; zero when the modulus is zero.
#[inline(always)]
#[expect(
    clippy::expect_used,
    reason = "Invalid untrusted advice must terminate guest execution."
)]
pub fn mul_mod(a: &U256, b: &U256, modulus: &mut U256) {
    if modulus.as_limbs()[3] == 0 || *modulus == U256::MAX || (a >= modulus && b >= modulus) {
        *modulus = a.mul_mod(*b, *modulus);
        return;
    }
    // If either input is below m, floor(a*b/m) fits in 256 bits.
    #[cfg(any(not(target_arch = "riscv64"), feature = "compute_advice"))]
    let quotient = {
        let product: alloy_primitives::U512 = a.widening_mul(*b);
        product / alloy_primitives::U512::from(*modulus)
    };
    let q = U256::from_limbs(core::array::from_fn(|_i| {
        crate::advice::advice_u64!(quotient.as_limbs()[_i])
    }));
    *modulus = checked_mulmod_remainder(a, b, modulus, &q).expect("invalid MULMOD advice");
}

// The full products fit in eight limbs. The high-half and borrow checks
// establish a*b - q*m = r as an integer equality; r < m then fixes the remainder.
#[inline(always)]
fn checked_mulmod_remainder(a: &U256, b: &U256, m: &U256, q: &U256) -> Option<U256> {
    let lhs = full_product(a, b);
    let rhs = full_product(q, m);
    let mut out = [0; 4];
    let mut borrow = false;
    for i in 0..8 {
        let (v, b0) = lhs[i].overflowing_sub(rhs[i]);
        let (v, b1) = v.overflowing_sub(u64::from(borrow));
        borrow = b0 | b1;
        if i < 4 {
            out[i] = v;
        } else if v != 0 {
            return None;
        }
    }
    let r = U256::from_limbs(out);
    if borrow || r >= *m {
        None
    } else {
        Some(r)
    }
}

#[inline(always)]
fn full_product(a: &U256, b: &U256) -> [u64; 8] {
    #[cfg(target_arch = "riscv64")]
    {
        let mut out = [0; 8];
        // SAFETY: both inputs have four aligned limbs; output has eight.
        unsafe {
            bigint256_mul_inline(
                a.as_limbs().as_ptr(),
                b.as_limbs().as_ptr(),
                out.as_mut_ptr(),
            );
        }
        out
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        *a.widening_mul::<256, 4, 512, 8>(*b).as_limbs()
    }
}

/// MODEXP precompile arithmetic (`base^exp mod modulus`, big-endian operands)
/// for an odd modulus of 9..=32 significant bytes and a base of at most 32:
/// a 4-limb Montgomery ladder whose products come from the inline. Any other
/// shape returns `None` for the caller's software fallback (aurora is cheaper
/// than the fixed-width ladder on one-limb moduli). The result is the 32-byte
/// big-endian value; revm pads or truncates it to the modulus length.
pub fn modexp(base: &[u8], exp: &[u8], modulus: &[u8]) -> Option<Vec<u8>> {
    fn strip(bytes: &[u8]) -> &[u8] {
        let first = bytes.iter().position(|&b| b != 0).unwrap_or(bytes.len());
        &bytes[first..]
    }
    let (base, exp, modulus) = (strip(base), strip(exp), strip(modulus));
    if modulus.len() <= 8
        || modulus.len() > 32
        || base.len() > 32
        || modulus[modulus.len() - 1] & 1 == 0
    {
        return None;
    }
    let n = U256::from_be_slice(modulus);
    // -n^-1 mod 2^64 by Newton iteration (n0 is odd, so n0 is its own inverse mod 8).
    let n0 = n.as_limbs()[0];
    let mut inv = n0;
    for _ in 0..5 {
        inv = inv.wrapping_mul(2u64.wrapping_sub(n0.wrapping_mul(inv)));
    }
    let n_prime = inv.wrapping_neg();
    // R mod n with R = 2^256; every ladder value stays in Montgomery form (< n).
    let r = U256::ZERO.wrapping_sub(n) % n;
    // Keep MODEXP tape-free: its native reference uses aurora rather than this ladder.
    let a_bar = (U256::from_be_slice(base) % n).mul_mod(r, n);
    let mut x = r;
    for &byte in exp {
        for bit in (0..8).rev() {
            x = mont_mul(&x, &x, &n, n_prime);
            if (byte >> bit) & 1 == 1 {
                x = mont_mul(&x, &a_bar, &n, n_prime);
            }
        }
    }
    Some(
        mont_mul(&x, &U256::from(1), &n, n_prime)
            .to_be_bytes::<32>()
            .to_vec(),
    )
}

/// `a * b * 2^-256 mod n` for `a, b < n` (odd `n`, `n_prime = -n^-1 mod 2^64`):
/// inline product, then word-serial REDC.
#[inline(always)]
fn mont_mul(a: &U256, b: &U256, n: &U256, n_prime: u64) -> U256 {
    let mut t = [0u64; 9];
    // SAFETY: U256 is transparent over four aligned u64 limbs; `t` has
    // room for the eight product limbs written by the inline.
    unsafe {
        bigint256_mul_inline(a.as_limbs().as_ptr(), b.as_limbs().as_ptr(), t.as_mut_ptr());
    }
    let limbs = n.as_limbs();
    for i in 0..4 {
        let m = t[i].wrapping_mul(n_prime);
        let mut carry = 0u64;
        for j in 0..4 {
            let wide =
                u128::from(m) * u128::from(limbs[j]) + u128::from(t[i + j]) + u128::from(carry);
            t[i + j] = wide as u64;
            carry = (wide >> 64) as u64;
        }
        let mut k = i + 4;
        while carry != 0 {
            let (sum, c) = t[k].overflowing_add(carry);
            t[k] = sum;
            carry = u64::from(c);
            k += 1;
        }
    }
    let u = U256::from_limbs([t[4], t[5], t[6], t[7]]);
    if t[8] != 0 || u >= *n {
        u.wrapping_sub(*n)
    } else {
        u
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use alloy_primitives::{hex, U512};

    #[test]
    fn quotient_product_either_word_matches_wide_reference() {
        let mut state = 0x47d1_1112_2026_aa03;
        for round in 0..4096 {
            let a = U256::from_limbs(core::array::from_fn(|_| xorshift(&mut state)));
            let b = match round % 4 {
                0 => U256::ZERO,
                1 => U256::from(1),
                2 => U256::from(u64::MAX),
                _ => U256::from(xorshift(&mut state)),
            };
            let expected: U512 = a.widening_mul(b);
            assert_eq!(quotient_product(&a, &b), *expected.as_limbs());
            assert_eq!(quotient_product(&b, &a), *expected.as_limbs());
        }
        for b in [U256::from(2), U256::from(3), U256::from(u64::MAX)] {
            check_division(U256::MAX, b);
        }
    }

    fn check_division(a: U256, b: U256) {
        let expected = if b.is_zero() {
            (U256::ZERO, U256::ZERO)
        } else {
            a.div_rem(b)
        };
        assert_eq!(div_rem(&a, &b), expected);
        if !b.is_zero() {
            let (q, r) = expected;
            assert_eq!(checked_div_remainder(&a, &b, &q), Some(r));
            for i in 0..4 {
                let mut bad = *q.as_limbs();
                bad[i] ^= 1;
                assert_eq!(checked_div_remainder(&a, &b, &U256::from_limbs(bad)), None);
            }
            for bad in [
                q.wrapping_add(U256::from(1)),
                q.wrapping_sub(U256::from(1)),
                U256::ZERO,
                U256::MAX,
            ] {
                if bad != q {
                    assert_eq!(checked_div_remainder(&a, &b, &bad), None);
                }
            }
        }
        #[cfg(feature = "bigint-inline")]
        {
            use alloy_primitives::I256;
            use revm_interpreter::instructions::i256::{i256_div, i256_mod};
            let x = I256::from_raw(a);
            let y = I256::from_raw(b);
            let (q, r) = if b.is_zero() {
                (U256::ZERO, U256::ZERO)
            } else {
                (x.wrapping_div(y).into_raw(), x.wrapping_rem(y).into_raw())
            };
            assert_eq!(i256_div(a, b), q);
            assert_eq!(i256_mod(a, b), r);
        }
    }

    #[test]
    fn division_advice_boundaries_and_overflow_aliases() {
        for a in edge_values() {
            for b in edge_values() {
                check_division(a, b);
            }
        }
        // Wrapped equality alone would accept q*b=0 mod 2^256 here.
        let high = U256::from_limbs([0, 0, 0, 1 << 63]);
        assert_eq!(
            checked_div_remainder(&U256::ZERO, &high, &U256::from(2)),
            None
        );
        assert_eq!(
            checked_div_remainder(&U256::ZERO, &U256::ZERO, &U256::ZERO),
            None
        );
        assert_eq!(
            checked_div_remainder(&U256::from(7), &U256::from(3), &U256::ZERO),
            None
        );
        assert_eq!(
            checked_div_remainder(&U256::from(2), &U256::from(3), &U256::ZERO),
            Some(U256::from(2))
        );
    }

    #[test]
    fn division_advice_random_differential_and_wrong_words() {
        let mut state = 0x47d1_2026_1112_ee01u64;
        for round in 0..4096usize {
            let a = U256::from_limbs(core::array::from_fn(|i| {
                if i <= round % 4 {
                    xorshift(&mut state)
                } else {
                    0
                }
            }));
            let b = U256::from_limbs(core::array::from_fn(|i| {
                if i <= (round / 4) % 4 {
                    xorshift(&mut state)
                } else {
                    0
                }
            }));
            check_division(a, b);
        }
    }

    #[cfg(feature = "native-advice")]
    #[test]
    fn division_advice_tape_width_and_zero_bypass() {
        let a = U256::MAX;
        let b = U256::from_limbs([1, 2, 3, 4]);
        let (_, tape) = crate::advice::native::record(|| div_rem(&a, &b)).unwrap();
        assert_eq!(tape.len(), 8);
        assert_eq!(
            u64::from_le_bytes(tape.try_into().unwrap()),
            (a / b).as_limbs()[0]
        );
        let (_, tape) = crate::advice::native::record(|| div_rem(&a, &U256::from(3))).unwrap();
        assert_eq!(tape.len(), 32);
        let (_, tape) = crate::advice::native::record(|| {
            div_rem(&a, &U256::ZERO);
            div_rem(&U256::ZERO, &a);
            div_rem(&a, &U256::from(1));
        })
        .unwrap();
        assert!(tape.is_empty());
    }

    fn check(a: U256, b: U256, m: U256) {
        let mut got = m;
        mul_mod(&a, &b, &mut got);
        let expected = if m.is_zero() {
            U256::ZERO
        } else {
            // Independent of U256::mul_mod: form the full product and use
            // ordinary U512 division to obtain the remainder.
            let product: U512 = a.widening_mul(b);
            let remainder = product % U512::from(m);
            let limbs = remainder.as_limbs();
            U256::from_limbs([limbs[0], limbs[1], limbs[2], limbs[3]])
        };
        assert_eq!(got, expected, "a={a:#x} b={b:#x} m={m:#x}");
    }

    fn edge_values() -> [U256; 16] {
        let one = U256::from(1);
        let max = U256::MAX;
        let half = one << 255;
        [
            U256::ZERO,
            one,
            U256::from(2),
            U256::from(3),
            U256::from(u64::MAX),
            one << 64,
            (one << 64) + one,
            (one << 128) - one,
            one << 128,
            (one << 192) - one,
            half - one,
            half,
            half + one,
            U256::from_limbs([0x123_4567 | u64::MAX, u64::MAX, u64::MAX, u64::MAX >> 1]),
            max - one,
            max,
        ]
    }

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    #[test]
    fn edge_operands_match_ruint() {
        let vals = edge_values();
        for &a in &vals {
            for &b in &vals {
                for &m in &vals {
                    check(a, b, m);
                }
            }
        }
        for &m in &vals {
            if m > U256::from(1) {
                let n1 = m - U256::from(1);
                check(n1, n1, m);
                check(n1, U256::from(2), m);
            }
        }
    }

    #[test]
    fn random_operands_match_ruint() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        for round in 0..4000u32 {
            let mut limbs = [[0u64; 4]; 3];
            for (i, l) in limbs.iter_mut().enumerate() {
                // Vary the limb count (1..=4) so every ruint division path
                // (nx1, nx2, nxm) and short operands get exercised.
                let n = 1 + ((round as usize >> (2 * i)) & 3);
                for x in l.iter_mut().take(n) {
                    *x = xorshift(&mut state);
                }
                if round % 7 == 0 {
                    l[n - 1] |= 1 << 63;
                }
            }
            let [a, b, m] = limbs.map(U256::from_limbs);
            check(a, b, m);
            check(a, b, m & !U256::from(1));
            if !m.is_zero() {
                check(a % m, b % m, m);
            }
        }
    }

    #[test]
    fn full_width_products_across_normalization_shifts() {
        for shift in 0..64 {
            let modulus = U256::from_limbs([17, u64::MAX, 0, u64::MAX >> shift]);
            check(U256::MAX, U256::MAX, modulus);
            let reduced = modulus - U256::from(1);
            check(reduced, reduced, modulus);
            check(U256::MAX, modulus, modulus);
        }
    }

    #[test]
    fn quotient_hint_rejects_corruption() {
        let mut state = 0x76a4_93b8_125e_f019u64;
        for _ in 0..10_000 {
            let m =
                U256::from_limbs(core::array::from_fn(|_| xorshift(&mut state))) | U256::from(1);
            let a = U256::from_limbs(core::array::from_fn(|_| xorshift(&mut state))) % m;
            let b = U256::from_limbs(core::array::from_fn(|_| xorshift(&mut state)));
            let product: U512 = a.widening_mul(b);
            let (q, r) = product.div_rem(U512::from(m));
            let q = U256::from(q);
            let r = U256::from(r);
            assert_eq!(checked_mulmod_remainder(&a, &b, &m, &q), Some(r));
            for limb in 0..4 {
                let mut bad = *q.as_limbs();
                bad[limb] ^= 1;
                assert_eq!(
                    checked_mulmod_remainder(&a, &b, &m, &U256::from_limbs(bad)),
                    None
                );
            }
            if q != U256::MAX {
                assert_eq!(
                    checked_mulmod_remainder(&a, &b, &m, &(q + U256::from(1))),
                    None
                );
            }
            if q != U256::ZERO {
                assert_eq!(
                    checked_mulmod_remainder(&a, &b, &m, &(q - U256::from(1))),
                    None
                );
            }
        }
    }

    /// revm's `left_pad_vec_be`: the precompile returns exactly `len` bytes.
    fn pad(data: &[u8], len: usize) -> Vec<u8> {
        if data.len() < len {
            [vec![0; len - data.len()], data.to_vec()].concat()
        } else {
            data[data.len() - len..].to_vec()
        }
    }

    /// Shapes the ladder must take: odd modulus of 9..=32 significant bytes,
    /// base of at most 32.
    fn ladder_shape(base: &[u8], modulus: &[u8]) -> bool {
        let strip = |b: &[u8]| b.iter().skip_while(|&&x| x == 0).count();
        let (b, m) = (strip(base), strip(modulus));
        (9..=32).contains(&m) && b <= 32 && modulus[modulus.len() - 1] & 1 == 1
    }

    /// Runs the inline ladder, checks that it accepts exactly the shapes it
    /// is meant to, and compares accepted outputs with aurora-engine-modexp
    /// (revm's software path) at the precompile level.
    fn check_modexp(base: &[u8], exp: &[u8], modulus: &[u8]) -> bool {
        let got = modexp(base, exp, modulus);
        assert_eq!(got.is_some(), ladder_shape(base, modulus));
        if let Some(got) = &got {
            let want = aurora_engine_modexp::modexp(base, exp, modulus);
            assert_eq!(
                pad(got, modulus.len()),
                pad(&want, modulus.len()),
                "base={} exp={} modulus={}",
                hex::encode(base),
                hex::encode(exp),
                hex::encode(modulus)
            );
        }
        got.is_some()
    }

    fn be(x: U256) -> [u8; 32] {
        x.to_be_bytes()
    }

    const BN254_P: U256 = U256::from_limbs([
        0x3C20_8C16_D87C_FD47,
        0x9781_6A91_6871_CA8D,
        0xB850_45B6_8181_585D,
        0x3064_4E72_E131_A029,
    ]);
    const SECP256K1_N: U256 = U256::from_limbs([
        0xBFD2_5E8C_D036_4141,
        0xBAAE_DCE6_AF48_A03B,
        0xFFFF_FFFF_FFFF_FFFE,
        0xFFFF_FFFF_FFFF_FFFF,
    ]);

    fn odd_moduli() -> Vec<U256> {
        let one = U256::from(1);
        let mut out = vec![
            one,
            U256::from(3),
            U256::from(5),
            U256::from(7),
            U256::from(0xff),
            U256::from(u64::MAX),
            (one << 64) + one,
            (one << 128) - one,
            (one << 128) + one,
            (one << 192) + one,
            (one << 255) + one,
            (one << 255) - U256::from(19),
            U256::MAX,
            U256::MAX - (one << 128),
            BN254_P,
            SECP256K1_N,
        ];
        out.extend(edge_values().iter().filter(|m| m.bit(0)).copied());
        out
    }

    #[test]
    fn modexp_edge_inputs_match_aurora() {
        let one = U256::from(1);
        let exps: Vec<Vec<u8>> = vec![
            vec![],
            vec![0],
            vec![0; 5],
            vec![1],
            vec![2],
            vec![3],
            vec![1, 0, 1],
            [vec![0x80], vec![0; 31]].concat(),
            vec![0xff; 32],
            vec![0xff; 33],
            be(BN254_P - U256::from(2)).to_vec(),
            be(U256::MAX - one).to_vec(),
        ];
        for m in odd_moduli() {
            let bases = [
                U256::ZERO,
                one,
                U256::from(2),
                U256::from(3),
                m - one,
                m,
                m + one,
                one << 255,
                U256::MAX,
            ];
            let want = m > U256::from(u64::MAX);
            for b in bases {
                for e in &exps {
                    assert_eq!(check_modexp(&be(b), e, &be(m)), want);
                    // Minimal encodings and extra leading zeros give the same answer.
                    assert_eq!(
                        check_modexp(
                            &b.to_be_bytes_trimmed_vec(),
                            e,
                            &m.to_be_bytes_trimmed_vec()
                        ),
                        want
                    );
                    assert_eq!(
                        check_modexp(
                            &[vec![0; 9], be(b).to_vec()].concat(),
                            &[vec![0; 3], e.clone()].concat(),
                            &[vec![0; 17], be(m).to_vec()].concat()
                        ),
                        want
                    );
                }
            }
        }
    }

    /// A ladder product that is a nonzero multiple of n (every prime factor of n divides the
    /// base) leaves REDC at exactly n, so its final subtraction must take `u == n`:
    /// n = 3^41 (9 bytes) and 3^161 (32 bytes) with base 3, and n = 9k with base 3k.
    #[test]
    fn modexp_redc_boundary_matches_aurora() {
        let three = U256::from(3);
        for (k, exps) in [(41u64, [40u64, 41, 42, 1000]), (161, [160, 161, 162, 1000])] {
            let m = three.pow(U256::from(k));
            for e in exps {
                assert!(check_modexp(&be(three), &e.to_be_bytes(), &be(m)));
            }
        }
        let k = (U256::from(1) << 100) + U256::from(1);
        for e in [1, 2, 3] {
            assert!(check_modexp(&be(three * k), &[e], &be(U256::from(9) * k)));
        }
    }

    #[test]
    fn modexp_declines_unsupported_shapes() {
        let one = U256::from(1);
        let m = be(BN254_P);
        for even in [
            U256::ZERO,
            U256::from(2),
            U256::from(4),
            one << 64,
            U256::MAX - one,
        ] {
            assert!(!check_modexp(&be(U256::from(3)), &[5], &be(even)));
        }
        assert!(!check_modexp(&be(U256::from(3)), &[5], &[]));
        assert!(!check_modexp(&be(U256::from(3)), &[5], &[0; 32]));
        assert!(!check_modexp(
            &[vec![1], be(U256::from(3)).to_vec()].concat(),
            &[5],
            &m
        ));
        assert!(!check_modexp(
            &be(U256::from(3)),
            &[5],
            &[vec![1], m.to_vec()].concat()
        ));
        assert!(check_modexp(
            &[vec![0], be(U256::from(3)).to_vec()].concat(),
            &[5],
            &m
        ));
        // One-limb moduli stay on the software path, two limbs take the ladder.
        assert!(!check_modexp(&[3], &[5], &[0xff; 8]));
        assert!(!check_modexp(&[3], &[5], &be(U256::from(u64::MAX))));
        assert!(check_modexp(
            &[3],
            &[5],
            &[vec![1], vec![0; 7], vec![1]].concat()
        ));
        assert!(check_modexp(&[3], &[5], &be((one << 64) + one)));
    }

    #[test]
    fn modexp_random_inputs_match_aurora() {
        let mut state = 0xD1B5_4A32_D192_ED03u64;
        let bytes = |len: usize, state: &mut u64| -> Vec<u8> {
            (0..len).map(|_| xorshift(state) as u8).collect()
        };
        for round in 0..1500usize {
            let mut m = bytes(1 + round % 32, &mut state);
            let last = m.len() - 1;
            m[last] |= 1;
            if round % 5 == 0 {
                m[0] |= 0x80;
            }
            let b = bytes(round % 33, &mut state);
            let e = bytes(round % 41, &mut state);
            check_modexp(&b, &e, &m);
            if round % 3 == 0 {
                // Even modulus of the same size stays on the software path.
                m[last] &= !1;
                assert!(!check_modexp(&b, &e, &m));
            }
        }
    }
}
