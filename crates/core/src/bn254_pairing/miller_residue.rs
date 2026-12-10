//! BN254 pairing product check with the final exponentiation replaced by a
//! residue witness that is carried through the Miller loop.
//!
//! Notation: q is the base-field modulus, r the group order, x the curve
//! parameter and lambda = 6x + 2 + q - q^2 + q^3. r divides lambda, and r
//! divides q^6 + 1; a native test asserts both.
//!
//! The guest reads c and d in Fq12 and w in Fq6 from advice and accepts when
//!
//!   c * d = 1   and   f * d^(6x+2) * w = c^q * d^(q^2) * c^(q^3),
//!
//! where f is the Miller value of the product. The factor f * d^(6x+2) comes
//! out of the Miller loop itself: the loop starts at d in place of one and
//! multiplies by d or by c where the digit of 6x + 2 is +1 or -1.
//!
//! The two equations give f * w = c^lambda with c and w nonzero. c^lambda is
//! an r-th power because r divides lambda. Every nonzero element of Fq6 is an
//! r-th power in Fq12 because q^6 - 1 divides (q^12 - 1)/r. So f is an r-th
//! power, f^((q^12-1)/r) = 1, and the library's final exponentiation, whose
//! exponent is a multiple of (q^12-1)/r, gives one. No challenge is used and
//! nothing is deferred.
//!
//! Advice cannot assert a negative result: with flag 0 the guest runs the
//! library pairing, as before. The advice producer finds the witness with
//! unproven rows.

use super::Prepared;
use crate::advice::advice_u64;
use alloc::vec::Vec;
use ark_bn254::{Bn254, Config, Fq, Fq12, Fq2, Fq6, G1Affine};
use ark_ec::{
    bn::{g2::EllCoeff, BnConfig},
    pairing::Pairing,
    AffineRepr,
};
use ark_ff::{BigInt, Field, One, PrimeField};

/// The curve parameter.
#[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
const X: u64 = 4_965_661_367_192_848_881;
/// 6x + 2, the scalar the Miller loop runs over, least significant limb first.
#[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
const LOOP: [u64; 2] = [
    (6 * X as u128 + 2) as u64,
    ((6 * X as u128 + 2) >> 64) as u64,
];
/// Advised field elements: twelve of c, twelve of d, six of w.
const ELEMENTS: usize = 30;

// The loop below has no conjugation step and starts at the top digit.
const _: () = {
    let digits = <Config as BnConfig>::ATE_LOOP_COUNT;
    assert!(!<Config as BnConfig>::X_IS_NEGATIVE);
    assert!(digits[digits.len() - 1] == 1);
};

/// Multiplies `f` by one prepared line evaluated at `p`, as the library does
/// for a twist of type D.
fn ell(f: &mut Fq12, line: &EllCoeff<Config>, p: &G1Affine) {
    let (mut c0, mut c1) = (line.0, line.1);
    c0.mul_assign_by_fp(&p.y);
    c1.mul_assign_by_fp(&p.x);
    f.mul_by_034(&c0, &c1, &line.2);
}

/// Multiplies `f` by line number `index` of every pair.
fn lines_at(f: &mut Fq12, points: &[G1Affine], lines: &[Prepared], index: usize) {
    for (p, prepared) in points.iter().zip(lines) {
        ell(f, &prepared.ell_coeffs[index], p);
    }
}

/// The Miller loop of the library over finite pairs. With `scale` = (c, d)
/// the loop starts at d and multiplies by d at a digit +1 and by c at a digit
/// -1, so for c * d = 1 the result is the Miller value times d^(6x+2).
fn miller(points: &[G1Affine], lines: &[Prepared], scale: Option<(&Fq12, &Fq12)>) -> Fq12 {
    let digits = Config::ATE_LOOP_COUNT;
    let top = digits.len() - 1;
    let mut f = scale.map_or(Fq12::ONE, |(_, d)| *d);
    let mut index = 0;
    for i in (0..top).rev() {
        // The library skips the first squaring because it squares one.
        if scale.is_some() || i + 1 != top {
            f.square_in_place();
        }
        lines_at(&mut f, points, lines, index);
        index += 1;
        let digit = digits[i];
        if digit == 1 || digit == -1 {
            lines_at(&mut f, points, lines, index);
            index += 1;
            if let Some((c, d)) = scale {
                f *= if digit == 1 { d } else { c };
            }
        }
    }
    lines_at(&mut f, points, lines, index);
    lines_at(&mut f, points, lines, index + 1);
    f
}

/// Whether (c, d, w) is a witness for the scaled Miller value `acc`.
fn accepts(acc: &Fq12, c: &Fq12, d: &Fq12, w: &Fq6) -> bool {
    if !(*c * d).is_one() {
        return false;
    }
    let mut left = *acc;
    left.mul_assign_by_basefield(w);
    left == c.frobenius_map(1) * d.frobenius_map(2) * c.frobenius_map(3)
}

fn fq6(e: &[Fq]) -> Fq6 {
    Fq6::new(
        Fq2::new(e[0], e[1]),
        Fq2::new(e[2], e[3]),
        Fq2::new(e[4], e[5]),
    )
}

fn fq12(e: &[Fq]) -> Fq12 {
    Fq12::new(fq6(&e[..6]), fq6(&e[6..12]))
}

#[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
fn fq6_coefficients(v: &Fq6) -> [Fq; 6] {
    [v.c0.c0, v.c0.c1, v.c1.c0, v.c1.c1, v.c2.c0, v.c2.c1]
}

/// Whether the product of the pairings of the pairs is one. Decides as
/// `Bn254::multi_pairing(points, lines).0.is_one()`.
pub(super) fn check(points: Vec<G1Affine>, lines: Vec<Prepared>) -> bool {
    // The loop above takes finite pairs only; the caller passes no other.
    if points.len() != lines.len()
        || points.iter().any(|point| point.is_zero())
        || lines.iter().any(|prepared| prepared.infinity)
    {
        return Bn254::multi_pairing(points, lines).0.is_one();
    }
    #[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
    let supplied = witness::find(&points, &lines);
    let available = advice_u64!(u64::from(supplied.is_some()));
    assert!(available <= 1, "BN pairing witness flag");
    if available == 0 {
        return Bn254::multi_pairing(points, lines).0.is_one();
    }
    #[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
    let limbs: [[u64; 4]; ELEMENTS] = {
        let mut limbs = [[0; 4]; ELEMENTS];
        if let Some((c, d, w)) = supplied {
            let values = fq6_coefficients(&c.c0)
                .into_iter()
                .chain(fq6_coefficients(&c.c1))
                .chain(fq6_coefficients(&d.c0))
                .chain(fq6_coefficients(&d.c1))
                .chain(fq6_coefficients(&w));
            for (dst, value) in limbs.iter_mut().zip(values) {
                *dst = value.0 .0;
            }
        }
        limbs
    };
    let elements: [Fq; ELEMENTS] = core::array::from_fn(|_i| {
        // The tape carries Montgomery residues, as the slope advice does.
        let raw = BigInt(core::array::from_fn(|_j| advice_u64!(limbs[_i][_j])));
        assert!(
            raw < Fq::MODULUS,
            "noncanonical BN pairing witness coefficient"
        );
        Fq::new_unchecked(raw)
    });
    let c = fq12(&elements[..12]);
    let d = fq12(&elements[12..24]);
    let w = fq6(&elements[24..]);
    let acc = miller(&points, &lines, Some((&c, &d)));
    assert!(
        accepts(&acc, &c, &d, &w),
        "invalid BN pairing residue witness"
    );
    true
}

/// Witness generation. Runs where advice bodies run; none of it is proven and
/// none of it is trusted: `check` verifies what it returns.
#[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
mod witness {
    use super::{accepts, miller, Prepared, LOOP};
    use alloc::{vec, vec::Vec};
    use ark_bn254::{Fq, Fq12, Fq6, Fr, G1Affine};
    use ark_ff::{Field, PrimeField, Zero};
    use core::cmp::Ordering;

    // Natural numbers as little-endian limbs without a zero top limb.

    fn trimmed(mut value: Vec<u64>) -> Vec<u64> {
        while value.last() == Some(&0) {
            let _ = value.pop();
        }
        value
    }

    fn bits(value: &[u64]) -> usize {
        value
            .last()
            .map_or(0, |top| 64 * value.len() - top.leading_zeros() as usize)
    }

    fn bit(value: &[u64], index: usize) -> bool {
        value
            .get(index / 64)
            .is_some_and(|limb| (limb >> (index % 64)) & 1 == 1)
    }

    fn compare(left: &[u64], right: &[u64]) -> Ordering {
        left.len()
            .cmp(&right.len())
            .then_with(|| left.iter().rev().cmp(right.iter().rev()))
    }

    fn add(left: &[u64], right: &[u64]) -> Vec<u64> {
        let len = left.len().max(right.len());
        let mut out = Vec::with_capacity(len + 1);
        let mut carry = 0u128;
        for index in 0..len {
            let sum = u128::from(left.get(index).copied().unwrap_or(0))
                + u128::from(right.get(index).copied().unwrap_or(0))
                + carry;
            out.push(sum as u64);
            carry = sum >> 64;
        }
        out.push(carry as u64);
        trimmed(out)
    }

    /// `left - right` for `left >= right`.
    fn sub(left: &[u64], right: &[u64]) -> Vec<u64> {
        let mut out = Vec::with_capacity(left.len());
        let mut borrow = false;
        for (index, limb) in left.iter().enumerate() {
            let (first, under_first) = limb.overflowing_sub(right.get(index).copied().unwrap_or(0));
            let (second, under_second) = first.overflowing_sub(u64::from(borrow));
            out.push(second);
            borrow = under_first || under_second;
        }
        trimmed(out)
    }

    pub(super) fn mul(left: &[u64], right: &[u64]) -> Vec<u64> {
        let mut out = vec![0u64; left.len() + right.len()];
        for (row, left_limb) in left.iter().enumerate() {
            let mut carry = 0u128;
            for (column, right_limb) in right.iter().enumerate() {
                let term = u128::from(*left_limb) * u128::from(*right_limb)
                    + u128::from(out[row + column])
                    + carry;
                out[row + column] = term as u64;
                carry = term >> 64;
            }
            out[row + right.len()] = carry as u64;
        }
        trimmed(out)
    }

    fn shifted_right(value: &[u64], count: usize) -> Vec<u64> {
        let (limbs, small) = (count / 64, count % 64);
        let mut out = Vec::new();
        for (index, limb) in value.iter().enumerate().skip(limbs) {
            let high = if small == 0 {
                0
            } else {
                value.get(index + 1).copied().unwrap_or(0) << (64 - small)
            };
            out.push((limb >> small) | high);
        }
        trimmed(out)
    }

    /// Quotient and remainder of `value` by a nonzero `divisor`, one quotient
    /// bit a step, starting where the divisor first fits.
    pub(super) fn divide(value: &[u64], divisor: &[u64]) -> (Vec<u64>, Vec<u64>) {
        if compare(value, divisor) == Ordering::Less {
            return (Vec::new(), value.to_vec());
        }
        let shift = bits(value) - bits(divisor);
        let mut quotient = vec![0u64; shift / 64 + 1];
        // One bit shorter than the divisor, hence below it.
        let mut rest = shifted_right(value, shift + 1);
        for index in (0..=shift).rev() {
            rest = add(&rest, &rest);
            if bit(value, index) {
                rest = add(&rest, &[1]);
            }
            if compare(&rest, divisor) != Ordering::Less {
                rest = sub(&rest, divisor);
                quotient[index / 64] |= 1u64 << (index % 64);
            }
        }
        (trimmed(quotient), rest)
    }

    /// The inverse of `value` modulo `modulus` when the two are coprime.
    pub(super) fn inverse(value: &[u64], modulus: &[u64]) -> Option<Vec<u64>> {
        // Euclid on (r0, r1) with signed coefficients (negative, magnitude):
        // t * value = r modulo `modulus` on both rows at every step.
        let (mut r0, mut r1) = (modulus.to_vec(), divide(value, modulus).1);
        let mut t0 = (false, Vec::new());
        let mut t1 = (false, vec![1u64]);
        while !r1.is_empty() {
            let (quotient, rest) = divide(&r0, &r1);
            let product = mul(&quotient, &t1.1);
            // t0 - quotient * t1; the product has the sign of t1.
            let next = if t0.0 == t1.0 {
                if compare(&t0.1, &product) == Ordering::Less {
                    (!t0.0, sub(&product, &t0.1))
                } else {
                    (t0.0, sub(&t0.1, &product))
                }
            } else {
                (t0.0, add(&t0.1, &product))
            };
            (r0, r1) = (r1, rest);
            (t0, t1) = (t1, next);
        }
        if r0 != [1] {
            return None;
        }
        let (negative, magnitude) = t0;
        let reduced = divide(&magnitude, modulus).1;
        Some(if negative && !reduced.is_empty() {
            sub(modulus, &reduced)
        } else {
            reduced
        })
    }

    /// lambda^(-1) modulo (q^6 + 1)/r for lambda = 6x + 2 + q - q^2 + q^3.
    pub(super) fn root_exponent() -> Option<Vec<u64>> {
        let q = Fq::MODULUS.0.to_vec();
        let r = Fr::MODULUS.0.to_vec();
        let q2 = mul(&q, &q);
        let q3 = mul(&q2, &q);
        let (order, rest) = divide(&add(&mul(&q3, &q3), &[1]), &r);
        if !rest.is_empty() {
            return None;
        }
        let lambda = sub(&add(&add(&LOOP, &q), &q3), &q2);
        inverse(&lambda, &order)
    }

    /// A witness (c, d, w) for the product of the pairs, when the product of
    /// their pairings is one.
    pub(super) fn find(points: &[G1Affine], lines: &[Prepared]) -> Option<(Fq12, Fq12, Fq6)> {
        let f = miller(points, lines, None);
        let f_inverse = f.inverse()?;
        // ratio = f^(q^6 - 1). Its order divides q^6 + 1, and divides
        // (q^6 + 1)/r exactly when the pairing product is one.
        let mut ratio = f;
        let _ = ratio.conjugate_in_place();
        ratio *= &f_inverse;
        // Then root^lambda = ratio.
        let root = ratio.pow(root_exponent()?);
        // root * conj(root) = 1, so d = 1 + root has conj(d) = d / root and
        // c = 1/d has c^(q^6 - 1) = root. Then (c^lambda / f)^(q^6 - 1) = 1.
        let d = root + Fq12::ONE;
        let c = d.inverse()?;
        let power = c.pow(LOOP) * c.frobenius_map(1) * d.frobenius_map(2) * c.frobenius_map(3);
        let w = power * f_inverse;
        if !w.c1.is_zero() {
            return None;
        }
        let acc = miller(points, lines, Some((&c, &d)));
        accepts(&acc, &c, &d, &w.c0).then_some((c, d, w.c0))
    }
}

#[cfg(test)]
#[path = "miller_residue_tests.rs"]
mod tests;
