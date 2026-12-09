//! BN254 G2 arithmetic in affine coordinates with slopes taken from advice.
//!
//! A chord or tangent slope is the one solution of slope·denominator =
//! numerator for a nonzero denominator, so a slope that passes that check and
//! has canonical limbs fixes the sum of two curve points. Nothing is deferred
//! and no challenge is used: every result equals the one the projective
//! formulas give.

use crate::advice::advice_u64;
use alloc::vec::Vec;
use ark_bn254::{Config, Fq, Fq2, G2Affine};
use ark_ec::{
    bn::{
        g2::{EllCoeff, G2Prepared},
        BnConfig,
    },
    AffineRepr,
};
use ark_ff::{AdditiveGroup, BigInt, Field, PrimeField, Zero};

/// The curve parameter.
const X: u64 = 4_965_661_367_192_848_881;
/// 6·X², the scalar of the subgroup equation [6·X²]P = ψ(P). Below 2^127.
const SIX_X_SQUARED: u128 = 6 * (X as u128) * (X as u128);

#[cfg_attr(
    any(feature = "compute_advice", not(target_arch = "riscv64")),
    expect(clippy::expect_used, reason = "callers exclude zero denominators")
)]
fn advised_slope(numerator: Fq2, denominator: Fq2) -> Fq2 {
    #[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
    let limbs = {
        let slope = numerator * denominator.inverse().expect("nonzero slope denominator");
        [slope.c0.0 .0, slope.c1.0 .0]
    };
    let part = |_i: usize| {
        // The tape carries Montgomery residues, as the G1 slope does.
        let raw = BigInt(core::array::from_fn(|_j| advice_u64!(limbs[_i][_j])));
        assert!(raw < Fq::MODULUS, "noncanonical slope advice");
        Fq::new_unchecked(raw)
    };
    let c0 = part(0);
    let c1 = part(1);
    let slope = Fq2::new(c0, c1);
    assert!(slope * denominator == numerator, "invalid slope advice");
    slope
}

/// Numerator and denominator of the slope through two finite curve points,
/// or nothing when their sum is the identity.
fn slope_parts(p: &G2Affine, q: &G2Affine) -> Option<(Fq2, Fq2)> {
    if p.x == q.x {
        if p.y != q.y || p.y.is_zero() {
            return None;
        }
        let xx = p.x.square();
        Some((xx.double() + xx, p.y.double()))
    } else {
        Some((p.y - q.y, p.x - q.x))
    }
}

/// The sum of two curve points; complete.
fn add(p: G2Affine, q: G2Affine) -> G2Affine {
    if p.is_zero() {
        return q;
    }
    if q.is_zero() {
        return p;
    }
    let Some((numerator, denominator)) = slope_parts(&p, &q) else {
        return G2Affine::identity();
    };
    let slope = advised_slope(numerator, denominator);
    let x = slope.square() - p.x - q.x;
    let y = slope * (p.x - x) - p.y;
    G2Affine::new_unchecked(x, y)
}

/// Width-four signed digits of a value below 2^127, least significant first.
fn signed_digits(mut value: u128) -> ([i8; 130], usize) {
    let mut digits = [0i8; 130];
    let mut len = 0;
    while value != 0 {
        if value & 1 == 1 {
            let low = (value & 15) as i8;
            let digit = if low >= 8 { low - 16 } else { low };
            digits[len] = digit;
            let step = u128::from(digit.unsigned_abs());
            value = if digit > 0 {
                value - step
            } else {
                value + step
            };
        }
        value >>= 1;
        len += 1;
    }
    (digits, len)
}

/// The untwist-Frobenius-twist map, which acts on G2 as multiplication by p.
fn psi(point: &G2Affine) -> G2Affine {
    let mut x = point.x;
    x.frobenius_map_in_place(1);
    x *= Config::TWIST_MUL_BY_Q_X;
    let mut y = point.y;
    y.frobenius_map_in_place(1);
    y *= Config::TWIST_MUL_BY_Q_Y;
    G2Affine::new_unchecked(x, y)
}

/// Whether a finite point of the twist curve lies in G2, by the equation
/// [6·X²]P = ψ(P), with the left side computed by checked affine additions.
pub(super) fn in_subgroup(point: &G2Affine) -> bool {
    let twice = add(*point, *point);
    let mut table = [*point; 4];
    for i in 1..4 {
        table[i] = add(table[i - 1], twice);
    }
    let (digits, len) = signed_digits(SIX_X_SQUARED);
    let mut result = G2Affine::identity();
    for bit in (0..len).rev() {
        result = add(result, result);
        let digit = digits[bit];
        if digit != 0 {
            let addend = table[(digit.unsigned_abs() / 2) as usize];
            result = add(result, if digit > 0 { addend } else { -addend });
        }
    }
    result == psi(point)
}

/// One Miller-loop step from `t` to `t + q`: pushes the line through the two
/// points (the tangent when they are equal), scaled so that its coefficient
/// at y is one, and returns the sum. Nothing when the step is not a chord or
/// a tangent with a finite sum.
fn line(t: &G2Affine, q: &G2Affine, lines: &mut Vec<EllCoeff<Config>>) -> Option<G2Affine> {
    if t.is_zero() || q.is_zero() {
        return None;
    }
    let (numerator, denominator) = slope_parts(t, q)?;
    let slope = advised_slope(numerator, denominator);
    lines.push((Fq2::ONE, -slope, slope * q.x - q.y));
    let x = slope.square() - t.x - q.x;
    Some(G2Affine::new_unchecked(x, slope * (t.x - x) - t.y))
}

/// An addition step of the Miller loop: [`line`] for two points the loop
/// holds as different. Nothing when their abscissas are equal: the points are
/// then equal or opposite and have no chord, and [`line`] alone would take
/// the tangent of equal points, which is the line of a doubling step. No
/// point of G2 reaches this case; the check makes that independent of the
/// caller.
fn chord(t: &G2Affine, q: &G2Affine, lines: &mut Vec<EllCoeff<Config>>) -> Option<G2Affine> {
    if t.x == q.x {
        return None;
    }
    line(t, q, lines)
}

/// The Miller-loop lines of a finite point of G2, in the order the library's
/// preparation emits them. Each line is the library's line divided by its
/// coefficient at y, a nonzero element of Fq2, and the final exponentiation
/// sends such factors to one, so every pairing check decides as before.
/// Nothing when a step is degenerate (a doubling with no finite sum, or an
/// addition of two points with one abscissa): the caller then uses the library.
pub(super) fn prepare(point: &G2Affine) -> Option<G2Prepared<Config>> {
    let mut lines = Vec::with_capacity(Config::ATE_LOOP_COUNT.len() + 24);
    let negative = -*point;
    let mut r = *point;
    for bit in Config::ATE_LOOP_COUNT.iter().rev().skip(1) {
        r = line(&r, &r, &mut lines)?;
        match *bit {
            1 => r = chord(&r, point, &mut lines)?,
            -1 => r = chord(&r, &negative, &mut lines)?,
            _ => {}
        }
    }
    let q1 = psi(point);
    let mut q2 = psi(&q1);
    if Config::X_IS_NEGATIVE {
        r.y = -r.y;
    }
    q2.y = -q2.y;
    r = chord(&r, &q1, &mut lines)?;
    let _ = chord(&r, &q2, &mut lines)?;
    Some(G2Prepared {
        ell_coeffs: lines,
        infinity: false,
    })
}

#[cfg(test)]
mod tests {
    use super::*;
    use ark_ec::CurveGroup;

    #[test]
    fn six_x_squared_fits_the_digit_recoding() {
        const { assert!(SIX_X_SQUARED < 1 << 127) };
        let (digits, len) = signed_digits(SIX_X_SQUARED);
        let mut value = 0i128;
        for digit in digits[..len].iter().rev() {
            value = 2 * value + i128::from(*digit);
        }
        assert_eq!(value as u128, SIX_X_SQUARED);
    }

    #[test]
    fn addition_matches_the_library() {
        let g = G2Affine::generator();
        let zero = G2Affine::identity();
        assert_eq!(add(zero, zero), zero);
        assert_eq!(add(zero, g), g);
        assert_eq!(add(g, zero), g);
        assert_eq!(add(g, -g), zero);
        assert_eq!(add(g, g), g.into_group().double().into_affine());
        let mut p = g;
        for i in 2..40u64 {
            p = add(p, g);
            assert_eq!(p, g.mul_bigint([i]).into_affine());
        }
    }

    #[test]
    fn prepared_lines_give_the_library_pairing() {
        use ark_bn254::{Bn254, G1Affine};
        use ark_ec::pairing::Pairing;
        let (g1, g2) = (G1Affine::generator(), G2Affine::generator());
        for i in 1..12u64 {
            let p = g1.mul_bigint([3 * i + 1]).into_affine();
            let q = g2.mul_bigint([i, 7 * i]).into_affine();
            let lines = prepare(&q).unwrap();
            assert_eq!(lines.ell_coeffs.len(), 87);
            assert_eq!(Bn254::multi_pairing([p], [lines]), Bn254::pairing(p, q));
        }
    }

    #[test]
    fn addition_step_refuses_equal_abscissas() {
        let g = G2Affine::generator();
        let twice = add(g, g);
        let mut lines = Vec::new();
        assert!(chord(&g, &g, &mut lines).is_none());
        assert!(chord(&g, &-g, &mut lines).is_none());
        assert!(lines.is_empty());
        // The doubling step still takes the tangent of the same pair.
        assert_eq!(line(&g, &g, &mut lines), Some(twice));
        assert_eq!(lines.len(), 1);
        // Different abscissas: the chord, and the line `line` gives.
        let mut direct = Vec::new();
        let sum = chord(&g, &twice, &mut lines);
        assert_eq!(sum, line(&g, &twice, &mut direct));
        assert_eq!(sum, Some(add(g, twice)));
        assert_eq!(lines.len(), 2);
        assert_eq!(lines[1], direct[0]);
    }

    #[test]
    fn preparation_refuses_a_point_with_a_degenerate_addition_step() {
        // (0, 1) has order three on y² = x³ + 1: its tangent is horizontal, so
        // twice the point is its opposite. The step formulas do not read the
        // curve constant, so the running point is this point or its opposite
        // at every step and the first addition step meets equal abscissas.
        let point = G2Affine::new_unchecked(Fq2::ZERO, Fq2::ONE);
        assert_eq!(add(point, point), -point);
        assert!(prepare(&point).is_none());
    }

    #[test]
    fn subgroup_test_matches_the_library() {
        let generator = G2Affine::generator();
        for i in 1..20u64 {
            let p = generator.mul_bigint([i, i]).into_affine();
            assert!(p.is_in_correct_subgroup_assuming_on_curve());
            assert!(in_subgroup(&p));
        }
        let mut outside = 0;
        for i in 1..200u64 {
            let x = Fq2::new(Fq::from(i), Fq::from(1u64));
            let coeff_b =
                <ark_bn254::g2::Config as ark_ec::short_weierstrass::SWCurveConfig>::COEFF_B;
            let Some(y) = (x.square() * x + coeff_b).sqrt() else {
                continue;
            };
            let point = G2Affine::new_unchecked(x, y);
            assert!(point.is_on_curve());
            let expected = point.is_in_correct_subgroup_assuming_on_curve();
            assert_eq!(in_subgroup(&point), expected);
            outside += usize::from(!expected);
        }
        assert!(outside > 50);
    }
}
