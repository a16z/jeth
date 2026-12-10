use super::witness::{divide, find, inverse, mul, root_exponent};
use super::*;
use alloc::{vec, vec::Vec};
use ark_bn254::{Fr, G2Affine};
use ark_ec::{pairing::MillerLoopOutput, CurveGroup};
use ark_ff::Zero;
use num_bigint::BigUint;

fn big(limbs: &[u64]) -> BigUint {
    BigUint::from_bytes_le(
        &limbs
            .iter()
            .flat_map(|limb| limb.to_le_bytes())
            .collect::<Vec<_>>(),
    )
}

fn common_divisor(mut left: BigUint, mut right: BigUint) -> BigUint {
    while right != BigUint::default() {
        (left, right) = (right.clone(), left % right);
    }
    left
}

fn element(seed: u64) -> Fq12 {
    let mut state = seed;
    Fq12::from_base_prime_field_elems((0..12).map(|_| {
        state = state
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1);
        Fq::from(state)
    }))
    .unwrap()
}

/// `count` finite pairs whose G2 lines come from the generator table, from
/// the advised affine preparation and from the library preparation.
fn fixture(count: u64) -> (Vec<G1Affine>, Vec<Prepared>) {
    (0..count)
        .map(|i| {
            let point = G1Affine::generator().mul_bigint([3 * i + 2]).into_affine();
            let twist = G2Affine::generator()
                .mul_bigint([5 * i + 1, i])
                .into_affine();
            let lines = if i == 0 {
                super::super::generator::prepared()
            } else if i % 2 == 1 {
                super::super::affine::prepare(&twist).unwrap()
            } else {
                Prepared::from(twist)
            };
            (point, lines)
        })
        .unzip()
}

/// Two pairs with e(sG, tH) * e(-(st + offset)G, H): one exactly when
/// `offset` is zero.
fn product(s: u64, t: u64, offset: u64) -> (Vec<G1Affine>, Vec<Prepared>) {
    let (g, h) = (G1Affine::generator(), G2Affine::generator());
    let first = g.mul_bigint([s]).into_affine();
    let second = (-g.mul_bigint([s * t + offset])).into_affine();
    let twist = h.mul_bigint([t]).into_affine();
    (
        vec![first, second],
        vec![
            super::super::affine::prepare(&twist).unwrap(),
            super::super::generator::prepared(),
        ],
    )
}

fn library(points: &[G1Affine], lines: &[Prepared]) -> bool {
    Bn254::multi_pairing(points.to_vec(), lines.to_vec())
        .0
        .is_one()
}

#[test]
fn exponent_identities() {
    let q = big(&Fq::MODULUS.0);
    let r = big(&Fr::MODULUS.0);
    let x = BigUint::from(X);
    let zero = BigUint::default();
    let one = BigUint::from(1u8);
    assert_eq!(Config::X, &[X]);
    // The loop digits spell 6x + 2.
    let mut value = 0i128;
    for digit in Config::ATE_LOOP_COUNT.iter().rev() {
        value = 2 * value + i128::from(*digit);
    }
    assert_eq!(value, i128::from(X) * 6 + 2);
    assert_eq!(big(&LOOP), 6u8 * &x + 2u8);
    // Soundness uses these three facts and nothing else about the numbers.
    let lambda = 6u8 * &x + 2u8 + &q + q.pow(3) - q.pow(2);
    assert_eq!(&lambda % &r, zero);
    let full = q.pow(12) - &one;
    let cofactor = &full / &r;
    assert_eq!(&cofactor * &r, full);
    assert_eq!(&cofactor % (q.pow(6) - &one), zero);
    // The library raises to (q^6 - 1)(q^2 + 1) and then to this hard exponent,
    // a multiple of (q^4 - q^2 + 1)/r: in all a multiple of the cofactor.
    let k = (q.pow(4) - q.pow(2) + &one) / &r;
    assert_eq!((q.pow(6) - &one) * (q.pow(2) + &one) * &k, cofactor);
    let hard = q.pow(3) * (12u8 * x.pow(3) + 6u8 * x.pow(2) + 4u8 * &x - 1u8)
        + q.pow(2) * (12u8 * x.pow(3) + 6u8 * x.pow(2) + 6u8 * &x)
        + &q * (12u8 * x.pow(3) + 6u8 * x.pow(2) + 4u8 * &x)
        + (12u8 * x.pow(3) + 12u8 * x.pow(2) + 6u8 * &x + 1u8);
    assert_eq!(&hard % &k, zero);
    // Completeness: lambda is invertible modulo (q^6 + 1)/r, and the
    // generator's exponent is that inverse.
    let order = (q.pow(6) + &one) / &r;
    assert_eq!(&order * &r, q.pow(6) + &one);
    assert_eq!(common_divisor(lambda.clone(), order.clone()), one);
    let exponent = big(&root_exponent().unwrap());
    assert!(exponent < order);
    assert_eq!((lambda * exponent) % order, one);
}

#[test]
fn limb_arithmetic_matches_reference() {
    let mut state = 7u64;
    let mut limbs = |count: usize| -> Vec<u64> {
        (0..count)
            .map(|_| {
                state = state
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                state | 1
            })
            .collect()
    };
    let one = BigUint::from(1u8);
    for round in 0..60usize {
        let left = limbs(1 + round % 9);
        let right = limbs(1 + round % 4);
        assert_eq!(big(&mul(&left, &right)), big(&left) * big(&right));
        let (quotient, rest) = divide(&left, &right);
        assert_eq!(big(&quotient), big(&left) / big(&right));
        assert_eq!(big(&rest), big(&left) % big(&right));
        let coprime = common_divisor(big(&left), big(&right)) == one;
        match inverse(&left, &right) {
            Some(found) => {
                assert!(coprime);
                assert!(big(&found) < big(&right));
                assert_eq!((big(&found) * big(&left)) % big(&right), one);
            }
            None => assert!(!coprime),
        }
    }
    assert_eq!(divide(&[5], &[5]), (vec![1], vec![]));
    assert_eq!(divide(&[0, 1], &[2]), (vec![1 << 63], vec![]));
    assert_eq!(inverse(&[4], &[6]), None);
    assert_eq!(inverse(&[3], &[10]), Some(vec![7]));
}

#[test]
fn plain_loop_is_the_library_loop() {
    for count in 1..=5 {
        let (points, lines) = fixture(count);
        assert_eq!(
            miller(&points, &lines, None),
            Bn254::multi_miller_loop(points.clone(), lines.clone()).0
        );
    }
}

#[test]
fn scaled_loop_carries_the_power_of_the_inverse() {
    let (points, lines) = fixture(3);
    let c = element(11);
    let d = c.inverse().unwrap();
    assert_eq!(
        miller(&points, &lines, Some((&c, &d))),
        miller(&points, &lines, None) * d.pow(LOOP)
    );
}

#[test]
fn every_accepted_value_is_in_the_kernel_of_the_final_exponentiation() {
    for seed in 1..=24u64 {
        let c = element(seed);
        let d = c.inverse().unwrap();
        let w = element(seed + 1_000).c0;
        // The one Miller value this witness accepts: c^lambda / w.
        let lambda_power =
            c.pow(LOOP) * c.frobenius_map(1) * d.frobenius_map(2) * c.frobenius_map(3);
        let f = lambda_power * Fq12::new(w, Fq6::zero()).inverse().unwrap();
        let acc = f * d.pow(LOOP);
        assert!(accepts(&acc, &c, &d, &w));
        assert!(Bn254::final_exponentiation(MillerLoopOutput(f))
            .unwrap()
            .0
            .is_one());
        // A value outside the kernel has no witness among these.
        let other = element(seed + 2_000);
        let expected = Bn254::final_exponentiation(MillerLoopOutput(other))
            .unwrap()
            .0
            .is_one();
        assert!(!expected);
        assert!(!accepts(&(other * d.pow(LOOP)), &c, &d, &w));
    }
}

#[test]
fn decides_as_the_library_pairing() {
    for i in 1..=6u64 {
        let (s, t) = (7 * i + 1, 1_000_003 * i + 5);
        let (points, lines) = product(s, t, 0);
        assert!(library(&points, &lines));
        assert!(find(&points, &lines).is_some());
        assert!(check(points.clone(), lines.clone()));
        let (points, lines) = product(s, t, i);
        assert!(!library(&points, &lines));
        assert!(find(&points, &lines).is_none());
        assert!(!check(points, lines));
    }
    // One pair alone, and the mixed fixture: not one.
    for count in 1..=5 {
        let (points, lines) = fixture(count);
        assert_eq!(
            check(points.clone(), lines.clone()),
            library(&points, &lines)
        );
        assert!(find(&points, &lines).is_none());
    }
    // A pair at infinity is left to the library.
    let (mut points, mut lines) = product(3, 5, 0);
    points.push(G1Affine::identity());
    lines.push(Prepared::from(G2Affine::generator()));
    assert!(check(points.clone(), lines.clone()));
    points[1] = G1Affine::generator();
    assert!(!check(points, lines));
}

#[test]
fn rejects_changed_witness() {
    let (points, lines) = product(11, 13, 0);
    let (c, d, w) = find(&points, &lines).unwrap();
    let acc = miller(&points, &lines, Some((&c, &d)));
    assert!(accepts(&acc, &c, &d, &w));
    assert!(!accepts(&acc, &c, &d, &(w + Fq6::ONE)));
    assert!(!accepts(&acc, &c, &d, &Fq6::zero()));
    assert!(!accepts(&acc, &c, &(d + Fq12::ONE), &w));
    assert!(!accepts(&acc, &(c + Fq12::ONE), &d, &w));
    assert!(!accepts(&acc, &d, &c, &w));
    assert!(!accepts(&(acc + Fq12::ONE), &c, &d, &w));
    assert!(!accepts(&Fq12::zero(), &c, &d, &w));
    // The witness of one product does not serve another.
    let (other_points, other_lines) = product(11, 13, 1);
    let other = miller(&other_points, &other_lines, Some((&c, &d)));
    assert!(!accepts(&other, &c, &d, &w));
    let (third_points, third_lines) = product(17, 19, 0);
    let third = miller(&third_points, &third_lines, Some((&c, &d)));
    assert!(!accepts(&third, &c, &d, &w));
}

// Hostile advice. The tests above call `accepts` or let `check` use the
// witness its own generator found. These hand `check` a prepared tape through
// `advice::replay`, as the proven guest reads it: one flag word, then four
// limbs for each of the thirty coefficients of c, d and w. A refusal is an
// abort (a failed assert), told apart here by its message.

const FLAG_ABORT: &str = "BN pairing witness flag";
const RANGE_ABORT: &str = "noncanonical BN pairing witness coefficient";
const WITNESS_ABORT: &str = "invalid BN pairing residue witness";
const WORDS: usize = 4 * ELEMENTS;

fn witness_words(c: &Fq12, d: &Fq12, w: &Fq6) -> Vec<u64> {
    fq6_coefficients(&c.c0)
        .into_iter()
        .chain(fq6_coefficients(&c.c1))
        .chain(fq6_coefficients(&d.c0))
        .chain(fq6_coefficients(&d.c1))
        .chain(fq6_coefficients(w))
        .flat_map(|value| value.0 .0)
        .collect()
}

fn tape_of(flag: u64, c: &Fq12, d: &Fq12, w: &Fq6) -> Vec<u64> {
    let mut tape = vec![flag];
    tape.extend(witness_words(c, d, w));
    tape
}

/// The tape an honest producer writes for a product that is one.
fn honest_tape(points: &[G1Affine], lines: &[Prepared]) -> Vec<u64> {
    let (c, d, w) = find(points, lines).unwrap();
    let tape = tape_of(1, &c, &d, &w);
    assert_eq!(tape.len(), 1 + WORDS);
    tape
}

/// `check` on a prepared tape: its decision and the number of words it left
/// unread, or the message of the abort.
fn on_tape(
    tape: &[u64],
    points: &[G1Affine],
    lines: &[Prepared],
) -> Result<(bool, usize), alloc::string::String> {
    extern crate std;
    let (tape, points, lines) = (tape.to_vec(), points.to_vec(), lines.to_vec());
    std::panic::catch_unwind(core::panic::AssertUnwindSafe(|| {
        crate::advice::replay::with(tape, || check(points, lines))
    }))
    .map_err(|payload| {
        payload
            .downcast_ref::<&str>()
            .map(|message| alloc::string::String::from(*message))
            .or_else(|| payload.downcast_ref::<alloc::string::String>().cloned())
            .unwrap_or_default()
    })
}

fn aborts_with(tape: &[u64], points: &[G1Affine], lines: &[Prepared], message: &str) {
    assert_eq!(
        on_tape(tape, points, lines),
        Err(alloc::string::String::from(message))
    );
}

/// The limbs of coefficient `element` on a tape.
fn limbs_at(tape: &mut [u64], element: usize) -> &mut [u64] {
    &mut tape[1 + 4 * element..5 + 4 * element]
}

#[test]
fn honest_tape_is_accepted_and_flag_zero_is_the_library_pairing() {
    let (points, lines) = product(11, 13, 0);
    let (other_points, other_lines) = product(11, 13, 1);
    assert!(library(&points, &lines));
    assert!(!library(&other_points, &other_lines));
    let tape = honest_tape(&points, &lines);
    // Flag 1 and a true witness: accepted, all 121 words read.
    assert_eq!(on_tape(&tape, &points, &lines), Ok((true, 0)));
    // Flag 0: no witness word is read and the decision is the library's, for
    // a product that is one and for one that is not.
    let mut declined = tape;
    declined[0] = 0;
    assert_eq!(on_tape(&declined, &points, &lines), Ok((true, WORDS)));
    assert_eq!(
        on_tape(&declined, &other_points, &other_lines),
        Ok((false, WORDS))
    );
    assert_eq!(on_tape(&[0], &points, &lines), Ok((true, 0)));
    assert_eq!(on_tape(&[0], &other_points, &other_lines), Ok((false, 0)));
}

#[test]
fn one_changed_limb_of_the_witness_aborts() {
    let (points, lines) = product(11, 13, 0);
    let tape = honest_tape(&points, &lines);
    // Every limb of c (words 1 to 48), of d (49 to 96) and of w (97 to 120),
    // one at a time, lowest bit changed.
    for index in 1..=WORDS {
        let mut changed = tape.clone();
        changed[index] ^= 1;
        aborts_with(&changed, &points, &lines, WITNESS_ABORT);
    }
    // Other bits of one limb of c.
    for bit in [1, 31, 63] {
        let mut changed = tape.clone();
        changed[1] ^= 1 << bit;
        aborts_with(&changed, &points, &lines, WITNESS_ABORT);
    }
}

#[test]
fn coefficient_at_or_above_the_modulus_aborts() {
    let (points, lines) = product(11, 13, 0);
    let tape = honest_tape(&points, &lines);
    // The same field value in its second encoding, value + q, for each of the
    // thirty coefficients: the witness is otherwise the honest one.
    for element in 0..ELEMENTS {
        let mut changed = tape.clone();
        let limbs = limbs_at(&mut changed, element);
        let mut raised = (big(limbs) + big(&Fq::MODULUS.0)).to_u64_digits();
        assert!(raised.len() <= 4);
        raised.resize(4, 0);
        limbs.copy_from_slice(&raised);
        aborts_with(&changed, &points, &lines, RANGE_ABORT);
    }
    // q itself and the largest word group, in a coefficient of c, d and w.
    for element in [0, 12, 24] {
        for limbs in [Fq::MODULUS.0, [u64::MAX; 4]] {
            let mut changed = tape.clone();
            limbs_at(&mut changed, element).copy_from_slice(&limbs);
            aborts_with(&changed, &points, &lines, RANGE_ABORT);
        }
    }
    // q - 1 is in range, and then it is the wrong value.
    let mut changed = tape;
    let mut below = Fq::MODULUS.0;
    below[0] -= 1;
    limbs_at(&mut changed, 0).copy_from_slice(&below);
    aborts_with(&changed, &points, &lines, WITNESS_ABORT);
}

#[test]
fn zero_witness_values_abort() {
    let (points, lines) = product(11, 13, 0);
    let (c, d, w) = find(&points, &lines).unwrap();
    let (zero, zero6) = (Fq12::zero(), Fq6::zero());
    for tape in [
        tape_of(1, &c, &d, &zero6),
        tape_of(1, &zero, &d, &w),
        tape_of(1, &c, &zero, &w),
        tape_of(1, &zero, &zero, &w),
        tape_of(1, &zero, &zero, &zero6),
    ] {
        aborts_with(&tape, &points, &lines, WITNESS_ABORT);
    }
}

#[test]
fn flag_one_on_a_false_product_aborts() {
    let (points, lines) = product(11, 13, 0);
    let honest = honest_tape(&points, &lines);
    let one = Fq12::ONE;
    for offset in 1..=4u64 {
        let (other_points, other_lines) = product(11, 13, offset);
        assert!(!library(&other_points, &other_lines));
        // The true witness of the neighbouring product that is one.
        aborts_with(&honest, &other_points, &other_lines, WITNESS_ABORT);
        // c = d = w = 1.
        let ones = tape_of(1, &one, &one, &Fq6::ONE);
        aborts_with(&ones, &other_points, &other_lines, WITNESS_ABORT);
        // c of the prover's choice with d its inverse, and w solved for: the
        // value that would satisfy the equation is not in Fq6, and its Fq6
        // part does not serve.
        let c = element(40 + offset);
        let d = c.inverse().unwrap();
        let acc = miller(&other_points, &other_lines, Some((&c, &d)));
        let solved =
            c.frobenius_map(1) * d.frobenius_map(2) * c.frobenius_map(3) * acc.inverse().unwrap();
        assert!(!solved.c1.is_zero());
        let fitted = tape_of(1, &c, &d, &solved.c0);
        aborts_with(&fitted, &other_points, &other_lines, WITNESS_ABORT);
    }
    // One pair alone is never one.
    let (single_points, single_lines) = fixture(1);
    assert!(!library(&single_points, &single_lines));
    aborts_with(&honest, &single_points, &single_lines, WITNESS_ABORT);
}

#[test]
fn flag_above_one_aborts() {
    let (points, lines) = product(11, 13, 0);
    let (other_points, other_lines) = product(11, 13, 1);
    let tape = honest_tape(&points, &lines);
    for flag in [2, 3, 255, 1 << 32, u64::MAX - 1, u64::MAX] {
        let mut changed = tape.clone();
        changed[0] = flag;
        aborts_with(&changed, &points, &lines, FLAG_ABORT);
        aborts_with(&changed, &other_points, &other_lines, FLAG_ABORT);
        aborts_with(&[flag], &points, &lines, FLAG_ABORT);
    }
}
