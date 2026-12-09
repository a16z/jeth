//! BN254 G1 arithmetic with checked affine slopes and a signed-window GLV loop.

use ark_bn254::{g1::Config, Fq, Fr, G1Affine};
use ark_ec::{scalar_mul::glv::GLVConfig, AffineRepr};
use ark_ff::{AdditiveGroup, BigInt, BigInteger, Field, PrimeField, Zero};
use reth_evm::revm::precompile::PrecompileHalt;

/// Canonical (< p) big-endian field element; revm's `read_fq` rejection.
fn read_fq(bytes: &[u8]) -> Result<Fq, PrecompileHalt> {
    let mut limbs = [0u64; 4];
    for (limb, word) in limbs.iter_mut().zip(bytes.as_chunks::<8>().0.iter().rev()) {
        *limb = u64::from_be_bytes(*word);
    }
    Fq::from_bigint(BigInt::new(limbs)).ok_or(PrecompileHalt::Bn254FieldPointNotAMember)
}

fn write_fq(out: &mut [u8], value: Fq) {
    for (i, limb) in value.into_bigint().0.iter().enumerate() {
        out[24 - 8 * i..32 - 8 * i].copy_from_slice(&limb.to_be_bytes());
    }
}

/// ECADD reuses the existing checked affine slope. Inputs must first have
/// canonical coordinates and pass curve/subgroup validation. Infinity,
/// opposite points and doubling with y=0 consume no advice. Every remaining
/// denominator is nonzero, so raw<p and slope*denominator=numerator have one
/// Montgomery solution, where p=Fq::MODULUS and raw denotes raw*2^(-256)
/// modulo p. The affine formulas uniquely fix P+Q. Zero slope is
/// allowed exactly for zero numerator; no sign or square-root choice is advised.
pub(crate) fn g1_add(left: &[u8], right: &[u8]) -> Result<[u8; 64], PrecompileHalt> {
    fn read_point(bytes: &[u8]) -> Result<G1Affine, PrecompileHalt> {
        let x = read_fq(&bytes[..32])?;
        let y = read_fq(&bytes[32..64])?;
        if x.is_zero() && y.is_zero() {
            return Ok(G1Affine::identity());
        }
        let p = G1Affine::new_unchecked(x, y);
        if !p.is_on_curve() || !p.is_in_correct_subgroup_assuming_on_curve() {
            return Err(PrecompileHalt::Bn254AffineGFailedToCreate);
        }
        Ok(p)
    }
    let p = read_point(left)?;
    let q = read_point(right)?;
    let sum = affine_add(p, q);
    let mut out = [0u8; 64];
    if let Some((x, y)) = sum.xy() {
        write_fq(&mut out[..32], x);
        write_fq(&mut out[32..], y);
    }
    Ok(out)
}

/// `k·P` for the 64-byte affine `point` (x ‖ y big-endian, (0, 0) = infinity)
/// and the raw 32-byte big-endian `scalar`, reduced mod r as revm does.
pub(crate) fn g1_mul(point: &[u8], scalar: &[u8]) -> Result<[u8; 64], PrecompileHalt> {
    let x = read_fq(&point[..32])?;
    let y = read_fq(&point[32..64])?;
    let p = if x.is_zero() && y.is_zero() {
        G1Affine::identity()
    } else {
        let p = G1Affine::new_unchecked(x, y);
        if !p.is_on_curve() || !p.is_in_correct_subgroup_assuming_on_curve() {
            return Err(PrecompileHalt::Bn254AffineGFailedToCreate);
        }
        p
    };
    let k = Fr::from_be_bytes_mod_order(scalar);
    let product = windowed_glv(p, k);
    let mut out = [0u8; 64];
    if let Some((x, y)) = product.xy() {
        write_fq(&mut out[..32], x);
        write_fq(&mut out[32..], y);
    }
    Ok(out)
}

#[expect(
    clippy::expect_used,
    reason = "literal width four is accepted by find_wnaf"
)]
fn windowed_glv(point: G1Affine, scalar: Fr) -> G1Affine {
    if point.is_zero() || scalar.is_zero() {
        return G1Affine::identity();
    }
    let ((positive_1, k1), (positive_2, k2)) = Config::scalar_decomposition(scalar);
    let digits_1 = k1.into_bigint().find_wnaf(4).expect("valid window width");
    let digits_2 = k2.into_bigint().find_wnaf(4).expect("valid window width");
    // Width four uses at most P, 3P, 5P, 7P. Small scalars need only a
    // prefix. Affine additions check an advised slope locally.
    let table_len = digits_1
        .iter()
        .chain(&digits_2)
        .map(|digit| digit.unsigned_abs() as usize / 2 + 1)
        .max()
        .unwrap_or(1);
    let mut first = [point; 4];
    let twice = affine_add(point, point);
    for i in 1..table_len {
        first[i] = affine_add(first[i - 1], twice);
    }
    let second = first.map(|point| Config::endomorphism_affine(&point));
    let mut result = G1Affine::identity();
    for bit in (0..digits_1.len().max(digits_2.len())).rev() {
        result = affine_add(result, result);
        for (digits, table, positive) in [
            (&digits_1, &first, positive_1),
            (&digits_2, &second, positive_2),
        ] {
            let digit = digits.get(bit).copied().unwrap_or(0);
            if digit != 0 {
                let addend = table[(digit.unsigned_abs() / 2) as usize];
                result = affine_add(
                    result,
                    if (digit > 0) == positive {
                        addend
                    } else {
                        -addend
                    },
                );
            }
        }
    }
    result
}

/// Both inputs are valid curve points. Handle infinity, inverse pairs, and
/// doubling before consuming advice, so every advised denominator is nonzero.
fn affine_add(p: G1Affine, q: G1Affine) -> G1Affine {
    if p.is_zero() {
        return q;
    }
    if q.is_zero() {
        return p;
    }
    let (numerator, denominator) = if p.x == q.x {
        if p.y != q.y || p.y.is_zero() {
            return G1Affine::identity();
        }
        let xx = p.x.square();
        (xx.double() + xx, p.y.double())
    } else {
        (q.y - p.y, q.x - p.x)
    };
    let slope = advised_slope(numerator, denominator);
    let x = slope.square() - p.x - q.x;
    let y = slope * (p.x - x) - p.y;
    G1Affine::new_unchecked(x, y)
}

#[cfg_attr(
    any(feature = "compute_advice", not(target_arch = "riscv64")),
    expect(clippy::expect_used, reason = "affine_add excludes zero denominators")
)]
fn advised_slope(numerator: Fq, denominator: Fq) -> Fq {
    use crate::advice::advice_u64;
    #[cfg(any(feature = "compute_advice", not(target_arch = "riscv64")))]
    let slope = (numerator * denominator.inverse().expect("nonzero slope denominator"))
        .0
         .0;
    let raw = BigInt(core::array::from_fn(|i| {
        let _ = i;
        advice_u64!(slope[i])
    }));
    checked_slope(numerator, denominator, raw)
}

/// The caller establishes denominator != 0. This equation then uniquely
/// determines the slope; no batch challenge or deferred check is involved.
fn checked_slope(numerator: Fq, denominator: Fq, raw: BigInt<4>) -> Fq {
    // The tape carries the Montgomery residue, not the canonical integer value.
    assert!(raw < Fq::MODULUS, "noncanonical slope advice");
    let slope = Fq::new_unchecked(raw);
    assert!(slope * denominator == numerator, "invalid slope advice");
    slope
}

#[cfg(test)]
/// Skip the window-sized zero run guaranteed after each nonzero wNAF digit.
fn sparse_window_digits<const WIDTH: usize>(mut value: ark_ff::BigInt<4>) -> alloc::vec::Vec<i64> {
    use ark_ff::BigInteger;
    let mut digits = alloc::vec::Vec::new();
    let mut position = 0usize;
    while !value.is_zero() {
        if value.is_even() {
            value.div2();
            position += 1;
            continue;
        }
        let low = (value.0[0] & ((1u64 << WIDTH) - 1)) as i64;
        let digit = if low >= 1 << (WIDTH - 1) {
            low - (1 << WIDTH)
        } else {
            low
        };
        digits.resize(position, 0);
        digits.push(digit);
        if digit > 0 {
            value.sub_with_borrow(&ark_ff::BigInt::from(digit as u64));
        } else {
            value.add_with_carry(&ark_ff::BigInt::from((-digit) as u64));
        }
        value.divn(WIDTH as u32);
        position += WIDTH;
    }
    digits
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec;
    use ark_ec::CurveGroup;
    use reth_evm::revm::precompile::{Crypto, DefaultCrypto};

    #[test]
    fn ecadd_affine_advice_matches_reference_and_edge_rejections() {
        let g = G1Affine::generator();
        for p in [G1Affine::identity(), g, -g] {
            for q in [G1Affine::identity(), g, -g] {
                assert_eq!(
                    g1_add(&encode(p), &encode(q)),
                    DefaultCrypto.bn254_g1_add(&encode(p), &encode(q))
                );
            }
        }
        let mut state = 0x47ec_2026_1112_aa02;
        for _ in 0..256 {
            let p = g
                .mul_bigint(Fr::from_be_bytes_mod_order(&random_bytes(&mut state)).into_bigint())
                .into_affine();
            let q = g
                .mul_bigint(Fr::from_be_bytes_mod_order(&random_bytes(&mut state)).into_bigint())
                .into_affine();
            assert_eq!(
                g1_add(&encode(p), &encode(q)),
                DefaultCrypto.bn254_g1_add(&encode(p), &encode(q))
            );
        }
        let mut modulus = [0u8; 64];
        for (i, limb) in Fq::MODULUS.0.iter().enumerate() {
            modulus[24 - 8 * i..32 - 8 * i].copy_from_slice(&limb.to_be_bytes());
        }
        let mut off_curve = [0u8; 64];
        off_curve[31] = 1;
        for bad in [modulus, [255; 64], off_curve] {
            assert_eq!(
                g1_add(&bad, &encode(g)),
                DefaultCrypto.bn254_g1_add(&bad, &encode(g))
            );
            assert_eq!(
                g1_add(&encode(g), &bad),
                DefaultCrypto.bn254_g1_add(&encode(g), &bad)
            );
            assert_eq!(
                g1_add(&[0; 64], &bad),
                DefaultCrypto.bn254_g1_add(&[0; 64], &bad)
            );
            assert_eq!(
                g1_add(&bad, &[0; 64]),
                DefaultCrypto.bn254_g1_add(&bad, &[0; 64])
            );
        }
    }

    #[test]
    #[should_panic(expected = "invalid slope advice")]
    fn affine_slope_advice_rejects_off_by_one() {
        let numerator = Fq::from(3u64);
        let denominator = Fq::from(7u64);
        let mut raw = (numerator * denominator.inverse().unwrap()).0;
        raw.add_with_carry(&BigInt::from(1u64));
        checked_slope(numerator, denominator, raw);
    }

    #[test]
    #[should_panic(expected = "invalid slope advice")]
    fn affine_slope_advice_rejects_wrong_sign() {
        let numerator = Fq::from(3u64);
        let denominator = Fq::from(7u64);
        checked_slope(
            numerator,
            denominator,
            (-numerator * denominator.inverse().unwrap()).0,
        );
    }

    #[test]
    #[should_panic(expected = "noncanonical slope advice")]
    fn affine_slope_advice_rejects_maximal_encoding() {
        checked_slope(Fq::ONE, Fq::ONE, BigInt::new([u64::MAX; 4]));
    }

    #[cfg(feature = "native-advice")]
    #[test]
    fn ecadd_affine_advice_tape_and_infinity_bypass() {
        let g = encode(G1Affine::generator());
        let negative = encode(-G1Affine::generator());
        let (_, tape) = crate::advice::native::record(|| g1_add(&g, &g).unwrap()).unwrap();
        assert_eq!(tape.len(), 32);
        let (_, tape) = crate::advice::native::record(|| {
            g1_add(&g, &[0; 64]).unwrap();
            g1_add(&g, &negative).unwrap();
        })
        .unwrap();
        assert!(tape.is_empty());
    }

    #[test]
    fn affine_add_handles_group_edge_cases() {
        let g = G1Affine::generator();
        let zero = G1Affine::identity();
        assert_eq!(affine_add(zero, zero), zero);
        assert_eq!(affine_add(zero, g), g);
        assert_eq!(affine_add(g, zero), g);
        assert_eq!(affine_add(g, -g), zero);
        assert_eq!(affine_add(g, g), g.into_group().double().into_affine());
        assert_eq!(affine_add(-g, -g), (-g).into_group().double().into_affine());
    }

    #[test]
    fn zero_slope_is_valid_when_numerator_is_zero() {
        assert_eq!(
            checked_slope(Fq::zero(), Fq::from(7u64), BigInt::new([0; 4])),
            Fq::zero()
        );
    }

    #[test]
    #[should_panic(expected = "invalid slope advice")]
    fn wrong_canonical_slope_is_rejected() {
        checked_slope(Fq::from(1u64), Fq::from(2u64), BigInt::new([0; 4]));
    }

    #[test]
    #[should_panic(expected = "noncanonical slope advice")]
    fn noncanonical_slope_is_rejected() {
        checked_slope(Fq::zero(), Fq::from(2u64), Fq::MODULUS);
    }

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    fn random_bytes(state: &mut u64) -> [u8; 32] {
        let mut out = [0u8; 32];
        for chunk in out.chunks_exact_mut(8) {
            chunk.copy_from_slice(&xorshift(state).to_be_bytes());
        }
        out
    }

    fn encode(point: G1Affine) -> [u8; 64] {
        let mut out = [0u8; 64];
        if let Some((x, y)) = point.xy() {
            write_fq(&mut out[..32], x);
            write_fq(&mut out[32..], y);
        }
        out
    }

    fn check(point: &[u8; 64], scalar: &[u8; 32]) {
        assert_eq!(
            g1_mul(point, scalar),
            DefaultCrypto.bn254_g1_mul(point, scalar),
            "point={point:02x?} scalar={scalar:02x?}"
        );
    }

    #[test]
    fn glv_mul_matches_revm_double_and_add() {
        let mut state = 0x9E37_79B9_7F4A_7C15u64;
        let generator = G1Affine::generator();
        let mut points = vec![encode(G1Affine::identity()), encode(generator)];
        for _ in 0..64 {
            let k = random_bytes(&mut state);
            let limbs: [u64; 4] = core::array::from_fn(|i| {
                u64::from_be_bytes(k[24 - 8 * i..32 - 8 * i].try_into().unwrap())
            });
            points.push(encode(generator.mul_bigint(limbs).into_affine()));
        }
        // r and 2^128 straddle the GLV decomposition's coefficient magnitudes.
        let r: [u8; 32] = {
            let mut out = [0u8; 32];
            for (i, limb) in Fr::MODULUS.0.iter().enumerate() {
                out[24 - 8 * i..32 - 8 * i].copy_from_slice(&limb.to_be_bytes());
            }
            out
        };
        let mut r_minus_1 = r;
        r_minus_1[31] -= 1;
        let mut r_plus_1 = r;
        r_plus_1[31] += 1;
        let mut two_pow_128 = [0u8; 32];
        two_pow_128[15] = 1;
        let mut two_pow_128_minus_1 = [0u8; 32];
        two_pow_128_minus_1[16..].fill(0xff);
        let mut one = [0u8; 32];
        one[31] = 1;
        let mut two = [0u8; 32];
        two[31] = 2;
        // 6λ decomposes with a negative second coefficient, and its last digit
        // addition has equal operands.
        let six_lambda_fr = Config::LAMBDA * Fr::from(6u64);
        let mut six_lambda = [0u8; 32];
        six_lambda.copy_from_slice(&six_lambda_fr.into_bigint().to_bytes_be());
        // 7 and 1 + 7λ have their only digit 7 in the first and in the second
        // coefficient: either one alone has to size the table.
        let mut seven = [0u8; 32];
        seven[31] = 7;
        let seven_lambda_plus_1_fr = Config::LAMBDA * Fr::from(7u64) + Fr::from(1u64);
        let mut seven_lambda_plus_1 = [0u8; 32];
        seven_lambda_plus_1.copy_from_slice(&seven_lambda_plus_1_fr.into_bigint().to_bytes_be());
        let edge_scalars = [
            [0u8; 32],
            one,
            two,
            r_minus_1,
            r,
            r_plus_1,
            two_pow_128,
            two_pow_128_minus_1,
            [0xff; 32],
            six_lambda,
            seven,
            seven_lambda_plus_1,
        ];
        for point in &points {
            for scalar in &edge_scalars {
                check(point, scalar);
            }
        }
        for _ in 0..1_500 {
            let point = &points[xorshift(&mut state) as usize % points.len()];
            check(point, &random_bytes(&mut state));
        }

        let mut off_curve = [0u8; 64];
        off_curve[31] = 1;
        off_curve[63] = 1;
        check(&off_curve, &one);
        let mut non_canonical = [0u8; 64];
        for (i, limb) in Fq::MODULUS.0.iter().enumerate() {
            non_canonical[24 - 8 * i..32 - 8 * i].copy_from_slice(&limb.to_be_bytes());
        }
        non_canonical[63] = 2;
        check(&non_canonical, &one);
        assert_eq!(
            g1_mul(&off_curve, &one),
            Err(PrecompileHalt::Bn254AffineGFailedToCreate)
        );
        assert_eq!(
            g1_mul(&non_canonical, &one),
            Err(PrecompileHalt::Bn254FieldPointNotAMember)
        );
    }

    #[test]
    fn field_square_matches_original_montgomery() {
        use ark_bn254::FqConfig;
        use ark_ff::{AdditiveGroup, Field, MontConfig};
        let mut state = 0x54_32_BA_25_4A_11_2026u64;
        for a in [Fq::ZERO, Fq::ONE, -Fq::ONE]
            .into_iter()
            .chain((0..10_000).map(|_| Fq::from_be_bytes_mod_order(&random_bytes(&mut state))))
        {
            let mut original = a;
            <FqConfig as MontConfig<4>>::square_in_place(&mut original);
            assert_eq!(a.square(), original);
        }
    }

    fn encode_g2(point: ark_bn254::G2Affine) -> [u8; 128] {
        let mut out = [0u8; 128];
        if let Some((x, y)) = point.xy() {
            for (chunk, value) in out.chunks_exact_mut(32).zip([x.c1, x.c0, y.c1, y.c0]) {
                write_fq(chunk, value);
            }
        }
        out
    }

    #[test]
    fn bn254_precompile_edges_and_gas() {
        use ark_bn254::{Fq2, G2Affine};
        use ark_ff::Field;
        use reth_evm::revm::precompile::bn254::{run_add, run_mul, run_pair};
        let p = G1Affine::generator();
        let zero = encode(G1Affine::identity());
        let encoded = encode(p);
        let negative = encode(-p);
        assert_eq!(
            DefaultCrypto.bn254_g1_add(&encoded, &zero).unwrap(),
            encoded
        );
        assert_eq!(
            DefaultCrypto.bn254_g1_add(&encoded, &negative).unwrap(),
            zero
        );
        assert_eq!(
            DefaultCrypto.bn254_g1_add(&encoded, &encoded).unwrap(),
            encode((p + p).into_affine())
        );
        for (left, right) in [
            (zero, zero),
            (encoded, zero),
            (encoded, encoded),
            (encoded, negative),
        ] {
            let input = [left.as_slice(), right.as_slice()].concat();
            let result = run_add(&input, 150, 150).unwrap();
            assert_eq!(result.gas_used, 150);
            assert_eq!(
                result.bytes.as_ref(),
                DefaultCrypto.bn254_g1_add(&left, &right).unwrap()
            );
            assert_eq!(run_add(&input, 150, 149), Err(PrecompileHalt::OutOfGas));
        }
        for scalar in [[0u8; 32], [0xff; 32]] {
            let input = [encoded.as_slice(), scalar.as_slice()].concat();
            let result = run_mul(&input, 6000, 6000).unwrap();
            assert_eq!(result.gas_used, 6000);
            assert_eq!(result.bytes.as_ref(), g1_mul(&encoded, &scalar).unwrap());
            assert_eq!(run_mul(&input, 6000, 5999), Err(PrecompileHalt::OutOfGas));
        }
        let q = encode_g2(G2Affine::generator());
        let single = [encoded.as_slice(), q.as_slice()].concat();
        let cancelled = [single.as_slice(), negative.as_slice(), q.as_slice()].concat();
        let infinity = [zero.as_slice(), q.as_slice()].concat();
        for (input, expected) in [
            (vec![], true),
            (single, false),
            (cancelled, true),
            (infinity, true),
        ] {
            let gas = 45000 + 34000 * (input.len() / 192) as u64;
            let result = run_pair(&input, 34000, 45000, gas).unwrap();
            assert_eq!(result.gas_used, gas);
            let mut output = [0u8; 32];
            output[31] = u8::from(expected);
            assert_eq!(result.bytes.as_ref(), output);
            assert_eq!(
                run_pair(&input, 34000, 45000, gas - 1),
                Err(PrecompileHalt::OutOfGas)
            );
        }
        assert_eq!(
            run_pair(&[0u8; 191], 34000, 45000, u64::MAX),
            Err(PrecompileHalt::Bn254PairLength)
        );
        let non_subgroup = (0..1000u64)
            .filter_map(|i| {
                G2Affine::get_point_from_x_unchecked(Fq2::new(Fq::from(i), Fq::ONE), false)
            })
            .find(|q| !q.is_in_correct_subgroup_assuming_on_curve())
            .expect("deterministically find an on-curve point outside G2");
        assert!(non_subgroup.is_on_curve());
        let bad_q = encode_g2(non_subgroup);
        for g1 in [zero, encoded] {
            assert_eq!(
                DefaultCrypto.bn254_pairing_check(&[(&g1, &bad_q)]),
                Err(PrecompileHalt::Bn254AffineGFailedToCreate)
            );
        }
        let mut invalid = [0u8; 64];
        for (i, limb) in Fq::MODULUS.0.iter().enumerate() {
            invalid[24 - 8 * i..32 - 8 * i].copy_from_slice(&limb.to_be_bytes());
        }
        assert_eq!(
            DefaultCrypto.bn254_g1_add(&invalid, &zero),
            Err(PrecompileHalt::Bn254FieldPointNotAMember)
        );
        assert_eq!(
            DefaultCrypto.bn254_pairing_check(&[(&invalid, &q)]),
            Err(PrecompileHalt::Bn254FieldPointNotAMember)
        );
    }

    #[test]
    fn sparse_digits_match_arkworks_wnaf() {
        use ark_ff::{AdditiveGroup, BigInteger, Field};
        let mut state = 0x8877_6655_4433_2211u64;
        for scalar in [Fr::ZERO, Fr::ONE, -Fr::ONE]
            .into_iter()
            .chain((0..10_000).map(|_| Fr::from_be_bytes_mod_order(&random_bytes(&mut state))))
        {
            let n = scalar.into_bigint();
            assert_eq!(sparse_window_digits::<4>(n), n.find_wnaf(4).unwrap());
        }
        for bit in 0..254 {
            let mut n = BigInt::<4>::from(0u64);
            n.0[bit / 64] = 1u64 << (bit % 64);
            for value in [
                n,
                {
                    let mut x = n;
                    x.sub_with_borrow(&BigInt::from(1u64));
                    x
                },
                {
                    let mut x = n;
                    x.add_with_carry(&BigInt::from(1u64));
                    x
                },
            ] {
                assert_eq!(
                    sparse_window_digits::<4>(value),
                    value.find_wnaf(4).unwrap()
                );
            }
        }
    }
}
