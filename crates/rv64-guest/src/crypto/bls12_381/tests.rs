use super::codec::{encode_fq, encode_g1, encode_g2, read_scalar_mod_r};
use super::hints::{fq2_sqrt_ratio_swu, fq_sqrt_ratio_swu};
use super::msm::{decompose_g1_glv, decompose_g2_gls};
use super::pairing::{final_exponentiation, multi_miller_loop};
use super::subgroup::{
    is_in_g1_subgroup, is_in_g2_subgroup, neg_psi3_g2_affine, psi2_g2_affine, psi_g2_affine,
};
use crate::crypto::GuestCrypto;
use alloy_primitives::{aliases::U1024, hex};
use ark_bls12_381::{
    g1, g2, Bls12_381, Fq, Fq12, Fq2, Fq6, Fr, G1Affine, G1Projective, G2Affine, G2Projective,
};
use ark_ec::{
    hashing::curve_maps::{swu::SWUConfig, wb::WBConfig},
    pairing::{MillerLoopOutput, Pairing},
    AffineRepr, CurveGroup, PrimeGroup,
};
use ark_ff::{
    bls12_381_sw::{fq2_inv, fq2_sqrt, fq_inv_mont, fq_pow_p_minus_3_div_4, fq_sqrt},
    AdditiveGroup, BigInt, BigInteger, Field, One, PrimeField, Zero,
};
use revm_precompile::{
    bls12_381::{
        g1_add, g1_msm, g2_add, g2_msm, map_fp2_to_g2, map_fp_to_g1, pairing, G1Point, G2Point,
    },
    bls12_381_const::{
        G1_ADD_BASE_GAS_FEE, G1_MSM_BASE_GAS_FEE, G2_ADD_BASE_GAS_FEE, G2_MSM_BASE_GAS_FEE,
        MAP_FP2_TO_G2_BASE_GAS_FEE, MAP_FP_TO_G1_BASE_GAS_FEE, PAIRING_MULTIPLIER_BASE,
        PAIRING_OFFSET_BASE,
    },
    Crypto, PrecompileHalt,
};

#[derive(Debug)]
struct Stock;
impl Crypto for Stock {}

fn next_u64(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn rand_fq(state: &mut u64) -> Fq {
    loop {
        let mut limbs = core::array::from_fn(|_| next_u64(state));
        limbs[5] &= 0x1fff_ffff_ffff_ffff;
        if let Some(x) = Fq::from_bigint(BigInt(limbs)) {
            return x;
        }
    }
}

fn rand_fq2(state: &mut u64) -> Fq2 {
    Fq2::new(rand_fq(state), rand_fq(state))
}

fn rand_fr(state: &mut u64) -> Fr {
    let mut bytes = [0u8; 32];
    for chunk in bytes.as_chunks_mut::<8>().0 {
        *chunk = next_u64(state).to_be_bytes();
    }
    Fr::from_be_bytes_mod_order(&bytes)
}

fn rand_scalar_bytes(state: &mut u64) -> [u8; 32] {
    let mut bytes = [0u8; 32];
    for chunk in bytes.as_chunks_mut::<8>().0 {
        *chunk = next_u64(state).to_be_bytes();
    }
    bytes
}

fn g1_to_tuple(p: &G1Affine) -> G1Point {
    let raw = encode_g1(p);
    (raw[..48].try_into().unwrap(), raw[48..].try_into().unwrap())
}

fn g2_to_tuple(p: &G2Affine) -> G2Point {
    let raw = encode_g2(p);
    (
        raw[..48].try_into().unwrap(),
        raw[48..96].try_into().unwrap(),
        raw[96..144].try_into().unwrap(),
        raw[144..].try_into().unwrap(),
    )
}

fn sample_g1_non_subgroup() -> G1Affine {
    for i in 1..200u64 {
        let x = Fq::from(i);
        let Some(y) = (x.square() * x + Fq::from(4u64)).sqrt() else {
            continue;
        };
        let p = G1Affine::new_unchecked(x, y);
        if !p.is_in_correct_subgroup_assuming_on_curve() {
            return p;
        }
    }
    panic!("failed to find G1 cofactor point");
}

fn sample_g2_non_subgroup() -> G2Affine {
    for i in 1..200u64 {
        let x = Fq2::new(Fq::from(i), Fq::from(i + 1));
        let Some(y) = (x.square() * x + Fq2::new(Fq::from(4u64), Fq::from(4u64))).sqrt() else {
            continue;
        };
        let p = G2Affine::new_unchecked(x, y);
        if !p.is_in_correct_subgroup_assuming_on_curve() {
            return p;
        }
    }
    panic!("failed to find G2 cofactor point");
}

fn limbs6_to_u1024(limbs: [u64; 6]) -> U1024 {
    let mut full = [0u64; 16];
    full[..6].copy_from_slice(&limbs);
    U1024::from_limbs(full)
}

fn fq_to_u1024(x: Fq) -> U1024 {
    limbs6_to_u1024(x.into_bigint().0)
}

#[test]
fn fq_and_fq2_ops_match_bigint_reference() {
    let p = limbs6_to_u1024(Fq::MODULUS.0);
    let mut p_plus_1 = Fq::MODULUS.0;
    p_plus_1[0] = p_plus_1[0].wrapping_add(1);
    for non_reduced in [Fq::MODULUS.0, p_plus_1, [u64::MAX; 6]] {
        assert!(Fq::from_bigint(BigInt(non_reduced)).is_none());
    }

    let mut state = 0x243f_6a88_85a3_08d3u64;
    let p_minus_1 = -Fq::ONE;
    let mut high_limbs = Fq::MODULUS.0;
    high_limbs[5] -= 1;
    let high_fq = Fq::from_bigint(BigInt(high_limbs)).unwrap();
    let low_max = Fq::from_bigint(BigInt([
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        0,
    ]))
    .unwrap();
    let mut vals = vec![
        Fq::ZERO,
        Fq::ONE,
        Fq::from(2u64),
        p_minus_1,
        -Fq::from(2u64),
        high_fq,
        low_max,
    ];
    for _ in 0..32 {
        vals.push(rand_fq(&mut state));
    }

    let add_mod = |a: U1024, b: U1024| (a + b) % p;
    let sub_mod = |a: U1024, b: U1024| (a + p - b) % p;
    let mul_mod = |a: U1024, b: U1024| (a * b) % p;

    for &a in &vals {
        let ua = fq_to_u1024(a);
        assert!(ua < p);
        assert_eq!(Fq::from_bigint(a.into_bigint()), Some(a));
        assert_eq!(fq_to_u1024(a.double()), add_mod(ua, ua));
        assert_eq!(fq_to_u1024(-a), sub_mod(U1024::ZERO, ua));
        assert_eq!(fq_to_u1024(a.square()), mul_mod(ua, ua));
        let mut t = a;
        t.double_in_place();
        assert_eq!(fq_to_u1024(t), add_mod(ua, ua));
        let mut t = a;
        t.neg_in_place();
        assert_eq!(fq_to_u1024(t), sub_mod(U1024::ZERO, ua));
        let mut t = a;
        t.square_in_place();
        assert_eq!(fq_to_u1024(t), mul_mod(ua, ua));

        for &b in vals.iter().take(12) {
            let ub = fq_to_u1024(b);
            assert_eq!(fq_to_u1024(a + b), add_mod(ua, ub));
            assert_eq!(fq_to_u1024(core::ops::Add::add(&a, &b)), add_mod(ua, ub));
            assert_eq!(fq_to_u1024(a - b), sub_mod(ua, ub));
            assert_eq!(fq_to_u1024(core::ops::Sub::sub(&a, &b)), sub_mod(ua, ub));
            assert_eq!(fq_to_u1024(a * b), mul_mod(ua, ub));
            assert_eq!(fq_to_u1024(core::ops::Mul::mul(&a, &b)), mul_mod(ua, ub));
            let mut ta = a;
            ta += &b;
            assert_eq!(fq_to_u1024(ta), add_mod(ua, ub));
            let mut ts = a;
            ts -= &b;
            assert_eq!(fq_to_u1024(ts), sub_mod(ua, ub));
            let mut tm = a;
            tm *= &b;
            assert_eq!(fq_to_u1024(tm), mul_mod(ua, ub));
        }

        let b = rand_fq(&mut state);
        let c = rand_fq(&mut state);
        let d = rand_fq(&mut state);
        let sop = Fq::sum_of_products(&[a, c], &[b, d]);
        let expected_sop = add_mod(
            mul_mod(ua, fq_to_u1024(b)),
            mul_mod(fq_to_u1024(c), fq_to_u1024(d)),
        );
        assert_eq!(fq_to_u1024(sop), expected_sop);
    }

    let mut fq2_vals = vec![
        Fq2::ZERO,
        Fq2::ONE,
        Fq2::new(p_minus_1, p_minus_1),
        Fq2::new(high_fq, low_max),
        Fq2::new(Fq::ZERO, Fq::ONE),
    ];
    for _ in 0..16 {
        fq2_vals.push(rand_fq2(&mut state));
    }
    for &a in &fq2_vals {
        let (a0, a1) = (fq_to_u1024(a.c0), fq_to_u1024(a.c1));
        let sq = a.square();
        let sq_c0 = sub_mod(mul_mod(a0, a0), mul_mod(a1, a1));
        let sq_c1 = add_mod(mul_mod(a0, a1), mul_mod(a0, a1));
        assert_eq!((fq_to_u1024(sq.c0), fq_to_u1024(sq.c1)), (sq_c0, sq_c1));
        let mut t = a;
        t.square_in_place();
        assert_eq!(t, sq);
        for &b in &fq2_vals {
            let (b0, b1) = (fq_to_u1024(b.c0), fq_to_u1024(b.c1));
            let prod = a * b;
            let p_c0 = sub_mod(mul_mod(a0, b0), mul_mod(a1, b1));
            let p_c1 = add_mod(mul_mod(a0, b1), mul_mod(a1, b0));
            assert_eq!((fq_to_u1024(prod.c0), fq_to_u1024(prod.c1)), (p_c0, p_c1));
            let mut m = a;
            m *= &b;
            assert_eq!(m, prod);
            let sum = a + b;
            assert_eq!(
                (fq_to_u1024(sum.c0), fq_to_u1024(sum.c1)),
                (add_mod(a0, b0), add_mod(a1, b1))
            );
            let diff = a - b;
            assert_eq!(
                (fq_to_u1024(diff.c0), fq_to_u1024(diff.c1)),
                (sub_mod(a0, b0), sub_mod(a1, b1))
            );
        }
    }
}

#[test]
fn fq_and_fq2_hooks_match_reference() {
    let mut state = 0x9e37_79b9_7f4a_7c15u64;
    let p_minus_1 = -Fq::ONE;
    let mut high_limbs = Fq::MODULUS.0;
    high_limbs[5] -= 1;
    let high_fq = Fq::from_bigint(BigInt(high_limbs)).unwrap();
    let low_high = Fq::from_bigint(BigInt([
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        u64::MAX,
        0,
    ]))
    .unwrap();
    let mut edges = vec![
        Fq::ZERO,
        Fq::ONE,
        Fq::from(2u64),
        p_minus_1,
        -Fq::from(2u64),
        high_fq,
        low_high,
    ];
    for _ in 0..32 {
        edges.push(rand_fq(&mut state));
    }

    let mut pm3d4 = Fq::MODULUS.0;
    pm3d4[0] -= 3;
    for i in 0..5 {
        pm3d4[i] = (pm3d4[i] >> 2) | (pm3d4[i + 1] << 62);
    }
    pm3d4[5] >>= 2;

    let mut pm1d2 = Fq::MODULUS.0;
    pm1d2[0] -= 1;
    for i in 0..5 {
        pm1d2[i] = (pm1d2[i] >> 1) | (pm1d2[i + 1] << 63);
    }
    pm1d2[5] >>= 1;

    assert!(fq_inv_mont(&[0; 6]).is_none());
    for &a in &edges {
        let inv = a.inverse();
        if a.is_zero() {
            assert!(inv.is_none());
        } else {
            let inv = inv.unwrap();
            assert_eq!(a * inv, Fq::ONE);
            let mut pm2 = Fq::MODULUS.0;
            pm2[0] -= 2;
            assert_eq!(inv, a.pow(pm2));
        }

        assert_eq!(fq_pow_p_minus_3_div_4(&a), a.pow(pm3d4));
        match fq_sqrt(&a) {
            Some(r) => assert_eq!(r.square(), a),
            None => assert_eq!(a.pow(pm1d2), -Fq::ONE),
        }
        let sq = a.square();
        let root = fq_sqrt(&sq).unwrap();
        assert!(root == a || root == -a);
    }

    assert!(fq2_inv(&Fq2::ZERO).is_none());
    let mut fq2_cases = vec![
        Fq2::ZERO,
        Fq2::ONE,
        Fq2::new(p_minus_1, Fq::ZERO),
        Fq2::new(Fq::ZERO, Fq::ONE),
        Fq2::new(Fq::ZERO, p_minus_1),
        Fq2::new(high_fq, low_high),
        // Non-square whose product with Z = -(2 + u) has c1 == 0.
        Fq2::new(-Fq::from(2u64), Fq::ONE),
    ];
    for _ in 0..24 {
        fq2_cases.push(rand_fq2(&mut state));
    }
    for &a in &fq2_cases {
        if a.is_zero() {
            assert!(fq2_inv(&a).is_none());
        } else {
            let inv = fq2_inv(&a).unwrap();
            assert_eq!(a * inv, Fq2::ONE);
        }
        match fq2_sqrt(&a) {
            Some(r) => assert_eq!(r.square(), a),
            None => {
                let norm = a.c0.square() + a.c1.square();
                assert_eq!(norm.pow(pm1d2), -Fq::ONE);
            }
        }
        let sq = a.square();
        let root = fq2_sqrt(&sq).unwrap();
        assert!(root == a || root == -a);

        let v = rand_fq2(&mut state);
        if !v.is_zero() {
            let (is_qr, y) = fq2_sqrt_ratio_swu(&a, &v);
            let target = a * v.inverse().unwrap();
            let z = <g2::Config as WBConfig>::IsogenousCurve::ZETA;
            if is_qr {
                assert_eq!(y.square(), target);
            } else {
                assert_eq!(y.square(), z * target);
            }
        }
    }
    for &u in &edges {
        let v = rand_fq(&mut state);
        if !v.is_zero() {
            let (is_qr, y) = fq_sqrt_ratio_swu(&u, &v);
            let target = u * v.inverse().unwrap();
            let z = <g1::Config as WBConfig>::IsogenousCurve::ZETA;
            if is_qr {
                assert_eq!(y.square(), target);
            } else {
                assert_eq!(y.square(), z * target);
            }
        }
    }

    for _ in 0..16 {
        let a = Fq6::new(
            rand_fq2(&mut state),
            rand_fq2(&mut state),
            rand_fq2(&mut state),
        );
        let c1 = rand_fq2(&mut state);
        let expected = a * Fq6::new(Fq2::ZERO, c1, Fq2::ZERO);
        let mut got = a;
        got.mul_by_1(&c1);
        assert_eq!(got, expected);
    }
}

#[test]
fn g1_and_g2_add_match_stock_including_cofactor_and_edges() {
    let mut state = 0x1111_2222_3333_4444u64;
    let g1_gen = G1Affine::generator();
    let g1_cof = sample_g1_non_subgroup();
    let g1_pts = [
        G1Affine::zero(),
        g1_gen,
        -g1_gen,
        (g1_gen * rand_fr(&mut state)).into_affine(),
        g1_cof,
        -g1_cof,
    ];
    for a in &g1_pts {
        for b in &g1_pts {
            let ta = g1_to_tuple(a);
            let tb = g1_to_tuple(b);
            assert_eq!(
                GuestCrypto.bls12_381_g1_add(ta, tb),
                Stock.bls12_381_g1_add(ta, tb)
            );
        }
    }

    let g2_gen = G2Affine::generator();
    let g2_cof = sample_g2_non_subgroup();
    let g2_pts = [
        G2Affine::zero(),
        g2_gen,
        -g2_gen,
        (g2_gen * rand_fr(&mut state)).into_affine(),
        g2_cof,
        -g2_cof,
    ];
    for a in &g2_pts {
        for b in &g2_pts {
            let ta = g2_to_tuple(a);
            let tb = g2_to_tuple(b);
            assert_eq!(
                GuestCrypto.bls12_381_g2_add(ta, tb),
                Stock.bls12_381_g2_add(ta, tb)
            );
        }
    }
}

#[test]
fn g1_and_g2_msm_match_stock_across_wnaf_and_pippenger_sizes() {
    let mut state = 0x5555_6666_7777_8888u64;
    let g1_gen = G1Projective::generator();
    let g2_gen = G2Projective::generator();

    let q_sample = (g2_gen * rand_fr(&mut state)).into_affine();
    assert_eq!(
        psi_g2_affine(&psi_g2_affine(&q_sample)),
        psi2_g2_affine(&q_sample)
    );
    assert_eq!(
        -psi_g2_affine(&psi2_g2_affine(&q_sample)),
        neg_psi3_g2_affine(&q_sample)
    );
    let r_bytes: [u8; 32] = Fr::MODULUS.to_bytes_be().try_into().unwrap();
    assert_eq!(read_scalar_mod_r(&r_bytes), [0; 4]);
    let mut r_plus_one = r_bytes;
    r_plus_one[31] += 1;
    assert_eq!(read_scalar_mod_r(&r_plus_one), [1, 0, 0, 0]);
    for _ in 0..16 {
        let sb = rand_scalar_bytes(&mut state);
        let k = read_scalar_mod_r(&sb);
        let fr_expected = Fr::from_be_bytes_mod_order(&sb);
        assert_eq!(Fr::from_bigint(BigInt(k)).unwrap(), fr_expected);
        let (rem, q) = decompose_g1_glv(k);
        let x2 = Fr::from(0xd201_0000_0001_0000u64).square();
        assert_eq!(Fr::from(rem) + Fr::from(q) * x2, fr_expected);
        let cs = decompose_g2_gls(k);
        let x = Fr::from(0xd201_0000_0001_0000u64);
        assert_eq!(
            Fr::from(cs[0]) + x * (Fr::from(cs[1]) + x * (Fr::from(cs[2]) + x * Fr::from(cs[3]))),
            fr_expected
        );
    }

    for &k in &[0usize, 1, 2, 5, 16, 67, 72] {
        let mut g1_pairs = Vec::with_capacity(k);
        for i in 0..k {
            let p = if i == 3 {
                G1Affine::zero()
            } else {
                (g1_gen * rand_fr(&mut state)).into_affine()
            };
            let sc = match i {
                0 => [0xff; 32],
                1 => r_bytes,
                2 => [0; 32],
                _ => rand_scalar_bytes(&mut state),
            };
            g1_pairs.push((g1_to_tuple(&p), sc));
        }
        let mut iter_guest = g1_pairs.iter().copied().map(Ok);
        let mut iter_stock = g1_pairs.iter().copied().map(Ok);
        assert_eq!(
            GuestCrypto.bls12_381_g1_msm(&mut iter_guest),
            Stock.bls12_381_g1_msm(&mut iter_stock),
            "g1_msm mismatch for k={k}"
        );
    }

    for &k in &[0usize, 1, 2, 5, 16, 35, 40] {
        let mut g2_pairs = Vec::with_capacity(k);
        for i in 0..k {
            let p = if i == 3 {
                G2Affine::zero()
            } else {
                (g2_gen * rand_fr(&mut state)).into_affine()
            };
            let sc = match i {
                0 => [0xff; 32],
                1 => r_bytes,
                2 => [0; 32],
                _ => rand_scalar_bytes(&mut state),
            };
            g2_pairs.push((g2_to_tuple(&p), sc));
        }
        let mut iter_guest = g2_pairs.iter().copied().map(Ok);
        let mut iter_stock = g2_pairs.iter().copied().map(Ok);
        assert_eq!(
            GuestCrypto.bls12_381_g2_msm(&mut iter_guest),
            Stock.bls12_381_g2_msm(&mut iter_stock),
            "g2_msm mismatch for k={k}"
        );
    }

    // 7-bit and 8-bit signed-digit Pippenger top-window carry cases.
    let u128_be32 = |v: u128| {
        let mut out = [0u8; 32];
        out[16..].copy_from_slice(&v.to_be_bytes());
        out
    };
    let u64_be32 = |v: u64| u128_be32(u128::from(v));
    let one_be32 = u64_be32(1);

    let g1_aff = G1Affine::generator();
    let g1_neg = -g1_aff;
    for (cancelling_pairs, scalar) in [
        (256usize, u128_be32((0x81u128 << 120) + 0x81)),
        (96usize, u64_be32((65u64 << 7) + 64)),
    ] {
        let mut pairs = Vec::with_capacity(2 * cancelling_pairs + 1);
        let pos = g1_to_tuple(&g1_aff);
        let neg = g1_to_tuple(&g1_neg);
        for _ in 0..cancelling_pairs {
            pairs.push((pos, one_be32));
            pairs.push((neg, one_be32));
        }
        pairs.push((pos, scalar));
        let mut iter_guest = pairs.iter().copied().map(Ok);
        let mut iter_stock = pairs.iter().copied().map(Ok);
        let got = GuestCrypto.bls12_381_g1_msm(&mut iter_guest).unwrap();
        let expected = Stock.bls12_381_g1_msm(&mut iter_stock).unwrap();
        assert_eq!(got, expected);
        assert_ne!(got, [0u8; 96]);
    }

    let g2_aff = G2Affine::generator();
    let g2_neg = -g2_aff;
    for (cancelling_pairs, scalar) in [
        (256usize, u64_be32((0x81u64 << 56) + 0x81)),
        (80usize, u64_be32((65u64 << 7) + 64)),
    ] {
        let mut pairs = Vec::with_capacity(2 * cancelling_pairs + 1);
        let pos = g2_to_tuple(&g2_aff);
        let neg = g2_to_tuple(&g2_neg);
        for _ in 0..cancelling_pairs {
            pairs.push((pos, one_be32));
            pairs.push((neg, one_be32));
        }
        pairs.push((pos, scalar));
        let mut iter_guest = pairs.iter().copied().map(Ok);
        let mut iter_stock = pairs.iter().copied().map(Ok);
        let got = GuestCrypto.bls12_381_g2_msm(&mut iter_guest).unwrap();
        let expected = Stock.bls12_381_g2_msm(&mut iter_stock).unwrap();
        assert_eq!(got, expected);
        assert_ne!(got, [0u8; 192]);
    }
}

#[test]
fn pairing_matches_stock_and_handles_karabina_edge_cases() {
    let mut state = 0xaaaa_bbbb_cccc_ddddu64;
    let g1_gen = G1Projective::generator();
    let g2_gen = G2Projective::generator();

    for n in [1usize, 2, 5, 24] {
        let mut g1s = Vec::with_capacity(n);
        let mut g2s = Vec::with_capacity(n);
        for _ in 0..n {
            g1s.push((g1_gen * rand_fr(&mut state)).into_affine());
            g2s.push((g2_gen * rand_fr(&mut state)).into_affine());
        }
        let pairs_aff: Vec<_> = g1s.iter().copied().zip(g2s.iter().copied()).collect();
        let ml_got = multi_miller_loop(&pairs_aff);
        let ml_ref = Bls12_381::multi_miller_loop(&g1s, &g2s).0;
        assert_eq!(ml_got, ml_ref, "Miller loop mismatch for n={n}");
        assert_eq!(
            final_exponentiation(ml_got),
            Bls12_381::final_exponentiation(MillerLoopOutput(ml_ref)).map(|o| o.0),
            "final_exponentiation mismatch for n={n}"
        );
    }
    // Degenerate Karabina case: f == 1 (g2 == g3 == 0).
    assert_eq!(final_exponentiation(Fq12::ONE), Some(Fq12::ONE));

    assert_eq!(GuestCrypto.bls12_381_pairing_check(&[]), Ok(true));
    let inf1 = g1_to_tuple(&G1Affine::zero());
    let inf2 = g2_to_tuple(&G2Affine::zero());
    let p1 = (g1_gen * rand_fr(&mut state)).into_affine();
    let q1 = (g2_gen * rand_fr(&mut state)).into_affine();
    let all_inf = [
        (inf1, inf2),
        (inf1, g2_to_tuple(&q1)),
        (g1_to_tuple(&p1), inf2),
    ];
    assert_eq!(
        GuestCrypto.bls12_381_pairing_check(&all_inf),
        Stock.bls12_381_pairing_check(&all_inf)
    );
    assert_eq!(GuestCrypto.bls12_381_pairing_check(&all_inf), Ok(true));
    let a = rand_fr(&mut state);
    let b = rand_fr(&mut state);
    let valid_pairs = [
        (inf1, g2_to_tuple(&q1)),
        (g1_to_tuple(&p1), inf2),
        (
            g1_to_tuple(&(p1 * a).into_affine()),
            g2_to_tuple(&(q1 * b).into_affine()),
        ),
        (
            g1_to_tuple(&(p1 * (-b)).into_affine()),
            g2_to_tuple(&(q1 * a).into_affine()),
        ),
    ];
    assert_eq!(
        GuestCrypto.bls12_381_pairing_check(&valid_pairs),
        Stock.bls12_381_pairing_check(&valid_pairs)
    );
    assert_eq!(GuestCrypto.bls12_381_pairing_check(&valid_pairs), Ok(true));

    let invalid_pairs = [
        (g1_to_tuple(&p1), g2_to_tuple(&q1)),
        (g1_to_tuple(&p1), g2_to_tuple(&q1)),
    ];
    assert_eq!(
        GuestCrypto.bls12_381_pairing_check(&invalid_pairs),
        Stock.bls12_381_pairing_check(&invalid_pairs)
    );
    assert_eq!(
        GuestCrypto.bls12_381_pairing_check(&invalid_pairs),
        Ok(false)
    );
}

#[test]
fn map_to_curve_matches_stock_on_edge_and_random_inputs() {
    let mut state = 0x1357_9bdf_2468_ace0u64;
    let mut fq_inputs = vec![Fq::ZERO, Fq::ONE, -Fq::ONE, Fq::from(2u64), Fq::from(11u64)];
    // For G1, Z = 11; -1/11 is a QR in Fq so sqrt(-1/11) hits ta == 0!
    if let Some(u_exc) = (-Fq::from(11u64).inverse().unwrap()).sqrt() {
        fq_inputs.push(u_exc);
        fq_inputs.push(-u_exc);
    }
    for _ in 0..24 {
        fq_inputs.push(rand_fq(&mut state));
    }
    for &u in &fq_inputs {
        let bytes = encode_fq(&u);
        assert_eq!(
            GuestCrypto.bls12_381_fp_to_g1(&bytes),
            Stock.bls12_381_fp_to_g1(&bytes)
        );
    }

    let mut fq2_inputs = vec![
        Fq2::ZERO,
        Fq2::ONE,
        -Fq2::ONE,
        Fq2::new(Fq::ZERO, Fq::ONE),
        Fq2::new(Fq::ONE, Fq::ONE),
        Fq2::new(-Fq::ONE, -Fq::ONE),
    ];
    // For G2, Z = -(2 + u); hit ta == 0 with u = sqrt(-1 / Z) if square.
    let z2 = <g2::Config as WBConfig>::IsogenousCurve::ZETA;
    if let Some(u_exc) = (-z2.inverse().unwrap()).sqrt() {
        fq2_inputs.push(u_exc);
        fq2_inputs.push(-u_exc);
    }
    for _ in 0..24 {
        fq2_inputs.push(rand_fq2(&mut state));
    }
    for &u in &fq2_inputs {
        let pair = (encode_fq(&u.c0), encode_fq(&u.c1));
        assert_eq!(
            GuestCrypto.bls12_381_fp2_to_g2(pair),
            Stock.bls12_381_fp2_to_g2(pair)
        );
    }
}

#[test]
fn rejects_non_canonical_off_curve_non_subgroup_padding_and_bad_lengths() {
    let p_be: [u8; 48] = Fq::MODULUS.to_bytes_be().try_into().unwrap();
    let mut p_plus_1 = p_be;
    p_plus_1[47] = p_plus_1[47].wrapping_add(1);
    let zero_48 = [0u8; 48];
    let g1_gen = g1_to_tuple(&G1Affine::generator());
    let g2_gen = g2_to_tuple(&G2Affine::generator());
    let g1_inf = g1_to_tuple(&G1Affine::zero());
    let g2_inf = g2_to_tuple(&G2Affine::zero());

    for bad_fp in [p_be, p_plus_1, [0xff; 48]] {
        assert_eq!(
            GuestCrypto.bls12_381_fp_to_g1(&bad_fp),
            Err(PrecompileHalt::NonCanonicalFp)
        );
        assert_eq!(
            GuestCrypto.bls12_381_fp2_to_g2((bad_fp, zero_48)),
            Err(PrecompileHalt::NonCanonicalFp)
        );
        assert_eq!(
            GuestCrypto.bls12_381_fp2_to_g2((zero_48, bad_fp)),
            Err(PrecompileHalt::NonCanonicalFp)
        );
        assert_eq!(
            GuestCrypto.bls12_381_g1_add((bad_fp, zero_48), g1_gen),
            Err(PrecompileHalt::NonCanonicalFp)
        );
        assert_eq!(
            GuestCrypto.bls12_381_g2_add((bad_fp, zero_48, zero_48, zero_48), g2_gen),
            Err(PrecompileHalt::NonCanonicalFp)
        );
        let mut it1 = core::iter::once(Ok(((bad_fp, zero_48), [0u8; 32])));
        assert_eq!(
            GuestCrypto.bls12_381_g1_msm(&mut it1),
            Err(PrecompileHalt::NonCanonicalFp)
        );
        let mut it2 = core::iter::once(Ok(((zero_48, bad_fp, zero_48, zero_48), [0u8; 32])));
        assert_eq!(
            GuestCrypto.bls12_381_g2_msm(&mut it2),
            Err(PrecompileHalt::NonCanonicalFp)
        );
        assert_eq!(
            GuestCrypto.bls12_381_pairing_check(&[((bad_fp, zero_48), g2_inf)]),
            Err(PrecompileHalt::NonCanonicalFp)
        );
        assert_eq!(
            GuestCrypto.bls12_381_pairing_check(&[(g1_inf, (zero_48, zero_48, zero_48, bad_fp))]),
            Err(PrecompileHalt::NonCanonicalFp)
        );
    }

    let off_g1 = (encode_fq(&Fq::ONE), encode_fq(&Fq::ONE));
    let off_g2 = (
        encode_fq(&Fq::ONE),
        encode_fq(&Fq::ZERO),
        encode_fq(&Fq::ONE),
        encode_fq(&Fq::ZERO),
    );
    assert_eq!(
        GuestCrypto.bls12_381_g1_add(off_g1, g1_inf),
        Err(PrecompileHalt::Bls12381G1NotOnCurve)
    );
    assert_eq!(
        GuestCrypto.bls12_381_g2_add(off_g2, g2_inf),
        Err(PrecompileHalt::Bls12381G2NotOnCurve)
    );
    let mut it1 = core::iter::once(Ok((off_g1, [0u8; 32])));
    assert_eq!(
        GuestCrypto.bls12_381_g1_msm(&mut it1),
        Err(PrecompileHalt::Bls12381G1NotOnCurve)
    );
    let mut it2 = core::iter::once(Ok((off_g2, [0u8; 32])));
    assert_eq!(
        GuestCrypto.bls12_381_g2_msm(&mut it2),
        Err(PrecompileHalt::Bls12381G2NotOnCurve)
    );
    assert_eq!(
        GuestCrypto.bls12_381_pairing_check(&[(off_g1, g2_inf)]),
        Err(PrecompileHalt::Bls12381G1NotOnCurve)
    );
    assert_eq!(
        GuestCrypto.bls12_381_pairing_check(&[(g1_inf, off_g2)]),
        Err(PrecompileHalt::Bls12381G2NotOnCurve)
    );

    // 3. Points on curve but outside prime-order subgroup (including order-3 (0, +-2)
    //    where intermediate [3]P = O in mul_by_abs_x): rejected by MSM and pairing
    //    (even with zero scalar or infinity partner), accepted by G1/G2 add.
    let bad_sub_g1 = sample_g1_non_subgroup();
    let order3_pos = G1Affine::new_unchecked(Fq::ZERO, Fq::from(2u64));
    let order3_neg = G1Affine::new_unchecked(Fq::ZERO, -Fq::from(2u64));
    let bad_sub_g2 = sample_g2_non_subgroup();
    for bad_g1 in [bad_sub_g1, order3_pos, order3_neg] {
        assert!(!is_in_g1_subgroup(&bad_g1));
        let bad_t = g1_to_tuple(&bad_g1);
        assert!(GuestCrypto.bls12_381_g1_add(bad_t, g1_inf).is_ok());
        let mut it1 = core::iter::once(Ok((bad_t, [0u8; 32])));
        assert_eq!(
            GuestCrypto.bls12_381_g1_msm(&mut it1),
            Err(PrecompileHalt::Bls12381G1NotInSubgroup)
        );
        assert_eq!(
            GuestCrypto.bls12_381_pairing_check(&[(bad_t, g2_inf)]),
            Err(PrecompileHalt::Bls12381G1NotInSubgroup)
        );
    }
    assert!(!is_in_g2_subgroup(&bad_sub_g2));
    let bad_sub_g2_t = g2_to_tuple(&bad_sub_g2);
    assert!(GuestCrypto.bls12_381_g2_add(bad_sub_g2_t, g2_inf).is_ok());
    let mut it2 = core::iter::once(Ok((bad_sub_g2_t, [0u8; 32])));
    assert_eq!(
        GuestCrypto.bls12_381_g2_msm(&mut it2),
        Err(PrecompileHalt::Bls12381G2NotInSubgroup)
    );
    assert_eq!(
        GuestCrypto.bls12_381_pairing_check(&[(g1_inf, bad_sub_g2_t)]),
        Err(PrecompileHalt::Bls12381G2NotInSubgroup)
    );
    assert_eq!(
        GuestCrypto.bls12_381_pairing_check(&[(g1_gen, g2_gen), (g1_gen, bad_sub_g2_t)]),
        Err(PrecompileHalt::Bls12381G2NotInSubgroup)
    );

    assert_eq!(
        g1_add::g1_add(&[0u8; 255], G1_ADD_BASE_GAS_FEE),
        Err(PrecompileHalt::Bls12381G1AddInputLength)
    );
    assert_eq!(
        g2_add::g2_add(&[0u8; 511], G2_ADD_BASE_GAS_FEE),
        Err(PrecompileHalt::Bls12381G2AddInputLength)
    );
    assert_eq!(
        g1_msm::g1_msm(&[], G1_MSM_BASE_GAS_FEE),
        Err(PrecompileHalt::Bls12381G1MsmInputLength)
    );
    assert_eq!(
        g2_msm::g2_msm(&[0u8; 287], G2_MSM_BASE_GAS_FEE),
        Err(PrecompileHalt::Bls12381G2MsmInputLength)
    );
    assert_eq!(
        pairing::pairing(&[0u8; 383], PAIRING_MULTIPLIER_BASE + PAIRING_OFFSET_BASE),
        Err(PrecompileHalt::Bls12381PairingInputLength)
    );
    assert_eq!(
        map_fp_to_g1::map_fp_to_g1(&[0u8; 63], MAP_FP_TO_G1_BASE_GAS_FEE),
        Err(PrecompileHalt::Bls12381MapFpToG1InputLength)
    );
    assert_eq!(
        map_fp2_to_g2::map_fp2_to_g2(&[0u8; 127], MAP_FP2_TO_G2_BASE_GAS_FEE),
        Err(PrecompileHalt::Bls12381MapFp2ToG2InputLength)
    );
    let mut bad_pad = [0u8; 64];
    bad_pad[0] = 1;
    assert_eq!(
        map_fp_to_g1::map_fp_to_g1(&bad_pad, MAP_FP_TO_G1_BASE_GAS_FEE),
        Err(PrecompileHalt::Bls12381FpPaddingInvalid)
    );
}

fn pad_fp(fp: [u8; 48]) -> [u8; 64] {
    let mut out = [0u8; 64];
    out[16..].copy_from_slice(&fp);
    out
}

fn pad_g1(p: &G1Affine) -> [u8; 128] {
    let raw = encode_g1(p);
    let mut out = [0u8; 128];
    out[16..64].copy_from_slice(&raw[..48]);
    out[80..128].copy_from_slice(&raw[48..]);
    out
}

fn pad_g2(p: &G2Affine) -> [u8; 256] {
    let raw = encode_g2(p);
    let mut out = [0u8; 256];
    for i in 0..4 {
        out[i * 64 + 16..(i + 1) * 64].copy_from_slice(&raw[i * 48..(i + 1) * 48]);
    }
    out
}

#[test]
fn bls12_381_revm_dispatch_matches_stock() {
    const CHILD: &str = "JETH_BLS12_381_DISPATCH_CHILD";
    let child = std::env::var_os(CHILD).is_some();
    if child {
        assert!(revm_precompile::install_crypto(GuestCrypto));
    }

    let g1_gen = G1Affine::generator();
    let g2_gen = G2Affine::generator();
    let g1_2 = (G1Projective::generator() * Fr::from(7u64)).into_affine();
    let g2_2 = (G2Projective::generator() * Fr::from(7u64)).into_affine();
    let bad_g1 = sample_g1_non_subgroup();
    let bad_g2 = sample_g2_non_subgroup();

    let mut g1_add_in = Vec::with_capacity(256);
    g1_add_in.extend_from_slice(&pad_g1(&g1_gen));
    g1_add_in.extend_from_slice(&pad_g1(&g1_2));

    let mut g2_add_in = Vec::with_capacity(512);
    g2_add_in.extend_from_slice(&pad_g2(&g2_gen));
    g2_add_in.extend_from_slice(&pad_g2(&g2_2));

    let mut g1_msm_in = Vec::with_capacity(320);
    g1_msm_in.extend_from_slice(&pad_g1(&g1_gen));
    g1_msm_in.extend_from_slice(&[0u8; 31]);
    g1_msm_in.push(5);
    g1_msm_in.extend_from_slice(&pad_g1(&g1_2));
    g1_msm_in.extend_from_slice(&[0xffu8; 32]);

    let mut g1_msm_bad = Vec::with_capacity(160);
    g1_msm_bad.extend_from_slice(&pad_g1(&bad_g1));
    g1_msm_bad.extend_from_slice(&[0u8; 32]);

    let mut g2_msm_in = Vec::with_capacity(576);
    g2_msm_in.extend_from_slice(&pad_g2(&g2_gen));
    g2_msm_in.extend_from_slice(&[0u8; 31]);
    g2_msm_in.push(3);
    g2_msm_in.extend_from_slice(&pad_g2(&g2_2));
    g2_msm_in.extend_from_slice(&[0xffu8; 32]);

    let mut g2_msm_bad = Vec::with_capacity(288);
    g2_msm_bad.extend_from_slice(&pad_g2(&bad_g2));
    g2_msm_bad.extend_from_slice(&[0u8; 32]);

    let mut pair_ok = Vec::with_capacity(768);
    pair_ok.extend_from_slice(&pad_g1(&g1_2));
    pair_ok.extend_from_slice(&pad_g2(&g2_gen));
    pair_ok.extend_from_slice(&pad_g1(&(-g1_gen)));
    pair_ok.extend_from_slice(&pad_g2(&g2_2));

    let mut pair_bad = Vec::with_capacity(384);
    pair_bad.extend_from_slice(&pad_g1(&bad_g1));
    pair_bad.extend_from_slice(&pad_g2(&g2_gen));

    let fp_in = pad_fp(encode_fq(&Fq::from(42u64)));
    let mut fp2_in = Vec::with_capacity(128);
    fp2_in.extend_from_slice(&pad_fp(encode_fq(&Fq::from(42u64))));
    fp2_in.extend_from_slice(&pad_fp(encode_fq(&Fq::from(99u64))));

    let mut g1_msm_bad_pad = Vec::with_capacity(320);
    g1_msm_bad_pad.extend_from_slice(&pad_g1(&g1_gen));
    g1_msm_bad_pad.extend_from_slice(&[0u8; 31]);
    g1_msm_bad_pad.push(1);
    g1_msm_bad_pad.resize(320, 0);
    g1_msm_bad_pad[160] = 1;

    let mut g2_msm_bad_pad = Vec::with_capacity(576);
    g2_msm_bad_pad.extend_from_slice(&pad_g2(&g2_gen));
    g2_msm_bad_pad.extend_from_slice(&[0u8; 31]);
    g2_msm_bad_pad.push(1);
    g2_msm_bad_pad.resize(576, 0);
    g2_msm_bad_pad[288] = 1;

    let revm_off_curve = hex!(
        "000000000000000000000000000000000a2833e497b38ee3ca5c62828bf4887a9f940c9e426c7890a759c20f248c23a7210d2432f4c98a514e524b5184a0ddac00000000000000000000000000000000150772d56bf9509469f9ebcd6e47570429fd31b0e262b66d512e245c38ec37255529f2271fd70066473e393a8bead0c30000000000000000000000000000000000000000000000000000000000000000"
    );
    let revm_non_canon = hex!(
        "000000000000000000000000000000006900000000000000636f6e7472616374595a603f343061cd305a03f40239f5ffff31818185c136bc2595f2aa18e08f17"
    );

    let g1_msm_bad_pad_res = g1_msm::g1_msm(&g1_msm_bad_pad, u64::MAX);
    let g2_msm_bad_pad_res = g2_msm::g2_msm(&g2_msm_bad_pad, u64::MAX);
    assert_eq!(
        g1_msm_bad_pad_res,
        Err(PrecompileHalt::Bls12381FpPaddingInvalid)
    );
    assert_eq!(
        g2_msm_bad_pad_res,
        Err(PrecompileHalt::Bls12381FpPaddingInvalid)
    );
    let revm_off_curve_res = g1_msm::g1_msm(&revm_off_curve, G1_MSM_BASE_GAS_FEE);
    let revm_non_canon_res = map_fp_to_g1::map_fp_to_g1(&revm_non_canon, MAP_FP_TO_G1_BASE_GAS_FEE);
    assert_eq!(
        revm_off_curve_res,
        Err(PrecompileHalt::Bls12381G1NotOnCurve)
    );
    assert_eq!(revm_non_canon_res, Err(PrecompileHalt::NonCanonicalFp));

    let results = [
        g1_add::g1_add(&g1_add_in, u64::MAX),
        g1_add::g1_add(&[0u8; 255], u64::MAX),
        g2_add::g2_add(&g2_add_in, u64::MAX),
        g1_msm::g1_msm(&g1_msm_in, u64::MAX),
        g1_msm::g1_msm(&g1_msm_bad, u64::MAX),
        g1_msm_bad_pad_res,
        revm_off_curve_res,
        g2_msm::g2_msm(&g2_msm_in, u64::MAX),
        g2_msm::g2_msm(&g2_msm_bad, u64::MAX),
        g2_msm_bad_pad_res,
        pairing::pairing(&pair_ok, u64::MAX),
        pairing::pairing(&pair_bad, u64::MAX),
        map_fp_to_g1::map_fp_to_g1(&fp_in, u64::MAX),
        revm_non_canon_res,
        map_fp2_to_g2::map_fp2_to_g2(&fp2_in, u64::MAX),
    ];
    let receipt = format!("BLS12_381_DISPATCH_RESULTS: {results:?}");
    if child {
        println!("{receipt}");
    } else {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "crypto::bls12_381::tests::bls12_381_revm_dispatch_matches_stock",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        let actual = stdout
            .lines()
            .find(|line| line.starts_with("BLS12_381_DISPATCH_RESULTS: "))
            .unwrap();
        assert_eq!(receipt, actual);
    }
}

#[test]
fn rv64_bls12_381_selftest_runs_in_emulator() {
    let explicit_scout = std::env::var_os("JETH_RV64_SCOUT").map(std::path::PathBuf::from);
    let scout = match explicit_scout.clone() {
        Some(path) => path,
        None => {
            let Some(home) = std::env::var_os("HOME") else {
                return;
            };
            std::path::PathBuf::from(home).join("gpu-floor/bin/segment_scout-591b5a83")
        }
    };
    if !scout.is_file() {
        assert!(
            explicit_scout.is_none(),
            "JETH_RV64_SCOUT does not exist: {}",
            scout.display()
        );
        return;
    }

    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(std::path::PathBuf::from)
        .or_else(|| {
            std::env::current_exe()
                .ok()?
                .parent()?
                .parent()?
                .parent()
                .map(std::path::Path::to_path_buf)
        })
        .expect("locate target directory");
    let elf = target_dir.join("riscv64imac-unknown-none-elf/release/bls12_381_selftest");
    if !elf.is_file() {
        assert!(
            explicit_scout.is_none(),
            "RV64 selftest ELF missing at {}; run `just rv64-bls12-381-selftest`",
            elf.display()
        );
        return;
    }

    let empty = std::env::temp_dir().join(format!(
        "jeth-bls12-381-selftest-{}.bin",
        std::process::id()
    ));
    std::fs::write(&empty, []).expect("create empty advice file");
    let output = std::process::Command::new(&scout)
        .arg(&elf)
        .args([
            "--producer",
            "interpreter",
            "--log-t",
            "26",
            "--profile-mask",
            "63",
            "--jeth",
        ])
        .arg(&empty)
        .output()
        .expect("run RV64 BLS12-381 selftest in emulator");
    let _ = std::fs::remove_file(&empty);

    assert!(
        output.status.success(),
        "RV64 BLS12-381 selftest failed ({:?}):\nstdout: {}\nstderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 emulator output");
    assert!(
        stdout.contains("\"rows\":") && stdout.contains("\"chunks\":"),
        "unexpected emulator output: {stdout}"
    );
}

fn assert_panics(f: impl FnOnce()) {
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(f)).is_err(),
        "expected guest hint check to panic"
    );
}

fn sample_fq_qr_and_nqr(state: &mut u64) -> (Fq, Fq) {
    let mut qr = None;
    let mut nqr = None;
    while qr.is_none() || nqr.is_none() {
        let x = rand_fq(state);
        if x.is_zero() {
            continue;
        }
        if x.sqrt().is_some() {
            qr.get_or_insert(x);
        } else {
            nqr.get_or_insert(x);
        }
    }
    (qr.unwrap(), nqr.unwrap())
}

fn sample_fq2_qr_and_nqr(state: &mut u64) -> (Fq2, Fq2) {
    let mut qr = None;
    let mut nqr = None;
    while qr.is_none() || nqr.is_none() {
        let x = rand_fq2(state);
        if x.is_zero() {
            continue;
        }
        if x.sqrt().is_some() {
            qr.get_or_insert(x);
        } else {
            nqr.get_or_insert(x);
        }
    }
    (qr.unwrap(), nqr.unwrap())
}

// keep: (x) verifies honest BLS hints are accepted, handle zero edges without hints, and enforce RFC 9380 sgn0 sign invariance
#[test]
fn hinted_primitives_accept_honest_hints_and_handle_zero_edges() {
    use super::hints::{self, HintModeGuard};
    use jeth_core::advice::bls_hints;

    let _guard = HintModeGuard::enable();
    let mut state = 0xfeed_face_cafe_beefu64;

    bls_hints::load(Vec::new());
    assert_eq!(hints::fq_inv_mont(&Fq::ZERO), None);
    assert_eq!(hints::fq_div(&Fq::ONE, &Fq::ZERO), None);
    assert_eq!(hints::fq2_inv(&Fq2::ZERO), None);
    assert_eq!(hints::fq2_div(&Fq2::ONE, &Fq2::ZERO), None);
    assert_eq!(hints::fq_sqrt(&Fq::ZERO), Some(Fq::ZERO));
    assert_eq!(hints::fq2_sqrt(&Fq2::ZERO), Some(Fq2::ZERO));
    assert_eq!(
        hints::fq_sqrt_ratio_swu(&Fq::ONE, &Fq::ZERO),
        (false, Fq::ZERO)
    );
    assert_eq!(
        hints::fq_sqrt_ratio_swu(&Fq::ZERO, &Fq::ONE),
        (true, Fq::ZERO)
    );
    assert_eq!(
        hints::fq2_sqrt_ratio_swu(&Fq2::ONE, &Fq2::ZERO),
        (false, Fq2::ZERO)
    );
    assert_eq!(
        hints::fq2_sqrt_ratio_swu(&Fq2::ZERO, &Fq2::ONE),
        (true, Fq2::ZERO)
    );
    assert_eq!(
        hints::g1_into_affine(&G1Projective::zero()),
        G1Affine::zero()
    );
    assert_eq!(
        hints::g2_into_affine(&G2Projective::zero()),
        G2Affine::zero()
    );
    assert!(hints::is_in_g1_subgroup(&G1Affine::zero()));
    assert!(!hints::check_pairing_0x0f(&Fq12::ZERO));
    bls_hints::assert_exhausted();

    let a = rand_fq(&mut state);
    let b = rand_fq(&mut state);
    let a2 = rand_fq2(&mut state);
    let b2 = rand_fq2(&mut state);
    let (fq_qr, fq_nqr) = sample_fq_qr_and_nqr(&mut state);
    let (fq2_qr, fq2_nqr) = sample_fq2_qr_and_nqr(&mut state);
    let v1 = rand_fq(&mut state);
    let u1_qr = fq_qr * v1;
    let u1_nqr = fq_nqr * v1;
    let v2 = rand_fq2(&mut state);
    let u2_qr = fq2_qr * v2;
    let u2_nqr = fq2_nqr * v2;

    let g1_proj = G1Projective::generator() * rand_fr(&mut state) + G1Projective::generator();
    let g2_proj = G2Projective::generator() * rand_fr(&mut state) + G2Projective::generator();
    let g1_sub = g1_proj.into_affine();
    let g1_cof = sample_g1_non_subgroup();
    let g2_sub = g2_proj.into_affine();
    let f_one = multi_miller_loop(&[(g1_sub, g2_sub), (-g1_sub, g2_sub)]);
    let f_non_one = multi_miller_loop(&[(g1_sub, g2_sub)]);

    let mut words = Vec::new();
    bls_hints::push_fq_inv(&a, &mut words);
    bls_hints::push_fq_div(&a, &b, &mut words);
    bls_hints::push_fq2_inv(&a2, &mut words);
    bls_hints::push_fq2_div(&a2, &b2, &mut words);
    let _ = bls_hints::push_fq_sqrt(&fq_qr, &mut words);
    let _ = bls_hints::push_fq_sqrt(&fq_nqr, &mut words);
    let _ = bls_hints::push_fq2_sqrt(&fq2_qr, &mut words);
    let _ = bls_hints::push_fq2_sqrt(&fq2_nqr, &mut words);
    let _ = bls_hints::push_fq_sqrt_ratio_swu(&u1_qr, &v1, &mut words);
    let _ = bls_hints::push_fq_sqrt_ratio_swu(&u1_nqr, &v1, &mut words);
    let _ = bls_hints::push_fq2_sqrt_ratio_swu(&u2_qr, &v2, &mut words);
    let _ = bls_hints::push_fq2_sqrt_ratio_swu(&u2_nqr, &v2, &mut words);
    bls_hints::push_g1_into_affine(&g1_proj, &mut words);
    bls_hints::push_g2_into_affine(&g2_proj, &mut words);
    assert!(bls_hints::push_g1_subgroup_witness(&g1_sub, &mut words));
    assert!(!bls_hints::push_g1_subgroup_witness(&g1_cof, &mut words));
    bls_hints::push_pairing_0x0f_witness(&f_one, &mut words);
    bls_hints::push_pairing_0x0f_witness(&f_non_one, &mut words);

    bls_hints::load(words);
    assert_eq!(hints::fq_inv_mont(&a), a.inverse());
    assert_eq!(hints::fq_div(&a, &b), Some(a * b.inverse().unwrap()));
    assert_eq!(hints::fq2_inv(&a2), a2.inverse());
    assert_eq!(hints::fq2_div(&a2, &b2), Some(a2 * b2.inverse().unwrap()));
    assert_eq!(hints::fq_sqrt(&fq_qr).unwrap().square(), fq_qr);
    assert_eq!(hints::fq_sqrt(&fq_nqr), None);
    assert_eq!(hints::fq2_sqrt(&fq2_qr).unwrap().square(), fq2_qr);
    assert_eq!(hints::fq2_sqrt(&fq2_nqr), None);
    let (ok1, y1) = hints::fq_sqrt_ratio_swu(&u1_qr, &v1);
    assert!(ok1 && y1.square() * v1 == u1_qr);
    let (ok1n, y1n) = hints::fq_sqrt_ratio_swu(&u1_nqr, &v1);
    assert!(!ok1n && y1n.square() * v1 == Fq::from(11u64) * u1_nqr);
    let (ok2, y2) = hints::fq2_sqrt_ratio_swu(&u2_qr, &v2);
    assert!(ok2 && y2.square() * v2 == u2_qr);
    let (ok2n, y2n) = hints::fq2_sqrt_ratio_swu(&u2_nqr, &v2);
    assert!(!ok2n && y2n.square() * v2 == <g2::Config as WBConfig>::IsogenousCurve::ZETA * u2_nqr);
    assert_eq!(hints::g1_into_affine(&g1_proj), g1_sub);
    assert_eq!(hints::g2_into_affine(&g2_proj), g2_sub);
    assert!(hints::is_in_g1_subgroup(&g1_sub));
    assert!(!hints::is_in_g1_subgroup(&g1_cof));
    assert!(hints::check_pairing_0x0f(&f_one));
    assert!(!hints::check_pairing_0x0f(&f_non_one));
    bls_hints::assert_exhausted();

    let fp_u = encode_fq(&a);
    let mut map1_hints = Vec::new();
    bls_hints::record_map_fp_to_g1_input(&pad_fp(fp_u), u64::MAX, &mut map1_hints);
    let neg_y1 = -Fq::new_unchecked(BigInt(map1_hints[1..7].try_into().unwrap()));
    map1_hints[1..7].copy_from_slice(&neg_y1.0 .0);
    bls_hints::load(map1_hints);
    assert_eq!(
        GuestCrypto.bls12_381_fp_to_g1(&fp_u),
        Stock.bls12_381_fp_to_g1(&fp_u)
    );
    bls_hints::assert_exhausted();

    let fp2_u = (encode_fq(&a2.c0), encode_fq(&a2.c1));
    let mut fp2_padded = Vec::with_capacity(128);
    fp2_padded.extend_from_slice(&pad_fp(fp2_u.0));
    fp2_padded.extend_from_slice(&pad_fp(fp2_u.1));
    let mut map2_hints = Vec::new();
    bls_hints::record_map_fp2_to_g2_input(&fp2_padded, u64::MAX, &mut map2_hints);
    let neg_c0 = -Fq::new_unchecked(BigInt(map2_hints[1..7].try_into().unwrap()));
    let neg_c1 = -Fq::new_unchecked(BigInt(map2_hints[7..13].try_into().unwrap()));
    map2_hints[1..7].copy_from_slice(&neg_c0.0 .0);
    map2_hints[7..13].copy_from_slice(&neg_c1.0 .0);
    bls_hints::load(map2_hints);
    assert_eq!(
        GuestCrypto.bls12_381_fp2_to_g2(fp2_u),
        Stock.bls12_381_fp2_to_g2(fp2_u)
    );
    bls_hints::assert_exhausted();
}

// keep: (x) verifies off-by-one, non-canonical, wrong-flag, and truncated hints abort for inverses, quotients, square roots, and affine normalizations
#[test]
fn hinted_field_and_affine_primitives_reject_malformed_hints() {
    use super::hints::{self, HintModeGuard};
    use jeth_core::advice::bls_hints;

    let _guard = HintModeGuard::enable();
    let mut state = 0xdead_beef_1234_5678u64;
    let a = rand_fq(&mut state);
    let b = rand_fq(&mut state);
    let a2 = rand_fq2(&mut state);
    let b2 = rand_fq2(&mut state);
    let (fq_qr, fq_nqr) = sample_fq_qr_and_nqr(&mut state);
    let (fq2_qr, fq2_nqr) = sample_fq2_qr_and_nqr(&mut state);
    let v1 = rand_fq(&mut state);
    let v2 = rand_fq2(&mut state);
    let g1_proj = G1Projective::generator() * rand_fr(&mut state) + G1Projective::generator();
    let g2_proj = G2Projective::generator() * rand_fr(&mut state) + G2Projective::generator();

    let check_value_hint = |good: Vec<u64>, limb_offset: usize, run: &dyn Fn()| {
        let mut off_by_one = good.clone();
        off_by_one[limb_offset] ^= 1;
        bls_hints::load(off_by_one);
        assert_panics(run);

        let mut non_canon = good.clone();
        non_canon[limb_offset..limb_offset + 6].copy_from_slice(&Fq::MODULUS.0);
        bls_hints::load(non_canon);
        assert_panics(run);

        let mut trunc = good;
        trunc.pop();
        bls_hints::load(trunc);
        assert_panics(run);
    };

    let mut w = Vec::new();
    bls_hints::push_fq_inv(&a, &mut w);
    check_value_hint(w, 0, &|| {
        let _ = hints::fq_inv_mont(&a);
    });

    let mut w = Vec::new();
    bls_hints::push_fq_div(&a, &b, &mut w);
    check_value_hint(w, 0, &|| {
        let _ = hints::fq_div(&a, &b);
    });

    let mut w = Vec::new();
    bls_hints::push_fq2_inv(&a2, &mut w);
    check_value_hint(w, 6, &|| {
        let _ = hints::fq2_inv(&a2);
    });

    let mut w = Vec::new();
    bls_hints::push_fq2_div(&a2, &b2, &mut w);
    check_value_hint(w, 6, &|| {
        let _ = hints::fq2_div(&a2, &b2);
    });

    let check_sqrt_hint = |good: Vec<u64>, run: &dyn Fn()| {
        check_value_hint(good.clone(), 1, run);

        let mut wrong_branch = good.clone();
        wrong_branch[0] ^= 1;
        bls_hints::load(wrong_branch);
        assert_panics(run);

        let mut bad_flag = good;
        bad_flag[0] = 2;
        bls_hints::load(bad_flag);
        assert_panics(run);
    };

    for x in [fq_qr, fq_nqr] {
        let mut w = Vec::new();
        let _ = bls_hints::push_fq_sqrt(&x, &mut w);
        check_sqrt_hint(w, &|| {
            let _ = hints::fq_sqrt(&x);
        });
    }
    for x in [fq2_qr, fq2_nqr] {
        let mut w = Vec::new();
        let _ = bls_hints::push_fq2_sqrt(&x, &mut w);
        check_sqrt_hint(w, &|| {
            let _ = hints::fq2_sqrt(&x);
        });
    }
    for u in [fq_qr * v1, fq_nqr * v1] {
        let mut w = Vec::new();
        let _ = bls_hints::push_fq_sqrt_ratio_swu(&u, &v1, &mut w);
        check_sqrt_hint(w, &|| {
            let _ = hints::fq_sqrt_ratio_swu(&u, &v1);
        });
    }
    for u in [fq2_qr * v2, fq2_nqr * v2] {
        let mut w = Vec::new();
        let _ = bls_hints::push_fq2_sqrt_ratio_swu(&u, &v2, &mut w);
        check_sqrt_hint(w, &|| {
            let _ = hints::fq2_sqrt_ratio_swu(&u, &v2);
        });
    }

    let mut w = Vec::new();
    bls_hints::push_g1_into_affine(&g1_proj, &mut w);
    check_value_hint(w.clone(), 6, &|| {
        let _ = hints::g1_into_affine(&g1_proj);
    });
    let mut g1_bad_x = w.clone();
    let x1_plus_1 = Fq::new_unchecked(BigInt(g1_bad_x[0..6].try_into().unwrap())) + Fq::ONE;
    g1_bad_x[0..6].copy_from_slice(&x1_plus_1.0 .0);
    bls_hints::load(g1_bad_x);
    assert_panics(|| {
        let _ = hints::g1_into_affine(&g1_proj);
    });
    assert_eq!(bls_hints::remaining(), 0);
    let mut g1_non_canon_x = w;
    g1_non_canon_x[0..6].copy_from_slice(&Fq::MODULUS.0);
    bls_hints::load(g1_non_canon_x);
    assert_panics(|| {
        let _ = hints::g1_into_affine(&g1_proj);
    });
    assert_eq!(bls_hints::remaining(), 6);

    let mut w = Vec::new();
    bls_hints::push_g2_into_affine(&g2_proj, &mut w);
    check_value_hint(w.clone(), 18, &|| {
        let _ = hints::g2_into_affine(&g2_proj);
    });
    for x_off in [0usize, 6usize] {
        let mut g2_bad_x = w.clone();
        let x2_plus_1 =
            Fq::new_unchecked(BigInt(g2_bad_x[x_off..x_off + 6].try_into().unwrap())) + Fq::ONE;
        g2_bad_x[x_off..x_off + 6].copy_from_slice(&x2_plus_1.0 .0);
        bls_hints::load(g2_bad_x);
        assert_panics(|| {
            let _ = hints::g2_into_affine(&g2_proj);
        });
        assert_eq!(bls_hints::remaining(), 0);
    }
    let mut g2_non_canon_x = w;
    g2_non_canon_x[0..6].copy_from_slice(&Fq::MODULUS.0);
    bls_hints::load(g2_non_canon_x);
    assert_panics(|| {
        let _ = hints::g2_into_affine(&g2_proj);
    });
    assert_eq!(bls_hints::remaining(), 18);
}

// keep: (x) verifies malformed G1 subgroup and 0x0f pairing hints abort across every soundness check
#[test]
fn hinted_subgroup_and_pairing_reject_malformed_hints() {
    use super::hints::{self, HintModeGuard};
    use jeth_core::advice::bls_hints;

    let _guard = HintModeGuard::enable();
    let g1_sub = (G1Projective::generator() * Fr::from(13u64)).into_affine();
    let g1_cof = sample_g1_non_subgroup();
    let g2_sub = (G2Projective::generator() * Fr::from(17u64)).into_affine();

    let mut good_sub = Vec::new();
    assert!(bls_hints::push_g1_subgroup_witness(&g1_sub, &mut good_sub));

    let mut off_curve = good_sub.clone();
    off_curve[7] ^= 1;
    bls_hints::load(off_curve);
    assert_panics(|| {
        let _ = hints::is_in_g1_subgroup(&g1_sub);
    });

    let mut wrong_on_curve = vec![1];
    bls_hints::push_fq(&G1Affine::generator().x, &mut wrong_on_curve);
    bls_hints::push_fq(&G1Affine::generator().y, &mut wrong_on_curve);
    bls_hints::load(wrong_on_curve);
    assert_panics(|| {
        let _ = hints::is_in_g1_subgroup(&g1_sub);
    });

    bls_hints::load(vec![0]);
    assert_panics(|| {
        let _ = hints::is_in_g1_subgroup(&g1_sub);
    });

    bls_hints::load(good_sub.clone());
    assert_panics(|| {
        let _ = hints::is_in_g1_subgroup(&g1_cof);
    });

    let mut bad_flag = good_sub.clone();
    bad_flag[0] = 2;
    bls_hints::load(bad_flag);
    assert_panics(|| {
        let _ = hints::is_in_g1_subgroup(&g1_sub);
    });

    let mut non_canon = good_sub.clone();
    non_canon[1..7].copy_from_slice(&Fq::MODULUS.0);
    bls_hints::load(non_canon);
    assert_panics(|| {
        let _ = hints::is_in_g1_subgroup(&g1_sub);
    });

    let mut trunc = good_sub;
    trunc.pop();
    bls_hints::load(trunc);
    assert_panics(|| {
        let _ = hints::is_in_g1_subgroup(&g1_sub);
    });

    let f_one = multi_miller_loop(&[(g1_sub, g2_sub), (-g1_sub, g2_sub)]);
    let f_non_one = multi_miller_loop(&[(g1_sub, g2_sub)]);

    let mut good_one = Vec::new();
    bls_hints::push_pairing_0x0f_witness(&f_one, &mut good_one);
    let mut good_non_one = Vec::new();
    bls_hints::push_pairing_0x0f_witness(&f_non_one, &mut good_non_one);

    bls_hints::load(good_one.clone());
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_non_one);
    });
    bls_hints::load(good_non_one.clone());
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_one);
    });
    let mut bad_pair_flag = good_one.clone();
    bad_pair_flag[0] = 2;
    bls_hints::load(bad_pair_flag);
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_one);
    });

    let mut bad_w = good_one.clone();
    bad_w[1] ^= 1;
    bls_hints::load(bad_w);
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_one);
    });
    let mut non_canon_w = good_one.clone();
    non_canon_w[1..7].copy_from_slice(&Fq::MODULUS.0);
    bls_hints::load(non_canon_w);
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_one);
    });
    let mut trunc_one = good_one;
    trunc_one.pop();
    bls_hints::load(trunc_one);
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_one);
    });

    let (honest_u, honest_w) =
        bls_hints::compute_non_one_witness(&f_non_one).expect("non-one witness");

    let mut w_one_suffix = Vec::new();
    bls_hints::push_fq12(&Fq12::ONE, &mut w_one_suffix);
    bls_hints::record_karabina_exp_by_abs_x(&Fq12::ONE, &mut w_one_suffix);

    let mut complete_u_one = vec![0];
    bls_hints::push_fq12(&Fq12::ONE, &mut complete_u_one);
    bls_hints::record_karabina_exp_by_abs_x(&Fq12::ONE, &mut complete_u_one);
    complete_u_one.extend_from_slice(&w_one_suffix);
    bls_hints::load(complete_u_one);
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&Fq12::ONE);
    });
    assert_eq!(bls_hints::remaining(), w_one_suffix.len() as u64);

    let m_gen = multi_miller_loop(&[(G1Affine::generator(), G2Affine::generator())]);
    let f_mr = m_gen.pow(Fr::MODULUS);
    assert!(Bls12_381::final_exponentiation(MillerLoopOutput(f_mr))
        .unwrap()
        .0
        .is_one());
    let f_mr_a = f_mr.frobenius_map(6) * f_mr.inverse().unwrap();
    let u_easy_mr = f_mr_a.frobenius_map(2) * f_mr_a;
    assert!(!u_easy_mr.is_zero() && !u_easy_mr.is_one());
    assert_eq!(
        u_easy_mr.frobenius_map(4) * u_easy_mr,
        u_easy_mr.frobenius_map(2)
    );
    assert_ne!(u_easy_mr.pow(Fr::MODULUS), Fq12::ONE);
    let mut complete_non_gt = vec![0];
    bls_hints::push_fq12(&u_easy_mr, &mut complete_non_gt);
    bls_hints::record_karabina_exp_by_abs_x(&u_easy_mr, &mut complete_non_gt);
    complete_non_gt.extend_from_slice(&w_one_suffix);
    bls_hints::load(complete_non_gt);
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_mr);
    });
    assert_eq!(bls_hints::remaining(), w_one_suffix.len() as u64);

    let mut full_honest_w_suffix = Vec::new();
    bls_hints::push_fq12(&honest_w, &mut full_honest_w_suffix);
    bls_hints::record_karabina_exp_by_abs_x(&honest_w, &mut full_honest_w_suffix);

    for bad_u_val in [Fq12::ZERO, Fq12::from(2u64)] {
        let mut bad_u = vec![0];
        bls_hints::push_fq12(&bad_u_val, &mut bad_u);
        bad_u.extend_from_slice(&full_honest_w_suffix);
        bls_hints::load(bad_u);
        assert_panics(|| {
            let _ = hints::check_pairing_0x0f(&f_non_one);
        });
        assert_eq!(bls_hints::remaining(), full_honest_w_suffix.len() as u64);
    }

    let u_non_cyc = honest_u * Fq12::from(2u64);
    assert_ne!(
        u_non_cyc.frobenius_map(4) * u_non_cyc,
        u_non_cyc.frobenius_map(2)
    );
    let mut non_cyc_suffix = Vec::new();
    bls_hints::record_karabina_exp_by_abs_x(&u_non_cyc, &mut non_cyc_suffix);
    assert!(!non_cyc_suffix.is_empty());
    non_cyc_suffix.extend_from_slice(&full_honest_w_suffix);
    let mut bad_non_cyc = vec![0];
    bls_hints::push_fq12(&u_non_cyc, &mut bad_non_cyc);
    bad_non_cyc.extend_from_slice(&non_cyc_suffix);
    bls_hints::load(bad_non_cyc);
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_non_one);
    });
    assert_eq!(bls_hints::remaining(), non_cyc_suffix.len() as u64);

    let mut non_canon_u = good_non_one.clone();
    non_canon_u[1..7].copy_from_slice(&Fq::MODULUS.0);
    bls_hints::load(non_canon_u);
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_non_one);
    });
    let mut w_prefix = vec![0];
    bls_hints::push_fq12(&honest_u, &mut w_prefix);
    bls_hints::record_karabina_exp_by_abs_x(&honest_u, &mut w_prefix);
    let w_offset = w_prefix.len();
    let mut bad_non_one_w = good_non_one.clone();
    let w_c0_plus_1 = Fq::new_unchecked(BigInt(
        bad_non_one_w[w_offset..w_offset + 6].try_into().unwrap(),
    )) + Fq::ONE;
    bad_non_one_w[w_offset..w_offset + 6].copy_from_slice(&w_c0_plus_1.0 .0);
    bls_hints::load(bad_non_one_w);
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_non_one);
    });
    let mut trunc_non_one = good_non_one;
    trunc_non_one.pop();
    bls_hints::load(trunc_non_one);
    assert_panics(|| {
        let _ = hints::check_pairing_0x0f(&f_non_one);
    });
}

// keep: (x) verifies strict Karabina exp_by_abs_x against arkworks pow and rejects wrong, non-canonical, and truncated decompression quotients
#[test]
fn hinted_karabina_exp_by_abs_x_accepts_honest_and_rejects_bad_quotient() {
    use super::hints::HintModeGuard;
    use super::pairing;
    use jeth_core::advice::{bls_hints, kzg_witnesses::ABS_X};

    let _guard = HintModeGuard::enable();
    let m = multi_miller_loop(&[(G1Affine::generator(), G2Affine::generator())]);
    let a = m.frobenius_map(6) * m.inverse().unwrap();
    let cyc = a.frobenius_map(2) * a;
    assert!(!cyc.is_zero() && !cyc.is_one());
    assert_eq!(cyc.frobenius_map(4) * cyc, cyc.frobenius_map(2));

    let mut words = Vec::new();
    bls_hints::record_karabina_exp_by_abs_x(&cyc, &mut words);
    assert_eq!(words.len(), 36);

    bls_hints::load(words.clone());
    assert_eq!(pairing::exp_by_abs_x(&cyc), cyc.pow([ABS_X]));
    bls_hints::assert_exhausted();

    let last_slot = words.len() - 12;
    let mut wrong_q = words.clone();
    let q_c0_plus_1 = Fq::new_unchecked(BigInt(
        wrong_q[last_slot..last_slot + 6].try_into().unwrap(),
    )) + Fq::ONE;
    wrong_q[last_slot..last_slot + 6].copy_from_slice(&q_c0_plus_1.0 .0);
    bls_hints::load(wrong_q);
    assert_panics(|| {
        let _ = pairing::exp_by_abs_x(&cyc);
    });
    assert_eq!(bls_hints::remaining(), 0);

    let mut non_canon_q = words.clone();
    non_canon_q[last_slot..last_slot + 6].copy_from_slice(&Fq::MODULUS.0);
    bls_hints::load(non_canon_q);
    assert_panics(|| {
        let _ = pairing::exp_by_abs_x(&cyc);
    });
    assert_eq!(bls_hints::remaining(), 6);

    let mut trunc_q = words;
    trunc_q.pop();
    bls_hints::load(trunc_q);
    assert_panics(|| {
        let _ = pairing::exp_by_abs_x(&cyc);
    });
}

// keep: (x) regression test for G1 SWU isogeny pole where arkworks returns off-curve (0, 0) while the guest yields infinity
#[test]
fn hinted_g1_map_isogeny_pole_stays_in_lockstep_with_following_add() {
    use super::hints::HintModeGuard;
    use jeth_core::advice::bls_hints;

    let _guard = HintModeGuard::enable();
    let pole_fp: [u8; 48] = [
        0x06, 0x89, 0x51, 0xd1, 0x0b, 0xe6, 0x96, 0x10, 0x19, 0xaa, 0x80, 0x0a, 0x51, 0xcf, 0x48,
        0xb7, 0x07, 0xfc, 0x9e, 0x40, 0x70, 0x05, 0x10, 0x40, 0x6b, 0xe9, 0x24, 0x2d, 0x0c, 0x8d,
        0xd8, 0x66, 0xaf, 0xde, 0xc0, 0xd6, 0x6f, 0x9d, 0xc2, 0xcf, 0x1d, 0xc9, 0x44, 0x70, 0x2e,
        0xc1, 0x61, 0xbb,
    ];
    let gen = G1Affine::generator();
    let mut add_raw = Vec::with_capacity(256);
    add_raw.extend_from_slice(&pad_g1(&gen));
    add_raw.extend_from_slice(&pad_g1(&gen));

    let mut hints = Vec::new();
    bls_hints::record_map_fp_to_g1_input(&pad_fp(pole_fp), u64::MAX, &mut hints);
    assert_eq!(hints.len(), 7);
    bls_hints::record_g1_add_input(&add_raw, u64::MAX, &mut hints);
    assert_eq!(hints.len(), 13);

    bls_hints::load(hints);
    assert_eq!(GuestCrypto.bls12_381_fp_to_g1(&pole_fp), Ok([0u8; 96]));
    let gen_tuple = g1_to_tuple(&gen);
    assert_eq!(
        GuestCrypto.bls12_381_g1_add(gen_tuple, gen_tuple),
        Stock.bls12_381_g1_add(gen_tuple, gen_tuple)
    );
    bls_hints::assert_exhausted();
}

// keep: (x) verifies host BLS hint recorders stay in lockstep with guest precompiles 0x0b..=0x11 across normal and edge paths
#[test]
fn host_recorders_match_hinted_guest_precompiles_in_lockstep() {
    use super::hints::HintModeGuard;
    use jeth_core::advice::bls_hints;

    let _guard = HintModeGuard::enable();
    let mut state = 0x0123_4567_89ab_cdefu64;
    let g1_gen = G1Affine::generator();
    let g2_gen = G2Affine::generator();
    let g1_a = (G1Projective::generator() * rand_fr(&mut state)).into_affine();
    let g1_b = (G1Projective::generator() * rand_fr(&mut state)).into_affine();
    let g2_a = (G2Projective::generator() * rand_fr(&mut state)).into_affine();
    let g2_b = (G2Projective::generator() * rand_fr(&mut state)).into_affine();
    let g1_cof = sample_g1_non_subgroup();
    let g2_cof = sample_g2_non_subgroup();

    for (p1, p2) in [
        (g1_a, g1_b),
        (g1_a, g1_a),
        (g1_a, -g1_a),
        (G1Affine::zero(), g1_a),
        (g1_cof, g1_a),
    ] {
        let mut raw = Vec::with_capacity(256);
        raw.extend_from_slice(&pad_g1(&p1));
        raw.extend_from_slice(&pad_g1(&p2));
        let mut hints = Vec::new();
        bls_hints::record_g1_add_input(&raw, u64::MAX, &mut hints);
        bls_hints::load(hints);
        let (t1, t2) = (g1_to_tuple(&p1), g1_to_tuple(&p2));
        assert_eq!(
            GuestCrypto.bls12_381_g1_add(t1, t2),
            Stock.bls12_381_g1_add(t1, t2)
        );
        bls_hints::assert_exhausted();
    }

    for (p1, p2) in [
        (g2_a, g2_b),
        (g2_a, g2_a),
        (g2_a, -g2_a),
        (G2Affine::zero(), g2_a),
        (g2_cof, g2_a),
    ] {
        let mut raw = Vec::with_capacity(512);
        raw.extend_from_slice(&pad_g2(&p1));
        raw.extend_from_slice(&pad_g2(&p2));
        let mut hints = Vec::new();
        bls_hints::record_g2_add_input(&raw, u64::MAX, &mut hints);
        bls_hints::load(hints);
        let (t1, t2) = (g2_to_tuple(&p1), g2_to_tuple(&p2));
        assert_eq!(
            GuestCrypto.bls12_381_g2_add(t1, t2),
            Stock.bls12_381_g2_add(t1, t2)
        );
        bls_hints::assert_exhausted();
    }

    for (k, include_cof) in [(3usize, false), (67, false), (2, true)] {
        let mut raw = Vec::with_capacity(k * 160);
        let mut pairs = Vec::with_capacity(k);
        for i in 0..k {
            let p = if include_cof && i == 1 {
                g1_cof
            } else if i == 1 {
                G1Affine::zero()
            } else {
                (G1Projective::generator() * rand_fr(&mut state)).into_affine()
            };
            let sc = if i == 2 {
                [0u8; 32]
            } else {
                rand_scalar_bytes(&mut state)
            };
            raw.extend_from_slice(&pad_g1(&p));
            raw.extend_from_slice(&sc);
            pairs.push((g1_to_tuple(&p), sc));
        }
        let mut hints = Vec::new();
        bls_hints::record_g1_msm_input(&raw, u64::MAX, &mut hints);
        bls_hints::load(hints);
        let mut it_g = pairs.iter().copied().map(Ok);
        let mut it_s = pairs.iter().copied().map(Ok);
        assert_eq!(
            GuestCrypto.bls12_381_g1_msm(&mut it_g),
            Stock.bls12_381_g1_msm(&mut it_s)
        );
        bls_hints::assert_exhausted();
    }

    for (k, include_cof) in [(3usize, false), (35, false), (2, true)] {
        let mut raw = Vec::with_capacity(k * 288);
        let mut pairs = Vec::with_capacity(k);
        for i in 0..k {
            let p = if include_cof && i == 1 {
                g2_cof
            } else if i == 1 {
                G2Affine::zero()
            } else {
                (G2Projective::generator() * rand_fr(&mut state)).into_affine()
            };
            let sc = if i == 2 {
                [0u8; 32]
            } else {
                rand_scalar_bytes(&mut state)
            };
            raw.extend_from_slice(&pad_g2(&p));
            raw.extend_from_slice(&sc);
            pairs.push((g2_to_tuple(&p), sc));
        }
        let mut hints = Vec::new();
        bls_hints::record_g2_msm_input(&raw, u64::MAX, &mut hints);
        bls_hints::load(hints);
        let mut it_g = pairs.iter().copied().map(Ok);
        let mut it_s = pairs.iter().copied().map(Ok);
        assert_eq!(
            GuestCrypto.bls12_381_g2_msm(&mut it_g),
            Stock.bls12_381_g2_msm(&mut it_s)
        );
        bls_hints::assert_exhausted();
    }

    let pairing_cases: Vec<Vec<(G1Affine, G2Affine)>> = vec![
        vec![(G1Affine::zero(), g2_gen), (g1_gen, G2Affine::zero())],
        vec![(g1_a, g2_a), (-g1_a, g2_a)],
        vec![(g1_a, g2_a)],
        vec![(g1_a, g2_a), (g1_b, g2_b)],
        vec![(g1_a, g2_a), (g1_cof, g2_b)],
        vec![(g1_a, g2_a), (g1_b, g2_cof)],
    ];
    for case in pairing_cases {
        let mut raw = Vec::with_capacity(case.len() * 384);
        let mut pairs = Vec::with_capacity(case.len());
        for (p, q) in case {
            raw.extend_from_slice(&pad_g1(&p));
            raw.extend_from_slice(&pad_g2(&q));
            pairs.push((g1_to_tuple(&p), g2_to_tuple(&q)));
        }
        let mut hints = Vec::new();
        bls_hints::record_pairing_input(&raw, u64::MAX, &mut hints);
        bls_hints::load(hints);
        assert_eq!(
            GuestCrypto.bls12_381_pairing_check(&pairs),
            Stock.bls12_381_pairing_check(&pairs)
        );
        bls_hints::assert_exhausted();
    }

    let mut fp_vals = vec![Fq::ZERO, Fq::ONE, rand_fq(&mut state), rand_fq(&mut state)];
    if let Some(u_exc) = (-Fq::from(11u64).inverse().unwrap()).sqrt() {
        fp_vals.push(u_exc);
    }
    for u in fp_vals {
        let enc = encode_fq(&u);
        let mut hints = Vec::new();
        bls_hints::record_map_fp_to_g1_input(&pad_fp(enc), u64::MAX, &mut hints);
        bls_hints::load(hints);
        assert_eq!(
            GuestCrypto.bls12_381_fp_to_g1(&enc),
            Stock.bls12_381_fp_to_g1(&enc)
        );
        bls_hints::assert_exhausted();
    }

    let fp2_vals = [
        Fq2::ZERO,
        Fq2::new(Fq::ZERO, Fq::ONE),
        rand_fq2(&mut state),
        rand_fq2(&mut state),
    ];
    for u in fp2_vals {
        let enc = (encode_fq(&u.c0), encode_fq(&u.c1));
        let mut raw = Vec::with_capacity(128);
        raw.extend_from_slice(&pad_fp(enc.0));
        raw.extend_from_slice(&pad_fp(enc.1));
        let mut hints = Vec::new();
        bls_hints::record_map_fp2_to_g2_input(&raw, u64::MAX, &mut hints);
        bls_hints::load(hints);
        assert_eq!(
            GuestCrypto.bls12_381_fp2_to_g2(enc),
            Stock.bls12_381_fp2_to_g2(enc)
        );
        bls_hints::assert_exhausted();
    }
}
