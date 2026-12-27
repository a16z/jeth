use super::super::pairing_generator;
use super::{check, prepare_g2, read_g2, Cache, CACHE_CAPACITY};
use ark_bn254::{Fq, Fq2 as ArkFq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::{BigInteger, Field, PrimeField};
use revm_precompile::{Crypto, DefaultCrypto, PrecompileHalt};

fn fq_bytes(x: Fq) -> [u8; 32] {
    x.into_bigint().to_bytes_be().try_into().unwrap()
}

fn g1_bytes(p: G1Affine) -> [u8; 64] {
    let mut out = [0u8; 64];
    if !p.is_zero() {
        out[..32].copy_from_slice(&fq_bytes(p.x));
        out[32..].copy_from_slice(&fq_bytes(p.y));
    }
    out
}

fn g2_bytes(p: G2Affine) -> [u8; 128] {
    let mut out = [0u8; 128];
    if !p.is_zero() {
        for (chunk, value) in out
            .chunks_exact_mut(32)
            .zip([p.x.c1, p.x.c0, p.y.c1, p.y.c0])
        {
            chunk.copy_from_slice(&fq_bytes(value));
        }
    }
    out
}

fn compare(cache: &mut Cache, pairs: &[(&[u8], &[u8])]) -> Result<bool, PrecompileHalt> {
    let ours = cache.check(pairs);
    let reference = DefaultCrypto.bn254_pairing_check(pairs);
    assert_eq!(ours, reference);
    ours
}

#[test]
fn static_generator_table_matches_runtime_preparation() {
    let gen_bytes = g2_bytes(G2Affine::generator());
    let neg_gen_bytes = g2_bytes(-G2Affine::generator());
    assert_eq!(&gen_bytes[..64], &pairing_generator::X_BYTES);
    assert_eq!(&gen_bytes[64..], &pairing_generator::Y_BYTES);
    assert_eq!(&neg_gen_bytes[64..], &pairing_generator::NEG_Y_BYTES);

    let g2 = read_g2(&gen_bytes).unwrap().unwrap();
    let runtime = prepare_g2(g2);
    assert_eq!(runtime.as_slice(), &pairing_generator::COEFFS);
}

#[test]
fn matches_arkworks_across_reuse_negation_eviction_and_large_batches() {
    let mut cache = Cache::default();
    assert!(compare(&mut cache, &[]).unwrap());
    assert!(check(&[]).unwrap());

    let g1_gen = G1Affine::generator();
    let g2_gen = G2Affine::generator();
    let p_gen = g1_bytes(g1_gen);
    let neg_p_gen = g1_bytes(-g1_gen);
    let q_gen = g2_bytes(g2_gen);
    let neg_q_gen = g2_bytes(-g2_gen);

    // Positive and negative generator hits stay out of the dynamic cache.
    assert!(compare(&mut cache, &[(&p_gen, &q_gen), (&p_gen, &neg_q_gen)]).unwrap());
    assert!(compare(&mut cache, &[(&p_gen, &q_gen), (&neg_p_gen, &q_gen)]).unwrap());
    assert!(!compare(&mut cache, &[(&p_gen, &neg_q_gen)]).unwrap());
    assert!(cache.entries.is_empty());

    // Fill, negate-hit, and evict past CACHE_CAPACITY.
    for i in 2..=(CACHE_CAPACITY as u64 + 10) {
        let a = g1_gen.mul_bigint([i]).into_affine();
        let b = g2_gen.mul_bigint([i]).into_affine();
        let (a_b, neg_a_b, b_b, neg_b_b) = (g1_bytes(a), g1_bytes(-a), g2_bytes(b), g2_bytes(-b));
        assert!(!compare(&mut cache, &[(&a_b, &b_b)]).unwrap());
        assert!(compare(&mut cache, &[(&a_b, &b_b), (&neg_a_b, &b_b)]).unwrap());
        assert!(compare(&mut cache, &[(&a_b, &b_b), (&a_b, &neg_b_b)]).unwrap());
        assert!(cache.entries.len() <= CACHE_CAPACITY);
    }

    // Single call with more distinct non-generator G2 points than CACHE_CAPACITY
    // exercises both unchunked >4 pairs and pinned-slot overflow into `extra`.
    let n = CACHE_CAPACITY + 3;
    let mut g1s = Vec::with_capacity(n + 1);
    let mut g2s = Vec::with_capacity(n + 1);
    let mut total = Fr::from(0u64);
    for i in 1..=(n as u64) {
        let u = Fr::from(i * 3 + 1);
        let v = Fr::from(i * 5 + 2);
        total += u * v;
        g1s.push(g1_bytes((G1Projective::generator() * u).into_affine()));
        g2s.push(g2_bytes((G2Projective::generator() * v).into_affine()));
    }
    g1s.push(g1_bytes(
        (G1Projective::generator() * (-total)).into_affine(),
    ));
    g2s.push(q_gen);
    let pairs: Vec<(&[u8], &[u8])> = g1s
        .iter()
        .zip(g2s.iter())
        .map(|(a, b)| (a.as_slice(), b.as_slice()))
        .collect();
    assert!(compare(&mut cache, &pairs).unwrap());

    // Perturb one G1 point: product must no longer be 1.
    g1s[0] = g1_bytes((G1Projective::generator() * Fr::from(999u64)).into_affine());
    let bad_pairs: Vec<(&[u8], &[u8])> = g1s
        .iter()
        .zip(g2s.iter())
        .map(|(a, b)| (a.as_slice(), b.as_slice()))
        .collect();
    assert!(!compare(&mut cache, &bad_pairs).unwrap());
}

#[test]
fn infinity_and_invalid_points_match_revm_errors() {
    let mut cache = Cache::default();
    let p_gen = g1_bytes(G1Affine::generator());
    let q_gen = g2_bytes(G2Affine::generator());
    let q_two = g2_bytes(G2Affine::generator().mul_bigint([2u64]).into_affine());
    let zero1 = [0u8; 64];
    let zero2 = [0u8; 128];

    assert!(compare(&mut cache, &[(&p_gen, &zero2)]).unwrap());
    assert!(compare(&mut cache, &[(&zero1, &zero2)]).unwrap());
    assert!(compare(&mut cache, &[(&zero1, &q_gen)]).unwrap());
    assert!(compare(&mut cache, &[(&zero1, &q_two)]).unwrap());
    assert!(cache.entries.is_empty());

    // Invalid G2 with G1 at infinity must still be rejected.
    let mut bad_g2 = q_two;
    bad_g2[127] ^= 1;
    assert_eq!(
        compare(&mut cache, &[(&zero1, &bad_g2)]),
        Err(PrecompileHalt::Bn254AffineGFailedToCreate)
    );
    bad_g2[..32].fill(0xff);
    assert_eq!(
        compare(&mut cache, &[(&zero1, &bad_g2)]),
        Err(PrecompileHalt::Bn254FieldPointNotAMember)
    );

    // G1 is checked before G2.
    let mut off_g1 = p_gen;
    off_g1[63] ^= 1;
    assert_eq!(
        compare(&mut cache, &[(&off_g1, &bad_g2)]),
        Err(PrecompileHalt::Bn254AffineGFailedToCreate)
    );
    let mut high_g1 = p_gen;
    high_g1[..32].fill(0xff);
    assert_eq!(
        compare(&mut cache, &[(&high_g1, &zero2)]),
        Err(PrecompileHalt::Bn254FieldPointNotAMember)
    );
}

#[test]
fn rejects_on_curve_g2_points_outside_prime_subgroup() {
    let mut cache = Cache::default();
    let p_gen = g1_bytes(G1Affine::generator());
    let zero1 = [0u8; 64];
    let mut checked = 0;
    for i in 1..200u64 {
        let x = ArkFq2::new(Fq::from(i), Fq::from(i + 1));
        let Some(y) = (x.square() * x
            + <ark_bn254::g2::Config as ark_ec::short_weierstrass::SWCurveConfig>::COEFF_B)
            .sqrt()
        else {
            continue;
        };
        let point = G2Affine::new_unchecked(x, y);
        if point.is_in_correct_subgroup_assuming_on_curve() {
            continue;
        }
        let encoded = g2_bytes(point);
        assert_eq!(
            compare(&mut cache, &[(&p_gen, &encoded)]),
            Err(PrecompileHalt::Bn254AffineGFailedToCreate)
        );
        assert_eq!(
            compare(&mut cache, &[(&zero1, &encoded)]),
            Err(PrecompileHalt::Bn254AffineGFailedToCreate)
        );
        assert!(cache.entries.is_empty());
        checked += 1;
        if checked >= 16 {
            break;
        }
    }
    assert_eq!(checked, 16);
}
