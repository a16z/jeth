use super::{check_pairing, fixed_points, read_g1, verify};
use crate::crypto::GuestCrypto;
use alloy_primitives::hex;
use ark_bls12_381::{Bls12_381, Fq, Fr, G1Affine, G1Projective, G2Affine};
use ark_ec::{pairing::Pairing, AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::{BigInt, BigInteger, Field, One, PrimeField};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use jeth_core::advice::{kzg_witnesses, KzgWitness};
use revm_precompile::{bls12_381_const::TRUSTED_SETUP_TAU_G2_BYTES, Crypto, PrecompileHalt};

/// REVM's default Arkworks backend.
#[derive(Debug)]
struct Stock;
impl Crypto for Stock {}

// REVM's valid point-evaluation vector.
const Z: [u8; 32] = hex!("73eda753299d7d483339d80809a1d80553bda402fffe5bfeffffffff00000000");
const Y: [u8; 32] = hex!("1522a4a7f34e1ea350ae07c29c96c7e79655aa926122e95fe69fcbd932ca49e9");
const COMMITMENT: [u8; 48] = hex!(
    "8f59a8d2a1a625a17f3fea0fe5eb8c896db3764f3185481bc22f91b4aaffcca25f26936857bc3a7c2539ea8ec3a952b7"
);
const PROOF: [u8; 48] = hex!(
    "a62ad71d14c5719385c0686f1871430475bf3a00f0aa3f7b8dd99a9abc2160744faf0070725e00b60ad9a026a15b1a8c"
);

/// Checks `verify` and the provider's forwarding call against REVM.
fn same(z: &[u8; 32], y: &[u8; 32], commitment: &[u8; 48], proof: &[u8; 48]) -> bool {
    let stock = Stock.verify_kzg_proof(z, y, commitment, proof);
    let context = format!("{z:02x?} {y:02x?} {commitment:02x?} {proof:02x?}");
    assert_eq!(verify(z, y, commitment, proof), stock, "{context}");
    assert_eq!(
        GuestCrypto.verify_kzg_proof(z, y, commitment, proof),
        stock,
        "{context}"
    );
    stock.is_ok()
}

fn compress(p: G1Affine) -> [u8; 48] {
    let mut out = [0; 48];
    p.serialize_compressed(&mut out[..]).unwrap();
    out
}

fn scalar_bytes(s: Fr) -> [u8; 32] {
    s.into_bigint().to_bytes_be().try_into().unwrap()
}

fn random_fr(state: &mut u64) -> Fr {
    let mut bytes = [0; 32];
    for chunk in bytes.as_chunks_mut::<8>().0 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *chunk = state.to_be_bytes();
    }
    Fr::from_be_bytes_mod_order(&bytes)
}

#[test]
fn valid_proofs_match_arkworks() {
    assert!(same(&Z, &Y, &COMMITMENT, &PROOF));
    let c = G1Affine::deserialize_compressed(&COMMITMENT[..]).unwrap();
    let pi = G1Affine::deserialize_compressed(&PROOF[..]).unwrap();
    let y = Fr::from_be_bytes_mod_order(&Y);
    let g = G1Projective::generator();
    let mut state = 0x1234_5678_9abc_def1;
    for _ in 0..8 {
        // `(a·C + b·G, a·π)` opens to `a·y + b` at the same `z`.
        let (a, b) = (random_fr(&mut state), random_fr(&mut state));
        let c2 = (c * a + g * b).into_affine();
        let pi2 = (pi * a).into_affine();
        let y2 = scalar_bytes(y * a + b);
        assert!(same(&Z, &y2, &compress(c2), &compress(pi2)));
        // A constant polynomial opens anywhere with the proof at infinity.
        let z = scalar_bytes(random_fr(&mut state));
        let constant = scalar_bytes(b);
        let infinity = compress(G1Affine::zero());
        assert!(same(
            &z,
            &constant,
            &compress((g * b).into_affine()),
            &infinity
        ));
        let wrong = scalar_bytes(y * a + b + Fr::from(1u8));
        assert!(!same(&Z, &wrong, &compress(c2), &compress(pi2)));
        let z_wrong = scalar_bytes(random_fr(&mut state));
        assert!(!same(&z_wrong, &y2, &compress(c2), &compress(pi2)));
    }
    // `C + [Z − z]π` opens to `y` at `z` with the same proof.
    let z_fixed = Fr::from_be_bytes_mod_order(&Z);
    for z in [[0; 32], scalar_bytes(Fr::from(1u8)), [0x35; 32]] {
        let shifted = (c + pi * (z_fixed - Fr::from_be_bytes_mod_order(&z))).into_affine();
        assert!(same(&z, &Y, &compress(shifted), &PROOF));
    }
}

#[test]
fn invalid_inputs_match_arkworks() {
    let modulus: [u8; 32] = Fr::MODULUS.to_bytes_be().try_into().unwrap();
    let mut above = modulus;
    above[31] += 1;
    for bad in [modulus, above, [0xff; 32]] {
        assert!(!same(&bad, &Y, &COMMITMENT, &PROOF));
        assert!(!same(&Z, &bad, &COMMITMENT, &PROOF));
    }
    // revm's invalid vector: infinity commitment and proof, y = r.
    let infinity: [u8; 48] = hex!(
        "c00000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000"
    );
    assert!(!same(&[0; 32], &modulus, &infinity, &infinity));
    assert!(same(&[0; 32], &[0; 32], &infinity, &infinity));
    for i in 0..48 {
        for flip in [0x01, 0x80, 0x40, 0x20] {
            let mut c = COMMITMENT;
            c[i] ^= flip;
            same(&Z, &Y, &c, &PROOF);
            let mut p = PROOF;
            p[i] ^= flip;
            same(&Z, &Y, &COMMITMENT, &p);
        }
    }
}

#[test]
fn prepared_g2_table_matches_ethereum_setup() {
    let tau = G2Affine::deserialize_compressed(&TRUSTED_SETUP_TAU_G2_BYTES[..]).unwrap();
    for (actual, point) in fixed_points()
        .into_iter()
        .zip([-G2Affine::generator(), tau])
    {
        let expected = <Bls12_381 as Pairing>::G2Prepared::from(point);
        assert_eq!(actual.ell_coeffs, expected.ell_coeffs);
        assert_eq!(actual.infinity, expected.infinity);
    }
}

#[test]
fn fast_subgroup_check_rejects_cofactor_points() {
    let mut checked = 0;
    for i in 1..200u64 {
        let x = Fq::from(i);
        let Some(y) = (x.square() * x + Fq::from(4u64)).sqrt() else {
            continue;
        };
        let point = G1Affine::new_unchecked(x, y);
        let encoded = compress(point);
        let expected = G1Affine::deserialize_compressed(&encoded[..]).ok();
        assert_eq!(read_g1(&encoded), expected);
        if expected.is_none() {
            checked += 1;
            if checked >= 16 {
                break;
            }
        }
    }
    assert_eq!(checked, 16);
}

fn valid_opening_witness() -> KzgWitness {
    let c = G1Affine::deserialize_compressed(&COMMITMENT[..]).unwrap();
    let p = G1Affine::deserialize_compressed(&PROOF[..]).unwrap();
    let z = Fr::from_be_bytes_mod_order(&Z);
    let y = Fr::from_be_bytes_mod_order(&Y);
    let lhs = (c.into_group() + p * z - G1Projective::generator() * y).into_affine();
    let f = Bls12_381::multi_miller_loop([lhs, p], fixed_points()).0;
    let witness = kzg_witnesses::witness_for_miller_output(&f);
    assert_eq!(witness.available, 1);
    witness
}

#[test]
fn valid_residue_witness_is_accepted_and_absent_falls_back() {
    let witness = valid_opening_witness();
    let wrong_y = scalar_bytes(Fr::from_be_bytes_mod_order(&Y) + Fr::from(1u8));
    kzg_witnesses::load(vec![witness, KzgWitness::absent(), KzgWitness::absent()]);

    assert_eq!(verify(&Z, &Y, &COMMITMENT, &PROOF), Ok(()));
    assert_eq!(verify(&Z, &Y, &COMMITMENT, &PROOF), Ok(()));
    assert_eq!(
        verify(&Z, &wrong_y, &COMMITMENT, &PROOF),
        Err(PrecompileHalt::BlobVerifyKzgProofFailed)
    );
    assert_eq!(kzg_witnesses::next(), None);
}

#[test]
#[should_panic(expected = "invalid pairing residue witness")]
fn corrupted_witness_limb_aborts() {
    let mut witness = valid_opening_witness();
    witness.limbs[0][0] ^= 1;
    kzg_witnesses::load(vec![witness]);
    let _ = verify(&Z, &Y, &COMMITMENT, &PROOF);
}

#[test]
#[should_panic(expected = "canonical pairing witness coefficient")]
fn non_canonical_witness_limb_aborts() {
    let mut witness = valid_opening_witness();
    let mut word = BigInt(witness.limbs[0]);
    word.add_with_carry(&Fq::MODULUS);
    witness.limbs[0] = word.0;
    kzg_witnesses::load(vec![witness]);
    let _ = verify(&Z, &Y, &COMMITMENT, &PROOF);
}

#[test]
#[should_panic(expected = "invalid pairing residue witness")]
fn witness_for_wrong_opening_aborts() {
    let witness = valid_opening_witness();
    let wrong_y = scalar_bytes(Fr::from_be_bytes_mod_order(&Y) + Fr::from(1u8));
    kzg_witnesses::load(vec![witness]);
    let _ = verify(&Z, &wrong_y, &COMMITMENT, &PROOF);
}

#[test]
#[should_panic(expected = "invalid pairing residue witness")]
fn zero_witness_aborts() {
    kzg_witnesses::load(vec![KzgWitness::root([[0; 6]; 12])]);
    let _ = verify(&Z, &Y, &COMMITMENT, &PROOF);
}

#[test]
#[should_panic(expected = "invalid pairing residue witness")]
fn non_subgroup_witness_aborts() {
    // `w = 2` is nonzero and canonical, but `2^(p^4 - p^2 + 1) != 1`.
    let mut limbs = [[0u64; 6]; 12];
    limbs[0][0] = 2;
    let _ = check_pairing(&ark_bls12_381::Fq12::one(), Some(KzgWitness::root(limbs)));
}

#[test]
#[should_panic(expected = "pairing witness flag")]
fn witness_flag_above_one_aborts() {
    let mut witness = valid_opening_witness();
    witness.available = 2;
    kzg_witnesses::load(vec![witness]);
    let _ = verify(&Z, &Y, &COMMITMENT, &PROOF);
}

fn kzg_precompile_input(
    z: &[u8; 32],
    y: &[u8; 32],
    commitment: &[u8; 48],
    proof: &[u8; 48],
) -> [u8; 192] {
    let vh = revm_precompile::kzg_point_evaluation::kzg_to_versioned_hash(commitment);
    let mut out = [0u8; 192];
    out[..32].copy_from_slice(vh.as_slice());
    out[32..64].copy_from_slice(z);
    out[64..96].copy_from_slice(y);
    out[96..144].copy_from_slice(commitment);
    out[144..192].copy_from_slice(proof);
    out
}

// keep: (x) verifies compile-time G1_GEN_BASE and G1_GEN_ENDO tables match runtime generator multiples
#[test]
fn precomputed_g1_generator_tables_match_runtime() {
    use ark_bls12_381::g1;
    use ark_ec::scalar_mul::glv::GLVConfig;

    let gen = G1Projective::generator();
    for i in 0..super::TABLE {
        let odd = (2 * i + 1) as u64;
        let expected = (gen * Fr::from(odd)).into_affine();
        assert_eq!(super::G1_GEN_BASE[i], expected);
        assert_eq!(
            super::G1_GEN_ENDO[i],
            g1::Config::endomorphism_affine(&expected)
        );
    }
}

// keep: (x) verifies hinted KZG verification matches host recorders in lockstep on valid, invalid, constant-poly, and sign-flipped inputs
#[test]
fn hinted_kzg_lockstep_and_sign_invariance() {
    use crate::crypto::bls12_381::hints::HintModeGuard;
    use jeth_core::advice::bls_hints;

    let _guard = HintModeGuard::enable();

    let raw_valid = kzg_precompile_input(&Z, &Y, &COMMITMENT, &PROOF);
    let mut bls = Vec::new();
    bls_hints::record_kzg_input(&raw_valid, u64::MAX, &mut bls);
    bls_hints::load(bls.clone());
    kzg_witnesses::load(vec![valid_opening_witness()]);
    assert_eq!(verify(&Z, &Y, &COMMITMENT, &PROOF), Ok(()));
    bls_hints::assert_exhausted();
    assert_eq!(kzg_witnesses::next(), None);

    let mut flipped = bls;
    let neg_y = -Fq::new_unchecked(BigInt(flipped[1..7].try_into().unwrap()));
    flipped[1..7].copy_from_slice(&neg_y.0 .0);
    bls_hints::load(flipped);
    kzg_witnesses::load(vec![valid_opening_witness()]);
    assert_eq!(verify(&Z, &Y, &COMMITMENT, &PROOF), Ok(()));
    bls_hints::assert_exhausted();
    assert_eq!(kzg_witnesses::next(), None);

    let wrong_y = scalar_bytes(Fr::from_be_bytes_mod_order(&Y) + Fr::from(1u8));
    let raw_invalid = kzg_precompile_input(&Z, &wrong_y, &COMMITMENT, &PROOF);
    let mut bls = Vec::new();
    bls_hints::record_kzg_input(&raw_invalid, u64::MAX, &mut bls);
    bls_hints::load(bls);
    kzg_witnesses::load(vec![KzgWitness::absent()]);
    assert_eq!(
        verify(&Z, &wrong_y, &COMMITMENT, &PROOF),
        Err(PrecompileHalt::BlobVerifyKzgProofFailed)
    );
    bls_hints::assert_exhausted();
    assert_eq!(kzg_witnesses::next(), None);

    let inf = compress(G1Affine::zero());
    let raw_zero = kzg_precompile_input(&[0u8; 32], &[0u8; 32], &inf, &inf);
    let mut bls = Vec::new();
    bls_hints::record_kzg_input(&raw_zero, u64::MAX, &mut bls);
    bls_hints::load(bls);
    kzg_witnesses::load(vec![kzg_witnesses::witness_for_miller_output(
        &ark_bls12_381::Fq12::one(),
    )]);
    assert_eq!(verify(&[0u8; 32], &[0u8; 32], &inf, &inf), Ok(()));
    bls_hints::assert_exhausted();
    assert_eq!(kzg_witnesses::next(), None);
}

// keep: (x) verifies hinted KZG mode has zero fallback on missing witness, wrong non-one claim, non-canonical limb, wrong sqrt flag, and EOF
#[test]
fn hinted_kzg_rejects_missing_and_malformed_hints() {
    use crate::crypto::bls12_381::hints::HintModeGuard;
    use jeth_core::advice::bls_hints;

    let _guard = HintModeGuard::enable();
    let raw_valid = kzg_precompile_input(&Z, &Y, &COMMITMENT, &PROOF);
    let mut good_bls = Vec::new();
    bls_hints::record_kzg_input(&raw_valid, u64::MAX, &mut good_bls);

    let assert_panics = |f: fn(&[u64])| {
        assert!(std::panic::catch_unwind(|| f(&good_bls)).is_err());
    };

    assert_panics(|bls| {
        bls_hints::load(bls.to_vec());
        kzg_witnesses::load(Vec::new());
        let _ = verify(&Z, &Y, &COMMITMENT, &PROOF);
    });

    assert_panics(|bls| {
        let mut bad = bls.to_vec();
        bad[0] ^= 1;
        bls_hints::load(bad);
        kzg_witnesses::load(vec![valid_opening_witness()]);
        let _ = verify(&Z, &Y, &COMMITMENT, &PROOF);
    });

    assert_panics(|bls| {
        let mut bad = bls.to_vec();
        bad[1..7].copy_from_slice(&Fq::MODULUS.0);
        bls_hints::load(bad);
        kzg_witnesses::load(vec![valid_opening_witness()]);
        let _ = verify(&Z, &Y, &COMMITMENT, &PROOF);
    });

    assert_panics(|bls| {
        let mut bad = bls.to_vec();
        bad.pop();
        bls_hints::load(bad);
        kzg_witnesses::load(vec![valid_opening_witness()]);
        let _ = verify(&Z, &Y, &COMMITMENT, &PROOF);
    });

    let wrong_y = scalar_bytes(Fr::from_be_bytes_mod_order(&Y) + Fr::from(1u8));
    let raw_invalid = kzg_precompile_input(&Z, &wrong_y, &COMMITMENT, &PROOF);
    let mut bls_for_invalid = Vec::new();
    bls_hints::record_kzg_input(&raw_invalid, u64::MAX, &mut bls_for_invalid);
    let prefix_len = 2 * (7 + 13) + 7 * 12 + 12;
    assert_eq!(good_bls[..prefix_len].len(), 136);
    assert_eq!(
        bls_for_invalid.len(),
        prefix_len + 216,
        "unexpected non-one KZG suffix length"
    );
    let mut forged_non_one = good_bls[..prefix_len].to_vec();
    forged_non_one.extend_from_slice(&bls_for_invalid[prefix_len..]);
    assert!(std::panic::catch_unwind(|| {
        bls_hints::load(forged_non_one);
        kzg_witnesses::load(vec![KzgWitness::absent()]);
        let _ = verify(&Z, &Y, &COMMITMENT, &PROOF);
    })
    .is_err());
    kzg_witnesses::assert_exhausted();
}

// keep: (x) isolates malformed compressed-infinity G1 encodings in custom KZG read_g1 without consuming hints
#[test]
fn hinted_kzg_read_g1_rejects_malformed_infinity_encodings() {
    use crate::crypto::bls12_381::hints::HintModeGuard;
    use jeth_core::advice::bls_hints;

    let _guard = HintModeGuard::enable();
    let inf = compress(G1Affine::zero());
    bls_hints::load(Vec::new());
    kzg_witnesses::load(vec![kzg_witnesses::witness_for_miller_output(
        &ark_bls12_381::Fq12::one(),
    )]);
    assert_eq!(verify(&[0u8; 32], &[0u8; 32], &inf, &inf), Ok(()));
    bls_hints::assert_exhausted();
    kzg_witnesses::assert_exhausted();

    let mut inf_with_sign = [0u8; 48];
    inf_with_sign[0] = 0xe0;
    let mut inf_nonzero_payload = [0u8; 48];
    inf_nonzero_payload[0] = 0xc0;
    inf_nonzero_payload[47] = 0x01;
    let mut uncompressed_inf = [0u8; 48];
    uncompressed_inf[0] = 0x40;

    for bad in [inf_with_sign, inf_nonzero_payload, uncompressed_inf] {
        bls_hints::load(Vec::new());
        assert_eq!(super::read_g1(&bad), None);
        bls_hints::assert_exhausted();

        for (c, p) in [(bad, inf), (inf, bad)] {
            bls_hints::load(Vec::new());
            kzg_witnesses::load(Vec::new());
            assert_eq!(
                verify(&[0u8; 32], &[0u8; 32], &c, &p),
                Err(PrecompileHalt::BlobVerifyKzgProofFailed)
            );
            bls_hints::assert_exhausted();
            kzg_witnesses::assert_exhausted();
        }
    }
}
