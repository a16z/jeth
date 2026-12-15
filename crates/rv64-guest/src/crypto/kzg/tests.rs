use super::verify;
use crate::crypto::GuestCrypto;
use alloy_primitives::hex;
use ark_bls12_381::{Fr, G1Affine, G1Projective};
use ark_ec::{AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::{BigInteger, PrimeField};
use ark_serialize::{CanonicalDeserialize, CanonicalSerialize};
use revm_precompile::Crypto;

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
