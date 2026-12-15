use super::{add, mul, split, R};
use alloy_primitives::{I256, U256 as Wide, U512};
use ark_bn254::{Fq, Fr, G1Affine, G1Projective};
use ark_ec::{AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::{BigInteger, PrimeField};
use revm_precompile::{Crypto, PrecompileHalt};

/// REVM's default Arkworks backend.
#[derive(Debug)]
struct Stock;
impl Crypto for Stock {}

fn field_bytes(x: Fq) -> [u8; 32] {
    x.into_bigint().to_bytes_be().try_into().unwrap()
}

fn g1_bytes(p: G1Affine) -> [u8; 64] {
    let mut out = [0; 64];
    if !p.is_zero() {
        out[..32].copy_from_slice(&field_bytes(p.x));
        out[32..].copy_from_slice(&field_bytes(p.y));
    }
    out
}

fn random_bytes(state: &mut u64) -> [u8; 32] {
    let mut out = [0; 32];
    for chunk in out.as_chunks_mut::<8>().0 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *chunk = state.to_be_bytes();
    }
    out
}

fn random_point(state: &mut u64) -> G1Affine {
    (G1Projective::generator() * Fr::from_be_bytes_mod_order(&random_bytes(state))).into_affine()
}

fn same_add(p1: &[u8], p2: &[u8]) -> Result<[u8; 64], PrecompileHalt> {
    let ours = add(p1, p2);
    assert_eq!(ours, Stock.bn254_g1_add(p1, p2), "add {p1:02x?} {p2:02x?}");
    ours
}

fn same_mul(point: &[u8], scalar: &[u8]) -> Result<[u8; 64], PrecompileHalt> {
    let ours = mul(point, scalar);
    assert_eq!(
        ours,
        Stock.bn254_g1_mul(point, scalar),
        "mul {point:02x?} {scalar:02x?}"
    );
    ours
}

fn scalar(value: Wide) -> [u8; 32] {
    value.to_be_bytes()
}

#[test]
fn glv_halves_are_short_and_recombine() {
    let r = Wide::from_limbs(R.0);
    let lambda = Wide::from_str_radix(
        "30644e72e131a029048b6e193fd84104cc37a73fec2bc5e9b8ca0b2d36636f23",
        16,
    )
    .unwrap();
    let mut state = 0x9e37_79b9_7f4a_7c15;
    let mut scalars = vec![Wide::ZERO, Wide::from(1u8), r - Wide::from(1u8), lambda];
    for _ in 0..20_000 {
        scalars.push(Wide::from_be_bytes(random_bytes(&mut state)).reduce_mod(r));
    }
    // The rounding of `k·b2/r` and `k·(−b1)/r` flips at `k = (2j + 1)·r/(2b)`.
    let l = r.as_limbs();
    let wide_r = U512::from_limbs([l[0], l[1], l[2], l[3], 0, 0, 0, 0]);
    for b in [super::B2, super::MINUS_B1] {
        let b = U512::from(b);
        for j in 0..2000u64 {
            let k = (U512::from(2 * j + 1) * wide_r) / (b << 1usize);
            for k in [k, k + U512::from(1u8)] {
                if k < wide_r {
                    scalars.push(Wide::from_limbs(k.as_limbs()[..4].try_into().unwrap()));
                }
            }
        }
    }
    let bound = I256::ONE << 126;
    for k in scalars {
        let [k1, k2] = split(&super::U256(*k.as_limbs()));
        let (k1, k2) = (I256::try_from(k1).unwrap(), I256::try_from(k2).unwrap());
        assert!(k1.abs() < bound && k2.abs() < bound, "{k}: {k1} {k2}");
        let signed = |v: I256| {
            let m = v.unsigned_abs().reduce_mod(r);
            if v.is_negative() {
                (r - m).reduce_mod(r)
            } else {
                m
            }
        };
        let recombined = signed(k1).add_mod(signed(k2).mul_mod(lambda, r), r);
        assert_eq!(recombined, k, "split of {k}");
    }
}

#[test]
fn random_points_and_scalars_match_arkworks() {
    let mut state = 0x610c_5d3b_7403_4e09;
    let r = Wide::from_limbs(R.0);
    let edges = [
        Wide::ZERO,
        Wide::from(1u8),
        Wide::from(2u8),
        r - Wide::from(1u8),
        r,
        r + Wide::from(1u8),
        Wide::MAX,
        Wide::MAX - r,
    ];
    for i in 0..1024 {
        let p = g1_bytes(random_point(&mut state));
        let q = g1_bytes(random_point(&mut state));
        same_add(&p, &q).unwrap();
        same_add(&p, &p).unwrap();
        same_mul(&p, &random_bytes(&mut state)).unwrap();
        if i < 32 {
            let negated = {
                let point = G1Affine::new_unchecked(
                    Fq::from_be_bytes_mod_order(&p[..32]),
                    -Fq::from_be_bytes_mod_order(&p[32..]),
                );
                g1_bytes(point)
            };
            assert_eq!(same_add(&p, &negated).unwrap(), [0; 64]);
            same_add(&p, &[0; 64]).unwrap();
            same_add(&[0; 64], &p).unwrap();
            same_mul(&[0; 64], &random_bytes(&mut state)).unwrap();
            for edge in edges {
                same_mul(&p, &scalar(edge)).unwrap();
            }
        }
    }
    let generator = g1_bytes(G1Affine::generator());
    for k in 0..64u64 {
        same_mul(&generator, &scalar(Wide::from(k))).unwrap();
    }
    same_add(&[0; 64], &[0; 64]).unwrap();
}

#[test]
fn invalid_encodings_fail_like_arkworks() {
    let mut state = 0x2545_f491_4f6c_dd1d;
    let generator = g1_bytes(G1Affine::generator());
    let modulus: [u8; 32] = Fq::MODULUS.to_bytes_be().try_into().unwrap();
    let mut off_curve = generator;
    off_curve[63] ^= 1;
    let mut noncanonical = generator;
    noncanonical[..32].copy_from_slice(&modulus);
    let mut high_y = generator;
    high_y[32..].copy_from_slice(&[255; 32]);
    let mut zero_x = [0; 64];
    zero_x[63] = 2;
    let mut zero_y = generator;
    zero_y[32..].fill(0);
    for bad in [off_curve, noncanonical, high_y, zero_x, zero_y] {
        assert!(same_add(&bad, &generator).is_err());
        assert!(same_add(&generator, &bad).is_err());
        assert!(same_mul(&bad, &[1; 32]).is_err());
    }
    // The first point is checked in full before the second.
    assert_eq!(
        same_add(&off_curve, &noncanonical),
        Err(PrecompileHalt::Bn254AffineGFailedToCreate)
    );
    assert_eq!(
        same_add(&noncanonical, &off_curve),
        Err(PrecompileHalt::Bn254FieldPointNotAMember)
    );
    for _ in 0..4096 {
        let mut bad = [0; 64];
        bad[..32].copy_from_slice(&random_bytes(&mut state));
        bad[32..].copy_from_slice(&random_bytes(&mut state));
        // Clear the top bits half the time so that most coordinates are canonical.
        if state & 1 == 0 {
            bad[0] &= 0x1f;
            bad[32] &= 0x1f;
        }
        let _ = same_add(&bad, &generator);
        let _ = same_mul(&bad, &random_bytes(&mut state));
    }
}
