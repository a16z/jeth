// REVM 34.0.0 EIP-196/197 vectors, with differential wrappers.
// Upstream is dual MIT/Apache-2.0 licensed.
use revm_precompile::{bn254, EthPrecompileResult};

fn compare(f: impl Fn() -> EthPrecompileResult) -> EthPrecompileResult {
    let stock = f();
    let (modeled, _) = ark_ff::with_xbigint_bn254_model(f);
    assert_eq!(stock, modeled);
    modeled
}

fn run_add(input: &[u8], cost: u64, gas: u64) -> EthPrecompileResult {
    compare(|| bn254::run_add(input, cost, gas))
}
fn run_mul(input: &[u8], cost: u64, gas: u64) -> EthPrecompileResult {
    compare(|| bn254::run_mul(input, cost, gas))
}
fn run_pair(input: &[u8], per: u64, base: u64, gas: u64) -> EthPrecompileResult {
    compare(|| bn254::run_pair(input, per, base, gas))
}

#[cfg(test)]
mod tests {
    use alloy_primitives::hex;
    use revm_precompile::{
        bn254::{
            add::BYZANTIUM_ADD_GAS_COST,
            mul::BYZANTIUM_MUL_GAS_COST,
            pair::{BYZANTIUM_PAIR_BASE, BYZANTIUM_PAIR_PER_POINT},
        },
        PrecompileHalt,
    };

    use super::*;

    #[test]
    fn test_bn254_add() {
        let input = hex::decode(
            "\
             18b18acfb4c2c30276db5411368e7185b311dd124691610c5d3b74034e093dc9\
             063c909c4720840cb5134cb9f59fa749755796819658d32efc0d288198f37266\
             07c2b7f58a84bd6145f00c9c2bc0bb1a187f20ff2c92963a88019e7c6a014eed\
             06614e20c147e940f2d70da3f74c9a17df361706a4485c742bd6788478fa17d7",
        )
        .unwrap();
        let expected = hex::decode(
            "\
            2243525c5efd4b9c3d3c45ac0ca3fe4dd85e830a4ce6b65fa1eeaee202839703\
            301d1d33be6da8e509df21cc35964723180eed7532537db9ae5e7d48f195c915",
        )
        .unwrap();

        let outcome = run_add(&input, BYZANTIUM_ADD_GAS_COST, 500).unwrap();
        assert_eq!(outcome.bytes, expected);

        // Zero sum test
        let input = hex::decode(
            "\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();
        let expected = hex::decode(
            "\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();

        let outcome = run_add(&input, BYZANTIUM_ADD_GAS_COST, 500).unwrap();
        assert_eq!(outcome.bytes, expected);

        // Out of gas test
        let input = hex::decode(
            "\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();

        let res = run_add(&input, BYZANTIUM_ADD_GAS_COST, 499);

        assert!(matches!(res, Err(PrecompileHalt::OutOfGas)));

        // No input test
        let input = [0u8; 0];
        let expected = hex::decode(
            "\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();

        let outcome = run_add(&input, BYZANTIUM_ADD_GAS_COST, 500).unwrap();
        assert_eq!(outcome.bytes, expected);

        // Point not on curve fail
        let input = hex::decode(
            "\
            1111111111111111111111111111111111111111111111111111111111111111\
            1111111111111111111111111111111111111111111111111111111111111111\
            1111111111111111111111111111111111111111111111111111111111111111\
            1111111111111111111111111111111111111111111111111111111111111111",
        )
        .unwrap();

        let res = run_add(&input, BYZANTIUM_ADD_GAS_COST, 500);
        assert!(matches!(
            res,
            Err(ref f) if *f == PrecompileHalt::Bn254AffineGFailedToCreate
        ));
    }

    #[test]
    fn test_bn254_mul() {
        let input = hex::decode(
            "\
            2bd3e6d0f3b142924f5ca7b49ce5b9d54c4703d7ae5648e61d02268b1a0a9fb7\
            21611ce0a6af85915e2f1d70300909ce2e49dfad4a4619c8390cae66cefdb204\
            00000000000000000000000000000000000000000000000011138ce750fa15c2",
        )
        .unwrap();
        let expected = hex::decode(
            "\
            070a8d6a982153cae4be29d434e8faef8a47b274a053f5a4ee2a6c9c13c31e5c\
            031b8ce914eba3a9ffb989f9cdd5b0f01943074bf4f0f315690ec3cec6981afc",
        )
        .unwrap();

        let outcome = run_mul(&input, BYZANTIUM_MUL_GAS_COST, 40_000).unwrap();
        assert_eq!(outcome.bytes, expected);

        // Out of gas test
        let input = hex::decode(
            "\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000\
            0200000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();

        let res = run_mul(&input, BYZANTIUM_MUL_GAS_COST, 39_999);
        assert!(matches!(res, Err(PrecompileHalt::OutOfGas)));

        // Zero multiplication test
        let input = hex::decode(
            "\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000\
            0200000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();
        let expected = hex::decode(
            "\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();

        let outcome = run_mul(&input, BYZANTIUM_MUL_GAS_COST, 40_000).unwrap();
        assert_eq!(outcome.bytes, expected);

        // No input test
        let input = [0u8; 0];
        let expected = hex::decode(
            "\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();

        let outcome = run_mul(&input, BYZANTIUM_MUL_GAS_COST, 40_000).unwrap();
        assert_eq!(outcome.bytes, expected);

        // Point not on curve fail
        let input = hex::decode(
            "\
            1111111111111111111111111111111111111111111111111111111111111111\
            1111111111111111111111111111111111111111111111111111111111111111\
            0f00000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();

        let res = run_mul(&input, BYZANTIUM_MUL_GAS_COST, 40_000);
        assert!(matches!(
            res,
            Err(ref f) if *f == PrecompileHalt::Bn254AffineGFailedToCreate
        ));
    }

    #[test]
    fn test_bn254_pair() {
        let input = hex::decode(
            "\
            1c76476f4def4bb94541d57ebba1193381ffa7aa76ada664dd31c16024c43f59\
            3034dd2920f673e204fee2811c678745fc819b55d3e9d294e45c9b03a76aef41\
            209dd15ebff5d46c4bd888e51a93cf99a7329636c63514396b4a452003a35bf7\
            04bf11ca01483bfa8b34b43561848d28905960114c8ac04049af4b6315a41678\
            2bb8324af6cfc93537a2ad1a445cfd0ca2a71acd7ac41fadbf933c2a51be344d\
            120a2a4cf30c1bf9845f20c6fe39e07ea2cce61f0c9bb048165fe5e4de877550\
            111e129f1cf1097710d41c4ac70fcdfa5ba2023c6ff1cbeac322de49d1b6df7c\
            2032c61a830e3c17286de9462bf242fca2883585b93870a73853face6a6bf411\
            198e9393920d483a7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c2\
            1800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed\
            090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b\
            12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa",
        )
        .unwrap();
        let expected =
            hex::decode("0000000000000000000000000000000000000000000000000000000000000001")
                .unwrap();

        let outcome = run_pair(
            &input,
            BYZANTIUM_PAIR_PER_POINT,
            BYZANTIUM_PAIR_BASE,
            260_000,
        )
        .unwrap();
        assert_eq!(outcome.bytes, expected);

        // Out of gas test
        let input = hex::decode(
            "\
            1c76476f4def4bb94541d57ebba1193381ffa7aa76ada664dd31c16024c43f59\
            3034dd2920f673e204fee2811c678745fc819b55d3e9d294e45c9b03a76aef41\
            209dd15ebff5d46c4bd888e51a93cf99a7329636c63514396b4a452003a35bf7\
            04bf11ca01483bfa8b34b43561848d28905960114c8ac04049af4b6315a41678\
            2bb8324af6cfc93537a2ad1a445cfd0ca2a71acd7ac41fadbf933c2a51be344d\
            120a2a4cf30c1bf9845f20c6fe39e07ea2cce61f0c9bb048165fe5e4de877550\
            111e129f1cf1097710d41c4ac70fcdfa5ba2023c6ff1cbeac322de49d1b6df7c\
            2032c61a830e3c17286de9462bf242fca2883585b93870a73853face6a6bf411\
            198e9393920d483a7260bfb731fb5d25f1aa493335a9e71297e485b7aef312c2\
            1800deef121f1e76426a00665e5c4479674322d4f75edadd46debd5cd992f6ed\
            090689d0585ff075ec9e99ad690c3395bc4b313370b38ef355acdadcd122975b\
            12c85ea5db8c6deb4aab71808dcb408fe3d1e7690c43d37b4ce6cc0166fa7daa",
        )
        .unwrap();

        let res = run_pair(
            &input,
            BYZANTIUM_PAIR_PER_POINT,
            BYZANTIUM_PAIR_BASE,
            259_999,
        );
        assert!(matches!(res, Err(PrecompileHalt::OutOfGas)));

        // No input test
        let input = [0u8; 0];
        let expected =
            hex::decode("0000000000000000000000000000000000000000000000000000000000000001")
                .unwrap();

        let outcome = run_pair(
            &input,
            BYZANTIUM_PAIR_PER_POINT,
            BYZANTIUM_PAIR_BASE,
            260_000,
        )
        .unwrap();
        assert_eq!(outcome.bytes, expected);

        // Point not on curve fail
        let input = hex::decode(
            "\
            1111111111111111111111111111111111111111111111111111111111111111\
            1111111111111111111111111111111111111111111111111111111111111111\
            1111111111111111111111111111111111111111111111111111111111111111\
            1111111111111111111111111111111111111111111111111111111111111111\
            1111111111111111111111111111111111111111111111111111111111111111\
            1111111111111111111111111111111111111111111111111111111111111111",
        )
        .unwrap();

        let res = run_pair(
            &input,
            BYZANTIUM_PAIR_PER_POINT,
            BYZANTIUM_PAIR_BASE,
            260_000,
        );
        assert!(matches!(
            res,
            Err(ref f) if *f == PrecompileHalt::Bn254AffineGFailedToCreate
        ));

        // Invalid input length
        let input = hex::decode(
            "\
            1111111111111111111111111111111111111111111111111111111111111111\
            1111111111111111111111111111111111111111111111111111111111111111\
            111111111111111111111111111111\
        ",
        )
        .unwrap();

        let res = run_pair(
            &input,
            BYZANTIUM_PAIR_PER_POINT,
            BYZANTIUM_PAIR_BASE,
            260_000,
        );
        assert!(matches!(res, Err(PrecompileHalt::Bn254PairLength)));

        // Test with point at infinity - should return true (identity element)
        // G1 point at infinity (0,0) followed by a valid G2 point
        let input = hex::decode(
            "\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000\
            209dd15ebff5d46c4bd888e51a93cf99a7329636c63514396b4a452003a35bf7\
            04bf11ca01483bfa8b34b43561848d28905960114c8ac04049af4b6315a41678\
            2bb8324af6cfc93537a2ad1a445cfd0ca2a71acd7ac41fadbf933c2a51be344d\
            120a2a4cf30c1bf9845f20c6fe39e07ea2cce61f0c9bb048165fe5e4de877550",
        )
        .unwrap();
        let expected =
            hex::decode("0000000000000000000000000000000000000000000000000000000000000001")
                .unwrap();

        let outcome = run_pair(
            &input,
            BYZANTIUM_PAIR_PER_POINT,
            BYZANTIUM_PAIR_BASE,
            260_000,
        )
        .unwrap();
        assert_eq!(outcome.bytes, expected);

        // Test with G2 point at infinity - should also return true
        // Valid G1 point followed by G2 point at infinity (0,0,0,0)
        let input = hex::decode(
            "\
            1c76476f4def4bb94541d57ebba1193381ffa7aa76ada664dd31c16024c43f59\
            3034dd2920f673e204fee2811c678745fc819b55d3e9d294e45c9b03a76aef41\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000\
            0000000000000000000000000000000000000000000000000000000000000000",
        )
        .unwrap();

        let outcome = run_pair(
            &input,
            BYZANTIUM_PAIR_PER_POINT,
            BYZANTIUM_PAIR_BASE,
            260_000,
        )
        .unwrap();
        assert_eq!(outcome.bytes, expected);
    }
}

use ark_bn254::{Fq, Fq2, Fr, G1Affine, G1Projective, G2Affine, G2Projective};
use ark_ec::{AffineRepr, CurveGroup, PrimeGroup};
use ark_ff::{BigInteger, PrimeField};

fn field_bytes(x: Fq) -> [u8; 32] {
    x.into_bigint().to_bytes_be().try_into().unwrap()
}
fn g1_bytes(p: G1Affine) -> Vec<u8> {
    if p.is_zero() {
        vec![0; 64]
    } else {
        [field_bytes(p.x), field_bytes(p.y)].concat()
    }
}
fn g2_bytes(p: G2Affine) -> Vec<u8> {
    if p.is_zero() {
        vec![0; 128]
    } else {
        [
            field_bytes(p.x.c1),
            field_bytes(p.x.c0),
            field_bytes(p.y.c1),
            field_bytes(p.y.c0),
        ]
        .concat()
    }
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

#[test]
fn random_and_edge_bn254_calls() {
    let mut state = 0x610c_5d3b_7403_4e09;
    let generator = G1Projective::generator();
    for i in 0..2048 {
        let scalar = random_bytes(&mut state);
        let p = (generator * Fr::from_be_bytes_mod_order(&random_bytes(&mut state))).into_affine();
        let q = (generator * Fr::from_be_bytes_mod_order(&random_bytes(&mut state))).into_affine();
        let p = g1_bytes(p);
        run_add(&[p.clone(), g1_bytes(q)].concat(), 150, u64::MAX).unwrap();
        run_mul(&[p.clone(), scalar.to_vec()].concat(), 6000, u64::MAX).unwrap();
        // All-zero scalar, the scalar order, full-width input and infinity.
        if i < 32 {
            for edge in [
                [0; 32],
                Fr::MODULUS.to_bytes_be().try_into().unwrap(),
                [255; 32],
            ] {
                run_mul(&[p.clone(), edge.to_vec()].concat(), 6000, u64::MAX).unwrap();
            }
            run_add(&[p.clone(), vec![0; 64]].concat(), 150, u64::MAX).unwrap();
            run_mul(&[vec![0; 64], scalar.to_vec()].concat(), 6000, u64::MAX).unwrap();
        }
        let invalid = [random_bytes(&mut state), random_bytes(&mut state)].concat();
        let _ = run_add(&[p, invalid.clone()].concat(), 150, u64::MAX);
        let _ = run_mul(&[invalid, scalar.to_vec()].concat(), 6000, u64::MAX);
    }
    // Noncanonical coordinates must not be reduced into a curve point.
    for coordinate in [Fq::MODULUS.to_bytes_be(), vec![255; 32]] {
        for position in [0, 32] {
            let mut point = g1_bytes(G1Affine::generator());
            point[position..position + 32].copy_from_slice(&coordinate);
            assert!(run_add(&[point.clone(), vec![0; 64]].concat(), 150, u64::MAX).is_err());
            assert!(run_mul(&[point, vec![0; 32]].concat(), 6000, u64::MAX).is_err());
        }
    }
    for length in 0..=193 {
        let input = vec![0; length];
        let _ = run_add(&input, 150, u64::MAX);
        let _ = run_mul(&input, 6000, u64::MAX);
        let _ = run_pair(&input, 34000, 45000, u64::MAX);
    }
}

#[test]
fn pairing_towers_and_invalid_subgroups() {
    let mut state = 0xb34b_4356_1848_d289;
    for _ in 0..64 {
        let p = (G1Projective::generator()
            * Fr::from_be_bytes_mod_order(&random_bytes(&mut state)))
        .into_affine();
        let q = (G2Projective::generator()
            * Fr::from_be_bytes_mod_order(&random_bytes(&mut state)))
        .into_affine();
        let pair = [g1_bytes(p), g2_bytes(q)].concat();
        let positive = [pair.clone(), g1_bytes(-p), g2_bytes(q)].concat();
        assert_eq!(
            run_pair(&positive, 34000, 45000, u64::MAX).unwrap().bytes[31],
            1
        );
        assert_eq!(
            run_pair(&pair, 34000, 45000, u64::MAX).unwrap().bytes[31],
            0
        );
        for zero_pair in [
            [vec![0; 64], g2_bytes(q)].concat(),
            [g1_bytes(p), vec![0; 128]].concat(),
        ] {
            assert_eq!(
                run_pair(&zero_pair, 34000, 45000, u64::MAX).unwrap().bytes[31],
                1
            );
        }
        let mut invalid = pair;
        invalid[95] ^= 1;
        let _ = run_pair(&invalid, 34000, 45000, u64::MAX);
    }
    // Generate on-curve G2 points without clearing the cofactor.
    let mut rejected = 0;
    for _ in 0..256 {
        let x = Fq2::new(
            Fq::from_be_bytes_mod_order(&random_bytes(&mut state)),
            Fq::from_be_bytes_mod_order(&random_bytes(&mut state)),
        );
        if let Some(p) = G2Affine::get_point_from_x_unchecked(x, false) {
            if !p.is_in_correct_subgroup_assuming_on_curve() {
                assert!(run_pair(
                    &[g1_bytes(G1Affine::generator()), g2_bytes(p)].concat(),
                    34000,
                    45000,
                    u64::MAX
                )
                .is_err());
                rejected += 1;
            }
        }
    }
    assert!(rejected > 0);
    let (_, counts) = ark_ff::with_xbigint_bn254_model(|| {
        bn254::run_pair(
            &[
                g1_bytes(G1Affine::generator()),
                g2_bytes(G2Affine::generator()),
            ]
            .concat(),
            34000,
            45000,
            u64::MAX,
        )
        .unwrap()
    });
    assert!(counts.mulmod > 0 && counts.invmod > 0);
}
