use super::*;
use alloy_primitives::hex;
use p256::ecdsa::{signature::hazmat::PrehashSigner, Signature, SigningKey};
use revm_precompile::secp256r1::verify_impl as stock_verify;

fn encode(msg: U256, r: U256, s: U256, x: U256, y: U256) -> [u8; 160] {
    let mut bytes = [0; 160];
    for (word, value) in bytes
        .as_chunks_mut::<32>()
        .0
        .iter_mut()
        .zip([msg, r, s, x, y])
    {
        *word = value.to_be_bytes::<32>();
    }
    bytes
}

fn encoded_integer(hex: &str) -> U256 {
    U256::from_be_bytes(<[u8; 32]>::try_from(hex::decode(hex).unwrap()).unwrap())
}

#[track_caller]
fn assert_same(input: &[u8], expected: bool) {
    let stock = stock_verify(input);
    let accelerated = <&[u8; 160]>::try_from(input).is_ok_and(|input| {
        let (msg, rest) = input.split_at(32);
        let (sig, pk) = rest.split_at(64);
        verify_signature(
            msg.try_into().unwrap(),
            sig.try_into().unwrap(),
            pk.try_into().unwrap(),
        )
    });
    assert_eq!(stock, expected, "stock input {}", hex::encode(input));
    assert_eq!(accelerated, stock, "input {}", hex::encode(input));
}

#[test]
fn pinned_revm_vectors() {
    for row in include_str!("revm-vectors.txt")
        .lines()
        .filter(|row| !row.starts_with('#'))
    {
        let mut parts = row.split_ascii_whitespace();
        let name = parts.next().unwrap();
        let expected = parts.next().unwrap().parse::<bool>().unwrap();
        let input = hex::decode(parts.next().unwrap()).unwrap();
        assert_eq!(stock_verify(&input), expected, "REVM vector {name}");
        assert_same(&input, expected);
    }
}

#[test]
fn coordinate_and_scalar_boundaries() {
    // The point (5, y) is on the curve. With z = 0 and r = s = 5, the
    // verification point is the public key itself, since u1 = 0 and u2 = 1.
    let five = U256::from(5);
    let y = encoded_integer("459243b9aa581806fe913bce99817ade11ca503c64d9a3c533415c083248fbcc");
    let input = encode(U256::ZERO, five, five, five, y);
    assert_same(&input, true);
    assert_same(&encode(U256::ZERO, five, N - five, five, y), true);

    // r and s must be canonical and nonzero, even if their residues would verify.
    for offset in [32, 64] {
        for value in [U256::ZERO, N, N + five, U256::MAX] {
            let mut invalid = input;
            invalid[offset..offset + 32].copy_from_slice(&value.to_be_bytes::<32>());
            assert_same(&invalid, false);
        }
    }
    // A public key that would verify after reducing x must still be rejected.
    assert_same(&encode(U256::ZERO, five, five, P + five, y), false);
    assert_same(&encode(U256::ZERO, five, five, five, P), false);
    assert_same(
        &encode(U256::ZERO, five, five, U256::ZERO, U256::ZERO),
        false,
    );
    assert_same(&encode(U256::ZERO, five, five, five, y + U256::ONE), false);

    // For this on-curve key, the verification point has x = n + 3.
    let three = U256::from(3);
    let y = encoded_integer("484f0c0fda434ef0a808458914f328715d7a545e198ac7eee31dffe861b5d23f");
    assert_same(&encode(U256::ZERO, three, three, N + three, y), true);

    // Both inputs to the linear combination can be nonzero and still cancel.
    let Affine { x: gx, y: gy } = Affine::GENERATOR;
    let two = U256::from(2);
    let (gx, gy) = (gx.0, gy.0);
    assert_same(&encode(N - two, two, U256::ONE, gx, gy), false);
    assert_same(&encode(two, two, U256::ONE, gx, P - gy), false);

    // These valid signatures exercise Q = G and Q = -G, including G + Q = infinity.
    let r = gx;
    assert_same(&encode(U256::ONE, r, r + U256::ONE, gx, gy), true);
    assert_same(&encode(U256::ONE, r, N + U256::ONE - r, gx, P - gy), true);
    assert_same(&encode(N, r, r, gx, gy), true);
    assert_same(&encode(N + U256::ONE, r, r + U256::ONE, gx, gy), true);
}

fn random_word(state: &mut u64) -> [u8; 32] {
    let mut word = [0; 32];
    for chunk in word.as_chunks_mut::<8>().0 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *chunk = state.to_be_bytes();
    }
    word
}

#[test]
fn random_signatures_match_stock() {
    let mut state = 0xa076_1d64_78bd_642f;
    for _ in 0..512 {
        let signing_key = loop {
            if let Ok(key) = SigningKey::from_slice(&random_word(&mut state)) {
                break key;
            }
        };
        let msg = random_word(&mut state);
        let signature: Signature = signing_key.sign_prehash(&msg).unwrap();
        let key = signing_key.verifying_key().to_encoded_point(false);
        let mut input = [0; 160];
        input[..32].copy_from_slice(&msg);
        input[32..96].copy_from_slice(&signature.to_bytes());
        input[96..].copy_from_slice(&key.as_bytes()[1..]);
        assert_same(&input, true);

        let s = U256::from_be_bytes(<[u8; 32]>::try_from(&input[64..96]).unwrap());
        input[64..96].copy_from_slice(&(N - s).to_be_bytes::<32>());
        assert_same(&input, true);

        input[..32].copy_from_slice(&random_word(&mut state));
        assert_same(&input, false);
        input[..32].copy_from_slice(&msg);
        input[32..64].copy_from_slice(&random_word(&mut state));
        input[64..96].copy_from_slice(&random_word(&mut state));
        assert_same(&input, false);

        input[32..96].copy_from_slice(&signature.to_bytes());
        input[96..128].copy_from_slice(&random_word(&mut state));
        assert_same(&input, false);
    }
}
