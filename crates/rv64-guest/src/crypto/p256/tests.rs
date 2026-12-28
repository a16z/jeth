use super::{
    sub_1_in_place, sub_p, verify_signature, wnaf_sparse, G_MAX_TERMS, G_ODD, N as N_WORDS,
    P as P_WORDS, Q_MAX_TERMS, U256 as Words, W_G, W_Q,
};
use alloy_primitives::{hex, U256};
use core::mem::MaybeUninit;
use p256::ecdsa::{signature::hazmat::PrehashSigner, Signature, SigningKey};
use revm_precompile::{secp256r1::verify_impl as stock_verify, Crypto, DefaultCrypto};

const P: U256 = U256::from_limbs(P_WORDS.0);
const N: U256 = U256::from_limbs(N_WORDS.0);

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
    // Non-canonical key coordinates must reject even when curve check and R.x mod n would match.
    assert_same(&encode(U256::ZERO, five, five, P + five, y), false);
    let x_plus_p = P + five;
    let r_unreduced = x_plus_p - N;
    assert_same(
        &encode(U256::ZERO, r_unreduced, r_unreduced, x_plus_p, y),
        false,
    );
    let small_y_x =
        encoded_integer("bcbb2914c79f045eaa6ecbbc612816b3be5d2d6796707d8125e9f851c18af015");
    let small_y =
        encoded_integer("000000001352bb4a0fa2ea4cceb9ab63dd684ade5a1127bcf300a698a7193bc2");
    assert_same(
        &encode(U256::ZERO, small_y_x, small_y_x, small_y_x, small_y),
        true,
    );
    assert_same(
        &encode(U256::ZERO, small_y_x, small_y_x, small_y_x, P + small_y),
        false,
    );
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
    let (gx, gy) = (
        U256::from_limbs(G_ODD[0].x.0),
        U256::from_limbs(G_ODD[0].y.0),
    );
    let two = U256::from(2);
    assert_same(&encode(N - two, two, U256::ONE, gx, gy), false);
    assert_same(&encode(two, two, U256::ONE, gx, P - gy), false);
    // Both scalars are 1, so G + (-G) cancels while leaving stale acc.x == gx == r.
    assert_same(&encode(gx, gx, gx, gx, P - gy), false);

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

// keep: (a) RIP-7212 Wycheproof corpus (241 vectors) checked against vector verdicts and revm_precompile.
#[test]
fn wycheproof_vectors_match_verdicts() {
    let mut pk = [0u8; 64];
    let (mut seen, mut valid) = (0usize, 0usize);
    for line in include_str!("../../../../core/src/p256_wycheproof.txt").lines() {
        let fields: Vec<&str> = line.split_whitespace().collect();
        match fields[..] {
            ["key", key] => pk = hex::decode(key).unwrap().try_into().unwrap(),
            [tc, verdict, msg, sig, ..] if !tc.starts_with('#') => {
                let expected = verdict == "valid";
                let msg = if msg == "-" {
                    Vec::new()
                } else {
                    hex::decode(msg).unwrap()
                };
                let hash = DefaultCrypto.sha256(&msg);
                let sig: [u8; 64] = hex::decode(sig).unwrap().try_into().unwrap();
                let mut input = [0u8; 160];
                input[..32].copy_from_slice(&hash);
                input[32..96].copy_from_slice(&sig);
                input[96..].copy_from_slice(&pk);
                assert_same(&input, expected);
                seen += 1;
                valid += usize::from(expected);
            }
            _ => {}
        }
    }
    assert_eq!((seen, valid), (241, 173));
}

// keep: (c) precomputed G_ODD table verified against p256 crate and wNAF invariants over boundary/random scalars.
#[test]
fn wnaf_and_g_table_match_reference() {
    use alloy_primitives::U512;

    for (i, entry) in G_ODD.iter().enumerate() {
        let scalar = U256::from(2 * i + 1).to_be_bytes::<32>();
        let key = SigningKey::from_slice(&scalar).unwrap();
        let pt = key.verifying_key().to_encoded_point(false);
        let bytes = pt.as_bytes();
        assert_eq!(bytes[0], 0x04);
        assert_eq!(
            U256::from_limbs(entry.x.0).to_be_bytes::<32>(),
            bytes[1..33],
            "G_ODD[{i}].x mismatch"
        );
        assert_eq!(
            U256::from_limbs(entry.y.0).to_be_bytes::<32>(),
            bytes[33..65],
            "G_ODD[{i}].y mismatch"
        );
    }

    let check_wnaf = |k: U256| {
        let words = Words(*k.as_limbs());
        let mut g_buf = [MaybeUninit::uninit(); G_MAX_TERMS];
        let mut q_buf = [MaybeUninit::uninit(); Q_MAX_TERMS];
        let g_terms = wnaf_sparse::<W_G>(&words, &mut g_buf);
        let q_terms = wnaf_sparse::<W_Q>(&words, &mut q_buf);
        for (terms, w) in [(g_terms, W_G), (q_terms, W_Q)] {
            let bound = 1i32 << (w - 1);
            let mut last_bit: Option<usize> = None;
            let mut pos = U512::ZERO;
            let mut neg = U512::ZERO;
            for term in terms {
                let bit = usize::from(term.bit);
                let d = term.digit;
                assert_ne!(d, 0, "zero wNAF term at bit {bit} for k={k:#x}");
                assert_ne!(d & 1, 0, "even wNAF digit {d} at bit {bit} for k={k:#x}");
                assert!(
                    i32::from(d).abs() < bound,
                    "digit {d} out of range for W={w}"
                );
                if let Some(prev) = last_bit {
                    assert!(
                        bit >= prev + w,
                        "digits at {prev} and {bit} closer than W={w}"
                    );
                }
                last_bit = Some(bit);
                let val = U512::from(u64::from(d.unsigned_abs())) << bit;
                if d > 0 {
                    pos += val;
                } else {
                    neg += val;
                }
            }
            assert_eq!(
                pos - neg,
                U512::from(k),
                "wNAF(W={w}) mismatch for k={k:#x}"
            );
        }
    };

    let boundaries = [
        U256::ZERO,
        U256::ONE,
        U256::from(2),
        U256::from(3),
        U256::from(127),
        U256::from(128),
        U256::from(1u64 << 63),
        U256::ONE << 64,
        (U256::ONE << 64) - U256::ONE,
        U256::ONE << 128,
        U256::ONE << 192,
        U256::ONE << 255,
        N - U256::ONE,
        N,
        P,
        U256::MAX - U256::ONE,
        U256::MAX,
        U256::from_limbs([0x5555_5555_5555_5555; 4]),
        U256::from_limbs([0xaaaa_aaaa_aaaa_aaaa; 4]),
    ];
    for k in boundaries {
        check_wnaf(k);
    }
    let mut state = 0x243f_6a88_85a3_08d3;
    for _ in 0..256 {
        check_wnaf(U256::from_be_bytes(random_word(&mut state)));
    }
}

// keep: (c) field subtraction limb-borrow boundaries and affine ladder doubling/cancellation edges.
#[test]
fn field_sub_and_special_point_edges() {
    let values = [
        U256::ZERO,
        U256::ONE,
        U256::from(2),
        U256::from(u64::MAX),
        U256::ONE << 64,
        (U256::ONE << 64) + U256::ONE,
        (U256::ONE << 96) - U256::ONE,
        U256::ONE << 96,
        U256::ONE << 128,
        U256::ONE << 192,
        P - U256::from(2),
        P - U256::ONE,
    ];
    for &a in &values {
        let mut x = Words(*a.as_limbs());
        sub_1_in_place(&mut x);
        let expected_minus_1 = if a.is_zero() {
            P - U256::ONE
        } else {
            a - U256::ONE
        };
        assert_eq!(U256::from_limbs(x.0), expected_minus_1, "sub_1({a:#x})");
        for &b in &values {
            let diff = sub_p(&Words(*a.as_limbs()), &Words(*b.as_limbs()));
            let expected = if a >= b { a - b } else { a + (P - b) };
            assert_eq!(U256::from_limbs(diff.0), expected, "sub_p({a:#x}, {b:#x})");
        }
    }

    // Small multiples Q = ±kG exercise add_same_x (doubling and cancellation) inside the wNAF loop.
    for k in [2u64, 3, 7, 15, 63, 127] {
        let key = SigningKey::from_slice(&U256::from(k).to_be_bytes::<32>()).unwrap();
        let pt = key.verifying_key().to_encoded_point(false);
        let qx = U256::from_be_slice(&pt.as_bytes()[1..33]);
        let qy = U256::from_be_slice(&pt.as_bytes()[33..65]);
        // u1 = -k, u2 = 1 => u1*G + u2*(kG) = O (must reject).
        assert_same(
            &encode(N - U256::from(k), U256::ONE, U256::ONE, qx, qy),
            false,
        );
        // u1 = k, u2 = 1 => u1*G + u2*(kG) = 2kG (add_same_x doubling branch).
        let dbl = SigningKey::from_slice(&U256::from(2 * k).to_be_bytes::<32>()).unwrap();
        let dbl_x =
            U256::from_be_slice(&dbl.verifying_key().to_encoded_point(false).as_bytes()[1..33]);
        let r = if dbl_x < N { dbl_x } else { dbl_x - N };
        let z = U256::from(k).mul_mod(r, N);
        assert_same(&encode(z, r, r, qx, qy), true);
        // Negated key Q = -kG with u1 = k, u2 = 1 => O (must reject).
        assert_same(
            &encode(U256::from(k), U256::ONE, U256::ONE, qx, P - qy),
            false,
        );
    }
}
