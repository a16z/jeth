use super::{software, xbigint};
use alloy_primitives::b256;
use k256::{
    ecdsa::SigningKey,
    elliptic_curve::{sec1::ToEncodedPoint, PrimeField},
    AffinePoint,
};

fn compact(r: [u8; 32], s: [u8; 32]) -> [u8; 64] {
    let mut bytes = [0; 64];
    bytes[..32].copy_from_slice(&r);
    bytes[32..].copy_from_slice(&s);
    bytes
}

fn scalar(value: u8) -> [u8; 32] {
    let mut result = [0; 32];
    result[31] = value;
    result
}

/// Both backends must agree on every input, including failures.
fn assert_same(signature: &[u8; 64], recid: u8, msg: &[u8; 32], key: &[u8; 65]) {
    assert_eq!(
        xbigint::recover(signature, msg, recid),
        software::recover(signature, msg, recid)
    );
    assert_eq!(
        xbigint::verify(key, signature, msg),
        software::verify(key, signature, msg)
    );
}

#[test]
fn xbigint_matches_libsecp256k1() {
    let mut cases = Vec::new();
    for (secret, msg) in [(31, [0xff; 32]), (1, [0; 32]), (2, scalar(1))] {
        let signer = SigningKey::from_slice(&scalar(secret)).unwrap();
        let public = signer.verifying_key().to_encoded_point(false);
        let public: [u8; 65] = public.as_bytes().try_into().unwrap();
        let (signature, id) = signer.sign_prehash_recoverable(&msg).unwrap();
        let (r, s) = signature.split_scalars();
        let low: [u8; 64] = signature.to_bytes().into();
        let high = compact(r.to_repr().into(), (-*s).to_bytes().into());
        for parity in 0..4 {
            cases.push((low, parity, msg, public));
            cases.push((high, parity, msg, public));
        }
        let mut hybrid = public;
        hybrid[0] = 6 + (public[64] & 1);
        cases.push((low, id.to_byte(), msg, hybrid));
        cases.push((low, id.to_byte(), [24; 32], public));
    }
    let msg = scalar(1);
    let generator = AffinePoint::GENERATOR.to_encoded_point(false);
    let generator: [u8; 65] = generator.as_bytes().try_into().unwrap();
    let gx: [u8; 32] = generator[1..33].try_into().unwrap();
    for (signature, recid) in [
        (compact(scalar(2), scalar(1)), 2), // x = n + 2, both parities
        (compact(scalar(2), scalar(1)), 3),
        (compact(gx, scalar(1)), 0), // R = G, s = z = 1: infinity
        (compact(scalar(0), scalar(1)), 0),
        (compact(scalar(2), scalar(0)), 0),
        (compact([0xff; 32], scalar(1)), 0),
        (compact(scalar(1), scalar(1)), 2), // x = n + 1 does not decompress
        (compact([0x80; 32], scalar(1)), 2), // r + n overflows
    ] {
        cases.push((signature, recid, msg, generator));
    }
    // Key G with r = 2, s = 1 and z = n - 2: u1·G + u2·G is the point at infinity.
    let z = b256!("fffffffffffffffffffffffffffffffebaaedce6af48a03bbfd25e8cd036413f").0;
    cases.push((compact(scalar(2), scalar(1)), 0, z, generator));
    for (signature, recid, msg, key) in &cases {
        assert_same(signature, *recid, msg, key);
    }
}

#[test]
fn xbigint_matches_libsecp256k1_on_random_signatures() {
    let mut state = 0x243f_6a88_85a3_08d3_u64;
    let mut word = || {
        // splitmix64.
        state = state.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = state;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    };
    let mut bytes = || -> [u8; 32] {
        core::array::from_fn::<_, 4, _>(|_| word().to_be_bytes())
            .concat()
            .try_into()
            .unwrap()
    };
    for _ in 0..64 {
        let Ok(signer) = SigningKey::from_slice(&bytes()) else {
            continue;
        };
        let public = signer.verifying_key().to_encoded_point(false);
        let public: [u8; 65] = public.as_bytes().try_into().unwrap();
        let msg = bytes();
        let (signature, id) = signer.sign_prehash_recoverable(&msg).unwrap();
        let low: [u8; 64] = signature.to_bytes().into();
        assert_same(&low, id.to_byte(), &msg, &public);
        assert_same(&low, id.to_byte() ^ 1, &msg, &public);
        assert_same(&low, id.to_byte(), &bytes(), &public);
    }
}
