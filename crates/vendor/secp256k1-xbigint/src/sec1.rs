//! The byte interface of Ethereum clients: 64-byte compact signatures `r ‖ s`,
//! 32-byte message hashes and 65-byte uncompressed SEC1 keys `0x04 ‖ x ‖ y`,
//! all big-endian.

use crate::{recover, verify, Backend, Signature, U256};

const UNCOMPRESSED: u8 = 0x04;

/// The `index`-th 32-byte word of `bytes`.
fn word<const LEN: usize>(bytes: &[u8; LEN], index: usize) -> U256 {
    U256::from_be_bytes(&core::array::from_fn(|i| bytes[32 * index + i]))
}

fn signature(compact: &[u8; 64], msg: &[u8; 32], v: u8) -> Signature {
    Signature {
        z: U256::from_be_bytes(msg),
        r: word(compact, 0),
        s: word(compact, 1),
        v: u64::from(v),
    }
}

/// The uncompressed key of [`recover`] for a compact signature, the message
/// hash and the recovery id `v ∈ [0, 3]`, or `None` where `recover` gives
/// none.
pub fn recover_sec1<B: Backend>(
    backend: &mut B,
    compact: &[u8; 64],
    msg: &[u8; 32],
    v: u8,
) -> Option<[u8; 65]> {
    let [x, y] = recover(backend, &signature(compact, msg, v))?;
    let mut key = [UNCOMPRESSED; 65];
    key[1..33].copy_from_slice(&x.to_be_bytes());
    key[33..].copy_from_slice(&y.to_be_bytes());
    Some(key)
}

/// [`verify`] for an uncompressed key. Rejects every other tag, including the
/// compressed `0x02`/`0x03` and the hybrid `0x06`/`0x07` encodings.
pub fn verify_sec1<B: Backend>(
    backend: &mut B,
    key: &[u8; 65],
    compact: &[u8; 64],
    msg: &[u8; 32],
) -> bool {
    if key[0] != UNCOMPRESSED {
        return false;
    }
    let point: [u8; 64] = core::array::from_fn(|i| key[1 + i]);
    verify(
        backend,
        &[word(&point, 0), word(&point, 1)],
        &signature(compact, msg, 0),
    )
}
