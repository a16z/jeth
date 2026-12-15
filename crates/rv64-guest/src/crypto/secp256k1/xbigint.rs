//! The Xbigint backend: `MULMOD` and `INVMOD` modulo the secp256k1 field prime
//! and group order. It rejects every input the software backend rejects, and
//! it never inverts zero.

use secp256k1_xbigint::{recover_sec1, verify_sec1, Native};

/// The uncompressed key of a 64-byte `r ‖ s` signature over `msg`.
#[inline(always)]
pub(crate) fn recover(compact: &[u8; 64], msg: &[u8; 32], recid: u8) -> Option<[u8; 65]> {
    recover_sec1(&mut Native::default(), compact, msg, recid)
}

/// Whether `signature` verifies under the uncompressed `key`. High `s`
/// verifies as its normalized form does.
#[inline(always)]
pub(crate) fn verify(key: &[u8; 65], signature: &[u8; 64], msg: &[u8; 32]) -> bool {
    verify_sec1(&mut Native::default(), key, signature, msg)
}
