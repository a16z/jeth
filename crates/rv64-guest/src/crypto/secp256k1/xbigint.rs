//! The Xbigint backend: `MULMOD` and `INVMOD` modulo the secp256k1 field prime
//! and group order. It rejects every input the software backend rejects, and
//! it never inverts zero.

#[cfg(test)]
use secp256k1_xbigint::recover_sec1;
use secp256k1_xbigint::{verify_sec1, Native};

/// Reference unbatched recovery used only as a differential oracle in host tests.
#[cfg(test)]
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
