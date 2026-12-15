//! The software backend: libsecp256k1's variable-time routines, which suit
//! public Ethereum signatures and messages.

use k256::ecdsa::Signature;

mod vartime;

/// The uncompressed key of a 64-byte `r ‖ s` signature over `msg`.
#[inline(always)]
pub(crate) fn recover(compact: &[u8; 64], msg: &[u8; 32], mut recid: u8) -> Option<[u8; 65]> {
    let mut signature = Signature::from_slice(compact).ok()?;
    if let Some(normalized) = signature.normalize_s() {
        signature = normalized;
        recid ^= 1;
    }
    vartime::recover(&signature, msg, recid)
}

/// Whether `signature` verifies under the uncompressed `key`, with high `s`
/// accepted as its normalized form.
#[inline(always)]
pub(crate) fn verify(key: &[u8; 65], signature: &[u8; 64], msg: &[u8; 32]) -> bool {
    let Ok(sig) = Signature::from_slice(signature) else {
        return false;
    };
    let sig = sig.normalize_s().unwrap_or(sig);
    vartime::verify(key, msg, &sig)
}

#[cfg(test)]
mod tests {
    use super::*;
    use k256::{
        ecdsa::{RecoveryId, VerifyingKey},
        elliptic_curve::sec1::ToEncodedPoint,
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

    #[test]
    fn software_secp_keeps_recovery_edges() {
        let msg = scalar(1);
        for id in [2, 3] {
            // x = n + 2 admits two curve points, one for each recovery parity.
            let bytes = compact(scalar(2), scalar(1));
            let signature = Signature::from_slice(&bytes).unwrap();
            let expected = VerifyingKey::recover_from_prehash(
                &msg,
                &signature,
                RecoveryId::from_byte(id).unwrap(),
            )
            .unwrap()
            .to_encoded_point(false);
            assert_eq!(
                recover(&bytes, &msg, id).unwrap().as_slice(),
                expected.as_bytes()
            );
        }

        let generator = AffinePoint::GENERATOR.to_encoded_point(false);
        let x = generator.x().unwrap();
        // With R=G, s=z=1, the candidate key is the identity.
        assert!(recover(&compact((*x).into(), scalar(1)), &msg, 0).is_none());
        assert!(recover(&compact(scalar(0), scalar(1)), &msg, 0).is_none());
        assert!(recover(&compact(scalar(2), scalar(0)), &msg, 0).is_none());
        assert!(recover(&compact([0xff; 32], scalar(1)), &msg, 0).is_none());
        // x = n + 1 does not decompress.
        assert!(recover(&compact(scalar(1), scalar(1)), &msg, 2).is_none());
        // This canonical r would overflow when restoring x = r + n.
        assert!(recover(&compact([0x80; 32], scalar(1)), &msg, 2).is_none());
    }
}
