use super::{hash_key, GuestCrypto};
use alloy_consensus::crypto::CryptoProvider;
use alloy_primitives::Address;
use k256::{ecdsa::SigningKey, elliptic_curve::PrimeField};
use revm_precompile::Crypto;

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
fn provider_recovers_and_verifies_signatures() {
    let signer = SigningKey::from_slice(&scalar(31)).unwrap();
    let public = signer.verifying_key().to_encoded_point(false);
    let public: &[u8; 65] = public.as_bytes().try_into().unwrap();
    let msg = [0xff; 32];
    let (signature, id) = signer.sign_prehash_recoverable(&msg).unwrap();
    let id = id.to_byte();
    let (r, s) = signature.split_scalars();
    let low: [u8; 64] = signature.to_bytes().into();
    let high = compact(r.to_repr().into(), (-*s).to_bytes().into());
    let address = Address::from_word(hash_key(public));
    let mut expected_evm = [0; 32];
    expected_evm[12..].copy_from_slice(address.as_slice());
    let mut alloy_signature = [0; 65];
    for (signature, parity) in [(low, id), (high, id ^ 1)] {
        assert_eq!(
            GuestCrypto
                .secp256k1_ecrecover(&signature, parity, &msg)
                .unwrap(),
            expected_evm
        );
        alloy_signature[..64].copy_from_slice(&signature);
        alloy_signature[64] = parity;
        assert_eq!(
            GuestCrypto
                .recover_signer_unchecked(&alloy_signature, &msg)
                .unwrap(),
            address
        );
        assert_eq!(
            GuestCrypto
                .verify_and_compute_signer_unchecked(public, &signature, &msg)
                .unwrap(),
            address
        );
        assert!(GuestCrypto
            .verify_and_compute_signer_unchecked(public, &signature, &[24; 32])
            .is_err());
        let mut hybrid = *public;
        hybrid[0] = 6 + (public[64] & 1);
        assert!(GuestCrypto
            .verify_and_compute_signer_unchecked(&hybrid, &signature, &msg)
            .is_err());
    }
}

#[test]
#[cfg(feature = "xbigint")]
fn p256_dispatch_matches_stock() {
    use alloy_primitives::hex;
    use revm_precompile::secp256r1::{p256_verify, p256_verify_osaka};
    const CHILD: &str = "JETH_P256_DISPATCH_CHILD";
    // REVM freezes its provider on first use. The child installs GuestCrypto
    // before any dispatch; the parent retains the stock provider.
    let mut inputs: Vec<Vec<u8>> = include_str!("p256/revm-vectors.txt")
        .lines()
        .filter(|row| !row.starts_with('#'))
        .map(|row| hex::decode(row.split_ascii_whitespace().nth(2).unwrap()).unwrap())
        .collect();
    inputs.extend((0..=192).map(|length| vec![0; length]));
    let child = std::env::var_os(CHILD).is_some();
    if child {
        assert!(revm_precompile::install_crypto(GuestCrypto));
    }
    let results: Vec<_> = inputs
        .iter()
        .flat_map(|input| {
            [0, 3449, 3450, 6899, 6900, u64::MAX]
                .map(|gas| (p256_verify(input, gas), p256_verify_osaka(input, gas)))
        })
        .collect();
    let receipt = format!("P256_DISPATCH_RESULTS: {results:?}");
    if child {
        println!("{receipt}");
    } else {
        let output = std::process::Command::new(std::env::current_exe().unwrap())
            .args([
                "--exact",
                "crypto::tests::p256_dispatch_matches_stock",
                "--nocapture",
            ])
            .env(CHILD, "1")
            .output()
            .unwrap();
        assert!(
            output.status.success(),
            "{}",
            String::from_utf8_lossy(&output.stderr)
        );
        let stdout = String::from_utf8(output.stdout).unwrap();
        let actual = stdout
            .lines()
            .find(|line| line.starts_with("P256_DISPATCH_RESULTS: "))
            .unwrap();
        assert_eq!(receipt, actual);
    }
}
