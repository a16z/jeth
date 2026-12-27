use super::*;
use std::time::{SystemTime, UNIX_EPOCH};

const SAMPLE_FIXTURE: &str = concat!(
    env!("CARGO_MANIFEST_DIR"),
    "/src/eest/sample_storage_cold_1m.json"
);

fn temp_out_dir(label: &str) -> PathBuf {
    let nanos = SystemTime::now()
        .duration_since(UNIX_EPOCH)
        .unwrap()
        .as_nanos();
    let dir = std::env::temp_dir().join(format!(
        "jeth-eest-test-{label}-{}-{nanos}",
        std::process::id()
    ));
    std::fs::create_dir_all(&dir).unwrap();
    dir
}

#[test]
fn converts_multiblock_eest_fixture_and_reproduces_post_state_root() {
    let out = temp_out_dir("multiblock");
    let input_path = run(
        SAMPLE_FIXTURE,
        None,
        None,
        out.to_str().unwrap(),
        crate::library::DEFAULT_MANIFEST,
    )
    .unwrap();

    for name in ["block.rlp", "witness.json", "meta.json", "input.bin"] {
        assert!(out.join(name).is_file(), "missing {name}");
    }

    let bytes = std::fs::read(&input_path).unwrap();
    let decoded = crate::trace::decode_input(&bytes).unwrap();
    let meta: Value =
        serde_json::from_slice(&std::fs::read(out.join("meta.json")).unwrap()).unwrap();
    let expected_post_root: B256 = meta["eest"]["post_state_root"]
        .as_str()
        .unwrap()
        .parse()
        .unwrap();
    assert_eq!(decoded.block.header.number, 2);
    assert_eq!(decoded.block.header.state_root, expected_post_root);

    let validated = validate_osaka(
        decoded.block.clone(),
        decoded.signers.clone(),
        decoded.witness.clone(),
    )
    .unwrap();
    assert_eq!(validated.gas_used, decoded.block.header.gas_used);

    assert!(jeth_core::validate_mainnet(decoded.clone()).is_err());

    let mut bad_block = decoded.block;
    bad_block.header.state_root.0[0] ^= 1;
    assert!(validate_osaka(bad_block, decoded.signers, decoded.witness).is_err());

    crate::repack::run(out.to_str().unwrap(), crate::library::DEFAULT_MANIFEST).unwrap();
    let repacked = crate::trace::decode_input(&std::fs::read(&input_path).unwrap()).unwrap();
    validate_osaka(repacked.block, repacked.signers, repacked.witness).unwrap();

    let _ = std::fs::remove_dir_all(&out);
}

#[test]
fn converts_single_block_from_genesis_prestate() {
    let out = temp_out_dir("block0");
    let input_path = run(
        SAMPLE_FIXTURE,
        None,
        Some(0),
        out.to_str().unwrap(),
        crate::library::DEFAULT_MANIFEST,
    )
    .unwrap();

    let decoded = crate::trace::decode_input(&std::fs::read(&input_path).unwrap()).unwrap();
    assert_eq!(decoded.block.header.number, 1);
    assert_eq!(decoded.witness.headers.len(), 1);
    validate_osaka(decoded.block, decoded.signers, decoded.witness).unwrap();

    let _ = std::fs::remove_dir_all(&out);
}
