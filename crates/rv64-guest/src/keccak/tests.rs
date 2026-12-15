use super::keccak256;
use alloy_primitives::keccak256 as reference;

#[test]
fn matches_sha3_at_every_length_and_alignment() {
    let message: Vec<u8> = (0..700u32).map(|i| (i * 167 + 13) as u8).collect();
    for len in (0..=420).chain([543, 544, 545, 679, 680]) {
        let expected = reference(&message[..len]);
        for src_at in 0..8 {
            let mut input = vec![0u8; src_at + len];
            input[src_at..].copy_from_slice(&message[..len]);
            for out_at in [0, 3] {
                let mut out = [0x5au8; 48];
                // SAFETY: the input range lies in `input`, the output in `out`.
                unsafe {
                    keccak256(
                        input.as_ptr().add(src_at),
                        len,
                        out.as_mut_ptr().add(out_at),
                    )
                };
                assert_eq!(
                    &out[out_at..out_at + 32],
                    expected.as_slice(),
                    "len {len} src+{src_at}"
                );
                assert!(out[..out_at]
                    .iter()
                    .chain(&out[out_at + 32..])
                    .all(|&b| b == 0x5a));
            }
        }
    }
}
