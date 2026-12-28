use super::keccak256;
use alloy_primitives::keccak256 as reference;

#[test]
fn matches_sha3_at_every_length_and_alignment() {
    let message: Vec<u8> = (0..700u32).map(|i| (i * 167 + 13) as u8).collect();
    for len in (0..=512).chain([532, 543, 544, 545, 679, 680]) {
        let expected = reference(&message[..len]);
        for src_at in 0..8 {
            let mut input = vec![0x3cu8; src_at + len + 8];
            input[src_at..src_at + len].copy_from_slice(&message[..len]);
            for out_at in 0..8 {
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
                    "len {len} src+{src_at} out+{out_at}"
                );
                assert!(out[..out_at]
                    .iter()
                    .chain(&out[out_at + 32..])
                    .all(|&b| b == 0x5a));
            }
            let mut overlap = vec![0x5au8; src_at + len.max(32) + 8];
            overlap[src_at..src_at + len].copy_from_slice(&message[..len]);
            // SAFETY: `overlap` covers both `src_at..src_at + len` and `src_at..src_at + 32`.
            unsafe {
                let ptr = overlap.as_mut_ptr().add(src_at);
                keccak256(ptr, len, ptr);
            }
            assert_eq!(
                &overlap[src_at..src_at + 32],
                expected.as_slice(),
                "overlap len {len} at+{src_at}"
            );
            assert!(overlap[..src_at].iter().all(|&b| b == 0x5a));
        }
    }
}
