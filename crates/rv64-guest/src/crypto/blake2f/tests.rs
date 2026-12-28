use super::{compress, IV};
use crate::crypto::GuestCrypto;
use alloy_primitives::hex;
use revm_precompile::{blake2::algo::compress as revm_compress, Crypto};

fn xorshift(state: &mut u64) -> u64 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    *state
}

fn le_words<const N: usize>(input: &str) -> [u64; N] {
    let bytes = hex::decode(input).unwrap();
    core::array::from_fn(|i| u64::from_le_bytes(bytes[8 * i..8 * i + 8].try_into().unwrap()))
}

// keep: (a) EIP-152 spec vectors 4-7 covering rounds 0, 1, and 12 with both f flags.
#[test]
fn eip152_vectors_match_spec_and_revm() {
    let h = "48c9bdf267e6096a3ba7ca8485ae67bb2bf894fe72f36e3cf1361d5f3af54fa5d182e6ad7f520e511f6c3e2b8c68059b6bbd41fbabd9831f79217e1319cde05b";
    let m = "6162630000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000000";
    let h_init: [u64; 8] = le_words(h);
    let m_words: [u64; 16] = le_words(m);
    let vectors: [(u32, bool, &str); 4] = [
        (0, true, "08c9bcf367e6096a3ba7ca8485ae67bb2bf894fe72f36e3cf1361d5f3af54fa5d282e6ad7f520e511f6c3e2b8c68059b9442be0454267ce079217e1319cde05b"),
        (12, true, "ba80a53f981c4d0d6a2797b69f12f6e94c212f14685ac4b74b12bb6fdbffa2d17d87c5392aab792dc252d5de4533cc9518d38aa8dbf1925ab92386edd4009923"),
        (12, false, "75ab69d3190a562c51aef8d88f1c2775876944407270c42c9844252c26d2875298743e7f6d5ea2f2d3e8d226039cd31b4e426ac4f2d3d666a610c2116fde4735"),
        (1, true, "b63a380cb2897d521994a85234ee2c181b5f844d2c624c002677e9703449d2fba551b3a8333bcdf5f2f7e08993d53923de3d64fcc68c034e717b9293fed7a421"),
    ];
    for (rounds, f, expected_hex) in vectors {
        let want: [u64; 8] = le_words(expected_hex);
        let mut got = h_init;
        compress(rounds, &mut got, &m_words, &[3, 0], f);
        assert_eq!(got, want, "rounds={rounds} f={f}");
        let mut via_provider = h_init;
        GuestCrypto.blake2_compress(rounds, &mut via_provider, &m_words, &[3, 0], f);
        assert_eq!(via_provider, want, "provider rounds={rounds} f={f}");
        let mut revm = h_init;
        revm_compress(rounds as usize, &mut revm, &m_words, &[3, 0], f);
        assert_eq!(revm, want, "revm rounds={rounds} f={f}");
    }
}

// keep: (b) differential check against revm_precompile::blake2 across edge round counts (0..=12, 19..=21, 24, 65535), counter edges, both f flags, and random states.
#[test]
fn differential_against_revm_over_edge_and_random_inputs() {
    let mut rng = 0xb1a2_e2f0_0d15_ea5eu64;
    let round_counts = [
        0u32, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 19, 20, 21, 24, 29, 30, 31, 100, 65535,
    ];
    for rounds in round_counts {
        let cases = if rounds == 65535 { 4 } else { 16 };
        for case in 0..cases {
            let (mut h, mut m) = ([0u64; 8], [0u64; 16]);
            match case % 4 {
                0 => {
                    h.fill_with(|| xorshift(&mut rng));
                    m.fill_with(|| xorshift(&mut rng));
                }
                1 => {
                    h = [u64::MAX; 8];
                    m = [u64::MAX; 16];
                }
                2 => {
                    h = IV;
                    m[case % 16] = xorshift(&mut rng);
                }
                _ => {}
            }
            let edge = |k: usize, rng: &mut u64| match k % 4 {
                0 => 0,
                1 => 1,
                2 => u64::MAX,
                _ => xorshift(rng),
            };
            let t = [edge(case, &mut rng), edge(case / 2, &mut rng)];
            for f in [false, true] {
                let mut want = h;
                revm_compress(rounds as usize, &mut want, &m, &t, f);
                let mut got = h;
                compress(rounds, &mut got, &m, &t, f);
                assert_eq!(got, want, "rounds={rounds} case={case} t={t:?} f={f}");
            }
        }
    }
}
