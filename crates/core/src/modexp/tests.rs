use alloc::vec;
use alloc::vec::Vec;

use super::{
    compute_top_recip_5, div_2by1, estimate_q4, inv_mod_pow2_limbs, low_mul, modexp,
    reciprocal_word, rem_4by4,
};

struct SplitMix64(u64);

impl SplitMix64 {
    fn next_u64(&mut self) -> u64 {
        self.0 = self.0.wrapping_add(0x9e37_79b9_7f4a_7c15);
        let mut z = self.0;
        z = (z ^ (z >> 30)).wrapping_mul(0xbf58_476d_1ce4_e5b9);
        z = (z ^ (z >> 27)).wrapping_mul(0x94d0_49bb_1331_11eb);
        z ^ (z >> 31)
    }

    fn fill_bytes(&mut self, len: usize) -> Vec<u8> {
        let mut out = vec![0u8; len];
        let mut i = 0;
        while i < len {
            let word = self.next_u64().to_be_bytes();
            let take = (len - i).min(8);
            out[i..i + take].copy_from_slice(&word[..take]);
            i += take;
        }
        out
    }
}

fn canonical_be(bytes: &[u8]) -> &[u8] {
    if bytes.is_empty() {
        return bytes;
    }
    let first = bytes.iter().position(|&b| b != 0);
    match first {
        Some(idx) => &bytes[idx..],
        None => &bytes[bytes.len() - 1..],
    }
}

fn assert_matches_aurora(base: &[u8], exp: &[u8], modulus: &[u8], label: &str) {
    let expected = aurora_engine_modexp::modexp(base, exp, modulus);
    let actual = modexp(base, exp, modulus);
    // aurora-engine-modexp 1.2.0 occasionally leaves untrimmed leading zero bytes in
    // `MPNat::to_big_endian()`; EVM precompile left-pads to `modulus.len()`, so both
    // canonical values and padded precompile outputs must match.
    assert_eq!(
        actual.as_slice(),
        canonical_be(&expected),
        "mismatch for {label} (bl={}, el={}, ml={})",
        base.len(),
        exp.len(),
        modulus.len()
    );
}

// keep: (contract) Verifies zero, unit, padded, base >= modulus, and power-of-two edge contracts against aurora-engine-modexp.
#[test]
fn edge_cases_match_aurora() {
    type Case<'a> = (&'a [u8], &'a [u8], &'a [u8], &'a str);
    let cases: &[Case<'_>] = &[
        (&[], &[], &[], "all empty"),
        (&[5], &[3], &[], "empty modulus"),
        (&[5], &[3], &[0, 0, 0], "zero modulus"),
        (&[], &[], &[1], "0^0 mod 1"),
        (&[7], &[0], &[1], "7^0 mod 1"),
        (&[7], &[9], &[0, 0, 1], "padded modulus 1"),
        (&[], &[], &[2], "0^0 mod 2"),
        (&[0, 0], &[0, 0], &[0, 5], "zero base and exp"),
        (&[0, 0], &[1], &[5], "0^1 mod 5"),
        (&[0, 0], &[0xff, 0xff], &[7], "0^big mod 7"),
        (&[1], &[0xff, 0xff], &[7], "1^big mod 7"),
        (&[0, 0, 1], &[3], &[0, 0, 9], "padded base 1"),
        (&[12], &[1], &[5], "base > mod, exp 1"),
        (&[10], &[3], &[5], "base multiple of odd mod"),
        (&[12], &[3], &[6], "base multiple of even mod"),
        (&[0xff, 0xff], &[0], &[0x11], "base > mod, exp 0"),
        (&[3], &[2], &[4], "odd base, mod 2^2, even exp"),
        (&[3], &[3], &[4], "odd base, mod 2^2, odd exp"),
        (&[2], &[1], &[4], "even base, mod 2^2, exp 1"),
        (&[2], &[2], &[4], "even base, mod 2^2, exp 2 -> 0"),
        (&[6], &[5], &[8], "even base, mod 2^3 -> 0"),
        (&[5], &[4], &[16], "odd base, exp == lambda(16)"),
        (
            &[5],
            &[0x01, 0x00],
            &[16],
            "odd base, exp multiple of lambda(16)",
        ),
    ];
    for &(b, e, m, label) in cases {
        assert_matches_aurora(b, e, m, label);
    }

    let mut rng = SplitMix64(0x1111_2222_3333_4444);
    for &k in &[1usize, 2, 3, 63, 64, 65, 128, 512] {
        let m_bytes = k / 8 + 1;
        let mut m = vec![0u8; m_bytes];
        m[0] = 1u8 << (k & 7);
        for &exp_bytes in &[
            &[1u8][..],
            &[2u8][..],
            &[3u8][..],
            &[17u8][..],
            &[0x01, 0x00, 0x01][..],
            &[0xff; 32][..],
        ] {
            let mut odd_base = rng.fill_bytes(m_bytes + 4);
            *odd_base.last_mut().unwrap() |= 1;
            assert_matches_aurora(&odd_base, exp_bytes, &m, "pow2 odd base");

            let mut even_base = rng.fill_bytes(m_bytes);
            *even_base.last_mut().unwrap() &= !1;
            assert_matches_aurora(&even_base, exp_bytes, &m, "pow2 even base");
        }
    }
}

// keep: (contract) Covers all code paths across small/medium/large length classes, odd/even/CRT moduli, and required exponent classes (0..4, 16, 17, 65537, 1024-byte).
#[test]
fn exponents_and_length_classes_match_aurora() {
    let mut rng = SplitMix64(0x2026_0505_dead_beef);
    let exp_1024 = rng.fill_bytes(1024);
    let exp_all_ones_32 = vec![0xffu8; 32];
    let exponents: &[(&[u8], &str)] = &[
        (&[0], "exp=0"),
        (&[1], "exp=1"),
        (&[2], "exp=2"),
        (&[3], "exp=3"),
        (&[4], "exp=4"),
        (&[16], "exp=16"),
        (&[17], "exp=17"),
        (&[0x01, 0x00, 0x01], "exp=65537"),
        (&exp_all_ones_32, "exp=2^256-1"),
    ];

    // Lengths spanning n=1,2,3,4, Karatsuba boundary n=19,20,21, EEST shapes (32B, 256B, 263B, 279B, 715B, 1024B).
    let mod_lens: &[usize] = &[1, 7, 8, 16, 24, 32, 152, 160, 168, 256, 263, 279, 715, 1024];
    for &ml in mod_lens {
        let mut odd_m = rng.fill_bytes(ml);
        odd_m[0] |= 0x40;
        *odd_m.last_mut().unwrap() |= 1;

        let mut even_k1_m = odd_m.clone();
        *even_k1_m.last_mut().unwrap() = (*even_k1_m.last_mut().unwrap() & !3) | 2;

        let mut even_hi_tz_m = odd_m.clone();
        if ml >= 16 {
            let zero_tail = (ml / 2).min(468);
            for b in &mut even_hi_tz_m[ml - zero_tail..] {
                *b = 0;
            }
        } else {
            *even_hi_tz_m.last_mut().unwrap() &= !0x0f;
            if even_hi_tz_m.iter().all(|&b| b == 0) {
                even_hi_tz_m[0] = 0x10;
            }
        }

        let base_same = rng.fill_bytes(ml);
        let base_wider = rng.fill_bytes((ml + 17).min(1024));

        for &(e, elabel) in exponents {
            // Skip exp=2^256-1 on 715B/1024B in host debug test to keep runtime fast; covered below on 32B/256B.
            if e.len() == 32 && ml > 256 {
                continue;
            }
            assert_matches_aurora(&base_same, e, &odd_m, elabel);
            assert_matches_aurora(&base_wider, e, &even_k1_m, elabel);
            assert_matches_aurora(&base_same, e, &even_hi_tz_m, elabel);
        }
    }

    for &ml in &[8usize, 32, 128] {
        let mut odd_m = rng.fill_bytes(ml);
        odd_m[0] |= 0x80;
        *odd_m.last_mut().unwrap() |= 1;
        let mut even_m = odd_m.clone();
        *even_m.last_mut().unwrap() &= !1;
        if ml >= 16 {
            for b in &mut even_m[ml - 9..] {
                *b = 0;
            }
        }
        let base = rng.fill_bytes(ml);
        assert_matches_aurora(&base, &exp_1024, &odd_m, "exp=1024B odd");
        assert_matches_aurora(&base, &exp_1024, &even_m, "exp=1024B even");
    }

    // Exact zkevm_worst_case shape: m = 2^256 - 2, exp = 2^256 - 1.
    let mut m_zkevm = [0xffu8; 32];
    m_zkevm[31] = 0xfe;
    let b_zkevm = rng.fill_bytes(32);
    assert_matches_aurora(
        &b_zkevm,
        &exp_all_ones_32,
        &m_zkevm,
        "zkevm_worst_case shape",
    );

    // 4-limb Walter (m[3] < 2^62) vs full-range (m[3] >= 2^62) boundary moduli with short,
    // medium (u64/u128), and multi-chunk (1024B) exponents.
    for &(top_byte, label) in &[
        (0x3fu8, "walter max boundary"),
        (0x40u8, "full-range min boundary"),
        (0xffu8, "full-range max boundary"),
    ] {
        let mut m = [0xffu8; 32];
        m[0] = top_byte;
        let b = rng.fill_bytes(32);
        for &(e, elabel) in &[
            (&[0x11u8][..], "exp=17"),
            (&[0xffu8; 5][..], "exp=40b"),
            (&[0xffu8; 9][..], "exp=72b"),
            (&exp_all_ones_32[..], "exp=256b"),
            (&exp_1024[..], "exp=1024B"),
        ] {
            assert_matches_aurora(&b, e, &m, &alloc::format!("{label} {elabel}"));
        }
    }

    // Block Knuth D corner case: top 5 limbs of dividend equal top 5 limbs of modulus (triggers q_block clamp + add-back).
    let mut m_clamp = vec![0xffu8; 64];
    m_clamp[40] = 0x80;
    let mut b_clamp = m_clamp.clone();
    b_clamp[63] = 0xfe;
    assert_matches_aurora(&b_clamp, &[2], &m_clamp, "block division clamp");
    assert_matches_aurora(&b_clamp, &[3], &m_clamp, "block division cube");
}

// keep: (contract) Exercises the heap fallback for oversized (> 1024-byte) bases and moduli including 1-limb modulus with oversized base.
#[test]
fn oversized_heap_fallback_matches_aurora() {
    let mut rng = SplitMix64(0xfeed_face_cafe_babe);

    // Oversized base with 1-limb and 4-limb moduli (triggers b_len > 128 -> heap -> stack delegation).
    let big_base = rng.fill_bytes(1152);
    for &ml in &[5usize, 8, 32] {
        let mut odd_m = rng.fill_bytes(ml);
        odd_m[0] |= 0x80;
        *odd_m.last_mut().unwrap() |= 1;
        assert_matches_aurora(
            &big_base,
            &[0x01, 0x00, 0x01],
            &odd_m,
            "big base small odd m",
        );
        let mut even_m = odd_m;
        *even_m.last_mut().unwrap() &= !1;
        assert_matches_aurora(&big_base, &[3], &even_m, "big base small even m exp=3");
    }

    for &ml in &[1025usize, 1100, 1280] {
        let base = rng.fill_bytes(ml + 5);
        let mut odd_m = rng.fill_bytes(ml);
        odd_m[0] |= 0x80;
        *odd_m.last_mut().unwrap() |= 1;
        assert_matches_aurora(&base, &[3], &odd_m, "heap odd exp=3");
        assert_matches_aurora(&base, &[0x01, 0x00, 0x01], &odd_m, "heap odd exp=65537");

        let mut even_k1 = odd_m.clone();
        *even_k1.last_mut().unwrap() = (*even_k1.last_mut().unwrap() & !3) | 2;
        assert_matches_aurora(&base, &[4], &even_k1, "heap even k=1 exp=4");
        assert_matches_aurora(&base, &[17], &even_k1, "heap even k=1 exp=17");

        let mut even_k300 = odd_m;
        for b in &mut even_k300[ml - 38..] {
            *b = 0;
        }
        even_k300[ml - 39] &= 0xf0;
        assert_matches_aurora(&base, &[0x01, 0x00, 0x01], &even_k300, "heap even k>300");
    }

    let mut pow2_m = vec![0u8; 1025];
    pow2_m[0] = 1;
    let base = rng.fill_bytes(1025);
    assert_matches_aurora(&base, &[0x01, 0x00, 0x01], &pow2_m, "heap pure pow2");
}

// keep: (invariant) Differential randomized sweep across all length classes, modulus parities, and exponent bit patterns.
#[test]
fn randomized_differential_sweep_matches_aurora() {
    let mut rng = SplitMix64(0x0123_4567_89ab_cdef);

    for case in 0..160usize {
        let ml = match case % 4 {
            0 => 1 + (rng.next_u64() as usize % 32),
            1 => 33 + (rng.next_u64() as usize % 160),
            2 => 193 + (rng.next_u64() as usize % 256),
            _ => 513 + (rng.next_u64() as usize % 512),
        };
        let bl = match (case / 4) % 4 {
            0 => 1 + (rng.next_u64() as usize % 32),
            1 => ml,
            2 => (ml + 1 + (rng.next_u64() as usize % 64)).min(1024),
            _ => 1 + (rng.next_u64() as usize % ml),
        };
        let el = match (case / 16) % 5 {
            0 => 1,
            1 => 2 + (rng.next_u64() as usize % 4),
            2 => 5 + (rng.next_u64() as usize % 12),
            3 if ml <= 256 => 16 + (rng.next_u64() as usize % 48),
            _ => 1 + (rng.next_u64() as usize % 3),
        };

        let mut base = rng.fill_bytes(bl);
        let mut exp = rng.fill_bytes(el);
        let mut modulus = rng.fill_bytes(ml);

        if case % 5 == 0 && ml > 2 {
            modulus[0] = 0;
        }
        if case % 7 == 0 && bl > 2 {
            base[0] = 0;
        }
        if case % 6 == 0 && el > 1 {
            exp[0] = 0;
        }

        match case % 5 {
            0 => *modulus.last_mut().unwrap() |= 1,
            1 => *modulus.last_mut().unwrap() = (*modulus.last_mut().unwrap() & !3) | 2,
            2 => *modulus.last_mut().unwrap() &= !0x0f,
            3 if ml > 12 => {
                let tz = 8 + (rng.next_u64() as usize % (ml / 2).min(48));
                for b in &mut modulus[ml - tz..] {
                    *b = 0;
                }
            }
            _ => {}
        }

        assert_matches_aurora(&base, &exp, &modulus, "random sweep");
    }
}

// keep: (invariant) Verifies exact Möller-Granlund reciprocal/div_2by1 boundaries and Newton-Hensel mod-2^(64s) inverse algebraic identity.
#[test]
fn division_and_inverse_boundary_invariants() {
    let divisors: &[u64] = &[
        1u64 << 63,
        (1u64 << 63) + 1,
        (1u64 << 63) + (1u64 << 32) - 1,
        0xc000_0000_0000_0000,
        0xffff_ffff_0000_0000,
        u64::MAX - 1,
        u64::MAX,
    ];
    for &d in divisors {
        let v = reciprocal_word(d);
        let expected_v = (u128::MAX / u128::from(d) - (1u128 << 64)) as u64;
        assert_eq!(v, expected_v, "reciprocal mismatch for d={d:#x}");

        for &(u1, u0) in &[
            (0u64, 0u64),
            (0, d - 1),
            (0, u64::MAX),
            (1, 0),
            (d - 1, 0),
            (d - 1, u64::MAX - 1),
            (d - 1, u64::MAX),
        ] {
            let num = (u128::from(u1) << 64) | u128::from(u0);
            let (q, r) = div_2by1(u1, u0, d, v);
            assert_eq!(u128::from(q), num / u128::from(d), "q mismatch d={d:#x}");
            assert_eq!(u128::from(r), num % u128::from(d), "r mismatch d={d:#x}");
        }
    }

    let mut rng = SplitMix64(0xabcd_ef01_2345_6789);
    for &s in &[1usize, 2, 3, 5, 16, 65] {
        let mut odd: Vec<u64> = (0..s).map(|_| rng.next_u64()).collect();
        odd[0] |= 1;
        let mut inv = vec![0u64; s];
        let mut scratch = vec![0u64; 2 * s];
        inv_mod_pow2_limbs(&odd, s, &mut inv, &mut scratch);
        let mut prod = vec![0u64; s];
        low_mul(&mut prod, &odd, &inv, s);
        assert_eq!(prod[0], 1, "odd * inv != 1 mod 2^64 for s={s}");
        assert!(
            prod[1..].iter().all(|&x| x == 0),
            "odd * inv != 1 mod 2^(64*{s})"
        );
    }

    // 5-limb top reciprocal exact identity: (B^5 + v) * m_top <= B^10 - 1 < (B^5 + v + 1) * m_top,
    // plus `estimate_q4` monotonicity and `rem_4by4` exact reduction on boundary quotients.
    let m_top_cases: &[[u64; 5]] = &[
        [0, 0, 0, 0, 1u64 << 63],
        [1, 0, 0, 0, 1u64 << 63],
        [u64::MAX, u64::MAX, u64::MAX, u64::MAX, u64::MAX],
        [
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64(),
            rng.next_u64() | (1u64 << 63),
        ],
    ];
    for m_top in m_top_cases {
        let v = compute_top_recip_5(m_top, reciprocal_word(m_top[4]));
        let mut prod = [0u64; 11];
        for i in 0..5 {
            let mut c = 0u64;
            for j in 0..5 {
                let w = u128::from(prod[i + j])
                    + u128::from(v[i]) * u128::from(m_top[j])
                    + u128::from(c);
                prod[i + j] = w as u64;
                c = (w >> 64) as u64;
            }
            prod[i + 5] = c;
        }
        let mut c = 0u64;
        for j in 0..5 {
            let (s1, c1) = prod[5 + j].overflowing_add(m_top[j]);
            let (s2, c2) = s1.overflowing_add(c);
            prod[5 + j] = s2;
            c = u64::from(c1) + u64::from(c2);
        }
        prod[10] += c;
        assert_eq!(prod[10], 0, "reciprocal overflowed B^10 for {m_top:#x?}");
        let mut rem = [u64::MAX; 10];
        let mut brw = 0u64;
        for i in 0..10 {
            let (d1, b1) = rem[i].overflowing_sub(prod[i]);
            let (d2, b2) = d1.overflowing_sub(brw);
            rem[i] = d2;
            brw = u64::from(b1) + u64::from(b2);
        }
        assert_eq!(brw, 0);
        assert!(rem[5..10].iter().all(|&x| x == 0));
        let mut lt = false;
        for i in (0..5).rev() {
            if rem[i] != m_top[i] {
                lt = rem[i] < m_top[i];
                break;
            }
        }
        assert!(lt, "reciprocal not maximal for {m_top:#x?}");

        assert_eq!(estimate_q4(m_top, m_top, &v), [u64::MAX; 4]);
        let mut w_below = *m_top;
        for limb in &mut w_below {
            let (d, b) = limb.overflowing_sub(1);
            *limb = d;
            if !b {
                break;
            }
        }
        let q_hi = estimate_q4(&w_below, m_top, &v);
        assert!(q_hi[3] >= u64::MAX - 1);
    }

    for &(m, u) in &[
        (
            [1u64, 0, 0, 1u64 << 63],
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX],
        ),
        (
            [u64::MAX, u64::MAX, u64::MAX, 1],
            [u64::MAX, u64::MAX, u64::MAX, u64::MAX],
        ),
        ([0, 0, 0, 1], [123, 456, 789, u64::MAX]),
        (
            [0x1111, 0x2222, 0x3333, 0x00ff_ffff_ffff_ffff],
            [0xffff, 0xeeee, 0xdddd, 0xffff_ffff_ffff_ffff],
        ),
    ] {
        let mut got = u;
        rem_4by4(&mut got, &m);
        let to_be = |limbs: [u64; 4]| {
            let mut out = [0u8; 32];
            for i in 0..4 {
                out[(3 - i) * 8..(4 - i) * 8].copy_from_slice(&limbs[i].to_be_bytes());
            }
            out
        };
        assert_matches_aurora(&to_be(u), &[1], &to_be(m), "rem_4by4 via exp=1");
        let got_be = to_be(got);
        let exp_be = aurora_engine_modexp::modexp(&to_be(u), &[1], &to_be(m));
        assert_eq!(canonical_be(&got_be), canonical_be(&exp_be));
    }
}
