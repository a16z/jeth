use ark_bn254::{Fq, Fr};
use ark_ff::{
    with_xbigint_bn254_model, AdditiveGroup, BigInt, BigInteger, Field, PrimeField, Zero,
};

fn check_field_operations(a: [Fq; 2], b: [Fq; 2]) {
    let evaluate = || {
        (
            a[0] * b[0],
            a[1].square(),
            Fq::sum_of_products(&a, &b),
            a[0].inverse(),
            Fq::sum_of_products::<0>(&[], &[]),
            Fq::sum_of_products(&[a[0]], &[b[0]]),
        )
    };
    let stock = evaluate();
    let (model, counts) = with_xbigint_bn254_model(evaluate);
    assert_eq!(model, stock);
    let nonzero = usize::from(!a[0].is_zero());
    assert_eq!(counts.mulmod, 9 + nonzero);
    assert_eq!(counts.invmod, nonzero);
}

#[test]
fn bn254_field_word_model_matches_arkworks() {
    let mut highest_raw = Fq::MODULUS;
    highest_raw.sub_with_borrow(&BigInt::from(1u64));
    let edges = [
        Fq::ZERO,
        Fq::ONE,
        -Fq::ONE,
        Fq::new_unchecked(BigInt::from(1u64)),
        Fq::new_unchecked(highest_raw),
    ];
    for a in edges {
        for b in edges {
            check_field_operations([a, b], [b, -a]);
            check_field_operations([a, a], [b, b]);
        }
    }

    let mut state = 0x7c1d_ba5a_6f49_c8d3u64;
    let mut sample = || {
        let mut bytes = [0; 32];
        for word in bytes.as_chunks_mut::<8>().0 {
            state ^= state << 13;
            state ^= state >> 7;
            state ^= state << 17;
            *word = state.to_le_bytes();
        }
        Fq::from_le_bytes_mod_order(&bytes)
    };
    for _ in 0..4096 {
        check_field_operations([sample(), sample()], [sample(), sample()]);
    }
}

#[test]
fn bn254_field_word_model_does_not_intercept_the_scalar_field() {
    let a = Fr::from(9u64);
    let evaluate = || {
        (
            a * a,
            a.square(),
            Fr::sum_of_products(&[a, a], &[a, a]),
            a.inverse(),
        )
    };
    let (model, counts) = with_xbigint_bn254_model(evaluate);
    assert_eq!(model, evaluate());
    assert_eq!(counts.mulmod, 0);
    assert_eq!(counts.invmod, 0);
}

#[test]
fn bn254_fq_add_sub_match_u256_reference() {
    use super::fq::{add_q_out, lt, sub_q_out, sub_q_rev_assign, ONE, Q, Q_MINUS_1, U256, ZERO};
    use alloy_primitives::U256 as Ref;
    use core::mem::MaybeUninit;

    let q_ref = Ref::from_limbs(Q.0);
    let q_minus_2 = U256([Q.0[0] - 2, Q.0[1], Q.0[2], Q.0[3]]);
    let half_q = U256([
        (Q.0[0] >> 1) | (Q.0[1] << 63),
        (Q.0[1] >> 1) | (Q.0[2] << 63),
        (Q.0[2] >> 1) | (Q.0[3] << 63),
        Q.0[3] >> 1,
    ]);
    let half_q_plus_1 = U256([half_q.0[0] + 1, half_q.0[1], half_q.0[2], half_q.0[3]]);

    let mut edges = vec![
        ZERO,
        ONE,
        U256([2, 0, 0, 0]),
        Q_MINUS_1,
        q_minus_2,
        half_q,
        half_q_plus_1,
        U256([u64::MAX, u64::MAX, u64::MAX, 0]),
        U256([0, 0, 0, 1]),
        U256([0, 0, 0, Q.0[3]]),
        U256([Q.0[0], Q.0[1], Q.0[2], Q.0[3] - 1]),
        U256([u64::MAX, 0, u64::MAX, 0]),
        U256([0, u64::MAX, 0, Q.0[3] - 1]),
        U256([0, Q.0[1], Q.0[2], Q.0[3]]),
        U256([Q.0[0], 0, Q.0[2], Q.0[3]]),
        U256([Q.0[0], Q.0[1], 0, Q.0[3]]),
    ];

    let mut state = 0x243f_6a88_85a3_08d3u64;
    let mut next_u64 = || {
        state ^= state << 13;
        state ^= state >> 7;
        state ^= state << 17;
        state
    };
    let mut sample = || loop {
        let mut limbs = [next_u64(), next_u64(), next_u64(), next_u64()];
        limbs[3] &= 0x3fff_ffff_ffff_ffff;
        let v = U256(limbs);
        if lt(&v, &Q) {
            return v;
        }
    };
    for _ in 0..32 {
        edges.push(sample());
    }

    let check = |a: U256, b: U256| {
        assert!(lt(&a, &Q) && lt(&b, &Q));
        let ra = Ref::from_limbs(a.0);
        let rb = Ref::from_limbs(b.0);
        let exp_add = U256(*ra.add_mod(rb, q_ref).as_limbs());
        let exp_sub = U256(*(if ra >= rb { ra - rb } else { ra + q_ref - rb }).as_limbs());

        let mut out = MaybeUninit::uninit();
        let got_add = *add_q_out(&a, &b, &mut out);
        assert!(lt(&got_add, &Q), "non-canonical add: {got_add:?}");
        assert_eq!(got_add, exp_add, "add mismatch for {a:?} + {b:?}");

        let mut out = MaybeUninit::uninit();
        let got_sub = *sub_q_out(&a, &b, &mut out);
        assert!(lt(&got_sub, &Q), "non-canonical sub: {got_sub:?}");
        assert_eq!(got_sub, exp_sub, "sub mismatch for {a:?} - {b:?}");

        let mut dst = b;
        sub_q_rev_assign(&a, &mut dst);
        assert!(lt(&dst, &Q), "non-canonical sub_rev: {dst:?}");
        assert_eq!(dst, exp_sub, "sub_rev mismatch for {a:?} - {b:?}");
    };

    for &a in &edges {
        for &b in &edges {
            check(a, b);
        }
    }
    for target in [
        q_ref - Ref::from(1u64),
        q_ref,
        q_ref + Ref::from(1u64),
        Ref::from_limbs([Q.0[0], Q.0[1], Q.0[2] - 1, Q.0[3]]),
        Ref::from_limbs([Q.0[0], Q.0[1], Q.0[2] + 1, Q.0[3]]),
        Ref::from_limbs([Q.0[0], Q.0[1] - 1, Q.0[2], Q.0[3]]),
        Ref::from_limbs([Q.0[0], Q.0[1] + 1, Q.0[2], Q.0[3]]),
    ] {
        let a_ref = Ref::from_limbs(half_q.0);
        let b_ref = target - a_ref;
        check(U256(*a_ref.as_limbs()), U256(*b_ref.as_limbs()));
        check(U256(*b_ref.as_limbs()), U256(*a_ref.as_limbs()));
    }
    for _ in 0..1024 {
        check(sample(), sample());
    }
}

#[test]
fn rv64_mem_keccak_bn254_selftest_runs_in_emulator() {
    use std::fmt::Write as _;
    use std::path::{Path, PathBuf};
    use std::process::Command;

    let explicit_scout = std::env::var_os("JETH_RV64_SCOUT").map(PathBuf::from);
    let scout = match explicit_scout.clone() {
        Some(path) => path,
        None => {
            let Some(home) = std::env::var_os("HOME") else {
                return;
            };
            PathBuf::from(home).join("gpu-floor/bin/segment_scout-591b5a83")
        }
    };
    if !scout.is_file() {
        assert!(
            explicit_scout.is_none(),
            "JETH_RV64_SCOUT does not exist: {}",
            scout.display()
        );
        return;
    }

    let target_dir = std::env::var_os("CARGO_TARGET_DIR")
        .map(PathBuf::from)
        .or_else(|| {
            std::env::current_exe()
                .ok()?
                .parent()?
                .parent()?
                .parent()
                .map(Path::to_path_buf)
        })
        .expect("locate target directory");
    let deps_dir = target_dir.join("riscv64imac-unknown-none-elf/release/deps");
    let find_rlib = |prefix: &str| -> Option<PathBuf> {
        let mut matches: Vec<PathBuf> = std::fs::read_dir(&deps_dir)
            .ok()?
            .filter_map(|e| e.ok().map(|e| e.path()))
            .filter(|p| {
                p.file_name()
                    .and_then(|n| n.to_str())
                    .is_some_and(|n| n.starts_with(prefix) && n.ends_with(".rlib"))
            })
            .collect();
        matches.sort();
        matches.pop()
    };
    let (Some(core_rlib), Some(cb_rlib)) =
        (find_rlib("libcore-"), find_rlib("libcompiler_builtins-"))
    else {
        assert!(
            explicit_scout.is_none(),
            "missing RV64 libcore/libcompiler_builtins in {}; build guest ELF first",
            deps_dir.display()
        );
        return;
    };

    let layout_path = std::env::var_os("JETH_GUEST_LAYOUT_FILE")
        .map(PathBuf::from)
        .unwrap_or_else(|| {
            PathBuf::from(std::env::var_os("HOME").expect("HOME set"))
                .join("gpu-floor/jobs/jeth-gate-next/layout.json")
        });
    if !layout_path.is_file() {
        assert!(
            explicit_scout.is_none(),
            "missing guest layout JSON at {}",
            layout_path.display()
        );
        return;
    }
    let layout_json = std::fs::read_to_string(&layout_path).expect("read layout JSON");
    let parse_layout = |key: &str| -> u64 {
        let needle = format!("\"{key}\":");
        let after = layout_json
            .split(&needle)
            .nth(1)
            .unwrap_or_else(|| panic!("layout missing {key}"));
        let digits: String = after
            .trim_start()
            .chars()
            .take_while(|c| c.is_ascii_digit())
            .collect();
        digits
            .parse()
            .unwrap_or_else(|e| panic!("bad {key} in layout: {e}"))
    };
    let ram_start = parse_layout("ram_start");
    let stack_canary_size = parse_layout("stack_canary_size");
    let stack_size = parse_layout("stack_size");
    let output_start = parse_layout("output_start");
    let output_size = parse_layout("output_size");

    let manifest_dir = PathBuf::from(env!("CARGO_MANIFEST_DIR"));
    let src_dir = manifest_dir.join("src");
    let link_ld = manifest_dir.join("link.ld");

    let keccak_msg: Vec<u8> = (0..560u32).map(|i| (i * 167 + 13) as u8).collect();
    let keccak_lens: Vec<usize> = (0..=512).chain([532, 543, 544, 545]).collect();
    let mut expected_table = String::new();
    for &len in &keccak_lens {
        let digest = alloy_primitives::keccak256(&keccak_msg[..len]);
        let _ = write!(expected_table, "    ({len}, [");
        for b in digest.as_slice() {
            let _ = write!(expected_table, "{b},");
        }
        expected_table.push_str("]),\n");
    }

    let driver_src = format!(
        r#"#![no_std]
#![no_main]

use core::arch::{{asm, global_asm}};
use core::hint::black_box;
use core::mem::MaybeUninit;
use core::panic::PanicInfo;
use core::ptr::write_volatile;

#[path = "{word_rs}"]
mod word;
#[path = "{mem_rs}"]
mod mem;
#[path = "{keccak_rs}"]
mod keccak;

mod bn254 {{
    #[path = "{fq_rs}"]
    pub mod fq;

    use core::hint::black_box;
    use core::mem::MaybeUninit;
    use fq::{{add_q, add_q_out, lt, sub_q, sub_q_out, sub_q_rev_assign, ONE, Q, Q_MINUS_1, U256, ZERO}};

    fn ref_add4(a: [u64; 4], b: [u64; 4]) -> [u64; 4] {{
        let (s0, c0) = a[0].overflowing_add(b[0]);
        let (s1, c1a) = a[1].overflowing_add(b[1]);
        let (s1, c1b) = s1.overflowing_add(u64::from(c0));
        let (s2, c2a) = a[2].overflowing_add(b[2]);
        let (s2, c2b) = s2.overflowing_add(u64::from(c1a | c1b));
        let s3 = a[3].wrapping_add(b[3]).wrapping_add(u64::from(c2a | c2b));
        [s0, s1, s2, s3]
    }}

    fn ref_sub4(a: [u64; 4], b: [u64; 4]) -> ([u64; 4], bool) {{
        let (d0, b0) = a[0].overflowing_sub(b[0]);
        let (d1, b1a) = a[1].overflowing_sub(b[1]);
        let (d1, b1b) = d1.overflowing_sub(u64::from(b0));
        let (d2, b2a) = a[2].overflowing_sub(b[2]);
        let (d2, b2b) = d2.overflowing_sub(u64::from(b1a | b1b));
        let (d3, b3a) = a[3].overflowing_sub(b[3]);
        let (d3, b3b) = d3.overflowing_sub(u64::from(b2a | b2b));
        ([d0, d1, d2, d3], b3a | b3b)
    }}

    fn ref_add_q(a: U256, b: U256) -> U256 {{
        let sum = U256(ref_add4(a.0, b.0));
        if lt(&sum, &Q) {{ sum }} else {{ U256(ref_sub4(sum.0, Q.0).0) }}
    }}

    fn ref_sub_q(a: U256, b: U256) -> U256 {{
        let (diff, borrow) = ref_sub4(a.0, b.0);
        if borrow {{ U256(ref_add4(diff, Q.0)) }} else {{ U256(diff) }}
    }}

    fn check_pair(a: U256, b: U256) {{
        assert!(lt(&a, &Q) && lt(&b, &Q));
        let exp_add = ref_add_q(a, b);
        let exp_sub = ref_sub_q(a, b);
        let a_in = black_box(a);
        let b_in = black_box(b);

        let mut out = MaybeUninit::uninit();
        let got_add = *add_q_out(&a_in, &b_in, &mut out);
        assert!(lt(&got_add, &Q));
        assert_eq!(got_add, exp_add);

        let mut out = MaybeUninit::uninit();
        let got_sub = *sub_q_out(&a_in, &b_in, &mut out);
        assert!(lt(&got_sub, &Q));
        assert_eq!(got_sub, exp_sub);

        let mut dst = b_in;
        sub_q_rev_assign(&a_in, &mut dst);
        assert!(lt(&dst, &Q));
        assert_eq!(dst, exp_sub);

        let mut x = a_in;
        x = add_q(&x, &b_in);
        assert!(lt(&x, &Q) && x == exp_add);
        let mut x = a_in;
        x = sub_q(&x, &b_in);
        assert!(lt(&x, &Q) && x == exp_sub);
        let mut y = b_in;
        y = sub_q(&a_in, &y);
        assert!(lt(&y, &Q) && y == exp_sub);
        let mut out = MaybeUninit::uninit();
        let dbl = *add_q_out(&a_in, &a_in, &mut out);
        assert!(lt(&dbl, &Q) && dbl == ref_add_q(a, a));
        let mut out = MaybeUninit::uninit();
        let zero = *sub_q_out(&a_in, &a_in, &mut out);
        assert!(zero == ZERO);
    }}

    pub fn verify_fq() {{
        let q_minus_2 = U256([Q.0[0] - 2, Q.0[1], Q.0[2], Q.0[3]]);
        let half_q = U256([
            (Q.0[0] >> 1) | (Q.0[1] << 63),
            (Q.0[1] >> 1) | (Q.0[2] << 63),
            (Q.0[2] >> 1) | (Q.0[3] << 63),
            Q.0[3] >> 1,
        ]);
        let half_q_plus_1 = U256([half_q.0[0] + 1, half_q.0[1], half_q.0[2], half_q.0[3]]);
        let edges = [
            ZERO,
            ONE,
            U256([2, 0, 0, 0]),
            Q_MINUS_1,
            q_minus_2,
            half_q,
            half_q_plus_1,
            U256([u64::MAX, u64::MAX, u64::MAX, 0]),
            U256([0, 0, 0, 1]),
            U256([0, 0, 0, Q.0[3]]),
            U256([Q.0[0], Q.0[1], Q.0[2], Q.0[3] - 1]),
            U256([u64::MAX, 0, u64::MAX, 0]),
            U256([0, u64::MAX, 0, Q.0[3] - 1]),
            U256([0, Q.0[1], Q.0[2], Q.0[3]]),
            U256([Q.0[0], 0, Q.0[2], Q.0[3]]),
            U256([Q.0[0], Q.0[1], 0, Q.0[3]]),
        ];
        for &a in &edges {{
            for &b in &edges {{
                check_pair(a, b);
            }}
        }}
        let tie_targets = [
            Q_MINUS_1.0,
            Q.0,
            ref_add4(Q.0, ONE.0),
            [Q.0[0], Q.0[1], Q.0[2] - 1, Q.0[3]],
            [Q.0[0], Q.0[1], Q.0[2] + 1, Q.0[3]],
            [Q.0[0], Q.0[1] - 1, Q.0[2], Q.0[3]],
            [Q.0[0], Q.0[1] + 1, Q.0[2], Q.0[3]],
        ];
        for target in tie_targets {{
            let b = U256(ref_sub4(target, half_q.0).0);
            check_pair(half_q, b);
            check_pair(b, half_q);
        }}
        let mut st = 0x7c1d_ca5a_6f49_c8d3u64;
        let mut next = || {{
            st ^= st << 13;
            st ^= st >> 7;
            st ^= st << 17;
            st
        }};
        let mut sample = || loop {{
            let mut l = [next(), next(), next(), next()];
            l[3] &= 0x3fff_ffff_ffff_ffff;
            let v = U256(l);
            if lt(&v, &Q) {{ return v; }}
        }};
        for _ in 0..256 {{
            check_pair(sample(), sample());
        }}
    }}
}}

extern "C" {{
    fn memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8;
    fn memset(dst: *mut u8, byte: i32, n: usize) -> *mut u8;
    fn memmove(dst: *mut u8, src: *const u8, n: usize) -> *mut u8;
    fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32;
    fn bcmp(a: *const u8, b: *const u8, n: usize) -> i32;
    fn native_keccak256(bytes: *const u8, len: usize, output: *mut u8);
}}

const OUTPUT_START: usize = {output_start};
const PHASE: usize = {output_start} + {output_size} - 8;

static EXPECTED_KECCAK: &[(usize, [u8; 32])] = &[
{expected_table}];

global_asm!(
    ".section .text.start,\"ax\",@progbits",
    ".option norvc",
    ".option norelax",
    ".globl _start",
    "_start:",
    "lla sp, __stack_top",
    "andi sp, sp, -16",
    "lla gp, __global_pointer$",
    "call selftest_main",
    "ebreak",
    "1: jal zero, 1b",
);

#[panic_handler]
fn panic(_info: &PanicInfo<'_>) -> ! {{
    unsafe {{ asm!("ebreak", options(nomem, nostack)) }};
    loop {{}}
}}

fn fill_pattern(buf: &mut [u8], seed: u8) {{
    let mut i = 0;
    while i < buf.len() {{
        buf[i] = (i as u8).wrapping_mul(31).wrapping_add(seed);
        i += 1;
    }}
}}

fn verify_mem() {{
    let mut src_buf = [0u8; 2080];
    let mut dst_buf = [0u8; 2080];
    fill_pattern(&mut src_buf, 7);

    let large = [511usize, 512, 513, 519, 520, 1023, 1024, 1025, 1031, 1032, 2048, 2055];
    let mut idx = 0usize;
    while idx < 301 + large.len() {{
        let n = if idx < 301 {{ idx }} else {{ large[idx - 301] }};
        let mut dst_at = 0usize;
        while dst_at < 8 {{
            let mut src_at = 0usize;
            while src_at < 8 {{
                let total = dst_at + n + 8;
                let mut i = 0;
                while i < total {{
                    dst_buf[i] = 0x5au8;
                    i += 1;
                }}
                let d_ptr = unsafe {{ dst_buf.as_mut_ptr().add(dst_at) }};
                let s_ptr = unsafe {{ src_buf.as_ptr().add(src_at) }};
                let ret = unsafe {{ memcpy(black_box(d_ptr), black_box(s_ptr), black_box(n)) }};
                assert_eq!(ret, d_ptr);
                let mut j = 0;
                while j < dst_at {{ assert_eq!(dst_buf[j], 0x5a); j += 1; }}
                let mut j = 0;
                while j < n {{ assert_eq!(dst_buf[dst_at + j], src_buf[src_at + j]); j += 1; }}
                let mut j = dst_at + n;
                while j < total {{ assert_eq!(dst_buf[j], 0x5a); j += 1; }}
                src_at += 1;
            }}
            for byte in [0u8, 0xa5] {{
                let total = dst_at + n + 8;
                let mut i = 0;
                while i < total {{ dst_buf[i] = 0x5au8; i += 1; }}
                let d_ptr = unsafe {{ dst_buf.as_mut_ptr().add(dst_at) }};
                let ret = unsafe {{ memset(black_box(d_ptr), black_box(i32::from(byte)), black_box(n)) }};
                assert_eq!(ret, d_ptr);
                let mut j = 0;
                while j < dst_at {{ assert_eq!(dst_buf[j], 0x5a); j += 1; }}
                let mut j = 0;
                while j < n {{ assert_eq!(dst_buf[dst_at + j], byte); j += 1; }}
                let mut j = dst_at + n;
                while j < total {{ assert_eq!(dst_buf[j], 0x5a); j += 1; }}
            }}
            dst_at += 1;
        }}
        idx += 1;
    }}

    let move_lens = [0usize, 1, 2, 3, 4, 7, 8, 15, 16, 20, 31, 32, 33, 63, 64, 65, 128, 300, 1025];
    let mut mv_buf = [0u8; 2100];
    let mut mv_ref = [0u8; 2100];
    for &n in &move_lens {{
        for &(src_at, dst_at) in &[(0usize, 0), (0, 3), (3, 0), (7, 1), (1, 7), (0, 32), (32, 0), (5, n + 7), (n + 7, 5)] {{
            let total = src_at.max(dst_at) + n + 8;
            fill_pattern(&mut mv_buf[..total], 13);
            let mut i = 0;
            while i < total {{ mv_ref[i] = mv_buf[i]; i += 1; }}
            let d_ptr = unsafe {{ mv_buf.as_mut_ptr().add(dst_at) }};
            let s_ptr = unsafe {{ mv_buf.as_ptr().add(src_at) }};
            let ret = unsafe {{ memmove(black_box(d_ptr), black_box(s_ptr), black_box(n)) }};
            assert_eq!(ret, d_ptr);
            let mut j = 0;
            while j < n {{ assert_eq!(mv_buf[dst_at + j], mv_ref[src_at + j]); j += 1; }}
            let mut j = 0;
            while j < dst_at {{ assert_eq!(mv_buf[j], mv_ref[j]); j += 1; }}
            let mut j = dst_at + n;
            while j < total {{ assert_eq!(mv_buf[j], mv_ref[j]); j += 1; }}
        }}
    }}

    let mut a_cmp = [0u8; 48];
    let mut b_cmp = [0u8; 48];
    fill_pattern(&mut a_cmp, 5);
    for &n in &[0usize, 1, 2, 3, 4, 7, 8, 9, 15, 16, 17, 24, 31, 32, 33] {{
        let mut i = 0;
        while i < 48 {{ b_cmp[i] = a_cmp[i]; i += 1; }}
        assert_eq!(unsafe {{ memcmp(black_box(a_cmp.as_ptr()), black_box(b_cmp.as_ptr()), black_box(n)) }}, 0);
        assert_eq!(unsafe {{ bcmp(black_box(a_cmp.as_ptr()), black_box(b_cmp.as_ptr()), black_box(n)) }}, 0);
        let mut k = 0;
        while k < n {{
            b_cmp[k] = a_cmp[k].wrapping_add(1);
            let want = i32::from(a_cmp[k]) - i32::from(b_cmp[k]);
            assert_eq!(unsafe {{ memcmp(black_box(a_cmp.as_ptr()), black_box(b_cmp.as_ptr()), black_box(n)) }}, want);
            assert_ne!(unsafe {{ bcmp(black_box(a_cmp.as_ptr()), black_box(b_cmp.as_ptr()), black_box(n)) }}, 0);
            b_cmp[k] = a_cmp[k];
            k += 1;
        }}
    }}
}}

fn verify_keccak() {{
    let mut msg = [0u8; 560];
    let mut i = 0usize;
    while i < msg.len() {{
        msg[i] = (i as u32).wrapping_mul(167).wrapping_add(13) as u8;
        i += 1;
    }}
    let mut in_buf = [0x3cu8; 584];
    let mut out_buf = [0x5au8; 48];
    for &(len, expected) in EXPECTED_KECCAK {{
        let mut src_at = 0usize;
        while src_at < 8 {{
            let mut k = 0;
            while k < len {{ in_buf[src_at + k] = msg[k]; k += 1; }}
            for &out_at in &[0usize, 3, 7] {{
                let mut m = 0;
                while m < 48 {{ out_buf[m] = 0x5a; m += 1; }}
                unsafe {{
                    native_keccak256(
                        black_box(in_buf.as_ptr().add(src_at)),
                        black_box(len),
                        black_box(out_buf.as_mut_ptr().add(out_at)),
                    );
                }}
                let mut j = 0;
                while j < 32 {{ assert_eq!(out_buf[out_at + j], expected[j]); j += 1; }}
                let mut j = 0;
                while j < out_at {{ assert_eq!(out_buf[j], 0x5a); j += 1; }}
                let mut j = out_at + 32;
                while j < 48 {{ assert_eq!(out_buf[j], 0x5a); j += 1; }}
            }}
            // Exercise constant-length fast-path specialization for 20, 32, and 64.
            if len == 20 || len == 32 || len == 64 {{
                let mut out32 = [0u8; 32];
                unsafe {{
                    match len {{
                        20 => native_keccak256(in_buf.as_ptr().add(src_at), 20, out32.as_mut_ptr()),
                        32 => native_keccak256(in_buf.as_ptr().add(src_at), 32, out32.as_mut_ptr()),
                        _ => native_keccak256(in_buf.as_ptr().add(src_at), 64, out32.as_mut_ptr()),
                    }}
                }}
                assert_eq!(out32, expected);
            }}
            let mut ov = [0x5au8; 584];
            let mut k = 0;
            while k < len {{ ov[src_at + k] = msg[k]; k += 1; }}
            unsafe {{
                let p = ov.as_mut_ptr().add(src_at);
                native_keccak256(black_box(p), black_box(len), black_box(p));
            }}
            let mut j = 0;
            while j < 32 {{ assert_eq!(ov[src_at + j], expected[j]); j += 1; }}
            let mut j = 0;
            while j < src_at {{ assert_eq!(ov[j], 0x5a); j += 1; }}
            src_at += 1;
        }}
    }}
}}

#[no_mangle]
extern "C" fn selftest_main() -> ! {{
    bn254::verify_fq();
    verify_mem();
    verify_keccak();
    unsafe {{
        write_volatile(OUTPUT_START as *mut u64, 0x4d45_4d4b_4543_424e);
        write_volatile(PHASE as *mut u64, 0);
        asm!(".insn i 0x5b, 3, x0, x0, 0", options(nomem, nostack));
    }}
    loop {{}}
}}
"#,
        word_rs = src_dir.join("word.rs").display(),
        mem_rs = src_dir.join("mem.rs").display(),
        keccak_rs = src_dir.join("keccak.rs").display(),
        fq_rs = src_dir.join("crypto/bn254/fq.rs").display(),
    );

    let tmp_dir = std::env::temp_dir().join(format!(
        "jeth-rv64-mem-keccak-selftest-{}",
        std::process::id()
    ));
    let _ = std::fs::remove_dir_all(&tmp_dir);
    std::fs::create_dir_all(&tmp_dir).expect("create temp selftest dir");
    let empty_sysroot = tmp_dir.join("sysroot");
    std::fs::create_dir_all(&empty_sysroot).expect("create empty sysroot dir");
    let stub_rs = tmp_dir.join("revm_precompile.rs");
    let stub_rlib = tmp_dir.join("librevm_precompile.rlib");
    let rs_path = tmp_dir.join("selftest.rs");
    let elf_path = tmp_dir.join("selftest.elf");
    let empty_path = tmp_dir.join("empty.bin");
    std::fs::write(
        &stub_rs,
        "#![no_std]\n#[derive(Debug, PartialEq, Eq)]\npub enum PrecompileHalt { Bn254FieldPointNotAMember }\n",
    )
    .expect("write revm_precompile stub");
    std::fs::write(&rs_path, driver_src).expect("write selftest driver");
    std::fs::write(&empty_path, []).expect("write empty advice file");

    let rustc = std::env::var_os("RUSTC")
        .map(PathBuf::from)
        .unwrap_or_else(|| PathBuf::from("rustc"));
    let real_sysroot = String::from_utf8(
        Command::new(&rustc)
            .args(["--print", "sysroot"])
            .output()
            .expect("query rustc sysroot")
            .stdout,
    )
    .expect("UTF-8 sysroot");
    let host_triple = String::from_utf8(
        Command::new(&rustc)
            .args(["-vV"])
            .output()
            .expect("query rustc -vV")
            .stdout,
    )
    .expect("UTF-8 rustc -vV")
    .lines()
    .find_map(|line| line.strip_prefix("host: "))
    .expect("host triple in rustc -vV")
    .trim()
    .to_string();
    let rust_lld = PathBuf::from(real_sysroot.trim())
        .join("lib/rustlib")
        .join(&host_triple)
        .join("bin/rust-lld");

    let stub_compile = Command::new(&rustc)
        .arg("--sysroot")
        .arg(&empty_sysroot)
        .args([
            "--edition",
            "2021",
            "--crate-type",
            "rlib",
            "--crate-name",
            "revm_precompile",
            "--target",
            "riscv64imac-unknown-none-elf",
            "-C",
            "opt-level=3",
            "-C",
            "panic=abort",
            "-C",
            "target-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr,+unaligned-scalar-mem,+relax",
        ])
        .arg("-L")
        .arg(format!("dependency={}", deps_dir.display()))
        .arg("--extern")
        .arg(format!("core={}", core_rlib.display()))
        .arg("--extern")
        .arg(format!("compiler_builtins={}", cb_rlib.display()))
        .arg("-o")
        .arg(&stub_rlib)
        .arg(&stub_rs)
        .output()
        .expect("invoke rustc for revm_precompile stub");
    assert!(
        stub_compile.status.success(),
        "RV64 revm_precompile stub compile failed:\n{}",
        String::from_utf8_lossy(&stub_compile.stderr)
    );

    let compile = Command::new(&rustc)
        .arg("--sysroot")
        .arg(&empty_sysroot)
        .args([
            "--edition",
            "2021",
            "--crate-type",
            "bin",
            "--target",
            "riscv64imac-unknown-none-elf",
            "--cfg",
            "feature=\"custom0-keccak\"",
            "-C",
            "opt-level=3",
            "-C",
            "panic=abort",
            "-C",
            "target-feature=+m,-a,-c,-zca,-zaamo,-zalrsc,-f,-d,-zicsr,+unaligned-scalar-mem,+relax",
            "-C",
            "relocation-model=static",
            "-C",
            "code-model=medium",
            "-C",
            &format!("linker={}", rust_lld.display()),
            "-C",
            "linker-flavor=ld.lld",
            "-C",
            &format!("link-arg=-T{}", link_ld.display()),
            "-C",
            "link-arg=--nmagic",
            "-C",
            &format!("link-arg=--defsym=__jeth_ram_start={ram_start}"),
            "-C",
            &format!("link-arg=--defsym=__jeth_stack_canary_size={stack_canary_size}"),
            "-C",
            &format!("link-arg=--defsym=__jeth_stack_size={stack_size}"),
            "-A",
            "dead_code",
            "-A",
            "unused_imports",
            "-A",
            "unused_unsafe",
        ])
        .arg("-L")
        .arg(format!("dependency={}", deps_dir.display()))
        .arg("--extern")
        .arg(format!("core={}", core_rlib.display()))
        .arg("--extern")
        .arg(format!("compiler_builtins={}", cb_rlib.display()))
        .arg("--extern")
        .arg(format!("revm_precompile={}", stub_rlib.display()))
        .arg("-o")
        .arg(&elf_path)
        .arg(&rs_path)
        .output()
        .expect("invoke rustc for RV64 selftest");
    assert!(
        compile.status.success(),
        "RV64 selftest compile failed:\nstdout: {}\nstderr: {}",
        String::from_utf8_lossy(&compile.stdout),
        String::from_utf8_lossy(&compile.stderr)
    );

    let output = Command::new(&scout)
        .arg(&elf_path)
        .args([
            "--producer",
            "interpreter",
            "--log-t",
            "26",
            "--profile-mask",
            "63",
            "--jeth",
        ])
        .arg(&empty_path)
        .output()
        .expect("run RV64 mem/keccak/bn254 selftest in emulator");
    let _ = std::fs::remove_dir_all(&tmp_dir);

    assert!(
        output.status.success(),
        "RV64 mem/keccak/bn254 selftest failed ({:?}):\nstdout: {}\nstderr: {}",
        output.status.code(),
        String::from_utf8_lossy(&output.stdout),
        String::from_utf8_lossy(&output.stderr)
    );
    let stdout = String::from_utf8(output.stdout).expect("UTF-8 emulator output");
    assert!(
        stdout.contains("\"rows\":") && stdout.contains("\"chunks\":"),
        "unexpected emulator output: {stdout}"
    );
}
