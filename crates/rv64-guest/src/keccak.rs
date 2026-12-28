//! Keccak-256 for alloy's `native-keccak` hook on binary Jolt's Xkeccak
//! sponge instructions: `KECCAKF` permutes the 25 lanes at `a0`, and
//! `KECCAKF_XOR` first XORs the 17 rate lanes at `a1` into them. Both
//! pointers must be 8-aligned (`specs/binary-jolt-port-calls.md` §4 in
//! binary-jolt). The guest never uses the 64-byte short-hash instructions:
//! a chunk that mixes both Keccak partitions proves them over a doubled
//! joint domain (`specs/binary-jolt-chunk-caps.md`).
//!
//! Message bytes are read with unaligned loads, which Zicclsm makes one row
//! each, and never past the end of the message.

#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
use crate::word::{load, load1, load2, load4, store};
#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
use core::mem::MaybeUninit;

#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
const RATE: usize = 136;
#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
const RATE_LANES: usize = RATE / 8;
#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
const LANES: usize = 25;
#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
const LAST_PAD: u64 = 1 << 63;

#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
macro_rules! lanes {
    ($i:ident in [$($n:literal)*] $body:block) => {
        $({
            const $i: usize = $n;
            $body
        })*
    };
}

#[cfg(all(test, target_arch = "riscv64", not(feature = "custom0-keccak")))]
#[inline(always)]
unsafe fn permute(state: *mut u64) {
    // SAFETY: `state` is 25 writable, 8-aligned lanes.
    unsafe { core::arch::asm!(".word 0xc200000b", in("a0") state, options(nostack)) };
}

#[cfg(all(test, target_arch = "riscv64", not(feature = "custom0-keccak")))]
#[inline(always)]
unsafe fn absorb(state: *mut u64, block: *const u8) {
    // SAFETY: `state` is 25 writable lanes and `block` 17 readable lanes,
    // both 8-aligned.
    unsafe {
        core::arch::asm!(".word 0xc200100b", in("a0") state, in("a1") block, options(nostack))
    };
}

#[cfg(not(target_arch = "riscv64"))]
unsafe fn permute(state: *mut u64) {
    // SAFETY: `state` is 25 writable, 8-aligned lanes.
    let lanes = unsafe { &mut *state.cast::<[u64; LANES]>() };
    keccak::Keccak::new().with_f1600(|f| f(lanes));
}

#[cfg(not(target_arch = "riscv64"))]
unsafe fn absorb(state: *mut u64, block: *const u8) {
    // SAFETY: as on riscv64; the ranges do not overlap.
    unsafe {
        let block = block.cast::<u64>();
        for i in 0..RATE_LANES {
            *state.add(i) ^= *block.add(i);
        }
        permute(state);
    }
}

#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
#[inline(always)]
unsafe fn write_lane<const LANE: usize>(buf: *mut u64, v: u64) {
    // SAFETY: `buf` points to an 8-aligned stack buffer with `LANE` in bounds.
    unsafe { buf.add(LANE).write_volatile(v) };
}

#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
#[inline(always)]
unsafe fn absorb_blocks(state: *mut u64, mut p: *const u8, mut rem: usize) -> (*const u8, usize) {
    // SAFETY: `state` is 25 writable 8-aligned lanes and `p` is 8-aligned and
    // readable for `rem >= RATE` bytes.
    unsafe {
        while rem >= RATE {
            absorb(state, p);
            (p, rem) = (p.add(RATE), rem - RATE);
        }
    }
    (p, rem)
}

#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
#[inline(always)]
unsafe fn load_neg8(p: *const u8) -> u64 {
    // SAFETY: the caller passes a pointer readable at `p - 8..p`.
    unsafe { load::<0>(p.sub(8)) }
}

#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
#[inline(always)]
unsafe fn copy_block(dst: *mut u64, src: *const u8) {
    // SAFETY: `dst` holds 17 lanes and `src` is readable for 136 bytes.
    unsafe {
        lanes!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16] {
            write_lane::<I>(dst, load::<{ 8 * I }>(src));
        });
    }
}

#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
macro_rules! final_block_words {
    ($dst:expr, $src:expr, $tail:expr, $words:literal) => {{
        const WORDS: usize = $words;
        let (dst, src, tail): (*mut u64, *const u8, u64) = ($dst, $src, $tail);
        lanes!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16] {
            if I < WORDS {
                write_lane::<I>(dst, load::<{ 8 * I }>(src));
            } else if I == WORDS {
                let lane = if I == RATE_LANES - 1 {
                    tail | LAST_PAD
                } else {
                    tail
                };
                write_lane::<I>(dst, lane);
            } else if I < RATE_LANES - 1 {
                write_lane::<I>(dst, 0);
            } else {
                write_lane::<I>(dst, LAST_PAD);
            }
        });
    }};
}

/// The padded final block for a length known only at run time: the `rem <
/// 136` message bytes at `src`, then Keccak's pad10*1.
#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
#[inline(always)]
unsafe fn final_block(dst: *mut u64, src: *const u8, rem: usize) {
    debug_assert!(rem < RATE);
    // SAFETY: `dst` holds 17 lanes and `src` is readable for `rem` bytes;
    // every load stays within `src[..rem]`. Because `rem < RATE` (136),
    // `rem >> 3` is in `0..=16`.
    unsafe {
        let words = rem >> 3;
        if words == 0 {
            let tail = if rem == 0 {
                1
            } else {
                let low = match rem {
                    1 => load1::<0>(src),
                    2 | 3 => load2::<0>(src) | (load2::<0>(src.add(rem - 2)) << (8 * (rem - 2))),
                    _ => load4::<0>(src) | (load4::<0>(src.add(rem - 4)) << (8 * (rem - 4))),
                };
                low | (1u64 << (8 * rem))
            };
            final_block_words!(dst, src, tail, 0);
            return;
        }
        let bytes = rem & 7;
        let tail = if bytes == 0 {
            1
        } else {
            let shift = 8 * bytes;
            load_neg8(src.add(rem)).wrapping_shr(shift.wrapping_neg() as u32) | (1u64 << shift)
        };
        match words {
            1 => final_block_words!(dst, src, tail, 1),
            2 => final_block_words!(dst, src, tail, 2),
            3 => final_block_words!(dst, src, tail, 3),
            4 => final_block_words!(dst, src, tail, 4),
            5 => final_block_words!(dst, src, tail, 5),
            6 => final_block_words!(dst, src, tail, 6),
            7 => final_block_words!(dst, src, tail, 7),
            8 => final_block_words!(dst, src, tail, 8),
            9 => final_block_words!(dst, src, tail, 9),
            10 => final_block_words!(dst, src, tail, 10),
            11 => final_block_words!(dst, src, tail, 11),
            12 => final_block_words!(dst, src, tail, 12),
            13 => final_block_words!(dst, src, tail, 13),
            14 => final_block_words!(dst, src, tail, 14),
            15 => final_block_words!(dst, src, tail, 15),
            16 => final_block_words!(dst, src, tail, 16),
            _ => core::hint::unreachable_unchecked(),
        }
    }
}

/// Keccak-256 of the `len` bytes at `src`, written to the 32 bytes at `out`.
/// Neither pointer needs any alignment. `out` is written only after the
/// whole message has been read, so the two ranges may overlap.
#[cfg(any(test, not(all(target_arch = "riscv64", feature = "custom0-keccak"))))]
#[inline(always)]
pub(crate) unsafe fn keccak256(src: *const u8, len: usize, out: *mut u8) {
    let mut state = MaybeUninit::<[u64; LANES]>::uninit();
    let state = state.as_mut_ptr().cast::<u64>();
    // SAFETY: `state` (and `block` on the multi-block path) are local and
    // 8-aligned, and `src` is readable for `len` bytes; every access stays in bounds.
    unsafe {
        lanes!(I in [17 18 19 20 21 22 23 24] {
            write_lane::<I>(state, 0);
        });
        if len < RATE {
            if len == 64 {
                final_block_words!(state, src, 1, 8);
            } else if len == 32 {
                final_block_words!(state, src, 1, 4);
            } else if len == 20 {
                let tail = load4::<16>(src) | (1u64 << 32);
                final_block_words!(state, src, tail, 2);
            } else {
                final_block(state, src, len);
            }
            permute(state);
        } else {
            let mut block = MaybeUninit::<[u64; RATE_LANES]>::uninit();
            let block = block.as_mut_ptr().cast::<u64>();
            let mut p = src;
            let mut rem = len;
            if (p as usize).is_multiple_of(8) {
                lanes!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16] {
                    write_lane::<I>(state, 0);
                });
                (p, rem) = absorb_blocks(state, p, rem);
            } else {
                copy_block(state, p);
                permute(state);
                (p, rem) = (p.add(RATE), rem - RATE);
                while rem >= RATE {
                    copy_block(block, p);
                    absorb(state, block.cast());
                    (p, rem) = (p.add(RATE), rem - RATE);
                }
            }
            final_block(block, p, rem);
            absorb(state, block.cast());
        }
        lanes!(I in [0 1 2 3] {
            store::<{ 8 * I }>(out, state.add(I).read_volatile());
        });
    }
}

#[cfg(all(target_arch = "riscv64", feature = "custom0-keccak"))]
mod symbols {
    use core::arch::{asm, global_asm};

    // Out-of-line RV64IM Keccak-256 helpers over binary Jolt's `KECCAKF`
    // (0xc200000b) and `KECCAKF_XOR` (0xc200100b). `jeth_keccak256_short`
    // (`len < 136`) allocates only a 208-byte 16-aligned frame for `state[25]`;
    // `jeth_keccak256_multi` (`len >= 136`) allocates 336 bytes for `state[25]`
    // (0..200) and `block[17]` (200..336). Every `KECCAKF`/`KECCAKF_XOR`
    // receives strictly 8-aligned `a0`/`a1`, reads stay strictly inside
    // `bytes[0..len)`, and `output` is written only after the final permutation
    // so `output` may overlap `bytes`. Computed jump ladders enforce fixed
    // 4-byte instructions with `.option norvc` and `.option norelax` and
    // assemble-time `.if` checks.
    global_asm!(
        ".section .text.jeth_keccak256_short,\"ax\",@progbits",
        ".balign 4",
        ".option push",
        ".option norvc",
        ".option norelax",
        ".globl jeth_keccak256_short",
        ".type jeth_keccak256_short, @function",
        "jeth_keccak256_short:",
        "addi sp, sp, -208",
        "sd zero, 136(sp)",
        "sd zero, 144(sp)",
        "sd zero, 152(sp)",
        "sd zero, 160(sp)",
        "sd zero, 168(sp)",
        "sd zero, 176(sp)",
        "sd zero, 184(sp)",
        "sd zero, 192(sp)",
        "li t6, 1",
        "andi t0, a1, -8",
        "beqz t0, .Lkeccak_s_lt8",
        "andi t3, a1, 7",
        "li t2, 1",
        "beqz t3, .Lk1_tail_ready",
        "add t4, a0, a1",
        "ld t4, -8(t4)",
        "slli t3, t3, 3",
        "sub t5, zero, t3",
        "srl t4, t4, t5",
        "sll t2, t6, t3",
        "or t2, t2, t4",
        ".Lk1_tail_ready:",
        "1: auipc t1, 0",
        "sub t1, t1, t0",
        "jalr x0, 140(t1)",
        ".set _k1_off, 120",
        ".rept 16",
        "ld t4, _k1_off(a0)",
        "sd t4, _k1_off(sp)",
        ".set _k1_off, _k1_off - 8",
        ".endr",
        ".Lk1_copy_done:",
        ".if (.Lk1_copy_done - 1b) != 140",
        ".error \"keccak 1-block copy ladder stride mismatch\"",
        ".endif",
        "li t4, 128",
        "beq t0, t4, .Lk1_w16",
        "add t4, sp, t0",
        "sd t2, 0(t4)",
        "srli t5, t0, 1",
        "2: auipc t1, 0",
        "add t1, t1, t5",
        "jalr x0, 12(t1)",
        ".set _k1_zoff, 8",
        ".rept 15",
        "sd zero, _k1_zoff(sp)",
        ".set _k1_zoff, _k1_zoff + 8",
        ".endr",
        ".Lk1_zero_done:",
        ".if (.Lk1_zero_done - 2b) != 72",
        ".error \"keccak 1-block zero ladder stride mismatch\"",
        ".endif",
        "slli t4, t6, 63",
        "sd t4, 128(sp)",
        ".Lkeccak_s_perm:",
        "mv a0, sp",
        ".word 0xc200000b",
        "ld t4, 0(sp)",
        "sd t4, 0(a2)",
        "ld t4, 8(sp)",
        "sd t4, 8(a2)",
        "ld t4, 16(sp)",
        "sd t4, 16(a2)",
        "ld t4, 24(sp)",
        "sd t4, 24(a2)",
        "addi sp, sp, 208",
        "ret",
        ".Lk1_w16:",
        "slli t4, t6, 63",
        "or t2, t2, t4",
        "sd t2, 128(sp)",
        "j .Lkeccak_s_perm",
        ".Lkeccak_s_lt8:",
        "li t2, 1",
        "beqz a1, .Lk1_tail_ready",
        "li t3, 4",
        "bgeu a1, t3, .Lk1_lt8_4_7",
        "bne a1, t6, .Lk1_lt8_2_3",
        "lbu t2, 0(a0)",
        "ori t2, t2, 0x100",
        "j .Lk1_tail_ready",
        ".Lk1_lt8_2_3:",
        "lhu t2, 0(a0)",
        "add t4, a0, a1",
        "lhu t5, -2(t4)",
        "addi t4, a1, -2",
        "slli t4, t4, 3",
        "sll t5, t5, t4",
        "or t2, t2, t5",
        "j .Lk1_lt8_pad",
        ".Lk1_lt8_4_7:",
        "lwu t2, 0(a0)",
        "add t4, a0, a1",
        "lwu t5, -4(t4)",
        "addi t4, a1, -4",
        "slli t4, t4, 3",
        "sll t5, t5, t4",
        "or t2, t2, t5",
        ".Lk1_lt8_pad:",
        "slli t4, a1, 3",
        "sll t5, t6, t4",
        "or t2, t2, t5",
        "j .Lk1_tail_ready",
        ".size jeth_keccak256_short, .-jeth_keccak256_short",
        ".section .text.jeth_keccak256_multi,\"ax\",@progbits",
        ".balign 4",
        ".globl jeth_keccak256_multi",
        ".type jeth_keccak256_multi, @function",
        "jeth_keccak256_multi:",
        "addi sp, sp, -336",
        "sd zero, 136(sp)",
        "sd zero, 144(sp)",
        "sd zero, 152(sp)",
        "sd zero, 160(sp)",
        "sd zero, 168(sp)",
        "sd zero, 176(sp)",
        "sd zero, 184(sp)",
        "sd zero, 192(sp)",
        "add t0, a0, a1",
        "addi t1, t0, -136",
        "andi t2, a0, 7",
        "bnez t2, .Lkeccak_m_unaligned",
        ".set _km_z, 0",
        ".rept 17",
        "sd zero, _km_z(sp)",
        ".set _km_z, _km_z + 8",
        ".endr",
        "mv a1, a0",
        "mv a0, sp",
        ".Lkeccak_m_aligned_loop:",
        ".word 0xc200100b",
        "addi a1, a1, 136",
        "bgeu t1, a1, .Lkeccak_m_aligned_loop",
        "mv a3, a1",
        "addi a1, sp, 200",
        ".Lkeccak_m_final:",
        "sub a4, t0, a3",
        "li t2, 124",
        "bne a4, t2, .Lkeccak_m_final_gen",
        ".set _km_c, 0",
        ".rept 15",
        "ld t4, _km_c(a3)",
        "sd t4, _km_c(a1)",
        ".set _km_c, _km_c + 8",
        ".endr",
        "lwu t4, 120(a3)",
        "li t5, 1",
        "slli t5, t5, 32",
        "or t4, t4, t5",
        "sd t4, 120(a1)",
        "slli t5, t5, 31",
        "sd t5, 128(a1)",
        ".Lkeccak_m_absorb_done:",
        ".word 0xc200100b",
        "ld t4, 0(sp)",
        "sd t4, 0(a2)",
        "ld t4, 8(sp)",
        "sd t4, 8(a2)",
        "ld t4, 16(sp)",
        "sd t4, 16(a2)",
        "ld t4, 24(sp)",
        "sd t4, 24(a2)",
        "addi sp, sp, 336",
        "ret",
        ".Lkeccak_m_final_gen:",
        // len >= 136 guarantees `t0 - 8 >= bytes`, so `ld -8(t0)` is always in
        // bounds for every nonzero `rem & 7`, including `1 <= rem <= 7`.
        "andi t3, a4, 7",
        "li t6, 1",
        "mv t2, t6",
        "beqz t3, .Lkm_tail_ready",
        "ld t4, -8(t0)",
        "slli t3, t3, 3",
        "sub t5, zero, t3",
        "srl t4, t4, t5",
        "sll t2, t6, t3",
        "or t2, t2, t4",
        ".Lkm_tail_ready:",
        "andi t5, a4, -8",
        "3: auipc t1, 0",
        "sub t1, t1, t5",
        "jalr x0, 140(t1)",
        ".set _km_off, 120",
        ".rept 16",
        "ld t4, _km_off(a3)",
        "sd t4, _km_off(a1)",
        ".set _km_off, _km_off - 8",
        ".endr",
        ".Lkm_copy_done:",
        ".if (.Lkm_copy_done - 3b) != 140",
        ".error \"keccak multi-block copy ladder stride mismatch\"",
        ".endif",
        "li t4, 128",
        "beq t5, t4, .Lkm_w16",
        "add t4, a1, t5",
        "sd t2, 0(t4)",
        "srli t4, t5, 1",
        "4: auipc t1, 0",
        "add t1, t1, t4",
        "jalr x0, 12(t1)",
        ".set _km_zoff, 8",
        ".rept 15",
        "sd zero, _km_zoff(a1)",
        ".set _km_zoff, _km_zoff + 8",
        ".endr",
        ".Lkm_zero_done:",
        ".if (.Lkm_zero_done - 4b) != 72",
        ".error \"keccak multi-block zero ladder stride mismatch\"",
        ".endif",
        "slli t4, t6, 63",
        "sd t4, 128(a1)",
        "j .Lkeccak_m_absorb_done",
        ".Lkm_w16:",
        "slli t4, t6, 63",
        "or t2, t2, t4",
        "sd t2, 128(a1)",
        "j .Lkeccak_m_absorb_done",
        ".Lkeccak_m_unaligned:",
        ".set _km_u, 0",
        ".rept 17",
        "ld t4, _km_u(a0)",
        "sd t4, _km_u(sp)",
        ".set _km_u, _km_u + 8",
        ".endr",
        "mv a3, a0",
        "mv a0, sp",
        ".word 0xc200000b",
        "addi a3, a3, 136",
        "addi a1, sp, 200",
        "bltu t1, a3, .Lkeccak_m_final",
        ".Lkeccak_m_unaligned_loop:",
        ".set _km_u, 0",
        ".rept 17",
        "ld t4, _km_u(a3)",
        "sd t4, _km_u(a1)",
        ".set _km_u, _km_u + 8",
        ".endr",
        ".word 0xc200100b",
        "addi a3, a3, 136",
        "bgeu t1, a3, .Lkeccak_m_unaligned_loop",
        "j .Lkeccak_m_final",
        ".size jeth_keccak256_multi, .-jeth_keccak256_multi",
        ".option pop",
    );

    extern "C" {
        fn jeth_keccak256_short(bytes: *const u8, len: usize, output: *mut u8);
        fn jeth_keccak256_multi(bytes: *const u8, len: usize, output: *mut u8);
    }

    #[inline(always)]
    unsafe fn keccak256_64(bytes: *const u8, output: *mut u8) {
        // SAFETY: `bytes` is readable for 64 bytes and `output` writable for 32;
        // `sp` is 16-aligned by the RV64 ABI, so `sp - 208` is 8-aligned for
        // `KECCAKF` and restored before returning; `output` is written last.
        unsafe {
            asm!(
                "addi sp, sp, -208",
                "ld {t}, 0(a0)",
                "sd {t}, 0(sp)",
                "ld {t}, 8(a0)",
                "sd {t}, 8(sp)",
                "ld {t}, 16(a0)",
                "sd {t}, 16(sp)",
                "ld {t}, 24(a0)",
                "sd {t}, 24(sp)",
                "ld {t}, 32(a0)",
                "sd {t}, 32(sp)",
                "ld {t}, 40(a0)",
                "sd {t}, 40(sp)",
                "ld {t}, 48(a0)",
                "sd {t}, 48(sp)",
                "ld {t}, 56(a0)",
                "sd {t}, 56(sp)",
                "li {t}, 1",
                "sd {t}, 64(sp)",
                "sd zero, 72(sp)",
                "sd zero, 80(sp)",
                "sd zero, 88(sp)",
                "sd zero, 96(sp)",
                "sd zero, 104(sp)",
                "sd zero, 112(sp)",
                "sd zero, 120(sp)",
                "slli {t}, {t}, 63",
                "sd {t}, 128(sp)",
                "sd zero, 136(sp)",
                "sd zero, 144(sp)",
                "sd zero, 152(sp)",
                "sd zero, 160(sp)",
                "sd zero, 168(sp)",
                "sd zero, 176(sp)",
                "sd zero, 184(sp)",
                "sd zero, 192(sp)",
                "mv a0, sp",
                ".word 0xc200000b",
                "ld {t}, 0(sp)",
                "sd {t}, 0({dst})",
                "ld {t}, 8(sp)",
                "sd {t}, 8({dst})",
                "ld {t}, 16(sp)",
                "sd {t}, 16({dst})",
                "ld {t}, 24(sp)",
                "sd {t}, 24({dst})",
                "addi sp, sp, 208",
                inout("a0") bytes => _,
                dst = in(reg) output,
                t = out(reg) _,
            );
        }
    }

    #[inline(always)]
    unsafe fn keccak256_32(bytes: *const u8, output: *mut u8) {
        // SAFETY: `bytes` is readable for 32 bytes and `output` writable for 32;
        // `sp - 208` is 8-aligned for `KECCAKF` and restored before returning.
        unsafe {
            asm!(
                "addi sp, sp, -208",
                "ld {t}, 0(a0)",
                "sd {t}, 0(sp)",
                "ld {t}, 8(a0)",
                "sd {t}, 8(sp)",
                "ld {t}, 16(a0)",
                "sd {t}, 16(sp)",
                "ld {t}, 24(a0)",
                "sd {t}, 24(sp)",
                "li {t}, 1",
                "sd {t}, 32(sp)",
                "sd zero, 40(sp)",
                "sd zero, 48(sp)",
                "sd zero, 56(sp)",
                "sd zero, 64(sp)",
                "sd zero, 72(sp)",
                "sd zero, 80(sp)",
                "sd zero, 88(sp)",
                "sd zero, 96(sp)",
                "sd zero, 104(sp)",
                "sd zero, 112(sp)",
                "sd zero, 120(sp)",
                "slli {t}, {t}, 63",
                "sd {t}, 128(sp)",
                "sd zero, 136(sp)",
                "sd zero, 144(sp)",
                "sd zero, 152(sp)",
                "sd zero, 160(sp)",
                "sd zero, 168(sp)",
                "sd zero, 176(sp)",
                "sd zero, 184(sp)",
                "sd zero, 192(sp)",
                "mv a0, sp",
                ".word 0xc200000b",
                "ld {t}, 0(sp)",
                "sd {t}, 0({dst})",
                "ld {t}, 8(sp)",
                "sd {t}, 8({dst})",
                "ld {t}, 16(sp)",
                "sd {t}, 16({dst})",
                "ld {t}, 24(sp)",
                "sd {t}, 24({dst})",
                "addi sp, sp, 208",
                inout("a0") bytes => _,
                dst = in(reg) output,
                t = out(reg) _,
            );
        }
    }

    #[inline(always)]
    unsafe fn keccak256_20(bytes: *const u8, output: *mut u8) {
        // SAFETY: `bytes` is readable for 20 bytes and `output` writable for 32;
        // `sp - 208` is 8-aligned for `KECCAKF` and restored before returning.
        unsafe {
            asm!(
                "addi sp, sp, -208",
                "ld {t}, 0(a0)",
                "sd {t}, 0(sp)",
                "ld {t}, 8(a0)",
                "sd {t}, 8(sp)",
                "lwu {t}, 16(a0)",
                "li {u}, 1",
                "slli {u}, {u}, 32",
                "or {t}, {t}, {u}",
                "sd {t}, 16(sp)",
                "sd zero, 24(sp)",
                "sd zero, 32(sp)",
                "sd zero, 40(sp)",
                "sd zero, 48(sp)",
                "sd zero, 56(sp)",
                "sd zero, 64(sp)",
                "sd zero, 72(sp)",
                "sd zero, 80(sp)",
                "sd zero, 88(sp)",
                "sd zero, 96(sp)",
                "sd zero, 104(sp)",
                "sd zero, 112(sp)",
                "sd zero, 120(sp)",
                "slli {u}, {u}, 31",
                "sd {u}, 128(sp)",
                "sd zero, 136(sp)",
                "sd zero, 144(sp)",
                "sd zero, 152(sp)",
                "sd zero, 160(sp)",
                "sd zero, 168(sp)",
                "sd zero, 176(sp)",
                "sd zero, 184(sp)",
                "sd zero, 192(sp)",
                "mv a0, sp",
                ".word 0xc200000b",
                "ld {t}, 0(sp)",
                "sd {t}, 0({dst})",
                "ld {t}, 8(sp)",
                "sd {t}, 8({dst})",
                "ld {t}, 16(sp)",
                "sd {t}, 16({dst})",
                "ld {t}, 24(sp)",
                "sd {t}, 24({dst})",
                "addi sp, sp, 208",
                inout("a0") bytes => _,
                dst = in(reg) output,
                t = out(reg) _,
                u = out(reg) _,
            );
        }
    }

    #[no_mangle]
    unsafe extern "C" fn native_keccak256(bytes: *const u8, len: usize, output: *mut u8) {
        // SAFETY: alloy's `native-keccak` contract guarantees `bytes` is
        // readable for `len` bytes and `output` is writable for 32 bytes.
        unsafe {
            if len >= 136 {
                jeth_keccak256_multi(bytes, len, output);
            } else if len == 64 {
                keccak256_64(bytes, output);
            } else if len == 32 {
                keccak256_32(bytes, output);
            } else if len == 20 {
                keccak256_20(bytes, output);
            } else {
                jeth_keccak256_short(bytes, len, output);
            }
        }
    }
}

#[cfg(test)]
mod tests;
