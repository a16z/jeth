//! `memcpy`, `memmove`, `memset`, `memcmp` and `bcmp` on unaligned 8-byte
//! words. Under Zicclsm an unaligned load or store is one trace row, so each
//! call touches only `[0..n)` without aligning `dst` first. `compiler_builtins`
//! copies byte by byte below 16 bytes and shifts words when alignments differ.

use crate::word::{load, load1, load2, load4, load_neg, store, store1, store_neg};
#[cfg(any(test, not(target_arch = "riscv64")))]
use crate::word::{load2_neg, load4_neg, store2, store2_neg, store4, store4_neg};

#[cfg(any(test, not(target_arch = "riscv64")))]
#[inline(always)]
unsafe fn copy16(d: *mut u8, s: *const u8) {
    // SAFETY: caller ensures `d` and `s` are disjoint and valid for 16 bytes.
    unsafe {
        store::<0>(d, load::<0>(s));
        store::<8>(d, load::<8>(s));
    }
}

#[cfg(any(test, not(target_arch = "riscv64")))]
#[inline(always)]
unsafe fn copy32(d: *mut u8, s: *const u8) {
    // SAFETY: caller ensures `d` and `s` are disjoint and valid for 32 bytes.
    unsafe {
        store::<0>(d, load::<0>(s));
        store::<8>(d, load::<8>(s));
        store::<16>(d, load::<16>(s));
        store::<24>(d, load::<24>(s));
    }
}

#[cfg(any(test, not(target_arch = "riscv64")))]
#[inline(always)]
unsafe fn copy64(d: *mut u8, s: *const u8) {
    // SAFETY: caller ensures `d` and `s` are disjoint and valid for 64 bytes.
    unsafe {
        store::<0>(d, load::<0>(s));
        store::<8>(d, load::<8>(s));
        store::<16>(d, load::<16>(s));
        store::<24>(d, load::<24>(s));
        store::<32>(d, load::<32>(s));
        store::<40>(d, load::<40>(s));
        store::<48>(d, load::<48>(s));
        store::<56>(d, load::<56>(s));
    }
}

#[cfg(any(test, not(target_arch = "riscv64")))]
#[inline(always)]
unsafe fn copy128(d: *mut u8, s: *const u8) {
    // SAFETY: caller ensures `d` and `s` are disjoint and valid for 128 bytes.
    unsafe {
        store::<0>(d, load::<0>(s));
        store::<8>(d, load::<8>(s));
        store::<16>(d, load::<16>(s));
        store::<24>(d, load::<24>(s));
        store::<32>(d, load::<32>(s));
        store::<40>(d, load::<40>(s));
        store::<48>(d, load::<48>(s));
        store::<56>(d, load::<56>(s));
        store::<64>(d, load::<64>(s));
        store::<72>(d, load::<72>(s));
        store::<80>(d, load::<80>(s));
        store::<88>(d, load::<88>(s));
        store::<96>(d, load::<96>(s));
        store::<104>(d, load::<104>(s));
        store::<112>(d, load::<112>(s));
        store::<120>(d, load::<120>(s));
    }
}

#[cfg(any(test, not(target_arch = "riscv64")))]
#[inline(always)]
unsafe fn fill16(d: *mut u8, v: u64) {
    // SAFETY: caller ensures `d` is valid for 16 bytes.
    unsafe {
        store::<0>(d, v);
        store::<8>(d, v);
    }
}

#[cfg(any(test, not(target_arch = "riscv64")))]
#[inline(always)]
unsafe fn fill32(d: *mut u8, v: u64) {
    // SAFETY: caller ensures `d` is valid for 32 bytes.
    unsafe {
        store::<0>(d, v);
        store::<8>(d, v);
        store::<16>(d, v);
        store::<24>(d, v);
    }
}

#[cfg(any(test, not(target_arch = "riscv64")))]
#[inline(always)]
unsafe fn fill64(d: *mut u8, v: u64) {
    // SAFETY: caller ensures `d` is valid for 64 bytes.
    unsafe {
        store::<0>(d, v);
        store::<8>(d, v);
        store::<16>(d, v);
        store::<24>(d, v);
        store::<32>(d, v);
        store::<40>(d, v);
        store::<48>(d, v);
        store::<56>(d, v);
    }
}

#[cfg(any(test, not(target_arch = "riscv64")))]
#[inline(always)]
unsafe fn fill128(d: *mut u8, v: u64) {
    // SAFETY: caller ensures `d` is valid for 128 bytes.
    unsafe {
        store::<0>(d, v);
        store::<8>(d, v);
        store::<16>(d, v);
        store::<24>(d, v);
        store::<32>(d, v);
        store::<40>(d, v);
        store::<48>(d, v);
        store::<56>(d, v);
        store::<64>(d, v);
        store::<72>(d, v);
        store::<80>(d, v);
        store::<88>(d, v);
        store::<96>(d, v);
        store::<104>(d, v);
        store::<112>(d, v);
        store::<120>(d, v);
    }
}

/// Copies `n` bytes between non-overlapping ranges.
#[cfg(any(test, not(target_arch = "riscv64")))]
#[inline(always)]
pub(crate) unsafe fn copy(dst: *mut u8, src: *const u8, n: usize) {
    // SAFETY (whole body): `dst` and `src` are valid for `n` bytes and do not
    // overlap, so every access stays within `[0..n)` and earlier stores never
    // alias later loads.
    unsafe {
        if n < 8 {
            if n >= 4 {
                let (se, de) = (src.add(n), dst.add(n));
                store4::<0>(dst, load4::<0>(src));
                store4_neg::<4>(de, load4_neg::<4>(se));
            } else if n >= 2 {
                let (se, de) = (src.add(n), dst.add(n));
                store2::<0>(dst, load2::<0>(src));
                store2_neg::<2>(de, load2_neg::<2>(se));
            } else if n == 1 {
                store1::<0>(dst, load1::<0>(src));
            }
            return;
        }
        if n <= 16 {
            let (se, de) = (src.add(n), dst.add(n));
            store::<0>(dst, load::<0>(src));
            store_neg::<8>(de, load_neg::<8>(se));
            return;
        }
        if n <= 32 {
            let (se, de) = (src.add(n), dst.add(n));
            copy16(dst, src);
            store_neg::<16>(de, load_neg::<16>(se));
            store_neg::<8>(de, load_neg::<8>(se));
            return;
        }
        if n <= 64 {
            let (se, de) = (src.add(n), dst.add(n));
            copy32(dst, src);
            store_neg::<32>(de, load_neg::<32>(se));
            store_neg::<24>(de, load_neg::<24>(se));
            store_neg::<16>(de, load_neg::<16>(se));
            store_neg::<8>(de, load_neg::<8>(se));
            return;
        }
        let mut d = dst;
        let mut s = src;
        let s_end = src.add(n & !127);
        while s != s_end {
            copy128(d, s);
            d = d.add(128);
            s = s.add(128);
        }
        let mut rem = n & 127;
        if rem == 0 {
            return;
        }
        if rem >= 64 {
            copy64(d, s);
            d = d.add(64);
            s = s.add(64);
            rem -= 64;
        }
        if rem >= 32 {
            copy32(d, s);
            d = d.add(32);
            s = s.add(32);
            rem -= 32;
        }
        if rem >= 16 {
            copy16(d, s);
            d = d.add(16);
            s = s.add(16);
            rem -= 16;
        }
        if rem >= 8 {
            store::<0>(d, load::<0>(s));
        }
        if !rem.is_multiple_of(8) {
            store_neg::<8>(dst.add(n), load_neg::<8>(src.add(n)));
        }
    }
}

/// Fills `n` bytes at `dst` with `byte`.
#[cfg(any(test, not(target_arch = "riscv64")))]
#[inline(always)]
pub(crate) unsafe fn fill(dst: *mut u8, byte: u8, n: usize) {
    if n == 0 {
        return;
    }
    let v = if byte == 0 {
        0
    } else {
        u64::from(byte) * 0x0101_0101_0101_0101
    };
    // SAFETY (whole body): `dst` is valid for `n` bytes.
    unsafe {
        if n < 8 {
            if n >= 4 {
                let de = dst.add(n);
                store4::<0>(dst, v);
                store4_neg::<4>(de, v);
            } else if n >= 2 {
                let de = dst.add(n);
                store2::<0>(dst, v);
                store2_neg::<2>(de, v);
            } else {
                store1::<0>(dst, v);
            }
            return;
        }
        if n <= 16 {
            let de = dst.add(n);
            store::<0>(dst, v);
            store_neg::<8>(de, v);
            return;
        }
        if n <= 32 {
            let de = dst.add(n);
            fill16(dst, v);
            store_neg::<16>(de, v);
            store_neg::<8>(de, v);
            return;
        }
        if n <= 64 {
            let de = dst.add(n);
            fill32(dst, v);
            store_neg::<32>(de, v);
            store_neg::<24>(de, v);
            store_neg::<16>(de, v);
            store_neg::<8>(de, v);
            return;
        }
        let mut d = dst;
        let d_end = dst.add(n & !127);
        while d != d_end {
            fill128(d, v);
            d = d.add(128);
        }
        let mut rem = n & 127;
        if rem == 0 {
            return;
        }
        if rem >= 64 {
            fill64(d, v);
            d = d.add(64);
            rem -= 64;
        }
        if rem >= 32 {
            fill32(d, v);
            d = d.add(32);
            rem -= 32;
        }
        if rem >= 16 {
            fill16(d, v);
            d = d.add(16);
            rem -= 16;
        }
        if rem >= 8 {
            store::<0>(d, v);
        }
        if !rem.is_multiple_of(8) {
            store_neg::<8>(dst.add(n), v);
        }
    }
}

/// Copies `n` bytes between ranges that may overlap. Each step reads its
/// chunk before writing it, and the write never lands on source bytes a later
/// step still reads: forward when `dst` precedes `src`, backward otherwise.
#[inline(always)]
pub(crate) unsafe fn copy_overlapping(dst: *mut u8, src: *const u8, n: usize) {
    if (dst as usize).wrapping_sub(src as usize) >= n
        && (src as usize).wrapping_sub(dst as usize) >= n
    {
        #[cfg(target_arch = "riscv64")]
        // SAFETY: the ranges are disjoint; `memcpy` shares the same C contract.
        unsafe {
            symbols::memcpy(dst.cast(), src.cast(), n);
            return;
        }
        #[cfg(not(target_arch = "riscv64"))]
        // SAFETY: the ranges are disjoint.
        return unsafe { copy(dst, src, n) };
    }
    // SAFETY (whole body): both ranges are valid for `n` bytes.
    unsafe {
        if (dst as usize) < (src as usize) {
            let (mut d, mut s) = (dst, src);
            let s_end = src.add(n & !31);
            while s != s_end {
                let (w0, w1, w2, w3) = (load::<0>(s), load::<8>(s), load::<16>(s), load::<24>(s));
                store::<0>(d, w0);
                store::<8>(d, w1);
                store::<16>(d, w2);
                store::<24>(d, w3);
                (d, s) = (d.add(32), s.add(32));
            }
            for _ in 0..(n & 31) / 8 {
                store::<0>(d, load::<0>(s));
                (d, s) = (d.add(8), s.add(8));
            }
            for _ in 0..n % 8 {
                store1::<0>(d, load1::<0>(s));
                (d, s) = (d.add(1), s.add(1));
            }
        } else {
            let (mut d, mut s) = (dst.add(n), src.add(n));
            let s_end = src.add(n & 31);
            while s != s_end {
                let (w3, w2, w1, w0) = (
                    load_neg::<8>(s),
                    load_neg::<16>(s),
                    load_neg::<24>(s),
                    load_neg::<32>(s),
                );
                store_neg::<8>(d, w3);
                store_neg::<16>(d, w2);
                store_neg::<24>(d, w1);
                store_neg::<32>(d, w0);
                (d, s) = (d.sub(32), s.sub(32));
            }
            for _ in 0..(n & 31) / 8 {
                (d, s) = (d.sub(8), s.sub(8));
                store::<0>(d, load::<0>(s));
            }
            for _ in 0..n % 8 {
                (d, s) = (d.sub(1), s.sub(1));
                store1::<0>(d, load1::<0>(s));
            }
        }
    }
}

/// The first byte difference between two unequal little-endian 8-byte words.
#[inline(never)]
fn word_order(mut a: u64, mut b: u64) -> i32 {
    while ((a ^ b) & 0xff) == 0 {
        a >>= 8;
        b >>= 8;
    }
    (a & 0xff) as i32 - (b & 0xff) as i32
}

/// `memcmp` over `n` bytes. Overlapping the last window with the previous
/// one is safe: its first difference is still the first difference overall.
#[inline(always)]
pub(crate) unsafe fn compare(a: *const u8, b: *const u8, n: usize) -> i32 {
    // SAFETY (whole body): `a` and `b` are readable for `n` bytes.
    unsafe {
        if n < 8 {
            for i in 0..n {
                let (x, y) = (load1::<0>(a.add(i)), load1::<0>(b.add(i)));
                if x != y {
                    return x as i32 - y as i32;
                }
            }
            return 0;
        }
        let (mut p, mut q) = (a, b);
        for _ in 0..n / 8 {
            let (wa, wb) = (load::<0>(p), load::<0>(q));
            if wa != wb {
                let d = (wa & 0xff) as i32 - (wb & 0xff) as i32;
                return if d != 0 {
                    d
                } else {
                    word_order(wa >> 8, wb >> 8)
                };
            }
            (p, q) = (p.add(8), q.add(8));
        }
        if !n.is_multiple_of(8) {
            let (wa, wb) = (load::<0>(a.add(n - 8)), load::<0>(b.add(n - 8)));
            if wa != wb {
                return word_order(wa, wb);
            }
        }
        0
    }
}

/// Zero exactly when the `n` bytes at `a` and `b` are equal.
#[inline(always)]
pub(crate) unsafe fn differ(a: *const u8, b: *const u8, n: usize) -> u64 {
    // SAFETY (whole body): `a` and `b` are readable for `n` bytes.
    unsafe {
        if n < 8 {
            return if n >= 4 {
                (load4::<0>(a) ^ load4::<0>(b))
                    | (load4::<0>(a.add(n - 4)) ^ load4::<0>(b.add(n - 4)))
            } else if n >= 2 {
                (load2::<0>(a) ^ load2::<0>(b))
                    | (load2::<0>(a.add(n - 2)) ^ load2::<0>(b.add(n - 2)))
            } else if n == 1 {
                load1::<0>(a) ^ load1::<0>(b)
            } else {
                0
            };
        }
        let (mut p, mut q) = (a, b);
        for _ in 0..n / 8 {
            let d = load::<0>(p) ^ load::<0>(q);
            if d != 0 {
                return d;
            }
            (p, q) = (p.add(8), q.add(8));
        }
        if !n.is_multiple_of(8) {
            return load::<0>(a.add(n - 8)) ^ load::<0>(b.add(n - 8));
        }
        0
    }
}

#[cfg(target_arch = "riscv64")]
mod symbols {
    use core::{arch::global_asm, ffi::c_void};

    // Computed jump ladders require fixed 4-byte RV64IM instructions
    // (`.option norvc` and `.option norelax`); the assembler verifies each
    // ladder's exact byte stride. Every path accesses only `[0..n)` and
    // preserves `a0` as the return value with zero callee-saved spills.
    global_asm!(
        ".section .text.memcpy,\"ax\",@progbits",
        ".balign 4",
        ".option push",
        ".option norvc",
        ".option norelax",
        ".globl memcpy",
        ".type memcpy, @function",
        "memcpy:",
        "addi t0, a2, -8",
        "sltiu t1, t0, 1016",
        "beqz t1, .Lmemcpy_not_mid",
        ".Lmemcpy_mid_enter:",
        "andi t0, t0, -8",
        "1: auipc t1, 0",
        "sub t1, t1, t0",
        "jalr x0, 1020(t1)",
        ".set _mc_off, 1008",
        ".rept 126",
        "ld t2, _mc_off(a1)",
        "sd t2, _mc_off(a0)",
        ".set _mc_off, _mc_off - 8",
        ".endr",
        ".Lmemcpy_mid1:",
        "ld t2, 0(a1)",
        "sd t2, 0(a0)",
        ".if (.Lmemcpy_mid1 - 1b) != 1020",
        ".error \"memcpy ladder stride mismatch\"",
        ".endif",
        "andi t0, a2, 7",
        "bnez t0, .Lmemcpy_last8",
        "ret",
        ".Lmemcpy_last8:",
        "add a1, a1, a2",
        "ld t2, -8(a1)",
        "add a2, a0, a2",
        "sd t2, -8(a2)",
        "ret",
        ".Lmemcpy_not_mid:",
        "bltz t0, .Lmemcpy_small",
        "andi t1, a2, 1023",
        "add a3, a0, t1",
        "add a4, a1, t1",
        "add a5, a1, a2",
        ".Lmemcpy_loop1024:",
        ".set _mc_off, 0",
        ".rept 128",
        "ld t2, _mc_off(a4)",
        "sd t2, _mc_off(a3)",
        ".set _mc_off, _mc_off + 8",
        ".endr",
        "addi a4, a4, 1024",
        "addi a3, a3, 1024",
        "bne a4, a5, .Lmemcpy_loop1024",
        "beqz t1, .Lmemcpy_ret",
        "mv a2, t1",
        "addi t0, a2, -8",
        "bgez t0, .Lmemcpy_mid_enter",
        "ld t2, 0(a1)",
        "sd t2, 0(a0)",
        ".Lmemcpy_ret:",
        "ret",
        ".Lmemcpy_small:",
        "li t0, 1",
        "bne a2, t0, .Lmemcpy_small_ne1",
        "lbu t2, 0(a1)",
        "sb t2, 0(a0)",
        "ret",
        ".Lmemcpy_small_ne1:",
        "li t0, 4",
        "bgeu a2, t0, .Lmemcpy_4_7",
        "beqz a2, .Lmemcpy_ret",
        "lhu t2, 0(a1)",
        "add a1, a1, a2",
        "sh t2, 0(a0)",
        "lhu t2, -2(a1)",
        "add a2, a0, a2",
        "sh t2, -2(a2)",
        "ret",
        ".Lmemcpy_4_7:",
        "lwu t2, 0(a1)",
        "add a1, a1, a2",
        "sw t2, 0(a0)",
        "lwu t2, -4(a1)",
        "add a2, a0, a2",
        "sw t2, -4(a2)",
        "ret",
        ".size memcpy, .-memcpy",
        ".option pop",
        ".section .text.memset,\"ax\",@progbits",
        ".balign 4",
        ".option push",
        ".option norvc",
        ".option norelax",
        ".globl memset",
        ".type memset, @function",
        "memset:",
        "beqz a2, .Lmemset_ret",
        "andi a1, a1, 0xff",
        "bnez a1, .Lmemset_splat",
        ".Lmemset_ready:",
        "addi t0, a2, -8",
        "sltiu t1, t0, 504",
        "beqz t1, .Lmemset_not_mid",
        ".Lmemset_mid_enter:",
        "andi t0, t0, -8",
        "srli t0, t0, 1",
        "1: auipc t1, 0",
        "sub t1, t1, t0",
        "jalr x0, 260(t1)",
        ".set _ms_off, 496",
        ".rept 62",
        "sd a1, _ms_off(a0)",
        ".set _ms_off, _ms_off - 8",
        ".endr",
        ".Lmemset_mid1:",
        "sd a1, 0(a0)",
        ".if (.Lmemset_mid1 - 1b) != 260",
        ".error \"memset ladder stride mismatch\"",
        ".endif",
        "andi t0, a2, 7",
        "bnez t0, .Lmemset_last8",
        "ret",
        ".Lmemset_last8:",
        "add a2, a0, a2",
        "sd a1, -8(a2)",
        ".Lmemset_ret:",
        "ret",
        ".Lmemset_splat:",
        "lui t0, 0x1010",
        "addi t0, t0, 0x101",
        "slli t1, t0, 32",
        "add t0, t0, t1",
        "mul a1, a1, t0",
        "j .Lmemset_ready",
        ".Lmemset_not_mid:",
        "bltz t0, .Lmemset_small",
        "andi t1, a2, 511",
        "add a3, a0, t1",
        "add a5, a0, a2",
        ".Lmemset_loop512:",
        ".set _ms_off, 0",
        ".rept 64",
        "sd a1, _ms_off(a3)",
        ".set _ms_off, _ms_off + 8",
        ".endr",
        "addi a3, a3, 512",
        "bne a3, a5, .Lmemset_loop512",
        "beqz t1, .Lmemset_ret",
        "mv a2, t1",
        "addi t0, a2, -8",
        "bgez t0, .Lmemset_mid_enter",
        "sd a1, 0(a0)",
        "ret",
        ".Lmemset_small:",
        "li t0, 4",
        "bgeu a2, t0, .Lmemset_4_7",
        "li t0, 1",
        "bne a2, t0, .Lmemset_2_3",
        "sb a1, 0(a0)",
        "ret",
        ".Lmemset_2_3:",
        "add a2, a0, a2",
        "sh a1, 0(a0)",
        "sh a1, -2(a2)",
        "ret",
        ".Lmemset_4_7:",
        "add a2, a0, a2",
        "sw a1, 0(a0)",
        "sw a1, -4(a2)",
        "ret",
        ".size memset, .-memset",
        ".option pop",
    );

    extern "C" {
        pub(super) fn memcpy(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void;
    }

    // SAFETY (all three): the C contracts of these functions are the
    // preconditions of the functions they call.
    #[no_mangle]
    unsafe extern "C" fn memmove(dst: *mut c_void, src: *const c_void, n: usize) -> *mut c_void {
        unsafe { super::copy_overlapping(dst.cast(), src.cast(), n) };
        dst
    }

    #[no_mangle]
    unsafe extern "C" fn memcmp(a: *const c_void, b: *const c_void, n: usize) -> i32 {
        unsafe { super::compare(a.cast(), b.cast(), n) }
    }

    #[no_mangle]
    unsafe extern "C" fn bcmp(a: *const c_void, b: *const c_void, n: usize) -> i32 {
        i32::from(unsafe { super::differ(a.cast(), b.cast(), n) } != 0)
    }
}

#[cfg(test)]
mod tests;
