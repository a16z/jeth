//! Word-RMW `memcpy`/`memset`/`memcmp` overrides for the Jolt guest.
//!
//! Jolt expands every sub-word (byte/half) memory access into a multi-row
//! virtual sequence: `sb` ≈ 12 rows, `lbu` ≈ 7 rows (see jolt-program's
//! `expand_narrow_store`/`expand_byte_load`), so byte-loop heads and tails
//! dominate the typical short call (memcpy traffic averages under 100 bytes).
//!
//! These overrides never issue a sub-word memory access. Boundary bytes are
//! handled by read-modify-write of the containing aligned word (`ld` + mask
//! merge + `sd` ≈ 8 rows for the whole boundary, not per byte). Source bytes
//! are gathered from the aligned word(s) that contain them with shift/or.
//!
//! Safety of the containing-word loads: Jolt guest RAM is a flat, contiguous,
//! word-granular address space — the aligned word containing any valid byte is
//! itself fully addressable. We only ever load/store words that contain at
//! least one live byte of the source/destination ranges.
//!
//! Layout dependency, not a language guarantee: those containing-word loads
//! and the boundary read-modify-writes touch up to 7 bytes outside the
//! caller's byte range, which no Rust memory access may do. They are
//! well-defined on the guest only because of the Jolt memory model, so
//! `keccak.rs`, the vendored `revm-interpreter` (`interpreter/words.rs`),
//! `zeth-mpt` (`mpt/decode.rs` `load_word`) and the key-hashing /
//! ctrl-group gathers in the vendored `foldhash` (`lib.rs` `gather`),
//! `alloy-primitives` (`map/fixed.rs` `gather`) and `hashbrown`
//! (`control/group/mod.rs` `load_gathered`) — which all cite this argument —
//! depend on the following staying true:
//!
//! * Guest RAM is one flat, contiguous, word-granular array from
//!   `RAM_START_ADDRESS`; every region `MemoryLayout` and the linker script
//!   carve out (program, input, advice, stack, heap) starts 8-aligned, so the
//!   word holding a live byte of any region lies inside the traced range.
//! * The stack and heap edges inherit the alignment of the ELF's `program_end`
//!   (`stack_end = RAM_START + program_size`, `heap_end = stack_end + stack +
//!   heap`); only `heap_end` borders unmapped memory, so a live byte in the
//!   heap's final partial word is the one way a containing-word access could
//!   leave the traced range. That takes the 1.5 GiB heap full to within 7
//!   bytes (peak use on the benchmark set is ~58 MiB); pin it upstream
//!   (`align_up(program_size, 8)` or a boot assert) before relying on more.
//! * Containing-word accesses use inline-asm `ld`/`sd` on riscv64: neither
//!   volatile operations nor the C ABI permit out-of-allocation Rust access.
//!   The single-hart guest has no concurrent writer of the preserved edge
//!   bytes. Native tests own and initialize the entire containing words.
//!
//! Re-validate this paragraph whenever the guest linker script, jolt's
//! `MemoryLayout`, or its region alignment changes. The native tests
//! (`crates/guest/native-tests`) run the `*_impl` functions inside 8-aligned
//! buffers whose lengths are multiples of 8, so the containing words stay in
//! bounds there.
//!
//! Volatile word ops keep LLVM's loop-idiom recognizer from lowering the loops
//! back into memcpy/memset calls (infinite recursion); they cost the same one
//! row per ld/sd here.

use core::ptr::{read_volatile, write_volatile};

/// Loads the 8-aligned word `I` words past `p` (the offset is an `ld`
/// immediate), which may hold bytes outside the caller's range
/// (containing-word read, see the module docs). On other targets the
/// native-test caller must own and initialize the whole word.
#[inline(always)]
pub(super) unsafe fn load_word<const I: usize>(p: *const u64) -> u64 {
    #[cfg(target_arch = "riscv64")]
    {
        let w: u64;
        core::arch::asm!(
            "ld {w}, {off}({p})",
            p = in(reg) p,
            off = const I * 8,
            w = lateout(reg) w,
            options(pure, readonly, nostack, preserves_flags)
        );
        w
    }
    #[cfg(not(target_arch = "riscv64"))]
    read_volatile(p.add(I))
}

/// Stores `v` to the 8-aligned word `I` words past `p`, which may hold bytes
/// outside the caller's range (edge word of a read-modify-write, see the
/// module docs). The caller must exclusively own the whole word, or run
/// on the single-hart guest with no concurrent access to its edge bytes.
#[inline(always)]
pub(super) unsafe fn store_word<const I: usize>(p: *mut u64, v: u64) {
    #[cfg(target_arch = "riscv64")]
    core::arch::asm!(
        "sd {v}, {off}({p})",
        p = in(reg) p,
        off = const I * 8,
        v = in(reg) v,
        options(nostack, preserves_flags)
    );
    #[cfg(not(target_arch = "riscv64"))]
    write_volatile(p.add(I), v);
}

/// Low word of `x * p`: `x << s` when `p == 1 << s`. Jolt proves a shift by a
/// register in two rows and a multiplication in one, so the copies below
/// compute one power of two per call and multiply by it. The guest form is
/// inline asm so that LLVM cannot fold the product back into a shift.
#[inline(always)]
fn mul_lo(x: u64, p: u64) -> u64 {
    #[cfg(target_arch = "riscv64")]
    {
        let r: u64;
        // SAFETY: register-only arithmetic, no memory or stack access.
        unsafe {
            core::arch::asm!(
                "mul {r}, {x}, {p}",
                x = in(reg) x,
                p = in(reg) p,
                r = lateout(reg) r,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        r
    }
    #[cfg(not(target_arch = "riscv64"))]
    x.wrapping_mul(p)
}

/// High word of `x * p`: `x >> (64 - s)` when `p == 1 << s` and `s` is in
/// `1..=63`. See [`mul_lo`].
#[inline(always)]
fn mul_hi(x: u64, p: u64) -> u64 {
    #[cfg(target_arch = "riscv64")]
    {
        let r: u64;
        // SAFETY: register-only arithmetic, no memory or stack access.
        unsafe {
            core::arch::asm!(
                "mulhu {r}, {x}, {p}",
                x = in(reg) x,
                p = in(reg) p,
                r = lateout(reg) r,
                options(pure, nomem, nostack, preserves_flags)
            );
        }
        r
    }
    #[cfg(not(target_arch = "riscv64"))]
    {
        ((u128::from(x) * u128::from(p)) >> 64) as u64
    }
}

/// Gather the 8 source bytes for destination word position `i` when the
/// source is relatively misaligned by `shift` bits (8..=56): combines the
/// aligned window words `w[i]` and `w[i+1]`. `back` is `1 << (64 - shift)`.
#[inline(always)]
fn gather(cur: u64, next: u64, back: u64) -> u64 {
    // LE: byte k of the result comes from bit offset shift + 8k, that is
    // (cur >> shift) | (next << (64 - shift)).
    mul_hi(cur, back) | mul_lo(next, back)
}

#[inline(always)]
unsafe fn word_at(p: *const u8) -> u64 {
    load_word::<0>(((p as usize) & !7) as *const u64)
}

/// Read `n` (1..=8) bytes starting at `s` (arbitrary alignment) into the low
/// bytes of a u64, using only aligned word loads of words that contain live
/// source bytes.
#[inline(always)]
unsafe fn load_le_partial(s: *const u8, n: usize) -> u64 {
    debug_assert!(n >= 1 && n <= 8);
    let off = (s as usize) & 7;
    let lo = word_at(s) >> (off * 8);
    let have = 8 - off;
    let v = if n > have {
        // needed span crosses into the next aligned word (which then contains
        // live bytes) — combine.
        let hi = word_at(s.add(have));
        lo | (hi << (have * 8))
    } else {
        lo
    };
    if n == 8 {
        v
    } else {
        v & ((1u64 << (n * 8)) - 1)
    }
}

/// Write the low `n` (1..=8) bytes of `v` to `d` (arbitrary alignment) with
/// read-modify-write of the containing aligned word(s).
#[inline(always)]
unsafe fn store_le_partial(d: *mut u8, v: u64, n: usize) {
    debug_assert!(n >= 1 && n <= 8);
    let off = (d as usize) & 7;
    let base = ((d as usize) & !7) as *mut u64;
    let fit = 8 - off;
    let n0 = n.min(fit);
    {
        let mask = if n0 == 8 {
            u64::MAX
        } else {
            ((1u64 << (n0 * 8)) - 1) << (off * 8)
        };
        let old = load_word::<0>(base);
        store_word::<0>(base, (old & !mask) | ((v << (off * 8)) & mask));
    }
    if n > n0 {
        let rem = n - n0; // 1..=7 bytes into the next word
        let mask = (1u64 << (rem * 8)) - 1;
        let old = load_word::<1>(base);
        store_word::<1>(base, (old & !mask) | ((v >> (n0 * 8)) & mask));
    }
}

/// The 20 bytes at `s` (any alignment) as three little-endian words, the
/// third masked to its four live bytes. Loads only aligned words that hold a
/// live source byte: the fourth window word exists only when the source
/// starts more than four bytes into its first word.
#[inline(always)]
unsafe fn gather_20(s: *const u8) -> (u64, u64, u64) {
    let off = (s as usize) & 7;
    let window = ((s as usize) & !7) as *const u64;
    let w0 = load_word::<0>(window);
    let w1 = load_word::<1>(window);
    let w2 = load_word::<2>(window);
    if off == 0 {
        return (w0, w1, w2 & 0xffff_ffff);
    }
    let back = 1u64 << (64 - off * 8);
    let mut c = mul_hi(w2, back);
    if off > 4 {
        c |= mul_lo(load_word::<3>(window), back);
    }
    let a = gather(w0, w1, back);
    let b = gather(w1, w2, back);
    (a, b, c & 0xffff_ffff)
}

/// The 32 bytes at `s` (any alignment) as four little-endian words. Loads
/// only aligned words that hold a live source byte: the fifth window word
/// exists exactly when the source is not 8-aligned.
#[inline(always)]
unsafe fn gather_32(s: *const u8) -> (u64, u64, u64, u64) {
    let off = (s as usize) & 7;
    let window = ((s as usize) & !7) as *const u64;
    let w0 = load_word::<0>(window);
    let w1 = load_word::<1>(window);
    let w2 = load_word::<2>(window);
    let w3 = load_word::<3>(window);
    if off == 0 {
        return (w0, w1, w2, w3);
    }
    let back = 1u64 << (64 - off * 8);
    let w4 = load_word::<4>(window);
    let a = gather(w0, w1, back);
    let b = gather(w1, w2, back);
    let c = gather(w2, w3, back);
    let d = gather(w3, w4, back);
    (a, b, c, d)
}

/// Copies `n > 16` bytes when source and destination sit at different offsets
/// in their words, one destination word at a time. Destination word `j` is
/// `gather` of two neighbouring source window words at a shift fixed for the
/// call, so no separate head or tail transfer is needed: the first and the
/// last destination words are read-modify-written with the gathered bytes.
/// The ranges must not overlap (the `memcpy` contract).
///
/// Loads only aligned source words that hold a live source byte: every full
/// destination word takes its top byte from `next`, and the last, partial
/// word loads `next` only when its top live byte comes from it. Loads and
/// stores only destination words that hold a live destination byte.
///
/// Always inlined: as an out-of-line call it was not made a tail call, and
/// `memcpy` then saved `ra` and a register on every call.
#[inline(always)]
unsafe fn copy_shifted(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    let od = (dst as usize) & 7;
    let os = (src as usize) & 7;
    // Bytes by which a destination word trails its first source window word.
    let r = os.wrapping_sub(od) & 7;
    let back = 1u64 << (64 - r * 8);
    let mut dw = ((dst as usize) & !7) as *mut u64;
    let mut sw = ((src as usize) & !7) as *const u64;
    // With the source offset below the destination offset, the first
    // destination word draws on the first window word alone.
    let mut cur = 0u64;
    if os > od {
        cur = load_word::<0>(sw);
        sw = sw.wrapping_add(1);
    }
    // First destination word: keep the `od` bytes below the copy. The copy
    // covers the rest of this word because `n > 16`.
    let power = 1u64 << (od * 8);
    let first = load_word::<0>(dw);
    let next = load_word::<0>(sw);
    let low = gather(cur, next, back) & power.wrapping_neg();
    store_word::<0>(dw, (first & (power - 1)) | low);
    cur = next;
    // Bytes of the copy past the first destination word.
    let mut left = od + n - 8;
    while left >= 32 {
        let w1 = load_word::<1>(sw);
        let w2 = load_word::<2>(sw);
        let w3 = load_word::<3>(sw);
        let w4 = load_word::<4>(sw);
        store_word::<1>(dw, gather(cur, w1, back));
        store_word::<2>(dw, gather(w1, w2, back));
        store_word::<3>(dw, gather(w2, w3, back));
        store_word::<4>(dw, gather(w3, w4, back));
        cur = w4;
        sw = sw.wrapping_add(4);
        dw = dw.wrapping_add(4);
        left -= 32;
    }
    while left >= 8 {
        let next = load_word::<1>(sw);
        store_word::<1>(dw, gather(cur, next, back));
        cur = next;
        sw = sw.wrapping_add(1);
        dw = dw.wrapping_add(1);
        left -= 8;
    }
    if left > 0 {
        // Last destination word holds `left` live bytes. Byte `k` of the
        // gathered word comes from `next` exactly when `k + r >= 8`.
        let mut tail = mul_hi(cur, back);
        if left + r > 8 {
            tail |= mul_lo(load_word::<1>(sw), back);
        }
        let end = 1u64 << (left * 8);
        let last = load_word::<1>(dw);
        store_word::<1>(dw, (last & end.wrapping_neg()) | (tail & (end - 1)));
    }
    dst
}

pub(crate) unsafe fn memcpy_impl(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    memcpy_body(dst, src, n)
}

/// The copy itself. Always inlined, so the exported `memcpy` symbol holds the
/// body and its one frame instead of setting up a frame, tearing it down and
/// jumping to `memcpy_impl`.
#[inline(always)]
unsafe fn memcpy_body(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
    if n == 0 {
        return dst;
    }
    // The final source load and destination edge accesses are containing-word
    // operations under the guest memory contract described above.
    if n == 20 {
        let (a, b, c) = gather_20(src);
        let offset = (dst as usize) & 7;
        let target = ((dst as usize) & !7) as *mut u64;
        if offset == 0 {
            let last = load_word::<2>(target);
            store_word::<0>(target, a);
            store_word::<1>(target, b);
            store_word::<2>(target, (last & !0xffff_ffff) | c);
        } else {
            // power = 1 << (8 * offset): `x << shift` is `mul_lo(x, power)`
            // and `x >> (64 - shift)` is `mul_hi(x, power)`.
            let power = 1u64 << (offset * 8);
            let first = load_word::<0>(target);
            store_word::<0>(target, (first & (power - 1)) | mul_lo(a, power));
            store_word::<1>(target, mul_hi(a, power) | mul_lo(b, power));
            let third = mul_hi(b, power) | mul_lo(c, power);
            if offset < 4 {
                // The copy ends 32 + shift bits into the third word.
                let keep = (power << 32).wrapping_neg();
                let last = load_word::<2>(target);
                store_word::<2>(target, (last & keep) | third);
            } else {
                store_word::<2>(target, third);
                if offset > 4 {
                    // The copy ends shift - 32 bits into the fourth word.
                    let keep = (power >> 32).wrapping_neg();
                    let last = load_word::<3>(target);
                    store_word::<3>(target, (last & keep) | mul_hi(c, power));
                }
            }
        }
        return dst;
    }
    // Source and destination edge accesses are containing-word operations
    // under the same single-hart guest memory contract as the fallback.
    if n == 32 {
        let (a, b, c, d) = gather_32(src);
        let offset = (dst as usize) & 7;
        let target = ((dst as usize) & !7) as *mut u64;
        if offset == 0 {
            store_word::<0>(target, a);
            store_word::<1>(target, b);
            store_word::<2>(target, c);
            store_word::<3>(target, d);
        } else {
            // power = 1 << (8 * offset), as in the 20-byte copy above.
            let power = 1u64 << (offset * 8);
            let first = load_word::<0>(target);
            let last = load_word::<4>(target);
            store_word::<0>(target, (first & (power - 1)) | mul_lo(a, power));
            store_word::<1>(target, mul_hi(a, power) | mul_lo(b, power));
            store_word::<2>(target, mul_hi(b, power) | mul_lo(c, power));
            store_word::<3>(target, mul_hi(c, power) | mul_lo(d, power));
            store_word::<4>(target, (last & power.wrapping_neg()) | mul_hi(d, power));
        }
        return dst;
    }
    if n <= 8 {
        let v = load_le_partial(src, n);
        store_le_partial(dst, v, n);
        return dst;
    }
    if n <= 16 {
        // two (possibly overlapping) 8-byte transfers cover 9..=16 bytes
        let lo = load_le_partial(src, 8);
        let hi = load_le_partial(src.add(n - 8), 8);
        store_le_partial(dst, lo, 8);
        store_le_partial(dst.add(n - 8), hi, 8);
        return dst;
    }

    let mut d = dst;
    let mut s = src;
    let mut rem = n;
    let head = (8 - ((d as usize) & 7)) & 7;
    if head > 0 {
        if ((d as usize) ^ (s as usize)) & 7 != 0 {
            return copy_shifted(dst, src, n);
        }
        let v = load_le_partial(s, head);
        store_le_partial(d, v, head);
        d = d.add(head);
        s = s.add(head);
        rem -= head;
    }

    let src_misalign = (s as usize) & 7;
    let mut dw = d as *mut u64;
    if src_misalign == 0 {
        let mut sw = s as *const u64;
        while rem >= 32 {
            let a = read_volatile(sw);
            let b = read_volatile(sw.add(1));
            let c = read_volatile(sw.add(2));
            let e = read_volatile(sw.add(3));
            write_volatile(dw, a);
            write_volatile(dw.add(1), b);
            write_volatile(dw.add(2), c);
            write_volatile(dw.add(3), e);
            dw = dw.add(4);
            sw = sw.add(4);
            rem -= 32;
        }
        while rem >= 8 {
            write_volatile(dw, read_volatile(sw));
            dw = dw.add(1);
            sw = sw.add(1);
            rem -= 8;
        }
        s = sw as *const u8;
    } else {
        // Relatively misaligned: aligned window loads + shift-combine (LE).
        // The window word containing `s` holds live bytes; `rem >= 32`
        // guarantees the next four window words hold live bytes (the live
        // range reaches past `sw + 32`), `rem >= 8` the next one. Unrolled 4×
        // with the carried word rotating through registers: ~25 rows per 32 B
        // instead of ~10 per 8 B.
        let back = 1u64 << (64 - src_misalign * 8);
        let mut sw = ((s as usize) & !7) as *const u64;
        let mut cur = load_word::<0>(sw);
        while rem >= 32 {
            let w1 = load_word::<1>(sw);
            let w2 = load_word::<2>(sw);
            let w3 = load_word::<3>(sw);
            let w4 = load_word::<4>(sw);
            write_volatile(dw, gather(cur, w1, back));
            write_volatile(dw.add(1), gather(w1, w2, back));
            write_volatile(dw.add(2), gather(w2, w3, back));
            write_volatile(dw.add(3), gather(w3, w4, back));
            cur = w4;
            sw = sw.wrapping_add(4);
            dw = dw.add(4);
            rem -= 32;
        }
        while rem >= 8 {
            let next = load_word::<1>(sw);
            write_volatile(dw, gather(cur, next, back));
            cur = next;
            sw = sw.wrapping_add(1);
            dw = dw.add(1);
            rem -= 8;
        }
        s = (sw as *const u8).wrapping_add(src_misalign);
    }
    d = dw as *mut u8;

    if rem > 0 {
        let v = load_le_partial(s, rem);
        store_le_partial(d, v, rem);
    }
    dst
}

pub(crate) unsafe fn memset_impl(dst: *mut u8, val: i32, n: usize) -> *mut u8 {
    if n == 0 {
        return dst;
    }
    let byte = val as u8;
    let word = u64::from_ne_bytes([byte; 8]);
    if n <= 8 {
        store_le_partial(dst, word, n);
        return dst;
    }

    let mut d = dst;
    let mut rem = n;
    let head = (8 - ((d as usize) & 7)) & 7;
    if head > 0 {
        store_le_partial(d, word, head);
        d = d.add(head);
        rem -= head;
    }
    let mut dw = d as *mut u64;
    while rem >= 32 {
        write_volatile(dw, word);
        write_volatile(dw.add(1), word);
        write_volatile(dw.add(2), word);
        write_volatile(dw.add(3), word);
        dw = dw.add(4);
        rem -= 32;
    }
    while rem >= 8 {
        write_volatile(dw, word);
        dw = dw.add(1);
        rem -= 8;
    }
    if rem > 0 {
        store_le_partial(dw as *mut u8, word, rem);
    }
    dst
}

/// `memcmp` sign from the first differing words, both loaded little-endian so
/// the lowest differing byte is the first one in memory order. Bytes below it
/// are equal, so the words masked up to and including that byte order like
/// the byte itself (no byte swap: RV64IMAC has no `rev8`).
#[inline(always)]
fn first_diff_sign(x: u64, y: u64) -> i32 {
    if (x ^ y) & 0xff != 0 {
        return if (x & 0xff) > (y & 0xff) { 1 } else { -1 };
    }
    let d = x ^ y;
    let low_bit = d & d.wrapping_neg();
    let ones = (low_bit | (low_bit - 1)) & 0x0101_0101_0101_0101;
    let mask = ones * 0xFF;
    if (x & mask) > (y & mask) {
        1
    } else {
        -1
    }
}

pub(crate) unsafe fn memcmp_impl(a: *const u8, b: *const u8, n: usize) -> i32 {
    // Fixed-size hashes and field coordinates dominate comparisons. Aligned
    // pointers let each word use one load, without generic head/tail setup.
    if n == 32 && ((a as usize | b as usize) & 7) == 0 {
        let a = a.cast::<u64>();
        let b = b.cast::<u64>();
        for i in 0..4 {
            let x = read_volatile(a.add(i));
            let y = read_volatile(b.add(i));
            if x != y {
                return first_diff_sign(x, y);
            }
        }
        return 0;
    }
    memcmp_generic(a, b, n)
}

// Keep generic alignment and tail handling out of the fixed-size leaf path.
#[inline(never)]
unsafe fn memcmp_generic(a: *const u8, b: *const u8, n: usize) -> i32 {
    let mut i = 0usize;
    // Co-aligned fast path: one aligned load per side per word after a
    // single partial head compare.
    if n >= 8 && ((a as usize) & 7) == ((b as usize) & 7) {
        let head = (8 - ((a as usize) & 7)) & 7;
        if head > 0 {
            let x = load_le_partial(a, head);
            let y = load_le_partial(b, head);
            if x != y {
                return first_diff_sign(x, y);
            }
            i = head;
        }
        while n - i >= 8 {
            let x = read_volatile(a.add(i) as *const u64);
            let y = read_volatile(b.add(i) as *const u64);
            if x != y {
                return first_diff_sign(x, y);
            }
            i += 8;
        }
    }
    while n - i >= 8 {
        let x = load_le_partial(a.add(i), 8);
        let y = load_le_partial(b.add(i), 8);
        if x != y {
            return first_diff_sign(x, y);
        }
        i += 8;
    }
    if i < n {
        let rem = n - i;
        let x = load_le_partial(a.add(i), rem);
        let y = load_le_partial(b.add(i), rem);
        if x != y {
            return first_diff_sign(x, y);
        }
    }
    0
}

/// `aligned_copy.S` (riscv64 only; called by the riscv64 lib test, not by the
/// `memcpy` export, which enters `memcpy_body`) and the fallback it tail-calls.
#[cfg(any(feature = "guest", all(test, target_arch = "riscv64")))]
mod entry {
    core::arch::global_asm!(include_str!("aligned_copy.S"));
    unsafe extern "C" {
        pub(super) fn __jeth_aligned_copy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8;
    }
    #[no_mangle]
    unsafe extern "C" fn __jeth_copy_fallback(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        super::memcpy_impl(dst, src, n)
    }
}

/// The actual C-ABI symbols, guest builds only (native test builds must not
/// shadow libc).
#[cfg(feature = "guest")]
mod exports {
    #[no_mangle]
    pub unsafe extern "C" fn memcpy(dst: *mut u8, src: *const u8, n: usize) -> *mut u8 {
        super::memcpy_body(dst, src, n)
    }
    #[no_mangle]
    pub unsafe extern "C" fn memset(dst: *mut u8, val: i32, n: usize) -> *mut u8 {
        super::memset_impl(dst, val, n)
    }
    #[no_mangle]
    pub unsafe extern "C" fn memcmp(a: *const u8, b: *const u8, n: usize) -> i32 {
        super::memcmp_impl(a, b, n)
    }
}

/// Native tests (`cargo test --manifest-path crates/guest/native-tests/Cargo.toml`,
/// no `guest` feature): the `*_impl` functions are pure LE 64-bit word logic,
/// identical on aarch64, so we fuzz them against the std implementations.
/// The guest's `memcpy` export enters `memcpy_body`, not `aligned_copy.S`; these
/// tests assemble and run that routine only on riscv64 (CI's `riscv64` job, under qemu).
#[cfg(all(test, not(feature = "guest")))]
mod tests {
    use super::{memcmp_impl as jmemcmp, memcpy_impl as jmemcpy, memset_impl as jmemset};

    fn xorshift(state: &mut u64) -> u64 {
        *state ^= *state << 13;
        *state ^= *state >> 7;
        *state ^= *state << 17;
        *state
    }

    /// Word-aligned buffer: the implementations access the containing 8-byte
    /// words of `[p, p + n)`, which stay inside the buffer only if offsets are
    /// relative to an 8-aligned base.
    #[derive(Clone, Copy)]
    #[repr(align(8))]
    struct Words([u8; 144]);

    #[test]
    fn compare_matches_unsigned_bytes_at_every_small_boundary() {
        let mut rng = 0x7a93_10dc_a84f_5e21;
        for n in 0..=64 {
            for aoff in 0..8 {
                for boff in 0..8 {
                    let mut a = Words([0; 144]);
                    let mut b = Words([0; 144]);
                    for i in 0..n {
                        let byte = xorshift(&mut rng) as u8;
                        a.0[aoff + i] = byte;
                        b.0[boff + i] = byte;
                    }
                    for mismatch in 0..=n {
                        if mismatch < n {
                            b.0[boff + mismatch] = a.0[aoff + mismatch].wrapping_add(1);
                        }
                        for (left, right, lo, ro) in [(&a, &b, aoff, boff), (&b, &a, boff, aoff)] {
                            let want = left.0[lo..lo + n]
                                .iter()
                                .zip(&right.0[ro..ro + n])
                                .find_map(|(&x, &y)| {
                                    (x != y).then(|| (x as i32 - y as i32).signum())
                                })
                                .unwrap_or(0);
                            let got = unsafe {
                                jmemcmp(left.0.as_ptr().add(lo), right.0.as_ptr().add(ro), n)
                            };
                            assert_eq!(
                                got.signum(),
                                want,
                                "n={n} a={lo} b={ro} mismatch={mismatch}"
                            );
                        }
                        if mismatch < n {
                            b.0[boff + mismatch] = a.0[aoff + mismatch];
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fixed_size_copies_preserve_boundary_bytes() {
        for n in [19, 20, 21, 31, 32, 33] {
            for soff in 0..8 {
                for doff in 0..8 {
                    for pattern in [0u8, 0x55, 0xff] {
                        let mut source = Words([0u8; 144]);
                        for (i, byte) in source.0.iter_mut().enumerate() {
                            *byte = (i as u8).wrapping_mul(73) ^ pattern;
                        }
                        let mut dest = Words([pattern; 144]);
                        let mut expected = dest;
                        expected.0[16 + doff..16 + doff + n]
                            .copy_from_slice(&source.0[16 + soff..16 + soff + n]);
                        let ptr = unsafe { dest.0.as_mut_ptr().add(16 + doff) };
                        let result = unsafe { jmemcpy(ptr, source.0.as_ptr().add(16 + soff), n) };
                        assert_eq!(result, ptr);
                        assert_eq!(dest.0, expected.0, "n={n}, src={soff}, dst={doff}");
                    }
                }
            }
        }
    }

    #[test]
    fn every_length_to_80_at_every_offset_matches_copy_from_slice() {
        for n in 0..=80usize {
            for soff in 0..8 {
                for doff in 0..8 {
                    for pattern in [0u8, 0xa5, 0xff] {
                        let mut source = Words([0u8; 144]);
                        for (i, byte) in source.0.iter_mut().enumerate() {
                            *byte = (i as u8).wrapping_mul(151).wrapping_add(n as u8) ^ pattern;
                        }
                        let mut dest = Words([pattern; 144]);
                        let mut expected = dest;
                        expected.0[24 + doff..24 + doff + n]
                            .copy_from_slice(&source.0[24 + soff..24 + soff + n]);
                        let ptr = unsafe { dest.0.as_mut_ptr().add(24 + doff) };
                        let result = unsafe { jmemcpy(ptr, source.0.as_ptr().add(24 + soff), n) };
                        assert_eq!(result, ptr);
                        assert_eq!(dest.0, expected.0, "n={n}, src={soff}, dst={doff}");
                    }
                }
            }
        }
    }

    #[test]
    fn fixed_key_memcmp_preserves_order_and_boundaries() {
        for n in [0, 1, 19, 20, 21, 31, 32, 33] {
            for a_offset in 0..8 {
                for b_offset in 0..8 {
                    let mut a = Words([0x41; 144]);
                    let mut b = Words([0x92; 144]);
                    for i in 0..n {
                        let value = (i as u8).wrapping_mul(37).wrapping_add(11);
                        a.0[a_offset + i] = value;
                        b.0[b_offset + i] = value;
                    }
                    let ap = unsafe { a.0.as_ptr().add(a_offset) };
                    let bp = unsafe { b.0.as_ptr().add(b_offset) };
                    assert_eq!(unsafe { jmemcmp(ap, bp, n) }, 0);
                    for i in 0..n {
                        for bit in 0..8 {
                            let saved = b.0[b_offset + i];
                            b.0[b_offset + i] ^= 1 << bit;
                            let want = a.0[a_offset..a_offset + n].cmp(&b.0[b_offset..b_offset + n])
                                as i32;
                            let ap = unsafe { a.0.as_ptr().add(a_offset) };
                            let bp = unsafe { b.0.as_ptr().add(b_offset) };
                            assert_eq!(unsafe { jmemcmp(ap, bp, n) }.signum(), want.signum());
                            assert_eq!(unsafe { jmemcmp(bp, ap, n) }.signum(), -want.signum());
                            b.0[b_offset + i] = saved;
                        }
                    }
                }
            }
        }
    }

    #[test]
    fn fuzz_memcpy_memset_memcmp() {
        let mut rng = 0x1234_5678_9abc_def0u64;
        for _ in 0..200_000 {
            let n = (xorshift(&mut rng) % 100) as usize;
            let soff = (xorshift(&mut rng) % 16) as usize;
            let doff = (xorshift(&mut rng) % 16) as usize;

            let mut src = Words([0u8; 144]);
            for b in src.0.iter_mut() {
                *b = xorshift(&mut rng) as u8;
            }
            let mut dst = Words([0u8; 144]);
            for b in dst.0.iter_mut() {
                *b = xorshift(&mut rng) as u8;
            }
            let mut expect = dst;
            let (src, dst, expect) = (&src.0, &mut dst.0, &mut expect.0);

            unsafe {
                jmemcpy(dst.as_mut_ptr().add(doff), src.as_ptr().add(soff), n);
            }
            expect[doff..doff + n].copy_from_slice(&src[soff..soff + n]);
            assert_eq!(dst, expect, "memcpy n={n} soff={soff} doff={doff}");

            let val = (xorshift(&mut rng) & 0xff) as i32;
            unsafe {
                jmemset(dst.as_mut_ptr().add(doff), val, n);
            }
            expect[doff..doff + n].fill(val as u8);
            assert_eq!(dst, expect, "memset n={n} doff={doff} val={val}");

            let r = unsafe { jmemcmp(dst.as_ptr().add(doff), expect.as_ptr().add(doff), n) };
            assert_eq!(r, 0);
            if n > 0 {
                let flip = (xorshift(&mut rng) as usize) % n;
                let mut other = Words(*expect);
                let other = &mut other.0;
                other[doff + flip] =
                    other[doff + flip].wrapping_add(1 + (xorshift(&mut rng) % 254) as u8);
                for b in other[doff + flip + 1..doff + n].iter_mut() {
                    *b = xorshift(&mut rng) as u8;
                }
                let want = expect[doff..doff + n].cmp(&other[doff..doff + n]) as i32;
                let got = unsafe { jmemcmp(dst.as_ptr().add(doff), other.as_ptr().add(doff), n) };
                assert_eq!(got.signum(), want.signum(), "memcmp n={n} flip={flip}");
            }
        }
    }

    #[cfg(target_arch = "riscv64")]
    #[test]
    fn aligned_copy_entry_matches_copy_from_slice() {
        #[repr(align(8))]
        struct Buf([u8; 336]);

        let mut rng = 0x9e37_79b9_7f4a_7c15u64;
        for n in 0..=300usize {
            for soff in 0..8 {
                for doff in 0..8 {
                    let mut src = Buf([0u8; 336]);
                    let mut dst = Buf([0u8; 336]);
                    for b in src.0.iter_mut().chain(dst.0.iter_mut()) {
                        *b = xorshift(&mut rng) as u8;
                    }
                    let mut expect = dst.0;
                    expect[16 + doff..16 + doff + n]
                        .copy_from_slice(&src.0[16 + soff..16 + soff + n]);
                    let ptr = unsafe { dst.0.as_mut_ptr().add(16 + doff) };
                    let ret = unsafe {
                        super::entry::__jeth_aligned_copy(ptr, src.0.as_ptr().add(16 + soff), n)
                    };
                    assert_eq!(ret, ptr);
                    assert_eq!(dst.0, expect, "n={n} soff={soff} doff={doff}");
                }
            }
        }
    }
}
