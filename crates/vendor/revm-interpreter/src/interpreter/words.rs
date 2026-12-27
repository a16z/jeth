//! Word-wise big-endian 32-byte transfers on byte buffers.
//!
//! On the Jolt RV64IMAC target every byte load expands to a 3-row virtual
//! sequence and every byte store to a 6-row one, while naturally aligned
//! `LD`/`SD` are single rows. `U256::try_from_be_slice` / `to_be_bytes` on
//! unaligned EVM memory therefore degrade to per-byte loops (~150+ rows per
//! 32-byte word). These helpers move whole doublewords instead: aligned
//! pointers use four `LD`/`SD` + [`bswap64`], unaligned ones the five aligned
//! doublewords covering the 32 bytes, shift-combined, the two edge words
//! read-modify-written on store so their outside bytes keep their values.
//!
//! The five-word window can leave the slice by up to seven bytes on either
//! side. Native builds check for that and take a byte path (the Rust-AM
//! in-bounds version; it is what the tests exercise at the slice edges). The
//! Jolt guest skips the check: every word touched holds at least one byte of
//! the 32-byte range, so the containing-word rule of the guest's `mem.rs`
//! (flat, word-granular RAM) makes it addressable, and the edge RMW writes
//! the outside bytes back unchanged. No Rust memory access may touch those
//! outside bytes, so on riscv64 the window words are inline-asm `ld`/`sd`
//! ([`load_word`], [`store_word`]) that neither the abstract machine nor LLVM
//! sees as accesses to the slice.

use primitives::U256;

/// Whether the five-word window is checked against the slice (see the module
/// docs); `false` on the Jolt guest.
const CHECK_WINDOW: bool = !cfg!(target_os = "none");

/// Loads the 8-aligned word `I` words past `p` (the offset is an `ld`
/// immediate), which may hold bytes outside the caller's range
/// (containing-word read, see the module docs). Other targets read only
/// windows checked to lie in the slice, or the tests' slack buffers.
#[inline(always)]
unsafe fn load_word<const I: usize>(p: *const u64) -> u64 {
    #[cfg(target_arch = "riscv64")]
    {
        let w: u64;
        core::arch::asm!(
            "ld {w}, {off}({p})",
            p = in(reg) p,
            off = const I * 8,
            w = lateout(reg) w,
            options(pure, readonly, nostack, preserves_flags),
        );
        w
    }
    #[cfg(not(target_arch = "riscv64"))]
    core::ptr::read_volatile(p.add(I))
}

/// [`load_word`] of word `i` (0..=4) of `p`; `i` is a constant after inlining
/// and unrolling, so the match folds and the offset lands in the `ld` immediate.
#[inline(always)]
unsafe fn load_word_at(p: *const u64, i: usize) -> u64 {
    match i {
        0 => load_word::<0>(p),
        1 => load_word::<1>(p),
        2 => load_word::<2>(p),
        3 => load_word::<3>(p),
        _ => load_word::<4>(p),
    }
}

/// Stores `v` to the 8-aligned word `I` words past `p`, which may hold bytes
/// outside the caller's range (edge word of a read-modify-write, see the
/// module docs).
#[inline(always)]
unsafe fn store_word<const I: usize>(p: *mut u64, v: u64) {
    #[cfg(target_arch = "riscv64")]
    core::arch::asm!(
        "sd {v}, {off}({p})",
        p = in(reg) p,
        off = const I * 8,
        v = in(reg) v,
        options(nostack, preserves_flags),
    );
    #[cfg(not(target_arch = "riscv64"))]
    core::ptr::write_volatile(p.add(I), v);
}

/// Reads the 32-byte big-endian word at `data[offset..offset + 32]` (MLOAD,
/// CALLDATALOAD) with aligned `u64` loads.
///
/// # Panics
///
/// Debug-asserts `offset + 32 <= data.len()`.
#[inline(always)]
pub(crate) fn read_u256_be(data: &[u8], offset: usize) -> U256 {
    debug_assert!(offset + 32 <= data.len());
    // SAFETY: `offset + 32 <= data.len()` (callers resize / bounds-check first).
    let p = unsafe { data.as_ptr().add(offset) };
    let s = p as usize & 7;
    let (l0, l1, l2, l3) = if s == 0 {
        // SAFETY: `p` is 8-aligned and bytes [offset, offset + 32) are in bounds.
        unsafe {
            let w = p.cast::<u64>();
            (*w, *w.add(1), *w.add(2), *w.add(3))
        }
    } else {
        if CHECK_WINDOW && (offset < s || offset + 40 - s > data.len()) {
            return read_u256_be_bytes(&data[offset..offset + 32]);
        }
        let sh = (s * 8) as u32;
        let inv = 64 - sh;
        // SAFETY: `a` is the 8-aligned word containing `p`; each of the five words
        // read holds at least one byte of [offset, offset + 32) (containing-word
        // rule in module docs); natively the window was checked to lie in `data`.
        unsafe {
            let a = (p as usize & !7) as *const u64;
            let w0 = load_word::<0>(a);
            let w1 = load_word::<1>(a);
            let w2 = load_word::<2>(a);
            let w3 = load_word::<3>(a);
            let w4 = load_word::<4>(a);
            // Little-endian target: `l0` is the LE u64 of bytes [p, p + 8), i.e.
            // the most significant 8 big-endian bytes.
            (
                (w0 >> sh) | (w1 << inv),
                (w1 >> sh) | (w2 << inv),
                (w2 >> sh) | (w3 << inv),
                (w3 >> sh) | (w4 << inv),
            )
        }
    };
    u256_from_be_words(l0, l1, l2, l3)
}

#[inline(always)]
fn u256_from_be_words(l0: u64, l1: u64, l2: u64, l3: u64) -> U256 {
    #[cfg(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    ))]
    {
        if (l0 | l1 | l2) == 0 {
            let low = if (l3 << 8) == 0 {
                l3 >> 56
            } else {
                bswap64(l3)
            };
            return U256::from_limbs([low, 0, 0, 0]);
        }
        let (m16, m8) = bswap64_masks();
        let r0 = if l3 == 0 {
            0
        } else {
            bswap64_with_masks(l3, m16, m8)
        };
        let r1 = if l2 == 0 {
            0
        } else {
            bswap64_with_masks(l2, m16, m8)
        };
        let r2 = if l1 == 0 {
            0
        } else {
            bswap64_with_masks(l1, m16, m8)
        };
        let r3 = if l0 == 0 {
            0
        } else {
            bswap64_with_masks(l0, m16, m8)
        };
        U256::from_limbs([r0, r1, r2, r3])
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    )))]
    U256::from_limbs([bswap64(l3), bswap64(l2), bswap64(l1), bswap64(l0)])
}

#[cold]
#[inline(never)]
fn read_u256_be_bytes(bytes: &[u8]) -> U256 {
    U256::try_from_be_slice(bytes).unwrap()
}

/// Writes `value` as the 32-byte big-endian word at `data[offset..offset + 32]`
/// (MSTORE) with aligned `u64` stores.
///
/// # Panics
///
/// Debug-asserts `offset + 32 <= data.len()`.
#[inline(always)]
pub(crate) fn write_u256_be(data: &mut [u8], offset: usize, value: &U256) {
    debug_assert!(offset + 32 <= data.len());
    // SAFETY: `offset + 32 <= data.len()` (callers resize first).
    let p = unsafe { data.as_mut_ptr().add(offset) };
    let s = p as usize & 7;
    // `v0` holds the most significant 8 big-endian bytes as the LE u64 to be
    // stored at the lowest address.
    let [v0, v1, v2, v3] = be_words_from_u256(value);
    if s == 0 {
        // SAFETY: `p` is 8-aligned and bytes [offset, offset + 32) are in bounds.
        unsafe {
            let w = p.cast::<u64>();
            *w = v0;
            *w.add(1) = v1;
            *w.add(2) = v2;
            *w.add(3) = v3;
        }
        return;
    }
    if CHECK_WINDOW && (offset < s || offset + 40 - s > data.len()) {
        return write_u256_be_bytes(&mut data[offset..offset + 32], value);
    }
    let sh = (s * 8) as u32;
    let inv = 64 - sh;
    let keep = (1u64 << sh) - 1; // bytes of the first word before `p`
                                 // SAFETY: as in `read_u256_be`; the first and last words are
                                 // read-modify-written so the bytes outside [offset, offset + 32) keep
                                 // their values.
    unsafe {
        let a = (p as usize & !7) as *mut u64;
        store_word::<0>(a, (load_word::<0>(a) & keep) | (v0 << sh));
        store_word::<1>(a, (v0 >> inv) | (v1 << sh));
        store_word::<2>(a, (v1 >> inv) | (v2 << sh));
        store_word::<3>(a, (v2 >> inv) | (v3 << sh));
        store_word::<4>(a, (load_word::<4>(a) & !keep) | (v3 >> inv));
    }
}

#[inline(always)]
fn be_words_from_u256(value: &U256) -> [u64; 4] {
    let limbs = value.as_limbs();
    #[cfg(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    ))]
    {
        if (limbs[1] | limbs[2] | limbs[3]) == 0 {
            let v3 = if (limbs[0] >> 8) == 0 {
                limbs[0] << 56
            } else {
                bswap64(limbs[0])
            };
            return [0, 0, 0, v3];
        }
        let (m16, m8) = bswap64_masks();
        let v0 = if limbs[3] == 0 {
            0
        } else {
            bswap64_with_masks(limbs[3], m16, m8)
        };
        let v1 = if limbs[2] == 0 {
            0
        } else {
            bswap64_with_masks(limbs[2], m16, m8)
        };
        let v2 = if limbs[1] == 0 {
            0
        } else {
            bswap64_with_masks(limbs[1], m16, m8)
        };
        let v3 = if limbs[0] == 0 {
            0
        } else {
            bswap64_with_masks(limbs[0], m16, m8)
        };
        [v0, v1, v2, v3]
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    )))]
    [
        bswap64(limbs[3]),
        bswap64(limbs[2]),
        bswap64(limbs[1]),
        bswap64(limbs[0]),
    ]
}

#[cold]
#[inline(never)]
fn write_u256_be_bytes(bytes: &mut [u8], value: &U256) {
    bytes.copy_from_slice(&value.to_be_bytes::<32>());
}

#[cfg(all(
    target_arch = "riscv64",
    not(all(target_os = "none", feature = "jolt-byte-swap"))
))]
#[inline(always)]
fn bswap64_masks() -> (u64, u64) {
    let m16: u64 = 0x0000_ffff_0000_ffff;
    let m8: u64;
    // SAFETY: register-only arithmetic deriving `0x00ff_00ff_00ff_00ff` from `m16`
    // in two instructions without LLVM constant-folding it back into a separate literal.
    unsafe {
        core::arch::asm!(
            "slli {m8}, {m16}, 8",
            "xor  {m8}, {m8}, {m16}",
            m16 = in(reg) m16,
            m8 = out(reg) m8,
            options(pure, nomem, nostack),
        );
    }
    (m16, m8)
}

#[cfg(all(
    target_arch = "riscv64",
    not(all(target_os = "none", feature = "jolt-byte-swap"))
))]
#[inline(always)]
fn bswap64_with_masks(x: u64, m16: u64, m8: u64) -> u64 {
    let out: u64;
    // SAFETY: register-only arithmetic on the named operands; no memory
    // access, no stack use.
    unsafe {
        core::arch::asm!(
            "srli {t}, {x}, 32",
            "slli {o}, {x}, 32",
            "or   {o}, {o}, {t}",
            "srli {t}, {o}, 16",
            "and  {t}, {t}, {m16}",
            "and  {o}, {o}, {m16}",
            "slli {o}, {o}, 16",
            "or   {o}, {o}, {t}",
            "srli {t}, {o}, 8",
            "and  {t}, {t}, {m8}",
            "and  {o}, {o}, {m8}",
            "slli {o}, {o}, 8",
            "or   {o}, {o}, {t}",
            x = in(reg) x,
            m16 = in(reg) m16,
            m8 = in(reg) m8,
            o = out(reg) out,
            t = out(reg) _,
            options(pure, nomem, nostack),
        );
    }
    out
}

/// Byte-swaps `x`. Jolt's existing `VirtualRev8W` reverses bytes within
/// both 32-bit halves; exchanging the halves finishes the 64-bit reversal.
/// Other RV64 targets retain the 13-instruction butterfly, avoiding LLVM's
/// longer lowering of `swap_bytes` without Zbb.
#[inline(always)]
pub(crate) fn bswap64(x: u64) -> u64 {
    #[cfg(all(
        target_arch = "riscv64",
        target_os = "none",
        feature = "jolt-byte-swap"
    ))]
    {
        let out: u64;
        // SAFETY: register-only operations. The custom encoding is the same
        // VirtualRev8W (0x5b, funct3=0, funct7=5) used by Jolt's SHA-2 SDK.
        unsafe {
            core::arch::asm!(
                ".insn r 0x5b, 0, 5, {o}, {x}, x0",
                "srli {t}, {o}, 32",
                "slli {o}, {o}, 32",
                "or   {o}, {o}, {t}",
                x = in(reg) x,
                o = out(reg) out,
                t = out(reg) _,
                options(pure, nomem, nostack),
            );
        }
        out
    }
    #[cfg(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    ))]
    {
        let (m16, m8) = bswap64_masks();
        bswap64_with_masks(x, m16, m8)
    }
    #[cfg(not(target_arch = "riscv64"))]
    x.swap_bytes()
}

/// The `N`-byte (1..=32) big-endian PUSH immediate at `p` as a `U256`, read
/// with aligned `LD`s only.
///
/// `N <= 4`: byte loads shifted in (cheaper than a word gather plus swap).
/// `N >= 5`: loads the 8-aligned words containing bytes `[p, p + N)`, funnels
/// them into the immediate's byte stream eight bytes at a time, byte-swaps
/// each chunk and right-aligns the value with a constant shift, so the up to
/// seven bytes past the immediate riding along in the last word fall off.
///
/// # Safety
///
/// `p` must point at `N` readable bytes. The loads touch only the 8-aligned
/// words holding at least one of those bytes; on the Jolt guest (flat,
/// word-granular RAM) such words are addressable — the containing-word rule of
/// the guest's `mem.rs`/`keccak.rs`. The other bytes inside those words lie
/// outside the caller's slice, so the words are read with [`load_word`] and
/// the bits they contribute are shifted out. The native tests give every
/// buffer a word of slack on both sides.
#[inline(always)]
pub(crate) unsafe fn read_be_immediate<const N: usize>(p: *const u8) -> U256 {
    const { assert!(1 <= N && N <= 32) };
    if N <= 4 {
        let mut v = 0u64;
        for i in 0..N {
            v = (v << 8) | *p.add(i) as u64;
        }
        return U256::from_limbs([v, 0, 0, 0]);
    }
    let s = p as usize & 7;
    let base = (p as usize & !7) as *const u64;
    // `c` 8-byte chunks make up the immediate's byte stream. Words 0..c each
    // hold immediate bytes for every `s`; word c holds one exactly when the
    // stream spills into it (`s + N > 8c`) and is read only then — its bytes
    // past the immediate are shifted out below.
    let c = N.div_ceil(8);
    let mut w = [0u64; 5];
    for (i, word) in w.iter_mut().enumerate().take(c) {
        *word = load_word_at(base, i);
    }
    if s + N > 8 * c {
        w[c] = load_word_at(base, c);
    }
    let sh = (s * 8) as u32;
    // Chunk m = stream bytes [8m, 8m + 8), little-endian; `<< (63 - sh) << 1`
    // is `<< (64 - sh)` that is also defined for sh == 0. Swapped, chunk 0 is
    // the most significant limb of the left-aligned value.
    let mut y = [0u64; 4];
    #[cfg(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    ))]
    {
        let (m16, m8) = bswap64_masks();
        for m in 0..c {
            y[3 - m] = bswap64_with_masks((w[m] >> sh) | ((w[m + 1] << (63 - sh)) << 1), m16, m8);
        }
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    )))]
    for m in 0..c {
        y[3 - m] = bswap64((w[m] >> sh) | ((w[m + 1] << (63 - sh)) << 1));
    }
    let d = (32 - N) / 8;
    let r = ((32 - N) % 8) * 8;
    let mut x = [0u64; 4];
    for i in 0..4 - d {
        x[i] = y[i + d] >> r;
        if r != 0 && i + d + 1 < 4 {
            x[i] |= y[i + d + 1] << (64 - r);
        }
    }
    U256::from_limbs(x)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_write_all_alignments() {
        let values = [
            U256::ZERO,
            U256::from(0x80u64),
            U256::from(0x0123_4567_89ab_cdefu64),
            U256::from_limbs([0x1122_3344_5566_7788, 0x99aa_bbcc_ddee_ff00, 0x1234_5678, 0]),
            U256::from_be_bytes::<32>(core::array::from_fn(|i| (i as u8) * 7 + 1)),
        ];
        for value in values {
            for pad in 0..8usize {
                for (len, off) in [(64usize, pad + 8), (32 + pad, pad), (40, 8 - pad)] {
                    let mut buf = vec![0xAAu8; len];
                    write_u256_be(&mut buf, off, &value);
                    assert_eq!(&buf[off..off + 32], &value.to_be_bytes::<32>());
                    assert!(buf[..off].iter().all(|&b| b == 0xAA), "pad {pad} len {len}");
                    assert!(
                        buf[off + 32..].iter().all(|&b| b == 0xAA),
                        "pad {pad} len {len}"
                    );
                    buf.fill(0xAA);
                    buf[off..off + 32].copy_from_slice(&value.to_be_bytes::<32>());
                    assert_eq!(read_u256_be(&buf, off), value, "pad {pad} len {len}");
                }
            }
        }
    }

    #[test]
    fn bswap64_matches_swap_bytes() {
        let mut v = 0x0123_4567_89ab_cdefu64;
        for _ in 0..64 {
            assert_eq!(bswap64(v), v.swap_bytes());
            v = v.rotate_left(7) ^ 0x9e37_79b9_7f4a_7c15;
        }
    }

    #[cfg(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    ))]
    #[test]
    fn bswap64_masks_m8_does_not_alias_m16() {
        #[inline(never)]
        fn only_m8() -> u64 {
            bswap64_masks().1
        }
        assert_eq!(core::hint::black_box(only_m8()), 0x00ff_00ff_00ff_00ff);
        let (m16, m8) = bswap64_masks();
        assert_eq!(core::hint::black_box(m16), 0x0000_ffff_0000_ffff);
        assert_eq!(core::hint::black_box(m8), 0x00ff_00ff_00ff_00ff);
    }

    /// `read_be_immediate::<N>` against `U256::try_from_be_slice` for every
    /// N and every alignment of the immediate; the buffer carries a word of
    /// slack on both sides (the containing-word contract) and the bytes after
    /// the immediate are non-zero so a leak would show.
    fn check_immediate<const N: usize>(rng: &mut u64) {
        for off in 0..8usize {
            let mut buf = vec![0u8; 8 + off + N + 8];
            for b in buf.iter_mut() {
                *rng ^= *rng << 13;
                *rng ^= *rng >> 7;
                *rng ^= *rng << 17;
                *b = (*rng as u8) | 1;
            }
            if off % 3 == 0 {
                buf[8 + off] = 0;
                buf[8 + off + N / 2] = 0;
            }
            let imm = &buf[8 + off..8 + off + N];
            let want = U256::try_from_be_slice(imm).unwrap();
            let got = unsafe { read_be_immediate::<N>(imm.as_ptr()) };
            assert_eq!(got, want, "N {N} off {off}");
        }
    }

    #[test]
    fn immediate_all_sizes_all_alignments() {
        let mut rng = 0xfeed_face_cafe_beefu64;
        macro_rules! check {
            ($($n:literal)*) => { $( check_immediate::<$n>(&mut rng); )* };
        }
        check!(1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32);
    }
}
