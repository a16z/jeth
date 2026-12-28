//! Word-wise big-endian transfers on byte buffers.
//!
//! Uses direct unaligned `u64` loads and stores (`+unaligned-scalar-mem` on the
//! RV64 guest) paired with [`bswap64`], keeping every access strictly inside
//! the caller's byte range with zero over-read.

use primitives::U256;

/// Reads the 32-byte big-endian word at `data[offset..offset + 32]` (MLOAD,
/// CALLDATALOAD) with unaligned `u64` loads.
///
/// # Panics
///
/// Panics if `offset + 32` overflows or exceeds `data.len()`.
#[inline(always)]
pub(crate) fn read_u256_be(data: &[u8], offset: usize) -> U256 {
    let end = offset.checked_add(32).expect("word read offset overflow");
    let word = &data[offset..end];
    // SAFETY: `word` is a checked 32-byte slice inside `data`.
    let (l0, l1, l2, l3) = unsafe {
        let p = word.as_ptr().cast::<u64>();
        (
            p.read_unaligned(),
            p.add(1).read_unaligned(),
            p.add(2).read_unaligned(),
            p.add(3).read_unaligned(),
        )
    };
    u256_from_be_words(l0, l1, l2, l3)
}

/// Reads the 32-byte big-endian word at `data[offset..offset + 32]` directly
/// into `dst` one limb at a time so callers avoid keeping all four swapped limbs live.
///
/// # Panics
///
/// Panics if `offset + 32` overflows or exceeds `data.len()`.
///
/// # Safety
///
/// `dst` must be valid for writing a `U256` and must not overlap
/// `data[offset..offset + 32]`.
#[cfg(any(
    test,
    all(
        target_arch = "riscv64",
        target_os = "none",
        feature = "push-jump-fusion",
        not(feature = "jolt-byte-swap")
    )
))]
#[inline(always)]
pub(crate) unsafe fn read_u256_be_into(data: &[u8], offset: usize, dst: *mut U256) {
    let end = offset.checked_add(32).expect("word read offset overflow");
    let word = &data[offset..end];
    let p = word.as_ptr().cast::<u64>();
    let out = dst.cast::<u64>();
    #[cfg(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    ))]
    {
        let l0 = p.read_unaligned();
        let l1 = p.add(1).read_unaligned();
        let l2 = p.add(2).read_unaligned();
        if (l0 | l1 | l2) == 0 {
            let l3 = p.add(3).read_unaligned();
            let low = if (l3 << 8) == 0 {
                l3 >> 56
            } else if (l3 << 16) == 0 {
                (l3 >> 56) | ((l3 << 8) >> 48)
            } else {
                bswap64(l3)
            };
            out.write(low);
            out.add(1).write(0);
            out.add(2).write(0);
            out.add(3).write(0);
            return;
        }
        let (m16, m8) = bswap64_masks();
        out.add(3).write(if l0 == 0 {
            0
        } else {
            bswap64_with_masks(l0, m16, m8)
        });
        out.add(2).write(if l1 == 0 {
            0
        } else {
            bswap64_with_masks(l1, m16, m8)
        });
        out.add(1).write(if l2 == 0 {
            0
        } else {
            bswap64_with_masks(l2, m16, m8)
        });
        let l3 = p.add(3).read_unaligned();
        out.write(if l3 == 0 {
            0
        } else {
            bswap64_with_masks(l3, m16, m8)
        });
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    )))]
    {
        out.write(bswap64(p.add(3).read_unaligned()));
        out.add(1).write(bswap64(p.add(2).read_unaligned()));
        out.add(2).write(bswap64(p.add(1).read_unaligned()));
        out.add(3).write(bswap64(p.read_unaligned()));
    }
}

/// Reads `slice[offset..]` (with `0 < slice.len() - offset < 32`) as a
/// right-zero-padded 32-byte big-endian word directly into `dst`.
///
/// # Safety
///
/// `offset < slice.len()`, and `dst` must be valid for writing a `U256`.
#[cfg(any(
    test,
    all(
        target_arch = "riscv64",
        target_os = "none",
        feature = "push-jump-fusion",
        not(feature = "jolt-byte-swap")
    )
))]
#[cold]
#[inline(never)]
pub(crate) unsafe fn read_u256_be_partial_into(slice: &[u8], offset: usize, dst: *mut U256) {
    let mut word = [0u8; 32];
    let tail = &slice[offset..];
    let count = 32.min(tail.len());
    word[..count].copy_from_slice(&tail[..count]);
    read_u256_be_into(&word, 0, dst);
}

/// Reads a 32-byte big-endian word directly into `dst` without zero-limb
/// branches (for uniformly random digests like Keccak-256).
///
/// # Safety
///
/// `dst` must be valid for writing a `U256` and must not overlap `word`.
#[inline(always)]
pub(crate) unsafe fn read_u256_be_dense_into(word: &[u8; 32], dst: *mut U256) {
    let p = word.as_ptr().cast::<u64>();
    let out = dst.cast::<u64>();
    #[cfg(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    ))]
    {
        let (m16, m8) = bswap64_masks();
        out.add(3)
            .write(bswap64_with_masks(p.read_unaligned(), m16, m8));
        out.add(2)
            .write(bswap64_with_masks(p.add(1).read_unaligned(), m16, m8));
        out.add(1)
            .write(bswap64_with_masks(p.add(2).read_unaligned(), m16, m8));
        out.write(bswap64_with_masks(p.add(3).read_unaligned(), m16, m8));
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    )))]
    {
        out.write(bswap64(p.add(3).read_unaligned()));
        out.add(1).write(bswap64(p.add(2).read_unaligned()));
        out.add(2).write(bswap64(p.add(1).read_unaligned()));
        out.add(3).write(bswap64(p.read_unaligned()));
    }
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
            } else if (l3 << 16) == 0 {
                (l3 >> 56) | ((l3 << 8) >> 48)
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

/// Writes `value` as a 32-byte big-endian word at `dst` with unaligned `u64` stores.
///
/// Streams each limb directly to memory rather than holding all four swapped
/// words live at once so the threaded RV64 `MSTORE` handlers avoid register spills.
///
/// # Safety
///
/// `dst` must be valid for writing 32 bytes.
#[inline(always)]
pub(crate) unsafe fn write_u256_be_ptr(dst: *mut u8, value: &U256) {
    let p = dst.cast::<u64>();
    let limbs = value.as_limbs();
    #[cfg(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    ))]
    {
        if (limbs[1] | limbs[2] | limbs[3]) == 0 {
            p.write_unaligned(0);
            p.add(1).write_unaligned(0);
            p.add(2).write_unaligned(0);
            let l0 = limbs[0];
            let v3 = if (l0 >> 8) == 0 {
                l0 << 56
            } else if (l0 >> 16) == 0 {
                (l0 << 56) | ((l0 >> 8) << 48)
            } else {
                bswap64(l0)
            };
            p.add(3).write_unaligned(v3);
            return;
        }
        let (m16, m8) = bswap64_masks();
        let l3 = limbs[3];
        p.write_unaligned(if l3 == 0 {
            0
        } else {
            bswap64_with_masks(l3, m16, m8)
        });
        let l2 = limbs[2];
        p.add(1).write_unaligned(if l2 == 0 {
            0
        } else {
            bswap64_with_masks(l2, m16, m8)
        });
        let l1 = limbs[1];
        p.add(2).write_unaligned(if l1 == 0 {
            0
        } else {
            bswap64_with_masks(l1, m16, m8)
        });
        let l0 = limbs[0];
        p.add(3).write_unaligned(if l0 == 0 {
            0
        } else {
            bswap64_with_masks(l0, m16, m8)
        });
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    )))]
    {
        p.write_unaligned(bswap64(limbs[3]));
        p.add(1).write_unaligned(bswap64(limbs[2]));
        p.add(2).write_unaligned(bswap64(limbs[1]));
        p.add(3).write_unaligned(bswap64(limbs[0]));
    }
}

/// Writes `value` as the 32-byte big-endian word at `data[offset..offset + 32]`
/// (MSTORE) with unaligned `u64` stores.
///
/// # Panics
///
/// Panics if `offset + 32` overflows or exceeds `data.len()`.
#[inline(always)]
pub(crate) fn write_u256_be(data: &mut [u8], offset: usize, value: &U256) {
    let end = offset.checked_add(32).expect("word write offset overflow");
    let word = &mut data[offset..end];
    // SAFETY: `word` is a checked 32-byte mutable slice inside `data`.
    unsafe { write_u256_be_ptr(word.as_mut_ptr(), value) };
}

#[cfg(all(
    target_arch = "riscv64",
    target_os = "none",
    not(feature = "jolt-byte-swap")
))]
static BSWAP64_M16: u64 = 0x0000_ffff_0000_ffff;

#[cfg(all(
    target_arch = "riscv64",
    not(all(target_os = "none", feature = "jolt-byte-swap"))
))]
#[inline(always)]
fn bswap64_masks() -> (u64, u64) {
    #[cfg(target_os = "none")]
    {
        let m16: u64;
        let m8: u64;
        // SAFETY: PC-relative read from immutable `BSWAP64_M16` under the guest's
        // static medany code model, followed by register-only shift and xor.
        unsafe {
            core::arch::asm!(
                "1:",
                "auipc {m16}, %pcrel_hi({sym})",
                "ld    {m16}, %pcrel_lo(1b)({m16})",
                "slli  {m8}, {m16}, 8",
                "xor   {m8}, {m8}, {m16}",
                sym = sym BSWAP64_M16,
                m16 = out(reg) m16,
                m8 = out(reg) m8,
                options(pure, readonly, nostack),
            );
        }
        (m16, m8)
    }
    #[cfg(not(target_os = "none"))]
    {
        let mut m16: u64 = 0x0000_ffff_0000_ffff;
        let m8: u64;
        // SAFETY: register-only arithmetic deriving `0x00ff_00ff_00ff_00ff` from `m16`.
        // Marking `m16` `inout` prevents LLVM from re-materializing the 4-instruction
        // constant before each limb's `bswap64_with_masks`.
        unsafe {
            core::arch::asm!(
                "slli {m8}, {m16}, 8",
                "xor  {m8}, {m8}, {m16}",
                m16 = inout(reg) m16,
                m8 = out(reg) m8,
                options(pure, nomem, nostack),
            );
        }
        (m16, m8)
    }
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

/// Reads `K` big-endian bytes (`1 <= K <= 7`) at `p` without reading past `p + K`.
#[inline(always)]
unsafe fn read_be_partial<const K: usize>(p: *const u8) -> u64 {
    const { assert!(1 <= K && K <= 7) };
    let mut v = *p as u64;
    let mut i = 1;
    while i < K {
        v = (v << 8) | (*p.add(i) as u64);
        i += 1;
    }
    v
}

#[inline(always)]
unsafe fn read_be_limb_at(p: *const u8, offset: usize) -> u64 {
    p.add(offset).cast::<u64>().read_unaligned()
}

/// Decodes the `N`-byte (`1..=32`) big-endian PUSH immediate at `p` into
/// little-endian `[u64; 4]` limbs without reading past `[p, p + N)`.
///
/// Full trailing 8-byte limbs use direct unaligned `u64` loads + [`bswap64`]
/// (sharing `bswap64_masks` across limbs when `N >= 16`); any leading `1..=7`
/// bytes use byte shift-or, avoiding cross-limb shifts and any over-read.
#[inline(always)]
unsafe fn read_be_immediate_limbs<const N: usize>(p: *const u8) -> [u64; 4] {
    const { assert!(1 <= N && N <= 32) };
    let full = N / 8;
    let rem = N % 8;
    let mut limbs = [0u64; 4];

    #[cfg(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    ))]
    {
        if full >= 2 {
            let (m16, m8) = bswap64_masks();
            let mut i = 0;
            while i < full {
                let raw = read_be_limb_at(p, N - 8 * (i + 1));
                limbs[i] = if raw == 0 {
                    0
                } else {
                    bswap64_with_masks(raw, m16, m8)
                };
                i += 1;
            }
        } else if full == 1 {
            let raw = read_be_limb_at(p, N - 8);
            limbs[0] = if raw == 0 { 0 } else { bswap64(raw) };
        }
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    )))]
    {
        let mut i = 0;
        while i < full {
            limbs[i] = bswap64(read_be_limb_at(p, N - 8 * (i + 1)));
            i += 1;
        }
    }

    match rem {
        0 => {}
        1 => limbs[full] = read_be_partial::<1>(p),
        2 => limbs[full] = read_be_partial::<2>(p),
        3 => limbs[full] = read_be_partial::<3>(p),
        4 => limbs[full] = read_be_partial::<4>(p),
        5 => limbs[full] = read_be_partial::<5>(p),
        6 => limbs[full] = read_be_partial::<6>(p),
        _ => limbs[full] = read_be_partial::<7>(p),
    }

    limbs
}

/// Reads the `N`-byte (1..=32) big-endian PUSH immediate at `p` as a `U256`,
/// touching only `[p, p + N)`.
///
/// # Safety
///
/// `p` must point at `N` readable bytes.
#[inline(always)]
pub(crate) unsafe fn read_be_immediate<const N: usize>(p: *const u8) -> U256 {
    U256::from_limbs(read_be_immediate_limbs::<N>(p))
}

/// Decodes the `N`-byte (1..=32) big-endian PUSH immediate at `p` directly
/// into `dst` one limb at a time so multi-limb `PUSH16..32` handlers do not
/// keep all four limbs live across `bswap64` masks.
///
/// # Safety
///
/// `p` must point at `N` readable bytes, and `dst` must be valid for writing a
/// `U256`.
#[cfg(any(
    test,
    all(
        target_arch = "riscv64",
        target_os = "none",
        feature = "push-jump-fusion",
        not(feature = "jolt-byte-swap")
    )
))]
#[inline(always)]
pub(crate) unsafe fn write_be_immediate<const N: usize>(p: *const u8, dst: *mut U256) {
    const { assert!(1 <= N && N <= 32) };
    let full = N / 8;
    let rem = N % 8;
    let out = dst.cast::<u64>();

    let used = full + usize::from(rem != 0);
    let mut j = used;
    while j < 4 {
        out.add(j).write(0);
        j += 1;
    }

    match rem {
        0 => {}
        1 => out.add(full).write(read_be_partial::<1>(p)),
        2 => out.add(full).write(read_be_partial::<2>(p)),
        3 => out.add(full).write(read_be_partial::<3>(p)),
        4 => out.add(full).write(read_be_partial::<4>(p)),
        5 => out.add(full).write(read_be_partial::<5>(p)),
        6 => out.add(full).write(read_be_partial::<6>(p)),
        _ => out.add(full).write(read_be_partial::<7>(p)),
    }

    #[cfg(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    ))]
    {
        if full >= 2 {
            let (m16, m8) = bswap64_masks();
            let mut i = 0;
            while i < full {
                let raw = read_be_limb_at(p, N - 8 * (i + 1));
                let limb = if N == 20 {
                    bswap64_with_masks(raw, m16, m8)
                } else if raw == 0 {
                    0
                } else {
                    bswap64_with_masks(raw, m16, m8)
                };
                out.add(i).write(limb);
                i += 1;
            }
        } else if full == 1 {
            let raw = read_be_limb_at(p, N - 8);
            let limb = if raw == 0 { 0 } else { bswap64(raw) };
            out.write(limb);
        }
    }
    #[cfg(not(all(
        target_arch = "riscv64",
        not(all(target_os = "none", feature = "jolt-byte-swap"))
    )))]
    {
        let mut i = 0;
        while i < full {
            out.add(i)
                .write(bswap64(read_be_limb_at(p, N - 8 * (i + 1))));
            i += 1;
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn read_write_all_alignments() {
        let values = [
            U256::ZERO,
            U256::from(0x80u64),
            U256::from(0x0100u64),
            U256::from(0x1234u64),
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
                    let mut out = U256::MAX;
                    // SAFETY: `off + 32 <= buf.len()` and `out` is a distinct local `U256`.
                    unsafe { read_u256_be_into(&buf, off, &mut out) };
                    assert_eq!(out, value, "into pad {pad} len {len}");
                    out = U256::MAX;
                    let word: &[u8; 32] = buf[off..off + 32].try_into().unwrap();
                    // SAFETY: `out` is a distinct local `U256`.
                    unsafe { read_u256_be_dense_into(word, &mut out) };
                    assert_eq!(out, value, "dense pad {pad} len {len}");
                }
            }
        }
    }

    #[cfg(feature = "std")]
    #[test]
    fn read_write_u256_be_check_bounds() {
        let short = [0xaa_u8; 32];
        assert!(std::panic::catch_unwind(|| read_u256_be(&[], 0)).is_err());
        assert!(std::panic::catch_unwind(|| read_u256_be(&short, 1)).is_err());
        assert!(std::panic::catch_unwind(|| read_u256_be(&short, usize::MAX)).is_err());

        let mut dst = [0xaa_u8; 32];
        let val = U256::from(1);
        assert!(std::panic::catch_unwind(|| write_u256_be(&mut [], 0, &val)).is_err());
        let res1 = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            write_u256_be(&mut dst, 1, &val);
        }));
        assert!(res1.is_err());
        let res_ovf = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            write_u256_be(&mut dst, usize::MAX, &val);
        }));
        assert!(res_ovf.is_err());
        assert_eq!(dst, [0xaa_u8; 32]);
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

    fn check_immediate<const N: usize>(rng: &mut u64) {
        let mut exact = vec![0u8; N];
        for b in exact.iter_mut() {
            *rng ^= *rng << 13;
            *rng ^= *rng >> 7;
            *rng ^= *rng << 17;
            *b = (*rng as u8) | 1;
        }
        let want_exact = U256::try_from_be_slice(&exact).unwrap();
        let mut written_exact = U256::MAX;
        // SAFETY: `exact` holds `N` readable bytes and `written_exact` is a local `U256`.
        let got_exact = unsafe {
            write_be_immediate::<N>(exact.as_ptr(), &mut written_exact);
            read_be_immediate::<N>(exact.as_ptr())
        };
        assert_eq!(got_exact, want_exact, "exact N {N}");
        assert_eq!(written_exact, want_exact, "write exact N {N}");

        for off in 0..8usize {
            let mut buf = vec![0u8; off + N + 8];
            for b in buf.iter_mut() {
                *rng ^= *rng << 13;
                *rng ^= *rng >> 7;
                *rng ^= *rng << 17;
                *b = (*rng as u8) | 1;
            }
            if off % 3 == 0 {
                buf[off] = 0;
                buf[off + N / 2] = 0;
            }
            let imm = &buf[off..off + N];
            let want = U256::try_from_be_slice(imm).unwrap();
            let mut written = U256::MAX;
            // SAFETY: `imm` holds `N` readable bytes and `written` is a local `U256`.
            let got = unsafe {
                write_be_immediate::<N>(imm.as_ptr(), &mut written);
                read_be_immediate::<N>(imm.as_ptr())
            };
            assert_eq!(got, want, "N {N} off {off}");
            assert_eq!(written, want, "write N {N} off {off}");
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
