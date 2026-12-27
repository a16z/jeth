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

use crate::word::{load, load1, load2, load4, store};
use core::mem::MaybeUninit;

const RATE: usize = 136;
const RATE_LANES: usize = RATE / 8;
const LANES: usize = 25;
const LAST_PAD: u64 = 1 << 63;

/// Expands `$body` once per listed lane, with `$i` bound to the lane index
/// as a constant, so every access below has a fixed immediate offset.
macro_rules! lanes {
    ($i:ident in [$($n:literal)*] $body:block) => {
        $({
            const $i: usize = $n;
            $body
        })*
    };
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
unsafe fn permute(state: *mut u64) {
    // SAFETY: `state` is 25 writable, 8-aligned lanes.
    unsafe { core::arch::asm!(".word 0xc200000b", in("a0") state, options(nostack)) };
}

#[cfg(target_arch = "riscv64")]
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

#[inline(always)]
unsafe fn write_lane<const LANE: usize>(buf: *mut u64, v: u64) {
    // SAFETY: `buf` points to an 8-aligned stack buffer with `LANE` in bounds.
    // Volatile prevents LLVM from collapsing unrolled stores into a `memset` or
    // `memcpy` call while still addressing stack slots directly via `sp`.
    unsafe { buf.add(LANE).write_volatile(v) };
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
unsafe fn absorb_blocks(state: *mut u64, mut p: *const u8, mut rem: usize) -> (*const u8, usize) {
    // SAFETY: `state` is 25 writable 8-aligned lanes and `p` is 8-aligned and
    // readable for `rem >= RATE` bytes; `KECCAKF_XOR` leaves `a0` and `a1`
    // unchanged.
    unsafe {
        core::arch::asm!(
            "2:",
            ".word 0xc200100b",
            "addi {rem}, {rem}, -136",
            "addi a1, a1, 136",
            "bgeu {rem}, {rate}, 2b",
            rem = inout(reg) rem,
            rate = in(reg) RATE,
            in("a0") state,
            inout("a1") p,
            options(nostack),
        );
    }
    (p, rem)
}

#[cfg(not(target_arch = "riscv64"))]
#[inline(always)]
unsafe fn absorb_blocks(state: *mut u64, mut p: *const u8, mut rem: usize) -> (*const u8, usize) {
    // SAFETY: as on riscv64.
    unsafe {
        while rem >= RATE {
            absorb(state, p);
            (p, rem) = (p.add(RATE), rem - RATE);
        }
    }
    (p, rem)
}

#[inline(always)]
unsafe fn load_neg8(p: *const u8) -> u64 {
    #[cfg(target_arch = "riscv64")]
    {
        let v;
        // SAFETY: the caller passes a pointer readable at `p - 8..p`.
        unsafe {
            core::arch::asm!(
                "ld {v}, -8({p})",
                p = in(reg) p,
                v = out(reg) v,
                options(nostack, pure, readonly, preserves_flags)
            );
        }
        v
    }
    #[cfg(not(target_arch = "riscv64"))]
    // SAFETY: as on riscv64.
    unsafe {
        load::<0>(p.sub(8))
    }
}

#[inline(always)]
unsafe fn copy_block(dst: *mut u64, src: *const u8) {
    // SAFETY: `dst` holds 17 lanes and `src` is readable for 136 bytes.
    unsafe {
        lanes!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16] {
            write_lane::<I>(dst, load::<{ 8 * I }>(src));
        });
    }
}

/// The padded final block for `$words` full lanes and precomputed `$tail`:
/// each lane is stored once.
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
#[inline(always)]
pub(crate) unsafe fn keccak256(src: *const u8, len: usize, out: *mut u8) {
    let mut state = MaybeUninit::<[u64; LANES]>::uninit();
    let mut block = MaybeUninit::<[u64; RATE_LANES]>::uninit();
    let state = state.as_mut_ptr().cast::<u64>();
    let block = block.as_mut_ptr().cast::<u64>();
    // SAFETY: `state` and `block` are local and 8-aligned, and `src` is
    // readable for `len` bytes; every block below reads inside it.
    unsafe {
        lanes!(I in [17 18 19 20 21 22 23 24] {
            write_lane::<I>(state, 0);
        });
        if len < RATE {
            if len == 64 {
                final_block_words!(state, src, 1, 8);
            } else if len == 32 {
                final_block_words!(state, src, 1, 4);
            } else {
                final_block(state, src, len);
            }
            permute(state);
        } else {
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
#[no_mangle]
unsafe extern "C" fn native_keccak256(bytes: *const u8, len: usize, output: *mut u8) {
    // SAFETY: alloy's contract: `bytes` is readable for `len` bytes and
    // `output` writable for 32.
    unsafe { keccak256(bytes, len, output) }
}

#[cfg(test)]
mod tests;
