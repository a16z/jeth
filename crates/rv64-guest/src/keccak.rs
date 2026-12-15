//! Keccak-256 for alloy's `native-keccak` hook on the two custom-0 Keccak
//! instructions (funct7 `0x61`, register fields zero; the README lists their
//! words): `KECCAKF` (funct3 0) permutes the 25 lanes at `a0`, and
//! `KECCAKF_XOR` (funct3 1) first XORs the 17 rate lanes at `a1` into them.
//! Both pointers must be 8-aligned.
//!
//! Message bytes are read with unaligned loads, one instruction each under
//! Zicclsm, and never past the end of the message.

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
unsafe fn permute(state: *mut u8) {
    // SAFETY: `state` is 25 writable, 8-aligned lanes.
    unsafe { core::arch::asm!(".word 0xc200000b", in("a0") state, options(nostack)) };
}

#[cfg(target_arch = "riscv64")]
#[inline(always)]
unsafe fn absorb(state: *mut u8, block: *const u8) {
    // SAFETY: `state` is 25 writable lanes and `block` 17 readable lanes,
    // both 8-aligned.
    unsafe {
        core::arch::asm!(".word 0xc200100b", in("a0") state, in("a1") block, options(nostack))
    };
}

#[cfg(not(target_arch = "riscv64"))]
unsafe fn permute(state: *mut u8) {
    // SAFETY: `state` is 25 writable, 8-aligned lanes.
    let lanes = unsafe { &mut *state.cast::<[u64; LANES]>() };
    keccak::Keccak::new().with_f1600(|f| f(lanes));
}

#[cfg(not(target_arch = "riscv64"))]
unsafe fn absorb(state: *mut u8, block: *const u8) {
    // SAFETY: as on riscv64; the ranges do not overlap.
    unsafe {
        let (state, block) = (state.cast::<u64>(), block.cast::<u64>());
        for i in 0..RATE_LANES {
            *state.add(i) ^= *block.add(i);
        }
        permute(state.cast());
    }
}

#[inline(always)]
unsafe fn copy_block(dst: *mut u8, src: *const u8) {
    // SAFETY: `dst` holds 17 lanes and `src` is readable for 136 bytes.
    unsafe {
        lanes!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16] {
            store::<{ 8 * I }>(dst, load::<{ 8 * I }>(src));
        });
    }
}

/// The padded final block for a length known only at run time: the `rem <
/// 136` message bytes at `src`, then Keccak's pad10*1.
#[inline(always)]
unsafe fn final_block(dst: *mut u8, src: *const u8, rem: usize) {
    let words = rem / 8;
    let bytes = rem % 8;
    // SAFETY: `dst` holds 17 lanes and `src` is readable for `rem` bytes;
    // the tail loads end at `src + rem`.
    unsafe {
        lanes!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15] {
            store::<{ 8 * I }>(dst, 0);
        });
        store::<{ 8 * (RATE_LANES - 1) }>(dst, LAST_PAD);
        let (mut d, mut s) = (dst, src);
        for _ in 0..words {
            store::<0>(d, load::<0>(s));
            (d, s) = (d.add(8), s.add(8));
        }
        let tail = match (bytes, words) {
            (0, _) => 0,
            (_, 1..) => load::<0>(src.add(rem - 8)) >> (64 - 8 * bytes),
            (1, 0) => load1::<0>(s),
            (2 | 3, 0) => load2::<0>(s) | load2::<0>(s.add(bytes - 2)) << (8 * (bytes - 2)),
            (_, 0) => load4::<0>(s) | load4::<0>(s.add(bytes - 4)) << (8 * (bytes - 4)),
        };
        let last = if words == RATE_LANES - 1 { LAST_PAD } else { 0 };
        store::<0>(d, tail | 1 << (8 * bytes) | last);
    }
}

/// The padded final block for a constant length of 8 to 135 bytes: each
/// lane is stored once.
macro_rules! final_block_of {
    ($dst:expr, $src:expr, $len:literal) => {{
        const LEN: usize = $len;
        const WORDS: usize = LEN / 8;
        const BYTES: usize = LEN % 8;
        const { assert!(8 <= LEN && LEN < RATE) };
        let (dst, src): (*mut u8, *const u8) = ($dst, $src);
        lanes!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16] {
            let lane = if I < WORDS {
                load::<{ 8 * I }>(src)
            } else if I == WORDS {
                let tail = if BYTES == 0 {
                    0
                } else {
                    load::<{ LEN - 8 }>(src).wrapping_shr((64 - 8 * BYTES) as u32)
                };
                let last = if I == RATE_LANES - 1 { LAST_PAD } else { 0 };
                tail | 1 << (8 * BYTES) | last
            } else if I < RATE_LANES - 1 {
                0
            } else {
                LAST_PAD
            };
            store::<{ 8 * I }>(dst, lane);
        });
    }};
}

/// Keccak-256 of the `len` bytes at `src`, written to the 32 bytes at `out`.
/// Neither pointer needs any alignment. `out` is written only after the
/// whole message has been read, so the two ranges may overlap.
#[inline(always)]
pub(crate) unsafe fn keccak256(src: *const u8, len: usize, out: *mut u8) {
    let mut state = MaybeUninit::<[u64; LANES]>::uninit();
    let mut block = MaybeUninit::<[u64; RATE_LANES]>::uninit();
    let state = state.as_mut_ptr().cast::<u8>();
    let block = block.as_mut_ptr().cast::<u8>();
    // SAFETY: `state` and `block` are local and 8-aligned, and `src` is
    // readable for `len` bytes; every block below reads inside it.
    unsafe {
        lanes!(I in [17 18 19 20 21 22 23 24] {
            store::<{ 8 * I }>(state, 0);
        });
        if len < RATE {
            match len {
                20 => final_block_of!(state, src, 20),
                32 => final_block_of!(state, src, 32),
                64 => final_block_of!(state, src, 64),
                _ => final_block(state, src, len),
            }
            permute(state);
        } else {
            let mut p = src;
            let mut rem = len;
            if (p as usize).is_multiple_of(8) {
                lanes!(I in [0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16] {
                    store::<{ 8 * I }>(state, 0);
                });
                while rem >= RATE {
                    absorb(state, p);
                    (p, rem) = (p.add(RATE), rem - RATE);
                }
            } else {
                copy_block(state, p);
                permute(state);
                (p, rem) = (p.add(RATE), rem - RATE);
                while rem >= RATE {
                    copy_block(block, p);
                    absorb(state, block);
                    (p, rem) = (p.add(RATE), rem - RATE);
                }
            }
            final_block(block, p, rem);
            absorb(state, block);
        }
        lanes!(I in [0 1 2 3] {
            store::<{ 8 * I }>(out, load::<{ 8 * I }>(state));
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
