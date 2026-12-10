//! `native_keccak256` core for the Jolt guest: alloy's `native-keccak` hook,
//! lowered onto the two Keccak-f[1600] inlines of `jolt-inlines-keccak256`
//! (opcode 0x0B, funct7 1): funct3 0 permutes the 25 lanes at `rs1`
//! (`Keccak256Permutation`); funct3 1 first XORs the 17 rate lanes at `rs2`
//! into them (`Keccak256AbsorbPermutation`, `sdk.rs:179`
//! `keccak256_absorb_permute`). The absorb variant costs 34 more trace rows
//! (17 `LD` + 17 `XOR`), so it is used only where it is cheapest: whole,
//! 8-aligned middle blocks read straight from the caller's memory. The first
//! block of every message is written into the still-zero rate lanes, and the
//! padded final block is XORed lane-wise into the state by the shim itself;
//! both then run the plain permutation. The last permutation of a message is
//! the digest-only variant (funct3 2, `Keccak256FinalPermutation`): it leaves
//! only the four digest lanes valid, which is all [`store_digest`] reads.
//!
//! Row discipline (one Jolt row per RV64 instruction, sub-word accesses expand
//! to 4–9 rows, misaligned `LD`/`SD` trap): every memory access below is an
//! 8-aligned `LD`/`SD`. Partial words are assembled from the aligned word(s)
//! that contain them — the containing-word pattern `mem.rs` uses for memcpy
//! boundaries — and the final block is padded word-wise, so no memset/memcpy
//! call and no byte store is ever issued.
//!
//! Volatile word ops keep LLVM from re-forming memset/memcpy calls out of the
//! copy/zero loops (the guest overrides those symbols) and from merging the
//! zero stores; they cost the same one row per `LD`/`SD`.
//!
//! Containing-word accesses: for a byte range `[p, p + n)` with `n >= 1` the
//! aligned words touched are exactly those holding at least one live byte, so
//! on the guest (flat, word-granular RAM — see `mem.rs`) they are addressable.
//! Those words also hold bytes outside the caller's slice (and the five-word
//! RMW of a misaligned digest slot writes them back unchanged), which no Rust
//! memory access may touch, so on riscv64 they are inline-asm `ld`/`sd`
//! ([`load_word`], [`store_word`]) that neither the abstract machine nor LLVM
//! sees as accesses to the caller's objects. Other targets build only the
//! native tests (`crates/guest/native-tests`), whose buffers carry word-sized
//! slack on both ends so the same accesses stay inside the allocation.

#[cfg(feature = "keccak-prefix-cache")]
#[path = "keccak_prefix.rs"]
mod prefix;
#[cfg(feature = "keccak-prefix-cache")]
#[path = "../../core/src/keccak_prefix_params.rs"]
mod prefix_params;

use super::mem::{load_word, store_word};
use core::mem::MaybeUninit;
use core::ptr::{read_volatile, write_volatile};

const RATE_BYTES: usize = 136;
const RATE_WORDS: usize = RATE_BYTES / 8;
const STATE_WORDS: usize = 25;
const DIGEST_WORDS: usize = 4;

/// Bounded exact-key cache for aligned 64- and 32-byte inputs (two tables of
/// `CACHE_SLOTS` entries; see [`cached_hash`]).
const CACHE_BITS: u32 = 10;
const CACHE_SLOTS: usize = 1 << CACHE_BITS;
const CACHE_MULTIPLIER: u64 = 0x9E37_79B9_7F4A_7C15;

/// One cache slot: the complete input words, their digest lanes and a
/// presence word (an all-zero key must not hit a slot never written).
#[derive(Clone, Copy)]
#[repr(C)]
struct CacheEntry<const N: usize> {
    key: [u64; N],
    digest: [u64; DIGEST_WORDS],
    live: u64,
}

impl<const N: usize> CacheEntry<N> {
    const EMPTY: Self = Self {
        key: [0; N],
        digest: [0; DIGEST_WORDS],
        live: 0,
    };
}

#[cfg(feature = "guest")]
static mut CACHE_64: [CacheEntry<8>; CACHE_SLOTS] = [CacheEntry::EMPTY; CACHE_SLOTS];

#[cfg(feature = "guest")]
static mut CACHE_32: [CacheEntry<4>; CACHE_SLOTS] = [CacheEntry::EMPTY; CACHE_SLOTS];

/// Table index of a key: multiplicative fold of its words, top bits.
#[inline(always)]
fn cache_index<const N: usize>(key: &[u64; N]) -> usize {
    let mut hash = 0u64;
    for word in key {
        hash = hash.wrapping_mul(CACHE_MULTIPLIER) ^ *word;
    }
    (hash >> (64 - CACHE_BITS)) as usize
}

/// Keccak-f[1600] on the 25 lanes at `state` (8-aligned).
#[inline(always)]
unsafe fn permute(state: *mut u64) {
    #[cfg(feature = "guest")]
    {
        use jolt_inlines_keccak256::KECCAK256_FUNCT7;
        use jolt_inlines_keccak256::{INLINE_OPCODE, KECCAK256_FUNCT3};
        // `Keccak256Permutation` (sequence_builder.rs): rs1 = state, rs2 unused.
        core::arch::asm!(
            ".insn r {opcode}, {funct3}, {funct7}, x0, {rs1}, x0",
            opcode = const INLINE_OPCODE,
            funct3 = const KECCAK256_FUNCT3,
            funct7 = const KECCAK256_FUNCT7,
            rs1 = in(reg) state,
            options(nostack)
        );
    }
    #[cfg(not(feature = "guest"))]
    f1600(state);
}

/// Keccak-f[1600] for the last permutation of a digest: only the four digest
/// lanes at `state` (8-aligned) are valid afterwards. On the guest the other
/// 21 lanes keep their input values (`Keccak256FinalPermutation`, whose last
/// round computes and stores the digest lanes alone, 83 rows fewer).
#[inline(always)]
unsafe fn permute_final(state: *mut u64) {
    #[cfg(feature = "guest")]
    {
        use jolt_inlines_keccak256::KECCAK256_FUNCT7;
        use jolt_inlines_keccak256::{INLINE_OPCODE, KECCAK256_FINAL_PERMUTE_FUNCT3};
        core::arch::asm!(
            ".insn r {opcode}, {funct3}, {funct7}, x0, {rs1}, x0",
            opcode = const INLINE_OPCODE,
            funct3 = const KECCAK256_FINAL_PERMUTE_FUNCT3,
            funct7 = const KECCAK256_FUNCT7,
            rs1 = in(reg) state,
            options(nostack)
        );
    }
    #[cfg(not(feature = "guest"))]
    f1600(state);
}

#[cfg(not(feature = "guest"))]
unsafe fn f1600(state: *mut u64) {
    keccak::Keccak::new().with_f1600(|f| f(&mut *state.cast::<[u64; STATE_WORDS]>()));
}

/// `state[i] ^= block[i]` over the 17 rate lanes, then Keccak-f[1600].
/// Both pointers 8-aligned and non-overlapping.
#[inline(always)]
unsafe fn absorb_permute(state: *mut u64, block: *const u64) {
    #[cfg(feature = "guest")]
    jolt_inlines_keccak256::keccak256_absorb_permute(state, block.cast());
    #[cfg(not(feature = "guest"))]
    {
        for i in 0..RATE_WORDS {
            *state.add(i) ^= *block.add(i);
        }
        f1600(state);
    }
}

/// Zeroes the eight capacity lanes of a fresh sponge state.
#[cfg(all(feature = "keccak-multiblock", not(feature = "guest")))]
#[inline(always)]
unsafe fn zero_capacity(state: *mut u64) {
    for i in RATE_WORDS..STATE_WORDS {
        write_volatile(state.add(i), 0);
    }
}

/// The one permutation of a message shorter than a rate block, whose padded
/// block is in the 17 rate lanes at `state` (8-aligned): only the four digest
/// lanes are valid afterwards. With `keccak-multiblock` the capacity lanes at
/// `state` are not read (`Keccak256FirstFinalPermutation` takes them as zero);
/// without it they must hold zero.
#[inline(always)]
unsafe fn permute_single_block(state: *mut u64) {
    #[cfg(all(feature = "keccak-multiblock", feature = "guest"))]
    jolt_inlines_keccak256::keccak256_first_final_permute(state);
    #[cfg(all(feature = "keccak-multiblock", not(feature = "guest")))]
    {
        zero_capacity(state);
        f1600(state);
    }
    #[cfg(not(feature = "keccak-multiblock"))]
    permute_final(state);
}

/// Absorbs the first `min(blocks, 3)` rate blocks (`blocks >= 1`) of a
/// message, 8-aligned at `src`, into a fresh sponge and writes the 25 lanes
/// to `state` (8-aligned), whose earlier contents are not read. Returns the
/// number of blocks absorbed. One inline call (`Keccak256FirstAbsorb1` to
/// `3`): the state stays in inline registers between the permutations and
/// every load precedes the first store, so `src` may be `state` itself.
#[cfg(feature = "keccak-multiblock")]
#[inline(always)]
unsafe fn absorb_first_blocks(state: *mut u64, src: *const u8, blocks: usize) -> usize {
    let first = blocks.min(3);
    #[cfg(feature = "guest")]
    {
        use jolt_inlines_keccak256::{
            keccak256_first_absorb_1, keccak256_first_absorb_2, keccak256_first_absorb_3,
        };
        match first {
            1 => keccak256_first_absorb_1(state, src),
            2 => keccak256_first_absorb_2(state, src),
            _ => keccak256_first_absorb_3(state, src),
        }
    }
    #[cfg(not(feature = "guest"))]
    {
        // The first block is read before the capacity lanes are written.
        copy_words::<false>(state, src.cast(), RATE_WORDS);
        zero_capacity(state);
        f1600(state);
        for block in 1..first {
            absorb_permute(state, src.add(block * RATE_BYTES).cast());
        }
    }
    first
}

/// Absorbs `blocks` whole rate blocks, 8-aligned at `src`, into the 25 lanes
/// at `state`: two per inline call (`Keccak256Absorb2`) while two remain.
#[cfg(all(feature = "keccak-multiblock", not(feature = "keccak-tailblock")))]
#[inline(always)]
unsafe fn absorb_blocks(state: *mut u64, mut src: *const u8, mut blocks: usize) {
    while blocks >= 2 {
        #[cfg(feature = "guest")]
        jolt_inlines_keccak256::keccak256_absorb_2(state, src);
        #[cfg(not(feature = "guest"))]
        {
            absorb_permute(state, src.cast());
            absorb_permute(state, src.add(RATE_BYTES).cast());
        }
        src = src.add(2 * RATE_BYTES);
        blocks -= 2;
    }
    if blocks == 1 {
        absorb_permute(state, src.cast());
    }
}

/// Builds the padded final block of a message in the 17 lanes at `block`
/// (8-aligned): the `rem < 136` stream bytes at `src` (any alignment), then
/// `0x01`, zeros, `0x80`. Each lane is written once by the constant-length
/// body of [`merge_short_block`]. Out of line: the 136 bodies exist once
/// more in the image, not once more at every hash site.
#[cfg(feature = "keccak-tailblock")]
#[inline(never)]
unsafe fn pad_tail_block(block: *mut u64, src: *const u8, rem: usize) {
    macro_rules! arms {
        ($($len:literal)*) => {
            match rem {
                $($len => merge_short_block::<$len>(block, src),)*
                _ => unreachable!(),
            }
        };
    }
    arms!(
        0 1 2 3 4 5 6 7 8 9 10 11 12 13 14 15 16 17 18 19 20 21 22 23 24 25 26 27 28 29 30 31 32
        33 34 35 36 37 38 39 40 41 42 43 44 45 46 47 48 49 50 51 52 53 54 55 56 57 58 59 60 61
        62 63 64 65 66 67 68 69 70 71 72 73 74 75 76 77 78 79 80 81 82 83 84 85 86 87 88 89 90
        91 92 93 94 95 96 97 98 99 100 101 102 103 104 105 106 107 108 109 110 111 112 113 114
        115 116 117 118 119 120 121 122 123 124 125 126 127 128 129 130 131 132 133 134 135
    );
}

/// Finishes a hash whose padded final block is in the 17 lanes at `tail`
/// (8-aligned, see [`pad_tail_block`]): absorbs the `blocks` whole rate
/// blocks at the 8-aligned `src`, then the final block, and leaves the four
/// digest lanes in lanes `0..4` at `tail`. With `fresh` the sponge is the
/// zero state (`blocks >= 1`) and the 25 lanes at `state` are scratch that
/// need not be initialized; otherwise `state` holds the lanes absorbed so
/// far. `state` is written only when more than three whole blocks are left,
/// so with `!fresh && blocks <= 3` it may be a state shared with others.
/// The fused inlines (`Keccak256First1Final` to `3`, `Keccak256Absorb0Final`
/// to `3`) keep the state in inline registers from the first load to the
/// digest and load everything before their four stores.
#[cfg(feature = "keccak-tailblock")]
#[inline(always)]
unsafe fn finish_with_tail(
    fresh: bool,
    state: *mut u64,
    mut src: *const u8,
    mut blocks: usize,
    tail: *mut u64,
) {
    debug_assert!(!fresh || blocks >= 1);
    #[cfg(feature = "guest")]
    {
        use jolt_inlines_keccak256::{
            keccak256_absorb_0_final, keccak256_absorb_1_final, keccak256_absorb_2,
            keccak256_absorb_2_final, keccak256_absorb_3_final, keccak256_first_1_final,
            keccak256_first_2_final, keccak256_first_3_final, keccak256_first_absorb_3,
        };
        if fresh && blocks <= 3 {
            match blocks {
                1 => keccak256_first_1_final(src, tail),
                2 => keccak256_first_2_final(src, tail),
                _ => keccak256_first_3_final(src, tail),
            }
            return;
        }
        if fresh {
            keccak256_first_absorb_3(state, src);
            src = src.add(3 * RATE_BYTES);
            blocks -= 3;
        }
        while blocks > 3 {
            keccak256_absorb_2(state, src);
            src = src.add(2 * RATE_BYTES);
            blocks -= 2;
        }
        match blocks {
            0 => keccak256_absorb_0_final(state, src, tail),
            1 => keccak256_absorb_1_final(state, src, tail),
            2 => keccak256_absorb_2_final(state, src, tail),
            _ => keccak256_absorb_3_final(state, src, tail),
        }
    }
    #[cfg(not(feature = "guest"))]
    {
        // The reference sponge on a private copy: `state` is never written.
        let mut lanes = [0u64; STATE_WORDS];
        if !fresh {
            copy_words::<false>(lanes.as_mut_ptr(), state, STATE_WORDS);
        }
        while blocks > 0 {
            absorb_permute(lanes.as_mut_ptr(), src.cast());
            src = src.add(RATE_BYTES);
            blocks -= 1;
        }
        absorb_permute(lanes.as_mut_ptr(), tail.cast_const());
        for (i, lane) in lanes.iter().enumerate().take(DIGEST_WORDS) {
            write_volatile(tail.add(i), *lane);
        }
    }
}

/// The counts of whole words that take the one-block inline: the counts
/// with the most calls on the reference block. Every other count keeps the
/// copying path, so that each compiled copy of the hash expands only these.
#[cfg(feature = "keccak-shortblock")]
#[inline(always)]
const fn short_hot(words: usize) -> bool {
    matches!(words, 4 | 8 | 10 | 14)
}

/// The whole hash of a message shorter than one rate block whose `words`
/// whole 8-byte words are at the 8-aligned `src`: lane `words` of the padded
/// block (last bytes, `0x01`, and `0x80` at byte 7 when `words == 16`) is
/// the word at `lane`; the four digest lanes go to the 8-aligned `dst`.
/// Every read precedes the four writes, so `dst` may overlap `lane` or the
/// message.
/// `words` must satisfy `short_hot`. On the guest this is one one-block
/// inline of `jolt_inlines_keccak256`.
#[cfg(feature = "keccak-shortblock")]
#[inline(always)]
unsafe fn short_block(words: usize, lane: *const u64, src: *const u64, dst: *mut u64) {
    #[cfg(feature = "guest")]
    {
        match words {
            4 => jolt_inlines_keccak256::keccak256_short_4(lane, src, dst),
            8 => jolt_inlines_keccak256::keccak256_short_8(lane, src, dst),
            10 => jolt_inlines_keccak256::keccak256_short_10(lane, src, dst),
            14 => jolt_inlines_keccak256::keccak256_short_14(lane, src, dst),
            _ => core::hint::unreachable_unchecked(),
        }
    }
    #[cfg(not(feature = "guest"))]
    {
        let mut lanes = [0u64; STATE_WORDS];
        for (i, word) in lanes.iter_mut().enumerate().take(words) {
            *word = read_volatile(src.add(i));
        }
        lanes[words] = read_volatile(lane);
        if words < RATE_WORDS - 1 {
            lanes[RATE_WORDS - 1] = 1 << 63;
        }
        f1600(lanes.as_mut_ptr());
        for (i, word) in lanes.iter().enumerate().take(DIGEST_WORDS) {
            write_volatile(dst.add(i), *word);
        }
    }
}

/// A whole aligned one-block hash: builds the padded lane, runs the one-block
/// inline for the count of whole words, and stores the digest lanes after
/// the last load, straight to an aligned `out` (which may overlap the input).
#[cfg(feature = "keccak-shortblock")]
#[inline(always)]
unsafe fn short_aligned(src: *const u8, rem: usize, out: *mut u8) {
    let mut buf = MaybeUninit::<[u64; DIGEST_WORDS]>::uninit();
    let buf = buf.as_mut_ptr().cast::<u64>();
    let words = rem >> 3;
    let r = rem & 7;
    // The word at src + 8 * words holds stream bytes only when r > 0.
    let data = if r != 0 {
        load_word::<0>(src.cast::<u64>().add(words))
    } else {
        0
    };
    let pad = 1u64 << (8 * r);
    let top = ((rem >> 7) as u64) << 63;
    write_volatile(buf, (data & (pad - 1)) | pad | top);
    let direct = out as usize & 7 == 0;
    let dst = if direct { out.cast::<u64>() } else { buf };
    short_block(words, buf, src.cast(), dst);
    if !direct {
        store_digest(buf, out);
    }
}

#[inline(always)]
unsafe fn put<const XOR: bool>(p: *mut u64, v: u64) {
    if XOR {
        write_volatile(p, read_volatile(p) ^ v);
    } else {
        write_volatile(p, v);
    }
}

/// Merges `n` whole words from the 8-aligned `src` into the 8-aligned `dst`
/// (see [`put`]). Unrolled by four so loop control stays under one row per
/// word; a constant `n` folds to straight-line code.
#[inline(always)]
unsafe fn copy_words<const XOR: bool>(mut dst: *mut u64, mut src: *const u64, n: usize) {
    let end4 = src.add(n & !3);
    let end = src.add(n);
    while src != end4 {
        let a = read_volatile(src);
        let b = read_volatile(src.add(1));
        let c = read_volatile(src.add(2));
        let d = read_volatile(src.add(3));
        put::<XOR>(dst, a);
        put::<XOR>(dst.add(1), b);
        put::<XOR>(dst.add(2), c);
        put::<XOR>(dst.add(3), d);
        src = src.add(4);
        dst = dst.add(4);
    }
    while src != end {
        put::<XOR>(dst, read_volatile(src));
        src = src.add(1);
        dst = dst.add(1);
    }
}

/// Merges the first `n` whole little-endian words of the byte stream at `src`
/// (`src % 8 != 0`, stream length >= max(8n, 1)) into the 8-aligned `dst`,
/// combining consecutive aligned words `W[i] = *((src & !7) + 8i)`. Only
/// `W[0..=n]` are read; each holds at least one stream byte. Returns `W[n]`
/// so a trailing partial word can be finished without reloading it.
#[inline(always)]
unsafe fn gather_words<const XOR: bool>(dst: *mut u64, src: *const u8, n: usize) -> u64 {
    let s = ((src as usize & 7) * 8) as u32;
    let base = ((src as usize) & !7) as *const u64;
    let mut cur = load_word::<0>(base);
    for i in 0..n {
        let next = load_word::<1>(base.wrapping_add(i));
        put::<XOR>(dst.add(i), (cur >> s) | (next << (64 - s)));
        cur = next;
    }
    cur
}

/// Merges the padded final block — the `rem < 136` stream bytes at `src`,
/// then `0x01`, zeros, `0x80` (Keccak pad10*1) — into the 17 rate lanes at
/// `dst`: written when `!XOR` (a single-block message: the lanes hold nothing
/// yet), XORed lane-wise when `XOR` (the state already carries earlier blocks).
#[inline(always)]
unsafe fn merge_final_block<const XOR: bool>(dst: *mut u64, src: *const u8, rem: usize) {
    if !XOR {
        // Zero fill first (17 unconditional SDs beat a variable-length loop);
        // the data words overwrite below. Lane 16 carries the trailing 0x80.
        for i in 0..RATE_WORDS - 1 {
            write_volatile(dst.add(i), 0);
        }
        write_volatile(dst.add(RATE_WORDS - 1), 1 << 63);
    }

    let t = rem >> 3;
    let r = rem & 7;
    let off = src as usize & 7;
    let data = if off == 0 {
        copy_words::<XOR>(dst, src.cast(), t);
        // The word at src + 8t holds stream bytes only when r > 0.
        if r != 0 {
            load_word::<0>(src.cast::<u64>().add(t))
        } else {
            0
        }
    } else if rem != 0 {
        let s = (off * 8) as u32;
        let base = ((src as usize) & !7) as *const u64;
        let lo = gather_words::<XOR>(dst, src, t) >> s;
        // W[t + 1] holds stream bytes only when the partial word spills into it.
        if off + r > 8 {
            lo | (load_word::<1>(base.wrapping_add(t)) << (64 - s))
        } else {
            lo
        }
    } else {
        0
    };
    // Lane t: its r stream bytes, 0x01 at byte r, and — when t == 16, i.e.
    // rem >= 128 — the 0x80 of lane 16 as well (rem == 135 yields 0x81).
    let pad = 1u64 << (8 * r);
    let top = ((rem >> 7) as u64) << 63;
    put::<XOR>(dst.add(t), (data & (pad - 1)) | pad | top);
    if XOR && rem < 128 {
        put::<true>(dst.add(RATE_WORDS - 1), 1 << 63);
    }
}

/// Write each rate lane once for a fixed short message, including both
/// padding bytes. Partial containing words obey the generic path's bounds.
#[inline(always)]
unsafe fn merge_short_block<const LEN: usize>(state: *mut u64, bytes: *const u8) {
    const {
        assert!(LEN < RATE_BYTES);
    }
    let words = LEN / 8;
    let tail = LEN & 7;
    let off = bytes as usize & 7;
    let data = if off == 0 {
        copy_words::<false>(state, bytes.cast(), words);
        if tail == 0 {
            0
        } else {
            load_word::<0>(bytes.cast::<u64>().add(words))
        }
    } else if LEN != 0 {
        let last = gather_words::<false>(state, bytes, words);
        if tail == 0 {
            0
        } else {
            let shift = (off * 8) as u32;
            let low = last >> shift;
            if off + tail > 8 {
                let base = (bytes as usize & !7) as *const u64;
                low | (load_word::<1>(base.wrapping_add(words)) << (64 - shift))
            } else {
                low
            }
        }
    } else {
        0
    };
    let pad = 1u64 << (8 * tail);
    let top = ((LEN >> 7) as u64) << 63;
    write_volatile(state.add(words), (data & (pad - 1)) | pad | top);
    for i in words + 1..RATE_WORDS - 1 {
        write_volatile(state.add(i), 0);
    }
    if words < RATE_WORDS - 1 {
        write_volatile(state.add(RATE_WORDS - 1), 1 << 63);
    }
}

/// Writes the four digest lanes to the 32 bytes at `out` (any alignment).
#[inline(always)]
pub(crate) unsafe fn store_digest(state: *const u64, out: *mut u8) {
    let mut d = [0u64; DIGEST_WORDS];
    for (i, lane) in d.iter_mut().enumerate() {
        *lane = read_volatile(state.add(i));
    }
    let off = out as usize & 7;
    if off == 0 {
        let out = out.cast::<u64>();
        for (i, lane) in d.iter().enumerate() {
            write_volatile(out.add(i), *lane);
        }
        return;
    }
    // Misaligned: read-modify-write the five aligned words the digest spans,
    // preserving the bytes outside it (each of the five holds digest bytes).
    let base = ((out as usize) & !7) as *mut u64;
    let s = (off * 8) as u32;
    let below = (1u64 << s) - 1;
    store_word::<0>(base, (load_word::<0>(base) & below) | (d[0] << s));
    for i in 1..DIGEST_WORDS {
        write_volatile(base.wrapping_add(i), (d[i - 1] >> (64 - s)) | (d[i] << s));
    }
    store_word::<DIGEST_WORDS>(
        base,
        (load_word::<DIGEST_WORDS>(base) & !below) | (d[DIGEST_WORDS - 1] >> (64 - s)),
    );
}

/// Census builds: add this call's `n` Keccak-f permutations to the counter.
#[inline(always)]
unsafe fn count_permutations(n: u64) {
    #[cfg(all(feature = "guest", feature = "keccak-census"))]
    {
        super::KECCAK_PERMS += n;
    }
    #[cfg(not(all(feature = "guest", feature = "keccak-census")))]
    let _ = n;
}

/// Keccak-f[1600] on the 25 lanes at `state` (8-aligned) for a caller that
/// runs its own sponge; counted like a permutation of a hash.
#[cfg(feature = "guest")]
pub(crate) unsafe fn permute_lanes(state: *mut u64) {
    count_permutations(1);
    permute(state);
}

/// Keccak-256 of the `len` bytes at `bytes`, written to the 32 bytes at `out`.
/// Either pointer may have any alignment; `out` is written only after the
/// whole input has been read.
#[inline(always)]
pub(crate) unsafe fn keccak256_into(bytes: *const u8, len: usize, out: *mut u8) {
    let mut state = MaybeUninit::<[u64; STATE_WORDS]>::uninit();
    let state = state.as_mut_ptr().cast::<u64>();
    // With `keccak-multiblock` the first inline of every message takes the
    // capacity lanes as zero and does not read them.
    #[cfg(not(feature = "keccak-multiblock"))]
    for i in RATE_WORDS..STATE_WORDS {
        write_volatile(state.add(i), 0);
    }

    let mut src = bytes;
    let mut rem = len;
    if rem < RATE_BYTES {
        count_permutations(1);
        #[cfg(feature = "keccak-shortblock")]
        {
            if src as usize & 7 == 0 && short_hot(rem >> 3) {
                short_aligned(src, rem, out);
                return;
            }
        }
        // Every possible short length selects the same padding grammar with
        // constant lane counts. The range guard above makes the fallback dead.
        match rem {
            0 => merge_short_block::<0>(state, src),
            1 => merge_short_block::<1>(state, src),
            2 => merge_short_block::<2>(state, src),
            3 => merge_short_block::<3>(state, src),
            4 => merge_short_block::<4>(state, src),
            5 => merge_short_block::<5>(state, src),
            6 => merge_short_block::<6>(state, src),
            7 => merge_short_block::<7>(state, src),
            8 => merge_short_block::<8>(state, src),
            9 => merge_short_block::<9>(state, src),
            10 => merge_short_block::<10>(state, src),
            11 => merge_short_block::<11>(state, src),
            12 => merge_short_block::<12>(state, src),
            13 => merge_short_block::<13>(state, src),
            14 => merge_short_block::<14>(state, src),
            15 => merge_short_block::<15>(state, src),
            16 => merge_short_block::<16>(state, src),
            17 => merge_short_block::<17>(state, src),
            18 => merge_short_block::<18>(state, src),
            19 => merge_short_block::<19>(state, src),
            20 => merge_short_block::<20>(state, src),
            21 => merge_short_block::<21>(state, src),
            22 => merge_short_block::<22>(state, src),
            23 => merge_short_block::<23>(state, src),
            24 => merge_short_block::<24>(state, src),
            25 => merge_short_block::<25>(state, src),
            26 => merge_short_block::<26>(state, src),
            27 => merge_short_block::<27>(state, src),
            28 => merge_short_block::<28>(state, src),
            29 => merge_short_block::<29>(state, src),
            30 => merge_short_block::<30>(state, src),
            31 => merge_short_block::<31>(state, src),
            32 => merge_short_block::<32>(state, src),
            33 => merge_short_block::<33>(state, src),
            34 => merge_short_block::<34>(state, src),
            35 => merge_short_block::<35>(state, src),
            36 => merge_short_block::<36>(state, src),
            37 => merge_short_block::<37>(state, src),
            38 => merge_short_block::<38>(state, src),
            39 => merge_short_block::<39>(state, src),
            40 => merge_short_block::<40>(state, src),
            41 => merge_short_block::<41>(state, src),
            42 => merge_short_block::<42>(state, src),
            43 => merge_short_block::<43>(state, src),
            44 => merge_short_block::<44>(state, src),
            45 => merge_short_block::<45>(state, src),
            46 => merge_short_block::<46>(state, src),
            47 => merge_short_block::<47>(state, src),
            48 => merge_short_block::<48>(state, src),
            49 => merge_short_block::<49>(state, src),
            50 => merge_short_block::<50>(state, src),
            51 => merge_short_block::<51>(state, src),
            52 => merge_short_block::<52>(state, src),
            53 => merge_short_block::<53>(state, src),
            54 => merge_short_block::<54>(state, src),
            55 => merge_short_block::<55>(state, src),
            56 => merge_short_block::<56>(state, src),
            57 => merge_short_block::<57>(state, src),
            58 => merge_short_block::<58>(state, src),
            59 => merge_short_block::<59>(state, src),
            60 => merge_short_block::<60>(state, src),
            61 => merge_short_block::<61>(state, src),
            62 => merge_short_block::<62>(state, src),
            63 => merge_short_block::<63>(state, src),
            64 => merge_short_block::<64>(state, src),
            65 => merge_short_block::<65>(state, src),
            66 => merge_short_block::<66>(state, src),
            67 => merge_short_block::<67>(state, src),
            68 => merge_short_block::<68>(state, src),
            69 => merge_short_block::<69>(state, src),
            70 => merge_short_block::<70>(state, src),
            71 => merge_short_block::<71>(state, src),
            72 => merge_short_block::<72>(state, src),
            73 => merge_short_block::<73>(state, src),
            74 => merge_short_block::<74>(state, src),
            75 => merge_short_block::<75>(state, src),
            76 => merge_short_block::<76>(state, src),
            77 => merge_short_block::<77>(state, src),
            78 => merge_short_block::<78>(state, src),
            79 => merge_short_block::<79>(state, src),
            80 => merge_short_block::<80>(state, src),
            81 => merge_short_block::<81>(state, src),
            82 => merge_short_block::<82>(state, src),
            83 => merge_short_block::<83>(state, src),
            84 => merge_short_block::<84>(state, src),
            85 => merge_short_block::<85>(state, src),
            86 => merge_short_block::<86>(state, src),
            87 => merge_short_block::<87>(state, src),
            88 => merge_short_block::<88>(state, src),
            89 => merge_short_block::<89>(state, src),
            90 => merge_short_block::<90>(state, src),
            91 => merge_short_block::<91>(state, src),
            92 => merge_short_block::<92>(state, src),
            93 => merge_short_block::<93>(state, src),
            94 => merge_short_block::<94>(state, src),
            95 => merge_short_block::<95>(state, src),
            96 => merge_short_block::<96>(state, src),
            97 => merge_short_block::<97>(state, src),
            98 => merge_short_block::<98>(state, src),
            99 => merge_short_block::<99>(state, src),
            100 => merge_short_block::<100>(state, src),
            101 => merge_short_block::<101>(state, src),
            102 => merge_short_block::<102>(state, src),
            103 => merge_short_block::<103>(state, src),
            104 => merge_short_block::<104>(state, src),
            105 => merge_short_block::<105>(state, src),
            106 => merge_short_block::<106>(state, src),
            107 => merge_short_block::<107>(state, src),
            108 => merge_short_block::<108>(state, src),
            109 => merge_short_block::<109>(state, src),
            110 => merge_short_block::<110>(state, src),
            111 => merge_short_block::<111>(state, src),
            112 => merge_short_block::<112>(state, src),
            113 => merge_short_block::<113>(state, src),
            114 => merge_short_block::<114>(state, src),
            115 => merge_short_block::<115>(state, src),
            116 => merge_short_block::<116>(state, src),
            117 => merge_short_block::<117>(state, src),
            118 => merge_short_block::<118>(state, src),
            119 => merge_short_block::<119>(state, src),
            120 => merge_short_block::<120>(state, src),
            121 => merge_short_block::<121>(state, src),
            122 => merge_short_block::<122>(state, src),
            123 => merge_short_block::<123>(state, src),
            124 => merge_short_block::<124>(state, src),
            125 => merge_short_block::<125>(state, src),
            126 => merge_short_block::<126>(state, src),
            127 => merge_short_block::<127>(state, src),
            128 => merge_short_block::<128>(state, src),
            129 => merge_short_block::<129>(state, src),
            130 => merge_short_block::<130>(state, src),
            131 => merge_short_block::<131>(state, src),
            132 => merge_short_block::<132>(state, src),
            133 => merge_short_block::<133>(state, src),
            134 => merge_short_block::<134>(state, src),
            135 => merge_short_block::<135>(state, src),
            _ => unreachable!(),
        }
        permute_single_block(state);
    } else {
        count_permutations((rem / RATE_BYTES) as u64 + 1);
        // First block: absorbing into the zero state is a copy.
        if src as usize & 7 == 0 {
            #[cfg(feature = "keccak-tailblock")]
            {
                // The whole blocks, the padded final block and the digest-only
                // permutation run in fused calls with the state in inline
                // registers throughout; the digest lanes land in `tail`.
                let blocks = rem / RATE_BYTES;
                let whole = blocks * RATE_BYTES;
                let mut tail = MaybeUninit::<[u64; RATE_WORDS]>::uninit();
                let tail = tail.as_mut_ptr().cast::<u64>();
                pad_tail_block(tail, src.add(whole), rem - whole);
                finish_with_tail(true, state, src, blocks, tail);
                store_digest(tail, out);
                return;
            }
            #[cfg(all(feature = "keccak-multiblock", not(feature = "keccak-tailblock")))]
            {
                // Whole blocks are read from the caller's memory, up to three
                // in the first call and two in each later one.
                let blocks = rem / RATE_BYTES;
                let first = absorb_first_blocks(state, src, blocks);
                absorb_blocks(state, src.add(first * RATE_BYTES), blocks - first);
                src = src.add(blocks * RATE_BYTES);
                rem -= blocks * RATE_BYTES;
            }
            #[cfg(not(feature = "keccak-multiblock"))]
            {
                copy_words::<false>(state, src.cast(), RATE_WORDS);
                permute(state);
                src = src.add(RATE_BYTES);
                rem -= RATE_BYTES;
                while rem >= RATE_BYTES {
                    absorb_permute(state, src.cast());
                    src = src.add(RATE_BYTES);
                    rem -= RATE_BYTES;
                }
            }
        } else {
            gather_words::<false>(state, src, RATE_WORDS);
            // The gathered block is absorbed from the rate lanes themselves.
            #[cfg(feature = "keccak-multiblock")]
            absorb_first_blocks(state, state.cast(), 1);
            #[cfg(not(feature = "keccak-multiblock"))]
            permute(state);
            src = src.add(RATE_BYTES);
            rem -= RATE_BYTES;
            while rem >= RATE_BYTES {
                gather_words::<true>(state, src, RATE_WORDS);
                permute(state);
                src = src.add(RATE_BYTES);
                rem -= RATE_BYTES;
            }
        }
        merge_final_block::<true>(state, src, rem);
        permute_final(state);
    }
    store_digest(state, out);
}

/// Keccak-256 of the `N` aligned words at `bytes` through the `CACHE_SLOTS`
/// entries at `cache`, written to the 32 bytes at `out` (any alignment).
/// A hit requires every input word to equal the stored key, so neither an
/// index collision nor a later change of the caller's buffer can substitute
/// a digest; a miss runs the sponge and replaces the slot. Returns whether
/// the sponge ran.
#[inline(always)]
unsafe fn cached_hash<const N: usize>(
    bytes: *const u8,
    out: *mut u8,
    cache: *mut CacheEntry<N>,
) -> bool {
    // Copy the key before any write: `out` may overlap the input.
    let words = bytes.cast::<u64>();
    let mut key = [0u64; N];
    for (i, word) in key.iter_mut().enumerate() {
        *word = read_volatile(words.add(i));
    }
    let entry = cache.add(cache_index(&key));
    let stored = core::ptr::addr_of_mut!((*entry).key).cast::<u64>();
    let digest = core::ptr::addr_of_mut!((*entry).digest).cast::<u64>();
    let live = core::ptr::addr_of_mut!((*entry).live);
    let mut diff = read_volatile(live) ^ 1;
    for (i, word) in key.iter().enumerate() {
        diff |= read_volatile(stored.add(i)) ^ *word;
    }
    let miss = diff != 0;
    if miss {
        // The input is read completely before the digest lanes are written;
        // the slot keeps the copied key, not the caller's buffer.
        keccak256_into(bytes, N * 8, digest.cast());
        for (i, word) in key.iter().enumerate() {
            write_volatile(stored.add(i), *word);
        }
        write_volatile(live, 1);
    }
    store_digest(digest, out);
    miss
}

/// Keccak-256 with reuse of repeated aligned 64- and 32-byte inputs through
/// the two tables given; every other input goes straight to the sponge.
/// Returns whether the sponge ran.
#[inline(always)]
unsafe fn keccak256_cached(
    bytes: *const u8,
    len: usize,
    out: *mut u8,
    cache_64: *mut CacheEntry<8>,
    cache_32: *mut CacheEntry<4>,
) -> bool {
    if bytes as usize & 7 == 0 {
        if len == 64 {
            return cached_hash::<8>(bytes, out, cache_64);
        }
        if len == 32 {
            return cached_hash::<4>(bytes, out, cache_32);
        }
    }
    keccak256_into(bytes, len, out);
    true
}

/// The guest's Keccak-256 entry: [`keccak256_cached`] on the two private
/// tables. The guest is a single hart with no interrupts, so the tables are
/// accessed exclusively.
#[cfg(feature = "guest")]
#[inline(always)]
pub(crate) unsafe fn memoized_keccak256_into(bytes: *const u8, len: usize, out: *mut u8) {
    keccak256_cached(
        bytes,
        len,
        out,
        core::ptr::addr_of_mut!(CACHE_64).cast(),
        core::ptr::addr_of_mut!(CACHE_32).cast(),
    );
}

// Native differential tests (`cargo test --manifest-path
// crates/guest/native-tests/Cargo.toml`, no `guest` feature): `permute` and
// `absorb_permute` fall back to `keccak::f1600`, so the alignment dispatch,
// containing-word loads, gather, padding, first-block write, XOR merge and
// digest store under test are the production code. Reference: `sha3` — alloy's
// own `keccak256` cannot serve, since under `native-keccak` it calls the very
// extern being tested.
#[cfg(all(test, not(feature = "guest")))]
mod tests {
    use super::keccak256_into;
    use sha3::{Digest, Keccak256};

    fn reference(msg: &[u8]) -> [u8; 32] {
        let mut want = [0u8; 32];
        want.copy_from_slice(&Keccak256::digest(msg));
        want
    }

    /// Runs the shim with the message at byte offset `in_off` and the digest
    /// slot at byte offset `out_off` of 8-aligned buffers. Both carry a word
    /// of slack on each side, so the containing-word loads and the misaligned
    /// digest RMW stay inside the allocation; the guard bytes around the
    /// digest slot must come back untouched.
    fn shim(msg: &[u8], in_off: usize, out_off: usize) -> [u8; 32] {
        let words = (msg.len() + in_off + 8) / 8 + 2;
        let mut inbuf = vec![0x5A5A_5A5A_5A5A_5A5Au64; words];
        let inb =
            unsafe { std::slice::from_raw_parts_mut(inbuf.as_mut_ptr().cast::<u8>(), words * 8) };
        inb[8 + in_off..8 + in_off + msg.len()].copy_from_slice(msg);

        let mut outbuf = [0xA5A5_A5A5_A5A5_A5A5u64; 7];
        let outb = unsafe { std::slice::from_raw_parts_mut(outbuf.as_mut_ptr().cast::<u8>(), 56) };
        unsafe {
            keccak256_into(
                inb.as_ptr().add(8 + in_off),
                msg.len(),
                outb.as_mut_ptr().add(8 + out_off),
            )
        };

        let slot = 8 + out_off..8 + out_off + 32;
        for (i, &b) in outb.iter().enumerate() {
            if !slot.contains(&i) {
                assert_eq!(
                    b,
                    0xA5,
                    "guard byte {i} clobbered (len {}, in_off {in_off}, out_off {out_off})",
                    msg.len()
                );
            }
        }
        let mut digest = [0u8; 32];
        digest.copy_from_slice(&outb[slot]);
        digest
    }

    /// As [`shim`] with an aligned digest slot, through `keccak256_cached`
    /// on the given tables; also returns whether the sponge ran.
    fn cached_shim(
        msg: &[u8],
        in_off: usize,
        cache_64: &mut [super::CacheEntry<8>],
        cache_32: &mut [super::CacheEntry<4>],
    ) -> (bool, [u8; 32]) {
        let words = (msg.len() + in_off + 8) / 8 + 2;
        let mut inbuf = vec![0x5A5A_5A5A_5A5A_5A5Au64; words];
        let inb =
            unsafe { std::slice::from_raw_parts_mut(inbuf.as_mut_ptr().cast::<u8>(), words * 8) };
        inb[8 + in_off..8 + in_off + msg.len()].copy_from_slice(msg);
        let mut lanes = [0u64; 4];
        let ran = unsafe {
            super::keccak256_cached(
                inb.as_ptr().add(8 + in_off),
                msg.len(),
                lanes.as_mut_ptr().cast(),
                cache_64.as_mut_ptr(),
                cache_32.as_mut_ptr(),
            )
        };
        let mut digest = [0u8; 32];
        for (i, lane) in lanes.iter().enumerate() {
            digest[i * 8..i * 8 + 8].copy_from_slice(&lane.to_ne_bytes());
        }
        (ran, digest)
    }

    /// Miss, hit, index collision with a different input (eviction) and the
    /// evicted key's return, at every digest alignment; then a digest slot
    /// overlapping the input.
    fn check_cache<const N: usize>() {
        let mut cache = vec![super::CacheEntry::<N>::EMPTY; super::CACHE_SLOTS];
        let zero = [0u64; N];
        let mut collision = zero;
        collision[N - 2] = 1;
        collision[N - 1] = super::CACHE_MULTIPLIER;
        assert_eq!(super::cache_index(&zero), super::cache_index(&collision));
        for (key, first_miss) in [
            (zero, true),
            (zero, false),
            (collision, true),
            (collision, false),
            (zero, true),
        ] {
            let input = unsafe { core::slice::from_raw_parts(key.as_ptr().cast::<u8>(), N * 8) };
            let expected = reference(input);
            for offset in 0..8 {
                let mut output = [0xA5A5_A5A5_A5A5_A5A5u64; 7];
                let bytes = unsafe {
                    core::slice::from_raw_parts_mut(output.as_mut_ptr().cast::<u8>(), 56)
                };
                let computed = unsafe {
                    super::cached_hash(
                        input.as_ptr(),
                        bytes.as_mut_ptr().add(8 + offset),
                        cache.as_mut_ptr(),
                    )
                };
                assert_eq!(computed, first_miss && offset == 0);
                assert_eq!(&bytes[8 + offset..40 + offset], &expected);
                for (i, byte) in bytes.iter().enumerate() {
                    if !(8 + offset..40 + offset).contains(&i) {
                        assert_eq!(*byte, 0xA5);
                    }
                }
            }
        }

        let mut input = vec![0x0123_4567_89AB_CDEFu64; N + 2];
        let original = input.clone();
        let expected =
            reference(unsafe { core::slice::from_raw_parts(input.as_ptr().cast::<u8>(), N * 8) });
        for computed in [true, false] {
            input.copy_from_slice(&original);
            let pointer = input.as_mut_ptr().cast::<u8>();
            assert_eq!(
                unsafe { super::cached_hash(pointer, pointer.add(3), cache.as_mut_ptr()) },
                computed
            );
            assert_eq!(
                unsafe { core::slice::from_raw_parts(pointer.add(3), 32) },
                &expected
            );
        }
    }

    #[test]
    fn exact_short_hash_cache_matches_sha3() {
        check_cache::<8>();
        check_cache::<4>();
    }

    #[test]
    fn aligned_word_inputs_hit_on_the_second_call() {
        let mut cache_64 = vec![super::CacheEntry::<8>::EMPTY; super::CACHE_SLOTS];
        let mut cache_32 = vec![super::CacheEntry::<4>::EMPTY; super::CACHE_SLOTS];
        let mut rng = 0x6a09_e667_f3bc_c908u64;
        for len in [32usize, 64] {
            for _ in 0..64 {
                let msg = random_bytes(&mut rng, len);
                let want = reference(&msg);
                for expected in [true, false] {
                    let (ran, digest) = cached_shim(&msg, 0, &mut cache_64, &mut cache_32);
                    assert_eq!(ran, expected, "len {len}");
                    assert_eq!(digest, want, "len {len}");
                }
            }
        }
    }

    /// Only aligned 64- and 32-byte inputs use the tables: every other
    /// length, and those two lengths at the seven unaligned input offsets,
    /// run the sponge on every call and leave both tables untouched.
    #[test]
    fn other_lengths_and_unaligned_inputs_bypass_the_cache() {
        let mut cache_64 = vec![super::CacheEntry::<8>::EMPTY; super::CACHE_SLOTS];
        let mut cache_32 = vec![super::CacheEntry::<4>::EMPTY; super::CACHE_SLOTS];
        let mut rng = 0x0f1e_2d3c_4b5a_6978u64;
        for len in (0..=200usize).chain([272, 532]) {
            let msg = random_bytes(&mut rng, len);
            let want = reference(&msg);
            for in_off in 0..8 {
                if in_off == 0 && (len == 32 || len == 64) {
                    continue;
                }
                for _ in 0..2 {
                    let (ran, digest) = cached_shim(&msg, in_off, &mut cache_64, &mut cache_32);
                    assert!(ran, "len {len} in_off {in_off}");
                    assert_eq!(digest, want, "len {len} in_off {in_off}");
                }
            }
        }
        assert!(cache_64.iter().all(|entry| entry.live == 0));
        assert!(cache_32.iter().all(|entry| entry.live == 0));
    }

    fn xorshift(s: &mut u64) -> u64 {
        *s ^= *s << 13;
        *s ^= *s >> 7;
        *s ^= *s << 17;
        *s
    }

    fn random_bytes(rng: &mut u64, len: usize) -> Vec<u8> {
        (0..len).map(|_| xorshift(rng) as u8).collect()
    }

    #[test]
    fn empty_message() {
        let want: [u8; 32] = [
            0xc5, 0xd2, 0x46, 0x01, 0x86, 0xf7, 0x23, 0x3c, 0x92, 0x7e, 0x7d, 0xb2, 0xdc, 0xc7,
            0x03, 0xc0, 0xe5, 0x00, 0xb6, 0x53, 0xca, 0x82, 0x27, 0x3b, 0x7b, 0xfa, 0xd8, 0x04,
            0x5d, 0x85, 0xa4, 0x70,
        ];
        assert_eq!(reference(&[]), want);
        for in_off in 0..8 {
            for out_off in 0..8 {
                assert_eq!(shim(&[], in_off, out_off), want);
            }
        }
    }

    #[test]
    fn matches_sha3_for_lengths_0_to_600_at_every_alignment() {
        let mut rng = 0x1234_5678_9abc_def0u64;
        for len in 0..=600usize {
            let msg = random_bytes(&mut rng, len);
            let want = reference(&msg);
            for in_off in 0..8 {
                for out_off in 0..8 {
                    assert_eq!(
                        shim(&msg, in_off, out_off),
                        want,
                        "len {len} in_off {in_off} out_off {out_off}"
                    );
                }
            }
        }
    }

    #[test]
    fn overlapping_input_output_matches_reference() {
        let mut rng = 0xa4b3_c2d1_e0f9_8765u64;
        // Includes the address, storage-key, pair and bloom input sizes.
        for len in (0..=300).chain([308, 340, 372, 404, 436, 468, 500, 512, 532, 1024, 2048]) {
            let msg = random_bytes(&mut rng, len);
            let want = reference(&msg);
            for input_offset in 0..8 {
                for output_offset in 0..8 {
                    let mut storage = vec![0u64; (len + 96) / 8 + 1];
                    let base = storage.as_mut_ptr().cast::<u8>();
                    unsafe {
                        let input = base.add(8 + input_offset);
                        let output = base.add(8 + output_offset);
                        core::ptr::copy_nonoverlapping(msg.as_ptr(), input, len);
                        keccak256_into(input, len, output);
                        assert_eq!(core::slice::from_raw_parts(output, 32), &want);
                    }
                }
            }
        }
    }

    #[test]
    fn matches_sha3_for_random_lengths_up_to_20k() {
        let mut rng = 0xdead_beef_cafe_f00du64;
        for _ in 0..96 {
            let len = (xorshift(&mut rng) % 20_001) as usize;
            let msg = random_bytes(&mut rng, len);
            let want = reference(&msg);
            for input_offset in 0..8 {
                for output_offset in 0..8 {
                    let mut storage = vec![0u64; (len + 96) / 8 + 1];
                    let base = storage.as_mut_ptr().cast::<u8>();
                    unsafe {
                        let input = base.add(8 + input_offset);
                        let output = base.add(8 + output_offset);
                        core::ptr::copy_nonoverlapping(msg.as_ptr(), input, len);
                        keccak256_into(input, len, output);
                        assert_eq!(core::slice::from_raw_parts(output, 32), &want);
                    }
                }
            }
        }
    }
}

/// Explicit cache entry point for trie-node hashes executed by both passes.
/// Other hashing, including advice-only resolver indexing, keeps the ordinary
/// native_keccak256 path and cannot alter this cache or its advice stream.
#[cfg(all(feature = "guest", feature = "keccak-prefix-cache"))]
pub(crate) unsafe fn mpt_keccak256_into(bytes: *const u8, len: usize, out: *mut u8) {
    if prefix_eligible(len) {
        // Audit builds hash the input with the plain sponge first (the digest
        // slot is written only afterwards) and require the same digest.
        #[cfg(feature = "keccak-prefix-audit")]
        let plain = {
            let mut plain = [0u64; DIGEST_WORDS];
            keccak256_into(bytes, len, plain.as_mut_ptr().cast());
            plain
        };
        prefix::hash_global(bytes, len, out);
        #[cfg(feature = "keccak-prefix-audit")]
        {
            let mut served = [0u64; DIGEST_WORDS];
            core::ptr::copy_nonoverlapping(out, served.as_mut_ptr().cast::<u8>(), 32);
            assert!(served == plain, "trie hash differs from the plain sponge");
            PREFIX_AUDITED += 1;
        }
    } else {
        keccak256_into(bytes, len, out);
    }
}

/// Audit builds: trie hashes checked against the plain sponge so far.
#[cfg(all(feature = "guest", feature = "keccak-prefix-audit"))]
pub(crate) static mut PREFIX_AUDITED: u64 = 0;

#[cfg(feature = "keccak-prefix-cache")]
pub(crate) fn prefix_eligible(len: usize) -> bool {
    (prefix_params::RATE..=prefix_params::MAX_INPUT_LEN).contains(&len)
}
