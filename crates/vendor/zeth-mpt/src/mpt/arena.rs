// Copyright 2025 RISC Zero, Inc.
//
// Licensed under the Apache License, Version 2.0 (the "License");
// you may not use this file except in compliance with the License.
// You may obtain a copy of the License at
//
//     http://www.apache.org/licenses/LICENSE-2.0
//
// Unless required by applicable law or agreed to in writing, software
// distributed under the License is distributed on an "AS IS" BASIS,
// WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
// See the License for the specific language governing permissions and
// limitations under the License.

//! Arena node encoder: dirty nodes encode post-order into one 8-aligned
//! scratch buffer through a word writer (no sub-word stores); each node's
//! payload length is untrusted advice, sealed against the bytes written.
use super::{
    advice::{advice_assert_eq, advice_u64},
    children::{Children, OriginDigest, Slot},
    decode::load_word,
    memoize::Memoization,
    node::Node,
    rlp::{NodeRef, RlpNode, DIGEST_ITEM_PREFIX, DIGEST_RLP_LENGTH},
};
use alloy_primitives::B256;
use alloy_rlp::{Encodable, EMPTY_STRING_CODE};
use alloy_trie::{nodes::encode_path_leaf, Nibbles};
use core::ptr::{read_volatile, write_volatile};

/// Scratch capacity for the arena encoder — a branch is ≤ 3 + 17×33 = 564 B,
/// leaves ≤ path 34 + value item ≈ 150 B; 1 KiB leaves ample margin. The
/// capacity assert turns a (dishonest) oversized claim into a refusal.
pub(super) const MAX_NODE_ENCODING: usize = 1024;

/// Arena encoder scratch: `MAX_NODE_ENCODING` usable bytes, 8-aligned so the
/// word writer's `ld`/`sd` addresses are provably aligned (Jolt traps on
/// misaligned word access), plus a 7-byte tail that absorbs the writer's
/// clobber past the cursor ([`put_window`]).
#[repr(C, align(8))]
pub(super) struct Scratch([u8; MAX_NODE_ENCODING + 8]);

impl Scratch {
    #[inline]
    pub(super) fn new() -> Self {
        Self([0; MAX_NODE_ENCODING + 8])
    }
}

/// Write an RLP list header for `payload_len` at `buf[0..]`; returns its size.
/// Mirrors `alloy_rlp::Header::encode` for lists (payloads here ≤ 1 KiB).
#[inline(always)]
fn write_list_header(buf: &mut Scratch, payload_len: usize) -> usize {
    let (word, len): (u64, usize) = if payload_len < 56 {
        (0xc0 + payload_len as u64, 1)
    } else if payload_len < 256 {
        (0xf8 | ((payload_len as u64) << 8), 2)
    } else {
        (
            0xf9 | ((((payload_len >> 8) & 0xff) as u64) << 8)
                | (((payload_len & 0xff) as u64) << 16),
            3,
        )
    };
    // SAFETY: Scratch owns an initialized, 8-aligned buffer. The header is
    // the first write for this node, and every payload byte is overwritten
    // before hashing, so bytes beyond the header in this word are dead.
    unsafe { write_volatile(buf.0.as_mut_ptr().cast::<u64>(), word.to_le()) };
    len
}

/// Longest string item the arena encoder writes: the long form carries a
/// one-byte length (`0xb8 len`), which covers every trie value (an account
/// leaf is ~110 bytes, a storage value at most 33). Longer items are refused,
/// never encoded with a wrong length.
const MAX_STR_ITEM_LEN: usize = 256;

/// Append `bytes` as an RLP string item (canonical: single bytes < 0x80 are
/// their own encoding). Mirrors `alloy_rlp`'s `[u8]` Encodable.
#[inline(always)]
fn write_str_item(buf: &mut Scratch, cursor: &mut usize, bytes: &[u8]) {
    let len = bytes.len();
    if len == 1 && bytes[0] < 0x80 {
        buf.0[*cursor] = bytes[0];
        *cursor += 1;
        return;
    }
    let prefix = if len < 56 {
        0x80 + len as u8
    } else {
        assert!(
            len < MAX_STR_ITEM_LEN,
            "MPT: string item too long for the one-byte length form"
        );
        buf.0[*cursor] = 0xb8;
        *cursor += 1;
        len as u8
    };
    if len == 0 {
        buf.0[*cursor] = prefix;
        *cursor += 1;
        return;
    }
    assert!(
        *cursor + 1 + len <= MAX_NODE_ENCODING,
        "MPT: node encoding too large"
    );
    // SAFETY: `bytes` is a live slice of `len ≥ 1` bytes; the bound above is
    // the writer's capacity contract.
    unsafe { put_prefixed(buf, cursor, prefix, bytes.as_ptr(), len) }
}

/// Append a compact HP path as an RLP string without the byte-reversed
/// SmallVec temporary used by encode_path_leaf. The nibble integer is
/// left-aligned; remove its odd first nibble before assembling the header.
#[inline(always)]
fn write_path_item(buf: &mut Scratch, cursor: &mut usize, prefix: &Nibbles, is_leaf: bool) {
    let len = prefix.len();
    let odd = len & 1 != 0;
    let mut packed = *prefix;
    let limbs = *packed.as_mut_uint_unchecked().as_limbs();
    let mut hp = if is_leaf { 0x20u64 } else { 0 };
    if odd {
        hp |= 0x10 | (limbs[3] >> 60);
    }
    let encoded_len = len / 2 + 1;
    if encoded_len == 1 {
        // All four HP flags are below 0x80: one byte is its own RLP item.
        buf.0[*cursor] = hp as u8;
        *cursor += 1;
        return;
    }
    let words = if odd {
        [
            ((limbs[3] << 4) | (limbs[2] >> 60)).swap_bytes(),
            ((limbs[2] << 4) | (limbs[1] >> 60)).swap_bytes(),
            ((limbs[1] << 4) | (limbs[0] >> 60)).swap_bytes(),
            (limbs[0] << 4).swap_bytes(),
        ]
    } else {
        [
            limbs[3].swap_bytes(),
            limbs[2].swap_bytes(),
            limbs[1].swap_bytes(),
            limbs[0].swap_bytes(),
        ]
    };
    let item = [
        ((0x80 + encoded_len) as u64 | (hp << 8) | (words[0] << 16)).to_le(),
        ((words[0] >> 48) | (words[1] << 16)).to_le(),
        ((words[1] >> 48) | (words[2] << 16)).to_le(),
        ((words[2] >> 48) | (words[3] << 16)).to_le(),
        (words[3] >> 48).to_le(),
    ];
    debug_assert!(*cursor + encoded_len + 1 <= MAX_NODE_ENCODING);
    // SAFETY: item owns 40 initialized, aligned bytes; the path item is at
    // most 34 bytes and immediately follows the at-most-three-byte header.
    unsafe { put_raw(buf, cursor, item.as_ptr().cast(), encoded_len + 1) };
}

/// Word-granular scratch writer. Every sub-word memory access is a multi-row
/// virtual sequence in Jolt (`sb` 8, `lbu` 4, `lw` 5 rows), and the generic
/// `memcpy` pays ~60 rows of head/tail alignment work per call, so the
/// encoder assembles child references and string items from whole `ld`
/// words and stores whole `sd` words: the first destination word is
/// read-modify-written (bytes below the cursor are preserved), the last one
/// clobbers up to 7 bytes past the item — the scratch is fully owned and
/// [`Scratch`] carries that slack. Sources are read as the aligned words that
/// contain them, through [`load_word`] (those words reach outside the source
/// object).
///
/// A "window" is the stream of `len` bytes starting at byte `so` (0..8) of a
/// sequence of 8-byte little-endian words: word 0 is `w0` — a register value,
/// loaded or synthesized (that is how a one-byte RLP prefix is folded in for
/// free) — and words 1.. are the aligned memory words at `rest`. Exactly the
/// words holding live stream bytes are read from `rest`.
///
/// `dst` is the aligned scratch word containing the cursor, `d = cursor & 7`.
///
/// # Safety
/// `dst` must be 8-aligned with `(d + len + 7) / 8` writable words behind it;
/// `rest` must be 8-aligned with `(so + len + 7) / 8 - 1` readable words.
#[inline(always)]
unsafe fn put_window(dst: *mut u64, d: usize, w0: u64, rest: *const u64, so: usize, len: usize) {
    debug_assert!(d < 8 && so < 8 && len >= 1);
    let n_dst = (d + len + 7) >> 3;
    let n_src = (so + len + 7) >> 3;
    let keep = !(u64::MAX << (8 * d));
    let merge = |v: u64| (read_volatile(dst) & keep) | (v & !keep);
    // Relative byte shift between the source window and the destination
    // words: destination word j is the funnel of virtual words U_j, U_{j+1}
    // where U_k = V_k when `so >= d`, else U_k = V_{k-1} (V_{-1} = 0); words
    // past the window are dead bytes and read as 0.
    let s = so.wrapping_sub(d) & 7;
    if s == 0 {
        write_volatile(dst, merge(w0));
        let mut j = 1;
        while j < n_dst {
            write_volatile(dst.add(j), load_word::<0>(rest.wrapping_add(j - 1)));
            j += 1;
        }
        return;
    }
    let sr = (8 * s) as u32;
    let sl = 64 - sr;
    if so > d {
        // n_dst <= n_src; destination word j needs V_{j+1}, which exists
        // for j < full.
        let full = if n_dst < n_src { n_dst } else { n_dst - 1 };
        let mut cur = w0;
        if full == 0 {
            write_volatile(dst, merge(cur >> sr));
            return;
        }
        let nxt = load_word::<0>(rest);
        write_volatile(dst, merge((cur >> sr) | (nxt << sl)));
        cur = nxt;
        let mut j = 1;
        while j < full {
            let nxt = load_word::<0>(rest.wrapping_add(j));
            write_volatile(dst.add(j), (cur >> sr) | (nxt << sl));
            cur = nxt;
            j += 1;
        }
        if full < n_dst {
            write_volatile(dst.add(full), cur >> sr);
        }
    } else {
        // n_dst ∈ {n_src, n_src + 1}; destination word j ≥ 1 needs V_j =
        // rest[j - 1], which exists for j < full.
        write_volatile(dst, merge(w0 << sl));
        let full = if n_dst == n_src { n_dst } else { n_dst - 1 };
        let mut cur = w0;
        let mut j = 1;
        while j < full {
            let nxt = load_word::<0>(rest.wrapping_add(j - 1));
            write_volatile(dst.add(j), (cur >> sr) | (nxt << sl));
            cur = nxt;
            j += 1;
        }
        if full < n_dst {
            write_volatile(dst.add(full), cur >> sr);
        }
    }
}

/// [`put_window`] unrolled for a 33-byte stream (the RLP of a digest: the
/// dominant child reference) held in the 5-word window `v` at byte `so`: for
/// every `so`, `d` the window is exactly 5 words and so is the destination.
///
/// # Safety
/// `dst` 8-aligned with 5 writable words behind it.
#[inline(always)]
unsafe fn put_window33(dst: *mut u64, d: usize, v: [u64; 5], so: usize) {
    debug_assert!(d < 8 && so < 8);
    match d {
        0 => put_window33_at::<0>(dst, v, so),
        1 => put_window33_at::<1>(dst, v, so),
        2 => put_window33_at::<2>(dst, v, so),
        3 => put_window33_at::<3>(dst, v, so),
        4 => put_window33_at::<4>(dst, v, so),
        5 => put_window33_at::<5>(dst, v, so),
        6 => put_window33_at::<6>(dst, v, so),
        7 => put_window33_at::<7>(dst, v, so),
        _ => unreachable!(),
    }
}

/// Specialize destination alignment so aligned digest sources use immediate
/// shifts. The writable range is the same five words as `put_window33`.
#[inline(always)]
unsafe fn put_window33_at<const D: usize>(dst: *mut u64, v: [u64; 5], so: usize) {
    let d = D;
    let keep = !(u64::MAX << (8 * d));
    let merge = |x: u64| {
        if D == 0 {
            // The whole destination word is overwritten at zero offset.
            x
        } else {
            (read_volatile(dst) & keep) | (x & !keep)
        }
    };
    let s = so.wrapping_sub(d) & 7;
    if s == 0 {
        write_volatile(dst, merge(v[0]));
        write_volatile(dst.add(1), v[1]);
        write_volatile(dst.add(2), v[2]);
        write_volatile(dst.add(3), v[3]);
        write_volatile(dst.add(4), v[4]);
        return;
    }
    let sr = (8 * s) as u32;
    let sl = 64 - sr;
    if so > d {
        write_volatile(dst, merge((v[0] >> sr) | (v[1] << sl)));
        write_volatile(dst.add(1), (v[1] >> sr) | (v[2] << sl));
        write_volatile(dst.add(2), (v[2] >> sr) | (v[3] << sl));
        write_volatile(dst.add(3), (v[3] >> sr) | (v[4] << sl));
        write_volatile(dst.add(4), v[4] >> sr);
    } else {
        write_volatile(dst, merge(v[0] << sl));
        write_volatile(dst.add(1), (v[0] >> sr) | (v[1] << sl));
        write_volatile(dst.add(2), (v[1] >> sr) | (v[2] << sl));
        write_volatile(dst.add(3), (v[2] >> sr) | (v[3] << sl));
        write_volatile(dst.add(4), (v[3] >> sr) | (v[4] << sl));
    }
}

#[inline(always)]
fn dst_word(buf: &mut Scratch, cursor: usize) -> (*mut u64, usize) {
    // SAFETY (alignment): `Scratch` is `align(8)`, `cursor & !7` is a multiple of 8.
    (
        unsafe { buf.0.as_mut_ptr().add(cursor & !7) as *mut u64 },
        cursor & 7,
    )
}

/// Append the `len ≥ 1` bytes at `src` (any alignment) — used for cached
/// child encodings, which carry their own RLP header.
///
/// # Safety
/// `src..src + len` readable; `*cursor + len <= MAX_NODE_ENCODING`.
#[inline(always)]
unsafe fn put_raw(buf: &mut Scratch, cursor: &mut usize, src: *const u8, len: usize) {
    debug_assert!(*cursor + len <= MAX_NODE_ENCODING);
    let (dst, d) = dst_word(buf, *cursor);
    let so = src as usize & 7;
    let base = (src as usize & !7) as *const u64;
    let w0 = load_word::<0>(base);
    let rest = base.wrapping_add(1);
    if len == DIGEST_RLP_LENGTH {
        let v = [
            w0,
            load_word::<0>(rest),
            load_word::<1>(rest),
            load_word::<2>(rest),
            load_word::<3>(rest),
        ];
        put_window33(dst, d, v, so);
    } else {
        put_window(dst, d, w0, rest, so, len);
    }
    *cursor += len;
}

/// Append `prefix` followed by the `len ≥ 1` bytes at `src` (any alignment):
/// the one-byte RLP header of a string item, folded into the source window
/// instead of a separate byte store. With an 8-aligned `src` the prefix
/// becomes the top byte of a synthesized word 0 (nothing before `src` is
/// read); otherwise it replaces the dead byte preceding `src` in word 0.
///
/// # Safety
/// `src..src + len` readable; `*cursor + 1 + len <= MAX_NODE_ENCODING`.
#[inline(always)]
unsafe fn put_prefixed(
    buf: &mut Scratch,
    cursor: &mut usize,
    prefix: u8,
    src: *const u8,
    len: usize,
) {
    debug_assert!(*cursor + 1 + len <= MAX_NODE_ENCODING);
    let (dst, d) = dst_word(buf, *cursor);
    let base = (src as usize & !7) as *const u64;
    let (w0, rest, so) = match src as usize & 7 {
        0 => ((prefix as u64) << 56, base, 7),
        so => {
            let shift = 8 * (so - 1);
            let w0 = (load_word::<0>(base) & !(0xff << shift)) | ((prefix as u64) << shift);
            (w0, base.wrapping_add(1), so - 1)
        }
    };
    if len + 1 == DIGEST_RLP_LENGTH {
        let v = [
            w0,
            load_word::<0>(rest),
            load_word::<1>(rest),
            load_word::<2>(rest),
            load_word::<3>(rest),
        ];
        put_window33(dst, d, v, so);
    } else {
        put_window(dst, d, w0, rest, so, len + 1);
    }
    *cursor += len + 1;
}

impl<M: Memoization> Node<M> {
    /// Memoize the hash of every dirty sub-trie: dirty nodes are encoded into
    /// one reused scratch buffer — single pass, no per-node `Vec`, no
    /// dyn-`BufMut` dispatch, child references and string items assembled by
    /// the whole-word writer ([`put_window`]) instead of `memcpy`. The payload
    /// length is UNTRUSTED ADVICE written ahead of the header and sealed by
    /// `cursor_delta == claimed` right after the parts are written, BEFORE the
    /// bytes are hashed / consumed by the parent. The capacity assert closes
    /// the overstated-length gap; the writer's capacity asserts and slice
    /// indexing bounds-panics close the understated one (both = refusal, no
    /// proof).
    pub(super) fn memoize_arena(&mut self, scratch: &mut Scratch) {
        if self.needs_memo() {
            self.encode_dirty(scratch);
        }
    }

    #[inline(always)]
    pub(super) fn needs_memo(&self) -> bool {
        match self {
            Node::Leaf(.., cache) | Node::Extension(.., cache) | Node::Branch(.., cache) => {
                cache.get().is_none()
            }
            Node::Null | Node::Digest(_) => false,
        }
    }

    pub(super) fn encode_dirty(&mut self, scratch: &mut Scratch) {
        debug_assert!(self.needs_memo());
        match self {
            Node::Extension(_, child, _) => {
                if child.needs_memo() {
                    child.encode_dirty(scratch);
                }
            }
            Node::Branch(children, _) => children.memoize_arena(scratch),
            _ => {}
        }

        let claimed = advice_u64!(self.encoded_payload_length() as u64) as usize;
        assert!(
            claimed + 3 <= MAX_NODE_ENCODING,
            "MPT: node encoding too large"
        );
        let header_len = write_list_header(scratch, claimed);
        let mut cursor = header_len;
        match &*self {
            Node::Leaf(prefix, value, _) => {
                write_path_item(scratch, &mut cursor, prefix, true);
                write_str_item(scratch, &mut cursor, value);
            }
            Node::Extension(prefix, child, _) => {
                write_path_item(scratch, &mut cursor, prefix, false);
                write_child_ref(scratch, &mut cursor, child);
            }
            Node::Branch(children, _) => {
                if claimed == 529 && write_dense_children(scratch, children) {
                    cursor = 531;
                } else {
                    let start = cursor;
                    let plain = match header_len {
                        1 => write_plain_children::<M, 1>(scratch, &mut cursor, children),
                        2 => write_plain_children::<M, 2>(scratch, &mut cursor, children),
                        3 => write_plain_children::<M, 3>(scratch, &mut cursor, children),
                        _ => unreachable!(),
                    };
                    if !plain {
                        cursor = start;
                        for slot in children.iter() {
                            write_slot_ref(scratch, &mut cursor, slot);
                        }
                    }
                }
                // EMPTY_STRING_CODE for the missing branch value
                scratch.0[cursor] = EMPTY_STRING_CODE;
                cursor += 1;
            }
            _ => unreachable!(),
        }
        // seal the claimed length before the bytes are consumed
        advice_assert_eq!((cursor - header_len) as u64, claimed as u64);
        let rlp_node = RlpNode::from_rlp(&scratch.0[..cursor]);
        self.cache_set(rlp_node);
    }

    /// Exact RLP payload length of this node (children must be memoized —
    /// guaranteed by the post-order arena walk). Pass-1 / native only: the
    /// proven pass reads this value from the advice tape.
    fn encoded_payload_length(&self) -> usize {
        match self {
            Node::Leaf(prefix, value, _) => {
                let path = encode_path_leaf(prefix, true);
                str_item_length(&path) + str_item_length(value)
            }
            Node::Extension(prefix, child, _) => {
                let path = encode_path_leaf(prefix, false);
                str_item_length(&path) + NodeRef::from_node(child).length()
            }
            Node::Branch(children, _) => {
                let mut payload_length = 1; // EMPTY_STRING_CODE value slot
                for slot in children.iter() {
                    payload_length += NodeRef::from_slot(slot).length();
                }
                payload_length
            }
            _ => unreachable!(),
        }
    }
}

/// Insert the prefix directly at the final destination alignment. This
/// avoids first shifting a digest into a temporary five-word encoded view.
/// The source consists of four initialized aligned words and the destination
/// has five writable aligned words, with owned scratch slack after the item.
#[inline(always)]
unsafe fn write_direct_digest_at<const D: usize, const EMPTY_TAIL: bool>(
    dst: *mut u64,
    src: *const u64,
) {
    let [a, b, c, d] = [
        load_word::<0>(src),
        load_word::<1>(src),
        load_word::<2>(src),
        load_word::<3>(src),
    ];
    let keep = if D == 0 {
        0
    } else {
        read_volatile(dst) & !(u64::MAX << (8 * D))
    };
    if D == 7 {
        write_volatile(dst, keep | (0xa0u64 << 56));
        write_volatile(dst.add(1), a);
        write_volatile(dst.add(2), b);
        write_volatile(dst.add(3), c);
        write_volatile(dst.add(4), d);
    } else {
        let shift = 8 * (D + 1);
        write_volatile(dst, keep | (0xa0u64 << (8 * D)) | (a << shift));
        write_volatile(dst.add(1), (a >> (64 - shift)) | (b << shift));
        write_volatile(dst.add(2), (b >> (64 - shift)) | (c << shift));
        write_volatile(dst.add(3), (c >> (64 - shift)) | (d << shift));
        let tail = d >> (64 - shift);
        // Only sparse plain branches request pre-filled empty tail bytes.
        // shift is in 8..=56 here; the low shift bits are live digest bytes.
        let tail = if EMPTY_TAIL {
            tail | (0x8080808080808080u64 << shift)
        } else {
            tail
        };
        write_volatile(dst.add(4), tail);
    }
}

#[inline(always)]
unsafe fn write_direct_digest<const EMPTY_TAIL: bool>(
    dst: *mut u64,
    alignment: usize,
    src: *const u64,
) {
    match alignment {
        0 => write_direct_digest_at::<0, EMPTY_TAIL>(dst, src),
        1 => write_direct_digest_at::<1, EMPTY_TAIL>(dst, src),
        2 => write_direct_digest_at::<2, EMPTY_TAIL>(dst, src),
        3 => write_direct_digest_at::<3, EMPTY_TAIL>(dst, src),
        4 => write_direct_digest_at::<4, EMPTY_TAIL>(dst, src),
        5 => write_direct_digest_at::<5, EMPTY_TAIL>(dst, src),
        6 => write_direct_digest_at::<6, EMPTY_TAIL>(dst, src),
        7 => write_direct_digest_at::<7, EMPTY_TAIL>(dst, src),
        _ => unreachable!(),
    }
}

/// Transcribe the 33-byte item of an origin-backed digest stub (the `0xa0`
/// prefix the decoder checked, then the digest) from the authenticated
/// encoding it still lies in. Returns whether the straight path ran.
///
/// The item sits at byte `so` of five aligned source words, each of which
/// holds at least one of its bytes. When `so == D` (a witness node is
/// 8-aligned in the guest, so this holds whenever the list header has the
/// length it had when the node was decoded) the words are copied as they are:
/// the first is merged under the bytes below the cursor, and for
/// `EMPTY_TAIL` the dead bytes of the last become empty-item bytes, as in
/// [`write_direct_digest_at`]. Any other alignment takes the general funnel
/// and leaves the tail to the caller. The bytes written are the same either
/// way; no alignment is assumed, only tested.
///
/// # Safety
/// `dst` 8-aligned with five writable words behind it, the cursor at byte `D`
/// of the first; `origin` upholds its type invariant.
#[inline(always)]
unsafe fn write_origin_item_at<const D: usize, const EMPTY_TAIL: bool>(
    dst: *mut u64,
    origin: OriginDigest,
) -> bool {
    let item = origin.as_ptr().wrapping_sub(1) as usize;
    let so = item & 7;
    let src = (item & !7) as *const u64;
    let v = [
        load_word::<0>(src),
        load_word::<1>(src),
        load_word::<2>(src),
        load_word::<3>(src),
        load_word::<4>(src),
    ];
    if so != D {
        put_window33_at::<D>(dst, v, so);
        return false;
    }
    let first = if D == 0 {
        v[0]
    } else {
        let keep = !(u64::MAX << (8 * D));
        (read_volatile(dst) & keep) | (v[0] & !keep)
    };
    write_volatile(dst, first);
    write_volatile(dst.add(1), v[1]);
    write_volatile(dst.add(2), v[2]);
    write_volatile(dst.add(3), v[3]);
    let last = if EMPTY_TAIL && D != 7 {
        // The last word holds `D + 1` item bytes; `live` is in 8..=56 here.
        let live = 8 * (D + 1);
        (v[4] & !(u64::MAX << live)) | (0x8080808080808080u64 << live)
    } else {
        v[4]
    };
    write_volatile(dst.add(4), last);
    true
}

#[inline(always)]
unsafe fn write_origin_item<const EMPTY_TAIL: bool>(
    dst: *mut u64,
    alignment: usize,
    origin: OriginDigest,
) -> bool {
    match alignment {
        0 => write_origin_item_at::<0, EMPTY_TAIL>(dst, origin),
        1 => write_origin_item_at::<1, EMPTY_TAIL>(dst, origin),
        2 => write_origin_item_at::<2, EMPTY_TAIL>(dst, origin),
        3 => write_origin_item_at::<3, EMPTY_TAIL>(dst, origin),
        4 => write_origin_item_at::<4, EMPTY_TAIL>(dst, origin),
        5 => write_origin_item_at::<5, EMPTY_TAIL>(dst, origin),
        6 => write_origin_item_at::<6, EMPTY_TAIL>(dst, origin),
        7 => write_origin_item_at::<7, EMPTY_TAIL>(dst, origin),
        _ => unreachable!(),
    }
}

/// Preserve every byte before cursor and fill only the rest of its scratch
/// word with empty-item bytes. An aligned cursor needs no tail preparation.
#[inline(always)]
fn prime_empty_tail(buf: &mut Scratch, cursor: usize, alignment: usize) {
    debug_assert_eq!(cursor & 7, alignment);
    if alignment != 0 {
        let bits = alignment * 8;
        let keep = u64::MAX >> (64 - bits);
        // SAFETY: callers have a cursor within the bounded node encoding;
        // Scratch is initialized, aligned, and owns the entire containing word.
        unsafe {
            let dst = buf.0.as_mut_ptr().add(cursor & !7).cast::<u64>();
            write_volatile(
                dst,
                (read_volatile(dst) & keep) | (0x8080808080808080u64 << bits),
            );
        }
    }
}

/// Empty and digest references both advance by one byte modulo eight.
/// Thus the child position fixes alignment even when its absolute offset varies.
/// Check actual references and let the caller overwrite any partial failure.
#[inline]
fn write_plain_children<M: Memoization, const HEADER: usize>(
    buf: &mut Scratch,
    cursor: &mut usize,
    children: &Children<M>,
) -> bool {
    prime_empty_tail(buf, *cursor, HEADER);
    macro_rules! child {
        ($i:literal) => {
            if !write_plain_ref(buf, cursor, children.get($i), (HEADER + $i) & 7) {
                return false;
            }
        };
    }
    child!(0);
    child!(1);
    child!(2);
    child!(3);
    child!(4);
    child!(5);
    child!(6);
    child!(7);
    child!(8);
    child!(9);
    child!(10);
    child!(11);
    child!(12);
    child!(13);
    child!(14);
    child!(15);
    true
}

#[inline(always)]
fn write_plain_ref<M: Memoization>(
    buf: &mut Scratch,
    cursor: &mut usize,
    slot: &Slot<M>,
    alignment: usize,
) -> bool {
    debug_assert_eq!(*cursor & 7, alignment);
    let words = match slot {
        Slot::Empty => {
            if alignment == 0 {
                // SAFETY: this aligned word is owned scratch, including its
                // tail slack. At nonzero alignment the previous step already
                // filled the remaining word with 0x80 bytes.
                unsafe {
                    write_volatile(
                        buf.0.as_mut_ptr().add(*cursor).cast::<u64>(),
                        0x8080808080808080,
                    );
                }
            }
            *cursor += 1;
            return true;
        }
        Slot::Digest(digest) => {
            // SAFETY: checked slot position fixes alignment and bounds;
            // Digest holds four initialized aligned source words.
            unsafe {
                write_direct_digest::<true>(
                    buf.0.as_mut_ptr().add(*cursor & !7).cast(),
                    alignment,
                    digest.as_ptr().cast(),
                );
            }
            *cursor += DIGEST_RLP_LENGTH;
            return true;
        }
        Slot::Origin(origin) => {
            // SAFETY: destination as for `Slot::Digest`; the origin of this
            // branch keeps the item readable.
            let straight = unsafe {
                write_origin_item::<true>(
                    buf.0.as_mut_ptr().add(*cursor & !7).cast(),
                    alignment,
                    *origin,
                )
            };
            *cursor += DIGEST_RLP_LENGTH;
            if !straight {
                // The funnel may clobber its unused tail arbitrarily.
                prime_empty_tail(buf, *cursor, (alignment + 1) & 7);
            }
            return true;
        }
        Slot::Node(child) => {
            let cache = match &**child {
                Node::Leaf(.., cache) | Node::Extension(.., cache) | Node::Branch(.., cache) => {
                    cache
                }
                _ => return false,
            };
            let reference = cache.get().expect("MPT: child encoded before its parent");
            if reference.len() != DIGEST_RLP_LENGTH {
                return false;
            }
            // SAFETY: RlpNode owns five initialized aligned words.
            let p = reference.as_ptr().cast::<u64>();
            unsafe {
                [
                    load_word::<0>(p),
                    load_word::<1>(p),
                    load_word::<2>(p),
                    load_word::<3>(p),
                    load_word::<4>(p),
                ]
            }
        }
    };
    // SAFETY: Each preceding checked slot contributed one or 33 bytes.
    // The cursor therefore has the supplied position-derived alignment and
    // is at most 3 + 15*33. The five-word destination is inside Scratch.
    unsafe {
        put_window33(
            buf.0.as_mut_ptr().add(*cursor & !7).cast(),
            alignment,
            words,
            0,
        );
    }
    *cursor += DIGEST_RLP_LENGTH;
    // The cached-reference writer may clobber its unused tail arbitrarily.
    // Restore the same empty-tail invariant as the direct digest writer.
    prime_empty_tail(buf, *cursor, (alignment + 1) & 7);
    true
}

/// A dense branch has sixteen 33-byte references after its three-byte header.
/// Check each actual reference; the advised length alone is not trusted.
/// On failure the caller overwrites the partial output with the general writer.
#[inline]
fn write_dense_children<M: Memoization>(buf: &mut Scratch, children: &Children<M>) -> bool {
    macro_rules! child {
        ($i:literal, $offset:literal, $align:literal) => {
            if !write_dense_ref::<M, $offset, $align>(buf, children.get($i)) {
                return false;
            }
        };
    }
    child!(0, 3, 3);
    child!(1, 36, 4);
    child!(2, 69, 5);
    child!(3, 102, 6);
    child!(4, 135, 7);
    child!(5, 168, 0);
    child!(6, 201, 1);
    child!(7, 234, 2);
    child!(8, 267, 3);
    child!(9, 300, 4);
    child!(10, 333, 5);
    child!(11, 366, 6);
    child!(12, 399, 7);
    child!(13, 432, 0);
    child!(14, 465, 1);
    child!(15, 498, 2);
    true
}

/// Write one checked digest reference at a constant destination offset.
#[inline(always)]
fn write_dense_ref<M: Memoization, const OFFSET: usize, const ALIGN: usize>(
    buf: &mut Scratch,
    slot: &Slot<M>,
) -> bool {
    let words = match slot {
        Slot::Empty => return false,
        Slot::Digest(digest) => {
            // SAFETY: private instantiations have OFFSET = 3 + 33*i,
            // ALIGN = OFFSET modulo eight, and i < 16. Digest is aligned.
            unsafe {
                write_direct_digest_at::<ALIGN, false>(
                    buf.0.as_mut_ptr().add(OFFSET & !7).cast(),
                    digest.as_ptr().cast(),
                );
            }
            return true;
        }
        Slot::Origin(origin) => {
            // SAFETY: destination as for `Slot::Digest`; the origin of this
            // branch keeps the item readable. Tail bytes are overwritten later.
            unsafe {
                write_origin_item_at::<ALIGN, false>(
                    buf.0.as_mut_ptr().add(OFFSET & !7).cast(),
                    *origin,
                );
            }
            return true;
        }
        Slot::Node(child) => {
            let cache = match &**child {
                Node::Leaf(.., cache) | Node::Extension(.., cache) | Node::Branch(.., cache) => {
                    cache
                }
                _ => return false,
            };
            let reference = cache.get().expect("MPT: child encoded before its parent");
            if reference.len() != DIGEST_RLP_LENGTH {
                return false;
            }
            // SAFETY: RlpNode owns five initialized, eight-aligned words.
            let p = reference.as_ptr().cast::<u64>();
            unsafe {
                [
                    load_word::<0>(p),
                    load_word::<1>(p),
                    load_word::<2>(p),
                    load_word::<3>(p),
                    load_word::<4>(p),
                ]
            }
        }
    };
    // SAFETY: these private instantiations have OFFSET = 3 + 33*i, i < 16,
    // ALIGN = OFFSET % 8. Scratch has five writable words at each destination.
    // Bytes below OFFSET survive, and excess tail bytes are overwritten later.
    unsafe {
        put_window33_at::<ALIGN>(buf.0.as_mut_ptr().add(OFFSET & !7).cast(), words, 0);
    }
    true
}

/// Append a child reference (post-order-memoized: cached / digest / null).
/// Mirrors `NodeRef::encode` without the dyn-`BufMut` dispatch.
///
/// The word writer's capacity contract (`cursor + 33 <= MAX_NODE_ENCODING`)
/// holds structurally: the cursor is at most 3 (list header) + 35 (extension
/// path item) or 3 + 15 × 33 (sixteenth branch child) when a reference is
/// written, so no per-call bound check is paid.
#[inline(always)]
fn write_child_ref<M: Memoization>(buf: &mut Scratch, cursor: &mut usize, node: &Node<M>) {
    debug_assert!(*cursor + DIGEST_RLP_LENGTH <= MAX_NODE_ENCODING);
    match node {
        Node::Null => {
            buf.0[*cursor] = EMPTY_STRING_CODE;
            *cursor += 1;
        }
        // SAFETY: `digest` is a live 32-byte `B256`; cursor bound above.
        Node::Digest(digest) => unsafe {
            put_prefixed(buf, cursor, 0xa0, digest.0.as_ptr(), B256::len_bytes())
        },
        Node::Leaf(.., cache) | Node::Extension(.., cache) | Node::Branch(.., cache) => {
            let rlp_node = cache.get().expect("MPT: child encoded before its parent");
            // SAFETY: `rlp_node` holds `len() >= 1` initialized bytes at
            // `as_ptr()` (every encoding is non-empty); cursor bound above.
            unsafe { put_raw(buf, cursor, rlp_node.as_ptr(), rlp_node.len()) }
        }
    }
}

#[inline(always)]
fn write_slot_ref<M: Memoization>(buf: &mut Scratch, cursor: &mut usize, slot: &Slot<M>) {
    debug_assert!(*cursor + DIGEST_RLP_LENGTH <= MAX_NODE_ENCODING);
    match slot {
        Slot::Empty => {
            buf.0[*cursor] = EMPTY_STRING_CODE;
            *cursor += 1;
        }
        // SAFETY: `digest` is a live 32-byte `Digest`; cursor bound as in
        // `write_child_ref`.
        Slot::Digest(digest) => unsafe {
            put_prefixed(
                buf,
                cursor,
                DIGEST_ITEM_PREFIX,
                digest.as_ptr(),
                B256::len_bytes(),
            )
        },
        // SAFETY: the item (prefix and digest, 33 bytes) is kept readable by
        // the origin of the branch this slot belongs to; cursor bound as above.
        Slot::Origin(origin) => unsafe {
            put_raw(
                buf,
                cursor,
                origin.as_ptr().wrapping_sub(1),
                DIGEST_RLP_LENGTH,
            )
        },
        Slot::Node(child) => write_child_ref(buf, cursor, child),
    }
}

/// RLP string-item length of `bytes` (mirrors alloy's `[u8]::length`).
#[inline(always)]
fn str_item_length(bytes: &[u8]) -> usize {
    let len = bytes.len();
    if len == 1 && bytes[0] < 0x80 {
        1
    } else if len < 56 {
        1 + len
    } else {
        assert!(
            len < MAX_STR_ITEM_LEN,
            "MPT: string item too long for the one-byte length form"
        );
        2 + len
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::vec::Vec;

    #[test]
    fn direct_digest_words_match_reference() {
        let mut seed = 0x24b7_d93a_e106_c58fu64;
        for _ in 0..256 {
            let mut words = [0u64; 4];
            for w in &mut words {
                seed ^= seed << 13;
                seed ^= seed >> 7;
                seed ^= seed << 17;
                *w = seed;
            }
            let bytes: Vec<_> = words.iter().flat_map(|w| w.to_le_bytes()).collect();
            let expected = alloy_rlp::encode(bytes.as_slice());
            for offset in 0..8 {
                let mut scratch = Scratch::new();
                scratch.0.fill(0x5a);
                unsafe {
                    write_direct_digest::<false>(
                        scratch.0.as_mut_ptr().cast(),
                        offset,
                        words.as_ptr(),
                    );
                }
                assert!(scratch.0[..offset].iter().all(|b| *b == 0x5a));
                assert_eq!(&scratch.0[offset..offset + 33], expected.as_slice());
                assert!(scratch.0[40..].iter().all(|b| *b == 0x5a));
            }
        }
    }

    #[test]
    fn dense_and_sparse_encodings_match_reference() {
        use super::super::{memoize::Cache, node::Digest};
        use alloc::boxed::Box;
        use alloy_primitives::{keccak256, Bytes};
        let mut seed = 0x7165_9dcb_83e2_4a01u64;
        for case in 0..512usize {
            let mut children = Children::<Cache>::default();
            for i in 0..16u8 {
                let mut bytes = [0u8; 64];
                for byte in &mut bytes {
                    seed ^= seed << 13;
                    seed ^= seed >> 7;
                    seed ^= seed << 17;
                    *byte = seed as u8;
                }
                let slot = if case >= 256 && (usize::from(i) * 5 + case) % 16 >= case % 17 {
                    Slot::Empty
                } else if case < 128 || seed & 3 == 0 {
                    Slot::Digest(Digest(B256::from_slice(&bytes[..32])))
                } else if case >= 256 && seed & 3 == 1 {
                    Slot::Empty
                } else {
                    let len = if case < 256 {
                        64
                    } else {
                        (seed as usize >> 8) % 65
                    };
                    Slot::Node(Box::new(Node::Leaf(
                        Nibbles::from_nibbles_unchecked(&[i, (seed & 15) as u8]),
                        Bytes::copy_from_slice(&bytes[..len]),
                        Cache::default(),
                    )))
                };
                *children.slot_mut(i) = slot;
            }
            let mut node = Node::Branch(children, Cache::default());
            // The retained Encodable path is independent of the arena writer.
            let reference = node.rlp_nodes()[0].clone();
            let expected_hash = keccak256(&reference);
            let mut scratch = Scratch::new();
            node.memoize_arena(&mut scratch);
            let actual = node.rlp_encoded();
            assert_eq!(actual.as_slice(), reference.as_ref());
            assert_eq!(node.hash(), expected_hash);
            assert_eq!(&scratch.0[..actual.len()], actual.as_slice());
            // Check the specialized writer directly on the same random tree.
            // Sparse and inline references must remain eligible for fallback.
            if let Node::Branch(children, _) = &node {
                let mut trial = Scratch::new();
                let success = write_dense_children(&mut trial, children);
                if success {
                    assert_eq!(&trial.0[3..531], &actual[3..531]);
                }
            }
        }
    }

    #[test]
    fn path_items_match_reference_encoding() {
        for len in 0..=64 {
            let nibbles: Vec<u8> = (0..len).map(|i| ((i * 7 + 3) & 15) as u8).collect();
            let prefix = Nibbles::from_nibbles_unchecked(&nibbles);
            for leaf in [false, true] {
                let compact = encode_path_leaf(&prefix, leaf);
                let expected = alloy_rlp::encode(compact.as_slice());
                for offset in 0..8 {
                    let mut scratch = Scratch::new();
                    scratch.0.fill(0xa5);
                    let mut cursor = offset;
                    write_path_item(&mut scratch, &mut cursor, &prefix, leaf);
                    assert_eq!(cursor, offset + expected.len());
                    assert_eq!(&scratch.0[offset..cursor], expected.as_slice());
                    assert!(scratch.0[..offset].iter().all(|&b| b == 0xa5));
                    assert!(scratch.0[cursor + 7..].iter().all(|&b| b == 0xa5));
                }
            }
        }
    }

    #[test]
    fn list_headers_match_rlp_encoding() {
        for payload_length in 0..=MAX_NODE_ENCODING - 3 {
            let mut expected = Vec::new();
            alloy_rlp::Header {
                list: true,
                payload_length,
            }
            .encode(&mut expected);
            let mut scratch = Scratch::new();
            scratch.0.fill(0xa5);
            let len = write_list_header(&mut scratch, payload_length);
            assert_eq!(len, expected.len());
            assert_eq!(&scratch.0[..len], expected.as_slice());
            assert!(scratch.0[8..].iter().all(|&byte| byte == 0xa5));
        }
    }

    /// The word writer is byte-exact for every source offset, cursor offset
    /// and length, preserves everything below the cursor and clobbers at most
    /// 7 bytes past the item.
    #[test]
    fn word_writer_matches_byte_copy() {
        let mut src_words = [0u64; 16];
        for (i, w) in src_words.iter_mut().enumerate() {
            *w = 0x0101_0101_0101_0101u64.wrapping_mul(i as u64 + 1) ^ 0x8040_2010_0804_0201;
        }
        let src_bytes: Vec<u8> = src_words.iter().flat_map(|w| w.to_le_bytes()).collect();
        for so in 0..8 {
            for d in 0..8 {
                for len in 1..=90 {
                    for prefixed in [false, true] {
                        let src = &src_bytes[so..so + len];
                        let cursor0 = 16 + d;
                        let mut scratch = Scratch::new();
                        for (i, b) in scratch.0.iter_mut().enumerate() {
                            *b = (i as u8).wrapping_mul(7).wrapping_add(3);
                        }
                        let mut expect = scratch.0;
                        let mut cursor = cursor0;
                        let total = if prefixed {
                            unsafe {
                                put_prefixed(&mut scratch, &mut cursor, 0xa0, src.as_ptr(), len)
                            };
                            expect[cursor0] = 0xa0;
                            expect[cursor0 + 1..cursor0 + 1 + len].copy_from_slice(src);
                            len + 1
                        } else {
                            unsafe { put_raw(&mut scratch, &mut cursor, src.as_ptr(), len) };
                            expect[cursor0..cursor0 + len].copy_from_slice(src);
                            len
                        };
                        assert_eq!(cursor, cursor0 + total);
                        let end = cursor0 + total;
                        assert_eq!(
                            &scratch.0[..end],
                            &expect[..end],
                            "so={so} d={d} len={len} prefixed={prefixed}"
                        );
                        assert_eq!(
                            &scratch.0[end + 7..],
                            &expect[end + 7..],
                            "clobber past slack: so={so} d={d} len={len} prefixed={prefixed}"
                        );
                    }
                }
            }
        }
    }
}

#[cfg(test)]
mod empty_padding_tests {
    use super::{
        super::{memoize::Cache, node::Digest},
        *,
    };
    #[test]
    fn empty_tail_preserves_prefix_and_stays_inside_its_word() {
        for cursor in (0..40usize).chain([511, 512, 531, 1023, 1024]) {
            let mut scratch = Scratch::new();
            scratch.0.fill(0xa5);
            prime_empty_tail(&mut scratch, cursor, cursor & 7);
            let end = (cursor + 7) & !7;
            assert!(scratch.0[..cursor].iter().all(|&b| b == 0xa5));
            assert!(scratch.0[cursor..end]
                .iter()
                .all(|&b| b == EMPTY_STRING_CODE));
            assert!(scratch.0[end..].iter().all(|&b| b == 0xa5));
        }
    }

    #[test]
    fn padded_digest_preserves_all_live_bytes_and_initializes_empty_tail() {
        for offset in 0..8usize {
            for seed in 0..64u8 {
                let mut bytes = [0u8; 32];
                for (i, b) in bytes.iter_mut().enumerate() {
                    *b = seed.wrapping_add((i * 7) as u8);
                }
                let mut words = [0u64; 4];
                for i in 0..4 {
                    words[i] = u64::from_le_bytes(bytes[i * 8..i * 8 + 8].try_into().unwrap());
                }
                let mut scratch = Scratch::new();
                scratch.0.fill(0xa5);
                unsafe {
                    write_direct_digest::<true>(
                        scratch.0.as_mut_ptr().cast(),
                        offset,
                        words.as_ptr(),
                    );
                }
                assert!(scratch.0[..offset].iter().all(|&b| b == 0xa5));
                assert_eq!(scratch.0[offset], DIGEST_ITEM_PREFIX);
                assert_eq!(&scratch.0[offset + 1..offset + 33], &bytes);
                let end = offset + 33;
                let word_end = (end + 7) & !7;
                assert!(scratch.0[end..word_end]
                    .iter()
                    .all(|&b| b == EMPTY_STRING_CODE));
                assert!(scratch.0[word_end..].iter().all(|&b| b == 0xa5));
            }
        }
    }

    #[test]
    fn empty_padding_matches_reference_for_every_child_mask() {
        for mask in 0..=u16::MAX {
            let mut children = Children::<Cache>::default();
            for index in 0..16u8 {
                if mask & (1 << index) != 0 {
                    *children.slot_mut(index) = Slot::Digest(Digest(B256::from([index; 32])));
                }
            }
            let mut node = Node::Branch(children, Cache::default());
            let expected = node.rlp_nodes()[0].clone();
            let mut scratch = Scratch::new();
            scratch.0.fill(0xa5);
            node.memoize_arena(&mut scratch);
            let actual = node.rlp_encoded();
            assert_eq!(actual.as_slice(), expected.as_ref());
            assert_eq!(&scratch.0[..actual.len()], actual.as_slice());
        }
    }
}
