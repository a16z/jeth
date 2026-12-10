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

use super::{
    children::{Children, OriginDigest, Slot},
    memoize::Memoization,
    node::{packed_key, Digest, Node},
    rlp::{DIGEST_ITEM_PREFIX, DIGEST_RLP_LENGTH},
};
use alloc::boxed::Box;
use alloy_primitives::{Bytes, B256};
use alloy_rlp::{Header, EMPTY_STRING_CODE};
use alloy_trie::Nibbles;
use core::mem::MaybeUninit;

impl<M: Memoization> Node<M> {
    /// Decode `bytes` — the authenticated encoding of the [`Node::Digest`]
    /// stub `*self` — straight into this node's slot, so the resolved node is
    /// never moved (`*self = node` would copy the whole node).
    ///
    /// Requires `*self` to be `Node::Digest(*digest)` (checked by
    /// `debug_assert` only; a violation overwrites a resource-owning node
    /// without dropping it — a leak, not UB). On `Ok`, `*self` is the decoded
    /// node (possibly itself a `Digest`); on `Err`, `*self` is the original
    /// stub again.
    pub(super) fn decode_stub_in_place(
        &mut self,
        digest: &Digest,
        bytes: &Bytes,
    ) -> alloy_rlp::Result<()> {
        debug_assert!(matches!(self, Node::Digest(d) if d == digest));
        // SAFETY: `MaybeUninit<Node<M>>` has the layout of `Node<M>`, and a
        // `Node::Digest` owns no resources, so its bytes may be overwritten
        // without a drop. `decode_node_zc_exact_into` keeps the slot either
        // untouched or holding a fully valid `Node` at every point (whole-value
        // `MaybeUninit::write`s; the branch arm then mutates the written node
        // in place through `&mut Node` and resets it to `Node::Null` on
        // failure), and on `Err` leaves it untouched or `Node::Null` — so
        // `*self` is a valid, drop-safe node at every panic point and on both
        // result paths.
        let slot = unsafe { &mut *(self as *mut Self as *mut MaybeUninit<Self>) };
        let result = decode_node_zc_exact_into(bytes, slot);
        if result.is_err() {
            *self = Node::Digest(*digest);
        }
        result
    }
}

/// Zero-copy node decode. Same grammar and validation as the reference
/// `Decodable` impl (kept as a test oracle in `tests`), except leaf values
/// become [`Bytes::slice_ref`] views into `source` — the RLP-encoded node
/// bytes that `buf` points into — instead of allocated copies.
///
/// Out-param form: the string/leaf/extension arms write `out` once at the arm
/// end; the branch arm writes the empty branch first and decodes the children
/// into its slots in place (`Children` is never moved), reassigning
/// `Node::Null` on failure. Digest children are stored inline in their
/// [`Slot`]; other children are decoded straight into their final heap slot
/// (`Box::new_uninit`), deleting the by-value move chain (return → `?` →
/// `Box::new`, each a whole-node copy).
///
/// Plain branches (only empty or digest children) are decoded in one pass,
/// and their digests are not copied: each slot keeps a pointer into `source`,
/// of which the branch holds a clone ([`Slot::Origin`]).
/// Other list payloads are scanned in place instead of through
/// `Header::decode_raw`'s `PayloadView` `Vec` (allocation + 3 grows + 17
/// pushes per branch): pass 1 ([`count_items`]) validates every item header
/// in order and yields the item count exactly like `decode_raw`, pass 2
/// re-derives the item boundaries with the same [`item_len`] while decoding
/// (the count decides the grammar, so boundaries cannot be consumed on the
/// fly: a 33-byte leaf path item is indistinguishable from a digest item
/// until the count is known).
///
/// Contract: on `Ok(())`, `out` holds the decoded node. On `Err`, `out` is
/// either untouched or holds the resource-free [`Node::Null`] (a branch whose
/// children failed to decode is dropped and replaced) — never partially
/// written. At every panic point `out` is untouched or holds a valid node.
fn decode_node_zc_into<M: Memoization>(
    source: &Bytes,
    buf: &mut &[u8],
    out: &mut MaybeUninit<Node<M>>,
) -> alloy_rlp::Result<()> {
    let h = decode_header(buf)?;
    // `decode_header` checked `buf.len() >= payload_length`.
    let (payload, rest) = buf.split_at(h.payload_length);
    *buf = rest;
    if !h.list {
        // if the node is not a list, it must be empty or a digest
        return match payload.len() {
            0 => {
                out.write(Node::Null);
                Ok(())
            }
            32 => {
                out.write(Node::Digest(Digest(B256::from_slice(payload))));
                Ok(())
            }
            _ => Err(alloy_rlp::Error::UnexpectedLength),
        };
    }
    if try_plain_branch_into(source, payload, out) {
        return Ok(());
    }
    if try_leaf_into(source, payload, out) {
        return Ok(());
    }
    let items = count_items(payload)?;
    match items {
        // branch node: 17-item node [ v0 ... v15, value ]
        17 => {
            let node = out.write(Node::Branch(Children::default(), M::default()));
            let Node::Branch(children, _) = &mut *node else {
                unreachable!()
            };
            let filled = decode_branch_children(source, payload, children);
            if filled.is_err() {
                *node = Node::Null;
            }
            filled
        }
        // leaf or extension node: 2-item node [ encodedPath, v ]
        // they are distinguished by a flag in the first nibble of the encodedPath
        2 => {
            // pass 1 validated both item headers, so this cannot fail
            let (mut encode_path, v) = payload.split_at(item_len(payload)?);
            let (path, is_leaf) = decode_path(&mut encode_path)?;
            if is_leaf {
                let value = decode_string(&mut &v[..])?;
                out.write(Node::Leaf(path, source.slice_ref(value), M::default()));
                Ok(())
            } else {
                let mut child = Box::<Node<M>>::new_uninit();
                decode_child_into(source, v, &mut child)?;
                // SAFETY: `Ok` return above ⇒ the callee wrote a fully
                // initialized `Node` into the slot.
                let child = unsafe { child.assume_init() };
                if !matches!(*child, Node::Branch(..) | Node::Digest(..)) {
                    return Err(alloy_rlp::Error::Custom(
                        "extension node with invalid child",
                    ));
                }
                out.write(Node::Extension(path, child, M::default()));
                Ok(())
            }
        }
        _ => Err(alloy_rlp::Error::Custom("unexpected list length")),
    }
}

// Accept only a complete, canonical two-string leaf. Every other payload
// follows the original parser, retaining its validation and error ordering.
#[inline]
fn try_leaf_into<M: Memoization>(
    source: &Bytes,
    payload: &[u8],
    out: &mut MaybeUninit<Node<M>>,
) -> bool {
    let mut items = payload;
    let Ok(compact) = decode_string(&mut items) else {
        return false;
    };
    if compact.is_empty() || compact.len() > 33 || !matches!(compact[0] >> 4, 2 | 3) {
        return false;
    }
    if compact.len() == 33 && compact[0] >> 4 == 3 {
        return false;
    }
    let Ok(value) = decode_string(&mut items) else {
        return false;
    };
    if !items.is_empty() {
        return false;
    }
    let Ok((path, true)) = decode_path(&mut &payload[..]) else {
        return false;
    };
    out.write(Node::Leaf(path, source.slice_ref(value), M::default()));
    true
}

/// [`Header::decode`] with the long-form length read byte-wise: alloy copies
/// the 1–8 length bytes into a zero-padded `[u8; 8]` and byte-swaps it
/// (`static_left_pad` + `from_be_bytes` — a `memcpy` call and a swap per
/// long header, ~80 rows on riscv64imac); here each byte is one `lbu` folded
/// into the accumulator. Same checks in the same order, same errors, same
/// buffer advance (a single byte below `0x80` is its own payload and does not
/// advance).
#[inline(always)]
pub fn decode_header(buf: &mut &[u8]) -> alloy_rlp::Result<Header> {
    let Some(&b) = buf.first() else {
        return Err(alloy_rlp::Error::InputTooShort);
    };
    let (list, payload_length) = match b {
        0..=0x7f => (false, 1),
        EMPTY_STRING_CODE..=0xb7 => {
            *buf = &buf[1..];
            let payload_length = (b - EMPTY_STRING_CODE) as usize;
            if payload_length == 1 {
                match buf.first() {
                    None => return Err(alloy_rlp::Error::InputTooShort),
                    Some(&next) if next < EMPTY_STRING_CODE => {
                        return Err(alloy_rlp::Error::NonCanonicalSingleByte)
                    }
                    Some(_) => {}
                }
            }
            (false, payload_length)
        }
        0xb8..=0xbf | 0xf8..=0xff => {
            *buf = &buf[1..];
            let list = b >= 0xf8;
            let len_of_len = (b - if list { 0xf7 } else { 0xb7 }) as usize;
            if buf.len() < len_of_len {
                return Err(alloy_rlp::Error::InputTooShort);
            }
            let (len_bytes, rest) = buf.split_at(len_of_len);
            *buf = rest;
            if len_bytes[0] == 0 {
                return Err(alloy_rlp::Error::LeadingZero);
            }
            let len = match len_bytes {
                [a] => *a as u64,
                [a, b] => ((*a as u64) << 8) | *b as u64,
                _ => {
                    let mut len = 0u64;
                    for &x in len_bytes {
                        len = (len << 8) | x as u64;
                    }
                    len
                }
            };
            let payload_length =
                usize::try_from(len).map_err(|_| alloy_rlp::Error::Custom("Input too big"))?;
            if payload_length < 56 {
                return Err(alloy_rlp::Error::NonCanonicalSize);
            }
            (list, payload_length)
        }
        0xc0..=0xf7 => {
            *buf = &buf[1..];
            (true, (b - 0xc0) as usize)
        }
    };
    if buf.len() < payload_length {
        return Err(alloy_rlp::Error::InputTooShort);
    }
    Ok(Header {
        list,
        payload_length,
    })
}

/// `Header::decode_bytes(buf, false)` on top of [`decode_header`]: the payload
/// of a string item, advancing `buf` past it.
#[inline(always)]
fn decode_string<'a>(buf: &mut &'a [u8]) -> alloy_rlp::Result<&'a [u8]> {
    let h = decode_header(buf)?;
    if h.list {
        return Err(alloy_rlp::Error::UnexpectedList);
    }
    let (payload, rest) = buf.split_at(h.payload_length);
    *buf = rest;
    Ok(payload)
}

/// Header + payload length of the RLP item at the start of the non-empty
/// `p`, validated exactly like [`Header::decode`] — the general arm calls
/// its local twin [`decode_header`]; the two fast paths cover the dominant branch items and cannot
/// fail: `0x80` is the empty string (payload 0) and `0xa0` a 32-byte string
/// whose payload is present when `p` holds the whole item.
#[inline(always)]
fn item_len(p: &[u8]) -> alloy_rlp::Result<usize> {
    debug_assert!(!p.is_empty());
    match p[0] {
        EMPTY_STRING_CODE => Ok(1),
        DIGEST_ITEM_PREFIX if p.len() >= DIGEST_RLP_LENGTH => Ok(DIGEST_RLP_LENGTH),
        _ => {
            let mut q = p;
            let h = decode_header(&mut q)?;
            Ok(p.len() - q.len() + h.payload_length)
        }
    }
}

/// Whether a list payload is a complete 17-item branch containing only
/// empty children or digest references. The length determines the digest
/// count: 17 bytes of headers plus 32 bytes per digest. Every child prefix
/// and the final empty value are still checked. Other shapes fall back to
/// the general grammar, so this predicate never rejects a valid node.
#[inline]
pub fn is_plain_branch(payload: &[u8]) -> bool {
    // At the maximum plain length, every child must be a digest. Constant
    // offsets remove the general cursor walk while checking every header.
    if payload.len() == 529 {
        return payload[0] == DIGEST_ITEM_PREFIX
            && payload[33] == DIGEST_ITEM_PREFIX
            && payload[66] == DIGEST_ITEM_PREFIX
            && payload[99] == DIGEST_ITEM_PREFIX
            && payload[132] == DIGEST_ITEM_PREFIX
            && payload[165] == DIGEST_ITEM_PREFIX
            && payload[198] == DIGEST_ITEM_PREFIX
            && payload[231] == DIGEST_ITEM_PREFIX
            && payload[264] == DIGEST_ITEM_PREFIX
            && payload[297] == DIGEST_ITEM_PREFIX
            && payload[330] == DIGEST_ITEM_PREFIX
            && payload[363] == DIGEST_ITEM_PREFIX
            && payload[396] == DIGEST_ITEM_PREFIX
            && payload[429] == DIGEST_ITEM_PREFIX
            && payload[462] == DIGEST_ITEM_PREFIX
            && payload[495] == DIGEST_ITEM_PREFIX
            && payload[528] == EMPTY_STRING_CODE;
    }
    if !(81..=529).contains(&payload.len()) || (payload.len() - 17) & 31 != 0 {
        return false;
    }
    let mut cursor = 0;
    for _ in 0..16 {
        match payload.get(cursor) {
            Some(&EMPTY_STRING_CODE) => cursor += 1,
            Some(&DIGEST_ITEM_PREFIX) => cursor += DIGEST_RLP_LENGTH,
            _ => return false,
        }
    }
    // The cursor is at most 16 * 33, so it cannot overflow. A truncated
    // digest is rejected by the next get or by this exact final boundary.
    cursor + 1 == payload.len() && payload[cursor] == EMPTY_STRING_CODE
}

/// Number of RLP items in a list payload; every item header is decoded and
/// validated in order, first error wins — the item scan of
/// `Header::decode_raw` without its `Vec`.
#[inline(always)]
fn count_items(mut p: &[u8]) -> alloy_rlp::Result<usize> {
    let mut n = 0usize;
    while !p.is_empty() {
        p = &p[item_len(p)?..];
        n += 1;
    }
    Ok(n)
}

/// Check and fill a plain branch in one traversal. The length shape cheaply
/// excludes other nodes. A rejected speculative branch contains only empty
/// or digest slots, is dropped, and leaves a valid Null for the general parser.
///
/// `payload` must lie inside `source` (asserted): the digest slots of an
/// accepted branch are [`Slot::Origin`] stubs that point into `payload`, and
/// the branch keeps a clone of `source` so that those bytes outlive the caller's
/// borrow. The clone is taken only once the branch is accepted; until then the
/// stubs are covered by the `source` borrow of this call.
#[inline]
fn try_plain_branch_into<M: Memoization>(
    source: &Bytes,
    payload: &[u8],
    out: &mut MaybeUninit<Node<M>>,
) -> bool {
    if !(81..=529).contains(&payload.len()) || (payload.len() - 17) & 31 != 0 {
        return false;
    }
    let within = source.as_ptr_range();
    let bytes = payload.as_ptr_range();
    assert!(
        within.start <= bytes.start && bytes.end <= within.end,
        "MPT: branch payload outside its source"
    );
    let node = out.write(Node::Branch(Children::default(), M::default()));
    let Node::Branch(children, _) = &mut *node else {
        unreachable!()
    };
    // SAFETY: `payload` lies inside the buffer of `source` (asserted above),
    // which stays borrowed for this whole call, and on success the branch
    // stores a handle to that same buffer before the borrow ends.
    let filled = unsafe { fill_plain(payload, children) };
    if filled {
        children.set_origin(source.clone());
    } else {
        *node = Node::Null;
    }
    filled
}

/// Check one child item of a plain branch and consume it. A digest item is
/// not copied: the slot records where its 32 bytes are, after the prefix and
/// the length have been checked exactly as before.
///
/// # Safety
/// `*p` must lie inside the buffer that the [`Children`] owning `slot` stores
/// as its origin, or will store before the borrow behind `*p` ends (and before
/// the slot is read by anything but this module's fill functions).
#[inline(always)]
unsafe fn fill_plain_child<M>(p: &mut &[u8], slot: &mut Slot<M>) -> bool {
    match p.first() {
        Some(&EMPTY_STRING_CODE) => {
            *p = &p[1..];
            true
        }
        Some(&DIGEST_ITEM_PREFIX) if p.len() >= DIGEST_RLP_LENGTH => {
            // SAFETY: the guard proves `p[0] == 0xa0` and that `p[1..33]` is
            // in bounds; the caller's contract places those bytes in the
            // origin buffer.
            slot.fill_origin(unsafe { OriginDigest::new(p[1..].as_ptr()) });
            *p = &p[DIGEST_RLP_LENGTH..];
            true
        }
        _ => false,
    }
}

/// # Safety
/// As [`fill_plain_child`], for the whole of `p`.
#[inline(always)]
unsafe fn fill_plain<M>(mut p: &[u8], children: &mut Children<M>) -> bool {
    if p.len() == 529 {
        // SAFETY: the caller's contract, passed on unchanged.
        return unsafe { fill_dense(p, children) };
    }
    // Sixteen explicit steps, so that every slot address is an immediate.
    macro_rules! child {
        ($i:literal) => {
            // SAFETY: `p` only ever shrinks inside the caller's buffer.
            if !unsafe { fill_plain_child(&mut p, children.slot_mut($i)) } {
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
    p == [EMPTY_STRING_CODE]
}

/// A 529-byte plain payload can only contain sixteen 33-byte digests
/// followed by the empty value. Every offset is checked before its digest
/// is recorded; on any mismatch the initialized branch is still drop-safe.
///
/// # Safety
/// As [`fill_plain_child`], for the whole of `p`.
#[inline(always)]
unsafe fn fill_dense<M>(p: &[u8], children: &mut Children<M>) -> bool {
    debug_assert_eq!(p.len(), 529);
    macro_rules! child {
        ($i:literal, $start:literal, $end:literal) => {
            if p[$start] != DIGEST_ITEM_PREFIX {
                return false;
            }
            let mut item = &p[$start..$end];
            // SAFETY: `item` is a part of `p`.
            if !unsafe { fill_plain_child(&mut item, children.slot_mut($i)) } {
                return false;
            }
        };
    }
    child!(0, 0, 33);
    child!(1, 33, 66);
    child!(2, 66, 99);
    child!(3, 99, 132);
    child!(4, 132, 165);
    child!(5, 165, 198);
    child!(6, 198, 231);
    child!(7, 231, 264);
    child!(8, 264, 297);
    child!(9, 297, 330);
    child!(10, 330, 363);
    child!(11, 363, 396);
    child!(12, 396, 429);
    child!(13, 429, 462);
    child!(14, 462, 495);
    child!(15, 495, 528);
    p[528] == EMPTY_STRING_CODE
}

/// Fill a branch after `is_plain_branch` validated every child boundary,
/// the empty value, and at least two digests. No resource-owning children
/// can appear here; the initialized branch remains valid after each write.
#[cfg(test)]
#[inline]
fn decode_plain_branch_children<M: Memoization>(mut p: &[u8], children: &mut Children<M>) {
    debug_assert!(is_plain_branch(p));
    for slot in children.iter_mut() {
        if p[0] == EMPTY_STRING_CODE {
            p = &p[1..];
        } else {
            slot.fill_digest(digest_item(&p[..DIGEST_RLP_LENGTH]));
            p = &p[DIGEST_RLP_LENGTH..];
        }
    }
    debug_assert_eq!(p, [EMPTY_STRING_CODE]);
}

/// Decode the 16 child items of the 17-item branch payload `p` straight into
/// `children` (the slots of a freshly written empty [`Node::Branch`]); item
/// 16 must be the empty value. Digest items — the dominant child kind — land
/// inline as [`Slot::Digest`] (a tag and four aligned `sd`, no allocation);
/// other items are decoded into a fresh heap node. Every slot is written only
/// once its item is fully decoded, so the branch is a valid node at every
/// point; children decoded before an `Err` stay owned by it.
fn decode_branch_children<M: Memoization>(
    source: &Bytes,
    mut p: &[u8],
    children: &mut Children<M>,
) -> alloy_rlp::Result<()> {
    let mut count = 0usize;
    for slot in children.iter_mut() {
        // The first pass validated all 17 headers and their payload bounds.
        // Handle the two canonical string forms directly, without deriving
        // an item slice and then classifying the same header again.
        if p[0] == EMPTY_STRING_CODE {
            p = &p[1..];
            continue;
        }
        if p[0] == DIGEST_ITEM_PREFIX {
            slot.fill_digest(digest_item(&p[..DIGEST_RLP_LENGTH]));
            p = &p[DIGEST_RLP_LENGTH..];
        } else {
            let (item, rest) = p.split_at(item_len(p)?);
            p = rest;
            let mut child = Box::<Node<M>>::new_uninit();
            decode_node_zc_into(source, &mut &item[..], &mut child)?;
            // SAFETY: `Ok` return above ⇒ the callee wrote a fully initialized
            // `Node` into the slot. On `Err`, `?` drops the `Box<MaybeUninit<..>>`
            // without reading it; the slot is untouched or `Node::Null`, so
            // nothing leaks.
            *slot = Slot::from_child(unsafe { child.assume_init() });
        }
        count += 1;
    }
    // the 17th item is the value, which this MPT never carries
    if p != [EMPTY_STRING_CODE] {
        return Err(alloy_rlp::Error::Custom("branch node with value"));
    }
    if count < 2 {
        return Err(alloy_rlp::Error::Custom("branch node without two children"));
    }
    Ok(())
}

/// Decode one child item (a complete RLP item, as cut by the parent's list
/// scan) into `out`. Digest items take the word-gather fast path; everything
/// else goes through the general decoder. Same contract as
/// [`decode_node_zc_into`].
#[inline(always)]
fn decode_child_into<M: Memoization>(
    source: &Bytes,
    item: &[u8],
    out: &mut MaybeUninit<Node<M>>,
) -> alloy_rlp::Result<()> {
    if is_digest_item(item) {
        out.write(Node::Digest(digest_item(item)));
        Ok(())
    } else {
        decode_node_zc_into(source, &mut &item[..], out)
    }
}

/// Whether `item` is `0xa0` + 32 bytes: a 32-byte string can only be encoded
/// this way, and `Header::decode` on `0xa0` applies no canonicality condition.
#[inline(always)]
fn is_digest_item(item: &[u8]) -> bool {
    item.len() == DIGEST_RLP_LENGTH && item[0] == DIGEST_ITEM_PREFIX
}

/// The digest of the `0xa0` + 32 bytes item `item`: exactly the
/// [`Node::Digest`] payload [`decode_node_zc_into`] yields for it, without the
/// recursive call and the `memcpy(32)` of `B256::from_slice` — the 32 bytes
/// at `item[1..]` are gathered word-wise ([`le_words_32`]) and land as four
/// aligned `sd`s in the 8-aligned [`Digest`].
#[inline(always)]
fn digest_item(item: &[u8]) -> Digest {
    debug_assert!(is_digest_item(item));
    Digest::from_le_limbs(le_words_32(&item[1..]))
}

/// The 32 bytes at `bytes[..32]` (any alignment) as four little-endian words
/// (word `i` = bytes `8i..8i+8`), gathered from the aligned machine words
/// containing them: 4 `ld` when `bytes` is 8-aligned, else 5 `ld` + shift/or
/// — never a sub-word access, never an unaligned one (Jolt expands every
/// `lbu` into 3 trace rows and traps on misaligned `ld`; `read_unaligned`
/// lowers to byte loads on riscv64imac).
///
/// # Safety of the containing-word reads
/// Every word read holds at least one live byte of `bytes[..32]` (word 0
/// holds byte 0, the last word holds byte 31), so it is mapped (see
/// [`load_word`]). Every load address is a multiple of 8 by construction.
#[inline(always)]
pub fn le_words_32(bytes: &[u8]) -> [u64; 4] {
    assert!(bytes.len() >= 32);
    let src = bytes.as_ptr() as usize;
    let so = src & 7;
    let base = (src & !7) as *const u64;
    unsafe {
        let w0 = u64::from_le(load_word::<0>(base));
        let w1 = u64::from_le(load_word::<1>(base));
        let w2 = u64::from_le(load_word::<2>(base));
        let w3 = u64::from_le(load_word::<3>(base));
        if so == 0 {
            [w0, w1, w2, w3]
        } else {
            let w4 = u64::from_le(load_word::<4>(base));
            let sr = (8 * so) as u32;
            let sl = 64 - sr;
            [
                (w0 >> sr) | (w1 << sl),
                (w1 >> sr) | (w2 << sl),
                (w2 >> sr) | (w3 << sl),
                (w3 >> sr) | (w4 << sl),
            ]
        }
    }
}

/// Loads the 8-aligned word `I` words past `p` with one machine load (the
/// offset is an immediate). Containing-word reads ([`le_words_32`], the arena
/// writer) load whole aligned words around a byte range, up to 7 bytes outside
/// the object, which no Rust memory access may touch; this inline-asm load is
/// opaque to the abstract machine and LLVM. At the machine level a word holding
/// a live byte is mapped: Jolt guest RAM is flat and word-granular (the guest
/// `mem.rs` argument), and natively an 8-aligned word never straddles a page.
///
/// # Safety
/// `p` must be 8-aligned and word `I` past it must hold at least one readable
/// byte.
#[inline(always)]
pub(super) unsafe fn load_word<const I: usize>(p: *const u64) -> u64 {
    let w: u64;
    #[cfg(target_arch = "riscv64")]
    core::arch::asm!("ld {w}, {off}({p})", p = in(reg) p, off = const I * 8, w = lateout(reg) w,
        options(pure, readonly, nostack, preserves_flags));
    #[cfg(target_arch = "x86_64")]
    core::arch::asm!("mov {w}, qword ptr [{p} + {off}]", p = in(reg) p, off = const I * 8, w = lateout(reg) w,
        options(pure, readonly, nostack, preserves_flags));
    #[cfg(target_arch = "aarch64")]
    core::arch::asm!("ldr {w}, [{p}, #{off}]", p = in(reg) p, off = const I * 8, w = lateout(reg) w,
        options(pure, readonly, nostack, preserves_flags));
    w
}

/// [`decode_node_zc_into`] over the whole buffer, mirroring `alloy_rlp::decode_exact`.
///
/// Contract: on `Ok`, `out` holds the decoded node. On `Err`, `out` is either
/// untouched or holds [`Node::Null`] (inherited from [`decode_node_zc_into`],
/// plus the trailing-bytes refusal of a complete decode) — never partially
/// written, so a caller may alias `out` with a live `&mut Node<M>` slot
/// ([`Node::decode_stub_in_place`]).
pub(super) fn decode_node_zc_exact_into<M: Memoization>(
    source: &Bytes,
    out: &mut MaybeUninit<Node<M>>,
) -> alloy_rlp::Result<()> {
    let mut buf = source.as_ref();
    decode_node_zc_into(source, &mut buf, out)?;
    if !buf.is_empty() {
        // SAFETY: `Ok` return above ⇒ `out` is fully initialized. Drop it and
        // leave a resource-free node behind for aliasing callers.
        unsafe { out.assume_init_drop() };
        out.write(Node::Null);
        return Err(alloy_rlp::Error::UnexpectedLength);
    }
    Ok(())
}

#[inline]
fn decode_path(buf: &mut &[u8]) -> alloy_rlp::Result<(Nibbles, bool)> {
    let compact = decode_string(buf)?;
    if compact.is_empty() {
        return Err(alloy_rlp::Error::InputTooShort);
    }
    let (is_leaf, odd_len) = match compact[0] >> 4 {
        0b0000 => (false, false),
        0b0001 => (false, true),
        0b0010 => (true, false),
        0b0011 => (true, true),
        _ => return Err(alloy_rlp::Error::Custom("node is not an extension or leaf")),
    };
    // Strip the HP prefix: for odd length, the first nibble of the key is in the low nibble
    // of the first byte; for even length, skip the first byte entirely.
    let nibbles = if compact.len() <= 32 {
        // Gather the packed path and discard its HP prefix in whole words.
        // The even form discards the entire first byte, including the lax
        // padding nibble; the odd form keeps that nibble as path data.
        packed_key(compact).slice_unchecked(if odd_len { 1 } else { 2 }, compact.len() * 2)
    } else if odd_len {
        let first = compact[0] & 0x0f;
        let mut n = Nibbles::from_nibbles_unchecked([first]);
        n.extend(&Nibbles::unpack(&compact[1..]));
        n
    } else {
        packed_key(&compact[1..])
    };
    Ok((nibbles, is_leaf))
}

#[cfg(test)]
mod tests {
    use super::{
        super::{arena::Scratch, memoize::Cache},
        *,
    };
    use alloc::{vec, vec::Vec};
    use alloy_primitives::keccak256;
    use alloy_rlp::{Decodable, PayloadView};

    #[test]
    fn leaf_fast_path_checks_flags_headers_and_exact_consumption() {
        for length in [1, 2, 31, 32, 33] {
            for first in 0..=255u8 {
                let mut path = vec![0x55; length];
                path[0] = first;
                let path_item = alloy_rlp::encode(path.as_slice());
                for value_len in [0, 1, 55, 56, 64] {
                    let value = vec![0xa5; value_len];
                    let mut payload = path_item.clone();
                    payload.extend(alloy_rlp::encode(value.as_slice()));
                    for extra in [false, true] {
                        let mut data = payload.clone();
                        if extra {
                            data.push(EMPTY_STRING_CODE);
                        }
                        let source = Bytes::from(data);
                        let mut slot = MaybeUninit::new(Node::<Cache>::Null);
                        let accepted = try_leaf_into(&source, &source, &mut slot);
                        assert_eq!(
                            accepted,
                            !extra
                                && matches!(first >> 4, 2 | 3)
                                && !(length == 33 && first >> 4 == 3)
                        );
                        let actual = unsafe { slot.assume_init() };
                        if accepted {
                            let mut encoded = Vec::new();
                            Header {
                                list: true,
                                payload_length: source.len(),
                            }
                            .encode(&mut encoded);
                            encoded.extend_from_slice(&source);
                            let expected =
                                alloy_rlp::decode_exact::<Node<Cache>>(&encoded).unwrap();
                            assert_eq!(actual, expected);
                        } else {
                            assert!(matches!(actual, Node::Null));
                        }
                    }
                }
            }
        }
        for payload in [
            vec![0x81, 0x20, 0x80],
            vec![0x20, 0x81, 0x01],
            vec![0x20, 0xc0],
            vec![0x20, 0xb8, 0x38],
        ] {
            let source = Bytes::from(payload);
            let mut slot = MaybeUninit::new(Node::<Cache>::Null);
            assert!(!try_leaf_into(&source, &source, &mut slot));
            assert!(matches!(unsafe { slot.assume_init() }, Node::Null));
        }
    }

    #[test]
    fn oversized_leaf_keeps_original_rejection() {
        let mut compact = vec![0x55; 33];
        compact[0] = 0x30;
        let mut payload = alloy_rlp::encode(compact.as_slice());
        payload.push(EMPTY_STRING_CODE);
        let mut encoded = Vec::new();
        Header {
            list: true,
            payload_length: payload.len(),
        }
        .encode(&mut encoded);
        encoded.extend_from_slice(&payload);
        let source = Bytes::from(encoded);
        let actual = std::panic::catch_unwind(|| {
            let mut slot = MaybeUninit::<Node<Cache>>::uninit();
            decode_node_zc_exact_into(&source, &mut slot)
        });
        let reference =
            std::panic::catch_unwind(|| alloy_rlp::decode_exact::<Node<Cache>>(&source));
        assert!(actual.is_err());
        assert!(reference.is_err());
    }

    #[test]
    fn plain_branch_recognition_checks_every_child() {
        for mask in 0..=u16::MAX {
            let mut payload = Vec::new();
            for i in 0..16 {
                if mask & (1 << i) == 0 {
                    payload.push(EMPTY_STRING_CODE);
                } else {
                    payload.push(DIGEST_ITEM_PREFIX);
                    payload.extend_from_slice(&[i as u8; 32]);
                }
            }
            payload.push(EMPTY_STRING_CODE);
            assert_eq!(is_plain_branch(&payload), mask.count_ones() >= 2);
            if mask.count_ones() >= 2 {
                let mut offset = 0;
                for i in 0..16 {
                    let len = if mask & (1 << i) == 0 { 1 } else { 33 };
                    let original = payload[offset];
                    payload[offset] = 0xc0;
                    assert!(!is_plain_branch(&payload));
                    payload[offset] = original;
                    offset += len;
                }
                assert!(!is_plain_branch(&payload[..payload.len() - 1]));
                *payload.last_mut().unwrap() = 1;
                assert!(!is_plain_branch(&payload));
            }
        }
    }

    #[test]
    fn plain_branch_rejects_truncated_digest_payloads() {
        let mut payload = Vec::new();
        for _ in 0..16 {
            payload.push(DIGEST_ITEM_PREFIX);
            payload.extend_from_slice(&[0x55; 32]);
        }
        payload.push(EMPTY_STRING_CODE);
        assert!(is_plain_branch(&payload));
        for end in 0..payload.len() {
            assert!(!is_plain_branch(&payload[..end]));
        }
        payload.push(EMPTY_STRING_CODE);
        assert!(!is_plain_branch(&payload));
    }

    #[test]
    fn plain_branch_fill_matches_general_decode() {
        for mask in 0u32..1 << 16 {
            if mask.count_ones() < 2 {
                continue;
            }
            let mut payload = Vec::new();
            for child in 0..16 {
                if mask & (1 << child) == 0 {
                    payload.push(EMPTY_STRING_CODE);
                } else {
                    payload.push(DIGEST_ITEM_PREFIX);
                    payload.extend_from_slice(&[child as u8; 32]);
                }
            }
            payload.push(EMPTY_STRING_CODE);
            let source = Bytes::from(payload);
            let mut actual = Children::<Cache>::default();
            let mut expected = Children::<Cache>::default();
            decode_plain_branch_children(&source, &mut actual);
            decode_branch_children(&source, &source, &mut expected).unwrap();
            assert!(actual == expected, "mask={mask}");
            let mut direct = MaybeUninit::uninit();
            assert!(try_plain_branch_into::<Cache>(
                &source,
                &source,
                &mut direct
            ));
            // A true return guarantees a fully initialized branch.
            let direct = unsafe { direct.assume_init() };
            let Node::Branch(children, _) = direct else {
                panic!("expected branch")
            };
            assert!(children == expected, "fused mask={mask}");
        }
    }

    #[test]
    fn speculative_plain_branch_matches_recognizer_on_malformed_inputs() {
        fn check(p: &[u8]) {
            let source = Bytes::copy_from_slice(p);
            let p = &source[..];
            let mut node = MaybeUninit::new(Node::<Cache>::Null);
            let accepted = try_plain_branch_into(&source, p, &mut node);
            assert_eq!(accepted, is_plain_branch(p));
            // Seeded Null or the fully initialized result may always be dropped.
            let node = unsafe { node.assume_init() };
            if !accepted {
                assert!(matches!(node, Node::Null));
            }
        }
        let mut payload = Vec::new();
        for i in 0..16 {
            payload.push(DIGEST_ITEM_PREFIX);
            payload.extend_from_slice(&[i as u8; 32]);
        }
        payload.push(EMPTY_STRING_CODE);
        for end in 0..=payload.len() {
            check(&payload[..end]);
        }
        for child in 0..16 {
            for prefix in 0..=255u8 {
                payload[child * 33] = prefix;
                check(&payload);
            }
            payload[child * 33] = DIGEST_ITEM_PREFIX;
        }
        for terminal in 0..=255u8 {
            *payload.last_mut().unwrap() = terminal;
            check(&payload);
        }
    }

    #[test]
    fn fused_plain_branches_match_for_every_source_alignment() {
        for alignment in 0..8 {
            for seed in 0..256u16 {
                let mask = if seed == 0 {
                    u16::MAX
                } else {
                    seed.wrapping_mul(257) ^ seed.rotate_left(5) | 3
                };
                let mut payload = Vec::new();
                for i in 0..16 {
                    if mask & (1 << i) == 0 {
                        payload.push(EMPTY_STRING_CODE);
                    } else {
                        payload.push(DIGEST_ITEM_PREFIX);
                        payload.extend_from_slice(&[i as u8; 32]);
                    }
                }
                payload.push(EMPTY_STRING_CODE);
                let mut storage = vec![0xaa; alignment];
                storage.extend_from_slice(&payload);
                let source = Bytes::from(storage).slice(alignment..);
                let mut direct = MaybeUninit::uninit();
                assert!(try_plain_branch_into::<Cache>(
                    &source,
                    &source,
                    &mut direct
                ));
                let direct = unsafe { direct.assume_init() };
                let Node::Branch(actual, _) = direct else {
                    panic!("expected branch")
                };
                let mut expected = Children::<Cache>::default();
                decode_branch_children(&source, &source, &mut expected).unwrap();
                assert!(actual == expected, "alignment={alignment} seed={seed}");
            }
        }
    }

    #[test]
    fn compact_paths_match_explicit_nibbles() {
        for len in 1usize..=33 {
            for flag in 0..4u8 {
                let odd = flag & 1 != 0;
                if len == 33 && odd {
                    continue; // More than 64 path nibbles.
                }
                let mut compact: Vec<u8> = (0..len)
                    .map(|i| (i as u8).wrapping_mul(53).wrapping_add(7))
                    .collect();
                compact[0] = (flag << 4) | 9;
                let mut expected = Vec::new();
                if odd {
                    expected.push(9);
                }
                for &byte in &compact[1..] {
                    expected.push(byte >> 4);
                    expected.push(byte & 15);
                }
                let encoded = alloy_rlp::encode(compact.as_slice());
                for alignment in 0..8 {
                    let mut storage = vec![0u8; alignment];
                    storage.extend_from_slice(&encoded);
                    let mut input = &storage[alignment..];
                    let (actual, leaf) = decode_path(&mut input).unwrap();
                    assert!(input.is_empty());
                    assert_eq!(leaf, flag >= 2);
                    assert_eq!(actual, Nibbles::from_nibbles_unchecked(&expected));
                }
            }
        }
    }

    /// Reference decoder (upstream zeth-mpt's `Decodable` impl, scanning
    /// through `Header::decode_raw` into allocated values): the oracle the
    /// zero-copy decoder is checked against.
    impl<M: Memoization> Decodable for Node<M> {
        fn decode(buf: &mut &[u8]) -> alloy_rlp::Result<Self> {
            match Header::decode_raw(buf)? {
                // if the node is not a list, it must be empty or a digest
                PayloadView::String(payload) => match payload.len() {
                    0 => Ok(Node::Null),
                    32 => Ok(Node::Digest(Digest(B256::from_slice(payload)))),
                    _ => Err(alloy_rlp::Error::UnexpectedLength),
                },
                PayloadView::List(items) => match items.len() {
                    // branch node: 17-item node [ v0 ... v15, value ]
                    17 => {
                        let mut children = Children::default();
                        for (i, child_rlp) in items.iter().enumerate() {
                            if child_rlp != &[EMPTY_STRING_CODE] {
                                if i == 16 {
                                    return Err(alloy_rlp::Error::Custom("branch node with value"));
                                } else {
                                    children
                                        .insert(i as u8, Node::decode(&mut &child_rlp[..])?.into());
                                }
                            }
                        }
                        if children.len() < 2 {
                            return Err(alloy_rlp::Error::Custom(
                                "branch node without two children",
                            ));
                        }

                        Ok(Node::Branch(children, M::default()))
                    }
                    // leaf or extension node: 2-item node [ encodedPath, v ]
                    // they are distinguished by a flag in the first nibble of the encodedPath
                    2 => {
                        let [mut encode_path, mut v] = items.as_slice() else {
                            unreachable!()
                        };
                        let (path, is_leaf) = decode_path(&mut encode_path)?;
                        if is_leaf {
                            Ok(Node::Leaf(path, Bytes::decode(&mut v)?, M::default()))
                        } else {
                            let node = Node::decode(&mut v)?;
                            if !matches!(node, Node::Branch(..) | Node::Digest(..)) {
                                return Err(alloy_rlp::Error::Custom(
                                    "extension node with invalid child",
                                ));
                            }
                            Ok(Node::Extension(path, node.into(), M::default()))
                        }
                    }
                    _ => Err(alloy_rlp::Error::Custom("unexpected list length")),
                },
            }
        }
    }

    fn check_decoder_parity(bytes: Vec<u8>) {
        let source = Bytes::from(bytes);
        let expected = alloy_rlp::decode_exact::<Node<Cache>>(&source);
        let mut slot = MaybeUninit::<Node<Cache>>::uninit();
        let got = decode_node_zc_exact_into(&source, &mut slot);
        match (expected, got) {
            // SAFETY: `Ok(())` ⇒ the decoder wrote a fully initialized `Node` into `slot`.
            (Ok(node), Ok(())) => assert_eq!(unsafe { slot.assume_init() }, node, "{source}"),
            (Err(expected), Err(got)) => assert_eq!(expected, got, "{source}"),
            (expected, got) => panic!("{source}: expected {expected:?}, got {got:?}"),
        }
    }

    fn plain_branch_payload(mask: u16) -> Vec<u8> {
        let mut payload = Vec::new();
        for index in 0..16 {
            if mask & (1 << index) == 0 {
                payload.push(EMPTY_STRING_CODE);
            } else {
                payload.push(DIGEST_ITEM_PREFIX);
                payload.extend((0..32).map(|byte| (index * 17 + byte) as u8));
            }
        }
        payload.push(EMPTY_STRING_CODE);
        payload
    }

    fn encode_list_payload(payload: &[u8]) -> Vec<u8> {
        let mut encoded = Vec::new();
        Header {
            list: true,
            payload_length: payload.len(),
        }
        .encode(&mut encoded);
        encoded.extend_from_slice(payload);
        encoded
    }

    #[test]
    fn single_pass_branch_matches_reference_at_boundary_child_counts() {
        for mask in (0..=u16::MAX).filter(|mask| !(3..15).contains(&mask.count_ones())) {
            check_decoder_parity(encode_list_payload(&plain_branch_payload(mask)));
        }
    }

    #[test]
    fn single_pass_branch_rejects_or_falls_back_like_reference() {
        for mask in [0x0003, 0x8001, 0x5555, 0xffff] {
            let payload = plain_branch_payload(mask);
            for length in 0..payload.len() {
                check_decoder_parity(encode_list_payload(&payload[..length]));
            }
            let mut offset = 0;
            for index in 0..17 {
                for tag in 0..=u8::MAX {
                    let mut changed = payload.clone();
                    changed[offset] = tag;
                    check_decoder_parity(encode_list_payload(&changed));
                }
                offset += if index < 16 && mask & (1 << index) != 0 {
                    33
                } else {
                    1
                };
            }
            // 32 bytes, not one: a payload length other than 17 mod 32 returns at
            // `decode_plain_branch`'s length precheck, before its value check.
            let mut extended = payload.clone();
            extended.extend_from_slice(&[EMPTY_STRING_CODE; 32]);
            check_decoder_parity(encode_list_payload(&extended));
        }
    }

    #[test]
    fn item_len_matches_header_decode() {
        fn via_header(p: &[u8]) -> alloy_rlp::Result<usize> {
            let mut q = p;
            let h = Header::decode(&mut q)?;
            Ok(p.len() - q.len() + h.payload_length)
        }
        let mut cases: Vec<Vec<u8>> = Vec::new();
        for b in 0..=255u8 {
            cases.push(vec![b]);
            let mut item = vec![b];
            item.extend((0..32u8).map(|i| i.wrapping_mul(7)));
            cases.push(item.clone());
            item.truncate(20);
            cases.push(item);
        }
        cases.push(vec![0xa0, 0x00]);
        cases.push(vec![0xb8, 0x38]);
        cases.push(vec![0xb8, 0x37]);
        cases.push(vec![0xb9, 0x00, 0x40]);
        cases.push(vec![0xf8, 0x40]);
        cases.push(vec![0xf9, 0x01, 0x00]);
        let mut long = vec![0xf8, 0x40];
        long.resize(2 + 0x40, 0x80);
        cases.push(long);
        for case in &cases {
            assert_eq!(item_len(case), via_header(case), "{case:02x?}");
        }
    }

    #[test]
    fn zc_decode_matches_decodable_impl() {
        fn digest_item(seed: u8) -> Vec<u8> {
            let mut v = vec![0xa0];
            v.extend((0..32u8).map(|i| i.wrapping_mul(seed).wrapping_add(seed)));
            v
        }
        fn list(items: &[Vec<u8>]) -> Vec<u8> {
            let payload: Vec<u8> = items.concat();
            let mut out = Vec::new();
            Header {
                list: true,
                payload_length: payload.len(),
            }
            .encode(&mut out);
            out.extend_from_slice(&payload);
            out
        }
        fn branch(children: &[(usize, Vec<u8>)], value: Vec<u8>) -> Vec<u8> {
            let mut items = vec![vec![EMPTY_STRING_CODE]; 17];
            for (i, child) in children {
                items[*i] = child.clone();
            }
            items[16] = value;
            list(&items)
        }
        let leaf = list(&[vec![0x83, 0x20, 0x12, 0x34], vec![0x82, 0xab, 0xcd]]);
        let mut long_leaf_value = vec![0xb8, 0x40];
        long_leaf_value.extend(core::iter::repeat_n(0x11u8, 0x40));
        let long_leaf = list(&[vec![0x82, 0x20, 0x12], long_leaf_value]);
        let inline_branch = branch(&[(1, digest_item(3)), (2, digest_item(4))], vec![0x80]);
        let mut path32 = vec![0xa0, 0x20];
        path32.extend(core::iter::repeat_n(0x77u8, 31));
        let cases: Vec<Vec<u8>> = vec![
            vec![0x80],
            digest_item(1),
            vec![0x83, 1, 2, 3],
            vec![0xc0],
            vec![0x05],
            vec![0x81, 0x05],
            vec![0xb8, 0x05],
            vec![0xb9, 0x00, 0x40],
            branch(&[(0, digest_item(1)), (5, digest_item(2))], vec![0x80]),
            branch(&[(0, digest_item(1)), (5, leaf.clone())], vec![0x80]),
            branch(
                &[(0, digest_item(1)), (7, inline_branch.clone())],
                vec![0x80],
            ),
            branch(&[(0, digest_item(1))], vec![0x80]),
            branch(&[(0, digest_item(1)), (5, digest_item(2))], vec![0x01]),
            branch(
                &[(0, digest_item(1)), (5, digest_item(2))],
                vec![0x81, 0x05],
            ),
            branch(
                &[(3, vec![0x82, 0x01, 0x02]), (5, digest_item(2))],
                vec![0x80],
            ),
            branch(&[(3, vec![0x02]), (5, digest_item(2))], vec![0x80]),
            branch(&[(3, vec![0xc0]), (5, digest_item(2))], vec![0x80]),
            branch(&[(3, vec![0x81, 0x05]), (5, digest_item(2))], vec![0x80]),
            branch(
                &[(3, digest_item(2)[..20].to_vec()), (5, digest_item(2))],
                vec![0x80],
            ),
            leaf.clone(),
            long_leaf,
            list(&[path32, digest_item(9)]),
            list(&[vec![0x1f], digest_item(2)]),
            list(&[vec![0x00], digest_item(2)]),
            list(&[vec![0x00], inline_branch.clone()]),
            list(&[vec![0x00], leaf.clone()]),
            list(&[vec![0x00], vec![0x80]]),
            list(&[vec![0x81, 0x40], digest_item(2)]),
            list(&[vec![0x80], digest_item(2)]),
            list(&[vec![0xc1, 0x20], digest_item(2)]),
            list(&[vec![0x82, 0x20, 0x12], vec![0xc2, 0xab, 0xcd]]),
            list(&[vec![0x82, 0x20, 0x12], vec![0x81, 0x05]]),
            list(&[vec![0x82, 0x20, 0x12]]),
            list(&[vec![0x82, 0x20, 0x12], vec![0x80], vec![0x80]]),
            list(&[vec![0xa0, 0x20]]),
            vec![0xf9, 0x00, 0x10, 0x80],
            vec![0xc2, 0x80],
        ];
        for case in &cases {
            for trailing in [0usize, 1] {
                let mut bytes = case.clone();
                bytes.extend(core::iter::repeat_n(0x80u8, trailing));
                let source = Bytes::from(bytes);
                let expected = alloy_rlp::decode_exact::<Node<Cache>>(&source);
                let mut slot = MaybeUninit::<Node<Cache>>::uninit();
                let got = decode_node_zc_exact_into(&source, &mut slot);
                match (expected, got) {
                    (Ok(node), Ok(())) => {
                        assert_eq!(unsafe { slot.assume_init() }, node, "{source}")
                    }
                    (Err(e), Err(g)) => assert_eq!(e, g, "{source}"),
                    (e, g) => panic!("{source}: expected {e:?}, got {g:?}"),
                }
            }
        }
    }

    #[test]
    fn decode_header_matches_alloy() {
        let tails: Vec<Vec<u8>> = vec![
            vec![],
            vec![0x00],
            vec![0x05],
            vec![0x7f],
            vec![0x80],
            vec![0x37],
            vec![0x38],
            vec![0x00, 0x40],
            vec![0x01, 0x00],
            vec![0x01, 0x00, 0x00],
            vec![0xff; 8],
            vec![0x01; 9],
        ];
        for b in 0..=255u8 {
            for tail in &tails {
                for payload in [0usize, 1, 55, 56, 300] {
                    let mut bytes = vec![b];
                    bytes.extend_from_slice(tail);
                    bytes.extend(core::iter::repeat_n(0x11u8, payload));
                    let mut ours = &bytes[..];
                    let mut theirs = &bytes[..];
                    let got = decode_header(&mut ours);
                    let want = Header::decode(&mut theirs);
                    assert_eq!(got, want, "{bytes:02x?}");
                    assert_eq!(ours.len(), theirs.len(), "{bytes:02x?}");
                }
            }
        }
    }

    #[test]
    fn le_words_32_matches_from_le_bytes() {
        let bytes: Vec<u8> = (0..48u8)
            .map(|i| i.wrapping_mul(29).wrapping_add(5))
            .collect();
        for so in 0..8 {
            let got = le_words_32(&bytes[so..]);
            for (i, w) in got.iter().enumerate() {
                let mut chunk = [0u8; 8];
                chunk.copy_from_slice(&bytes[so + 8 * i..so + 8 * i + 8]);
                assert_eq!(*w, u64::from_le_bytes(chunk), "so={so} i={i}");
            }
        }
    }

    #[test]
    fn digest_fast_path_matches_generic_decode() {
        let mut digest = [0u8; 32];
        for (i, b) in digest.iter_mut().enumerate() {
            *b = (i as u8).wrapping_mul(37).wrapping_add(11);
        }
        for so in 0..8 {
            let mut buf = vec![0xeeu8; so];
            buf.push(DIGEST_ITEM_PREFIX);
            buf.extend_from_slice(&digest);
            buf.extend_from_slice(&[0xdd; 9]);
            let source = Bytes::from(buf);
            let item = &source[so..so + DIGEST_RLP_LENGTH];
            assert!(is_digest_item(item));
            let fast = digest_item(item);
            let mut slow = MaybeUninit::<Node<Cache>>::uninit();
            decode_node_zc_into(&source, &mut &item[..], &mut slow).unwrap();
            let slow = unsafe { slow.assume_init() };
            assert_eq!(Node::<Cache>::Digest(fast), slow, "so={so}");
            assert_eq!(fast.0.as_slice(), digest, "so={so}");
        }
    }

    fn xorshift(seed: &mut u64) -> u64 {
        *seed ^= *seed << 13;
        *seed ^= *seed >> 7;
        *seed ^= *seed << 17;
        *seed
    }

    fn random_digest_item(seed: &mut u64) -> Vec<u8> {
        let mut item = vec![DIGEST_ITEM_PREFIX];
        for _ in 0..4 {
            item.extend_from_slice(&xorshift(seed).to_le_bytes());
        }
        item
    }

    /// The seventeen items of a branch whose children selected by `mask` are
    /// random digests.
    fn random_branch_items(mask: u16, seed: &mut u64) -> Vec<Vec<u8>> {
        let mut items = Vec::new();
        for index in 0..16 {
            if mask & (1 << index) == 0 {
                items.push(vec![EMPTY_STRING_CODE]);
            } else {
                items.push(random_digest_item(seed));
            }
        }
        items.push(vec![EMPTY_STRING_CODE]);
        items
    }

    fn branch_encoding(items: &[Vec<u8>]) -> Vec<u8> {
        encode_list_payload(&items.concat())
    }

    /// The branch with these items as the general parser and the mutating
    /// walks represent it: every digest owned by its slot.
    fn owned_branch(items: &[Vec<u8>]) -> Node<Cache> {
        let mut children = Children::<Cache>::default();
        for (index, item) in items[..16].iter().enumerate() {
            if item.len() == DIGEST_RLP_LENGTH {
                let digest = Digest(B256::from_slice(&item[1..]));
                *children.slot_mut(index as u8) = Slot::Digest(digest);
            }
        }
        Node::Branch(children, Cache::default())
    }

    /// Decode `encoded` from a buffer in which it starts `alignment` bytes
    /// into the allocation. The buffer handle is dropped before returning, so
    /// whatever the node still reads from it, the node itself keeps alive.
    fn decode_at(encoded: &[u8], alignment: usize) -> Node<Cache> {
        let mut storage = vec![0xaa; alignment];
        storage.extend_from_slice(encoded);
        let source = Bytes::from(storage).slice(alignment..);
        let mut node = MaybeUninit::<Node<Cache>>::uninit();
        decode_node_zc_exact_into(&source, &mut node).unwrap();
        // SAFETY: `Ok(())` ⇒ the decoder wrote a fully initialized node.
        unsafe { node.assume_init() }
    }

    /// Both encoders of `node` must produce `expected`: the reference one
    /// directly, the arena one through the hash it caches.
    fn assert_encodes_to(node: &mut Node<Cache>, expected: &[u8], what: &str) {
        assert_eq!(node.rlp_encoded().as_slice(), expected, "{what}");
        let mut scratch = Scratch::new();
        node.memoize_arena(&mut scratch);
        assert_eq!(node.rlp_encoded().as_slice(), expected, "{what}");
        assert_eq!(node.hash(), keccak256(expected), "{what}");
    }

    #[test]
    fn origin_backed_branches_reencode_to_their_source() {
        let mut seed = 0x6c1f_93d2_a47b_e805u64;
        let mut masks = vec![0xffffu16, 0x0003, 0x8001, 0xc000, 0x00ff, 0x007f, 0x5555];
        for _ in 0..64 {
            masks.push(xorshift(&mut seed) as u16 | 0x0101);
        }
        for mask in masks {
            let items = random_branch_items(mask, &mut seed);
            let encoded = branch_encoding(&items);
            for alignment in 0..8 {
                let what = alloc::format!("mask={mask:#06x} alignment={alignment}");
                let mut node = decode_at(&encoded, alignment);
                let Node::Branch(children, _) = &node else {
                    panic!("expected a branch: {what}")
                };
                for (index, slot) in children.iter().enumerate() {
                    let occupied = mask & (1 << index) != 0;
                    assert_eq!(matches!(slot, Slot::Origin(_)), occupied, "{what}");
                    assert_eq!(slot.is_empty(), !occupied, "{what}");
                    let digest = occupied.then(|| B256::from_slice(&items[index][1..]));
                    assert_eq!(slot.stub().copied(), digest, "{what}");
                }
                let mut twin = owned_branch(&items);
                assert!(node == twin, "{what}");
                assert!(twin == node, "{what}");
                let copy = node.clone();
                assert_encodes_to(&mut node, &encoded, &what);
                assert_encodes_to(&mut twin, &encoded, &what);
                assert_eq!(node.hash(), twin.hash(), "{what}");
                // A clone carries its own handle to the origin.
                drop(node);
                let mut copy = copy;
                assert_encodes_to(&mut copy, &encoded, &what);
            }
        }
    }

    /// A replacement child of the given kind and the item it must encode to.
    fn replacement(kind: usize, seed: &mut u64) -> (Slot<Cache>, Vec<u8>) {
        match kind {
            0 => (Slot::Empty, vec![EMPTY_STRING_CODE]),
            1 => {
                let item = random_digest_item(seed);
                (Slot::Digest(Digest(B256::from_slice(&item[1..]))), item)
            }
            _ => {
                // Kind 2 is a leaf short enough to be embedded in its parent,
                // kind 3 one that is referenced by hash.
                let value = vec![0x5a; if kind == 2 { 2 } else { 40 }];
                let leaf = Node::Leaf(
                    Nibbles::from_nibbles_unchecked([(xorshift(seed) & 15) as u8, 7]),
                    Bytes::from(value),
                    Cache::default(),
                );
                let rlp = leaf.rlp_encoded();
                assert_eq!(rlp.len() < 32, kind == 2);
                let item = if rlp.len() < 32 {
                    rlp
                } else {
                    let mut item = vec![DIGEST_ITEM_PREFIX];
                    item.extend_from_slice(keccak256(&rlp).as_slice());
                    item
                };
                (Slot::Node(Box::new(leaf)), item)
            }
        }
    }

    #[test]
    fn origin_backed_branches_reencode_after_child_changes() {
        let mut seed = 0x1b87_3e5d_c2a9_604fu64;
        // 0x00ff and 0x007f sit on either side of the two-byte and three-byte
        // list header, 0x0003 next to the one-byte one: a removed or added
        // child moves every later item to another alignment.
        for mask in [0xffffu16, 0x00ff, 0x007f, 0x0003, 0x8001, 0xa5a5] {
            let items = random_branch_items(mask, &mut seed);
            let encoded = branch_encoding(&items);
            for alignment in 0..8 {
                for index in 0..16usize {
                    for kind in 0..4 {
                        let what = alloc::format!(
                            "mask={mask:#06x} alignment={alignment} index={index} kind={kind}"
                        );
                        let mut node = decode_at(&encoded, alignment);
                        let (slot, item) = replacement(kind, &mut seed);
                        let Node::Branch(children, _) = &mut node else {
                            panic!("expected a branch: {what}")
                        };
                        *children.slot_mut(index as u8) = slot;
                        let mut expected = items.clone();
                        expected[index] = item;
                        assert_encodes_to(&mut node, &branch_encoding(&expected), &what);
                    }
                }
            }
        }
    }

    #[test]
    fn origin_stubs_leave_their_branch_by_value() {
        let mut seed = 0x52d0_7c19_e3ab_46f8u64;
        let items = random_branch_items(0x0810, &mut seed);
        let encoded = branch_encoding(&items);
        let digest = |index: usize| Digest(B256::from_slice(&items[index][1..]));
        for alignment in 0..8 {
            let Node::Branch(mut children, _) = decode_at(&encoded, alignment) else {
                panic!("expected a branch")
            };
            assert!(children.take_single_child().is_none());
            *children.slot_mut(4) = Slot::Empty;
            let (index, child) = children.take_single_child().unwrap();
            drop(children);
            assert_eq!(index, 11);
            assert_eq!(*child, Node::Digest(digest(11)));

            let Node::Branch(children, _) = decode_at(&encoded, alignment) else {
                panic!("expected a branch")
            };
            let slots: Vec<Slot<Cache>> = children.into_iter().collect();
            for (index, slot) in slots.iter().enumerate() {
                match index {
                    4 | 11 => assert!(*slot == Slot::Digest(digest(index))),
                    _ => assert!(slot.is_empty()),
                }
                assert!(!matches!(slot, Slot::Origin(_)));
            }
        }
    }

    #[test]
    fn origin_backed_decode_keeps_fallbacks_and_rejections() {
        let mut seed = 0x0f4e_a2c7_95d1_3b68u64;
        // The canonical embedded leaf of `zc_decode_matches_decodable_impl`.
        let embedded = encode_list_payload(&[0x83, 0x20, 0x12, 0x34, 0x82, 0xab, 0xcd]);
        for mask in [0x0003u16, 0x8001, 0x00ff, 0x5555, 0xffff] {
            let items = random_branch_items(mask, &mut seed);
            // An occupied value slot is refused, whatever it holds.
            for value in [vec![0x01], vec![0x81, 0x05], random_digest_item(&mut seed)] {
                let mut changed = items.clone();
                changed[16] = value;
                check_decoder_parity(branch_encoding(&changed));
            }
            // A child that is not an empty string or a digest sends the node
            // to the general parser, which accepts or refuses it as before.
            let truncated = random_digest_item(&mut seed)[..20].to_vec();
            for index in 0..16 {
                for child in [
                    embedded.clone(),
                    vec![0x82, 0x01, 0x02],
                    vec![0x02],
                    vec![0xc0],
                    vec![0x81, 0x05],
                    truncated.clone(),
                ] {
                    let mut changed = items.clone();
                    changed[index] = child;
                    check_decoder_parity(branch_encoding(&changed));
                }
            }
            // An accepted mixed branch (owned digests beside an embedded
            // child) still re-encodes to its source.
            let mut mixed = items.clone();
            mixed[0] = embedded.clone();
            let encoded = branch_encoding(&mixed);
            for alignment in 0..8 {
                let what = alloc::format!("mixed mask={mask:#06x} alignment={alignment}");
                let mut node = decode_at(&encoded, alignment);
                assert_encodes_to(&mut node, &encoded, &what);
            }
            // Trailing bytes after a plain branch are refused; the branch
            // that was already built is dropped together with its origin.
            let mut trailing = branch_encoding(&items);
            trailing.push(EMPTY_STRING_CODE);
            check_decoder_parity(trailing);
        }
    }

    #[test]
    #[should_panic(expected = "MPT: branch payload outside its source")]
    fn plain_branch_payload_outside_its_source_is_refused() {
        let mut seed = 0x77aa_19c4_0b3e_d256u64;
        let payload = random_branch_items(0x0003, &mut seed).concat();
        let unrelated = Bytes::from(vec![0u8; payload.len()]);
        let mut node = MaybeUninit::<Node<Cache>>::uninit();
        let _ = try_plain_branch_into(&unrelated, &payload, &mut node);
    }

    #[test]
    fn origin_stubs_survive_updates_of_a_sparse_trie() {
        use super::super::CachedTrie;
        use alloc::collections::BTreeMap;
        use alloy_primitives::U256;
        use alloy_trie::HashBuilder;

        const N: usize = 512;
        let mut leaves: BTreeMap<B256, Vec<u8>> = (0..N)
            .map(|i| {
                let key = U256::from(i);
                (keccak256(B256::from(key)), alloy_rlp::encode(key))
            })
            .collect();

        // Proofs for every other leaf: the rest of the trie stays behind
        // digest stubs, most of them in plain branches.
        let proof_keys = leaves.keys().step_by(2).map(Nibbles::unpack).collect();
        let mut hb = HashBuilder::default().with_proof_retainer(proof_keys);
        for (key, value) in &leaves {
            hb.add_leaf(Nibbles::unpack(key), value);
        }
        let root = hb.root();
        let mut trie = CachedTrie::from_rlp(
            hb.take_proof_nodes()
                .into_nodes_sorted()
                .into_iter()
                .map(|node| node.1),
        )
        .unwrap();
        assert!(trie.size() < N);
        assert_eq!(trie.hash(), root);

        // Rewrite every second proven leaf: each dirty branch on the way is
        // encoded again beside its untouched stubs.
        let touched: Vec<B256> = leaves.keys().step_by(4).copied().collect();
        for (n, key) in touched.iter().enumerate() {
            let value = alloy_rlp::encode(U256::from(n + 1_000_000));
            trie.insert(key, value.clone());
            leaves.insert(*key, value);
        }
        let mut hb = HashBuilder::default();
        for (key, value) in &leaves {
            hb.add_leaf(Nibbles::unpack(key), value);
        }
        assert_eq!(trie.hash(), hb.root());
    }
}
