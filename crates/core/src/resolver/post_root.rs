//! Single-pass sorted-update MPT post-state root builder.
//!
//! Computes the post-state root directly over the immutable authenticated
//! witness slices and a sorted slice of updates without building or mutating
//! heap `Node` graphs. Modified branches copy contiguous untouched byte spans
//! straight from the 8-aligned witness entry into an 8-aligned scratch buffer
//! (or patch the changed 32-byte digest in place when length is unchanged),
//! keeping `native_keccak256` on its zero-copy aligned absorb path.

use super::{
    b256_from_le_words, keccak256_words, plain_branch_child_off, plain_branch_payload_off,
    plain_branch_present_mask, ResolverState, KIND_LEAF, KIND_PLAIN_BRANCH, KIND_SHIFT, KIND_SLOW,
    SLOW_INLINE_BRANCH_BIT,
};
use crate::container::popcnt16;
use crate::walk::{
    self, InlineChild, InlineNode, DIGEST_ITEM_LENGTH, DIGEST_ITEM_PREFIX, TAG_EMPTY,
    TAG_INLINE_FLAG, TAG_SLOT_BASE, TAG_UNVERIFIED_DIGEST,
};
use alloc::vec::Vec;
use alloy_primitives::{Bytes, B256};
use alloy_rlp::EMPTY_STRING_CODE;
use alloy_trie::{Nibbles, EMPTY_ROOT_HASH};
use core::{cmp::Ordering, mem::MaybeUninit};
use zeth_mpt::le_words_32;

const MAX_NODE_ENCODING: usize = 1024;

#[derive(Clone, Copy)]
pub(crate) struct Update {
    pub(crate) key: B256,
    /// `None` deletes `key`; `Some((start, end))` inserts or replaces with `&value_buf[start..end]`.
    pub(crate) value: Option<(u32, u32)>,
}

/// 8-aligned scratch buffer for RLP node assembly. Every encoded node starts
/// at offset 0 so `native_keccak256` takes its zero-copy aligned absorb path.
#[repr(C, align(8))]
pub(crate) struct AlignedBuf {
    bytes: [u8; MAX_NODE_ENCODING],
}

impl AlignedBuf {
    pub(crate) fn new() -> Self {
        Self {
            bytes: [0u8; MAX_NODE_ENCODING],
        }
    }
}

#[derive(Clone, Copy)]
enum EncodedRef<'a> {
    Empty,
    Digest([u64; 4]),
    Inline { buf: [u8; 32], len: u8 },
    Raw(&'a [u8]),
}

impl EncodedRef<'_> {
    #[inline(always)]
    fn encoded_len(&self) -> usize {
        match self {
            Self::Empty => 1,
            Self::Digest(_) => DIGEST_ITEM_LENGTH,
            Self::Inline { len, .. } => *len as usize,
            Self::Raw(bytes) => bytes.len(),
        }
    }

    #[inline]
    fn into_root_hash(self, scratch: &mut AlignedBuf) -> B256 {
        match self {
            Self::Empty => EMPTY_ROOT_HASH,
            Self::Digest(w) => b256_from_le_words(w),
            Self::Inline { buf, len } => {
                let n = len as usize;
                scratch.bytes[..n].copy_from_slice(&buf[..n]);
                b256_from_le_words(keccak256_words(&scratch.bytes[..n]))
            }
            Self::Raw(bytes) => {
                if bytes.len() == DIGEST_ITEM_LENGTH && bytes[0] == DIGEST_ITEM_PREFIX {
                    B256::from_slice(&bytes[1..])
                } else {
                    scratch.bytes[..bytes.len()].copy_from_slice(bytes);
                    b256_from_le_words(keccak256_words(&scratch.bytes[..bytes.len()]))
                }
            }
        }
    }
}

enum BuiltNode<'a> {
    Empty,
    RawLeaf {
        compact_path: &'a [u8],
        value: &'a [u8],
    },
    Leaf {
        path: Nibbles,
        value: &'a [u8],
    },
    Extension {
        path: Nibbles,
        child: EncodedRef<'a>,
    },
    Branch(EncodedRef<'a>),
}

#[inline(always)]
fn write_list_header(dst: &mut [u8], payload_len: usize) -> usize {
    if payload_len < 56 {
        dst[0] = 0xc0 + payload_len as u8;
        1
    } else if payload_len < 256 {
        dst[0] = 0xf8;
        dst[1] = payload_len as u8;
        2
    } else {
        dst[0] = 0xf9;
        dst[1] = (payload_len >> 8) as u8;
        dst[2] = payload_len as u8;
        3
    }
}

#[inline(always)]
fn rlp_str_item_len(bytes: &[u8]) -> usize {
    let len = bytes.len();
    if len == 1 && bytes[0] < 0x80 {
        1
    } else if len < 56 {
        1 + len
    } else if len < 256 {
        2 + len
    } else {
        3 + len
    }
}

#[inline(always)]
fn write_rlp_string(dst: &mut [u8], bytes: &[u8]) -> usize {
    let len = bytes.len();
    if len == 1 && bytes[0] < 0x80 {
        dst[0] = bytes[0];
        1
    } else if len < 56 {
        dst[0] = EMPTY_STRING_CODE + len as u8;
        dst[1..=len].copy_from_slice(bytes);
        1 + len
    } else if len < 256 {
        dst[0] = 0xb8;
        dst[1] = len as u8;
        dst[2..2 + len].copy_from_slice(bytes);
        2 + len
    } else {
        dst[0] = 0xb9;
        dst[1] = (len >> 8) as u8;
        dst[2] = len as u8;
        dst[3..3 + len].copy_from_slice(bytes);
        3 + len
    }
}

#[inline(always)]
fn hp_item_len(nibble_len: usize) -> usize {
    let encoded_len = nibble_len / 2 + 1;
    if encoded_len == 1 {
        1
    } else {
        1 + encoded_len
    }
}

#[inline]
fn write_hp_path(dst: &mut [u8], path: &Nibbles, is_leaf: bool) -> usize {
    let n = path.len();
    let odd = (n & 1) == 1;
    let encoded_len = n / 2 + 1;
    let flag = (u8::from(is_leaf) << 5) | (u8::from(odd) << 4);
    let mut pos = 0usize;
    if encoded_len > 1 {
        dst[0] = EMPTY_STRING_CODE + encoded_len as u8;
        pos = 1;
    }
    let mut i = 0usize;
    if odd {
        dst[pos] = flag | path.get_unchecked(0);
        i = 1;
    } else {
        dst[pos] = flag;
    }
    pos += 1;
    while i < n {
        dst[pos] = (path.get_unchecked(i) << 4) | path.get_unchecked(i + 1);
        pos += 1;
        i += 2;
    }
    pos
}

#[inline(always)]
fn write_digest_words_raw(dst: &mut [u8], words: [u64; 4]) {
    let raw = b256_from_le_words(words);
    dst[..32].copy_from_slice(raw.as_slice());
}

#[inline(always)]
fn write_encoded_ref(dst: &mut [u8], r: EncodedRef<'_>) -> usize {
    match r {
        EncodedRef::Empty => {
            dst[0] = EMPTY_STRING_CODE;
            1
        }
        EncodedRef::Digest(w) => {
            dst[0] = DIGEST_ITEM_PREFIX;
            write_digest_words_raw(&mut dst[1..33], w);
            DIGEST_ITEM_LENGTH
        }
        EncodedRef::Inline { buf, len } => {
            let n = len as usize;
            dst[..n].copy_from_slice(&buf[..n]);
            n
        }
        EncodedRef::Raw(bytes) => {
            dst[..bytes.len()].copy_from_slice(bytes);
            bytes.len()
        }
    }
}

#[inline(always)]
fn finish_buf_ref<'a>(bytes: &[u8]) -> EncodedRef<'a> {
    if bytes.len() < 32 {
        let mut buf = [0u8; 32];
        buf[..bytes.len()].copy_from_slice(bytes);
        EncodedRef::Inline {
            buf,
            len: bytes.len() as u8,
        }
    } else {
        EncodedRef::Digest(keccak256_words(bytes))
    }
}

#[inline]
fn encode_built<'a>(node: BuiltNode<'a>, scratch: &mut AlignedBuf) -> EncodedRef<'a> {
    match node {
        BuiltNode::Empty => unreachable!("encode_built called on Empty"),
        BuiltNode::Branch(r) => r,
        BuiltNode::RawLeaf {
            compact_path,
            value,
        } => {
            let payload_len = rlp_str_item_len(compact_path) + rlp_str_item_len(value);
            let mut pos = write_list_header(&mut scratch.bytes, payload_len);
            pos += write_rlp_string(&mut scratch.bytes[pos..], compact_path);
            pos += write_rlp_string(&mut scratch.bytes[pos..], value);
            finish_buf_ref(&scratch.bytes[..pos])
        }
        BuiltNode::Leaf { path, value } => {
            let payload_len = hp_item_len(path.len()) + rlp_str_item_len(value);
            let mut pos = write_list_header(&mut scratch.bytes, payload_len);
            pos += write_hp_path(&mut scratch.bytes[pos..], &path, true);
            pos += write_rlp_string(&mut scratch.bytes[pos..], value);
            finish_buf_ref(&scratch.bytes[..pos])
        }
        BuiltNode::Extension { path, child } => {
            let payload_len = hp_item_len(path.len()) + child.encoded_len();
            let mut pos = write_list_header(&mut scratch.bytes, payload_len);
            pos += write_hp_path(&mut scratch.bytes[pos..], &path, false);
            pos += write_encoded_ref(&mut scratch.bytes[pos..], child);
            finish_buf_ref(&scratch.bytes[..pos])
        }
    }
}

#[inline]
fn prepend_nibble(nib: u8, tail: &Nibbles) -> Nibbles {
    let mut out = Nibbles::from_nibbles_unchecked([nib]);
    out.extend(tail);
    out
}

#[inline]
fn prepend_nibbles(prefix: &Nibbles, tail: &Nibbles) -> Nibbles {
    let mut out = *prefix;
    out.extend(tail);
    out
}

#[inline]
fn wrap_prefix(prefix: Nibbles, node: BuiltNode<'_>) -> alloy_rlp::Result<BuiltNode<'_>> {
    if prefix.is_empty() {
        return Ok(node);
    }
    match node {
        BuiltNode::Empty => Ok(BuiltNode::Empty),
        BuiltNode::RawLeaf {
            compact_path,
            value,
        } => {
            let path = walk::decode_compact_path(compact_path);
            if prefix.len() + path.len() > 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Leaf {
                path: prepend_nibbles(&prefix, &path),
                value,
            })
        }
        BuiltNode::Leaf { path, value } => {
            if prefix.len() + path.len() > 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Leaf {
                path: prepend_nibbles(&prefix, &path),
                value,
            })
        }
        BuiltNode::Extension { path, child } => {
            if prefix.len() + path.len() >= 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Extension {
                path: prepend_nibbles(&prefix, &path),
                child,
            })
        }
        BuiltNode::Branch(r) => {
            if prefix.len() >= 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Extension {
                path: prefix,
                child: r,
            })
        }
    }
}

#[inline]
fn collapse_single_child(nib: u8, child: BuiltNode<'_>) -> alloy_rlp::Result<BuiltNode<'_>> {
    match child {
        BuiltNode::Empty => Ok(BuiltNode::Empty),
        BuiltNode::RawLeaf {
            compact_path,
            value,
        } => {
            let path = walk::decode_compact_path(compact_path);
            if path.len() >= 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Leaf {
                path: prepend_nibble(nib, &path),
                value,
            })
        }
        BuiltNode::Leaf { path, value } => {
            if path.len() >= 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Leaf {
                path: prepend_nibble(nib, &path),
                value,
            })
        }
        BuiltNode::Extension { path, child } => {
            if path.len() >= 63 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Extension {
                path: prepend_nibble(nib, &path),
                child,
            })
        }
        BuiltNode::Branch(r) => Ok(BuiltNode::Extension {
            path: Nibbles::from_nibbles_unchecked([nib]),
            child: r,
        }),
    }
}

#[inline]
fn key_lcp_from(a: &B256, b: &B256, depth: usize) -> usize {
    let mut d = depth;
    if d & 1 != 0 {
        if (a[d >> 1] & 0x0f) != (b[d >> 1] & 0x0f) {
            return 0;
        }
        d += 1;
    }
    let mut byte_idx = d >> 1;
    while byte_idx < 32 && a[byte_idx] == b[byte_idx] {
        byte_idx += 1;
    }
    let mut matched = byte_idx * 2;
    if byte_idx < 32 && (a[byte_idx] >> 4) == (b[byte_idx] >> 4) {
        matched += 1;
    }
    matched - depth
}

#[inline]
fn cmp_key_with_nibbles(key: &B256, depth: usize, path: &Nibbles) -> Ordering {
    for i in 0..path.len() {
        let k = walk::key_nibble(key, depth + i);
        let p = path.get_unchecked(i);
        if k != p {
            return k.cmp(&p);
        }
    }
    Ordering::Equal
}

#[inline]
fn key_nibbles_lcp(key: &B256, depth: usize, path: &Nibbles) -> usize {
    for i in 0..path.len() {
        if walk::key_nibble(key, depth + i) != path.get_unchecked(i) {
            return i;
        }
    }
    path.len()
}

fn reconstruct_key(prefix_key: &B256, depth: usize, tail: &Nibbles) -> B256 {
    assert_eq!(depth + tail.len(), 64, "MPT: leaf path length mismatch");
    let mut out = [0u8; 32];
    let full_bytes = depth / 2;
    out[..full_bytes].copy_from_slice(&prefix_key[..full_bytes]);
    if depth & 1 != 0 {
        out[full_bytes] = (prefix_key[full_bytes] & 0xf0) | tail.get_unchecked(0);
        for (i, byte) in out.iter_mut().enumerate().skip(full_bytes + 1) {
            let t = 2 * (i - full_bytes) - 1;
            *byte = (tail.get_unchecked(t) << 4) | tail.get_unchecked(t + 1);
        }
    } else {
        for (i, byte) in out.iter_mut().enumerate().skip(full_bytes) {
            let t = 2 * (i - full_bytes);
            *byte = (tail.get_unchecked(t) << 4) | tail.get_unchecked(t + 1);
        }
    }
    B256::new(out)
}

/// Compute the post-state root for a trie rooted at `root_slot` (`None` = empty
/// trie) after applying `updates` (strictly sorted by `key`).
pub(crate) fn compute_post_root(
    witness: &[Bytes],
    state: &mut ResolverState,
    root_slot: Option<usize>,
    updates: &[Update],
    value_buf: &[u8],
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<B256> {
    if updates.is_empty() {
        return Ok(match root_slot {
            None => EMPTY_ROOT_HASH,
            Some(slot) => b256_from_le_words(state.verified_digest(slot)),
        });
    }
    let built = match root_slot {
        None => build_from_updates(updates, 0, value_buf, scratch),
        Some(slot) => apply_to_witness_slot(witness, state, slot, updates, 0, value_buf, scratch)?,
    };
    Ok(match built {
        BuiltNode::Empty => EMPTY_ROOT_HASH,
        node => encode_built(node, scratch).into_root_hash(scratch),
    })
}

/// Build a fresh subtree from `updates` (ignoring `None` deletes) with no
/// pre-state nodes.
#[inline(never)]
fn build_from_updates<'a>(
    updates: &[Update],
    depth: usize,
    value_buf: &'a [u8],
    scratch: &mut AlignedBuf,
) -> BuiltNode<'a> {
    let Some(first) = updates.iter().position(|u| u.value.is_some()) else {
        return BuiltNode::Empty;
    };
    let last = updates
        .iter()
        .rposition(|u| u.value.is_some())
        .unwrap_or(first);
    if first == last {
        let Some((s, e)) = updates[first].value else {
            return BuiltNode::Empty;
        };
        return BuiltNode::Leaf {
            path: walk::nibbles_from_key(&updates[first].key, depth),
            value: &value_buf[s as usize..e as usize],
        };
    }
    let live = &updates[first..=last];
    let lcp = key_lcp_from(&live[0].key, &live[live.len() - 1].key, depth);
    let branch_depth = depth + lcp;
    let mut slots: [MaybeUninit<EncodedRef<'a>>; 16] = [const { MaybeUninit::uninit() }; 16];
    let mut present_mask = 0u16;
    let mut payload_len = 17usize;
    let mut i = 0usize;
    while i < live.len() {
        let nib = walk::key_nibble(&live[i].key, branch_depth) as usize;
        let start = i;
        i += 1;
        while i < live.len() && walk::key_nibble(&live[i].key, branch_depth) as usize == nib {
            i += 1;
        }
        let child = build_from_updates(&live[start..i], branch_depth + 1, value_buf, scratch);
        if !matches!(child, BuiltNode::Empty) {
            let r = encode_built(child, scratch);
            payload_len += r.encoded_len() - 1;
            slots[nib].write(r);
            present_mask |= 1u16 << nib;
        }
    }
    let mut pos = write_list_header(&mut scratch.bytes, payload_len);
    for (nib, slot) in slots.iter().enumerate() {
        if (present_mask & (1u16 << nib)) != 0 {
            // SAFETY: bit `nib` in `present_mask` guarantees `slots[nib]` was written above.
            let r = unsafe { slot.assume_init() };
            pos += write_encoded_ref(&mut scratch.bytes[pos..], r);
        } else {
            scratch.bytes[pos] = EMPTY_STRING_CODE;
            pos += 1;
        }
    }
    scratch.bytes[pos] = EMPTY_STRING_CODE;
    pos += 1;
    let branch_ref = finish_buf_ref(&scratch.bytes[..pos]);
    if lcp == 0 {
        BuiltNode::Branch(branch_ref)
    } else {
        let ext_path = walk::nibbles_from_b256_slice(live[0].key.as_slice())
            .slice_unchecked(depth, branch_depth);
        BuiltNode::Extension {
            path: ext_path,
            child: branch_ref,
        }
    }
}

fn build_from_entries<'a>(
    entries: &[(B256, &'a [u8])],
    depth: usize,
    scratch: &mut AlignedBuf,
) -> BuiltNode<'a> {
    match entries {
        [] => BuiltNode::Empty,
        [(k, v)] => BuiltNode::Leaf {
            path: walk::nibbles_from_key(k, depth),
            value: v,
        },
        _ => {
            let lcp = key_lcp_from(&entries[0].0, &entries[entries.len() - 1].0, depth);
            let branch_depth = depth + lcp;
            let mut slots: [MaybeUninit<EncodedRef<'a>>; 16] =
                [const { MaybeUninit::uninit() }; 16];
            let mut present_mask = 0u16;
            let mut payload_len = 17usize;
            let mut i = 0usize;
            while i < entries.len() {
                let nib = walk::key_nibble(&entries[i].0, branch_depth) as usize;
                let start = i;
                i += 1;
                while i < entries.len()
                    && walk::key_nibble(&entries[i].0, branch_depth) as usize == nib
                {
                    i += 1;
                }
                let child = build_from_entries(&entries[start..i], branch_depth + 1, scratch);
                let r = encode_built(child, scratch);
                payload_len += r.encoded_len() - 1;
                slots[nib].write(r);
                present_mask |= 1u16 << nib;
            }
            let mut pos = write_list_header(&mut scratch.bytes, payload_len);
            for (nib, slot) in slots.iter().enumerate() {
                if (present_mask & (1u16 << nib)) != 0 {
                    // SAFETY: bit `nib` in `present_mask` guarantees `slots[nib]` was written above.
                    let r = unsafe { slot.assume_init() };
                    pos += write_encoded_ref(&mut scratch.bytes[pos..], r);
                } else {
                    scratch.bytes[pos] = EMPTY_STRING_CODE;
                    pos += 1;
                }
            }
            scratch.bytes[pos] = EMPTY_STRING_CODE;
            pos += 1;
            let branch_ref = finish_buf_ref(&scratch.bytes[..pos]);
            if lcp == 0 {
                BuiltNode::Branch(branch_ref)
            } else {
                let ext_path = walk::nibbles_from_b256_slice(entries[0].0.as_slice())
                    .slice_unchecked(depth, branch_depth);
                BuiltNode::Extension {
                    path: ext_path,
                    child: branch_ref,
                }
            }
        }
    }
}

#[inline]
fn apply_to_leaf<'a>(
    compact_path: &'a [u8],
    old_val: &'a [u8],
    updates: &[Update],
    depth: usize,
    value_buf: &'a [u8],
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<BuiltNode<'a>> {
    if depth + walk::compact_path_nibble_len(compact_path) != 64 {
        return Err(alloy_rlp::Error::UnexpectedLength);
    }
    if updates.len() == 1 {
        let u = updates[0];
        if walk::match_path(compact_path, &u.key, depth, true).is_some() {
            return Ok(match u.value {
                Some((s, e)) => BuiltNode::RawLeaf {
                    compact_path,
                    value: &value_buf[s as usize..e as usize],
                },
                None => BuiltNode::Empty,
            });
        }
        let Some((s, e)) = u.value else {
            return Ok(BuiltNode::RawLeaf {
                compact_path,
                value: old_val,
            });
        };
        return Ok(apply_leaf_split_single(
            compact_path,
            old_val,
            &u.key,
            &value_buf[s as usize..e as usize],
            depth,
            scratch,
        ));
    }
    Ok(apply_leaf_multi(
        compact_path,
        old_val,
        updates,
        depth,
        value_buf,
        scratch,
    ))
}

#[cold]
#[inline(never)]
fn apply_leaf_split_single<'a>(
    compact_path: &[u8],
    old_val: &'a [u8],
    new_key: &B256,
    new_val: &'a [u8],
    depth: usize,
    scratch: &mut AlignedBuf,
) -> BuiltNode<'a> {
    let old_path = walk::decode_compact_path(compact_path);
    let new_path = walk::nibbles_from_key(new_key, depth);
    let lcp = old_path.common_prefix_length(&new_path);
    let old_nib = old_path.get_unchecked(lcp) as usize;
    let new_nib = new_path.get_unchecked(lcp) as usize;
    let old_ref = encode_built(
        BuiltNode::Leaf {
            path: old_path.slice_unchecked(lcp + 1, old_path.len()),
            value: old_val,
        },
        scratch,
    );
    let new_ref = encode_built(
        BuiltNode::Leaf {
            path: new_path.slice_unchecked(lcp + 1, new_path.len()),
            value: new_val,
        },
        scratch,
    );
    let payload_len = 15 + old_ref.encoded_len() + new_ref.encoded_len();
    let mut pos = write_list_header(&mut scratch.bytes, payload_len);
    for nib in 0..16 {
        if nib == old_nib {
            pos += write_encoded_ref(&mut scratch.bytes[pos..], old_ref);
        } else if nib == new_nib {
            pos += write_encoded_ref(&mut scratch.bytes[pos..], new_ref);
        } else {
            scratch.bytes[pos] = EMPTY_STRING_CODE;
            pos += 1;
        }
    }
    scratch.bytes[pos] = EMPTY_STRING_CODE;
    pos += 1;
    let branch_ref = finish_buf_ref(&scratch.bytes[..pos]);
    if lcp == 0 {
        BuiltNode::Branch(branch_ref)
    } else {
        BuiltNode::Extension {
            path: old_path.slice_unchecked(0, lcp),
            child: branch_ref,
        }
    }
}

#[cold]
#[inline(never)]
fn apply_leaf_multi<'a>(
    compact_path: &[u8],
    old_val: &'a [u8],
    updates: &[Update],
    depth: usize,
    value_buf: &'a [u8],
    scratch: &mut AlignedBuf,
) -> BuiltNode<'a> {
    let old_path = walk::decode_compact_path(compact_path);
    let old_key = reconstruct_key(&updates[0].key, depth, &old_path);
    let mut live: Vec<(B256, &'a [u8])> = Vec::with_capacity(updates.len() + 1);
    let mut old_handled = false;
    for u in updates {
        if !old_handled && old_key < u.key {
            live.push((old_key, old_val));
            old_handled = true;
        }
        if !old_handled && old_key == u.key {
            old_handled = true;
        }
        if let Some((s, e)) = u.value {
            live.push((u.key, &value_buf[s as usize..e as usize]));
        }
    }
    if !old_handled {
        live.push((old_key, old_val));
    }
    build_from_entries(&live, depth, scratch)
}

#[inline]
fn patch_branch_single<'a>(
    entry: &[u8],
    payload_off: usize,
    old_off: usize,
    old_len: usize,
    new_ref: EncodedRef<'a>,
    scratch: &mut AlignedBuf,
) -> BuiltNode<'a> {
    let new_len = new_ref.encoded_len();
    let new_payload_len = (entry.len() - payload_off) - old_len + new_len;
    let mut pos = write_list_header(&mut scratch.bytes, new_payload_len);
    let head = &entry[payload_off..old_off];
    scratch.bytes[pos..pos + head.len()].copy_from_slice(head);
    pos += head.len();
    pos += write_encoded_ref(&mut scratch.bytes[pos..], new_ref);
    let tail = &entry[old_off + old_len..];
    scratch.bytes[pos..pos + tail.len()].copy_from_slice(tail);
    pos += tail.len();
    BuiltNode::Branch(finish_buf_ref(&scratch.bytes[..pos]))
}

#[derive(Clone, Copy)]
struct BranchPatch<'a> {
    old_off: u16,
    old_len: u8,
    new_ref: EncodedRef<'a>,
}

fn emit_patched_branch<'a>(
    entry: &[u8],
    payload_off: usize,
    patches: &[MaybeUninit<BranchPatch<'a>>],
    scratch: &mut AlignedBuf,
) -> BuiltNode<'a> {
    let mut same_len = true;
    let mut delta: isize = 0;
    for slot in patches {
        // SAFETY: caller initializes all elements in `patches`.
        let p = unsafe { slot.assume_init() };
        let new_len = p.new_ref.encoded_len();
        let old_len = p.old_len as usize;
        if new_len != old_len {
            same_len = false;
            delta += new_len as isize - old_len as isize;
        }
    }
    if same_len {
        let n = entry.len();
        scratch.bytes[..n].copy_from_slice(entry);
        for slot in patches {
            // SAFETY: caller initializes all elements in `patches`.
            let p = unsafe { slot.assume_init() };
            let off = p.old_off as usize;
            write_encoded_ref(&mut scratch.bytes[off..], p.new_ref);
        }
        return BuiltNode::Branch(finish_buf_ref(&scratch.bytes[..n]));
    }
    let new_payload_len = ((entry.len() - payload_off) as isize + delta) as usize;
    let mut pos = write_list_header(&mut scratch.bytes, new_payload_len);
    let mut prev_end = payload_off;
    for slot in patches {
        // SAFETY: caller initializes all elements in `patches`.
        let p = unsafe { slot.assume_init() };
        let off = p.old_off as usize;
        let unchanged = &entry[prev_end..off];
        scratch.bytes[pos..pos + unchanged.len()].copy_from_slice(unchanged);
        pos += unchanged.len();
        pos += write_encoded_ref(&mut scratch.bytes[pos..], p.new_ref);
        prev_end = off + p.old_len as usize;
    }
    let tail = &entry[prev_end..];
    scratch.bytes[pos..pos + tail.len()].copy_from_slice(tail);
    pos += tail.len();
    BuiltNode::Branch(finish_buf_ref(&scratch.bytes[..pos]))
}

#[inline(never)]
fn apply_to_witness_slot<'a>(
    witness: &'a [Bytes],
    state: &mut ResolverState,
    slot: usize,
    updates: &[Update],
    depth: usize,
    value_buf: &'a [u8],
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<BuiltNode<'a>> {
    let info = state.node_info[slot];
    let kind = info >> KIND_SHIFT;
    if kind == KIND_PLAIN_BRANCH {
        if depth >= 64 {
            return Err(alloy_rlp::Error::UnexpectedLength);
        }
        let first_nib = walk::key_nibble(&updates[0].key, depth) as usize;
        let last_nib = walk::key_nibble(&updates[updates.len() - 1].key, depth) as usize;
        if first_nib != last_nib {
            return apply_to_plain_branch_multi(
                witness, state, slot, updates, depth, value_buf, scratch,
            );
        }
        let nib = first_nib;
        let bit = 1u64 << nib;
        let present_mask = plain_branch_present_mask(info);
        let payload_off = plain_branch_payload_off(info);
        let off = plain_branch_child_off(info, nib);
        let entry = &witness[slot];
        if (u64::from(present_mask) & bit) != 0 {
            let child_slot = if (info & bit) != 0 {
                state.preindexed_branch_child_verified(slot, nib)
            } else {
                let digest = le_words_32(&entry[off + 1..]);
                let (s, is_pre) = state.resolve_branch_child(witness, slot, nib, digest)?;
                if is_pre {
                    state.node_info[slot] = info | bit;
                }
                s
            };
            let child = apply_to_witness_slot(
                witness,
                state,
                child_slot,
                updates,
                depth + 1,
                value_buf,
                scratch,
            )?;
            if matches!(child, BuiltNode::Empty) {
                let remaining = present_mask & !(1u16 << nib);
                if remaining == 0 {
                    return Ok(BuiltNode::Empty);
                }
                if (remaining & remaining.wrapping_sub(1)) == 0 {
                    let only_nib = remaining.trailing_zeros() as usize;
                    return collapse_plain_branch_to_sibling(witness, state, slot, info, only_nib);
                }
                return Ok(patch_branch_single(
                    entry,
                    payload_off,
                    off,
                    DIGEST_ITEM_LENGTH,
                    EncodedRef::Empty,
                    scratch,
                ));
            }
            let new_ref = encode_built(child, scratch);
            if let EncodedRef::Digest(new_words) = new_ref {
                let n = entry.len();
                scratch.bytes[..n].copy_from_slice(entry);
                write_digest_words_raw(&mut scratch.bytes[off + 1..off + 33], new_words);
                return Ok(BuiltNode::Branch(EncodedRef::Digest(keccak256_words(
                    &scratch.bytes[..n],
                ))));
            }
            Ok(patch_branch_single(
                entry,
                payload_off,
                off,
                DIGEST_ITEM_LENGTH,
                new_ref,
                scratch,
            ))
        } else {
            let child = build_from_updates(updates, depth + 1, value_buf, scratch);
            if matches!(child, BuiltNode::Empty) {
                return Ok(BuiltNode::Branch(EncodedRef::Digest(
                    state.verified_digest(slot),
                )));
            }
            let new_ref = encode_built(child, scratch);
            Ok(patch_branch_single(
                entry,
                payload_off,
                off,
                1,
                new_ref,
                scratch,
            ))
        }
    } else if kind == KIND_LEAF {
        let path_off = ((info >> 24) & 0x3f) as usize;
        let path_len = ((info >> 16) & 0xff) as usize;
        let val_off = (info & 0xffff) as usize;
        let entry = &witness[slot];
        apply_to_leaf(
            &entry[path_off..path_off + path_len],
            &entry[val_off..],
            updates,
            depth,
            value_buf,
            scratch,
        )
    } else if kind == KIND_SLOW {
        apply_to_slow_slot(witness, state, slot, updates, depth, value_buf, scratch)
    } else {
        unreachable!("apply_to_witness_slot requires validated slot")
    }
}

#[cold]
#[inline(never)]
fn collapse_plain_branch_to_sibling<'a>(
    witness: &'a [Bytes],
    state: &mut ResolverState,
    slot: usize,
    info: u64,
    only_nib: usize,
) -> alloy_rlp::Result<BuiltNode<'a>> {
    let off = plain_branch_child_off(info, only_nib);
    let digest = le_words_32(&witness[slot][off + 1..]);
    let bit = 1u64 << only_nib;
    let child_slot = if (info & bit) != 0 {
        state.preindexed_branch_child_verified(slot, only_nib)
    } else {
        let (s, is_pre) = state.resolve_branch_child(witness, slot, only_nib, digest)?;
        if is_pre {
            state.node_info[slot] = info | bit;
        }
        s
    };
    let sibling = load_witness_slot_as_built(witness, state, child_slot, digest);
    collapse_single_child(only_nib as u8, sibling)
}

#[inline(never)]
fn apply_to_plain_branch_multi<'a>(
    witness: &'a [Bytes],
    state: &mut ResolverState,
    slot: usize,
    updates: &[Update],
    depth: usize,
    value_buf: &'a [u8],
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<BuiltNode<'a>> {
    let mut info = state.node_info[slot];
    let present_mask = plain_branch_present_mask(info);
    let payload_off = plain_branch_payload_off(info);
    let entry = &witness[slot];

    let mut remaining_untouched = present_mask;
    let mut updated_non_empty = 0usize;
    let mut first_updated: Option<(u8, usize, BuiltNode<'a>)> = None;
    let mut patches: [MaybeUninit<BranchPatch<'a>>; 16] = [const { MaybeUninit::uninit() }; 16];
    let mut patch_count = 0usize;

    let mut i = 0usize;
    while i < updates.len() {
        let nib = walk::key_nibble(&updates[i].key, depth) as usize;
        let start = i;
        i += 1;
        while i < updates.len() && walk::key_nibble(&updates[i].key, depth) as usize == nib {
            i += 1;
        }
        let sub = &updates[start..i];
        let nib_bit = 1u16 << nib;
        remaining_untouched &= !nib_bit;
        let off = plain_branch_child_off(info, nib);
        let was_present = (present_mask & nib_bit) != 0;
        let old_len = if was_present {
            DIGEST_ITEM_LENGTH as u8
        } else {
            1u8
        };

        let child = if was_present {
            let bit = 1u64 << nib;
            let child_slot = if (info & bit) != 0 {
                state.preindexed_branch_child_verified(slot, nib)
            } else {
                let digest = le_words_32(&entry[off + 1..]);
                let (s, is_pre) = state.resolve_branch_child(witness, slot, nib, digest)?;
                if is_pre {
                    info |= bit;
                    state.node_info[slot] = info;
                }
                s
            };
            apply_to_witness_slot(
                witness,
                state,
                child_slot,
                sub,
                depth + 1,
                value_buf,
                scratch,
            )?
        } else {
            build_from_updates(sub, depth + 1, value_buf, scratch)
        };

        if matches!(child, BuiltNode::Empty) {
            if was_present {
                patches[patch_count].write(BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: EncodedRef::Empty,
                });
                patch_count += 1;
            }
        } else {
            updated_non_empty += 1;
            if updated_non_empty == 1 {
                let idx = patch_count;
                patches[idx].write(BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: EncodedRef::Empty,
                });
                patch_count += 1;
                first_updated = Some((nib as u8, idx, child));
            } else {
                if let Some((_, fidx, fnode)) = first_updated.take() {
                    // SAFETY: `patches[fidx]` was initialized when `updated_non_empty == 1`.
                    let p = unsafe { patches[fidx].assume_init_mut() };
                    p.new_ref = encode_built(fnode, scratch);
                }
                let r = encode_built(child, scratch);
                patches[patch_count].write(BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: r,
                });
                patch_count += 1;
            }
        }
    }

    let untouched_count = popcnt16(remaining_untouched);
    let total_non_empty = untouched_count + updated_non_empty;
    match total_non_empty {
        0 => Ok(BuiltNode::Empty),
        1 => {
            if let Some((only_nib, _, only_node)) = first_updated {
                return collapse_single_child(only_nib, only_node);
            }
            let only_nib = remaining_untouched.trailing_zeros() as usize;
            collapse_plain_branch_to_sibling(witness, state, slot, info, only_nib)
        }
        _ => {
            if let Some((_, fidx, fnode)) = first_updated.take() {
                // SAFETY: `patches[fidx]` was initialized when `updated_non_empty == 1`.
                let p = unsafe { patches[fidx].assume_init_mut() };
                p.new_ref = encode_built(fnode, scratch);
            }
            if patch_count == 0 {
                return Ok(BuiltNode::Branch(EncodedRef::Digest(
                    state.verified_digest(slot),
                )));
            }
            Ok(emit_patched_branch(
                entry,
                payload_off,
                &patches[..patch_count],
                scratch,
            ))
        }
    }
}

#[cold]
#[inline(never)]
fn apply_to_slow_slot<'a>(
    witness: &'a [Bytes],
    state: &mut ResolverState,
    slot: usize,
    updates: &[Update],
    depth: usize,
    value_buf: &'a [u8],
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<BuiltNode<'a>> {
    let info = state.node_info[slot];
    if (info & SLOW_INLINE_BRANCH_BIT) != 0 {
        return apply_to_inline_witness_branch(
            witness, state, slot, updates, depth, value_buf, scratch,
        );
    }
    let idx = (info & 0xffff_ffff) as usize;
    let ext = state.exts[idx];
    let entry = &witness[slot];
    let ext_path = walk::decode_compact_path(
        &entry[ext.path_off as usize..(ext.path_off + ext.path_len) as usize],
    );
    let child_ref = if ext.child_tag & TAG_INLINE_FLAG != 0 {
        let off = ext.child_off as usize;
        let len = (ext.child_tag & !TAG_INLINE_FLAG) as usize;
        EncodedRef::Raw(&entry[off..off + len])
    } else {
        let off = ext.child_off as usize;
        EncodedRef::Digest(le_words_32(&entry[off + 1..]))
    };
    apply_to_extension(
        witness,
        state,
        ExtNode {
            path: ext_path,
            child: ExtChildSource::WitnessExt {
                slot,
                e_idx: idx,
                child_ref,
            },
        },
        updates,
        depth,
        value_buf,
        scratch,
    )
}

#[derive(Clone, Copy)]
struct ExtNode<'a> {
    path: Nibbles,
    child: ExtChildSource<'a>,
}

#[derive(Clone, Copy)]
enum ExtChildSource<'a> {
    WitnessExt {
        slot: usize,
        e_idx: usize,
        child_ref: EncodedRef<'a>,
    },
    InlineChild {
        child: InlineChild<'a>,
        child_ref: EncodedRef<'a>,
    },
}

impl<'a> ExtChildSource<'a> {
    #[inline(always)]
    fn child_ref(&self) -> EncodedRef<'a> {
        match *self {
            Self::WitnessExt { child_ref, .. } | Self::InlineChild { child_ref, .. } => child_ref,
        }
    }

    fn apply(
        self,
        witness: &'a [Bytes],
        state: &mut ResolverState,
        updates: &[Update],
        depth: usize,
        value_buf: &'a [u8],
        scratch: &mut AlignedBuf,
    ) -> alloy_rlp::Result<BuiltNode<'a>> {
        match self {
            Self::WitnessExt { slot, e_idx, .. } => {
                let ext = state.exts[e_idx];
                let tag = ext.child_tag;
                if (TAG_SLOT_BASE..TAG_INLINE_FLAG).contains(&tag) {
                    let child_slot = (tag - TAG_SLOT_BASE) as usize;
                    apply_to_witness_slot(
                        witness, state, child_slot, updates, depth, value_buf, scratch,
                    )
                } else if tag == TAG_UNVERIFIED_DIGEST {
                    let off = ext.child_off as usize;
                    let digest = le_words_32(&witness[slot][off + 1..]);
                    let child_slot = state.resolve_ext_child(witness, slot, digest)?;
                    state.exts[e_idx].child_tag = TAG_SLOT_BASE + child_slot as u32;
                    apply_to_witness_slot(
                        witness, state, child_slot, updates, depth, value_buf, scratch,
                    )
                } else {
                    let off = ext.child_off as usize;
                    let len = (tag & !TAG_INLINE_FLAG) as usize;
                    let span = &witness[slot][off..off + len];
                    apply_to_inline(witness, state, span, updates, depth, value_buf, scratch)
                }
            }
            Self::InlineChild { child, .. } => match child {
                InlineChild::Empty => Ok(build_from_updates(updates, depth, value_buf, scratch)),
                InlineChild::Inline(span) => {
                    apply_to_inline(witness, state, span, updates, depth, value_buf, scratch)
                }
                InlineChild::Digest(item) => {
                    let digest = le_words_32(&item[1..]);
                    let child_slot = state.resolve_ext_by_digest(witness, digest)?;
                    apply_to_witness_slot(
                        witness, state, child_slot, updates, depth, value_buf, scratch,
                    )
                }
            },
        }
    }
}

#[cold]
#[inline(never)]
fn apply_to_extension<'a>(
    witness: &'a [Bytes],
    state: &mut ResolverState,
    ext: ExtNode<'a>,
    updates: &[Update],
    depth: usize,
    value_buf: &'a [u8],
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<BuiltNode<'a>> {
    let ExtNode {
        path: ext_path,
        child: child_src,
    } = ext;
    let ext_len = ext_path.len();
    if depth + ext_len >= 64 {
        return Err(alloy_rlp::Error::UnexpectedLength);
    }
    let mut lo = 0usize;
    while lo < updates.len() && cmp_key_with_nibbles(&updates[lo].key, depth, &ext_path).is_lt() {
        lo += 1;
    }
    let mut hi = lo;
    while hi < updates.len() && cmp_key_with_nibbles(&updates[hi].key, depth, &ext_path).is_eq() {
        hi += 1;
    }

    let first_left = updates[..lo].iter().position(|u| u.value.is_some());
    let last_right = updates[hi..]
        .iter()
        .rposition(|u| u.value.is_some())
        .map(|p| hi + p);

    if first_left.is_none() && last_right.is_none() {
        if lo == hi {
            return Ok(BuiltNode::Extension {
                path: ext_path,
                child: child_src.child_ref(),
            });
        }
        let child_res = child_src.apply(
            witness,
            state,
            &updates[lo..hi],
            depth + ext_len,
            value_buf,
            scratch,
        )?;
        return wrap_prefix(ext_path, child_res);
    }

    let mut split_pos = ext_len;
    if let Some(fl) = first_left {
        split_pos = split_pos.min(key_nibbles_lcp(&updates[fl].key, depth, &ext_path));
    }
    if let Some(lr) = last_right {
        split_pos = split_pos.min(key_nibbles_lcp(&updates[lr].key, depth, &ext_path));
    }
    debug_assert!(split_pos < ext_len);

    let common = ext_path.slice_unchecked(0, split_pos);
    let branch_depth = depth + split_pos;
    let ext_nib = ext_path.get_unchecked(split_pos) as usize;

    let mut s_lo = 0usize;
    while s_lo < updates.len() && cmp_key_with_nibbles(&updates[s_lo].key, depth, &common).is_lt() {
        s_lo += 1;
    }
    let mut s_hi = s_lo;
    while s_hi < updates.len() && cmp_key_with_nibbles(&updates[s_hi].key, depth, &common).is_eq() {
        s_hi += 1;
    }
    let active = &updates[s_lo..s_hi];

    let mut ranges = [(0usize, 0usize); 16];
    let mut i = 0usize;
    while i < active.len() {
        let nib = walk::key_nibble(&active[i].key, branch_depth) as usize;
        let start = i;
        i += 1;
        while i < active.len() && walk::key_nibble(&active[i].key, branch_depth) as usize == nib {
            i += 1;
        }
        ranges[nib] = (start, i);
    }

    let mut slots: [MaybeUninit<EncodedRef<'a>>; 16] = [const { MaybeUninit::uninit() }; 16];
    let mut slot_mask = 0u16;
    let mut non_empty = 0usize;
    let mut first_node: Option<(u8, BuiltNode<'a>)> = None;

    for (nib, &(start, end)) in ranges.iter().enumerate() {
        let built = if nib == ext_nib {
            let tail = ext_path.slice_unchecked(split_pos + 1, ext_len);
            if start == end {
                if tail.is_empty() {
                    BuiltNode::Branch(child_src.child_ref())
                } else {
                    BuiltNode::Extension {
                        path: tail,
                        child: child_src.child_ref(),
                    }
                }
            } else if tail.is_empty() {
                child_src.apply(
                    witness,
                    state,
                    &active[start..end],
                    branch_depth + 1,
                    value_buf,
                    scratch,
                )?
            } else {
                apply_to_extension(
                    witness,
                    state,
                    ExtNode {
                        path: tail,
                        child: child_src,
                    },
                    &active[start..end],
                    branch_depth + 1,
                    value_buf,
                    scratch,
                )?
            }
        } else if start < end {
            build_from_updates(&active[start..end], branch_depth + 1, value_buf, scratch)
        } else {
            BuiltNode::Empty
        };

        if !matches!(built, BuiltNode::Empty) {
            non_empty += 1;
            if non_empty == 1 {
                first_node = Some((nib as u8, built));
            } else {
                if let Some((fnib, fnode)) = first_node.take() {
                    slots[fnib as usize].write(encode_built(fnode, scratch));
                    slot_mask |= 1u16 << fnib;
                }
                slots[nib].write(encode_built(built, scratch));
                slot_mask |= 1u16 << nib;
            }
        }
    }

    let branch_or_collapsed = match (non_empty, first_node) {
        (0, _) => BuiltNode::Empty,
        (1, Some((only_nib, only_node))) => collapse_single_child(only_nib, only_node)?,
        _ => {
            let mut payload_len = 17usize;
            for (nib, slot) in slots.iter().enumerate() {
                if (slot_mask & (1u16 << nib)) != 0 {
                    // SAFETY: bit `nib` in `slot_mask` guarantees initialization.
                    payload_len += unsafe { slot.assume_init() }.encoded_len() - 1;
                }
            }
            let mut pos = write_list_header(&mut scratch.bytes, payload_len);
            for (nib, slot) in slots.iter().enumerate() {
                if (slot_mask & (1u16 << nib)) != 0 {
                    // SAFETY: bit `nib` in `slot_mask` guarantees initialization.
                    let r = unsafe { slot.assume_init() };
                    pos += write_encoded_ref(&mut scratch.bytes[pos..], r);
                } else {
                    scratch.bytes[pos] = EMPTY_STRING_CODE;
                    pos += 1;
                }
            }
            scratch.bytes[pos] = EMPTY_STRING_CODE;
            pos += 1;
            BuiltNode::Branch(finish_buf_ref(&scratch.bytes[..pos]))
        }
    };
    wrap_prefix(common, branch_or_collapsed)
}

fn load_witness_slot_as_built<'a>(
    witness: &'a [Bytes],
    state: &ResolverState,
    slot: usize,
    self_digest: [u64; 4],
) -> BuiltNode<'a> {
    let info = state.node_info[slot];
    match info >> KIND_SHIFT {
        KIND_PLAIN_BRANCH => BuiltNode::Branch(EncodedRef::Digest(self_digest)),
        KIND_LEAF => {
            let path_off = ((info >> 24) & 0x3f) as usize;
            let path_len = ((info >> 16) & 0xff) as usize;
            let val_off = (info & 0xffff) as usize;
            let entry = &witness[slot];
            BuiltNode::RawLeaf {
                compact_path: &entry[path_off..path_off + path_len],
                value: &entry[val_off..],
            }
        }
        KIND_SLOW => {
            if (info & SLOW_INLINE_BRANCH_BIT) != 0 {
                BuiltNode::Branch(EncodedRef::Digest(self_digest))
            } else {
                let e_idx = (info & 0xffff_ffff) as usize;
                let ext = state.exts[e_idx];
                let entry = &witness[slot];
                let path = walk::decode_compact_path(
                    &entry[ext.path_off as usize..(ext.path_off + ext.path_len) as usize],
                );
                let child = if ext.child_tag & TAG_INLINE_FLAG != 0 {
                    let off = ext.child_off as usize;
                    let len = (ext.child_tag & !TAG_INLINE_FLAG) as usize;
                    EncodedRef::Raw(&entry[off..off + len])
                } else {
                    let off = ext.child_off as usize;
                    EncodedRef::Digest(le_words_32(&entry[off + 1..]))
                };
                BuiltNode::Extension { path, child }
            }
        }
        _ => unreachable!("unvalidated witness slot"),
    }
}

fn load_inline_as_built(span: &[u8]) -> alloy_rlp::Result<BuiltNode<'_>> {
    match walk::parse_inline_node(span)? {
        InlineNode::Leaf {
            compact_path,
            value,
        } => Ok(BuiltNode::RawLeaf {
            compact_path,
            value,
        }),
        InlineNode::Extension {
            compact_path,
            child,
        } => {
            let child_ref = match child {
                InlineChild::Empty => unreachable!("validated extension child cannot be empty"),
                InlineChild::Digest(item) => EncodedRef::Digest(le_words_32(&item[1..])),
                InlineChild::Inline(s) => EncodedRef::Raw(s),
            };
            Ok(BuiltNode::Extension {
                path: walk::decode_compact_path(compact_path),
                child: child_ref,
            })
        }
        InlineNode::Branch { .. } => Ok(BuiltNode::Branch(EncodedRef::Raw(span))),
    }
}

#[cold]
#[inline(never)]
fn apply_to_inline_witness_branch<'a>(
    witness: &'a [Bytes],
    state: &mut ResolverState,
    slot: usize,
    updates: &[Update],
    depth: usize,
    value_buf: &'a [u8],
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<BuiltNode<'a>> {
    if depth >= 64 {
        return Err(alloy_rlp::Error::UnexpectedLength);
    }
    let b_idx = (state.node_info[slot] & 0xffff_ffff) as usize;
    let entry = &witness[slot];
    let payload_off = state.inline_branches[b_idx].offsets[0] as usize;
    let mut untouched_mask = 0u16;
    for nib in 0..16 {
        if state.inline_branches[b_idx].tags[nib] != TAG_EMPTY {
            untouched_mask |= 1u16 << nib;
        }
    }

    let mut updated_non_empty = 0usize;
    let mut first_updated: Option<(u8, usize, BuiltNode<'a>)> = None;
    let mut patches: [MaybeUninit<BranchPatch<'a>>; 16] = [const { MaybeUninit::uninit() }; 16];
    let mut patch_count = 0usize;

    let mut i = 0usize;
    while i < updates.len() {
        let nib = walk::key_nibble(&updates[i].key, depth) as usize;
        let start = i;
        i += 1;
        while i < updates.len() && walk::key_nibble(&updates[i].key, depth) as usize == nib {
            i += 1;
        }
        let sub = &updates[start..i];
        untouched_mask &= !(1u16 << nib);

        let tag = state.inline_branches[b_idx].tags[nib];
        let off = state.inline_branches[b_idx].offsets[nib] as usize;
        let old_len = if tag == TAG_EMPTY {
            1u8
        } else if (tag & TAG_INLINE_FLAG) != 0 {
            (tag & !TAG_INLINE_FLAG) as u8
        } else {
            DIGEST_ITEM_LENGTH as u8
        };

        let child = if tag == TAG_EMPTY {
            build_from_updates(sub, depth + 1, value_buf, scratch)
        } else if (TAG_SLOT_BASE..TAG_INLINE_FLAG).contains(&tag) {
            let child_slot = (tag - TAG_SLOT_BASE) as usize;
            apply_to_witness_slot(
                witness,
                state,
                child_slot,
                sub,
                depth + 1,
                value_buf,
                scratch,
            )?
        } else if tag == TAG_UNVERIFIED_DIGEST {
            let digest = le_words_32(&entry[off + 1..]);
            let (child_slot, _) = state.resolve_branch_child(witness, slot, nib, digest)?;
            state.inline_branches[b_idx].tags[nib] = TAG_SLOT_BASE + child_slot as u32;
            apply_to_witness_slot(
                witness,
                state,
                child_slot,
                sub,
                depth + 1,
                value_buf,
                scratch,
            )?
        } else {
            let len = (tag & !TAG_INLINE_FLAG) as usize;
            apply_to_inline(
                witness,
                state,
                &entry[off..off + len],
                sub,
                depth + 1,
                value_buf,
                scratch,
            )?
        };

        if matches!(child, BuiltNode::Empty) {
            if tag != TAG_EMPTY {
                patches[patch_count].write(BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: EncodedRef::Empty,
                });
                patch_count += 1;
            }
        } else {
            updated_non_empty += 1;
            if updated_non_empty == 1 {
                let idx = patch_count;
                patches[idx].write(BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: EncodedRef::Empty,
                });
                patch_count += 1;
                first_updated = Some((nib as u8, idx, child));
            } else {
                if let Some((_, fidx, fnode)) = first_updated.take() {
                    // SAFETY: `patches[fidx]` was initialized when `updated_non_empty == 1`.
                    let p = unsafe { patches[fidx].assume_init_mut() };
                    p.new_ref = encode_built(fnode, scratch);
                }
                let r = encode_built(child, scratch);
                patches[patch_count].write(BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: r,
                });
                patch_count += 1;
            }
        }
    }

    let untouched_count = popcnt16(untouched_mask);
    match untouched_count + updated_non_empty {
        0 => Ok(BuiltNode::Empty),
        1 => {
            if let Some((only_nib, _, only_node)) = first_updated {
                return collapse_single_child(only_nib, only_node);
            }
            let only_nib = untouched_mask.trailing_zeros() as usize;
            let tag = state.inline_branches[b_idx].tags[only_nib];
            let off = state.inline_branches[b_idx].offsets[only_nib] as usize;
            let sibling_built = if (tag & TAG_INLINE_FLAG) != 0 {
                let len = (tag & !TAG_INLINE_FLAG) as usize;
                load_inline_as_built(&entry[off..off + len])?
            } else {
                let digest = le_words_32(&entry[off + 1..]);
                let child_slot = if tag >= TAG_SLOT_BASE {
                    (tag - TAG_SLOT_BASE) as usize
                } else {
                    let (s, _) = state.resolve_branch_child(witness, slot, only_nib, digest)?;
                    state.inline_branches[b_idx].tags[only_nib] = TAG_SLOT_BASE + s as u32;
                    s
                };
                load_witness_slot_as_built(witness, state, child_slot, digest)
            };
            collapse_single_child(only_nib as u8, sibling_built)
        }
        _ => {
            if let Some((_, fidx, fnode)) = first_updated.take() {
                // SAFETY: `patches[fidx]` was initialized when `updated_non_empty == 1`.
                let p = unsafe { patches[fidx].assume_init_mut() };
                p.new_ref = encode_built(fnode, scratch);
            }
            if patch_count == 0 {
                return Ok(BuiltNode::Branch(EncodedRef::Digest(
                    state.verified_digest(slot),
                )));
            }
            Ok(emit_patched_branch(
                entry,
                payload_off,
                &patches[..patch_count],
                scratch,
            ))
        }
    }
}

#[cold]
#[inline(never)]
fn apply_to_inline<'a>(
    witness: &'a [Bytes],
    state: &mut ResolverState,
    span: &'a [u8],
    updates: &[Update],
    depth: usize,
    value_buf: &'a [u8],
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<BuiltNode<'a>> {
    match walk::parse_inline_node(span)? {
        InlineNode::Leaf {
            compact_path,
            value,
        } => apply_to_leaf(compact_path, value, updates, depth, value_buf, scratch),
        InlineNode::Extension {
            compact_path,
            child,
        } => {
            let ext_path = walk::decode_compact_path(compact_path);
            let child_ref = match child {
                InlineChild::Empty => unreachable!("validated inline extension child"),
                InlineChild::Digest(item) => EncodedRef::Digest(le_words_32(&item[1..])),
                InlineChild::Inline(s) => EncodedRef::Raw(s),
            };
            apply_to_extension(
                witness,
                state,
                ExtNode {
                    path: ext_path,
                    child: ExtChildSource::InlineChild { child, child_ref },
                },
                updates,
                depth,
                value_buf,
                scratch,
            )
        }
        InlineNode::Branch { children } => {
            if depth >= 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            let mut untouched_mask = 0u16;
            for (nib, child) in children.iter().enumerate() {
                if !matches!(child, InlineChild::Empty) {
                    untouched_mask |= 1u16 << nib;
                }
            }
            let mut slots: [MaybeUninit<EncodedRef<'a>>; 16] =
                [const { MaybeUninit::uninit() }; 16];
            let mut encoded_mask = 0u16;
            let mut updated_non_empty = 0usize;
            let mut first_updated: Option<(u8, BuiltNode<'a>)> = None;

            let mut i = 0usize;
            while i < updates.len() {
                let nib = walk::key_nibble(&updates[i].key, depth) as usize;
                let start = i;
                i += 1;
                while i < updates.len() && walk::key_nibble(&updates[i].key, depth) as usize == nib
                {
                    i += 1;
                }
                let sub = &updates[start..i];
                untouched_mask &= !(1u16 << nib);
                let child = match children[nib] {
                    InlineChild::Empty => build_from_updates(sub, depth + 1, value_buf, scratch),
                    InlineChild::Inline(s) => {
                        apply_to_inline(witness, state, s, sub, depth + 1, value_buf, scratch)?
                    }
                    InlineChild::Digest(item) => {
                        let digest = le_words_32(&item[1..]);
                        let child_slot = state.resolve_by_digest(witness, digest)?;
                        apply_to_witness_slot(
                            witness,
                            state,
                            child_slot,
                            sub,
                            depth + 1,
                            value_buf,
                            scratch,
                        )?
                    }
                };
                if !matches!(child, BuiltNode::Empty) {
                    updated_non_empty += 1;
                    if updated_non_empty == 1 {
                        first_updated = Some((nib as u8, child));
                    } else {
                        if let Some((fnib, fnode)) = first_updated.take() {
                            slots[fnib as usize].write(encode_built(fnode, scratch));
                            encoded_mask |= 1u16 << fnib;
                        }
                        slots[nib].write(encode_built(child, scratch));
                        encoded_mask |= 1u16 << nib;
                    }
                }
            }

            let untouched_count = popcnt16(untouched_mask);
            match untouched_count + updated_non_empty {
                0 => Ok(BuiltNode::Empty),
                1 => {
                    if let Some((only_nib, only_node)) = first_updated {
                        return collapse_single_child(only_nib, only_node);
                    }
                    let only_nib = untouched_mask.trailing_zeros() as usize;
                    let sibling_built = match children[only_nib] {
                        InlineChild::Empty => unreachable!(),
                        InlineChild::Inline(s) => load_inline_as_built(s)?,
                        InlineChild::Digest(item) => {
                            let digest = le_words_32(&item[1..]);
                            let child_slot = state.resolve_by_digest(witness, digest)?;
                            load_witness_slot_as_built(witness, state, child_slot, digest)
                        }
                    };
                    collapse_single_child(only_nib as u8, sibling_built)
                }
                _ => {
                    if let Some((fnib, fnode)) = first_updated.take() {
                        slots[fnib as usize].write(encode_built(fnode, scratch));
                        encoded_mask |= 1u16 << fnib;
                    }
                    let mut payload_len = 17usize;
                    for nib in 0..16 {
                        if (encoded_mask & (1u16 << nib)) != 0 {
                            // SAFETY: bit `nib` in `encoded_mask` guarantees initialization.
                            payload_len += unsafe { slots[nib].assume_init() }.encoded_len() - 1;
                        } else if (untouched_mask & (1u16 << nib)) != 0 {
                            payload_len += match children[nib] {
                                InlineChild::Empty => 0,
                                InlineChild::Digest(_) => DIGEST_ITEM_LENGTH - 1,
                                InlineChild::Inline(s) => s.len() - 1,
                            };
                        }
                    }
                    let mut pos = write_list_header(&mut scratch.bytes, payload_len);
                    for nib in 0..16 {
                        if (encoded_mask & (1u16 << nib)) != 0 {
                            // SAFETY: bit `nib` in `encoded_mask` guarantees initialization.
                            let r = unsafe { slots[nib].assume_init() };
                            pos += write_encoded_ref(&mut scratch.bytes[pos..], r);
                        } else if (untouched_mask & (1u16 << nib)) != 0 {
                            match children[nib] {
                                InlineChild::Empty => {
                                    scratch.bytes[pos] = EMPTY_STRING_CODE;
                                    pos += 1;
                                }
                                InlineChild::Digest(item) => {
                                    scratch.bytes[pos..pos + item.len()].copy_from_slice(item);
                                    pos += item.len();
                                }
                                InlineChild::Inline(s) => {
                                    scratch.bytes[pos..pos + s.len()].copy_from_slice(s);
                                    pos += s.len();
                                }
                            }
                        } else {
                            scratch.bytes[pos] = EMPTY_STRING_CODE;
                            pos += 1;
                        }
                    }
                    scratch.bytes[pos] = EMPTY_STRING_CODE;
                    pos += 1;
                    Ok(BuiltNode::Branch(finish_buf_ref(&scratch.bytes[..pos])))
                }
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::resolver::{AccountRoot, WitnessResolver};
    use alloc::{collections::BTreeMap, vec, vec::Vec};
    use alloy_primitives::keccak256;
    use alloy_rlp::Header;
    use alloy_trie::{proof::ProofRetainer, HashBuilder};

    fn rlp_str(bytes: &[u8]) -> Vec<u8> {
        alloy_rlp::encode(bytes)
    }

    fn rlp_list(items: &[Vec<u8>]) -> Vec<u8> {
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

    fn alloy_root_and_witness(entries: &BTreeMap<B256, Vec<u8>>) -> (B256, Vec<Bytes>) {
        if entries.is_empty() {
            return (EMPTY_ROOT_HASH, Vec::new());
        }
        let targets: Vec<Nibbles> = entries.keys().map(Nibbles::unpack).collect();
        let mut hb = HashBuilder::default().with_proof_retainer(ProofRetainer::new(targets));
        for (k, v) in entries {
            hb.add_leaf(Nibbles::unpack(k), v);
        }
        let root = hb.root();
        let nodes = hb
            .take_proof_nodes()
            .into_nodes_sorted()
            .into_iter()
            .map(|(_, bytes)| bytes)
            .collect();
        (root, nodes)
    }

    fn assert_mutations_match_alloy(
        initial: &BTreeMap<B256, Vec<u8>>,
        mutations: &[(B256, Option<Vec<u8>>)],
    ) {
        let (pre_root, witness) = alloy_root_and_witness(initial);
        let mut resolver = WitnessResolver::new(&witness, None);
        let root_slot = match resolver
            .authenticate_account_root(pre_root)
            .expect("valid witness root")
        {
            AccountRoot::Empty => None,
            AccountRoot::Resolved(s) => Some(s),
            AccountRoot::Unresolved(_) => panic!("complete witness must resolve root"),
        };

        for (k, v) in initial {
            let got = root_slot.and_then(|s| {
                resolver
                    .walk_from_slot(s, k)
                    .expect("walk hit")
                    .map(|(slot, range)| resolver.entry(slot)[range].to_vec())
            });
            assert_eq!(got.as_deref(), Some(v.as_slice()));
        }

        let mut expected_map = initial.clone();
        let mut sorted: Vec<(B256, Option<Vec<u8>>)> = mutations.to_vec();
        sorted.sort_unstable_by_key(|(k, _)| *k);

        let mut value_buf = Vec::new();
        let mut updates = Vec::with_capacity(sorted.len());
        for (k, v) in sorted {
            if let Some(bytes) = v {
                let start = value_buf.len() as u32;
                value_buf.extend_from_slice(&bytes);
                let end = value_buf.len() as u32;
                updates.push(Update {
                    key: k,
                    value: Some((start, end)),
                });
                expected_map.insert(k, bytes);
            } else {
                updates.push(Update {
                    key: k,
                    value: None,
                });
                expected_map.remove(&k);
            }
        }

        let mut scratch = AlignedBuf::new();
        let got_root = resolver
            .compute_post_root(root_slot, &updates, &value_buf, &mut scratch)
            .expect("compute_post_root");
        let (expected_root, _) = alloy_root_and_witness(&expected_map);
        assert_eq!(got_root, expected_root);
    }

    fn pref_key(prefix: &[u8], tail: u8) -> B256 {
        let mut raw = [0u8; 32];
        raw[..prefix.len()].copy_from_slice(prefix);
        raw[31] = tail;
        B256::new(raw)
    }

    #[test]
    fn post_root_matches_alloy_trie_across_inline_and_collapse_cases() {
        let k1 = pref_key(&[0xab, 0xcd], 1);
        let k2 = pref_key(&[0xab, 0xce], 2);
        let k4 = pref_key(&[0x10], 4);
        let short_a = vec![0x01];
        let short_b = vec![0x82, 0x11, 0x22];
        let long_a = vec![0x55; 48];
        let long_b = vec![0x77; 72];

        let empty = BTreeMap::new();
        assert_mutations_match_alloy(&empty, &[(k1, Some(short_a.clone()))]);
        assert_mutations_match_alloy(
            &empty,
            &[(k1, Some(long_a.clone())), (k2, Some(long_b.clone()))],
        );
        assert_mutations_match_alloy(&empty, &[(k1, None)]);

        let single = BTreeMap::from([(k1, long_a.clone())]);
        assert_mutations_match_alloy(&single, &[(k1, Some(long_b.clone()))]);
        assert_mutations_match_alloy(&single, &[(k1, None)]);
        assert_mutations_match_alloy(&single, &[(k4, None)]);
        assert_mutations_match_alloy(&single, &[(k2, Some(short_a.clone()))]);
        assert_mutations_match_alloy(&single, &[(k4, Some(short_b.clone()))]);

        let in1 = pref_key(&[0xab; 31], 0x10);
        let in2 = pref_key(&[0xab; 31], 0x11);
        let in3 = pref_key(&[0xab; 31], 0x12);
        let inline_trie =
            BTreeMap::from([(in1, short_a.clone()), (in2, vec![0x02]), (in3, vec![0x05])]);
        let (_, inline_witness) = alloy_root_and_witness(&inline_trie);
        assert!(
            inline_witness.iter().any(|entry| matches!(
                walk::parse_entry_slow(entry),
                Ok(walk::ParsedEntry::Branch(b)) if b.tags.iter().any(|&t| (t & TAG_INLINE_FLAG) != 0)
            ) || matches!(
                walk::parse_entry_slow(entry),
                Ok(walk::ParsedEntry::Extension(e)) if (e.child_tag & TAG_INLINE_FLAG) != 0
            )),
            "fixture must produce an inline child node (< 32 bytes)"
        );
        assert_mutations_match_alloy(&inline_trie, &[(in1, Some(vec![0x09]))]);
        assert_mutations_match_alloy(&inline_trie, &[(in1, None), (in2, None)]);
        assert_mutations_match_alloy(&inline_trie, &[(in1, None), (in2, None), (in3, None)]);
        assert_mutations_match_alloy(&inline_trie, &[(in3, None), (k4, Some(long_a.clone()))]);

        let hashed_trie = BTreeMap::from([
            (k1, long_a.clone()),
            (k2, long_b.clone()),
            (k4, long_a.clone()),
        ]);
        assert_mutations_match_alloy(&hashed_trie, &[(k1, None)]);
        assert_mutations_match_alloy(&hashed_trie, &[(k4, None)]);
        assert_mutations_match_alloy(&hashed_trie, &[(k1, None), (k2, None)]);
        assert_mutations_match_alloy(&hashed_trie, &[(pref_key(&[0xab, 0x00], 9), Some(long_b))]);
    }

    #[test]
    fn post_root_matches_alloy_trie_across_randomized_mutations() {
        let mut seed = 0x9e37_79b9_7f4a_7c15u64;
        let mut next_u64 = || {
            seed ^= seed << 13;
            seed ^= seed >> 7;
            seed ^= seed << 17;
            seed
        };

        let mut pool = Vec::new();
        for i in 0..24u8 {
            pool.push(pref_key(&[0xaa, i >> 2, i & 3], i));
            pool.push(keccak256([i, i.wrapping_mul(37)]));
        }

        let mut map = BTreeMap::new();
        for round in 0..35u32 {
            let mut muts = BTreeMap::new();
            let count = (next_u64() % 10 + 1) as usize;
            for _ in 0..count {
                let key = pool[(next_u64() as usize) % pool.len()];
                let action = next_u64() % 5;
                if action == 0 || (round == 34 && action < 4) {
                    muts.insert(key, None);
                } else {
                    let vlen = if action == 1 {
                        (next_u64() % 5 + 1) as usize
                    } else {
                        (next_u64() % 56 + 32) as usize
                    };
                    let mut val = vec![0u8; vlen];
                    for b in &mut val {
                        *b = (next_u64() & 0xff) as u8;
                    }
                    muts.insert(key, Some(val));
                }
            }
            let mut_vec: Vec<_> = muts.into_iter().collect();
            assert_mutations_match_alloy(&map, &mut_vec);
            for (k, v) in mut_vec {
                match v {
                    Some(bytes) => {
                        map.insert(k, bytes);
                    }
                    None => {
                        map.remove(&k);
                    }
                }
            }
        }
    }

    #[test]
    fn rejects_leaf_path_length_mismatch() {
        let k = pref_key(&[0x12], 0x01);
        let l = pref_key(&[0x12], 0x02);
        assert!(k < l);

        let mut overlong_hp = Vec::with_capacity(33);
        overlong_hp.push(0x20);
        for j in 0..31 {
            let hi = walk::key_nibble(&k, 1 + 2 * j);
            let lo = walk::key_nibble(&k, 2 + 2 * j);
            overlong_hp.push((hi << 4) | lo);
        }
        overlong_hp.push((walk::key_nibble(&k, 63) << 4) | 0x5);
        let overlong_leaf = Bytes::from(rlp_list(&[rlp_str(&overlong_hp), rlp_str(&[0xaa; 40])]));

        let short_hp = vec![0x30 | walk::key_nibble(&k, 1), k.as_slice()[1]];
        let short_leaf_hashed = Bytes::from(rlp_list(&[rlp_str(&short_hp), rlp_str(&[0xaa; 40])]));
        let short_leaf_inline = rlp_list(&[rlp_str(&short_hp), rlp_str(&[0x01])]);
        assert!(short_leaf_inline.len() < 32);

        let other_key = pref_key(&[0x23], 0x99);
        let mut other_hp = Vec::with_capacity(32);
        other_hp.push(0x30 | walk::key_nibble(&other_key, 1));
        other_hp.extend_from_slice(&other_key.as_slice()[1..]);
        let other_leaf = Bytes::from(rlp_list(&[rlp_str(&other_hp), rlp_str(&[0xbb; 40])]));

        let val_buf = [[0xccu8; 40], [0xddu8; 40]].concat();
        let single_insert = [Update {
            key: k,
            value: Some((0, 40)),
        }];
        let multi_insert = [
            Update {
                key: k,
                value: Some((0, 40)),
            },
            Update {
                key: l,
                value: Some((40, 80)),
            },
        ];

        for (bad_child, extra_node) in [
            (
                rlp_str(keccak256(&overlong_leaf).as_slice()),
                Some(overlong_leaf.clone()),
            ),
            (
                rlp_str(keccak256(&short_leaf_hashed).as_slice()),
                Some(short_leaf_hashed.clone()),
            ),
            (short_leaf_inline, None),
        ] {
            let mut branch_items = vec![vec![EMPTY_STRING_CODE]; 17];
            branch_items[1] = bad_child;
            branch_items[2] = rlp_str(keccak256(&other_leaf).as_slice());
            let root_branch = Bytes::from(rlp_list(&branch_items));
            let pre_root = keccak256(&root_branch);
            let mut witness = vec![root_branch, other_leaf.clone()];
            if let Some(node) = extra_node {
                witness.push(node);
            }

            for updates in [&single_insert[..], &multi_insert[..]] {
                let mut resolver = WitnessResolver::new(&witness, None);
                let AccountRoot::Resolved(root_slot) =
                    resolver.authenticate_account_root(pre_root).unwrap()
                else {
                    panic!("expected resolved root");
                };
                assert_eq!(resolver.walk_from_slot(root_slot, &k).unwrap(), None);
                let mut scratch = AlignedBuf::new();
                let res =
                    resolver.compute_post_root(Some(root_slot), updates, &val_buf, &mut scratch);
                assert!(res.is_err(), "bad leaf length must fail in release");
            }
        }

        // Inline overlong leaf (< 32 B) at depth 61: 4-nibble path gives depth + len = 65 != 64.
        let deep_k = pref_key(&[0xab; 30], 0x01);
        let deep_l = pref_key(&[0xab; 30], 0x02);
        let mut ext_hp = Vec::with_capacity(31);
        ext_hp.push(0x00);
        ext_hp.extend_from_slice(&[0xab; 30]);
        let inline_overlong = rlp_list(&[rlp_str(&[0x20, 0x00, 0x15]), rlp_str(&[0x01])]);
        assert!(inline_overlong.len() < 32);
        let inline_sibling = rlp_list(&[rlp_str(&[0x30, 0x09]), rlp_str(&[0x02])]);
        assert!(inline_sibling.len() < 32);
        let mut deep_branch_items = vec![vec![EMPTY_STRING_CODE]; 17];
        deep_branch_items[0] = inline_overlong;
        deep_branch_items[1] = inline_sibling;
        let deep_branch = Bytes::from(rlp_list(&deep_branch_items));
        let deep_ext = Bytes::from(rlp_list(&[
            rlp_str(&ext_hp),
            rlp_str(keccak256(&deep_branch).as_slice()),
        ]));
        let deep_root = keccak256(&deep_ext);
        let deep_witness = vec![deep_ext, deep_branch];
        let deep_single = [Update {
            key: deep_k,
            value: Some((0, 40)),
        }];
        let deep_multi = [
            Update {
                key: deep_k,
                value: Some((0, 40)),
            },
            Update {
                key: deep_l,
                value: Some((40, 80)),
            },
        ];
        for updates in [&deep_single[..], &deep_multi[..]] {
            let mut resolver = WitnessResolver::new(&deep_witness, None);
            let AccountRoot::Resolved(root_slot) =
                resolver.authenticate_account_root(deep_root).unwrap()
            else {
                panic!("expected resolved root");
            };
            assert_eq!(resolver.walk_from_slot(root_slot, &deep_k).unwrap(), None);
            let mut scratch = AlignedBuf::new();
            let res = resolver.compute_post_root(Some(root_slot), updates, &val_buf, &mut scratch);
            assert!(res.is_err(), "inline overlong leaf must fail in release");
        }
    }

    #[test]
    fn rejects_non_branch_extension_child() {
        let k = pref_key(&[0x12], 0x01);
        let mut tail_hp = Vec::with_capacity(32);
        tail_hp.push(0x30 | walk::key_nibble(&k, 1));
        tail_hp.extend_from_slice(&k.as_slice()[1..]);
        let leaf_node = Bytes::from(rlp_list(&[rlp_str(&tail_hp), rlp_str(&[0xaa; 40])]));
        let leaf_hash = keccak256(&leaf_node);

        let other_key = pref_key(&[0x13], 0x02);
        let mut other_hp = Vec::with_capacity(32);
        other_hp.push(0x30 | walk::key_nibble(&other_key, 1));
        other_hp.extend_from_slice(&other_key.as_slice()[1..]);
        let other_leaf = Bytes::from(rlp_list(&[rlp_str(&other_hp), rlp_str(&[0xbb; 40])]));

        let mut valid_branch_items = vec![vec![EMPTY_STRING_CODE]; 17];
        valid_branch_items[2] = rlp_str(leaf_hash.as_slice());
        valid_branch_items[3] = rlp_str(keccak256(&other_leaf).as_slice());
        let valid_branch = Bytes::from(rlp_list(&valid_branch_items));
        let inner_ext = Bytes::from(rlp_list(&[
            rlp_str(&[0x12]),
            rlp_str(keccak256(&valid_branch).as_slice()),
        ]));
        let inner_ext_hash = keccak256(&inner_ext);

        let ext_to_leaf = Bytes::from(rlp_list(&[rlp_str(&[0x11]), rlp_str(leaf_hash.as_slice())]));
        let ext_to_ext = Bytes::from(rlp_list(&[
            rlp_str(&[0x11]),
            rlp_str(inner_ext_hash.as_slice()),
        ]));

        let val_buf = [0xccu8; 40];
        let updates = [Update {
            key: k,
            value: Some((0, 40)),
        }];

        for (bad_ext, target_node, extra) in [
            (ext_to_leaf.clone(), leaf_node.clone(), None),
            (
                ext_to_ext.clone(),
                inner_ext.clone(),
                Some((valid_branch.clone(), other_leaf.clone())),
            ),
        ] {
            let pre_root = keccak256(&bad_ext);
            let mut witness = vec![bad_ext.clone(), target_node.clone()];
            if let Some((b, o)) = &extra {
                witness.push(b.clone());
                witness.push(o.clone());
            }

            let mut resolver = WitnessResolver::new(&witness, None);
            let AccountRoot::Resolved(root_slot) =
                resolver.authenticate_account_root(pre_root).unwrap()
            else {
                panic!("expected resolved root");
            };
            assert!(resolver.walk_from_slot(root_slot, &k).is_err());
            let mut scratch = AlignedBuf::new();
            assert!(resolver
                .compute_post_root(Some(root_slot), &updates, &val_buf, &mut scratch)
                .is_err());

            let mut root_items = vec![vec![EMPTY_STRING_CODE]; 17];
            root_items[0] = rlp_str(keccak256(&target_node).as_slice());
            root_items[1] = rlp_str(keccak256(&bad_ext).as_slice());
            let top_branch = Bytes::from(rlp_list(&root_items));
            let top_root = keccak256(&top_branch);
            let mut warm_witness = vec![top_branch, bad_ext, target_node];
            if let Some((b, o)) = extra {
                warm_witness.push(b);
                warm_witness.push(o);
            }
            let mut resolver = WitnessResolver::new(&warm_witness, None);
            let AccountRoot::Resolved(top_slot) =
                resolver.authenticate_account_root(top_root).unwrap()
            else {
                panic!("expected resolved root");
            };
            let warm_key = pref_key(&[0x00], 0x00);
            let _ = resolver.walk_from_slot(top_slot, &warm_key);
            let bad_key = pref_key(&[0x11, 0x20], 0x01);
            assert!(resolver.walk_from_slot(top_slot, &bad_key).is_err());
            let bad_updates = [Update {
                key: bad_key,
                value: Some((0, 40)),
            }];
            let mut scratch = AlignedBuf::new();
            assert!(resolver
                .compute_post_root(Some(top_slot), &bad_updates, &val_buf, &mut scratch)
                .is_err());
        }

        let inline_leaf = rlp_list(&[rlp_str(&[0x31, 0x23]), rlp_str(&[0x01])]);
        let inline_ext_to_leaf = rlp_list(&[rlp_str(&[0x11]), inline_leaf]);
        assert!(inline_ext_to_leaf.len() < 32);
        let mut inline_top = vec![vec![EMPTY_STRING_CODE]; 17];
        inline_top[0] = rlp_str(keccak256(&other_leaf).as_slice());
        inline_top[1] = inline_ext_to_leaf;
        let top_branch = Bytes::from(rlp_list(&inline_top));
        let top_root = keccak256(&top_branch);
        let witness = vec![top_branch, other_leaf];
        let mut resolver = WitnessResolver::new(&witness, None);
        assert!(resolver.authenticate_account_root(top_root).is_err());
    }

    #[test]
    #[should_panic(expected = "MPT: unresolved node access")]
    fn two_child_deletion_rejects_missing_untouched_sibling() {
        let k_a = pref_key(&[0x10], 1);
        let k_b = pref_key(&[0x20], 2);
        let initial = BTreeMap::from([(k_a, vec![0xaa; 40]), (k_b, vec![0xbb; 40])]);
        let (pre_root, full_witness) = alloy_root_and_witness(&initial);

        let mut hp_b = Vec::with_capacity(32);
        hp_b.push(0x30 | walk::key_nibble(&k_b, 1));
        hp_b.extend_from_slice(&k_b.as_slice()[1..]);
        let leaf_b_bytes = rlp_list(&[rlp_str(&hp_b), rlp_str(&[0xbb; 40])]);
        let leaf_b_hash = keccak256(&leaf_b_bytes);
        let pruned_witness: Vec<Bytes> = full_witness
            .into_iter()
            .filter(|n| keccak256(n) != leaf_b_hash)
            .collect();
        assert_eq!(pruned_witness.len(), 2);

        let mut resolver = WitnessResolver::new(&pruned_witness, None);
        let AccountRoot::Resolved(root_slot) =
            resolver.authenticate_account_root(pre_root).unwrap()
        else {
            panic!("expected resolved root");
        };
        let updates = [Update {
            key: k_a,
            value: None,
        }];
        let mut scratch = AlignedBuf::new();
        let _ = resolver.compute_post_root(Some(root_slot), &updates, &[], &mut scratch);
    }
}
