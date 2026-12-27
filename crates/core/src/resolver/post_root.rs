//! Single-pass sorted-update MPT post-state root builder.
//!
//! Computes the post-state root directly over immutable authenticated witness
//! slices and a sorted slice of updates without building or mutating heap
//! `Node` graphs. Modified branches copy contiguous untouched byte spans
//! straight from the 8-aligned witness entry into an 8-aligned scratch buffer
//! (or patch changed 32-byte digests in place when length is unchanged),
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
use core::cmp::Ordering;
use zeth_mpt::le_words_32;

const MAX_NODE_ENCODING: usize = 1024;
/// Matches stock `zeth-mpt`'s arena encoder (`arena.rs:76`), which refuses
/// string items >= 256 bytes when encoding or re-encoding dirty leaves.
const MAX_STR_ITEM_LEN: usize = 256;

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
    Inline {
        buf: [u8; 32],
        len: u8,
    },
    /// Validated `< 32`-byte inline RLP span borrowed from the witness.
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
                debug_assert!(bytes.len() < 32);
                scratch.bytes[..bytes.len()].copy_from_slice(bytes);
                b256_from_le_words(keccak256_words(&scratch.bytes[..bytes.len()]))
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
    } else {
        debug_assert!(len < MAX_STR_ITEM_LEN);
        2 + len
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
    } else {
        debug_assert!(len < MAX_STR_ITEM_LEN);
        dst[0] = 0xb8;
        dst[1] = len as u8;
        dst[2..2 + len].copy_from_slice(bytes);
        2 + len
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
fn encode_built<'a>(
    node: BuiltNode<'a>,
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<EncodedRef<'a>> {
    match node {
        BuiltNode::Empty => unreachable!("encode_built called on Empty"),
        BuiltNode::Branch(r) => Ok(r),
        BuiltNode::RawLeaf {
            compact_path,
            value,
        } => {
            if value.len() >= MAX_STR_ITEM_LEN {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            debug_assert!(compact_path.len() < MAX_STR_ITEM_LEN);
            let payload_len = rlp_str_item_len(compact_path) + rlp_str_item_len(value);
            let mut pos = write_list_header(&mut scratch.bytes, payload_len);
            pos += write_rlp_string(&mut scratch.bytes[pos..], compact_path);
            pos += write_rlp_string(&mut scratch.bytes[pos..], value);
            Ok(finish_buf_ref(&scratch.bytes[..pos]))
        }
        BuiltNode::Leaf { path, value } => {
            if value.len() >= MAX_STR_ITEM_LEN {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            let payload_len = hp_item_len(path.len()) + rlp_str_item_len(value);
            let mut pos = write_list_header(&mut scratch.bytes, payload_len);
            pos += write_hp_path(&mut scratch.bytes[pos..], &path, true);
            pos += write_rlp_string(&mut scratch.bytes[pos..], value);
            Ok(finish_buf_ref(&scratch.bytes[..pos]))
        }
        BuiltNode::Extension { path, child } => {
            let payload_len = hp_item_len(path.len()) + child.encoded_len();
            let mut pos = write_list_header(&mut scratch.bytes, payload_len);
            pos += write_hp_path(&mut scratch.bytes[pos..], &path, false);
            pos += write_encoded_ref(&mut scratch.bytes[pos..], child);
            Ok(finish_buf_ref(&scratch.bytes[..pos]))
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
fn wrap_prefix(
    depth: usize,
    prefix: Nibbles,
    node: BuiltNode<'_>,
) -> alloy_rlp::Result<BuiltNode<'_>> {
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
            if depth + prefix.len() + path.len() != 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Leaf {
                path: prepend_nibbles(&prefix, &path),
                value,
            })
        }
        BuiltNode::Leaf { path, value } => {
            if depth + prefix.len() + path.len() != 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Leaf {
                path: prepend_nibbles(&prefix, &path),
                value,
            })
        }
        BuiltNode::Extension { path, child } => {
            if path.is_empty() || depth + prefix.len() + path.len() >= 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Extension {
                path: prepend_nibbles(&prefix, &path),
                child,
            })
        }
        BuiltNode::Branch(r) => {
            if depth + prefix.len() >= 64 {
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
fn collapse_single_child(
    depth: usize,
    nib: u8,
    child: BuiltNode<'_>,
) -> alloy_rlp::Result<BuiltNode<'_>> {
    match child {
        BuiltNode::Empty => Ok(BuiltNode::Empty),
        BuiltNode::RawLeaf {
            compact_path,
            value,
        } => {
            let path = walk::decode_compact_path(compact_path);
            if depth + 1 + path.len() != 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Leaf {
                path: prepend_nibble(nib, &path),
                value,
            })
        }
        BuiltNode::Leaf { path, value } => {
            if depth + 1 + path.len() != 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Leaf {
                path: prepend_nibble(nib, &path),
                value,
            })
        }
        BuiltNode::Extension { path, child } => {
            if path.is_empty() || depth + 1 + path.len() >= 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Extension {
                path: prepend_nibble(nib, &path),
                child,
            })
        }
        BuiltNode::Branch(r) => {
            if depth + 1 >= 64 {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
            Ok(BuiltNode::Extension {
                path: Nibbles::from_nibbles_unchecked([nib]),
                child: r,
            })
        }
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
/// trie) after applying `updates` (strictly sorted by `key`, non-empty values).
pub(crate) fn compute_post_root(
    witness: &[Bytes],
    state: &mut ResolverState,
    root_slot: Option<usize>,
    updates: &[Update],
    value_buf: &[u8],
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<B256> {
    for (i, u) in updates.iter().enumerate() {
        if i > 0 && updates[i - 1].key >= u.key {
            return Err(alloy_rlp::Error::Custom("updates must be strictly sorted"));
        }
        if let Some((s, e)) = u.value {
            if s >= e || (e as usize) > value_buf.len() || (e - s) as usize >= MAX_STR_ITEM_LEN {
                return Err(alloy_rlp::Error::UnexpectedLength);
            }
        }
    }
    if updates.is_empty() {
        return Ok(match root_slot {
            None => EMPTY_ROOT_HASH,
            Some(slot) => b256_from_le_words(state.verified_digest(slot)),
        });
    }
    let built = match root_slot {
        None => build_from_updates(updates, 0, value_buf, scratch)?,
        Some(slot) => apply_to_witness_slot(witness, state, slot, updates, 0, value_buf, scratch)?,
    };
    Ok(match built {
        BuiltNode::Empty => EMPTY_ROOT_HASH,
        node => encode_built(node, scratch)?.into_root_hash(scratch),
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
) -> alloy_rlp::Result<BuiltNode<'a>> {
    let Some(first) = updates.iter().position(|u| u.value.is_some()) else {
        return Ok(BuiltNode::Empty);
    };
    let last = updates
        .iter()
        .rposition(|u| u.value.is_some())
        .unwrap_or(first);
    if first == last {
        let Some((s, e)) = updates[first].value else {
            return Ok(BuiltNode::Empty);
        };
        return Ok(BuiltNode::Leaf {
            path: walk::nibbles_from_key(&updates[first].key, depth),
            value: &value_buf[s as usize..e as usize],
        });
    }
    let live = &updates[first..=last];
    let lcp = key_lcp_from(&live[0].key, &live[live.len() - 1].key, depth);
    let branch_depth = depth + lcp;
    let mut slots = [EncodedRef::Empty; 16];
    let mut payload_len = 17usize;
    let mut i = 0usize;
    while i < live.len() {
        let nib = walk::key_nibble(&live[i].key, branch_depth) as usize;
        let start = i;
        i += 1;
        while i < live.len() && walk::key_nibble(&live[i].key, branch_depth) as usize == nib {
            i += 1;
        }
        let child = build_from_updates(&live[start..i], branch_depth + 1, value_buf, scratch)?;
        if !matches!(child, BuiltNode::Empty) {
            let r = encode_built(child, scratch)?;
            payload_len += r.encoded_len() - 1;
            slots[nib] = r;
        }
    }
    let mut pos = write_list_header(&mut scratch.bytes, payload_len);
    for &r in &slots {
        pos += write_encoded_ref(&mut scratch.bytes[pos..], r);
    }
    scratch.bytes[pos] = EMPTY_STRING_CODE;
    pos += 1;
    let branch_ref = finish_buf_ref(&scratch.bytes[..pos]);
    if lcp == 0 {
        Ok(BuiltNode::Branch(branch_ref))
    } else {
        let ext_path = walk::nibbles_from_b256_slice(live[0].key.as_slice())
            .slice_unchecked(depth, branch_depth);
        Ok(BuiltNode::Extension {
            path: ext_path,
            child: branch_ref,
        })
    }
}

fn build_from_entries<'a>(
    entries: &[(B256, &'a [u8])],
    depth: usize,
    scratch: &mut AlignedBuf,
) -> alloy_rlp::Result<BuiltNode<'a>> {
    match entries {
        [] => Ok(BuiltNode::Empty),
        [(k, v)] => Ok(BuiltNode::Leaf {
            path: walk::nibbles_from_key(k, depth),
            value: v,
        }),
        _ => {
            let lcp = key_lcp_from(&entries[0].0, &entries[entries.len() - 1].0, depth);
            let branch_depth = depth + lcp;
            let mut slots = [EncodedRef::Empty; 16];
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
                let child = build_from_entries(&entries[start..i], branch_depth + 1, scratch)?;
                let r = encode_built(child, scratch)?;
                payload_len += r.encoded_len() - 1;
                slots[nib] = r;
            }
            let mut pos = write_list_header(&mut scratch.bytes, payload_len);
            for &r in &slots {
                pos += write_encoded_ref(&mut scratch.bytes[pos..], r);
            }
            scratch.bytes[pos] = EMPTY_STRING_CODE;
            pos += 1;
            let branch_ref = finish_buf_ref(&scratch.bytes[..pos]);
            if lcp == 0 {
                Ok(BuiltNode::Branch(branch_ref))
            } else {
                let ext_path = walk::nibbles_from_b256_slice(entries[0].0.as_slice())
                    .slice_unchecked(depth, branch_depth);
                Ok(BuiltNode::Extension {
                    path: ext_path,
                    child: branch_ref,
                })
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
        return apply_leaf_split_single(
            compact_path,
            old_val,
            &u.key,
            &value_buf[s as usize..e as usize],
            depth,
            scratch,
        );
    }
    apply_leaf_multi(compact_path, old_val, updates, depth, value_buf, scratch)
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
) -> alloy_rlp::Result<BuiltNode<'a>> {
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
    )?;
    let new_ref = encode_built(
        BuiltNode::Leaf {
            path: new_path.slice_unchecked(lcp + 1, new_path.len()),
            value: new_val,
        },
        scratch,
    )?;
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
        Ok(BuiltNode::Branch(branch_ref))
    } else {
        Ok(BuiltNode::Extension {
            path: old_path.slice_unchecked(0, lcp),
            child: branch_ref,
        })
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
) -> alloy_rlp::Result<BuiltNode<'a>> {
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

impl BranchPatch<'_> {
    const EMPTY: Self = Self {
        old_off: 0,
        old_len: 0,
        new_ref: EncodedRef::Empty,
    };
}

fn emit_patched_branch<'a>(
    entry: &[u8],
    payload_off: usize,
    patches: &[BranchPatch<'a>],
    scratch: &mut AlignedBuf,
) -> BuiltNode<'a> {
    let mut same_len = true;
    let mut delta: isize = 0;
    for p in patches {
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
        for p in patches {
            let off = p.old_off as usize;
            write_encoded_ref(&mut scratch.bytes[off..], p.new_ref);
        }
        return BuiltNode::Branch(finish_buf_ref(&scratch.bytes[..n]));
    }
    let new_payload_len = ((entry.len() - payload_off) as isize + delta) as usize;
    let mut pos = write_list_header(&mut scratch.bytes, new_payload_len);
    let mut prev_end = payload_off;
    for p in patches {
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
                    return collapse_plain_branch_to_sibling(
                        witness, state, slot, info, depth, only_nib,
                    );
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
            let new_ref = encode_built(child, scratch)?;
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
            let child = build_from_updates(updates, depth + 1, value_buf, scratch)?;
            if matches!(child, BuiltNode::Empty) {
                return Ok(BuiltNode::Branch(EncodedRef::Digest(
                    state.verified_digest(slot),
                )));
            }
            let new_ref = encode_built(child, scratch)?;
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
    depth: usize,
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
    collapse_single_child(depth, only_nib as u8, sibling)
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
    let mut patches = [BranchPatch::EMPTY; 16];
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
            build_from_updates(sub, depth + 1, value_buf, scratch)?
        };

        if matches!(child, BuiltNode::Empty) {
            if was_present {
                patches[patch_count] = BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: EncodedRef::Empty,
                };
                patch_count += 1;
            }
        } else {
            updated_non_empty += 1;
            if updated_non_empty == 1 {
                let idx = patch_count;
                patches[idx] = BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: EncodedRef::Empty,
                };
                patch_count += 1;
                first_updated = Some((nib as u8, idx, child));
            } else {
                if let Some((_, fidx, fnode)) = first_updated.take() {
                    patches[fidx].new_ref = encode_built(fnode, scratch)?;
                }
                let r = encode_built(child, scratch)?;
                patches[patch_count] = BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: r,
                };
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
                return collapse_single_child(depth, only_nib, only_node);
            }
            let only_nib = remaining_untouched.trailing_zeros() as usize;
            collapse_plain_branch_to_sibling(witness, state, slot, info, depth, only_nib)
        }
        _ => {
            if let Some((_, fidx, fnode)) = first_updated.take() {
                patches[fidx].new_ref = encode_built(fnode, scratch)?;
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
    InlineSpan(&'a [u8]),
}

impl<'a> ExtChildSource<'a> {
    #[inline(always)]
    fn child_ref(&self) -> EncodedRef<'a> {
        match *self {
            Self::WitnessExt { child_ref, .. } => child_ref,
            Self::InlineSpan(span) => EncodedRef::Raw(span),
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
            Self::InlineSpan(span) => {
                apply_to_inline(witness, state, span, updates, depth, value_buf, scratch)
            }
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
    if ext_len == 0 || depth + ext_len >= 64 {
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
        return wrap_prefix(depth, ext_path, child_res);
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

    let mut slots = [EncodedRef::Empty; 16];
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
            build_from_updates(&active[start..end], branch_depth + 1, value_buf, scratch)?
        } else {
            BuiltNode::Empty
        };

        if !matches!(built, BuiltNode::Empty) {
            non_empty += 1;
            if non_empty == 1 {
                first_node = Some((nib as u8, built));
            } else {
                if let Some((fnib, fnode)) = first_node.take() {
                    slots[fnib as usize] = encode_built(fnode, scratch)?;
                }
                slots[nib] = encode_built(built, scratch)?;
            }
        }
    }

    let branch_or_collapsed = match (non_empty, first_node) {
        (0, _) => BuiltNode::Empty,
        (1, Some((only_nib, only_node))) => {
            collapse_single_child(branch_depth, only_nib, only_node)?
        }
        _ => {
            let mut payload_len = 17usize;
            for &r in &slots {
                payload_len += r.encoded_len() - 1;
            }
            let mut pos = write_list_header(&mut scratch.bytes, payload_len);
            for &r in &slots {
                pos += write_encoded_ref(&mut scratch.bytes[pos..], r);
            }
            scratch.bytes[pos] = EMPTY_STRING_CODE;
            pos += 1;
            BuiltNode::Branch(finish_buf_ref(&scratch.bytes[..pos]))
        }
    };
    wrap_prefix(depth, common, branch_or_collapsed)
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
        } => Ok(BuiltNode::Extension {
            path: walk::decode_compact_path(compact_path),
            child: EncodedRef::Raw(child),
        }),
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
    let mut patches = [BranchPatch::EMPTY; 16];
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
            build_from_updates(sub, depth + 1, value_buf, scratch)?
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
                patches[patch_count] = BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: EncodedRef::Empty,
                };
                patch_count += 1;
            }
        } else {
            updated_non_empty += 1;
            if updated_non_empty == 1 {
                let idx = patch_count;
                patches[idx] = BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: EncodedRef::Empty,
                };
                patch_count += 1;
                first_updated = Some((nib as u8, idx, child));
            } else {
                if let Some((_, fidx, fnode)) = first_updated.take() {
                    patches[fidx].new_ref = encode_built(fnode, scratch)?;
                }
                let r = encode_built(child, scratch)?;
                patches[patch_count] = BranchPatch {
                    old_off: off as u16,
                    old_len,
                    new_ref: r,
                };
                patch_count += 1;
            }
        }
    }

    let untouched_count = popcnt16(untouched_mask);
    match untouched_count + updated_non_empty {
        0 => Ok(BuiltNode::Empty),
        1 => {
            if let Some((only_nib, _, only_node)) = first_updated {
                return collapse_single_child(depth, only_nib, only_node);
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
            collapse_single_child(depth, only_nib as u8, sibling_built)
        }
        _ => {
            if let Some((_, fidx, fnode)) = first_updated.take() {
                patches[fidx].new_ref = encode_built(fnode, scratch)?;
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
        } => apply_to_extension(
            witness,
            state,
            ExtNode {
                path: walk::decode_compact_path(compact_path),
                child: ExtChildSource::InlineSpan(child),
            },
            updates,
            depth,
            value_buf,
            scratch,
        ),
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
            let mut slots = [EncodedRef::Empty; 16];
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
                    InlineChild::Empty => build_from_updates(sub, depth + 1, value_buf, scratch)?,
                    InlineChild::Inline(s) => {
                        apply_to_inline(witness, state, s, sub, depth + 1, value_buf, scratch)?
                    }
                };
                if !matches!(child, BuiltNode::Empty) {
                    updated_non_empty += 1;
                    if updated_non_empty == 1 {
                        first_updated = Some((nib as u8, child));
                    } else {
                        if let Some((fnib, fnode)) = first_updated.take() {
                            slots[fnib as usize] = encode_built(fnode, scratch)?;
                            encoded_mask |= 1u16 << fnib;
                        }
                        slots[nib] = encode_built(child, scratch)?;
                        encoded_mask |= 1u16 << nib;
                    }
                }
            }

            let untouched_count = popcnt16(untouched_mask);
            match untouched_count + updated_non_empty {
                0 => Ok(BuiltNode::Empty),
                1 => {
                    if let Some((only_nib, only_node)) = first_updated {
                        return collapse_single_child(depth, only_nib, only_node);
                    }
                    let only_nib = untouched_mask.trailing_zeros() as usize;
                    let sibling_built = match children[only_nib] {
                        InlineChild::Empty => unreachable!(),
                        InlineChild::Inline(s) => load_inline_as_built(s)?,
                    };
                    collapse_single_child(depth, only_nib as u8, sibling_built)
                }
                _ => {
                    if let Some((fnib, fnode)) = first_updated.take() {
                        slots[fnib as usize] = encode_built(fnode, scratch)?;
                        encoded_mask |= 1u16 << fnib;
                    }
                    let mut payload_len = 17usize;
                    for nib in 0..16 {
                        if (encoded_mask & (1u16 << nib)) != 0 {
                            payload_len += slots[nib].encoded_len() - 1;
                        } else if (untouched_mask & (1u16 << nib)) != 0 {
                            if let InlineChild::Inline(s) = children[nib] {
                                payload_len += s.len() - 1;
                            }
                        }
                    }
                    let mut pos = write_list_header(&mut scratch.bytes, payload_len);
                    for nib in 0..16 {
                        if (encoded_mask & (1u16 << nib)) != 0 {
                            pos += write_encoded_ref(&mut scratch.bytes[pos..], slots[nib]);
                        } else if (untouched_mask & (1u16 << nib)) != 0 {
                            match children[nib] {
                                InlineChild::Empty => {
                                    scratch.bytes[pos] = EMPTY_STRING_CODE;
                                    pos += 1;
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
    extern crate std;

    use super::*;
    use crate::container::{
        validate_trie_index, TrieIndex, META_KIND_BRANCH, META_KIND_EXT, META_KIND_LEAF,
        META_KIND_SHIFT,
    };
    use crate::resolver::{AccountRoot, WitnessResolver};
    use alloc::{
        collections::{BTreeMap, VecDeque},
        string::String,
        vec,
        vec::Vec,
    };
    use alloy_primitives::{keccak256, map::B256Map};
    use alloy_rlp::Header;
    use alloy_trie::{proof::ProofRetainer, HashBuilder};
    use std::panic::{catch_unwind, AssertUnwindSafe};
    use zeth_mpt::{CachedTrie, DigestResolver};

    struct MapResolver(B256Map<Bytes>);

    impl MapResolver {
        fn from_witness(witness: &[Bytes]) -> Self {
            let mut map = B256Map::with_capacity_and_hasher(witness.len(), Default::default());
            for node in witness {
                map.insert(keccak256(node), node.clone());
            }
            Self(map)
        }
    }

    impl DigestResolver for MapResolver {
        fn resolve(&mut self, digest: &B256) -> Option<&Bytes> {
            self.0.get(digest)
        }
    }

    fn assert_unresolved_node_panic<F: FnOnce()>(f: F, context: &str) {
        let err = catch_unwind(AssertUnwindSafe(f)).expect_err(context);
        let msg = err
            .downcast_ref::<&str>()
            .copied()
            .or_else(|| err.downcast_ref::<String>().map(String::as_str))
            .unwrap_or("");
        assert!(
            msg.contains("MPT: unresolved node access"),
            "{context}: expected unresolved-node panic, got: {msg:?}"
        );
    }

    fn build_bfs_trie_index(pre_root: B256, witness: &[Bytes]) -> (Vec<Bytes>, TrieIndex) {
        if witness.is_empty() || pre_root == EMPTY_ROOT_HASH {
            let idx = TrieIndex {
                account_root_slot: 0,
                node_meta: Vec::new(),
                edges: Vec::new(),
            };
            assert!(validate_trie_index(0, &idx.node_meta, &idx.edges).is_ok());
            return (Vec::new(), idx);
        }
        let mut by_digest = B256Map::with_capacity_and_hasher(witness.len(), Default::default());
        for (i, n) in witness.iter().enumerate() {
            by_digest.insert(keccak256(n), i);
        }
        let Some(&root_raw) = by_digest.get(&pre_root) else {
            let idx = TrieIndex {
                account_root_slot: 0,
                node_meta: Vec::new(),
                edges: Vec::new(),
            };
            assert!(validate_trie_index(0, &idx.node_meta, &idx.edges).is_ok());
            return (Vec::new(), idx);
        };
        let mut reordered = Vec::with_capacity(witness.len());
        let mut digest_to_slot =
            B256Map::with_capacity_and_hasher(witness.len(), Default::default());
        let mut queue = VecDeque::new();
        let mut node_meta = Vec::with_capacity(witness.len());
        let mut edges = Vec::with_capacity(witness.len());

        reordered.push(witness[root_raw].clone());
        digest_to_slot.insert(pre_root, 0u32);
        queue.push_back(0usize);

        let alloc_slot = |d: B256,
                          reordered: &mut Vec<Bytes>,
                          digest_to_slot: &mut B256Map<u32>,
                          queue: &mut VecDeque<usize>|
         -> Option<u32> {
            let &raw = by_digest.get(&d)?;
            if let Some(&slot) = digest_to_slot.get(&d) {
                return Some(slot);
            }
            let slot = reordered.len() as u32;
            reordered.push(witness[raw].clone());
            digest_to_slot.insert(d, slot);
            queue.push_back(slot as usize);
            Some(slot)
        };

        while let Some(slot) = queue.pop_front() {
            let entry = reordered[slot].clone();
            match walk::parse_entry_for_index(&entry).expect("valid indexed witness node") {
                walk::IndexedEntry::Branch { child_digests } => {
                    let off = edges.len() as u64;
                    let mut mask = 0u16;
                    for (nib, child) in child_digests.iter().copied().enumerate() {
                        if let Some(d) = child {
                            if let Some(cs) =
                                alloc_slot(d, &mut reordered, &mut digest_to_slot, &mut queue)
                            {
                                mask |= 1u16 << nib;
                                edges.push(cs + 1);
                            }
                        }
                    }
                    node_meta.push(
                        (META_KIND_BRANCH << META_KIND_SHIFT) | (off << 16) | u64::from(mask),
                    );
                }
                walk::IndexedEntry::Extension { child_digest } => {
                    let child_1 = child_digest
                        .and_then(|d| {
                            alloc_slot(d, &mut reordered, &mut digest_to_slot, &mut queue)
                        })
                        .map_or(0u64, |s| u64::from(s + 1));
                    node_meta.push((META_KIND_EXT << META_KIND_SHIFT) | child_1);
                }
                walk::IndexedEntry::Leaf { .. } => {
                    node_meta.push(META_KIND_LEAF << META_KIND_SHIFT);
                }
            }
        }

        let idx = TrieIndex {
            account_root_slot: 1,
            node_meta,
            edges,
        };
        assert!(validate_trie_index(idx.account_root_slot, &idx.node_meta, &idx.edges).is_ok());
        (reordered, idx)
    }

    type OldOutcome = core::result::Result<(Vec<Option<Vec<u8>>>, B256), ()>;

    fn run_old_zeth_mpt(
        pre_root: B256,
        witness: &[Bytes],
        reads: &[B256],
        mutations: &BTreeMap<B256, Option<Vec<u8>>>,
    ) -> OldOutcome {
        catch_unwind(AssertUnwindSafe(|| {
            let mut map_resolver = MapResolver::from_witness(witness);
            let mut trie =
                CachedTrie::from_resolver_zc(pre_root, &mut map_resolver).map_err(|_| ())?;
            let mut read_vals = Vec::with_capacity(reads.len());
            for k in reads {
                read_vals.push(trie.get(k).map(|v| v.to_vec()));
            }
            for (k, v) in mutations {
                if let Some(bytes) = v {
                    trie.insert_with(k, Bytes::from(bytes.clone()), &mut map_resolver);
                }
            }
            for (k, v) in mutations {
                if v.is_none() {
                    trie.remove_with(k, &mut map_resolver);
                }
            }
            Ok((read_vals, trie.hash()))
        }))
        .unwrap_or(Err(()))
    }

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

    fn encode_hp(nibbles: &[u8], is_leaf: bool) -> Vec<u8> {
        let odd = (nibbles.len() & 1) == 1;
        let flag = (if is_leaf { 2u8 } else { 0u8 }) | u8::from(odd);
        let mut out = Vec::with_capacity(nibbles.len() / 2 + 1);
        if odd {
            out.push((flag << 4) | (nibbles[0] & 0x0f));
            for pair in nibbles[1..].chunks_exact(2) {
                out.push((pair[0] << 4) | (pair[1] & 0x0f));
            }
        } else {
            out.push(flag << 4);
            for pair in nibbles.chunks_exact(2) {
                out.push((pair[0] << 4) | (pair[1] & 0x0f));
            }
        }
        out
    }

    fn key_nibbles_vec(key: &B256, start: usize, end: usize) -> Vec<u8> {
        (start..end).map(|i| walk::key_nibble(key, i)).collect()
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

        // Embedded `< 32`-byte inline leaves and inline extension -> inline branch inside a branch arm.
        let mut ie1 = [0xab; 32];
        ie1[30] = 0x12;
        ie1[31] = 0x30;
        let mut ie2 = ie1;
        ie2[31] = 0x31;
        let mut ie3 = ie1;
        ie3[30] = 0x45;
        let ie_trie = BTreeMap::from([
            (B256::new(ie1), vec![0x01]),
            (B256::new(ie2), vec![0x02]),
            (B256::new(ie3), long_a.clone()),
        ]);
        let (_, ie_witness) = alloy_root_and_witness(&ie_trie);
        assert!(
            ie_witness.iter().any(|entry| match walk::parse_entry_slow(entry) {
                Ok(walk::ParsedEntry::Branch(b)) => b.tags.iter().enumerate().any(|(i, &t)| {
                    if (t & TAG_INLINE_FLAG) == 0 {
                        return false;
                    }
                    let off = b.offsets[i] as usize;
                    let len = (t & !TAG_INLINE_FLAG) as usize;
                    matches!(
                        walk::parse_inline_node(&entry[off..off + len]),
                        Ok(InlineNode::Extension { .. })
                    )
                }),
                _ => false,
            }),
            "fixture must produce a <32B inline extension wrapping an inline branch inside a branch arm"
        );
        assert_mutations_match_alloy(&ie_trie, &[(B256::new(ie1), Some(vec![0x09]))]);
        assert_mutations_match_alloy(&ie_trie, &[(B256::new(ie1), None)]);
        assert_mutations_match_alloy(&ie_trie, &[(B256::new(ie1), None), (B256::new(ie2), None)]);
        let mut ie_split = ie1;
        ie_split[30] = 0x15;
        assert_mutations_match_alloy(&ie_trie, &[(B256::new(ie_split), Some(vec![0x07]))]);
        assert_mutations_match_alloy(&ie_trie, &[(B256::new(ie3), None)]);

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
    fn rejects_empty_update_value() {
        let k = pref_key(&[0x10], 1);
        let mut resolver = WitnessResolver::new(&[], None);
        let mut scratch = AlignedBuf::new();
        let bad = [Update {
            key: k,
            value: Some((0, 0)),
        }];
        assert!(resolver
            .compute_post_root(None, &bad, &[0x01], &mut scratch)
            .is_err());

        let k2 = pref_key(&[0x20], 2);
        let unsorted = [
            Update {
                key: k2,
                value: Some((0, 1)),
            },
            Update {
                key: k,
                value: Some((0, 1)),
            },
        ];
        assert!(resolver
            .compute_post_root(None, &unsorted, &[0x01], &mut scratch)
            .is_err());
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
    }

    #[test]
    fn rejects_overlong_extension_and_depth_64_branch() {
        let k = pref_key(&[0xab; 31], 0xcd);
        let sib1 = Bytes::from(rlp_list(&[rlp_str(&[0x31]), rlp_str(&[0xaa; 40])]));
        let sib2 = Bytes::from(rlp_list(&[rlp_str(&[0x32]), rlp_str(&[0xbb; 40])]));
        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
        br[0] = rlp_str(keccak256(&sib1).as_slice());
        br[1] = rlp_str(keccak256(&sib2).as_slice());
        let branch = Bytes::from(rlp_list(&br));
        let ext64 = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&k, 0, 64), false)),
            rlp_str(keccak256(&branch).as_slice()),
        ]));
        let root = keccak256(&ext64);
        let witness = vec![ext64, branch, sib1, sib2];
        let mut resolver = WitnessResolver::new(&witness, None);
        let AccountRoot::Resolved(root_slot) = resolver.authenticate_account_root(root).unwrap()
        else {
            panic!("expected resolved root");
        };
        let updates = [Update {
            key: k,
            value: Some((0, 40)),
        }];
        let mut scratch = AlignedBuf::new();
        assert_eq!(
            resolver.compute_post_root(Some(root_slot), &updates, &[0xcc; 40], &mut scratch),
            Err(alloy_rlp::Error::UnexpectedLength)
        );

        let final_nib = walk::key_nibble(&k, 63) as usize;
        assert_ne!(final_nib, 0);
        let mut k_arm0 = k;
        k_arm0.0[31] &= 0xf0;
        assert!(k_arm0 < k);

        let first_sib_leaf = Bytes::from(rlp_list(&[rlp_str(&[0x20]), rlp_str(&[0xaa; 40])]));
        let deep_leaf_a = Bytes::from(rlp_list(&[rlp_str(&[0x20]), rlp_str(&[0x11; 40])]));
        let deep_leaf_b = Bytes::from(rlp_list(&[rlp_str(&[0x20]), rlp_str(&[0x22; 40])]));
        let inline_leaf_a = rlp_list(&[rlp_str(&[0x20]), rlp_str(&[0x01])]);
        let inline_leaf_b = rlp_list(&[rlp_str(&[0x20]), rlp_str(&[0x02])]);

        let mut plain_second_items = vec![vec![EMPTY_STRING_CODE]; 17];
        plain_second_items[0] = rlp_str(keccak256(&deep_leaf_a).as_slice());
        plain_second_items[1] = rlp_str(keccak256(&deep_leaf_b).as_slice());
        let plain_second_branch = Bytes::from(rlp_list(&plain_second_items));
        assert!(walk::parse_plain_branch_fast(&plain_second_branch).is_some());

        let mut mixed_second_items = vec![vec![EMPTY_STRING_CODE]; 17];
        mixed_second_items[0] = inline_leaf_a.clone();
        mixed_second_items[1] = rlp_str(keccak256(&deep_leaf_b).as_slice());
        let mixed_second_branch = Bytes::from(rlp_list(&mixed_second_items));
        assert!(walk::parse_plain_branch_fast(&mixed_second_branch).is_none());
        assert!(matches!(
            walk::parse_entry_slow(&mixed_second_branch),
            Ok(walk::ParsedEntry::Branch(_))
        ));

        let mut embedded_second_items = vec![vec![EMPTY_STRING_CODE]; 17];
        embedded_second_items[0] = inline_leaf_a;
        embedded_second_items[1] = inline_leaf_b;
        let embedded_second_branch = rlp_list(&embedded_second_items);
        assert!(embedded_second_branch.len() < 32);
        assert!(matches!(
            walk::parse_inline_node(&embedded_second_branch),
            Ok(InlineNode::Branch { .. })
        ));

        let ext63_hp = rlp_str(&encode_hp(&key_nibbles_vec(&k, 0, 63), false));
        let single_insert = [Update {
            key: k,
            value: Some((0, 40)),
        }];
        let multi_insert = [
            Update {
                key: k_arm0,
                value: Some((0, 40)),
            },
            Update {
                key: k,
                value: Some((40, 80)),
            },
        ];
        let val_buf = [0xcc; 80];

        let cases = [
            (
                "plain",
                rlp_str(keccak256(&plain_second_branch).as_slice()),
                vec![plain_second_branch, deep_leaf_a, deep_leaf_b.clone()],
            ),
            (
                "mixed",
                rlp_str(keccak256(&mixed_second_branch).as_slice()),
                vec![mixed_second_branch, deep_leaf_b],
            ),
            ("embedded", embedded_second_branch, Vec::new()),
        ];

        for (label, second_arm, extra_nodes) in cases {
            let mut first_items = vec![vec![EMPTY_STRING_CODE]; 17];
            first_items[0] = rlp_str(keccak256(&first_sib_leaf).as_slice());
            first_items[final_nib] = second_arm;
            let first_branch = Bytes::from(rlp_list(&first_items));
            let ext63 = Bytes::from(rlp_list(&[
                ext63_hp.clone(),
                rlp_str(keccak256(&first_branch).as_slice()),
            ]));
            let pre_root = keccak256(&ext63);
            let mut witness = vec![ext63, first_branch, first_sib_leaf.clone()];
            witness.extend(extra_nodes);
            let (ordered, valid_idx) = build_bfs_trie_index(pre_root, &witness);

            for (mode, mode_witness, mode_idx) in [
                ("legacy", &witness[..], None),
                ("indexed", &ordered[..], Some(valid_idx)),
            ] {
                for upds in [&single_insert[..], &multi_insert[..]] {
                    let mut resolver = match mode_idx.clone() {
                        Some(idx) => WitnessResolver::new_with_index(mode_witness, idx),
                        None => WitnessResolver::new(mode_witness, None),
                    };
                    let AccountRoot::Resolved(root_slot) = resolver
                        .authenticate_account_root(pre_root)
                        .expect("depth-64 branch fixture root must authenticate")
                    else {
                        panic!("{label}/{mode}: expected resolved root");
                    };
                    assert_eq!(resolver.walk_from_slot(root_slot, &k).unwrap(), None);
                    let res =
                        resolver.compute_post_root(Some(root_slot), upds, &val_buf, &mut scratch);
                    assert_eq!(
                        res,
                        Err(alloy_rlp::Error::UnexpectedLength),
                        "{label}/{mode}: depth-64 branch insertion must return UnexpectedLength"
                    );
                }
            }
        }
    }

    #[test]
    fn rejects_leaf_value_at_256_byte_limit_on_split_and_collapse() {
        let k_a = B256::repeat_byte(0x22);
        let k_b = B256::repeat_byte(0x33);
        let k_c = B256::repeat_byte(0x44);
        let val_small = vec![0xbb; 40];
        let val_small_2 = vec![0xcc; 40];
        let mut scratch = AlignedBuf::new();

        for val_len in [255usize, 256usize] {
            let val_a = vec![0xaa; val_len];
            let leaf_a = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&key_nibbles_vec(&k_a, 0, 64), true)),
                rlp_str(&val_a),
            ]));
            let pre_root = keccak256(&leaf_a);
            let witness = vec![leaf_a];
            let idx = TrieIndex {
                account_root_slot: 1,
                node_meta: vec![META_KIND_LEAF << META_KIND_SHIFT],
                edges: Vec::new(),
            };
            assert!(validate_trie_index(idx.account_root_slot, &idx.node_meta, &idx.edges).is_ok());

            let split_updates = [Update {
                key: k_b,
                value: Some((0, val_small.len() as u32)),
            }];
            let stock_muts = BTreeMap::from([(k_b, Some(val_small.clone()))]);
            let stock_res = run_old_zeth_mpt(pre_root, &witness, &[k_b, k_a], &stock_muts);

            for mode_idx in [None, Some(idx.clone())] {
                let mut resolver = match mode_idx {
                    Some(i) => WitnessResolver::new_with_index(&witness, i),
                    None => WitnessResolver::new(&witness, None),
                };
                let AccountRoot::Resolved(root_slot) =
                    resolver.authenticate_account_root(pre_root).unwrap()
                else {
                    panic!("expected resolved root");
                };
                assert_eq!(resolver.walk_from_slot(root_slot, &k_b).unwrap(), None);
                let (slot, range) = resolver.walk_from_slot(root_slot, &k_a).unwrap().unwrap();
                assert_eq!(resolver.entry(slot)[range].len(), val_len);

                let got = resolver.compute_post_root(
                    Some(root_slot),
                    &split_updates,
                    &val_small,
                    &mut scratch,
                );
                if val_len < MAX_STR_ITEM_LEN {
                    let (_, expected_root) = stock_res.as_ref().expect("255B split matches stock");
                    assert_eq!(got.unwrap(), *expected_root);
                } else {
                    assert_eq!(got, Err(alloy_rlp::Error::UnexpectedLength));
                    assert!(stock_res.is_err());
                }
            }

            let delete_miss_updates = [Update {
                key: k_b,
                value: None,
            }];
            let (stock_miss_reads, stock_miss_root) =
                run_old_zeth_mpt(pre_root, &witness, &[k_b], &BTreeMap::from([(k_b, None)]))
                    .expect("stock retains root on deletion miss at 255B and 256B");
            assert_eq!(stock_miss_reads, vec![None]);
            assert_eq!(stock_miss_root, pre_root);

            for mode_idx in [None, Some(idx)] {
                let mut resolver = match mode_idx {
                    Some(i) => WitnessResolver::new_with_index(&witness, i),
                    None => WitnessResolver::new(&witness, None),
                };
                let AccountRoot::Resolved(root_slot) =
                    resolver.authenticate_account_root(pre_root).unwrap()
                else {
                    panic!("expected resolved root");
                };
                assert_eq!(resolver.walk_from_slot(root_slot, &k_b), Ok(None));

                let got = resolver.compute_post_root(
                    Some(root_slot),
                    &delete_miss_updates,
                    &[],
                    &mut scratch,
                );
                if val_len < MAX_STR_ITEM_LEN {
                    assert_eq!(got, Ok(pre_root));
                } else {
                    assert_eq!(got, Err(alloy_rlp::Error::UnexpectedLength));
                }
            }

            if val_len == 256 {
                let multi_buf = [val_small.as_slice(), val_small_2.as_slice()].concat();
                let multi_updates = [
                    Update {
                        key: k_b,
                        value: Some((0, val_small.len() as u32)),
                    },
                    Update {
                        key: k_c,
                        value: Some((val_small.len() as u32, multi_buf.len() as u32)),
                    },
                ];
                let mut resolver = WitnessResolver::new(&witness, None);
                let AccountRoot::Resolved(root_slot) =
                    resolver.authenticate_account_root(pre_root).unwrap()
                else {
                    panic!("expected resolved root");
                };
                assert_eq!(
                    resolver.compute_post_root(
                        Some(root_slot),
                        &multi_updates,
                        &multi_buf,
                        &mut scratch,
                    ),
                    Err(alloy_rlp::Error::UnexpectedLength)
                );
            }
        }

        let leaf_del = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&k_a, 1, 64), true)),
            rlp_str(&val_small),
        ]));
        for val_len in [255usize, 256usize] {
            let val_sib = vec![0xdd; val_len];
            let leaf_sib = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&key_nibbles_vec(&k_c, 1, 64), true)),
                rlp_str(&val_sib),
            ]));
            let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
            br[2] = rlp_str(keccak256(&leaf_del).as_slice());
            br[4] = rlp_str(keccak256(&leaf_sib).as_slice());
            let root_br = Bytes::from(rlp_list(&br));
            let pre_root = keccak256(&root_br);
            let witness = vec![root_br, leaf_del.clone(), leaf_sib];
            let (ordered, valid_idx) = build_bfs_trie_index(pre_root, &witness);

            let del_a = [Update {
                key: k_a,
                value: None,
            }];
            let stock_muts = BTreeMap::from([(k_a, None)]);
            let stock_res = run_old_zeth_mpt(pre_root, &witness, &[k_a, k_c], &stock_muts);

            for (mode_witness, mode_idx) in [(&witness[..], None), (&ordered[..], Some(valid_idx))]
            {
                let mut resolver = match mode_idx {
                    Some(i) => WitnessResolver::new_with_index(mode_witness, i),
                    None => WitnessResolver::new(mode_witness, None),
                };
                let AccountRoot::Resolved(root_slot) =
                    resolver.authenticate_account_root(pre_root).unwrap()
                else {
                    panic!("expected resolved root");
                };
                assert!(resolver.walk_from_slot(root_slot, &k_a).unwrap().is_some());
                let (slot, range) = resolver.walk_from_slot(root_slot, &k_c).unwrap().unwrap();
                assert_eq!(resolver.entry(slot)[range].len(), val_len);

                let got = resolver.compute_post_root(Some(root_slot), &del_a, &[], &mut scratch);
                if val_len < MAX_STR_ITEM_LEN {
                    let (_, expected_root) =
                        stock_res.as_ref().expect("255B collapse matches stock");
                    assert_eq!(got.unwrap(), *expected_root);
                } else {
                    assert_eq!(got, Err(alloy_rlp::Error::UnexpectedLength));
                    assert!(stock_res.is_err());
                }
            }
        }

        let leaf_keep = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&k_b, 1, 64), true)),
            rlp_str(&val_small_2),
        ]));
        let leaf_big_opaque = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&k_c, 1, 64), true)),
            rlp_str(&vec![0xee; 256]),
        ]));
        let mut br3 = vec![vec![EMPTY_STRING_CODE]; 17];
        br3[2] = rlp_str(keccak256(&leaf_del).as_slice());
        br3[3] = rlp_str(keccak256(&leaf_keep).as_slice());
        br3[4] = rlp_str(keccak256(&leaf_big_opaque).as_slice());
        let root_br3 = Bytes::from(rlp_list(&br3));
        let pre_root3 = keccak256(&root_br3);
        let witness_omitted = vec![root_br3, leaf_del, leaf_keep];
        let (ordered3, idx3) = build_bfs_trie_index(pre_root3, &witness_omitted);
        let del_a = [Update {
            key: k_a,
            value: None,
        }];
        let (_, expected_opaque_root) = run_old_zeth_mpt(
            pre_root3,
            &witness_omitted,
            &[k_a],
            &BTreeMap::from([(k_a, None)]),
        )
        .expect("opaque untouched 256B sibling must stay accepted by stock");
        for (mode_witness, mode_idx) in [(&witness_omitted[..], None), (&ordered3[..], Some(idx3))]
        {
            let mut resolver = match mode_idx {
                Some(i) => WitnessResolver::new_with_index(mode_witness, i),
                None => WitnessResolver::new(mode_witness, None),
            };
            let AccountRoot::Resolved(root_slot) =
                resolver.authenticate_account_root(pre_root3).unwrap()
            else {
                panic!("expected resolved root");
            };
            assert_eq!(
                resolver
                    .compute_post_root(Some(root_slot), &del_a, &[], &mut scratch)
                    .unwrap(),
                expected_opaque_root
            );
        }

        let mut empty_resolver = WitnessResolver::new(&[], None);
        let oversized_insert = [Update {
            key: k_b,
            value: Some((0, 256)),
        }];
        assert_eq!(
            empty_resolver.compute_post_root(None, &oversized_insert, &[0xee; 256], &mut scratch),
            Err(alloy_rlp::Error::UnexpectedLength)
        );
    }

    #[test]
    fn mixed_branch_collapse_rejects_omitted_hashed_survivor() {
        let mut ie1_raw = [0xab; 32];
        ie1_raw[30] = 0x12;
        ie1_raw[31] = 0x30;
        let mut ie2_raw = ie1_raw;
        ie2_raw[31] = 0x31;
        let mut ie3_raw = ie1_raw;
        ie3_raw[30] = 0x45;
        let ie1 = B256::new(ie1_raw);
        let ie2 = B256::new(ie2_raw);
        let ie3 = B256::new(ie3_raw);
        let val_ie3 = vec![0x55; 48];

        let ie_trie =
            BTreeMap::from([(ie1, vec![0x01]), (ie2, vec![0x02]), (ie3, val_ie3.clone())]);
        let (pre_root, full_witness) = alloy_root_and_witness(&ie_trie);
        let ie3_leaf = rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&ie3, 61, 64), true)),
            rlp_str(&val_ie3),
        ]);
        let ie3_hash = keccak256(&ie3_leaf);
        let pruned_witness: Vec<Bytes> = full_witness
            .iter()
            .filter(|n| keccak256(n) != ie3_hash)
            .cloned()
            .collect();
        assert_eq!(pruned_witness.len() + 1, full_witness.len());

        let (ordered_pruned, pruned_idx) = build_bfs_trie_index(pre_root, &pruned_witness);
        assert_eq!(pruned_idx.branch_child(1, 4), 0);

        let delete_both = [
            Update {
                key: ie1,
                value: None,
            },
            Update {
                key: ie2,
                value: None,
            },
        ];

        for (label, mode_witness, mode_idx) in [
            ("legacy", &pruned_witness[..], None),
            ("indexed", &ordered_pruned[..], Some(pruned_idx)),
        ] {
            let mut resolver = match mode_idx {
                Some(idx) => WitnessResolver::new_with_index(mode_witness, idx),
                None => WitnessResolver::new(mode_witness, None),
            };
            let AccountRoot::Resolved(root_slot) = resolver
                .authenticate_account_root(pre_root)
                .expect("mixed branch root must authenticate")
            else {
                panic!("{label}: expected resolved root");
            };
            let (s1, r1) = resolver.walk_from_slot(root_slot, &ie1).unwrap().unwrap();
            assert_eq!(&resolver.entry(s1)[r1], &[0x01]);
            let (s2, r2) = resolver.walk_from_slot(root_slot, &ie2).unwrap().unwrap();
            assert_eq!(&resolver.entry(s2)[r2], &[0x02]);

            let mut scratch = AlignedBuf::new();
            assert_unresolved_node_panic(
                || {
                    let _ = resolver.compute_post_root(
                        Some(root_slot),
                        &delete_both,
                        &[],
                        &mut scratch,
                    );
                },
                label,
            );
        }

        let delete_map = BTreeMap::from([(ie1, None), (ie2, None)]);
        let (_, expected_stock_root) =
            run_old_zeth_mpt(pre_root, &full_witness, &[ie1, ie2], &delete_map)
                .expect("stock zeth-mpt accepts complete mixed-branch witness");
        let (ordered_full, full_idx) = build_bfs_trie_index(pre_root, &full_witness);
        for (mode_witness, mode_idx) in [
            (&full_witness[..], None),
            (&ordered_full[..], Some(full_idx)),
        ] {
            let mut resolver = match mode_idx {
                Some(idx) => WitnessResolver::new_with_index(mode_witness, idx),
                None => WitnessResolver::new(mode_witness, None),
            };
            let AccountRoot::Resolved(root_slot) =
                resolver.authenticate_account_root(pre_root).unwrap()
            else {
                panic!("expected resolved root");
            };
            assert!(resolver.walk_from_slot(root_slot, &ie1).unwrap().is_some());
            assert!(resolver.walk_from_slot(root_slot, &ie2).unwrap().is_some());
            let mut scratch = AlignedBuf::new();
            assert_eq!(
                resolver
                    .compute_post_root(Some(root_slot), &delete_both, &[], &mut scratch)
                    .unwrap(),
                expected_stock_root
            );
        }
    }

    #[test]
    fn rejects_following_missing_indexed_extension_child() {
        let leaf_a = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&[0x0; 61], true)),
            rlp_str(&[0xaa; 40]),
        ]));
        let leaf_b = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&[0x1; 61], true)),
            rlp_str(&[0xbb; 40]),
        ]));
        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
        br[0] = rlp_str(keccak256(&leaf_a).as_slice());
        br[1] = rlp_str(keccak256(&leaf_b).as_slice());
        let omitted_branch = Bytes::from(rlp_list(&br));

        let root_ext = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&[0x1, 0x2], false)),
            rlp_str(keccak256(&omitted_branch).as_slice()),
        ]));
        let pre_root = keccak256(&root_ext);
        let witness = vec![root_ext];
        let idx = TrieIndex {
            account_root_slot: 1,
            node_meta: vec![META_KIND_EXT << META_KIND_SHIFT],
            edges: Vec::new(),
        };
        assert!(validate_trie_index(idx.account_root_slot, &idx.node_meta, &idx.edges).is_ok());
        assert_eq!(idx.ext_child(0), 0);

        let divergent_key = pref_key(&[0x13], 0x01);
        let matching_key = pref_key(&[0x12], 0x01);
        let matching_insert = [Update {
            key: matching_key,
            value: Some((0, 40)),
        }];

        for (label, mode_idx) in [("indexed", Some(idx)), ("legacy", None)] {
            let mut div_resolver = match mode_idx.clone() {
                Some(i) => WitnessResolver::new_with_index(&witness, i),
                None => WitnessResolver::new(&witness, None),
            };
            let AccountRoot::Resolved(div_root) =
                div_resolver.authenticate_account_root(pre_root).unwrap()
            else {
                panic!("{label}: expected resolved root");
            };
            assert_eq!(
                div_resolver
                    .walk_from_slot(div_root, &divergent_key)
                    .unwrap(),
                None
            );

            let mut read_resolver = match mode_idx.clone() {
                Some(i) => WitnessResolver::new_with_index(&witness, i),
                None => WitnessResolver::new(&witness, None),
            };
            let AccountRoot::Resolved(read_root) =
                read_resolver.authenticate_account_root(pre_root).unwrap()
            else {
                panic!("{label}: expected resolved root");
            };
            assert_unresolved_node_panic(
                || {
                    let _ = read_resolver.walk_from_slot(read_root, &matching_key);
                },
                label,
            );

            let mut ins_resolver = match mode_idx {
                Some(i) => WitnessResolver::new_with_index(&witness, i),
                None => WitnessResolver::new(&witness, None),
            };
            let AccountRoot::Resolved(ins_root) =
                ins_resolver.authenticate_account_root(pre_root).unwrap()
            else {
                panic!("{label}: expected resolved root");
            };
            let mut scratch = AlignedBuf::new();
            assert_unresolved_node_panic(
                || {
                    let _ = ins_resolver.compute_post_root(
                        Some(ins_root),
                        &matching_insert,
                        &[0xcc; 40],
                        &mut scratch,
                    );
                },
                label,
            );
        }
    }

    #[test]
    fn rejects_overlong_untouched_sibling_collapse() {
        let k_del = pref_key(&[0x10], 1);
        let leaf_del = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&k_del, 1, 64), true)),
            rlp_str(&[0xaa; 40]),
        ]));
        // Untouched sibling leaf has 64 nibbles at depth 1 (total 65 on collapse).
        let overlong_sib = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&[0x2; 64], true)),
            rlp_str(&[0xbb; 40]),
        ]));
        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
        br[1] = rlp_str(keccak256(&leaf_del).as_slice());
        br[2] = rlp_str(keccak256(&overlong_sib).as_slice());
        let root_br = Bytes::from(rlp_list(&br));
        let root = keccak256(&root_br);
        let witness = vec![root_br, leaf_del, overlong_sib];
        let mut resolver = WitnessResolver::new(&witness, None);
        let AccountRoot::Resolved(root_slot) = resolver.authenticate_account_root(root).unwrap()
        else {
            panic!("expected resolved root");
        };
        let del = [Update {
            key: k_del,
            value: None,
        }];
        let mut scratch = AlignedBuf::new();
        assert!(resolver
            .compute_post_root(Some(root_slot), &del, &[], &mut scratch)
            .is_err());

        // Untouched extension sibling at depth 2 with 62 nibbles (total 64 after collapse + wrap).
        let mut k_del2 = k_del;
        k_del2.0[0] = 0x51;
        let leaf_del2 = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&key_nibbles_vec(&k_del2, 2, 64), true)),
            rlp_str(&[0xaa; 40]),
        ]));
        let overlong_ext = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&[0x3; 62], false)),
            rlp_str(B256::repeat_byte(0x99).as_slice()),
        ]));
        let mut br2 = vec![vec![EMPTY_STRING_CODE]; 17];
        br2[1] = rlp_str(keccak256(&leaf_del2).as_slice());
        br2[2] = rlp_str(keccak256(&overlong_ext).as_slice());
        let child_br = Bytes::from(rlp_list(&br2));
        let top_ext = Bytes::from(rlp_list(&[
            rlp_str(&encode_hp(&[0x5], false)),
            rlp_str(keccak256(&child_br).as_slice()),
        ]));
        let root2 = keccak256(&top_ext);
        let witness2 = vec![top_ext, child_br, leaf_del2, overlong_ext];
        let mut resolver2 = WitnessResolver::new(&witness2, None);
        let AccountRoot::Resolved(root_slot2) = resolver2.authenticate_account_root(root2).unwrap()
        else {
            panic!("expected resolved root");
        };
        let del2 = [Update {
            key: k_del2,
            value: None,
        }];
        assert!(resolver2
            .compute_post_root(Some(root_slot2), &del2, &[], &mut scratch)
            .is_err());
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
            assert!(resolver.authenticate_account_root(pre_root).is_err());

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

    mod soundness_fuzz {
        use super::*;

        struct Rng(u64);

        impl Rng {
            fn next_u64(&mut self) -> u64 {
                let mut x = self.0;
                x ^= x >> 12;
                x ^= x << 25;
                x ^= x >> 27;
                self.0 = x;
                x.wrapping_mul(0x2545_f491_4f6c_dd1d)
            }

            fn range(&mut self, n: usize) -> usize {
                (self.next_u64() as usize) % n
            }

            fn b256(&mut self) -> B256 {
                let mut out = [0u8; 32];
                for chunk in out.chunks_exact_mut(8) {
                    chunk.copy_from_slice(&self.next_u64().to_le_bytes());
                }
                B256::new(out)
            }

            fn bytes(&mut self, len: usize) -> Vec<u8> {
                let mut out = Vec::with_capacity(len);
                while out.len() < len {
                    let w = self.next_u64().to_le_bytes();
                    let take = (len - out.len()).min(8);
                    out.extend_from_slice(&w[..take]);
                }
                out
            }
        }

        fn key_with_prefix(rng: &mut Rng, prefix: &[u8]) -> B256 {
            let mut k = rng.b256();
            for (i, &nib) in prefix.iter().enumerate() {
                let b = &mut k.0[i / 2];
                if i % 2 == 0 {
                    *b = (nib << 4) | (*b & 0x0f);
                } else {
                    *b = (*b & 0xf0) | (nib & 0x0f);
                }
            }
            k
        }

        fn alloy_partial_witness(
            entries: &BTreeMap<B256, Vec<u8>>,
            targets: &[B256],
        ) -> (B256, Vec<Bytes>) {
            if entries.is_empty() {
                return (EMPTY_ROOT_HASH, Vec::new());
            }
            let mut nib_targets: Vec<Nibbles> = targets.iter().map(Nibbles::unpack).collect();
            nib_targets.sort_unstable();
            nib_targets.dedup();
            let mut hb =
                HashBuilder::default().with_proof_retainer(ProofRetainer::new(nib_targets));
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

        type NewOutcome = core::result::Result<(Vec<Option<Vec<u8>>>, B256, Vec<Bytes>), ()>;

        fn run_new_with_touched(
            pre_root: B256,
            witness: &[Bytes],
            index: Option<TrieIndex>,
            reads: &[B256],
            mutations: &BTreeMap<B256, Option<Vec<u8>>>,
        ) -> NewOutcome {
            catch_unwind(AssertUnwindSafe(|| {
                let mut resolver = match index {
                    Some(idx) => WitnessResolver::new_with_index(witness, idx),
                    None => WitnessResolver::new(witness, None),
                };
                let root_slot = match resolver
                    .authenticate_account_root(pre_root)
                    .map_err(|_| ())?
                {
                    AccountRoot::Empty => None,
                    AccountRoot::Unresolved(r) => {
                        if !reads.is_empty() || !mutations.is_empty() {
                            return Err(());
                        }
                        return Ok((Vec::new(), r, resolver.touched_witness_nodes()));
                    }
                    AccountRoot::Resolved(slot) => Some(slot),
                };
                let mut read_vals = Vec::with_capacity(reads.len());
                for k in reads {
                    let got = match root_slot {
                        None => None,
                        Some(s) => resolver
                            .walk_from_slot(s, k)
                            .map_err(|_| ())?
                            .map(|(slot, range)| resolver.entry(slot)[range].to_vec()),
                    };
                    read_vals.push(got);
                }
                let mut value_buf = Vec::new();
                let mut updates = Vec::with_capacity(mutations.len());
                for (k, v) in mutations {
                    let span = v.as_ref().map(|bytes| {
                        let start = value_buf.len() as u32;
                        value_buf.extend_from_slice(bytes);
                        (start, value_buf.len() as u32)
                    });
                    updates.push(Update {
                        key: *k,
                        value: span,
                    });
                }
                let mut scratch = AlignedBuf::new();
                let root = resolver
                    .compute_post_root(root_slot, &updates, &value_buf, &mut scratch)
                    .map_err(|_| ())?;
                Ok((read_vals, root, resolver.touched_witness_nodes()))
            }))
            .unwrap_or(Err(()))
        }

        #[derive(Default, Clone, Copy)]
        struct FamilyStats {
            trials: usize,
            accepted: usize,
            rejected: usize,
        }

        #[derive(Default)]
        struct FuzzStats {
            base_cases: usize,
            valid_runs: usize,
            swap_indexed: FamilyStats,
            swap_foreign_legacy: FamilyStats,
            wrong_edge_swap_indexed: FamilyStats,
            corrupt_byte_legacy: FamilyStats,
            missing_touched_legacy: FamilyStats,
            extra_node_legacy: FamilyStats,
            r3_ext_to_leaf: FamilyStats,
            r3_inline_ext_arm: FamilyStats,
            canonical_malformed_neighbour: FamilyStats,
            leaf_256_boundary: FamilyStats,
        }

        impl FuzzStats {
            fn families(&self) -> [(&'static str, FamilyStats); 10] {
                [
                    ("swap_indexed", self.swap_indexed),
                    ("swap_foreign_legacy", self.swap_foreign_legacy),
                    ("wrong_edge_swap_indexed", self.wrong_edge_swap_indexed),
                    ("corrupt_byte_legacy", self.corrupt_byte_legacy),
                    ("missing_touched_legacy", self.missing_touched_legacy),
                    ("extra_node_legacy", self.extra_node_legacy),
                    ("r3_ext_to_leaf", self.r3_ext_to_leaf),
                    ("r3_inline_ext_arm", self.r3_inline_ext_arm),
                    (
                        "canonical_malformed_neighbour",
                        self.canonical_malformed_neighbour,
                    ),
                    ("leaf_256_boundary", self.leaf_256_boundary),
                ]
            }

            fn totals(&self) -> FamilyStats {
                let mut total = FamilyStats::default();
                for (_, fam) in self.families() {
                    total.trials += fam.trials;
                    total.accepted += fam.accepted;
                    total.rejected += fam.rejected;
                }
                total
            }
        }

        fn assert_subset_of_witness(trimmed: &[Bytes], full: &[Bytes], label: &str) {
            let mut remaining = vec![true; full.len()];
            for node in trimmed {
                let pos = full
                    .iter()
                    .enumerate()
                    .find(|&(i, cand)| remaining[i] && cand == node)
                    .map(|(i, _)| i);
                let Some(idx) = pos else {
                    panic!(
                        "{label}: trimmed witness contained a node absent from original witness"
                    );
                };
                remaining[idx] = false;
            }
        }

        fn check_soundness_mutation(
            pre_root: B256,
            witness: &[Bytes],
            index: Option<TrieIndex>,
            reads: &[B256],
            mutations: &BTreeMap<B256, Option<Vec<u8>>>,
            family: &mut FamilyStats,
            label: &str,
        ) -> bool {
            family.trials += 1;
            match run_new_with_touched(pre_root, witness, index, reads, mutations) {
                Err(()) => {
                    family.rejected += 1;
                    false
                }
                Ok((reads_out, post_root, trimmed)) => {
                    assert_subset_of_witness(&trimmed, witness, label);
                    let old = run_old_zeth_mpt(pre_root, &trimmed, reads, mutations);
                    assert_eq!(
                        old,
                        Ok((reads_out, post_root)),
                        "{label}: new code accepted witness that stock zeth-mpt rejected or mismatched after trimming to {} touched nodes",
                        trimmed.len()
                    );
                    family.accepted += 1;
                    true
                }
            }
        }

        struct BaseCase {
            initial: BTreeMap<B256, Vec<u8>>,
            reads: Vec<B256>,
            mutations: BTreeMap<B256, Option<Vec<u8>>>,
            partial: bool,
        }

        fn generate_base_case(rng: &mut Rng, case_idx: usize) -> BaseCase {
            let mut initial = BTreeMap::new();
            let mut reads = Vec::new();
            let mut mutations = BTreeMap::new();
            let mut partial = false;

            match case_idx % 20 {
                0..=7 => {
                    let shared_len = if rng.range(3) == 0 {
                        1 + rng.range(8)
                    } else {
                        0
                    };
                    let mut prefix = Vec::with_capacity(shared_len);
                    for _ in 0..shared_len {
                        prefix.push((rng.next_u64() & 0xf) as u8);
                    }
                    let mut pool = Vec::with_capacity(14);
                    for _ in 0..10 {
                        let k = if !prefix.is_empty() && rng.range(3) != 0 {
                            key_with_prefix(rng, &prefix)
                        } else {
                            rng.b256()
                        };
                        pool.push(k);
                    }
                    let init_n = rng.range(10);
                    for _ in 0..init_n {
                        let k = pool[rng.range(pool.len())];
                        let vlen = if rng.range(3) == 0 {
                            1 + rng.range(8)
                        } else {
                            32 + rng.range(40)
                        };
                        initial.insert(k, rng.bytes(vlen));
                    }
                    for _ in 0..rng.range(5) {
                        reads.push(pool[rng.range(pool.len())]);
                    }
                    for _ in 0..rng.range(6) {
                        let k = pool[rng.range(pool.len())];
                        if rng.range(3) == 0 {
                            mutations.insert(k, None);
                        } else {
                            let vlen = if rng.range(3) == 0 {
                                1 + rng.range(8)
                            } else {
                                32 + rng.range(40)
                            };
                            mutations.insert(k, Some(rng.bytes(vlen)));
                        }
                    }
                }
                8..=12 => {
                    let ext_len = 1 + rng.range(5);
                    let mut prefix = Vec::with_capacity(ext_len + 2);
                    for _ in 0..ext_len {
                        prefix.push((rng.next_u64() & 0xf) as u8);
                    }
                    let nib_a = (rng.next_u64() & 0xf) as u8;
                    let nib_b = (nib_a + 1 + (rng.range(15) as u8)) & 0xf;
                    prefix.push(nib_a);
                    let k_a = key_with_prefix(rng, &prefix);
                    prefix.pop();
                    prefix.push(nib_b);
                    let k_b = key_with_prefix(rng, &prefix);
                    let k_c = if rng.range(2) == 0 {
                        let sub_ext = (rng.next_u64() & 0xf) as u8;
                        prefix.push(sub_ext);
                        let sub_a = (rng.next_u64() & 0xf) as u8;
                        let sub_b = (sub_a + 1 + (rng.range(15) as u8)) & 0xf;
                        prefix.push(sub_a);
                        let k_b2 = key_with_prefix(rng, &prefix);
                        prefix.pop();
                        prefix.push(sub_b);
                        let k_c = key_with_prefix(rng, &prefix);
                        initial.insert(k_b2, rng.bytes(36));
                        Some(k_c)
                    } else {
                        None
                    };
                    initial.insert(k_a, rng.bytes(36));
                    if let Some(kc) = k_c {
                        initial.insert(kc, rng.bytes(36));
                    } else {
                        initial.insert(k_b, rng.bytes(36));
                    }
                    reads.push(k_a);
                    reads.push(rng.b256());
                    mutations.insert(k_a, None);
                    if rng.range(3) == 0 {
                        if let Some(kc) = k_c {
                            mutations.insert(kc, None);
                        }
                    }
                    if rng.range(3) == 0 {
                        mutations.insert(rng.b256(), Some(rng.bytes(36)));
                    }
                }
                13..=16 => {
                    let shared_len = 58 + rng.range(5);
                    let mut prefix = Vec::with_capacity(shared_len + 1);
                    for _ in 0..shared_len {
                        prefix.push((rng.next_u64() & 0xf) as u8);
                    }
                    let mut keys = Vec::new();
                    let base_nib = (rng.next_u64() & 0xf) as u8;
                    for d in 0..5u8 {
                        prefix.push((base_nib + d) & 0xf);
                        keys.push(key_with_prefix(rng, &prefix));
                        prefix.pop();
                    }
                    let init_n = 2 + rng.range(4);
                    for k in keys.iter().take(init_n) {
                        let len = 1 + rng.range(4);
                        initial.insert(*k, rng.bytes(len));
                    }
                    let outside = rng.b256();
                    if rng.range(2) == 0 {
                        initial.insert(outside, rng.bytes(40));
                    }
                    reads.push(keys[rng.range(keys.len())]);
                    reads.push(outside);
                    for _ in 0..=rng.range(3) {
                        let k = if rng.range(4) == 0 {
                            outside
                        } else {
                            keys[rng.range(keys.len())]
                        };
                        match rng.range(3) {
                            0 => {
                                mutations.insert(k, None);
                            }
                            1 => {
                                let len = 1 + rng.range(4);
                                mutations.insert(k, Some(rng.bytes(len)));
                            }
                            _ => {
                                let len = 34 + rng.range(16);
                                mutations.insert(k, Some(rng.bytes(len)));
                            }
                        }
                    }
                }
                17 => {
                    reads.push(rng.b256());
                    for _ in 0..rng.range(4) {
                        let k = rng.b256();
                        let v = if rng.range(3) != 0 {
                            let len = 1 + rng.range(40);
                            Some(rng.bytes(len))
                        } else {
                            None
                        };
                        mutations.insert(k, v);
                    }
                }
                18 => {
                    let k1 = rng.b256();
                    initial.insert(k1, rng.bytes(36));
                    reads.push(k1);
                    let target = if rng.range(2) == 0 { k1 } else { rng.b256() };
                    let v = (rng.range(2) == 0).then(|| rng.bytes(36));
                    mutations.insert(target, v);
                }
                _ => {
                    let mut pool = Vec::with_capacity(8);
                    for _ in 0..8 {
                        pool.push(rng.b256());
                    }
                    for &k in &pool {
                        initial.insert(k, rng.bytes(36));
                    }
                    reads.push(pool[0]);
                    reads.push(pool[1]);
                    mutations.insert(pool[0], Some(rng.bytes(36)));
                    if rng.range(2) == 0 {
                        mutations.insert(pool[2], Some(rng.bytes(36)));
                    }
                    partial = true;
                }
            }

            BaseCase {
                initial,
                reads,
                mutations,
                partial,
            }
        }

        fn swap_two_valid_edges(rng: &mut Rng, valid_idx: &TrieIndex) -> Option<TrieIndex> {
            let edge_count = valid_idx.edges.len();
            if edge_count < 2 {
                return None;
            }
            let e1 = rng.range(edge_count);
            let e2 = (e1 + 1 + rng.range(edge_count - 1)) % edge_count;
            if valid_idx.edges[e1] != valid_idx.edges[e2] {
                let mut cand = valid_idx.clone();
                cand.edges.swap(e1, e2);
                if validate_trie_index(cand.account_root_slot, &cand.node_meta, &cand.edges).is_ok()
                {
                    return Some(cand);
                }
            }
            for &meta in &valid_idx.node_meta {
                if (meta >> META_KIND_SHIFT) != META_KIND_BRANCH {
                    continue;
                }
                let mask = (meta & 0xffff) as u16;
                let count = popcnt16(mask);
                if count < 2 {
                    continue;
                }
                let off = ((meta >> 16) & 0xffff_ffff) as usize;
                let a = rng.range(count);
                let b = (a + 1 + rng.range(count - 1)) % count;
                if valid_idx.edges[off + a] != valid_idx.edges[off + b] {
                    let mut cand = valid_idx.clone();
                    cand.edges.swap(off + a, off + b);
                    if validate_trie_index(cand.account_root_slot, &cand.node_meta, &cand.edges)
                        .is_ok()
                    {
                        return Some(cand);
                    }
                }
            }
            None
        }

        fn run_r3_ext_to_leaf_mutation(rng: &mut Rng, stats: &mut FuzzStats, case_idx: usize) {
            let n1 = rng.range(16) as u8;
            let n2 = (n1 + 1 + (rng.range(15) as u8)) & 0xf;
            let sub_a = rng.range(16) as u8;
            let sub_b = (sub_a + 1 + (rng.range(15) as u8)) & 0xf;
            let ext_nib = rng.range(16) as u8;
            let div_nib = (ext_nib + 1 + (rng.range(15) as u8)) & 0xf;

            let mut k1 = rng.b256();
            k1.0[0] = (n1 << 4) | sub_a;
            let mut k_other = rng.b256();
            k_other.0[0] = (n1 << 4) | sub_b;
            let mut k2 = rng.b256();
            k2.0[0] = (n2 << 4) | div_nib;

            let leaf_l = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&key_nibbles_vec(&k1, 2, 64), true)),
                rlp_str(&rng.bytes(36)),
            ]));
            let leaf_other = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&key_nibbles_vec(&k_other, 2, 64), true)),
                rlp_str(&rng.bytes(36)),
            ]));
            let leaf_l_hash = keccak256(&leaf_l);
            let mut sub_br = vec![vec![EMPTY_STRING_CODE]; 17];
            sub_br[sub_a as usize] = rlp_str(leaf_l_hash.as_slice());
            sub_br[sub_b as usize] = rlp_str(keccak256(&leaf_other).as_slice());
            let sub_branch = Bytes::from(rlp_list(&sub_br));
            let bad_ext = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&[ext_nib], false)),
                rlp_str(leaf_l_hash.as_slice()),
            ]));
            let mut top = vec![vec![EMPTY_STRING_CODE]; 17];
            top[n1 as usize] = rlp_str(keccak256(&sub_branch).as_slice());
            top[n2 as usize] = rlp_str(keccak256(&bad_ext).as_slice());
            let root_branch = Bytes::from(rlp_list(&top));
            let pre_root = keccak256(&root_branch);
            let witness = vec![root_branch, sub_branch, bad_ext, leaf_other, leaf_l];

            let (r0, r1) = if n1 < n2 { (2, 3) } else { (3, 2) };
            let (s0, s1) = if sub_b < sub_a { (4, 5) } else { (5, 4) };
            let make_idx = |ext_child: u64| {
                let idx = TrieIndex {
                    account_root_slot: 1,
                    node_meta: vec![
                        (META_KIND_BRANCH << META_KIND_SHIFT)
                            | u64::from((1u16 << n1) | (1u16 << n2)),
                        (META_KIND_BRANCH << META_KIND_SHIFT)
                            | (2u64 << 16)
                            | u64::from((1u16 << sub_a) | (1u16 << sub_b)),
                        (META_KIND_EXT << META_KIND_SHIFT) | ext_child,
                        META_KIND_LEAF << META_KIND_SHIFT,
                        META_KIND_LEAF << META_KIND_SHIFT,
                    ],
                    edges: vec![r0, r1, s0, s1],
                };
                assert!(
                    validate_trie_index(idx.account_root_slot, &idx.node_meta, &idx.edges).is_ok()
                );
                idx
            };

            let mut mut_k1 = BTreeMap::new();
            let mut mut_k2 = BTreeMap::new();
            if case_idx % 2 == 1 {
                mut_k1.insert(k1, Some(rng.bytes(36)));
                mut_k2.insert(k2, Some(rng.bytes(36)));
            }
            let mut mut_both = mut_k1.clone();
            mut_both.extend(mut_k2.clone());

            let fam = &mut stats.r3_ext_to_leaf;
            check_soundness_mutation(
                pre_root,
                &witness,
                None,
                &[k1],
                &mut_k1,
                fam,
                "r3_ext_leaf_p1_legacy",
            );
            check_soundness_mutation(
                pre_root,
                &witness,
                Some(make_idx(0)),
                &[k1],
                &mut_k1,
                fam,
                "r3_ext_leaf_p1_idx0",
            );
            check_soundness_mutation(
                pre_root,
                &witness,
                Some(make_idx(5)),
                &[k1],
                &mut_k1,
                fam,
                "r3_ext_leaf_p1_idx5",
            );

            let legacy_p2 = check_soundness_mutation(
                pre_root,
                &witness,
                None,
                &[k2],
                &mut_k2,
                fam,
                "r3_ext_leaf_p2_legacy",
            );
            assert!(!legacy_p2, "Legacy must reject ext->leaf on path 2");
            let idx5_p2 = check_soundness_mutation(
                pre_root,
                &witness,
                Some(make_idx(5)),
                &[k2],
                &mut_k2,
                fam,
                "r3_ext_leaf_p2_idx5",
            );
            assert!(
                !idx5_p2,
                "PreIndexed(ext_child=5) must reject ext->leaf on path 2"
            );
            check_soundness_mutation(
                pre_root,
                &witness,
                Some(make_idx(0)),
                &[k2],
                &mut_k2,
                fam,
                "r3_ext_leaf_p2_idx0",
            );

            assert!(!check_soundness_mutation(
                pre_root,
                &witness,
                None,
                &[k1, k2],
                &mut_both,
                fam,
                "r3_ext_leaf_both_legacy"
            ));
            assert!(!check_soundness_mutation(
                pre_root,
                &witness,
                Some(make_idx(0)),
                &[k1, k2],
                &mut_both,
                fam,
                "r3_ext_leaf_both_idx0_12"
            ));
            assert!(!check_soundness_mutation(
                pre_root,
                &witness,
                Some(make_idx(0)),
                &[k2, k1],
                &mut_both,
                fam,
                "r3_ext_leaf_both_idx0_21"
            ));
        }

        fn run_r3_inline_ext_in_branch_arm_mutation(
            rng: &mut Rng,
            stats: &mut FuzzStats,
            case_idx: usize,
        ) {
            let n1 = rng.range(16) as u8;
            let n2 = (n1 + 1 + (rng.range(15) as u8)) & 0xf;
            let under_parent_ext = case_idx % 2 == 1;
            let mut k1 = rng.b256();
            let depth_after_arm = if under_parent_ext {
                let p_nib = rng.range(16) as u8;
                k1.0[0] = (p_nib << 4) | n1;
                2
            } else {
                k1.0[0] = (n1 << 4) | (k1.0[0] & 0x0f);
                1
            };
            let leaf_l = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&key_nibbles_vec(&k1, depth_after_arm, 64), true)),
                rlp_str(&rng.bytes(36)),
            ]));
            let leaf_l_hash = keccak256(&leaf_l);
            let inline_ext = rlp_list(&[
                rlp_str(&encode_hp(&[(rng.next_u64() & 0xf) as u8], false)),
                rlp_str(leaf_l_hash.as_slice()),
            ]);
            let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
            br[n1 as usize] = rlp_str(leaf_l_hash.as_slice());
            br[n2 as usize] = inline_ext;
            let branch = Bytes::from(rlp_list(&br));
            let branch_hash = keccak256(&branch);

            let (pre_root, witness, idx) = if under_parent_ext {
                let parent_ext = Bytes::from(rlp_list(&[
                    rlp_str(&encode_hp(&[k1.0[0] >> 4], false)),
                    rlp_str(branch_hash.as_slice()),
                ]));
                let root = keccak256(&parent_ext);
                let idx = TrieIndex {
                    account_root_slot: 1,
                    node_meta: vec![
                        (META_KIND_EXT << META_KIND_SHIFT) | 2,
                        (META_KIND_BRANCH << META_KIND_SHIFT) | u64::from(1u16 << n1),
                        META_KIND_LEAF << META_KIND_SHIFT,
                    ],
                    edges: vec![3],
                };
                assert!(
                    validate_trie_index(idx.account_root_slot, &idx.node_meta, &idx.edges).is_ok()
                );
                (root, vec![parent_ext, branch, leaf_l], idx)
            } else {
                let idx = TrieIndex {
                    account_root_slot: 1,
                    node_meta: vec![
                        (META_KIND_BRANCH << META_KIND_SHIFT) | u64::from(1u16 << n1),
                        META_KIND_LEAF << META_KIND_SHIFT,
                    ],
                    edges: vec![2],
                };
                assert!(
                    validate_trie_index(idx.account_root_slot, &idx.node_meta, &idx.edges).is_ok()
                );
                (branch_hash, vec![branch, leaf_l], idx)
            };

            let mut muts = BTreeMap::new();
            if case_idx % 4 >= 2 {
                muts.insert(k1, Some(rng.bytes(36)));
            }
            let fam = &mut stats.r3_inline_ext_arm;
            assert!(!check_soundness_mutation(
                pre_root,
                &witness,
                None,
                &[k1],
                &muts,
                fam,
                "r3_inline_ext_arm_legacy",
            ));
            assert!(!check_soundness_mutation(
                pre_root,
                &witness,
                Some(idx),
                &[k1],
                &muts,
                fam,
                "r3_inline_ext_arm_indexed",
            ));
        }

        fn run_canonical_malformed_neighbour_mutation(
            rng: &mut Rng,
            stats: &mut FuzzStats,
            case_idx: usize,
        ) {
            let n1 = rng.range(16) as u8;
            let n2 = (n1 + 1 + (rng.range(15) as u8)) & 0xf;
            let mut k1 = rng.b256();
            k1.0[0] = (n1 << 4) | (k1.0[0] & 0x0f);
            let mut k2 = rng.b256();
            k2.0[0] = (n2 << 4) | (k2.0[0] & 0x0f);

            let good_leaf = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&key_nibbles_vec(&k1, 1, 64), true)),
                rlp_str(&rng.bytes(36)),
            ]));
            let malformed_hashed_neighbour: Option<Bytes> = match case_idx % 5 {
                0 => {
                    let short_hashed_leaf = rlp_list(&[rlp_str(&[0x31]), rlp_str(&[0x01])]);
                    Some(Bytes::from(short_hashed_leaf))
                }
                1 => {
                    let mut bad_even_hp = vec![0x29u8];
                    bad_even_hp.extend_from_slice(&rng.bytes(31));
                    Some(Bytes::from(rlp_list(&[
                        rlp_str(&bad_even_hp),
                        rlp_str(&rng.bytes(36)),
                    ])))
                }
                2 => {
                    let empty_extension =
                        rlp_list(&[rlp_str(&[0x00]), rlp_str(rng.b256().as_slice())]);
                    Some(Bytes::from(empty_extension))
                }
                3 => {
                    let mut overlong_nibs = key_nibbles_vec(&k2, 1, 64);
                    overlong_nibs.push((rng.next_u64() & 0xf) as u8);
                    Some(Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&overlong_nibs, true)),
                        rlp_str(&rng.bytes(36)),
                    ])))
                }
                _ => None,
            };

            let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
            br[n1 as usize] = rlp_str(keccak256(&good_leaf).as_slice());
            let mut witness = vec![Bytes::new(), good_leaf];
            if let Some(bad) = malformed_hashed_neighbour {
                br[n2 as usize] = rlp_str(keccak256(&bad).as_slice());
                witness.push(bad);
            } else {
                let overlong_inline_leaf = rlp_list(&[
                    rlp_str(&encode_hp(&key_nibbles_vec(&k2, 1, 64), true)),
                    rlp_str(&rng.bytes(8)),
                ]);
                assert!(overlong_inline_leaf.len() >= 32);
                br[n2 as usize] = overlong_inline_leaf;
            }
            let root_branch = Bytes::from(rlp_list(&br));
            let pre_root = keccak256(&root_branch);
            witness[0] = root_branch;

            let fam = &mut stats.canonical_malformed_neighbour;
            let mut upd_k1 = BTreeMap::new();
            upd_k1.insert(k1, Some(rng.bytes(36)));
            check_soundness_mutation(
                pre_root,
                &witness,
                None,
                &[k1],
                &upd_k1,
                fam,
                "canon_nb_touch_k1",
            );

            let mut del_k1 = BTreeMap::new();
            del_k1.insert(k1, None);
            assert!(!check_soundness_mutation(
                pre_root,
                &witness,
                None,
                &[],
                &del_k1,
                fam,
                "canon_nb_collapse_onto_bad",
            ));

            let mut upd_k2 = BTreeMap::new();
            upd_k2.insert(k2, Some(rng.bytes(36)));
            assert!(!check_soundness_mutation(
                pre_root,
                &witness,
                None,
                &[k2],
                &upd_k2,
                fam,
                "canon_nb_touch_bad",
            ));
        }

        fn run_leaf_256_boundary_mutation(rng: &mut Rng, stats: &mut FuzzStats, seq: usize) {
            let n1 = rng.range(16) as u8;
            let d2 = 1 + rng.range(15) as u8;
            let mut d3 = 1 + rng.range(14) as u8;
            if d3 >= d2 {
                d3 += 1;
            }
            let n2 = (n1 + d2) & 0xf;
            let n3 = (n1 + d3) & 0xf;
            let mut k1 = rng.b256();
            k1.0[0] = (n1 << 4) | (k1.0[0] & 0x0f);
            let mut k2 = rng.b256();
            k2.0[0] = (n2 << 4) | (k2.0[0] & 0x0f);
            let mut k3 = rng.b256();
            k3.0[0] = (n3 << 4) | (k3.0[0] & 0x0f);

            let oversized = seq % 2 == 1;
            let boundary_len = if oversized { 256 + rng.range(16) } else { 255 };
            let fam = &mut stats.leaf_256_boundary;

            match (seq / 2) % 3 {
                0 => {
                    let leaf_k1 = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&key_nibbles_vec(&k1, 0, 64), true)),
                        rlp_str(&rng.bytes(boundary_len)),
                    ]));
                    let pre_root = keccak256(&leaf_k1);
                    let witness = vec![leaf_k1];
                    let idx = TrieIndex {
                        account_root_slot: 1,
                        node_meta: vec![META_KIND_LEAF << META_KIND_SHIFT],
                        edges: Vec::new(),
                    };
                    let muts = BTreeMap::from([(k2, Some(rng.bytes(40)))]);
                    let leg = check_soundness_mutation(
                        pre_root,
                        &witness,
                        None,
                        &[k2, k1],
                        &muts,
                        fam,
                        "leaf256_split_legacy",
                    );
                    let pre = check_soundness_mutation(
                        pre_root,
                        &witness,
                        Some(idx),
                        &[k2, k1],
                        &muts,
                        fam,
                        "leaf256_split_indexed",
                    );
                    assert_eq!(leg, !oversized);
                    assert_eq!(pre, !oversized);
                }
                1 => {
                    let leaf_del = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&key_nibbles_vec(&k1, 1, 64), true)),
                        rlp_str(&rng.bytes(40)),
                    ]));
                    let leaf_sib = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&key_nibbles_vec(&k2, 1, 64), true)),
                        rlp_str(&rng.bytes(boundary_len)),
                    ]));
                    let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                    br[n1 as usize] = rlp_str(keccak256(&leaf_del).as_slice());
                    br[n2 as usize] = rlp_str(keccak256(&leaf_sib).as_slice());
                    let root_br = Bytes::from(rlp_list(&br));
                    let pre_root = keccak256(&root_br);
                    let witness = vec![root_br, leaf_del, leaf_sib];
                    let (ordered, valid_idx) = build_bfs_trie_index(pre_root, &witness);
                    let muts = BTreeMap::from([(k1, None)]);
                    let leg = check_soundness_mutation(
                        pre_root,
                        &witness,
                        None,
                        &[k1, k2],
                        &muts,
                        fam,
                        "leaf256_collapse_legacy",
                    );
                    let pre = check_soundness_mutation(
                        pre_root,
                        &ordered,
                        Some(valid_idx),
                        &[k1, k2],
                        &muts,
                        fam,
                        "leaf256_collapse_indexed",
                    );
                    assert_eq!(leg, !oversized);
                    assert_eq!(pre, !oversized);
                }
                _ => {
                    let leaf_del = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&key_nibbles_vec(&k1, 1, 64), true)),
                        rlp_str(&rng.bytes(40)),
                    ]));
                    let leaf_keep = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&key_nibbles_vec(&k2, 1, 64), true)),
                        rlp_str(&rng.bytes(40)),
                    ]));
                    let opaque_len = 256 + rng.range(16);
                    let leaf_opaque = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&key_nibbles_vec(&k3, 1, 64), true)),
                        rlp_str(&rng.bytes(opaque_len)),
                    ]));
                    let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                    br[n1 as usize] = rlp_str(keccak256(&leaf_del).as_slice());
                    br[n2 as usize] = rlp_str(keccak256(&leaf_keep).as_slice());
                    br[n3 as usize] = rlp_str(keccak256(&leaf_opaque).as_slice());
                    let root_br = Bytes::from(rlp_list(&br));
                    let pre_root = keccak256(&root_br);
                    let witness = if oversized {
                        vec![root_br, leaf_del, leaf_keep]
                    } else {
                        vec![root_br, leaf_del, leaf_keep, leaf_opaque]
                    };
                    let (ordered, valid_idx) = build_bfs_trie_index(pre_root, &witness);
                    let muts = BTreeMap::from([(k1, None)]);
                    assert!(check_soundness_mutation(
                        pre_root,
                        &witness,
                        None,
                        &[k1],
                        &muts,
                        fam,
                        "leaf256_opaque_legacy",
                    ));
                    assert!(check_soundness_mutation(
                        pre_root,
                        &ordered,
                        Some(valid_idx),
                        &[k1],
                        &muts,
                        fam,
                        "leaf256_opaque_indexed",
                    ));
                }
            }
        }

        #[test]
        fn soundness_rule_differential_fuzz_10k_cases() {
            const BASE_CASES: usize = 10_000;
            let mut rng = Rng(0x7a1e_2026_500d_f00d);
            let mut stats = FuzzStats::default();

            for case_idx in 0..BASE_CASES {
                stats.base_cases += 1;
                let BaseCase {
                    initial,
                    reads,
                    mutations,
                    partial,
                } = generate_base_case(&mut rng, case_idx);

                let (pre_root, witness) = if partial {
                    let mut targets = reads.clone();
                    targets.extend(mutations.keys().copied());
                    if targets.is_empty() {
                        targets.push(*initial.keys().next().unwrap());
                    }
                    alloy_partial_witness(&initial, &targets)
                } else {
                    alloy_root_and_witness(&initial)
                };

                let mut expected_map = initial.clone();
                for (k, v) in &mutations {
                    match v {
                        Some(b) => {
                            expected_map.insert(*k, b.clone());
                        }
                        None => {
                            expected_map.remove(k);
                        }
                    }
                }
                let expected_reads: Vec<Option<Vec<u8>>> =
                    reads.iter().map(|k| initial.get(k).cloned()).collect();
                let (expected_root, _) = alloy_root_and_witness(&expected_map);

                let (leg_reads, leg_root, leg_trimmed) =
                    run_new_with_touched(pre_root, &witness, None, &reads, &mutations)
                        .expect("valid legacy run");
                assert_eq!(
                    (leg_reads, leg_root),
                    (expected_reads.clone(), expected_root)
                );
                assert_subset_of_witness(&leg_trimmed, &witness, "valid_legacy");
                assert_eq!(
                    run_old_zeth_mpt(pre_root, &leg_trimmed, &reads, &mutations),
                    Ok((expected_reads.clone(), expected_root)),
                );
                stats.valid_runs += 1;

                let (ordered, valid_idx) = build_bfs_trie_index(pre_root, &witness);
                let (idx_reads, idx_root, idx_trimmed) = run_new_with_touched(
                    pre_root,
                    &ordered,
                    Some(valid_idx.clone()),
                    &reads,
                    &mutations,
                )
                .expect("valid preindexed run");
                assert_eq!(
                    (idx_reads, idx_root),
                    (expected_reads.clone(), expected_root)
                );
                assert_subset_of_witness(&idx_trimmed, &ordered, "valid_indexed");
                assert_eq!(
                    run_old_zeth_mpt(pre_root, &idx_trimmed, &reads, &mutations),
                    Ok((expected_reads, expected_root)),
                );
                stats.valid_runs += 1;

                if ordered.len() >= 2 {
                    let a = rng.range(ordered.len());
                    let b = (a + 1 + rng.range(ordered.len() - 1)) % ordered.len();
                    let mut swapped = ordered.clone();
                    swapped.swap(a, b);
                    check_soundness_mutation(
                        pre_root,
                        &swapped,
                        Some(valid_idx.clone()),
                        &reads,
                        &mutations,
                        &mut stats.swap_indexed,
                        "mut_swap_indexed",
                    );

                    let mut replaced = witness.clone();
                    let victim = rng.range(replaced.len());
                    let foreign_k = rng.b256();
                    let foreign_leaf = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&key_nibbles_vec(&foreign_k, 0, 64), true)),
                        rlp_str(&rng.bytes(36)),
                    ]));
                    replaced[victim] = foreign_leaf;
                    check_soundness_mutation(
                        pre_root,
                        &replaced,
                        None,
                        &reads,
                        &mutations,
                        &mut stats.swap_foreign_legacy,
                        "mut_swap_foreign_legacy",
                    );
                }

                if let Some(swapped_idx) = swap_two_valid_edges(&mut rng, &valid_idx) {
                    check_soundness_mutation(
                        pre_root,
                        &ordered,
                        Some(swapped_idx),
                        &reads,
                        &mutations,
                        &mut stats.wrong_edge_swap_indexed,
                        "mut_wrong_edge_swap_indexed",
                    );
                }
                if !witness.is_empty() {
                    let mut corrupt = witness.clone();
                    let vi = rng.range(corrupt.len());
                    let mut raw = corrupt[vi].to_vec();
                    let bi = rng.range(raw.len());
                    raw[bi] ^= 0x5a;
                    corrupt[vi] = Bytes::from(raw);
                    check_soundness_mutation(
                        pre_root,
                        &corrupt,
                        None,
                        &reads,
                        &mutations,
                        &mut stats.corrupt_byte_legacy,
                        "mut_corrupt_byte_legacy",
                    );
                }

                if !leg_trimmed.is_empty() {
                    let drop_node = &leg_trimmed[rng.range(leg_trimmed.len())];
                    let drop_hash = keccak256(drop_node);
                    let missing: Vec<Bytes> = witness
                        .iter()
                        .filter(|n| keccak256(n) != drop_hash)
                        .cloned()
                        .collect();
                    check_soundness_mutation(
                        pre_root,
                        &missing,
                        None,
                        &reads,
                        &mutations,
                        &mut stats.missing_touched_legacy,
                        "mut_missing_touched_legacy",
                    );
                }

                {
                    let mut with_extra = witness.clone();
                    let extra = match case_idx % 4 {
                        0 => {
                            let fk = rng.b256();
                            Bytes::from(rlp_list(&[
                                rlp_str(&encode_hp(&key_nibbles_vec(&fk, 0, 64), true)),
                                rlp_str(&rng.bytes(36)),
                            ]))
                        }
                        1 => Bytes::from_static(&[0xc1]),
                        2 => Bytes::from(rlp_list(&[rlp_str(&[0x31]), rlp_str(&[0x01])])),
                        _ => Bytes::from(rlp_list(&[
                            rlp_str(&[0x29, 0xaa]),
                            rlp_str(&rng.bytes(36)),
                        ])),
                    };
                    with_extra.push(extra);
                    check_soundness_mutation(
                        pre_root,
                        &with_extra,
                        None,
                        &reads,
                        &mutations,
                        &mut stats.extra_node_legacy,
                        "mut_extra_node_legacy",
                    );
                }

                let seq = case_idx / 4;
                match case_idx % 4 {
                    0 => run_r3_ext_to_leaf_mutation(&mut rng, &mut stats, seq),
                    1 => run_r3_inline_ext_in_branch_arm_mutation(&mut rng, &mut stats, seq),
                    2 => run_canonical_malformed_neighbour_mutation(&mut rng, &mut stats, seq),
                    _ => run_leaf_256_boundary_mutation(&mut rng, &mut stats, seq),
                }
            }

            let totals = stats.totals();
            for (name, fam) in stats.families() {
                assert!(fam.trials > 0, "{name} had zero trials");
                assert_eq!(fam.trials, fam.accepted + fam.rejected, "{name} accounting");
            }

            assert_eq!(stats.base_cases, BASE_CASES);
            assert_eq!(stats.valid_runs, 2 * BASE_CASES);
            assert!(totals.trials >= 50_000);
            assert!(totals.accepted >= 10_000);
            assert!(totals.rejected >= 10_000);
            assert!(stats.wrong_edge_swap_indexed.trials >= 5_000);
            assert!(stats.wrong_edge_swap_indexed.accepted >= 500);
            assert!(stats.wrong_edge_swap_indexed.rejected >= 4_000);
            assert_eq!(stats.leaf_256_boundary.trials, 5_000);
            assert!(stats.leaf_256_boundary.accepted >= 3_000);
            assert!(stats.leaf_256_boundary.rejected >= 1_500);
        }
    }
}
