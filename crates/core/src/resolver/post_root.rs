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

    mod diff_oracle {
        extern crate std;

        use super::*;
        use crate::container::{
            validate_trie_index, TrieIndex, META_KIND_BRANCH, META_KIND_EXT, META_KIND_LEAF,
            META_KIND_SHIFT,
        };
        use crate::zeth_trie::SparseState;
        use alloc::collections::VecDeque;
        use alloy_primitives::{map::B256Map, Address, U256};
        use alloy_rpc_types_debug::ExecutionWitness;
        use reth_primitives_traits::Account;
        use reth_trie_common::HashedPostState;
        use std::panic::{catch_unwind, AssertUnwindSafe};
        use tries::StatelessTrie;
        use zeth_mpt::{CachedTrie, DigestResolver};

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
                let mut out = vec![0u8; len];
                for b in &mut out {
                    *b = (self.next_u64() & 0xff) as u8;
                }
                out
            }
        }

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

        fn key_from_nibbles(nibbles: &[u8]) -> B256 {
            assert_eq!(nibbles.len(), 64);
            let mut raw = [0u8; 32];
            for i in 0..32 {
                raw[i] = (nibbles[2 * i] << 4) | (nibbles[2 * i + 1] & 0x0f);
            }
            B256::new(raw)
        }

        fn alloy_partial_witness(
            entries: &BTreeMap<B256, Vec<u8>>,
            targets: &[B256],
        ) -> (B256, Vec<Bytes>) {
            if entries.is_empty() {
                return (EMPTY_ROOT_HASH, Vec::new());
            }
            let nib_targets: Vec<Nibbles> = targets.iter().map(Nibbles::unpack).collect();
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
            let mut by_digest =
                B256Map::with_capacity_and_hasher(witness.len(), Default::default());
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
                    walk::IndexedEntry::Leaf { value_range } => {
                        assert!(value_range.end <= entry.len());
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

        type RunOutcome = core::result::Result<(Vec<Option<Vec<u8>>>, B256), ()>;

        fn run_old_zeth_mpt(
            pre_root: B256,
            witness: &[Bytes],
            reads: &[B256],
            mutations: &BTreeMap<B256, Option<Vec<u8>>>,
            eager_reveal: bool,
        ) -> RunOutcome {
            catch_unwind(AssertUnwindSafe(|| {
                let mut map_resolver = MapResolver::from_witness(witness);
                let mut trie = if eager_reveal {
                    CachedTrie::from_resolver_zc(pre_root, &mut map_resolver).map_err(|_| ())?
                } else {
                    CachedTrie::from_digest(pre_root)
                };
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

        fn run_new_resolver(
            pre_root: B256,
            witness: &[Bytes],
            index: Option<TrieIndex>,
            reads: &[B256],
            mutations: &BTreeMap<B256, Option<Vec<u8>>>,
        ) -> RunOutcome {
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
                        return Ok((Vec::new(), r));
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
                Ok((read_vals, root))
            }))
            .unwrap_or(Err(()))
        }

        fn witness_has_inline_node(witness: &[Bytes]) -> bool {
            witness.iter().any(|entry| {
                matches!(
                    walk::parse_entry_slow(entry),
                    Ok(walk::ParsedEntry::Branch(b))
                        if b.tags.iter().any(|&t| (t & TAG_INLINE_FLAG) != 0)
                ) || matches!(
                    walk::parse_entry_slow(entry),
                    Ok(walk::ParsedEntry::Extension(e))
                        if (e.child_tag & TAG_INLINE_FLAG) != 0
                )
            })
        }

        fn make_key_pool(rng: &mut Rng) -> Vec<B256> {
            let mut pool = Vec::with_capacity(16);
            let shared_a = [
                (rng.next_u64() & 0xff) as u8,
                (rng.next_u64() & 0xff) as u8,
                (rng.next_u64() & 0xff) as u8,
            ];
            let shared_b = [(rng.next_u64() & 0xff) as u8];
            for i in 0..6u8 {
                pool.push(pref_key(&shared_a, i));
                pool.push(pref_key(&shared_b, i.wrapping_mul(17)));
            }
            for _ in 0..4 {
                pool.push(rng.b256());
            }
            pool
        }

        fn check_valid_general_tries(rng: &mut Rng, cases: usize) -> usize {
            for case_idx in 0..cases {
                let pool = make_key_pool(rng);
                let init_count = rng.range(13);
                let mut initial = BTreeMap::new();
                for _ in 0..init_count {
                    let k = pool[rng.range(pool.len())];
                    let vlen = if rng.range(3) == 0 {
                        1 + rng.range(10)
                    } else {
                        32 + rng.range(48)
                    };
                    initial.insert(k, rng.bytes(vlen));
                }

                let read_count = rng.range(6);
                let mut reads = Vec::with_capacity(read_count);
                for _ in 0..read_count {
                    reads.push(pool[rng.range(pool.len())]);
                }

                let mut_count = rng.range(6);
                let mut mutations = BTreeMap::new();
                let partial_witness = case_idx % 8 == 0 && !initial.is_empty();
                for _ in 0..mut_count {
                    let k = pool[rng.range(pool.len())];
                    if !partial_witness && rng.range(3) == 0 {
                        mutations.insert(k, None);
                    } else {
                        let vlen = if rng.range(3) == 0 {
                            1 + rng.range(10)
                        } else {
                            32 + rng.range(48)
                        };
                        mutations.insert(k, Some(rng.bytes(vlen)));
                    }
                }

                let (pre_root, witness) = if partial_witness {
                    let mut targets: Vec<B256> = reads.clone();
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

                let old_res = run_old_zeth_mpt(pre_root, &witness, &reads, &mutations, true)
                    .expect("valid zeth-mpt run");
                assert_eq!(old_res, (expected_reads.clone(), expected_root));

                let new_legacy = run_new_resolver(pre_root, &witness, None, &reads, &mutations)
                    .expect("valid legacy run");
                assert_eq!(new_legacy, old_res, "valid general legacy case {case_idx}");

                let (ordered, idx) = build_bfs_trie_index(pre_root, &witness);
                let new_indexed =
                    run_new_resolver(pre_root, &ordered, Some(idx), &reads, &mutations)
                        .expect("valid preindexed run");
                assert_eq!(
                    new_indexed, old_res,
                    "valid general preindexed case {case_idx}"
                );
            }
            cases
        }

        fn check_valid_inline_tries(rng: &mut Rng, cases: usize) -> usize {
            for case_idx in 0..cases {
                let mut prefix = [0u8; 31];
                for b in &mut prefix {
                    *b = (rng.next_u64() & 0xff) as u8;
                }
                let hi = (rng.next_u64() & 0xf) as u8;
                let mut keys = Vec::new();
                for lo in 0..6u8 {
                    let mut raw = [0u8; 32];
                    raw[..31].copy_from_slice(&prefix);
                    raw[31] = (hi << 4) | lo;
                    keys.push(B256::new(raw));
                }
                let outside = rng.b256();

                let init_n = 2 + rng.range(4);
                let mut initial = BTreeMap::new();
                for k in keys.iter().take(init_n) {
                    let vlen = 1 + rng.range(3);
                    initial.insert(*k, rng.bytes(vlen));
                }
                let (pre_root, witness) = alloy_root_and_witness(&initial);
                assert!(
                    witness_has_inline_node(&witness),
                    "inline case {case_idx} must contain a <32B inline node"
                );

                let mut reads = vec![keys[rng.range(keys.len())], outside];
                if rng.range(2) == 0 {
                    reads.push(keys[0]);
                }
                let mut mutations = BTreeMap::new();
                let mut_n = 1 + rng.range(4);
                for _ in 0..mut_n {
                    let k = if rng.range(5) == 0 {
                        outside
                    } else {
                        keys[rng.range(keys.len())]
                    };
                    match rng.range(4) {
                        0 => {
                            mutations.insert(k, None);
                        }
                        1 => {
                            let len = 1 + rng.range(4);
                            mutations.insert(k, Some(rng.bytes(len)));
                        }
                        _ => {
                            let len = 34 + rng.range(20);
                            mutations.insert(k, Some(rng.bytes(len)));
                        }
                    }
                }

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

                let old_res = run_old_zeth_mpt(pre_root, &witness, &reads, &mutations, true)
                    .expect("valid inline zeth-mpt run");
                assert_eq!(old_res, (expected_reads, expected_root));

                let new_legacy = run_new_resolver(pre_root, &witness, None, &reads, &mutations)
                    .expect("valid inline legacy run");
                assert_eq!(new_legacy, old_res, "inline legacy case {case_idx}");

                let (ordered, idx) = build_bfs_trie_index(pre_root, &witness);
                let new_indexed =
                    run_new_resolver(pre_root, &ordered, Some(idx), &reads, &mutations)
                        .expect("valid inline preindexed run");
                assert_eq!(new_indexed, old_res, "inline preindexed case {case_idx}");
            }
            cases
        }

        fn check_empty_witnesses(rng: &mut Rng, cases: usize) -> usize {
            for case_idx in 0..cases {
                let empty_witness: Vec<Bytes> = Vec::new();
                let empty_idx = || TrieIndex {
                    account_root_slot: 0,
                    node_meta: Vec::new(),
                    edges: Vec::new(),
                };
                if case_idx < 334 {
                    let reads = vec![rng.b256(), rng.b256()];
                    let mut mutations = BTreeMap::new();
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
                    let mut expected_map = BTreeMap::new();
                    for (k, v) in &mutations {
                        if let Some(b) = v {
                            expected_map.insert(*k, b.clone());
                        }
                    }
                    let (expected_root, _) = alloy_root_and_witness(&expected_map);
                    let old_res =
                        run_old_zeth_mpt(EMPTY_ROOT_HASH, &empty_witness, &reads, &mutations, true)
                            .expect("empty root zeth-mpt");
                    assert_eq!(old_res, (vec![None; reads.len()], expected_root));
                    let new_legacy =
                        run_new_resolver(EMPTY_ROOT_HASH, &empty_witness, None, &reads, &mutations)
                            .expect("empty root legacy");
                    assert_eq!(new_legacy, old_res);
                    let new_idx = run_new_resolver(
                        EMPTY_ROOT_HASH,
                        &empty_witness,
                        Some(empty_idx()),
                        &reads,
                        &mutations,
                    )
                    .expect("empty root preindexed");
                    assert_eq!(new_idx, old_res);
                } else if case_idx < 667 {
                    let mut pre_root = rng.b256();
                    if pre_root == EMPTY_ROOT_HASH {
                        pre_root.0[0] ^= 1;
                    }
                    let empty_muts = BTreeMap::new();
                    let old_res =
                        run_old_zeth_mpt(pre_root, &empty_witness, &[], &empty_muts, true)
                            .expect("nonempty noop zeth-mpt");
                    assert_eq!(old_res, (Vec::new(), pre_root));
                    let new_legacy =
                        run_new_resolver(pre_root, &empty_witness, None, &[], &empty_muts)
                            .expect("nonempty noop legacy");
                    assert_eq!(new_legacy, old_res);
                    let new_idx = run_new_resolver(
                        pre_root,
                        &empty_witness,
                        Some(empty_idx()),
                        &[],
                        &empty_muts,
                    )
                    .expect("nonempty noop preindexed");
                    assert_eq!(new_idx, old_res);

                    let (mut state, _) =
                        SparseState::new(&ExecutionWitness::default(), pre_root).unwrap();
                    assert_eq!(
                        state
                            .calculate_state_root(HashedPostState::default())
                            .unwrap(),
                        pre_root
                    );
                } else {
                    let mut pre_root = rng.b256();
                    if pre_root == EMPTY_ROOT_HASH {
                        pre_root.0[0] ^= 1;
                    }
                    let do_read = case_idx % 2 == 0;
                    let reads = if do_read {
                        vec![rng.b256()]
                    } else {
                        Vec::new()
                    };
                    let mut mutations = BTreeMap::new();
                    if !do_read {
                        mutations.insert(rng.b256(), Some(rng.bytes(40)));
                    }
                    assert!(
                        run_old_zeth_mpt(pre_root, &empty_witness, &reads, &mutations, true)
                            .is_err()
                    );
                    assert!(
                        run_new_resolver(pre_root, &empty_witness, None, &reads, &mutations)
                            .is_err()
                    );
                    assert!(run_new_resolver(
                        pre_root,
                        &empty_witness,
                        Some(empty_idx()),
                        &reads,
                        &mutations,
                    )
                    .is_err());

                    let (mut state, _) =
                        SparseState::new(&ExecutionWitness::default(), pre_root).unwrap();
                    let addr = Address::from_slice(&rng.bytes(20));
                    if do_read {
                        assert!(state.account(addr).is_err());
                    } else {
                        let mut post = HashedPostState::default();
                        post.accounts.insert(
                            keccak256(addr),
                            Some(Account {
                                nonce: 1,
                                balance: U256::from(1u64),
                                bytecode_hash: None,
                            }),
                        );
                        assert!(state.calculate_state_root(post).is_err());
                    }
                }
            }
            cases
        }

        fn check_malformed_extensions(rng: &mut Rng, cases: usize) -> usize {
            for case_idx in 0..cases {
                let mut k = rng.b256();
                let ext_len = 1 + rng.range(4);
                let mode = case_idx % 8;
                if mode < 6 {
                    let ext_to_ext = mode % 2 == 1;
                    let warm = mode >= 4;
                    let k_start = if warm { 1 } else { 0 };
                    let ext_nibs = key_nibbles_vec(&k, k_start, k_start + ext_len);
                    let tail_nibs = key_nibbles_vec(&k, k_start + ext_len, 64);
                    let leaf_node = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&tail_nibs, true)),
                        rlp_str(&rng.bytes(40)),
                    ]));
                    let leaf_hash = keccak256(&leaf_node);

                    let mut other = k;
                    other.0[31] ^= 0xff;
                    let other_tail = key_nibbles_vec(&other, k_start + ext_len + 1, 64);
                    let other_leaf = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&other_tail, true)),
                        rlp_str(&rng.bytes(40)),
                    ]));

                    let mut extra = Vec::new();
                    let target_node = if ext_to_ext {
                        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                        br[0] = rlp_str(leaf_hash.as_slice());
                        br[1] = rlp_str(keccak256(&other_leaf).as_slice());
                        let valid_branch = Bytes::from(rlp_list(&br));
                        let inner_ext = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(
                                &[walk::key_nibble(&k, k_start + ext_len)],
                                false,
                            )),
                            rlp_str(keccak256(&valid_branch).as_slice()),
                        ]));
                        extra.push(valid_branch);
                        extra.push(other_leaf);
                        extra.push(leaf_node);
                        inner_ext
                    } else {
                        leaf_node
                    };
                    let target_hash = keccak256(&target_node);
                    let bad_ext = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&ext_nibs, false)),
                        rlp_str(target_hash.as_slice()),
                    ]));

                    let (pre_root, witness, reads, muts, pre_idx) = if warm {
                        let nib_bad = walk::key_nibble(&k, 0) as usize;
                        let nib_warm = (nib_bad + 1) & 0xf;
                        let mut warm_key = k;
                        warm_key.0[0] = (nib_warm as u8) << 4 | (warm_key.0[0] & 0x0f);
                        let mut top = vec![vec![EMPTY_STRING_CODE]; 17];
                        top[nib_warm] = rlp_str(target_hash.as_slice());
                        top[nib_bad] = rlp_str(keccak256(&bad_ext).as_slice());
                        let top_branch = Bytes::from(rlp_list(&top));
                        let root = keccak256(&top_branch);
                        let mut w = vec![top_branch, target_node, bad_ext];
                        w.extend(extra);
                        let (lo_slot, hi_slot) = if nib_warm < nib_bad {
                            (2u32, 3u32)
                        } else {
                            (3u32, 2u32)
                        };
                        let idx_if_leaf = (!ext_to_ext).then(|| {
                            let mask = (1u16 << nib_warm) | (1u16 << nib_bad);
                            let idx = TrieIndex {
                                account_root_slot: 1,
                                node_meta: vec![
                                    (META_KIND_BRANCH << META_KIND_SHIFT) | u64::from(mask),
                                    META_KIND_LEAF << META_KIND_SHIFT,
                                    (META_KIND_EXT << META_KIND_SHIFT) | 2,
                                ],
                                edges: vec![lo_slot, hi_slot],
                            };
                            assert!(validate_trie_index(
                                idx.account_root_slot,
                                &idx.node_meta,
                                &idx.edges,
                            )
                            .is_ok());
                            idx
                        });
                        let mut muts = BTreeMap::new();
                        muts.insert(k, Some(rng.bytes(40)));
                        (root, w, vec![warm_key, k], muts, idx_if_leaf)
                    } else {
                        let root = keccak256(&bad_ext);
                        let mut w = vec![bad_ext, target_node];
                        w.extend(extra);
                        let mut muts = BTreeMap::new();
                        muts.insert(k, Some(rng.bytes(40)));
                        (root, w, vec![k], muts, None)
                    };

                    assert!(
                        run_old_zeth_mpt(pre_root, &witness, &reads, &muts, true).is_err(),
                        "old zeth-mpt must reject ext case {case_idx}"
                    );
                    assert!(
                        run_new_resolver(pre_root, &witness, None, &reads, &BTreeMap::new())
                            .is_err(),
                        "new read must reject ext case {case_idx}"
                    );
                    assert!(
                        run_new_resolver(pre_root, &witness, None, &[], &muts).is_err(),
                        "new write must reject ext case {case_idx}"
                    );
                    if let Some(idx) = pre_idx {
                        assert!(run_new_resolver(
                            pre_root,
                            &witness,
                            Some(idx.clone()),
                            &reads,
                            &BTreeMap::new(),
                        )
                        .is_err());
                        assert!(
                            run_new_resolver(pre_root, &witness, Some(idx), &[], &muts).is_err()
                        );
                    }
                } else if mode == 6 {
                    let inline_leaf = rlp_list(&[
                        rlp_str(&encode_hp(&[1, 2, 3], true)),
                        rlp_str(&[1 + (rng.range(9) as u8)]),
                    ]);
                    let inline_ext = rlp_list(&[rlp_str(&encode_hp(&[0x5], false)), inline_leaf]);
                    assert!(inline_ext.len() < 32);
                    let other_tail = key_nibbles_vec(&k, 1, 64);
                    let other_leaf = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&other_tail, true)),
                        rlp_str(&rng.bytes(40)),
                    ]));
                    let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                    br[0] = rlp_str(keccak256(&other_leaf).as_slice());
                    br[1] = inline_ext;
                    let root_branch = Bytes::from(rlp_list(&br));
                    let pre_root = keccak256(&root_branch);
                    let witness = vec![root_branch, other_leaf];
                    let mut muts = BTreeMap::new();
                    k.0[0] = 0x15;
                    muts.insert(k, Some(rng.bytes(40)));
                    assert!(run_old_zeth_mpt(pre_root, &witness, &[k], &muts, true).is_err());
                    assert!(run_new_resolver(pre_root, &witness, None, &[k], &muts).is_err());
                } else {
                    let all_nibs = key_nibbles_vec(&k, 0, 64);
                    let sib_leaf = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&[0x3], true)),
                        rlp_str(&rng.bytes(40)),
                    ]));
                    let sib_leaf2 = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&[0x4], true)),
                        rlp_str(&rng.bytes(40)),
                    ]));
                    let mut child_br = vec![vec![EMPTY_STRING_CODE]; 17];
                    child_br[0] = rlp_str(keccak256(&sib_leaf).as_slice());
                    child_br[1] = rlp_str(keccak256(&sib_leaf2).as_slice());
                    let branch = Bytes::from(rlp_list(&child_br));
                    let ext64 = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&all_nibs, false)),
                        rlp_str(keccak256(&branch).as_slice()),
                    ]));
                    let pre_root = keccak256(&ext64);
                    let witness = vec![ext64, branch, sib_leaf, sib_leaf2];
                    let mut muts = BTreeMap::new();
                    muts.insert(k, Some(rng.bytes(40)));
                    assert!(run_old_zeth_mpt(pre_root, &witness, &[], &muts, true).is_err());
                    assert!(run_new_resolver(pre_root, &witness, None, &[], &muts).is_err());
                }
            }
            cases
        }

        fn check_malformed_leaves_and_rlp(rng: &mut Rng, cases: usize) -> usize {
            for case_idx in 0..cases {
                if case_idx < 850 {
                    let kind = case_idx % 4;
                    let multi = (case_idx / 4) % 2 == 1;
                    let (pre_root, witness, k, muts) = match kind {
                        0 => {
                            let mut k = rng.b256();
                            k.0[0] = (1u8 << 4) | (k.0[0] & 0x0f);
                            k.0[31] &= 0xfe;
                            let mut l = k;
                            l.0[31] |= 1;
                            let mut over_nibs = key_nibbles_vec(&k, 1, 64);
                            over_nibs.push((rng.next_u64() & 0xf) as u8);
                            let bad_leaf = Bytes::from(rlp_list(&[
                                rlp_str(&encode_hp(&over_nibs, true)),
                                rlp_str(&rng.bytes(40)),
                            ]));
                            let mut other = k;
                            other.0[0] = (2u8 << 4) | (other.0[0] & 0x0f);
                            let other_leaf = Bytes::from(rlp_list(&[
                                rlp_str(&encode_hp(&key_nibbles_vec(&other, 1, 64), true)),
                                rlp_str(&rng.bytes(40)),
                            ]));
                            let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                            br[1] = rlp_str(keccak256(&bad_leaf).as_slice());
                            br[2] = rlp_str(keccak256(&other_leaf).as_slice());
                            let root_br = Bytes::from(rlp_list(&br));
                            let root = keccak256(&root_br);
                            let mut muts = BTreeMap::new();
                            muts.insert(k, Some(rng.bytes(40)));
                            if multi {
                                muts.insert(l, Some(rng.bytes(40)));
                            }
                            (root, vec![root_br, bad_leaf, other_leaf], k, muts)
                        }
                        1 => {
                            let ext_len = 58 + rng.range(3);
                            let mut k = rng.b256();
                            k.0[31] &= 0xfe;
                            let mut l = k;
                            l.0[31] |= 1;
                            let br_nib = walk::key_nibble(&k, ext_len) as usize;
                            let sib_nib = (br_nib + 1) & 0xf;
                            let mut over_nibs = key_nibbles_vec(&k, ext_len + 1, 64);
                            over_nibs.push((rng.next_u64() & 0xf) as u8);
                            let inline_bad = rlp_list(&[
                                rlp_str(&encode_hp(&over_nibs, true)),
                                rlp_str(&[1 + (rng.range(9) as u8)]),
                            ]);
                            assert!(inline_bad.len() < 32);
                            let sib_nibs = vec![0x3; 64 - (ext_len + 1)];
                            let inline_sib =
                                rlp_list(&[rlp_str(&encode_hp(&sib_nibs, true)), rlp_str(&[0x02])]);
                            assert!(inline_sib.len() < 32);
                            let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                            br[br_nib] = inline_bad;
                            br[sib_nib] = inline_sib;
                            let deep_br = Bytes::from(rlp_list(&br));
                            let ext_nibs = key_nibbles_vec(&k, 0, ext_len);
                            let deep_ext = Bytes::from(rlp_list(&[
                                rlp_str(&encode_hp(&ext_nibs, false)),
                                rlp_str(keccak256(&deep_br).as_slice()),
                            ]));
                            let root = keccak256(&deep_ext);
                            let mut muts = BTreeMap::new();
                            muts.insert(k, Some(rng.bytes(40)));
                            if multi {
                                muts.insert(l, Some(rng.bytes(40)));
                            }
                            (root, vec![deep_ext, deep_br], k, muts)
                        }
                        2 => {
                            let mut k = rng.b256();
                            k.0[0] = (1u8 << 4) | (k.0[0] & 0x0f);
                            k.0[31] &= 0xfe;
                            let mut l = k;
                            l.0[31] |= 1;
                            let short_len = 1 + rng.range(16);
                            let short_nibs = key_nibbles_vec(&k, 1, 1 + short_len);
                            let bad_leaf = Bytes::from(rlp_list(&[
                                rlp_str(&encode_hp(&short_nibs, true)),
                                rlp_str(&rng.bytes(40)),
                            ]));
                            let mut other = k;
                            other.0[0] = (2u8 << 4) | (other.0[0] & 0x0f);
                            let other_leaf = Bytes::from(rlp_list(&[
                                rlp_str(&encode_hp(&key_nibbles_vec(&other, 1, 64), true)),
                                rlp_str(&rng.bytes(40)),
                            ]));
                            let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                            br[1] = rlp_str(keccak256(&bad_leaf).as_slice());
                            br[2] = rlp_str(keccak256(&other_leaf).as_slice());
                            let root_br = Bytes::from(rlp_list(&br));
                            let root = keccak256(&root_br);
                            let mut muts = BTreeMap::new();
                            muts.insert(k, Some(rng.bytes(40)));
                            if multi {
                                muts.insert(l, Some(rng.bytes(40)));
                            }
                            (root, vec![root_br, bad_leaf, other_leaf], k, muts)
                        }
                        _ => {
                            let mut k = rng.b256();
                            k.0[0] = (1u8 << 4) | (k.0[0] & 0x0f);
                            k.0[31] &= 0xfe;
                            let mut l = k;
                            l.0[31] |= 1;
                            let short_len = 1 + rng.range(6);
                            let short_nibs = key_nibbles_vec(&k, 1, 1 + short_len);
                            let inline_bad = rlp_list(&[
                                rlp_str(&encode_hp(&short_nibs, true)),
                                rlp_str(&[1 + (rng.range(9) as u8)]),
                            ]);
                            assert!(inline_bad.len() < 32);
                            let mut other = k;
                            other.0[0] = (2u8 << 4) | (other.0[0] & 0x0f);
                            let other_leaf = Bytes::from(rlp_list(&[
                                rlp_str(&encode_hp(&key_nibbles_vec(&other, 1, 64), true)),
                                rlp_str(&rng.bytes(40)),
                            ]));
                            let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                            br[1] = inline_bad;
                            br[2] = rlp_str(keccak256(&other_leaf).as_slice());
                            let root_br = Bytes::from(rlp_list(&br));
                            let root = keccak256(&root_br);
                            let mut muts = BTreeMap::new();
                            muts.insert(k, Some(rng.bytes(40)));
                            if multi {
                                muts.insert(l, Some(rng.bytes(40)));
                            }
                            (root, vec![root_br, other_leaf], k, muts)
                        }
                    };
                    assert!(
                        run_old_zeth_mpt(pre_root, &witness, &[k], &muts, true).is_err(),
                        "old zeth-mpt must reject bad leaf case {case_idx}"
                    );
                    assert!(
                        run_new_resolver(pre_root, &witness, None, &[k], &muts).is_err(),
                        "new resolver must reject bad leaf case {case_idx}"
                    );
                } else {
                    let d1 = rlp_str(rng.b256().as_slice());
                    let d2 = rlp_str(rng.b256().as_slice());
                    let bad_node: Bytes = match case_idx % 9 {
                        0 => {
                            let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                            br[0] = d1;
                            br[1] = d2;
                            br[16] = rlp_str(&[0x42]);
                            Bytes::from(rlp_list(&br))
                        }
                        1 => {
                            let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                            br[0] = d1;
                            Bytes::from(rlp_list(&br))
                        }
                        2 => Bytes::from(rlp_str(&[0x12, 0x34])),
                        3 => {
                            let flag = (4 + rng.range(12)) as u8;
                            Bytes::from(rlp_list(&[rlp_str(&[flag << 4, 0x12]), rlp_str(&[0x01])]))
                        }
                        4 => {
                            let mut hp65 = vec![0x31u8];
                            hp65.extend(core::iter::repeat_n(0xaa, 32));
                            Bytes::from(rlp_list(&[rlp_str(&hp65), rlp_str(&[0x01])]))
                        }
                        5 => Bytes::from(vec![0xc4, 0x81, 0x20, 0x81, 0x01]),
                        6 => {
                            let mut v = rlp_list(&[rlp_str(&[0x20, 0x12]), rlp_str(&[0x01])]);
                            v.push(0x80);
                            Bytes::from(v)
                        }
                        7 => Bytes::from(rlp_list(&[
                            rlp_str(&[0x20, 0x12]),
                            rlp_list(&[rlp_str(&[0x01])]),
                        ])),
                        _ => Bytes::from(rlp_list(&[
                            rlp_str(&[0x20]),
                            rlp_str(&[0x01]),
                            rlp_str(&[0x02]),
                        ])),
                    };
                    let pre_root = keccak256(&bad_node);
                    let witness = vec![bad_node];
                    let k = rng.b256();
                    let mut muts = BTreeMap::new();
                    muts.insert(k, Some(rng.bytes(40)));
                    assert!(
                        run_old_zeth_mpt(pre_root, &witness, &[k], &muts, true).is_err(),
                        "old zeth-mpt must reject bad RLP case {case_idx}"
                    );
                    assert!(
                        run_new_resolver(pre_root, &witness, None, &[k], &muts).is_err(),
                        "new resolver must reject bad RLP case {case_idx}"
                    );
                }
            }
            cases
        }

        fn check_two_child_collapse_corrupt_sibling(rng: &mut Rng, cases: usize) -> usize {
            for case_idx in 0..cases {
                let nib_a = rng.range(16) as u8;
                let nib_b = (nib_a + 1 + (rng.range(15) as u8)) & 0xf;
                let shared_len = rng.range(5);
                let mut nibs_a = vec![0u8; 64];
                for n in &mut nibs_a {
                    *n = (rng.next_u64() & 0xf) as u8;
                }
                let mut nibs_b = nibs_a.clone();
                for n in &mut nibs_b[shared_len + 1..] {
                    *n = (rng.next_u64() & 0xf) as u8;
                }
                nibs_a[shared_len] = nib_a;
                nibs_b[shared_len] = nib_b;
                let k_a = key_from_nibbles(&nibs_a);
                let k_b = key_from_nibbles(&nibs_b);
                let val_a = rng.bytes(40);
                let val_b = rng.bytes(40);
                let initial = BTreeMap::from([(k_a, val_a), (k_b, val_b.clone())]);
                let (pre_root, full_witness) = alloy_root_and_witness(&initial);
                let (ordered, valid_idx) = build_bfs_trie_index(pre_root, &full_witness);

                let leaf_b_bytes = Bytes::from(rlp_list(&[
                    rlp_str(&encode_hp(&nibs_b[shared_len + 1..], true)),
                    rlp_str(&val_b),
                ]));
                let leaf_b_hash = keccak256(&leaf_b_bytes);
                let leaf_b_slot = ordered
                    .iter()
                    .position(|n| keccak256(n) == leaf_b_hash)
                    .expect("leaf_b slot");
                let mut del_a = BTreeMap::new();
                del_a.insert(k_a, None);

                match case_idx % 3 {
                    0 => {
                        let pruned: Vec<Bytes> = ordered
                            .iter()
                            .enumerate()
                            .filter_map(|(i, n)| (i != leaf_b_slot).then(|| n.clone()))
                            .collect();
                        assert!(run_old_zeth_mpt(pre_root, &pruned, &[], &del_a, false).is_err());
                        assert!(run_new_resolver(pre_root, &pruned, None, &[], &del_a).is_err());
                    }
                    1 => {
                        let mut corrupted = ordered.clone();
                        let mut bad = corrupted[leaf_b_slot].to_vec();
                        let flip_idx = rng.range(bad.len());
                        bad[flip_idx] ^= 0xff;
                        corrupted[leaf_b_slot] = Bytes::from(bad);
                        assert!(run_old_zeth_mpt(pre_root, &corrupted, &[], &del_a, false).is_err());
                        assert!(run_new_resolver(pre_root, &corrupted, None, &[], &del_a).is_err());
                        assert!(run_new_resolver(
                            pre_root,
                            &corrupted,
                            Some(valid_idx),
                            &[],
                            &del_a,
                        )
                        .is_err());
                    }
                    _ => {
                        let leaf_a_slot = ordered
                            .iter()
                            .enumerate()
                            .position(|(i, _)| {
                                i != leaf_b_slot
                                    && (valid_idx.node_meta[i] >> META_KIND_SHIFT) == META_KIND_LEAF
                            })
                            .expect("leaf_a slot");
                        let remap = |s1: u32| -> u32 {
                            let s0 = (s1 - 1) as usize;
                            let target = if s0 == leaf_b_slot { leaf_a_slot } else { s0 };
                            let shifted = if target > leaf_b_slot {
                                target - 1
                            } else {
                                target
                            };
                            (shifted + 1) as u32
                        };
                        let aliased_witness: Vec<Bytes> = ordered
                            .iter()
                            .enumerate()
                            .filter_map(|(i, n)| (i != leaf_b_slot).then(|| n.clone()))
                            .collect();
                        let mut aliased_meta = Vec::with_capacity(aliased_witness.len());
                        for (i, &m) in valid_idx.node_meta.iter().enumerate() {
                            if i == leaf_b_slot {
                                continue;
                            }
                            let kind = m >> META_KIND_SHIFT;
                            if kind == META_KIND_EXT {
                                let c = (m & 0xffff_ffff) as u32;
                                let nc = if c == 0 { 0 } else { remap(c) };
                                aliased_meta
                                    .push((META_KIND_EXT << META_KIND_SHIFT) | u64::from(nc));
                            } else {
                                aliased_meta.push(m);
                            }
                        }
                        let aliased_edges: Vec<u32> =
                            valid_idx.edges.iter().map(|&e| remap(e)).collect();
                        let aliased_idx = TrieIndex {
                            account_root_slot: 1,
                            node_meta: aliased_meta,
                            edges: aliased_edges,
                        };
                        assert!(validate_trie_index(
                            aliased_idx.account_root_slot,
                            &aliased_idx.node_meta,
                            &aliased_idx.edges,
                        )
                        .is_ok());
                        assert!(
                            run_old_zeth_mpt(pre_root, &aliased_witness, &[], &del_a, false)
                                .is_err()
                        );
                        assert!(run_new_resolver(
                            pre_root,
                            &aliased_witness,
                            Some(aliased_idx),
                            &[],
                            &del_a,
                        )
                        .is_err());
                    }
                }
            }
            cases
        }

        fn check_warm_slot_aliasing(rng: &mut Rng, cases: usize) -> usize {
            for case_idx in 0..cases {
                if case_idx < 500 {
                    let nib_a = rng.range(16) as u8;
                    let nib_b = (nib_a + 1 + (rng.range(15) as u8)) & 0xf;
                    let mut k_a = rng.b256();
                    let mut k_b = rng.b256();
                    k_a.0[0] = (nib_a << 4) | (k_a.0[0] & 0x0f);
                    k_b.0[0] = (nib_b << 4) | (k_b.0[0] & 0x0f);
                    let val_a = rng.bytes(40);
                    let val_b = rng.bytes(40);
                    let initial = BTreeMap::from([(k_a, val_a.clone()), (k_b, val_b)]);
                    let (pre_root, full_witness) = alloy_root_and_witness(&initial);
                    let (ordered, valid_idx) = build_bfs_trie_index(pre_root, &full_witness);
                    let leaf_a_bytes = Bytes::from(rlp_list(&[
                        rlp_str(&encode_hp(&key_nibbles_vec(&k_a, 1, 64), true)),
                        rlp_str(&val_a),
                    ]));
                    let leaf_a_hash = keccak256(&leaf_a_bytes);
                    let leaf_a_slot = ordered
                        .iter()
                        .position(|n| keccak256(n) == leaf_a_hash)
                        .expect("leaf_a slot");
                    let aliased_witness = vec![ordered[0].clone(), ordered[leaf_a_slot].clone()];
                    let root_mask = (valid_idx.node_meta[0] & 0xffff) as u16;
                    let aliased_idx = TrieIndex {
                        account_root_slot: 1,
                        node_meta: vec![
                            (META_KIND_BRANCH << META_KIND_SHIFT) | u64::from(root_mask),
                            META_KIND_LEAF << META_KIND_SHIFT,
                        ],
                        edges: vec![2, 2],
                    };
                    assert!(validate_trie_index(
                        aliased_idx.account_root_slot,
                        &aliased_idx.node_meta,
                        &aliased_idx.edges,
                    )
                    .is_ok());

                    let old_first = run_old_zeth_mpt(
                        pre_root,
                        &aliased_witness,
                        &[k_a],
                        &BTreeMap::new(),
                        true,
                    )
                    .expect("first read succeeds in old zeth-mpt");
                    assert_eq!(old_first.0, vec![Some(val_a.clone())]);

                    let mut resolver =
                        WitnessResolver::new_with_index(&aliased_witness, aliased_idx);
                    let AccountRoot::Resolved(root_slot) =
                        resolver.authenticate_account_root(pre_root).unwrap()
                    else {
                        panic!("expected resolved root");
                    };
                    let (slot_got, range_got) = resolver
                        .walk_from_slot(root_slot, &k_a)
                        .unwrap()
                        .expect("first read hits warm leaf");
                    assert_eq!(slot_got, 1);
                    assert_eq!(&resolver.entry(slot_got)[range_got], val_a.as_slice());

                    let mut mut_b = BTreeMap::new();
                    mut_b.insert(k_b, Some(rng.bytes(40)));
                    if case_idx % 2 == 0 {
                        assert!(run_old_zeth_mpt(
                            pre_root,
                            &aliased_witness,
                            &[k_a, k_b],
                            &BTreeMap::new(),
                            true,
                        )
                        .is_err());
                        let second = catch_unwind(AssertUnwindSafe(|| {
                            resolver.walk_from_slot(root_slot, &k_b)
                        }));
                        assert!(
                            matches!(second, Err(_) | Ok(Err(_))),
                            "warm-slot alias read must reject case {case_idx}"
                        );
                    } else {
                        assert!(
                            run_old_zeth_mpt(pre_root, &aliased_witness, &[k_a], &mut_b, true)
                                .is_err()
                        );
                        let val_new = rng.bytes(40);
                        let updates = [Update {
                            key: k_b,
                            value: Some((0, val_new.len() as u32)),
                        }];
                        let mut scratch = AlignedBuf::new();
                        let second = catch_unwind(AssertUnwindSafe(|| {
                            resolver.compute_post_root(
                                Some(root_slot),
                                &updates,
                                &val_new,
                                &mut scratch,
                            )
                        }));
                        assert!(
                            matches!(second, Err(_) | Ok(Err(_))),
                            "warm-slot alias write must reject case {case_idx}"
                        );
                    }
                } else {
                    let k_a = rng.b256();
                    let k_b = rng.b256();
                    let (root_a, nodes_a) =
                        alloy_root_and_witness(&BTreeMap::from([(k_a, rng.bytes(32))]));
                    let (root_b, _) =
                        alloy_root_and_witness(&BTreeMap::from([(k_b, rng.bytes(32))]));
                    assert_ne!(root_a, root_b);
                    let idx = TrieIndex {
                        account_root_slot: 1,
                        node_meta: vec![META_KIND_LEAF << META_KIND_SHIFT],
                        edges: Vec::new(),
                    };
                    assert!(
                        validate_trie_index(idx.account_root_slot, &idx.node_meta, &idx.edges)
                            .is_ok()
                    );
                    let mut resolver = WitnessResolver::new_with_index(&nodes_a, idx);
                    let warmed = resolver
                        .resolve_storage_root(1, le_words_32(root_a.as_slice()))
                        .expect("first storage root warms slot 0");
                    assert_eq!(warmed, 0);

                    assert!(
                        run_old_zeth_mpt(root_b, &nodes_a, &[k_b], &BTreeMap::new(), true).is_err()
                    );
                    let aliased = catch_unwind(AssertUnwindSafe(|| {
                        resolver.resolve_storage_root(1, le_words_32(root_b.as_slice()))
                    }));
                    assert!(
                        matches!(aliased, Err(_) | Ok(Err(_))),
                        "warm storage-root alias must reject case {case_idx}"
                    );
                }
            }
            cases
        }

        fn check_structural_updates_with_malformed_neighbors(rng: &mut Rng, cases: usize) -> usize {
            for case_idx in 0..cases {
                match case_idx % 6 {
                    0 => {
                        let nib_valid = rng.range(16) as u8;
                        let nib_ext = (nib_valid + 1 + (rng.range(15) as u8)) & 0xf;
                        let sub_nib = rng.range(16) as u8;
                        let sub_other = (sub_nib + 1 + (rng.range(15) as u8)) & 0xf;
                        let ext_nib = rng.range(16) as u8;
                        let div_nib = (ext_nib + 1 + (rng.range(15) as u8)) & 0xf;

                        let mut k_valid = rng.b256();
                        k_valid.0[0] = (nib_valid << 4) | sub_nib;
                        let mut k_other = rng.b256();
                        k_other.0[0] = (nib_valid << 4) | sub_other;
                        let mut k_div = rng.b256();
                        k_div.0[0] = (nib_ext << 4) | div_nib;

                        let leaf_l = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&key_nibbles_vec(&k_valid, 2, 64), true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let leaf_other = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&key_nibbles_vec(&k_other, 2, 64), true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let leaf_l_hash = keccak256(&leaf_l);
                        let mut sub_br = vec![vec![EMPTY_STRING_CODE]; 17];
                        sub_br[sub_nib as usize] = rlp_str(leaf_l_hash.as_slice());
                        sub_br[sub_other as usize] = rlp_str(keccak256(&leaf_other).as_slice());
                        let sub_branch = Bytes::from(rlp_list(&sub_br));
                        let bad_ext = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&[ext_nib], false)),
                            rlp_str(leaf_l_hash.as_slice()),
                        ]));
                        let mut top = vec![vec![EMPTY_STRING_CODE]; 17];
                        top[nib_valid as usize] = rlp_str(keccak256(&sub_branch).as_slice());
                        top[nib_ext as usize] = rlp_str(keccak256(&bad_ext).as_slice());
                        let root_branch = Bytes::from(rlp_list(&top));
                        let pre_root = keccak256(&root_branch);

                        let witness = vec![root_branch, sub_branch, bad_ext, leaf_l, leaf_other];
                        let (root_e0, root_e1) = if nib_valid < nib_ext {
                            (2u32, 3u32)
                        } else {
                            (3u32, 2u32)
                        };
                        let (sub_e0, sub_e1) = if sub_nib < sub_other {
                            (4u32, 5u32)
                        } else {
                            (5u32, 4u32)
                        };
                        let root_mask = (1u16 << nib_valid) | (1u16 << nib_ext);
                        let sub_mask = (1u16 << sub_nib) | (1u16 << sub_other);
                        let make_idx = |ext_child_hint: u64| {
                            let idx = TrieIndex {
                                account_root_slot: 1,
                                node_meta: vec![
                                    (META_KIND_BRANCH << META_KIND_SHIFT) | u64::from(root_mask),
                                    (META_KIND_BRANCH << META_KIND_SHIFT)
                                        | (2u64 << 16)
                                        | u64::from(sub_mask),
                                    (META_KIND_EXT << META_KIND_SHIFT) | ext_child_hint,
                                    META_KIND_LEAF << META_KIND_SHIFT,
                                    META_KIND_LEAF << META_KIND_SHIFT,
                                ],
                                edges: vec![root_e0, root_e1, sub_e0, sub_e1],
                            };
                            assert!(validate_trie_index(
                                idx.account_root_slot,
                                &idx.node_meta,
                                &idx.edges,
                            )
                            .is_ok());
                            idx
                        };

                        let mut muts = BTreeMap::new();
                        muts.insert(k_valid, Some(rng.bytes(40)));
                        muts.insert(k_div, Some(rng.bytes(40)));
                        let reads_ab = [k_valid, k_div];
                        let reads_ba = [k_div, k_valid];

                        assert!(
                            run_old_zeth_mpt(pre_root, &witness, &reads_ab, &muts, true).is_err()
                        );
                        assert!(
                            run_new_resolver(pre_root, &witness, None, &reads_ab, &muts).is_err()
                        );
                        assert!(
                            run_new_resolver(pre_root, &witness, None, &reads_ba, &muts).is_err()
                        );
                        assert!(run_new_resolver(
                            pre_root,
                            &witness,
                            Some(make_idx(4)),
                            &[k_div],
                            &muts,
                        )
                        .is_err());
                        assert!(run_new_resolver(
                            pre_root,
                            &witness,
                            Some(make_idx(0)),
                            &reads_ab,
                            &muts,
                        )
                        .is_err());
                        assert!(run_new_resolver(
                            pre_root,
                            &witness,
                            Some(make_idx(0)),
                            &reads_ba,
                            &muts,
                        )
                        .is_err());
                        assert!(run_new_resolver(
                            pre_root,
                            &witness,
                            Some(make_idx(0)),
                            &[],
                            &muts,
                        )
                        .is_err());
                    }
                    1 => {
                        let nib_valid = rng.range(16) as u8;
                        let nib_ext = (nib_valid + 1 + (rng.range(15) as u8)) & 0xf;
                        let ext_nib = rng.range(16) as u8;
                        let div_nib = (ext_nib + 1 + (rng.range(15) as u8)) & 0xf;
                        let mut k_valid = rng.b256();
                        k_valid.0[0] = (nib_valid << 4) | (k_valid.0[0] & 0x0f);
                        let mut k_div = rng.b256();
                        k_div.0[0] = (nib_ext << 4) | div_nib;

                        let valid_leaf = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&key_nibbles_vec(&k_valid, 1, 64), true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let unresolved_digest = rng.b256();
                        let ext_node = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&[ext_nib], false)),
                            rlp_str(unresolved_digest.as_slice()),
                        ]));
                        let mut top = vec![vec![EMPTY_STRING_CODE]; 17];
                        top[nib_valid as usize] = rlp_str(keccak256(&valid_leaf).as_slice());
                        top[nib_ext as usize] = rlp_str(keccak256(&ext_node).as_slice());
                        let root_branch = Bytes::from(rlp_list(&top));
                        let pre_root = keccak256(&root_branch);
                        let witness = vec![root_branch, valid_leaf, ext_node];
                        let (ordered, idx) = build_bfs_trie_index(pre_root, &witness);

                        let mut muts = BTreeMap::new();
                        muts.insert(k_div, Some(rng.bytes(40)));
                        let reads = [k_valid, k_div];
                        let old_res = run_old_zeth_mpt(pre_root, &witness, &reads, &muts, true)
                            .expect("genuinely unresolved ext sibling must pass old zeth-mpt");
                        let new_legacy = run_new_resolver(pre_root, &witness, None, &reads, &muts)
                            .expect("genuinely unresolved ext sibling must pass legacy");
                        let new_idx =
                            run_new_resolver(pre_root, &ordered, Some(idx), &reads, &muts)
                                .expect("genuinely unresolved ext sibling must pass preindexed");
                        assert_eq!(new_legacy, old_res);
                        assert_eq!(new_idx, old_res);
                    }
                    2 => {
                        let nib_leaf = rng.range(16) as u8;
                        let nib_inline_ext = (nib_leaf + 1 + (rng.range(15) as u8)) & 0xf;
                        let mut k_a = rng.b256();
                        k_a.0[0] = (nib_leaf << 4) | (k_a.0[0] & 0x0f);
                        let mut k_b = k_a;
                        k_b.0[1] ^= 0xff;
                        let leaf_a = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&key_nibbles_vec(&k_a, 1, 64), true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let leaf_a_hash = keccak256(&leaf_a);
                        let inline_ext = rlp_list(&[
                            rlp_str(&encode_hp(&[0x5], false)),
                            rlp_str(leaf_a_hash.as_slice()),
                        ]);
                        let mut top = vec![vec![EMPTY_STRING_CODE]; 17];
                        top[nib_leaf as usize] = rlp_str(leaf_a_hash.as_slice());
                        top[nib_inline_ext as usize] = inline_ext;
                        let root_branch = Bytes::from(rlp_list(&top));
                        let pre_root = keccak256(&root_branch);
                        let witness = vec![root_branch, leaf_a];
                        let idx = TrieIndex {
                            account_root_slot: 1,
                            node_meta: vec![
                                (META_KIND_BRANCH << META_KIND_SHIFT) | (1u64 << nib_leaf),
                                META_KIND_LEAF << META_KIND_SHIFT,
                            ],
                            edges: vec![2],
                        };
                        assert!(validate_trie_index(
                            idx.account_root_slot,
                            &idx.node_meta,
                            &idx.edges,
                        )
                        .is_ok());

                        let mut muts = BTreeMap::new();
                        muts.insert(k_b, Some(rng.bytes(40)));
                        assert!(run_old_zeth_mpt(pre_root, &witness, &[k_a], &muts, true).is_err());
                        assert!(run_new_resolver(pre_root, &witness, None, &[k_a], &muts).is_err());
                        assert!(
                            run_new_resolver(pre_root, &witness, Some(idx), &[k_a], &muts).is_err()
                        );
                    }
                    3 => {
                        let nib_del = rng.range(16) as u8;
                        let nib_sib = (nib_del + 1 + (rng.range(15) as u8)) & 0xf;
                        let wrap_ext = (case_idx / 6) % 2 == 1;
                        let ext_len = if wrap_ext { 1 + rng.range(3) } else { 0 };
                        let mut k_del = rng.b256();
                        let mut del_nibs = key_nibbles_vec(&k_del, 0, 64);
                        del_nibs[ext_len] = nib_del;
                        k_del = key_from_nibbles(&del_nibs);

                        let leaf_del = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&del_nibs[ext_len + 1..], true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let sib_len = if wrap_ext {
                            64 - ext_len + rng.range(ext_len)
                        } else {
                            64
                        };
                        let mut sib_nibs = Vec::with_capacity(sib_len);
                        for _ in 0..sib_len {
                            sib_nibs.push((rng.next_u64() & 0xf) as u8);
                        }
                        let leaf_sib = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&sib_nibs, true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                        br[nib_del as usize] = rlp_str(keccak256(&leaf_del).as_slice());
                        br[nib_sib as usize] = rlp_str(keccak256(&leaf_sib).as_slice());
                        let branch = Bytes::from(rlp_list(&br));
                        let (pre_root, witness) = if wrap_ext {
                            let ext_node = Bytes::from(rlp_list(&[
                                rlp_str(&encode_hp(&del_nibs[..ext_len], false)),
                                rlp_str(keccak256(&branch).as_slice()),
                            ]));
                            (
                                keccak256(&ext_node),
                                vec![ext_node, branch, leaf_del, leaf_sib],
                            )
                        } else {
                            (keccak256(&branch), vec![branch, leaf_del, leaf_sib])
                        };
                        let (ordered, idx) = build_bfs_trie_index(pre_root, &witness);
                        let mut del = BTreeMap::new();
                        del.insert(k_del, None);

                        assert!(run_old_zeth_mpt(pre_root, &witness, &[], &del, true).is_err());
                        assert!(run_new_resolver(pre_root, &witness, None, &[], &del).is_err());
                        assert!(run_new_resolver(pre_root, &ordered, Some(idx), &[], &del).is_err());
                    }
                    4 => {
                        let nib_valid = rng.range(16) as u8;
                        let nib_mid = (nib_valid + 1 + (rng.range(15) as u8)) & 0xf;
                        let sub_nib = rng.range(16) as u8;
                        let sub_other = (sub_nib + 1 + (rng.range(15) as u8)) & 0xf;
                        let mid_del = rng.range(16) as u8;
                        let mid_ext = (mid_del + 1 + (rng.range(15) as u8)) & 0xf;

                        let mut k_valid = rng.b256();
                        k_valid.0[0] = (nib_valid << 4) | sub_nib;
                        let mut k_other = rng.b256();
                        k_other.0[0] = (nib_valid << 4) | sub_other;
                        let mut k_del = rng.b256();
                        k_del.0[0] = (nib_mid << 4) | mid_del;

                        let leaf_l = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&key_nibbles_vec(&k_valid, 2, 64), true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let leaf_other = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&key_nibbles_vec(&k_other, 2, 64), true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let leaf_del = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&key_nibbles_vec(&k_del, 2, 64), true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let leaf_l_hash = keccak256(&leaf_l);
                        let mut sub_br = vec![vec![EMPTY_STRING_CODE]; 17];
                        sub_br[sub_nib as usize] = rlp_str(leaf_l_hash.as_slice());
                        sub_br[sub_other as usize] = rlp_str(keccak256(&leaf_other).as_slice());
                        let sub_branch = Bytes::from(rlp_list(&sub_br));
                        let bad_ext = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&[0x8], false)),
                            rlp_str(leaf_l_hash.as_slice()),
                        ]));
                        let mut mid_br = vec![vec![EMPTY_STRING_CODE]; 17];
                        mid_br[mid_del as usize] = rlp_str(keccak256(&leaf_del).as_slice());
                        mid_br[mid_ext as usize] = rlp_str(keccak256(&bad_ext).as_slice());
                        let mid_branch = Bytes::from(rlp_list(&mid_br));
                        let mut top = vec![vec![EMPTY_STRING_CODE]; 17];
                        top[nib_valid as usize] = rlp_str(keccak256(&sub_branch).as_slice());
                        top[nib_mid as usize] = rlp_str(keccak256(&mid_branch).as_slice());
                        let root_branch = Bytes::from(rlp_list(&top));
                        let pre_root = keccak256(&root_branch);

                        let witness = vec![
                            root_branch,
                            sub_branch,
                            mid_branch,
                            leaf_l,
                            leaf_other,
                            leaf_del,
                            bad_ext,
                        ];
                        let (r0, r1) = if nib_valid < nib_mid {
                            (2u32, 3u32)
                        } else {
                            (3u32, 2u32)
                        };
                        let (s0, s1) = if sub_nib < sub_other {
                            (4u32, 5u32)
                        } else {
                            (5u32, 4u32)
                        };
                        let (m0, m1) = if mid_del < mid_ext {
                            (6u32, 7u32)
                        } else {
                            (7u32, 6u32)
                        };
                        let omitted_idx = TrieIndex {
                            account_root_slot: 1,
                            node_meta: vec![
                                (META_KIND_BRANCH << META_KIND_SHIFT)
                                    | u64::from((1u16 << nib_valid) | (1u16 << nib_mid)),
                                (META_KIND_BRANCH << META_KIND_SHIFT)
                                    | (2u64 << 16)
                                    | u64::from((1u16 << sub_nib) | (1u16 << sub_other)),
                                (META_KIND_BRANCH << META_KIND_SHIFT)
                                    | (4u64 << 16)
                                    | u64::from((1u16 << mid_del) | (1u16 << mid_ext)),
                                META_KIND_LEAF << META_KIND_SHIFT,
                                META_KIND_LEAF << META_KIND_SHIFT,
                                META_KIND_LEAF << META_KIND_SHIFT,
                                META_KIND_EXT << META_KIND_SHIFT,
                            ],
                            edges: vec![r0, r1, s0, s1, m0, m1],
                        };
                        assert!(validate_trie_index(
                            omitted_idx.account_root_slot,
                            &omitted_idx.node_meta,
                            &omitted_idx.edges,
                        )
                        .is_ok());

                        let mut muts = BTreeMap::new();
                        muts.insert(k_del, None);
                        assert!(
                            run_old_zeth_mpt(pre_root, &witness, &[k_valid], &muts, true).is_err()
                        );
                        assert!(
                            run_new_resolver(pre_root, &witness, None, &[k_valid], &muts).is_err()
                        );
                        assert!(run_new_resolver(
                            pre_root,
                            &witness,
                            Some(omitted_idx.clone()),
                            &[k_valid],
                            &muts,
                        )
                        .is_err());
                        let mut muts_both = muts;
                        muts_both.insert(k_valid, Some(rng.bytes(40)));
                        assert!(run_new_resolver(
                            pre_root,
                            &witness,
                            Some(omitted_idx),
                            &[],
                            &muts_both,
                        )
                        .is_err());
                    }
                    _ => {
                        let nib_del = rng.range(16) as u8;
                        let nib_sib = (nib_del + 1 + (rng.range(15) as u8)) & 0xf;
                        let ext_a_len = 1 + rng.range(4);
                        let ext_b_len = 64 - ext_a_len + rng.range(ext_a_len);
                        let mut del_nibs = key_nibbles_vec(&rng.b256(), 0, 64);
                        del_nibs[ext_a_len] = nib_del;
                        let k_del = key_from_nibbles(&del_nibs);

                        let leaf_del = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&del_nibs[ext_a_len + 1..], true)),
                            rlp_str(&rng.bytes(40)),
                        ]));
                        let mut ext_b_nibs = Vec::with_capacity(ext_b_len);
                        for _ in 0..ext_b_len {
                            ext_b_nibs.push((rng.next_u64() & 0xf) as u8);
                        }
                        let unresolved_branch = rng.b256();
                        let ext_b = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&ext_b_nibs, false)),
                            rlp_str(unresolved_branch.as_slice()),
                        ]));
                        let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
                        br[nib_del as usize] = rlp_str(keccak256(&leaf_del).as_slice());
                        br[nib_sib as usize] = rlp_str(keccak256(&ext_b).as_slice());
                        let branch = Bytes::from(rlp_list(&br));
                        let ext_a = Bytes::from(rlp_list(&[
                            rlp_str(&encode_hp(&del_nibs[..ext_a_len], false)),
                            rlp_str(keccak256(&branch).as_slice()),
                        ]));
                        let pre_root = keccak256(&ext_a);
                        let witness = vec![ext_a, branch, leaf_del, ext_b];
                        let (ordered, idx) = build_bfs_trie_index(pre_root, &witness);
                        let mut del = BTreeMap::new();
                        del.insert(k_del, None);

                        assert!(run_old_zeth_mpt(pre_root, &witness, &[], &del, true).is_err());
                        assert!(run_new_resolver(pre_root, &witness, None, &[], &del).is_err());
                        assert!(run_new_resolver(pre_root, &ordered, Some(idx), &[], &del).is_err());
                    }
                }
            }
            cases
        }

        #[test]
        fn rejects_extension_split_and_collapse_with_non_branch_child() {
            let k1 = keccak256(Address::repeat_byte(0x22));
            let k2 = keccak256(Address::repeat_byte(0x33));
            assert_eq!(k1.0[0], 0x2a);
            assert_eq!(k2.0[0], 0x37);

            let leaf_l = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&key_nibbles_vec(&k1, 2, 64), true)),
                rlp_str(&[0xaa; 40]),
            ]));
            let mut k_other = k1;
            k_other.0[0] = 0x20;
            let leaf_other = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&key_nibbles_vec(&k_other, 2, 64), true)),
                rlp_str(&[0xbb; 40]),
            ]));
            let leaf_l_hash = keccak256(&leaf_l);
            let mut sub_br = vec![vec![EMPTY_STRING_CODE]; 17];
            sub_br[0] = rlp_str(keccak256(&leaf_other).as_slice());
            sub_br[0xa] = rlp_str(leaf_l_hash.as_slice());
            let sub_branch = Bytes::from(rlp_list(&sub_br));
            let bad_ext = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&[0x8], false)),
                rlp_str(leaf_l_hash.as_slice()),
            ]));
            let mut top = vec![vec![EMPTY_STRING_CODE]; 17];
            top[2] = rlp_str(keccak256(&sub_branch).as_slice());
            top[3] = rlp_str(keccak256(&bad_ext).as_slice());
            let root_branch = Bytes::from(rlp_list(&top));
            let pre_root = keccak256(&root_branch);
            let witness = vec![root_branch, sub_branch, bad_ext, leaf_other, leaf_l];

            let make_idx = |ext_child_hint: u64| {
                let idx = TrieIndex {
                    account_root_slot: 1,
                    node_meta: vec![
                        (META_KIND_BRANCH << META_KIND_SHIFT)
                            | u64::from((1u16 << 2) | (1u16 << 3)),
                        (META_KIND_BRANCH << META_KIND_SHIFT)
                            | (2u64 << 16)
                            | u64::from((1u16 << 0) | (1u16 << 0xa)),
                        (META_KIND_EXT << META_KIND_SHIFT) | ext_child_hint,
                        META_KIND_LEAF << META_KIND_SHIFT,
                        META_KIND_LEAF << META_KIND_SHIFT,
                    ],
                    edges: vec![2, 3, 4, 5],
                };
                assert!(
                    validate_trie_index(idx.account_root_slot, &idx.node_meta, &idx.edges).is_ok()
                );
                idx
            };

            let mut muts = BTreeMap::new();
            muts.insert(k1, Some(vec![0xcc; 40]));
            muts.insert(k2, Some(vec![0xdd; 40]));

            assert!(run_old_zeth_mpt(pre_root, &witness, &[k1, k2], &muts, true).is_err());
            assert!(run_new_resolver(pre_root, &witness, None, &[k1, k2], &muts).is_err());
            assert!(run_new_resolver(pre_root, &witness, None, &[k2, k1], &muts).is_err());
            assert!(run_new_resolver(pre_root, &witness, Some(make_idx(5)), &[k2], &muts).is_err());
            assert!(
                run_new_resolver(pre_root, &witness, Some(make_idx(0)), &[k1, k2], &muts).is_err()
            );
            assert!(
                run_new_resolver(pre_root, &witness, Some(make_idx(0)), &[k2, k1], &muts).is_err()
            );
            assert!(run_new_resolver(pre_root, &witness, Some(make_idx(0)), &[], &muts).is_err());
        }

        #[test]
        fn two_child_deletion_rejects_overlong_untouched_sibling_collapse() {
            let k_del = pref_key(&[0x00], 1);
            let leaf_del = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&key_nibbles_vec(&k_del, 1, 64), true)),
                rlp_str(&[0xaa; 40]),
            ]));
            let leaf_64 = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&[0x5u8; 64], true)),
                rlp_str(&[0xbb; 40]),
            ]));
            let mut br = vec![vec![EMPTY_STRING_CODE]; 17];
            br[0] = rlp_str(keccak256(&leaf_del).as_slice());
            br[1] = rlp_str(keccak256(&leaf_64).as_slice());
            let branch = Bytes::from(rlp_list(&br));
            let pre_root = keccak256(&branch);
            let witness = vec![branch, leaf_del, leaf_64];
            let (ordered, idx) = build_bfs_trie_index(pre_root, &witness);
            let mut del = BTreeMap::new();
            del.insert(k_del, None);
            assert!(run_old_zeth_mpt(pre_root, &witness, &[], &del, true).is_err());
            assert!(run_new_resolver(pre_root, &witness, None, &[], &del).is_err());
            assert!(run_new_resolver(pre_root, &ordered, Some(idx), &[], &del).is_err());

            let k_del_ext = pref_key(&[0x50], 2);
            let leaf_del_ext = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&key_nibbles_vec(&k_del_ext, 2, 64), true)),
                rlp_str(&[0xaa; 40]),
            ]));
            let leaf_63 = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&[0x6u8; 63], true)),
                rlp_str(&[0xbb; 40]),
            ]));
            let mut sub_br = vec![vec![EMPTY_STRING_CODE]; 17];
            sub_br[0] = rlp_str(keccak256(&leaf_del_ext).as_slice());
            sub_br[1] = rlp_str(keccak256(&leaf_63).as_slice());
            let sub_branch = Bytes::from(rlp_list(&sub_br));
            let root_ext = Bytes::from(rlp_list(&[
                rlp_str(&encode_hp(&[0x5], false)),
                rlp_str(keccak256(&sub_branch).as_slice()),
            ]));
            let ext_root = keccak256(&root_ext);
            let ext_witness = vec![root_ext, sub_branch, leaf_del_ext, leaf_63];
            let (ext_ordered, ext_idx) = build_bfs_trie_index(ext_root, &ext_witness);
            let mut del_ext = BTreeMap::new();
            del_ext.insert(k_del_ext, None);
            assert!(run_old_zeth_mpt(ext_root, &ext_witness, &[], &del_ext, true).is_err());
            assert!(run_new_resolver(ext_root, &ext_witness, None, &[], &del_ext).is_err());
            assert!(
                run_new_resolver(ext_root, &ext_ordered, Some(ext_idx), &[], &del_ext).is_err()
            );
        }

        // keep: (x) 11,500-case fixed-seed differential oracle against zeth-mpt and alloy-trie required by the round-1/2 audits.
        #[test]
        fn differential_oracle_matches_zeth_mpt_and_alloy_10k_cases() {
            let mut rng = Rng(0x5eed_cafe_1234_5678);
            let total_cases = check_valid_general_tries(&mut rng, 4_000)
                + check_valid_inline_tries(&mut rng, 1_500)
                + check_empty_witnesses(&mut rng, 1_000)
                + check_malformed_extensions(&mut rng, 1_000)
                + check_malformed_leaves_and_rlp(&mut rng, 1_000)
                + check_two_child_collapse_corrupt_sibling(&mut rng, 750)
                + check_warm_slot_aliasing(&mut rng, 750)
                + check_structural_updates_with_malformed_neighbors(&mut rng, 1_500);
            assert_eq!(total_cases, 11_500);
        }
    }
}
