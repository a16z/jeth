//! Execution-phase RLP parsing and inline walks over raw witness bytes.
//!
//! On first authentication of a witness entry, the parsers validate the whole
//! node against `zeth-mpt`'s `Node::decode` grammar plus canonical Ethereum MPT
//! invariants that `post_root` relies on:
//! - no bare-string nodes (`0x80` / digest-for-digest)
//! - embedded inline children are strictly shorter than 32 bytes (Yellow Paper
//!   Appendix D; this also precludes 33-byte digests inside any inline node)
//! - even-length hex-prefix paths have zero low nibble (Yellow Paper Appendix C)
//! - extension paths are non-empty (`>= 1` nibble)

#![expect(
    clippy::inline_always,
    reason = "Guest trie decoding keeps its byte cursor in registers."
)]
use crate::resolver::{HASH_VALID_BIT, KIND_LEAF, KIND_PLAIN_BRANCH, KIND_SHIFT, PLAIN_OFF3_BIT};
use alloy_primitives::{B256, U256};
use alloy_rlp::{Error, Result, EMPTY_STRING_CODE};
use alloy_trie::Nibbles;
use core::ops::Range;
use zeth_mpt::decode_header;

pub(crate) const DIGEST_ITEM_PREFIX: u8 = EMPTY_STRING_CODE + 32;
pub(crate) const DIGEST_ITEM_LENGTH: usize = 33;

/// Per-child slot tag in [`ParsedBranch`] and [`ParsedExt`]:
/// - `0`: empty child (`0x80`)
/// - `1`: unverified 33-byte digest (`0xa0 ++ digest`)
/// - `2..TAG_INLINE_FLAG`: verified witness slot (`slot = tag - TAG_SLOT_BASE`)
/// - `>= TAG_INLINE_FLAG`: inline child RLP (`len = tag & !TAG_INLINE_FLAG`, always `< 32`)
pub(crate) const TAG_EMPTY: u32 = 0;
pub(crate) const TAG_UNVERIFIED_DIGEST: u32 = 1;
pub(crate) const TAG_SLOT_BASE: u32 = 2;
pub(crate) const TAG_INLINE_FLAG: u32 = 0x8000_0000;

#[derive(Debug, Clone)]
pub(crate) struct ParsedBranch {
    pub(crate) tags: [u32; 16],
    pub(crate) offsets: [u16; 16],
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ParsedExt {
    pub(crate) path_off: u16,
    pub(crate) path_len: u16,
    pub(crate) child_off: u16,
    pub(crate) child_tag: u32,
}

#[derive(Debug, Clone, Copy)]
pub(crate) struct ParsedLeaf {
    pub(crate) path_off: u16,
    pub(crate) path_len: u16,
    pub(crate) val_off: u16,
}

pub(crate) enum ParsedEntry {
    Branch(ParsedBranch),
    Extension(ParsedExt),
    Leaf(ParsedLeaf),
}

pub(crate) enum InlineStep {
    Absent,
    Value(Range<usize>),
}

#[derive(Clone, Copy)]
pub(crate) enum InlineChild<'a> {
    Empty,
    Inline(&'a [u8]),
}

pub(crate) enum InlineNode<'a> {
    Leaf {
        compact_path: &'a [u8],
        value: &'a [u8],
    },
    Extension {
        compact_path: &'a [u8],
        child: &'a [u8],
    },
    Branch {
        children: alloc::boxed::Box<[InlineChild<'a>; 16]>,
    },
}

#[cfg(any(feature = "std", test))]
pub(crate) enum IndexedEntry {
    Branch {
        child_digests: alloc::boxed::Box<[Option<B256>; 16]>,
    },
    Extension {
        child_digest: Option<B256>,
    },
    Leaf {
        #[cfg(feature = "std")]
        value_range: Range<usize>,
    },
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
#[repr(u8)]
enum NodeKind {
    Branch = 1,
    Extension = 2,
    Leaf = 3,
}

#[inline(always)]
pub(crate) fn key_nibble(key: &B256, d: usize) -> u8 {
    let b = key[d >> 1];
    if d & 1 == 0 {
        b >> 4
    } else {
        b & 0xf
    }
}

#[inline(always)]
pub(crate) fn read_le_words_32_array(bytes: &[u8; 32]) -> [u64; 4] {
    let (chunks, _) = bytes.as_chunks::<8>();
    [
        u64::from_le_bytes(chunks[0]),
        u64::from_le_bytes(chunks[1]),
        u64::from_le_bytes(chunks[2]),
        u64::from_le_bytes(chunks[3]),
    ]
}

#[inline(always)]
pub(crate) fn read_le_words_32(bytes: &[u8]) -> [u64; 4] {
    let Some(arr) = bytes.first_chunk::<32>() else {
        unreachable!("32-byte digest slice in bounds");
    };
    read_le_words_32_array(arr)
}

#[inline(always)]
pub(crate) fn nibbles_from_b256_slice(bytes: &[u8]) -> Nibbles {
    let w = read_le_words_32(bytes);
    let mut n = Nibbles::unpack_array(&[0; 32]);
    *n.as_mut_uint_unchecked() = U256::from_limbs([
        w[3].swap_bytes(),
        w[2].swap_bytes(),
        w[1].swap_bytes(),
        w[0].swap_bytes(),
    ]);
    n
}

#[inline(always)]
pub(crate) fn nibbles_from_key(key: &B256, start_depth: usize) -> Nibbles {
    nibbles_from_b256_slice(key.as_slice()).slice_unchecked(start_depth, 64)
}

#[inline]
pub(crate) fn decode_compact_path(compact: &[u8]) -> Nibbles {
    debug_assert!(!compact.is_empty() && compact.len() <= 33);
    let odd = compact[0] >> 4 & 1 == 1;
    if odd {
        let mut buf = [0u8; 32];
        buf[..compact.len()].copy_from_slice(compact);
        nibbles_from_b256_slice(&buf).slice_unchecked(1, compact.len() * 2)
    } else {
        let body = &compact[1..];
        if body.len() == 32 {
            return nibbles_from_b256_slice(body);
        }
        let mut buf = [0u8; 32];
        buf[..body.len()].copy_from_slice(body);
        nibbles_from_b256_slice(&buf).slice_unchecked(0, body.len() * 2)
    }
}

#[inline(always)]
fn item_header(p: &[u8]) -> Result<(bool, usize, usize)> {
    match p.first() {
        None => Err(Error::InputTooShort),
        Some(&EMPTY_STRING_CODE) => Ok((false, 1, 0)),
        Some(&DIGEST_ITEM_PREFIX) if p.len() >= DIGEST_ITEM_LENGTH => Ok((false, 1, 32)),
        Some(_) => {
            let mut q = p;
            let h = decode_header(&mut q)?;
            Ok((h.list, p.len() - q.len(), h.payload_length))
        }
    }
}

#[inline(always)]
fn skip_item(p: &mut &[u8]) -> Result<()> {
    let (_, hlen, plen) = item_header(p)?;
    *p = &p[hlen + plen..];
    Ok(())
}

#[inline(always)]
fn validate_hp_header(first_byte: u8, plen: usize) -> Result<bool> {
    let flag = first_byte >> 4;
    if flag > 3 {
        return Err(Error::Custom("node is not an extension or leaf"));
    }
    if (flag & 1 == 0) && (first_byte & 0x0f) != 0 {
        return Err(Error::Custom("non-canonical hex-prefix padding"));
    }
    if plen > 33 || (flag & 1 == 1 && plen > 32) {
        return Err(Error::UnexpectedLength);
    }
    if flag == 0 && plen == 1 {
        return Err(Error::Custom("empty extension path"));
    }
    Ok(flag >= 2)
}

#[inline(always)]
fn validate_branch_child(item: &[u8], list: bool, plen: usize) -> Result<usize> {
    if list {
        if item.len() >= 32 {
            return Err(Error::UnexpectedLength);
        }
        let mut child = item;
        validate_at(&mut child)?;
        Ok(1)
    } else {
        match plen {
            0 => Ok(0),
            32 => Ok(1),
            _ => Err(Error::UnexpectedLength),
        }
    }
}

#[inline]
fn is_plain_branch(mut p: &[u8]) -> bool {
    if p.len() < 17 + 2 * 32 || p.len() % 32 != 17 {
        return false;
    }
    let mut children = 0;
    for _ in 0..16 {
        match p.first() {
            Some(&EMPTY_STRING_CODE) => p = &p[1..],
            Some(&DIGEST_ITEM_PREFIX) if p.len() >= DIGEST_ITEM_LENGTH => {
                p = &p[DIGEST_ITEM_LENGTH..];
                children += 1;
            }
            _ => return false,
        }
    }
    p == [EMPTY_STRING_CODE] && children >= 2
}

fn validate_at(r: &mut &[u8]) -> Result<NodeKind> {
    let h = decode_header(r)?;
    if !h.list {
        return Err(Error::Custom("bare string node in walk"));
    }
    let (mut p, rest) = r.split_at(h.payload_length);
    *r = rest;

    if is_plain_branch(p) {
        return Ok(NodeKind::Branch);
    }

    let mut first: [(&[u8], bool, usize); 2] = [(&[], false, 0); 2];
    let mut items = 0usize;
    let mut children = 0usize;
    while !p.is_empty() {
        let (list, hlen, plen) = item_header(p)?;
        let (item, rest) = p.split_at(hlen + plen);
        p = rest;
        match items {
            0 | 1 => first[items] = (item, list, plen),
            2..=15 => children += validate_branch_child(item, list, plen)?,
            16 => {
                if list || plen != 0 {
                    return Err(Error::Custom("branch node with value"));
                }
            }
            _ => return Err(Error::Custom("unexpected list length")),
        }
        items += 1;
    }
    match items {
        17 => {
            for (item, list, plen) in first {
                children += validate_branch_child(item, list, plen)?;
            }
            if children < 2 {
                return Err(Error::Custom("branch node without two children"));
            }
            Ok(NodeKind::Branch)
        }
        2 => {
            let (path, path_list, plen) = first[0];
            if path_list {
                return Err(Error::UnexpectedList);
            }
            if plen == 0 {
                return Err(Error::InputTooShort);
            }
            let is_leaf = validate_hp_header(path[path.len() - plen], plen)?;
            let (value, value_list, vlen) = first[1];
            if is_leaf {
                if value_list {
                    return Err(Error::UnexpectedList);
                }
                Ok(NodeKind::Leaf)
            } else {
                if value_list {
                    if value.len() >= 32 {
                        return Err(Error::UnexpectedLength);
                    }
                    let mut child = value;
                    if validate_at(&mut child)? != NodeKind::Branch {
                        return Err(Error::Custom("extension node with invalid child"));
                    }
                } else if vlen != 32 {
                    return Err(Error::Custom("extension node with invalid child"));
                }
                Ok(NodeKind::Extension)
            }
        }
        _ => Err(Error::Custom("unexpected list length")),
    }
}

#[inline(always)]
fn read_u64_le(s: &[u8]) -> u64 {
    let Some(arr) = s.first_chunk::<8>() else {
        unreachable!("8-byte slice in bounds");
    };
    u64::from_le_bytes(*arr)
}

#[inline(always)]
fn all_0x80(p: &[u8]) -> bool {
    const E8: u64 = 0x8080_8080_8080_8080;
    const E4: u32 = 0x8080_8080;
    const E2: u16 = 0x8080;
    let n = p.len();
    debug_assert!(n <= 16);
    if n == 0 {
        return true;
    }
    if n == 1 {
        return p[0] == EMPTY_STRING_CODE;
    }
    if n < 4 {
        let (Some(lo), Some(hi)) = (p.first_chunk::<2>(), p.last_chunk::<2>()) else {
            unreachable!("2-byte slice in bounds");
        };
        return ((u16::from_le_bytes(*lo) ^ E2) | (u16::from_le_bytes(*hi) ^ E2)) == 0;
    }
    if n < 8 {
        let (Some(lo), Some(hi)) = (p.first_chunk::<4>(), p.last_chunk::<4>()) else {
            unreachable!("4-byte slice in bounds");
        };
        return ((u32::from_le_bytes(*lo) ^ E4) | (u32::from_le_bytes(*hi) ^ E4)) == 0;
    }
    let (Some(lo), Some(hi)) = (p.first_chunk::<8>(), p.last_chunk::<8>()) else {
        unreachable!("8-byte slice in bounds");
    };
    ((u64::from_le_bytes(*lo) ^ E8) | (u64::from_le_bytes(*hi) ^ E8)) == 0
}

/// Fast-path parser for plain branch nodes (16 children each `0x80` or
/// `0xa0 ++ digest`, empty 17th item). Returns the encoded `node_info`
/// descriptor, or `0` when `bytes` is not a canonical plain branch.
#[inline(never)]
pub(crate) fn parse_plain_branch_info(bytes: &[u8]) -> u64 {
    const FULL_INFO: u64 =
        (KIND_PLAIN_BRANCH << KIND_SHIFT) | PLAIN_OFF3_BIT | HASH_VALID_BIT | (0xffffu64 << 16);
    const FULL_HEAD: u32 = u32::from_le_bytes([0xf9, 0x02, 0x11, DIGEST_ITEM_PREFIX]);
    const LONG_PREFIX: u16 = u16::from_le_bytes([0xf9, 0x01]);
    const E8: u64 = 0x8080_8080_8080_8080;
    const DIFF_DIGEST: u64 = (DIGEST_ITEM_PREFIX ^ EMPTY_STRING_CODE) as u64;

    let len = bytes.len();
    if let Ok(b) = <&[u8; 532]>::try_from(bytes) {
        if u32::from_le_bytes([b[0], b[1], b[2], b[3]]) != FULL_HEAD || b[531] != EMPTY_STRING_CODE
        {
            return 0;
        }
        if b[36] == DIGEST_ITEM_PREFIX
            && b[69] == DIGEST_ITEM_PREFIX
            && b[102] == DIGEST_ITEM_PREFIX
            && b[135] == DIGEST_ITEM_PREFIX
            && b[168] == DIGEST_ITEM_PREFIX
            && b[201] == DIGEST_ITEM_PREFIX
            && b[234] == DIGEST_ITEM_PREFIX
            && b[267] == DIGEST_ITEM_PREFIX
            && b[300] == DIGEST_ITEM_PREFIX
            && b[333] == DIGEST_ITEM_PREFIX
            && b[366] == DIGEST_ITEM_PREFIX
            && b[399] == DIGEST_ITEM_PREFIX
            && b[432] == DIGEST_ITEM_PREFIX
            && b[465] == DIGEST_ITEM_PREFIX
            && b[498] == DIGEST_ITEM_PREFIX
        {
            return FULL_INFO;
        }
        return 0;
    }
    if !(83..=500).contains(&len) || bytes[len - 1] != EMPTY_STRING_CODE {
        return 0;
    }
    let (payload_off, plen, off_bit) = if len <= 243 {
        let plen = len - 2;
        if (plen & 31) != 17
            || u16::from_le_bytes([bytes[0], bytes[1]]) != u16::from_le_bytes([0xf8, plen as u8])
        {
            return 0;
        }
        (2usize, plen, 0u64)
    } else {
        if len < 276 {
            return 0;
        }
        let plen = len - 3;
        if (plen & 31) != 17
            || u16::from_le_bytes([bytes[0], bytes[1]]) != LONG_PREFIX
            || bytes[2] != (plen - 256) as u8
        {
            return 0;
        }
        (3usize, plen, PLAIN_OFF3_BIT)
    };

    let mut rem_k = (plen - 17) >> 5;
    let mut rem_empty = 16 - rem_k;
    let mut p = &bytes[payload_off..len - 1];
    let mut mask = 0u32;
    let mut bit = 1u32;
    loop {
        if p.len() < DIGEST_ITEM_LENGTH {
            return 0;
        }
        let b0 = p[0];
        if b0 == DIGEST_ITEM_PREFIX {
            mask |= bit;
            bit <<= 1;
            p = &p[DIGEST_ITEM_LENGTH..];
            rem_k -= 1;
            if rem_k == 0 {
                break;
            }
            continue;
        }
        if b0 != EMPTY_STRING_CODE || rem_empty == 0 {
            return 0;
        }
        let b1 = p[1];
        if b1 == DIGEST_ITEM_PREFIX {
            rem_empty -= 1;
            mask |= bit << 1;
            bit <<= 2;
            let Some(rest) = p.get(1 + DIGEST_ITEM_LENGTH..) else {
                return 0;
            };
            p = rest;
            rem_k -= 1;
            if rem_k == 0 {
                break;
            }
            continue;
        }
        if b1 != EMPTY_STRING_CODE || rem_empty < 2 {
            return 0;
        }
        let mut x = read_u64_le(&p[2..]) ^ E8;
        if (x & 0xff) == DIFF_DIGEST {
            rem_empty -= 2;
            mask |= bit << 2;
            bit <<= 3;
            let Some(rest) = p.get(2 + DIGEST_ITEM_LENGTH..) else {
                return 0;
            };
            p = rest;
            rem_k -= 1;
            if rem_k == 0 {
                break;
            }
            continue;
        }
        if (x & 0xffff) == (DIFF_DIGEST << 8) {
            if rem_empty < 3 {
                return 0;
            }
            rem_empty -= 3;
            mask |= bit << 3;
            bit <<= 4;
            let Some(rest) = p.get(3 + DIGEST_ITEM_LENGTH..) else {
                return 0;
            };
            p = rest;
            rem_k -= 1;
            if rem_k == 0 {
                break;
            }
            continue;
        }
        if (x & 0xffff) != 0 {
            return 0;
        }
        if x == 0 {
            if rem_empty < 10 {
                return 0;
            }
            rem_empty -= 10;
            bit <<= 10;
            p = &p[10..];
            continue;
        }
        x >>= 16;
        let mut run = 4usize;
        while (x as u8) == 0 {
            x >>= 8;
            run += 1;
        }
        if (x & 0xff) != DIFF_DIGEST || run > rem_empty {
            return 0;
        }
        rem_empty -= run;
        bit <<= run;
        mask |= bit;
        bit <<= 1;
        let Some(rest) = p.get(run + DIGEST_ITEM_LENGTH..) else {
            return 0;
        };
        p = rest;
        rem_k -= 1;
        if rem_k == 0 {
            break;
        }
    }
    if !all_0x80(p) {
        return 0;
    }
    (KIND_PLAIN_BRANCH << KIND_SHIFT) | off_bit | HASH_VALID_BIT | (u64::from(mask) << 16)
}

#[cfg(any(feature = "std", test))]
#[inline]
pub(crate) fn parse_plain_branch_fast(bytes: &[u8]) -> Option<(u8, u16)> {
    let info = parse_plain_branch_info(bytes);
    if info == 0 {
        return None;
    }
    let payload_off = 2 + (((info >> 61) & 1) as u8);
    let present_mask = ((info >> 16) & 0xffff) as u16;
    Some((payload_off, present_mask))
}

/// Fast-path parser for canonical leaf nodes (`[compact_path, value]`, total
/// length `<= 257`). Returns the encoded `node_info` descriptor, or `0`.
#[inline(never)]
pub(crate) fn parse_leaf_info(bytes: &[u8]) -> u64 {
    let len = bytes.len();
    if len < 3 {
        return 0;
    }
    let b0 = bytes[0];
    let payload_off = if (0xc0..=0xf7).contains(&b0) {
        if (b0 - 0xc0) as usize + 1 != len {
            return 0;
        }
        1usize
    } else if b0 == 0xf8 {
        let plen = bytes[1] as usize;
        if plen < 56 || plen + 2 != len {
            return 0;
        }
        2usize
    } else {
        return 0;
    };

    let pb = bytes[payload_off];
    let (path_off, path_len, next) = if (0x82..=0xa1).contains(&pb) {
        let plen = (pb - EMPTY_STRING_CODE) as usize;
        let poff = payload_off + 1;
        let end = poff + plen;
        if end >= len {
            return 0;
        }
        let first = bytes[poff];
        if !(first == 0x20 || ((first >> 4) == 3 && plen <= 32)) {
            return 0;
        }
        (poff, plen, end)
    } else if pb == 0x20 || (0x30..0x40).contains(&pb) {
        (payload_off, 1usize, payload_off + 1)
    } else {
        return 0;
    };

    let vb = bytes[next];
    let val_off = if vb < EMPTY_STRING_CODE {
        if next + 1 != len {
            return 0;
        }
        next
    } else if vb <= 0xb7 {
        let vlen = (vb - EMPTY_STRING_CODE) as usize;
        let voff = next + 1;
        if voff + vlen != len || (vlen == 1 && bytes[voff] < EMPTY_STRING_CODE) {
            return 0;
        }
        voff
    } else if vb == 0xb8 {
        if next + 1 >= len {
            return 0;
        }
        let vlen = bytes[next + 1] as usize;
        let voff = next + 2;
        if vlen < 56 || voff + vlen != len {
            return 0;
        }
        voff
    } else {
        return 0;
    };

    (KIND_LEAF << KIND_SHIFT)
        | HASH_VALID_BIT
        | ((path_off as u64) << 24)
        | ((path_len as u64) << 16)
        | (val_off as u64)
}

#[cfg(any(feature = "std", test))]
#[inline]
pub(crate) fn parse_leaf_fast(bytes: &[u8]) -> Option<(u8, u8, u16)> {
    let info = parse_leaf_info(bytes);
    if info == 0 {
        return None;
    }
    Some((
        ((info >> 24) & 0x3f) as u8,
        ((info >> 16) & 0xff) as u8,
        (info & 0xffff) as u16,
    ))
}

#[cold]
#[inline(never)]
pub(crate) fn parse_entry_slow(bytes: &[u8]) -> Result<ParsedEntry> {
    let mut r = bytes;
    let h = decode_header(&mut r)?;
    if !h.list {
        return Err(Error::Custom("bare string node in walk"));
    }
    if r.len() != h.payload_length {
        return Err(Error::UnexpectedLength);
    }
    let payload_off = bytes.len() - r.len();

    let mut p = r;
    let mut pos = payload_off;
    let mut tags = [TAG_EMPTY; 16];
    let mut offsets = [0u16; 16];
    let mut first: [(&[u8], bool, usize, usize, usize); 2] = [(&[], false, 0, 0, 0); 2];
    let mut items = 0usize;
    let mut children = 0usize;
    while !p.is_empty() {
        let (list, hlen, plen) = item_header(p)?;
        let item_len = hlen + plen;
        let (item, rest) = p.split_at(item_len);
        p = rest;
        match items {
            0 | 1 => {
                first[items] = (item, list, hlen, plen, pos);
            }
            2..=15 => {
                children += validate_branch_child(item, list, plen)?;
                offsets[items] = u16::try_from(pos).map_err(|_| Error::Custom("node too large"))?;
                tags[items] = if list {
                    TAG_INLINE_FLAG | (item_len as u32)
                } else if plen == 32 {
                    TAG_UNVERIFIED_DIGEST
                } else {
                    TAG_EMPTY
                };
            }
            16 => {
                if list || plen != 0 {
                    return Err(Error::Custom("branch node with value"));
                }
            }
            _ => return Err(Error::Custom("unexpected list length")),
        }
        pos += item_len;
        items += 1;
    }

    match items {
        17 => {
            for (idx, &(item, list, hlen, plen, item_pos)) in first.iter().enumerate() {
                children += validate_branch_child(item, list, plen)?;
                offsets[idx] =
                    u16::try_from(item_pos).map_err(|_| Error::Custom("node too large"))?;
                tags[idx] = if list {
                    TAG_INLINE_FLAG | ((hlen + plen) as u32)
                } else if plen == 32 {
                    TAG_UNVERIFIED_DIGEST
                } else {
                    TAG_EMPTY
                };
            }
            if children < 2 {
                return Err(Error::Custom("branch node without two children"));
            }
            Ok(ParsedEntry::Branch(ParsedBranch { tags, offsets }))
        }
        2 => {
            let (path, path_list, path_hlen, plen, path_pos) = first[0];
            if path_list {
                return Err(Error::UnexpectedList);
            }
            if plen == 0 {
                return Err(Error::InputTooShort);
            }
            let is_leaf = validate_hp_header(path[path_hlen], plen)?;
            let path_off =
                u16::try_from(path_pos + path_hlen).map_err(|_| Error::Custom("node too large"))?;
            let path_len = u16::try_from(plen).map_err(|_| Error::Custom("node too large"))?;
            let (value, value_list, val_hlen, vlen, val_pos) = first[1];
            if is_leaf {
                if value_list {
                    return Err(Error::UnexpectedList);
                }
                let val_off = u16::try_from(val_pos + val_hlen)
                    .map_err(|_| Error::Custom("node too large"))?;
                Ok(ParsedEntry::Leaf(ParsedLeaf {
                    path_off,
                    path_len,
                    val_off,
                }))
            } else {
                let child_tag = if value_list {
                    if value.len() >= 32 {
                        return Err(Error::UnexpectedLength);
                    }
                    let mut child = value;
                    if validate_at(&mut child)? != NodeKind::Branch {
                        return Err(Error::Custom("extension node with invalid child"));
                    }
                    TAG_INLINE_FLAG | ((val_hlen + vlen) as u32)
                } else if vlen == 32 {
                    TAG_UNVERIFIED_DIGEST
                } else {
                    return Err(Error::Custom("extension node with invalid child"));
                };
                let child_off =
                    u16::try_from(val_pos).map_err(|_| Error::Custom("node too large"))?;
                Ok(ParsedEntry::Extension(ParsedExt {
                    path_off,
                    path_len,
                    child_off,
                    child_tag,
                }))
            }
        }
        _ => Err(Error::Custom("unexpected list length")),
    }
}

#[cfg(any(feature = "std", test))]
pub(crate) fn parse_entry_for_index(bytes: &[u8]) -> Result<IndexedEntry> {
    if let Some((payload_off, present_mask)) = parse_plain_branch_fast(bytes) {
        let mut child_digests = alloc::boxed::Box::new([None; 16]);
        let mut off = payload_off as usize;
        for (nib, slot) in child_digests.iter_mut().enumerate() {
            if present_mask & (1u16 << nib) != 0 {
                *slot = Some(B256::from_slice(&bytes[off + 1..off + 33]));
                off += DIGEST_ITEM_LENGTH;
            } else {
                off += 1;
            }
        }
        return Ok(IndexedEntry::Branch { child_digests });
    }
    if let Some((_, _, val_off)) = parse_leaf_fast(bytes) {
        #[cfg(not(feature = "std"))]
        let _ = val_off;
        return Ok(IndexedEntry::Leaf {
            #[cfg(feature = "std")]
            value_range: (val_off as usize)..bytes.len(),
        });
    }
    match parse_entry_slow(bytes)? {
        ParsedEntry::Branch(branch) => {
            let mut child_digests = alloc::boxed::Box::new([None; 16]);
            for (slot, (&tag, &off)) in child_digests
                .iter_mut()
                .zip(branch.tags.iter().zip(branch.offsets.iter()))
            {
                if tag == TAG_UNVERIFIED_DIGEST {
                    let off = off as usize;
                    *slot = Some(B256::from_slice(&bytes[off + 1..off + 33]));
                }
            }
            Ok(IndexedEntry::Branch { child_digests })
        }
        ParsedEntry::Extension(ext) => {
            let child_digest = (ext.child_tag == TAG_UNVERIFIED_DIGEST).then(|| {
                let off = ext.child_off as usize;
                B256::from_slice(&bytes[off + 1..off + 33])
            });
            Ok(IndexedEntry::Extension { child_digest })
        }
        ParsedEntry::Leaf(leaf) => {
            #[cfg(not(feature = "std"))]
            let _ = leaf;
            Ok(IndexedEntry::Leaf {
                #[cfg(feature = "std")]
                value_range: (leaf.val_off as usize)..bytes.len(),
            })
        }
    }
}

#[inline(always)]
pub(crate) fn compact_path_nibble_len(compact: &[u8]) -> usize {
    if (compact[0] >> 4) & 1 == 1 {
        2 * compact.len() - 1
    } else {
        2 * (compact.len() - 1)
    }
}

#[cold]
#[inline(never)]
fn bytes_eq_short(a: &[u8], b: &[u8]) -> bool {
    let len = a.len();
    debug_assert_eq!(len, b.len());
    if len >= 8 {
        let mut off = 0;
        while off + 8 < len {
            if read_u64_le(&a[off..]) != read_u64_le(&b[off..]) {
                return false;
            }
            off += 8;
        }
        let tail = len - 8;
        return read_u64_le(&a[tail..]) == read_u64_le(&b[tail..]);
    }
    if len >= 4 {
        let tail = len - 4;
        return u32::from_le_bytes([a[0], a[1], a[2], a[3]])
            == u32::from_le_bytes([b[0], b[1], b[2], b[3]])
            && u32::from_le_bytes([a[tail], a[tail + 1], a[tail + 2], a[tail + 3]])
                == u32::from_le_bytes([b[tail], b[tail + 1], b[tail + 2], b[tail + 3]]);
    }
    if len >= 2 {
        let tail = len - 2;
        return u16::from_le_bytes([a[0], a[1]]) == u16::from_le_bytes([b[0], b[1]])
            && u16::from_le_bytes([a[tail], a[tail + 1]])
                == u16::from_le_bytes([b[tail], b[tail + 1]]);
    }
    len == 0 || a[0] == b[0]
}

/// Compare a validated HP leaf path against the remaining nibbles of `key`
/// starting at `depth` (exact exhaustion: `plen == 64 - depth`).
#[inline(always)]
pub(crate) fn match_leaf_path(compact: &[u8], key: &B256, depth: usize) -> bool {
    if depth > 64 {
        return false;
    }
    let start = (depth + 1) >> 1;
    if compact.len() != 33 - start {
        return false;
    }
    let b0 = compact[0];
    if usize::from((b0 >> 4) & 1) != (depth & 1) {
        return false;
    }
    if (depth & 1) != 0 && (b0 & 0xf) != (key[depth >> 1] & 0xf) {
        return false;
    }
    let body = &compact[1..];
    let n = body.len();
    if n >= 24 {
        let kslice = &key.0[32 - n..];
        if read_u64_le(body) != read_u64_le(kslice) {
            return false;
        }
        let Some(btail) = body.last_chunk::<24>() else {
            unreachable!("n >= 24 checked above");
        };
        let (bc, _) = btail.as_chunks::<8>();
        let (kc, _) = key.0.as_chunks::<8>();
        let diff = (u64::from_le_bytes(bc[0]) ^ u64::from_le_bytes(kc[1]))
            | (u64::from_le_bytes(bc[1]) ^ u64::from_le_bytes(kc[2]))
            | (u64::from_le_bytes(bc[2]) ^ u64::from_le_bytes(kc[3]));
        return diff == 0;
    }
    bytes_eq_short(body, &key.0[start..32])
}

/// Compare the compact HP path at `compact` against key nibbles starting at
/// `depth`. Returns the nibble count on a full prefix match, `None` on any
/// divergence or if fewer than `plen` key nibbles remain.
#[inline]
pub(crate) fn match_path(
    compact: &[u8],
    key: &B256,
    depth: usize,
    require_exhaust: bool,
) -> Option<usize> {
    if require_exhaust {
        return match_leaf_path(compact, key, depth).then(|| 64 - depth);
    }
    let odd = compact[0] >> 4 & 1 == 1;
    let plen = compact_path_nibble_len(compact);
    if plen > 64 - depth {
        return None;
    }
    let mut d = depth;
    if odd {
        if compact[0] & 0xf != key_nibble(key, d) {
            return None;
        }
        d += 1;
    }
    let body = &compact[1..];
    if d & 1 == 0 {
        if !bytes_eq_short(body, &key[d / 2..d / 2 + body.len()]) {
            return None;
        }
    } else {
        for (j, &b) in body.iter().enumerate() {
            let n0 = d + 2 * j;
            if b >> 4 != key_nibble(key, n0) || b & 0xf != key_nibble(key, n0 + 1) {
                return None;
            }
        }
    }
    Some(plen)
}

fn classify(span: &[u8]) -> Result<NodeKind> {
    let mut r = span;
    let h = decode_header(&mut r)?;
    let mut p = &r[..h.payload_length];
    let mut items = 0usize;
    let first = p;
    while !p.is_empty() {
        skip_item(&mut p)?;
        items += 1;
    }
    if items == 17 {
        Ok(NodeKind::Branch)
    } else {
        let mut q = first;
        let ph = decode_header(&mut q)?;
        debug_assert!(!ph.list && ph.payload_length > 0);
        if q[0] >> 4 >= 2 {
            Ok(NodeKind::Leaf)
        } else {
            Ok(NodeKind::Extension)
        }
    }
}

/// Walk a validated `< 32`-byte inline node span from `depth`. Returned value
/// ranges are relative to `inline_root`.
pub(crate) fn walk_inline(inline_root: &[u8], key: &B256, depth: &mut usize) -> Result<InlineStep> {
    let mut span = inline_root;
    let mut kind = classify(span)?;
    loop {
        let mut p = span;
        let h = decode_header(&mut p)?;
        p = &p[..h.payload_length];
        match kind {
            NodeKind::Branch => {
                if *depth >= 64 {
                    return Ok(InlineStep::Absent);
                }
                let nib = key_nibble(key, *depth) as usize;
                *depth += 1;
                for _ in 0..nib {
                    skip_item(&mut p)?;
                }
                let (list, hlen, plen) = item_header(p)?;
                if list {
                    span = &p[..hlen + plen];
                    kind = classify(span)?;
                    continue;
                }
                if plen == 0 {
                    return Ok(InlineStep::Absent);
                }
                return Err(Error::UnexpectedLength);
            }
            NodeKind::Extension => {
                let ph = decode_header(&mut p)?;
                let compact = &p[..ph.payload_length];
                p = &p[ph.payload_length..];
                let Some(plen) = match_path(compact, key, *depth, false) else {
                    return Ok(InlineStep::Absent);
                };
                *depth += plen;
                let before = p;
                let vh = decode_header(&mut p)?;
                if vh.list {
                    span = &before[..before.len() - p.len() + vh.payload_length];
                    kind = classify(span)?;
                    continue;
                }
                return Err(Error::UnexpectedLength);
            }
            NodeKind::Leaf => {
                let ph = decode_header(&mut p)?;
                let compact = &p[..ph.payload_length];
                p = &p[ph.payload_length..];
                if match_path(compact, key, *depth, true).is_none() {
                    return Ok(InlineStep::Absent);
                }
                let vh = decode_header(&mut p)?;
                let start = p.as_ptr() as usize - inline_root.as_ptr() as usize;
                return Ok(InlineStep::Value(start..start + vh.payload_length));
            }
        }
    }
}

/// Parse a validated `< 32`-byte inline node span. Because an inline node is
/// shorter than 32 bytes, it cannot contain a 33-byte digest item.
pub(crate) fn parse_inline_node(span: &[u8]) -> Result<InlineNode<'_>> {
    let mut r = span;
    let h = decode_header(&mut r)?;
    if !h.list || r.len() != h.payload_length {
        return Err(Error::UnexpectedLength);
    }
    let mut p = r;
    let mut children = [InlineChild::Empty; 16];
    let mut first: [(&[u8], bool, usize, usize); 2] = [(&[], false, 0, 0); 2];
    let mut items = 0usize;
    while !p.is_empty() {
        let (list, hlen, plen) = item_header(p)?;
        let (item, rest) = p.split_at(hlen + plen);
        p = rest;
        match items {
            0 | 1 => first[items] = (item, list, hlen, plen),
            2..=15 => {
                children[items] = if list {
                    InlineChild::Inline(item)
                } else if plen == 0 {
                    InlineChild::Empty
                } else {
                    return Err(Error::UnexpectedLength);
                };
            }
            16 => {
                if list || plen != 0 {
                    return Err(Error::Custom("branch node with value"));
                }
            }
            _ => return Err(Error::Custom("unexpected list length")),
        }
        items += 1;
    }
    if items == 17 {
        for (idx, &(item, list, _, plen)) in first.iter().enumerate() {
            children[idx] = if list {
                InlineChild::Inline(item)
            } else if plen == 0 {
                InlineChild::Empty
            } else {
                return Err(Error::UnexpectedLength);
            };
        }
        Ok(InlineNode::Branch {
            children: alloc::boxed::Box::new(children),
        })
    } else if items == 2 {
        let (path_item, path_list, path_hlen, path_plen) = first[0];
        if path_list || path_plen == 0 {
            return Err(Error::UnexpectedLength);
        }
        let compact_path = &path_item[path_hlen..path_hlen + path_plen];
        let (val_item, val_list, val_hlen, val_plen) = first[1];
        if compact_path[0] >> 4 >= 2 {
            if val_list {
                return Err(Error::UnexpectedList);
            }
            Ok(InlineNode::Leaf {
                compact_path,
                value: &val_item[val_hlen..val_hlen + val_plen],
            })
        } else if val_list {
            Ok(InlineNode::Extension {
                compact_path,
                child: val_item,
            })
        } else {
            Err(Error::UnexpectedLength)
        }
    } else {
        Err(Error::Custom("unexpected list length"))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use alloc::{vec, vec::Vec};
    use alloy_rlp::Header;

    fn validate_entry(bytes: &[u8]) -> Result<NodeKind> {
        if parse_plain_branch_fast(bytes).is_some() {
            return Ok(NodeKind::Branch);
        }
        if parse_leaf_fast(bytes).is_some() {
            return Ok(NodeKind::Leaf);
        }
        parse_entry_slow(bytes).map(|entry| match entry {
            ParsedEntry::Branch(_) => NodeKind::Branch,
            ParsedEntry::Extension(_) => NodeKind::Extension,
            ParsedEntry::Leaf(_) => NodeKind::Leaf,
        })
    }

    #[test]
    fn item_header_matches_header_decode() {
        fn via_header(p: &[u8]) -> Result<(bool, usize, usize)> {
            let mut q = p;
            let h = Header::decode(&mut q)?;
            Ok((h.list, p.len() - q.len(), h.payload_length))
        }
        let mut cases: Vec<Vec<u8>> = vec![vec![]];
        for b in 0..=255u8 {
            cases.push(vec![b]);
            let mut item = vec![b];
            item.extend((0..32u8).map(|i| i.wrapping_mul(7)));
            cases.push(item.clone());
            item.truncate(20);
            cases.push(item);
        }
        cases.push(vec![0xb8, 0x38]);
        cases.push(vec![0xb8, 0x37]);
        cases.push(vec![0xb9, 0x00, 0x40]);
        cases.push(vec![0xf9, 0x01, 0x00]);
        let mut long = vec![0xf8, 0x40];
        long.resize(2 + 0x40, 0x80);
        cases.push(long);
        for case in &cases {
            assert_eq!(item_header(case), via_header(case), "{case:02x?}");
        }
    }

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

    #[test]
    fn plain_branch_masks_match_trie_decoder() {
        for mask in (0..=u16::MAX).filter(|mask| !(3..15).contains(&mask.count_ones())) {
            let children: Vec<_> = (0..16)
                .filter(|index| mask & (1 << index) != 0)
                .map(|index| (index, digest_item(index as u8)))
                .collect();
            let bytes = branch(&children, vec![EMPTY_STRING_CODE]);
            let decoded = zeth_mpt::Trie::from_rlp([&bytes]);
            let validated = validate_entry(&bytes);
            assert_eq!(validated.is_ok(), decoded.is_ok(), "mask {mask:#x}");
            assert_eq!(
                validated.ok(),
                (mask.count_ones() >= 2).then_some(NodeKind::Branch)
            );
        }
    }

    #[test]
    fn plain_branch_malformed_encodings_match_trie_decoder() {
        for mask in [0x0003_u16, 0x8001, 0x5555, 0xffff] {
            let children: Vec<_> = (0..16)
                .filter(|index| mask & (1 << index) != 0)
                .map(|index| (index, digest_item(index as u8)))
                .collect();
            let encoded = branch(&children, vec![EMPTY_STRING_CODE]);
            let mut payload = encoded.as_slice();
            assert!(Header::decode(&mut payload).is_ok());
            let check = |payload: &[u8]| {
                let mut bytes = Vec::new();
                Header {
                    list: true,
                    payload_length: payload.len(),
                }
                .encode(&mut bytes);
                bytes.extend_from_slice(payload);
                assert_eq!(
                    validate_entry(&bytes).is_ok(),
                    zeth_mpt::Trie::from_rlp([&bytes]).is_ok(),
                    "{bytes:02x?}"
                );
            };
            for length in 0..payload.len() {
                check(&payload[..length]);
            }
            let mut offset = 0;
            for index in 0..17 {
                for tag in 0..=u8::MAX {
                    let mut changed = payload.to_vec();
                    changed[offset] = tag;
                    check(&changed);
                }
                offset += if index < 16 && mask & (1 << index) != 0 {
                    33
                } else {
                    1
                };
            }
            let mut extended = payload.to_vec();
            extended.extend_from_slice(&[EMPTY_STRING_CODE; 32]);
            check(&extended);
        }
    }

    #[test]
    fn validate_entry_matches_node_decode() {
        let leaf = list(&[vec![0x83, 0x20, 0x12, 0x34], vec![0x82, 0xab, 0xcd]]);
        let tiny_leaf = list(&[vec![0x20], vec![0x01]]);
        assert!(tiny_leaf.len() < 32);
        let mut long_value = vec![0xb8, 0x40];
        long_value.extend(core::iter::repeat_n(0x11u8, 0x40));
        let long_leaf = list(&[vec![0x82, 0x20, 0x12], long_value]);
        let inline_branch = branch(&[(1, tiny_leaf.clone()), (2, tiny_leaf)], vec![0x80]);
        assert!(inline_branch.len() < 32);
        let inline_ext = list(&[vec![0x1f], inline_branch.clone()]);
        assert!(inline_ext.len() < 32);
        let mut path32 = vec![0xa0, 0x20];
        path32.extend(core::iter::repeat_n(0x77u8, 31));
        let cases: Vec<(Vec<u8>, Option<NodeKind>)> = vec![
            (vec![0xc0], None),
            (vec![0x81, 0x05], None),
            (vec![0xf9, 0x00, 0x10, 0x80], None),
            (vec![0xc2, 0x80], None),
            (
                branch(&[(0, digest_item(1)), (5, digest_item(2))], vec![0x80]),
                Some(NodeKind::Branch),
            ),
            (
                branch(&[(0, digest_item(1)), (5, leaf.clone())], vec![0x80]),
                Some(NodeKind::Branch),
            ),
            (
                branch(
                    &[(0, digest_item(1)), (7, inline_branch.clone())],
                    vec![0x80],
                ),
                Some(NodeKind::Branch),
            ),
            (
                branch(&[(0, digest_item(1)), (7, inline_ext)], vec![0x80]),
                Some(NodeKind::Branch),
            ),
            (
                branch(&[(15, digest_item(1)), (7, leaf.clone())], vec![0x80]),
                Some(NodeKind::Branch),
            ),
            (branch(&[(0, digest_item(1))], vec![0x80]), None),
            (
                branch(&[(0, leaf.clone()), (1, digest_item(2))], vec![0x01]),
                None,
            ),
            (
                branch(
                    &[(0, digest_item(1)), (5, digest_item(2))],
                    vec![0x81, 0x05],
                ),
                None,
            ),
            (
                branch(&[(0, digest_item(1)), (5, digest_item(2))], vec![0xc0]),
                None,
            ),
            (
                branch(&[(0, digest_item(1)), (5, digest_item(2))], leaf.clone()),
                None,
            ),
            (
                branch(
                    &[(3, vec![0x82, 0x01, 0x02]), (5, digest_item(2))],
                    vec![0x80],
                ),
                None,
            ),
            (
                branch(&[(3, vec![0x02]), (5, digest_item(2))], vec![0x80]),
                None,
            ),
            (
                branch(&[(3, vec![0xc0]), (5, digest_item(2))], vec![0x80]),
                None,
            ),
            (
                branch(&[(0, vec![0xc0]), (5, digest_item(2))], vec![0x80]),
                None,
            ),
            (
                branch(&[(3, vec![0x81, 0x05]), (5, digest_item(2))], vec![0x80]),
                None,
            ),
            (
                branch(
                    &[(3, digest_item(2)[..20].to_vec()), (5, digest_item(2))],
                    vec![0x80],
                ),
                None,
            ),
            (
                branch(
                    &[(1, vec![0x82, 0x01, 0x02]), (5, digest_item(2))],
                    vec![0x80],
                ),
                None,
            ),
            (leaf.clone(), Some(NodeKind::Leaf)),
            (long_leaf.clone(), Some(NodeKind::Leaf)),
            (
                list(&[path32.clone(), digest_item(9)]),
                Some(NodeKind::Leaf),
            ),
            (
                list(&[vec![0x1f], digest_item(2)]),
                Some(NodeKind::Extension),
            ),
            (
                list(&[vec![0x82, 0x00, 0x12], digest_item(2)]),
                Some(NodeKind::Extension),
            ),
            (
                list(&[vec![0x1f], inline_branch]),
                Some(NodeKind::Extension),
            ),
            (list(&[vec![0x1f], leaf.clone()]), None),
            (list(&[vec![0x1f], vec![0x80]]), None),
            (list(&[vec![0x1f], vec![0x83, 1, 2, 3]]), None),
            (list(&[vec![0x81, 0x40], digest_item(2)]), None),
            (list(&[vec![0x80], digest_item(2)]), None),
            (list(&[vec![0xc1, 0x20], digest_item(2)]), None),
            (
                list(&[vec![0x82, 0x20, 0x12], vec![0xc2, 0xab, 0xcd]]),
                None,
            ),
            (list(&[vec![0x82, 0x20, 0x12], vec![0x81, 0x05]]), None),
            (list(&[vec![0x81, 0x20], vec![0x01]]), None),
            (vec![0xf8, 0x02, 0x20, 0x01], None),
            (
                {
                    let mut bad = vec![0xf9, 0x00, 0x3a, 0x20, 0xb8, 0x37];
                    bad.extend(core::iter::repeat_n(0x11u8, 0x37));
                    bad
                },
                None,
            ),
            (list(&[vec![0x20], vec![0xb8, 0x01, 0x80]]), None),
            (
                {
                    let mut val = vec![0xb9, 0x00, 0x38];
                    val.extend(core::iter::repeat_n(0x22u8, 0x38));
                    list(&[vec![0x20], val])
                },
                None,
            ),
            (
                branch(
                    &[
                        (0, digest_item(1)),
                        (1, list(&[vec![0x20], vec![0x81, 0x01]])),
                    ],
                    vec![0x80],
                ),
                None,
            ),
            (list(&[vec![0x82, 0x20, 0x12]]), None),
            (
                list(&[vec![0x82, 0x20, 0x12], vec![0x80], vec![0x80]]),
                None,
            ),
            (list(&[vec![0xa0, 0x20]]), None),
        ];
        for (case, kind) in &cases {
            for trailing in [0usize, 1] {
                let mut bytes = case.clone();
                bytes.extend(core::iter::repeat_n(0x80u8, trailing));
                let decodes = zeth_mpt::Trie::from_rlp([&bytes]).is_ok();
                let got = validate_entry(&bytes);
                assert_eq!(got.is_ok(), decodes, "{bytes:02x?}: {got:?}");
                if let Some((poff, mask)) = parse_plain_branch_fast(&bytes) {
                    assert!(poff == 2 || poff == 3);
                    assert_ne!(mask & mask.wrapping_sub(1), 0);
                }
                if trailing == 0 {
                    assert_eq!(got.ok(), *kind, "{bytes:02x?}");
                }
            }
        }

        // Canonical MPT narrowings beyond `zeth-mpt::Trie::from_rlp`:
        // bare strings, >= 32B inline children, non-zero even HP padding, and 0-nibble extensions.
        let over_32_inline_branch = branch(&[(1, digest_item(3)), (2, digest_item(4))], vec![0x80]);
        assert!(over_32_inline_branch.len() >= 32);
        let over_32_inline_ext = list(&[vec![0x18], digest_item(7)]);
        assert!(over_32_inline_ext.len() >= 32);
        let narrowed_rejects = [
            vec![0x80],
            digest_item(1),
            branch(
                &[(0, digest_item(1)), (7, over_32_inline_branch)],
                vec![0x80],
            ),
            branch(&[(0, digest_item(1)), (7, over_32_inline_ext)], vec![0x80]),
            branch(&[(0, digest_item(1)), (7, long_leaf.clone())], vec![0x80]),
            list(&[vec![0x00], digest_item(2)]),
            list(&[vec![0x21], vec![0x01]]),
            list(&[vec![0x82, 0x29, 0x12], vec![0x01]]),
            list(&[vec![0x82, 0x09, 0x12], digest_item(2)]),
        ];
        for bytes in &narrowed_rejects {
            assert!(
                validate_entry(bytes).is_err(),
                "expected canonical MPT rejection for {bytes:02x?}"
            );
        }

        let (poff, plen, voff) = parse_leaf_fast(&leaf).expect("short leaf fast path");
        assert_eq!(
            &leaf[poff as usize..(poff + plen) as usize],
            &[0x20, 0x12, 0x34]
        );
        assert_eq!(&leaf[voff as usize..], &[0xab, 0xcd]);

        let (poff, plen, voff) = parse_leaf_fast(&long_leaf).expect("long leaf fast path");
        assert_eq!(
            &long_leaf[poff as usize..(poff + plen) as usize],
            &[0x20, 0x12]
        );
        assert_eq!(&long_leaf[voff as usize..], &[0x11u8; 0x40]);

        let leaf_p32 = list(&[path32, digest_item(9)]);
        let (poff, plen, voff) = parse_leaf_fast(&leaf_p32).expect("32-byte path leaf fast path");
        assert_eq!(plen, 32);
        assert_eq!(leaf_p32[poff as usize], 0x20);
        assert_eq!(
            &leaf_p32[poff as usize + 1..poff as usize + 32],
            &[0x77u8; 31]
        );
        assert_eq!(leaf_p32[voff as usize..].len(), 32);
    }
}
