//! JEF v1: aligned, length-prefixed guest input.
//!
//! Variable records use `u32 len | 4-byte alignment pad | bytes | trailing pad`.
//! The extra word keeps every borrowed node, code, and header 8-aligned; this is
//! required by the guest's word-at-a-time trie paths.
//!
//! When `FLAG_TRIE_INDEX` is set in header flags, an 8-aligned trailing section
//! follows `headers` with untrusted flat child-slot hints for `state`. Future
//! optional sections use distinct flag bits and append after it, 8-aligned.

use alloc::vec;
use alloc::vec::Vec;
use alloy_primitives::Bytes;
use core::fmt;

pub const MAGIC: u32 = u32::from_le_bytes(*b"JEF1");
pub const VERSION: u16 = 1;
pub const FLAGS: u16 = 0;
pub const FLAG_TRIE_INDEX: u16 = 1 << 0;
const KNOWN_FLAGS: u16 = FLAG_TRIE_INDEX;
pub const SIGNER_SIZE: usize = 72;

// The fields named by the format occupy 36 bytes. Four trailing reserved bytes
// keep the first section 8-aligned.
pub const HEADER_SIZE: usize = 40;

const MAGIC_OFFSET: usize = 0;
const VERSION_OFFSET: usize = 4;
const FLAGS_OFFSET: usize = 6;
const TOTAL_LEN_OFFSET: usize = 8;
const STATE_COUNT_OFFSET: usize = 12;
const CODE_COUNT_OFFSET: usize = 16;
const HEADER_COUNT_OFFSET: usize = 20;
const SIGNER_COUNT_OFFSET: usize = 24;
const LIBRARY_ID_OFFSET: usize = 28;
const RESERVED_OFFSET: usize = 36;

const TRIE_SECTION_HEADER_SIZE: usize = 16;
const META_KIND_SHIFT: u32 = 62;
pub(crate) const META_KIND_LEAF: u64 = 0;
pub(crate) const META_KIND_EXT: u64 = 1;
pub(crate) const META_KIND_BRANCH: u64 = 2;

const POPCNT8: [u8; 256] = {
    let mut table = [0u8; 256];
    let mut i = 1usize;
    while i < 256 {
        table[i] = table[i >> 1] + (i as u8 & 1);
        i += 1;
    }
    table
};

/// Fast 16-bit population count without RV64 Zbb (`cpop`).
#[inline]
pub(crate) fn popcnt16(x: u16) -> usize {
    usize::from(POPCNT8[(x & 0xff) as usize]) + usize::from(POPCNT8[(x >> 8) as usize])
}

/// Fast 16-bit population count specialized for sparse masks (`0` or `1` bit set).
#[inline]
pub(crate) fn popcnt16_sparse(x: u16) -> usize {
    if x == 0 {
        0
    } else if (x & x.wrapping_sub(1)) == 0 {
        1
    } else {
        popcnt16(x)
    }
}

/// Untrusted flat child-slot index parsed from the JEF trie-index section.
///
/// The guest never trusts these hints for node kind, emptiness, or digests:
/// every traversed slot is verified by `keccak256(witness[slot]) == expected`
/// against digests parsed from authenticated RLP.
#[derive(Clone, Debug, PartialEq, Eq)]
pub(crate) struct TrieIndex {
    /// 1-based witness slot of the account trie root (`0` when empty).
    pub(crate) account_root_slot: u32,
    /// One descriptor per witness node:
    /// - bits 62..64: structural kind tag (`META_KIND_{LEAF,EXT,BRANCH}`)
    /// - Leaf / Ext: bits 0..32 = 1-based storage-root or child slot (`0` if absent/inline)
    /// - Branch: bits 0..16 = 16-bit present-child mask, bits 16..48 = start offset in `edges`
    pub(crate) node_meta: Vec<u64>,
    /// Packed 1-based child slots for all branch nodes in `node_meta` order.
    pub(crate) edges: Vec<u32>,
}

impl TrieIndex {
    #[inline]
    pub(crate) fn node_count(&self) -> usize {
        self.node_meta.len()
    }

    #[inline]
    pub(crate) fn branch_child(&self, slot: usize, nib: usize) -> u32 {
        let meta = self.node_meta[slot];
        if (meta >> META_KIND_SHIFT) != META_KIND_BRANCH {
            return 0;
        }
        let mask = (meta & 0xffff) as u16;
        if mask & (1u16 << nib) == 0 {
            return 0;
        }
        let offset = ((meta >> 16) & 0xffff_ffff) as usize;
        let rank = popcnt16_sparse(mask & ((1u16 << nib) - 1));
        self.edges[offset + rank]
    }

    #[inline]
    pub(crate) fn branch_child_verified(&self, slot: usize, nib: usize) -> usize {
        let meta = self.node_meta[slot];
        let mask = (meta & 0xffff) as u16;
        let offset = ((meta >> 16) & 0xffff_ffff) as usize;
        let rank = popcnt16_sparse(mask & ((1u16 << nib) - 1));
        (self.edges[offset + rank] - 1) as usize
    }

    #[inline]
    pub(crate) fn ext_child(&self, slot: usize) -> u32 {
        let meta = self.node_meta[slot];
        if (meta >> META_KIND_SHIFT) != META_KIND_EXT {
            return 0;
        }
        (meta & 0xffff_ffff) as u32
    }

    #[inline]
    pub(crate) fn leaf_storage_root(&self, slot: usize) -> u32 {
        let meta = self.node_meta[slot];
        if (meta >> META_KIND_SHIFT) != META_KIND_LEAF {
            return 0;
        }
        (meta & 0xffff_ffff) as u32
    }
}

/// Binds a parsed [`TrieIndex`] to the exact `witness.state` slice addresses
/// produced by [`ContainerReader::read`] so stale or mutated witnesses never
/// reuse an unrelated index.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct StateFingerprint {
    len: usize,
    first_ptr: usize,
    first_len: usize,
    mid_ptr: usize,
    mid_len: usize,
    last_ptr: usize,
    last_len: usize,
}

impl StateFingerprint {
    pub(crate) fn of_slices(slices: &[&[u8]]) -> Self {
        let len = slices.len();
        if len == 0 {
            return Self {
                len: 0,
                first_ptr: 0,
                first_len: 0,
                mid_ptr: 0,
                mid_len: 0,
                last_ptr: 0,
                last_len: 0,
            };
        }
        let first = slices[0];
        let mid = slices[len / 2];
        let last = slices[len - 1];
        Self {
            len,
            first_ptr: first.as_ptr() as usize,
            first_len: first.len(),
            mid_ptr: mid.as_ptr() as usize,
            mid_len: mid.len(),
            last_ptr: last.as_ptr() as usize,
            last_len: last.len(),
        }
    }

    pub(crate) fn of_bytes(slices: &[Bytes]) -> Self {
        let len = slices.len();
        if len == 0 {
            return Self {
                len: 0,
                first_ptr: 0,
                first_len: 0,
                mid_ptr: 0,
                mid_len: 0,
                last_ptr: 0,
                last_len: 0,
            };
        }
        let first = &slices[0];
        let mid = &slices[len / 2];
        let last = &slices[len - 1];
        Self {
            len,
            first_ptr: first.as_ptr() as usize,
            first_len: first.len(),
            mid_ptr: mid.as_ptr() as usize,
            mid_len: mid.len(),
            last_ptr: last.as_ptr() as usize,
            last_len: last.len(),
        }
    }
}

#[cfg(target_arch = "riscv64")]
mod handoff {
    use super::{StateFingerprint, TrieIndex};

    static mut PENDING: Option<(StateFingerprint, TrieIndex)> = None;

    pub(super) fn stash(fp: StateFingerprint, index: TrieIndex) {
        // SAFETY: riscv64 guests are single-hart with no interrupts or threads.
        unsafe {
            *core::ptr::addr_of_mut!(PENDING) = Some((fp, index));
        }
    }

    pub(crate) fn take(fp: StateFingerprint) -> Option<TrieIndex> {
        // SAFETY: single-hart guest; takes ownership once when fingerprints match.
        unsafe {
            let slot = &mut *core::ptr::addr_of_mut!(PENDING);
            match slot {
                Some((stored_fp, _)) if *stored_fp == fp => slot.take().map(|(_, index)| index),
                _ => None,
            }
        }
    }
}

#[cfg(not(target_arch = "riscv64"))]
mod handoff {
    use super::{StateFingerprint, TrieIndex};
    use alloc::vec::Vec;
    use core::cell::UnsafeCell;
    use core::sync::atomic::{AtomicBool, Ordering};

    const MAX_PENDING: usize = 32;

    struct PendingSlot {
        locked: AtomicBool,
        entries: UnsafeCell<Option<Vec<(StateFingerprint, TrieIndex)>>>,
    }

    // SAFETY: all accesses to `entries` happen while holding the `locked` spinlock.
    unsafe impl Sync for PendingSlot {}

    static PENDING: PendingSlot = PendingSlot {
        locked: AtomicBool::new(false),
        entries: UnsafeCell::new(None),
    };

    fn with_entries<R>(f: impl FnOnce(&mut Vec<(StateFingerprint, TrieIndex)>) -> R) -> R {
        while PENDING
            .locked
            .compare_exchange_weak(false, true, Ordering::Acquire, Ordering::Relaxed)
            .is_err()
        {
            core::hint::spin_loop();
        }
        // SAFETY: `locked` is held exclusively by the current thread.
        let entries = unsafe { (*PENDING.entries.get()).get_or_insert_with(Vec::new) };
        let out = f(entries);
        PENDING.locked.store(false, Ordering::Release);
        out
    }

    pub(super) fn stash(fp: StateFingerprint, index: TrieIndex) {
        with_entries(|entries| {
            if let Some(existing) = entries.iter_mut().find(|(stored, _)| *stored == fp) {
                existing.1 = index;
                return;
            }
            if entries.len() >= MAX_PENDING {
                entries.remove(0);
            }
            entries.push((fp, index));
        });
    }

    pub(crate) fn take(fp: StateFingerprint) -> Option<TrieIndex> {
        with_entries(|entries| {
            let pos = entries.iter().rposition(|(stored, _)| *stored == fp)?;
            Some(entries.swap_remove(pos).1)
        })
    }
}

pub(crate) fn take_trie_index(state: &[Bytes]) -> Option<TrieIndex> {
    handoff::take(StateFingerprint::of_bytes(state))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum ContainerError {
    Truncated,
    InvalidPadding,
    Misaligned,
    InvalidMagic,
    InvalidVersion,
    InvalidFlags,
    InvalidLength,
    InvalidCount,
    InvalidBlockRlp,
    InvalidLibrary,
    TooLarge,
}

impl fmt::Display for ContainerError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(match self {
            Self::Truncated => "truncated JEF input",
            Self::InvalidPadding => "invalid JEF alignment prefix",
            Self::Misaligned => "misaligned JEF input",
            Self::InvalidMagic => "invalid JEF magic",
            Self::InvalidVersion => "unsupported JEF version",
            Self::InvalidFlags => "unsupported JEF flags",
            Self::InvalidLength => "invalid JEF length",
            Self::InvalidCount => "invalid JEF count",
            Self::InvalidBlockRlp => "invalid block RLP",
            Self::InvalidLibrary => "JEF code-library id does not match the guest",
            Self::TooLarge => "JEF input exceeds v1 limits",
        })
    }
}

pub struct ContainerView<'a> {
    pub block_rlp: &'a [u8],
    pub signers: &'a [[u8; SIGNER_SIZE]],
    pub state: Vec<&'a [u8]>,
    pub codes: Vec<&'a [u8]>,
    pub headers: Vec<&'a [u8]>,
    pub library_id_lo: u64,
}

pub struct ContainerReader<'a> {
    bytes: &'a [u8],
    header_start: usize,
    cursor: usize,
}

impl<'a> ContainerReader<'a> {
    pub fn read(bytes: &'a [u8]) -> Result<ContainerView<'a>, ContainerError> {
        let pad_len = *bytes.first().ok_or(ContainerError::Truncated)? as usize;
        if pad_len > 7 {
            return Err(ContainerError::InvalidPadding);
        }
        let header_start = 1usize
            .checked_add(pad_len)
            .ok_or(ContainerError::InvalidLength)?;
        if bytes.len() < header_start + HEADER_SIZE {
            return Err(ContainerError::Truncated);
        }
        if !(bytes.as_ptr() as usize + header_start).is_multiple_of(8) {
            return Err(ContainerError::Misaligned);
        }

        let mut reader = Self {
            bytes,
            header_start,
            cursor: header_start + HEADER_SIZE,
        };

        if reader.header_u32(MAGIC_OFFSET)? != MAGIC {
            return Err(ContainerError::InvalidMagic);
        }
        if reader.header_u16(VERSION_OFFSET)? != VERSION {
            return Err(ContainerError::InvalidVersion);
        }
        let flags = reader.header_u16(FLAGS_OFFSET)?;
        if flags & !KNOWN_FLAGS != 0 {
            return Err(ContainerError::InvalidFlags);
        }
        if reader.header_u32(RESERVED_OFFSET)? != 0 {
            return Err(ContainerError::InvalidFlags);
        }

        let total_len = reader.header_u32(TOTAL_LEN_OFFSET)? as usize;
        if total_len != bytes.len() - header_start {
            return Err(ContainerError::InvalidLength);
        }

        let state_count = reader.header_u32(STATE_COUNT_OFFSET)? as usize;
        let code_count = reader.header_u32(CODE_COUNT_OFFSET)? as usize;
        let header_count = reader.header_u32(HEADER_COUNT_OFFSET)? as usize;
        let signer_count = reader.header_u32(SIGNER_COUNT_OFFSET)? as usize;
        let library_id_lo = u64::from(reader.header_u32(LIBRARY_ID_OFFSET)?)
            | (u64::from(reader.header_u32(LIBRARY_ID_OFFSET + 4)?) << 32);

        let block_len = reader.read_u64()?;
        let block_len = usize::try_from(block_len).map_err(|_| ContainerError::InvalidLength)?;
        let block_rlp = reader.take(block_len)?;
        reader.align_cursor()?;

        let signer_bytes = signer_count
            .checked_mul(SIGNER_SIZE)
            .ok_or(ContainerError::InvalidCount)?;
        let signer_data = reader.take(signer_bytes)?;
        if !(signer_data.as_ptr() as usize).is_multiple_of(8) {
            return Err(ContainerError::Misaligned);
        }
        // SAFETY: take() returned signer_count * SIGNER_SIZE bytes; byte arrays have alignment 1.
        let signers = unsafe {
            core::slice::from_raw_parts(
                signer_data.as_ptr().cast::<[u8; SIGNER_SIZE]>(),
                signer_count,
            )
        };

        let state = reader.read_records(state_count)?;
        let codes = reader.read_records(code_count)?;
        let headers = reader.read_records(header_count)?;

        if flags & FLAG_TRIE_INDEX != 0 {
            let index = reader.read_trie_index(state_count)?;
            handoff::stash(StateFingerprint::of_slices(&state), index);
        }

        if reader.cursor != bytes.len() {
            return Err(ContainerError::InvalidLength);
        }

        Ok(ContainerView {
            block_rlp,
            signers,
            state,
            codes,
            headers,
            library_id_lo,
        })
    }

    fn header_u16(&self, offset: usize) -> Result<u16, ContainerError> {
        self.read_u16_at(self.header_start + offset)
    }

    fn header_u32(&self, offset: usize) -> Result<u32, ContainerError> {
        self.read_u32_at(self.header_start + offset)
    }

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "The address is checked for alignment before reading."
    )]
    fn read_u16_at(&self, offset: usize) -> Result<u16, ContainerError> {
        let end = offset
            .checked_add(core::mem::size_of::<u16>())
            .ok_or(ContainerError::InvalidLength)?;
        if end > self.bytes.len() {
            return Err(ContainerError::Truncated);
        }
        // SAFETY: the checked end is within bytes, so the starting offset is in bounds.
        let ptr = unsafe { self.bytes.as_ptr().add(offset) };
        if !(ptr as usize).is_multiple_of(core::mem::align_of::<u16>()) {
            return Err(ContainerError::Misaligned);
        }
        // SAFETY: bounds and u16 alignment were checked above.
        Ok(u16::from_le(unsafe { ptr.cast::<u16>().read() }))
    }

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "The address is checked for alignment before reading."
    )]
    fn read_u32_at(&self, offset: usize) -> Result<u32, ContainerError> {
        let end = offset
            .checked_add(core::mem::size_of::<u32>())
            .ok_or(ContainerError::InvalidLength)?;
        if end > self.bytes.len() {
            return Err(ContainerError::Truncated);
        }
        // SAFETY: the checked end is within bytes, so the starting offset is in bounds.
        let ptr = unsafe { self.bytes.as_ptr().add(offset) };
        if !(ptr as usize).is_multiple_of(core::mem::align_of::<u32>()) {
            return Err(ContainerError::Misaligned);
        }
        // SAFETY: bounds and u32 alignment were checked above.
        Ok(u32::from_le(unsafe { ptr.cast::<u32>().read() }))
    }

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "The address is checked for alignment before reading."
    )]
    fn read_u64(&mut self) -> Result<u64, ContainerError> {
        let end = self
            .cursor
            .checked_add(core::mem::size_of::<u64>())
            .ok_or(ContainerError::InvalidLength)?;
        if end > self.bytes.len() {
            return Err(ContainerError::Truncated);
        }
        // SAFETY: the checked end is within bytes, so the starting offset is in bounds.
        let ptr = unsafe { self.bytes.as_ptr().add(self.cursor) };
        if !(ptr as usize).is_multiple_of(core::mem::align_of::<u64>()) {
            return Err(ContainerError::Misaligned);
        }
        self.cursor = end;
        // SAFETY: bounds and u64 alignment were checked above.
        Ok(u64::from_le(unsafe { ptr.cast::<u64>().read() }))
    }

    fn read_u32(&mut self) -> Result<u32, ContainerError> {
        let value = self.read_u32_at(self.cursor)?;
        self.cursor += core::mem::size_of::<u32>();
        Ok(value)
    }

    fn take(&mut self, len: usize) -> Result<&'a [u8], ContainerError> {
        let end = self
            .cursor
            .checked_add(len)
            .ok_or(ContainerError::InvalidLength)?;
        let value = self
            .bytes
            .get(self.cursor..end)
            .ok_or(ContainerError::Truncated)?;
        self.cursor = end;
        Ok(value)
    }

    fn align_cursor(&mut self) -> Result<(), ContainerError> {
        let relative = self
            .cursor
            .checked_sub(self.header_start)
            .ok_or(ContainerError::InvalidLength)?;
        let padding = (8 - relative % 8) % 8;
        self.cursor = self
            .cursor
            .checked_add(padding)
            .ok_or(ContainerError::InvalidLength)?;
        if self.cursor > self.bytes.len() {
            return Err(ContainerError::Truncated);
        }
        Ok(())
    }

    #[expect(
        clippy::cast_ptr_alignment,
        reason = "The loop maintains 8-byte alignment for `base + cursor`."
    )]
    fn read_records(&mut self, count: usize) -> Result<Vec<&'a [u8]>, ContainerError> {
        let total_len = self.bytes.len();
        let mut cursor = self.cursor;
        if count > (total_len - cursor) / 8 {
            return Err(ContainerError::InvalidCount);
        }
        let base = self.bytes.as_ptr();
        if !(base as usize + cursor).is_multiple_of(8) {
            return Err(ContainerError::Misaligned);
        }
        let header_start = self.header_start;
        let mut records = Vec::with_capacity(count);
        for _ in 0..count {
            let data_start = cursor.checked_add(8).ok_or(ContainerError::InvalidLength)?;
            if data_start > total_len {
                return Err(ContainerError::Truncated);
            }
            // SAFETY: `base + cursor` is 8-aligned and `cursor + 8 <= total_len`.
            let len = u32::from_le(unsafe { base.add(cursor).cast::<u32>().read() }) as usize;
            let data_end = data_start
                .checked_add(len)
                .ok_or(ContainerError::InvalidLength)?;
            if data_end > total_len {
                return Err(ContainerError::Truncated);
            }
            // SAFETY: `data_start..data_end` is within `self.bytes`.
            records.push(unsafe { core::slice::from_raw_parts(base.add(data_start), len) });
            let rel = data_end - header_start;
            let padded_rel = rel.checked_add(7).ok_or(ContainerError::InvalidLength)? & !7;
            cursor = header_start
                .checked_add(padded_rel)
                .ok_or(ContainerError::InvalidLength)?;
            if cursor > total_len {
                return Err(ContainerError::Truncated);
            }
        }
        self.cursor = cursor;
        Ok(records)
    }

    fn read_trie_index(&mut self, state_count: usize) -> Result<TrieIndex, ContainerError> {
        if !(self.bytes.as_ptr() as usize + self.cursor).is_multiple_of(8) {
            return Err(ContainerError::Misaligned);
        }
        let section_bytes = self.read_u32()? as usize;
        let account_root_slot = self.read_u32()?;
        let node_count = self.read_u32()?;
        let edge_count = self.read_u32()?;

        if node_count as usize != state_count {
            return Err(ContainerError::InvalidCount);
        }
        let meta_bytes = (node_count as usize)
            .checked_mul(8)
            .ok_or(ContainerError::InvalidLength)?;
        let edge_bytes = (edge_count as usize)
            .checked_mul(4)
            .ok_or(ContainerError::InvalidLength)?;
        let pad_bytes = ((edge_count as usize) & 1) * 4;
        let expected_section = TRIE_SECTION_HEADER_SIZE
            .checked_add(meta_bytes)
            .and_then(|n| n.checked_add(edge_bytes))
            .and_then(|n| n.checked_add(pad_bytes))
            .ok_or(ContainerError::InvalidLength)?;
        if section_bytes != expected_section {
            return Err(ContainerError::InvalidLength);
        }

        let meta_raw = self.take(meta_bytes)?;
        let edge_raw = self.take(edge_bytes)?;
        let pad = self.take(pad_bytes)?;
        if pad.iter().any(|&b| b != 0) {
            return Err(ContainerError::InvalidPadding);
        }

        let node_meta = read_u64_vec(meta_raw, node_count as usize);
        let edges = read_u32_vec(edge_raw, edge_count as usize);
        validate_trie_index(account_root_slot, &node_meta, &edges)?;

        Ok(TrieIndex {
            account_root_slot,
            node_meta,
            edges,
        })
    }
}

fn read_u64_vec(raw: &[u8], count: usize) -> Vec<u64> {
    if count == 0 {
        return Vec::new();
    }
    #[cfg(target_endian = "little")]
    {
        let mut out: Vec<u64> = Vec::with_capacity(count);
        // SAFETY: `raw` has `count * 8` bytes; `out` has capacity `count` initialized below.
        unsafe {
            core::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr().cast::<u8>(), count * 8);
            out.set_len(count);
        }
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        raw.chunks_exact(8)
            .map(|c| u64::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

fn read_u32_vec(raw: &[u8], count: usize) -> Vec<u32> {
    if count == 0 {
        return Vec::new();
    }
    #[cfg(target_endian = "little")]
    {
        let mut out: Vec<u32> = Vec::with_capacity(count);
        // SAFETY: `raw` has `count * 4` bytes; `out` has capacity `count` initialized below.
        unsafe {
            core::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr().cast::<u8>(), count * 4);
            out.set_len(count);
        }
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        raw.chunks_exact(4)
            .map(|c| u32::from_le_bytes(c.try_into().unwrap()))
            .collect()
    }
}

/// Structural check on the untrusted trie index: slot 0 is the root, every slot
/// reference is in bounds, branch edge slices partition `edges` without slack or
/// overlap, and every slot `s > 0` has at least one incoming edge from a
/// strictly earlier slot `p < s` (by induction, every node is reachable from
/// slot 0; rejects unreferenced extra nodes and disconnected cycles).
pub(crate) fn validate_trie_index(
    account_root_slot: u32,
    node_meta: &[u64],
    edges: &[u32],
) -> Result<(), ContainerError> {
    let n = node_meta.len();
    let n_u32 = u32::try_from(n).map_err(|_| ContainerError::TooLarge)?;
    if n == 0 {
        if account_root_slot != 0 || !edges.is_empty() {
            return Err(ContainerError::InvalidCount);
        }
        return Ok(());
    }
    if account_root_slot != 1 {
        return Err(ContainerError::InvalidCount);
    }

    let mut referenced = vec![0u64; n.div_ceil(64)];
    referenced[0] |= 1;

    let mut edge_cursor = 0usize;
    for (slot, &meta) in node_meta.iter().enumerate() {
        match meta >> META_KIND_SHIFT {
            META_KIND_LEAF | META_KIND_EXT => {
                if ((meta >> 32) & 0x3fff_ffff) != 0 {
                    return Err(ContainerError::InvalidCount);
                }
                let child = (meta & 0xffff_ffff) as u32;
                if child > n_u32 {
                    return Err(ContainerError::InvalidCount);
                }
                if child != 0 {
                    let idx = (child - 1) as usize;
                    if idx > slot {
                        referenced[idx >> 6] |= 1u64 << (idx & 63);
                    }
                }
            }
            META_KIND_BRANCH => {
                if ((meta >> 48) & 0x3fff) != 0 {
                    return Err(ContainerError::InvalidCount);
                }
                let mask = (meta & 0xffff) as u16;
                let offset = ((meta >> 16) & 0xffff_ffff) as usize;
                let count = popcnt16_sparse(mask);
                let end = offset + count;
                if offset != edge_cursor || end > edges.len() {
                    return Err(ContainerError::InvalidCount);
                }
                for &child in &edges[offset..end] {
                    if child == 0 || child > n_u32 {
                        return Err(ContainerError::InvalidCount);
                    }
                    let idx = (child - 1) as usize;
                    if idx > slot {
                        referenced[idx >> 6] |= 1u64 << (idx & 63);
                    }
                }
                edge_cursor = end;
            }
            _ => return Err(ContainerError::InvalidCount),
        }
    }

    if edge_cursor != edges.len() {
        return Err(ContainerError::InvalidCount);
    }

    let full_words = n / 64;
    if referenced[..full_words].iter().any(|&w| w != u64::MAX) {
        return Err(ContainerError::InvalidCount);
    }
    let rem = n & 63;
    if rem != 0 && referenced[full_words] != (1u64 << rem) - 1 {
        return Err(ContainerError::InvalidCount);
    }
    Ok(())
}

#[cfg(feature = "std")]
pub struct ContainerWriter;

#[cfg(feature = "std")]
impl ContainerWriter {
    pub fn write(
        block_rlp: &[u8],
        signers: &[crate::UncompressedPublicKey],
        witness: &crate::ExecutionWitness,
        stream_start: u64,
        library_id_lo: u64,
    ) -> Result<Vec<u8>, ContainerError> {
        match build_trie_index(block_rlp, witness) {
            Some((reordered_state, index)) => write_container_body(
                block_rlp,
                signers,
                &reordered_state,
                &witness.codes,
                &witness.headers,
                Some(&index),
                stream_start,
                library_id_lo,
            ),
            None => write_container_body(
                block_rlp,
                signers,
                &witness.state,
                &witness.codes,
                &witness.headers,
                None,
                stream_start,
                library_id_lo,
            ),
        }
    }
}

#[cfg(feature = "std")]
#[expect(
    clippy::too_many_arguments,
    reason = "Container serialization takes each JEF section explicitly."
)]
pub(crate) fn write_container_body(
    block_rlp: &[u8],
    signers: &[crate::UncompressedPublicKey],
    state: &[Bytes],
    codes: &[Bytes],
    headers: &[Bytes],
    trie_index: Option<&TrieIndex>,
    stream_start: u64,
    library_id_lo: u64,
) -> Result<Vec<u8>, ContainerError> {
    let state_count = count_u32(state.len())?;
    let code_count = count_u32(codes.len())?;
    let header_count = count_u32(headers.len())?;
    let signer_count = count_u32(signers.len())?;
    let flags = if trie_index.is_some() {
        FLAG_TRIE_INDEX
    } else {
        FLAGS
    };

    let mut body = vec![0; HEADER_SIZE];
    body.extend_from_slice(
        &u64::try_from(block_rlp.len())
            .map_err(|_| ContainerError::TooLarge)?
            .to_le_bytes(),
    );
    body.extend_from_slice(block_rlp);
    align_body(&mut body);

    for signer in signers {
        body.extend_from_slice(&signer.0);
        body.resize(body.len() + SIGNER_SIZE - signer.0.len(), 0);
    }
    for record in state {
        write_record(&mut body, record)?;
    }
    for record in codes {
        write_record(&mut body, record)?;
    }
    for record in headers {
        write_record(&mut body, record)?;
    }
    if let Some(index) = trie_index {
        write_trie_index(&mut body, index)?;
    }

    let total_len = count_u32(body.len())?;
    put_u32(&mut body, MAGIC_OFFSET, MAGIC);
    put_u16(&mut body, VERSION_OFFSET, VERSION);
    put_u16(&mut body, FLAGS_OFFSET, flags);
    put_u32(&mut body, TOTAL_LEN_OFFSET, total_len);
    put_u32(&mut body, STATE_COUNT_OFFSET, state_count);
    put_u32(&mut body, CODE_COUNT_OFFSET, code_count);
    put_u32(&mut body, HEADER_COUNT_OFFSET, header_count);
    put_u32(&mut body, SIGNER_COUNT_OFFSET, signer_count);
    put_u32(&mut body, LIBRARY_ID_OFFSET, library_id_lo as u32);
    put_u32(
        &mut body,
        LIBRARY_ID_OFFSET + 4,
        (library_id_lo >> 32) as u32,
    );

    self_align(body, stream_start, 0)
}

#[cfg(feature = "std")]
fn write_trie_index(body: &mut Vec<u8>, index: &TrieIndex) -> Result<(), ContainerError> {
    let node_count = count_u32(index.node_meta.len())?;
    let edge_count = count_u32(index.edges.len())?;
    let pad_bytes = (index.edges.len() & 1) * 4;
    let section_bytes = count_u32(
        TRIE_SECTION_HEADER_SIZE + index.node_meta.len() * 8 + index.edges.len() * 4 + pad_bytes,
    )?;
    body.extend_from_slice(&section_bytes.to_le_bytes());
    body.extend_from_slice(&index.account_root_slot.to_le_bytes());
    body.extend_from_slice(&node_count.to_le_bytes());
    body.extend_from_slice(&edge_count.to_le_bytes());
    for &meta in &index.node_meta {
        body.extend_from_slice(&meta.to_le_bytes());
    }
    for &edge in &index.edges {
        body.extend_from_slice(&edge.to_le_bytes());
    }
    if pad_bytes != 0 {
        body.extend_from_slice(&[0; 4]);
    }
    Ok(())
}

/// Build a BFS-ordered flat witness and child-slot index rooted at the parent
/// header's `state_root` and every reachable account's `storage_root`.
///
/// Returns `None` when the inputs are not a valid indexed block witness (e.g.
/// empty state, unit-test stub block, or malformed witness node), letting the
/// caller fall back to the legacy format (`FLAGS = 0`).
#[cfg(feature = "std")]
pub(crate) fn build_trie_index(
    block_rlp: &[u8],
    witness: &crate::ExecutionWitness,
) -> Option<(Vec<Bytes>, TrieIndex)> {
    use crate::walk::{parse_entry_for_index, IndexedEntry};
    use alloc::collections::VecDeque;
    use alloy_consensus::Header;
    use alloy_primitives::{keccak256, map::B256Map, B256};
    use alloy_trie::{TrieAccount, EMPTY_ROOT_HASH};
    use reth_ethereum_primitives::Block;

    if witness.state.is_empty() {
        return None;
    }
    let block: Block = alloy_rlp::decode_exact(block_rlp).ok()?;
    let mut parent_state_root = None;
    for raw_header in &witness.headers {
        if keccak256(raw_header) == block.header.parent_hash {
            let header: Header = alloy_rlp::decode_exact(raw_header).ok()?;
            if header.number + 1 == block.header.number {
                parent_state_root = Some(header.state_root);
                break;
            }
        }
    }
    let parent_state_root = parent_state_root?;
    if parent_state_root == EMPTY_ROOT_HASH {
        return None;
    }

    let mut digest_to_raw: B256Map<usize> =
        B256Map::with_capacity_and_hasher(witness.state.len(), Default::default());
    for (idx, raw) in witness.state.iter().enumerate() {
        digest_to_raw.insert(keccak256(raw), idx);
    }
    let &root_raw = digest_to_raw.get(&parent_state_root)?;

    let mut reordered: Vec<Bytes> = Vec::with_capacity(witness.state.len());
    let mut digest_to_slot: B256Map<u32> =
        B256Map::with_capacity_and_hasher(witness.state.len(), Default::default());
    let mut queue: VecDeque<(usize, bool)> = VecDeque::new();
    let mut node_meta: Vec<u64> = Vec::with_capacity(witness.state.len());
    let mut edges: Vec<u32> = Vec::with_capacity(witness.state.len());

    reordered.push(witness.state[root_raw].clone());
    digest_to_slot.insert(parent_state_root, 0);
    queue.push_back((0, true));

    let alloc_slot = |digest: B256,
                      is_account: bool,
                      reordered: &mut Vec<Bytes>,
                      digest_to_slot: &mut B256Map<u32>,
                      queue: &mut VecDeque<(usize, bool)>|
     -> Option<u32> {
        let &raw_idx = digest_to_raw.get(&digest)?;
        if let Some(&existing) = digest_to_slot.get(&digest) {
            return Some(existing);
        }
        let slot = u32::try_from(reordered.len()).ok()?;
        reordered.push(witness.state[raw_idx].clone());
        digest_to_slot.insert(digest, slot);
        queue.push_back((slot as usize, is_account));
        Some(slot)
    };

    while let Some((slot, is_account)) = queue.pop_front() {
        debug_assert_eq!(slot, node_meta.len());
        let entry = reordered[slot].clone();
        match parse_entry_for_index(&entry).ok()? {
            IndexedEntry::Branch { child_digests } => {
                let edge_offset = u32::try_from(edges.len()).ok()?;
                let mut mask = 0u16;
                for (nib, child_digest) in child_digests.iter().copied().enumerate() {
                    if let Some(digest) = child_digest {
                        if let Some(child_slot) = alloc_slot(
                            digest,
                            is_account,
                            &mut reordered,
                            &mut digest_to_slot,
                            &mut queue,
                        ) {
                            mask |= 1u16 << nib;
                            edges.push(child_slot + 1);
                        }
                    }
                }
                node_meta.push(
                    (META_KIND_BRANCH << META_KIND_SHIFT)
                        | (u64::from(edge_offset) << 16)
                        | u64::from(mask),
                );
            }
            IndexedEntry::Extension { child_digest } => {
                let child_slot_1 = match child_digest {
                    Some(digest) => alloc_slot(
                        digest,
                        is_account,
                        &mut reordered,
                        &mut digest_to_slot,
                        &mut queue,
                    )
                    .map_or(0, |s| s + 1),
                    None => 0,
                };
                node_meta.push((META_KIND_EXT << META_KIND_SHIFT) | u64::from(child_slot_1));
            }
            IndexedEntry::Leaf { value_range } => {
                let storage_slot_1 = if is_account {
                    match alloy_rlp::decode_exact::<TrieAccount>(&entry[value_range]) {
                        Ok(account) if account.storage_root != EMPTY_ROOT_HASH => alloc_slot(
                            account.storage_root,
                            false,
                            &mut reordered,
                            &mut digest_to_slot,
                            &mut queue,
                        )
                        .map_or(0, |s| s + 1),
                        _ => 0,
                    }
                } else {
                    0
                };
                node_meta.push((META_KIND_LEAF << META_KIND_SHIFT) | u64::from(storage_slot_1));
            }
        }
    }

    let index = TrieIndex {
        account_root_slot: 1,
        node_meta,
        edges,
    };
    validate_trie_index(index.account_root_slot, &index.node_meta, &index.edges).ok()?;
    Some((reordered, index))
}

/// Prepend a `u8 pad_len | zero pad` prefix so the byte after it lands at
/// `content_mod_8` (mod 8) once the payload is postcard-wrapped (varint length
/// prefix) and mapped at `stream_start`. Fixpoint over the varint length, which
/// itself depends on the padded payload length.
#[cfg(feature = "std")]
pub fn self_align(
    body: Vec<u8>,
    stream_start: u64,
    content_mod_8: usize,
) -> Result<Vec<u8>, ContainerError> {
    let mut pad_len = 0usize;
    for _ in 0..3 {
        let payload_len = 1 + pad_len + body.len();
        let varint_len = postcard_varint_len(payload_len);
        let current = (stream_start as usize + varint_len + 1) % 8;
        let next = (content_mod_8 + 8 - current) % 8;
        if next == pad_len {
            break;
        }
        pad_len = next;
    }
    let payload_len = 1 + pad_len + body.len();
    let varint_len = postcard_varint_len(payload_len);
    if (stream_start as usize + varint_len + 1 + pad_len) % 8 != content_mod_8 {
        return Err(ContainerError::InvalidPadding);
    }

    let mut output = Vec::with_capacity(payload_len);
    output.push(pad_len as u8);
    output.resize(1 + pad_len, 0);
    output.extend_from_slice(&body);
    Ok(output)
}

#[cfg(feature = "std")]
fn count_u32(value: usize) -> Result<u32, ContainerError> {
    u32::try_from(value).map_err(|_| ContainerError::TooLarge)
}

#[cfg(feature = "std")]
fn align_body(body: &mut Vec<u8>) {
    let padding = (8 - body.len() % 8) % 8;
    body.resize(body.len() + padding, 0);
}

#[cfg(feature = "std")]
fn write_record(body: &mut Vec<u8>, record: &[u8]) -> Result<(), ContainerError> {
    body.extend_from_slice(&count_u32(record.len())?.to_le_bytes());
    body.extend_from_slice(&[0; 4]);
    body.extend_from_slice(record);
    align_body(body);
    Ok(())
}

#[cfg(feature = "std")]
fn put_u16(body: &mut [u8], offset: usize, value: u16) {
    body[offset..offset + 2].copy_from_slice(&value.to_le_bytes());
}

#[cfg(feature = "std")]
fn put_u32(body: &mut [u8], offset: usize, value: u32) {
    body[offset..offset + 4].copy_from_slice(&value.to_le_bytes());
}

#[cfg(feature = "std")]
fn postcard_varint_len(mut value: usize) -> usize {
    let mut len = 1;
    while value >= 0x80 {
        value >>= 7;
        len += 1;
    }
    len
}

#[cfg(all(test, feature = "std"))]
mod tests {
    extern crate std;
    use super::*;
    use alloc::vec;
    use alloy_primitives::Bytes;

    #[test]
    fn round_trip_and_alignment() {
        let block = [0xc0];
        let signers = [crate::UncompressedPublicKey([7; 65])];
        let witness = crate::ExecutionWitness {
            state: vec![Bytes::from_static(&[1, 2, 3]), Bytes::new()],
            codes: vec![Bytes::from_static(&[4, 5])],
            keys: vec![Bytes::from_static(&[99])],
            headers: vec![Bytes::from_static(&[6])],
        };
        let stream_start = 0x1000;
        let encoded = ContainerWriter::write(&block, &signers, &witness, stream_start, 0).unwrap();
        let wrapped = postcard::to_stdvec(&encoded).unwrap();
        let borrowed: &[u8] = postcard::from_bytes(&wrapped).unwrap();
        assert_eq!(
            (stream_start
                + (borrowed.as_ptr() as usize - wrapped.as_ptr() as usize) as u64
                + 1
                + u64::from(borrowed[0]))
                % 8,
            0
        );

        let view = ContainerReader::read(borrowed).unwrap();
        assert_eq!(view.block_rlp, block);
        assert_eq!(&view.signers[0][..65], &[7; 65]);
        assert!(view
            .state
            .iter()
            .all(|record| (record.as_ptr() as usize).is_multiple_of(8)));
        assert!(view
            .codes
            .iter()
            .all(|record| (record.as_ptr() as usize).is_multiple_of(8)));
        assert!(view
            .headers
            .iter()
            .all(|record| (record.as_ptr() as usize).is_multiple_of(8)));
        assert_eq!(view.state, [&[1, 2, 3][..], &[][..]]);
        assert_eq!(view.codes, [&[4, 5][..]]);
        assert_eq!(view.headers, [&[6][..]]);
    }

    #[test]
    fn rejects_trailing_bytes() {
        let encoded =
            ContainerWriter::write(&[0xc0], &[], &crate::ExecutionWitness::default(), 0x1000, 0)
                .unwrap();
        let mut wrapped = postcard::to_stdvec(&encoded).unwrap();
        let start = wrapped.len() - encoded.len();
        wrapped.extend_from_slice(&[0]);
        let input = &wrapped[start..];
        assert_eq!(
            ContainerReader::read(input).err(),
            Some(ContainerError::InvalidLength)
        );
    }

    #[test]
    fn preindexed_witness_rejects_tampering() {
        use crate::zeth_trie::SparseState;
        use alloc::collections::BTreeMap;
        use alloy_consensus::Header;
        use alloy_primitives::{keccak256, Address, B256, KECCAK256_EMPTY, U256};
        use alloy_rlp::Encodable;
        use alloy_trie::{
            proof::ProofRetainer, HashBuilder, Nibbles, TrieAccount, EMPTY_ROOT_HASH,
        };
        use reth_ethereum_primitives::Block;
        use reth_primitives_traits::Account;
        use reth_trie_common::{HashedPostState, HashedStorage};
        use tries::StatelessTrie;

        fn trie_root_and_nodes(entries: &BTreeMap<B256, Vec<u8>>) -> (B256, Vec<Bytes>) {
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
                .map(|(_, b)| b)
                .collect();
            (root, nodes)
        }

        fn rlp_bytes(v: &impl Encodable) -> Vec<u8> {
            let mut out = Vec::new();
            v.encode(&mut out);
            out
        }

        fn pack_raw(
            block_rlp: &[u8],
            headers: &[Bytes],
            state: &[Bytes],
            index: Option<&TrieIndex>,
        ) -> &'static [u8] {
            let mut body = vec![0u8; HEADER_SIZE];
            let block_len = count_u32(block_rlp.len()).unwrap();
            body.extend_from_slice(&block_len.to_le_bytes());
            body.extend_from_slice(&[0; 4]);
            body.extend_from_slice(block_rlp);
            align_body(&mut body);
            for s in state {
                write_record(&mut body, s).unwrap();
            }
            for h in headers {
                write_record(&mut body, h).unwrap();
            }
            let flags = if let Some(idx) = index {
                write_trie_index(&mut body, idx).unwrap();
                FLAG_TRIE_INDEX
            } else {
                FLAGS
            };
            let total_len = count_u32(body.len()).unwrap();
            put_u32(&mut body, MAGIC_OFFSET, MAGIC);
            put_u16(&mut body, VERSION_OFFSET, VERSION);
            put_u16(&mut body, FLAGS_OFFSET, flags);
            put_u32(&mut body, TOTAL_LEN_OFFSET, total_len);
            put_u32(
                &mut body,
                STATE_COUNT_OFFSET,
                count_u32(state.len()).unwrap(),
            );
            put_u32(&mut body, CODE_COUNT_OFFSET, 0);
            put_u32(
                &mut body,
                HEADER_COUNT_OFFSET,
                count_u32(headers.len()).unwrap(),
            );
            put_u32(&mut body, SIGNER_COUNT_OFFSET, 0);
            let encoded = self_align(body, 0, 0).unwrap();
            let pad_len = encoded[0] as usize;
            let start = (8 - (1 + pad_len) % 8) % 8;
            let words = (start + encoded.len()).div_ceil(8);
            let mut aligned = vec![0u64; words];
            // SAFETY: `aligned` is 8-aligned with `words * 8` initialized bytes and no padding.
            let dst: &mut [u8] =
                unsafe { core::slice::from_raw_parts_mut(aligned.as_mut_ptr().cast(), words * 8) };
            dst[start..start + encoded.len()].copy_from_slice(&encoded);
            let leaked: &'static [u64] = alloc::boxed::Box::leak(aligned.into_boxed_slice());
            // SAFETY: `leaked` lives for `'static` and spans `words * 8` initialized bytes.
            let bytes: &'static [u8] =
                unsafe { core::slice::from_raw_parts(leaked.as_ptr().cast(), words * 8) };
            &bytes[start..start + encoded.len()]
        }

        let addr_a = Address::repeat_byte(0x11);
        let addr_b = Address::repeat_byte(0x22);
        let addr_c = Address::repeat_byte(0x33);
        let slot_1 = U256::from(1u64);
        let slot_2 = U256::from(2u64);
        let slot_3 = U256::from(3u64);
        let val_big_1 = U256::from_be_bytes([0xaa; 32]);
        let val_big_2 = U256::from_be_bytes([0xbb; 32]);
        let val_big_3 = U256::from_be_bytes([0xcc; 32]);

        let stor_a = BTreeMap::from([
            (keccak256(slot_1.to_be_bytes::<32>()), rlp_bytes(&val_big_1)),
            (keccak256(slot_2.to_be_bytes::<32>()), rlp_bytes(&val_big_2)),
            (keccak256(slot_3.to_be_bytes::<32>()), rlp_bytes(&val_big_3)),
        ]);
        let stor_b = BTreeMap::from([
            (keccak256(slot_1.to_be_bytes::<32>()), rlp_bytes(&val_big_2)),
            (keccak256(slot_2.to_be_bytes::<32>()), rlp_bytes(&val_big_3)),
        ]);
        let (root_a, nodes_a) = trie_root_and_nodes(&stor_a);
        let (root_b, nodes_b) = trie_root_and_nodes(&stor_b);

        let acct_a = TrieAccount {
            nonce: 1,
            balance: U256::from(100u64),
            storage_root: root_a,
            code_hash: KECCAK256_EMPTY,
        };
        let acct_b = TrieAccount {
            nonce: 2,
            balance: U256::from(200u64),
            storage_root: root_b,
            code_hash: KECCAK256_EMPTY,
        };
        let acct_c = TrieAccount {
            nonce: 3,
            balance: U256::from(300u64),
            storage_root: EMPTY_ROOT_HASH,
            code_hash: KECCAK256_EMPTY,
        };
        let acct_map = BTreeMap::from([
            (keccak256(addr_a), rlp_bytes(&acct_a)),
            (keccak256(addr_b), rlp_bytes(&acct_b)),
            (keccak256(addr_c), rlp_bytes(&acct_c)),
        ]);
        let (pre_state_root, mut state_nodes) = trie_root_and_nodes(&acct_map);
        state_nodes.extend(nodes_a);
        state_nodes.extend(nodes_b);

        let parent_header = Header {
            number: 10,
            state_root: pre_state_root,
            ..Default::default()
        };
        let parent_rlp = Bytes::from(rlp_bytes(&parent_header));
        let block = Block {
            header: Header {
                number: 11,
                parent_hash: keccak256(&parent_rlp),
                ..Default::default()
            },
            ..Default::default()
        };
        let block_rlp = rlp_bytes(&block);
        let witness = crate::ExecutionWitness {
            state: state_nodes,
            codes: Vec::new(),
            keys: Vec::new(),
            headers: vec![parent_rlp.clone()],
        };

        let new_slot_val = U256::from_be_bytes([0xdd; 32]);
        let mut post_stor_a = stor_a.clone();
        post_stor_a.insert(
            keccak256(slot_1.to_be_bytes::<32>()),
            rlp_bytes(&new_slot_val),
        );
        let (post_root_a, _) = trie_root_and_nodes(&post_stor_a);
        let mut post_acct_map = acct_map.clone();
        post_acct_map.insert(
            keccak256(addr_a),
            rlp_bytes(&TrieAccount {
                nonce: 2,
                balance: U256::from(150u64),
                storage_root: post_root_a,
                code_hash: KECCAK256_EMPTY,
            }),
        );
        let (expected_post_root, _) = trie_root_and_nodes(&post_acct_map);

        let eval = |input: &'static [u8]| -> Result<B256, ()> {
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                let view = ContainerReader::read(input).map_err(|_| ())?;
                let (_, _, w) = crate::from_container(view).map_err(|_| ())?;
                let (mut trie, _) = SparseState::new(&w, pre_state_root).map_err(|_| ())?;
                let a = trie.account(addr_a).map_err(|_| ())?.ok_or(())?;
                let b = trie.account(addr_b).map_err(|_| ())?.ok_or(())?;
                let c = trie.account(addr_c).map_err(|_| ())?.ok_or(())?;
                if a.nonce != 1 || b.nonce != 2 || c.nonce != 3 {
                    return Err(());
                }
                if trie.storage(addr_a, slot_1).map_err(|_| ())? != val_big_1
                    || trie.storage(addr_a, slot_2).map_err(|_| ())? != val_big_2
                    || trie.storage(addr_a, slot_3).map_err(|_| ())? != val_big_3
                    || trie.storage(addr_b, slot_1).map_err(|_| ())? != val_big_2
                    || trie.storage(addr_b, slot_2).map_err(|_| ())? != val_big_3
                {
                    return Err(());
                }
                let mut post = HashedPostState::default();
                post.accounts.insert(
                    keccak256(addr_a),
                    Some(Account {
                        nonce: 2,
                        balance: U256::from(150u64),
                        bytecode_hash: None,
                    }),
                );
                let mut hs = HashedStorage::default();
                hs.storage
                    .insert(keccak256(slot_1.to_be_bytes::<32>()), new_slot_val);
                post.storages.insert(keccak256(addr_a), hs);
                trie.calculate_state_root(post).map_err(|_| ())
            }))
            .unwrap_or(Err(()))
        };

        let encoded = ContainerWriter::write(&block_rlp, &[], &witness, 0, 0).unwrap();
        let pad_len = encoded[0] as usize;
        let flags = u16::from_le_bytes([
            encoded[1 + pad_len + FLAGS_OFFSET],
            encoded[1 + pad_len + FLAGS_OFFSET + 1],
        ]);
        assert_eq!(flags, FLAG_TRIE_INDEX);

        let parent_headers = core::slice::from_ref(&parent_rlp);

        let (ordered_state, valid_index) = build_trie_index(&block_rlp, &witness).unwrap();
        let valid_input = pack_raw(
            &block_rlp,
            parent_headers,
            &ordered_state,
            Some(&valid_index),
        );
        assert_eq!(eval(valid_input), Ok(expected_post_root));

        // 1a. Wrong child ID: swap two branch edges (passes validate_trie_index; Keccak rejects).
        let mut wrong_edge_idx = valid_index.clone();
        assert!(wrong_edge_idx.edges.len() >= 2);
        wrong_edge_idx.edges.swap(0, 1);
        assert!(validate_trie_index(
            wrong_edge_idx.account_root_slot,
            &wrong_edge_idx.node_meta,
            &wrong_edge_idx.edges,
        )
        .is_ok());
        assert!(eval(pack_raw(
            &block_rlp,
            parent_headers,
            &ordered_state,
            Some(&wrong_edge_idx),
        ))
        .is_err());

        // 1b. Wrong child ID: swap storage-root hints on two account leaves (Keccak rejects).
        let mut wrong_leaf_idx = valid_index.clone();
        let stor_leaves: Vec<usize> = wrong_leaf_idx
            .node_meta
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| {
                ((m >> META_KIND_SHIFT) == META_KIND_LEAF && (m & 0xffff_ffff) != 0).then_some(i)
            })
            .collect();
        assert!(stor_leaves.len() >= 2);
        wrong_leaf_idx
            .node_meta
            .swap(stor_leaves[0], stor_leaves[1]);
        assert!(eval(pack_raw(
            &block_rlp,
            parent_headers,
            &ordered_state,
            Some(&wrong_leaf_idx),
        ))
        .is_err());

        // 1c. Wrong child ID: out-of-bounds slot in edges (rejected at container parse).
        let mut oob_idx = valid_index.clone();
        oob_idx.edges[0] = ordered_state.len() as u32 + 1;
        assert_eq!(
            ContainerReader::read(pack_raw(
                &block_rlp,
                parent_headers,
                &ordered_state,
                Some(&oob_idx),
            ))
            .err(),
            Some(ContainerError::InvalidCount)
        );

        // 2a. Node swapped for another valid node (non-root swap; Keccak rejects).
        let mut swapped_state = ordered_state.clone();
        swapped_state.swap(1, 2);
        assert!(eval(pack_raw(
            &block_rlp,
            parent_headers,
            &swapped_state,
            Some(&valid_index),
        ))
        .is_err());

        // 2b. Node swapped for another valid node (root swapped with child; reveal rejects).
        let mut swapped_root = ordered_state.clone();
        swapped_root.swap(0, 1);
        assert!(eval(pack_raw(
            &block_rlp,
            parent_headers,
            &swapped_root,
            Some(&valid_index),
        ))
        .is_err());

        // 3. Missing node on a touched path: drop a touched leaf (no outgoing edges) and rewrite
        //    TrieIndex so structural validation passes, then traversal rejects the missing node.
        let drop_slot = ordered_state.len() - 1;
        let mut missing_state = ordered_state.clone();
        missing_state.remove(drop_slot);
        let drop_1 = (drop_slot + 1) as u32;
        let mut new_meta = Vec::with_capacity(missing_state.len());
        let mut new_edges = Vec::new();
        for &meta in &valid_index.node_meta[..drop_slot] {
            match meta >> META_KIND_SHIFT {
                META_KIND_BRANCH => {
                    let mask = (meta & 0xffff) as u16;
                    let off = ((meta >> 16) & 0xffff_ffff) as usize;
                    let new_off = new_edges.len() as u64;
                    let mut new_mask = 0u16;
                    let mut r = 0usize;
                    for nib in 0..16 {
                        if mask & (1u16 << nib) != 0 {
                            let child = valid_index.edges[off + r];
                            r += 1;
                            if child != drop_1 {
                                new_mask |= 1u16 << nib;
                                new_edges.push(if child > drop_1 { child - 1 } else { child });
                            }
                        }
                    }
                    new_meta.push(
                        (META_KIND_BRANCH << META_KIND_SHIFT)
                            | (new_off << 16)
                            | u64::from(new_mask),
                    );
                }
                kind => {
                    let child = (meta & 0xffff_ffff) as u32;
                    let new_child = match child.cmp(&drop_1) {
                        core::cmp::Ordering::Equal => 0,
                        core::cmp::Ordering::Greater => child - 1,
                        core::cmp::Ordering::Less => child,
                    };
                    new_meta.push((kind << META_KIND_SHIFT) | u64::from(new_child));
                }
            }
        }
        let missing_idx = TrieIndex {
            account_root_slot: 1,
            node_meta: new_meta,
            edges: new_edges,
        };
        assert!(validate_trie_index(
            missing_idx.account_root_slot,
            &missing_idx.node_meta,
            &missing_idx.edges,
        )
        .is_ok());
        assert!(eval(pack_raw(
            &block_rlp,
            parent_headers,
            &missing_state,
            Some(&missing_idx),
        ))
        .is_err());

        // 4a. Extra node: appended to state without updating TrieIndex.
        let mut extra_state = ordered_state.clone();
        extra_state.push(ordered_state[1].clone());
        assert_eq!(
            ContainerReader::read(pack_raw(
                &block_rlp,
                parent_headers,
                &extra_state,
                Some(&valid_index),
            ))
            .err(),
            Some(ContainerError::InvalidCount)
        );

        // 4b. Extra node: appended with an unreferenced node_meta entry.
        let mut unref_idx = valid_index.clone();
        unref_idx.node_meta.push(META_KIND_LEAF << META_KIND_SHIFT);
        assert_eq!(
            ContainerReader::read(pack_raw(
                &block_rlp,
                parent_headers,
                &extra_state,
                Some(&unref_idx),
            ))
            .err(),
            Some(ContainerError::InvalidCount)
        );

        // 4c. Extra nodes: disconnected 2-node cycle unreachable from slot 0.
        let mut cycle_state = ordered_state.clone();
        let n = cycle_state.len() as u64;
        cycle_state.push(ordered_state[1].clone());
        cycle_state.push(ordered_state[2].clone());
        let mut cycle_idx = valid_index.clone();
        cycle_idx
            .node_meta
            .push((META_KIND_EXT << META_KIND_SHIFT) | (n + 2));
        cycle_idx
            .node_meta
            .push((META_KIND_EXT << META_KIND_SHIFT) | (n + 1));
        assert_eq!(
            ContainerReader::read(pack_raw(
                &block_rlp,
                parent_headers,
                &cycle_state,
                Some(&cycle_idx),
            ))
            .err(),
            Some(ContainerError::InvalidCount)
        );
    }
}
