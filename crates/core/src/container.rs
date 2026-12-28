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

pub use crate::recover::hints as secp_hints;

pub const MAGIC: u32 = u32::from_le_bytes(*b"JEF1");
pub const VERSION: u16 = 1;
pub const FLAGS: u16 = 0;
pub const FLAG_TRIE_INDEX: u16 = 1 << 0;
/// Bit 8 signals a trailing 8-aligned KZG pairing residue witness section
/// (`u64 count`, then per-call `u64 available` and optional `72 × u64` LE root).
pub const FLAG_KZG_WITNESSES: u16 = 1 << 8;
/// Bit 9 signals a trailing 8-aligned secp256k1 hint section immediately after
/// `FLAG_KZG_WITNESSES`: `u64 tx_count`, `tx_count × [u64; 4]` LE `R.y`,
/// `u64 ecrecover_count`, then `ecrecover_count` tagged records (`u64 tag`:
/// `0 = NonResidue([u64; 4])`, `1 = Infinity([u64; 4])`, `2 = Valid([u64; 4] × 3)`).
pub const FLAG_SECP_HINTS: u16 = 1 << 9;
/// Bit 10 signals a trailing 8-aligned EVM division-family hint section
/// immediately after `FLAG_SECP_HINTS`: `u64 logical_word_count`, `u32 pool_len`,
/// `u32 seg_count`, `pool_len × u64` LE pool words, then `seg_count` segment
/// triples `(u64 start, u64 len, u64 reps)` covering every pool word (one
/// literal segment `(0, len, 1)` for incompressible streams).
pub const FLAG_DIV_HINTS: u16 = 1 << 10;
/// Bit 11 signals a trailing 8-aligned BLS12-381 hint section immediately after
/// `FLAG_DIV_HINTS`, using the same segmented word-stream format.
pub const FLAG_BLS_HINTS: u16 = 1 << 11;
const KNOWN_FLAGS: u16 =
    FLAG_TRIE_INDEX | FLAG_KZG_WITNESSES | FLAG_SECP_HINTS | FLAG_DIV_HINTS | FLAG_BLS_HINTS;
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
pub(crate) const META_KIND_SHIFT: u32 = 62;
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

/// Samples `len` and the first, middle, and last `witness.state` slice
/// addresses and lengths to match a stashed [`TrieIndex`] to the view decoded
/// by [`ContainerReader::read`]. Soundness never depends on this fingerprint:
/// every visited slot is verified against its parent digest with Keccak-256,
/// and a mismatch falls back to legacy lookup.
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

pub(crate) fn take_trie_index(state: &[Bytes]) -> Option<TrieIndex> {
    crate::zeth_trie::take_trie_index(StateFingerprint::of_bytes(state))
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
    InvalidTrieIndex,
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
            Self::InvalidTrieIndex => "invalid JEF trie index",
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
        let trie_index = if flags & FLAG_TRIE_INDEX != 0 {
            Some(reader.read_trie_index(state_count)?)
        } else {
            None
        };
        let kzg_witnesses = if flags & FLAG_KZG_WITNESSES != 0 {
            reader.read_kzg_witnesses()?
        } else {
            crate::advice::kzg_witnesses::WitnessSection::default()
        };
        let secp_hints = if flags & FLAG_SECP_HINTS != 0 {
            reader.read_secp_hints(signer_count)?
        } else {
            crate::recover::hints::SecpHints::default()
        };
        let div_hints = if flags & FLAG_DIV_HINTS != 0 {
            reader.read_hint_section()?
        } else {
            crate::advice::div_hints::HintSection::default()
        };
        let bls_hints = if flags & FLAG_BLS_HINTS != 0 {
            reader.read_hint_section()?
        } else {
            crate::advice::div_hints::HintSection::default()
        };
        if reader.cursor != bytes.len() {
            return Err(ContainerError::InvalidLength);
        }
        let fp = StateFingerprint::of_slices(&state);
        if let Some(index) = trie_index {
            crate::zeth_trie::stash_trie_index(fp, index);
        } else {
            crate::zeth_trie::clear_trie_index(fp);
        }
        crate::advice::kzg_witnesses::load_section(kzg_witnesses);
        crate::recover::hints::load_section(secp_hints);
        crate::advice::div_hints::load_section(div_hints);
        crate::advice::bls_hints::load_section(bls_hints);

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

    fn read_records(&mut self, count: usize) -> Result<Vec<&'a [u8]>, ContainerError> {
        let total_len = self.bytes.len();
        let mut cursor = self.cursor;
        if count > (total_len - cursor) / 8 {
            return Err(ContainerError::InvalidCount);
        }
        if !(self.bytes.as_ptr() as usize + cursor).is_multiple_of(8) {
            return Err(ContainerError::Misaligned);
        }
        let header_start = self.header_start;
        let mut records = Vec::with_capacity(count);
        for _ in 0..count {
            let data_start = cursor.checked_add(8).ok_or(ContainerError::InvalidLength)?;
            if data_start > total_len {
                return Err(ContainerError::Truncated);
            }
            let len = u32::from_le_bytes([
                self.bytes[cursor],
                self.bytes[cursor + 1],
                self.bytes[cursor + 2],
                self.bytes[cursor + 3],
            ]) as usize;
            let data_end = data_start
                .checked_add(len)
                .ok_or(ContainerError::InvalidLength)?;
            let record = self
                .bytes
                .get(data_start..data_end)
                .ok_or(ContainerError::Truncated)?;
            records.push(record);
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

        let node_meta = read_u64_vec(meta_raw);
        let edges = read_u32_vec(edge_raw);
        validate_trie_index(account_root_slot, &node_meta, &edges)?;

        Ok(TrieIndex {
            account_root_slot,
            node_meta,
            edges,
        })
    }

    fn read_kzg_witnesses(
        &mut self,
    ) -> Result<crate::advice::kzg_witnesses::WitnessSection, ContainerError> {
        let count = usize::try_from(self.read_u64()?).map_err(|_| ContainerError::InvalidCount)?;
        let remaining = self.bytes.len() - self.cursor;
        if count > remaining / 8 {
            return Err(ContainerError::InvalidCount);
        }
        let mut available = Vec::new();
        let mut roots = Vec::new();
        for _ in 0..count {
            match self.read_u64()? {
                0 => available.push(0),
                1 => {
                    available.push(1);
                    let mut limbs = [[0u64; 6]; 12];
                    for coord in &mut limbs {
                        for word in coord {
                            *word = self.read_u64()?;
                        }
                    }
                    roots.push(limbs);
                }
                _ => return Err(ContainerError::InvalidFlags),
            }
        }
        Ok(crate::advice::kzg_witnesses::WitnessSection { available, roots })
    }

    fn read_u256_limbs(&mut self) -> Result<[u64; 4], ContainerError> {
        Ok([
            self.read_u64()?,
            self.read_u64()?,
            self.read_u64()?,
            self.read_u64()?,
        ])
    }

    fn read_secp_hints(
        &mut self,
        signer_count: usize,
    ) -> Result<crate::recover::hints::SecpHints, ContainerError> {
        use crate::recover::hints::{
            EcrecoverHint, SecpHints, TAG_INFINITY, TAG_NON_RESIDUE, TAG_VALID,
        };

        if !(self.bytes.as_ptr() as usize + self.cursor).is_multiple_of(8) {
            return Err(ContainerError::Misaligned);
        }
        let tx_count =
            usize::try_from(self.read_u64()?).map_err(|_| ContainerError::InvalidCount)?;
        if tx_count != signer_count {
            return Err(ContainerError::InvalidCount);
        }
        let tx_bytes = tx_count
            .checked_mul(32)
            .ok_or(ContainerError::InvalidLength)?;
        if tx_bytes > self.bytes.len() - self.cursor {
            return Err(ContainerError::Truncated);
        }
        let mut tx_r_y = Vec::with_capacity(tx_count);
        for _ in 0..tx_count {
            tx_r_y.push(self.read_u256_limbs()?);
        }

        let ec_count =
            usize::try_from(self.read_u64()?).map_err(|_| ContainerError::InvalidCount)?;
        let min_ec_bytes = ec_count
            .checked_mul(40)
            .ok_or(ContainerError::InvalidCount)?;
        if min_ec_bytes > self.bytes.len() - self.cursor {
            return Err(ContainerError::Truncated);
        }
        let mut ecrecover = Vec::with_capacity(ec_count);
        for _ in 0..ec_count {
            let hint = match self.read_u64()? {
                TAG_NON_RESIDUE => EcrecoverHint::NonResidue(self.read_u256_limbs()?),
                TAG_INFINITY => EcrecoverHint::Infinity(self.read_u256_limbs()?),
                TAG_VALID => EcrecoverHint::Valid {
                    r_y: self.read_u256_limbs()?,
                    q_x: self.read_u256_limbs()?,
                    q_y: self.read_u256_limbs()?,
                },
                _ => return Err(ContainerError::InvalidFlags),
            };
            ecrecover.push(hint);
        }

        Ok(SecpHints { tx_r_y, ecrecover })
    }

    fn read_hint_section(
        &mut self,
    ) -> Result<crate::advice::div_hints::HintSection, ContainerError> {
        use crate::advice::div_hints::{HintSection, HintSegment};

        if !(self.bytes.as_ptr() as usize + self.cursor).is_multiple_of(8) {
            return Err(ContainerError::Misaligned);
        }
        let logical_word_count = self.read_u64()?;
        let pool_len = self.read_u32()? as usize;
        let seg_count = self.read_u32()? as usize;
        if logical_word_count == 0 || pool_len == 0 || seg_count == 0 {
            return Err(ContainerError::InvalidCount);
        }
        let pool_bytes = pool_len
            .checked_mul(8)
            .ok_or(ContainerError::InvalidLength)?;
        let pool_raw = self.take(pool_bytes)?;
        let seg_bytes = seg_count
            .checked_mul(24)
            .ok_or(ContainerError::InvalidCount)?;
        if seg_bytes > self.bytes.len() - self.cursor {
            return Err(ContainerError::Truncated);
        }
        let mut segments = Vec::with_capacity(seg_count);
        let mut logical_total = 0u64;
        let mut covered = 0usize;
        let mut ordered_cover = true;
        for _ in 0..seg_count {
            let start =
                usize::try_from(self.read_u64()?).map_err(|_| ContainerError::InvalidCount)?;
            let len =
                usize::try_from(self.read_u64()?).map_err(|_| ContainerError::InvalidCount)?;
            let reps =
                usize::try_from(self.read_u64()?).map_err(|_| ContainerError::InvalidCount)?;
            if len == 0 || reps == 0 {
                return Err(ContainerError::InvalidCount);
            }
            let end = start.checked_add(len).ok_or(ContainerError::InvalidCount)?;
            if end > pool_len {
                return Err(ContainerError::InvalidCount);
            }
            let seg_words = (len as u64)
                .checked_mul(reps as u64)
                .ok_or(ContainerError::InvalidCount)?;
            logical_total = logical_total
                .checked_add(seg_words)
                .ok_or(ContainerError::InvalidCount)?;
            if ordered_cover {
                if start <= covered {
                    covered = covered.max(end);
                } else {
                    ordered_cover = false;
                }
            }
            segments.push(HintSegment { start, len, reps });
        }
        if logical_total != logical_word_count {
            return Err(ContainerError::InvalidCount);
        }
        if !ordered_cover || covered != pool_len {
            let mut spans: Vec<(usize, usize)> = segments
                .iter()
                .map(|seg| (seg.start, seg.start + seg.len))
                .collect();
            spans.sort_unstable();
            let mut reach = 0usize;
            for (s, e) in spans {
                if s > reach {
                    return Err(ContainerError::InvalidCount);
                }
                reach = reach.max(e);
            }
            if reach != pool_len {
                return Err(ContainerError::InvalidCount);
            }
        }
        Ok(HintSection {
            pool: read_u64_vec(pool_raw),
            segments,
        })
    }
}

fn read_u64_vec(raw: &[u8]) -> Vec<u64> {
    debug_assert!(raw.len().is_multiple_of(8));
    #[cfg(target_endian = "little")]
    {
        let count = raw.len() / 8;
        let mut out = Vec::<u64>::with_capacity(count);
        // SAFETY: `out` has capacity for `count` `u64`s (`raw.len()` bytes),
        // `raw` is a disjoint readable slice of that length, and little-endian
        // layout matches native `u64` representation.
        unsafe {
            core::ptr::copy_nonoverlapping(raw.as_ptr(), out.as_mut_ptr().cast::<u8>(), raw.len());
            out.set_len(count);
        }
        out
    }
    #[cfg(not(target_endian = "little"))]
    {
        let (chunks, rem) = raw.as_chunks::<8>();
        debug_assert!(rem.is_empty());
        chunks.iter().map(|&c| u64::from_le_bytes(c)).collect()
    }
}

fn read_u32_vec(raw: &[u8]) -> Vec<u32> {
    let (chunks, rem) = raw.as_chunks::<4>();
    debug_assert!(rem.is_empty());
    chunks.iter().map(|&c| u32::from_le_bytes(c)).collect()
}

#[cold]
#[inline(never)]
fn mark_referenced(referenced: &mut Option<Vec<u64>>, n: usize, idx: usize) {
    let bits = referenced.get_or_insert_with(|| vec![0u64; n.div_ceil(64)]);
    bits[idx >> 6] |= 1u64 << (idx & 63);
}

#[cold]
#[inline(never)]
fn check_referenced_bit(referenced: &Option<Vec<u64>>, slot: usize) -> bool {
    referenced
        .as_deref()
        .is_some_and(|bits| (bits[slot >> 6] & (1u64 << (slot & 63))) != 0)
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

    let n_u64 = u64::from(n_u32);
    // Invariant: every slot `< frontier` is already proven reachable from a
    // strictly earlier slot (or is root slot 0); `referenced` lazily records
    // forward edges past `frontier` so BFS-ordered containers allocate nothing.
    let mut frontier = 1u64;
    let mut referenced: Option<Vec<u64>> = None;
    let mut edges_rem = edges;
    let mut edge_cursor = 0u64;

    for (slot_usize, &meta) in node_meta.iter().enumerate() {
        let slot = slot_usize as u64;
        if slot == frontier {
            if !check_referenced_bit(&referenced, slot_usize) {
                return Err(ContainerError::InvalidCount);
            }
            frontier = slot + 1;
        }
        match meta >> META_KIND_SHIFT {
            META_KIND_LEAF | META_KIND_EXT => {
                if ((meta >> 32) & 0x3fff_ffff) != 0 {
                    return Err(ContainerError::InvalidCount);
                }
                let child = meta & 0xffff_ffff;
                if child != 0 {
                    let idx = child - 1;
                    if idx >= n_u64 {
                        return Err(ContainerError::InvalidCount);
                    }
                    if idx == frontier {
                        frontier += 1;
                    } else if idx > frontier {
                        mark_referenced(&mut referenced, n, idx as usize);
                    }
                }
            }
            META_KIND_BRANCH => {
                if ((meta >> 48) & 0x3fff) != 0 {
                    return Err(ContainerError::InvalidCount);
                }
                let mask = meta as u16;
                let offset = (meta >> 16) & 0xffff_ffff;
                if offset != edge_cursor {
                    return Err(ContainerError::InvalidCount);
                }
                if mask != 0 {
                    if (mask & mask.wrapping_sub(1)) == 0 {
                        let Some((&child, rest)) = edges_rem.split_first() else {
                            return Err(ContainerError::InvalidCount);
                        };
                        edges_rem = rest;
                        edge_cursor += 1;
                        let idx = u64::from(child).wrapping_sub(1);
                        if idx >= n_u64 {
                            return Err(ContainerError::InvalidCount);
                        }
                        if idx == frontier {
                            frontier += 1;
                        } else if idx > frontier {
                            mark_referenced(&mut referenced, n, idx as usize);
                        }
                    } else {
                        let count = popcnt16(mask);
                        let Some((slice, rest)) = edges_rem.split_at_checked(count) else {
                            return Err(ContainerError::InvalidCount);
                        };
                        edges_rem = rest;
                        edge_cursor += count as u64;
                        for &child in slice {
                            let idx = u64::from(child).wrapping_sub(1);
                            if idx >= n_u64 {
                                return Err(ContainerError::InvalidCount);
                            }
                            if idx == frontier {
                                frontier += 1;
                            } else if idx > frontier {
                                mark_referenced(&mut referenced, n, idx as usize);
                            }
                        }
                    }
                }
            }
            _ => return Err(ContainerError::InvalidCount),
        }
    }

    if !edges_rem.is_empty() {
        return Err(ContainerError::InvalidCount);
    }
    Ok(())
}

/// Optional hint sections appended after the JEF trie index.
#[cfg(feature = "std")]
#[derive(Clone, Copy, Debug, Default)]
pub struct BlockHints<'a> {
    pub kzg_witnesses: &'a [crate::advice::KzgWitness],
    pub secp_hints: Option<&'a crate::recover::hints::SecpHints>,
    pub div_hints: &'a [u64],
    pub bls_hints: &'a [u64],
}

#[cfg(feature = "std")]
pub(crate) struct ContainerSections<'a> {
    pub(crate) block_rlp: &'a [u8],
    pub(crate) signers: &'a [crate::UncompressedPublicKey],
    pub(crate) state: &'a [Bytes],
    pub(crate) codes: &'a [Bytes],
    pub(crate) headers: &'a [Bytes],
    pub(crate) trie_index: Option<&'a TrieIndex>,
    pub(crate) kzg_witnesses: &'a [crate::advice::KzgWitness],
    pub(crate) secp_hints: Option<&'a crate::recover::hints::SecpHints>,
    pub(crate) div_hints: &'a [u64],
    pub(crate) bls_hints: &'a [u64],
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
        Self::write_with_hints(
            block_rlp,
            signers,
            witness,
            stream_start,
            library_id_lo,
            BlockHints::default(),
        )
    }

    pub fn write_with_kzg_witnesses(
        block_rlp: &[u8],
        signers: &[crate::UncompressedPublicKey],
        witness: &crate::ExecutionWitness,
        stream_start: u64,
        library_id_lo: u64,
        kzg_witnesses: &[crate::advice::KzgWitness],
    ) -> Result<Vec<u8>, ContainerError> {
        Self::write_with_hints(
            block_rlp,
            signers,
            witness,
            stream_start,
            library_id_lo,
            BlockHints {
                kzg_witnesses,
                secp_hints: None,
                div_hints: &[],
                bls_hints: &[],
            },
        )
    }

    pub fn write_with_hints(
        block_rlp: &[u8],
        signers: &[crate::UncompressedPublicKey],
        witness: &crate::ExecutionWitness,
        stream_start: u64,
        library_id_lo: u64,
        hints: BlockHints<'_>,
    ) -> Result<Vec<u8>, ContainerError> {
        let (reordered_state, index) = build_trie_index(block_rlp, witness)?;
        write_container_body(
            ContainerSections {
                block_rlp,
                signers,
                state: &reordered_state,
                codes: &witness.codes,
                headers: &witness.headers,
                trie_index: Some(&index),
                kzg_witnesses: hints.kzg_witnesses,
                secp_hints: hints.secp_hints,
                div_hints: hints.div_hints,
                bls_hints: hints.bls_hints,
            },
            stream_start,
            library_id_lo,
        )
    }
}

#[cfg(feature = "std")]
pub(crate) fn write_container_body(
    sections: ContainerSections<'_>,
    stream_start: u64,
    library_id_lo: u64,
) -> Result<Vec<u8>, ContainerError> {
    let state_count = count_u32(sections.state.len())?;
    let code_count = count_u32(sections.codes.len())?;
    let header_count = count_u32(sections.headers.len())?;
    let signer_count = count_u32(sections.signers.len())?;
    let mut flags = FLAGS;
    if sections.trie_index.is_some() {
        flags |= FLAG_TRIE_INDEX;
    }

    let mut body = vec![0; HEADER_SIZE];
    body.extend_from_slice(
        &u64::try_from(sections.block_rlp.len())
            .map_err(|_| ContainerError::TooLarge)?
            .to_le_bytes(),
    );
    body.extend_from_slice(sections.block_rlp);
    align_body(&mut body);

    for signer in sections.signers {
        body.extend_from_slice(&signer.0);
        body.resize(body.len() + SIGNER_SIZE - signer.0.len(), 0);
    }
    for record in sections.state {
        write_record(&mut body, record)?;
    }
    for record in sections.codes {
        write_record(&mut body, record)?;
    }
    for record in sections.headers {
        write_record(&mut body, record)?;
    }
    if let Some(index) = sections.trie_index {
        write_trie_index(&mut body, index)?;
    }
    if !sections.kzg_witnesses.is_empty() {
        flags |= FLAG_KZG_WITNESSES;
        body.extend_from_slice(
            &u64::try_from(sections.kzg_witnesses.len())
                .map_err(|_| ContainerError::TooLarge)?
                .to_le_bytes(),
        );
        for item in sections.kzg_witnesses {
            if item.available > 1 {
                return Err(ContainerError::InvalidFlags);
            }
            body.extend_from_slice(&item.available.to_le_bytes());
            if item.available == 1 {
                for coord in &item.limbs {
                    for word in coord {
                        body.extend_from_slice(&word.to_le_bytes());
                    }
                }
            }
        }
    }
    if let Some(hints) = sections.secp_hints {
        if hints.tx_r_y.len() != sections.signers.len() {
            return Err(ContainerError::InvalidCount);
        }
        if !hints.is_empty() {
            flags |= FLAG_SECP_HINTS;
            align_body(&mut body);
            write_secp_hints(&mut body, hints)?;
        }
    }
    if !sections.div_hints.is_empty() {
        flags |= FLAG_DIV_HINTS;
        align_body(&mut body);
        write_hint_section(&mut body, sections.div_hints)?;
    }
    if !sections.bls_hints.is_empty() {
        flags |= FLAG_BLS_HINTS;
        align_body(&mut body);
        write_hint_section(&mut body, sections.bls_hints)?;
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
fn write_u256_limbs(body: &mut Vec<u8>, limbs: &[u64; 4]) {
    for &word in limbs {
        body.extend_from_slice(&word.to_le_bytes());
    }
}

#[cfg(feature = "std")]
fn write_secp_hints(
    body: &mut Vec<u8>,
    hints: &crate::recover::hints::SecpHints,
) -> Result<(), ContainerError> {
    use crate::recover::hints::{EcrecoverHint, TAG_INFINITY, TAG_NON_RESIDUE, TAG_VALID};

    body.extend_from_slice(
        &u64::try_from(hints.tx_r_y.len())
            .map_err(|_| ContainerError::TooLarge)?
            .to_le_bytes(),
    );
    for r_y in &hints.tx_r_y {
        write_u256_limbs(body, r_y);
    }
    body.extend_from_slice(
        &u64::try_from(hints.ecrecover.len())
            .map_err(|_| ContainerError::TooLarge)?
            .to_le_bytes(),
    );
    for hint in &hints.ecrecover {
        match hint {
            EcrecoverHint::NonResidue(root_y) => {
                body.extend_from_slice(&TAG_NON_RESIDUE.to_le_bytes());
                write_u256_limbs(body, root_y);
            }
            EcrecoverHint::Infinity(r_y) => {
                body.extend_from_slice(&TAG_INFINITY.to_le_bytes());
                write_u256_limbs(body, r_y);
            }
            EcrecoverHint::Valid { r_y, q_x, q_y } => {
                body.extend_from_slice(&TAG_VALID.to_le_bytes());
                write_u256_limbs(body, r_y);
                write_u256_limbs(body, q_x);
                write_u256_limbs(body, q_y);
            }
        }
    }
    Ok(())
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

#[cfg(feature = "std")]
fn write_hint_section(body: &mut Vec<u8>, words: &[u64]) -> Result<(), ContainerError> {
    use crate::advice::div_hints::encode_segments;

    debug_assert!(body.len().is_multiple_of(8));
    let section = encode_segments(words);
    let logical_word_count = u64::try_from(words.len()).map_err(|_| ContainerError::TooLarge)?;
    let pool_len = count_u32(section.pool.len())?;
    let seg_count = count_u32(section.segments.len())?;
    body.extend_from_slice(&logical_word_count.to_le_bytes());
    body.extend_from_slice(&pool_len.to_le_bytes());
    body.extend_from_slice(&seg_count.to_le_bytes());
    for &word in &section.pool {
        body.extend_from_slice(&word.to_le_bytes());
    }
    for seg in &section.segments {
        body.extend_from_slice(&(seg.start as u64).to_le_bytes());
        body.extend_from_slice(&(seg.len as u64).to_le_bytes());
        body.extend_from_slice(&(seg.reps as u64).to_le_bytes());
    }
    Ok(())
}

/// Build a BFS-ordered flat witness and child-slot index rooted at the parent
/// header's `state_root` and every reachable account's `storage_root`.
///
/// An empty witness produces an explicit empty index (`account_root_slot = 0`).
/// Malformed block RLP, missing parent headers or root nodes, or malformed
/// reachable RLP nodes fail packing rather than falling back to legacy framing.
#[cfg(feature = "std")]
pub(crate) fn build_trie_index(
    block_rlp: &[u8],
    witness: &crate::ExecutionWitness,
) -> Result<(Vec<Bytes>, TrieIndex), ContainerError> {
    use crate::walk::{parse_entry_for_index, IndexedEntry};
    use alloc::collections::VecDeque;
    use alloy_consensus::Header;
    use alloy_primitives::{keccak256, map::B256Map, B256};
    use alloy_trie::{TrieAccount, EMPTY_ROOT_HASH};
    use reth_ethereum_primitives::Block;

    if witness.state.is_empty() {
        return Ok((
            Vec::new(),
            TrieIndex {
                account_root_slot: 0,
                node_meta: Vec::new(),
                edges: Vec::new(),
            },
        ));
    }
    let block: Block =
        alloy_rlp::decode_exact(block_rlp).map_err(|_| ContainerError::InvalidBlockRlp)?;
    let mut parent_state_root = None;
    for raw_header in &witness.headers {
        if keccak256(raw_header) == block.header.parent_hash {
            let header: Header = alloy_rlp::decode_exact(raw_header)
                .map_err(|_| ContainerError::InvalidTrieIndex)?;
            if header.number + 1 == block.header.number {
                parent_state_root = Some(header.state_root);
                break;
            }
        }
    }
    let parent_state_root = parent_state_root.ok_or(ContainerError::InvalidTrieIndex)?;
    if parent_state_root == EMPTY_ROOT_HASH {
        return Ok((
            Vec::new(),
            TrieIndex {
                account_root_slot: 0,
                node_meta: Vec::new(),
                edges: Vec::new(),
            },
        ));
    }

    let mut digest_to_raw: B256Map<usize> =
        B256Map::with_capacity_and_hasher(witness.state.len(), Default::default());
    for (idx, raw) in witness.state.iter().enumerate() {
        digest_to_raw.insert(keccak256(raw), idx);
    }
    let &root_raw = digest_to_raw
        .get(&parent_state_root)
        .ok_or(ContainerError::InvalidTrieIndex)?;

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
     -> Result<Option<u32>, ContainerError> {
        let Some(&raw_idx) = digest_to_raw.get(&digest) else {
            return Ok(None);
        };
        if let Some(&existing) = digest_to_slot.get(&digest) {
            return Ok(Some(existing));
        }
        let slot = count_u32(reordered.len())?;
        reordered.push(witness.state[raw_idx].clone());
        digest_to_slot.insert(digest, slot);
        queue.push_back((slot as usize, is_account));
        Ok(Some(slot))
    };

    while let Some((slot, is_account)) = queue.pop_front() {
        debug_assert_eq!(slot, node_meta.len());
        let entry = reordered[slot].clone();
        match parse_entry_for_index(&entry).map_err(|_| ContainerError::InvalidTrieIndex)? {
            IndexedEntry::Branch { child_digests } => {
                let edge_offset = count_u32(edges.len())?;
                let mut mask = 0u16;
                for (nib, child_digest) in child_digests.iter().copied().enumerate() {
                    if let Some(digest) = child_digest {
                        if let Some(child_slot) = alloc_slot(
                            digest,
                            is_account,
                            &mut reordered,
                            &mut digest_to_slot,
                            &mut queue,
                        )? {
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
                    )?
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
                        )?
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
    validate_trie_index(index.account_root_slot, &index.node_meta, &index.edges)?;
    Ok((reordered, index))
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

#[cfg(test)]
#[cfg(feature = "std")]
mod tests {
    extern crate std;
    use super::*;
    use crate::zeth_trie::SparseState;
    use alloc::collections::BTreeMap;
    use alloc::vec;
    use alloy_consensus::Header;
    use alloy_primitives::{keccak256, Address, Bytes, B256, KECCAK256_EMPTY, U256};
    use alloy_rlp::Encodable;
    use alloy_trie::{proof::ProofRetainer, HashBuilder, Nibbles, TrieAccount, EMPTY_ROOT_HASH};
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

    fn pack_static(sections: ContainerSections<'_>) -> &'static [u8] {
        let encoded = write_container_body(sections, 0x1000, 0).unwrap();
        let wrapped = postcard::to_stdvec(&encoded).unwrap();
        let leaked: &'static [u8] = alloc::boxed::Box::leak(wrapped.into_boxed_slice());
        postcard::from_bytes(leaked).unwrap()
    }

    fn test_block_and_parent(pre_state_root: B256) -> (Vec<u8>, Bytes) {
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
        (rlp_bytes(&block), parent_rlp)
    }

    #[test]
    fn round_trip_and_alignment() {
        let block = [0xc0];
        let signers = [crate::UncompressedPublicKey([7; 65])];
        let state = vec![Bytes::from_static(&[1, 2, 3]), Bytes::new()];
        let codes = vec![Bytes::from_static(&[4, 5])];
        let headers = vec![Bytes::from_static(&[6])];
        let stream_start = 0x1000;

        let encoded = write_container_body(
            ContainerSections {
                block_rlp: &block,
                signers: &signers,
                state: &state,
                codes: &codes,
                headers: &headers,
                trie_index: None,
                kzg_witnesses: &[],
                secp_hints: None,
                div_hints: &[],
                bls_hints: &[],
            },
            stream_start,
            0,
        )
        .unwrap();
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

        let empty_witness = crate::ExecutionWitness {
            codes: codes.clone(),
            headers: headers.clone(),
            ..Default::default()
        };
        let indexed =
            ContainerWriter::write(&block, &signers, &empty_witness, stream_start, 0).unwrap();
        let pad = indexed[0] as usize;
        let flags = u16::from_le_bytes([
            indexed[1 + pad + FLAGS_OFFSET],
            indexed[1 + pad + FLAGS_OFFSET + 1],
        ]);
        assert_eq!(flags, FLAG_TRIE_INDEX);
        let wrapped_idx = postcard::to_stdvec(&indexed).unwrap();
        let borrowed_idx: &[u8] = postcard::from_bytes(&wrapped_idx).unwrap();
        let idx_view = ContainerReader::read(borrowed_idx).unwrap();
        assert!(idx_view.state.is_empty());
        assert_eq!(idx_view.codes, [&[4, 5][..]]);
        assert_eq!(idx_view.headers, [&[6][..]]);
    }

    #[test]
    fn writer_rejects_malformed_witness_instead_of_legacy_fallback() {
        let bad_block_witness = crate::ExecutionWitness {
            state: vec![Bytes::from_static(&[1, 2, 3])],
            ..Default::default()
        };
        assert_eq!(
            ContainerWriter::write(&[0xc0], &[], &bad_block_witness, 0x1000, 0).err(),
            Some(ContainerError::InvalidBlockRlp)
        );

        let malformed_node = Bytes::from_static(&[0xc1]);
        let pre_state_root = keccak256(&malformed_node);
        let (block_rlp, parent_rlp) = test_block_and_parent(pre_state_root);
        let malformed_witness = crate::ExecutionWitness {
            state: vec![malformed_node],
            headers: vec![parent_rlp],
            ..Default::default()
        };
        assert_eq!(
            ContainerWriter::write(&block_rlp, &[], &malformed_witness, 0x1000, 0).err(),
            Some(ContainerError::InvalidTrieIndex)
        );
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
    fn empty_state_indexed_container_supports_noop_and_rejects_access() {
        let pre_state_root = B256::repeat_byte(0x77);
        let (block_rlp, parent_rlp) = test_block_and_parent(pre_state_root);
        let witness = crate::ExecutionWitness {
            headers: vec![parent_rlp],
            ..Default::default()
        };
        let encoded = ContainerWriter::write(&block_rlp, &[], &witness, 0x1000, 0).unwrap();
        let wrapped = postcard::to_stdvec(&encoded).unwrap();
        let leaked: &'static [u8] = alloc::boxed::Box::leak(wrapped.into_boxed_slice());
        let borrowed: &'static [u8] = postcard::from_bytes(leaked).unwrap();

        let view = ContainerReader::read(borrowed).unwrap();
        let (_, _, decoded_witness) = crate::from_container(view).unwrap();
        let (mut trie, _) = SparseState::new(&decoded_witness, pre_state_root).unwrap();
        assert_eq!(
            trie.calculate_state_root(HashedPostState::default())
                .unwrap(),
            pre_state_root
        );

        let view = ContainerReader::read(borrowed).unwrap();
        let (_, _, decoded_witness) = crate::from_container(view).unwrap();
        let (mut trie, _) = SparseState::new(&decoded_witness, pre_state_root).unwrap();
        assert!(trie.account(Address::repeat_byte(0x11)).is_err());
        let mut non_empty = HashedPostState::default();
        non_empty.accounts.insert(
            keccak256(Address::repeat_byte(0x11)),
            Some(Account {
                nonce: 1,
                balance: U256::from(1u64),
                bytecode_hash: None,
            }),
        );
        assert!(trie.calculate_state_root(non_empty).is_err());
    }

    #[test]
    fn preindexed_witness_rejects_tampering() {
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
        state_nodes.extend(nodes_a.iter().cloned());
        state_nodes.extend(nodes_b.iter().cloned());

        let (block_rlp, parent_rlp) = test_block_and_parent(pre_state_root);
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

        let make_post = || {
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
            post
        };

        let open_trie = |input: &'static [u8]| -> SparseState {
            let view = ContainerReader::read(input).unwrap();
            let (_, _, w) = crate::from_container(view).unwrap();
            SparseState::new(&w, pre_state_root).unwrap().0
        };
        let assert_fails = |f: &dyn Fn() -> Result<(), ()>| {
            let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(f));
            assert!(matches!(outcome, Err(_) | Ok(Err(()))));
        };

        let encoded = ContainerWriter::write(&block_rlp, &[], &witness, 0, 0).unwrap();
        let pad_len = encoded[0] as usize;
        let flags = u16::from_le_bytes([
            encoded[1 + pad_len + FLAGS_OFFSET],
            encoded[1 + pad_len + FLAGS_OFFSET + 1],
        ]);
        assert_eq!(flags, FLAG_TRIE_INDEX);

        let parent_headers = core::slice::from_ref(&parent_rlp);
        let pack = |state: &[Bytes], index: Option<&TrieIndex>| {
            pack_static(ContainerSections {
                block_rlp: &block_rlp,
                signers: &[],
                state,
                codes: &[],
                headers: parent_headers,
                trie_index: index,
                kzg_witnesses: &[],
                secp_hints: None,
                div_hints: &[],
                bls_hints: &[],
            })
        };

        let (ordered_state, valid_index) = build_trie_index(&block_rlp, &witness).unwrap();
        let valid_input = pack(&ordered_state, Some(&valid_index));
        let view = ContainerReader::read(valid_input).unwrap();
        let (_, _, w) = crate::from_container(view).unwrap();
        let (mut trie, _) = SparseState::new(&w, pre_state_root).unwrap();
        assert_eq!(trie.account(addr_a).unwrap(), Some(acct_a));
        assert_eq!(trie.account(addr_b).unwrap(), Some(acct_b));
        assert_eq!(trie.account(addr_c).unwrap(), Some(acct_c));
        assert_eq!(trie.storage(addr_a, slot_1).unwrap(), val_big_1);
        assert_eq!(trie.storage(addr_a, slot_2).unwrap(), val_big_2);
        assert_eq!(trie.storage(addr_a, slot_3).unwrap(), val_big_3);
        assert_eq!(trie.storage(addr_b, slot_1).unwrap(), val_big_2);
        assert_eq!(trie.storage(addr_b, slot_2).unwrap(), val_big_3);
        assert_eq!(
            trie.calculate_state_root(make_post()).unwrap(),
            expected_post_root
        );

        let mut swapped_branch_edges = valid_index.clone();
        assert!(swapped_branch_edges.edges.len() >= 2);
        swapped_branch_edges.edges.swap(0, 1);
        assert!(validate_trie_index(
            swapped_branch_edges.account_root_slot,
            &swapped_branch_edges.node_meta,
            &swapped_branch_edges.edges,
        )
        .is_ok());
        let trie = open_trie(pack(&ordered_state, Some(&swapped_branch_edges)));
        assert_fails(&|| trie.account(addr_b).map(|_| ()).map_err(|_| ()));

        let mut swapped_leaf_storage_hints = valid_index.clone();
        let stor_leaves: Vec<usize> = swapped_leaf_storage_hints
            .node_meta
            .iter()
            .enumerate()
            .filter_map(|(i, &m)| {
                ((m >> META_KIND_SHIFT) == META_KIND_LEAF && (m & 0xffff_ffff) != 0).then_some(i)
            })
            .collect();
        assert!(stor_leaves.len() >= 2);
        swapped_leaf_storage_hints
            .node_meta
            .swap(stor_leaves[0], stor_leaves[1]);
        let trie = open_trie(pack(&ordered_state, Some(&swapped_leaf_storage_hints)));
        assert_eq!(trie.account(addr_a).unwrap(), Some(acct_a));
        assert_fails(&|| trie.storage(addr_a, slot_1).map(|_| ()).map_err(|_| ()));

        let mut oob_edge_index = valid_index.clone();
        oob_edge_index.edges[0] = ordered_state.len() as u32 + 1;
        assert_eq!(
            ContainerReader::read(pack(&ordered_state, Some(&oob_edge_index))).err(),
            Some(ContainerError::InvalidCount)
        );

        let mut swapped_non_root_nodes = ordered_state.clone();
        swapped_non_root_nodes.swap(1, 2);
        let trie = open_trie(pack(&swapped_non_root_nodes, Some(&valid_index)));
        assert_fails(&|| trie.account(addr_b).map(|_| ()).map_err(|_| ()));

        let mut swapped_root_node = ordered_state.clone();
        swapped_root_node.swap(0, 1);
        let view = ContainerReader::read(pack(&swapped_root_node, Some(&valid_index))).unwrap();
        let (_, _, w) = crate::from_container(view).unwrap();
        assert!(SparseState::new(&w, pre_state_root).is_err());

        let drop_slot = ordered_state.len() - 1;
        let dropped_entry = &ordered_state[drop_slot];
        let (missing_addr, missing_acct, missing_slot) = [
            (addr_a, acct_a, slot_1, &nodes_a, val_big_1),
            (addr_a, acct_a, slot_2, &nodes_a, val_big_2),
            (addr_a, acct_a, slot_3, &nodes_a, val_big_3),
            (addr_b, acct_b, slot_1, &nodes_b, val_big_2),
            (addr_b, acct_b, slot_2, &nodes_b, val_big_3),
        ]
        .into_iter()
        .find_map(|(addr, acct, slot, nodes, val)| {
            let val_rlp = rlp_bytes(&val);
            (nodes.contains(dropped_entry) && dropped_entry.ends_with(&val_rlp))
                .then_some((addr, acct, slot))
        })
        .expect("dropped slot matches a known storage leaf");
        let mut missing_leaf_state = ordered_state.clone();
        missing_leaf_state.remove(drop_slot);
        let drop_1 = (drop_slot + 1) as u32;
        let mut new_meta = Vec::with_capacity(missing_leaf_state.len());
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
        let missing_leaf_index = TrieIndex {
            account_root_slot: 1,
            node_meta: new_meta,
            edges: new_edges,
        };
        assert!(validate_trie_index(
            missing_leaf_index.account_root_slot,
            &missing_leaf_index.node_meta,
            &missing_leaf_index.edges,
        )
        .is_ok());
        let trie = open_trie(pack(&missing_leaf_state, Some(&missing_leaf_index)));
        assert_eq!(trie.account(missing_addr).unwrap(), Some(missing_acct));
        assert_fails(&|| {
            trie.storage(missing_addr, missing_slot)
                .map(|_| ())
                .map_err(|_| ())
        });

        let mut extra_node_state = ordered_state.clone();
        extra_node_state.push(ordered_state[1].clone());
        assert_eq!(
            ContainerReader::read(pack(&extra_node_state, Some(&valid_index))).err(),
            Some(ContainerError::InvalidCount)
        );

        let mut unreferenced_extra_index = valid_index.clone();
        unreferenced_extra_index
            .node_meta
            .push(META_KIND_LEAF << META_KIND_SHIFT);
        assert_eq!(
            ContainerReader::read(pack(&extra_node_state, Some(&unreferenced_extra_index))).err(),
            Some(ContainerError::InvalidCount)
        );

        let mut empty_storage_hint_index = valid_index.clone();
        let empty_acct_leaf = ordered_state
            .iter()
            .enumerate()
            .position(|(slot, entry)| {
                (valid_index.node_meta[slot] >> META_KIND_SHIFT) == META_KIND_LEAF
                    && valid_index.leaf_storage_root(slot) == 0
                    && entry
                        .windows(rlp_bytes(&acct_c).len())
                        .any(|w| w == rlp_bytes(&acct_c).as_slice())
            })
            .expect("empty-storage account leaf slot");
        let extra_slot_1 = (ordered_state.len() + 1) as u64;
        empty_storage_hint_index.node_meta[empty_acct_leaf] |= extra_slot_1;
        empty_storage_hint_index
            .node_meta
            .push(META_KIND_LEAF << META_KIND_SHIFT);
        assert!(validate_trie_index(
            empty_storage_hint_index.account_root_slot,
            &empty_storage_hint_index.node_meta,
            &empty_storage_hint_index.edges,
        )
        .is_ok());
        let trie = open_trie(pack(&extra_node_state, Some(&empty_storage_hint_index)));
        assert!(trie.account(addr_c).is_err());

        let mut disconnected_cycle_state = ordered_state.clone();
        let n = disconnected_cycle_state.len() as u64;
        disconnected_cycle_state.push(ordered_state[1].clone());
        disconnected_cycle_state.push(ordered_state[2].clone());
        let mut disconnected_cycle_index = valid_index.clone();
        disconnected_cycle_index
            .node_meta
            .push((META_KIND_EXT << META_KIND_SHIFT) | (n + 2));
        disconnected_cycle_index
            .node_meta
            .push((META_KIND_EXT << META_KIND_SHIFT) | (n + 1));
        assert_eq!(
            ContainerReader::read(pack(
                &disconnected_cycle_state,
                Some(&disconnected_cycle_index),
            ))
            .err(),
            Some(ContainerError::InvalidCount)
        );
    }

    #[test]
    fn validate_trie_index_frontier_and_lazy_bitset_edges() {
        let leaf = |child: u32| (META_KIND_LEAF << META_KIND_SHIFT) | u64::from(child);
        let ext = |child: u32| (META_KIND_EXT << META_KIND_SHIFT) | u64::from(child);
        let branch = |off: u32, mask: u16| {
            (META_KIND_BRANCH << META_KIND_SHIFT) | (u64::from(off) << 16) | u64::from(mask)
        };

        let mut meta = Vec::with_capacity(70);
        let mut edges = Vec::new();
        meta.push(branch(0, 0b11));
        edges.extend_from_slice(&[66, 2]);
        for s in 1..64u32 {
            meta.push(ext(s + 2));
        }
        meta.push(leaf(0));
        meta.push(branch(2, 0b1111));
        edges.extend_from_slice(&[70, 68, 69, 67]);
        for _ in 66..70 {
            meta.push(leaf(0));
        }
        assert!(validate_trie_index(1, &meta, &edges).is_ok());

        let mut edges_gap = edges.clone();
        edges_gap[0] = 67;
        assert_eq!(
            validate_trie_index(1, &meta, &edges_gap),
            Err(ContainerError::InvalidCount)
        );

        let self_loop = [branch(0, 0b1), branch(1, 0b1)];
        assert_eq!(
            validate_trie_index(1, &self_loop, &[1, 2]),
            Err(ContainerError::InvalidCount)
        );
        assert_eq!(
            validate_trie_index(1, &[branch(0, 0b1)], &[]),
            Err(ContainerError::InvalidCount)
        );
        assert_eq!(
            validate_trie_index(1, &[branch(0, 0b1)], &[0]),
            Err(ContainerError::InvalidCount)
        );
        assert_eq!(
            validate_trie_index(1, &[branch(0, 0b11), leaf(0)], &[2]),
            Err(ContainerError::InvalidCount)
        );
        assert_eq!(
            validate_trie_index(1, &[branch(0, 0b11), leaf(0)], &[2, 0]),
            Err(ContainerError::InvalidCount)
        );
        assert_eq!(
            validate_trie_index(1, &[branch(0, 0b1), leaf(0)], &[2, 2]),
            Err(ContainerError::InvalidCount)
        );
        assert_eq!(
            validate_trie_index(1, &[branch(0, 0b1), branch(0, 0b1)], &[2]),
            Err(ContainerError::InvalidCount)
        );
        assert!(validate_trie_index(1, &[branch(0, 0)], &[]).is_ok());
        assert_eq!(
            validate_trie_index(1, &[leaf(2)], &[]),
            Err(ContainerError::InvalidCount)
        );
    }

    #[test]
    fn preindexed_warm_slot_alias_and_deletion_collapse_reject() {
        let addr_a = Address::repeat_byte(0x11);
        let addr_b = Address::repeat_byte(0x22);
        let hash_a = keccak256(addr_a);
        let hash_b = keccak256(addr_b);
        let nib_a = (hash_a[0] >> 4) as usize;
        let nib_b = (hash_b[0] >> 4) as usize;
        assert_ne!(nib_a, nib_b);

        let acct_a = TrieAccount {
            nonce: 1,
            balance: U256::from(100u64),
            storage_root: EMPTY_ROOT_HASH,
            code_hash: KECCAK256_EMPTY,
        };
        let acct_b = TrieAccount {
            nonce: 2,
            balance: U256::from(200u64),
            storage_root: EMPTY_ROOT_HASH,
            code_hash: KECCAK256_EMPTY,
        };
        let acct_map = BTreeMap::from([(hash_a, rlp_bytes(&acct_a)), (hash_b, rlp_bytes(&acct_b))]);
        let (pre_state_root, state_nodes) = trie_root_and_nodes(&acct_map);
        let (block_rlp, parent_rlp) = test_block_and_parent(pre_state_root);
        let witness = crate::ExecutionWitness {
            state: state_nodes,
            headers: vec![parent_rlp.clone()],
            ..Default::default()
        };
        let (ordered_state, valid_index) = build_trie_index(&block_rlp, &witness).unwrap();
        assert_eq!(ordered_state.len(), 3);
        let root_mask = (valid_index.node_meta[0] & 0xffff) as u16;
        assert_eq!(root_mask, (1u16 << nib_a) | (1u16 << nib_b));

        // Keep slot 0 (root branch) and slot 1 (leaf for `first_addr`), and point both branch
        // edges to slot 1 so `validate_trie_index` accepts the graph.
        let slot1_is_a = ordered_state[1]
            .windows(rlp_bytes(&acct_a).len())
            .any(|w| w == rlp_bytes(&acct_a).as_slice());
        let (first_addr, first_acct, first_hash, second_addr) = if slot1_is_a {
            (addr_a, acct_a, hash_a, addr_b)
        } else {
            (addr_b, acct_b, hash_b, addr_a)
        };

        let alias_state = vec![ordered_state[0].clone(), ordered_state[1].clone()];
        let alias_index = TrieIndex {
            account_root_slot: 1,
            node_meta: vec![
                (META_KIND_BRANCH << META_KIND_SHIFT) | u64::from(root_mask),
                META_KIND_LEAF << META_KIND_SHIFT,
            ],
            edges: vec![2, 2],
        };
        assert!(validate_trie_index(
            alias_index.account_root_slot,
            &alias_index.node_meta,
            &alias_index.edges,
        )
        .is_ok());

        let alias_input = pack_static(ContainerSections {
            block_rlp: &block_rlp,
            signers: &[],
            state: &alias_state,
            codes: &[],
            headers: core::slice::from_ref(&parent_rlp),
            trie_index: Some(&alias_index),
            kzg_witnesses: &[],
            secp_hints: None,
            div_hints: &[],
            bls_hints: &[],
        });

        let view = ContainerReader::read(alias_input).unwrap();
        let (_, _, w) = crate::from_container(view).unwrap();
        let (trie, _) = SparseState::new(&w, pre_state_root).unwrap();
        assert_eq!(trie.account(first_addr).unwrap(), Some(first_acct));
        let second_lookup =
            std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| trie.account(second_addr)));
        assert!(
            matches!(second_lookup, Err(_) | Ok(Err(_))),
            "warm-slot alias must fail on second lookup"
        );

        let view = ContainerReader::read(alias_input).unwrap();
        let (_, _, w) = crate::from_container(view).unwrap();
        let (mut trie, _) = SparseState::new(&w, pre_state_root).unwrap();
        let mut del = HashedPostState::default();
        del.accounts.insert(first_hash, None);
        let collapse = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
            trie.calculate_state_root(del)
        }));
        assert!(
            matches!(collapse, Err(_) | Ok(Err(_))),
            "branch collapse must reject misdirected untouched sibling"
        );
    }

    #[test]
    fn round_trip_kzg_witnesses_and_rejects_malformed() {
        let limbs = core::array::from_fn(|i| core::array::from_fn(|j| (i as u64) * 16 + j as u64));
        let witnesses = [
            crate::advice::KzgWitness::root(limbs),
            crate::advice::KzgWitness::absent(),
        ];
        let encoded = ContainerWriter::write_with_kzg_witnesses(
            &[0xc0],
            &[],
            &crate::ExecutionWitness::default(),
            0x1000,
            0,
            &witnesses,
        )
        .unwrap();
        let wrapped = postcard::to_stdvec(&encoded).unwrap();
        let borrowed: &[u8] = postcard::from_bytes(&wrapped).unwrap();

        ContainerReader::read(borrowed).unwrap();
        assert_eq!(crate::advice::kzg_witnesses::next(), Some(witnesses[0]));
        assert_eq!(crate::advice::kzg_witnesses::next(), Some(witnesses[1]));
        assert_eq!(crate::advice::kzg_witnesses::next(), None);

        ContainerReader::read(borrowed).unwrap();
        let plain =
            ContainerWriter::write(&[0xc0], &[], &crate::ExecutionWitness::default(), 0x1000, 0)
                .unwrap();
        let plain_wrapped = postcard::to_stdvec(&plain).unwrap();
        let plain_borrowed: &[u8] = postcard::from_bytes(&plain_wrapped).unwrap();
        ContainerReader::read(plain_borrowed).unwrap();
        assert_eq!(crate::advice::kzg_witnesses::next(), None);

        let mut bad_wrapped = wrapped.clone();
        let start = bad_wrapped.len() - encoded.len();
        let header_start = start + 1 + bad_wrapped[start] as usize;
        bad_wrapped[header_start + FLAGS_OFFSET] = 1 << 1;
        assert_eq!(
            ContainerReader::read(&bad_wrapped[start..]).err(),
            Some(ContainerError::InvalidFlags)
        );

        let mut bad_avail = wrapped.clone();
        let first_avail = bad_avail.len() - (8 + 12 * 6 * 8 + 8);
        assert_eq!(
            &bad_avail[first_avail..first_avail + 8],
            &1u64.to_le_bytes()
        );
        bad_avail[first_avail..first_avail + 8].copy_from_slice(&2u64.to_le_bytes());
        assert_eq!(
            ContainerReader::read(&bad_avail[start..]).err(),
            Some(ContainerError::InvalidFlags)
        );

        let bad_writer = ContainerWriter::write_with_kzg_witnesses(
            &[0xc0],
            &[],
            &crate::ExecutionWitness::default(),
            0x1000,
            0,
            &[crate::advice::KzgWitness {
                available: 2,
                limbs: [[0; 6]; 12],
            }],
        );
        assert_eq!(bad_writer.err(), Some(ContainerError::InvalidFlags));
    }

    #[test]
    fn round_trip_secp_hints_alignment_truncation_and_malformed() {
        use crate::recover::hints::{self, EcrecoverHint, SecpHints};

        let signers = [
            crate::UncompressedPublicKey([4; 65]),
            crate::UncompressedPublicKey([5; 65]),
        ];
        let hints = SecpHints {
            tx_r_y: vec![[1, 2, 3, 4], [5, 6, 7, 8]],
            ecrecover: vec![
                EcrecoverHint::NonResidue([10, 11, 12, 13]),
                EcrecoverHint::Infinity([20, 21, 22, 23]),
                EcrecoverHint::Valid {
                    r_y: [30, 31, 32, 33],
                    q_x: [40, 41, 42, 43],
                    q_y: [50, 51, 52, 53],
                },
            ],
        };
        let kzg = [crate::advice::KzgWitness::absent()];

        for offset in 0..8usize {
            let stream_start = 0x1000 + offset as u64;
            let encoded = ContainerWriter::write_with_hints(
                &[0xc0, 0x01, 0x02],
                &signers,
                &crate::ExecutionWitness::default(),
                stream_start,
                0,
                BlockHints {
                    kzg_witnesses: &kzg,
                    secp_hints: Some(&hints),
                    div_hints: &[],
                    bls_hints: &[],
                },
            )
            .unwrap();
            let pad = encoded[0] as usize;
            let flags = u16::from_le_bytes([
                encoded[1 + pad + FLAGS_OFFSET],
                encoded[1 + pad + FLAGS_OFFSET + 1],
            ]);
            assert_eq!(
                flags,
                FLAG_TRIE_INDEX | FLAG_KZG_WITNESSES | FLAG_SECP_HINTS
            );

            let wrapped = postcard::to_stdvec(&encoded).unwrap();
            // Place `wrapped` at a host address congruent to `stream_start (mod 8)`.
            let mut aligned = vec![0u64; (wrapped.len() + 16).div_ceil(8)];
            // SAFETY: `aligned` is an owned Vec<u64> reinterpreted as mutable bytes.
            let raw = unsafe {
                core::slice::from_raw_parts_mut(
                    aligned.as_mut_ptr().cast::<u8>(),
                    aligned.len() * 8,
                )
            };
            raw[offset..offset + wrapped.len()].copy_from_slice(&wrapped);
            let borrowed: &[u8] =
                postcard::from_bytes(&raw[offset..offset + wrapped.len()]).unwrap();
            let view = ContainerReader::read(borrowed).unwrap();
            assert_eq!(view.signers.len(), 2);
            assert_eq!(hints::take_tx_r_y(2), Some(hints.tx_r_y.clone()));
            assert_eq!(hints::next_ecrecover(), Some(hints.ecrecover[0]));
            assert_eq!(hints::next_ecrecover(), Some(hints.ecrecover[1]));
            assert_eq!(hints::next_ecrecover(), Some(hints.ecrecover[2]));
            assert_eq!(hints::next_ecrecover(), None);
            assert!(hints::is_exhausted());
        }

        let encoded = ContainerWriter::write_with_hints(
            &[0xc0],
            &signers,
            &crate::ExecutionWitness::default(),
            0x1000,
            0,
            BlockHints {
                kzg_witnesses: &[],
                secp_hints: Some(&hints),
                div_hints: &[],
                bls_hints: &[],
            },
        )
        .unwrap();
        let wrapped = postcard::to_stdvec(&encoded).unwrap();
        let borrowed: &[u8] = postcard::from_bytes(&wrapped).unwrap();
        ContainerReader::read(borrowed).unwrap();

        let plain =
            ContainerWriter::write(&[0xc0], &[], &crate::ExecutionWitness::default(), 0x1000, 0)
                .unwrap();
        let plain_wrapped = postcard::to_stdvec(&plain).unwrap();
        let plain_borrowed: &[u8] = postcard::from_bytes(&plain_wrapped).unwrap();
        ContainerReader::read(plain_borrowed).unwrap();
        assert_eq!(hints::take_tx_r_y(0), Some(Vec::new()));
        assert_eq!(hints::next_ecrecover(), None);
        assert!(hints::is_exhausted());

        let wrong_count = SecpHints {
            tx_r_y: vec![[1, 2, 3, 4]],
            ecrecover: Vec::new(),
        };
        assert_eq!(
            ContainerWriter::write_with_hints(
                &[0xc0],
                &signers,
                &crate::ExecutionWitness::default(),
                0x1000,
                0,
                BlockHints {
                    kzg_witnesses: &[],
                    secp_hints: Some(&wrong_count),
                    div_hints: &[],
                    bls_hints: &[],
                },
            )
            .err(),
            Some(ContainerError::InvalidCount)
        );

        let start = wrapped.len() - encoded.len();
        let header_start = start + 1 + wrapped[start] as usize;
        // Section length: 8 (tx_count) + 2*32 + 8 (ec_count) + 40 (NR) + 40 (Inf) + 104 (Valid) = 264.
        let secp_start = wrapped.len() - 264;
        assert_eq!(&wrapped[secp_start..secp_start + 8], &2u64.to_le_bytes());

        for cut in [4usize, 8, 40, 76, 84, 120, 160, 260] {
            let mut trunc = wrapped[..secp_start + cut].to_vec();
            let new_total = (trunc.len() - header_start) as u32;
            trunc[header_start + TOTAL_LEN_OFFSET..header_start + TOTAL_LEN_OFFSET + 4]
                .copy_from_slice(&new_total.to_le_bytes());
            assert_eq!(
                ContainerReader::read(&trunc[start..]).err(),
                Some(ContainerError::Truncated),
                "cut={cut}"
            );
        }

        let first_tag = secp_start + 8 + 64 + 8;
        for bad_tag in [3u64, u64::MAX] {
            let mut mutated = wrapped.clone();
            mutated[first_tag..first_tag + 8].copy_from_slice(&bad_tag.to_le_bytes());
            assert_eq!(
                ContainerReader::read(&mutated[start..]).err(),
                Some(ContainerError::InvalidFlags),
                "bad_tag={bad_tag}"
            );
        }

        let mut bad_tx_count = wrapped.clone();
        bad_tx_count[secp_start..secp_start + 8].copy_from_slice(&1u64.to_le_bytes());
        assert_eq!(
            ContainerReader::read(&bad_tx_count[start..]).err(),
            Some(ContainerError::InvalidCount)
        );

        let mut bad_flag = wrapped.clone();
        let cur_flags = u16::from_le_bytes([
            bad_flag[header_start + FLAGS_OFFSET],
            bad_flag[header_start + FLAGS_OFFSET + 1],
        ]);
        let next_flags = cur_flags | (1 << 12);
        bad_flag[header_start + FLAGS_OFFSET..header_start + FLAGS_OFFSET + 2]
            .copy_from_slice(&next_flags.to_le_bytes());
        assert_eq!(
            ContainerReader::read(&bad_flag[start..]).err(),
            Some(ContainerError::InvalidFlags)
        );
    }

    #[test]
    fn round_trip_div_hints_and_rejects_malformed() {
        use crate::recover::hints::{self, EcrecoverHint, SecpHints};

        let flat_hints = [0x1111_2222_3333_4444u64, 0x5555_6666_7777_8888, 42, 99];
        let kzg = [crate::advice::KzgWitness::absent()];
        let signers = [crate::UncompressedPublicKey([7; 65])];
        let secp = SecpHints {
            tx_r_y: vec![[1, 2, 3, 4]],
            ecrecover: vec![EcrecoverHint::Infinity([9, 8, 7, 6])],
        };
        let encoded = ContainerWriter::write_with_hints(
            &[0xc0],
            &signers,
            &crate::ExecutionWitness::default(),
            0x1000,
            0,
            BlockHints {
                kzg_witnesses: &kzg,
                secp_hints: Some(&secp),
                div_hints: &flat_hints,
                bls_hints: &[],
            },
        )
        .unwrap();
        let pad = encoded[0] as usize;
        let flags = u16::from_le_bytes([
            encoded[1 + pad + FLAGS_OFFSET],
            encoded[1 + pad + FLAGS_OFFSET + 1],
        ]);
        assert_eq!(
            flags,
            FLAG_TRIE_INDEX | FLAG_KZG_WITNESSES | FLAG_SECP_HINTS | FLAG_DIV_HINTS
        );
        let wrapped = postcard::to_stdvec(&encoded).unwrap();
        let borrowed: &[u8] = postcard::from_bytes(&wrapped).unwrap();
        ContainerReader::read(borrowed).unwrap();
        assert_eq!(crate::advice::kzg_witnesses::next(), Some(kzg[0]));
        assert_eq!(hints::take_tx_r_y(1), Some(secp.tx_r_y.clone()));
        assert_eq!(hints::next_ecrecover(), Some(secp.ecrecover[0]));
        assert!(hints::is_exhausted());
        assert_eq!(crate::advice::div_hints::pop_words::<4>(), flat_hints);
        crate::advice::div_hints::assert_exhausted();

        ContainerReader::read(borrowed).unwrap();
        assert_eq!(crate::advice::div_hints::remaining(), 4);
        let plain =
            ContainerWriter::write(&[0xc0], &[], &crate::ExecutionWitness::default(), 0x1000, 0)
                .unwrap();
        let plain_wrapped = postcard::to_stdvec(&plain).unwrap();
        let plain_borrowed: &[u8] = postcard::from_bytes(&plain_wrapped).unwrap();
        ContainerReader::read(plain_borrowed).unwrap();
        crate::advice::div_hints::assert_exhausted();

        let mut periodic = Vec::new();
        let cycle: Vec<u64> = (0..32).map(|i| 0xabcd_0000 + i).collect();
        for _ in 0..20 {
            periodic.extend_from_slice(&cycle);
        }
        periodic.extend_from_slice(&cycle[..11]);
        let enc_periodic = ContainerWriter::write_with_hints(
            &[0xc0],
            &[],
            &crate::ExecutionWitness::default(),
            0x1000,
            0,
            BlockHints {
                kzg_witnesses: &[],
                secp_hints: None,
                div_hints: &periodic,
                bls_hints: &[],
            },
        )
        .unwrap();
        assert!(enc_periodic.len() < periodic.len() * 4);
        let w_per = postcard::to_stdvec(&enc_periodic).unwrap();
        let b_per: &[u8] = postcard::from_bytes(&w_per).unwrap();
        ContainerReader::read(b_per).unwrap();
        assert_eq!(crate::advice::div_hints::remaining(), periodic.len() as u64);
        let popped: Vec<u64> = (0..periodic.len())
            .map(|_| crate::advice::div_hints::pop_word())
            .collect();
        assert_eq!(popped, periodic);
        crate::advice::div_hints::assert_exhausted();

        let mut trunc = wrapped;
        let start = trunc.len() - encoded.len();
        trunc.truncate(trunc.len() - 8);
        let t_pad = trunc[start] as usize;
        let t_total = (trunc.len() - start - (1 + t_pad)) as u32;
        trunc[start + 1 + t_pad + TOTAL_LEN_OFFSET..start + 1 + t_pad + TOTAL_LEN_OFFSET + 4]
            .copy_from_slice(&t_total.to_le_bytes());
        assert_eq!(
            ContainerReader::read(&trunc[start..]).err(),
            Some(ContainerError::Truncated)
        );

        let p_start = w_per.len() - enc_periodic.len();
        let mut bad_seg = w_per.clone();
        let seg_start_off = bad_seg.len() - 24;
        bad_seg[seg_start_off..seg_start_off + 8].copy_from_slice(&9999u64.to_le_bytes());
        assert_eq!(
            ContainerReader::read(&bad_seg[p_start..]).err(),
            Some(ContainerError::InvalidCount)
        );

        let mut zero_reps = w_per;
        let reps_off = zero_reps.len() - 8;
        zero_reps[reps_off..reps_off + 8].copy_from_slice(&0u64.to_le_bytes());
        assert_eq!(
            ContainerReader::read(&zero_reps[p_start..]).err(),
            Some(ContainerError::InvalidCount)
        );

        // Two-word pool malformed segment, coverage, and header-total rejections.
        let two_words = [0x1111u64, 0x2222u64];
        let enc_two = ContainerWriter::write_with_hints(
            &[0xc0],
            &[],
            &crate::ExecutionWitness::default(),
            0x1000,
            0,
            BlockHints {
                kzg_witnesses: &[],
                secp_hints: None,
                div_hints: &two_words,
                bls_hints: &[],
            },
        )
        .unwrap();
        let w_two = postcard::to_stdvec(&enc_two).unwrap();
        let two_start = w_two.len() - enc_two.len();
        // Layout tail: logical_word_count(8) + pool_len(4) + seg_count(4) + pool(16) + seg(24) = 56.
        let hdr_off = w_two.len() - 56;
        let seg_off = w_two.len() - 24;
        assert_eq!(&w_two[hdr_off..hdr_off + 8], &2u64.to_le_bytes());
        assert_eq!(&w_two[hdr_off + 8..hdr_off + 12], &2u32.to_le_bytes());
        assert_eq!(&w_two[hdr_off + 12..hdr_off + 16], &1u32.to_le_bytes());

        for (seg_s, seg_l, seg_r) in [(2u64, 0u64, 1u64), (u64::MAX, 1, 1), (0, 2, u64::MAX)] {
            let mut mutated = w_two.clone();
            mutated[seg_off..seg_off + 8].copy_from_slice(&seg_s.to_le_bytes());
            mutated[seg_off + 8..seg_off + 16].copy_from_slice(&seg_l.to_le_bytes());
            mutated[seg_off + 16..seg_off + 24].copy_from_slice(&seg_r.to_le_bytes());
            assert_eq!(
                ContainerReader::read(&mutated[two_start..]).err(),
                Some(ContainerError::InvalidCount),
                "seg=({seg_s},{seg_l},{seg_r})"
            );
        }

        // Uncovered pool suffix and prefix: pool has 2 words, sole segment covers only one
        // word while the header matches 1; `(1, 1, 1)` reaches `pool_len`, isolating `s > reach`.
        for seg_start in [0u64, 1u64] {
            let mut uncovered = w_two.clone();
            uncovered[hdr_off..hdr_off + 8].copy_from_slice(&1u64.to_le_bytes());
            uncovered[seg_off..seg_off + 8].copy_from_slice(&seg_start.to_le_bytes());
            uncovered[seg_off + 8..seg_off + 16].copy_from_slice(&1u64.to_le_bytes());
            uncovered[seg_off + 16..seg_off + 24].copy_from_slice(&1u64.to_le_bytes());
            assert_eq!(
                ContainerReader::read(&uncovered[two_start..]).err(),
                Some(ContainerError::InvalidCount),
                "uncovered seg_start={seg_start}"
            );
        }

        // Logical word count disagrees with segment total (header says 3, segment sums to 2).
        let mut bad_total = w_two.clone();
        bad_total[hdr_off..hdr_off + 8].copy_from_slice(&3u64.to_le_bytes());
        assert_eq!(
            ContainerReader::read(&bad_total[two_start..]).err(),
            Some(ContainerError::InvalidCount)
        );

        // Header-matched `checked_mul` overflow isolation: `2 * u64::MAX` wraps to `u64::MAX - 1`.
        let mut wrap_mul = w_two.clone();
        wrap_mul[hdr_off..hdr_off + 8].copy_from_slice(&2u64.wrapping_mul(u64::MAX).to_le_bytes());
        wrap_mul[seg_off..seg_off + 8].copy_from_slice(&0u64.to_le_bytes());
        wrap_mul[seg_off + 8..seg_off + 16].copy_from_slice(&2u64.to_le_bytes());
        wrap_mul[seg_off + 16..seg_off + 24].copy_from_slice(&u64::MAX.to_le_bytes());
        assert_eq!(
            ContainerReader::read(&wrap_mul[two_start..]).err(),
            Some(ContainerError::InvalidCount)
        );

        // Two-segment isolation for `len == 0`, `reps == 0`, and `start.checked_add(len)`:
        // first segment `(0, 2, 1)` covers the full pool, second segment adds the malformed
        // triple while keeping `logical_word_count` equal to the wrapped sum.
        let mut two_seg_base = w_two;
        assert_eq!(&two_seg_base[seg_off..seg_off + 8], &0u64.to_le_bytes());
        assert_eq!(
            &two_seg_base[seg_off + 8..seg_off + 16],
            &2u64.to_le_bytes()
        );
        assert_eq!(
            &two_seg_base[seg_off + 16..seg_off + 24],
            &1u64.to_le_bytes()
        );
        two_seg_base[hdr_off + 12..hdr_off + 16].copy_from_slice(&2u32.to_le_bytes());
        two_seg_base.extend_from_slice(&[0u8; 24]);
        let ts_pad = two_seg_base[two_start] as usize;
        let ts_total = (two_seg_base.len() - two_start - (1 + ts_pad)) as u32;
        two_seg_base[two_start + 1 + ts_pad + TOTAL_LEN_OFFSET
            ..two_start + 1 + ts_pad + TOTAL_LEN_OFFSET + 4]
            .copy_from_slice(&ts_total.to_le_bytes());
        let seg2_off = two_seg_base.len() - 24;

        for (logical, seg_s, seg_l, seg_r) in [
            (2u64, 2u64, 0u64, 1u64),
            (2u64, 0u64, 1u64, 0u64),
            (3u64, u64::MAX, 1, 1),
        ] {
            let mut mutated = two_seg_base.clone();
            mutated[hdr_off..hdr_off + 8].copy_from_slice(&logical.to_le_bytes());
            mutated[seg2_off..seg2_off + 8].copy_from_slice(&seg_s.to_le_bytes());
            mutated[seg2_off + 8..seg2_off + 16].copy_from_slice(&seg_l.to_le_bytes());
            mutated[seg2_off + 16..seg2_off + 24].copy_from_slice(&seg_r.to_le_bytes());
            assert_eq!(
                ContainerReader::read(&mutated[two_start..]).err(),
                Some(ContainerError::InvalidCount),
                "two-seg logical={logical} seg=({seg_s},{seg_l},{seg_r})"
            );
        }
    }

    // keep: (x) JEF wire round-trip, reset-on-absent, and truncation rejection for FLAG_BLS_HINTS
    #[test]
    fn round_trip_bls_hints_and_rejects_truncation() {
        let div_words = [0x1111u64, 0x2222];
        let bls_words = [1u64, 2, 3, 4, 5, 6, 7];
        let encoded = ContainerWriter::write_with_hints(
            &[0xc0],
            &[],
            &crate::ExecutionWitness::default(),
            0x1000,
            0,
            BlockHints {
                kzg_witnesses: &[],
                secp_hints: None,
                div_hints: &div_words,
                bls_hints: &bls_words,
            },
        )
        .unwrap();
        let pad = encoded[0] as usize;
        let flags = u16::from_le_bytes([
            encoded[1 + pad + FLAGS_OFFSET],
            encoded[1 + pad + FLAGS_OFFSET + 1],
        ]);
        assert_eq!(flags, FLAG_TRIE_INDEX | FLAG_DIV_HINTS | FLAG_BLS_HINTS);
        let wrapped = postcard::to_stdvec(&encoded).unwrap();
        let borrowed: &[u8] = postcard::from_bytes(&wrapped).unwrap();
        ContainerReader::read(borrowed).unwrap();
        assert_eq!(crate::advice::div_hints::pop_words::<2>(), div_words);
        crate::advice::div_hints::assert_exhausted();
        assert_eq!(crate::advice::bls_hints::pop_words::<7>(), bls_words);
        crate::advice::bls_hints::assert_exhausted();

        ContainerReader::read(borrowed).unwrap();
        assert_eq!(crate::advice::bls_hints::remaining(), 7);
        let plain =
            ContainerWriter::write(&[0xc0], &[], &crate::ExecutionWitness::default(), 0x1000, 0)
                .unwrap();
        let plain_wrapped = postcard::to_stdvec(&plain).unwrap();
        let plain_borrowed: &[u8] = postcard::from_bytes(&plain_wrapped).unwrap();
        ContainerReader::read(plain_borrowed).unwrap();
        crate::advice::bls_hints::assert_exhausted();

        let mut trunc = wrapped;
        let start = trunc.len() - encoded.len();
        trunc.truncate(trunc.len() - 8);
        let t_pad = trunc[start] as usize;
        let t_total = (trunc.len() - start - (1 + t_pad)) as u32;
        trunc[start + 1 + t_pad + TOTAL_LEN_OFFSET..start + 1 + t_pad + TOTAL_LEN_OFFSET + 4]
            .copy_from_slice(&t_total.to_le_bytes());
        assert_eq!(
            ContainerReader::read(&trunc[start..]).err(),
            Some(ContainerError::Truncated)
        );
    }
}
