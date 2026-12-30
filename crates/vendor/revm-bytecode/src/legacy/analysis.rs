use super::JumpTable;
use crate::opcode;
use bitvec::{bitvec, order::Lsb0, vec::BitVec};
use primitives::Bytes;
use std::vec::Vec;

/// Analyzes the bytecode to produce a jump table and potentially padded bytecode.
///
/// Prefer using [`Bytecode::new_legacy`](crate::Bytecode::new_legacy) instead.
pub(crate) fn analyze_legacy(bytecode: Bytes) -> (JumpTable, Bytes) {
    let mut jumps: BitVec<u8> = bitvec![u8, Lsb0; 0; bytecode.len()];
    let jump_len = jumps.as_raw_slice().len();
    let jump_bytes = jumps.as_raw_mut_slice().as_mut_ptr();
    // Whole-word writes require alignment, initialized storage, and the
    // little-endian layout used by Lsb0 bits within the byte slice.
    let wide_limit = if cfg!(target_endian = "little")
        && jump_bytes.align_offset(core::mem::align_of::<u64>()) == 0
    {
        (jump_len / 8) * 64
    } else {
        0
    };
    let range = bytecode.as_ptr_range();
    let start = range.start;
    let mut iterator = start;
    let end = range.end;
    let mut last_byte: u8 = 0;

    // Every step consumes at most two opcodes plus 32 immediate bytes.
    // Leave one opcode for the scalar loop so it always sees the final byte.
    const BATCH: usize = 8 * 34;
    if bytecode.len() > BATCH {
        // SAFETY: the length check puts this boundary inside the allocation.
        let batch_end = unsafe { end.sub(BATCH) };
        while iterator < batch_end {
            for _ in 0..8 {
                // SAFETY: even the last step has at least 35 readable bytes.
                iterator = unsafe { scan_pair(iterator, start, jump_bytes, wide_limit) };
            }
        }
    }
    if bytecode.len() > 34 {
        // SAFETY: the length check puts this boundary inside the allocation.
        let pair_end = unsafe { end.sub(34) };
        while iterator < pair_end {
            // SAFETY: at least 35 bytes remain.
            iterator = unsafe { scan_pair(iterator, start, jump_bytes, wide_limit) };
        }
    }

    while iterator < end {
        last_byte = unsafe { *iterator };
        if last_byte == opcode::JUMPDEST {
            // SAFETY: Jumps are max length of the code
            unsafe { set_jump(jump_bytes, wide_limit, iterator.offset_from_unsigned(start)) }
            iterator = unsafe { iterator.add(1) };
        } else {
            let push_offset = (last_byte as usize).wrapping_sub(opcode::PUSH1 as usize);
            if push_offset < 32 {
                // A final PUSH may extend past the allocation. The loop guard
                // prevents dereferencing that pointer.
                iterator = iterator.wrapping_add(push_offset + 2);
            } else {
                // SAFETY: Iterator access range is checked in the while loop
                iterator = unsafe { iterator.add(1) };
            }
        }
    }

    // Calculate padding needed:
    // push_overflow: bytes needed for incomplete PUSH immediate data
    let push_overflow = (iterator as usize) - (end as usize);
    let mut padding = push_overflow;

    if last_byte == opcode::STOP {
        // DUPN/SWAPN/EXCHANGE have 1-byte immediates that aren't handled by the loop above,
        // so we need extra padding to ensure safe execution.
        padding += ends_with_immediate_before_stop(&bytecode) as usize;
    } else {
        // Add final STOP instruction and immediate for DUPN/SWAPN/EXCHANGE
        padding += 1 + is_dupn_swapn_exchange(last_byte) as usize;
    }

    let bytecode = if padding > 0 {
        let mut padded = Vec::with_capacity(bytecode.len() + padding);
        padded.extend_from_slice(&bytecode);
        padded.resize(padded.len() + padding, 0);
        Bytes::from(padded)
    } else {
        bytecode
    };

    (JumpTable::new(jumps), bytecode)
}

// Each entry gives the bytes consumed. A negative entry marks a JUMPDEST
// at the last consumed byte. A leading PUSH skips its immediate regardless
// of the second byte. A leading JUMPDEST leaves the second byte for the next step.
static PAIR_STEPS: [[i8; 256]; 256] = {
    const fn row(advance: i8) -> [i8; 256] {
        let mut steps = [advance; 256];
        steps[opcode::JUMPDEST as usize] = -1;
        let mut i = 0;
        while i < 32 {
            steps[opcode::PUSH1 as usize + i] = 2 + i as i8;
            i += 1;
        }
        steps
    }
    let mut steps = [row(2); 256];
    steps[opcode::JUMPDEST as usize] = row(-2);
    let mut i = 0;
    while i < 32 {
        steps[opcode::PUSH1 as usize + i] = row(3 + i as i8);
        i += 1;
    }
    steps
};

// SAFETY: iterator points into the bytecode at an opcode with at least 34
// bytes left. The jump table covers the bytecode and satisfies set_jump.
#[inline(always)]
unsafe fn scan_pair(
    iterator: *const u8,
    start: *const u8,
    jumps: *mut u8,
    wide_limit: usize,
) -> *const u8 {
    // SAFETY: two bytes are readable. No alignment is required.
    let key = u16::from_le(unsafe { iterator.cast::<u16>().read_unaligned() });
    let step = PAIR_STEPS.as_flattened()[key as usize];
    if step < 0 {
        // SAFETY: a negative entry consumes one or two bytes, ending at a JUMPDEST.
        unsafe {
            let next = iterator.add(step.unsigned_abs() as usize);
            set_jump(jumps, wide_limit, next.offset_from_unsigned(start) - 1);
            next
        }
    } else {
        // SAFETY: the table advances by at most 34 bytes.
        unsafe { iterator.add(step as usize) }
    }
}

// SAFETY: offset is a bit inside the allocated zero-initialized jump table.
// wide_limit covers only complete aligned u64 words on little-endian targets.
#[inline(always)]
unsafe fn set_jump(jumps: *mut u8, wide_limit: usize, offset: usize) {
    if offset < wide_limit {
        let word = unsafe { jumps.cast::<u64>().add(offset / 64) };
        unsafe { *word |= 1u64 << (offset % 64) };
    } else {
        let byte = unsafe { jumps.add(offset / 8) };
        unsafe { *byte |= 1u8 << (offset % 8) };
    }
}

// Only a special penultimate byte can require extra padding before a final
// STOP. Check its instruction boundary on this uncommon suffix instead of
// retaining the previous opcode at every step of the main scan.
#[cold]
fn ends_with_immediate_before_stop(bytecode: &[u8]) -> bool {
    let Some(penultimate) = bytecode.len().checked_sub(2) else {
        return false;
    };
    if !is_dupn_swapn_exchange(bytecode[penultimate]) {
        return false;
    }
    let mut offset = 0;
    while offset < penultimate {
        let push = (bytecode[offset] as usize).wrapping_sub(opcode::PUSH1 as usize);
        offset += if push < 32 { push + 2 } else { 1 };
    }
    offset == penultimate
}

/// Returns true if the opcode is DUPN, SWAPN, or EXCHANGE.
const fn is_dupn_swapn_exchange(opcode: u8) -> bool {
    opcode.wrapping_sub(opcode::DUPN) < 3
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn batch_scan_matches_closed_forms() {
        for len in 1..=1120usize {
            let (jumps, padded) = analyze_legacy(vec![opcode::PUSH32; len].into());
            assert!(
                (0..len).all(|i| !jumps.is_valid(i)),
                "PUSH32 run, len {len}"
            );
            assert_eq!(
                padded.len(),
                len.div_ceil(33) * 33 + 1,
                "PUSH32 run, len {len}"
            );

            let (jumps, padded) = analyze_legacy(vec![opcode::JUMPDEST; len].into());
            assert!(
                (0..len).all(|i| jumps.is_valid(i)),
                "JUMPDEST run, len {len}"
            );
            assert_eq!(padded.len(), len + 1, "JUMPDEST run, len {len}");
        }
    }

    #[test]
    fn push_classification_and_truncated_immediates() {
        for first in 0..=u8::MAX {
            let (jumps, _) = analyze_legacy(vec![first, opcode::JUMPDEST, opcode::STOP].into());
            assert_eq!(
                jumps.is_valid(1),
                !(opcode::PUSH1..=opcode::PUSH32).contains(&first),
                "opcode {first:#x}"
            );
            let mut raw = vec![opcode::JUMPDEST; 529];
            raw[0] = first;
            let (jumps, padded) = analyze_legacy(raw.into());
            let data = match first {
                opcode::PUSH1..=opcode::PUSH32 => usize::from(first - opcode::PUSH1) + 1,
                _ => 0,
            };
            assert_eq!(
                jumps.is_valid(0),
                first == opcode::JUMPDEST,
                "opcode {first:#x}"
            );
            for offset in 1..529 {
                assert_eq!(
                    jumps.is_valid(offset),
                    offset > data,
                    "opcode {first:#x}, offset {offset}"
                );
            }
            assert_eq!(padded.len(), 530, "opcode {first:#x}");
        }
        for push in opcode::PUSH1..=opcode::PUSH32 {
            let width = usize::from(push - opcode::PUSH1) + 1;
            for available in 0..=width {
                let mut raw = vec![opcode::JUMPDEST; available + 1];
                raw[0] = push;
                let (jumps, padded) = analyze_legacy(raw.clone().into());
                assert_eq!(&padded[..raw.len()], raw.as_slice());
                assert_eq!(padded.len(), width + 2);
                assert!(padded[raw.len()..].iter().all(|&b| b == opcode::STOP));
                assert!((0..padded.len()).all(|i| !jumps.is_valid(i)));
            }
        }
    }

    #[test]
    fn special_opcode_in_push_data_before_stop_needs_no_padding() {
        for push in opcode::PUSH1..=opcode::PUSH32 {
            let width = usize::from(push - opcode::PUSH1) + 1;
            for special in [opcode::DUPN, opcode::SWAPN, opcode::EXCHANGE] {
                let mut raw = vec![0; width + 2];
                raw[0] = push;
                raw[width] = special;
                let (_, padded) = analyze_legacy(raw.clone().into());
                assert_eq!(padded.as_ref(), raw.as_slice());
            }
        }
    }

    #[test]
    fn special_opcode_after_an_instruction_before_stop_needs_padding() {
        for special in [opcode::DUPN, opcode::SWAPN, opcode::EXCHANGE] {
            for prefix in [vec![opcode::PUSH1, 0], vec![opcode::ADD]] {
                let mut raw = prefix;
                raw.extend([special, opcode::STOP]);
                let len = raw.len();
                let (_, padded) = analyze_legacy(raw.into());
                assert_eq!(padded.len(), len + 1, "opcode {special:#x}, len {len}");
            }
        }
    }

    #[test]
    fn every_opcode_pair_marks_only_instruction_boundaries() {
        let immediate = |op| {
            if (opcode::PUSH1..=opcode::PUSH32).contains(&op) {
                usize::from(opcode::OpCode::info_by_op(op).unwrap().immediate_size())
            } else {
                0
            }
        };
        for key in 0..=u16::MAX {
            let mut raw = [opcode::JUMPDEST; 35];
            raw[..2].copy_from_slice(&key.to_le_bytes());
            let data = match immediate(raw[0]) {
                0 => 2..2 + immediate(raw[1]),
                n => 1..1 + n,
            };
            let (jumps, _) = analyze_legacy(raw.to_vec().into());
            for (i, byte) in raw.into_iter().enumerate() {
                assert_eq!(
                    jumps.is_valid(i),
                    !data.contains(&i) && byte == opcode::JUMPDEST,
                    "bytes {key:#06x}, offset {i}"
                );
            }
        }
    }

    #[test]
    fn sparse_destinations_and_push_data_in_batches() {
        for len in 1..=1120usize {
            let raw: Vec<u8> = (0..len)
                .map(|i| {
                    if i % 3 == 1 {
                        opcode::PUSH1
                    } else {
                        opcode::JUMPDEST
                    }
                })
                .collect();
            let (jumps, padded) = analyze_legacy(raw.into());
            for i in 0..len {
                assert_eq!(jumps.is_valid(i), i % 3 == 0, "len {len}, offset {i}");
            }
            assert_eq!(
                padded.len(),
                len + 1 + usize::from(len % 3 == 2),
                "len {len}"
            );
        }
    }

    #[test]
    fn jump_writes_support_unaligned_byte_storage() {
        let mut storage = [0u8; 17];
        let base = storage.as_mut_ptr();
        let skip = usize::from(base.align_offset(core::mem::align_of::<u64>()) == 0);
        let bytes = unsafe { base.add(skip) };
        assert_ne!(bytes.align_offset(core::mem::align_of::<u64>()), 0);
        for bit in [0, 7, 8, 63, 64, 127] {
            unsafe { set_jump(bytes, 0, bit) };
        }
        for bit in 0..128 {
            let actual = storage[skip + bit / 8] & (1 << (bit % 8)) != 0;
            assert_eq!(actual, [0, 7, 8, 63, 64, 127].contains(&bit));
        }
    }

    #[test]
    fn test_bytecode_ends_with_stop_no_padding_needed() {
        let bytecode = vec![
            opcode::PUSH1,
            0x01,
            opcode::PUSH1,
            0x02,
            opcode::ADD,
            opcode::STOP,
        ];
        let (_, padded_bytecode) = analyze_legacy(bytecode.clone().into());
        assert_eq!(padded_bytecode.len(), bytecode.len());
    }

    #[test]
    fn test_bytecode_ends_without_stop_requires_padding() {
        let bytecode = vec![opcode::PUSH1, 0x01, opcode::PUSH1, 0x02, opcode::ADD];
        let (_, padded_bytecode) = analyze_legacy(bytecode.clone().into());
        assert_eq!(padded_bytecode.len(), bytecode.len() + 1);
    }

    #[test]
    fn test_bytecode_ends_with_push16_requires_17_bytes_padding() {
        let bytecode = vec![opcode::PUSH1, 0x01, opcode::PUSH16];
        let (_, padded_bytecode) = analyze_legacy(bytecode.clone().into());
        assert_eq!(padded_bytecode.len(), bytecode.len() + 17);
    }

    #[test]
    fn test_bytecode_ends_with_push2_requires_2_bytes_padding() {
        let bytecode = vec![opcode::PUSH1, 0x01, opcode::PUSH2, 0x02];
        let (_, padded_bytecode) = analyze_legacy(bytecode.clone().into());
        assert_eq!(padded_bytecode.len(), bytecode.len() + 2);
    }

    #[test]
    fn test_bytecode_with_jumpdest_at_start() {
        let bytecode = vec![opcode::JUMPDEST, opcode::PUSH1, 0x01, opcode::STOP];
        let (jump_table, _) = analyze_legacy(bytecode.into());
        assert!(jump_table.is_valid(0)); // First byte should be a valid jumpdest
    }

    #[test]
    fn test_bytecode_with_jumpdest_after_push() {
        let bytecode = vec![opcode::PUSH1, 0x01, opcode::JUMPDEST, opcode::STOP];
        let (jump_table, _) = analyze_legacy(bytecode.into());
        assert!(jump_table.is_valid(2)); // JUMPDEST should be at position 2
    }

    #[test]
    fn test_bytecode_with_multiple_jumpdests() {
        let bytecode = vec![
            opcode::JUMPDEST,
            opcode::PUSH1,
            0x01,
            opcode::JUMPDEST,
            opcode::STOP,
        ];
        let (jump_table, _) = analyze_legacy(bytecode.into());
        assert!(jump_table.is_valid(0)); // First JUMPDEST
        assert!(jump_table.is_valid(3)); // Second JUMPDEST
    }

    #[test]
    fn test_bytecode_with_max_push32() {
        let bytecode = vec![opcode::PUSH32];
        let (_, padded_bytecode) = analyze_legacy(bytecode.clone().into());
        assert_eq!(padded_bytecode.len(), bytecode.len() + 33); // PUSH32 + 32 bytes + STOP
    }

    #[test]
    fn test_bytecode_with_invalid_opcode() {
        let bytecode = vec![0xFF, opcode::STOP]; // 0xFF is an invalid opcode
        let (jump_table, _) = analyze_legacy(bytecode.into());
        assert!(!jump_table.is_valid(0)); // Invalid opcode should not be a jumpdest
    }

    #[test]
    fn test_bytecode_with_sequential_pushes() {
        let bytecode = vec![
            opcode::PUSH1,
            0x01,
            opcode::PUSH2,
            0x02,
            0x03,
            opcode::PUSH4,
            0x04,
            0x05,
            0x06,
            0x07,
            opcode::STOP,
        ];
        let (jump_table, padded_bytecode) = analyze_legacy(bytecode.clone().into());
        assert_eq!(padded_bytecode.len(), bytecode.len());
        assert!(!jump_table.is_valid(0)); // PUSH1
        assert!(!jump_table.is_valid(2)); // PUSH2
        assert!(!jump_table.is_valid(5)); // PUSH4
    }

    #[test]
    fn test_bytecode_with_jumpdest_in_push_data() {
        let bytecode = vec![
            opcode::PUSH2,
            opcode::JUMPDEST, // This should not be treated as a JUMPDEST
            0x02,
            opcode::STOP,
        ];
        let (jump_table, _) = analyze_legacy(bytecode.into());
        assert!(!jump_table.is_valid(1)); // JUMPDEST in push data should not be valid
    }

    #[test]
    fn test_bytecode_ends_with_immediate_opcode_and_stop_requires_padding() {
        // For SWAPN/DUPN/EXCHANGE, the STOP (0x00) is consumed as the immediate operand,
        // not as an actual STOP instruction, so padding is needed.
        // [OPCODE]       -> [OPCODE, STOP, STOP] (3 bytes)
        // [OPCODE, STOP] -> [OPCODE, STOP, STOP] (3 bytes)
        for op in [opcode::SWAPN, opcode::DUPN, opcode::EXCHANGE] {
            for bytecode in [vec![op], vec![op, opcode::STOP]] {
                let (_, padded_bytecode) = analyze_legacy(bytecode.into());
                assert_eq!(padded_bytecode.len(), 3);
                assert_eq!(padded_bytecode[0], op);
                assert_eq!(padded_bytecode[1], opcode::STOP);
                assert_eq!(padded_bytecode[2], opcode::STOP);
            }
        }
    }
}
