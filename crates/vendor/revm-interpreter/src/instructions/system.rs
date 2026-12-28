use crate::{
    interpreter_types::{
        InputsTr, InterpreterTypes, LegacyBytecode, MemoryTr, ReturnData, RuntimeFlag, StackTr,
    },
    CallInput, InstructionResult,
};
use context_interface::Host;
use primitives::{B256, KECCAK_EMPTY, U256};

use crate::{InstructionContext, Ip};

/// Implements the KECCAK256 instruction.
///
/// Computes Keccak-256 hash of memory data.
#[inline(always)]
pub fn keccak256<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, KECCAK256);
    popn_top!([offset], top, interpreter);
    let len = as_usize_or_fail!(interpreter, top);
    gas!(interpreter, host.gas_params().keccak256_cost(len));
    let hash = if len == 0 {
        KECCAK_EMPTY
    } else {
        let from = as_usize_or_fail!(interpreter, offset);
        resize_memory!(interpreter, host.gas_params(), from, len);
        match WIRE::Memory::memory_witness() {
            Some(mem_w) => mem_w.as_ref(interpreter.memory).keccak256_slice_checked(from, len),
            None => primitives::keccak256(interpreter.memory.slice_len(from, len).as_ref()),
        }
    };
    // SAFETY: `hash` is 32 bytes and disjoint from stack slot `top`.
    unsafe { crate::interpreter::words::read_u256_be_dense_into(hash.as_slice(), 0, top) };
    ip
}

/// Implements the ADDRESS instruction.
///
/// Pushes the current contract's address onto the stack.
pub fn address<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, ADDRESS);
    push!(interpreter, interpreter.input.target_address().into_word().into());
    ip
}

/// Implements the CALLER instruction.
///
/// Pushes the caller's address onto the stack.
pub fn caller<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, CALLER);
    push!(interpreter, interpreter.input.caller_address().into_word().into());
    ip
}

/// Implements the CODESIZE instruction.
///
/// Pushes the size of running contract's bytecode onto the stack.
pub fn codesize<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, CODESIZE);
    push!(interpreter, U256::from(interpreter.bytecode.bytecode_len()));
    ip
}

/// Implements the CODECOPY instruction.
///
/// Copies running contract's bytecode to memory.
pub fn codecopy<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, CODECOPY);
    popn!([memory_offset, code_offset, len], interpreter);
    let len = as_usize_or_fail!(interpreter, len);
    gas!(interpreter, host.gas_params().copy_cost(len));
    if len == 0 {
        return ip;
    }
    let memory_offset = as_usize_or_fail!(interpreter, memory_offset);
    resize_memory!(interpreter, host.gas_params(), memory_offset, len);
    let code_offset = as_usize_saturated!(code_offset);

    // Note: This can't panic because we resized memory to fit.
    interpreter.memory.set_data(
        memory_offset,
        code_offset,
        len,
        interpreter.bytecode.bytecode_slice(),
    );
    ip
}

/// Implements the CALLDATALOAD instruction.
///
/// Loads 32 bytes of input data from the specified offset.
pub fn calldataload<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, CALLDATALOAD);
    if !interpreter.stack.has_items(1) {
        return interpreter.halt_underflow();
    }
    // SAFETY: `has_items(1)` checked above.
    let offset_word = unsafe { interpreter.stack.peek_unchecked(0) };
    let offset = as_usize_saturated!(*offset_word);
    let input = interpreter.input.input();
    let val = match input {
        CallInput::Bytes(bytes) => {
            let len = bytes.len();
            if offset >= len {
                U256::ZERO
            } else if len - offset >= 32 {
                crate::interpreter::words::read_u256_be(bytes.as_ref(), offset)
            } else {
                return calldataload_partial(
                    ip,
                    input,
                    interpreter.memory,
                    interpreter.stack,
                    offset,
                );
            }
        }
        CallInput::SharedBuffer(range) => {
            let len = range.len();
            if offset >= len {
                U256::ZERO
            } else if len - offset >= 32 {
                interpreter.memory.get_u256_global(range.start + offset)
            } else {
                return calldataload_partial(
                    ip,
                    input,
                    interpreter.memory,
                    interpreter.stack,
                    offset,
                );
            }
        }
    };
    // SAFETY: `has_items(1)` checked above and the stack has not been modified.
    let ([], top) = unsafe { interpreter.stack.popn_top_unchecked::<0>() };
    *top = val;
    ip
}

#[cold]
#[inline(never)]
fn calldataload_partial<M: MemoryTr, S: StackTr>(
    ip: Ip,
    input: &CallInput,
    memory: &M,
    stack: &mut S,
    offset: usize,
) -> Ip {
    let mut word = B256::ZERO;
    let bytes = input.as_bytes_memory(memory);
    if let Some(tail) = bytes.get(offset..) {
        let count = 32.min(tail.len());
        word[..count].copy_from_slice(&tail[..count]);
    }
    // SAFETY: caller checked `has_items(1)`.
    let ([], top) = unsafe { stack.popn_top_unchecked::<0>() };
    *top = word.into();
    ip
}

/// Implements the CALLDATASIZE instruction.
///
/// Pushes the size of input data onto the stack.
pub fn calldatasize<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, CALLDATASIZE);
    push!(interpreter, U256::from(interpreter.input.input().len()));
    ip
}

/// Implements the CALLVALUE instruction.
///
/// Pushes the value sent with the current call onto the stack.
pub fn callvalue<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, CALLVALUE);
    push!(interpreter, interpreter.input.call_value());
    ip
}

/// Implements the CALLDATACOPY instruction.
///
/// Copies input data to memory.
pub fn calldatacopy<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, CALLDATACOPY);
    popn!([memory_offset, data_offset, len], interpreter);
    let len = as_usize_or_fail!(interpreter, len);
    gas!(interpreter, host.gas_params().copy_cost(len));
    if len == 0 {
        return ip;
    }
    let memory_offset = as_usize_or_fail!(interpreter, memory_offset);
    resize_memory!(interpreter, host.gas_params(), memory_offset, len);

    let data_offset = as_usize_saturated!(data_offset);
    match interpreter.input.input() {
        CallInput::Bytes(bytes) => {
            interpreter
                .memory
                .set_data(memory_offset, data_offset, len, bytes.as_ref());
        }
        CallInput::SharedBuffer(range) => {
            interpreter
                .memory
                .set_data_from_global(memory_offset, data_offset, len, range.clone());
        }
    }
    ip
}

/// EIP-211: New opcodes: RETURNDATASIZE and RETURNDATACOPY
pub fn returndatasize<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, RETURNDATASIZE);
    check!(interpreter, BYZANTIUM);
    push!(interpreter, U256::from(interpreter.return_data.buffer().len()));
    ip
}

/// EIP-211: New opcodes: RETURNDATASIZE and RETURNDATACOPY
pub fn returndatacopy<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (mut interpreter, host) = context.split();
    static_gas!(interpreter, RETURNDATACOPY);
    check!(interpreter, BYZANTIUM);
    popn!([memory_offset, offset, len], interpreter);

    let len = as_usize_or_fail!(interpreter, len);
    let data_offset = as_usize_saturated!(offset);

    // Old legacy behavior is to panic if data_end is out of scope of return buffer.
    let data_end = data_offset.saturating_add(len);
    if data_end > interpreter.return_data.buffer().len() {
        return interpreter.halt(InstructionResult::OutOfOffset);
    }

    gas!(interpreter, host.gas_params().copy_cost(len));
    if len == 0 {
        return ip;
    }
    let memory_offset = as_usize_or_fail!(interpreter, memory_offset);
    resize_memory!(interpreter, host.gas_params(), memory_offset, len);

    // Note: This can't panic because we resized memory to fit.
    interpreter.memory.set_data(
        memory_offset,
        data_offset,
        len,
        interpreter.return_data.buffer(),
    );
    ip
}

/// Implements the GAS instruction.
///
/// Pushes the amount of remaining gas onto the stack.
/// Returns `gas_left` only (excluding the state gas reservoir) per EIP-8037.
/// On mainnet (no state gas), this is equivalent to returning `remaining`.
pub fn gas<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let mut interpreter = context.into_interpreter();
    static_gas!(interpreter, GAS);
    let remaining = interpreter.gas.remaining();
    push!(interpreter, U256::from(remaining));
    ip
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        host::DummyHost,
        instructions::instruction_table,
        interpreter::{ExtBytecode, HostPtr, ReturnDataImpl, RuntimeFlags, SharedMemory, Stack},
        Gas, Interpreter, InterpreterAction,
    };
    use bytecode::{opcode::*, Bytecode};
    use core::cell::Cell;
    use primitives::{hardfork::SpecId, Address, Bytes};

    struct AlternatingInputs {
        first: CallInput,
        second: CallInput,
        calls: Cell<usize>,
    }

    impl InputsTr for AlternatingInputs {
        fn target_address(&self) -> Address {
            Address::ZERO
        }
        fn bytecode_address(&self) -> Option<&Address> {
            None
        }
        fn caller_address(&self) -> Address {
            Address::ZERO
        }
        fn input(&self) -> &CallInput {
            let n = self.calls.get();
            self.calls.set(n + 1);
            if n == 0 {
                &self.first
            } else {
                &self.second
            }
        }
        fn call_value(&self) -> U256 {
            U256::ZERO
        }
    }

    struct AlternatingWire;

    impl InterpreterTypes for AlternatingWire {
        type Stack = Stack;
        type Memory = SharedMemory;
        type Bytecode = ExtBytecode;
        type ReturnData = ReturnDataImpl;
        type Input = AlternatingInputs;
        type RuntimeFlag = RuntimeFlags;
        type Extend = ();
        type Output = InterpreterAction;
    }

    #[test]
    fn calldataload_partial_uses_single_input_borrow() {
        let mut interpreter = Interpreter::<AlternatingWire> {
            bytecode: ExtBytecode::new(Bytecode::new_raw(Bytes::from_static(&[
                CALLDATALOAD,
                STOP,
            ]))),
            gas: Gas::new(100),
            stack: Stack::new(),
            return_data: ReturnDataImpl::default(),
            memory: SharedMemory::new(),
            input: AlternatingInputs {
                first: CallInput::Bytes(Bytes::from_static(&[0xab, 0xcd])),
                second: CallInput::Bytes(Bytes::new()),
                calls: Cell::new(0),
            },
            runtime_flag: RuntimeFlags {
                is_static: false,
                spec_id: SpecId::AMSTERDAM,
            },
            extend: (),
            #[cfg(feature = "push-jump-fusion")]
            fuse_push_jumps: 0,
            host: HostPtr::null(),
        };
        assert!(interpreter.stack.push(U256::from(1)));

        let table = instruction_table::<AlternatingWire, DummyHost>();
        let action = interpreter.run_plain(&table, &mut DummyHost::default());

        assert_eq!(action.instruction_result(), Some(InstructionResult::Stop));
        assert_eq!(interpreter.input.calls.get(), 1);
        let mut expected = [0_u8; 32];
        expected[0] = 0xcd;
        assert_eq!(interpreter.stack.data(), &[U256::from_be_bytes(expected)]);
    }
}
