use crate::interpreter_types::{InterpreterTypes, MemoryTr, RuntimeFlag, StackTr};
use context_interface::Host;
use core::cmp::max;
use primitives::U256;

use crate::{InstructionContext, Ip};

/// Implements the MLOAD instruction.
///
/// Loads a 32-byte word from memory.
#[inline(always)]
pub fn mload<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, MLOAD);
    if !context.interpreter.stack.has_items(1) {
        return context.interpreter.halt_underflow();
    }
    // SAFETY: `has_items(1)` checked above.
    let top = unsafe { context.interpreter.stack.peek_unchecked(0) };
    let offset = as_usize_or_fail!(context.interpreter, top);
    if !crate::interpreter::memory_fits_word(
        &context.interpreter.gas,
        &context.interpreter.memory,
        offset,
    ) {
        return mload_resize(ip, context, offset);
    }
    let val = context.interpreter.memory.get_u256(offset);
    // SAFETY: `has_items(1)` checked above and the stack has not been modified.
    let ([], top) = unsafe { context.interpreter.stack.popn_top_unchecked::<0>() };
    *top = val;
    ip
}

#[cold]
#[inline(never)]
fn mload_resize<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
    offset: usize,
) -> Ip {
    let (interpreter, host) = context.split();
    resize_memory!(interpreter, host.gas_params(), offset, 32);
    // SAFETY: caller checked `has_items(1)`.
    let ([], top) = unsafe { interpreter.stack.popn_top_unchecked::<0>() };
    *top = interpreter.memory.get_u256(offset);
    ip
}

/// Implements the MSTORE instruction.
///
/// Stores a 32-byte word to memory.
#[inline(always)]
pub fn mstore<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, MSTORE);
    if !context.interpreter.stack.has_items(2) {
        return context.interpreter.halt_underflow();
    }
    // SAFETY: `has_items(2)` checked above.
    let offset_word = unsafe { context.interpreter.stack.peek_unchecked(0) };
    let limbs = offset_word.as_limbs();
    if (limbs[0] > usize::MAX as u64) | (limbs[1] != 0) | (limbs[2] != 0) | (limbs[3] != 0) {
        let _ = context.interpreter.stack.popn::<2>();
        return context
            .interpreter
            .halt(crate::InstructionResult::InvalidOperandOOG);
    }
    let offset = limbs[0] as usize;
    if !crate::interpreter::memory_fits_word(
        &context.interpreter.gas,
        &context.interpreter.memory,
        offset,
    ) {
        return mstore_resize(ip, context, offset);
    }
    // SAFETY: `has_items(2)` checked above and the stack has not been modified.
    let [_, value] = unsafe { context.interpreter.stack.popn::<2>().unwrap_unchecked() };
    context.interpreter.memory.set_u256(offset, value);
    ip
}

#[cold]
#[inline(never)]
fn mstore_resize<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
    offset: usize,
) -> Ip {
    let (interpreter, host) = context.split();
    // SAFETY: caller checked `has_items(2)`.
    let [_, value] = unsafe { interpreter.stack.popn::<2>().unwrap_unchecked() };
    resize_memory!(interpreter, host.gas_params(), offset, 32);
    interpreter.memory.set_u256(offset, value);
    ip
}

/// Implements the MSTORE8 instruction.
///
/// Stores a single byte to memory.
pub fn mstore8<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, MSTORE8);
    if !context.interpreter.stack.has_items(2) {
        return context.interpreter.halt_underflow();
    }
    // SAFETY: `has_items(2)` checked above.
    let offset_word = unsafe { context.interpreter.stack.peek_unchecked(0) };
    let limbs = offset_word.as_limbs();
    if (limbs[0] > usize::MAX as u64) | (limbs[1] != 0) | (limbs[2] != 0) | (limbs[3] != 0) {
        let _ = context.interpreter.stack.popn::<2>();
        return context
            .interpreter
            .halt(crate::InstructionResult::InvalidOperandOOG);
    }
    let offset = limbs[0] as usize;
    if !crate::interpreter::memory_fits_byte(
        &context.interpreter.gas,
        &context.interpreter.memory,
        offset,
    ) {
        return mstore8_resize(ip, context, offset);
    }
    // SAFETY: `has_items(2)` checked above and the stack has not been modified.
    let [_, value] = unsafe { context.interpreter.stack.popn::<2>().unwrap_unchecked() };
    context.interpreter.memory.set(offset, &[value.byte(0)]);
    ip
}

#[cold]
#[inline(never)]
fn mstore8_resize<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
    offset: usize,
) -> Ip {
    let (interpreter, host) = context.split();
    // SAFETY: caller checked `stack.len() >= 2`.
    let [_, value] = unsafe { interpreter.stack.popn::<2>().unwrap_unchecked() };
    resize_memory!(interpreter, host.gas_params(), offset, 1);
    interpreter.memory.set(offset, &[value.byte(0)]);
    ip
}

/// Implements the MSIZE instruction.
///
/// Gets the size of active memory in bytes.
pub fn msize<WIRE: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    static_gas!(context.interpreter, MSIZE);
    push!(
        context.interpreter,
        U256::from(context.interpreter.memory.size())
    );
    ip
}

/// Implements the MCOPY instruction.
///
/// EIP-5656: Memory copying instruction that copies memory from one location to another.
pub fn mcopy<WIRE: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, WIRE>,
) -> Ip {
    let (interpreter, host) = context.split();
    static_gas!(interpreter, MCOPY);
    check!(interpreter, CANCUN);
    popn!([dst, src, len], interpreter);

    // Into usize or fail
    let len = as_usize_or_fail!(interpreter, len);
    // Deduce gas
    gas!(interpreter, host.gas_params().mcopy_cost(len));

    if len == 0 {
        return ip;
    }

    let dst = as_usize_or_fail!(interpreter, dst);
    let src = as_usize_or_fail!(interpreter, src);
    // Resize memory
    resize_memory!(interpreter, host.gas_params(), max(dst, src), len);
    // Copy memory in place
    interpreter.memory.copy(dst, src, len);
    ip
}
