//! Opcode kernels shared by ordinary and locally cached gas paths.
//!
//! Pure kernels never call the host or yield. Memory expansion synchronizes
//! before consulting host gas parameters. Cached failures synchronize gas
//! before the ordinary halt helper builds its action. All other instructions
//! execute with canonical gas and reload the local value on return.

use crate::{
    interpreter_types::{
        InputsTr, InterpreterTypes, Jumps, MemoryTr, ReturnData, RuntimeFlag, StackTr,
    },
    InstructionContext, InstructionResult, Interpreter, Ip,
};
use core::ptr;
use primitives::{hardfork::SpecId, B256, U256};

/// Private control result exposes the known-success path to loop optimization.
/// Ordinary instruction functions still return precisely the original pointer.
pub(crate) enum Flow {
    Continue(Ip),
    Halt(Ip),
}

impl Flow {
    #[inline(always)]
    pub(crate) fn from_ip(ip: Ip) -> Self {
        if ip.is_null() {
            Self::Halt(ip)
        } else {
            Self::Continue(ip)
        }
    }

    /// The same result for a loop that carries the address after the next opcode
    /// in place of the address of the opcode: a continuation moves one byte on, a
    /// halt is unchanged.
    #[inline(always)]
    pub(crate) fn past_opcode(self) -> Self {
        match self {
            // The address is used only to read the byte before it and as the
            // instruction pointer the next kernel receives, as `ip.add(1)` was.
            Self::Continue(ip) => Self::Continue(ip.wrapping_add(1)),
            halt @ Self::Halt(_) => halt,
        }
    }

    #[inline(always)]
    pub(crate) fn into_ip(self) -> Ip {
        match self {
            Self::Continue(ip) | Self::Halt(ip) => ip,
        }
    }
}

macro_rules! charge {
    ($context:ident, $remaining:ident, $opcode:ident) => {
        const OPCODE: u8 = crate::bytecode::opcode::$opcode;
        const COST: u64 = super::static_gas(OPCODE, SpecId::FRONTIER);
        const {
            assert!(super::static_gas_is_spec_independent(OPCODE));
            assert!(COST <= i64::MAX as u64);
        };
        // Entry and every fallback reload admit only nonnegative signed budgets.
        // A wrapped subtraction is therefore negative exactly on out-of-gas.
        if LOCAL {
            *$remaining = crate::gas::sub_const::<COST>(*$remaining);
            if (*$remaining as i64) < 0 {
                // halt_oog spends the budget before capturing it.
                $context.interpreter.gas.set_remaining(0);
                return Flow::Halt($context.interpreter.halt_oog());
            }
        } else {
            if $context.interpreter.gas.record_static_cost::<COST>() {
                return Flow::Halt($context.interpreter.halt_oog());
            }
        }
    };
}

#[inline(always)]
fn fail<const LOCAL: bool, W: InterpreterTypes>(
    interpreter: &mut Interpreter<W>,
    remaining: u64,
    result: InstructionResult,
) -> Flow {
    if LOCAL {
        interpreter.gas.set_remaining(remaining);
    }
    Flow::Halt(interpreter.halt(result))
}

macro_rules! binary {
    ($name:ident, $opcode:ident, $operation:expr $(, $spec:ident)?) => {
        #[inline(always)]
        pub(crate) fn $name<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
            ip: Ip,
            context: InstructionContext<'_, H, W>,
            remaining: &mut u64,
            stack: Option<&mut W::Stack>,
        ) -> Flow {
            charge!(context, remaining, $opcode);
            $(if !context.interpreter.runtime_flag.spec_id().is_enabled_in(SpecId::$spec) {
                return fail::<LOCAL, _>(context.interpreter, *remaining, InstructionResult::NotActivated);
            })?
            let Some(([a], top)) = stack.unwrap_or(&mut context.interpreter.stack).popn_top::<1>() else {
                return fail::<LOCAL, _>(context.interpreter, *remaining, InstructionResult::StackUnderflow);
            };
            ($operation)(a, top);
            Flow::Continue(ip)
        }
    };
}

binary!(add, ADD, |a: U256, b: &mut U256| {
    super::arithmetic::add_word(a, b)
});
binary!(sub, SUB, |a: U256, b: &mut U256| {
    super::arithmetic::sub_word(a, b)
});
binary!(mul, MUL, |a: U256, b: &mut U256| *b =
    super::arithmetic::mul_word(a, *b));
binary!(div, DIV, |a: U256, b: &mut U256| {
    super::arithmetic::div_word(a, b)
});
binary!(lt, LT, |a: U256, b: &mut U256| *b =
    U256::from(super::bitwise::less_word(&a, b)));
binary!(gt, GT, |a: U256, b: &mut U256| *b =
    U256::from(super::bitwise::less_word(b, &a)));
binary!(eq, EQ, |a: U256, b: &mut U256| *b =
    U256::from(super::bitwise::equal_word(&a, b)));
binary!(bitand, AND, |a: U256, b: &mut U256| *b = a & *b);
binary!(bitor, OR, |a: U256, b: &mut U256| *b = a | *b);
binary!(bitxor, XOR, |a: U256, b: &mut U256| *b = a ^ *b);
binary!(slt, SLT, |a: U256, b: &mut U256| *b =
    U256::from(super::bitwise::signed_less_word(&a, b)));
binary!(sgt, SGT, |a: U256, b: &mut U256| *b =
    U256::from(super::bitwise::signed_less_word(b, &a)));
binary!(
    shl,
    SHL,
    |a: U256, b: &mut U256| *b = super::bitwise::shift_word::<true>(*b, as_usize_saturated!(a)),
    CONSTANTINOPLE
);
binary!(
    shr,
    SHR,
    |a: U256, b: &mut U256| *b = super::bitwise::shift_word::<false>(*b, as_usize_saturated!(a)),
    CONSTANTINOPLE
);

macro_rules! unary {
    ($name:ident, $opcode:ident, $operation:expr) => {
        #[inline(always)]
        pub(crate) fn $name<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
            ip: Ip,
            context: InstructionContext<'_, H, W>,
            remaining: &mut u64,
            stack: Option<&mut W::Stack>,
        ) -> Flow {
            charge!(context, remaining, $opcode);
            let Some(([], top)) = stack
                .unwrap_or(&mut context.interpreter.stack)
                .popn_top::<0>()
            else {
                return fail::<LOCAL, _>(
                    context.interpreter,
                    *remaining,
                    InstructionResult::StackUnderflow,
                );
            };
            *top = ($operation)(*top);
            Flow::Continue(ip)
        }
    };
}

unary!(iszero, ISZERO, |a: U256| U256::from(
    super::bitwise::zero_word(&a)
));
unary!(not, NOT, |a: U256| !a);

#[inline(always)]
pub(crate) fn pop<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, POP);
    if stack
        .unwrap_or(&mut context.interpreter.stack)
        .popn::<1>()
        .is_none()
    {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackUnderflow,
        );
    }
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn push0<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, PUSH0);
    if !context
        .interpreter
        .runtime_flag
        .spec_id()
        .is_enabled_in(SpecId::SHANGHAI)
    {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::NotActivated,
        );
    }
    if !stack
        .unwrap_or(&mut context.interpreter.stack)
        .push(U256::ZERO)
    {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackOverflow,
        );
    }
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn push<const N: usize, const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, PUSH1);
    // SAFETY: identical analysed-bytecode padding contract to stack::push.
    let value = unsafe { crate::interpreter::words::read_be_immediate::<N>(ip) };
    if !stack.unwrap_or(&mut context.interpreter.stack).push(value) {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackOverflow,
        );
    }
    // SAFETY: the immediate lies in the same padded bytecode allocation.
    Flow::Continue(unsafe { ip.add(N) })
}

#[inline(always)]
pub(crate) fn dup<const N: usize, const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, DUP1);
    if !stack.unwrap_or(&mut context.interpreter.stack).dup(N) {
        // Preserve the original DUP handler's result for both bounds failures.
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackOverflow,
        );
    }
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn swap<const N: usize, const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, SWAP1);
    assert!(N != 0);
    if !stack
        .unwrap_or(&mut context.interpreter.stack)
        .exchange(0, N)
    {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackUnderflow,
        );
    }
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn jumpdest<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    _stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, JUMPDEST);
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn jump<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    _ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, JUMP);
    let Some([target]) = stack.unwrap_or(&mut context.interpreter.stack).popn::<1>() else {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackUnderflow,
        );
    };
    jump_to::<LOCAL, _>(context.interpreter, *remaining, target)
}

#[inline(always)]
pub(crate) fn jumpi<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, JUMPI);
    let Some([target, condition]) = stack.unwrap_or(&mut context.interpreter.stack).popn::<2>()
    else {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackUnderflow,
        );
    };
    if super::bitwise::zero_word(&condition) {
        Flow::Continue(ip)
    } else {
        jump_to::<LOCAL, _>(context.interpreter, *remaining, target)
    }
}

#[inline(always)]
fn jump_to<const LOCAL: bool, W: InterpreterTypes>(
    interpreter: &mut Interpreter<W>,
    remaining: u64,
    target: U256,
) -> Flow {
    let target = as_usize_saturated!(target);
    if !interpreter.bytecode.is_valid_legacy_jump(target) {
        return fail::<LOCAL, _>(interpreter, remaining, InstructionResult::InvalidJump);
    }
    Flow::from_ip(interpreter.bytecode.jump_target(target))
}

const PUSH2_JUMP_COST: u64 = super::static_gas(crate::bytecode::opcode::PUSH2, SpecId::FRONTIER)
    + super::static_gas(crate::bytecode::opcode::JUMP, SpecId::FRONTIER);
const PUSH2_JUMPI_COST: u64 = super::static_gas(crate::bytecode::opcode::PUSH2, SpecId::FRONTIER)
    + super::static_gas(crate::bytecode::opcode::JUMPI, SpecId::FRONTIER);
const JUMPDEST_COST: u64 = super::static_gas(crate::bytecode::opcode::JUMPDEST, SpecId::FRONTIER);
const _: () = assert!(
    super::static_gas_is_spec_independent(crate::bytecode::opcode::PUSH2)
        && super::static_gas_is_spec_independent(crate::bytecode::opcode::JUMP)
        && super::static_gas_is_spec_independent(crate::bytecode::opcode::JUMPI)
        && super::static_gas_is_spec_independent(crate::bytecode::opcode::JUMPDEST)
        && PUSH2_JUMP_COST <= i64::MAX as u64
        && PUSH2_JUMPI_COST <= i64::MAX as u64
        && JUMPDEST_COST <= i64::MAX as u64
);

/// PUSH2 and a following JUMP or JUMPI as one step of the locally cached loop.
///
/// `ip` points at the two immediates of the PUSH2. The step is taken only when the
/// push, the jump and, for a taken jump, the destination would all succeed one by
/// one; it then leaves exactly their gas, stack and continuation. In every other
/// case it returns `None` with nothing changed, and the ordinary kernels run and
/// report the fault in their usual order.
#[inline(always)]
pub(crate) fn push2_jump<W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: &mut W::Stack,
) -> Option<Flow> {
    use crate::bytecode::opcode::{JUMP, JUMPI};
    // SAFETY: analysed bytecode holds the immediates of every instruction and one
    // more byte after them (the padding contract stated in `fusion.rs`).
    let successor = unsafe { *ip.add(2) };
    let conditional = successor == JUMPI;
    if !(conditional || successor == JUMP) || !stack.push_then_pop_is_unobservable() {
        return None;
    }
    // The pushed word is the jump target; the condition lies under it, on top now.
    let (taken, after_jump) = if conditional {
        let condition = stack.data().last()?;
        (
            !super::bitwise::zero_word(condition),
            crate::gas::sub_const::<PUSH2_JUMPI_COST>(*remaining),
        )
    } else {
        (true, crate::gas::sub_const::<PUSH2_JUMP_COST>(*remaining))
    };
    // The loop admits only nonnegative signed budgets, so negative means the
    // push or the jump would run out of gas.
    if (after_jump as i64) < 0 {
        return None;
    }
    if !taken {
        let popped = stack.popn::<1>();
        debug_assert!(popped.is_some());
        *remaining = after_jump;
        // SAFETY: `ip.add(2)` is the JUMPI read above, so one more byte follows it.
        return Some(Flow::Continue(unsafe { ip.add(3) }));
    }
    // SAFETY: the two immediates of this PUSH2.
    let offset = unsafe { ((*ip as usize) << 8) | (*ip.add(1) as usize) };
    if !context.interpreter.bytecode.is_valid_legacy_jump(offset) {
        return None;
    }
    let after_dest = crate::gas::sub_const::<JUMPDEST_COST>(after_jump);
    if (after_dest as i64) < 0 {
        return None;
    }
    if conditional {
        let popped = stack.popn::<1>();
        debug_assert!(popped.is_some());
    }
    *remaining = after_dest;
    let target = context.interpreter.bytecode.jump_target(offset);
    // SAFETY: `target` is a JUMPDEST the jump table accepted; one more byte follows it.
    Some(Flow::Continue(unsafe { target.add(1) }))
}

const ISZERO_PUSH2_JUMPI_COST: u64 =
    super::static_gas(crate::bytecode::opcode::ISZERO, SpecId::FRONTIER) + PUSH2_JUMPI_COST;
const _: () = assert!(
    super::static_gas_is_spec_independent(crate::bytecode::opcode::ISZERO)
        && ISZERO_PUSH2_JUMPI_COST <= i64::MAX as u64
);

/// ISZERO and a following PUSH2 and JUMPI as one step of the locally cached loop.
///
/// `ip` points at the byte after the ISZERO. The step is taken only when the test,
/// the push, the jump and, for a taken jump, the destination would all succeed one
/// by one; it then leaves exactly their gas, their continuation and the stack they
/// leave (the tested word popped; the word the ISZERO would have written over it is
/// above the top and never read). In every other case it returns `None` with nothing
/// changed, and the ordinary kernels run and report the fault in their usual order.
#[inline(always)]
pub(crate) fn iszero_push2_jumpi<W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: &mut W::Stack,
) -> Option<Flow> {
    use crate::bytecode::opcode::{JUMPI, PUSH2};
    // SAFETY: ISZERO is not a final STOP, so analysed bytecode holds the byte after
    // it; when that byte is a PUSH2 it holds the two immediates and one more byte
    // (the padding contract stated in `fusion.rs`).
    let shape = unsafe { *ip == PUSH2 && *ip.add(3) == JUMPI };
    if !shape || !stack.push_then_pop_is_unobservable() {
        return None;
    }
    // ISZERO leaves one exactly when the word is zero, and JUMPI then jumps.
    let taken = super::bitwise::zero_word(stack.data().last()?);
    // The loop admits only nonnegative signed budgets, so negative means the
    // test, the push or the jump would run out of gas.
    let after_jump = crate::gas::sub_const::<ISZERO_PUSH2_JUMPI_COST>(*remaining);
    if (after_jump as i64) < 0 {
        return None;
    }
    if !taken {
        let popped = stack.popn::<1>();
        debug_assert!(popped.is_some());
        *remaining = after_jump;
        // SAFETY: `ip.add(3)` is the JUMPI read above, so one more byte follows it.
        return Some(Flow::Continue(unsafe { ip.add(4) }));
    }
    // SAFETY: the two immediates of the PUSH2 at `ip`.
    let offset = unsafe { ((*ip.add(1) as usize) << 8) | (*ip.add(2) as usize) };
    if !context.interpreter.bytecode.is_valid_legacy_jump(offset) {
        return None;
    }
    let after_dest = crate::gas::sub_const::<JUMPDEST_COST>(after_jump);
    if (after_dest as i64) < 0 {
        return None;
    }
    let popped = stack.popn::<1>();
    debug_assert!(popped.is_some());
    *remaining = after_dest;
    let target = context.interpreter.bytecode.jump_target(offset);
    // SAFETY: `target` is a JUMPDEST the jump table accepted; one more byte follows it.
    Some(Flow::Continue(unsafe { target.add(1) }))
}

#[inline(always)]
pub(crate) fn caller<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, CALLER);
    let caller = context.interpreter.input.caller_address();
    let value = crate::interpreter::words::u256_from_be20(&caller.0 .0);
    if !stack.unwrap_or(&mut context.interpreter.stack).push(value) {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackOverflow,
        );
    }
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn callvalue<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, CALLVALUE);
    let value = context.interpreter.input.call_value();
    if !stack.unwrap_or(&mut context.interpreter.stack).push(value) {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackOverflow,
        );
    }
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn calldatasize<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, CALLDATASIZE);
    let value = U256::from(context.interpreter.input.input().len());
    if !stack.unwrap_or(&mut context.interpreter.stack).push(value) {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackOverflow,
        );
    }
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn returndatasize<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, RETURNDATASIZE);
    if !context
        .interpreter
        .runtime_flag
        .spec_id()
        .is_enabled_in(SpecId::BYZANTIUM)
    {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::NotActivated,
        );
    }
    let value = U256::from(context.interpreter.return_data.buffer().len());
    if !stack.unwrap_or(&mut context.interpreter.stack).push(value) {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackOverflow,
        );
    }
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn gas<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, GAS);
    let value = if LOCAL {
        *remaining
    } else {
        context.interpreter.gas.remaining()
    };
    let value = U256::from(value);
    if !stack.unwrap_or(&mut context.interpreter.stack).push(value) {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackOverflow,
        );
    }
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn calldataload<const LOCAL: bool, W: InterpreterTypes, H: ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, CALLDATALOAD);
    let Some(([], offset_ptr)) = stack
        .unwrap_or(&mut context.interpreter.stack)
        .popn_top::<0>()
    else {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackUnderflow,
        );
    };
    let mut word = B256::ZERO;
    let offset = as_usize_saturated!(*offset_ptr);
    let input = context.interpreter.input.input();
    let input_len = input.len();
    if offset < input_len {
        let input = &*input.as_bytes_memory(&context.interpreter.memory);
        if offset + 32 <= input_len {
            // Word-wise (see interpreter::words).
            *offset_ptr = crate::interpreter::words::read_u256_be(input, offset);
            return Flow::Continue(ip);
        }
        let count = 32.min(input_len - offset);
        // SAFETY: `count` is bounded by the calldata length.
        // This is `word[..count].copy_from_slice(input[offset..offset + count])`, written using
        // raw pointers as apparently the compiler cannot optimize the slice version, and using
        // `get_unchecked` twice is uglier.
        unsafe { ptr::copy_nonoverlapping(input.as_ptr().add(offset), word.as_mut_ptr(), count) };
    }
    *offset_ptr = crate::interpreter::words::u256_from_be32(&word.0);
    Flow::Continue(ip)
}

macro_rules! memory_offset {
    ($context:ident, $remaining:ident, $value:expr) => {{
        let words = $value.as_limbs();
        if (words[0] > usize::MAX as u64) | (words[1] != 0) | (words[2] != 0) | (words[3] != 0) {
            return fail::<LOCAL, _>(
                $context.interpreter,
                *$remaining,
                InstructionResult::InvalidOperandOOG,
            );
        }
        words[0] as usize
    }};
}

macro_rules! memory_resize {
    ($context:ident, $remaining:ident, $offset:ident) => {
        let result = if LOCAL {
            crate::interpreter::resize_memory_cached(
                &mut $context.interpreter.gas,
                &mut $context.interpreter.memory,
                $context.host,
                $remaining,
                $offset,
                32,
            )
        } else {
            crate::interpreter::resize_memory(
                &mut $context.interpreter.gas,
                &mut $context.interpreter.memory,
                $context.host.gas_params(),
                $offset,
                32,
            )
        };
        if let Err(result) = result {
            return fail::<LOCAL, _>($context.interpreter, *$remaining, result);
        }
    };
}

#[inline(always)]
pub(crate) fn mload<const LOCAL: bool, W: InterpreterTypes, H: context_interface::Host + ?Sized>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, MLOAD);
    let Some(([], top)) = stack
        .unwrap_or(&mut context.interpreter.stack)
        .popn_top::<0>()
    else {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackUnderflow,
        );
    };
    let offset = memory_offset!(context, remaining, top);
    memory_resize!(context, remaining, offset);
    *top = context.interpreter.memory.get_u256(offset);
    Flow::Continue(ip)
}

#[inline(always)]
pub(crate) fn mstore<
    const LOCAL: bool,
    W: InterpreterTypes,
    H: context_interface::Host + ?Sized,
>(
    ip: Ip,
    context: InstructionContext<'_, H, W>,
    remaining: &mut u64,
    stack: Option<&mut W::Stack>,
) -> Flow {
    charge!(context, remaining, MSTORE);
    let Some([offset, value]) = stack.unwrap_or(&mut context.interpreter.stack).popn::<2>() else {
        return fail::<LOCAL, _>(
            context.interpreter,
            *remaining,
            InstructionResult::StackUnderflow,
        );
    };
    let offset = memory_offset!(context, remaining, offset);
    memory_resize!(context, remaining, offset);
    context.interpreter.memory.set_u256(offset, value);
    Flow::Continue(ip)
}

const SELECTOR_MISS_COST: u64 = super::static_gas(crate::bytecode::opcode::DUP1, SpecId::FRONTIER)
    + super::static_gas(crate::bytecode::opcode::PUSH4, SpecId::FRONTIER)
    + super::static_gas(crate::bytecode::opcode::EQ, SpecId::FRONTIER)
    + PUSH2_JUMPI_COST;
const _: () = assert!(
    super::static_gas_is_spec_independent(crate::bytecode::opcode::DUP1)
        && super::static_gas_is_spec_independent(crate::bytecode::opcode::PUSH4)
        && super::static_gas_is_spec_independent(crate::bytecode::opcode::EQ)
        && SELECTOR_MISS_COST <= i64::MAX as u64
);

/// A selector comparison that misses, DUP1 PUSH4 EQ PUSH2 JUMPI with the top word
/// different from the pushed four bytes, as one step of the locally cached loop.
///
/// `ip` points at the byte after the DUP1. The step is taken only when the five
/// instructions would all succeed one by one and the jump is not taken; they then
/// leave the stack as it was (both pushed words are popped again), and the step
/// leaves exactly their gas and continuation. In every other case, a comparison
/// that hits among them, it returns `None` with nothing changed, and the ordinary
/// kernels run and report any fault in their usual order.
#[inline(always)]
pub(crate) fn selector_miss<S: StackTr>(ip: Ip, remaining: &mut u64, stack: &S) -> Option<Flow> {
    use crate::bytecode::opcode::{EQ, JUMPI, PUSH2, PUSH4};
    // SAFETY: DUP1 is not a final STOP, so analysed bytecode holds the byte after it.
    // Each later byte is read only after the instruction before it was found: a PUSH4
    // has its four immediates and one more byte, an EQ one more byte, a PUSH2 its two
    // immediates and one more byte (the padding contract stated in `fusion.rs`).
    let shape =
        unsafe { *ip == PUSH4 && *ip.add(5) == EQ && *ip.add(6) == PUSH2 && *ip.add(9) == JUMPI };
    if !shape || !stack.two_pushes_then_pops_are_unobservable() {
        return None;
    }
    // DUP1 needs the top word. EQ compares it with the pushed word, whose three high
    // limbs are zero.
    let top = stack.data().last()?.as_limbs();
    // SAFETY: the four immediates of the PUSH4 at `ip`.
    let selector = unsafe {
        (u64::from(*ip.add(1)) << 24)
            | (u64::from(*ip.add(2)) << 16)
            | (u64::from(*ip.add(3)) << 8)
            | u64::from(*ip.add(4))
    };
    if top[0] == selector && (top[1] | top[2] | top[3]) == 0 {
        return None;
    }
    // The loop admits only nonnegative signed budgets, so negative means one of
    // the five instructions would run out of gas.
    let after_jump = crate::gas::sub_const::<SELECTOR_MISS_COST>(*remaining);
    if (after_jump as i64) < 0 {
        return None;
    }
    *remaining = after_jump;
    // SAFETY: `ip.add(9)` is the JUMPI read above, so one more byte follows it.
    Some(Flow::Continue(unsafe { ip.add(10) }))
}
