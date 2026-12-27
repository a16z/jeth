//! Bounds behind the `SAFETY` comments below. A handler runs for an opcode at an instruction
//! start of the bytecode analysis: the frame entry, a fall-through, or a destination the jump
//! table accepts (DUPN, SWAPN and EXCHANGE halt on an immediate in 0x5b..=0x7f, so the byte they
//! skip is never one the analysis reads as a JUMPDEST or a PUSH). The analysed buffer holds every
//! instruction's immediates and one more byte after every instruction other than a final STOP:
//! `analyze_legacy` in revm-bytecode pads it so, and jeth-core's code library embeds that output
//! (`embedded_entries_match_revm_analysis`).
use super::{bitwise, control, stack, InstructionTable};
use crate::{
    interpreter_types::{InterpreterTypes, Jumps, StackTr},
    Host, InstructionContext, Ip,
};
use bytecode::opcode::{EQ, GT, ISZERO, JUMP, JUMPDEST, JUMPI, LT, PUSH2, PUSH4};
use primitives::hardfork::SpecId;

const PUSH_COST: u64 = super::static_gas(PUSH2, SpecId::FRONTIER);
const JUMP_COST: u64 = super::static_gas(JUMP, SpecId::FRONTIER);
const JUMPI_COST: u64 = super::static_gas(JUMPI, SpecId::FRONTIER);
const DEST_COST: u64 = super::static_gas(JUMPDEST, SpecId::FRONTIER);
const TEST_COST: u64 = super::static_gas(ISZERO, SpecId::FRONTIER);
const _: () = assert!(
    super::static_gas_is_spec_independent(PUSH2)
        && super::static_gas_is_spec_independent(PUSH4)
        && super::static_gas_is_spec_independent(JUMP)
        && super::static_gas_is_spec_independent(JUMPI)
        && super::static_gas_is_spec_independent(JUMPDEST)
        && super::static_gas_is_spec_independent(ISZERO)
        && super::static_gas_is_spec_independent(EQ)
        && super::static_gas_is_spec_independent(LT)
        && super::static_gas_is_spec_independent(GT)
        && super::static_gas(PUSH4, SpecId::FRONTIER) == PUSH_COST
        && super::static_gas(EQ, SpecId::FRONTIER) == TEST_COST
        && super::static_gas(LT, SpecId::FRONTIER) == TEST_COST
        && super::static_gas(GT, SpecId::FRONTIER) == TEST_COST
);

/// Stock handlers in the nine slots a fused sequence runs or skips. Nothing checks the other 247:
/// a custom handler there that calls the default PUSH2, PUSH4, ISZERO, EQ, LT or GT entry still
/// reaches a fused handler and gets the state after the jump, so it has to call the underlying
/// unfused handler itself.
///
/// The comparisons are by address, so no compared handler may be `#[inline(always)]`: rustc
/// gives such a function a copy in each codegen unit that refers to it, and wherever the table
/// and this function hold different copies the gate is false and nothing fuses.
pub(crate) fn matches<W: InterpreterTypes, H: Host + ?Sized>(
    table: &InstructionTable<W, H>,
) -> bool {
    let jump: fn(Ip, InstructionContext<'_, H, W>) -> Ip = control::jump;
    let jumpi: fn(Ip, InstructionContext<'_, H, W>) -> Ip = control::jumpi;
    let dest: fn(Ip, InstructionContext<'_, H, W>) -> Ip = control::jumpdest;
    let push2_fn: fn(Ip, InstructionContext<'_, H, W>) -> Ip = push2;
    let push4_fn: fn(Ip, InstructionContext<'_, H, W>) -> Ip = push4;
    let iszero: fn(Ip, InstructionContext<'_, H, W>) -> Ip = test_jump::<false, _, _>;
    let eq: fn(Ip, InstructionContext<'_, H, W>) -> Ip = test_jump::<true, _, _>;
    let lt: fn(Ip, InstructionContext<'_, H, W>) -> Ip = cmp_jump::<false, _, _>;
    let gt: fn(Ip, InstructionContext<'_, H, W>) -> Ip = cmp_jump::<true, _, _>;
    core::ptr::fn_addr_eq(table[JUMP as usize].fn_, jump)
        && core::ptr::fn_addr_eq(table[JUMPI as usize].fn_, jumpi)
        && core::ptr::fn_addr_eq(table[JUMPDEST as usize].fn_, dest)
        && core::ptr::fn_addr_eq(table[PUSH2 as usize].fn_, push2_fn)
        && core::ptr::fn_addr_eq(table[PUSH4 as usize].fn_, push4_fn)
        && core::ptr::fn_addr_eq(table[ISZERO as usize].fn_, iszero)
        && core::ptr::fn_addr_eq(table[EQ as usize].fn_, eq)
        && core::ptr::fn_addr_eq(table[LT as usize].fn_, lt)
        && core::ptr::fn_addr_eq(table[GT as usize].fn_, gt)
}

#[inline(always)]
fn finish_cond_jump<
    const FALLTHROUGH_COST: u64,
    const TAKEN_COST: u64,
    W: InterpreterTypes,
>(
    interpreter: &mut crate::InterpreterMut<'_, W>,
    push2_imm_ip: Ip,
    fallthrough_ip: Ip,
    taken: bool,
    discard: usize,
) -> Option<Ip> {
    let target = if taken {
        // SAFETY: caller verified the PUSH2 opcode immediately precedes `push2_imm_ip`.
        let offset = unsafe { ((*push2_imm_ip as usize) << 8) | (*push2_imm_ip.add(1) as usize) };
        if !interpreter.bytecode.is_valid_legacy_jump(offset) {
            return None;
        }
        Some(interpreter.bytecode.jump_target(offset))
    } else {
        None
    };
    let failed = if taken {
        interpreter.gas.record_static_cost::<TAKEN_COST>()
    } else {
        interpreter.gas.record_static_cost::<FALLTHROUGH_COST>()
    };
    if failed {
        return None;
    }
    // SAFETY: caller verified `interpreter.stack.has_items(discard)`.
    unsafe { interpreter.stack.discard_unchecked(discard) };
    if let Some(target) = target {
        // SAFETY: `target` is a JUMPDEST the jump table accepted, so one more byte follows it.
        Some(unsafe { target.add(1) })
    } else {
        Some(fallthrough_ip)
    }
}

pub(crate) fn test_jump<const EQUAL: bool, W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    mut context: InstructionContext<'_, H, W>,
) -> Ip {
    #[inline(always)]
    fn fallback<const EQ: bool, W: InterpreterTypes, H: Host + ?Sized>(
        ip: Ip,
        context: InstructionContext<'_, H, W>,
    ) -> Ip {
        if EQ {
            bitwise::eq(ip, context)
        } else {
            bitwise::iszero(ip, context)
        }
    }
    let mut interpreter = context.interpreter();
    if *interpreter.fuse_push_jumps == 0
        || !interpreter.stack.can_elide_test_result()
        // SAFETY: ISZERO and EQ are not STOP, so the byte at `ip` is in the buffer. `ip.add(3)` is
        // read only when that byte is PUSH2, whose two immediates and following byte are too.
        || unsafe { *ip != PUSH2 || *ip.add(3) != JUMPI }
        || !interpreter.stack.can_elide_push_pop()
    {
        return fallback::<EQUAL, _, _>(ip, context);
    }
    let pops = if EQUAL { 2 } else { 1 };
    if !interpreter.stack.has_items(pops) {
        return fallback::<EQUAL, _, _>(ip, context);
    }
    // SAFETY: `has_items(pops)` checked above.
    let taken = unsafe {
        let top = interpreter.stack.peek_unchecked(0);
        if EQUAL {
            bitwise::equal_word(top, interpreter.stack.peek_unchecked(1))
        } else {
            top.is_zero()
        }
    };
    // SAFETY: `ip` points to PUSH2 (immediates at `ip+1..ip+3`) and `ip+3` is JUMPI. Analysed
    // bytecode is padded with trailing STOP and JUMPI is not STOP, so `ip+4` is in bounds.
    let (push2_imm_ip, fallthrough_ip) = unsafe { (ip.add(1), ip.add(4)) };
    if let Some(next) = finish_cond_jump::<
        { TEST_COST + PUSH_COST + JUMPI_COST },
        { TEST_COST + PUSH_COST + JUMPI_COST + DEST_COST },
        _,
    >(
        &mut interpreter,
        push2_imm_ip,
        fallthrough_ip,
        taken,
        pops,
    )
    {
        next
    } else {
        fallback::<EQUAL, _, _>(ip, context)
    }
}

pub(crate) fn cmp_jump<const GREATER: bool, W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    mut context: InstructionContext<'_, H, W>,
) -> Ip {
    #[inline(always)]
    fn fallback<const GT: bool, W: InterpreterTypes, H: Host + ?Sized>(
        ip: Ip,
        context: InstructionContext<'_, H, W>,
    ) -> Ip {
        if GT {
            bitwise::gt(ip, context)
        } else {
            bitwise::lt(ip, context)
        }
    }
    let mut interpreter = context.interpreter();
    if *interpreter.fuse_push_jumps == 0
        || !interpreter.stack.can_elide_test_result()
        // SAFETY: LT and GT are not STOP; if `*ip == PUSH2`, `ip.add(3)` is in bounds.
        || unsafe { *ip != PUSH2 || *ip.add(3) != JUMPI }
        || !interpreter.stack.can_elide_push_pop()
        || !interpreter.stack.has_items(2)
    {
        return fallback::<GREATER, _, _>(ip, context);
    }
    // SAFETY: `has_items(2)` checked above.
    let taken = unsafe {
        let top = interpreter.stack.peek_unchecked(0);
        let second = interpreter.stack.peek_unchecked(1);
        if GREATER {
            bitwise::less_word(second, top)
        } else {
            bitwise::less_word(top, second)
        }
    };
    // SAFETY: `ip` points to PUSH2 (immediates at `ip+1..ip+3`) and `ip+3` is JUMPI. Analysed
    // bytecode is padded with trailing STOP and JUMPI is not STOP, so `ip+4` is in bounds.
    let (push2_imm_ip, fallthrough_ip) = unsafe { (ip.add(1), ip.add(4)) };
    if let Some(next) = finish_cond_jump::<
        { TEST_COST + PUSH_COST + JUMPI_COST },
        { TEST_COST + PUSH_COST + JUMPI_COST + DEST_COST },
        _,
    >(&mut interpreter, push2_imm_ip, fallthrough_ip, taken, 2)
    {
        next
    } else {
        fallback::<GREATER, _, _>(ip, context)
    }
}

pub(crate) fn push2<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    mut context: InstructionContext<'_, H, W>,
) -> Ip {
    let interpreter = context.interpreter();
    if *interpreter.fuse_push_jumps == 0 {
        return stack::push::<2, _, _>(ip, context);
    }
    // SAFETY: `ip` points at the two immediates of PUSH2, and one more byte follows them.
    let opcode = unsafe { *ip.add(2) };
    if (opcode != JUMP && opcode != JUMPI) || !interpreter.stack.can_elide_push_pop() {
        return stack::push::<2, _, _>(ip, context);
    }
    let taken = if opcode == JUMPI {
        if !interpreter.stack.has_items(1) {
            return stack::push::<2, _, _>(ip, context);
        }
        // SAFETY: `has_items(1)` checked above.
        !unsafe { interpreter.stack.peek_unchecked(0) }.is_zero()
    } else {
        true
    };
    let target = if taken {
        // SAFETY: the two immediates of this PUSH2.
        let offset = unsafe { ((*ip as usize) << 8) | (*ip.add(1) as usize) };
        if !interpreter.bytecode.is_valid_legacy_jump(offset) {
            return stack::push::<2, _, _>(ip, context);
        }
        Some(interpreter.bytecode.jump_target(offset))
    } else {
        None
    };
    // Failed charges leave gas unchanged. The original PUSH and jump handlers
    // then produce the original error, gas and stack state in their usual order.
    let failed = if opcode == JUMP {
        interpreter
            .gas
            .record_static_cost::<{ PUSH_COST + JUMP_COST + DEST_COST }>()
    } else if taken {
        interpreter
            .gas
            .record_static_cost::<{ PUSH_COST + JUMPI_COST + DEST_COST }>()
    } else {
        interpreter
            .gas
            .record_static_cost::<{ PUSH_COST + JUMPI_COST }>()
    };
    if failed {
        return stack::push::<2, _, _>(ip, context);
    }
    if opcode == JUMPI {
        // SAFETY: `has_items(1)` checked above.
        unsafe { interpreter.stack.discard_unchecked(1) };
    }
    if let Some(target) = target {
        // SAFETY: `target` is a JUMPDEST the jump table accepted, so one more byte follows it.
        unsafe { target.add(1) }
    } else {
        // SAFETY: `ip.add(2)` is the JUMPI found above, so one more byte follows it.
        unsafe { ip.add(3) }
    }
}

pub(crate) fn push4<W: InterpreterTypes, H: Host + ?Sized>(
    ip: Ip,
    mut context: InstructionContext<'_, H, W>,
) -> Ip {
    let mut interpreter = context.interpreter();
    if *interpreter.fuse_push_jumps == 0 {
        return stack::push::<4, _, _>(ip, context);
    }
    // SAFETY: `ip..ip+4` are the four immediates of PUSH4 and `ip+4` is the following byte.
    let cmp_op = unsafe { *ip.add(4) };
    if (cmp_op != EQ && cmp_op != LT && cmp_op != GT)
        // SAFETY: `cmp_op` is not STOP, so `ip+5` is in bounds; if it is PUSH2, `ip+8` is too.
        || unsafe { *ip.add(5) != PUSH2 || *ip.add(8) != JUMPI }
        || !interpreter.stack.can_elide_test_result()
        || !interpreter.stack.can_elide_push_pop()
        || !interpreter.stack.has_items(1)
    {
        return stack::push::<4, _, _>(ip, context);
    }
    // SAFETY: the four immediates of this PUSH4.
    let sel = unsafe {
        ((*ip as u64) << 24)
            | ((*ip.add(1) as u64) << 16)
            | ((*ip.add(2) as u64) << 8)
            | (*ip.add(3) as u64)
    };
    // SAFETY: `has_items(1)` checked above.
    let l = unsafe { interpreter.stack.peek_unchecked(0) }.as_limbs();
    let hi_zero = (l[1] | l[2] | l[3]) == 0;
    let taken = if cmp_op == EQ {
        hi_zero && l[0] == sel
    } else if cmp_op == LT {
        !hi_zero || sel < l[0]
    } else {
        hi_zero && sel > l[0]
    };
    // SAFETY: `ip+5` is PUSH2 (immediates at `ip+6..ip+8`) and `ip+8` is JUMPI. Analysed
    // bytecode is padded with trailing STOP and JUMPI is not STOP, so `ip+9` is in bounds.
    let (push2_imm_ip, fallthrough_ip) = unsafe { (ip.add(6), ip.add(9)) };
    if let Some(next) = finish_cond_jump::<
        { PUSH_COST + TEST_COST + PUSH_COST + JUMPI_COST },
        { PUSH_COST + TEST_COST + PUSH_COST + JUMPI_COST + DEST_COST },
        _,
    >(&mut interpreter, push2_imm_ip, fallthrough_ip, taken, 1)
    {
        next
    } else {
        stack::push::<4, _, _>(ip, context)
    }
}

#[cfg(test)]
mod tests;
